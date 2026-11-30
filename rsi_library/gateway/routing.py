"""Route optimization requests to an optimizer, target model, and proposer model."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from . import methods
from .providers import Model


@dataclass(frozen=True)
class Adapter:
    metadata: dict
    execute: Callable
    minimum_calls: Callable
    external: bool = False

    def required_calls(self, request: dict) -> int:
        if not self.external:
            return self.minimum_calls(request)
        required = self.minimum_calls(training_request(request, request["budget"]["max_calls"]))
        if type(required) is not int or required < 0:
            raise ValueError("An external optimizer declared an invalid call requirement.")
        return required + methods.verification_calls(request)


def training_request(request: dict, capacity: int) -> dict:
    result = deepcopy({key: value for key, value in request.items() if key not in {"task", "_routing"}})
    result["task"] = {"train": deepcopy(request["task"]["train"])}
    result["budget"]["max_calls"] = max(0, capacity - methods.verification_calls(request))
    return result


def load_adapters(modules: str = "") -> dict[str, Adapter]:
    adapters = {
        entry["id"]: Adapter(entry, methods.execute, methods.minimum_calls)
        for entry in methods.catalog()
    }
    for name in filter(None, (module.strip() for module in modules.split(","))):
        plugin = importlib.import_module(name)
        entry = plugin.METHOD
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("id"), str)
            or not re.fullmatch(r"[a-z][a-z0-9-]{1,63}", entry["id"])
            or entry["id"] in {*adapters, "auto"}
            or not all(isinstance(entry.get(field), str) for field in ("name", "description"))
            or not isinstance(entry.get("artifact_types"), list)
            or not entry["artifact_types"]
            or not all(kind in ("prompt", "prompt-chain") for kind in entry["artifact_types"])
            or not callable(plugin.execute) or not callable(plugin.minimum_calls)
        ):
            raise ValueError(f"Invalid adapter manifest in {name!r}.")
        adapters[entry["id"]] = Adapter(entry, plugin.execute, plugin.minimum_calls, external=True)
    return adapters


def load_evidence(path: str | None, *, config_json: str | None = None) -> list[dict]:
    if path and config_json:
        raise ValueError("Configure routing evidence using a file or environment JSON, not both.")
    if not path and not config_json:
        return []
    entries = json.loads(config_json if config_json else Path(path).read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Routing evidence must be an array.")
    for row in entries:
        if (
            not isinstance(row, dict)
            or not all(isinstance(row.get(key), str) and row[key] for key in
                       ("benchmark", "method", "model_fingerprint", "artifact_type", "objective"))
            or type(row.get("runs")) is not int or row["runs"] < 3
            or type(row.get("mean_gain")) not in {int, float} or not -1 <= row["mean_gain"] <= 1
            or type(row.get("cost_microusd")) is not int or row["cost_microusd"] < 0
            or type(row.get("calls")) is not int or row["calls"] < 1
        ):
            raise ValueError("Each routing evidence row needs a benchmark, at least three runs, and measured gain, calls, and cost.")
    return entries


def call_capacity(request: dict, target_model: Model, proposer_model: Model | None = None) -> int:
    """Maximum model calls affordable under both max_calls and max_cost_microusd."""
    max_calls = request["budget"]["max_calls"]
    max_cost = request["budget"]["max_cost_microusd"]
    proposer = proposer_model or target_model
    if not target_model.reservation and not proposer.reservation:
        return max_calls
    if proposer.id == target_model.id or proposer.reservation == target_model.reservation:
        return min(max_calls, max_cost // target_model.reservation)

    steps = methods._step_count(request["artifact"])
    judges = int(methods._needs_judge_call(request.get("objective", "normalized"), request.get("scoring", {})))
    case_calls = steps + judges
    one_case_cost = steps * target_model.reservation + judges * proposer.reservation
    train_len = len(request["task"]["train"])
    holdout_len = len(request["task"]["holdout"])
    repeats = request.get("holdout_repeats", 1)

    holdout_calls = 2 * holdout_len * repeats * case_calls
    holdout_cost = 2 * holdout_len * repeats * one_case_cost
    train_calls = train_len * case_calls
    train_cost = train_len * one_case_cost
    fixed_calls = holdout_calls + train_calls
    fixed_cost = holdout_cost + train_cost
    trial_calls = 1 + train_calls
    trial_cost = proposer.reservation + train_cost

    if fixed_cost + trial_cost > max_cost:
        return 0
    affordable_trials = (max_cost - fixed_cost) // trial_cost if trial_cost else request.get("max_trials", 4)
    return min(max_calls, fixed_calls + affordable_trials * trial_calls)


def pick_proposer_model(
    models: dict[str, Model], *, requested: str | None = None, target: Model | None = None, data_policy: str = "any",
) -> Model:
    eligible = [
        model for model in models.values()
        if model.available() and (data_policy != "zero-retention" or model.retention == "zero-retention")
    ]
    if requested:
        model = models.get(requested)
        if model is None or model not in eligible:
            raise ValueError(f"Requested proposer_model {requested!r} is not available under this data policy.")
        return model
    if target is not None:
        return target
    proposers = [model for model in eligible if model.role in ("proposer", "both")]
    if not proposers:
        proposers = eligible
    if not proposers:
        raise ValueError("No available model is configured.")
    return min(proposers, key=lambda m: (m.demo, m.role != "proposer", m.reservation, m.id))


def choose(request: dict, adapters: dict[str, Adapter], models: dict[str, Model], evidence: list[dict]) -> dict:
    wanted, artifact = request["method"], request["artifact"]
    allowed_builtin = set(methods.compatible_methods(request))
    requested_proposer = request.get("proposer_model")
    data_policy = request.get("data_policy", "any")
    candidates = []
    for method_id, adapter in adapters.items():
        if wanted != "auto" and wanted != method_id:
            continue
        if artifact["type"] not in adapter.metadata["artifact_types"]:
            continue
        if not adapter.external and method_id not in allowed_builtin:
            continue
        for model in models.values():
            if not model.available():
                continue
            if request.get("model", model.id) != model.id:
                continue
            if data_policy == "zero-retention" and model.retention != "zero-retention":
                continue
            if requested_proposer:
                proposer = models.get(requested_proposer)
                if proposer is None or not proposer.available():
                    continue
                if data_policy == "zero-retention" and proposer.retention != "zero-retention":
                    continue
            else:
                proposer = model
            if call_capacity(request, model, proposer) < adapter.required_calls(request):
                continue
            candidates.append((method_id, model, proposer))
    if not candidates:
        raise ValueError("No configured optimizer and model satisfy this job's artifact, budget, and provider policy.")
    rows = []
    for method_id, model, proposer in candidates:
        for row in evidence:
            if (
                row["method"] == method_id and row["model_fingerprint"] == model.fingerprint
                and row["artifact_type"] == artifact["type"] and row["objective"] == request["objective"]
                and row["calls"] <= call_capacity(request, model, proposer)
                and row["cost_microusd"] <= request["budget"]["max_cost_microusd"]
            ):
                rows.append((row, method_id, model, proposer))
    if wanted == "auto" and rows:
        row, method_id, model, proposer = max(rows, key=lambda item: (
            item[0]["mean_gain"], -item[0]["cost_microusd"], item[0]["runs"], item[1], item[2].id,
        ))
        reason, benchmark = "Best measured gain in configured benchmarks within this job's limits.", row["benchmark"]
    else:
        preferred = "oneshot-v1" if request.get("max_trials", 4) == 1 else ("evolve-v1" if request.get("max_trials", 4) >= 4 else "reflect-v1")
        method_id, model, proposer = min(candidates, key=lambda item: (
            item[1].demo,
            item[0] != preferred,
            item[0] != "reflect-v1",
            item[1].role == "proposer",
            item[1].reservation,
            item[0],
            item[1].id,
        ))
        reason = "Caller selected this optimizer." if wanted != "auto" else f"Auto-selected {method_id} for this budget and artifact."
        benchmark = None
    return {
        "method": method_id,
        "model": model.id,
        "target_model": model.id,
        "proposer_model": proposer.id,
        "model_fingerprint": model.fingerprint,
        "proposer_fingerprint": proposer.fingerprint,
        "reason": reason,
        "benchmark": benchmark,
        "reserved_per_call_microusd": max(model.reservation, proposer.reservation),
    }
