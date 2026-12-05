"""Claim durable jobs, run parallel LLM or Modal GPU RSI loops, and settle usage."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid

from . import meta_rsi
from .dl_loops import execute_dl_loop
from .methods import verify_candidate
from .modal_client import ModalClient, ModalError
from .providers import Model, ProviderError
from .routing import Adapter, call_capacity, training_request
from .store import BudgetExceeded, Cancelled, LeaseLost, Store, StoreError


log = logging.getLogger(__name__)
_LEASE_SECONDS = 60
_LIVE_CONCURRENCY = 6
_EVOLVE_LOCK = threading.Lock()


class Worker:
    def __init__(
        self, store: Store, adapters: dict[str, Adapter], models: dict[str, Model],
        *, modal_client: ModalClient | None = None,
    ):
        self.store = store
        self.adapters = adapters
        self.models = models
        self.modal_client = modal_client if modal_client is not None else ModalClient.from_env()
        self.id = uuid.uuid4().hex
        self.stop = threading.Event()

    def once(self) -> bool:
        self.store.worker_seen(self.id)
        self.store.reap()
        job = self.store.claim(_LEASE_SECONDS)
        if not job:
            return False
        self._run(job)
        return True

    def _run(self, job: dict) -> None:
        job_id, lease = job["id"], job["lease_token"]
        request = job["request"]
        route = request["_routing"]

        done = threading.Event()

        def monitor() -> None:
            while not done.wait(5):
                try:
                    self.store.heartbeat(job_id, lease, _LEASE_SECONDS)
                    self.store.worker_seen(self.id)
                except LeaseLost:
                    return
                except StoreError:
                    log.warning("Could not renew lease for job %s", job_id)

        watch = threading.Thread(target=monitor, daemon=True)
        watch.start()
        deadline = time.monotonic() + max(0, job["deadline_at"] - time.time())

        def check() -> None:
            if self.stop.is_set():
                raise StoreError("Worker shutdown interrupted the job. Review usage before submitting again.")
            self.store.check(job_id, lease)

        def progress(event: dict) -> None:
            self.store.record_progress(job_id, lease, event)

        def fail(message: str) -> None:
            try:
                self.store.finish(job_id, lease, error=message)
            except LeaseLost:
                return

        try:
            meta_ctx = meta_rsi.prepare_run(self.store, request, seed=request.get("seed"))
            if request.get("kind") == "dl":
                result = self._run_dl(job_id, lease, request, route, deadline, check, progress, meta_ctx=meta_ctx)
            else:
                result = self._run_prompt(job_id, lease, request, route, deadline, check, progress)
            if not isinstance(result, dict):
                raise ValueError("The optimizer did not return a result object.")
            check()
            job_snapshot = self.store.get(job["workspace_id"], job_id) or {}
            meta_summary = meta_rsi.absorb_run(self.store, request, result, job_snapshot.get("usage"), meta_ctx)
            final_result = {**result, "routing": route, "meta_learning": meta_summary}
            self.store.finish(job_id, lease, result=final_result)
            log.info("Job finished %s (gen=%s, learned=%s)", job_id, meta_summary.get("active_generation"), meta_summary.get("learned"))
            if (
                meta_summary.get("learned")
                and self.modal_client.enabled
                and int(meta_summary.get("pending_trajectories") or 0) >= meta_rsi.AUTO_EVOLVE_EVERY
            ):
                self._maybe_trigger_auto_evolve()
        except LeaseLost:
            log.warning("Lost lease for job %s", job_id)
        except Cancelled:
            fail("Job cancelled.")
        except (BudgetExceeded, ProviderError, ModalError, StoreError, ValueError) as exc:
            fail(str(exc))
            log.info("Job stopped %s (%s)", job_id, type(exc).__name__)
        except Exception as exc:
            fail("The optimizer stopped unexpectedly. See the run usage before retrying.")
            log.error("Job failed %s (%s)", job_id, type(exc).__name__)
        finally:
            done.set()
            watch.join()

    def _maybe_trigger_auto_evolve(self) -> None:
        if not _EVOLVE_LOCK.acquire(blocking=False):
            return

        def _bg_evolve() -> None:
            try:
                out = meta_rsi.evolve_platform(self.store, self.modal_client, gpu="L4", force=False)
                log.info("Background Meta-RSI evolution finished: promoted=%s", out.get("promoted"))
            except Exception as exc:
                log.warning("Background Meta-RSI evolution skipped (%s): %s", type(exc).__name__, exc)
            finally:
                _EVOLVE_LOCK.release()

        threading.Thread(target=_bg_evolve, daemon=True, name="rsi-meta-evolve").start()

    def _run_dl(
        self, job_id: str, lease: str, request: dict, route: dict, deadline: float, check, progress,
        *, meta_ctx: dict | None = None,
    ) -> dict:
        if not self.modal_client.enabled:
            raise ModalError("Modal GPU worker is not configured on this gateway.")
        proposer_model = self.models.get(route["proposer_model"])
        if proposer_model is None or not proposer_model.available():
            raise ValueError("The selected proposer model is no longer available.")

        def propose(messages: list[dict[str, str]]) -> str:
            check()
            proposer_model.check_input(messages)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BudgetExceeded("The job reached its time limit.")
            reservation = self.store.reserve(job_id, lease, proposer_model.reservation, "propose")
            try:
                reply = proposer_model.complete("propose", messages, min(proposer_model.timeout_seconds, remaining), dispatch_id=reservation)
            except Exception:
                self.store.settle(job_id, lease, reservation, None)
                raise
            self.store.settle(
                job_id, lease, reservation, reply.cost_microusd, provider_cost_microusd=reply.provider_cost_microusd,
            )
            if reply.text is None:
                raise ProviderError("The proposer model did not return text.")
            check()
            return reply.text

        def gpu_eval(kind: str, payload: dict) -> dict:
            check()
            remaining = deadline - time.monotonic()
            if remaining <= 10:
                raise BudgetExceeded("The job reached its time limit.")
            trial_cap = min(240, max(30, int(remaining)))
            gpu_res = self.modal_client.reservation_for_trial(request["gpu"], trial_cap)
            reservation = self.store.reserve(job_id, lease, gpu_res, f"gpu_{kind}")
            try:
                result = self.modal_client.run(kind, payload, gpu=request["gpu"], timeout=min(360.0, remaining))
            except Exception:
                self.store.settle(job_id, lease, reservation, None)
                raise
            billed = min(gpu_res, int(result.get("gpu_billed_cost_microusd", 0)))
            provider = int(result.get("gpu_provider_cost_microusd", 0))
            self.store.settle(job_id, lease, reservation, billed, provider_cost_microusd=provider)
            check()
            return result

        def consume_steering(trial_id: int) -> list[dict]:
            return self.store.consume_steering(job_id, lease, trial_id)

        return execute_dl_loop(
            request,
            propose=propose,
            gpu_eval=gpu_eval,
            check=check,
            progress=progress,
            is_demo_proposer=proposer_model.demo,
            meta_guidance=meta_ctx,
            consume_steering=consume_steering,
        )

    def _run_prompt(
        self, job_id: str, lease: str, request: dict, route: dict, deadline: float, check, progress,
    ) -> dict:
        target_model = self.models.get(route["model"])
        proposer_id = route.get("proposer_model", route["model"])
        proposer_model = self.models.get(proposer_id)
        adapter = self.adapters.get(route["method"])
        if (
            target_model is None or proposer_model is None or adapter is None
            or target_model.fingerprint != route["model_fingerprint"]
            or (route.get("proposer_fingerprint") and proposer_model.fingerprint != route["proposer_fingerprint"])
            or not target_model.available() or not proposer_model.available()
        ):
            raise ValueError("The selected optimizer or model configuration changed. Submit a new job.")

        def pick_model(stage: str) -> Model:
            if stage == "propose" or stage.endswith(("_judge", "_rubric")):
                return proposer_model
            return target_model

        def complete(stage: str, messages: list[dict[str, str]]) -> str:
            check()
            active = pick_model(stage)
            active.check_input(messages)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BudgetExceeded("The job reached its time limit.")
            reservation = self.store.reserve(job_id, lease, active.reservation, stage)
            try:
                reply = active.complete(stage, messages, min(active.timeout_seconds, remaining), dispatch_id=reservation)
            except Exception:
                self.store.settle(job_id, lease, reservation, None)
                raise
            self.store.settle(
                job_id, lease, reservation, reply.cost_microusd, provider_cost_microusd=reply.provider_cost_microusd,
            )
            if reply.input_tokens > active.max_input_tokens or reply.output_tokens > active.max_output_tokens:
                raise ProviderError("The model reported token usage beyond its configured ceiling.")
            if reply.text is None:
                raise ProviderError("The model did not return a text completion.")
            check()
            return reply.text

        capacity = call_capacity(request, target_model, proposer_model)
        concurrency = 1 if target_model.demo else _LIVE_CONCURRENCY
        if adapter.external:
            return self._execute_external(adapter, request, capacity, complete, check, progress, concurrency)
        return adapter.execute(
            request, route["method"], complete, check,
            call_capacity=capacity, progress=progress, concurrency=concurrency,
            consume_steering=lambda trial_id: self.store.consume_steering(job_id, lease, trial_id),
        )

    @staticmethod
    def _execute_external(adapter, request, capacity, complete, check, progress, concurrency: int) -> dict:
        development = training_request(request, capacity)
        remaining_calls = development["budget"]["max_calls"]

        def train_complete(stage: str, messages: list[dict[str, str]]) -> str:
            nonlocal remaining_calls
            if remaining_calls <= 0:
                raise BudgetExceeded("The optimizer used its search call allocation.")
            remaining_calls -= 1
            return complete(stage, messages)

        method = adapter.metadata["id"]
        proposed = adapter.execute(
            development, method, train_complete, check, call_capacity=remaining_calls, progress=progress,
        )
        if not isinstance(proposed, dict) or "candidate" not in proposed:
            raise ValueError("The external optimizer did not return a candidate.")
        return {
            "method": method,
            "trials": proposed.get("trials", []),
            **verify_candidate(
                request, proposed["candidate"], complete,
                lambda stage: progress({"stage": stage}), concurrency=concurrency,
            ),
        }

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                if self.once():
                    continue
            except (StoreError, sqlite3.Error):
                log.warning("Worker could not read or update the queue")
            self.stop.wait(1)
