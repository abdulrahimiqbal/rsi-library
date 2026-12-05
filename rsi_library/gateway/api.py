"""Unified HTTP API, Streamable HTTP MCP endpoint, Modal GPU artifact proxy, and Stripe webhook server."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import sqlite3
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlsplit

from . import mcp, meta_rsi
from .billing import BillingError, StripeBilling, get_pack, parse_completed_checkout, public_packs
from .dl_loops import (
    BASE_LLM_MODELS,
    DL_LOOP_IDS,
    _code_diff,
    _extract_change_tags,
    _plain_summary,
    _trace_entry,
    dl_catalog,
    validate_dl_request,
)
from .gallery import gallery_catalog, get_gallery_model
from .methods import draft_tests, evidence_policy, objectives as method_objectives, validate_request
from .modal_client import ModalClient, ModalError, get_gpu_tier, public_gpu_tiers
from .providers import Model, ProviderError
from .routing import Adapter, choose, pick_proposer_model
from .store import BudgetExceeded, Conflict, InvalidInput, Store, StoreError


_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/canvas.js": ("canvas.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
    "/og.png": ("og.png", "image/png"),
}
_PAGE_CSP = (
    "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
    "base-uri 'none'; frame-ancestors 'none'; object-src 'none'; form-action 'self'"
)
_STATIC: dict[str, tuple[bytes, str]] = {}
_HOST = re.compile(r"[A-Za-z0-9.-]{1,253}(:\d{1,5})?")
_GUIDE_PATHS = {"/llms.txt", "/agents.md", "/AGENTS.md"}
_JOB_PATH = re.compile(r"/v1/(?:jobs|runs)/(job_[a-f0-9]{32})(/cancel|/artifact|/steer|/branch)?")
_CANVAS_PATH = re.compile(r"/v1/canvases/(job_[a-f0-9]{32})")
_MODEL_PREDICT_PATH = re.compile(r"/v1/models/(job_[a-f0-9]{32})/predict")
_SHARE_API_PATH = re.compile(r"/v1/share/(shr_[a-f0-9]{32})(/artifact)?")
_SHARE_PAGE_PATH = re.compile(r"/runs/(shr_[a-f0-9]{32})")
_IDEMPOTENCY = re.compile(r"[A-Za-z0-9._-]{1,128}")
_MAX_BODY = 200 * 1024
_MAX_SIGNUP_BODY = 8 * 1024
_MAX_WEBHOOK_BODY = 256 * 1024
_LIMIT = 32
_SYNC_WAIT_SECONDS = 25.0


def _static(filename: str) -> tuple[bytes, str]:
    cached = _STATIC.get(filename)
    if cached is None:
        data = files("rsi_library.gateway").joinpath("static").joinpath(filename).read_bytes()
        cached = _STATIC[filename] = (data, '"' + hashlib.sha256(data).hexdigest()[:24] + '"')
    return cached


class _RateLimit:
    def __init__(self, per_client: int, total: int, window_seconds: float):
        self.per_client, self.total, self.window = per_client, total, window_seconds
        self._clients: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._all and now - self._all[0] > self.window:
                self._all.popleft()
            for key in [key for key, events in self._clients.items() if not events or now - events[-1] > self.window]:
                del self._clients[key]
            events = self._clients.setdefault(client, deque())
            while events and now - events[0] > self.window:
                events.popleft()
            if len(events) >= self.per_client or len(self._all) >= self.total:
                return False
            events.append(now)
            self._all.append(now)
            return True


def _with_links(job: dict, base: str) -> dict:
    out = dict(job)
    share_id = job.get("share_id")
    if share_id:
        out["share_url"] = f"{base}/runs/{share_id}"
    res = job.get("result")
    if isinstance(res, dict) and (res.get("checkpoint_id") or res.get("winner_code") or res.get("download_filename")):
        out["download_url"] = f"{base}/v1/jobs/{job['id']}/artifact"
        if share_id:
            out["share_download_url"] = f"{base}/v1/share/{share_id}/artifact"
    prompt_art = None
    if isinstance(res, dict):
        w = res.get("winner") if isinstance(res.get("winner"), dict) else res.get("artifact")
        if isinstance(w, dict) and w.get("text"):
            prompt_art = w["text"]
    if (
        job.get("state") == "succeeded"
        and isinstance(res, dict)
        and (res.get("checkpoint_id") or prompt_art or res.get("has_predict"))
    ):
        out["predict_url"] = f"{base}/v1/models/{job['id']}/predict"
    return out


def _build_canvas_payload(jobs: list[dict], base: str, *, shared: bool = False) -> dict:
    """Assemble a unified DAG of nodes & edges across a root job and all its branches."""
    if not jobs:
        return {"canvas_id": None, "nodes": [], "edges": [], "jobs": []}

    root = jobs[0]
    root_req = root.get("request") or {}
    root_res = root.get("result") or {}
    canvas_id = root.get("canvas_id") or root.get("id")
    loop = root.get("loop") or root_req.get("loop") or root_req.get("method") or root_res.get("method") or "prompt"
    kind = root.get("kind") or root_req.get("kind") or ("dl" if loop in DL_LOOP_IDS else "prompt")
    template = root.get("template") or root_req.get("template")
    metric_name = root_res.get("metric_name") or (
        "val_loss" if loop == "autoresearch" else "speedup" if loop == "kernel-evolve" else "holdout_accuracy" if kind == "dl" else "holdout"
    )
    direction = root_res.get("direction") or ("lower" if metric_name == "val_loss" else "higher")

    nodes: list[dict] = []
    node_map: dict[str, dict] = {}
    edges: list[dict] = []
    edge_seen: set[tuple[str, str]] = set()
    any_running = False
    total_spent = 0
    total_gpu_sec = 0.0
    enriched_jobs: list[dict] = []

    def add_edge(src: str | None, dst: str, edge_kind: str) -> None:
        if not src or src == dst or (src, dst) in edge_seen:
            return
        edge_seen.add((src, dst))
        edges.append({"from": src, "to": dst, "kind": edge_kind})

    for branch_index, raw_job in enumerate(jobs):
        job = raw_job if shared else _with_links(raw_job, base)
        enriched_jobs.append(job)
        jid = job.get("id") or f"branch_{branch_index}"
        req = job.get("request") or {}
        res = job.get("result") or {}
        prog = job.get("progress") or {}
        jstate = job.get("state") or "queued"
        running = jstate in ("queued", "running", "cancel_requested")
        if running:
            any_running = True
        usage = job.get("usage") or {}
        total_spent += int(usage.get("spent_microusd") or 0)
        if isinstance(res.get("gpu_seconds_total"), (int, float)):
            total_gpu_sec += float(res["gpu_seconds_total"])
        elif isinstance(prog.get("gpu_seconds"), (int, float)):
            total_gpu_sec += float(prog["gpu_seconds"])

        j_loop = job.get("loop") or req.get("loop") or req.get("method") or res.get("method") or loop
        j_metric = res.get("metric_name") or metric_name
        j_dir = res.get("direction") or direction
        parent_jid = job.get("parent_job_id")
        parent_tid = job.get("parent_trial_id")
        anchor_id = f"{parent_jid}:{parent_tid}" if (parent_jid and parent_tid is not None) else None
        if anchor_id and anchor_id not in node_map:
            # Fallback to last node of parent job if exact trial id wasn't found
            candidates = [n["node_id"] for n in nodes if n["job_id"] == parent_jid]
            anchor_id = candidates[-1] if candidates else None

        trials = (res.get("trials") if isinstance(res.get("trials"), list) and res.get("trials") else None) or (
            prog.get("trace") if isinstance(prog.get("trace"), list) else []
        )
        base_metric = res.get("baseline_metric")
        if base_metric is None:
            base_metric = res.get("baseline_holdout")
        if base_metric is None:
            base_metric = prog.get("baseline_metric")

        has_trial_zero = any(t.get("id") == 0 for t in trials)
        is_branch = anchor_id is not None

        # Synthetic baseline node for root jobs whose trials begin at id=1 (selfplay-sft / rlvr-grpo)
        if not is_branch and not has_trial_zero:
            b_nid = f"{jid}:0"
            b_node = {
                "node_id": b_nid,
                "job_id": jid,
                "trial_id": 0,
                "parent_node_id": None,
                "kind": "baseline",
                "status": "baseline",
                "phase": None,
                "label": "Start",
                "branch_index": branch_index,
                "metric": base_metric,
                "metric_name": j_metric,
                "direction": j_dir,
                "hypothesis": "Baseline model before training",
                "plain_summary": "Starting model before self-improvement",
                "change_tags": ["Baseline"],
                "steered": False,
                "steered_notes": [],
                "gpu_seconds": 0.0,
                "error": None,
                "can_branch": not shared and not running,
                "can_predict": False,
                "predict_url": None,
                "download_url": None,
                "share_url": job.get("share_url"),
            }
            nodes.append(b_node)
            node_map[b_nid] = b_node

        best_tid_in_job = res.get("best_trial_id")
        if best_tid_in_job is None:
            best_tid_in_job = res.get("candidate_trial_id")

        for t in trials:
            tid = t.get("id", 0)
            # Collapse inherited trial 0 of a branch into the parent anchor node
            if is_branch and tid == 0:
                continue
            nid = f"{jid}:{tid}"
            raw_pt = t.get("parent_trial_id")
            if raw_pt is None and isinstance(t.get("parent_ids"), list) and t["parent_ids"]:
                raw_pt = t["parent_ids"][0]
            if is_branch and (raw_pt is None or raw_pt == 0):
                p_nid = anchor_id
            elif raw_pt is not None:
                p_nid = f"{jid}:{raw_pt}"
                if p_nid not in node_map and anchor_id:
                    p_nid = anchor_id
            elif tid == 0:
                p_nid = None
            else:
                p_nid = f"{jid}:0" if f"{jid}:0" in node_map else anchor_id

            t_status = t.get("status") or "kept"
            if tid == 0 and not is_branch:
                node_kind = "baseline"
                display_status = "baseline"
                lbl = "Start"
            else:
                node_kind = "trial"
                display_status = t_status
                lbl = f"B{branch_index} · R{tid}" if branch_index > 0 else f"Round {tid}"

            metric_val = t.get("metric")
            if metric_val is None and isinstance(t.get("score"), (int, float)):
                metric_val = t["score"]
            steered_notes = t.get("steered_notes") or []
            if is_branch and tid == 1 and (job.get("steering_note") or req.get("steering_note")) and not steered_notes:
                steered_notes = [job.get("steering_note") or req.get("steering_note")]

            is_job_winner = (
                jstate == "succeeded"
                and (
                    (best_tid_in_job is not None and tid == best_tid_in_job)
                    or (best_tid_in_job is None and display_status == "kept")
                )
            )
            node = {
                "node_id": nid,
                "job_id": jid,
                "trial_id": tid,
                "parent_node_id": p_nid,
                "kind": node_kind,
                "status": display_status,
                "phase": None,
                "label": lbl,
                "branch_index": branch_index,
                "metric": metric_val,
                "metric_name": j_metric,
                "direction": j_dir,
                "hypothesis": t.get("hypothesis") or t.get("plain_summary") or "",
                "plain_summary": t.get("plain_summary") or t.get("hypothesis") or (lbl if tid else "Starting baseline"),
                "change_tags": t.get("change_tags") or (["Baseline"] if tid == 0 else []),
                "steered": bool(t.get("steered") or steered_notes),
                "steered_notes": steered_notes,
                "gpu_seconds": t.get("gpu_seconds"),
                "error": t.get("error"),
                "diff": t.get("diff") or (res.get("code_diff") or res.get("prompt_diff") if is_job_winner else ""),
                "logs": t.get("logs"),
                "config": t.get("config"),
                "added_pairs": t.get("added_pairs"),
                "train_pairs_count": t.get("train_pairs_count"),
                "epoch_losses": t.get("epoch_losses"),
                "step_history": t.get("step_history"),
                "baseline_ms": t.get("baseline_ms"),
                "candidate_ms": t.get("candidate_ms"),
                "max_abs_diff": t.get("max_abs_diff"),
                "steps": t.get("steps"),
                "params": t.get("params"),
                "has_code": bool(t.get("code_snapshot") or (is_job_winner and res.get("winner_code"))),
                "code_preview": (t.get("code_snapshot") or (res.get("winner_code") if is_job_winner else "")) or None,
                "prompt_preview": (
                    (t.get("artifact_snapshot") or {}).get("text")
                    if isinstance(t.get("artifact_snapshot"), dict)
                    else ((res.get("winner") or res.get("artifact") or {}).get("text") if is_job_winner else None)
                ),
                "checkpoint_id": t.get("checkpoint_id") or (res.get("checkpoint_id") if is_job_winner else None),
                "can_branch": not shared and display_status not in ("invalid",) and not running,
                "can_predict": bool(is_job_winner and job.get("predict_url")),
                "predict_url": job.get("predict_url") if is_job_winner else None,
                "download_url": (job.get("share_download_url") if shared else job.get("download_url")) if is_job_winner else None,
                "share_url": job.get("share_url"),
                "job_state": jstate,
                "loop": j_loop,
                "gpu_name": res.get("gpu_name") or req.get("gpu"),
                "fixed_cases": res.get("fixed_cases", []) if is_job_winner else [],
                "regressed_cases": res.get("regressed_cases", []) if is_job_winner else [],
            }
            nodes.append(node)
            node_map[nid] = node
            edge_kind = "branch" if (is_branch and p_nid == anchor_id) else ("champion" if display_status == "kept" else "tried")
            add_edge(p_nid, nid, edge_kind)

        # Active pulsing node while job is queued/running
        if running:
            act = prog.get("active_trial") if isinstance(prog.get("active_trial"), dict) else None
            act_tid = act.get("id") if act else (len(trials) + (0 if has_trial_zero else 1))
            act_nid = f"{jid}:active:{act_tid}"
            act_pt = act.get("parent_trial_id") if act else None
            if is_branch and (act_pt is None or act_pt == 0):
                p_nid = anchor_id
            elif act_pt is not None and f"{jid}:{act_pt}" in node_map:
                p_nid = f"{jid}:{act_pt}"
            else:
                job_nodes = [n["node_id"] for n in nodes if n["job_id"] == jid and n["status"] in ("baseline", "kept")]
                p_nid = job_nodes[-1] if job_nodes else anchor_id
            act_phase = (act or {}).get("phase") or ("queued" if jstate == "queued" else "evaluating_gpu")
            act_node = {
                "node_id": act_nid,
                "job_id": jid,
                "trial_id": act_tid,
                "parent_node_id": p_nid,
                "kind": "active",
                "status": "running" if jstate != "queued" else "queued",
                "phase": act_phase,
                "label": (f"B{branch_index} · R{act_tid}" if branch_index > 0 else (f"Round {act_tid}" if act_tid else "Starting")) + " …",
                "branch_index": branch_index,
                "metric": None,
                "metric_name": j_metric,
                "direction": j_dir,
                "hypothesis": (act or {}).get("hypothesis") or (job.get("steering_note") or req.get("steering_note") or "Warming up cloud GPU..."),
                "plain_summary": (act or {}).get("plain_summary") or ("Queued for cloud GPU..." if jstate == "queued" else "Running on cloud GPU..."),
                "change_tags": (act or {}).get("change_tags") or (["Queued"] if jstate == "queued" else ["Running"]),
                "steered": bool((act or {}).get("steered") or job.get("steering_note") or req.get("steering_note")),
                "steered_notes": [n["text"] for n in (job.get("steering_queue") or []) if isinstance(n, dict) and n.get("text")],
                "gpu_seconds": prog.get("gpu_seconds"),
                "error": None,
                "can_branch": False,
                "can_predict": False,
                "job_state": jstate,
                "loop": j_loop,
                "gpu_name": req.get("gpu"),
                "started_at": (act or {}).get("started_at"),
            }
            nodes.append(act_node)
            node_map[act_nid] = act_node
            add_edge(p_nid, act_nid, "active")
        elif jstate == "failed" and not any(n["job_id"] == jid and n["kind"] == "trial" for n in nodes):
            err_nid = f"{jid}:error"
            p_nid = anchor_id or (f"{jid}:0" if f"{jid}:0" in node_map else None)
            err_node = {
                "node_id": err_nid,
                "job_id": jid,
                "trial_id": 1,
                "parent_node_id": p_nid,
                "kind": "trial",
                "status": "failed",
                "phase": None,
                "label": f"B{branch_index} · Stopped" if branch_index > 0 else "Stopped",
                "branch_index": branch_index,
                "metric": None,
                "metric_name": j_metric,
                "direction": j_dir,
                "hypothesis": job.get("error") or "Run failed",
                "plain_summary": (job.get("error") or "Run stopped unexpectedly")[:140],
                "change_tags": ["Stopped"],
                "steered": False,
                "steered_notes": [],
                "error": job.get("error"),
                "can_branch": False,
                "can_predict": False,
                "job_state": jstate,
                "loop": j_loop,
            }
            nodes.append(err_node)
            node_map[err_nid] = err_node
            add_edge(p_nid, err_nid, "tried")

    # Identify global champion across all branches on the canvas
    champion_id: str | None = None
    best_val: float | None = None
    for n in nodes:
        val = n.get("metric")
        if not isinstance(val, (int, float)) or n.get("status") in ("failed", "invalid", "running", "queued"):
            continue
        if best_val is None or (direction == "lower" and val < best_val - 1e-9) or (direction != "lower" and val > best_val + 1e-9):
            best_val = float(val)
            champion_id = n["node_id"]
    for n in nodes:
        n["is_champion"] = (n["node_id"] == champion_id)

    # Mark edges along the winning path from root to champion
    champ_path_edges: set[tuple[str, str]] = set()
    cur = node_map.get(champion_id) if champion_id else None
    guard = 0
    while cur and cur.get("parent_node_id") and guard < 100:
        champ_path_edges.add((cur["parent_node_id"], cur["node_id"]))
        cur = node_map.get(cur["parent_node_id"])
        guard += 1
    for e in edges:
        if (e["from"], e["to"]) in champ_path_edges:
            e["on_champion_path"] = True
        else:
            e["on_champion_path"] = False

    active_job = next((j for j in reversed(enriched_jobs) if j.get("state") in ("queued", "running", "cancel_requested")), None)
    latest_job = enriched_jobs[-1]
    return {
        "canvas_id": canvas_id,
        "template": template,
        "loop": loop,
        "kind": kind,
        "metric_name": metric_name,
        "direction": direction,
        "any_running": any_running,
        "active_job_id": active_job["id"] if active_job else None,
        "latest_job_id": latest_job["id"],
        "champion_node_id": champion_id,
        "champion_metric": best_val,
        "total_spent_microusd": total_spent,
        "total_gpu_seconds": round(total_gpu_sec, 2),
        "branch_count": len(enriched_jobs),
        "steering_queue": (active_job or latest_job).get("steering_queue") or [],
        "nodes": nodes,
        "edges": edges,
        "jobs": enriched_jobs,
    }


def _summary(job: dict, base: str) -> dict:
    request, result = job["request"], job["result"]
    request_summary = {
        field: request[field]
        for field in ("kind", "method", "loop", "template", "gpu", "model", "proposer_model", "base_model", "objective", "budget", "data_policy", "_routing")
        if field in request
    }
    request_summary["artifact"] = {"type": (request.get("artifact") or {}).get("type", request.get("loop") or "prompt")}
    result_summary = None if result is None else {
        field: result[field]
        for field in (
            "kind", "method", "metric_name", "direction", "gpu_tier", "gpu_name", "gpu_seconds_total",
            "baseline_metric", "candidate_metric", "baseline_holdout", "candidate_holdout",
            "accepted", "routing", "checkpoint_id", "download_filename",
        )
        if field in result
    }
    if result_summary is not None:
        w = result.get("winner") if isinstance(result.get("winner"), dict) else result.get("artifact")
        if isinstance(w, dict) and w.get("text"):
            result_summary["has_predict"] = True
        if isinstance(result.get("evidence"), dict):
            result_summary["verdict"] = result["evidence"].get("verdict")
            result_summary["p_value"] = result["evidence"].get("p_value")
    return _with_links({**job, "request": request_summary, "result": result_summary}, base)


class Gateway(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self, host: str, port: int, store: Store, adapters: dict[str, Adapter],
        models: dict[str, Model], evidence: list[dict], *,
        operator_workspace: str | None = None,
        trust_proxy: bool = False,
        free_trial_microusd: int = 500_000,
        billing: StripeBilling | None = None,
        modal_client: ModalClient | None = None,
    ):
        self.store = store
        self.adapters = adapters
        self.models = models
        self.evidence = evidence
        self.operator_workspace = operator_workspace
        self.trust_proxy = trust_proxy
        self.free_trial_microusd = free_trial_microusd
        self.billing = billing if billing is not None else StripeBilling.from_env()
        self.modal_client = modal_client if modal_client is not None else ModalClient.from_env()
        self.signup_limit = _RateLimit(per_client=10, total=200, window_seconds=3600)
        self.mcp_limit = _RateLimit(per_client=300, total=10_000, window_seconds=3600)
        self.slots = threading.BoundedSemaphore(_LIMIT)
        super().__init__((host, port), Handler)

    @property
    def mode(self) -> str:
        return "demo" if self.models and all(model.demo for model in self.models.values()) else "live"

    def process_request(self, request, client_address) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    server: Gateway
    server_version = "RSI Library"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(60)

    def log_message(self, format, *args) -> None:
        pass

    def _secure(self) -> bool:
        return self.server.trust_proxy and self.headers.get("X-Forwarded-Proto", "https").split(",")[0].strip() == "https"

    def _cors_allowed(self) -> bool:
        path = urlsplit(self.path).path
        return path in _GUIDE_PATHS or path in ("/mcp", "/public/info", "/public/evolution", "/v1/public/catalog", "/v1/signup") or path.startswith("/v1/share/")

    def _write(
        self, status: int, data: bytes, media_type: str, *, cache: str = "no-store", etag: str | None = None,
        noindex: bool = False, extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        binary = media_type.startswith(("font/", "image/", "application/zip", "application/octet-stream"))
        self.send_header("Content-Type", media_type if binary else media_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        if etag is not None:
            self.send_header("ETag", etag)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _PAGE_CSP)
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=(), usb=()")
        if self._secure():
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        if noindex:
            self.send_header("X-Robots-Tag", "noindex")
        if self._cors_allowed():
            self.send_header("Access-Control-Allow-Origin", "*")
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _asset(self, filename: str, media_type: str, *, status: int = 200, noindex: bool = False) -> None:
        data, etag = _static(filename)
        cache = "public, max-age=86400" if media_type.startswith("image/") else "no-cache"
        if status == 200 and etag in (self.headers.get("If-None-Match") or ""):
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache)
            self.end_headers()
            return
        self._write(status, data, media_type, cache=cache, etag=etag if status == 200 else None, noindex=noindex)

    def _json(self, status: int, payload: dict, *, noindex: bool = False) -> None:
        self._write(status, json.dumps(payload, allow_nan=False).encode(), "application/json", noindex=noindex)

    def _error(self, status: int, detail: str, **extra) -> None:
        self._json(status, {"error": detail, **extra})

    def _bearer_token(self) -> str | None:
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not auth[0].startswith("Bearer ") or not 20 <= len(auth[0]) <= 256:
            return None
        return auth[0][7:].strip()

    def _identity(self, write: bool) -> dict | None:
        token = self._bearer_token()
        if not token:
            self._error(401, "Provide a workspace API key in Authorization: Bearer rsi_... or create one via POST /v1/signup.")
            return None
        identity = self.server.store.authenticate(token)
        if identity is None:
            self._error(401, "The workspace API key is invalid or revoked.")
            return None
        if write and identity["role"] != "write":
            self._error(403, "A write key is required.")
            return None
        return identity

    def _client(self) -> str:
        if self.server.trust_proxy:
            forwarded = self.headers.get("X-Real-IP") or (self.headers.get("X-Forwarded-For") or "").split(",")[0]
            if forwarded.strip():
                return forwarded.strip()[:64]
        return self.client_address[0]

    def _operator(self, identity: dict) -> bool:
        return self.server.operator_workspace is not None and identity["workspace_id"] == self.server.operator_workspace

    def _base(self) -> str:
        host = self.headers.get("Host", "")
        if not _HOST.fullmatch(host):
            host = f"127.0.0.1:{self.server.server_port}"
        return f"{'https' if self._secure() else 'http'}://{host}"

    def _raw_bytes(self, limit: int = _MAX_BODY) -> bytes:
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isdigit() or self.headers.get("Transfer-Encoding"):
            raise ValueError("Provide a valid Content-Length header.")
        length = int(lengths[0])
        if not 0 < length <= limit:
            raise ValueError(f"The request body must be smaller than {limit // 1024} KiB.")
        return self.rfile.read(length)

    def _raw_json(self, limit: int = _MAX_BODY) -> object:
        data = self._raw_bytes(limit)
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Send the request as application/json.")
        return json.loads(data)

    def _body(self, limit: int = _MAX_BODY) -> dict:
        payload = self._raw_json(limit)
        if not isinstance(payload, dict):
            raise ValueError("Send the request as a JSON object.")
        return payload

    def do_OPTIONS(self) -> None:
        if not self._cors_allowed():
            self._error(404, "Route not found.")
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, Idempotency-Key, Mcp-Protocol-Version, Mcp-Session-Id")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._handle(write=False)

    def do_GET(self) -> None:
        self._handle(write=False)

    def do_POST(self) -> None:
        self._handle(write=True)

    def _handle(self, *, write: bool) -> None:
        try:
            self._dispatch(write=write)
        except Conflict as exc:
            self._error(409, str(exc))
        except BudgetExceeded as exc:
            self._error(402, str(exc), billing_url=f"{self._base()}/#billing", packs=public_packs())
        except (InvalidInput, ValueError, RecursionError) as exc:
            self._error(400, str(exc) if not isinstance(exc, RecursionError) else "The request is nested too deeply.")
        except (BillingError, ModalError) as exc:
            self._error(503, str(exc))
        except ProviderError as exc:
            self._error(502, str(exc))
        except TimeoutError:
            self._error(408, "The request timed out.")
        except (StoreError, sqlite3.Error):
            self._error(503, "The job store is temporarily unavailable.")
        except (BrokenPipeError, ConnectionResetError):
            return

    def _wants_page(self) -> bool:
        return "text/html" in (self.headers.get("Accept") or "")

    def _public_catalog_payload(self) -> dict:
        base = self._base()
        meta_rsi.ensure_seeded(self.server.store)
        evo_stats = self.server.store.meta_stats()
        return {
            "mode": self.server.mode,
            "modal_enabled": self.server.modal_client.enabled,
            "stripe_enabled": self.server.billing.enabled,
            "free_trial_microusd": self.server.free_trial_microusd,
            "evolution": {
                **evo_stats,
                "auto_evolve_every": meta_rsi.AUTO_EVOLVE_EVERY,
                "evolution_url": f"{base}/public/evolution",
            },
            "gallery": gallery_catalog(),
            "dl_loops": dl_catalog(),
            "gpu_tiers": public_gpu_tiers(self.server.modal_client.billing_multiplier),
            "base_llm_models": list(BASE_LLM_MODELS),
            "optimizers": [
                {"id": "auto", "name": "Auto route", "description": "Pick the best prompt optimizer for your budget and artifact.", "artifact_types": ["prompt", "prompt-chain"]},
                *[adapter.metadata for adapter in self.server.adapters.values()],
            ],
            "methods": [adapter.metadata for adapter in self.server.adapters.values()],
            "models": [model.public() for model in self.server.models.values()],
            "objectives": method_objectives(),
            "evidence_policy": evidence_policy(),
            "credit_packs": public_packs(),
            "mcp_url": f"{base}/mcp",
            "guide_url": f"{base}/llms.txt",
        }

    def _wait_for_job(self, workspace_id: str, job_id: str, timeout: float = _SYNC_WAIT_SECONDS) -> dict:
        deadline = time.monotonic() + timeout
        current = self.server.store.get(workspace_id, job_id)
        while current is not None and current["state"] in ("queued", "running", "cancel_requested"):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.25)
            current = self.server.store.get(workspace_id, job_id)
        return current or {}

    def _serve_artifact(self, result: dict | None) -> None:
        if not isinstance(result, dict):
            self._error(404, "No downloadable artifact is available for this run yet.")
            return
        ckpt = result.get("checkpoint_id")
        if ckpt:
            data, filename = self.server.modal_client.download_artifact(ckpt)
            self._write(200, data, "application/zip", extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'})
            return
        code = result.get("winner_code")
        if isinstance(code, str) and code:
            filename = re.sub(r"[^A-Za-z0-9._-]", "_", str(result.get("download_filename") or "winner.py"))
            self._write(200, code.encode("utf-8"), "text/x-python", extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'})
            return
        self._error(404, "This run does not have a downloadable code or LoRA artifact.")

    def _submit_optimization(
        self,
        workspace_id: str,
        raw_payload: dict,
        *,
        idempotency_key: str | None = None,
        wait: bool = False,
        canvas_id: str | None = None,
        parent_job_id: str | None = None,
        parent_trial_id: int | None = None,
        allow_inherited_baseline: bool = False,
    ) -> tuple[int, dict]:
        body = dict(raw_payload)
        if not allow_inherited_baseline:
            body.pop("_inherited_baseline", None)
        if "wait" in body:
            wait = bool(body.pop("wait"))
        store = self.server.store
        base = self._base()
        tmpl = get_gallery_model(body.get("template"))
        chosen_loop = body.get("loop") or body.get("method") or body.get("optimizer") or (tmpl["loop"] if tmpl else None)
        is_dl = body.get("kind") == "dl" or chosen_loop in DL_LOOP_IDS

        if is_dl:
            if not self.server.modal_client.enabled:
                raise ModalError("Modal GPU runner is not configured on this server yet (set RSI_MODAL_BASE_URL and RSI_MODAL_SHARED_SECRET).")
            request = validate_dl_request(body)
            if idempotency_key is not None:
                previous = store.find_submission(workspace_id, idempotency_key, request)
                if previous is not None:
                    return 200, _with_links(previous, base)
            proposer = pick_proposer_model(self.server.models, requested=request.get("proposer_model"))
            min_gpu_reserve = self.server.modal_client.reservation_for_trial(request["gpu"], 45)
            ws_usage = store.usage(workspace_id)
            if ws_usage["remaining_microusd"] < min_gpu_reserve:
                raise BudgetExceeded(
                    f"Insufficient credits (${ws_usage['remaining_microusd'] / 1_000_000:.2f} remaining; "
                    f"at least ${min_gpu_reserve / 1_000_000:.2f} needed to start on {request['gpu']}). Top up to continue."
                )
            request["_routing"] = {
                "kind": "dl",
                "method": request["loop"],
                "gpu": request["gpu"],
                "proposer_model": proposer.id,
                "proposer_fingerprint": proposer.fingerprint,
                "reserved_per_call_microusd": min_gpu_reserve,
            }
            submitted = store.submit(
                workspace_id, request, idempotency_key,
                canvas_id=canvas_id, parent_job_id=parent_job_id, parent_trial_id=parent_trial_id,
            )
        else:
            request = validate_request(body, extra_method_ids=self.server.adapters.keys())
            if idempotency_key is not None:
                previous = store.find_submission(workspace_id, idempotency_key, request)
                if previous is not None:
                    return 200, _with_links(previous, base)
            route = choose(request, self.server.adapters, self.server.models, self.server.evidence)
            needed = route["reserved_per_call_microusd"]
            if needed > 0:
                ws_usage = store.usage(workspace_id)
                if ws_usage["remaining_microusd"] < needed:
                    raise BudgetExceeded(
                        f"Insufficient credits (${ws_usage['remaining_microusd'] / 1_000_000:.2f} remaining). "
                        "Top up your balance to run this optimization."
                    )
            request["_routing"] = route
            submitted = store.submit(
                workspace_id, request, idempotency_key,
                canvas_id=canvas_id, parent_job_id=parent_job_id, parent_trial_id=parent_trial_id,
            )

        if wait:
            submitted = self._wait_for_job(workspace_id, submitted["id"])
            status = 200 if submitted.get("state") in ("succeeded", "failed", "cancelled") else 202
            return status, _with_links(submitted, base)
        return 202, _with_links(submitted, base)

    def _branch_job(self, workspace_id: str, parent_job_id: str, payload: dict) -> tuple[int, dict]:
        store = self.server.store
        parent = store.get(workspace_id, parent_job_id)
        if parent is None:
            raise InvalidInput("Parent job was not found in this workspace.")
        req = dict(parent.get("request") or {})
        res = parent.get("result") if isinstance(parent.get("result"), dict) else {}
        trials = res.get("trials") if isinstance(res.get("trials"), list) else []

        raw_tid = payload.get("trial_id")
        if raw_tid is None:
            resolved_tid = res.get("best_trial_id")
            if resolved_tid is None:
                resolved_tid = res.get("candidate_trial_id")
            if resolved_tid is None:
                resolved_tid = trials[-1]["id"] if trials else 0
        else:
            if isinstance(raw_tid, bool) or not isinstance(raw_tid, int) or not 0 <= raw_tid <= 10_000:
                raise InvalidInput("trial_id must be a non-negative integer.")
            resolved_tid = raw_tid

        trial = next((t for t in trials if t.get("id") == resolved_tid), None)
        steering_note = str(payload.get("steering_note") or payload.get("instruction") or "").strip()[:1000]
        added_examples = payload.get("added_examples") if isinstance(payload.get("added_examples"), list) else []
        ux_preset = payload.get("ux_preset") if isinstance(payload.get("ux_preset"), dict) else req.get("ux_preset")
        is_dl = req.get("kind") == "dl" or req.get("loop") in DL_LOOP_IDS

        if is_dl:
            loop = req["loop"]
            branch_body: dict = {
                "kind": "dl",
                "loop": loop,
                "gpu": payload.get("gpu") or req.get("gpu") or "L4",
                "max_trials": int(payload.get("max_trials") or (2 if loop in ("autoresearch", "kernel-evolve") else 1)),
                "budget_usd": float(payload.get("budget_usd") or ((req.get("budget") or {}).get("max_cost_microusd", 1_000_000) / 1_000_000)),
                "goal": str(payload.get("goal") or req.get("goal") or ""),
                "allow_platform_learning": bool(payload.get("allow_platform_learning", req.get("allow_platform_learning", True))),
                "seed": int(payload.get("seed", int(req.get("seed", 42)) + 1)),
            }
            if req.get("template"):
                branch_body["template"] = req["template"]
            if payload.get("proposer_model") or req.get("proposer_model"):
                branch_body["proposer_model"] = payload.get("proposer_model") or req.get("proposer_model")
            if payload.get("target_score") is not None:
                branch_body["target_score"] = payload["target_score"]
            elif req.get("target_score") is not None:
                branch_body["target_score"] = req["target_score"]
            if steering_note:
                branch_body["steering_note"] = steering_note
            if ux_preset:
                branch_body["ux_preset"] = ux_preset

            if loop == "autoresearch":
                inherited_code = (trial.get("code_snapshot") if trial else None) or (
                    res.get("winner_code") if resolved_tid != 0 else None
                ) or req.get("code")
                custom_code = payload.get("code")
                branch_body["code"] = custom_code or inherited_code
                branch_body["time_budget_sec"] = int(payload.get("time_budget_sec") or req.get("time_budget_sec", 15))
                if not custom_code and trial and isinstance(trial.get("metric"), (int, float)):
                    branch_body["_inherited_baseline"] = {
                        "metric": float(trial["metric"]),
                        "steps": trial.get("steps"),
                        "params": trial.get("params"),
                        "gpu_name": res.get("gpu_name") or req.get("gpu"),
                    }
            elif loop == "kernel-evolve":
                inherited_cand = (trial.get("code_snapshot") if trial else None) or (
                    res.get("winner_code") if resolved_tid != 0 else None
                ) or req.get("candidate_code")
                custom_ref = payload.get("reference_code")
                custom_cand = payload.get("candidate_code")
                branch_body["reference_code"] = custom_ref or req.get("reference_code")
                branch_body["candidate_code"] = custom_cand or inherited_cand
                branch_body["shapes"] = payload.get("shapes") or req.get("shapes")
                branch_body["dtype"] = payload.get("dtype") or req.get("dtype", "float16")
                same_setup = (
                    not custom_ref and not custom_cand
                    and not payload.get("shapes")
                    and (not payload.get("dtype") or payload.get("dtype") == req.get("dtype"))
                )
                if same_setup and trial and isinstance(trial.get("metric"), (int, float)):
                    branch_body["_inherited_baseline"] = {
                        "metric": float(trial["metric"]),
                        "baseline_ms": trial.get("baseline_ms") or res.get("baseline_ms"),
                        "candidate_ms": trial.get("candidate_ms") or res.get("candidate_ms"),
                        "max_abs_diff": trial.get("max_abs_diff") or res.get("max_abs_diff"),
                        "gpu_name": res.get("gpu_name") or req.get("gpu"),
                    }
            else:
                base_train = (
                    (trial.get("train_pairs_snapshot") or trial.get("train_cases_snapshot"))
                    if trial else None
                ) or list((req.get("task") or {}).get("train") or [])
                if isinstance(payload.get("train"), list) and payload["train"]:
                    train_rows = [dict(r) for r in payload["train"]]
                else:
                    train_rows = [dict(r) for r in base_train]
                holdout_rows = [dict(r) for r in (payload.get("holdout") or (req.get("task") or {}).get("holdout") or [])]
                seen_inputs = {str(r.get("input", "")).strip().casefold() for r in train_rows}
                holdout_inputs = {str(r.get("input", "")).strip().casefold() for r in holdout_rows}
                for ex in added_examples:
                    if not isinstance(ex, dict):
                        continue
                    inp = str(ex.get("input") or "").strip()
                    exp = str(ex.get("expected", ex.get("target", "")) or "").strip()
                    if inp and inp.casefold() not in seen_inputs and inp.casefold() not in holdout_inputs and len(train_rows) < 32:
                        train_rows.append({"input": inp, "expected": exp})
                        seen_inputs.add(inp.casefold())
                branch_body["base_model"] = payload.get("base_model") or req.get("base_model")
                branch_body["system_prompt"] = payload.get("system_prompt") or req.get("system_prompt")
                branch_body["objective"] = payload.get("objective") or req.get("objective")
                branch_body["scoring"] = payload.get("scoring") if payload.get("scoring") is not None else req.get("scoring", {})
                branch_body["task"] = {"train": train_rows, "holdout": holdout_rows}
                trial_cfg = (trial.get("config") if trial and isinstance(trial.get("config"), dict) else {}) or {}
                if loop == "rlvr-grpo":
                    branch_body["steps"] = int(payload.get("steps") or trial_cfg.get("steps") or req.get("steps", 6))
                    branch_body["group_size"] = int(payload.get("group_size") or trial_cfg.get("group_size") or req.get("group_size", 4))
                    branch_body["lr"] = float(payload.get("lr") or trial_cfg.get("lr") or req.get("lr", 5e-4))
                    if payload.get("lora_r") or trial_cfg.get("lora_r"):
                        branch_body["lora_r"] = int(payload.get("lora_r") or trial_cfg.get("lora_r"))
                else:
                    branch_body["epochs"] = int(payload.get("epochs") or trial_cfg.get("epochs") or req.get("epochs", 6))
                    branch_body["lr"] = float(payload.get("lr") or trial_cfg.get("lr") or req.get("lr", 4e-4))
                    if payload.get("lora_r") or trial_cfg.get("lora_r"):
                        branch_body["lora_r"] = int(payload.get("lora_r") or trial_cfg.get("lora_r"))

            status, new_job = self._submit_optimization(
                workspace_id,
                branch_body,
                wait=bool(payload.get("wait", False)),
                canvas_id=parent["canvas_id"],
                parent_job_id=parent["id"],
                parent_trial_id=resolved_tid,
                allow_inherited_baseline=True,
            )
        else:
            # Prompt loop branch
            inherited_art = (trial.get("artifact_snapshot") if trial else None) or (
                (res.get("winner") or res.get("candidate") or res.get("artifact")) if resolved_tid != 0 else None
            ) or req.get("artifact")
            if isinstance(payload.get("prompt"), str) and payload["prompt"].strip():
                artifact = {"type": "prompt", "text": payload["prompt"].strip()}
            else:
                artifact = dict(inherited_art) if isinstance(inherited_art, dict) else {"type": "prompt", "text": ""}
            train_rows = [dict(r) for r in ((req.get("task") or {}).get("train") or [])]
            holdout_rows = [dict(r) for r in ((req.get("task") or {}).get("holdout") or [])]
            seen_inputs = {str(r.get("input", "")).strip().casefold() for r in (*train_rows, *holdout_rows)}
            for ex in added_examples:
                if not isinstance(ex, dict):
                    continue
                inp = str(ex.get("input") or "").strip()
                exp = str(ex.get("expected", ex.get("target", "")) or "").strip()
                if inp and inp.casefold() not in seen_inputs and len(train_rows) < 60:
                    train_rows.append({"input": inp, "expected": exp})
                    seen_inputs.add(inp.casefold())
            branch_budget = dict(req.get("budget") or {"max_calls": 200, "max_cost_microusd": 250_000, "max_seconds": 180})
            if added_examples:
                min_calls = 2 * len(train_rows) + 2 * len(holdout_rows) + 4
                branch_budget["max_calls"] = max(int(branch_budget.get("max_calls", 0)), min_calls)
            branch_body = {
                "method": payload.get("optimizer") or payload.get("method") or req.get("method", "auto"),
                "artifact": artifact,
                "task": {"train": train_rows, "holdout": holdout_rows},
                "objective": payload.get("objective") or req.get("objective", "normalized"),
                "scoring": payload.get("scoring") if payload.get("scoring") is not None else req.get("scoring", {}),
                "max_trials": int(payload.get("max_trials") or req.get("max_trials", 3)),
                "budget": branch_budget,
                "seed": int(payload.get("seed", int(req.get("seed", 0)) + 1)),
            }
            if req.get("template"):
                branch_body["template"] = req["template"]
            if payload.get("goal") or req.get("goal"):
                branch_body["goal"] = str(payload.get("goal") or req.get("goal"))
            if steering_note:
                branch_body["steering_note"] = steering_note
            if payload.get("model") or req.get("model"):
                branch_body["model"] = payload.get("model") or req.get("model")
            if payload.get("proposer_model") or req.get("proposer_model"):
                branch_body["proposer_model"] = payload.get("proposer_model") or req.get("proposer_model")
            status, new_job = self._submit_optimization(
                workspace_id,
                branch_body,
                wait=bool(payload.get("wait", False)),
                canvas_id=parent["canvas_id"],
                parent_job_id=parent["id"],
                parent_trial_id=resolved_tid,
            )

        canvas = _build_canvas_payload(store.list_canvas_jobs(workspace_id, parent["canvas_id"]), self._base())
        return status, {"job": new_job, "canvas": canvas, "usage": store.usage(workspace_id)}

    def _run_rewrite_preview(self, workspace_id: str, payload: dict) -> dict:
        """Preview a plain-English AI plan/edit before spending GPU credits."""
        instruction = str(payload.get("instruction") or payload.get("steering_note") or "").strip()
        if not instruction or len(instruction) > 1000:
            raise ValueError("Provide a plain-English edit instruction (1 to 1,000 characters).")
        loop = str(payload.get("loop") or "autoresearch").strip()
        current_text = str(payload.get("current_code") or payload.get("current_prompt") or "")[:30_000]
        model = pick_proposer_model(self.server.models, requested=payload.get("proposer_model"))
        store = self.server.store

        if model.demo:
            bullets = [
                f"Apply your goal: {instruction}",
                "Keep the untouched unseen validation split identical for fair verification.",
                "Test the upgraded candidate on cloud GPU and promote it only if it beats the parent score.",
            ]
            return {
                "summary": f"Planned AI edit for {loop}: {instruction}",
                "bullets": bullets,
                "model": model.id,
                "usage": store.usage(workspace_id),
            }

        sys_prompt = (
            "You help beginners understand how their plain-English deep-learning instruction will be translated "
            "into a concrete upgrade in RSI Library. Reply with valid JSON only: "
            '{"summary": "one clear sentence in plain English", "bullets": ["2 to 4 concrete non-jargon changes"]}.'
        )
        user_msg = json.dumps({
            "loop": loop,
            "instruction": instruction,
            "current_snippet": current_text[:4000],
        }, ensure_ascii=False)
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
        model.check_input(msgs)
        cid = store.reserve_direct(workspace_id, model.reservation, "canvas_preview")
        try:
            reply = model.complete("canvas_preview", msgs, model.timeout_seconds, dispatch_id=cid)
        except Exception:
            store.settle_direct(cid, None)
            raise
        store.settle_direct(cid, reply.cost_microusd, provider_cost_microusd=reply.provider_cost_microusd)
        raw_text = (reply.text or "").strip()
        parsed = None
        try:
            parsed = json.loads(raw_text)
        except Exception:
            s, e = raw_text.find("{"), raw_text.rfind("}")
            if s != -1 and e > s:
                try:
                    parsed = json.loads(raw_text[s : e + 1])
                except Exception:
                    parsed = None
        summary = str((parsed or {}).get("summary") or f"Will update {loop} to: {instruction}")
        raw_bullets = (parsed or {}).get("bullets")
        bullets = [str(b).strip() for b in raw_bullets if str(b).strip()][:5] if isinstance(raw_bullets, list) else [instruction]
        return {
            "summary": summary,
            "bullets": bullets,
            "model": model.id,
            "usage": store.usage(workspace_id),
        }

    def _run_draft_tests(self, workspace_id: str, payload: dict) -> dict:
        requested_model = payload.get("proposer_model") or payload.get("model")
        model = pick_proposer_model(self.server.models, requested=requested_model)
        store = self.server.store

        def complete(stage: str, messages: list[dict[str, str]]) -> str:
            model.check_input(messages)
            charge_id = store.reserve_direct(workspace_id, model.reservation, stage)
            try:
                reply = model.complete(stage, messages, model.timeout_seconds, dispatch_id=charge_id)
            except Exception:
                store.settle_direct(charge_id, None)
                raise
            store.settle_direct(charge_id, reply.cost_microusd, provider_cost_microusd=reply.provider_cost_microusd)
            if reply.text is None:
                raise ProviderError("The model did not return drafted test cases.")
            return reply.text

        drafted = draft_tests(payload, complete)
        return {**drafted, "model": model.id, "usage": store.usage(workspace_id)}

    def _run_predict_model(self, workspace_id: str, job_id: str, payload: dict) -> dict:
        store = self.server.store
        job = store.get(workspace_id, job_id)
        if job is None:
            raise ValueError("Model run not found in this workspace.")
        if job.get("state") != "succeeded" or not isinstance(job.get("result"), dict):
            raise ValueError("This model is not finished yet. Wait until the run succeeds.")
        user_input = str(payload.get("input") or "").strip()
        if not user_input or len(user_input) > 4000:
            raise ValueError("Provide an input string between 1 and 4,000 characters.")
        compare_baseline = bool(payload.get("compare_baseline", True))
        req = job["request"]
        res = job["result"]

        # Case 1: Trained LoRA adapter hosted on Modal GPU
        ckpt = res.get("checkpoint_id")
        if ckpt:
            if not self.server.modal_client.enabled:
                raise ModalError("Modal GPU worker is not configured on this server.")
            gpu = str(payload.get("gpu") or req.get("gpu") or "L4").upper()
            base_model = str(res.get("base_model") or req.get("base_model") or "Qwen/Qwen2.5-0.5B-Instruct")
            system_prompt = str(req.get("system_prompt") or "Follow the user's instructions accurately.")
            reserve = self.server.modal_client.reservation_for_trial(gpu, 20)
            charge_id = store.reserve_direct(workspace_id, reserve, "predict_lora")
            try:
                out = self.server.modal_client.run(
                    "predict-lora",
                    {
                        "base_model": base_model,
                        "checkpoint_id": ckpt,
                        "system_prompt": system_prompt,
                        "input": user_input,
                        "compare_baseline": compare_baseline,
                        "max_new_tokens": max(8, min(256, int(payload.get("max_new_tokens", 96)))),
                    },
                    gpu=gpu,
                    timeout=120.0,
                )
            except Exception:
                store.settle_direct(charge_id, None)
                raise
            billed = min(reserve, int(out.get("gpu_billed_cost_microusd", 0)))
            provider = int(out.get("gpu_provider_cost_microusd", 0))
            store.settle_direct(charge_id, billed, provider_cost_microusd=provider)
            if not out.get("ok"):
                raise ModalError(str(out.get("error") or "Hosted LoRA prediction failed."))
            return {
                "job_id": job_id,
                "kind": "lora",
                "base_model": base_model,
                "checkpoint_id": ckpt,
                "input": user_input,
                "baseline_output": out.get("baseline_output"),
                "trained_output": out.get("trained_output"),
                "gpu_name": out.get("gpu_name"),
                "gpu_seconds": out.get("gpu_seconds"),
                "billed_microusd": billed,
                "usage": store.usage(workspace_id),
            }

        # Case 2: Upgraded Prompt winner
        winner = res.get("winner") if isinstance(res.get("winner"), dict) else (res.get("artifact") if isinstance(res.get("artifact"), dict) else None)
        winner_text = winner.get("text") if winner else None
        if not isinstance(winner_text, str) or not winner_text.strip():
            raise ValueError("This run outputs downloadable code rather than a text/LoRA model endpoint.")
        route = req.get("_routing") or {}
        model = self.server.models.get(route.get("model") or "") or pick_proposer_model(self.server.models)
        orig_text = str((req.get("artifact") or {}).get("text") or winner_text)

        def call_prompt(sys_text: str, stage: str) -> tuple[str, int]:
            msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": user_input}]
            model.check_input(msgs)
            cid = store.reserve_direct(workspace_id, model.reservation, stage)
            try:
                reply = model.complete(stage, msgs, model.timeout_seconds, dispatch_id=cid)
            except Exception:
                store.settle_direct(cid, None)
                raise
            store.settle_direct(cid, reply.cost_microusd, provider_cost_microusd=reply.provider_cost_microusd)
            return (reply.text or "").strip(), reply.cost_microusd

        trained_out, billed_a = call_prompt(winner_text, "predict_prompt")
        base_out, billed_b = call_prompt(orig_text, "predict_prompt_base") if compare_baseline else (None, 0)
        return {
            "job_id": job_id,
            "kind": "prompt",
            "model": model.id,
            "input": user_input,
            "baseline_output": base_out,
            "trained_output": trained_out,
            "billed_microusd": billed_a + billed_b,
            "usage": store.usage(workspace_id),
        }

    def _run_agent_gpu_trial(self, workspace_id: str, payload: dict) -> dict:
        """Execute a single verifiable GPU trial proposed directly by a coding agent (MCP / REST)."""
        if not self.server.modal_client.enabled:
            raise ModalError("Modal GPU runner is not configured on this server yet (set RSI_MODAL_BASE_URL and RSI_MODAL_SHARED_SECRET).")
        if not isinstance(payload, dict):
            raise InvalidInput("Request must be a JSON object.")

        store = self.server.store
        base = self._base()
        existing_job_id = payload.get("job_id")
        if existing_job_id is not None and not isinstance(existing_job_id, str):
            raise InvalidInput("job_id must be a string.")
        existing_job = store.get(workspace_id, existing_job_id) if existing_job_id else None
        if existing_job_id and existing_job is None:
            raise InvalidInput("Experiment job_id was not found in this workspace.")

        prev_req = (existing_job.get("request") or {}) if existing_job else {}
        prev_res = (existing_job.get("result") or {}) if existing_job else {}
        prev_trials: list[dict] = list(prev_res.get("trials") or []) if isinstance(prev_res.get("trials"), list) else []

        raw_loop = payload.get("loop") or prev_req.get("loop")
        if not raw_loop:
            raw_loop = "kernel-evolve" if ("reference_code" in payload or "candidate_code" in payload) else "autoresearch"
        if raw_loop not in ("autoresearch", "kernel-evolve"):
            raise InvalidInput("run_gpu_trial supports loop='autoresearch' or loop='kernel-evolve'.")
        loop = str(raw_loop)

        gpu = get_gpu_tier(payload.get("gpu") or prev_req.get("gpu") or "L4").id
        hypothesis = str(payload.get("hypothesis") or "").strip()[:500]
        goal = str(payload.get("goal") or prev_req.get("goal") or "").strip()[:2000]
        target_score = payload.get("target_score", prev_req.get("target_score"))
        if target_score is not None:
            if isinstance(target_score, bool) or not isinstance(target_score, (int, float)) or not math.isfinite(target_score):
                raise InvalidInput("target_score must be a finite number.")
            target_score = float(target_score)

        raw_parent_tid = payload.get("parent_trial_id")
        if raw_parent_tid is not None:
            if isinstance(raw_parent_tid, bool) or not isinstance(raw_parent_tid, int) or raw_parent_tid < 0:
                raise InvalidInput("parent_trial_id must be a non-negative integer.")
            if not any(t.get("id") == raw_parent_tid for t in prev_trials):
                raise InvalidInput(f"parent_trial_id {raw_parent_tid} does not exist on job {existing_job_id}.")
            parent_trial_id: int | None = raw_parent_tid
        else:
            parent_trial_id = prev_res.get("best_trial_id") if prev_trials else None
            if parent_trial_id is None and prev_trials:
                parent_trial_id = prev_trials[-1].get("id")

        parent_trial = next((t for t in prev_trials if t.get("id") == parent_trial_id), None)

        if loop == "autoresearch":
            code = str(payload.get("code") or "")
            if not code.strip() or len(code.encode("utf-8")) > 40_000:
                raise InvalidInput("code must be 1 to 40,000 bytes for autoresearch.")
            time_budget_sec = int(payload.get("time_budget_sec", prev_req.get("time_budget_sec", 20)))
            if not 8 <= time_budget_sec <= 180:
                raise InvalidInput("time_budget_sec must be between 8 and 180 seconds.")
            seed = int(payload.get("seed", prev_req.get("seed", 42)))
            modal_payload = {"code": code, "time_budget_sec": time_budget_sec, "seed": seed}
            reserve = self.server.modal_client.reservation_for_trial(gpu, max(45, time_budget_sec + 35))
            modal_timeout = max(120.0, float(time_budget_sec) + 80.0)
            req_record = {
                "kind": "dl",
                "agent_driven": True,
                "method": "autoresearch",
                "loop": "autoresearch",
                "gpu": gpu,
                "goal": goal or "Agent-driven GPU optimization via run_gpu_trial",
                "target_score": target_score,
                "time_budget_sec": time_budget_sec,
                "seed": seed,
                "code": code,
                "budget": {"max_calls": 500, "max_cost_microusd": 100_000_000, "max_seconds": 86_400},
                "artifact": {"type": "autoresearch"},
            }
            filename = "train.py"
            metric_name = "val_loss"
            direction = "lower"
        else:
            ref_code = str(payload.get("reference_code") or prev_req.get("reference_code") or "")
            cand_code = str(payload.get("candidate_code") or payload.get("code") or "")
            if "def reference_op" not in ref_code:
                raise InvalidInput("reference_code must define reference_op(x).")
            if "def candidate_op" not in cand_code:
                raise InvalidInput("candidate_code (or code) must define candidate_op(x).")
            if len(ref_code.encode("utf-8")) > 40_000 or len(cand_code.encode("utf-8")) > 40_000:
                raise InvalidInput("reference_code and candidate_code must be <= 40,000 bytes.")
            shapes = payload.get("shapes") or prev_req.get("shapes") or [[256, 1024], [1024, 2048], [2048, 4096]]
            dtype = str(payload.get("dtype") or prev_req.get("dtype") or "float16")
            if dtype not in ("float16", "bfloat16", "float32"):
                raise InvalidInput("dtype must be float16, bfloat16, or float32.")
            modal_payload = {
                "reference_code": ref_code,
                "candidate_code": cand_code,
                "shapes": shapes,
                "dtype": dtype,
            }
            reserve = self.server.modal_client.reservation_for_trial(gpu, 45)
            modal_timeout = 120.0
            req_record = {
                "kind": "dl",
                "agent_driven": True,
                "method": "kernel-evolve",
                "loop": "kernel-evolve",
                "gpu": gpu,
                "goal": goal or "Agent-driven GPU kernel optimization via run_gpu_trial",
                "target_score": target_score,
                "reference_code": ref_code,
                "candidate_code": cand_code,
                "shapes": shapes,
                "dtype": dtype,
                "budget": {"max_calls": 500, "max_cost_microusd": 100_000_000, "max_seconds": 86_400},
                "artifact": {"type": "kernel-evolve"},
            }
            code = cand_code
            filename = "kernel.py"
            metric_name = "speedup"
            direction = "higher"

        trial_id = len(prev_trials)
        job_row, dispatch_id = store.reserve_agent_trial(
            workspace_id,
            existing_job_id,
            req_record,
            reserve,
            f"agent_trial_{trial_id}:{loop}",
        )
        job_id = job_row["id"]

        try:
            out = self.server.modal_client.run(loop, modal_payload, gpu=gpu, timeout=modal_timeout)
        except Exception:
            store.settle_agent_trial(workspace_id, job_id, dispatch_id, None)
            raise

        billed = min(reserve, int(out.get("gpu_billed_cost_microusd", 0)))
        provider = int(out.get("gpu_provider_cost_microusd", 0))
        gpu_sec = float(out.get("gpu_seconds") or 0.0)
        gpu_name = str(out.get("gpu_name") or prev_res.get("gpu_name") or gpu)
        prev_gpu_total = float(prev_res.get("gpu_seconds_total") or 0.0)
        gpu_seconds_total = round(prev_gpu_total + gpu_sec, 2)

        parent_code = (parent_trial.get("code_snapshot") if parent_trial else None) or ""
        diff_from_parent = _code_diff(parent_code, code, filename) if parent_code else ""
        default_hyp = "Baseline trial" if trial_id == 0 else f"Agent trial #{trial_id}"
        hyp_text = hypothesis or default_hyp
        tags = ["Baseline"] if trial_id == 0 else _extract_change_tags(loop, hyp_text, diff_from_parent)

        prev_best_metric = prev_res.get("candidate_metric")
        prev_best_tid = prev_res.get("best_trial_id")
        prev_baseline = prev_res.get("baseline_metric")
        baseline_code = (prev_trials[0].get("code_snapshot") if prev_trials else None) or code
        prev_winner_code = prev_res.get("winner_code") or baseline_code

        ok = bool(out.get("ok"))
        metric_val: float | None = None
        kept = False
        if ok:
            raw_metric = out.get("val_loss") if loop == "autoresearch" else out.get("speedup")
            if isinstance(raw_metric, (int, float)) and math.isfinite(float(raw_metric)):
                metric_val = float(raw_metric)
            else:
                ok = False
                out = {**out, "ok": False, "error": f"GPU runner returned no finite {metric_name}."}

        if ok and metric_val is not None:
            if prev_best_metric is None:
                kept = True
                best_metric = metric_val
                best_trial_id = trial_id
                winner_code = code
            elif direction == "lower":
                kept = metric_val < float(prev_best_metric) - 1e-12
                best_metric = metric_val if kept else float(prev_best_metric)
                best_trial_id = trial_id if kept else prev_best_tid
                winner_code = code if kept else prev_winner_code
            else:
                kept = metric_val > float(prev_best_metric) + 1e-6
                best_metric = metric_val if kept else float(prev_best_metric)
                best_trial_id = trial_id if kept else prev_best_tid
                winner_code = code if kept else prev_winner_code
            baseline_metric = metric_val if prev_baseline is None else float(prev_baseline)
            trial_entry: dict = {
                "id": trial_id,
                "parent_trial_id": parent_trial_id,
                "status": "kept" if kept else "discarded",
                "metric": metric_val,
                "hypothesis": hyp_text,
                "plain_summary": _plain_summary(loop, hyp_text),
                "change_tags": tags,
                "gpu_seconds": round(gpu_sec, 3),
                "logs": str(out.get("logs") or "")[-4000:],
                "diff": diff_from_parent[:6000],
                "code_snapshot": code,
            }
            if loop == "autoresearch":
                trial_entry["val_loss"] = metric_val
                if out.get("steps") is not None:
                    trial_entry["steps"] = out.get("steps")
                if out.get("params") is not None:
                    trial_entry["params"] = out.get("params")
            else:
                trial_entry["speedup"] = metric_val
                trial_entry["baseline_ms"] = out.get("baseline_ms")
                trial_entry["candidate_ms"] = out.get("candidate_ms")
                trial_entry["max_abs_diff"] = out.get("max_abs_diff")
        else:
            best_metric = prev_best_metric
            best_trial_id = prev_best_tid
            winner_code = prev_winner_code
            baseline_metric = prev_baseline
            err_msg = str(out.get("error") or "GPU trial failed")[:600]
            trial_entry = {
                "id": trial_id,
                "parent_trial_id": parent_trial_id,
                "status": "failed",
                "metric": None,
                "hypothesis": hyp_text,
                "plain_summary": _plain_summary(loop, hyp_text, status="failed", error=err_msg),
                "change_tags": tags,
                "gpu_seconds": round(gpu_sec, 3),
                "error": err_msg,
                "logs": str(out.get("logs") or "")[-4000:],
                "diff": diff_from_parent[:6000],
                "code_snapshot": code,
            }

        trials = [*prev_trials, trial_entry]
        if baseline_metric is not None and best_metric is not None:
            if direction == "lower":
                accepted = best_metric < baseline_metric - 1e-12
                gain_pct = ((baseline_metric - best_metric) / max(abs(baseline_metric), 1e-12)) * 100.0
                target_reached = target_score is not None and best_metric <= target_score
                note = (
                    f"Agent-driven {loop} improved {metric_name} from {baseline_metric:.8g} to {best_metric:.8g} "
                    f"({gain_pct:.3f}% reduction) across {len(trials)} GPU trial(s) on {gpu_name}."
                    if accepted
                    else f"Recorded {len(trials)} GPU trial(s) on {gpu_name}; best {metric_name} is {best_metric:.8g}."
                )
            else:
                accepted = best_metric > baseline_metric + 1e-6
                gain_pct = ((best_metric - baseline_metric) / max(abs(baseline_metric), 1e-9)) * 100.0
                target_reached = target_score is not None and best_metric >= target_score
                note = (
                    f"Agent-driven {loop} improved speedup from {baseline_metric:.2f}x to {best_metric:.2f}x "
                    f"across {len(trials)} verified GPU trial(s) on {gpu_name}."
                    if accepted
                    else f"Recorded {len(trials)} GPU trial(s) on {gpu_name}; best speedup is {best_metric:.2f}x."
                )
        else:
            accepted = False
            gain_pct = 0.0
            target_reached = False
            note = f"No successful GPU trial recorded yet on {gpu_name}."

        updated_result: dict = {
            "kind": "dl",
            "agent_driven": True,
            "method": loop,
            "metric_name": metric_name,
            "direction": direction,
            "gpu_tier": gpu,
            "gpu_name": gpu_name,
            "gpu_seconds_total": gpu_seconds_total,
            "baseline_metric": baseline_metric,
            "candidate_metric": best_metric,
            "improvement_pct": round(gain_pct, 4),
            "target_score": target_score,
            "target_reached": target_reached,
            "accepted": accepted,
            "best_trial_id": best_trial_id,
            "evidence": {"verdict": "improved" if accepted else "not_improved", "note": note},
            "winner_code": winner_code,
            "download_filename": filename,
            "code_diff": _code_diff(baseline_code, winner_code, filename),
            "trials": trials,
        }
        updated_progress = {
            "stage": f"agent_trial_{trial_id}",
            "trials": len(trials),
            "planned_trials": len(trials),
            "baseline_metric": baseline_metric,
            "best_metric": best_metric,
            "direction": direction,
            "gpu_seconds": gpu_seconds_total,
            "trace": [_trace_entry(t) for t in trials],
        }
        updated_job = store.settle_agent_trial(
            workspace_id,
            job_id,
            dispatch_id,
            billed,
            provider_cost_microusd=provider,
            result=updated_result,
            progress=updated_progress,
        )
        job_view = _with_links(updated_job, base)
        canvas = _build_canvas_payload(store.list_canvas_jobs(workspace_id, updated_job["canvas_id"]), base)
        return {
            "ok": ok,
            "kept": kept,
            "job_id": job_id,
            "canvas_id": updated_job["canvas_id"],
            "share_url": job_view.get("share_url"),
            "download_url": job_view.get("download_url"),
            "trial": trial_entry,
            "best_metric": best_metric,
            "baseline_metric": baseline_metric,
            "best_trial_id": best_trial_id,
            "gpu_name": gpu_name,
            "gpu_seconds": round(gpu_sec, 3),
            "billed_microusd": billed,
            "job": job_view,
            "canvas": canvas,
            "usage": store.usage(workspace_id),
        }

    def _create_checkout(self, workspace_id: str, pack_id: object) -> dict:
        pack = get_pack(pack_id)
        base = self._base()
        if self.server.billing.enabled:
            info = self.server.store.workspace_info(workspace_id) or {}
            session = self.server.billing.create_checkout(
                workspace_id,
                pack,
                success_url=f"{base}/?billing=success&pack={pack.id}",
                cancel_url=f"{base}/?billing=cancelled",
                customer_email=info.get("email"),
            )
            return {**session, "mode": "stripe"}
        if self.server.mode == "demo":
            demo_session = "cs_demo_" + secrets.token_hex(12)
            recorded = self.server.store.record_payment(
                demo_session, workspace_id, pack.id, pack.amount_cents, pack.credit_microusd,
            )
            return {
                "session_id": demo_session,
                "checkout_url": f"{base}/?billing=demo_credited&pack={pack.id}",
                "pack": pack.public(),
                "mode": "demo",
                "credited": True,
                "usage": recorded["usage"],
            }
        raise BillingError("Stripe checkout is not configured yet on this server. Set STRIPE_SECRET_KEY to enable live payments.")

    def _dispatch_mcp_tool(self, name: str, arguments: dict) -> dict:
        base = self._base()
        store = self.server.store
        token = self._bearer_token() or (arguments.get("api_key") if isinstance(arguments.get("api_key"), str) else None)
        identity = store.authenticate(token) if token else None

        if name == "get_catalog":
            payload = self._public_catalog_payload()
            if identity is not None:
                payload["workspace_id"] = identity["workspace_id"]
                payload["usage"] = store.usage(identity["workspace_id"])
            return payload

        if name == "get_evolution":
            return meta_rsi.public_evolution(store)

        if name == "create_free_key":
            if not self.server.signup_limit.allow(self._client()):
                return {"_is_error": True, "error": "Too many signups from this network. Try again later."}
            created = store.signup_workspace(
                email=arguments.get("email"),
                name=arguments.get("name"),
                free_trial_microusd=self.server.free_trial_microusd,
            )
            return {
                "workspace_id": created["workspace_id"],
                "api_key": created["api_key"],
                "balance_usd": created["usage"]["remaining_microusd"] / 1_000_000,
                "modal_enabled": self.server.modal_client.enabled,
                "mode": self.server.mode,
                "mcp_url": f"{base}/mcp",
                "credit_packs": public_packs(),
            }

        if identity is None:
            return {
                "_is_error": True,
                "error": "No valid API key provided. Call create_free_key first or send Authorization: Bearer rsi_...",
            }
        workspace_id = identity["workspace_id"]

        if name == "get_run":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ValueError("Provide the job_id returned by launch_dl_loop or optimize_prompt.")
            job = store.get(workspace_id, job_id)
            if job is None:
                raise ValueError("Unknown job_id for this workspace.")
            return {**_with_links(job, base), "workspace_usage": store.usage(workspace_id)}

        if identity["role"] != "write":
            raise ValueError("A write API key is required for this tool.")

        if name == "run_gpu_trial":
            clean = {k: v for k, v in arguments.items() if k != "api_key"}
            try:
                out = self._run_agent_gpu_trial(workspace_id, clean)
                # Strip heavy full job/canvas duplicates in MCP text response while keeping every link & metric
                return {
                    "ok": out["ok"],
                    "kept": out["kept"],
                    "job_id": out["job_id"],
                    "canvas_id": out["canvas_id"],
                    "share_url": out["share_url"],
                    "download_url": out["download_url"],
                    "baseline_metric": out["baseline_metric"],
                    "best_metric": out["best_metric"],
                    "best_trial_id": out["best_trial_id"],
                    "gpu_name": out["gpu_name"],
                    "gpu_seconds": out["gpu_seconds"],
                    "billed_microusd": out["billed_microusd"],
                    "trial": {k: v for k, v in out["trial"].items() if k != "code_snapshot"},
                    "workspace_usage": out["usage"],
                }
            except BudgetExceeded as exc:
                return {
                    "_is_error": True,
                    "error": str(exc),
                    "usage": store.usage(workspace_id),
                    "action": "Call buy_credits(pack='starter') to generate a Stripe Checkout link and top up.",
                    "credit_packs": public_packs(),
                }

        if name == "draft_tests":
            clean = {k: v for k, v in arguments.items() if k != "api_key"}
            return self._run_draft_tests(workspace_id, clean)

        if name in ("launch_dl_loop", "optimize_prompt"):
            clean = {k: v for k, v in arguments.items() if k != "api_key"}
            default_wait = False if name == "launch_dl_loop" else True
            wait = bool(clean.pop("wait", default_wait))
            try:
                _, result = self._submit_optimization(workspace_id, clean, wait=wait)
                return {**result, "workspace_usage": store.usage(workspace_id)}
            except BudgetExceeded as exc:
                return {
                    "_is_error": True,
                    "error": str(exc),
                    "usage": store.usage(workspace_id),
                    "action": "Call buy_credits(pack='starter') to generate a Stripe Checkout link and top up.",
                    "credit_packs": public_packs(),
                }

        if name == "buy_credits":
            return self._create_checkout(workspace_id, arguments.get("pack"))

        if name == "predict_model":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ValueError("Provide the job_id of a completed LoRA or prompt run.")
            return self._run_predict_model(workspace_id, job_id, arguments)

        if name == "get_canvas":
            canvas_id = arguments.get("canvas_id") or arguments.get("job_id")
            if not isinstance(canvas_id, str):
                raise ValueError("Provide a canvas_id or job_id.")
            jobs = store.list_canvas_jobs(workspace_id, canvas_id)
            if not jobs:
                raise ValueError("Unknown canvas_id for this workspace.")
            return {**_build_canvas_payload(jobs, base), "workspace_usage": store.usage(workspace_id)}

        if name == "steer_run":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ValueError("Provide the active job_id to steer.")
            updated = store.enqueue_steering(
                workspace_id,
                job_id,
                text=str(arguments.get("instruction") or arguments.get("steering_note") or ""),
                added_examples=arguments.get("added_examples"),
            )
            return {**_with_links(updated, base), "workspace_usage": store.usage(workspace_id)}

        if name == "branch_run":
            job_id = arguments.get("job_id")
            if not isinstance(job_id, str):
                raise ValueError("Provide the parent job_id to branch from.")
            clean = {k: v for k, v in arguments.items() if k not in ("api_key", "job_id")}
            _, out = self._branch_job(workspace_id, job_id, clean)
            return {**out, "workspace_usage": store.usage(workspace_id)}

        raise ValueError(f"Unknown tool: {name}")

    def _dispatch(self, *, write: bool) -> None:
        url = urlsplit(self.path)
        path = url.path
        store = self.server.store

        if not write and path in _ASSETS:
            self._asset(*_ASSETS[path])
            return
        if not write and _SHARE_PAGE_PATH.fullmatch(path):
            self._asset("index.html", "text/html", noindex=True)
            return
        if not write and path in _GUIDE_PATHS:
            self._write(200, mcp.agent_guide(self._base()).encode(), "text/markdown")
            return
        if not write and path == "/robots.txt":
            self._write(200, f"User-agent: *\nAllow: /\n\nSitemap: {self._base()}/sitemap.xml\n".encode(), "text/plain", cache="public, max-age=86400")
            return
        if not write and path == "/sitemap.xml":
            urls = "".join(f"<url><loc>{self._base()}{page}</loc></url>" for page in ("/", "/llms.txt"))
            body = f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>\n'
            self._write(200, body.encode(), "application/xml", cache="public, max-age=86400")
            return
        if not write and path == "/health/live":
            self._json(200, {"status": "alive"})
            return
        if not write and path == "/health/ready":
            ready = bool(self.server.models) and store.worker_ready()
            self._json(200 if ready else 503, {"status": "ready" if ready else "unavailable", "modal_enabled": self.server.modal_client.enabled})
            return
        if not write and path in ("/public/info", "/v1/public/catalog"):
            self._json(200, self._public_catalog_payload())
            return
        if not write and path == "/public/evolution":
            self._json(200, meta_rsi.public_evolution(store))
            return

        if path == "/mcp":
            if not write:
                self.send_response(405)
                self.send_header("Allow", "POST, OPTIONS")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if not self.server.mcp_limit.allow(self._client()):
                self._error(429, "Too many MCP requests from this network. Wait a moment and retry.")
                return
            reply = mcp.handle(self._raw_json(), self._dispatch_mcp_tool)
            if reply is None:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._json(200, reply)
            return

        if write and path == "/webhooks/stripe":
            raw = self._raw_bytes(_MAX_WEBHOOK_BODY)
            sig = self.headers.get("Stripe-Signature", "")
            event = self.server.billing.verify_webhook(raw, sig)
            payment = parse_completed_checkout(event)
            if payment is None:
                self._json(200, {"received": True, "ignored": True})
                return
            recorded = store.record_payment(
                payment["stripe_session_id"],
                payment["workspace_id"],
                payment["pack_id"],
                payment["amount_cents"],
                payment["credit_microusd"],
            )
            self._json(200, {"received": True, "recorded": recorded["recorded"], "payment_id": recorded["payment"]["id"]})
            return

        if write and path == "/v1/signup":
            if not self.server.signup_limit.allow(self._client()):
                self._error(429, "Too many signups from this network. Wait a while and try again.")
                return
            payload = self._body(_MAX_SIGNUP_BODY)
            if payload.keys() - {"email", "name", "website"}:
                raise ValueError("Send optional email and name.")
            if payload.get("website"):
                raise ValueError("Automated signup blocked.")
            created = store.signup_workspace(
                email=payload.get("email"),
                name=payload.get("name"),
                free_trial_microusd=self.server.free_trial_microusd,
            )
            self._json(201, {
                **created,
                "mode": self.server.mode,
                "modal_enabled": self.server.modal_client.enabled,
                "mcp_url": f"{self._base()}/mcp",
                "credit_packs": public_packs(),
            })
            return

        share_match = _SHARE_API_PATH.fullmatch(path)
        if not write and share_match:
            shared = store.get_shared(share_match[1])
            if shared is None:
                self._error(404, "Shared run not found.")
                return
            if share_match[2] == "/artifact":
                self._serve_artifact(shared.get("result"))
                return
            res = shared.get("result")
            if isinstance(res, dict) and (res.get("checkpoint_id") or res.get("winner_code")):
                shared["download_url"] = f"{self._base()}/v1/share/{share_match[1]}/artifact"
            canvas_jobs = shared.get("canvas_jobs") or [shared]
            for cj in canvas_jobs:
                cres = cj.get("result")
                if isinstance(cres, dict) and (cres.get("checkpoint_id") or cres.get("winner_code")) and cj.get("share_id"):
                    cj["share_download_url"] = f"{self._base()}/v1/share/{cj['share_id']}/artifact"
            shared["canvas"] = _build_canvas_payload(canvas_jobs, self._base(), shared=True)
            self._json(200, shared, noindex=True)
            return

        if not path.startswith("/v1/"):
            if not write and self._wants_page():
                self._asset("404.html", "text/html", status=404)
            else:
                self._error(404, "Route not found. GET /llms.txt describes the API and MCP server.")
            return

        identity = self._identity(write)
        if identity is None:
            return
        workspace = identity["workspace_id"]

        if path == "/v1/operator/usage" and not write:
            if not self._operator(identity) or identity["role"] != "write":
                self._error(403, "Operator access requires the owner write key.")
                return
            self._json(200, {"usage": store.site_usage()})
            return

        if path == "/v1/operator/evolve" and write:
            if not self._operator(identity) or identity["role"] != "write":
                self._error(403, "Operator access requires the owner write key.")
                return
            payload = self._body(_MAX_SIGNUP_BODY) if self.headers.get("Content-Length") else {}
            try:
                out = meta_rsi.evolve_platform(
                    store,
                    self.server.modal_client,
                    gpu=str(payload.get("gpu") or "L4").upper(),
                    base_model=str(payload.get("base_model") or meta_rsi.META_PROPOSER_BASE_MODEL),
                    force=bool(payload.get("force", True)),
                    epochs=max(1, min(12, int(payload.get("epochs", 6)))),
                )
            except RuntimeError as exc:
                raise ModalError(str(exc)) from exc
            self._json(200, out)
            return

        if not write and path == "/v1/catalog":
            self._json(200, {
                **identity,
                "operator": self._operator(identity),
                "usage": store.usage(workspace),
                **self._public_catalog_payload(),
            })
            return

        if not write and path == "/v1/usage":
            self._json(200, {"usage": store.usage(workspace)})
            return

        if not write and path == "/v1/billing":
            self._json(200, {
                "workspace_id": workspace,
                "usage": store.usage(workspace),
                "packs": public_packs(),
                "payments": store.payments(workspace),
                "stripe_enabled": self.server.billing.enabled,
                "mode": self.server.mode,
            })
            return

        if write and path == "/v1/billing/checkout":
            payload = self._body(_MAX_SIGNUP_BODY)
            if payload.keys() - {"pack"}:
                raise ValueError("Send pack: starter, builder, or team.")
            self._json(200, self._create_checkout(workspace, payload.get("pack")))
            return

        if write and path == "/v1/gpu/trial":
            self._json(200, self._run_agent_gpu_trial(workspace, self._body()))
            return

        if write and path == "/v1/draft-tests":
            self._json(200, self._run_draft_tests(workspace, self._body()))
            return

        if write and path == "/v1/canvas/rewrite-preview":
            self._json(200, self._run_rewrite_preview(workspace, self._body()))
            return

        canvas_match = _CANVAS_PATH.fullmatch(path)
        if not write and canvas_match:
            cid = canvas_match[1]
            jobs = store.list_canvas_jobs(workspace, cid)
            if not jobs:
                self._error(404, "Canvas not found.")
                return
            sig = "|".join(f"{j['id']}:{j['state']}:{j['updated_at']}:{len(j.get('steering_queue') or [])}" for j in jobs)
            etag = '"' + hashlib.sha256(sig.encode()).hexdigest()[:24] + '"'
            if etag in (self.headers.get("If-None-Match") or ""):
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                return
            payload = _build_canvas_payload(jobs, self._base())
            self._write(200, json.dumps(payload, allow_nan=False).encode(), "application/json", cache="no-cache", etag=etag)
            return

        pred_match = _MODEL_PREDICT_PATH.fullmatch(path)
        if write and pred_match:
            self._json(200, self._run_predict_model(workspace, pred_match[1], self._body()))
            return

        if not write and path == "/v1/jobs":
            query = parse_qs(url.query, max_num_fields=5)
            limit = int(query.get("limit", ["25"])[0])
            if not 1 <= limit <= 50:
                raise ValueError("Use a job list limit from 1 to 50.")
            base = self._base()
            self._json(200, {"jobs": [_summary(job, base) for job in store.list(workspace, limit=limit)]})
            return

        if write and path in ("/v1/jobs", "/v1/optimize"):
            keys = self.headers.get_all("Idempotency-Key", [])
            idem: str | None = None
            if len(keys) > 1:
                raise ValueError("Send at most one Idempotency-Key header.")
            if len(keys) == 1:
                if not _IDEMPOTENCY.fullmatch(keys[0]):
                    raise ValueError("Idempotency-Key must be 1 to 128 letters, digits, dots, dashes, or underscores.")
                idem = keys[0]
            wait = parse_qs(url.query, max_num_fields=4).get("wait", ["0"])[-1] in ("1", "true", "yes")
            status, job_view = self._submit_optimization(workspace, self._body(), idempotency_key=idem, wait=wait)
            self._json(status, job_view)
            return

        match = _JOB_PATH.fullmatch(path)
        if match:
            job_id, suffix = match[1], match[2]
            if suffix == "/artifact" and not write:
                job = store.get(workspace, job_id)
                if job is None:
                    self._error(404, "Job not found.")
                    return
                self._serve_artifact(job.get("result"))
                return
            if suffix == "/cancel" and write:
                job = store.cancel(workspace, job_id)
                if job is not None:
                    self._json(200, _with_links(job, self._base()))
                    return
            if suffix == "/steer" and write:
                payload = self._body()
                updated = store.enqueue_steering(
                    workspace,
                    job_id,
                    text=str(payload.get("instruction") or payload.get("steering_note") or payload.get("text") or ""),
                    added_examples=payload.get("added_examples"),
                )
                canvas = _build_canvas_payload(store.list_canvas_jobs(workspace, updated["canvas_id"]), self._base())
                self._json(200, {"job": _with_links(updated, self._base()), "canvas": canvas})
                return
            if suffix == "/branch" and write:
                status, out = self._branch_job(workspace, job_id, self._body())
                self._json(status, out)
                return
            if suffix is None and not write:
                job = store.get(workspace, job_id)
                if job is not None:
                    self._json(200, _with_links(job, self._base()))
                    return

        self._error(404, "Job or route not found.")
