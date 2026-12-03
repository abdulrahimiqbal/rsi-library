"""Unified HTTP API, Streamable HTTP MCP endpoint, Modal GPU artifact proxy, and Stripe webhook server."""

from __future__ import annotations

import hashlib
import json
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
from .dl_loops import BASE_LLM_MODELS, DL_LOOP_IDS, dl_catalog, validate_dl_request
from .gallery import gallery_catalog, get_gallery_model
from .methods import draft_tests, evidence_policy, objectives as method_objectives, validate_request
from .modal_client import ModalClient, ModalError, public_gpu_tiers
from .providers import Model, ProviderError
from .routing import Adapter, choose, pick_proposer_model
from .store import BudgetExceeded, Conflict, InvalidInput, Store, StoreError


_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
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
_JOB_PATH = re.compile(r"/v1/(?:jobs|runs)/(job_[a-f0-9]{32})(/cancel|/artifact)?")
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
    if (
        job.get("state") == "succeeded"
        and isinstance(res, dict)
        and (res.get("checkpoint_id") or (isinstance(res.get("winner"), dict) and res["winner"].get("text")) or res.get("has_predict"))
    ):
        out["predict_url"] = f"{base}/v1/models/{job['id']}/predict"
    return out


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
        if isinstance(result.get("winner"), dict) and result["winner"].get("text"):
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

    def _submit_optimization(self, workspace_id: str, raw_payload: dict, *, idempotency_key: str | None = None, wait: bool = False) -> tuple[int, dict]:
        body = dict(raw_payload)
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
            submitted = store.submit(workspace_id, request, idempotency_key)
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
            submitted = store.submit(workspace_id, request, idempotency_key)

        if wait:
            submitted = self._wait_for_job(workspace_id, submitted["id"])
            status = 200 if submitted.get("state") in ("succeeded", "failed", "cancelled") else 202
            return status, _with_links(submitted, base)
        return 202, _with_links(submitted, base)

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
        winner = res.get("winner") if isinstance(res.get("winner"), dict) else None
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

        if write and path == "/v1/draft-tests":
            self._json(200, self._run_draft_tests(workspace, self._body()))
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
            if suffix is None and not write:
                job = store.get(workspace, job_id)
                if job is not None:
                    self._json(200, _with_links(job, self._base()))
                    return

        self._error(404, "Job or route not found.")
