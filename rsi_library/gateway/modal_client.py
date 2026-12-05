"""Zero-dependency HTTPS client for RSI Library's serverless Modal GPU worker."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class ModalError(RuntimeError):
    """A Modal GPU execution or artifact fetch failed."""


class _SameOrigin303Redirect(HTTPRedirectHandler):
    """Allow Modal's same-origin HTTP 303 long-poll redirects while blocking cross-origin redirects."""

    def __init__(self, base_url: str):
        parsed = urlsplit(base_url)
        self._scheme = parsed.scheme
        self._netloc = parsed.netloc

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code != 303:
            return None
        resolved = urljoin(req.full_url, newurl)
        target = urlsplit(resolved)
        if target.scheme != self._scheme or target.netloc != self._netloc:
            return None
        auth = req.get_header("Authorization")
        hdrs = {"Authorization": auth} if auth else {}
        return Request(resolved, headers=hdrs, method="GET")


@dataclass(frozen=True)
class GpuTier:
    id: str
    name: str
    vram_gb: int
    raw_microusd_per_second: int
    best_for: str

    def provider_cost(self, seconds: float) -> int:
        if seconds <= 0:
            return 0
        return int(math.ceil(seconds * self.raw_microusd_per_second))

    def billed_cost(self, seconds: float, multiplier: float = 3.0) -> int:
        return int(math.ceil(self.provider_cost(seconds) * multiplier))

    def public(self, multiplier: float = 3.0) -> dict:
        billed_per_sec = int(math.ceil(self.raw_microusd_per_second * multiplier))
        return {
            **asdict(self),
            "billed_microusd_per_second": billed_per_sec,
            "billed_usd_per_minute": round((billed_per_sec * 60) / 1_000_000, 4),
        }


GPU_TIERS: dict[str, GpuTier] = {
    "T4": GpuTier("T4", "NVIDIA T4", 16, 164, "Budget PyTorch & small model runs"),
    "L4": GpuTier("L4", "NVIDIA L4", 24, 222, "Fast default for Autoresearch, Triton kernels & 0.5B-1.5B LoRA"),
    "A10G": GpuTier("A10G", "NVIDIA A10G", 24, 306, "Higher throughput RLVR / GRPO & 3B LoRA fine-tuning"),
    "A100": GpuTier("A100", "NVIDIA A100", 80, 695, "Flagship GPU for heavy training, large batches & fast kernels"),
}


def get_gpu_tier(gpu_id: object) -> GpuTier:
    key = str(gpu_id or "L4").upper()
    if key not in GPU_TIERS:
        raise ValueError(f"Unsupported GPU tier {gpu_id!r}. Choose one of: {', '.join(GPU_TIERS)}.")
    return GPU_TIERS[key]


def public_gpu_tiers(multiplier: float = 3.0) -> list[dict]:
    return [tier.public(multiplier) for tier in GPU_TIERS.values()]


class ModalClient:
    """Invoke remote Modal GPU endpoints and download saved LoRA checkpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        shared_secret: str | None = None,
        *,
        billing_multiplier: float = 3.0,
        timeout: float = 420.0,
    ):
        self.base_url = (base_url or "").strip().rstrip("/")
        self.shared_secret = (shared_secret or "").strip()
        self.billing_multiplier = max(1.0, min(20.0, float(billing_multiplier)))
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "ModalClient":
        raw_mult = os.environ.get("RSI_GPU_BILLING_MULTIPLIER", os.environ.get("RSI_BILLING_MULTIPLIER", "3.0")).strip()
        try:
            mult = float(raw_mult) if raw_mult else 3.0
        except ValueError:
            mult = 3.0
        return cls(
            base_url=os.environ.get("RSI_MODAL_BASE_URL", ""),
            shared_secret=os.environ.get("RSI_MODAL_SHARED_SECRET", ""),
            billing_multiplier=mult,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.shared_secret)

    def reservation_for_trial(self, gpu_id: str, max_seconds: int) -> int:
        tier = get_gpu_tier(gpu_id)
        return tier.billed_cost(max(10, int(max_seconds)), self.billing_multiplier)

    def run(self, kind: str, payload: dict, *, gpu: str = "L4", timeout: float | None = None) -> dict:
        if not self.enabled:
            raise ModalError("Modal GPU worker is not configured on this server (set RSI_MODAL_BASE_URL and RSI_MODAL_SHARED_SECRET).")
        tier = get_gpu_tier(gpu)
        body = json.dumps({**payload, "gpu": tier.id}, allow_nan=False).encode("utf-8")
        request = Request(
            f"{self.base_url}/run/{kind}",
            data=body,
            headers={
                "Authorization": f"Bearer {self.shared_secret}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        opener = build_opener(ProxyHandler({}), _SameOrigin303Redirect(self.base_url))
        try:
            with opener.open(request, timeout=timeout or self.timeout) as response:
                data = json.loads(response.read(4_000_000))
        except HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read(65_536)).get("detail", "")
            except Exception:
                pass
            raise ModalError(detail or f"Modal GPU endpoint returned HTTP {exc.code}.") from None
        except (URLError, OSError, ValueError) as exc:
            raise ModalError(f"Could not reach Modal GPU worker: {exc}") from exc
        if not isinstance(data, dict):
            raise ModalError("Modal GPU worker returned an invalid response.")
        gpu_sec = float(data.get("gpu_seconds") or 0.0)
        provider_cost = tier.provider_cost(gpu_sec)
        billed_cost = tier.billed_cost(gpu_sec, self.billing_multiplier)
        return {
            **data,
            "gpu_tier": tier.id,
            "gpu_seconds": round(gpu_sec, 3),
            "gpu_provider_cost_microusd": provider_cost,
            "gpu_billed_cost_microusd": billed_cost,
        }

    def download_artifact(self, checkpoint_id: str) -> tuple[bytes, str]:
        if not self.enabled:
            raise ModalError("Modal GPU worker is not configured.")
        request = Request(
            f"{self.base_url}/artifacts/{checkpoint_id}",
            headers={"Authorization": f"Bearer {self.shared_secret}"},
            method="GET",
        )
        opener = build_opener(ProxyHandler({}), _SameOrigin303Redirect(self.base_url))
        try:
            with opener.open(request, timeout=60.0) as response:
                data = response.read(250_000_000)
        except HTTPError as exc:
            raise ModalError(f"Could not download checkpoint {checkpoint_id} (HTTP {exc.code}).") from None
        except (URLError, OSError) as exc:
            raise ModalError(f"Checkpoint download failed: {exc}") from exc
        return data, f"{checkpoint_id}.zip"
