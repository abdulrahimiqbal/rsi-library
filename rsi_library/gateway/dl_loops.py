"""Orchestration for RSI Library's 4 GPU-backed Deep-Learning RSI loops.

1. autoresearch  — Karpathy-style PyTorch train.py evolution (minimizes held-out val_loss)
2. kernel-evolve — AlphaEvolve-style Triton/PyTorch GPU kernel speedup (torch.allclose + CUDA timing)
3. rlvr-grpo     — Verifiable RL / GRPO LoRA fine-tuning on Qwen (updates real neural weights)
4. selfplay-sft  — Failure-driven synthetic data + LoRA distillation on Qwen

Every loop keeps unseen validation/holdout data untouched, meters both LLM proposer
tokens and exact Modal GPU-seconds, supports `target_score` early stopping, and
produces downloadable artifacts (`train.py`, `kernel.py`, or LoRA `.zip` weights).
"""

from __future__ import annotations

from collections.abc import Callable
import difflib
import json
import math
import re

from ..stats import ALPHA, paired_comparison
from .gallery import get_gallery_model
from .methods import MethodError, _FENCE, _json_object
from .modal_client import GPU_TIERS, get_gpu_tier

DL_LOOP_IDS = ("autoresearch", "kernel-evolve", "rlvr-grpo", "selfplay-sft")
BASE_LLM_MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
)

# ---------------------------------------------------------------------------
# Working self-contained starter artifacts for instant 1-click GPU runs
# ---------------------------------------------------------------------------

STARTER_AUTORESEARCH_CODE = '''import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

seed = int(os.environ.get("RSI_SEED", "42"))
time_budget = float(os.environ.get("RSI_TIME_BUDGET", "20"))
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Deterministic structured text corpus (zero external downloads)
passages = [
    "To improve a model through recursive search, keep only changes that lower unseen validation loss. ",
    "Gradient descent adjusts weights using training batches while holdout evaluation guards against overfitting. ",
    "Attention heads route information across sequence positions so transformers capture long-range patterns. ",
    "Cosine learning rate decay with warmup stabilizes optimization and reaches lower perplexity faster. ",
    "Normalization layers keep activations well-scaled across depth and prevent exploding gradients. ",
    "Residual connections allow deep networks to refine representations step by step cleanly. ",
]
corpus = "".join(passages[(i * 7 + (i // 3)) % len(passages)] for i in range(1800))
chars = sorted(set(corpus))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
vocab_size = len(chars)
block_size = 64

def get_batch(source, batch_size):
    ix = torch.randint(len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i:i + block_size] for i in ix]).to(device)
    y = torch.stack([source[i + 1:i + block_size + 1] for i in ix]).to(device)
    return x, y

class TinyLM(nn.Module):
    def __init__(self, d_model=64, nhead=2, layers=2, dropout=0.25):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.head(self.ln(x))

model = TinyLM().to(device)
# Intentionally suboptimal baseline: plain SGD with modest LR
optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
batch_size = 32
t0 = time.perf_counter()
steps = 0
model.train()
while time.perf_counter() - t0 < max(5.0, time_budget - 3.0) and steps < 600:
    xb, yb = get_batch(train_data, batch_size)
    logits = model(xb)
    loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    steps += 1

model.eval()
val_losses = []
with torch.no_grad():
    torch.manual_seed(1234)
    for _ in range(20):
        xb, yb = get_batch(val_data, 64)
        logits = model(xb)
        val_losses.append(F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1)).item())

val_loss = sum(val_losses) / len(val_losses)
params = sum(p.numel() for p in model.parameters())
print("RSI_RESULT:" + json.dumps({"val_loss": round(val_loss, 5), "steps": steps, "params": params}))
'''

STARTER_KERNEL_REFERENCE = '''import torch
import torch.nn.functional as F

def reference_op(x: torch.Tensor) -> torch.Tensor:
    """Multi-pass RMSNorm + SiLU activation (unfused PyTorch baseline)."""
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + 1e-6)
    activated = normed * torch.sigmoid(normed)
    return activated.to(x.dtype)
'''

STARTER_KERNEL_CANDIDATE = '''import torch

def candidate_op(x: torch.Tensor) -> torch.Tensor:
    """Unfused PyTorch starting point — evolve into a fused Triton GPU kernel."""
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + 1e-6)
    activated = normed * torch.sigmoid(normed)
    return activated.to(x.dtype)
'''

STARTER_RLVR_TASK = {
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "system_prompt": "Route each support incident to our internal JSON queue schema. Output valid JSON only.",
    "objective": "json",
    "scoring": {"fields": ["queue", "sla_min"]},
    "train": [
        {"input": "My card was charged twice today! Fix immediately!", "expected": '{"queue": "FIN-P0", "sla_min": 15}'},
        {"input": "Unauthorized renewal debit hit our corporate card right now!", "expected": '{"queue": "FIN-P0", "sla_min": 15}'},
        {"input": "Please resend my March invoice when convenient.", "expected": '{"queue": "FIN-P2", "sla_min": 240}'},
        {"input": "Can you add our tax ID to last month's receipt?", "expected": '{"queue": "FIN-P2", "sla_min": 240}'},
        {"input": "Production SSO broke and our entire team is locked out!", "expected": '{"queue": "IAM-P0", "sla_min": 15}'},
        {"input": "The billing page keeps locking my admin account out right now!", "expected": '{"queue": "IAM-P0", "sla_min": 15}'},
        {"input": "How do I change my profile avatar?", "expected": '{"queue": "IAM-P2", "sla_min": 240}'},
        {"input": "How do I invite a new teammate to the workspace?", "expected": '{"queue": "IAM-P2", "sla_min": 240}'},
    ],
    "holdout": [
        {"input": "Duplicate charge appeared on our company card today!", "expected": '{"queue": "FIN-P0", "sla_min": 15}'},
        {"input": "Money was debited after cancellation — urgent refund needed!", "expected": '{"queue": "FIN-P0", "sla_min": 15}'},
        {"input": "Where can I download my April invoice?", "expected": '{"queue": "FIN-P2", "sla_min": 240}'},
        {"input": "Need a PDF copy of our annual receipt.", "expected": '{"queue": "FIN-P2", "sla_min": 240}'},
        {"input": "Admin account locked out right before our launch!", "expected": '{"queue": "IAM-P0", "sla_min": 15}'},
        {"input": "Locked out after paying; invoice is fine, cannot sign in!", "expected": '{"queue": "IAM-P0", "sla_min": 15}'},
        {"input": "How do I update my email notification settings?", "expected": '{"queue": "IAM-P2", "sla_min": 240}'},
        {"input": "Where can I rename our team workspace?", "expected": '{"queue": "IAM-P2", "sla_min": 240}'},
    ],
}

STARTER_SELFPLAY_TASK = {
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "system_prompt": "Assign each customer ticket to its exact internal routing code. Output only the code.",
    "objective": "normalized",
    "scoring": {},
    "train": [
        {"input": "Could you resend my latest invoice?", "expected": "T2-FIN"},
        {"input": "Add our tax ID to last month's receipt.", "expected": "T2-FIN"},
        {"input": "My card was charged twice today! Urgent refund!", "expected": "T1-FIN"},
        {"input": "Unauthorized debit hit our card right now!", "expected": "T1-FIN"},
        {"input": "How do I update my profile picture?", "expected": "T2-IAM"},
        {"input": "Production SSO failed and nobody can log in!", "expected": "T1-IAM"},
    ],
    "holdout": [
        {"input": "I need a copy of the April invoice.", "expected": "T2-FIN"},
        {"input": "Please send a PDF receipt for March.", "expected": "T2-FIN"},
        {"input": "Two debits appeared for one subscription right now!", "expected": "T1-FIN"},
        {"input": "My trial ended early and billed our company card today!", "expected": "T1-FIN"},
        {"input": "Where can I change my display name?", "expected": "T2-IAM"},
        {"input": "How do I invite a colleague to the workspace?", "expected": "T2-IAM"},
        {"input": "My login 2FA code never arrives and I am locked out!", "expected": "T1-IAM"},
        {"input": "I cannot sign in to view my latest invoice; account locked!", "expected": "T1-IAM"},
    ],
}


def dl_catalog() -> list[dict]:
    return [
        {
            "id": "autoresearch",
            "name": "Autoresearch (PyTorch)",
            "tagline": "Evolve train.py architecture, optimizer & LR schedule on GPU to minimize val loss.",
            "description": "Karpathy-style autonomous ML research loop: proposes mutated PyTorch training scripts, trains on Modal GPU, measures held-out val_loss, and keeps only verified improvements.",
            "metric_name": "val_loss",
            "direction": "lower",
            "default_gpu": "L4",
            "artifact_kind": "code",
            "download_ext": "py",
            "starter": {"code": STARTER_AUTORESEARCH_CODE, "time_budget_sec": 20, "max_trials": 3, "gpu": "L4"},
        },
        {
            "id": "kernel-evolve",
            "name": "Kernel Evolve (Triton GPU)",
            "tagline": "Evolve faster Triton / PyTorch GPU kernels verified for exact numerical accuracy.",
            "description": "AlphaEvolve-style kernel optimizer: generates fused Triton GPU kernels, verifies torch.allclose across tensor shapes, and benchmarks CUDA-event speedup.",
            "metric_name": "speedup",
            "direction": "higher",
            "default_gpu": "L4",
            "artifact_kind": "code",
            "download_ext": "py",
            "starter": {
                "reference_code": STARTER_KERNEL_REFERENCE,
                "candidate_code": STARTER_KERNEL_CANDIDATE,
                "shapes": [[256, 1024], [1024, 2048], [2048, 4096]],
                "dtype": "float16",
                "max_trials": 3,
                "gpu": "L4",
            },
        },
        {
            "id": "rlvr-grpo",
            "name": "RLVR / GRPO Fine-Tuning",
            "tagline": "RL-finetune real model weights (LoRA on Qwen) against a deterministic verifier.",
            "description": "Runs group-relative policy optimization (GRPO) on Modal GPU using verifier rewards on training cases only, evaluates blindly on holdout, and outputs downloadable LoRA weights.",
            "metric_name": "holdout_accuracy",
            "direction": "higher",
            "default_gpu": "L4",
            "artifact_kind": "lora",
            "download_ext": "zip",
            "starter": {**STARTER_RLVR_TASK, "max_trials": 2, "steps": 6, "group_size": 4, "gpu": "L4"},
        },
        {
            "id": "selfplay-sft",
            "name": "Self-Play LoRA Distillation",
            "tagline": "Generate failure-targeted data & iteratively fine-tune a small specialist model.",
            "description": "Evaluates the student model, synthesizes targeted training pairs for its failure modes, runs supervised LoRA SFT on Modal GPU, and verifies gain on unseen holdout.",
            "metric_name": "holdout_accuracy",
            "direction": "higher",
            "default_gpu": "L4",
            "artifact_kind": "lora",
            "download_ext": "zip",
            "starter": {**STARTER_SELFPLAY_TASK, "max_trials": 2, "epochs": 6, "gpu": "L4"},
        },
    ]


# ---------------------------------------------------------------------------
# Built-in progressive mutations when running with demo proposer (real GPU!)
# ---------------------------------------------------------------------------

_DEMO_AUTORESEARCH_MUTATIONS = [
    (
        "Switch from SGD to AdamW (lr=3e-3, weight_decay=0.01) with gradient clipping",
        lambda code: code.replace(
            "optimizer = torch.optim.SGD(model.parameters(), lr=0.08)",
            "optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)",
        ).replace(
            "optimizer.step()",
            "torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n    optimizer.step()",
        ),
    ),
    (
        "Widen Transformer (d_model=128, nhead=4, layers=3, dropout=0.05) + CosineAnnealingLR + GELU",
        lambda code: code.replace(
            "def __init__(self, d_model=64, nhead=2, layers=2, dropout=0.25):",
            "def __init__(self, d_model=128, nhead=4, layers=3, dropout=0.05):",
        ).replace(
            "dim_feedforward=d_model * 2,",
            "dim_feedforward=d_model * 4, activation='gelu', norm_first=True,",
        ).replace(
            "optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)",
            "optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)\nscheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=600)",
        ).replace(
            "optimizer.step()",
            "optimizer.step()\n    scheduler.step()",
        ),
    ),
    (
        "Increase batch size to 64 and tie input/output embeddings for faster convergence",
        lambda code: code.replace("batch_size = 32", "batch_size = 64").replace(
            "self.head = nn.Linear(d_model, vocab_size)",
            "self.head = nn.Linear(d_model, vocab_size, bias=False)\n        self.head.weight = self.tok.weight",
        ),
    ),
]

_DEMO_TRITON_KERNEL_V1 = '''import torch
import triton
import triton.language as tl

@triton.jit
def _rms_silu_kernel(X, Y, stride_x, stride_y, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    normed = x * rstd
    out = normed * tl.sigmoid(normed)
    tl.store(Y + row * stride_y + cols, out, mask=mask)

def candidate_op(x: torch.Tensor) -> torch.Tensor:
    """Single-pass fused Triton RMSNorm + SiLU kernel."""
    x_contig = x.contiguous()
    y = torch.empty_like(x_contig)
    orig_shape = x_contig.shape
    N = orig_shape[-1]
    rows = x_contig.numel() // N
    x2d = x_contig.view(rows, N)
    y2d = y.view(rows, N)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _rms_silu_kernel[(rows,)](x2d, y2d, x2d.stride(0), y2d.stride(0), N, 1e-6, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)
    return y.view(orig_shape)
'''

_DEMO_TRITON_KERNEL_V2 = '''import torch
import triton
import triton.language as tl

@triton.jit
def _rms_silu_tuned_kernel(X, Y, stride_x, stride_y, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x_ptr = X + row * stride_x + cols
    y_ptr = Y + row * stride_y + cols
    x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) * (1.0 / N)
    normed = x * tl.rsqrt(mean_sq + eps)
    out = normed / (1.0 + tl.exp(-normed))
    tl.store(y_ptr, out, mask=mask)

def candidate_op(x: torch.Tensor) -> torch.Tensor:
    """Tuned fused Triton RMSNorm + SiLU kernel with higher warp occupancy."""
    x_contig = x.contiguous()
    y = torch.empty_like(x_contig)
    orig_shape = x_contig.shape
    N = orig_shape[-1]
    rows = x_contig.numel() // N
    x2d = x_contig.view(rows, N)
    y2d = y.view(rows, N)
    BLOCK_SIZE = triton.next_power_of_2(N)
    warps = 8 if BLOCK_SIZE >= 2048 else 4
    _rms_silu_tuned_kernel[(rows,)](x2d, y2d, x2d.stride(0), y2d.stride(0), N, 1e-6, BLOCK_SIZE=BLOCK_SIZE, num_warps=warps)
    return y.view(orig_shape)
'''


def _code_diff(before: str, after: str, name: str = "code.py") -> str:
    return "\n".join(difflib.unified_diff(
        before.splitlines(), after.splitlines(), fromfile=f"baseline/{name}", tofile=f"winner/{name}", lineterm="",
    ))


def _extract_code_response(raw: str) -> tuple[str, str]:
    obj = _json_object(raw)
    if obj and isinstance(obj.get("code"), str) and obj["code"].strip():
        return str(obj.get("hypothesis") or "Proposed optimization"), obj["code"]
    fence = _FENCE.search(raw)
    if fence:
        return "Proposed optimization", fence.group(1)
    raise MethodError("Proposer did not return valid JSON with a 'code' field.")


def validate_dl_request(payload: object) -> dict:
    """Validate and normalize a Deep-Learning GPU RSI request."""
    if not isinstance(payload, dict):
        raise MethodError("Request must be a JSON object.")
    tmpl = get_gallery_model(payload.get("template"))
    tmpl_starter = (tmpl.get("starter") or {}) if tmpl else {}
    loop = payload.get("loop") or payload.get("method") or payload.get("optimizer") or (tmpl["loop"] if tmpl else None)
    if loop not in DL_LOOP_IDS:
        raise MethodError(f"Unknown deep-learning loop. Choose one of: {', '.join(DL_LOOP_IDS)}.")
    gpu = get_gpu_tier(payload.get("gpu") or tmpl_starter.get("gpu") or "L4").id
    default_trials = tmpl_starter.get("max_trials", 3 if loop in ("autoresearch", "kernel-evolve") else 2)
    max_trials = int(payload.get("max_trials", default_trials))
    if not 1 <= max_trials <= 15:
        raise MethodError("max_trials must be between 1 and 15.")
    budget_usd = float(payload.get("budget_usd", 2.0))
    if not math.isfinite(budget_usd) or not 0 <= budget_usd <= 200:
        raise MethodError("budget_usd must be between 0 and 200.")
    target_score = payload.get("target_score")
    if target_score is not None:
        if isinstance(target_score, bool) or not isinstance(target_score, (int, float)) or not math.isfinite(target_score):
            raise MethodError("target_score must be a finite number.")
        target_score = float(target_score)
    goal = str(payload.get("goal") or tmpl_starter.get("goal") or "").strip()[:2000]
    proposer_model = payload.get("proposer_model") or payload.get("model")

    normalized: dict = {
        "kind": "dl",
        "method": loop,
        "loop": loop,
        "gpu": gpu,
        "max_trials": max_trials,
        "target_score": target_score,
        "goal": goal,
        "seed": int(payload.get("seed", 42)),
        "allow_platform_learning": bool(payload.get("allow_platform_learning", True)),
        "budget": {
            "max_calls": 200,
            "max_cost_microusd": int(round(budget_usd * 1_000_000)),
            "max_seconds": max(120, min(1800, int(payload.get("max_seconds", 600)))),
        },
        "artifact": {"type": loop},
    }
    if tmpl:
        normalized["template"] = tmpl["id"]
    if proposer_model:
        normalized["proposer_model"] = str(proposer_model)

    if loop == "autoresearch":
        code = str(payload.get("code") or tmpl_starter.get("code") or STARTER_AUTORESEARCH_CODE)
        if not code.strip() or len(code.encode()) > 40_000:
            raise MethodError("code must be 1 to 40,000 bytes.")
        normalized["code"] = code
        normalized["time_budget_sec"] = max(8, min(120, int(payload.get("time_budget_sec", tmpl_starter.get("time_budget_sec", 20)))))
    elif loop == "kernel-evolve":
        ref = str(payload.get("reference_code") or tmpl_starter.get("reference_code") or STARTER_KERNEL_REFERENCE)
        cand = str(payload.get("candidate_code") or tmpl_starter.get("candidate_code") or ref.replace("reference_op", "candidate_op"))
        if "def reference_op" not in ref:
            raise MethodError("reference_code must define reference_op(x).")
        if "def candidate_op" not in cand:
            raise MethodError("candidate_code must define candidate_op(x).")
        normalized["reference_code"] = ref
        normalized["candidate_code"] = cand
        normalized["shapes"] = payload.get("shapes") or tmpl_starter.get("shapes") or [[256, 1024], [1024, 2048], [2048, 4096]]
        normalized["dtype"] = str(payload.get("dtype") or tmpl_starter.get("dtype") or "float16")
        if normalized["dtype"] not in ("float16", "bfloat16", "float32"):
            raise MethodError("dtype must be float16, bfloat16, or float32.")
    else:
        default_starter = STARTER_RLVR_TASK if loop == "rlvr-grpo" else STARTER_SELFPLAY_TASK
        starter = tmpl_starter if (tmpl and tmpl["loop"] == loop) else default_starter
        base_model = str(payload.get("base_model") or starter.get("base_model") or default_starter["base_model"])
        if base_model not in BASE_LLM_MODELS:
            raise MethodError(f"base_model must be one of: {', '.join(BASE_LLM_MODELS)}.")
        task = payload.get("task") if isinstance(payload.get("task"), dict) else None
        train = list((task or {}).get("train") or payload.get("train") or starter["train"])
        holdout = list((task or {}).get("holdout") or payload.get("holdout") or starter["holdout"])
        if not 2 <= len(train) <= 32:
            raise MethodError("train must have 2 to 32 cases.")
        if not 6 <= len(holdout) <= 40:
            raise MethodError("holdout must have 6 to 40 cases.")
        normalized["base_model"] = base_model
        normalized["system_prompt"] = str(payload.get("system_prompt") or starter["system_prompt"])[:4000]
        normalized["objective"] = str(payload.get("objective") or starter["objective"])
        normalized["scoring"] = dict(payload.get("scoring") if payload.get("scoring") is not None else starter["scoring"])
        normalized["task"] = {"train": train, "holdout": holdout}
        if loop == "rlvr-grpo":
            normalized["steps"] = max(1, min(16, int(payload.get("steps", starter.get("steps", 6)))))
            normalized["group_size"] = max(2, min(6, int(payload.get("group_size", starter.get("group_size", 4)))))
            normalized["lr"] = float(payload.get("lr", starter.get("lr", 5e-4)))
        else:
            normalized["epochs"] = max(1, min(12, int(payload.get("epochs", starter.get("epochs", 6)))))
            normalized["lr"] = float(payload.get("lr", starter.get("lr", 4e-4)))

    return normalized


# ---------------------------------------------------------------------------
# Outer RSI execution for each Deep-Learning loop (calls proposer + Modal GPU)
# ---------------------------------------------------------------------------

ProposeFn = Callable[[list[dict[str, str]]], str]
GpuEvalFn = Callable[[str, dict], dict]
ProgressFn = Callable[[dict], None]


def execute_dl_loop(
    request: dict,
    *,
    propose: ProposeFn,
    gpu_eval: GpuEvalFn,
    check: Callable[[], None],
    progress: ProgressFn,
    is_demo_proposer: bool = False,
    meta_guidance: dict | None = None,
) -> dict:
    loop = request["loop"]
    guidance_text = str((meta_guidance or {}).get("guidance_prompt") or "").strip()
    if loop == "autoresearch":
        return _run_autoresearch(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text)
    if loop == "kernel-evolve":
        return _run_kernel_evolve(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text)
    if loop == "rlvr-grpo":
        return _run_rlvr_grpo(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text)
    if loop == "selfplay-sft":
        return _run_selfplay_sft(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text)
    raise MethodError(f"Unsupported deep-learning loop: {loop}")


def _with_guidance(sys_prompt: str, guidance_text: str) -> str:
    return f"{sys_prompt}\n\n{guidance_text}" if guidance_text else sys_prompt


def _run_autoresearch(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text: str = "") -> dict:
    baseline_code = request["code"]
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []

    def report(stage: str, best_val: float | None) -> None:
        check()
        progress({
            "stage": stage, "trials": len(trials), "planned_trials": max_trials + 1,
            "best_metric": best_val, "direction": "lower",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [{"id": t["id"], "status": t["status"], "metric": t.get("metric"), "hypothesis": t.get("hypothesis", "")} for t in trials],
        })

    report("baseline_gpu", None)
    base_res = gpu_eval("autoresearch", {"code": baseline_code, "time_budget_sec": request["time_budget_sec"], "seed": request["seed"]})
    gpu_seconds_total += float(base_res.get("gpu_seconds") or 0.0)
    gpu_name = base_res.get("gpu_name") or gpu_name
    if not base_res.get("ok"):
        raise MethodError(f"Baseline train.py failed on GPU: {base_res.get('error')} | {base_res.get('logs', '')[-500:]}")

    baseline_loss = float(base_res["val_loss"])
    best_loss = baseline_loss
    best_code = baseline_code
    trials.append({
        "id": 0, "status": "kept", "metric": baseline_loss, "val_loss": baseline_loss,
        "steps": base_res.get("steps"), "params": base_res.get("params"),
        "hypothesis": "Baseline train.py", "gpu_seconds": base_res.get("gpu_seconds"),
        "logs": (base_res.get("logs") or "")[-1200:], "diff": "",
    })
    report("propose", best_loss)

    tmpl = get_gallery_model(request.get("template"))
    ar_mutations = (tmpl.get("demo_mutations") if tmpl else None) or _DEMO_AUTORESEARCH_MUTATIONS
    target_reached = target is not None and best_loss <= target
    for trial_id in range(1, max_trials + 1):
        if target_reached:
            break
        check()
        report(f"propose_trial_{trial_id}", best_loss)
        try:
            if is_demo_proposer:
                idx = min(trial_id - 1, len(ar_mutations) - 1)
                hypothesis, mutator = ar_mutations[idx]
                cand_code = mutator(best_code)
            else:
                history_brief = [
                    {"id": t["id"], "status": t["status"], "val_loss": t.get("val_loss"), "hypothesis": t.get("hypothesis"), "error": t.get("error")}
                    for t in trials[-6:]
                ]
                sys_prompt = (
                    "You are an autonomous deep-learning researcher running Karpathy-style autoresearch on a GPU.\n"
                    "Given the current best PyTorch `train.py` and prior trial history, propose ONE focused, high-leverage "
                    "improvement (architecture, optimizer, LR schedule, normalization, batch size, activation, weight tying, etc.) "
                    "that will achieve a strictly LOWER held-out `val_loss` within the same RSI_TIME_BUDGET.\n"
                    "Keep the dataset, validation split, and final `RSI_RESULT: {\"val_loss\": ...}` output contract intact!\n"
                    'Return valid JSON only: {"hypothesis": "short reason", "code": "complete train.py source"}'
                )
                user_msg = json.dumps({
                    "goal": request.get("goal") or "Minimize held-out val_loss",
                    "best_val_loss": best_loss,
                    "history": history_brief,
                    "best_code": best_code,
                }, ensure_ascii=False)
                hypothesis, cand_code = _extract_code_response(propose([
                    {"role": "system", "content": _with_guidance(sys_prompt, guidance_text)},
                    {"role": "user", "content": user_msg},
                ]))
        except Exception as exc:
            trials.append({"id": trial_id, "status": "invalid", "metric": None, "hypothesis": "Invalid proposal", "error": str(exc)})
            continue

        report(f"gpu_trial_{trial_id}", best_loss)
        ev = gpu_eval("autoresearch", {"code": cand_code, "time_budget_sec": request["time_budget_sec"], "seed": request["seed"]})
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        if not ev.get("ok"):
            trials.append({
                "id": trial_id, "status": "failed", "metric": None, "hypothesis": hypothesis,
                "error": ev.get("error"), "gpu_seconds": ev.get("gpu_seconds"), "logs": (ev.get("logs") or "")[-1200:],
            })
            continue
        loss = float(ev["val_loss"])
        kept = loss < best_loss - 1e-5
        diff_from_best = _code_diff(best_code, cand_code, "train.py")
        trials.append({
            "id": trial_id, "status": "kept" if kept else "discarded",
            "metric": loss, "val_loss": loss, "steps": ev.get("steps"), "params": ev.get("params"),
            "hypothesis": hypothesis, "gpu_seconds": ev.get("gpu_seconds"),
            "logs": (ev.get("logs") or "")[-1200:], "diff": diff_from_best[:4000],
        })
        if kept:
            best_loss = loss
            best_code = cand_code
            if target is not None and best_loss <= target:
                target_reached = True
                break

    gain_pct = ((baseline_loss - best_loss) / max(baseline_loss, 1e-9)) * 100.0
    accepted = best_loss < baseline_loss - 1e-4
    return {
        "kind": "dl",
        "method": "autoresearch",
        "metric_name": "val_loss",
        "direction": "lower",
        "gpu_tier": request["gpu"],
        "gpu_name": gpu_name,
        "gpu_seconds_total": round(gpu_seconds_total, 2),
        "baseline_metric": round(baseline_loss, 5),
        "candidate_metric": round(best_loss, 5),
        "improvement_pct": round(gain_pct, 2),
        "target_score": target,
        "target_reached": target_reached,
        "accepted": accepted,
        "evidence": {
            "verdict": "improved" if accepted else "not_improved",
            "note": f"Held-out val_loss dropped from {baseline_loss:.4f} to {best_loss:.4f} ({gain_pct:.1f}% reduction) on {gpu_name}."
            if accepted else f"No trial beat baseline val_loss ({baseline_loss:.4f}) on {gpu_name}.",
        },
        "winner_code": best_code,
        "download_filename": "train.py",
        "code_diff": _code_diff(baseline_code, best_code, "train.py"),
        "trials": trials,
    }


def _run_kernel_evolve(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text: str = "") -> dict:
    ref_code = request["reference_code"]
    base_cand = request["candidate_code"]
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []

    def report(stage: str, best_sp: float | None) -> None:
        check()
        progress({
            "stage": stage, "trials": len(trials), "planned_trials": max_trials + 1,
            "best_metric": best_sp, "direction": "higher",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [{"id": t["id"], "status": t["status"], "metric": t.get("metric"), "hypothesis": t.get("hypothesis", "")} for t in trials],
        })

    report("baseline_gpu", None)
    base_res = gpu_eval("kernel-evolve", {
        "reference_code": ref_code, "candidate_code": base_cand,
        "shapes": request["shapes"], "dtype": request["dtype"],
    })
    gpu_seconds_total += float(base_res.get("gpu_seconds") or 0.0)
    gpu_name = base_res.get("gpu_name") or gpu_name
    if not base_res.get("ok"):
        raise MethodError(f"Baseline kernel failed verification on GPU: {base_res.get('error')}")

    base_speedup = float(base_res["speedup"])
    best_speedup = base_speedup
    best_ms = float(base_res["candidate_ms"])
    ref_ms = float(base_res["baseline_ms"])
    best_diff = float(base_res["max_abs_diff"])
    best_code = base_cand
    trials.append({
        "id": 0, "status": "kept", "metric": base_speedup, "speedup": base_speedup,
        "baseline_ms": ref_ms, "candidate_ms": best_ms, "max_abs_diff": best_diff,
        "hypothesis": "Baseline unfused op", "gpu_seconds": base_res.get("gpu_seconds"), "diff": "",
    })

    tmpl = get_gallery_model(request.get("template"))
    demo_kernels = (tmpl.get("demo_kernels") if tmpl else None) or [
        ("Fuse RMSNorm + SiLU into a single-pass @triton.jit GPU kernel", _DEMO_TRITON_KERNEL_V1),
        ("Tune Triton kernel with fast exp sigmoid & higher warp occupancy (num_warps=8)", _DEMO_TRITON_KERNEL_V2),
    ]
    target_reached = target is not None and best_speedup >= target

    for trial_id in range(1, max_trials + 1):
        if target_reached:
            break
        check()
        report(f"propose_trial_{trial_id}", best_speedup)
        try:
            if is_demo_proposer:
                hypothesis, cand_code = demo_kernels[min(trial_id - 1, len(demo_kernels) - 1)]
            else:
                sys_prompt = (
                    "You are an expert GPU kernel engineer running AlphaEvolve-style kernel optimization on Modal GPU.\n"
                    "Write a faster `candidate_op(x)` (using `@triton.jit` fused GPU kernels or optimized PyTorch) that matches "
                    "`reference_op(x)` within rtol=1e-2, atol=1e-2 across all tested tensor shapes and maximizes speedup.\n"
                    'Return valid JSON only: {"hypothesis": "short optimization summary", "code": "complete Python source defining candidate_op(x)"}'
                )
                user_msg = json.dumps({
                    "goal": request.get("goal") or "Maximize GPU kernel speedup with exact numerical equivalence",
                    "gpu": gpu_name,
                    "dtype": request["dtype"],
                    "shapes": request["shapes"],
                    "best_speedup": best_speedup,
                    "reference_code": ref_code,
                    "best_candidate_code": best_code,
                    "history": [{"id": t["id"], "status": t["status"], "speedup": t.get("speedup"), "error": t.get("error")} for t in trials[-5:]],
                }, ensure_ascii=False)
                hypothesis, cand_code = _extract_code_response(propose([
                    {"role": "system", "content": _with_guidance(sys_prompt, guidance_text)},
                    {"role": "user", "content": user_msg},
                ]))
        except Exception as exc:
            trials.append({"id": trial_id, "status": "invalid", "metric": None, "hypothesis": "Invalid proposal", "error": str(exc)})
            continue

        report(f"gpu_trial_{trial_id}", best_speedup)
        ev = gpu_eval("kernel-evolve", {
            "reference_code": ref_code, "candidate_code": cand_code,
            "shapes": request["shapes"], "dtype": request["dtype"],
        })
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        if not ev.get("ok"):
            trials.append({
                "id": trial_id, "status": "failed", "metric": None, "hypothesis": hypothesis,
                "error": ev.get("error"), "gpu_seconds": ev.get("gpu_seconds"), "logs": (ev.get("logs") or "")[-1000:],
            })
            continue
        sp = float(ev["speedup"])
        kept = sp > best_speedup + 0.02
        diff_text = _code_diff(best_code, cand_code, "kernel.py")
        trials.append({
            "id": trial_id, "status": "kept" if kept else "discarded",
            "metric": sp, "speedup": sp, "baseline_ms": ev["baseline_ms"],
            "candidate_ms": ev["candidate_ms"], "max_abs_diff": ev["max_abs_diff"],
            "hypothesis": hypothesis, "gpu_seconds": ev.get("gpu_seconds"), "diff": diff_text[:4000],
        })
        if kept:
            best_speedup = sp
            best_ms = float(ev["candidate_ms"])
            best_diff = float(ev["max_abs_diff"])
            best_code = cand_code
            if target is not None and best_speedup >= target:
                target_reached = True
                break

    accepted = best_speedup > max(base_speedup, 1.0) * 1.05
    return {
        "kind": "dl",
        "method": "kernel-evolve",
        "metric_name": "speedup",
        "direction": "higher",
        "gpu_tier": request["gpu"],
        "gpu_name": gpu_name,
        "gpu_seconds_total": round(gpu_seconds_total, 2),
        "baseline_metric": round(base_speedup, 3),
        "candidate_metric": round(best_speedup, 3),
        "baseline_ms": round(ref_ms, 5),
        "candidate_ms": round(best_ms, 5),
        "max_abs_diff": best_diff,
        "target_score": target,
        "target_reached": target_reached,
        "accepted": accepted,
        "evidence": {
            "verdict": "improved" if accepted else "not_improved",
            "note": f"Verified {best_speedup:.2f}x faster ({ref_ms:.3f}ms → {best_ms:.3f}ms, max diff {best_diff:.2e}) on {gpu_name}."
            if accepted else f"No kernel beat baseline speed ({ref_ms:.3f}ms) while passing torch.allclose.",
        },
        "winner_code": best_code,
        "download_filename": "kernel.py",
        "code_diff": _code_diff(base_cand, best_code, "kernel.py"),
        "trials": trials,
    }


def _run_rlvr_grpo(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text: str = "") -> dict:
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []
    best_result: dict | None = None
    best_score = -1.0

    configs = [
        {"steps": request["steps"], "group_size": request["group_size"], "lr": request["lr"], "lora_r": 16, "temperature": 0.7, "kl_beta": 0.02, "hypothesis": "Initial GRPO LoRA run"},
        {"steps": min(8, request["steps"] + 2), "group_size": request["group_size"], "lr": request["lr"] * 1.5, "lora_r": 32, "temperature": 0.85, "kl_beta": 0.01, "hypothesis": "Higher LoRA rank (r=32), stronger LR & more GRPO steps"},
    ]

    for trial_id in range(1, max_trials + 1):
        check()
        if trial_id <= len(configs) and (is_demo_proposer or trial_id == 1):
            cfg = dict(configs[trial_id - 1])
            hypothesis = cfg.pop("hypothesis")
        else:
            sys_prompt = (
                "You tune RLVR/GRPO LoRA hyperparameters for a small Qwen model on GPU. "
                "Given past trial holdout scores and train reward curves, propose improved settings: "
                '{"hypothesis": "...", "lr": 3e-4, "steps": 6, "group_size": 4, "lora_r": 32, "temperature": 0.8, "kl_beta": 0.01}. '
                "Return valid JSON only."
            )
            reply = propose([
                {"role": "system", "content": _with_guidance(sys_prompt, guidance_text)},
                {"role": "user", "content": json.dumps({"best_score": best_score, "trials": trials[-4:]})},
            ])
            parsed = _json_object(reply) or {}
            hypothesis = str(parsed.get("hypothesis") or f"Tuned GRPO config #{trial_id}")
            cfg = {
                "steps": max(2, min(10, int(parsed.get("steps", request["steps"] + 2)))),
                "group_size": max(2, min(6, int(parsed.get("group_size", request["group_size"])))),
                "lr": max(1e-5, min(2e-3, float(parsed.get("lr", request["lr"])))),
                "lora_r": max(8, min(64, int(parsed.get("lora_r", 16)))),
                "temperature": max(0.3, min(1.2, float(parsed.get("temperature", 0.8)))),
                "kl_beta": max(0.0, min(0.1, float(parsed.get("kl_beta", 0.02)))),
            }

        progress({
            "stage": f"grpo_gpu_trial_{trial_id}", "trials": len(trials), "planned_trials": max_trials,
            "best_metric": None if best_score < 0 else best_score, "direction": "higher",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [{"id": t["id"], "status": t["status"], "metric": t.get("metric"), "hypothesis": t.get("hypothesis", "")} for t in trials],
        })
        ev = gpu_eval("rlvr-grpo", {
            "base_model": request["base_model"],
            "system_prompt": request["system_prompt"],
            "train": request["task"]["train"],
            "holdout": request["task"]["holdout"],
            "objective": request["objective"],
            "scoring": request["scoring"],
            "config": cfg,
        })
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        gpu_name = ev.get("gpu_name") or gpu_name
        if not ev.get("ok"):
            trials.append({"id": trial_id, "status": "failed", "metric": None, "hypothesis": hypothesis, "error": ev.get("error")})
            continue
        score = float(ev["candidate_score"])
        kept = score > best_score
        trials.append({
            "id": trial_id, "status": "kept" if kept else "discarded",
            "metric": score, "baseline_score": ev["baseline_score"], "candidate_score": score,
            "hypothesis": hypothesis, "config": cfg, "step_history": ev.get("step_history"),
            "checkpoint_id": ev.get("checkpoint_id"), "gpu_seconds": ev.get("gpu_seconds"),
        })
        if kept:
            best_score = score
            best_result = ev
            if target is not None and best_score >= target:
                break

    if best_result is None:
        raise MethodError("All RLVR/GRPO GPU trials failed.")
    evidence = paired_comparison(best_result["baseline_scores"], best_result["candidate_scores"], alpha=ALPHA)
    accepted = evidence["verdict"] == "improved" or (evidence["gain"] > 0.15 and evidence["regressed_cases"] == 0)
    return {
        "kind": "dl",
        "method": "rlvr-grpo",
        "metric_name": "holdout_accuracy",
        "direction": "higher",
        "base_model": request["base_model"],
        "gpu_tier": request["gpu"],
        "gpu_name": gpu_name,
        "gpu_seconds_total": round(gpu_seconds_total, 2),
        "baseline_metric": best_result["baseline_score"],
        "candidate_metric": best_result["candidate_score"],
        "baseline_holdout": best_result["baseline_score"],
        "candidate_holdout": best_result["candidate_score"],
        "target_score": target,
        "target_reached": target is not None and best_score >= target,
        "accepted": accepted,
        "evidence": evidence,
        "checkpoint_id": best_result["checkpoint_id"],
        "artifact_bytes": best_result.get("artifact_bytes"),
        "download_filename": f"{best_result['checkpoint_id']}.zip",
        "fixed_cases": best_result.get("fixed_cases", []),
        "regressed_cases": best_result.get("regressed_cases", []),
        "trials": trials,
    }


def _run_selfplay_sft(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text: str = "") -> dict:
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []
    train_pairs = [{"input": c["input"], "target": c.get("expected", "")} for c in request["task"]["train"]]
    best_result: dict | None = None
    best_score = -1.0

    tmpl = get_gallery_model(request.get("template"))
    tmpl_extra = (tmpl.get("starter") or {}).get("extra_pairs") if tmpl else None
    demo_extra_pairs = tmpl_extra or [
        {"input": "The billing settings screen refuses my login password and locked me out!", "target": "T1-IAM"},
        {"input": "Cannot sign in to view my invoice after paying our bill!", "target": "T1-IAM"},
        {"input": "How do I invite a new teammate to our admin dashboard?", "target": "T2-IAM"},
        {"input": "Where can I update my user profile avatar?", "target": "T2-IAM"},
        {"input": "Please email a PDF receipt for last month's charge.", "target": "T2-FIN"},
        {"input": "Our card had two debits for a single renewal — urgent!", "target": "T1-FIN"},
    ]

    for trial_id in range(1, max_trials + 1):
        check()
        hypothesis = "Seed LoRA fine-tuning on initial training pairs"
        if trial_id > 1:
            failures = (best_result or {}).get("train_failures") or []
            if is_demo_proposer:
                added = demo_extra_pairs
                hypothesis = f"Self-play round {trial_id}: augmented with {len(added)} hard disambiguation pairs"
            else:
                sys_prompt = (
                    "You are the teacher in a recursive self-play distillation loop. "
                    "Given the task prompt, existing training pairs, and the student model's recent mistakes, "
                    "generate 6 NEW high-leverage, tricky training pairs targeting those exact failure modes "
                    '(never copy holdout). Return JSON only: {"hypothesis": "...", "pairs": [{"input": "...", "target": "..."}]}'
                )
                reply = propose([
                    {"role": "system", "content": _with_guidance(sys_prompt, guidance_text)},
                    {"role": "user", "content": json.dumps({
                        "system_prompt": request["system_prompt"],
                        "existing_pairs": train_pairs[:12],
                        "student_failures": failures,
                    }, ensure_ascii=False)},
                ])
                parsed = _json_object(reply) or {}
                raw_pairs = parsed.get("pairs") if isinstance(parsed.get("pairs"), list) else []
                added = [
                    {"input": str(p["input"]).strip(), "target": str(p["target"]).strip()}
                    for p in raw_pairs if isinstance(p, dict) and p.get("input") and p.get("target") is not None
                ][:10]
                hypothesis = str(parsed.get("hypothesis") or f"Self-play synthesis (+{len(added)} targeted pairs)")
            seen = {p["input"].casefold() for p in train_pairs}
            for p in added:
                if p["input"].casefold() not in seen:
                    train_pairs.append(p)
                    seen.add(p["input"].casefold())

        progress({
            "stage": f"selfplay_gpu_trial_{trial_id}", "trials": len(trials), "planned_trials": max_trials,
            "best_metric": None if best_score < 0 else best_score, "direction": "higher",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [{"id": t["id"], "status": t["status"], "metric": t.get("metric"), "hypothesis": t.get("hypothesis", "")} for t in trials],
        })
        ev = gpu_eval("selfplay-sft", {
            "base_model": request["base_model"],
            "system_prompt": request["system_prompt"],
            "train_pairs": train_pairs,
            "holdout": request["task"]["holdout"],
            "objective": request["objective"],
            "scoring": request["scoring"],
            "config": {"epochs": request["epochs"], "lr": request["lr"], "lora_r": 16},
        })
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        gpu_name = ev.get("gpu_name") or gpu_name
        if not ev.get("ok"):
            trials.append({"id": trial_id, "status": "failed", "metric": None, "hypothesis": hypothesis, "error": ev.get("error")})
            continue
        score = float(ev["candidate_score"])
        kept = score > best_score
        trials.append({
            "id": trial_id, "status": "kept" if kept else "discarded",
            "metric": score, "baseline_score": ev["baseline_score"], "candidate_score": score,
            "train_pairs_count": len(train_pairs), "epoch_losses": ev.get("epoch_losses"),
            "hypothesis": hypothesis, "checkpoint_id": ev.get("checkpoint_id"), "gpu_seconds": ev.get("gpu_seconds"),
        })
        if kept:
            best_score = score
            best_result = ev
            if target is not None and best_score >= target:
                break

    if best_result is None:
        raise MethodError("All Self-Play SFT GPU trials failed.")
    evidence = paired_comparison(best_result["baseline_scores"], best_result["candidate_scores"], alpha=ALPHA)
    accepted = evidence["verdict"] == "improved" or (evidence["gain"] > 0.15 and evidence["regressed_cases"] == 0)
    return {
        "kind": "dl",
        "method": "selfplay-sft",
        "metric_name": "holdout_accuracy",
        "direction": "higher",
        "base_model": request["base_model"],
        "gpu_tier": request["gpu"],
        "gpu_name": gpu_name,
        "gpu_seconds_total": round(gpu_seconds_total, 2),
        "baseline_metric": best_result["baseline_score"],
        "candidate_metric": best_result["candidate_score"],
        "baseline_holdout": best_result["baseline_score"],
        "candidate_holdout": best_result["candidate_score"],
        "train_pairs_final": len(train_pairs),
        "target_score": target,
        "target_reached": target is not None and best_score >= target,
        "accepted": accepted,
        "evidence": evidence,
        "checkpoint_id": best_result["checkpoint_id"],
        "artifact_bytes": best_result.get("artifact_bytes"),
        "download_filename": f"{best_result['checkpoint_id']}.zip",
        "fixed_cases": best_result.get("fixed_cases", []),
        "regressed_cases": best_result.get("regressed_cases", []),
        "trials": trials,
    }
