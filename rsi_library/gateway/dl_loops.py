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


import time

UX_WORKLOAD_SHAPES: dict[str, list[list[int]]] = {
    "small": [[128, 512], [256, 1024], [512, 1024]],
    "standard": [[256, 1024], [1024, 2048], [2048, 4096]],
    "heavy": [[1024, 2048], [2048, 4096], [4096, 4096]],
}


def _extract_change_tags(
    loop: str,
    hypothesis: str = "",
    diff_text: str = "",
    config: dict | None = None,
    added_count: int = 0,
    steered: bool = False,
) -> list[str]:
    text = f"{hypothesis}\n{diff_text}".lower()
    tags: list[str] = []
    if steered:
        tags.append("Steered")
    if loop == "autoresearch":
        if "adamw" in text or "adam" in text or "lion" in text or "muon" in text:
            tags.append("Smarter Optimizer")
        if "cosine" in text or "scheduler" in text or "warmup" in text:
            tags.append("LR Schedule")
        if "conv1d" in text or "gru" in text or "lstm" in text or "attention" in text or "residual" in text:
            tags.append("New Architecture")
        elif "widen" in text or "deeper" in text or "layers" in text or "d_model" in text:
            tags.append("Bigger Brain")
        if "layernorm" in text or "rmsnorm" in text or "gelu" in text or "silu" in text:
            tags.append("Better Activations")
        if "dropout" in text or "weight_decay" in text or "clip_grad" in text:
            tags.append("Stability")
        if "tie" in text or "batch_size" in text:
            tags.append("Training Tuning")
    elif loop == "kernel-evolve":
        if "triton.jit" in text or "fuse" in text or "single-pass" in text:
            tags.append("Fused GPU Pass")
        if "num_warps" in text or "block_size" in text or "warp" in text or "occupancy" in text:
            tags.append("GPU Parallelism")
        if "fast" in text or "exp" in text or "rsqrt" in text or "vector" in text:
            tags.append("Fast Math")
        if "compile" in text or "torch.compile" in text:
            tags.append("JIT Compile")
    elif loop == "selfplay-sft":
        if added_count > 0:
            tags.append(f"+{added_count} Examples")
        elif "seed" in text or "initial" in text:
            tags.append("Seed Training")
        if "disambiguat" in text or "hard" in text or "edge" in text or "failure" in text:
            tags.append("Hard Edge Cases")
        if config and int(config.get("lora_r", 16)) >= 32:
            tags.append("High Capacity LoRA")
    elif loop == "rlvr-grpo":
        if config:
            if int(config.get("lora_r", 16)) >= 32:
                tags.append("Higher Capacity (r=32)")
            if int(config.get("steps", 6)) >= 8:
                tags.append("More RL Steps")
            if float(config.get("temperature", 0.7)) >= 0.85:
                tags.append("More Exploration")
        if not tags:
            tags.append("RL Policy Update")
    if not tags:
        tags.append("AI Upgrade")
    return tags[:3]


def _plain_summary(loop: str, hypothesis: str = "", *, status: str = "", error: str | None = None) -> str:
    if status == "failed" or error:
        raw = str(error or "Trial failed on GPU")
        low = raw.lower()
        if "out of memory" in low or "oom" in low:
            return "Ran out of GPU memory — skipped safely."
        if "allclose" in low or "mismatch" in low or "accuracy" in low:
            return "Output didn't match exact math — discarded for safety."
        if "syntax" in low or "nameerror" in low or "invalid" in low:
            return "Generated invalid code — automatically skipped."
        return raw.split("|")[0].strip()[:120]
    clean = " ".join(str(hypothesis or "").split()).strip()
    if clean:
        return clean[:140]
    defaults = {
        "autoresearch": "Mutated PyTorch model architecture and training loop",
        "kernel-evolve": "Generated a faster GPU kernel implementation",
        "rlvr-grpo": "Updated model weights using verifiable RL rewards",
        "selfplay-sft": "Fine-tuned model weights on targeted examples",
    }
    return defaults.get(loop, "Evaluated candidate upgrade")


def _format_steering_guidance(base_note: str, ux_preset: dict | None, live_notes: list[dict]) -> str:
    lines: list[str] = []
    preset = ux_preset if isinstance(ux_preset, dict) else {}
    cap = preset.get("capacity")
    if cap == "small":
        lines.append("- Prefer a compact, lightweight model with fewer parameters and fast inference.")
    elif cap == "large":
        lines.append("- Feel free to scale up model width, depth, or LoRA rank for maximum accuracy.")
    expl = preset.get("exploration")
    if expl == "safe":
        lines.append("- Make conservative, incremental, low-risk improvements.")
    elif expl == "bold":
        lines.append("- Explore bold architectural or algorithmic leaps rather than minor tweaks.")
    strat = str(preset.get("strategy") or "").strip()
    if strat:
        lines.append(f"- User selected strategy: {strat}")
    if base_note:
        lines.append(f"- User direction for this run/branch: {base_note}")
    for note in live_notes:
        txt = str(note.get("text") or "").strip()
        if txt:
            lines.append(f"- Live user steering instruction (HIGH PRIORITY): {txt}")
        exs = note.get("added_examples") or []
        if exs:
            lines.append(f"- User just added {len(exs)} new training examples targeting mistakes; prioritize fixing them.")
    if not lines:
        return ""
    return "USER STEERING & PREFERENCES (follow closely):\n" + "\n".join(lines)


def _trace_entry(t: dict) -> dict:
    return {
        "id": t["id"],
        "parent_trial_id": t.get("parent_trial_id"),
        "status": t["status"],
        "metric": t.get("metric"),
        "hypothesis": t.get("hypothesis", ""),
        "plain_summary": t.get("plain_summary") or t.get("hypothesis", ""),
        "change_tags": t.get("change_tags") or [],
        "gpu_seconds": t.get("gpu_seconds"),
        "steered": bool(t.get("steered_notes")),
        "error": (t.get("error") or "")[:240] if t.get("error") else None,
    }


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
    steering_note = str(payload.get("steering_note") or "").strip()[:1000]
    raw_preset = payload.get("ux_preset") if isinstance(payload.get("ux_preset"), dict) else {}
    ux_preset: dict[str, str] = {}
    if raw_preset.get("intensity") in ("quick", "balanced", "deep"):
        ux_preset["intensity"] = str(raw_preset["intensity"])
    if raw_preset.get("capacity") in ("small", "medium", "large"):
        ux_preset["capacity"] = str(raw_preset["capacity"])
    if raw_preset.get("exploration") in ("safe", "balanced", "bold"):
        ux_preset["exploration"] = str(raw_preset["exploration"])
    if raw_preset.get("workload") in UX_WORKLOAD_SHAPES:
        ux_preset["workload"] = str(raw_preset["workload"])
    if isinstance(raw_preset.get("strategy"), str) and raw_preset["strategy"].strip():
        ux_preset["strategy"] = raw_preset["strategy"].strip()[:200]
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
    if steering_note:
        normalized["steering_note"] = steering_note
    if ux_preset:
        normalized["ux_preset"] = ux_preset
    if isinstance(payload.get("_inherited_baseline"), dict):
        normalized["_inherited_baseline"] = dict(payload["_inherited_baseline"])
    if tmpl:
        normalized["template"] = tmpl["id"]
    if proposer_model:
        normalized["proposer_model"] = str(proposer_model)

    intensity = ux_preset.get("intensity")
    if loop == "autoresearch":
        code = str(payload.get("code") or tmpl_starter.get("code") or STARTER_AUTORESEARCH_CODE)
        if not code.strip() or len(code.encode()) > 40_000:
            raise MethodError("code must be 1 to 40,000 bytes.")
        normalized["code"] = code
        default_sec = tmpl_starter.get("time_budget_sec", 20)
        if "time_budget_sec" not in payload and intensity == "quick":
            default_sec = max(10, min(default_sec, 10))
        elif "time_budget_sec" not in payload and intensity == "deep":
            default_sec = max(default_sec, 30)
        normalized["time_budget_sec"] = max(8, min(120, int(payload.get("time_budget_sec", default_sec))))
    elif loop == "kernel-evolve":
        ref = str(payload.get("reference_code") or tmpl_starter.get("reference_code") or STARTER_KERNEL_REFERENCE)
        cand = str(payload.get("candidate_code") or tmpl_starter.get("candidate_code") or ref.replace("reference_op", "candidate_op"))
        if "def reference_op" not in ref:
            raise MethodError("reference_code must define reference_op(x).")
        if "def candidate_op" not in cand:
            raise MethodError("candidate_code must define candidate_op(x).")
        normalized["reference_code"] = ref
        normalized["candidate_code"] = cand
        preset_shapes = UX_WORKLOAD_SHAPES.get(ux_preset.get("workload", ""))
        normalized["shapes"] = payload.get("shapes") or preset_shapes or tmpl_starter.get("shapes") or [[256, 1024], [1024, 2048], [2048, 4096]]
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
            def_steps = starter.get("steps", 6)
            def_lr = starter.get("lr", 5e-4)
            if "steps" not in payload and intensity == "quick":
                def_steps = 4
            elif "steps" not in payload and intensity == "deep":
                def_steps = 8
            normalized["steps"] = max(1, min(16, int(payload.get("steps", def_steps))))
            normalized["group_size"] = max(2, min(6, int(payload.get("group_size", starter.get("group_size", 4)))))
            normalized["lr"] = float(payload.get("lr", def_lr))
            if "lora_r" in payload:
                normalized["lora_r"] = max(8, min(64, int(payload["lora_r"])))
            elif intensity == "deep":
                normalized["lora_r"] = 32
        else:
            def_epochs = starter.get("epochs", 6)
            def_lr = starter.get("lr", 4e-4)
            if "epochs" not in payload and intensity == "quick":
                def_epochs = 4
            elif "epochs" not in payload and intensity == "deep":
                def_epochs = 9
            normalized["epochs"] = max(1, min(12, int(payload.get("epochs", def_epochs))))
            normalized["lr"] = float(payload.get("lr", def_lr))
            if "lora_r" in payload:
                normalized["lora_r"] = max(8, min(64, int(payload["lora_r"])))
            elif intensity == "deep":
                normalized["lora_r"] = 32

    return normalized


# ---------------------------------------------------------------------------
# Outer RSI execution for each Deep-Learning loop (calls proposer + Modal GPU)
# ---------------------------------------------------------------------------

ProposeFn = Callable[[list[dict[str, str]]], str]
GpuEvalFn = Callable[[str, dict], dict]
ProgressFn = Callable[[dict], None]
ConsumeSteeringFn = Callable[[int], list[dict]]


def execute_dl_loop(
    request: dict,
    *,
    propose: ProposeFn,
    gpu_eval: GpuEvalFn,
    check: Callable[[], None],
    progress: ProgressFn,
    is_demo_proposer: bool = False,
    meta_guidance: dict | None = None,
    consume_steering: ConsumeSteeringFn | None = None,
) -> dict:
    loop = request["loop"]
    guidance_text = str((meta_guidance or {}).get("guidance_prompt") or "").strip()
    steer_fn = consume_steering or (lambda _trial_id: [])
    if loop == "autoresearch":
        return _run_autoresearch(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text, steer_fn)
    if loop == "kernel-evolve":
        return _run_kernel_evolve(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text, steer_fn)
    if loop == "rlvr-grpo":
        return _run_rlvr_grpo(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text, steer_fn)
    if loop == "selfplay-sft":
        return _run_selfplay_sft(request, propose, gpu_eval, check, progress, is_demo_proposer, guidance_text, steer_fn)
    raise MethodError(f"Unsupported deep-learning loop: {loop}")


def _with_guidance(sys_prompt: str, guidance_text: str, steering_text: str = "") -> str:
    parts = [sys_prompt]
    if guidance_text:
        parts.append(guidance_text)
    if steering_text:
        parts.append(steering_text)
    return "\n\n".join(parts)


def _run_autoresearch(
    request, propose, gpu_eval, check, progress, is_demo_proposer,
    guidance_text: str = "", consume_steering: ConsumeSteeringFn = lambda _tid: [],
) -> dict:
    baseline_code = request["code"]
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []
    baseline_loss_ref: float | None = None

    def report(stage: str, best_val: float | None, active_trial: dict | None = None) -> None:
        check()
        ev = {
            "stage": stage, "trials": len(trials), "planned_trials": max_trials + 1,
            "baseline_metric": baseline_loss_ref,
            "best_metric": best_val, "direction": "lower",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [_trace_entry(t) for t in trials],
        }
        if active_trial is not None:
            ev["active_trial"] = active_trial
        progress(ev)

    inherited = request.get("_inherited_baseline") if isinstance(request.get("_inherited_baseline"), dict) else None
    if inherited and isinstance(inherited.get("metric"), (int, float)):
        baseline_loss = float(inherited["metric"])
        baseline_loss_ref = baseline_loss
        gpu_name = str(inherited.get("gpu_name") or gpu_name)
        trials.append({
            "id": 0, "parent_trial_id": None, "status": "kept", "metric": baseline_loss, "val_loss": baseline_loss,
            "steps": inherited.get("steps"), "params": inherited.get("params"),
            "hypothesis": "Branched from verified parent node",
            "plain_summary": "Starting from your chosen canvas node",
            "change_tags": ["Branched Base"],
            "gpu_seconds": 0.0, "logs": "", "diff": "", "code_snapshot": baseline_code,
        })
    else:
        report("baseline_gpu", None, active_trial={
            "id": 0, "parent_trial_id": None, "phase": "evaluating_gpu",
            "hypothesis": "Measuring starting PyTorch model on GPU",
            "plain_summary": "Training baseline PyTorch model on cloud GPU",
            "change_tags": ["Baseline"], "started_at": time.time(),
        })
        base_res = gpu_eval("autoresearch", {"code": baseline_code, "time_budget_sec": request["time_budget_sec"], "seed": request["seed"]})
        gpu_seconds_total += float(base_res.get("gpu_seconds") or 0.0)
        gpu_name = base_res.get("gpu_name") or gpu_name
        if not base_res.get("ok"):
            raise MethodError(f"Baseline train.py failed on GPU: {base_res.get('error')} | {base_res.get('logs', '')[-500:]}")
        baseline_loss = float(base_res["val_loss"])
        baseline_loss_ref = baseline_loss
        trials.append({
            "id": 0, "parent_trial_id": None, "status": "kept", "metric": baseline_loss, "val_loss": baseline_loss,
            "steps": base_res.get("steps"), "params": base_res.get("params"),
            "hypothesis": "Baseline train.py",
            "plain_summary": "Starting baseline PyTorch script",
            "change_tags": ["Baseline"],
            "gpu_seconds": base_res.get("gpu_seconds"),
            "logs": (base_res.get("logs") or "")[-1200:], "diff": "", "code_snapshot": baseline_code,
        })

    best_loss = baseline_loss
    best_code = baseline_code
    best_trial_id = 0
    report("propose", best_loss)

    tmpl = get_gallery_model(request.get("template"))
    ar_mutations = (tmpl.get("demo_mutations") if tmpl else None) or _DEMO_AUTORESEARCH_MUTATIONS
    base_steer_note = str(request.get("steering_note") or "").strip()
    ux_preset = request.get("ux_preset")
    target_reached = target is not None and best_loss <= target
    for trial_id in range(1, max_trials + 1):
        if target_reached:
            break
        check()
        live_notes = consume_steering(trial_id)
        steer_text = _format_steering_guidance(base_steer_note if trial_id == 1 else "", ux_preset, live_notes)
        steered_texts = [n["text"] for n in live_notes if n.get("text")]
        if trial_id == 1 and base_steer_note:
            steered_texts.insert(0, base_steer_note)
        parent_id = best_trial_id
        report(f"propose_trial_{trial_id}", best_loss, active_trial={
            "id": trial_id, "parent_trial_id": parent_id, "phase": "proposing",
            "hypothesis": steered_texts[-1] if steered_texts else "Designing next PyTorch upgrade...",
            "plain_summary": f"Applying your note: {steered_texts[-1][:90]}" if steered_texts else "AI researcher proposing next upgrade...",
            "change_tags": ["Steered"] if steered_texts else ["Proposing"],
            "steered": bool(steered_texts), "started_at": time.time(),
        })
        try:
            if is_demo_proposer:
                idx = min(trial_id - 1, len(ar_mutations) - 1)
                hypothesis, mutator = ar_mutations[idx]
                if steered_texts:
                    hypothesis = f"{hypothesis} (steered: {steered_texts[-1][:80]})"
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
                    'Return valid JSON only: {"hypothesis": "short plain-English reason", "code": "complete train.py source"}'
                )
                user_msg = json.dumps({
                    "goal": request.get("goal") or "Minimize held-out val_loss",
                    "best_val_loss": best_loss,
                    "history": history_brief,
                    "best_code": best_code,
                }, ensure_ascii=False)
                hypothesis, cand_code = _extract_code_response(propose([
                    {"role": "system", "content": _with_guidance(sys_prompt, guidance_text, steer_text)},
                    {"role": "user", "content": user_msg},
                ]))
        except Exception as exc:
            trials.append({
                "id": trial_id, "parent_trial_id": parent_id, "status": "invalid", "metric": None,
                "hypothesis": "Invalid proposal", "plain_summary": _plain_summary("autoresearch", "", status="failed", error=str(exc)),
                "change_tags": ["Skipped"], "steered_notes": steered_texts, "error": str(exc),
            })
            continue

        diff_from_best = _code_diff(best_code, cand_code, "train.py")
        tags = _extract_change_tags("autoresearch", hypothesis, diff_from_best, steered=bool(steered_texts))
        summary = _plain_summary("autoresearch", hypothesis)
        report(f"gpu_trial_{trial_id}", best_loss, active_trial={
            "id": trial_id, "parent_trial_id": parent_id, "phase": "evaluating_gpu",
            "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
            "steered": bool(steered_texts), "started_at": time.time(),
        })
        ev = gpu_eval("autoresearch", {"code": cand_code, "time_budget_sec": request["time_budget_sec"], "seed": request["seed"]})
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        if not ev.get("ok"):
            trials.append({
                "id": trial_id, "parent_trial_id": parent_id, "status": "failed", "metric": None,
                "hypothesis": hypothesis, "plain_summary": _plain_summary("autoresearch", hypothesis, status="failed", error=ev.get("error")),
                "change_tags": tags, "steered_notes": steered_texts,
                "error": ev.get("error"), "gpu_seconds": ev.get("gpu_seconds"), "logs": (ev.get("logs") or "")[-1200:],
                "code_snapshot": cand_code,
            })
            continue
        loss = float(ev["val_loss"])
        kept = loss < best_loss - 1e-5
        trials.append({
            "id": trial_id, "parent_trial_id": parent_id, "status": "kept" if kept else "discarded",
            "metric": loss, "val_loss": loss, "steps": ev.get("steps"), "params": ev.get("params"),
            "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
            "steered_notes": steered_texts, "gpu_seconds": ev.get("gpu_seconds"),
            "logs": (ev.get("logs") or "")[-1200:], "diff": diff_from_best[:4000], "code_snapshot": cand_code,
        })
        if kept:
            best_loss = loss
            best_code = cand_code
            best_trial_id = trial_id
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
        "best_trial_id": best_trial_id,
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


def _run_kernel_evolve(
    request, propose, gpu_eval, check, progress, is_demo_proposer,
    guidance_text: str = "", consume_steering: ConsumeSteeringFn = lambda _tid: [],
) -> dict:
    ref_code = request["reference_code"]
    base_cand = request["candidate_code"]
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []
    base_speedup_ref: float | None = None

    def report(stage: str, best_sp: float | None, active_trial: dict | None = None) -> None:
        check()
        ev = {
            "stage": stage, "trials": len(trials), "planned_trials": max_trials + 1,
            "baseline_metric": base_speedup_ref,
            "best_metric": best_sp, "direction": "higher",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [_trace_entry(t) for t in trials],
        }
        if active_trial is not None:
            ev["active_trial"] = active_trial
        progress(ev)

    inherited = request.get("_inherited_baseline") if isinstance(request.get("_inherited_baseline"), dict) else None
    if inherited and isinstance(inherited.get("metric"), (int, float)):
        base_speedup = float(inherited["metric"])
        base_speedup_ref = base_speedup
        best_ms = float(inherited.get("candidate_ms") or 1.0)
        ref_ms = float(inherited.get("baseline_ms") or best_ms * max(base_speedup, 0.01))
        best_diff = float(inherited.get("max_abs_diff") or 0.0)
        gpu_name = str(inherited.get("gpu_name") or gpu_name)
        trials.append({
            "id": 0, "parent_trial_id": None, "status": "kept", "metric": base_speedup, "speedup": base_speedup,
            "baseline_ms": ref_ms, "candidate_ms": best_ms, "max_abs_diff": best_diff,
            "hypothesis": "Branched from verified parent kernel",
            "plain_summary": "Starting from your chosen GPU kernel node",
            "change_tags": ["Branched Base"], "gpu_seconds": 0.0, "diff": "", "code_snapshot": base_cand,
        })
    else:
        report("baseline_gpu", None, active_trial={
            "id": 0, "parent_trial_id": None, "phase": "evaluating_gpu",
            "hypothesis": "Benchmarking original PyTorch op on CUDA",
            "plain_summary": "Measuring original PyTorch GPU speed",
            "change_tags": ["Baseline"], "started_at": time.time(),
        })
        base_res = gpu_eval("kernel-evolve", {
            "reference_code": ref_code, "candidate_code": base_cand,
            "shapes": request["shapes"], "dtype": request["dtype"],
        })
        gpu_seconds_total += float(base_res.get("gpu_seconds") or 0.0)
        gpu_name = base_res.get("gpu_name") or gpu_name
        if not base_res.get("ok"):
            raise MethodError(f"Baseline kernel failed verification on GPU: {base_res.get('error')}")
        base_speedup = float(base_res["speedup"])
        base_speedup_ref = base_speedup
        best_ms = float(base_res["candidate_ms"])
        ref_ms = float(base_res["baseline_ms"])
        best_diff = float(base_res["max_abs_diff"])
        trials.append({
            "id": 0, "parent_trial_id": None, "status": "kept", "metric": base_speedup, "speedup": base_speedup,
            "baseline_ms": ref_ms, "candidate_ms": best_ms, "max_abs_diff": best_diff,
            "hypothesis": "Baseline unfused op",
            "plain_summary": "Original unfused PyTorch operation",
            "change_tags": ["Baseline"], "gpu_seconds": base_res.get("gpu_seconds"), "diff": "", "code_snapshot": base_cand,
        })

    best_speedup = base_speedup
    best_code = base_cand
    best_trial_id = 0

    tmpl = get_gallery_model(request.get("template"))
    demo_kernels = (tmpl.get("demo_kernels") if tmpl else None) or [
        ("Fuse RMSNorm + SiLU into a single-pass @triton.jit GPU kernel", _DEMO_TRITON_KERNEL_V1),
        ("Tune Triton kernel with fast exp sigmoid & higher warp occupancy (num_warps=8)", _DEMO_TRITON_KERNEL_V2),
    ]
    base_steer_note = str(request.get("steering_note") or "").strip()
    ux_preset = request.get("ux_preset")
    target_reached = target is not None and best_speedup >= target

    for trial_id in range(1, max_trials + 1):
        if target_reached:
            break
        check()
        live_notes = consume_steering(trial_id)
        steer_text = _format_steering_guidance(base_steer_note if trial_id == 1 else "", ux_preset, live_notes)
        steered_texts = [n["text"] for n in live_notes if n.get("text")]
        if trial_id == 1 and base_steer_note:
            steered_texts.insert(0, base_steer_note)
        parent_id = best_trial_id
        report(f"propose_trial_{trial_id}", best_speedup, active_trial={
            "id": trial_id, "parent_trial_id": parent_id, "phase": "proposing",
            "hypothesis": steered_texts[-1] if steered_texts else "Writing faster fused Triton kernel...",
            "plain_summary": f"Applying your note: {steered_texts[-1][:90]}" if steered_texts else "Synthesizing fused Triton GPU kernel...",
            "change_tags": ["Steered"] if steered_texts else ["Proposing"],
            "steered": bool(steered_texts), "started_at": time.time(),
        })
        try:
            if is_demo_proposer:
                hypothesis, cand_code = demo_kernels[min(trial_id - 1, len(demo_kernels) - 1)]
                if steered_texts:
                    hypothesis = f"{hypothesis} (steered: {steered_texts[-1][:80]})"
            else:
                sys_prompt = (
                    "You are an expert GPU kernel engineer running AlphaEvolve-style kernel optimization on Modal GPU.\n"
                    "Write a faster `candidate_op(x)` (using `@triton.jit` fused GPU kernels or optimized PyTorch) that matches "
                    "`reference_op(x)` within rtol=1e-2, atol=1e-2 across all tested tensor shapes and maximizes speedup.\n"
                    'Return valid JSON only: {"hypothesis": "short plain-English optimization summary", "code": "complete Python source defining candidate_op(x)"}'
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
                    {"role": "system", "content": _with_guidance(sys_prompt, guidance_text, steer_text)},
                    {"role": "user", "content": user_msg},
                ]))
        except Exception as exc:
            trials.append({
                "id": trial_id, "parent_trial_id": parent_id, "status": "invalid", "metric": None,
                "hypothesis": "Invalid proposal", "plain_summary": _plain_summary("kernel-evolve", "", status="failed", error=str(exc)),
                "change_tags": ["Skipped"], "steered_notes": steered_texts, "error": str(exc),
            })
            continue

        diff_text = _code_diff(best_code, cand_code, "kernel.py")
        tags = _extract_change_tags("kernel-evolve", hypothesis, diff_text, steered=bool(steered_texts))
        summary = _plain_summary("kernel-evolve", hypothesis)
        report(f"gpu_trial_{trial_id}", best_speedup, active_trial={
            "id": trial_id, "parent_trial_id": parent_id, "phase": "evaluating_gpu",
            "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
            "steered": bool(steered_texts), "started_at": time.time(),
        })
        ev = gpu_eval("kernel-evolve", {
            "reference_code": ref_code, "candidate_code": cand_code,
            "shapes": request["shapes"], "dtype": request["dtype"],
        })
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        if not ev.get("ok"):
            trials.append({
                "id": trial_id, "parent_trial_id": parent_id, "status": "failed", "metric": None,
                "hypothesis": hypothesis, "plain_summary": _plain_summary("kernel-evolve", hypothesis, status="failed", error=ev.get("error")),
                "change_tags": tags, "steered_notes": steered_texts,
                "error": ev.get("error"), "gpu_seconds": ev.get("gpu_seconds"), "logs": (ev.get("logs") or "")[-1000:],
                "code_snapshot": cand_code,
            })
            continue
        sp = float(ev["speedup"])
        kept = sp > best_speedup + 0.02
        trials.append({
            "id": trial_id, "parent_trial_id": parent_id, "status": "kept" if kept else "discarded",
            "metric": sp, "speedup": sp, "baseline_ms": ev["baseline_ms"],
            "candidate_ms": ev["candidate_ms"], "max_abs_diff": ev["max_abs_diff"],
            "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
            "steered_notes": steered_texts, "gpu_seconds": ev.get("gpu_seconds"), "diff": diff_text[:4000],
            "code_snapshot": cand_code,
        })
        if kept:
            best_speedup = sp
            best_ms = float(ev["candidate_ms"])
            best_diff = float(ev["max_abs_diff"])
            best_code = cand_code
            best_trial_id = trial_id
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
        "best_trial_id": best_trial_id,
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


def _run_rlvr_grpo(
    request, propose, gpu_eval, check, progress, is_demo_proposer,
    guidance_text: str = "", consume_steering: ConsumeSteeringFn = lambda _tid: [],
) -> dict:
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []
    best_result: dict | None = None
    best_score = -1.0
    best_trial_id = 0
    baseline_score_ref: float | None = None
    train_cases = [dict(c) for c in request["task"]["train"]]

    base_lora_r = int(request.get("lora_r", 16))
    configs = [
        {"steps": request["steps"], "group_size": request["group_size"], "lr": request["lr"], "lora_r": base_lora_r, "temperature": 0.7, "kl_beta": 0.02, "hypothesis": "Initial GRPO LoRA run"},
        {"steps": min(10, request["steps"] + 2), "group_size": request["group_size"], "lr": request["lr"] * 1.5, "lora_r": max(32, base_lora_r), "temperature": 0.85, "kl_beta": 0.01, "hypothesis": "Higher LoRA rank (r=32), stronger LR & more GRPO steps"},
    ]
    base_steer_note = str(request.get("steering_note") or "").strip()
    ux_preset = request.get("ux_preset")

    for trial_id in range(1, max_trials + 1):
        check()
        live_notes = consume_steering(trial_id)
        added_from_user = 0
        seen_inputs = {c["input"].casefold() for c in train_cases}
        for note in live_notes:
            for ex in note.get("added_examples") or []:
                if ex["input"].casefold() not in seen_inputs and len(train_cases) < 32:
                    train_cases.append({"input": ex["input"], "expected": ex.get("expected", "")})
                    seen_inputs.add(ex["input"].casefold())
                    added_from_user += 1
        steer_text = _format_steering_guidance(base_steer_note if trial_id == 1 else "", ux_preset, live_notes)
        steered_texts = [n["text"] for n in live_notes if n.get("text")]
        if trial_id == 1 and base_steer_note:
            steered_texts.insert(0, base_steer_note)
        parent_id = best_trial_id

        if trial_id <= len(configs) and (is_demo_proposer or (trial_id == 1 and not steered_texts)):
            cfg = dict(configs[trial_id - 1])
            hypothesis = cfg.pop("hypothesis")
            if steered_texts:
                hypothesis = f"{hypothesis} (steered: {steered_texts[-1][:80]})"
            if added_from_user:
                hypothesis = f"{hypothesis} (+{added_from_user} user examples)"
        else:
            progress({
                "stage": f"propose_grpo_trial_{trial_id}", "trials": len(trials), "planned_trials": max_trials,
                "baseline_metric": baseline_score_ref,
                "best_metric": None if best_score < 0 else best_score, "direction": "higher",
                "gpu_seconds": round(gpu_seconds_total, 2),
                "trace": [_trace_entry(t) for t in trials],
                "active_trial": {
                    "id": trial_id, "parent_trial_id": parent_id, "phase": "proposing",
                    "hypothesis": steered_texts[-1] if steered_texts else "Tuning RL policy settings...",
                    "plain_summary": f"Applying your note: {steered_texts[-1][:90]}" if steered_texts else "Selecting next RL training strategy...",
                    "change_tags": ["Steered"] if steered_texts else ["Proposing"],
                    "steered": bool(steered_texts), "started_at": time.time(),
                },
            })
            sys_prompt = (
                "You tune RLVR/GRPO LoRA hyperparameters for a small Qwen model on GPU. "
                "Given past trial holdout scores and train reward curves, propose improved settings: "
                '{"hypothesis": "short plain-English explanation", "lr": 3e-4, "steps": 6, "group_size": 4, "lora_r": 32, "temperature": 0.8, "kl_beta": 0.01}. '
                "Return valid JSON only."
            )
            reply = propose([
                {"role": "system", "content": _with_guidance(sys_prompt, guidance_text, steer_text)},
                {"role": "user", "content": json.dumps({"best_score": best_score, "trials": trials[-4:]})},
            ])
            parsed = _json_object(reply) or {}
            hypothesis = str(parsed.get("hypothesis") or f"Tuned GRPO config #{trial_id}")
            cfg = {
                "steps": max(2, min(12, int(parsed.get("steps", request["steps"] + 2)))),
                "group_size": max(2, min(6, int(parsed.get("group_size", request["group_size"])))),
                "lr": max(1e-5, min(2e-3, float(parsed.get("lr", request["lr"])))),
                "lora_r": max(8, min(64, int(parsed.get("lora_r", base_lora_r)))),
                "temperature": max(0.3, min(1.2, float(parsed.get("temperature", 0.8)))),
                "kl_beta": max(0.0, min(0.1, float(parsed.get("kl_beta", 0.02)))),
            }

        tags = _extract_change_tags("rlvr-grpo", hypothesis, config=cfg, added_count=added_from_user, steered=bool(steered_texts))
        summary = _plain_summary("rlvr-grpo", hypothesis)
        progress({
            "stage": f"grpo_gpu_trial_{trial_id}", "trials": len(trials), "planned_trials": max_trials,
            "baseline_metric": baseline_score_ref,
            "best_metric": None if best_score < 0 else best_score, "direction": "higher",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [_trace_entry(t) for t in trials],
            "active_trial": {
                "id": trial_id, "parent_trial_id": parent_id, "phase": "evaluating_gpu",
                "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
                "steered": bool(steered_texts), "started_at": time.time(),
            },
        })
        ev = gpu_eval("rlvr-grpo", {
            "base_model": request["base_model"],
            "system_prompt": request["system_prompt"],
            "train": train_cases,
            "holdout": request["task"]["holdout"],
            "objective": request["objective"],
            "scoring": request["scoring"],
            "config": cfg,
        })
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        gpu_name = ev.get("gpu_name") or gpu_name
        if not ev.get("ok"):
            trials.append({
                "id": trial_id, "parent_trial_id": parent_id, "status": "failed", "metric": None,
                "hypothesis": hypothesis, "plain_summary": _plain_summary("rlvr-grpo", hypothesis, status="failed", error=ev.get("error")),
                "change_tags": tags, "steered_notes": steered_texts, "config": cfg, "error": ev.get("error"),
            })
            continue
        if baseline_score_ref is None:
            baseline_score_ref = float(ev["baseline_score"])
        score = float(ev["candidate_score"])
        kept = score > best_score
        trials.append({
            "id": trial_id, "parent_trial_id": parent_id, "status": "kept" if kept else "discarded",
            "metric": score, "baseline_score": ev["baseline_score"], "candidate_score": score,
            "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
            "steered_notes": steered_texts, "config": cfg, "step_history": ev.get("step_history"),
            "train_cases_snapshot": [dict(c) for c in train_cases],
            "checkpoint_id": ev.get("checkpoint_id"), "gpu_seconds": ev.get("gpu_seconds"),
        })
        if kept:
            best_score = score
            best_result = ev
            best_trial_id = trial_id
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
        "best_trial_id": best_trial_id,
        "evidence": evidence,
        "checkpoint_id": best_result["checkpoint_id"],
        "artifact_bytes": best_result.get("artifact_bytes"),
        "download_filename": f"{best_result['checkpoint_id']}.zip",
        "fixed_cases": best_result.get("fixed_cases", []),
        "regressed_cases": best_result.get("regressed_cases", []),
        "trials": trials,
    }


def _run_selfplay_sft(
    request, propose, gpu_eval, check, progress, is_demo_proposer,
    guidance_text: str = "", consume_steering: ConsumeSteeringFn = lambda _tid: [],
) -> dict:
    max_trials = request["max_trials"]
    target = request.get("target_score")
    gpu_seconds_total = 0.0
    gpu_name = request["gpu"]
    trials: list[dict] = []
    train_pairs = [{"input": c["input"], "target": c.get("expected", "")} for c in request["task"]["train"]]
    best_result: dict | None = None
    best_score = -1.0
    best_trial_id = 0
    baseline_score_ref: float | None = None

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
    base_steer_note = str(request.get("steering_note") or "").strip()
    ux_preset = request.get("ux_preset")
    lora_r = int(request.get("lora_r", 16))

    for trial_id in range(1, max_trials + 1):
        check()
        live_notes = consume_steering(trial_id)
        added_pairs: list[dict] = []
        seen = {p["input"].casefold() for p in train_pairs}
        for note in live_notes:
            for ex in note.get("added_examples") or []:
                if ex["input"].casefold() not in seen:
                    pair = {"input": ex["input"], "target": ex.get("expected", "")}
                    train_pairs.append(pair)
                    added_pairs.append(pair)
                    seen.add(ex["input"].casefold())

        steer_text = _format_steering_guidance(base_steer_note if trial_id == 1 else "", ux_preset, live_notes)
        steered_texts = [n["text"] for n in live_notes if n.get("text")]
        if trial_id == 1 and base_steer_note:
            steered_texts.insert(0, base_steer_note)
        parent_id = best_trial_id
        hypothesis = "Seed LoRA fine-tuning on initial training pairs"
        if trial_id == 1 and steered_texts:
            hypothesis = f"Targeted LoRA fine-tuning ({steered_texts[-1][:80]})"
        elif trial_id == 1 and added_pairs:
            hypothesis = f"Fine-tuning with +{len(added_pairs)} new user examples"

        if trial_id > 1 or (trial_id == 1 and steered_texts and not is_demo_proposer):
            if trial_id > 1:
                failures = (best_result or {}).get("train_failures") or []
                if is_demo_proposer:
                    added = demo_extra_pairs
                    hypothesis = f"Self-play round {trial_id}: augmented with {len(added)} hard disambiguation pairs"
                    if steered_texts:
                        hypothesis = f"{hypothesis} (steered: {steered_texts[-1][:70]})"
                else:
                    progress({
                        "stage": f"propose_selfplay_trial_{trial_id}", "trials": len(trials), "planned_trials": max_trials,
                        "baseline_metric": baseline_score_ref,
                        "best_metric": None if best_score < 0 else best_score, "direction": "higher",
                        "gpu_seconds": round(gpu_seconds_total, 2),
                        "trace": [_trace_entry(t) for t in trials],
                        "active_trial": {
                            "id": trial_id, "parent_trial_id": parent_id, "phase": "proposing",
                            "hypothesis": steered_texts[-1] if steered_texts else "Generating targeted practice examples...",
                            "plain_summary": f"Synthesizing examples for: {steered_texts[-1][:85]}" if steered_texts else "Creating tricky practice examples for mistakes...",
                            "change_tags": ["Steered"] if steered_texts else ["Proposing"],
                            "steered": bool(steered_texts), "started_at": time.time(),
                        },
                    })
                    sys_prompt = (
                        "You are the teacher in a recursive self-play distillation loop. "
                        "Given the task prompt, existing training pairs, and the student model's recent mistakes, "
                        "generate 6 NEW high-leverage, tricky training pairs targeting those exact failure modes "
                        '(never copy holdout). Return JSON only: {"hypothesis": "short plain-English summary", "pairs": [{"input": "...", "target": "..."}]}'
                    )
                    reply = propose([
                        {"role": "system", "content": _with_guidance(sys_prompt, guidance_text, steer_text)},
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
                for p in added:
                    if p["input"].casefold() not in seen:
                        train_pairs.append(p)
                        added_pairs.append(p)
                        seen.add(p["input"].casefold())

        cfg = {"epochs": request["epochs"], "lr": request["lr"], "lora_r": lora_r}
        tags = _extract_change_tags("selfplay-sft", hypothesis, config=cfg, added_count=len(added_pairs), steered=bool(steered_texts))
        summary = _plain_summary("selfplay-sft", hypothesis)
        progress({
            "stage": f"selfplay_gpu_trial_{trial_id}", "trials": len(trials), "planned_trials": max_trials,
            "baseline_metric": baseline_score_ref,
            "best_metric": None if best_score < 0 else best_score, "direction": "higher",
            "gpu_seconds": round(gpu_seconds_total, 2),
            "trace": [_trace_entry(t) for t in trials],
            "active_trial": {
                "id": trial_id, "parent_trial_id": parent_id, "phase": "evaluating_gpu",
                "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
                "steered": bool(steered_texts), "started_at": time.time(),
            },
        })
        ev = gpu_eval("selfplay-sft", {
            "base_model": request["base_model"],
            "system_prompt": request["system_prompt"],
            "train_pairs": train_pairs,
            "holdout": request["task"]["holdout"],
            "objective": request["objective"],
            "scoring": request["scoring"],
            "config": cfg,
        })
        gpu_seconds_total += float(ev.get("gpu_seconds") or 0.0)
        gpu_name = ev.get("gpu_name") or gpu_name
        if not ev.get("ok"):
            trials.append({
                "id": trial_id, "parent_trial_id": parent_id, "status": "failed", "metric": None,
                "hypothesis": hypothesis, "plain_summary": _plain_summary("selfplay-sft", hypothesis, status="failed", error=ev.get("error")),
                "change_tags": tags, "steered_notes": steered_texts, "config": cfg, "error": ev.get("error"),
            })
            continue
        if baseline_score_ref is None:
            baseline_score_ref = float(ev["baseline_score"])
        score = float(ev["candidate_score"])
        kept = score > best_score
        trials.append({
            "id": trial_id, "parent_trial_id": parent_id, "status": "kept" if kept else "discarded",
            "metric": score, "baseline_score": ev["baseline_score"], "candidate_score": score,
            "train_pairs_count": len(train_pairs), "epoch_losses": ev.get("epoch_losses"),
            "added_pairs": added_pairs[:12],
            "train_pairs_snapshot": [{"input": p["input"], "expected": p["target"]} for p in train_pairs[:32]],
            "config": cfg,
            "hypothesis": hypothesis, "plain_summary": summary, "change_tags": tags,
            "steered_notes": steered_texts, "checkpoint_id": ev.get("checkpoint_id"), "gpu_seconds": ev.get("gpu_seconds"),
        })
        if kept:
            best_score = score
            best_result = ev
            best_trial_id = trial_id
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
        "best_trial_id": best_trial_id,
        "evidence": evidence,
        "checkpoint_id": best_result["checkpoint_id"],
        "artifact_bytes": best_result.get("artifact_bytes"),
        "download_filename": f"{best_result['checkpoint_id']}.zip",
        "fixed_cases": best_result.get("fixed_cases", []),
        "regressed_cases": best_result.get("regressed_cases", []),
        "trials": trials,
    }
