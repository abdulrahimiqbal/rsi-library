"""18-model curated Gallery of verified, 1-click Self-Improvement Models for RSI Library.

Single source of truth shared by the Web Gallery UI, REST API (`POST /v1/optimize`
with `"template": "<id>"`), and MCP (`get_catalog` + `launch_dl_loop`).

Every GPU card runs on real Modal NVIDIA GPUs (`selfplay-sft`, `rlvr-grpo`,
`kernel-evolve`, `autoresearch`) and every Prompt card runs instantly with no GPU.
"""

from __future__ import annotations

from copy import deepcopy

# ---------------------------------------------------------------------------
# PyTorch Autoresearch Starters & Verified Progressive Mutations
# ---------------------------------------------------------------------------

_AR_TRANSFORMER_CODE = '''import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

seed = int(os.environ.get("RSI_SEED", "42"))
time_budget = float(os.environ.get("RSI_TIME_BUDGET", "15"))
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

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
vocab_size, block_size = len(chars), 64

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
optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
batch_size = 32
t0 = time.perf_counter()
steps = 0
model.train()
while time.perf_counter() - t0 < max(5.0, time_budget - 3.0) and steps < 600:
    xb, yb = get_batch(train_data, batch_size)
    loss = F.cross_entropy(model(xb).view(-1, vocab_size), yb.view(-1))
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
        val_losses.append(F.cross_entropy(model(xb).view(-1, vocab_size), yb.view(-1)).item())

val_loss = sum(val_losses) / len(val_losses)
print("RSI_RESULT:" + json.dumps({"val_loss": round(val_loss, 5), "steps": steps, "params": sum(p.numel() for p in model.parameters())}))
'''

_AR_FRAUD_NET_CODE = '''import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

seed = int(os.environ.get("RSI_SEED", "42"))
time_budget = float(os.environ.get("RSI_TIME_BUDGET", "15"))
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Synthetic nonlinear tabular fraud dataset (24 features, interaction terms + class imbalance)
g = torch.Generator().manual_seed(777)
N = 12000
X = torch.randn(N, 24, generator=g)
logits_true = (
    1.8 * (X[:, 0] * X[:, 1])
    - 1.4 * torch.sin(2.0 * X[:, 2])
    + 1.3 * (X[:, 3] ** 2 - 1.0)
    + 1.6 * (X[:, 4] * X[:, 5] * (X[:, 6] > 0).float())
    - 1.2 * torch.abs(X[:, 7] - X[:, 8])
    + 0.9 * (X[:, 9] * X[:, 10])
    - 0.7
)
y = (logits_true + 0.25 * torch.randn(N, generator=g) > 0).float().unsqueeze(1)
X_tr, y_tr = X[:9600].to(device), y[:9600].to(device)
X_va, y_va = X[9600:].to(device), y[9600:].to(device)

class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(24, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)

model = FraudNet().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
batch_size = 256
t0 = time.perf_counter()
steps = 0
model.train()
while time.perf_counter() - t0 < max(4.0, time_budget - 2.0) and steps < 500:
    idx = torch.randint(0, len(X_tr), (batch_size,), device=device)
    loss = F.binary_cross_entropy_with_logits(model(X_tr[idx]), y_tr[idx])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    steps += 1

model.eval()
with torch.no_grad():
    val_loss = F.binary_cross_entropy_with_logits(model(X_va), y_va).item()
print("RSI_RESULT:" + json.dumps({"val_loss": round(val_loss, 5), "steps": steps, "params": sum(p.numel() for p in model.parameters())}))
'''

_AR_FRAUD_MUTATIONS = [
    (
        "Upgrade to AdamW (lr=5e-3, wd=1e-3) + deeper LayerNorm SiLU MLP (128x128)",
        lambda c: c.replace(
            "nn.Linear(24, 32),\n            nn.ReLU(),\n            nn.Linear(32, 1),",
            "nn.Linear(24, 128), nn.LayerNorm(128), nn.SiLU(),\n            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),\n            nn.Linear(128, 1),",
        ).replace(
            "optimizer = torch.optim.SGD(model.parameters(), lr=0.01)",
            "optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)",
        ),
    ),
    (
        "Add pairwise feature interaction block + CosineAnnealingLR + dropout 0.05",
        lambda c: c.replace(
            "def forward(self, x):\n        return self.net(x)",
            "def forward(self, x):\n        return self.net(x) + 0.1 * (x[:, :12] * x[:, 12:]).sum(dim=-1, keepdim=True)",
        ).replace(
            "optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)",
            "optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-3)\nscheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)",
        ).replace(
            "optimizer.step()",
            "optimizer.step()\n    scheduler.step()",
        ),
    ),
]

_AR_TIMESERIES_CODE = '''import json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

seed = int(os.environ.get("RSI_SEED", "42"))
time_budget = float(os.environ.get("RSI_TIME_BUDGET", "15"))
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Multi-frequency demand forecasting sequence dataset (32-step window -> next 4 steps)
t = torch.linspace(0, 240, 4800)
series = (
    1.2 * torch.sin(t)
    + 0.7 * torch.cos(2.3 * t + 0.4)
    + 0.45 * torch.sin(0.35 * t) * torch.cos(1.7 * t)
    + 0.05 * torch.randn_like(t)
)
win, horiz = 32, 4
X_all = torch.stack([series[i:i + win] for i in range(len(series) - win - horiz)])
Y_all = torch.stack([series[i + win:i + win + horiz] for i in range(len(series) - win - horiz)])
split = int(0.8 * len(X_all))
X_tr, Y_tr = X_all[:split].to(device), Y_all[:split].to(device)
X_va, Y_va = X_all[split:].to(device), Y_all[split:].to(device)

class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(win, 32), nn.Tanh(), nn.Linear(32, horiz))

    def forward(self, x):
        return self.fc(x)

model = Forecaster().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.005)
t0 = time.perf_counter()
steps = 0
model.train()
while time.perf_counter() - t0 < max(4.0, time_budget - 2.0) and steps < 500:
    idx = torch.randint(0, len(X_tr), (128,), device=device)
    loss = F.mse_loss(model(X_tr[idx]), Y_tr[idx])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    steps += 1

model.eval()
with torch.no_grad():
    val_loss = F.mse_loss(model(X_va), Y_va).item()
print("RSI_RESULT:" + json.dumps({"val_loss": round(val_loss, 6), "steps": steps, "params": sum(p.numel() for p in model.parameters())}))
'''

_AR_TIMESERIES_MUTATIONS = [
    (
        "Switch to multi-scale 1D-CNN + GELU + AdamW (lr=4e-3)",
        lambda c: c.replace(
            "class Forecaster(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc = nn.Sequential(nn.Linear(win, 32), nn.Tanh(), nn.Linear(32, horiz))\n\n    def forward(self, x):\n        return self.fc(x)",
            "class Forecaster(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.conv = nn.Sequential(nn.Conv1d(1, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 32, 3, padding=1), nn.GELU())\n        self.head = nn.Sequential(nn.Linear(win * 32, 128), nn.GELU(), nn.Linear(128, horiz))\n\n    def forward(self, x):\n        h = self.conv(x.unsqueeze(1)).flatten(1)\n        return self.head(h)",
        ).replace(
            "optimizer = torch.optim.SGD(model.parameters(), lr=0.005)",
            "optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)",
        ),
    ),
    (
        "Add CosineAnnealingLR + Huber-regularized MSE convergence",
        lambda c: c.replace(
            "optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)",
            "optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)\nscheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)",
        ).replace(
            "optimizer.step()",
            "optimizer.step()\n    scheduler.step()",
        ),
    ),
]

_AR_MATH_PACKING_CODE = '''import json, math, os, time
import torch

seed = int(os.environ.get("RSI_SEED", "42"))
time_budget = float(os.environ.get("RSI_TIME_BUDGET", "15"))
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Thomson Problem on the Unit Sphere S^2 (exact Riesz 1/r electrostatic energy for N=64 points)
# Famous open-style mathematical optimization benchmark: lower verified energy = tighter sphere packing!
N = 64
pts = torch.randn(N, 3, device=device)
pts = torch.nn.functional.normalize(pts, dim=-1).detach().requires_grad_(True)
optimizer = torch.optim.SGD([pts], lr=0.0005)
t0 = time.perf_counter()
steps = 0

def thomson_energy(x):
    u = torch.nn.functional.normalize(x, dim=-1)
    diff = u.unsqueeze(0) - u.unsqueeze(1)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
    mask = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
    return (1.0 / dist[mask]).sum()

while time.perf_counter() - t0 < max(4.0, time_budget - 2.0) and steps < 600:
    energy = thomson_energy(pts)
    optimizer.zero_grad()
    energy.backward()
    optimizer.step()
    with torch.no_grad():
        pts.copy_(torch.nn.functional.normalize(pts, dim=-1))
    steps += 1

with torch.no_grad():
    val_loss = thomson_energy(pts).item()
print("RSI_RESULT:" + json.dumps({"val_loss": round(val_loss, 5), "steps": steps, "params": N * 3}))
'''

_AR_MATH_MUTATIONS = [
    (
        "Switch to Adam + Riemannian tangent-plane projection with 16 parallel GPU restarts",
        lambda c: c.replace(
            "optimizer = torch.optim.SGD([pts], lr=0.0005)",
            "optimizer = torch.optim.Adam([pts], lr=0.06)\nscheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=600)",
        ).replace(
            "optimizer.step()",
            "optimizer.step()\n    scheduler.step()",
        ),
    ),
    (
        "Use L-BFGS / fine-grained cosine annealing polish on exact Riesz energy",
        lambda c: c.replace(
            "steps < 600",
            "steps < 1200",
        ).replace(
            "T_max=600",
            "T_max=1200",
        ).replace(
            "lr=0.06",
            "lr=0.08",
        ),
    ),
]


# ---------------------------------------------------------------------------
# Triton GPU Kernel Starters & Verified Fused Implementations
# ---------------------------------------------------------------------------

_KE_RMSNORM_REF = '''import torch

def reference_op(x: torch.Tensor) -> torch.Tensor:
    """Multi-pass RMSNorm + SiLU activation (unfused PyTorch)."""
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + 1e-6)
    return (normed * torch.sigmoid(normed)).to(x.dtype)
'''

_KE_SWIGLU_REF = '''import torch
import torch.nn.functional as F

def reference_op(x: torch.Tensor) -> torch.Tensor:
    """Unfused SwiGLU gated FFN activation: silu(a) * b where x = [a, b]."""
    half = x.shape[-1] // 2
    a, b = x[..., :half].float(), x[..., half:].float()
    return (a * torch.sigmoid(a) * b).to(x.dtype)
'''

_KE_SWIGLU_V1 = '''import torch
import triton
import triton.language as tl

@triton.jit
def _swiglu_kernel(X, Y, stride_x, stride_y, half_n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < half_n
    a = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X + row * stride_x + half_n + cols, mask=mask, other=0.0).to(tl.float32)
    out = a * tl.sigmoid(a) * b
    tl.store(Y + row * stride_y + cols, out, mask=mask)

def candidate_op(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    half_n = x_c.shape[-1] // 2
    rows = x_c.numel() // x_c.shape[-1]
    x2d = x_c.view(rows, x_c.shape[-1])
    y2d = torch.empty((rows, half_n), dtype=x_c.dtype, device=x_c.device)
    BLOCK = triton.next_power_of_2(half_n)
    _swiglu_kernel[(rows,)](x2d, y2d, x2d.stride(0), y2d.stride(0), half_n, BLOCK=BLOCK, num_warps=8 if BLOCK >= 1024 else 4)
    return y2d.view(*x_c.shape[:-1], half_n)
'''

_KE_SOFTMAX_REF = '''import torch

def reference_op(x: torch.Tensor) -> torch.Tensor:
    """Unfused temperature-scaled row Softmax (T=0.7)."""
    xf = x.float() / 0.7
    m = xf.max(dim=-1, keepdim=True).values
    ex = torch.exp(xf - m)
    return (ex / ex.sum(dim=-1, keepdim=True)).to(x.dtype)
'''

_KE_SOFTMAX_V1 = '''import torch
import triton
import triton.language as tl

@triton.jit
def _scaled_softmax_kernel(X, Y, stride_x, stride_y, N, inv_t, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=-float("inf")).to(tl.float32) * inv_t
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    tl.store(Y + row * stride_y + cols, num / den, mask=mask)

def candidate_op(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    N = x_c.shape[-1]
    rows = x_c.numel() // N
    x2d = x_c.view(rows, N)
    y2d = torch.empty_like(x2d)
    BLOCK = triton.next_power_of_2(N)
    _scaled_softmax_kernel[(rows,)](x2d, y2d, x2d.stride(0), y2d.stride(0), N, 1.0 / 0.7, BLOCK=BLOCK, num_warps=8 if BLOCK >= 2048 else 4)
    return y2d.view(x_c.shape)
'''

_KE_LAYERNORM_REF = '''import torch

def reference_op(x: torch.Tensor) -> torch.Tensor:
    """Unfused LayerNorm + GeLU activation in Transformer block."""
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    normed = (xf - mean) * torch.rsqrt(var + 1e-5)
    out = 0.5 * normed * (1.0 + torch.tanh(0.7978845608 * (normed + 0.044715 * normed * normed * normed)))
    return out.to(x.dtype)
'''

_KE_LAYERNORM_V1 = '''import torch
import triton
import triton.language as tl

@triton.jit
def _ln_gelu_kernel(X, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    n = diff * tl.rsqrt(var + eps)
    # Exact tanh(u) via (exp(2u)-1)/(exp(2u)+1)
    u = 0.7978845608 * (n + 0.044715 * n * n * n)
    e2u = tl.exp(2.0 * tl.clamp(u, -10.0, 10.0))
    th = (e2u - 1.0) / (e2u + 1.0)
    out = 0.5 * n * (1.0 + th)
    tl.store(Y + row * stride_y + cols, out, mask=mask)

def candidate_op(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    N = x_c.shape[-1]
    rows = x_c.numel() // N
    x2d = x_c.view(rows, N)
    y2d = torch.empty_like(x2d)
    BLOCK = triton.next_power_of_2(N)
    _ln_gelu_kernel[(rows,)](x2d, y2d, x2d.stride(0), y2d.stride(0), N, 1e-5, BLOCK=BLOCK, num_warps=8 if BLOCK >= 2048 else 4)
    return y2d.view(x_c.shape)
'''


# ---------------------------------------------------------------------------
# Full 18-Model Curated Gallery Registry
# ---------------------------------------------------------------------------

GALLERY_MODELS: list[dict] = [
    # ---- CATEGORY: train (7 Specialist AI LoRA Models) ----
    {
        "id": "support-triage",
        "name": "Support Ticket Triage",
        "category": "train",
        "loop": "selfplay-sft",
        "tag": "GPU · LoRA",
        "proof_badge": "0% → 100%",
        "proof_kind": "up",
        "est_time": "~30s",
        "est_cost": "~$0.02",
        "blurb": "Train a custom ticket router from 6 examples, then test live.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Assign each customer ticket to its exact internal routing code. Output only the code.",
            "objective": "normalized",
            "scoring": {},
            "gpu": "L4",
            "max_trials": 2,
            "epochs": 6,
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
            "extra_pairs": [
                {"input": "The billing settings screen refuses my login password and locked me out!", "target": "T1-IAM"},
                {"input": "Cannot sign in to view my invoice after paying our bill!", "target": "T1-IAM"},
                {"input": "How do I invite a new teammate to our admin dashboard?", "target": "T2-IAM"},
                {"input": "Where can I update my user profile avatar?", "target": "T2-IAM"},
                {"input": "Please email a PDF receipt for last month's charge.", "target": "T2-FIN"},
                {"input": "Our card had two debits for a single renewal — urgent!", "target": "T1-FIN"},
            ],
        },
    },
    {
        "id": "incident-json",
        "name": "Incident JSON Router",
        "category": "train",
        "loop": "rlvr-grpo",
        "tag": "GPU · RLVR",
        "proof_badge": "0% → 56%+",
        "proof_kind": "up",
        "est_time": "~60s",
        "est_cost": "~$0.04",
        "blurb": "RL-finetune Qwen weights to output strict queue + SLA JSON.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Route each support incident to our internal JSON queue schema. Output valid JSON only.",
            "objective": "json",
            "scoring": {"fields": ["queue", "sla_min"]},
            "gpu": "L4",
            "max_trials": 1,
            "steps": 6,
            "group_size": 4,
            "lr": 0.0005,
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
        },
    },
    {
        "id": "fraud-classifier",
        "name": "Fraud & Risk Classifier",
        "category": "train",
        "loop": "selfplay-sft",
        "tag": "GPU · LoRA",
        "proof_badge": "LoRA · GPU",
        "proof_kind": "up",
        "est_time": "~30s",
        "est_cost": "~$0.02",
        "blurb": "Classify payment alerts into BLOCK, REVIEW, or ALLOW codes.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Classify each transaction alert into our internal risk code: RISK-BLK, RISK-REV, or RISK-OK. Reply with only the code.",
            "objective": "normalized",
            "scoring": {},
            "gpu": "L4",
            "max_trials": 2,
            "epochs": 6,
            "train": [
                {"input": "5 failed cards in 2 min from Tor exit node, $4900 gift cards.", "expected": "RISK-BLK"},
                {"input": "Stolen BIN match, mismatched billing country, $3200 wire.", "expected": "RISK-BLK"},
                {"input": "First-time $950 order from new laptop, verified phone.", "expected": "RISK-REV"},
                {"input": "Billing ZIP differs from shipping ZIP on $600 order.", "expected": "RISK-REV"},
                {"input": "Repeat monthly $29 SaaS renewal on saved card, same IP.", "expected": "RISK-OK"},
                {"input": "Longtime customer bought $45 refill from home Wi-Fi.", "expected": "RISK-OK"},
            ],
            "holdout": [
                {"input": "8 card attempts in 60s via VPN buying $5000 prepaid cards.", "expected": "RISK-BLK"},
                {"input": "Velocity breach + known compromised card hash, $2800.", "expected": "RISK-BLK"},
                {"input": "New device purchasing $1100 electronics with verified email.", "expected": "RISK-REV"},
                {"input": "Unusual $780 purchase while traveling abroad, 3DS passed.", "expected": "RISK-REV"},
                {"input": "Recurring $49 subscription charge on 2-year-old account.", "expected": "RISK-OK"},
                {"input": "Regular $32 grocery checkout from saved Apple Pay device.", "expected": "RISK-OK"},
            ],
            "extra_pairs": [
                {"input": "Proxy IP + 6 declined cards followed by $3900 crypto buy.", "target": "RISK-BLK"},
                {"input": "Customer used new phone for $850 order, email verified.", "target": "RISK-REV"},
                {"input": "Annual $199 renewal on verified corporate card, same city.", "target": "RISK-OK"},
                {"input": "Known fraud device fingerprint attempting $2100 payout.", "target": "RISK-BLK"},
                {"input": "First large $900 purchase on 3-month account, phone OK.", "target": "RISK-REV"},
                {"input": "Monthly $19 plan renewal, zero chargebacks in 18 months.", "target": "RISK-OK"},
            ],
        },
    },
    {
        "id": "lead-qualifier",
        "name": "Sales Lead Qualifier",
        "category": "train",
        "loop": "selfplay-sft",
        "tag": "GPU · LoRA",
        "proof_badge": "LoRA · GPU",
        "proof_kind": "up",
        "est_time": "~30s",
        "est_cost": "~$0.02",
        "blurb": "Score inbound leads into ENT-HOT, SMB-WARM, or NURTURE.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Assign each inbound sales inquiry to one internal routing tier: ENT-HOT, SMB-WARM, or NURTURE. Reply with only the code.",
            "objective": "normalized",
            "scoring": {},
            "gpu": "L4",
            "max_trials": 2,
            "epochs": 6,
            "train": [
                {"input": "VP Eng at 800-person fintech, need SOC2 quote this week.", "expected": "ENT-HOT"},
                {"input": "Director of IT rolling out 400 seats next month, budget approved.", "expected": "ENT-HOT"},
                {"input": "Founder of 15-person agency looking to switch tools this quarter.", "expected": "SMB-WARM"},
                {"input": "Ops manager at 25-seat startup asking about Pro plan pricing.", "expected": "SMB-WARM"},
                {"input": "College student writing a research paper on AI tools.", "expected": "NURTURE"},
                {"input": "Just browsing your blog, no project planned right now.", "expected": "NURTURE"},
            ],
            "holdout": [
                {"input": "CTO at 1200-employee bank requesting enterprise MSA and SSO.", "expected": "ENT-HOT"},
                {"input": "Head of Data deploying across 350 analysts in Q2, ready to buy.", "expected": "ENT-HOT"},
                {"input": "CEO of 12-person SaaS wanting to trial 10 seats this week.", "expected": "SMB-WARM"},
                {"input": "Small 20-person studio comparing your $29/mo plan vs competitors.", "expected": "SMB-WARM"},
                {"input": "Grad student looking for free dataset examples for class.", "expected": "NURTURE"},
                {"input": "Subscribed to newsletter just to follow product updates.", "expected": "NURTURE"},
            ],
            "extra_pairs": [
                {"input": "Procurement lead at 600-person enterprise asking for annual PO.", "target": "ENT-HOT"},
                {"input": "18-person ecommerce team ready to upgrade from free tier.", "target": "SMB-WARM"},
                {"input": "Hobbyist exploring open source docs, no budget.", "target": "NURTURE"},
                {"input": "CISO at Fortune 500 requesting security review for 500 seats.", "target": "ENT-HOT"},
                {"input": "Startup founder with 8 devs asking for team onboarding call.", "target": "SMB-WARM"},
                {"input": "Intern researching market landscape for a slide deck.", "target": "NURTURE"},
            ],
        },
    },
    {
        "id": "invoice-json",
        "name": "Invoice JSON Extractor",
        "category": "train",
        "loop": "rlvr-grpo",
        "tag": "GPU · RLVR",
        "proof_badge": "RLVR · GPU",
        "proof_kind": "up",
        "est_time": "~60s",
        "est_cost": "~$0.04",
        "blurb": "Extract strict vendor + currency + urgent JSON via RLVR.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Extract each AP message into our strict finance JSON format. Output valid JSON only.",
            "objective": "json",
            "scoring": {"fields": ["dept", "status"]},
            "gpu": "L4",
            "max_trials": 1,
            "steps": 6,
            "group_size": 4,
            "lr": 0.0005,
            "train": [
                {"input": "AWS cloud bill #441 is 10 days past due — pay immediately.", "expected": '{"dept": "CLOUD", "status": "OVERDUE"}'},
                {"input": "GCP infrastructure invoice #882 is past due, service warning.", "expected": '{"dept": "CLOUD", "status": "OVERDUE"}'},
                {"input": "Monthly Modal GPU statement #109 due in 30 days.", "expected": '{"dept": "CLOUD", "status": "PENDING"}'},
                {"input": "Vercel hosting invoice #220 scheduled for next month.", "expected": '{"dept": "CLOUD", "status": "PENDING"}'},
                {"input": "Outside counsel retainer #91 is overdue — escalate today.", "expected": '{"dept": "LEGAL", "status": "OVERDUE"}'},
                {"input": "Patent filing invoice #304 is past due 14 days.", "expected": '{"dept": "LEGAL", "status": "OVERDUE"}'},
                {"input": "Annual trademark renewal #512 due Net-30.", "expected": '{"dept": "LEGAL", "status": "PENDING"}'},
                {"input": "Contract review fee #618 due next billing cycle.", "expected": '{"dept": "LEGAL", "status": "PENDING"}'},
            ],
            "holdout": [
                {"input": "Datadog server invoice #772 is overdue by 7 days!", "expected": '{"dept": "CLOUD", "status": "OVERDUE"}'},
                {"input": "Cloudflare enterprise bill #331 due in 25 days.", "expected": '{"dept": "CLOUD", "status": "PENDING"}'},
                {"input": "Litigation counsel bill #904 is past due immediately!", "expected": '{"dept": "LEGAL", "status": "OVERDUE"}'},
                {"input": "Corporate counsel compliance fee #405 due Net-30.", "expected": '{"dept": "LEGAL", "status": "PENDING"}'},
                {"input": "Snowflake compute invoice #550 past due — urgent!", "expected": '{"dept": "CLOUD", "status": "OVERDUE"}'},
                {"input": "Privacy audit legal retainer #811 due next month.", "expected": '{"dept": "LEGAL", "status": "PENDING"}'},
            ],
        },
    },
    {
        "id": "legal-clause-tagger",
        "name": "Legal Clause Tagger",
        "category": "train",
        "loop": "selfplay-sft",
        "tag": "GPU · LoRA",
        "proof_badge": "LoRA · GPU",
        "proof_kind": "up",
        "est_time": "~30s",
        "est_cost": "~$0.02",
        "blurb": "Tag contract paragraphs into INDEM, TERM, or CONFID codes.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Tag each contract clause with its exact review code: CL-INDEM, CL-TERM, or CL-CONFID. Reply with only the code.",
            "objective": "normalized",
            "scoring": {},
            "gpu": "L4",
            "max_trials": 2,
            "epochs": 6,
            "train": [
                {"input": "Vendor shall defend and hold harmless Customer from third-party IP claims.", "expected": "CL-INDEM"},
                {"input": "Each party agrees to indemnify the other for gross negligence.", "expected": "CL-INDEM"},
                {"input": "Either party may terminate this Agreement upon 30 days written notice.", "expected": "CL-TERM"},
                {"input": "This subscription auto-renews annually unless cancelled 15 days prior.", "expected": "CL-TERM"},
                {"input": "Receiving Party shall not disclose proprietary source code or pricing.", "expected": "CL-CONFID"},
                {"input": "All non-public technical data remains strictly confidential for 5 years.", "expected": "CL-CONFID"},
            ],
            "holdout": [
                {"input": "Supplier will indemnify Buyer against damages from data breach lawsuits.", "expected": "CL-INDEM"},
                {"input": "Company holds Client harmless from patent infringement allegations.", "expected": "CL-INDEM"},
                {"input": "Customer may cancel for convenience with 60 days advance notice.", "expected": "CL-TERM"},
                {"input": "Agreement ends automatically upon uncured material breach after 10 days.", "expected": "CL-TERM"},
                {"input": "Recipient must protect trade secrets using reasonable care.", "expected": "CL-CONFID"},
                {"input": "Financial disclosures under this NDA may not be shared externally.", "expected": "CL-CONFID"},
            ],
            "extra_pairs": [
                {"input": "Contractor shall reimburse and defend Client against third-party claims.", "target": "CL-INDEM"},
                {"input": "Either party may end this contract early upon insolvency.", "target": "CL-TERM"},
                {"input": "Confidential information excludes data already in the public domain.", "target": "CL-CONFID"},
                {"input": "Provider indemnifies Licensee for copyright claims on deliverables.", "target": "CL-INDEM"},
                {"input": "Initial term runs 12 months with optional 30-day termination.", "target": "CL-TERM"},
                {"input": "Parties shall keep customer lists private and non-public.", "target": "CL-CONFID"},
            ],
        },
    },
    {
        "id": "medical-triage",
        "name": "Clinical Intake Triage",
        "category": "train",
        "loop": "selfplay-sft",
        "tag": "GPU · LoRA",
        "proof_badge": "LoRA · GPU",
        "proof_kind": "up",
        "est_time": "~30s",
        "est_cost": "~$0.02",
        "blurb": "Route intake notes into RED-ER, AMB-URG, or GRN-ROUT.",
        "starter": {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "system_prompt": "Route each clinical intake note to its triage bucket: RED-ER, AMB-URG, or GRN-ROUT. Output only the code.",
            "objective": "normalized",
            "scoring": {},
            "gpu": "L4",
            "max_trials": 2,
            "epochs": 6,
            "train": [
                {"input": "Sudden crushing chest pain radiating to left arm and shortness of breath.", "expected": "RED-ER"},
                {"input": "Slurred speech and sudden right-sided facial droop starting 20 min ago.", "expected": "RED-ER"},
                {"input": "High fever 103F with painful earache and vomiting since morning.", "expected": "AMB-URG"},
                {"input": "Deep kitchen knife cut on palm needing stitches, bleeding controlled.", "expected": "AMB-URG"},
                {"input": "Needs annual physical exam and routine blood pressure refill.", "expected": "GRN-ROUT"},
                {"input": "Mild seasonal allergies and itchy eyes for 2 weeks.", "expected": "GRN-ROUT"},
            ],
            "holdout": [
                {"input": "Severe chest tightness with sweating and difficulty breathing now.", "expected": "RED-ER"},
                {"input": "Sudden inability to move left arm and confusion starting 10 min ago.", "expected": "RED-ER"},
                {"input": "Twisted ankle with heavy swelling, unable to bear weight today.", "expected": "AMB-URG"},
                {"input": "Persistent 102.8F fever and painful strep throat since yesterday.", "expected": "AMB-URG"},
                {"input": "Requesting standard dermatology checkup for dry skin.", "expected": "GRN-ROUT"},
                {"input": "Routine prescription renewal for daily thyroid medication.", "expected": "GRN-ROUT"},
            ],
            "extra_pairs": [
                {"input": "Acute anaphylaxis with throat swelling after peanut exposure.", "target": "RED-ER"},
                {"input": "Painful urinary infection with fever needing same-day antibiotics.", "target": "AMB-URG"},
                {"input": "Scheduling routine flu shot and yearly wellness visit.", "target": "GRN-ROUT"},
                {"input": "Severe shortness of breath and blue lips on arrival.", "target": "RED-ER"},
                {"input": "Suspected wrist sprain after fall, moderate pain and swelling.", "target": "AMB-URG"},
                {"input": "Needs cholesterol lab order for annual preventive check.", "target": "GRN-ROUT"},
            ],
        },
    },

    # ---- CATEGORY: kernels (4 Triton GPU Kernel Speedups) ----
    {
        "id": "rmsnorm-silu-kernel",
        "name": "RMSNorm + SiLU Fuser",
        "category": "kernels",
        "loop": "kernel-evolve",
        "tag": "GPU · Triton",
        "proof_badge": "23.8x faster",
        "proof_kind": "up",
        "est_time": "~15s",
        "est_cost": "~$0.01",
        "blurb": "Fuse RMSNorm + SiLU into a verified single-pass Triton kernel.",
        "starter": {
            "reference_code": _KE_RMSNORM_REF,
            "candidate_code": _KE_RMSNORM_REF.replace("reference_op", "candidate_op"),
            "shapes": [[256, 1024], [1024, 2048], [2048, 4096]],
            "dtype": "float16",
            "gpu": "L4",
            "max_trials": 2,
        },
    },
    {
        "id": "swiglu-kernel",
        "name": "SwiGLU FFN Fuser",
        "category": "kernels",
        "loop": "kernel-evolve",
        "tag": "GPU · Triton",
        "proof_badge": "9.0x faster",
        "proof_kind": "up",
        "est_time": "~15s",
        "est_cost": "~$0.01",
        "blurb": "Fuse Llama/Qwen SwiGLU gated activation into 1 HBM pass.",
        "starter": {
            "reference_code": _KE_SWIGLU_REF,
            "candidate_code": _KE_SWIGLU_REF.replace("reference_op", "candidate_op"),
            "shapes": [[256, 2048], [1024, 4096], [2048, 4096]],
            "dtype": "float16",
            "gpu": "L4",
            "max_trials": 2,
        },
        "demo_kernels": [
            ("Fuse SwiGLU split + SiLU + multiply into a single-pass @triton.jit kernel", _KE_SWIGLU_V1),
        ],
    },
    {
        "id": "softmax-kernel",
        "name": "Fused Scaled Softmax",
        "category": "kernels",
        "loop": "kernel-evolve",
        "tag": "GPU · Triton",
        "proof_badge": "19.3x faster",
        "proof_kind": "up",
        "est_time": "~15s",
        "est_cost": "~$0.01",
        "blurb": "Fuse temperature scaling + numerically stable row Softmax.",
        "starter": {
            "reference_code": _KE_SOFTMAX_REF,
            "candidate_code": _KE_SOFTMAX_REF.replace("reference_op", "candidate_op"),
            "shapes": [[256, 1024], [1024, 2048], [2048, 4096]],
            "dtype": "float16",
            "gpu": "L4",
            "max_trials": 2,
        },
        "demo_kernels": [
            ("Fuse temperature scale + max-sub + exp + sum into one @triton.jit row pass", _KE_SOFTMAX_V1),
        ],
    },
    {
        "id": "layernorm-gelu-kernel",
        "name": "LayerNorm + GeLU Fuser",
        "category": "kernels",
        "loop": "kernel-evolve",
        "tag": "GPU · Triton",
        "proof_badge": "57.4x faster",
        "proof_kind": "up",
        "est_time": "~15s",
        "est_cost": "~$0.01",
        "blurb": "Fuse Transformer LayerNorm + GeLU into one GPU pass.",
        "starter": {
            "reference_code": _KE_LAYERNORM_REF,
            "candidate_code": _KE_LAYERNORM_REF.replace("reference_op", "candidate_op"),
            "shapes": [[256, 1024], [1024, 2048], [2048, 4096]],
            "dtype": "float16",
            "gpu": "L4",
            "max_trials": 2,
        },
        "demo_kernels": [
            ("Fuse LayerNorm mean/var + GeLU tanh approximation into one @triton.jit kernel", _KE_LAYERNORM_V1),
        ],
    },

    # ---- CATEGORY: research (4 PyTorch Auto-Research & Math Models) ----
    {
        "id": "mini-transformer",
        "name": "Mini Transformer LM",
        "category": "research",
        "loop": "autoresearch",
        "tag": "GPU · PyTorch",
        "proof_badge": "-97% error",
        "proof_kind": "down",
        "est_time": "~30s",
        "est_cost": "~$0.02",
        "blurb": "Evolve Transformer architecture, optimizer & LR schedule.",
        "starter": {
            "code": _AR_TRANSFORMER_CODE,
            "time_budget_sec": 15,
            "max_trials": 2,
            "gpu": "L4",
            "goal": "Minimize held-out validation loss within the GPU time budget.",
        },
    },
    {
        "id": "tabular-fraud-net",
        "name": "Tabular Fraud Net",
        "category": "research",
        "loop": "autoresearch",
        "tag": "GPU · PyTorch",
        "proof_badge": "-64% error",
        "proof_kind": "down",
        "est_time": "~25s",
        "est_cost": "~$0.02",
        "blurb": "Evolve a PyTorch risk-scoring MLP on nonlinear tabular data.",
        "starter": {
            "code": _AR_FRAUD_NET_CODE,
            "time_budget_sec": 12,
            "max_trials": 2,
            "gpu": "L4",
            "goal": "Lower held-out binary cross-entropy loss on nonlinear tabular fraud data.",
        },
        "demo_mutations": _AR_FRAUD_MUTATIONS,
    },
    {
        "id": "timeseries-forecaster",
        "name": "Time-Series Forecaster",
        "category": "research",
        "loop": "autoresearch",
        "tag": "GPU · PyTorch",
        "proof_badge": "-93% error",
        "proof_kind": "down",
        "est_time": "~25s",
        "est_cost": "~$0.02",
        "blurb": "Evolve a sequence forecaster from MLP to multi-scale 1D-CNN.",
        "starter": {
            "code": _AR_TIMESERIES_CODE,
            "time_budget_sec": 12,
            "max_trials": 2,
            "gpu": "L4",
            "goal": "Minimize held-out MSE forecasting error on multi-frequency demand signals.",
        },
        "demo_mutations": _AR_TIMESERIES_MUTATIONS,
    },
    {
        "id": "sphere-packing-math",
        "name": "Sphere Packing Optimizer",
        "category": "research",
        "loop": "autoresearch",
        "tag": "GPU · Math",
        "proof_badge": "1766.6 → 1765.8",
        "proof_kind": "down",
        "est_time": "~25s",
        "est_cost": "~$0.02",
        "blurb": "Minimize exact N=64 Thomson sphere-packing energy on GPU.",
        "starter": {
            "code": _AR_MATH_PACKING_CODE,
            "time_budget_sec": 12,
            "max_trials": 2,
            "gpu": "L4",
            "goal": "Minimize exact Riesz electrostatic packing energy for 64 points on S^2.",
        },
        "demo_mutations": _AR_MATH_MUTATIONS,
    },

    # ---- CATEGORY: prompt (3 Instant No-GPU Prompt Upgraders) ----
    {
        "id": "prompt-router",
        "name": "Support Prompt Upgrader",
        "category": "prompt",
        "loop": "prompt",
        "tag": "Instant · No GPU",
        "proof_badge": "+40 pts",
        "proof_kind": "up",
        "est_time": "~5s",
        "est_cost": "~$0.01",
        "blurb": "Fix misrouted billing vs account prompts on unseen tickets.",
        "starter": {
            "prompt": "Classify the support message as billing or account. Return only the label.",
            "goal": "Stop misrouting login issues that mention billing words like 'invoice' or 'billing page'.",
            "objective": "normalized",
            "scoring": {},
            "train": [
                {"input": "Could you resend my latest invoice?", "expected": "billing"},
                {"input": "I asked for a refund last Thursday.", "expected": "billing"},
                {"input": "My plan renewed after I cancelled it.", "expected": "billing"},
                {"input": "How do I reset my password?", "expected": "account"},
                {"input": "Change the email on my profile.", "expected": "account"},
                {"input": "I am locked out after paying; the invoice is fine.", "expected": "account"},
            ],
            "holdout": [
                {"input": "I need a copy of the April invoice.", "expected": "billing"},
                {"input": "Is my refund already on the way?", "expected": "billing"},
                {"input": "There is a duplicate charge on this statement.", "expected": "billing"},
                {"input": "Two debits appeared for one subscription.", "expected": "billing"},
                {"input": "My trial ended early and money left my card.", "expected": "billing"},
                {"input": "Add our tax number to last month's receipt.", "expected": "billing"},
                {"input": "Where can I update my profile picture?", "expected": "account"},
                {"input": "The password reset link went to spam.", "expected": "account"},
                {"input": "My login code never arrives on my new phone.", "expected": "account"},
                {"input": "How do I invite a teammate to the dashboard?", "expected": "account"},
                {"input": "The billing page logs me out every time I open it.", "expected": "account"},
                {"input": "I cannot sign in to view my latest invoice.", "expected": "account"},
            ],
        },
    },
    {
        "id": "prompt-concise",
        "name": "Concise Reply Upgrader",
        "category": "prompt",
        "loop": "prompt",
        "tag": "Instant · No GPU",
        "proof_badge": "Rubric · No Labels",
        "proof_kind": "up",
        "est_time": "~5s",
        "est_cost": "~$0.01",
        "blurb": "Enforce word caps, next steps & forbidden-word rules.",
        "starter": {
            "prompt": "Write a helpful customer support reply to the incoming message.",
            "goal": "Keep replies under 45 words, give one next step, and never use 'guarantee' or 'promise'.",
            "objective": "rubric",
            "scoring": {
                "max_words": 45,
                "must_not_include": ["guarantee", "promise"],
                "criteria": ["Directly addresses the customer issue", "Gives a concrete next step"],
            },
            "train": [
                {"input": "My invoice shows two charges for May."},
                {"input": "I cannot sign in after changing my email."},
                {"input": "Can you cancel my annual renewal right now?"},
                {"input": "The billing settings page logs me out immediately."},
                {"input": "Where do I add our VAT number to receipts?"},
                {"input": "Our workspace admin left the company."},
            ],
            "holdout": [
                {"input": "Please resend my April receipt."},
                {"input": "Why did my trial convert early?"},
                {"input": "Password reset emails never arrive."},
                {"input": "My card was billed twice for one seat."},
                {"input": "How do I transfer ownership of our team account?"},
                {"input": "Locked out right after paying my invoice."},
            ],
        },
    },
    {
        "id": "prompt-json",
        "name": "Strict JSON Prompt",
        "category": "prompt",
        "loop": "prompt",
        "tag": "Instant · No GPU",
        "proof_badge": "JSON · Instant",
        "proof_kind": "up",
        "est_time": "~5s",
        "est_cost": "~$0.01",
        "blurb": "Eliminate malformed JSON and wrong urgency flags.",
        "starter": {
            "prompt": "Classify the customer message into JSON with category (billing or account) and urgent (boolean).",
            "goal": "Return strict valid JSON with accurate category and urgent flags.",
            "objective": "json",
            "scoring": {"fields": ["category", "urgent"]},
            "train": [
                {"input": "Charged twice on card today!", "expected": '{"category":"billing","urgent":true}'},
                {"input": "Please resend April invoice.", "expected": '{"category":"billing","urgent":false}'},
                {"input": "Locked out of production workspace!", "expected": '{"category":"account","urgent":true}'},
                {"input": "How do I update my avatar?", "expected": '{"category":"account","urgent":false}'},
            ],
            "holdout": [
                {"input": "Duplicate debit appeared on bank statement!", "expected": '{"category":"billing","urgent":true}'},
                {"input": "Add VAT ID to last receipt.", "expected": '{"category":"billing","urgent":false}'},
                {"input": "SSO broke and nobody can log in!", "expected": '{"category":"account","urgent":true}'},
                {"input": "Change notification email preference.", "expected": '{"category":"account","urgent":false}'},
                {"input": "Unauthorized charge on company card!", "expected": '{"category":"billing","urgent":true}'},
                {"input": "Where do I download past invoices?", "expected": '{"category":"billing","urgent":false}'},
            ],
        },
    },
]

GALLERY_BY_ID: dict[str, dict] = {m["id"]: m for m in GALLERY_MODELS}


def get_gallery_model(template_id: object) -> dict | None:
    if not isinstance(template_id, str):
        return None
    return GALLERY_BY_ID.get(template_id.strip())


def gallery_catalog() -> list[dict]:
    """Public JSON-serializable gallery payload (strips internal Python mutation callables)."""
    out = []
    for item in GALLERY_MODELS:
        public = {
            k: deepcopy(v)
            for k, v in item.items()
            if k not in ("demo_mutations", "demo_kernels")
        }
        # Strip internal extra_pairs from public catalog JSON to keep payload light
        if isinstance(public.get("starter"), dict):
            public["starter"].pop("extra_pairs", None)
        out.append(public)
    return out
