"""Streamable HTTP Model Context Protocol (MCP) server bridging chat to Modal GPU RSI.

Exposes 7 focused tools so Claude, ChatGPT, Cursor, Claude Code, or Antigravity
can launch real GPU Deep-Learning RSI loops (`autoresearch`, `kernel-evolve`,
`rlvr-grpo`, `selfplay-sft`) as well as fast inference loops, monitor live curves,
download trained artifacts/code, and top up prepaid credits.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .billing import public_packs
from .dl_loops import BASE_LLM_MODELS, DL_LOOP_IDS
from .methods import OBJECTIVES
from .modal_client import GPU_TIERS

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "rsi-library", "title": "RSI Library — Deep Learning via RSI", "version": "2.0.0"}

_CASES = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "input": {"type": "string"},
            "expected": {"type": "string", "description": "Expected output (optional for rubric/judge)."},
        },
        "required": ["input"],
    },
}

TOOLS = [
    {
        "name": "get_catalog",
        "title": "List Deep-Learning RSI loops, GPUs, models, and pricing",
        "description": (
            "List all 4 Modal GPU Deep-Learning RSI loops (autoresearch, kernel-evolve, rlvr-grpo, selfplay-sft), "
            "available NVIDIA GPU tiers (T4, L4, A10G, A100) with per-minute pricing, prompt optimizers, LLM models, "
            "credit packs, and your remaining credit balance."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "description": "Optional workspace API key (rsi_...) if not sent via Authorization header."},
            },
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "create_free_key",
        "title": "Create an instant free-trial API key",
        "description": (
            "Provision an instant workspace API key with free trial credits so you can launch GPU or prompt RSI loops immediately."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Optional email address."},
                "name": {"type": "string", "description": "Optional workspace name."},
            },
        },
    },
    {
        "name": "launch_dl_loop",
        "title": "Launch a Modal GPU Deep-Learning RSI loop",
        "description": (
            "Launch one of the 4 serverless Modal GPU Deep-Learning RSI loops:\n"
            "- autoresearch: evolve PyTorch train.py to minimize held-out val_loss\n"
            "- kernel-evolve: evolve faster Triton/PyTorch GPU kernels verified via torch.allclose + CUDA timing\n"
            "- rlvr-grpo: RL-finetune real Qwen LoRA weights against a deterministic verifier\n"
            "- selfplay-sft: generate failure-targeted data & iteratively fine-tune a Qwen LoRA student\n"
            "Omit code/task to use the built-in real GPU benchmark starter for that loop. "
            "Returns job_id and a live share_url where the user can watch the metric curve climb and download the winning train.py, kernel.py, or LoRA zip."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "template": {"type": "string", "description": "Optional 1-click gallery model ID from get_catalog().gallery (e.g. 'fraud-classifier', 'swiglu-kernel', 'sphere-packing-math')."},
                "loop": {"type": "string", "enum": list(DL_LOOP_IDS), "description": "Deep-learning loop (auto-inferred if template is provided)."},
                "gpu": {"type": "string", "enum": list(GPU_TIERS), "description": "NVIDIA GPU tier (default L4)."},
                "goal": {"type": "string", "description": "Plain-English optimization objective."},
                "max_trials": {"type": "integer", "minimum": 1, "maximum": 15, "description": "RSI iterations to run (default 2-3)."},
                "target_score": {"type": "number", "description": "Optional early-stop target (val_loss ceiling, speedup_x, or holdout accuracy)."},
                "budget_usd": {"type": "number", "minimum": 0, "maximum": 200, "description": "Hard spend cap in USD (default 2.0)."},
                "proposer_model": {"type": "string", "description": "Optional proposer model ID."},
                "code": {"type": "string", "description": "For autoresearch: starting PyTorch train.py source (optional; defaults to built-in Transformer starter)."},
                "time_budget_sec": {"type": "integer", "minimum": 8, "maximum": 120, "description": "For autoresearch: seconds per GPU training run (default 20)."},
                "reference_code": {"type": "string", "description": "For kernel-evolve: Python source defining reference_op(x)."},
                "candidate_code": {"type": "string", "description": "For kernel-evolve: starting candidate_op(x)."},
                "base_model": {"type": "string", "enum": list(BASE_LLM_MODELS), "description": "For rlvr-grpo/selfplay-sft: base HuggingFace model."},
                "system_prompt": {"type": "string", "description": "For rlvr-grpo/selfplay-sft: task instruction."},
                "objective": {"type": "string", "enum": ["normalized", "exact", "contains", "number", "json", "rubric"]},
                "scoring": {"type": "object"},
                "task": {"type": "object", "properties": {"train": _CASES, "holdout": _CASES}},
                "steps": {"type": "integer", "minimum": 1, "maximum": 10, "description": "For rlvr-grpo: GRPO steps per trial."},
                "group_size": {"type": "integer", "minimum": 2, "maximum": 6, "description": "For rlvr-grpo: rollouts per prompt."},
                "epochs": {"type": "integer", "minimum": 1, "maximum": 8, "description": "For selfplay-sft: SFT epochs per round."},
                "wait": {"type": "boolean", "description": "Wait up to 25s before returning (default false for GPU jobs so you get the live link immediately)."},
            },
        },
    },
    {
        "name": "draft_tests",
        "title": "Draft evaluation test cases",
        "description": (
            "Generate a balanced train/holdout test suite and scoring setup (including reference-free rubric checks) "
            "from a prompt or goal and optional failing examples."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "prompt": {"type": "string"},
                "goal": {"type": "string"},
                "failures": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object"}]}},
                "objective": {"type": "string", "enum": list(OBJECTIVES)},
                "train_count": {"type": "integer", "minimum": 2, "maximum": 16},
                "holdout_count": {"type": "integer", "minimum": 6, "maximum": 24},
                "model": {"type": "string"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "optimize_prompt",
        "title": "Run a fast no-GPU prompt/workflow RSI loop",
        "description": (
            "Run an inference-only prompt or prompt-chain optimization loop (oneshot-v1, reflect-v1, evolve-v1, self-revise-v1, auto) "
            "with separate target_model and proposer_model plus blind holdout verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "prompt": {"type": "string"},
                "steps": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "text": {"type": "string"}}, "required": ["name", "text"]}},
                "task": {"type": "object", "properties": {"train": _CASES, "holdout": _CASES}, "required": ["train", "holdout"]},
                "optimizer": {"type": "string"},
                "target_model": {"type": "string"},
                "proposer_model": {"type": "string"},
                "objective": {"type": "string", "enum": list(OBJECTIVES)},
                "scoring": {"type": "object"},
                "budget_usd": {"type": "number", "minimum": 0, "maximum": 1000},
                "max_trials": {"type": "integer", "minimum": 1, "maximum": 25},
                "holdout_repeats": {"type": "integer", "minimum": 1, "maximum": 5},
                "wait": {"type": "boolean"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "get_run",
        "title": "Check run progress, live metric curve, and downloadable artifact",
        "description": (
            "Return current state, progress trace, before/after metrics (val_loss, speedup, or holdout accuracy), "
            "code/prompt diff, share_url, download_url (train.py / kernel.py / LoRA .zip), and remaining credit balance."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "job_id": {"type": "string"},
            },
            "required": ["job_id"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "buy_credits",
        "title": "Generate a Stripe Checkout link to add credits",
        "description": (
            "Create a Stripe Checkout URL to top up prepaid GPU & model credits "
            "(starter: $10, builder: $29 for $32 credit, team: $99 for $115 credit)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "pack": {"type": "string", "enum": ["starter", "builder", "team"]},
            },
            "required": ["pack"],
        },
    },
    {
        "name": "get_evolution",
        "title": "Inspect RSI Library's live platform self-improvement telemetry",
        "description": (
            "View RSI Library's current Engine Generation (Gen v1 -> v2 -> ...), locked unseen GPU Meta-Benchmark scores, "
            "top verified GPU Playbook strategies with live win rates, recorded failure traps, and empirical bandit leaders."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "predict_model",
        "title": "Run live hosted inference on a trained LoRA model or winning prompt",
        "description": (
            "Test or call any trained LoRA specialist model (from rlvr-grpo / selfplay-sft) or upgraded prompt directly on RSI Library's hosted endpoint. "
            "Returns both baseline (before training) and trained (after training) outputs side-by-side."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string"},
                "job_id": {"type": "string", "description": "Job ID of a succeeded LoRA or prompt run."},
                "input": {"type": "string", "description": "New unseen input text to test."},
                "compare_baseline": {"type": "boolean", "default": True},
            },
            "required": ["job_id", "input"],
        },
    },
]

INSTRUCTIONS = (
    "RSI Library bridges chat directly to real GPU-backed Deep-Learning Recursive Self-Improvement loops on Modal GPUs "
    "(autoresearch for PyTorch train.py, kernel-evolve for Triton GPU kernels, rlvr-grpo for verifiable RL LoRA weights, "
    "and selfplay-sft for iterative LoRA distillation) plus fast no-GPU prompt loops. "
    "Call get_catalog first. Call create_free_key if the user has no key yet. Use launch_dl_loop for GPU deep-learning loops "
    "(and immediately give the user the share_url so they can watch the live metric curve climb), then poll get_run and share "
    "the before/after proof, diff, and download_url. Call buy_credits whenever credits run low."
)


def agent_guide(base: str) -> str:
    packs = ", ".join(f"{p['id']} (${p['price_usd']:.0f} -> ${p['credit_usd']:.0f} credit)" for p in public_packs())
    return f"""# RSI Library — Autonomous Deep Learning via RSI (from Chat or API)

RSI Library runs real GPU-backed Deep-Learning Recursive Self-Improvement loops on serverless Modal GPUs
(`T4`, `L4`, `A10G`, `A100`) — metered per GPU-second and proposer token from one prepaid credit balance.

## 4 Deep-Learning GPU Loops
- `autoresearch`: Evolve PyTorch `train.py` (architecture, optimizer, LR schedule) to minimize held-out `val_loss`.
- `kernel-evolve`: Evolve fused Triton / PyTorch GPU kernels verified via `torch.allclose` and CUDA-event speedup.
- `rlvr-grpo`: Run GRPO verifiable RL fine-tuning on Qwen LoRA weights against a deterministic verifier (downloadable `.zip`).
- `selfplay-sft`: Synthesize failure-targeted training data & iteratively fine-tune a Qwen LoRA specialist (downloadable `.zip`).
*(Plus fast no-GPU prompt/workflow loops: `oneshot-v1`, `reflect-v1`, `evolve-v1`, `self-revise-v1`, `auto`.)*

## Connect via MCP (recommended)

Endpoint: `{base}/mcp` (Streamable HTTP JSON-RPC)
Header: `Authorization: Bearer rsi_...` (or pass `api_key` in tool args)

Tools:
1. `get_catalog` — Inspect GPU loops, NVIDIA GPU pricing, models, and credit balance.
2. `create_free_key` — Create an instant free-trial workspace key.
3. `launch_dl_loop` — Launch `autoresearch`, `kernel-evolve`, `rlvr-grpo`, or `selfplay-sft` on Modal GPU.
4. `draft_tests` — Draft train/holdout tests & rubric checks.
5. `optimize_prompt` — Run a fast no-GPU prompt optimization loop.
6. `get_run` — Poll live progress, metric curve, code/prompt diff, `share_url`, and `download_url`.
7. `buy_credits` — Generate a Stripe Checkout top-up link ({packs}).
8. `get_evolution` — Inspect RSI Library's own recursive self-improvement generation, Meta-Benchmark curve, and Playbook Bank (`GET {base}/public/evolution`).

## Or call the REST API directly

1. Get an instant key:
   `POST {base}/v1/signup` `{{}}`
2. Launch a Modal GPU Deep-Learning loop:
   `POST {base}/v1/optimize` with `Authorization: Bearer <API_KEY>`
   ```json
   {{
     "loop": "autoresearch",
     "gpu": "L4",
     "max_trials": 3,
     "time_budget_sec": 20,
     "budget_usd": 1.0
   }}
   ```
   (Omit `code`/`task` to run the built-in real GPU benchmark starter, or pass your own `code`, `reference_code`, or `task`.)
3. Watch live / fetch results & download winning weights/code:
   - Live proof page: `{base}/runs/<share_id>`
   - Status JSON: `GET {base}/v1/jobs/<job_id>`
   - Download artifact (`train.py`, `kernel.py`, or LoRA `.zip`): `GET {base}/v1/jobs/<job_id>/artifact`
4. Top up prepaid credits:
   `POST {base}/v1/billing/checkout` `{{"pack": "starter"}}`
"""


def _error(request_id: object, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _one(message: object, dispatch: Callable[[str, dict[str, Any]], dict]) -> dict | None:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _error(None, -32600, "Send a JSON-RPC 2.0 message.")
    method, request_id = message.get("method"), message.get("id")
    if not isinstance(method, str):
        return None
    if "id" not in message:
        return None
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return _error(request_id, -32602, "params must be an object.")
    if method == "initialize":
        wanted = params.get("protocolVersion")
        return {"jsonrpc": "2.0", "id": request_id, "result": {
            "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
            "instructions": INSTRUCTIONS,
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name, arguments = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict) or not any(tool["name"] == name for tool in TOOLS):
            return _error(request_id, -32602, "Unknown tool. Call tools/list for valid tool names.")
        try:
            payload = dispatch(name, arguments)
            text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            failed = bool(payload.get("_is_error")) if isinstance(payload, dict) else False
        except Exception as exc:
            text = str(exc) if not isinstance(exc, RecursionError) else "The request is nested too deeply."
            failed = True
        return {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": text}], "isError": failed}}
    return _error(request_id, -32601, f"Method not found: {method[:80]}")


def handle(payload: object, dispatch: Callable[[str, dict[str, Any]], dict]) -> object | None:
    if isinstance(payload, list):
        if not payload or len(payload) > 20:
            return _error(None, -32600, "Send 1 to 20 messages in a batch.")
        replies = [reply for reply in (_one(item, dispatch) for item in payload) if reply is not None]
        return replies or None
    return _one(payload, dispatch)
