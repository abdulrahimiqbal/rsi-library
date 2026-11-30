"""Streamable HTTP Model Context Protocol (MCP) server for RSI Library.

Exposes 6 focused tools so any chat assistant or coding agent (Claude, ChatGPT,
Cursor, Claude Code, Antigravity) can draft tests, run isolated server-side prompt
optimizations across models/optimizers, inspect holdout proof, and top up credits.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .billing import public_packs
from .methods import OBJECTIVES

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "rsi-library", "title": "RSI Library — OpenRouter for RSI", "version": "1.0.0"}

_CASES = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "input": {"type": "string"},
            "expected": {"type": "string", "description": "Expected output (optional when objective is 'rubric' or 'judge')."},
        },
        "required": ["input"],
    },
}

TOOLS = [
    {
        "name": "get_catalog",
        "title": "List optimizers, models, and pricing",
        "description": (
            "List available RSI optimizers (auto, oneshot-v1, reflect-v1, evolve-v1, self-revise-v1), "
            "target and proposer models with pricing, scoring objectives, credit packs, and your remaining balance "
            "if an api_key or Authorization header is provided."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "description": "Optional workspace API key (rsi_...) if not sent in Authorization header."},
            },
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "create_free_key",
        "title": "Create a free API key",
        "description": (
            "Provision an instant workspace API key with free trial credits so you can start optimizing prompts immediately. "
            "Save the returned api_key and pass it to subsequent calls (or configure it as your Bearer token)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Optional email address for your workspace."},
                "name": {"type": "string", "description": "Optional workspace name."},
            },
        },
    },
    {
        "name": "draft_tests",
        "title": "Draft evaluation test cases",
        "description": (
            "Turn a prompt, goal, and optional failing examples into a balanced train/holdout test suite and scoring setup "
            "(including reference-free rubric checks when exact answers do not apply). Always show the drafted tests to "
            "the user to confirm or edit before calling optimize_prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "description": "Workspace API key (optional if sent via Authorization header)."},
                "prompt": {"type": "string", "description": "The prompt you want to improve."},
                "goal": {"type": "string", "description": "What good outputs look like or what rules matter most."},
                "failures": {
                    "type": "array",
                    "description": "Optional 1-10 examples where the current prompt failed.",
                    "items": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                },
                "objective": {"type": "string", "enum": list(OBJECTIVES)},
                "train_count": {"type": "integer", "minimum": 2, "maximum": 16},
                "holdout_count": {"type": "integer", "minimum": 6, "maximum": 24},
                "model": {"type": "string", "description": "Optional model ID to draft tests with."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "optimize_prompt",
        "title": "Optimize a prompt with holdout proof",
        "description": (
            "Run an isolated server-side optimization loop on the user's prompt (or 2-4 step prompt chain). "
            "Supports separate target_model (the model running the prompt, e.g. a cheap fast model) and proposer_model "
            "(the stronger model proposing edits and judging). Holdout cases never enter the search loop. "
            "With wait=true (default), waits up to 25 seconds so fast runs return the full before/after proof, diff, "
            "fixed edge cases, and shareable link in one call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "description": "Workspace API key (optional if sent via Authorization header)."},
                "prompt": {"type": "string", "description": "Starting system prompt text. Use this or 'steps'."},
                "steps": {
                    "type": "array",
                    "description": "Optional 2-4 step prompt chain: [{name, text}, ...].",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "text": {"type": "string"}},
                        "required": ["name", "text"],
                    },
                },
                "task": {
                    "type": "object",
                    "properties": {"train": _CASES, "holdout": _CASES},
                    "required": ["train", "holdout"],
                },
                "optimizer": {
                    "type": "string",
                    "description": "Optimizer ID: auto (default), oneshot-v1, reflect-v1, evolve-v1, or self-revise-v1.",
                },
                "target_model": {"type": "string", "description": "Target model ID from get_catalog."},
                "proposer_model": {"type": "string", "description": "Optional stronger model ID for proposing edits & judging."},
                "objective": {"type": "string", "enum": list(OBJECTIVES)},
                "scoring": {
                    "type": "object",
                    "description": (
                        "Objective settings. For 'rubric': {criteria, require_json, json_keys, max_words, min_words, "
                        "must_include, must_not_include, regex}. For 'json': {fields}. For 'judge': {rubric}. "
                        "For 'number': {tolerance, relative_tolerance}."
                    ),
                },
                "budget_usd": {"type": "number", "minimum": 0, "maximum": 1000, "description": "Max spend in USD (default 0.25)."},
                "max_trials": {"type": "integer", "minimum": 1, "maximum": 25, "description": "Candidate revisions to try (default 4)."},
                "holdout_repeats": {"type": "integer", "minimum": 1, "maximum": 5},
                "wait": {"type": "boolean", "description": "Wait up to 25s for completion before returning (default true)."},
            },
            "required": ["task"],
        },
    },
    {
        "name": "get_run",
        "title": "Check optimization run status and proof",
        "description": (
            "Return the current state, progress, before/after holdout scores, statistical verdict, prompt diff, "
            "fixed/regressed cases, share_url, and remaining credit balance for a job."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "description": "Workspace API key (optional if sent via Authorization header)."},
                "job_id": {"type": "string", "description": "Job ID returned by optimize_prompt."},
            },
            "required": ["job_id"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "buy_credits",
        "title": "Get a Stripe Checkout link to add credits",
        "description": (
            "Create a Stripe Checkout URL to top up prepaid optimization credits for your workspace "
            "(starter: $10, builder: $29 for $32 credit, team: $99 for $115 credit). "
            "Give the returned checkout_url directly to the user so they can top up and continue."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "api_key": {"type": "string", "description": "Workspace API key (optional if sent via Authorization header)."},
                "pack": {"type": "string", "enum": ["starter", "builder", "team"], "description": "Credit pack to purchase."},
            },
            "required": ["pack"],
        },
    },
]

INSTRUCTIONS = (
    "RSI Library is a unified router for self-improvement loops (prompts and prompt chains) with independent "
    "holdout verification. Start with get_catalog. If the user does not have an API key yet, call create_free_key "
    "to issue a free-trial key. If the user has no test cases yet, call draft_tests and ask the user to confirm "
    "the drafted cases and scoring checks. Then call optimize_prompt (with target_model and optional stronger "
    "proposer_model) to run isolated parallel optimization on the server. Report the verdict, before/after holdout "
    "scores, p-value, concrete fixed cases, prompt diff, winning prompt, and share_url. If credits run out, call "
    "buy_credits and share the checkout_url so the user can top up."
)


def agent_guide(base: str) -> str:
    packs = ", ".join(f"{p['id']} (${p['price_usd']:.0f} -> ${p['credit_usd']:.0f} credit)" for p in public_packs())
    return f"""# RSI Library — OpenRouter for RSI

RSI Library optimizes prompts and prompt chains across multiple self-improvement algorithms
(`oneshot-v1`, `reflect-v1`, `evolve-v1`, `self-revise-v1`, or `auto`) and models (`target_model` + optional
stronger `proposer_model` for prompt distillation), with independent holdout verification and statistical gating.

## Connect via MCP (recommended)

Endpoint: `{base}/mcp` (Streamable HTTP JSON-RPC)
Optional header: `Authorization: Bearer rsi_...` (or pass `api_key` in tool arguments)

Tools:
1. `get_catalog` — List optimizers, models, pricing, scoring objectives, and credit balance.
2. `create_free_key` — Create an instant workspace API key with free trial credits.
3. `draft_tests` — Turn a prompt + goal + optional failures into train/holdout tests and rubric checks.
4. `optimize_prompt` — Run isolated server-side optimization (`wait: true` returns results in one call for fast runs).
5. `get_run` — Poll a run and read its proof card, diff, fixed cases, and `share_url`.
6. `buy_credits` — Generate a Stripe Checkout top-up link ({packs}).

## Or use the REST API directly

1. Get a free key:
   `POST {base}/v1/signup` `{{"email": "you@example.com"}}`
2. Draft tests (optional, if user has no dataset yet):
   `POST {base}/v1/draft-tests` with `Authorization: Bearer <API_KEY>`
   `{{"prompt": "...", "goal": "...", "failures": [...]}}`
3. Optimize a prompt:
   `POST {base}/v1/optimize` with `Authorization: Bearer <API_KEY>`
   ```json
   {{
     "optimizer": "auto",
     "target_model": "gemini-2-5-flash",
     "proposer_model": "claude-sonnet-4-5",
     "prompt": "Classify support messages as billing or account.",
     "task": {{"train": [...], "holdout": [...]}},
     "objective": "normalized",
     "budget_usd": 0.25,
     "wait": true
   }}
   ```
   Reference-free open-ended prompts can use `"objective": "rubric"` with `scoring` checks
   (`criteria`, `max_words`, `require_json`, `json_keys`, `must_include`, `must_not_include`, `regex`)
   and omit `expected` in test cases.
4. Check results & proof:
   `GET {base}/v1/jobs/<job_id>` (includes `share_url` at `{base}/runs/<share_id>`)
5. Top up prepaid credits:
   `POST {base}/v1/billing/checkout` `{{"pack": "starter"}}`

## Verdicts
- `improved`: Higher holdout score with paired statistical significance (`p <= 0.05`). Safe to adopt.
- `promising`: Positive gain with zero regressions, but underpowered at the current holdout count. Add more holdout cases to confirm.
- `inconclusive` / `not_improved`: Original prompt is kept.

## Reporting back to the user
Always report: optimizer & models used, before/after holdout scores, p-value & verdict, concrete fixed cases,
the prompt diff / recommended prompt, and the shareable `share_url`.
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
