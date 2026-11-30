# RSI Library — OpenRouter for Self-Improving Prompts

**One API, one MCP endpoint, one prepaid credit balance** to optimize prompts and prompt chains across self-improvement algorithms and models — with independent blind holdout proof.

- **Multiple optimizers behind one flag:** `auto`, `oneshot-v1`, `reflect-v1`, `evolve-v1`, `self-revise-v1` (plus pluggable custom adapters via `RSI_METHOD_ADAPTERS`).
- **Prompt distillation out of the box:** Separate `target_model` (e.g., `gemini-2-5-flash`, `gpt-4-1-mini`, `claude-haiku-4-5`) from `proposer_model` (e.g., `claude-sonnet-4-5`, `gpt-4-1`).
- **No dataset cold-start wall:** `draft_tests` turns a prompt + goal + failures into a balanced train/holdout split, and `objective: "rubric"` supports reference-free deterministic checks + pass/fail criteria with no `expected` string required.
- **Independent statistical gating:** Optimizers see training cases only. Holdout verification uses paired exact sign tests (binary) or paired sign-flip permutation tests (graded/repeated), returning a shareable proof page (`/runs/<share_id>`), prompt diff, and exact fixed cases.
- **Self-serve prepaid credits:** Instant free-trial API keys (`POST /v1/signup`) + zero-dependency Stripe Checkout top-up packs (`$10 / $29 / $99`) wired directly to the SQLite microdollar ledger.

## Use from any chat or coding agent (MCP)

Connect `https://rsilibrary.xyz/mcp` (Streamable HTTP) in Claude, ChatGPT, Cursor, Claude Code, or Antigravity:

```json
{
  "mcpServers": {
    "rsi-library": {
      "url": "https://rsilibrary.xyz/mcp",
      "headers": { "Authorization": "Bearer YOUR_RSI_API_KEY" }
    }
  }
}
```

Tools exposed over MCP:
1. `get_catalog` — Optimizers, target/proposer models, objectives, pricing, and remaining balance.
2. `create_free_key` — Create an instant free-trial workspace API key right from chat.
3. `draft_tests` — Draft train/holdout tests and rubric checks from a prompt + failure notes.
4. `optimize_prompt` — Run isolated parallel server-side optimization (`wait: true` returns proof + diff in one turn for fast runs).
5. `get_run` — Poll a run and fetch its holdout verdict, diff, fixed cases, and `share_url`.
6. `buy_credits` — Generate a Stripe Checkout top-up link inside chat.

Or point any assistant at `https://rsilibrary.xyz/llms.txt`.

## Use via REST API

```sh
# 1. Instant free API key ($0.50 trial credit)
curl -s -X POST https://rsilibrary.xyz/v1/signup \
  -H "Content-Type: application/json" \
  -d '{"email": "you@example.com"}'

# 2. Optimize a prompt (with optional proposer_model for distillation)
curl -s -X POST https://rsilibrary.xyz/v1/optimize \
  -H "Authorization: Bearer $RSI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "optimizer": "auto",
    "target_model": "gemini-2-5-flash",
    "proposer_model": "claude-sonnet-4-5",
    "prompt": "Classify support messages as billing or account.",
    "objective": "normalized",
    "budget_usd": 0.25,
    "wait": true,
    "task": {
      "train": [
        {"input": "Could you resend my invoice?", "expected": "billing"},
        {"input": "Locked out after paying; invoice is fine", "expected": "account"}
      ],
      "holdout": [
        {"input": "Need a copy of the April invoice", "expected": "billing"},
        {"input": "Duplicate charge on statement", "expected": "billing"},
        {"input": "My trial converted early", "expected": "billing"},
        {"input": "Password reset link expired", "expected": "account"},
        {"input": "Billing page logs me out immediately", "expected": "account"},
        {"input": "How do I invite a teammate?", "expected": "account"}
      ]
    }
  }'
```

## Run locally (zero external dependencies)

```sh
python3 -m rsi_library.gateway --db rsi-data/demo.db demo --open
```

Opens the full workbench at `http://127.0.0.1:8766` with a simulated demo model, instant free keys, AI test drafting, shareable proof pages, and simulated credit top-ups.

## Deploy & monetize on Railway

See [deployment/README.md](deployment/README.md) for the exact Railway environment variables to activate live OpenRouter models and Stripe Checkout billing.

## Develop & test

```sh
python3 -m unittest discover -s tests
```

Zero third-party Python dependencies (Python 3.10+ stdlib only). The core loop engine (`rsi_library.engine`) remains available as a standalone library (`python3 -m rsi_library serve`).
