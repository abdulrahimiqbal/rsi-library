# Deploying & Monetizing RSI Library (Railway + Modal GPUs)

RSI Library separates the always-on control plane from ephemeral GPU compute so GPUs cost **`$0` when idle**:

1. **Railway Gateway (`rsi_library/gateway`)**: Zero-dependency Python stdlib service (3-tab Web UI + REST API + Streamable HTTP MCP + Stripe webhooks + SQLite microdollar ledger at `/data/gateway.db`).
2. **Modal Serverless GPU Worker (`modal_worker.py`)**: Lightweight CPU FastAPI ASGI router (`web_app`) that authenticates `RSI_MODAL_SHARED_SECRET` and dispatches work to per-tier NVIDIA GPUs (`T4`, `L4`, `A10G`, `A100`) with persistent HuggingFace & LoRA artifact caching on Modal Volume `rsi-library-cache`.

## 1. Deploy the Serverless Modal GPU Worker

```sh
python3 -m venv .venv-modal
.venv-modal/bin/pip install modal
.venv-modal/bin/modal setup

# Create a shared secret between Railway and Modal:
SECRET=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
.venv-modal/bin/modal secret create rsi-gateway-auth RSI_MODAL_SHARED_SECRET="$SECRET" --force

# Deploy CPU router + T4/L4/A10G/A100 functions:
.venv-modal/bin/modal deploy modal_worker.py
```

Copy the printed `web_app` HTTPS URL (e.g., `https://<user>--rsi-library-gpu-web-app.us-east.modal.run`).

## 2. Configure Railway Environment Variables

Mount a persistent volume at `/data` (`RSI_DB=/data/gateway.db`), then set:

- **Modal GPU bridge (enables all 4 Deep-Learning loops):**
  - `RSI_MODAL_BASE_URL=https://<user>--rsi-library-gpu-web-app.us-east.modal.run`
  - `RSI_MODAL_SHARED_SECRET=<same secret stored in Modal>`
  - `RSI_GPU_BILLING_MULTIPLIER=3.0` (default `3.0`: bills 3x raw Modal GPU-second cost against prepaid credits)
  - `RSI_FREE_TRIAL_MICROUSD=1000000` (`$1.00` free trial credit per signup)
- **Live LLM Proposer & Prompt Models (OpenRouter):**
  - Set `RSI_HOSTED_DEMO=0` and `OPENROUTER_API_KEY=sk-or-...`
  - Loads `deployment/models.openrouter.json` automatically (override via `RSI_MODEL_CONFIG_JSON`).
  - `RSI_BILLING_MULTIPLIER=3.0` (default `3.0`: charges 3x raw OpenRouter token cost)
  - Note: Even while `RSI_HOSTED_DEMO=1`, all 4 Modal GPU loops execute real PyTorch, Triton, GRPO, and LoRA SFT training on real NVIDIA GPUs using built-in progressive mutation proposals.
- **Stripe Checkout Prepaid Credits:**
  - `STRIPE_SECRET_KEY=sk_live_...`
  - `STRIPE_WEBHOOK_SECRET=whsec_...` (webhook URL: `https://rsilibrary.xyz/webhooks/stripe` listening to `checkout.session.completed` and `checkout.session.async_payment_succeeded`)
- **Optional global safety cap:**
  - `RSI_SITE_SPEND_LIMIT_MICROUSD=100000000` (e.g. `$100` hard cap)

## API Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /public/info` | None | Public catalog: 4 DL loops, GPU tiers/pricing, base LoRA models, prompt optimizers, credit packs, active Engine Generation |
| `GET /public/evolution` | None | Live Platform Meta-RSI telemetry: Generation history, locked Meta-Benchmark curve, Thompson-ranked Playbook Bank, traps & bandits |
| `POST /v1/operator/evolve` | Owner key | Trigger an on-demand Modal GPU `meta-evolve` self-upgrade cycle (`Gen v(k) → v(k+1)`) |
| `POST /v1/signup` | None | Instant workspace + write API key + free trial credit |
| `POST /mcp` | Optional Bearer / `api_key` | Streamable HTTP MCP server (7 tools including `launch_dl_loop`) |
| `GET /llms.txt` | None | Concise agent integration guide |
| `POST /v1/optimize` | Bearer (write) | Launch any Deep-Learning GPU loop (`autoresearch`, `kernel-evolve`, `rlvr-grpo`, `selfplay-sft`) or prompt loop |
| `GET /v1/jobs` / `GET /v1/jobs/{id}` | Bearer | List or poll runs (includes `share_url`, `download_url`, live trace & GPU seconds) |
| `GET /v1/jobs/{id}/artifact` | Bearer | Download winning `train.py`, `kernel.py`, or trained LoRA `.zip` adapter |
| `GET /v1/share/{share_id}` | None | Public read-only proof metadata for `/runs/{share_id}` |
| `GET /v1/share/{share_id}/artifact` | None | Public download of the shared run's verified code or LoRA `.zip` |
| `GET /v1/billing` | Bearer | Workspace balance, Stripe packs, and payment history |
| `POST /v1/billing/checkout` | Bearer (write) | Create Stripe Checkout URL for `starter`, `builder`, or `team` |
| `POST /webhooks/stripe` | `Stripe-Signature` | Signed Stripe webhook to atomically credit paid top-ups |
| `GET /v1/operator/usage` | Owner key | Site-wide billed revenue, raw GPU + LLM provider COGS, and gross margin |
