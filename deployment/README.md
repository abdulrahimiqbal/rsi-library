# Deploying & Monetizing RSI Library

RSI Library runs as a single zero-dependency Python service (API + MCP server + web UI + background worker) backed by a persistent SQLite volume at `/data/gateway.db`.

## Activate live models & Stripe billing on Railway

1. Mount a persistent volume at `/data` and keep `RSI_DB=/data/gateway.db`.
2. **Switch from demo mode to live OpenRouter models:**
   - Remove or set `RSI_HOSTED_DEMO=0`
   - Set `OPENROUTER_API_KEY=sk-or-...`
   - The server automatically loads `deployment/models.openrouter.json` (`gemini-2-5-flash`, `gpt-4-1-mini`, `claude-haiku-4-5`, `claude-sonnet-4-5`, `gpt-4-1`). To customize models, set `RSI_MODEL_CONFIG_JSON`.
3. **Configure pricing & trial safety caps:**
   - `RSI_BILLING_MULTIPLIER=3.0` (default `3.0`: charges 3x raw OpenRouter token cost against prepaid user credits)
   - `RSI_FREE_TRIAL_MICROUSD=500000` (default `$0.50` free trial credit per signup)
   - `RSI_SITE_SPEND_LIMIT_MICROUSD=100000000` (optional hard global spend fuse, e.g. `$100`)
4. **Enable live Stripe Checkout revenue:**
   - Set `STRIPE_SECRET_KEY=sk_live_...` (or `sk_test_...` for staging)
   - In the Stripe Dashboard, create a webhook pointing to `https://rsilibrary.xyz/webhooks/stripe` subscribed to `checkout.session.completed` and `checkout.session.async_payment_succeeded`.
   - Set `STRIPE_WEBHOOK_SECRET=whsec_...`
   - Payments are recorded idempotently in SQLite (`payments.stripe_session_id UNIQUE`) and atomically increment workspace credits.

## API endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /public/info` | None | Public catalog: optimizers, models, pricing, objectives, credit packs |
| `POST /v1/signup` | None | Self-serve workspace + write API key + free trial credit |
| `POST /mcp` | Optional Bearer / `api_key` | Streamable HTTP MCP server (6 tools) |
| `GET /llms.txt` | None | Concise agent integration instructions |
| `POST /webhooks/stripe` | `Stripe-Signature` | Signed Stripe webhook to credit paid top-ups |
| `GET /v1/catalog` | Bearer | Authenticated catalog + workspace balance |
| `POST /v1/draft-tests` | Bearer (write) | Draft train/holdout tests & rubric checks (1 metered call) |
| `POST /v1/optimize` | Bearer (write) | Queue or synchronously wait (`wait: true`) for an optimization run |
| `GET /v1/jobs` / `GET /v1/jobs/{id}` | Bearer | List or inspect runs (includes `share_url`) |
| `POST /v1/jobs/{id}/cancel` | Bearer (write) | Cancel an active run |
| `GET /v1/share/{share_id}` | None | Public read-only proof view for `/runs/{share_id}` |
| `GET /v1/billing` | Bearer | Balance, packs, and payment history |
| `POST /v1/billing/checkout` | Bearer (write) | Create Stripe Checkout URL for `starter`, `builder`, or `team` |
| `GET /v1/operator/usage` | Owner key | Site-wide billed revenue, raw provider COGS, gross margin, and payments |

## Operator CLI commands

```sh
python3 -m rsi_library.gateway site-usage
python3 -m rsi_library.gateway add-credits WORKSPACE_ID 10000000
python3 -m rsi_library.gateway usage WORKSPACE_ID --ledger
python3 -m rsi_library.gateway revoke-key KEY_ID
python3 -m rsi_library.gateway backup /data/gateway-backup.db
```

## Local demo mode

```sh
python3 -m rsi_library.gateway --db rsi-data/demo.db demo --open
```
