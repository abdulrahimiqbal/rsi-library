# RSI Library — Serverless GPU Optimization Lab for Coding Agents

**Give Claude Code, Cursor, Codex, and AI agents a verifiable serverless GPU optimization loop over MCP or REST.**

Connect your agent to `https://rsilibrary.xyz/mcp` and let it propose, benchmark, and promote real PyTorch training runs, Triton CUDA kernels, and scientific GPU optimizations on `$0`-idle Modal NVIDIA GPUs (`T4`, `L4`, `A10G`, `A100`) — with strict metric promotion, Live Canvas evolution trees, unified diffs, shareable `/runs/shr_...` proof pages, and downloadable winners.

---

## Proof of Concept: New World Record on Erdős (1962) $K_4$ Ramsey Multiplicity ($C_{89a}$)

To prove RSI Library's agent-driven serverless GPU loop on an open mathematical problem tracked on [`teorth/optimizationproblems`](https://github.com/teorth/optimizationproblems/blob/main/constants/89a.md), we ran 4 rounds of exact `float64` active-set projected L-BFGS on Modal **NVIDIA A100** GPUs via RSI Library's `run_gpu_trial` workflow:

- **New Certified Upper Bound:**
  $$C_{89a} \le \frac{3402599865074642607619208992710681433031188189}{112897522567561279654024573755282330124025856000} = 0.0301388355359031400492548\ldots < 0.0301388356$$
- **Beats prior all-time record `[Ina2026]`** (`0.0301388365448629`, 7,680 blocks, $D = 2^{24}$) by an exact rational margin of **`1.00896 × 10⁻⁹`**, using **half the blocks** (`3,840` equal-weight blocks) and a **16× smaller denominator** ($D = 2^{20}$).
- **Triple Independent Exact Certification:** Verified bit-for-bit identically by (1) a zero-float C99 pure 128/256-bit integer verifier, (2) a zero-float C99 8-prime modular CRT + check-prime verifier, and (3) a 100% symmetry-free full `3,840`-row 12-prime CRT + check-prime verifier on A100 — plus exact bit-for-bit replays of `[SK2026]` and `[Asl2026]` and $O(N^4)$ brute-force & planted negative controls.
- **Full Certificate, Witness & Verifiers:** [`examples/erdos_c89a/`](examples/erdos_c89a/README.md).

---

## Two Ways Coding Agents Use RSI Library

### Mode 1 (Recommended): Agent-as-Proposer (`run_gpu_trial` / `POST /v1/gpu/trial`)
Your coding agent (**Claude Code, Cursor, Codex, Antigravity**) is already a frontier LLM — **no server-side `OPENROUTER_API_KEY` required**. Your agent writes the hypothesis & PyTorch/Triton code, calls `run_gpu_trial`, gets back the exact GPU metric, speedup/loss, unified diff, logs, and metered cost, and chains the next trial with `job_id`.
- Supports **`autoresearch`** (held-out `val_loss` ↓, strict promotion `< best - 1e-12`) and **`kernel-evolve`** (CUDA speedup `x` ↑ verified via `torch.allclose`, strict promotion `> best + 1e-6`).
- Every trial updates a persistent Live Canvas DAG, a zero-auth shareable `/runs/shr_...` proof link, and a downloadable `winner.py` artifact.

### Mode 2: Autonomous Multi-Trial GPU Loops (`launch_dl_loop` / `POST /v1/optimize`)
Fire-and-forget multi-trial loops when you want RSI Library's server worker to drive iterations autonomously on Modal GPUs (`$0` idle):

| Loop | What evolves on GPU | Metric | Downloadable artifact |
| --- | --- | --- | --- |
| **`autoresearch`** | PyTorch `train.py` architecture, optimizer & LR schedule | Held-out `val_loss` ↓ | `train.py` + diff |
| **`kernel-evolve`** | Fused Triton / PyTorch CUDA kernels verified via `torch.allclose` | CUDA speedup `x` ↑ | `kernel.py` + diff |
| **`rlvr-grpo`** | Real LoRA weight updates on Qwen2.5 via verifiable GRPO policy gradients | Blind holdout accuracy ↑ | PEFT LoRA `.zip` |
| **`selfplay-sft`** | Failure-targeted synthetic data + iterative LoRA SFT distillation on Qwen2.5 | Blind holdout accuracy ↑ | PEFT LoRA `.zip` |

*(Plus fast no-GPU prompt/workflow optimization loops: `auto`, `oneshot-v1`, `reflect-v1`, `evolve-v1`, `self-revise-v1`.)*

---

## Connect from Claude Code, Cursor, Codex, or ChatGPT (30 Seconds)

Point any MCP client at `https://rsilibrary.xyz/mcp` (Streamable HTTP):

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
1. `create_free_key` — Instant free-trial workspace API key (`$1.00` GPU credit, zero signup friction).
2. `run_gpu_trial` — Execute a single agent-proposed `autoresearch` or `kernel-evolve` trial on Modal GPUs (`T4`, `L4`, `A10G`, `A100`), tracking champion lineage, unified diff, Live Canvas DAG, and shareable `/runs/shr_...` proof URL.
3. `get_catalog` — Inspect GPU loops, NVIDIA GPU pricing, base LoRA models, prompt optimizers, and credit balance.
4. `launch_dl_loop` — Launch autonomous multi-trial `autoresearch`, `kernel-evolve`, `rlvr-grpo`, or `selfplay-sft` runs with optional `target_score` early stopping.
5. `draft_tests` — Draft train/holdout tests and rubric checks from plain English.
6. `optimize_prompt` — Run a fast no-GPU prompt optimization loop.
7. `get_run` — Poll live progress, metric curve, code/prompt diff, `share_url`, and `download_url`.
8. `buy_credits` — Generate a Stripe Checkout top-up link inside chat.

Or point any assistant at `https://rsilibrary.xyz/llms.txt`.

---

## Quickstart via REST API

```sh
# 1. Instant free API key ($1.00 starter GPU credit)
curl -s -X POST https://rsilibrary.xyz/v1/signup \
  -H "Content-Type: application/json" \
  -d '{}'

# 2. Run Trial 0 directly on a Modal NVIDIA L4 / A100 GPU (no server LLM key needed)
curl -s -X POST https://rsilibrary.xyz/v1/gpu/trial \
  -H "Authorization: Bearer $RSI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "loop": "autoresearch",
    "gpu": "L4",
    "time_budget_sec": 20,
    "goal": "Minimize held-out validation loss",
    "hypothesis": "Baseline cosine LR schedule with weight decay 0.01",
    "code": "import json; print(\"RSI_RESULT:\", json.dumps({\"val_loss\": 0.42}))"
  }'

# 3. Chain Trial 1 onto the same job_id (auto-promotes only if strictly better)
curl -s -X POST https://rsilibrary.xyz/v1/gpu/trial \
  -H "Authorization: Bearer $RSI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "job_id": "'"$JOB_ID"'",
    "loop": "autoresearch",
    "gpu": "L4",
    "hypothesis": "Add warmup + AdamW beta2=0.95",
    "code": "import json; print(\"RSI_RESULT:\", json.dumps({\"val_loss\": 0.31}))"
  }'

# 4. Download the verified winner (train.py, kernel.py, or LoRA .zip)
curl -L -H "Authorization: Bearer $RSI_API_KEY" \
  https://rsilibrary.xyz/v1/jobs/$JOB_ID/artifact -o winner.py
```

---

## Platform Recursive Self-Improvement (Meta-RSI Flywheel)

RSI Library improves itself across runs (`GET /public/evolution` & MCP `get_evolution`):
1. **Verified Playbook Bank:** Distills anonymized winning strategies & GPU failure traps from opt-in verified runs (`allow_platform_learning: true`), ranked per `(loop, GPU tier, problem signature)` with Thompson Sampling.
2. **Hyperparameter & Proposer Bandits:** Empirically tracks gain-per-dollar across hyperparameters and proposer models.
3. **Self-Trained Proposer Weights (`rsi-proposer-vN`):** Periodically fine-tunes RSI Library's open LoRA proposer on Modal GPU (`meta-evolve`) and promotes `Gen v(k) → v(k+1)` **only** if it strictly beats the active champion on a locked unseen 8-task GPU Meta-Benchmark.

## Deploy Modal GPU Worker + Railway Gateway

See [deployment/README.md](deployment/README.md) for deploying `modal_worker.py` to Modal GPUs and configuring Railway environment variables (`RSI_MODAL_BASE_URL`, `RSI_MODAL_SHARED_SECRET`, optional `OPENROUTER_API_KEY` for autonomous Mode 2 loops, `STRIPE_SECRET_KEY`).

## Develop & Test Locally

```sh
# Zero third-party Python dependencies required for the gateway itself:
python3 -m unittest discover -s tests -v

# Start local workbench:
python3 -m rsi_library.gateway --db rsi-data/demo.db demo --open
```

## Outer-Loop Proof-Discovery RSI (`rsi-outer`) & Erdős #500

`rsi_library.outer_rsi` adds a 4-gate **Prover-vs-GPU-Adversary** engine for open extremal combinatorics problems (such as Erdős Problem #500 / Turán's Tetrahedron Problem):

1. **Gate 1 — Extremal & Boundary Bank:** Checks any proposed inequality `conjecture_margin(T, x, W, d, ops) >= 0` on all verified $5/9$ extremal families (Turán, Brown, Kostochka, asymmetric Kostochka) and boundary $K_4^{(3)}$-free 3-graphons in milliseconds.
2. **Gate 2 — Compounding Counterexample Bank:** Replays every discrete counterexample discovered in prior rounds before spending a single GPU-second.
3. **Gate 3 — Serverless Modal A100/L4 Adversary:** Launches continuous differentiable 3-graphon optimization + discrete parallel-tempering attacks on Modal GPUs to refute false conjectures and independently re-verifies every counterexample on CPU.
4. **Gate 4 — Survivor Promotion & Proof Ledger:** Persists surviving candidate theorems, lineage, and failure traps to `outer_rsi_ledger.json` and `counterexample_bank.json`.

```sh
# Verify our new Erdős #500 exact upper bound (44979608298718469/80640000000000000 < 0.5577828411):
python3 examples/erdos_500/verify_certificate.py

# Initialize & bootstrap an outer-loop moonshot workspace on Modal A100:
python3 -m rsi_library.outer_rsi init --problem erdos500 --workspace ./erdos500_outer
python3 -m rsi_library.outer_rsi run-seeds --workspace ./erdos500_outer --gpu A100 --budget 35
python3 -m rsi_library.outer_rsi status --workspace ./erdos500_outer
```

See [examples/erdos_500/README.md](examples/erdos_500/README.md) for the certified `M7+` bound and full verification details.
