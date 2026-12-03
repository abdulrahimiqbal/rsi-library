# RSI Library — Deep-Learning Recursive Self-Improvement on Serverless GPUs

**Bridge any AI chat (MCP) or API directly to Modal GPUs** to run real deep-learning Recursive Self-Improvement (RSI) loops — evolving PyTorch training code, fusing Triton GPU kernels, and RL-finetuning LoRA model weights — all verified on unseen holdout data and metered from one prepaid credit balance.

## 4 Deep-Learning GPU Loops (`$0` idle on Modal)

| Loop | What evolves on GPU | Metric | Downloadable artifact |
| --- | --- | --- | --- |
| **`autoresearch`** | PyTorch `train.py` architecture, optimizer & LR schedule | Held-out `val_loss` ↓ | `train.py` + diff |
| **`kernel-evolve`** | Fused Triton / PyTorch CUDA kernels verified via `torch.allclose` | CUDA speedup `x` ↑ | `kernel.py` + diff |
| **`rlvr-grpo`** | Real LoRA weight updates on Qwen2.5 via verifiable GRPO policy gradients | Blind holdout accuracy ↑ | PEFT LoRA `.zip` |
| **`selfplay-sft`** | Failure-targeted synthetic data + iterative LoRA SFT distillation on Qwen2.5 | Blind holdout accuracy ↑ | PEFT LoRA `.zip` |

*(Plus fast no-GPU prompt/workflow optimization loops: `auto`, `oneshot-v1`, `reflect-v1`, `evolve-v1`, `self-revise-v1`.)*

## Platform Recursive Self-Improvement (Gets Smarter With Usage)

RSI Library improves itself across runs via a 3-tier verified Meta-RSI flywheel (`GET /public/evolution` & MCP `get_evolution`):
1. **Verified Playbook Bank:** Distills anonymized winning strategies & GPU failure traps from opt-in verified runs (`allow_platform_learning: true`), ranked per `(loop, GPU tier, problem signature)` with Thompson Sampling.
2. **Hyperparameter & Proposer Bandits:** Empirically tracks gain-per-dollar across hyperparameters and proposer models.
3. **Self-Trained Proposer Weights (`rsi-proposer-vN`):** Every `RSI_AUTO_EVOLVE_EVERY` (default `5`) verified GPU trajectories, fine-tunes RSI Library's own open LoRA proposer on Modal GPU (`meta-evolve`) and promotes `Gen v(k) → v(k+1)` **only** if it strictly beats the active champion on a locked unseen 8-task GPU Meta-Benchmark.

## Connect from Claude, ChatGPT, Cursor, or Claude Code (MCP)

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
1. `get_catalog` — Inspect all 4 GPU loops, NVIDIA GPU pricing (`T4`, `L4`, `A10G`, `A100`), base LoRA models, prompt optimizers, and balance.
2. `create_free_key` — Create an instant free-trial workspace API key (`$1.00` GPU credit).
3. `launch_dl_loop` — Launch `autoresearch`, `kernel-evolve`, `rlvr-grpo`, or `selfplay-sft` on Modal GPUs with optional `target_score` early stopping.
4. `draft_tests` — Draft train/holdout tests and rubric checks from plain English.
5. `optimize_prompt` — Run a fast no-GPU prompt optimization loop.
6. `get_run` — Poll live progress, metric curve, code/prompt diff, `share_url`, and `download_url`.
7. `buy_credits` — Generate a Stripe Checkout top-up link inside chat.

Or point any assistant at `https://rsilibrary.xyz/llms.txt`.

## Launch via REST API

```sh
# 1. Instant free API key ($1.00 trial credit)
curl -s -X POST https://rsilibrary.xyz/v1/signup \
  -H "Content-Type: application/json" \
  -d '{}'

# 2. Launch Autoresearch (PyTorch) on a Modal NVIDIA L4 GPU
curl -s -X POST https://rsilibrary.xyz/v1/optimize \
  -H "Authorization: Bearer $RSI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "loop": "autoresearch",
    "gpu": "L4",
    "time_budget_sec": 15,
    "max_trials": 3,
    "target_score": 0.10,
    "budget_usd": 1.0
  }'

# 3. Download the verified winner (train.py, kernel.py, or LoRA .zip)
curl -L -H "Authorization: Bearer $RSI_API_KEY" \
  https://rsilibrary.xyz/v1/jobs/$JOB_ID/artifact -o winner.py
```

## Deploy Modal GPU Worker + Railway Gateway

See [deployment/README.md](deployment/README.md) for deploying `modal_worker.py` to Modal GPUs and configuring Railway environment variables (`RSI_MODAL_BASE_URL`, `RSI_MODAL_SHARED_SECRET`, `OPENROUTER_API_KEY`, `STRIPE_SECRET_KEY`).

## Develop & Test Locally

```sh
# Zero third-party Python dependencies required for the gateway itself:
python3 -m unittest discover -s tests -v

# Start local workbench:
python3 -m rsi_library.gateway --db rsi-data/demo.db demo --open
```
