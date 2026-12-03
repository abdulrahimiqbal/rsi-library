"""Platform-level Recursive Self-Improvement (Meta-RSI) engine for RSI Library.

Makes the platform itself measurably smarter with every verified GPU run:
1. Verified Playbook Bank — distills winning mutations & failure traps into anonymized recipes,
   ranked per (loop, GPU tier, problem signature) via Thompson Sampling.
2. Empirical Hyperparameter & Proposer Bandit — learns highest gain-per-dollar hyperparams and
   proposer models across real runs.
3. Self-Trained Proposer Weights (`rsi-proposer-vN`) — fine-tunes RSI Library's own open LoRA
   proposer on Modal GPUs from accumulated verified trajectories, promoting v(k+1) ONLY when it
   beats v(k) on a locked unseen 8-task Deep-Learning Meta-Benchmark.

Privacy guarantee:
- Opt-out via `allow_platform_learning: false` or `data_policy: "zero-retention"`.
- Even when enabled, ONLY anonymized structural patterns, hyperparameters, and telemetry are
  persisted — never raw user training/holdout data, secrets, or proprietary prompts.
"""

from __future__ import annotations

import json
import math
import os
import random
import re

from .modal_client import ModalClient
from .store import Store

AUTO_EVOLVE_EVERY = max(3, int(os.environ.get("RSI_AUTO_EVOLVE_EVERY", "5")))
META_PROPOSER_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Canonical verified recipes empirically discovered on NVIDIA L4 during bootstrap.
# Every live user run increments wins/losses, discovers new recipes, and adds trajectories.
_SEED_PLAYBOOKS = [
    {
        "loop": "autoresearch", "gpu_tier": "L4", "kind": "strategy", "signature": "transformer-lm",
        "title": "AdamW + Gradient Clipping + Cosine LR + Pre-Norm GELU",
        "pattern": "Replace plain SGD with AdamW(lr=3e-3..4e-3, weight_decay=0.01), clip_grad_norm_(1.0), pre-norm GELU FFN (4x width), lower dropout (0.05), and CosineAnnealingLR.",
        "hyperparams": {"optimizer": "AdamW", "lr": 0.004, "weight_decay": 0.01, "norm_first": True, "activation": "gelu"},
        "wins": 2, "losses": 0, "gain": 1.94, "gpu_seconds": 32.7,
    },
    {
        "loop": "autoresearch", "gpu_tier": "ANY", "kind": "strategy", "signature": "transformer-lm",
        "title": "Tie Input/Output Embeddings & Larger Effective Batch",
        "pattern": "Tie lm_head.weight = tok.weight (bias=False) and increase batch_size to 64 to reduce parameter overhead and gradient variance per GPU second.",
        "hyperparams": {"batch_size": 64, "weight_tying": True},
        "wins": 1, "losses": 0, "gain": 0.85, "gpu_seconds": 12.0,
    },
    {
        "loop": "kernel-evolve", "gpu_tier": "L4", "kind": "strategy", "signature": "rmsnorm-silu",
        "title": "Single-Pass Fused Triton Row Kernel + Adaptive num_warps",
        "pattern": "Fuse RMSNorm + SiLU into one Triton row kernel: cast inputs to fp32 in registers, compute rsqrt(mean(x^2)+eps), apply x/(1+exp(-x)), set BLOCK_SIZE=next_power_of_2(N) and num_warps=8 when BLOCK_SIZE>=2048 else 4.",
        "hyperparams": {"num_warps_large": 8, "num_warps_small": 4, "fp32_accum": True},
        "wins": 3, "losses": 0, "gain": 13.4, "gpu_seconds": 13.5,
    },
    {
        "loop": "rlvr-grpo", "gpu_tier": "L4", "kind": "strategy", "signature": "lora-json",
        "title": "All-Linear LoRA + Clipped Negative GRPO Advantage",
        "pattern": "Attach LoRA to attention + MLP projections (q/k/v/o/gate/up/down), use lr=5e-4, normalize loss by active sample count, cap negative advantages at -0.25 with seq_logp.clamp(min=-4.0), and bootstrap zero-reward steps with hybrid RFT.",
        "hyperparams": {"lr": 0.0005, "lora_r": 16, "steps": 6, "group_size": 4, "kl_beta": 0.02},
        "wins": 2, "losses": 0, "gain": 1.12, "gpu_seconds": 66.1,
    },
    {
        "loop": "rlvr-grpo", "gpu_tier": "ANY", "kind": "trap", "signature": "lora-json",
        "title": "Unbounded Negative Advantage Collapse on Small LLMs",
        "pattern": "AVOID pushing raw unbounded negative advantages (-1.0 * seq_logp) on 0.5B-3B LoRA models without ratio/logp clamping; it drives token probabilities to zero and collapses JSON formatting after step 4.",
        "hyperparams": {},
        "wins": 0, "losses": 1, "gain": 0.0, "gpu_seconds": 91.5,
    },
    {
        "loop": "selfplay-sft", "gpu_tier": "L4", "kind": "strategy", "signature": "lora-classify",
        "title": "Epoch-Shuffled Mini-Batch LoRA SFT + Round-2 Disambiguation",
        "pattern": "Deterministically shuffle training pairs each epoch, accumulate gradients over mini-batches (batch_size=4) with lr=4e-4 for 6 epochs on attention+MLP LoRA, then synthesize round-2 hard disambiguation pairs targeting remaining student errors.",
        "hyperparams": {"lr": 0.0004, "epochs": 6, "lora_r": 16, "batch_size": 4},
        "wins": 2, "losses": 0, "gain": 2.0, "gpu_seconds": 31.7,
    },
    {
        "loop": "selfplay-sft", "gpu_tier": "ANY", "kind": "trap", "signature": "lora-classify",
        "title": "Ordered Single-Sample SGD Label Bias",
        "pattern": "AVOID stepping optimizer on unshuffled class-grouped samples one-by-one; the final class in the dataset overwrites the LoRA head and tanks holdout accuracy.",
        "hyperparams": {},
        "wins": 0, "losses": 1, "gain": 0.0, "gpu_seconds": 38.1,
    },
]

# Anonymized canonical meta-training trajectories covering all 4 GPU loops so Phase B
# Meta-LoRA training starts with balanced multi-loop signal and compounds with every real run.
CANONICAL_META_TRAJECTORIES = [
    {
        "input": "LOOP=autoresearch GPU=L4 SIG=transformer-lm ISSUE=Plain SGD plateaus at val_loss 2.26 on tiny causal Transformer. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "OPT_ADAMW_COSINE", "lr": 0.004, "norm_first": true}',
    },
    {
        "input": "LOOP=autoresearch GPU=L4 SIG=transformer-lm ISSUE=Validation loss oscillates late in budget with large gradients and high dropout 0.25. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "OPT_ADAMW_COSINE", "lr": 0.003, "norm_first": true}',
    },
    {
        "input": "LOOP=autoresearch GPU=A10G SIG=transformer-lm ISSUE=Model converges cleanly but embedding + lm_head eat 40% of params and batch 32 underutilizes GPU. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "ARCH_TIE_BATCH64", "lr": 0.004, "norm_first": true}',
    },
    {
        "input": "LOOP=kernel-evolve GPU=L4 SIG=rmsnorm-silu ISSUE=Unfused PyTorch RMSNorm + SiLU makes 4 global HBM passes at 1.35ms. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "TRITON_FUSED_ROW", "fp32_accum": true, "num_warps": 8}',
    },
    {
        "input": "LOOP=kernel-evolve GPU=A100 SIG=rmsnorm-silu ISSUE=Fused Triton kernel works on N=1024 but stalls on N=4096 with num_warps=4. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "TRITON_FUSED_ROW", "fp32_accum": true, "num_warps": 8}',
    },
    {
        "input": "LOOP=kernel-evolve GPU=L4 SIG=elementwise-kernel ISSUE=FP16 variance accumulation overflows and fails torch.allclose at 1e-2. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "TRITON_FP32_ACCUM", "fp32_accum": true, "num_warps": 4}',
    },
    {
        "input": "LOOP=rlvr-grpo GPU=L4 SIG=lora-json ISSUE=GRPO reward climbs step 1-4 then collapses at step 5 due to exploding negative advantage loss. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "GRPO_CLIPPED_ADV", "lr": 0.0005, "neg_adv_cap": -0.25}',
    },
    {
        "input": "LOOP=rlvr-grpo GPU=L4 SIG=lora-json ISSUE=0.5B Qwen LoRA gets 0% zero-shot on proprietary JSON schema so group std=0 blocks gradients. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "GRPO_HYBRID_RFT", "lr": 0.0005, "neg_adv_cap": -0.25}',
    },
    {
        "input": "LOOP=selfplay-sft GPU=L4 SIG=lora-classify ISSUE=LoRA SFT on ordered labels predicts only the final class in train split. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "SFT_SHUFFLE_MINIBATCH", "lr": 0.0004, "batch_size": 4}',
    },
    {
        "input": "LOOP=selfplay-sft GPU=L4 SIG=lora-classify ISSUE=Student LoRA hits 40% holdout and confuses cross-domain keywords like billing login lockouts. Choose optimal strategy code and JSON config.",
        "target": '{"strategy": "SFT_HARD_DISAMBIG", "lr": 0.0004, "batch_size": 4}',
    },
]


def ensure_seeded(store: Store) -> None:
    """Seed Generation 1 and initial verified L4 playbooks once per fresh database."""
    if store.active_generation() is None and not store.list_generations(limit=1):
        store.record_platform_generation(
            status="active",
            base_model=META_PROPOSER_BASE_MODEL,
            proposer_checkpoint_id=None,
            trajectories_trained=0,
            benchmark_baseline=0.0,
            benchmark_candidate=0.0,
            benchmark_details={"note": "Generation 1 baseline before Meta-LoRA self-training."},
            gpu_name="bootstrap",
            gpu_seconds=0.0,
            notes="Initial Generation 1 platform with verified L4 Playbook Bank & Thompson-Sampling Bandit.",
        )
    if not store.list_playbooks(limit=1):
        for item in _SEED_PLAYBOOKS:
            store.upsert_playbook(
                loop=item["loop"],
                gpu_tier=item["gpu_tier"],
                kind=item["kind"],
                signature=item["signature"],
                title=item["title"],
                pattern=item["pattern"],
                hyperparams=item["hyperparams"],
                won=item["wins"] > 0,
                gain=item["gain"],
                gpu_seconds=item["gpu_seconds"],
                origin="seed",
            )


def task_signature(request: dict) -> str:
    """Extract an anonymized structural signature (zero private user data)."""
    loop = str(request.get("loop") or request.get("method") or "prompt")
    if loop == "autoresearch":
        code = str(request.get("code") or "").lower()
        if "transformer" in code or "attention" in code:
            return "transformer-lm"
        if "conv2d" in code or "resnet" in code:
            return "cnn-vision"
        return "pytorch-general"
    if loop == "kernel-evolve":
        ref = str(request.get("reference_code") or "").lower()
        if "rsqrt" in ref and ("sigmoid" in ref or "silu" in ref):
            return "rmsnorm-silu"
        if "matmul" in ref or "@" in ref or "bmm" in ref:
            return "matmul-kernel"
        if "softmax" in ref or "attention" in ref:
            return "attention-kernel"
        return "elementwise-kernel"
    if loop in ("rlvr-grpo", "selfplay-sft"):
        obj = str(request.get("objective") or "normalized").lower()
        if obj == "json":
            return "lora-json"
        if obj == "number":
            return "lora-numeric"
        if obj == "rubric":
            return "lora-rubric"
        return "lora-classify"
    obj = str(request.get("objective") or "normalized").lower()
    return f"prompt-{obj}"


def _thompson_score(pb: dict, *, gpu_tier: str, signature: str, rng: random.Random) -> float:
    sample = rng.betavariate(pb["wins"] + 1.0, pb["losses"] + 1.0)
    gain_boost = 1.0 + 0.25 * min(4.0, max(0.0, float(pb.get("avg_gain") or 0.0)))
    sig_boost = 1.35 if pb.get("signature") == signature else 1.0
    gpu_boost = 1.15 if pb.get("gpu_tier") == gpu_tier else 1.0
    return sample * gain_boost * sig_boost * gpu_boost


def prepare_run(store: Store, request: dict, *, seed: int | None = None) -> dict:
    """Retrieve Thompson-sampled verified playbooks, failure traps & bandit hyperparam priors."""
    ensure_seeded(store)
    loop = str(request.get("loop") or request.get("method") or "prompt")
    gpu_tier = str(request.get("gpu") or "ANY").upper()
    sig = task_signature(request)
    rng = random.Random(seed)

    strategies = store.list_playbooks(loop=loop, kind="strategy", limit=30)
    ranked_strats = sorted(
        strategies,
        key=lambda pb: _thompson_score(pb, gpu_tier=gpu_tier, signature=sig, rng=rng),
        reverse=True,
    )[:3]

    traps = store.list_playbooks(loop=loop, kind="trap", limit=10)
    ranked_traps = sorted(
        traps,
        key=lambda pb: (pb.get("signature") == sig, pb["losses"], pb["updated_at"]),
        reverse=True,
    )[:2]

    # Layer 2: Empirical Bandit Hyperparameter prior
    hp_arms = store.list_bandit_arms(loop=loop, arm_type="hyperparams", gpu_tier=gpu_tier)
    recommended_hp: dict = {}
    selected_bandit_arm: str | None = None
    if hp_arms:
        best_arm = max(
            hp_arms,
            key=lambda a: rng.betavariate(a["wins"] + 1.0, max(0, a["trials"] - a["wins"]) + 1.0)
            * (1.0 + 0.2 * min(5.0, max(0.0, float(a.get("avg_gain") or 0.0)))),
        )
        recommended_hp = dict(best_arm.get("arm_payload") or {})
        selected_bandit_arm = best_arm["arm_id"]

    lines: list[str] = []
    if ranked_strats:
        lines.append("VERIFIED PLATFORM PLAYBOOK (empirically proven on past GPU runs — prioritize & adapt):")
        for idx, pb in enumerate(ranked_strats, 1):
            lines.append(f"{idx}. [{pb['title']}] ({round(pb['win_rate']*100)}% win rate, {pb['wins']}W/{pb['losses']}L): {pb['pattern']}")
    if ranked_traps:
        lines.append("VERIFIED FAILURE TRAPS (avoid repeating these known GPU pitfalls):")
        for pb in ranked_traps:
            lines.append(f"- [{pb['title']}]: {pb['pattern']}")

    active = store.active_generation()
    return {
        "active_generation": active["generation"] if active else 1,
        "proposer_checkpoint_id": active["proposer_checkpoint_id"] if active else None,
        "signature": sig,
        "cited_ids": [pb["id"] for pb in ranked_strats],
        "cited_playbooks": [
            {"id": pb["id"], "title": pb["title"], "win_rate": pb["win_rate"], "wins": pb["wins"], "losses": pb["losses"]}
            for pb in ranked_strats
        ],
        "traps": [{"id": pb["id"], "title": pb["title"]} for pb in ranked_traps],
        "recommended_hyperparams": recommended_hp,
        "selected_bandit_arm": selected_bandit_arm,
        "guidance_prompt": "\n".join(lines),
    }


def _normalized_gain(loop: str, result: dict) -> float:
    base = result.get("baseline_metric")
    cand = result.get("candidate_metric")
    if base is None:
        base = result.get("baseline_holdout")
    if cand is None:
        cand = result.get("candidate_holdout")
    if not isinstance(base, (int, float)) or not isinstance(cand, (int, float)):
        return 0.0
    if loop == "autoresearch":
        return max(0.0, (float(base) - float(cand)) / max(float(base), 1e-6))
    if loop == "kernel-evolve":
        ratio = float(cand) / max(float(base), 1e-6)
        return max(0.0, math.log2(max(1.0, ratio)))
    return max(0.0, float(cand) - float(base))


def _classify_failure_trap(error_text: str) -> tuple[str, str] | None:
    low = (error_text or "").lower()
    if not low.strip():
        return None
    if "out of memory" in low or "cuda oom" in low:
        return ("CUDA Out-of-Memory", "Reduce batch size, sequence length, or LoRA rank to stay inside GPU VRAM.")
    if "allclose" in low or "numerical" in low or "mismatch" in low:
        return ("Numerical Accuracy Mismatch (allclose)", "Accumulate reductions in float32 before casting back to fp16/bf16 so outputs pass torch.allclose.")
    if "nan" in low or "inf" in low:
        return ("NaN / Divergent Loss", "Lower learning rate, add gradient clipping (1.0), and clamp negative policy log-probs.")
    if "triton" in low or "compile" in low or "ptx" in low:
        return ("Triton Compilation / Masking Error", "Ensure BLOCK_SIZE is a power of 2, mask all loads/stores with cols < N, and pass contiguous 2D views.")
    if "timeout" in low or "timed out" in low:
        return ("Trial Timeout Exceeded", "Respect RSI_TIME_BUDGET with a 3s evaluation buffer so validation completes before subprocess timeout.")
    return None


def _sanitize_hypothesis(text: str, loop: str) -> str:
    clean = re.sub(r"https?://\S+", "", str(text or "")).strip()
    clean = re.sub(r"\s+", " ", clean)
    if not clean:
        return f"Verified {loop} optimization"
    return clean[:140]


def _strategy_code_for_trajectory(loop: str, title: str, hp: dict) -> dict:
    low = title.lower()
    if loop == "autoresearch":
        if "tie" in low or "batch" in low:
            return {"strategy": "ARCH_TIE_BATCH64", "lr": hp.get("lr", 0.004), "norm_first": True}
        return {"strategy": "OPT_ADAMW_COSINE", "lr": hp.get("lr", 0.004), "norm_first": True}
    if loop == "kernel-evolve":
        if "fp32" in low or "accum" in low:
            return {"strategy": "TRITON_FP32_ACCUM", "fp32_accum": True, "num_warps": 4}
        return {"strategy": "TRITON_FUSED_ROW", "fp32_accum": True, "num_warps": 8}
    if loop == "rlvr-grpo":
        if "rft" in low or "bootstrap" in low:
            return {"strategy": "GRPO_HYBRID_RFT", "lr": hp.get("lr", 0.0005), "neg_adv_cap": -0.25}
        return {"strategy": "GRPO_CLIPPED_ADV", "lr": hp.get("lr", 0.0005), "neg_adv_cap": -0.25}
    if "disambig" in low or "round 2" in low or "hard" in low:
        return {"strategy": "SFT_HARD_DISAMBIG", "lr": hp.get("lr", 0.0004), "batch_size": 4}
    return {"strategy": "SFT_SHUFFLE_MINIBATCH", "lr": hp.get("lr", 0.0004), "batch_size": 4}


def absorb_run(
    store: Store,
    request: dict,
    result: dict | None,
    usage: dict | None,
    meta_ctx: dict | None,
) -> dict:
    """Distill verified run telemetry back into Playbooks, Bandits, and Meta-Trajectories."""
    ensure_seeded(store)
    if request.get("allow_platform_learning") is False or request.get("data_policy") == "zero-retention":
        return {"learned": False, "reason": "opt_out", "active_generation": (meta_ctx or {}).get("active_generation", 1)}
    if not isinstance(result, dict):
        return {"learned": False, "reason": "no_result", "active_generation": (meta_ctx or {}).get("active_generation", 1)}

    loop = str(request.get("loop") or request.get("method") or "prompt")
    gpu_tier = str(request.get("gpu") or "ANY").upper()
    sig = (meta_ctx or {}).get("signature") or task_signature(request)
    accepted = bool(result.get("accepted"))
    gain = _normalized_gain(loop, result)
    gpu_sec = float(result.get("gpu_seconds_total") or 0.0)
    spent_usd = max(0.0005, float((usage or {}).get("spent_microusd") or 0) / 1_000_000.0)
    gain_per_dollar = round(gain / spent_usd, 2)

    # 1. Credit / penalize playbooks that guided this run
    cited_ids = list((meta_ctx or {}).get("cited_ids") or [])
    if cited_ids:
        store.record_playbook_feedback(cited_ids, won=accepted, gain=gain, gpu_seconds=gpu_sec)

    promoted_strategies: list[dict] = []
    traps_recorded: list[str] = []
    trajectory_saved = False

    trials = list(result.get("trials") or [])
    best_kept: dict | None = None
    worst_rejected: dict | None = None
    for t in trials:
        if not isinstance(t, dict):
            continue
        status = t.get("status")
        if status == "kept":
            best_kept = t
        elif status in ("discarded", "failed"):
            worst_rejected = t
            if status == "failed" and t.get("error"):
                trap = _classify_failure_trap(str(t.get("error")))
                if trap:
                    t_title, t_pat = trap
                    store.upsert_playbook(
                        loop=loop, gpu_tier=gpu_tier, kind="trap", signature=sig,
                        title=t_title, pattern=t_pat, won=False, gain=0.0,
                        gpu_seconds=float(t.get("gpu_seconds") or 0.0), origin="verified_run",
                    )
                    if t_title not in traps_recorded:
                        traps_recorded.append(t_title)

    # 2. Distill anonymized winning strategy + gold trajectory when verified by GPU holdout/allclose
    if accepted and best_kept is not None:
        title = _sanitize_hypothesis(best_kept.get("hypothesis") or "", loop)
        hp = dict(best_kept.get("config") or {})
        if loop == "autoresearch":
            hp.setdefault("time_budget_sec", request.get("time_budget_sec", 15))
        elif loop == "kernel-evolve":
            hp.setdefault("dtype", request.get("dtype", "float16"))
        elif loop in ("rlvr-grpo", "selfplay-sft"):
            hp.setdefault("lr", request.get("lr"))
            hp.setdefault("base_model", request.get("base_model"))

        pattern = (
            f"{title}. Verified on {result.get('gpu_name') or gpu_tier} "
            f"({result.get('metric_name', 'metric')}: {result.get('baseline_metric')} → {result.get('candidate_metric')})."
        )
        pb = store.upsert_playbook(
            loop=loop, gpu_tier=gpu_tier, kind="strategy", signature=sig,
            title=title, pattern=pattern, hyperparams=hp,
            won=True, gain=gain, gpu_seconds=gpu_sec, origin="verified_run",
        )
        promoted_strategies.append({"id": pb["id"], "title": pb["title"], "win_rate": pb["win_rate"], "wins": pb["wins"]})

        # Anonymized trajectory for Phase B Meta-LoRA Proposer training
        if request.get("kind") == "dl":
            issue_hint = (
                f"LOOP={loop} GPU={gpu_tier} SIG={sig} "
                f"ISSUE=Baseline {result.get('metric_name')}={result.get('baseline_metric')}; "
                f"verified improvement to {result.get('candidate_metric')}. Choose optimal strategy code and JSON config."
            )
            win_json = json.dumps(_strategy_code_for_trajectory(loop, title, hp), sort_keys=True)
            rej_text = _sanitize_hypothesis(worst_rejected.get("hypothesis", ""), loop) if worst_rejected else None
            store.add_meta_trajectory(
                loop=loop, gpu_tier=gpu_tier, signature=sig,
                input_context=issue_hint, winning_action=win_json, rejected_action=rej_text,
                normalized_gain=gain, gpu_seconds=gpu_sec,
            )
            trajectory_saved = True

    # 3. Update Layer 2 Empirical Bandits (Hyperparams + Proposer ROI)
    hp_arm_payload = {
        k: request[k] for k in ("lr", "steps", "group_size", "epochs", "time_budget_sec", "dtype", "base_model")
        if k in request and request[k] is not None
    }
    if hp_arm_payload:
        arm_sig = ",".join(f"{k}={hp_arm_payload[k]}" for k in sorted(hp_arm_payload))
        store.update_bandit_arm(
            arm_id=f"hp|{loop}|{gpu_tier}|{arm_sig[:96]}",
            loop=loop, gpu_tier=gpu_tier, arm_type="hyperparams",
            arm_payload=hp_arm_payload, won=accepted, gain=gain, gain_per_dollar=gain_per_dollar,
        )
    proposer_id = (request.get("_routing") or {}).get("proposer_model") or request.get("proposer_model") or "demo"
    store.update_bandit_arm(
        arm_id=f"proposer|{loop}|{proposer_id}",
        loop=loop, gpu_tier="ANY", arm_type="proposer",
        arm_payload={"proposer_model": proposer_id}, won=accepted, gain=gain, gain_per_dollar=gain_per_dollar,
    )

    stats = store.meta_stats()
    return {
        "learned": True,
        "active_generation": stats["active_generation"],
        "accelerated_by": (meta_ctx or {}).get("cited_playbooks", []),
        "traps_avoided": (meta_ctx or {}).get("traps", []),
        "promoted_strategies": promoted_strategies,
        "traps_recorded": traps_recorded,
        "trajectory_saved": trajectory_saved,
        "pending_trajectories": stats["pending_trajectories"],
        "auto_evolve_every": AUTO_EVOLVE_EVERY,
    }


def evolve_platform(
    store: Store,
    modal_client: ModalClient,
    *,
    gpu: str = "L4",
    base_model: str = META_PROPOSER_BASE_MODEL,
    force: bool = False,
    epochs: int = 6,
) -> dict:
    """Layer 3: Fine-tune RSI Library's own Proposer LoRA on Modal GPU and gate promotion on unseen benchmark."""
    ensure_seeded(store)
    if not modal_client.enabled:
        raise RuntimeError("Modal GPU worker must be configured to run Meta-RSI platform evolution.")

    pending = store.pending_meta_trajectories(limit=48)
    if not force and len(pending) < AUTO_EVOLVE_EVERY:
        return {
            "evolved": False,
            "promoted": False,
            "reason": f"Waiting for {AUTO_EVOLVE_EVERY - len(pending)} more verified GPU trajectories.",
            "pending_trajectories": len(pending),
            "active_generation": store.meta_stats()["active_generation"],
        }

    # Combine accumulated verified user trajectories with canonical anonymized multi-loop trajectories
    train_pairs = [{"input": t["input_context"], "target": t["winning_action"]} for t in pending]
    seen_inputs = {p["input"].casefold() for p in train_pairs}
    for row in CANONICAL_META_TRAJECTORIES:
        if row["input"].casefold() not in seen_inputs:
            train_pairs.append(dict(row))
            seen_inputs.add(row["input"].casefold())

    active = store.active_generation()
    prior_ckpt = active["proposer_checkpoint_id"] if active else None

    ev = modal_client.run("meta-evolve", {
        "base_model": base_model,
        "prior_checkpoint_id": prior_ckpt,
        "train_pairs": train_pairs[:36],
        "config": {"epochs": epochs, "lr": 4e-4, "lora_r": 16},
    }, gpu=gpu)

    if not ev.get("ok"):
        raise RuntimeError(str(ev.get("error") or "Modal meta-evolve failed."))

    base_score = float(ev["baseline_score"])
    cand_score = float(ev["candidate_score"])
    promoted = cand_score > base_score + 1e-6
    status = "active" if promoted else "rejected"
    notes = (
        f"Promoted rsi-proposer LoRA ({ev['checkpoint_id']}): locked unseen 8-task GPU Meta-Benchmark jumped "
        f"{round(base_score * 100, 1)}% → {round(cand_score * 100, 1)}% on {ev.get('gpu_name', gpu)}."
        if promoted
        else f"Candidate scored {round(cand_score * 100, 1)}% vs active {round(base_score * 100, 1)}% — rejected by promotion gate."
    )
    gen = store.record_platform_generation(
        status=status,
        base_model=base_model,
        proposer_checkpoint_id=ev.get("checkpoint_id") if promoted else prior_ckpt,
        trajectories_trained=len(train_pairs),
        benchmark_baseline=base_score,
        benchmark_candidate=cand_score,
        benchmark_details={
            "baseline_scores": ev.get("baseline_scores", []),
            "candidate_scores": ev.get("candidate_scores", []),
            "epoch_losses": ev.get("epoch_losses", []),
            "fixed_cases": ev.get("fixed_cases", []),
            "artifact_bytes": ev.get("artifact_bytes"),
        },
        gpu_name=ev.get("gpu_name") or gpu,
        gpu_seconds=float(ev.get("gpu_seconds") or 0.0),
        notes=notes,
    )
    if pending:
        store.mark_trajectories_used([t["id"] for t in pending], gen["generation"])

    return {
        "evolved": True,
        "promoted": promoted,
        "generation": gen,
        "gpu_seconds": ev.get("gpu_seconds"),
        "gpu_name": ev.get("gpu_name"),
    }


def public_evolution(store: Store) -> dict:
    """Public read-only snapshot of RSI Library's own live self-improvement metrics."""
    ensure_seeded(store)
    stats = store.meta_stats()
    generations = store.list_generations(limit=12)
    strategies = store.list_playbooks(kind="strategy", limit=12)
    traps = store.list_playbooks(kind="trap", limit=8)
    bandits = store.list_bandit_arms()
    return {
        **stats,
        "auto_evolve_every": AUTO_EVOLVE_EVERY,
        "generations": generations,
        "top_playbooks": strategies,
        "top_traps": traps,
        "bandit_leaders": bandits[:10],
    }
