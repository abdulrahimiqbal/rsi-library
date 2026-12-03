"""Serverless Modal GPU worker for RSI Library's 4 Deep-Learning RSI loops.

Architecture:
- Lightweight CPU FastAPI ASGI router (`web_app`) verifies `RSI_MODAL_SHARED_SECRET`
  and dispatches GPU work to ephemeral per-tier Modal GPU functions (T4 / L4 / A10G / A100)
  so GPUs cost $0 when idle and every run reports exact `gpu_seconds`.
- Persistent Modal Volume `rsi-library-cache` mounted at `/cache` caches HuggingFace
  base weights (fast startup) and stores downloadable LoRA `.zip` checkpoints.

Deploy:
    modal secret create rsi-gateway-auth RSI_MODAL_SHARED_SECRET=<random-secret>
    modal deploy modal_worker.py
"""

import hmac
import io
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import zipfile

import modal

APP_NAME = "rsi-library-gpu"
VOLUME_NAME = "rsi-library-cache"
CACHE_DIR = "/cache"
HF_CACHE_DIR = "/cache/hf"
ARTIFACTS_DIR = "/cache/artifacts"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
auth_secret = modal.Secret.from_name("rsi-gateway-auth")

# Unified GPU image with PyTorch, Triton, Transformers, PEFT, Safetensors.
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "triton==3.1.0",
        "numpy>=1.26,<2.2",
        "transformers>=4.46,<4.50",
        "peft>=0.13,<0.15",
        "accelerate>=1.0,<1.4",
        "safetensors>=0.4",
        "fastapi[standard]>=0.115",
    )
    .env({
        "HF_HOME": HF_CACHE_DIR,
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    })
)

router_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]>=0.115")

ALLOWED_BASE_MODELS = {
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
}
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GPU_TIERS = ("T4", "L4", "A10G", "A100")

# ---------------------------------------------------------------------------
# Deterministic verifiers shared by RLVR/GRPO and Self-Play SFT inside GPU
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.DOTALL | re.IGNORECASE)
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).split()).casefold()


def _extract_number(text: str) -> float | None:
    found = _NUMBER.findall(str(text))
    if not found:
        return None
    try:
        val = float(found[-1].replace(",", ""))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_json(text: str) -> dict | None:
    s = str(text).strip()
    m = _FENCE.fullmatch(s)
    if m:
        s = m.group(1)
    # Also try locating first {...} block if model added brief text around JSON
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(s[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
        return None


def _same_json(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(a, str) and isinstance(b, str):
        return _norm(a) == _norm(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(a[k], b[k]) for k in a)
    return a is None and b is None


def _score_output(output: str, expected: str, objective: str, scoring: dict) -> float:
    if objective == "exact":
        return float(output.strip() == expected.strip())
    if objective == "normalized":
        return float(_norm(output) == _norm(expected))
    if objective == "contains":
        return float(_norm(expected) in _norm(output))
    if objective == "number":
        got, want = _extract_number(output), _extract_number(expected)
        if got is None or want is None:
            return 0.0
        tol = max(float(scoring.get("tolerance", 0.0)), float(scoring.get("relative_tolerance", 0.0)) * abs(want))
        return float(abs(got - want) <= tol + 1e-9 * max(1.0, abs(want)))
    if objective == "json":
        want, got = _parse_json(expected), _parse_json(output)
        if want is None or got is None:
            return 0.0
        fields = scoring.get("fields") or list(want.keys())
        if not fields:
            return 1.0
        return sum(1.0 for k in fields if k in got and _same_json(got[k], want.get(k))) / len(fields)
    if objective == "rubric":
        checks: list[float] = []
        parsed = _parse_json(output) if (scoring.get("require_json") or scoring.get("json_keys")) else None
        if scoring.get("require_json"):
            checks.append(1.0 if parsed is not None else 0.0)
        for key in scoring.get("json_keys") or ():
            checks.append(1.0 if (parsed is not None and key in parsed) else 0.0)
        words = len(output.split())
        if "max_words" in scoring:
            checks.append(1.0 if words <= int(scoring["max_words"]) else 0.0)
        if "min_words" in scoring:
            checks.append(1.0 if words >= int(scoring["min_words"]) else 0.0)
        low = _norm(output)
        for phrase in scoring.get("must_include") or ():
            checks.append(1.0 if _norm(phrase) in low else 0.0)
        for phrase in scoring.get("must_not_include") or ():
            checks.append(1.0 if _norm(phrase) not in low else 0.0)
        if scoring.get("regex"):
            checks.append(1.0 if re.search(scoring["regex"], output) else 0.0)
        return sum(checks) / len(checks) if checks else 0.0
    return float(_norm(output) == _norm(expected))


def _clean_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Strip all Modal/provider secrets before executing user/candidate Python code."""
    keep = ("PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "HOME", "TRITON_CACHE_DIR")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["PYTHONUNBUFFERED"] = "1"
    if extra:
        env.update(extra)
    return env


def _zip_directory(src_dir: Path, dst_zip: Path) -> int:
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(src_dir.rglob("*")):
            if item.is_file():
                zf.write(item, item.relative_to(src_dir))
    return dst_zip.stat().st_size


# ---------------------------------------------------------------------------
# Core GPU execution implementations (called by per-GPU-tier Modal functions)
# ---------------------------------------------------------------------------

def _impl_autoresearch(payload: dict) -> dict:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    code = str(payload.get("code") or "")
    if not code.strip() or len(code.encode("utf-8")) > 40_000:
        return {"ok": False, "error": "train.py code must be 1 to 40,000 bytes.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}
    time_budget = max(5, min(180, int(payload.get("time_budget_sec", 25))))
    seed = int(payload.get("seed", 42))

    with tempfile.TemporaryDirectory(prefix="rsi_ar_") as tmp:
        script = Path(tmp) / "train.py"
        script.write_text(code, encoding="utf-8")
        env = _clean_subprocess_env({
            "RSI_TIME_BUDGET": str(time_budget),
            "RSI_SEED": str(seed),
            "TRITON_CACHE_DIR": str(Path(tmp) / "triton"),
        })
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=tmp,
                env=env,
                timeout=time_budget + 35,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "error": f"Training script exceeded time limit ({time_budget + 35}s).",
                "logs": ((exc.stdout or "") + "\n" + (exc.stderr or ""))[-4000:],
                "gpu_seconds": round(time.perf_counter() - t0, 3),
                "gpu_name": gpu_name,
            }

    logs = (proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr.strip() else "")).strip()
    gpu_sec = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        return {"ok": False, "error": f"train.py exited with code {proc.returncode}.", "logs": logs[-4000:], "gpu_seconds": gpu_sec, "gpu_name": gpu_name}

    parsed: dict | None = None
    for line in reversed(proc.stdout.splitlines()):
        if "RSI_RESULT:" in line:
            raw = line.split("RSI_RESULT:", 1)[1].strip()
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except Exception:
                pass
    if parsed is None:
        m = re.search(r"val_loss\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", proc.stdout)
        if m:
            parsed = {"val_loss": float(m.group(1))}
    if not parsed or "val_loss" not in parsed:
        return {
            "ok": False,
            "error": 'train.py must print a line like RSI_RESULT: {"val_loss": 1.42}',
            "logs": logs[-4000:],
            "gpu_seconds": gpu_sec,
            "gpu_name": gpu_name,
        }
    val_loss = float(parsed["val_loss"])
    if not math.isfinite(val_loss) or val_loss <= 0:
        return {"ok": False, "error": f"Invalid val_loss: {val_loss}", "logs": logs[-4000:], "gpu_seconds": gpu_sec, "gpu_name": gpu_name}
    return {
        "ok": True,
        "val_loss": round(val_loss, 6),
        "val_acc": parsed.get("val_acc"),
        "steps": parsed.get("steps"),
        "params": parsed.get("params"),
        "metric": round(val_loss, 6),
        "direction": "lower",
        "gpu_seconds": gpu_sec,
        "gpu_name": gpu_name,
        "logs": logs[-4000:],
    }


_KERNEL_HARNESS = r'''
import json, math, sys, time
import torch
import reference
import candidate

cfg = json.loads(sys.argv[1])
shapes = cfg.get("shapes") or [[256, 1024], [1024, 2048], [2048, 4096]]
dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
dtype = dtype_map.get(cfg.get("dtype", "float16"), torch.float16)
rtol = float(cfg.get("rtol", 1e-2))
atol = float(cfg.get("atol", 1e-2))
warmup = int(cfg.get("warmup", 10))
iters = int(cfg.get("iters", 40))

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

max_diff = 0.0
for shape in shapes:
    x = torch.randn(*shape, device=device, dtype=dtype)
    ref_out = reference.reference_op(x)
    cand_out = candidate.candidate_op(x)
    if ref_out.shape != cand_out.shape:
        raise RuntimeError(f"Shape mismatch on {shape}: expected {tuple(ref_out.shape)}, got {tuple(cand_out.shape)}")
    if not torch.isfinite(cand_out).all():
        raise RuntimeError(f"Candidate output contains NaN or Inf on shape {shape}")
    diff = (ref_out.float() - cand_out.float()).abs().max().item()
    max_diff = max(max_diff, diff)
    if not torch.allclose(cand_out.float(), ref_out.float(), rtol=rtol, atol=atol):
        raise RuntimeError(f"Numerical mismatch on {shape}: max_abs_diff={diff:.6f} > tol")

bench_shape = shapes[-1]
x = torch.randn(*bench_shape, device=device, dtype=dtype)

def measure(fn):
    for _ in range(warmup):
        fn(x)
    if device == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn(x)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2]
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]

ref_ms = measure(reference.reference_op)
cand_ms = measure(candidate.candidate_op)
speedup = ref_ms / max(cand_ms, 1e-6)
print("RSI_KERNEL_RESULT:" + json.dumps({
    "correct": True,
    "max_abs_diff": round(max_diff, 6),
    "baseline_ms": round(ref_ms, 5),
    "candidate_ms": round(cand_ms, 5),
    "speedup": round(speedup, 4),
    "bench_shape": bench_shape,
}))
'''


def _impl_kernel_evolve(payload: dict) -> dict:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ref_code = str(payload.get("reference_code") or "")
    cand_code = str(payload.get("candidate_code") or "")
    if not ref_code.strip() or not cand_code.strip():
        return {"ok": False, "error": "Both reference_code and candidate_code are required.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}
    if len(ref_code.encode()) > 32_000 or len(cand_code.encode()) > 32_000:
        return {"ok": False, "error": "Kernel code must be under 32 KB.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    cfg = {
        "shapes": payload.get("shapes") or [[256, 1024], [1024, 2048], [2048, 4096]],
        "dtype": payload.get("dtype", "float16"),
        "rtol": payload.get("rtol", 1e-2),
        "atol": payload.get("atol", 1e-2),
        "warmup": payload.get("warmup", 10),
        "iters": payload.get("iters", 40),
    }

    with tempfile.TemporaryDirectory(prefix="rsi_kern_") as tmp:
        Path(tmp, "reference.py").write_text(ref_code, encoding="utf-8")
        Path(tmp, "candidate.py").write_text(cand_code, encoding="utf-8")
        Path(tmp, "harness.py").write_text(_KERNEL_HARNESS, encoding="utf-8")
        env = _clean_subprocess_env({"TRITON_CACHE_DIR": str(Path(tmp) / "triton")})
        try:
            proc = subprocess.run(
                [sys.executable, "harness.py", json.dumps(cfg)],
                cwd=tmp,
                env=env,
                timeout=90,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "correct": False,
                "error": "Kernel benchmark timed out (90s).",
                "logs": ((exc.stdout or "") + "\n" + (exc.stderr or ""))[-4000:],
                "gpu_seconds": round(time.perf_counter() - t0, 3),
                "gpu_name": gpu_name,
            }

    logs = (proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr.strip() else "")).strip()
    gpu_sec = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        return {
            "ok": False,
            "correct": False,
            "error": (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"Kernel failed (exit {proc.returncode})"),
            "logs": logs[-4000:],
            "gpu_seconds": gpu_sec,
            "gpu_name": gpu_name,
        }
    parsed = None
    for line in reversed(proc.stdout.splitlines()):
        if "RSI_KERNEL_RESULT:" in line:
            parsed = json.loads(line.split("RSI_KERNEL_RESULT:", 1)[1])
            break
    if not parsed:
        return {"ok": False, "correct": False, "error": "Kernel harness returned no result.", "logs": logs[-4000:], "gpu_seconds": gpu_sec, "gpu_name": gpu_name}
    return {
        "ok": True,
        **parsed,
        "metric": parsed["speedup"],
        "direction": "higher",
        "gpu_seconds": gpu_sec,
        "gpu_name": gpu_name,
        "logs": logs[-2000:],
    }


def _load_qwen_lora(base_model: str, lora_r: int = 16, lora_alpha: int = 32):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if base_model not in ALLOWED_BASE_MODELS:
        raise ValueError(f"base_model must be one of: {', '.join(sorted(ALLOWED_BASE_MODELS))}")
    Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=HF_CACHE_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, device_map="auto", cache_dir=HF_CACHE_DIR)
    lora_cfg = LoraConfig(
        r=max(4, min(64, int(lora_r))),
        lora_alpha=max(8, min(128, int(lora_alpha))),
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    return model, tokenizer


def _format_chat(tokenizer, system_prompt: str, user_input: str) -> str:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_input}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate_batch(model, tokenizer, prompts: list[str], *, max_new_tokens: int = 96, do_sample: bool = False, temperature: float = 0.7) -> list[str]:
    import torch

    model.eval()
    outputs: list[str] = []
    batch_size = 8
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.1, min(1.5, float(temperature)))
            gen_kwargs["top_p"] = 0.95
        with torch.no_grad():
            seq = model.generate(**enc, **gen_kwargs)
        prompt_len = enc["input_ids"].shape[1]
        for row in seq:
            text = tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
            outputs.append(text)
    return outputs


def _eval_split(model, tokenizer, cases: list[dict], system_prompt: str, objective: str, scoring: dict, max_new_tokens: int = 96) -> tuple[list[float], list[str]]:
    prompts = [_format_chat(tokenizer, system_prompt, c["input"]) for c in cases]
    replies = _generate_batch(model, tokenizer, prompts, max_new_tokens=max_new_tokens, do_sample=False)
    scores = [_score_output(reply, c.get("expected", ""), objective, scoring) for c, reply in zip(cases, replies)]
    return scores, replies


def _save_lora_checkpoint(model, tokenizer, checkpoint_id: str, metadata: dict) -> int:
    Path(ARTIFACTS_DIR).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rsi_ckpt_") as tmp:
        out_dir = Path(tmp) / "adapter"
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        (out_dir / "rsi_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        dst = Path(ARTIFACTS_DIR) / f"{checkpoint_id}.zip"
        size = _zip_directory(out_dir, dst)
    volume.commit()
    return size


def _impl_rlvr_grpo(payload: dict) -> dict:
    """Real verifiable RL (GRPO policy-gradient LoRA updates) on Modal GPU."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    base_model = payload.get("base_model") or DEFAULT_BASE_MODEL
    system_prompt = str(payload.get("system_prompt") or "Follow the user's instructions accurately and concisely.")
    train_cases = list(payload.get("train") or [])
    holdout_cases = list(payload.get("holdout") or [])
    objective = str(payload.get("objective") or "normalized")
    scoring = dict(payload.get("scoring") or {})
    if not train_cases or not holdout_cases:
        return {"ok": False, "error": "rlvr-grpo requires both train and holdout cases.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    cfg = dict(payload.get("config") or {})
    steps = max(1, min(16, int(cfg.get("steps", 6))))
    group_size = max(2, min(8, int(cfg.get("group_size", 4))))
    lr = float(cfg.get("lr", 5e-4))
    temperature = float(cfg.get("temperature", 0.7))
    lora_r = int(cfg.get("lora_r", 16))
    kl_beta = float(cfg.get("kl_beta", 0.02))
    max_new_tokens = max(16, min(192, int(cfg.get("max_new_tokens", 48))))

    model, tokenizer = _load_qwen_lora(base_model, lora_r=lora_r, lora_alpha=lora_r * 2)

    # 1. Baseline holdout eval with LoRA disabled
    with model.disable_adapter():
        base_scores, base_outputs = _eval_split(model, tokenizer, holdout_cases, system_prompt, objective, scoring, max_new_tokens)

    # 2. True GRPO / RLVR loop on train_cases ONLY
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    step_history: list[dict] = []
    train_prompts = [_format_chat(tokenizer, system_prompt, c["input"]) for c in train_cases]

    for step_idx in range(steps):
        # Sample group_size rollouts per train case
        expanded_prompts = [p for p in train_prompts for _ in range(group_size)]
        rollouts = _generate_batch(model, tokenizer, expanded_prompts, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature)

        # Collect active (prompt, reply, advantage) tuples first so gradients normalize cleanly
        active_items: list[tuple[str, str, float]] = []
        step_rewards: list[float] = []

        for case_idx, case in enumerate(train_cases):
            group_replies = rollouts[case_idx * group_size : (case_idx + 1) * group_size]
            rewards = [_score_output(reply, case.get("expected", ""), objective, scoring) for reply in group_replies]
            step_rewards.extend(rewards)
            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            std_r = math.sqrt(var_r)
            prompt_text = train_prompts[case_idx]

            if std_r >= 1e-6:
                for reply_text, r in zip(group_replies, rewards):
                    adv = (r - mean_r) / (std_r + 1e-6)
                    if adv > 1e-4:
                        active_items.append((prompt_text, reply_text, min(1.5, adv)))
                    elif adv < -1e-4:
                        # Clip negative advantage to prevent unbounded log-prob divergence on small models
                        active_items.append((prompt_text, reply_text, max(-0.25, adv * 0.25)))
                if max(rewards) < 1.0 and case.get("expected"):
                    active_items.append((prompt_text, str(case["expected"]), 1.0))
            elif mean_r < 1.0 and case.get("expected"):
                # Hybrid RLVR/RFT bootstrap when all rollouts miss full verifier reward
                active_items.append((prompt_text, str(case["expected"]), 1.0))
            elif mean_r >= 1.0 and group_replies:
                # Gently reinforce verified perfect rollouts so policy doesn't drift
                active_items.append((prompt_text, group_replies[0], 0.35))

        model.train()
        optimizer.zero_grad()
        total_loss_val = 0.0
        updated_samples = 0
        norm_denom = max(1, len(active_items))

        for prompt_text, reply_text, adv in active_items:
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            reply_ids = tokenizer(reply_text + tokenizer.eos_token, add_special_tokens=False)["input_ids"][: max_new_tokens + 2]
            if not reply_ids:
                continue
            full_ids = torch.tensor([prompt_ids + reply_ids], dtype=torch.long, device=model.device)
            logits = model(input_ids=full_ids).logits[:, :-1, :]
            target = full_ids[:, 1:]
            log_probs = F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            mask = torch.zeros_like(log_probs)
            start_pos = max(0, len(prompt_ids) - 1)
            mask[:, start_pos:] = 1.0
            denom = mask.sum().clamp_min(1.0)
            seq_logp = (log_probs * mask).sum() / denom
            effective_logp = seq_logp.clamp(min=-4.0) if adv < 0 else seq_logp

            kl_term = torch.tensor(0.0, device=model.device)
            if kl_beta > 0:
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(input_ids=full_ids).logits[:, :-1, :]
                    ref_logp = F.log_softmax(ref_logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
                kl_term = (((log_probs - ref_logp) ** 2) * mask).sum() / denom

            loss = (-float(adv) * effective_logp + kl_beta * kl_term) / norm_denom
            loss.backward()
            total_loss_val += float(loss.detach().cpu())
            updated_samples += 1

        if updated_samples > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        mean_step_reward = sum(step_rewards) / max(1, len(step_rewards))
        step_history.append({
            "step": step_idx + 1,
            "mean_train_reward": round(mean_step_reward, 4),
            "updated_samples": updated_samples,
            "loss": round(total_loss_val, 5),
        })

    # 3. Blind holdout evaluation after LoRA GRPO training
    cand_scores, cand_outputs = _eval_split(model, tokenizer, holdout_cases, system_prompt, objective, scoring, max_new_tokens)

    checkpoint_id = payload.get("checkpoint_id") or ("ckpt_" + secrets.token_hex(12))
    base_mean = sum(base_scores) / len(base_scores)
    cand_mean = sum(cand_scores) / len(cand_scores)
    artifact_bytes = _save_lora_checkpoint(model, tokenizer, checkpoint_id, {
        "loop": "rlvr-grpo",
        "base_model": base_model,
        "system_prompt": system_prompt,
        "baseline_holdout": base_mean,
        "candidate_holdout": cand_mean,
        "config": cfg,
    })

    fixed, regressed = [], []
    for row, bs, cs, bo, co in zip(holdout_cases, base_scores, cand_scores, base_outputs, cand_outputs):
        item = {
            "input": row["input"][:220], "expected": row.get("expected", "")[:220],
            "baseline_output": bo[:220], "candidate_output": co[:220],
            "baseline_score": round(bs, 4), "candidate_score": round(cs, 4),
        }
        if cs > bs + 1e-9 and len(fixed) < 5:
            fixed.append(item)
        elif cs < bs - 1e-9 and len(regressed) < 5:
            regressed.append(item)

    return {
        "ok": True,
        "base_model": base_model,
        "baseline_scores": base_scores,
        "candidate_scores": cand_scores,
        "baseline_score": round(base_mean, 4),
        "candidate_score": round(cand_mean, 4),
        "metric": round(cand_mean, 4),
        "direction": "higher",
        "step_history": step_history,
        "fixed_cases": fixed,
        "regressed_cases": regressed,
        "checkpoint_id": checkpoint_id,
        "artifact_bytes": artifact_bytes,
        "gpu_seconds": round(time.perf_counter() - t0, 3),
        "gpu_name": gpu_name,
    }


def _impl_selfplay_sft(payload: dict) -> dict:
    """Real iterative failure-driven LoRA SFT distillation on Modal GPU."""
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    base_model = payload.get("base_model") or DEFAULT_BASE_MODEL
    system_prompt = str(payload.get("system_prompt") or "Follow the instructions accurately.")
    train_pairs = list(payload.get("train_pairs") or [])
    holdout_cases = list(payload.get("holdout") or [])
    objective = str(payload.get("objective") or "normalized")
    scoring = dict(payload.get("scoring") or {})
    if not train_pairs or not holdout_cases:
        return {"ok": False, "error": "selfplay-sft requires train_pairs and holdout cases.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    cfg = dict(payload.get("config") or {})
    epochs = max(1, min(12, int(cfg.get("epochs", 6))))
    lr = float(cfg.get("lr", 4e-4))
    lora_r = int(cfg.get("lora_r", 16))
    max_new_tokens = max(16, min(192, int(cfg.get("max_new_tokens", 80))))

    model, tokenizer = _load_qwen_lora(base_model, lora_r=lora_r, lora_alpha=lora_r * 2)

    # 1. Baseline holdout evaluation
    with model.disable_adapter():
        base_scores, base_outputs = _eval_split(model, tokenizer, holdout_cases, system_prompt, objective, scoring, max_new_tokens)

    # 2. Supervised LoRA fine-tuning on curated teacher/failure pairs (shuffled mini-batch CE loss)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    epoch_losses: list[float] = []
    encoded_pairs = []
    for pair in train_pairs:
        p_ids = tokenizer(_format_chat(tokenizer, system_prompt, pair["input"]), add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(str(pair["target"]) + tokenizer.eos_token, add_special_tokens=False)["input_ids"][: max_new_tokens + 2]
        if p_ids and t_ids:
            encoded_pairs.append((p_ids, t_ids))

    model.train()
    batch_size = min(4, max(1, len(encoded_pairs)))
    for ep in range(epochs):
        order = list(range(len(encoded_pairs)))
        random.Random(42 + ep).shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            optimizer.zero_grad()
            for idx in batch_idx:
                p_ids, t_ids = encoded_pairs[idx]
                full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=model.device)
                labels = full_ids.clone()
                labels[:, : len(p_ids)] = -100
                out = model(input_ids=full_ids, labels=labels)
                (out.loss / len(batch_idx)).backward()
                total_loss += float(out.loss.detach().cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        epoch_losses.append(round(total_loss / max(1, len(encoded_pairs)), 5))

    # 3. Blind holdout evaluation after LoRA SFT
    cand_scores, cand_outputs = _eval_split(model, tokenizer, holdout_cases, system_prompt, objective, scoring, max_new_tokens)
    # Also check train failures to report back to the outer self-play loop for next-round synthesis
    train_check_cases = [{"input": p["input"], "expected": p["target"]} for p in train_pairs[:16]]
    train_scores, train_outputs = _eval_split(model, tokenizer, train_check_cases, system_prompt, objective, scoring, max_new_tokens)
    train_failures = [
        {"input": c["input"][:200], "expected": c["expected"][:200], "student_output": o[:200], "score": round(s, 3)}
        for c, o, s in zip(train_check_cases, train_outputs, train_scores)
        if s < 1.0
    ][:6]

    checkpoint_id = payload.get("checkpoint_id") or ("ckpt_" + secrets.token_hex(12))
    base_mean = sum(base_scores) / len(base_scores)
    cand_mean = sum(cand_scores) / len(cand_scores)
    artifact_bytes = _save_lora_checkpoint(model, tokenizer, checkpoint_id, {
        "loop": "selfplay-sft",
        "base_model": base_model,
        "system_prompt": system_prompt,
        "train_pairs_count": len(train_pairs),
        "baseline_holdout": base_mean,
        "candidate_holdout": cand_mean,
        "config": cfg,
    })

    fixed, regressed = [], []
    for row, bs, cs, bo, co in zip(holdout_cases, base_scores, cand_scores, base_outputs, cand_outputs):
        item = {
            "input": row["input"][:220], "expected": row.get("expected", "")[:220],
            "baseline_output": bo[:220], "candidate_output": co[:220],
            "baseline_score": round(bs, 4), "candidate_score": round(cs, 4),
        }
        if cs > bs + 1e-9 and len(fixed) < 5:
            fixed.append(item)
        elif cs < bs - 1e-9 and len(regressed) < 5:
            regressed.append(item)

    return {
        "ok": True,
        "base_model": base_model,
        "baseline_scores": base_scores,
        "candidate_scores": cand_scores,
        "baseline_score": round(base_mean, 4),
        "candidate_score": round(cand_mean, 4),
        "metric": round(cand_mean, 4),
        "direction": "higher",
        "epoch_losses": epoch_losses,
        "train_failures": train_failures,
        "fixed_cases": fixed,
        "regressed_cases": regressed,
        "checkpoint_id": checkpoint_id,
        "artifact_bytes": artifact_bytes,
        "gpu_seconds": round(time.perf_counter() - t0, 3),
        "gpu_name": gpu_name,
    }


# ---------------------------------------------------------------------------
# Platform Meta-RSI: Self-Training RSI Library's Own Proposer LoRA on GPU
# ---------------------------------------------------------------------------

META_PROPOSER_SYSTEM_PROMPT = (
    "You are RSI Library's self-improving Deep-Learning Meta-Proposer. "
    "Given a GPU loop, hardware tier, task signature, and observed bottleneck, "
    "output ONLY valid JSON with the optimal RSI strategy code and hyperparameters."
)

# Locked, unseen 8-task Deep-Learning Meta-Benchmark covering all 4 GPU loops.
# NEVER included in meta-training pairs — used solely to gate Gen v(k) -> v(k+1) promotion.
LOCKED_META_BENCHMARK = [
    {
        "input": "LOOP=autoresearch GPU=L4 SIG=transformer-lm ISSUE=SGD(lr=0.05) stalls at val_loss 2.18 with post-norm ReLU. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "OPT_ADAMW_COSINE", "lr": 0.004, "norm_first": true}',
    },
    {
        "input": "LOOP=autoresearch GPU=A100 SIG=transformer-lm ISSUE=Embedding table duplicates lm_head weights and batch 16 underutilizes tensor cores. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "ARCH_TIE_BATCH64", "lr": 0.004, "norm_first": true}',
    },
    {
        "input": "LOOP=kernel-evolve GPU=L4 SIG=rmsnorm-silu ISSUE=Unfused RMSNorm + SiLU triggers 4 HBM round-trips at 1.4ms latency. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "TRITON_FUSED_ROW", "fp32_accum": true, "num_warps": 8}',
    },
    {
        "input": "LOOP=kernel-evolve GPU=T4 SIG=elementwise-kernel ISSUE=Half-precision sum-of-squares overflows and fails torch.allclose verification. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "TRITON_FP32_ACCUM", "fp32_accum": true, "num_warps": 4}',
    },
    {
        "input": "LOOP=rlvr-grpo GPU=L4 SIG=lora-json ISSUE=GRPO step 5 diverges with exploding loss from unclipped negative advantages. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "GRPO_CLIPPED_ADV", "lr": 0.0005, "neg_adv_cap": -0.25}',
    },
    {
        "input": "LOOP=rlvr-grpo GPU=A10G SIG=lora-json ISSUE=All 4 sampled rollouts score 0.0 on unseen internal JSON schema causing zero variance. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "GRPO_HYBRID_RFT", "lr": 0.0005, "neg_adv_cap": -0.25}',
    },
    {
        "input": "LOOP=selfplay-sft GPU=L4 SIG=lora-classify ISSUE=Sequential class-ordered 1-sample SGD collapses predictions onto the final label. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "SFT_SHUFFLE_MINIBATCH", "lr": 0.0004, "batch_size": 4}',
    },
    {
        "input": "LOOP=selfplay-sft GPU=L4 SIG=lora-classify ISSUE=Round-1 LoRA confuses login lockouts mentioning invoice words with billing tickets. Choose optimal strategy code and JSON config.",
        "expected": '{"strategy": "SFT_HARD_DISAMBIG", "lr": 0.0004, "batch_size": 4}',
    },
]


def _load_saved_lora(base_model: str, checkpoint_id: str, *, is_trainable: bool = False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    volume.reload()
    zip_path = Path(ARTIFACTS_DIR) / f"{checkpoint_id}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Checkpoint {checkpoint_id} not found on Modal Volume.")
    tmp_dir = Path(tempfile.mkdtemp(prefix="rsi_load_ckpt_"))
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    tokenizer = AutoTokenizer.from_pretrained(tmp_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, device_map="auto", cache_dir=HF_CACHE_DIR)
    model = PeftModel.from_pretrained(base, tmp_dir, is_trainable=is_trainable)
    return model, tokenizer, tmp_dir


def _impl_meta_evolve(payload: dict) -> dict:
    """Fine-tune RSI Library's own Proposer LoRA on verified trajectories & gate on locked benchmark."""
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    base_model = payload.get("base_model") or DEFAULT_BASE_MODEL
    prior_ckpt = payload.get("prior_checkpoint_id")
    train_pairs = list(payload.get("train_pairs") or [])
    if not train_pairs:
        return {"ok": False, "error": "meta-evolve requires verified train_pairs.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    cfg = dict(payload.get("config") or {})
    epochs = max(1, min(12, int(cfg.get("epochs", 6))))
    lr = float(cfg.get("lr", 4e-4))
    lora_r = int(cfg.get("lora_r", 16))
    max_new_tokens = 64

    tmp_to_clean: Path | None = None
    try:
        if prior_ckpt and re.fullmatch(r"ckpt_[a-f0-9]{16,32}", str(prior_ckpt)):
            model, tokenizer, tmp_to_clean = _load_saved_lora(base_model, str(prior_ckpt), is_trainable=True)
            base_scores, base_outputs = _eval_split(
                model, tokenizer, LOCKED_META_BENCHMARK, META_PROPOSER_SYSTEM_PROMPT,
                "json", {"fields": ["strategy"]}, max_new_tokens,
            )
        else:
            model, tokenizer = _load_qwen_lora(base_model, lora_r=lora_r, lora_alpha=lora_r * 2)
            with model.disable_adapter():
                base_scores, base_outputs = _eval_split(
                    model, tokenizer, LOCKED_META_BENCHMARK, META_PROPOSER_SYSTEM_PROMPT,
                    "json", {"fields": ["strategy"]}, max_new_tokens,
                )

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        encoded_pairs = []
        for pair in train_pairs:
            p_ids = tokenizer(_format_chat(tokenizer, META_PROPOSER_SYSTEM_PROMPT, pair["input"]), add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(str(pair["target"]) + tokenizer.eos_token, add_special_tokens=False)["input_ids"][: max_new_tokens + 2]
            if p_ids and t_ids:
                encoded_pairs.append((p_ids, t_ids))

        model.train()
        batch_size = min(4, max(1, len(encoded_pairs)))
        epoch_losses: list[float] = []
        for ep in range(epochs):
            order = list(range(len(encoded_pairs)))
            random.Random(101 + ep).shuffle(order)
            total_loss = 0.0
            for start in range(0, len(order), batch_size):
                batch_idx = order[start : start + batch_size]
                optimizer.zero_grad()
                for idx in batch_idx:
                    p_ids, t_ids = encoded_pairs[idx]
                    full_ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=model.device)
                    labels = full_ids.clone()
                    labels[:, : len(p_ids)] = -100
                    out = model(input_ids=full_ids, labels=labels)
                    (out.loss / len(batch_idx)).backward()
                    total_loss += float(out.loss.detach().cpu())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            epoch_losses.append(round(total_loss / max(1, len(encoded_pairs)), 5))

        cand_scores, cand_outputs = _eval_split(
            model, tokenizer, LOCKED_META_BENCHMARK, META_PROPOSER_SYSTEM_PROMPT,
            "json", {"fields": ["strategy"]}, max_new_tokens,
        )
        base_mean = sum(base_scores) / len(base_scores)
        cand_mean = sum(cand_scores) / len(cand_scores)
        checkpoint_id = "ckpt_" + secrets.token_hex(12)
        artifact_bytes = _save_lora_checkpoint(model, tokenizer, checkpoint_id, {
            "loop": "meta-evolve",
            "base_model": base_model,
            "prior_checkpoint_id": prior_ckpt,
            "train_pairs_count": len(train_pairs),
            "benchmark_baseline": base_mean,
            "benchmark_candidate": cand_mean,
        })
        fixed = []
        for row, bs, cs, bo, co in zip(LOCKED_META_BENCHMARK, base_scores, cand_scores, base_outputs, cand_outputs):
            if cs > bs + 1e-9:
                fixed.append({
                    "input": row["input"][:200], "expected": row["expected"][:140],
                    "baseline_output": bo[:140], "candidate_output": co[:140],
                })
        return {
            "ok": True,
            "base_model": base_model,
            "baseline_scores": base_scores,
            "candidate_scores": cand_scores,
            "baseline_score": round(base_mean, 4),
            "candidate_score": round(cand_mean, 4),
            "epoch_losses": epoch_losses,
            "fixed_cases": fixed,
            "checkpoint_id": checkpoint_id,
            "artifact_bytes": artifact_bytes,
            "gpu_seconds": round(time.perf_counter() - t0, 3),
            "gpu_name": gpu_name,
        }
    finally:
        if tmp_to_clean is not None:
            shutil.rmtree(tmp_to_clean, ignore_errors=True)


def _impl_meta_propose(payload: dict) -> dict:
    """Query the live self-trained `rsi-proposer-vN` LoRA weights on Modal GPU."""
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    base_model = payload.get("base_model") or DEFAULT_BASE_MODEL
    ckpt = str(payload.get("checkpoint_id") or "")
    prompt_text = str(payload.get("prompt") or "")
    if not re.fullmatch(r"ckpt_[a-f0-9]{16,32}", ckpt) or not prompt_text:
        return {"ok": False, "error": "meta-propose requires valid checkpoint_id and prompt.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    tmp_to_clean: Path | None = None
    try:
        model, tokenizer, tmp_to_clean = _load_saved_lora(base_model, ckpt, is_trainable=False)
        formatted = _format_chat(tokenizer, META_PROPOSER_SYSTEM_PROMPT, prompt_text)
        reply = _generate_batch(model, tokenizer, [formatted], max_new_tokens=96, do_sample=False)[0]
        return {
            "ok": True,
            "reply": reply,
            "checkpoint_id": ckpt,
            "gpu_seconds": round(time.perf_counter() - t0, 3),
            "gpu_name": gpu_name,
        }
    finally:
        if tmp_to_clean is not None:
            shutil.rmtree(tmp_to_clean, ignore_errors=True)


_INFER_CACHE: dict[tuple[str, str], tuple[object, object, Path]] = {}


def _get_cached_lora(base_model: str, checkpoint_id: str):
    key = (base_model, checkpoint_id)
    if key in _INFER_CACHE:
        model, tokenizer, _ = _INFER_CACHE[key]
        return model, tokenizer
    if len(_INFER_CACHE) >= 2:
        old_key = next(iter(_INFER_CACHE))
        _, _, old_tmp = _INFER_CACHE.pop(old_key)
        shutil.rmtree(old_tmp, ignore_errors=True)
    model, tokenizer, tmp_dir = _load_saved_lora(base_model, checkpoint_id, is_trainable=False)
    _INFER_CACHE[key] = (model, tokenizer, tmp_dir)
    return model, tokenizer


def _impl_predict_lora(payload: dict) -> dict:
    """Hosted inference on any trained LoRA checkpoint — optionally returning Base vs Trained side-by-side."""
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    base_model = str(payload.get("base_model") or DEFAULT_BASE_MODEL)
    ckpt = str(payload.get("checkpoint_id") or "")
    system_prompt = str(payload.get("system_prompt") or "Follow the user's instructions accurately.")[:4000]
    user_input = str(payload.get("input") or "").strip()[:4000]
    compare_baseline = bool(payload.get("compare_baseline", True))
    max_new_tokens = max(8, min(256, int(payload.get("max_new_tokens", 96))))

    if base_model not in ALLOWED_BASE_MODELS:
        return {"ok": False, "error": f"Unsupported base_model: {base_model}", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}
    if not re.fullmatch(r"ckpt_[a-f0-9]{16,32}", ckpt):
        return {"ok": False, "error": "Invalid checkpoint_id.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}
    if not user_input:
        return {"ok": False, "error": "Provide a non-empty input message.", "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    try:
        model, tokenizer = _get_cached_lora(base_model, ckpt)
    except FileNotFoundError as exc:
        return {"ok": False, "error": str(exc), "gpu_seconds": round(time.perf_counter() - t0, 3), "gpu_name": gpu_name}

    prompt = _format_chat(tokenizer, system_prompt, user_input)
    trained_output = _generate_batch(model, tokenizer, [prompt], max_new_tokens=max_new_tokens, do_sample=False)[0]
    baseline_output: str | None = None
    if compare_baseline:
        with model.disable_adapter():
            baseline_output = _generate_batch(model, tokenizer, [prompt], max_new_tokens=max_new_tokens, do_sample=False)[0]

    return {
        "ok": True,
        "base_model": base_model,
        "checkpoint_id": ckpt,
        "trained_output": trained_output,
        "baseline_output": baseline_output,
        "gpu_seconds": round(time.perf_counter() - t0, 3),
        "gpu_name": gpu_name,
    }


def _dispatch_gpu_task(kind: str, payload: dict) -> dict:
    if kind == "autoresearch":
        return _impl_autoresearch(payload)
    if kind == "kernel-evolve":
        return _impl_kernel_evolve(payload)
    if kind == "rlvr-grpo":
        return _impl_rlvr_grpo(payload)
    if kind == "selfplay-sft":
        return _impl_selfplay_sft(payload)
    if kind == "meta-evolve":
        return _impl_meta_evolve(payload)
    if kind == "meta-propose":
        return _impl_meta_propose(payload)
    if kind == "predict-lora":
        return _impl_predict_lora(payload)
    return {"ok": False, "error": f"Unknown GPU loop kind: {kind}"}


# ---------------------------------------------------------------------------
# Per-GPU-tier serverless functions ($0 when idle!)
# ---------------------------------------------------------------------------

@app.function(image=gpu_image, gpu="T4", volumes={CACHE_DIR: volume}, timeout=300)
def run_on_t4(kind: str, payload: dict) -> dict:
    return _dispatch_gpu_task(kind, payload)


@app.function(image=gpu_image, gpu="L4", volumes={CACHE_DIR: volume}, timeout=360)
def run_on_l4(kind: str, payload: dict) -> dict:
    return _dispatch_gpu_task(kind, payload)


@app.function(image=gpu_image, gpu="A10G", volumes={CACHE_DIR: volume}, timeout=420)
def run_on_a10g(kind: str, payload: dict) -> dict:
    return _dispatch_gpu_task(kind, payload)


@app.function(image=gpu_image, gpu="A100", volumes={CACHE_DIR: volume}, timeout=600)
def run_on_a100(kind: str, payload: dict) -> dict:
    return _dispatch_gpu_task(kind, payload)


_RUNNERS = {
    "T4": run_on_t4,
    "L4": run_on_l4,
    "A10G": run_on_a10g,
    "A100": run_on_a100,
}


# ---------------------------------------------------------------------------
# Lightweight CPU FastAPI router (always cheap, dispatches to GPUs on demand)
# ---------------------------------------------------------------------------

@app.function(image=router_image, volumes={CACHE_DIR: volume}, secrets=[auth_secret], timeout=660)
@modal.asgi_app()
def web_app():
    from fastapi import Body, FastAPI, Header, HTTPException
    from fastapi.responses import FileResponse

    api = FastAPI(title="RSI Library Modal GPU Runner")

    def require_auth(authorization: str | None) -> None:
        expected = os.environ.get("RSI_MODAL_SHARED_SECRET", "").strip()
        if not expected:
            raise HTTPException(status_code=503, detail="Modal shared secret is not configured.")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token.")
        token = authorization[7:].strip()
        if not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=403, detail="Invalid bearer token.")

    @api.get("/health")
    def health():
        return {"status": "ready", "gpus": list(GPU_TIERS), "loops": ["autoresearch", "kernel-evolve", "rlvr-grpo", "selfplay-sft", "meta-evolve", "meta-propose", "predict-lora"]}

    @api.post("/run/{kind}")
    def run_loop(kind: str, payload: dict = Body(...), authorization: str | None = Header(default=None)):
        require_auth(authorization)
        if kind not in ("autoresearch", "kernel-evolve", "rlvr-grpo", "selfplay-sft", "meta-evolve", "meta-propose", "predict-lora"):
            raise HTTPException(status_code=404, detail=f"Unknown loop kind: {kind}")
        gpu = str(payload.get("gpu") or "L4").upper()
        if gpu not in _RUNNERS:
            raise HTTPException(status_code=400, detail=f"Unsupported GPU tier {gpu}. Choose: {', '.join(GPU_TIERS)}")
        return _RUNNERS[gpu].remote(kind, payload)

    @api.get("/artifacts/{checkpoint_id}")
    def download_artifact(checkpoint_id: str, authorization: str | None = Header(default=None)):
        require_auth(authorization)
        if not re.fullmatch(r"ckpt_[a-f0-9]{16,32}", checkpoint_id):
            raise HTTPException(status_code=400, detail="Invalid checkpoint ID.")
        volume.reload()
        path = Path(ARTIFACTS_DIR) / f"{checkpoint_id}.zip"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Checkpoint artifact not found.")
        return FileResponse(path, media_type="application/zip", filename=f"{checkpoint_id}.zip")

    return api
