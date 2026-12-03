(() => {
  "use strict";

  const KEY_STORAGE = "rsi_library_api_key";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  const PROMPT_PRESETS = {
    router: {
      prompt: "Classify the support message as billing or account. Return only the label.",
      goal: "Stop misrouting login/account issues that mention billing words like 'invoice' or 'billing page'.",
      objective: "normalized",
      scoring: {},
      train: [
        { input: "Could you resend my latest invoice?", expected: "billing" },
        { input: "I asked for a refund last Thursday.", expected: "billing" },
        { input: "My plan renewed after I cancelled it.", expected: "billing" },
        { input: "How do I reset my password?", expected: "account" },
        { input: "Change the email on my profile.", expected: "account" },
        { input: "I am locked out after paying; the invoice is fine.", expected: "account" },
      ],
      holdout: [
        { input: "I need a copy of the April invoice.", expected: "billing" },
        { input: "Is my refund already on the way?", expected: "billing" },
        { input: "There is a duplicate charge on this statement.", expected: "billing" },
        { input: "Two debits appeared for one subscription.", expected: "billing" },
        { input: "My trial ended early and money left my card.", expected: "billing" },
        { input: "Add our tax number to last month's receipt.", expected: "billing" },
        { input: "Where can I update my profile picture?", expected: "account" },
        { input: "The password reset link went to spam.", expected: "account" },
        { input: "My login code never arrives on my new phone.", expected: "account" },
        { input: "How do I invite a teammate to the dashboard?", expected: "account" },
        { input: "The billing page logs me out every time I open it.", expected: "account" },
        { input: "I cannot sign in to view my latest invoice.", expected: "account" },
      ],
    },
    rubric: {
      prompt: "Write a helpful customer support reply to the incoming message.",
      goal: "Keep replies under 45 words, give one concrete next step, and never use 'guarantee' or 'promise'.",
      objective: "rubric",
      scoring: {
        max_words: 45,
        must_not_include: ["guarantee", "promise"],
        criteria: ["Directly addresses the customer issue", "Gives a concrete next step"],
      },
      train: [
        { input: "My invoice shows two charges for May." },
        { input: "I cannot sign in after changing my email." },
        { input: "Can you cancel my annual renewal right now?" },
        { input: "The billing settings page logs me out immediately." },
        { input: "Where do I add our VAT number to receipts?" },
        { input: "Our workspace admin left the company." },
      ],
      holdout: [
        { input: "Please resend my April receipt." },
        { input: "Why did my trial convert early?" },
        { input: "Password reset emails never arrive." },
        { input: "My card was billed twice for one seat." },
        { input: "How do I transfer ownership of our team account?" },
        { input: "Locked out right after paying my invoice." },
      ],
    },
    json: {
      prompt: "Classify the customer message into JSON with category (billing or account) and urgent (boolean).",
      goal: "Return strict valid JSON with accurate category and urgent flags on every message.",
      objective: "json",
      scoring: { fields: ["category", "urgent"] },
      train: [
        { input: "Charged twice on card today!", expected: '{"category":"billing","urgent":true}' },
        { input: "Please resend April invoice.", expected: '{"category":"billing","urgent":false}' },
        { input: "Locked out of production workspace!", expected: '{"category":"account","urgent":true}' },
        { input: "How do I update my avatar?", expected: '{"category":"account","urgent":false}' },
      ],
      holdout: [
        { input: "Duplicate debit appeared on bank statement!", expected: '{"category":"billing","urgent":true}' },
        { input: "Add VAT ID to last receipt.", expected: '{"category":"billing","urgent":false}' },
        { input: "SSO broke and nobody can log in!", expected: '{"category":"account","urgent":true}' },
        { input: "Change notification email preference.", expected: '{"category":"account","urgent":false}' },
        { input: "Unauthorized charge on company card!", expected: '{"category":"billing","urgent":true}' },
        { input: "Where do I download past invoices?", expected: '{"category":"billing","urgent":false}' },
      ],
    },
  };

  const LOOP_META = {
    autoresearch: {
      title: "Autoresearch (PyTorch on Modal GPU)",
      step1: "Starting PyTorch train.py",
      desc: "Runs your baseline PyTorch script on an ephemeral Modal GPU, proposes architecture/optimizer/LR mutations, trains under the exact time budget, and keeps only verified held-out val_loss drops.",
      goalPlaceholder: "e.g. Minimize held-out val_loss using AdamW, cosine LR schedule & wider transformer",
      targetPlaceholder: "e.g. 0.10",
      how1: ["Run baseline on Modal GPU", "Spins up an isolated NVIDIA GPU ($0 idle) and records starting val_loss."],
      how2: ["Mutate & train train.py", "Proposes code edits from GPU telemetry and trains every trial under the budget."],
      how3: ["Download winning train.py", "Export the verified PyTorch script, unified diff & shareable proof link."],
    },
    "kernel-evolve": {
      title: "Kernel Evolve (Triton GPU Speedup)",
      step1: "Reference op & starting candidate",
      desc: "Benchmarks your reference PyTorch op on real CUDA hardware, synthesizes fused Triton GPU kernels, verifies exact torch.allclose across tensor shapes, and measures CUDA-event speedup.",
      goalPlaceholder: "e.g. Fuse RMSNorm + SiLU into a single-pass Triton kernel >10x faster",
      targetPlaceholder: "e.g. 10",
      how1: ["Benchmark reference on CUDA", "Measures exact CUDA-event latency across all test tensor shapes."],
      how2: ["Synthesize & verify Triton kernels", "Every mutation must pass torch.allclose before speedup is credited."],
      how3: ["Download fused kernel.py", "Export drop-in Triton kernel with verified speedup & max numerical diff."],
    },
    "rlvr-grpo": {
      title: "RLVR / GRPO Fine-Tuning (LoRA Weights)",
      step1: "Base Qwen model & deterministic verifier",
      desc: "Runs real Group-Relative Policy Optimization (GRPO) on Modal GPU using verifier rewards on training cases only, evaluates blindly on unseen holdout, and outputs downloadable LoRA weights.",
      goalPlaceholder: "e.g. Internalize our proprietary JSON routing schema into Qwen2.5-0.5B LoRA weights",
      targetPlaceholder: "e.g. 0.90",
      how1: ["Eval base weights on holdout", "Measures zero-shot accuracy of base Qwen with LoRA disabled."],
      how2: ["Update LoRA weights via GRPO", "Samples grouped rollouts, scores with deterministic verifier, updates weights."],
      how3: ["Download LoRA .zip checkpoint", "Export PEFT adapter ready for vLLM, HuggingFace, or local inference."],
    },
    "selfplay-sft": {
      title: "Self-Play LoRA Distillation",
      step1: "Student model & distillation dataset",
      desc: "Trains a student LoRA on Modal GPU, inspects its remaining errors, synthesizes failure-targeted training pairs for the next round, and verifies accuracy jump on unseen holdout.",
      goalPlaceholder: "e.g. Distill internal incident routing codes into a fast 0.5B specialist LoRA",
      targetPlaceholder: "e.g. 0.95",
      how1: ["Train seed LoRA on GPU", "Fine-tunes Qwen LoRA on initial training split and audits failure modes."],
      how2: ["Synthesize failure-targeted pairs", "Generates hard disambiguation examples and runs the next SFT round on GPU."],
      how3: ["Download specialist LoRA .zip", "Export verified PEFT adapter weights with unseen holdout proof."],
    },
    prompt: {
      title: "Prompt / Skill Loop (No GPU)",
      step1: "Your prompt or skill instructions",
      desc: "Fast no-GPU prompt optimization: proposes targeted revisions from training mistakes and verifies statistically on unseen holdout cases.",
      goalPlaceholder: "e.g. Stop misrouting login issues that mention billing words",
      targetPlaceholder: "Target (opt)",
      how1: ["Measure baseline prompt", "Scores your starting prompt on real holdout cases."],
      how2: ["Evolve revisions via LLM", "Searches better phrasings using only training failures."],
      how3: ["Copy verified winner", "Only recommends the new prompt when holdout proves a real gain."],
    },
  };

  const state = {
    apiKey: localStorage.getItem(KEY_STORAGE) || "",
    publicInfo: null,
    catalog: null,
    activeLoop: "autoresearch",
    activeCurlLoop: "autoresearch",
    activeJob: null,
    selectedTrialIdx: null,
    pollTimer: null,
    autoDraftOnRun: false,
    promptPreset: "router",
    promptScoring: {},
  };

  function usd(microusd) {
    const val = Number(microusd || 0) / 1_000_000;
    if (val === 0) return "$0.00";
    return val < 0.01 ? `$${val.toFixed(4)}` : `$${val.toFixed(2)}`;
  }

  function formatMetric(val, metricName) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Number(val);
    if (metricName === "val_loss") return num.toFixed(4);
    if (metricName === "speedup") return `${num.toFixed(2)}x`;
    if (metricName === "holdout_accuracy" || metricName === "holdout") return `${Math.round(num * 100)}%`;
    return num.toFixed(3);
  }

  function formatDelta(base, cand, metricName, direction) {
    if (typeof base !== "number" || typeof cand !== "number") return "";
    if (metricName === "val_loss") {
      if (base > 0) {
        const pctDrop = ((base - cand) / base) * 100;
        return pctDrop >= 0 ? `-${pctDrop.toFixed(1)}% loss` : `+${Math.abs(pctDrop).toFixed(1)}% loss`;
      }
      return `${(cand - base).toFixed(4)}`;
    }
    if (metricName === "speedup") return `${cand.toFixed(2)}x faster`;
    const pts = Math.round((cand - base) * 100);
    return pts >= 0 ? `+${pts} pts` : `${pts} pts`;
  }

  function loopLabel(id) {
    const map = {
      autoresearch: "Autoresearch",
      "kernel-evolve": "Kernel Evolve",
      "rlvr-grpo": "RLVR / GRPO",
      "selfplay-sft": "Self-Play SFT",
      prompt: "Prompt",
    };
    return map[id] || id || "Run";
  }

  function showBanner(text, kind = "ok") {
    const el = $("global-banner");
    el.textContent = text;
    el.className = `banner ${kind}`;
    el.hidden = false;
  }

  async function api(path, { method = "GET", body = null, auth = true } = {}) {
    const headers = {};
    if (auth && state.apiKey) headers["Authorization"] = `Bearer ${state.apiKey}`;
    if (body !== null) headers["Content-Type"] = "application/json";
    const resp = await fetch(path, { method, headers, body: body !== null ? JSON.stringify(body) : undefined });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const err = new Error(data.error || `Request failed (${resp.status})`);
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === name));
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.hidden = panel.id !== `tab-${name}`;
    });
    if (name === "runs") {
      loadBilling();
      loadRuns();
      loadEvolution();
    }
    if (name === "connect") renderSnippets();
  }

  function syncAuthUI() {
    const hasKey = Boolean(state.apiKey);
    $("balance-pill").hidden = !hasKey;
    $("disconnect-btn").hidden = !hasKey;
    $("connect-toggle-btn").hidden = hasKey;
    $("create-key-btn").hidden = hasKey;
    $("copy-key-btn").hidden = !hasKey;
    $("active-key-preview").hidden = !hasKey;
    $("billing-start-btn").hidden = hasKey;

    if (hasKey) {
      $("active-key-preview").textContent = `${state.apiKey.slice(0, 10)}...${state.apiKey.slice(-4)}`;
      $("key-banner-title").textContent = "Your API key is connected";
      $("key-banner-sub").textContent = "Pre-filled into your MCP config, chat prompts, and curl snippets below.";
    } else {
      $("key-banner-title").textContent = "Get your free API key";
      $("key-banner-sub").textContent = "Instant $1.00 trial credit for live Modal GPU runs — no credit card required.";
    }
    renderSnippets();
  }

  function setApiKey(key) {
    state.apiKey = key || "";
    if (state.apiKey) localStorage.setItem(KEY_STORAGE, state.apiKey);
    else localStorage.removeItem(KEY_STORAGE);
    syncAuthUI();
  }

  async function ensureApiKey() {
    if (state.apiKey) return state.apiKey;
    const created = await api("/v1/signup", { method: "POST", body: {}, auth: false });
    setApiKey(created.api_key);
    updateUsageUI(created.usage);
    await refreshSession();
    showBanner(`Free workspace ready with ${usd(created.usage.remaining_microusd)} credit. Copy your API key anytime on the "Chat & API" tab.`, "ok");
    return state.apiKey;
  }

  function getDlStarter(loopId) {
    const info = state.catalog || state.publicInfo;
    const found = (info && info.dl_loops ? info.dl_loops : []).find((item) => item.id === loopId);
    return found ? found.starter : null;
  }

  function populateCatalog(info) {
    // GPU tiers select + pricing table
    const gpuSel = $("gpu-tier-select");
    const prevGpu = gpuSel.value;
    gpuSel.innerHTML = "";
    const gpuBody = $("gpu-pricing-body");
    gpuBody.innerHTML = "";
    for (const g of info.gpu_tiers || []) {
      const perMin = Number(g.billed_usd_per_minute ?? g.billed_usd_per_min ?? 0);
      const opt = document.createElement("option");
      opt.value = g.id;
      opt.textContent = `${g.name} (${g.vram_gb}GB) · $${perMin.toFixed(3)}/min`;
      gpuSel.appendChild(opt);

      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = g.name;
      const tdVram = document.createElement("td");
      tdVram.className = "mono";
      tdVram.textContent = `${g.vram_gb} GB`;
      const tdBest = document.createElement("td");
      tdBest.className = "muted";
      tdBest.textContent = g.best_for || g.recommended_for || "";
      const tdPrice = document.createElement("td");
      tdPrice.className = "mono";
      tdPrice.textContent = `$${perMin.toFixed(3)}/min`;
      tr.append(tdName, tdVram, tdBest, tdPrice);
      gpuBody.appendChild(tr);
    }
    if (prevGpu && [...gpuSel.options].some((o) => o.value === prevGpu)) gpuSel.value = prevGpu;
    else if ([...gpuSel.options].some((o) => o.value === "L4")) gpuSel.value = "L4";

    // Base LoRA models select
    const ftSel = $("ft-base-model");
    const prevFt = ftSel.value;
    ftSel.innerHTML = "";
    const modelsList = $("models-pricing-list");
    modelsList.innerHTML = "";
    for (const m of info.base_llm_models || ["Qwen/Qwen2.5-0.5B-Instruct"]) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      ftSel.appendChild(opt);

      const row = document.createElement("div");
      row.className = "history-row";
      const left = document.createElement("strong");
      left.className = "mono small-text";
      left.textContent = m;
      const right = document.createElement("span");
      right.className = "pill gpu";
      right.textContent = "LoRA GPU";
      row.append(left, right);
      modelsList.appendChild(row);
    }
    if (prevFt && [...ftSel.options].some((o) => o.value === prevFt)) ftSel.value = prevFt;

    // LLM models (Target & Proposer)
    const targetSel = $("target-model-select");
    const propSel = $("proposer-model-select");
    targetSel.innerHTML = "";
    propSel.innerHTML = "";
    const autoProp = document.createElement("option");
    autoProp.value = "";
    autoProp.textContent = "Auto (best configured proposer)";
    propSel.appendChild(autoProp);

    for (const m of info.models || []) {
      const o1 = document.createElement("option");
      o1.value = m.id;
      o1.textContent = m.name;
      targetSel.appendChild(o1);

      const o2 = document.createElement("option");
      o2.value = m.id;
      o2.textContent = m.name;
      propSel.appendChild(o2);

      const row = document.createElement("div");
      row.className = "history-row";
      const left = document.createElement("span");
      left.className = "small-text";
      left.textContent = m.name;
      const right = document.createElement("span");
      right.className = "pill";
      right.textContent = "Proposer / LLM";
      row.append(left, right);
      modelsList.appendChild(row);
    }

    // Prompt optimizers & objectives
    const optSel = $("optimizer-select");
    optSel.innerHTML = "";
    for (const o of info.optimizers || []) {
      const el = document.createElement("option");
      el.value = o.id;
      el.textContent = o.id === "auto" ? "Auto (recommended)" : `${o.name} (${o.id})`;
      optSel.appendChild(el);
    }
    const objSel = $("objective-select");
    objSel.innerHTML = "";
    for (const obj of info.objectives || []) {
      const el = document.createElement("option");
      el.value = obj.id;
      el.textContent = obj.name;
      objSel.appendChild(el);
    }

    // Topbar badges
    const gpuBadge = $("gpu-badge");
    gpuBadge.hidden = false;
    if (info.modal_enabled) {
      gpuBadge.textContent = "Modal GPUs Live";
      gpuBadge.className = "pill gpu";
    } else {
      gpuBadge.textContent = "GPUs Offline";
      gpuBadge.className = "pill err";
    }
    const modeBadge = $("mode-badge");
    modeBadge.hidden = false;
    modeBadge.textContent = info.mode === "demo" ? "Built-in Proposer" : "Live LLM Proposer";
    modeBadge.className = `pill ${info.mode === "demo" ? "demo" : "live"}`;

    if (info.evolution) {
      const evo = info.evolution;
      const evoBadge = $("evo-badge");
      evoBadge.hidden = false;
      const benchPct = evo.active_benchmark_score > 0 ? ` · ${Math.round(evo.active_benchmark_score * 100)}% Meta-Bench` : ` · ${evo.strategies_count || 0} Playbooks`;
      evoBadge.textContent = `Engine Gen v${evo.active_generation || 1}${benchPct}`;
    }

    updateCostEstimate();
  }

  function loadLoopStarter(loopId, { force = false } = {}) {
    if (loopId === "prompt") {
      loadPromptPreset(state.promptPreset || "router");
      return;
    }
    const starter = getDlStarter(loopId);
    if (!starter) return;
    if (loopId === "autoresearch") {
      if (force || !$("ar-code").value.trim()) $("ar-code").value = starter.code || "";
      $("ar-budget-sec").value = String(starter.time_budget_sec || 15);
      $("dl-trials").value = String(starter.max_trials || 3);
      if (force || !$("goal-input").value.trim()) {
        $("goal-input").value = "Lower held-out val_loss with better optimizer, architecture, and LR schedule.";
      }
    } else if (loopId === "kernel-evolve") {
      if (force || !$("ke-ref").value.trim()) $("ke-ref").value = starter.reference_code || "";
      if (force || !$("ke-cand").value.trim()) $("ke-cand").value = starter.candidate_code || "";
      $("ke-shapes").value = JSON.stringify(starter.shapes || [[256, 1024], [1024, 2048], [2048, 4096]]);
      $("ke-dtype").value = starter.dtype || "float16";
      $("dl-trials").value = String(starter.max_trials || 3);
      if (force || !$("goal-input").value.trim()) {
        $("goal-input").value = "Fuse RMSNorm + SiLU into a fast Triton GPU kernel passing torch.allclose.";
      }
    } else if (loopId === "rlvr-grpo" || loopId === "selfplay-sft") {
      if (starter.base_model) $("ft-base-model").value = starter.base_model;
      $("ft-objective").value = starter.objective || "normalized";
      $("ft-system-prompt").value = starter.system_prompt || "";
      $("ft-scoring-json").value = JSON.stringify(starter.scoring || {});
      $("train-input").value = JSON.stringify(starter.train || [], null, 2);
      $("holdout-input").value = JSON.stringify(starter.holdout || [], null, 2);
      $("dl-trials").value = String(starter.max_trials || 2);
      if (loopId === "rlvr-grpo") {
        $("ft-steps").value = String(starter.steps || 6);
        $("ft-group").value = String(starter.group_size || 4);
        $("ft-lr").value = "0.0005";
        $("goal-input").value = "RL-finetune Qwen LoRA weights to master our internal JSON incident queue schema.";
      } else {
        $("ft-epochs").value = String(starter.epochs || 6);
        $("ft-lr").value = "0.0004";
        $("goal-input").value = "Iteratively distill internal ticket routing codes into Qwen LoRA weights.";
      }
      updateDatasetSummary();
    }
    updateCostEstimate();
  }

  function loadPromptPreset(name) {
    const p = PROMPT_PRESETS[name];
    if (!p) return;
    state.promptPreset = name;
    state.autoDraftOnRun = false;
    state.promptScoring = p.scoring || {};
    $("prompt-input").value = p.prompt;
    $("goal-input").value = p.goal;
    $("objective-select").value = p.objective;
    $("train-input").value = JSON.stringify(p.train, null, 2);
    $("holdout-input").value = JSON.stringify(p.holdout, null, 2);
    document.querySelectorAll("#prompt-mode-bar .chip[data-preset]").forEach((c) => {
      c.classList.toggle("active", c.dataset.preset === name);
    });
    $("cases-badge").textContent = "Ready";
    $("cases-badge").className = "inline-badge";
    $("cases-hint").textContent = `${p.train.length} train + ${p.holdout.length} unseen holdout cases loaded.`;
  }

  function updateDatasetSummary() {
    try {
      const tr = JSON.parse($("train-input").value || "[]");
      const ho = JSON.parse($("holdout-input").value || "[]");
      $("ft-dataset-summary").textContent = `${tr.length} train examples + ${ho.length} unseen holdout cases loaded (edit in Advanced drawer below).`;
      $("adv-summary-tag").textContent = `${tr.length} train · ${ho.length} holdout`;
    } catch {
      $("ft-dataset-summary").textContent = "Edit train & holdout JSON inside the Advanced drawer below.";
    }
  }

  function updateCostEstimate() {
    const el = $("cost-estimate");
    if (state.activeLoop === "prompt") {
      el.textContent = "No GPU · ~$0.01–$0.05/run";
      return;
    }
    const info = state.catalog || state.publicInfo;
    const gpuId = $("gpu-tier-select").value || "L4";
    const tier = (info && info.gpu_tiers ? info.gpu_tiers : []).find((g) => g.id === gpuId);
    const trials = Math.max(1, Number($("dl-trials").value || 3));
    if (!tier) {
      el.textContent = "";
      return;
    }
    const perMin = Number(tier.billed_usd_per_minute ?? tier.billed_usd_per_min ?? 0);
    const estMin = state.activeLoop === "kernel-evolve" ? 0.25 * trials : 0.45 * trials;
    const estUsd = Math.max(0.01, estMin * perMin);
    el.textContent = `Est. ~$${estUsd.toFixed(2)} on ${tier.id} ($0 idle)`;
  }

  function selectLoop(loopId, { resetStarter = true } = {}) {
    state.activeLoop = loopId;
    const isPrompt = loopId === "prompt";
    const meta = LOOP_META[loopId] || LOOP_META.autoresearch;

    document.querySelectorAll(".loop-card").forEach((c) => {
      c.classList.toggle("active", !isPrompt && c.dataset.loop === loopId);
    });
    $("prompt-mode-bar").hidden = !isPrompt;
    $("prompt-mode-toggle").classList.toggle("active", isPrompt);

    $("panel-autoresearch").hidden = loopId !== "autoresearch";
    $("panel-kernel-evolve").hidden = loopId !== "kernel-evolve";
    $("panel-finetune").hidden = !(loopId === "rlvr-grpo" || loopId === "selfplay-sft");
    $("panel-prompt").hidden = !isPrompt;

    $("gpu-compute-row").hidden = isPrompt;
    $("prompt-compute-row").hidden = !isPrompt;

    $("adv-kernel").hidden = loopId !== "kernel-evolve";
    $("adv-finetune").hidden = !(loopId === "rlvr-grpo" || loopId === "selfplay-sft");
    $("adv-prompt").hidden = !isPrompt;
    $("adv-dataset").hidden = !(loopId === "rlvr-grpo" || loopId === "selfplay-sft" || isPrompt);
    $("ft-steps-wrap").hidden = loopId !== "rlvr-grpo";
    $("ft-group-wrap").hidden = loopId !== "rlvr-grpo";
    $("ft-epochs-wrap").hidden = loopId !== "selfplay-sft";
    $("reset-starter-btn").hidden = isPrompt;

    $("step1-label").innerHTML = `<span class="step-num">1</span> ${meta.step1}`;
    $("goal-input").placeholder = meta.goalPlaceholder;
    $("target-score-input").placeholder = meta.targetPlaceholder;
    $("target-score-input").value = "";
    $("run-btn").textContent = isPrompt ? "Improve my prompt →" : `Launch ${loopLabel(loopId)} on Modal GPU →`;

    // Update empty console explainer
    $("empty-loop-title").textContent = meta.title;
    $("empty-loop-desc").textContent = meta.desc;
    $("how-1-title").textContent = meta.how1[0];
    $("how-1-desc").textContent = meta.how1[1];
    $("how-2-title").textContent = meta.how2[0];
    $("how-2-desc").textContent = meta.how2[1];
    $("how-3-title").textContent = meta.how3[0];
    $("how-3-desc").textContent = meta.how3[1];
    $("adv-summary-tag").textContent = "";

    if (resetStarter) loadLoopStarter(loopId, { force: true });
    updateCostEstimate();
  }

  // -------------------------------------------------------------------------
  // Live & Finished SVG Metric Trajectory Chart (100% strict-CSP safe!)
  // -------------------------------------------------------------------------

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== null) el.textContent = text;
    return el;
  }

  function renderCurve(container, { baseline, points, metricName, direction, target }) {
    container.innerHTML = "";
    const series = [];
    const hasBaselinePoint = (points || []).some((p) => p.status === "baseline" && typeof p.metric === "number");
    if (typeof baseline === "number" && !hasBaselinePoint) {
      series.push({ label: "Base", value: baseline, status: "baseline" });
    }
    for (const p of points || []) {
      if (typeof p.metric === "number") {
        series.push({
          label: p.status === "baseline" ? "Base" : `T${p.id}`,
          value: p.metric,
          status: p.status || "kept",
        });
      }
    }
    if (series.length === 0) return false;

    const W = 540;
    const H = 176;
    const padL = 56;
    const padR = 24;
    const padT = 20;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const allVals = series.map((s) => s.value);
    if (typeof target === "number") allVals.push(target);
    let minV = Math.min(...allVals);
    let maxV = Math.max(...allVals);
    if (Math.abs(maxV - minV) < 1e-6) {
      minV = Math.max(0, minV - 0.1);
      maxV = maxV + 0.1;
    } else {
      const span = maxV - minV;
      minV = Math.max(metricName === "val_loss" || metricName === "speedup" || metricName === "holdout_accuracy" ? 0 : minV - span * 0.15, minV - span * 0.15);
      maxV = maxV + span * 0.15;
    }

    const xOf = (idx) => (series.length === 1 ? padL + plotW / 2 : padL + (idx / (series.length - 1)) * plotW);
    const yOf = (val) => padT + ((maxV - val) / (maxV - minV)) * plotH;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${metricName} progression chart` });

    // Subtle horizontal gridlines + Y labels
    for (let g = 0; g <= 2; g++) {
      const frac = g / 2;
      const val = maxV - frac * (maxV - minV);
      const y = padT + frac * plotH;
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#232b3e", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", {
        x: padL - 8, y: y + 4, fill: "#94a3b8", "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "end",
      }, formatMetric(val, metricName)));
    }

    // Baseline dashed reference line
    if (typeof baseline === "number") {
      const by = yOf(baseline);
      svg.appendChild(svgEl("line", {
        x1: padL, y1: by, x2: W - padR, y2: by, stroke: "#64748b", "stroke-width": 1, "stroke-dasharray": "4 4",
      }));
    }

    // Optional Target score line
    if (typeof target === "number") {
      const ty = yOf(target);
      svg.appendChild(svgEl("line", {
        x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "#818cf8", "stroke-width": 1.3, "stroke-dasharray": "5 3",
      }));
      svg.appendChild(svgEl("text", {
        x: W - padR, y: Math.max(12, ty - 4), fill: "#a5b4fc", "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "end",
      }, `Target ${formatMetric(target, metricName)}`));
    }

    // Best-so-far frontier line
    let bestSoFar = series[0].value;
    const pathCoords = series.map((pt, idx) => {
      if (idx > 0) {
        bestSoFar = direction === "lower" ? Math.min(bestSoFar, pt.value) : Math.max(bestSoFar, pt.value);
      }
      return `${xOf(idx).toFixed(1)},${yOf(bestSoFar).toFixed(1)}`;
    });
    if (pathCoords.length >= 2) {
      svg.appendChild(svgEl("polyline", {
        points: pathCoords.join(" "), fill: "none", stroke: "#22c55e", "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round",
      }));
    }

    // Trial points & X labels
    series.forEach((pt, idx) => {
      const cx = xOf(idx);
      const cy = yOf(pt.value);
      const fill = pt.status === "baseline" ? "#94a3b8" : pt.status === "kept" ? "#22c55e" : "#475569";
      svg.appendChild(svgEl("circle", { cx, cy, r: pt.status === "kept" ? 5 : 4, fill, stroke: "#090b10", "stroke-width": 1.5 }));
      svg.appendChild(svgEl("text", {
        x: cx, y: H - 8, fill: "#94a3b8", "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "middle",
      }, pt.label));
      if (idx === 0 || idx === series.length - 1 || pt.status === "kept") {
        svg.appendChild(svgEl("text", {
          x: cx, y: Math.max(12, cy - 9), fill: pt.status === "kept" ? "#86efac" : "#cbd5e1",
          "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "middle",
        }, formatMetric(pt.value, metricName)));
      }
    });

    container.appendChild(svg);
    return true;
  }

  function renderDiff(container, diffText) {
    container.innerHTML = "";
    for (const line of String(diffText || "").split("\n")) {
      const span = document.createElement("span");
      if (line.startsWith("+") && !line.startsWith("+++")) span.className = "diff-add";
      else if (line.startsWith("-") && !line.startsWith("---")) span.className = "diff-del";
      else if (line.startsWith("@@") || line.startsWith("---") || line.startsWith("+++")) span.className = "diff-hdr";
      span.textContent = line + "\n";
      container.appendChild(span);
    }
  }

  function renderCaseCards(container, cases) {
    container.innerHTML = "";
    for (const item of cases || []) {
      const card = document.createElement("div");
      card.className = "case-card";
      const inp = document.createElement("div");
      inp.className = "case-in";
      inp.textContent = item.input || "";
      const pair = document.createElement("div");
      pair.className = "case-pair";
      const before = document.createElement("div");
      before.className = "case-before";
      before.textContent = `Before: ${item.baseline_output || "(empty)"}`;
      const after = document.createElement("div");
      after.className = "case-after";
      after.textContent = `After: ${item.candidate_output || "(empty)"}`;
      pair.append(before, after);
      card.append(inp, pair);
      container.appendChild(card);
    }
  }

  function renderTrialInspector(trials, metricName) {
    const block = $("trial-inspector-block");
    const pills = $("trial-pills");
    const detail = $("trial-detail");
    pills.innerHTML = "";
    detail.hidden = true;

    if (!Array.isArray(trials) || trials.length === 0) {
      block.hidden = true;
      return;
    }
    block.hidden = false;

    const showTrial = (t, btnEl) => {
      pills.querySelectorAll(".trial-pill").forEach((b) => b.classList.remove("selected"));
      btnEl.classList.add("selected");
      detail.innerHTML = "";
      detail.hidden = false;

      const head = document.createElement("div");
      head.className = "label-row";
      const title = document.createElement("strong");
      title.className = "small-heading";
      title.textContent = `Trial #${t.id} — ${String(t.status || "").toUpperCase()}`;
      const meta = document.createElement("span");
      meta.className = "mono muted small-text";
      const parts = [];
      if (typeof t.metric === "number") parts.push(formatMetric(t.metric, metricName));
      if (typeof t.gpu_seconds === "number") parts.push(`${t.gpu_seconds}s GPU`);
      meta.textContent = parts.join(" · ");
      head.append(title, meta);
      detail.appendChild(head);

      if (t.hypothesis) {
        const hyp = document.createElement("p");
        hyp.className = "small-text";
        hyp.textContent = t.hypothesis;
        detail.appendChild(hyp);
      }
      if (t.error) {
        const err = document.createElement("p");
        err.className = "error-text";
        err.textContent = t.error;
        detail.appendChild(err);
      }
      if (Array.isArray(t.step_history) && t.step_history.length) {
        const pre = document.createElement("pre");
        pre.className = "code-box small-code";
        pre.textContent = t.step_history
          .map((s) => `Step ${s.step}: mean_reward=${s.mean_train_reward} | updated=${s.updated_samples} | loss=${s.loss}`)
          .join("\n");
        detail.appendChild(pre);
      }
      if (Array.isArray(t.epoch_losses) && t.epoch_losses.length) {
        const pre = document.createElement("pre");
        pre.className = "code-box small-code";
        pre.textContent = `Train pairs: ${t.train_pairs_count || "?"}\nEpoch losses: ${t.epoch_losses.join(" → ")}`;
        detail.appendChild(pre);
      }
      if (t.diff) {
        const diffPre = document.createElement("pre");
        diffPre.className = "diff-box";
        renderDiff(diffPre, t.diff);
        detail.appendChild(diffPre);
      }
      if (t.logs) {
        const logPre = document.createElement("pre");
        logPre.className = "code-box small-code";
        logPre.textContent = t.logs;
        detail.appendChild(logPre);
      }
    };

    let defaultBtn = null;
    let defaultTrial = null;
    for (const t of trials) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `trial-pill ${t.status || ""}`;
      const dot = document.createElement("span");
      dot.className = "dot";
      const label = document.createElement("span");
      const mText = typeof t.metric === "number" ? formatMetric(t.metric, metricName) : (t.status || "failed");
      label.textContent = `T${t.id}: ${mText}`;
      btn.append(dot, label);
      btn.addEventListener("click", () => showTrial(t, btn));
      pills.appendChild(btn);
      if (t.status === "kept" || !defaultBtn) {
        defaultBtn = btn;
        defaultTrial = t;
      }
    }
    if (defaultBtn && defaultTrial) showTrial(defaultTrial, defaultBtn);
  }

  function loraSnippetText(baseModel, filename) {
    return [
      `# Unzip ${filename} to ./rsi_lora_adapter, then run:`,
      `from transformers import AutoModelForCausalLM, AutoTokenizer`,
      `from peft import PeftModel`,
      `base = AutoModelForCausalLM.from_pretrained("${baseModel}", device_map="auto")`,
      `model = PeftModel.from_pretrained(base, "./rsi_lora_adapter")`,
      `tokenizer = AutoTokenizer.from_pretrained("./rsi_lora_adapter")`,
    ].join("\n");
  }

  async function triggerAuthenticatedDownload(url, fallbackName) {
    try {
      const headers = {};
      if (state.apiKey && !url.includes("/v1/share/")) {
        headers["Authorization"] = `Bearer ${state.apiKey}`;
      }
      const resp = await fetch(url, { headers });
      if (!resp.ok) throw new Error(`Download failed (${resp.status})`);
      const blob = await resp.blob();
      const disp = resp.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="([^"]+)"/);
      const fname = match ? match[1] : fallbackName;
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
    } catch (err) {
      showBanner(err.message || "Could not download artifact.", "warn");
    }
  }

  // -------------------------------------------------------------------------
  // Render Active Job in Experiment Console
  // -------------------------------------------------------------------------

  function renderJob(job) {
    state.activeJob = job;
    $("result-empty").hidden = true;
    $("result-live").hidden = false;

    const running = job.state === "queued" || job.state === "running" || job.state === "cancel_requested";
    $("progress-box").hidden = !running;
    $("run-error-box").hidden = !job.error;
    if (job.error) $("run-error-box").textContent = job.error;

    const req = job.request || {};
    const isDl = req.kind === "dl" || (job.result && job.result.kind === "dl");
    const prog = job.progress || {};
    const res = job.result;

    if (running) {
      const stageLabels = {
        baseline_gpu: `Running baseline on Modal ${req.gpu || "GPU"}...`,
        propose: "Proposing mutations from GPU telemetry...",
      };
      let label = stageLabels[prog.stage] || (prog.stage ? `Stage: ${prog.stage.replaceAll("_", " ")}` : "Queued for worker...");
      if (prog.stage && prog.stage.startsWith("gpu_trial_")) {
        label = `Executing ${prog.stage.replaceAll("_", " ")} on Modal ${req.gpu || "GPU"}...`;
      } else if (prog.stage && (prog.stage.startsWith("grpo_") || prog.stage.startsWith("selfplay_"))) {
        label = `Training LoRA weights on Modal ${req.gpu || "GPU"} (${prog.stage.replaceAll("_", " ")})...`;
      }
      $("progress-title").textContent = label;
      const bits = [];
      if (prog.trials !== undefined && prog.planned_trials) bits.push(`Trial ${prog.trials}/${prog.planned_trials}`);
      if (typeof prog.gpu_seconds === "number" && prog.gpu_seconds > 0) bits.push(`${prog.gpu_seconds}s GPU elapsed`);
      if (job.usage && job.usage.spent_microusd) bits.push(`Spent ${usd(job.usage.spent_microusd)}`);
      $("progress-sub").textContent = bits.join(" · ") || "Allocating serverless GPU container...";

      // Live SVG curve during execution if trace has metrics
      const trace = Array.isArray(prog.trace) ? prog.trace : [];
      if (trace.length > 0) {
        const mName = req.loop === "autoresearch" ? "val_loss" : req.loop === "kernel-evolve" ? "speedup" : "holdout_accuracy";
        const dir = prog.direction || (mName === "val_loss" ? "lower" : "higher");
        $("curve-title").textContent = `Live ${mName} curve`;
        $("curve-meta").textContent = typeof prog.best_metric === "number" ? `Best: ${formatMetric(prog.best_metric, mName)}` : "";
        const drawn = renderCurve($("curve-chart"), {
          baseline: prog.baseline_metric,
          points: trace,
          metricName: mName,
          direction: dir,
          target: req.target_score,
        });
        $("curve-block").hidden = !drawn;
      } else {
        $("curve-block").hidden = true;
      }
      $("proof-summary").hidden = true;
      return;
    }

    if (!res) {
      $("curve-block").hidden = true;
      $("proof-summary").hidden = true;
      return;
    }

    $("proof-summary").hidden = false;

    const metricName = res.metric_name || "holdout";
    const direction = res.direction || "higher";
    const baseMetric = res.baseline_metric !== undefined ? res.baseline_metric : res.baseline_holdout;
    const candMetric = res.candidate_metric !== undefined ? res.candidate_metric : res.candidate_holdout;
    const verdict = (res.evidence && res.evidence.verdict) || (res.accepted ? "improved" : "not_improved");

    // Final SVG trajectory chart
    const curveDrawn = renderCurve($("curve-chart"), {
      baseline: baseMetric,
      points: res.trials || [],
      metricName,
      direction,
      target: res.target_score,
    });
    $("curve-block").hidden = !curveDrawn;
    if (curveDrawn) {
      $("curve-title").textContent = `${loopLabel(res.method || req.loop)} · ${metricName} trajectory`;
      $("curve-meta").textContent = res.target_reached ? "Target reached — stopped early" : `${(res.trials || []).length} trials`;
    }

    // Verdict banner
    const banner = $("verdict-banner");
    banner.className = `verdict-banner ${verdict}`;
    const vBadge = $("verdict-badge");
    vBadge.textContent = verdict === "improved" ? "Verified Improvement" : verdict === "promising" ? "Promising Gain" : "No Verified Gain";
    vBadge.className = `pill ${verdict === "improved" ? "live" : verdict === "promising" ? "demo" : ""}`;

    const hwBadge = $("gpu-hw-badge");
    if (isDl && res.gpu_name) {
      hwBadge.hidden = false;
      hwBadge.className = "pill gpu";
      hwBadge.textContent = `${res.gpu_name} · ${res.gpu_seconds_total || 0}s`;
    } else {
      hwBadge.hidden = true;
    }

    const costSpent = job.usage ? job.usage.spent_microusd : 0;
    $("m-cost").textContent = costSpent ? `Billed ${usd(costSpent)}` : "";
    $("m-base-label").textContent = metricName === "val_loss" ? "Baseline val_loss" : metricName === "speedup" ? "Baseline Speed" : "Baseline Holdout";
    $("m-cand-label").textContent = metricName === "val_loss" ? "Winner val_loss" : metricName === "speedup" ? "Winner Speedup" : "Winner Holdout";
    $("m-baseline").textContent = formatMetric(baseMetric, metricName);
    $("m-candidate").textContent = formatMetric(candMetric, metricName);
    $("m-delta").textContent = formatDelta(baseMetric, candMetric, metricName, direction);
    $("verdict-note").textContent = (res.evidence && res.evidence.note) || "";

    // Download / Copy buttons
    const dlBtn = $("download-winner-btn");
    const copyBtn = $("copy-winner-btn");
    if (job.download_url) {
      dlBtn.hidden = false;
      dlBtn.textContent = res.checkpoint_id
        ? `Download LoRA .zip (${res.artifact_bytes ? (res.artifact_bytes / 1e6).toFixed(1) + " MB" : "adapter"})`
        : `Download ${res.download_filename || "winner.py"}`;
      dlBtn.onclick = () => triggerAuthenticatedDownload(job.download_url, res.download_filename || "artifact.bin");
    } else {
      dlBtn.hidden = true;
    }

    const winnerCode = res.winner_code || (res.winner && res.winner.text) || "";
    if (res.checkpoint_id) {
      $("winner-code-block").hidden = true;
      $("lora-block").hidden = false;
      $("lora-meta-title").textContent = `${res.checkpoint_id}.zip · ${res.base_model || "Qwen"}`;
      $("lora-size-tag").textContent = res.artifact_bytes ? `${(res.artifact_bytes / 1e6).toFixed(1)} MB PEFT LoRA` : "LoRA Ready";
      $("lora-snippet").textContent = loraSnippetText(res.base_model || "Qwen/Qwen2.5-0.5B-Instruct", res.download_filename || `${res.checkpoint_id}.zip`);
      copyBtn.textContent = "Copy PEFT load snippet";
      copyBtn.dataset.copyValue = $("lora-snippet").textContent;
    } else {
      $("lora-block").hidden = true;
      $("winner-code-block").hidden = false;
      $("winner-heading").textContent = res.download_filename ? `Winning ${res.download_filename}` : "Winning prompt";
      $("winner-text").textContent = winnerCode || JSON.stringify(res.winner || {}, null, 2);
      copyBtn.textContent = res.download_filename ? `Copy ${res.download_filename}` : "Copy winning prompt";
      copyBtn.dataset.copyValue = $("winner-text").textContent;
    }

    $("copy-share-btn").hidden = !job.share_url;
    $("copy-share-btn").dataset.shareUrl = job.share_url || "";

    // Trial Inspector
    renderTrialInspector(res.trials || [], metricName);

    // Unified Diff
    const diffText = res.code_diff || res.prompt_diff || "";
    $("diff-block").hidden = !diffText;
    if (diffText) renderDiff($("diff-view"), diffText);

    // Fixed & Regressed holdout cases
    const fixed = res.fixed_cases || [];
    $("fixed-block").hidden = fixed.length === 0;
    if (fixed.length) renderCaseCards($("fixed-list"), fixed);

    const regressed = res.regressed_cases || [];
    $("regressed-block").hidden = regressed.length === 0;
    if (regressed.length) renderCaseCards($("regressed-list"), regressed);

    // Platform Recursive Self-Improvement attribution
    const ml = res.meta_learning;
    const mlBlock = $("meta-learning-block");
    const mlCard = $("meta-learning-card");
    if (ml && typeof ml === "object") {
      mlBlock.hidden = false;
      mlCard.innerHTML = "";
      const top = document.createElement("div");
      top.className = "label-row";
      const heading = document.createElement("strong");
      heading.className = "small-heading";
      heading.textContent = `Engine Gen v${ml.active_generation || 1}`;
      const tag = document.createElement("span");
      tag.className = `pill ${ml.learned ? "live" : ""}`;
      tag.textContent = ml.learned
        ? `Queue: ${ml.pending_trajectories || 0}/${ml.auto_evolve_every || 10} for Gen v${(ml.active_generation || 1) + 1}`
        : "Private opt-out";
      top.append(heading, tag);
      mlCard.appendChild(top);

      if (Array.isArray(ml.accelerated_by) && ml.accelerated_by.length) {
        const p = document.createElement("p");
        p.className = "small-text muted";
        const names = ml.accelerated_by.map((x) => `${x.title} (${Math.round((x.win_rate || 0) * 100)}% win)`).join(" · ");
        p.textContent = `Accelerated by Playbooks: ${names}`;
        mlCard.appendChild(p);
      }
      if (Array.isArray(ml.promoted_strategies) && ml.promoted_strategies.length) {
        const p = document.createElement("p");
        p.className = "small-text";
        p.textContent = `Reinforced in Playbook Bank: ${ml.promoted_strategies.map((x) => x.title).join(", ")}${ml.trajectory_saved ? " (+1 anonymized trajectory added for Meta-LoRA training)" : ""}`;
        mlCard.appendChild(p);
      }
      if (Array.isArray(ml.traps_recorded) && ml.traps_recorded.length) {
        const p = document.createElement("p");
        p.className = "small-text muted";
        p.textContent = `Failure traps logged so future runs avoid them: ${ml.traps_recorded.join(", ")}`;
        mlCard.appendChild(p);
      }
    } else {
      mlBlock.hidden = true;
    }
  }

  // -------------------------------------------------------------------------
  // Polling & Submission
  // -------------------------------------------------------------------------

  function stopPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJob(jobId) {
    stopPolling();
    try {
      const job = await api(`/v1/jobs/${jobId}`);
      renderJob(job);
      if (job.state === "queued" || job.state === "running" || job.state === "cancel_requested") {
        state.pollTimer = setTimeout(() => pollJob(jobId), 1500);
      } else {
        await refreshSession();
      }
    } catch (err) {
      $("run-error-box").hidden = false;
      $("run-error-box").textContent = err.message;
    }
  }

  function parseJsonField(id, label) {
    try {
      return JSON.parse($(id).value);
    } catch {
      throw new Error(`${label} must be valid JSON.`);
    }
  }

  async function submitLaunch(e) {
    e.preventDefault();
    const errEl = $("form-error");
    errEl.hidden = true;
    const btn = $("run-btn");
    const origText = btn.textContent;
    btn.disabled = true;

    try {
      await ensureApiKey();
      const loop = state.activeLoop;
      const goal = $("goal-input").value.trim();
      const rawTarget = $("target-score-input").value.trim();
      const targetScore = rawTarget === "" ? null : Number(rawTarget);
      if (targetScore !== null && !Number.isFinite(targetScore)) {
        throw new Error("Target score must be a valid number.");
      }

      let payload;
      if (loop === "prompt") {
        const promptText = $("prompt-input").value.trim();
        if (!promptText) throw new Error("Enter a prompt to optimize.");
        if (state.autoDraftOnRun) {
          btn.textContent = "Drafting unseen test cases...";
          const drafted = await api("/v1/draft-tests", {
            method: "POST",
            body: {
              prompt: promptText,
              goal: goal || "Improve reliability on edge cases",
              objective: $("objective-select").value,
              proposer_model: $("proposer-model-select").value || undefined,
            },
          });
          const trList = (drafted.task && drafted.task.train) || drafted.train || [];
          const hoList = (drafted.task && drafted.task.holdout) || drafted.holdout || [];
          $("train-input").value = JSON.stringify(trList, null, 2);
          $("holdout-input").value = JSON.stringify(hoList, null, 2);
          state.promptScoring = drafted.scoring || {};
          state.autoDraftOnRun = false;
          updateUsageUI(drafted.usage);
        }
        const train = parseJsonField("train-input", "Train split");
        const holdout = parseJsonField("holdout-input", "Holdout split");
        payload = {
          optimizer: $("optimizer-select").value || "auto",
          model: $("target-model-select").value || undefined,
          proposer_model: $("proposer-model-select").value || undefined,
          artifact: { type: "prompt", text: promptText },
          objective: $("objective-select").value || "normalized",
          scoring: state.promptScoring || {},
          task: { train, holdout },
          budget: {
            max_calls: 200,
            max_cost_microusd: Math.round(Number($("prompt-budget").value || 0.25) * 1_000_000),
            max_seconds: 180,
          },
          method_options: { max_trials: Number($("prompt-trials").value || 4) },
        };
      } else {
        payload = {
          kind: "dl",
          loop,
          gpu: $("gpu-tier-select").value || "L4",
          max_trials: Number($("dl-trials").value || 3),
          budget_usd: Number($("dl-budget").value || 2.0),
          goal,
          seed: Number($("dl-seed").value || 42),
          allow_platform_learning: $("allow-learning-toggle").checked,
          proposer_model: $("proposer-model-select").value || undefined,
        };
        if (targetScore !== null) payload.target_score = targetScore;

        if (loop === "autoresearch") {
          payload.code = $("ar-code").value;
          payload.time_budget_sec = Number($("ar-budget-sec").value || 15);
        } else if (loop === "kernel-evolve") {
          payload.reference_code = $("ke-ref").value;
          payload.candidate_code = $("ke-cand").value;
          payload.shapes = parseJsonField("ke-shapes", "Tensor shapes");
          payload.dtype = $("ke-dtype").value || "float16";
        } else {
          payload.base_model = $("ft-base-model").value;
          payload.system_prompt = $("ft-system-prompt").value;
          payload.objective = $("ft-objective").value;
          payload.scoring = parseJsonField("ft-scoring-json", "Verifier scoring config");
          payload.task = {
            train: parseJsonField("train-input", "Train split"),
            holdout: parseJsonField("holdout-input", "Holdout split"),
          };
          payload.lr = Number($("ft-lr").value || 0.0004);
          if (loop === "rlvr-grpo") {
            payload.steps = Number($("ft-steps").value || 6);
            payload.group_size = Number($("ft-group").value || 4);
          } else {
            payload.epochs = Number($("ft-epochs").value || 6);
          }
        }
      }

      btn.textContent = loop === "prompt" ? "Starting optimization..." : `Dispatching to Modal ${payload.gpu}...`;
      const job = await api("/v1/optimize", { method: "POST", body: payload });
      renderJob(job);
      pollJob(job.id);
    } catch (err) {
      errEl.hidden = false;
      errEl.textContent = err.message || "Launch failed.";
      if (err.status === 402) {
        showBanner("Out of credits. Top up a prepaid GPU credit pack on the Runs & Credits tab.", "warn");
      }
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  // -------------------------------------------------------------------------
  // Tab 2: Chat & API Snippets
  // -------------------------------------------------------------------------

  function renderSnippets() {
    const origin = window.location.origin;
    const key = state.apiKey || "<YOUR_API_KEY>";
    const mcpUrl = `${origin}/mcp`;

    $("mcp-endpoint-code").textContent = mcpUrl;
    $("mcp-config-snippet").textContent = JSON.stringify({
      mcpServers: {
        "rsi-library": {
          url: mcpUrl,
          headers: { Authorization: `Bearer ${key}` },
        },
      },
    }, null, 2);

    $("chat-ex-1").textContent =
      `Use RSI Library MCP (launch_dl_loop) to run Autoresearch on a Modal L4 GPU with max_trials=3 and target_score=0.10. Poll get_run until finished and show me the before/after val_loss, diff, and proof URL.`;
    $("chat-ex-2").textContent =
      `Use RSI Library MCP (launch_dl_loop) to run Kernel Evolve on a Modal L4 GPU to fuse RMSNorm + SiLU into a Triton kernel. Return the verified speedup, max numerical diff, and download link.`;
    $("chat-ex-3").textContent =
      `Use RSI Library MCP (launch_dl_loop) to run RLVR/GRPO LoRA fine-tuning on Qwen/Qwen2.5-0.5B-Instruct on a Modal L4 GPU and return the blind holdout accuracy jump and LoRA .zip download URL.`;

    const curlBodies = {
      autoresearch: { loop: "autoresearch", gpu: "L4", time_budget_sec: 15, max_trials: 3, target_score: 0.1, budget_usd: 1.0 },
      "kernel-evolve": { loop: "kernel-evolve", gpu: "L4", max_trials: 3, target_score: 10.0, budget_usd: 1.0 },
      "rlvr-grpo": { loop: "rlvr-grpo", gpu: "L4", base_model: "Qwen/Qwen2.5-0.5B-Instruct", steps: 6, max_trials: 2, budget_usd: 1.5 },
      "selfplay-sft": { loop: "selfplay-sft", gpu: "L4", base_model: "Qwen/Qwen2.5-0.5B-Instruct", epochs: 6, max_trials: 2, budget_usd: 1.5 },
      prompt: {
        optimizer: "auto",
        artifact: { type: "prompt", text: "Classify support messages as billing or account." },
        objective: "normalized",
        task: { train: PROMPT_PRESETS.router.train.slice(0, 2), holdout: PROMPT_PRESETS.router.holdout.slice(0, 6) },
      },
    };
    const body = curlBodies[state.activeCurlLoop] || curlBodies.autoresearch;
    $("curl-snippet").textContent =
      `curl -X POST ${origin}/v1/optimize \\\n` +
      `  -H "Authorization: Bearer ${key}" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '${JSON.stringify(body)}'`;
  }

  // -------------------------------------------------------------------------
  // Tab 3: Runs & Credits (History + Stripe Checkout)
  // -------------------------------------------------------------------------

  function updateUsageUI(usage) {
    if (!usage) return;
    $("balance-text").textContent = usd(usage.remaining_microusd);
    $("b-remaining").textContent = usd(usage.remaining_microusd);
    $("b-spent").textContent = usd(usage.spent_microusd);
    $("b-limit").textContent = usd(usage.spend_limit_microusd);
  }

  function renderPacks(packs, billingEnabled, mode) {
    const grid = $("packs-grid");
    grid.innerHTML = "";
    $("billing-mode-note").textContent = billingEnabled
      ? "One-time Stripe Checkout top-up. Credits never expire and cover both Modal GPUs and LLM tokens."
      : mode === "demo"
      ? "Demo billing mode: clicking a pack adds instant test credits to this workspace."
      : "Stripe Checkout is not configured yet on this server.";

    for (const p of packs || []) {
      const card = document.createElement("div");
      card.className = `pack-card${p.id === "builder" ? " featured" : ""}`;
      const top = document.createElement("div");
      const name = document.createElement("strong");
      name.textContent = p.name;
      const price = document.createElement("div");
      price.className = "pack-price";
      price.textContent = `$${p.price_usd.toFixed(0)}`;
      const credit = document.createElement("div");
      credit.className = "pack-credit";
      credit.textContent = `$${p.credit_usd.toFixed(0)} compute credit`;
      const desc = document.createElement("p");
      desc.className = "pack-desc";
      desc.textContent = p.description;
      top.append(name, price, credit, desc);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = p.id === "builder" ? "btn primary small" : "btn secondary small";
      btn.textContent = billingEnabled ? `Buy ${p.name}` : `Add ${p.name} (Test)`;
      btn.addEventListener("click", () => startCheckout(p.id, btn));
      card.append(top, btn);
      grid.appendChild(card);
    }
  }

  async function startCheckout(packId, btn) {
    const msg = $("billing-message");
    msg.textContent = "";
    btn.disabled = true;
    try {
      await ensureApiKey();
      const res = await api("/v1/billing/checkout", { method: "POST", body: { pack: packId } });
      if (res.mode === "stripe" && res.checkout_url) {
        window.location.href = res.checkout_url;
        return;
      }
      if (res.usage) updateUsageUI(res.usage);
      msg.textContent = `Added $${res.pack.credit_usd.toFixed(0)} compute credit to your workspace.`;
      await loadBilling();
    } catch (err) {
      msg.textContent = err.message || "Checkout failed.";
    } finally {
      btn.disabled = false;
    }
  }

  async function loadBilling() {
    const info = state.catalog || state.publicInfo;
    if (info) renderPacks(info.credit_packs, Boolean(info.stripe_enabled), info.mode);
    if (!state.apiKey) {
      $("b-workspace").textContent = "No workspace connected yet — click 'Start free' or launch any GPU loop.";
      $("payments-list").innerHTML = `<p class="muted small-text">No payments yet.</p>`;
      return;
    }
    try {
      const data = await api("/v1/billing");
      updateUsageUI(data.usage);
      $("b-workspace").textContent = data.workspace_id ? `Workspace: ${data.workspace_id}` : "";
      renderPacks(data.packs || (info && info.credit_packs), Boolean(data.stripe_enabled), data.mode || (info ? info.mode : "live"));
      const list = $("payments-list");
      list.innerHTML = "";
      if (!data.payments || !data.payments.length) {
        list.innerHTML = `<p class="muted small-text">No Stripe top-ups yet.</p>`;
        return;
      }
      for (const pay of data.payments) {
        const row = document.createElement("div");
        row.className = "history-row";
        const left = document.createElement("div");
        left.innerHTML = `<strong>${pay.pack_id}</strong> <span class="muted small-text mono">${pay.stripe_session_id.slice(0, 18)}...</span>`;
        const right = document.createElement("span");
        right.className = "mono";
        right.textContent = `+${usd(pay.credit_microusd)}`;
        row.append(left, right);
        list.appendChild(row);
      }
    } catch (err) {
      $("billing-message").textContent = err.message;
    }
  }

  async function loadEvolution() {
    try {
      const evo = await api("/public/evolution", { auth: false });
      $("evo-gen").textContent = `Gen v${evo.active_generation || 1}`;
      $("evo-bench").textContent = evo.active_benchmark_score > 0
        ? `${Math.round(evo.active_benchmark_score * 100)}%`
        : "Baseline";
      $("evo-playbooks").textContent = String(evo.strategies_count || 0);
      $("evo-queue").textContent = `${evo.pending_trajectories || 0} / ${evo.auto_evolve_every || 10}`;

      const badge = $("evo-badge");
      badge.hidden = false;
      const benchPct = evo.active_benchmark_score > 0
        ? ` · ${Math.round(evo.active_benchmark_score * 100)}% Meta-Bench`
        : ` · ${evo.strategies_count || 0} Playbooks`;
      badge.textContent = `Engine Gen v${evo.active_generation || 1}${benchPct}`;

      const pbList = $("evo-playbooks-list");
      pbList.innerHTML = "";
      for (const pb of (evo.top_playbooks || []).slice(0, 6)) {
        const row = document.createElement("div");
        row.className = "history-row";
        const main = document.createElement("div");
        main.className = "run-row-main";
        const meta = document.createElement("div");
        meta.className = "run-row-meta";
        const loopPill = document.createElement("span");
        loopPill.className = "pill gpu";
        loopPill.textContent = loopLabel(pb.loop);
        const title = document.createElement("strong");
        title.className = "small-text";
        title.textContent = pb.title;
        meta.append(loopPill, title);
        const desc = document.createElement("span");
        desc.className = "muted small-text";
        desc.textContent = pb.pattern.slice(0, 150);
        main.append(meta, desc);

        const stat = document.createElement("span");
        stat.className = "pill live mono";
        stat.textContent = `${Math.round((pb.win_rate || 0) * 100)}% (${pb.wins}W/${pb.losses}L)`;
        row.append(main, stat);
        pbList.appendChild(row);
      }

      const genList = $("evo-generations-list");
      genList.innerHTML = "";
      for (const g of evo.generations || []) {
        const row = document.createElement("div");
        row.className = "history-row";
        const main = document.createElement("div");
        main.className = "run-row-main";
        const meta = document.createElement("div");
        meta.className = "run-row-meta";
        const title = document.createElement("strong");
        title.className = "mono small-text";
        title.textContent = `Gen v${g.generation}`;
        const st = document.createElement("span");
        st.className = `pill ${g.status === "active" ? "live" : g.status === "rejected" ? "err" : ""}`;
        st.textContent = g.status;
        meta.append(title, st);
        if (g.proposer_checkpoint_id) {
          const ck = document.createElement("span");
          ck.className = "pill gpu mono";
          ck.textContent = g.proposer_checkpoint_id.slice(0, 16);
          meta.appendChild(ck);
        }
        const notes = document.createElement("span");
        notes.className = "muted small-text";
        notes.textContent = g.notes || "";
        main.append(meta, notes);

        const score = document.createElement("span");
        score.className = "mono small-text";
        score.textContent = g.benchmark_candidate > 0
          ? `${Math.round(g.benchmark_baseline * 100)}% → ${Math.round(g.benchmark_candidate * 100)}%`
          : "seed";
        row.append(main, score);
        genList.appendChild(row);
      }

      const trapsList = $("evo-traps-list");
      trapsList.innerHTML = "";
      for (const tr of (evo.top_traps || []).slice(0, 4)) {
        const row = document.createElement("div");
        row.className = "history-row";
        const main = document.createElement("div");
        main.className = "run-row-main";
        const title = document.createElement("strong");
        title.className = "small-text";
        title.textContent = `${loopLabel(tr.loop)}: ${tr.title}`;
        const desc = document.createElement("span");
        desc.className = "muted small-text";
        desc.textContent = tr.pattern.slice(0, 150);
        main.append(title, desc);
        row.appendChild(main);
        trapsList.appendChild(row);
      }
    } catch {
      // Non-fatal public telemetry fetch
    }
  }

  async function loadRuns() {
    const list = $("runs-list");
    if (!state.apiKey) {
      list.innerHTML = `<p class="muted small-text">Launch any GPU loop on the Loops tab to see your run history and downloadable weights here.</p>`;
      return;
    }
    try {
      const data = await api("/v1/jobs?limit=30");
      list.innerHTML = "";
      if (!data.jobs || !data.jobs.length) {
        list.innerHTML = `<p class="muted small-text">No experiments run yet.</p>`;
        return;
      }
      for (const j of data.jobs) {
        const req = j.request || {};
        const res = j.result || {};
        const loopId = req.loop || req.method || "prompt";
        const row = document.createElement("div");
        row.className = "history-row";

        const main = document.createElement("div");
        main.className = "run-row-main";
        const meta = document.createElement("div");
        meta.className = "run-row-meta";
        const title = document.createElement("strong");
        title.textContent = loopLabel(loopId);
        meta.appendChild(title);

        if (req.gpu) {
          const gPill = document.createElement("span");
          gPill.className = "pill gpu";
          gPill.textContent = req.gpu;
          meta.appendChild(gPill);
        }
        const sPill = document.createElement("span");
        sPill.className = `pill ${j.state === "succeeded" && res.accepted ? "live" : j.state === "failed" ? "err" : ""}`;
        sPill.textContent = j.state === "succeeded" ? (res.accepted ? "improved" : "completed") : j.state;
        meta.appendChild(sPill);

        const sub = document.createElement("span");
        sub.className = "mono muted small-text";
        const mName = res.metric_name || "holdout";
        const bVal = res.baseline_metric !== undefined ? res.baseline_metric : res.baseline_holdout;
        const cVal = res.candidate_metric !== undefined ? res.candidate_metric : res.candidate_holdout;
        const metricStr = typeof bVal === "number" && typeof cVal === "number"
          ? `${formatMetric(bVal, mName)} → ${formatMetric(cVal, mName)}`
          : j.id;
        const gpuStr = res.gpu_seconds_total ? ` · ${res.gpu_seconds_total}s GPU` : "";
        const costStr = j.usage && j.usage.spent_microusd ? ` · ${usd(j.usage.spent_microusd)}` : "";
        sub.textContent = `${metricStr}${gpuStr}${costStr}`;
        main.append(meta, sub);

        const actions = document.createElement("div");
        actions.className = "btn-row";

        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "btn secondary small";
        openBtn.textContent = "Inspect";
        openBtn.addEventListener("click", async () => {
          const full = await api(`/v1/jobs/${j.id}`);
          switchTab("loops");
          renderJob(full);
          if (full.state === "queued" || full.state === "running") pollJob(full.id);
        });
        actions.appendChild(openBtn);

        if (j.download_url) {
          const dlBtn = document.createElement("button");
          dlBtn.type = "button";
          dlBtn.className = "btn primary small";
          dlBtn.textContent = res.checkpoint_id ? "LoRA .zip" : "Download";
          dlBtn.addEventListener("click", () => triggerAuthenticatedDownload(j.download_url, res.download_filename || "winner.py"));
          actions.appendChild(dlBtn);
        }

        if (j.share_url) {
          const shareLink = document.createElement("a");
          shareLink.href = j.share_url;
          shareLink.className = "btn ghost small";
          shareLink.textContent = "Proof ↗";
          actions.appendChild(shareLink);
        }

        row.append(main, actions);
        list.appendChild(row);
      }
    } catch (err) {
      list.innerHTML = `<p class="error-text">${err.message}</p>`;
    }
  }

  // -------------------------------------------------------------------------
  // Public Shared Proof Page (/runs/shr_...)
  // -------------------------------------------------------------------------

  async function renderSharePage(shareId) {
    $("workspace-app").hidden = true;
    $("main-nav").hidden = true;
    $("share-view").hidden = false;
    const card = $("share-card");
    card.textContent = "Loading verified experiment proof...";
    try {
      const data = await api(`/v1/share/${shareId}`, { auth: false });
      const res = data.result || {};
      const isDl = data.kind === "dl" || res.kind === "dl";
      const metricName = res.metric_name || "holdout";
      const direction = res.direction || "higher";
      const baseMetric = res.baseline_metric !== undefined ? res.baseline_metric : res.baseline_holdout;
      const candMetric = res.candidate_metric !== undefined ? res.candidate_metric : res.candidate_holdout;
      const verdict = (res.evidence && res.evidence.verdict) || (res.accepted ? "improved" : "not_improved");

      $("share-title").textContent = `${loopLabel(data.loop || res.method)} Proof`;
      $("share-sub").textContent = isDl
        ? `${res.gpu_name || data.gpu || "Modal GPU"} · ${res.gpu_seconds_total || 0}s GPU compute · ${data.goal || "Verified deep-learning RSI run"}`
        : "Verified holdout prompt optimization";

      card.innerHTML = "";
      const banner = document.createElement("div");
      banner.className = `verdict-banner ${verdict}`;
      banner.innerHTML = `
        <div class="verdict-top">
          <div class="btn-row">
            <span class="pill ${verdict === "improved" ? "live" : verdict === "promising" ? "demo" : ""}">${verdict === "improved" ? "Verified Improvement" : verdict === "promising" ? "Promising Gain" : "Completed"}</span>
            ${isDl && res.gpu_name ? `<span class="pill gpu">${res.gpu_name} · ${res.gpu_seconds_total || 0}s</span>` : ""}
          </div>
          <span class="mono muted small-text">${data.usage && data.usage.spent_microusd ? "Billed " + usd(data.usage.spent_microusd) : ""}</span>
        </div>
        <div class="score-hero">
          <div class="score-col"><span class="score-label">Baseline</span><strong>${formatMetric(baseMetric, metricName)}</strong></div>
          <span class="score-arrow">&rarr;</span>
          <div class="score-col"><span class="score-label">Winner</span><strong class="score-after">${formatMetric(candMetric, metricName)}</strong></div>
          <div class="score-delta">${formatDelta(baseMetric, candMetric, metricName, direction)}</div>
        </div>
        <p class="verdict-note"></p>
      `;
      banner.querySelector(".verdict-note").textContent = (res.evidence && res.evidence.note) || "";
      card.appendChild(banner);

      const shareDlUrl = data.download_url || data.share_download_url;
      if (shareDlUrl) {
        const actions = document.createElement("div");
        actions.className = "proof-actions";
        const dlBtn = document.createElement("a");
        dlBtn.href = shareDlUrl;
        dlBtn.className = "btn primary";
        dlBtn.textContent = res.checkpoint_id
          ? `Download Trained LoRA .zip (${res.artifact_bytes ? (res.artifact_bytes / 1e6).toFixed(1) + " MB" : "adapter"})`
          : `Download Verified ${res.download_filename || "winner.py"}`;
        actions.appendChild(dlBtn);
        card.appendChild(actions);
      }

      // Metric Curve
      const curveCard = document.createElement("div");
      curveCard.className = "curve-card";
      const curveWrap = document.createElement("div");
      curveWrap.className = "curve-svg-wrap";
      if (renderCurve(curveWrap, { baseline: baseMetric, points: res.trials || [], metricName, direction, target: data.target_score })) {
        curveCard.appendChild(curveWrap);
        card.appendChild(curveCard);
      }

      // Artifact or LoRA snippet
      if (res.checkpoint_id) {
        const blk = document.createElement("div");
        blk.className = "result-block";
        const h3 = document.createElement("h3");
        h3.textContent = "Load Trained LoRA Adapter";
        const pre = document.createElement("pre");
        pre.className = "code-box";
        pre.textContent = loraSnippetText(res.base_model || data.base_model || "Qwen/Qwen2.5-0.5B-Instruct", res.download_filename || `${res.checkpoint_id}.zip`);
        blk.append(h3, pre);
        card.appendChild(blk);
      } else if (res.winner_code || (res.winner && res.winner.text)) {
        const blk = document.createElement("div");
        blk.className = "result-block";
        const h3 = document.createElement("h3");
        h3.textContent = res.download_filename ? `Winning ${res.download_filename}` : "Winning Prompt";
        const pre = document.createElement("pre");
        pre.className = "code-box";
        pre.textContent = res.winner_code || res.winner.text;
        blk.append(h3, pre);
        card.appendChild(blk);
      }

      const diffText = res.code_diff || res.prompt_diff || "";
      if (diffText) {
        const blk = document.createElement("div");
        blk.className = "result-block";
        const h3 = document.createElement("h3");
        h3.textContent = "Baseline → Winner Diff";
        const pre = document.createElement("pre");
        pre.className = "diff-box";
        renderDiff(pre, diffText);
        blk.append(h3, pre);
        card.appendChild(blk);
      }

      if (res.fixed_cases && res.fixed_cases.length) {
        const blk = document.createElement("div");
        blk.className = "result-block";
        const h3 = document.createElement("h3");
        h3.textContent = "Unseen Holdout Cases Fixed";
        const wrap = document.createElement("div");
        wrap.className = "case-cards";
        renderCaseCards(wrap, res.fixed_cases);
        blk.append(h3, wrap);
        card.appendChild(blk);
      }
    } catch (err) {
      card.innerHTML = `<p class="error-text">${err.message || "Shared experiment not found."}</p>`;
    }
  }

  // -------------------------------------------------------------------------
  // Session & Initialization
  // -------------------------------------------------------------------------

  async function refreshSession() {
    if (!state.apiKey) return;
    try {
      const cat = await api("/v1/catalog");
      state.catalog = cat;
      populateCatalog(cat);
      if (cat.usage) updateUsageUI(cat.usage);
    } catch (err) {
      if (err.status === 401) {
        setApiKey("");
        showBanner("Saved API key was invalid or revoked. Click Launch to create a fresh free workspace.", "warn");
      }
    }
  }

  function wireEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll(".loop-card").forEach((btn) => {
      btn.addEventListener("click", () => selectLoop(btn.dataset.loop, { resetStarter: true }));
    });

    $("prompt-mode-toggle").addEventListener("click", () => {
      selectLoop(state.activeLoop === "prompt" ? "autoresearch" : "prompt", { resetStarter: true });
    });
    $("back-to-gpu-btn").addEventListener("click", () => selectLoop("autoresearch", { resetStarter: true }));
    $("reset-starter-btn").addEventListener("click", () => loadLoopStarter(state.activeLoop, { force: true }));

    document.querySelectorAll("#prompt-mode-bar .chip[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => loadPromptPreset(btn.dataset.preset));
    });
    $("blank-prompt-btn").addEventListener("click", () => {
      $("prompt-input").value = "";
      $("goal-input").value = "";
      state.autoDraftOnRun = true;
      $("cases-badge").textContent = "Auto";
      $("cases-badge").className = "inline-badge auto";
      $("cases-hint").textContent = "Fresh train & holdout tests will be drafted automatically on Run.";
    });
    $("prompt-input").addEventListener("input", () => {
      if (state.activeLoop === "prompt") {
        state.autoDraftOnRun = true;
        $("cases-badge").textContent = "Auto";
        $("cases-badge").className = "inline-badge auto";
        $("cases-hint").textContent = "Edited prompt — fresh tests will be drafted automatically on Run.";
      }
    });

    $("gpu-tier-select").addEventListener("change", updateCostEstimate);
    $("dl-trials").addEventListener("input", updateCostEstimate);
    $("train-input").addEventListener("input", updateDatasetSummary);
    $("holdout-input").addEventListener("input", updateDatasetSummary);

    $("launch-form").addEventListener("submit", submitLaunch);

    $("draft-btn").addEventListener("click", async () => {
      const status = $("draft-status");
      status.textContent = "Drafting test cases...";
      try {
        await ensureApiKey();
        const drafted = await api("/v1/draft-tests", {
          method: "POST",
          body: {
            prompt: $("prompt-input").value.trim(),
            goal: $("goal-input").value.trim() || "Improve accuracy on edge cases",
            objective: $("objective-select").value,
          },
        });
        const trList = (drafted.task && drafted.task.train) || drafted.train || [];
        const hoList = (drafted.task && drafted.task.holdout) || drafted.holdout || [];
        $("train-input").value = JSON.stringify(trList, null, 2);
        $("holdout-input").value = JSON.stringify(hoList, null, 2);
        state.promptScoring = drafted.scoring || {};
        state.autoDraftOnRun = false;
        updateUsageUI(drafted.usage);
        status.textContent = `Drafted ${trList.length} train + ${hoList.length} holdout cases.`;
      } catch (err) {
        status.textContent = err.message;
      }
    });

    $("cancel-btn").addEventListener("click", async () => {
      if (!state.activeJob) return;
      try {
        const res = await api(`/v1/jobs/${state.activeJob.id}/cancel`, { method: "POST" });
        renderJob(res);
      } catch (err) {
        showBanner(err.message, "warn");
      }
    });

    $("copy-winner-btn").addEventListener("click", async () => {
      const val = $("copy-winner-btn").dataset.copyValue || $("winner-text").textContent;
      await navigator.clipboard.writeText(val);
      const orig = $("copy-winner-btn").textContent;
      $("copy-winner-btn").textContent = "Copied!";
      setTimeout(() => { $("copy-winner-btn").textContent = orig; }, 1400);
    });

    $("copy-share-btn").addEventListener("click", async () => {
      const url = $("copy-share-btn").dataset.shareUrl;
      if (!url) return;
      await navigator.clipboard.writeText(url);
      $("copy-share-btn").textContent = "Proof link copied!";
      setTimeout(() => { $("copy-share-btn").textContent = "Share Proof Link"; }, 1600);
    });

    $("nudge-connect-btn").addEventListener("click", () => switchTab("connect"));
    $("balance-pill").addEventListener("click", () => switchTab("runs"));
    $("evo-badge").addEventListener("click", () => {
      switchTab("runs");
      $("platform-evolution-card").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("refresh-runs-btn").addEventListener("click", loadRuns);
    $("refresh-evo-btn").addEventListener("click", loadEvolution);

    $("connect-toggle-btn").addEventListener("click", () => {
      $("connect-bar").hidden = !$("connect-bar").hidden;
      if (!$("connect-bar").hidden) $("api-key-input").focus();
    });
    $("connect-cancel-btn").addEventListener("click", () => { $("connect-bar").hidden = true; });
    $("connect-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const key = $("api-key-input").value.trim();
      if (!key) return;
      setApiKey(key);
      $("api-key-input").value = "";
      $("connect-bar").hidden = true;
      await refreshSession();
      showBanner("Connected to existing workspace.", "ok");
    });
    $("disconnect-btn").addEventListener("click", () => {
      stopPolling();
      setApiKey("");
      showBanner("Signed out of workspace.", "ok");
    });

    const createKeyHandler = async () => {
      try {
        await ensureApiKey();
        await loadBilling();
      } catch (err) {
        showBanner(err.message, "warn");
      }
    };
    $("create-key-btn").addEventListener("click", createKeyHandler);
    $("billing-start-btn").addEventListener("click", createKeyHandler);

    $("copy-key-btn").addEventListener("click", async () => {
      if (!state.apiKey) return;
      await navigator.clipboard.writeText(state.apiKey);
      $("copy-key-btn").textContent = "Copied!";
      setTimeout(() => { $("copy-key-btn").textContent = "Copy key"; }, 1400);
    });

    document.querySelectorAll(".copy-target").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const target = $(btn.dataset.copy);
        if (!target) return;
        await navigator.clipboard.writeText(target.textContent);
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = orig; }, 1400);
      });
    });

    document.querySelectorAll("#curl-loop-chips .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeCurlLoop = btn.dataset.curl;
        document.querySelectorAll("#curl-loop-chips .chip").forEach((c) => c.classList.toggle("active", c === btn));
        renderSnippets();
      });
    });
  }

  async function boot() {
    wireEvents();
    syncAuthUI();

    const shareMatch = window.location.pathname.match(/^\/runs\/(shr_[a-f0-9]{32})$/);
    if (shareMatch) {
      await renderSharePage(shareMatch[1]);
      return;
    }

    const params = new URLSearchParams(window.location.search);
    const billingStatus = params.get("billing");
    if (billingStatus === "success") {
      showBanner("Payment complete! Your GPU & API credits are ready.", "ok");
      switchTab("runs");
    } else if (billingStatus === "cancelled") {
      showBanner("Stripe Checkout was cancelled — no charge was made.", "warn");
    }

    try {
      const info = await api("/public/info", { auth: false });
      state.publicInfo = info;
      populateCatalog(info);
      selectLoop("autoresearch", { resetStarter: true });
      renderSnippets();
    } catch (err) {
      showBanner(err.message || "Could not load server catalog.", "warn");
    }

    if (state.apiKey) {
      await refreshSession();
    }
  }

  boot();
})();
