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

  const GOAL_META = {
    specialist: {
      cta: "Train My AI Free (Cloud GPU) →",
      sub: "Uses your free $1.00 trial credit · Auto-selects NVIDIA L4 · ~35 seconds",
      emptyTitle: "Watch your specialist AI go from 0% → 100%",
      emptyDesc: "Click Start on the left. We spin up a dedicated cloud GPU, test the untrained baseline, run self-improvement rounds, and unlock a live test box so you can try your trained AI right here.",
      how1: ["Measure baseline before training", "Tests how the base AI scores on unseen examples before changing anything."],
      how2: ["Train, analyze mistakes & repeat", "Updates real neural weights on GPU, targets remaining errors, and keeps only verified wins."],
      how3: ["Test live & use anywhere via API", "Type any brand-new message right here to compare Before vs After, or copy a 1-line hosted API."],
    },
    speedup: {
      cta: "Speed Up Code Free (Cloud GPU) →",
      sub: "Uses your free $1.00 trial credit · Real CUDA benchmarking · ~15 seconds",
      emptyTitle: "Watch slow PyTorch code get up to 20x+ faster",
      emptyDesc: "Click Start to benchmark the baseline function on an NVIDIA GPU, then watch AI synthesize fused Triton GPU kernels verified for exact numerical accuracy.",
      how1: ["Benchmark original speed on GPU", "Measures real CUDA latency across multiple tensor shapes."],
      how2: ["Rewrite into fused GPU kernels", "Every rewrite must pass strict numerical accuracy checks before speedup counts."],
      how3: ["Download verified kernel.py", "Export the drop-in GPU kernel, code diff, and shareable proof link."],
    },
    model: {
      cta: "Auto-Improve Model Free (Cloud GPU) →",
      sub: "Uses your free $1.00 trial credit · Real PyTorch training · ~30 seconds",
      emptyTitle: "Watch an AI researcher cut model error by 95%+",
      emptyDesc: "Click Start to train the starting neural network on an NVIDIA GPU, then watch RSI Library autonomously evolve its optimizer, architecture, and schedule until held-out error drops.",
      how1: ["Train baseline model on GPU", "Records starting held-out validation error within a fixed time budget."],
      how2: ["Autonomous ML research loop", "Proposes optimizer & architecture upgrades and keeps only verified error drops."],
      how3: ["Download winning train.py", "Export the improved PyTorch training script, diff, and proof page."],
    },
    prompt: {
      cta: "Upgrade My Prompt Free →",
      sub: "Instant · No GPU needed · Verified on unseen test cases",
      emptyTitle: "Turn a flaky prompt into a verified winner",
      emptyDesc: "Click Start to measure your prompt on unseen cases, rewrite instructions from failures, and prove the new version actually wins — then test it live right here.",
      how1: ["Score your current prompt", "Measures exact baseline accuracy on unseen test cases."],
      how2: ["Rewrite from real mistakes", "Generates targeted revisions without peeking at the unseen test split."],
      how3: ["Test live & copy winner", "Try new messages side-by-side and copy the proven prompt or hosted API."],
    },
  };

  const state = {
    apiKey: localStorage.getItem(KEY_STORAGE) || "",
    publicInfo: null,
    catalog: null,
    activeGoal: "specialist",      // specialist | speedup | model | prompt
    specialistMode: "selfplay-sft", // selfplay-sft (Simple Labels) | rlvr-grpo (Structured JSON)
    activeCurlLoop: "selfplay-sft",
    activeJob: null,
    pollTimer: null,
    autoDraftOnRun: false,
    promptPreset: "router",
    promptScoring: {},
    customExamplesDirty: false,
  };

  function activeBackendLoop() {
    if (state.activeGoal === "specialist") return state.specialistMode;
    if (state.activeGoal === "speedup") return "kernel-evolve";
    if (state.activeGoal === "model") return "autoresearch";
    return "prompt";
  }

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

  function formatDelta(base, cand, metricName) {
    if (typeof base !== "number" || typeof cand !== "number") return "";
    if (metricName === "val_loss") {
      if (base > 0) {
        const pctDrop = ((base - cand) / base) * 100;
        return pctDrop >= 0 ? `-${pctDrop.toFixed(1)}% error` : `+${Math.abs(pctDrop).toFixed(1)}% error`;
      }
      return `${(cand - base).toFixed(4)}`;
    }
    if (metricName === "speedup") return `${cand.toFixed(2)}x faster`;
    const pts = Math.round((cand - base) * 100);
    return pts >= 0 ? `+${pts} pts` : `${pts} pts`;
  }

  function loopLabel(id) {
    const map = {
      autoresearch: "Auto-Improved Model",
      "kernel-evolve": "20x Faster GPU Code",
      "rlvr-grpo": "Specialist AI (JSON)",
      "selfplay-sft": "Specialist AI",
      prompt: "Upgraded Prompt",
    };
    return map[id] || id || "Experiment";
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
      $("key-banner-sub").textContent = "Pre-filled into your chat setup, hosted model endpoints, and API snippets.";
    } else {
      $("key-banner-title").textContent = "Get your free API key";
      $("key-banner-sub").textContent = "Includes $1.00 free cloud GPU credit — no credit card required.";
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
    showBanner(`Free workspace created with ${usd(created.usage.remaining_microusd)} cloud GPU credit!`, "ok");
    return state.apiKey;
  }

  function getDlStarter(loopId) {
    const info = state.catalog || state.publicInfo;
    const found = (info && info.dl_loops ? info.dl_loops : []).find((item) => item.id === loopId);
    return found ? found.starter : null;
  }

  // -------------------------------------------------------------------------
  // Visual Input -> Answer Examples Table (Zero JSON for Beginners!)
  // -------------------------------------------------------------------------

  function addExampleRow(inputVal = "", expectedVal = "") {
    const table = $("examples-table");
    const row = document.createElement("div");
    row.className = "example-row";

    const inp = document.createElement("input");
    inp.type = "text";
    inp.className = "ex-in";
    inp.placeholder = "Example user message...";
    inp.value = inputVal;

    const out = document.createElement("input");
    out.type = "text";
    out.className = "ex-out";
    out.placeholder = state.specialistMode === "rlvr-grpo" ? '{"queue":"FIN-P0","sla_min":15}' : "Expected label...";
    out.value = expectedVal;

    const del = document.createElement("button");
    del.type = "button";
    del.className = "row-del";
    del.title = "Remove row";
    del.textContent = "×";
    del.addEventListener("click", () => {
      if (table.querySelectorAll(".example-row").length > 2) {
        row.remove();
        state.customExamplesDirty = true;
      }
    });

    inp.addEventListener("input", () => { state.customExamplesDirty = true; });
    out.addEventListener("input", () => { state.customExamplesDirty = true; });

    row.append(inp, out, del);
    table.appendChild(row);
  }

  function populateExamplesTable(rows) {
    const table = $("examples-table");
    table.innerHTML = "";
    for (const r of rows || []) {
      addExampleRow(r.input || "", r.expected || "");
    }
    state.customExamplesDirty = false;
  }

  function readExamplesTable() {
    const rows = [];
    document.querySelectorAll("#examples-table .example-row").forEach((row) => {
      const inp = row.querySelector(".ex-in").value.trim();
      const out = row.querySelector(".ex-out").value.trim();
      if (inp && out) rows.push({ input: inp, expected: out });
    });
    return rows;
  }

  function populateCatalog(info) {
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
      tdBest.textContent = g.best_for || "";
      const tdPrice = document.createElement("td");
      tdPrice.className = "mono";
      tdPrice.textContent = `$${perMin.toFixed(3)}/min`;
      tr.append(tdName, tdVram, tdBest, tdPrice);
      gpuBody.appendChild(tr);
    }
    if (prevGpu && [...gpuSel.options].some((o) => o.value === prevGpu)) gpuSel.value = prevGpu;
    else if ([...gpuSel.options].some((o) => o.value === "L4")) gpuSel.value = "L4";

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
      right.textContent = "Trainable Open AI";
      row.append(left, right);
      modelsList.appendChild(row);
    }
    if (prevFt && [...ftSel.options].some((o) => o.value === prevFt)) ftSel.value = prevFt;

    const targetSel = $("target-model-select");
    const propSel = $("proposer-model-select");
    targetSel.innerHTML = "";
    propSel.innerHTML = "";
    const autoProp = document.createElement("option");
    autoProp.value = "";
    autoProp.textContent = "Auto (recommended)";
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
      right.textContent = "LLM";
      row.append(left, right);
      modelsList.appendChild(row);
    }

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

    const gpuBadge = $("gpu-badge");
    gpuBadge.hidden = false;
    gpuBadge.textContent = info.modal_enabled ? "Cloud GPUs Ready" : "GPUs Offline";
    gpuBadge.className = `pill ${info.modal_enabled ? "gpu" : "err"}`;

    if (info.evolution) {
      const evo = info.evolution;
      const evoBadge = $("evo-badge");
      evoBadge.hidden = false;
      const benchPct = evo.active_benchmark_score > 0
        ? ` · ${Math.round(evo.active_benchmark_score * 100)}% Meta-Bench`
        : ` · ${evo.strategies_count || 0} Playbooks`;
      evoBadge.textContent = `Engine Gen v${evo.active_generation || 1}${benchPct}`;
    }

    updateCostEstimate();
  }

  function loadSpecialistStarter(mode) {
    state.specialistMode = mode;
    document.querySelectorAll(".switch-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.spMode === mode);
    });
    const starter = getDlStarter(mode);
    if (!starter) return;

    $("sp-instruction").value = starter.system_prompt || "";
    populateExamplesTable(starter.train || []);
    $("holdout-input").value = JSON.stringify(starter.holdout || [], null, 2);
    if (starter.base_model) $("ft-base-model").value = starter.base_model;
    $("ft-objective").value = starter.objective || (mode === "rlvr-grpo" ? "json" : "normalized");
    $("ft-scoring-json").value = JSON.stringify(starter.scoring || {});
    $("dl-trials").value = String(mode === "rlvr-grpo" ? 1 : 2);
    $("ft-steps-wrap").hidden = mode !== "rlvr-grpo";
    $("ft-group-wrap").hidden = mode !== "rlvr-grpo";
    $("ft-epochs-wrap").hidden = mode !== "selfplay-sft";
    if (mode === "rlvr-grpo") {
      $("ft-steps").value = String(starter.steps || 6);
      $("ft-group").value = String(starter.group_size || 4);
      $("ft-lr").value = "0.0005";
      $("examples-hint").textContent = "Pre-loaded with an incident JSON routing demo — trains with verifiable RL on GPU, then test it live!";
    } else {
      $("ft-epochs").value = String(starter.epochs || 6);
      $("ft-lr").value = "0.0004";
      $("examples-hint").textContent = "Pre-loaded with a ticket routing demo (0% → 100% on L4) — click Start now, or edit rows with your own data.";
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
    $("prompt-goal").value = p.goal;
    $("objective-select").value = p.objective;
    $("holdout-input").value = JSON.stringify(p.holdout, null, 2);
    document.querySelectorAll("#panel-prompt .chip[data-preset]").forEach((c) => {
      c.classList.toggle("active", c.dataset.preset === name);
    });
    $("cases-badge").textContent = "Ready";
    $("cases-badge").className = "inline-badge";
    $("cases-hint").textContent = `${p.train.length} practice + ${p.holdout.length} unseen test cases loaded.`;
  }

  function loadGoalStarter(goalId) {
    if (goalId === "specialist") {
      loadSpecialistStarter(state.specialistMode);
    } else if (goalId === "speedup") {
      const s = getDlStarter("kernel-evolve");
      if (s) {
        $("ke-ref").value = s.reference_code || "";
        $("ke-cand").value = s.candidate_code || "";
        $("ke-shapes").value = JSON.stringify(s.shapes || [[256, 1024], [1024, 2048], [2048, 4096]]);
        $("ke-dtype").value = s.dtype || "float16";
        $("dl-trials").value = "2";
      }
      $("ke-goal").value = "Fuse RMSNorm + SiLU into a fast Triton GPU kernel passing exact accuracy checks.";
    } else if (goalId === "model") {
      const s = getDlStarter("autoresearch");
      if (s) {
        $("ar-code").value = s.code || "";
        $("ar-budget-sec").value = String(s.time_budget_sec || 15);
        $("dl-trials").value = "2";
      }
      $("ar-goal").value = "Minimize held-out validation error as far as possible within the time budget.";
    } else if (goalId === "prompt") {
      loadPromptPreset(state.promptPreset || "router");
    }
    updateCostEstimate();
  }

  function selectGoal(goalId) {
    state.activeGoal = goalId;
    const isPrompt = goalId === "prompt";
    const meta = GOAL_META[goalId] || GOAL_META.specialist;

    document.querySelectorAll("#goal-cards .loop-card").forEach((c) => {
      c.classList.toggle("active", c.dataset.goal === goalId);
    });

    $("panel-specialist").hidden = goalId !== "specialist";
    $("panel-speedup").hidden = goalId !== "speedup";
    $("panel-model").hidden = goalId !== "model";
    $("panel-prompt").hidden = !isPrompt;

    $("adv-gpu-grid").hidden = isPrompt;
    $("adv-finetune").hidden = goalId !== "specialist";
    $("adv-kernel").hidden = goalId !== "speedup";
    $("adv-prompt").hidden = !isPrompt;
    $("adv-holdout").hidden = !(goalId === "specialist" || isPrompt);

    $("run-btn").textContent = meta.cta;
    $("launch-sub").textContent = meta.sub;
    $("empty-title").textContent = meta.emptyTitle;
    $("empty-desc").textContent = meta.emptyDesc;
    $("how-1-title").textContent = meta.how1[0];
    $("how-1-desc").textContent = meta.how1[1];
    $("how-2-title").textContent = meta.how2[0];
    $("how-2-desc").textContent = meta.how2[1];
    $("how-3-title").textContent = meta.how3[0];
    $("how-3-desc").textContent = meta.how3[1];

    loadGoalStarter(goalId);
  }

  function updateCostEstimate() {
    const el = $("cost-estimate");
    const tag = $("adv-summary-tag");
    if (state.activeGoal === "prompt") {
      el.textContent = "Est. ~$0.01 · No GPU";
      tag.textContent = "No GPU";
      return;
    }
    const info = state.catalog || state.publicInfo;
    const gpuId = $("gpu-tier-select").value || "L4";
    const tier = (info && info.gpu_tiers ? info.gpu_tiers : []).find((g) => g.id === gpuId);
    const trials = Math.max(1, Number($("dl-trials").value || 2));
    tag.textContent = `Auto (${gpuId} · ${trials} rounds)`;
    if (!tier) {
      el.textContent = "";
      return;
    }
    const perMin = Number(tier.billed_usd_per_minute ?? tier.billed_usd_per_min ?? 0);
    const estMin = activeBackendLoop() === "kernel-evolve" ? 0.2 * trials : 0.4 * trials;
    const estUsd = Math.max(0.01, estMin * perMin);
    el.textContent = `Est. ~$${estUsd.toFixed(2)}`;
  }

  // -------------------------------------------------------------------------
  // Live & Finished SVG Improvement Curve (100% strict-CSP safe!)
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
      series.push({ label: "Before", value: baseline, status: "baseline" });
    }
    for (const p of points || []) {
      if (typeof p.metric === "number") {
        series.push({
          label: p.status === "baseline" ? "Before" : `Round ${p.id}`,
          value: p.metric,
          status: p.status || "kept",
        });
      }
    }
    if (series.length === 0) return false;

    const W = 540, H = 172, padL = 56, padR = 24, padT = 20, padB = 30;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const allVals = series.map((s) => s.value);
    if (typeof target === "number") allVals.push(target);
    let minV = Math.min(...allVals), maxV = Math.max(...allVals);
    if (Math.abs(maxV - minV) < 1e-6) {
      minV = Math.max(0, minV - 0.1);
      maxV += 0.1;
    } else {
      const span = maxV - minV;
      minV = Math.max(0, minV - span * 0.15);
      maxV += span * 0.15;
    }

    const xOf = (idx) => (series.length === 1 ? padL + plotW / 2 : padL + (idx / (series.length - 1)) * plotW);
    const yOf = (val) => padT + ((maxV - val) / (maxV - minV)) * plotH;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Improvement progress chart" });

    for (let g = 0; g <= 2; g++) {
      const frac = g / 2;
      const val = maxV - frac * (maxV - minV);
      const y = padT + frac * plotH;
      svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#232b3e", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", {
        x: padL - 8, y: y + 4, fill: "#94a3b8", "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "end",
      }, formatMetric(val, metricName)));
    }
    if (typeof baseline === "number") {
      const by = yOf(baseline);
      svg.appendChild(svgEl("line", { x1: padL, y1: by, x2: W - padR, y2: by, stroke: "#64748b", "stroke-width": 1, "stroke-dasharray": "4 4" }));
    }
    if (typeof target === "number") {
      const ty = yOf(target);
      svg.appendChild(svgEl("line", { x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "#818cf8", "stroke-width": 1.3, "stroke-dasharray": "5 3" }));
    }

    let bestSoFar = series[0].value;
    const coords = series.map((pt, idx) => {
      if (idx > 0) bestSoFar = direction === "lower" ? Math.min(bestSoFar, pt.value) : Math.max(bestSoFar, pt.value);
      return `${xOf(idx).toFixed(1)},${yOf(bestSoFar).toFixed(1)}`;
    });
    if (coords.length >= 2) {
      svg.appendChild(svgEl("polyline", {
        points: coords.join(" "), fill: "none", stroke: "#22c55e", "stroke-width": 2.6, "stroke-linecap": "round", "stroke-linejoin": "round",
      }));
    }

    series.forEach((pt, idx) => {
      const cx = xOf(idx), cy = yOf(pt.value);
      const fill = pt.status === "baseline" ? "#94a3b8" : pt.status === "kept" ? "#22c55e" : "#475569";
      svg.appendChild(svgEl("circle", { cx, cy, r: pt.status === "kept" ? 5.5 : 4, fill, stroke: "#090b10", "stroke-width": 1.5 }));
      svg.appendChild(svgEl("text", {
        x: cx, y: H - 8, fill: "#94a3b8", "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "middle",
      }, pt.label));
      svg.appendChild(svgEl("text", {
        x: cx, y: Math.max(12, cy - 9), fill: pt.status === "kept" ? "#86efac" : "#cbd5e1",
        "font-size": 10, "font-family": "ui-monospace, monospace", "text-anchor": "middle",
      }, formatMetric(pt.value, metricName)));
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
      title.textContent = t.status === "baseline" ? "Baseline" : `Round #${t.id} — ${String(t.status || "").toUpperCase()}`;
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
          .map((s) => `Step ${s.step}: reward=${s.mean_train_reward} | loss=${s.loss}`)
          .join("\n");
        detail.appendChild(pre);
      }
      if (Array.isArray(t.epoch_losses) && t.epoch_losses.length) {
        const pre = document.createElement("pre");
        pre.className = "code-box small-code";
        pre.textContent = `Examples trained: ${t.train_pairs_count || "?"}\nTraining loss curve: ${t.epoch_losses.join(" → ")}`;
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

    let defBtn = null, defTrial = null;
    for (const t of trials) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `trial-pill ${t.status || ""}`;
      const dot = document.createElement("span");
      dot.className = "dot";
      const label = document.createElement("span");
      const mText = typeof t.metric === "number" ? formatMetric(t.metric, metricName) : (t.status || "failed");
      label.textContent = t.status === "baseline" ? `Before: ${mText}` : `R${t.id}: ${mText}`;
      btn.append(dot, label);
      btn.addEventListener("click", () => showTrial(t, btn));
      pills.appendChild(btn);
      if (t.status === "kept" || !defBtn) {
        defBtn = btn;
        defTrial = t;
      }
    }
    if (defBtn && defTrial) showTrial(defTrial, defBtn);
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
      if (state.apiKey && !url.includes("/v1/share/")) headers["Authorization"] = `Bearer ${state.apiKey}`;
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
      showBanner(err.message || "Could not download file.", "warn");
    }
  }

  // -------------------------------------------------------------------------
  // Narrated Human Progress + Interactive Live Playground
  // -------------------------------------------------------------------------

  function renderNarratedSteps(req, prog) {
    const ul = $("narrated-steps");
    ul.innerHTML = "";
    const stage = String(prog.stage || "");
    const loop = req.loop || req.method || "prompt";
    const steps = [];

    if (req.kind === "dl") {
      steps.push({ text: `Allocated isolated NVIDIA ${req.gpu || "L4"} cloud GPU`, active: !stage });
      if (loop === "selfplay-sft") {
        steps.push({ text: "Round 1: Measuring untrained baseline & fine-tuning neural weights on your examples", active: stage.includes("trial_1") });
        if (stage.includes("trial_2") || (prog.trials || 0) >= 1) {
          steps.push({ text: "Round 2: Analyzing mistakes, generating harder practice cases & re-verifying on unseen tests", active: stage.includes("trial_2") });
        }
      } else if (loop === "rlvr-grpo") {
        steps.push({ text: "Running verifiable reinforcement learning (GRPO) weight updates on GPU", active: true });
      } else if (loop === "kernel-evolve") {
        steps.push({ text: "Benchmarking baseline PyTorch function speed on CUDA", active: stage === "baseline_gpu" });
        if (stage && stage !== "baseline_gpu") {
          steps.push({ text: "Rewriting into fused Triton GPU kernels & checking exact accuracy", active: true });
        }
      } else {
        steps.push({ text: "Training baseline neural network on GPU to record starting error", active: stage === "baseline_gpu" });
        if (stage && stage !== "baseline_gpu") {
          steps.push({ text: "Proposing & training upgraded PyTorch architectures/optimizers", active: true });
        }
      }
    } else {
      steps.push({ text: "Testing your original prompt on unseen cases", active: !stage });
      steps.push({ text: "Rewriting instructions from mistakes & verifying winner", active: Boolean(stage) });
    }

    for (const s of steps) {
      const li = document.createElement("li");
      if (s.active) li.className = "active-step";
      li.textContent = s.text;
      ul.appendChild(li);
    }
  }

  function setupPlayground(job) {
    const block = $("playground-block");
    if (!job.predict_url) {
      block.hidden = true;
      return;
    }
    block.hidden = false;
    const req = job.request || {};
    const res = job.result || {};
    $("playground-badge").textContent = res.checkpoint_id ? `Hosted on ${res.gpu_name || "Cloud GPU"}` : "Hosted Prompt Ready";
    $("playground-result").hidden = true;
    $("playground-error").hidden = true;
    $("pg-meta").hidden = true;

    // Pick 3 super-helpful quick-test chips from unseen holdout cases (or sensible defaults)
    const chipsWrap = $("playground-chips");
    chipsWrap.innerHTML = "";
    const holdout = (req.task && Array.isArray(req.task.holdout)) ? req.task.holdout : [];
    const samples = holdout.length
      ? holdout.slice(0, 3).map((h) => h.input)
      : [
          "I cannot log in to view my latest invoice — account locked!",
          "My card was charged twice today — need an urgent refund!",
          "How do I invite a new teammate to our workspace?",
        ];
    for (const text of samples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = text.length > 42 ? text.slice(0, 40) + "…" : text;
      btn.addEventListener("click", () => {
        $("playground-input").value = text;
        runPlaygroundPredict(text);
      });
      chipsWrap.appendChild(btn);
    }

    const key = state.apiKey || "<YOUR_API_KEY>";
    $("hosted-api-snippet").textContent =
      `curl -X POST ${job.predict_url} \\\n` +
      `  -H "Authorization: Bearer ${key}" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"input": "${(samples[0] || "Test input").replaceAll('"', '\\"')}", "compare_baseline": false}'`;
  }

  async function runPlaygroundPredict(inputText) {
    if (!state.activeJob || !state.activeJob.predict_url) return;
    const btn = $("playground-btn");
    const errEl = $("playground-error");
    errEl.hidden = true;
    btn.disabled = true;
    const orig = btn.textContent;
    btn.textContent = "Running on GPU...";
    try {
      await ensureApiKey();
      const predPath = new URL(state.activeJob.predict_url).pathname;
      const out = await api(predPath, {
        method: "POST",
        body: { input: inputText, compare_baseline: true },
      });
      $("pg-before").textContent = out.baseline_output || "(empty)";
      $("pg-after").textContent = out.trained_output || "(empty)";
      $("playground-result").hidden = false;
      const bits = [];
      if (out.gpu_name) bits.push(out.gpu_name);
      if (typeof out.gpu_seconds === "number") bits.push(`${out.gpu_seconds}s`);
      if (typeof out.billed_microusd === "number") bits.push(`Billed ${usd(out.billed_microusd)}`);
      $("pg-meta").textContent = bits.join(" · ");
      $("pg-meta").hidden = bits.length === 0;
      if (out.usage) updateUsageUI(out.usage);
    } catch (err) {
      errEl.textContent = err.message || "Prediction failed.";
      errEl.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  // -------------------------------------------------------------------------
  // Render Active Job in Console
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
      $("progress-title").textContent = isDl
        ? `Training on cloud NVIDIA ${req.gpu || "L4"} GPU...`
        : "Optimizing and testing on unseen cases...";
      const bits = [];
      if (typeof prog.gpu_seconds === "number" && prog.gpu_seconds > 0) bits.push(`${prog.gpu_seconds}s GPU time`);
      if (job.usage && job.usage.spent_microusd) bits.push(`Cost so far: ${usd(job.usage.spent_microusd)}`);
      $("progress-sub").textContent = bits.join(" · ") || "Usually takes 15–45 seconds...";
      renderNarratedSteps(req, prog);

      const trace = Array.isArray(prog.trace) ? prog.trace : [];
      if (trace.length > 0) {
        const mName = req.loop === "autoresearch" ? "val_loss" : req.loop === "kernel-evolve" ? "speedup" : "holdout_accuracy";
        const dir = prog.direction || (mName === "val_loss" ? "lower" : "higher");
        $("curve-title").textContent = "Live Improvement Curve";
        $("curve-meta").textContent = typeof prog.best_metric === "number" ? `Best so far: ${formatMetric(prog.best_metric, mName)}` : "";
        $("curve-block").hidden = !renderCurve($("curve-chart"), {
          baseline: prog.baseline_metric, points: trace, metricName: mName, direction: dir, target: req.target_score,
        });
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

    const curveDrawn = renderCurve($("curve-chart"), {
      baseline: baseMetric, points: res.trials || [], metricName, direction, target: res.target_score,
    });
    $("curve-block").hidden = !curveDrawn;
    if (curveDrawn) {
      $("curve-title").textContent = `${loopLabel(res.method || req.loop)} · Progress`;
      $("curve-meta").textContent = res.target_reached ? "Target reached early!" : `${(res.trials || []).length} rounds verified`;
    }

    $("verdict-banner").className = `verdict-banner ${verdict}`;
    const vBadge = $("verdict-badge");
    vBadge.textContent = verdict === "improved" ? "Verified Winner!" : verdict === "promising" ? "Promising Gain" : "Completed";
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
    $("m-cost").textContent = costSpent ? `Cost: ${usd(costSpent)}` : "";
    $("m-base-label").textContent = metricName === "val_loss" ? "Before (Error)" : metricName === "speedup" ? "Before (Speed)" : "Before (Accuracy)";
    $("m-cand-label").textContent = metricName === "val_loss" ? "After (Error)" : metricName === "speedup" ? "After (Speed)" : "After (Accuracy)";
    $("m-baseline").textContent = formatMetric(baseMetric, metricName);
    $("m-candidate").textContent = formatMetric(candMetric, metricName);
    $("m-delta").textContent = formatDelta(baseMetric, candMetric, metricName);
    $("verdict-note").textContent = (res.evidence && res.evidence.note) || "";

    // Interactive Live Playground (for trained LoRA models & upgraded prompts!)
    setupPlayground(job);

    // Download & Copy buttons
    const dlBtn = $("download-winner-btn");
    const copyBtn = $("copy-winner-btn");
    if (job.download_url) {
      dlBtn.hidden = false;
      dlBtn.textContent = res.checkpoint_id
        ? `Download Weights .zip (${res.artifact_bytes ? (res.artifact_bytes / 1e6).toFixed(1) + " MB" : "LoRA"})`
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
      $("lora-size-tag").textContent = res.artifact_bytes ? `${(res.artifact_bytes / 1e6).toFixed(1)} MB` : "Ready";
      $("lora-snippet").textContent = loraSnippetText(res.base_model || "Qwen/Qwen2.5-0.5B-Instruct", res.download_filename || `${res.checkpoint_id}.zip`);
      copyBtn.textContent = "Copy Python load code";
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

    // Technical details inside collapsible drawer
    renderTrialInspector(res.trials || [], metricName);
    const diffText = res.code_diff || res.prompt_diff || "";
    $("diff-block").hidden = !diffText;
    if (diffText) renderDiff($("diff-view"), diffText);

    const fixed = res.fixed_cases || [];
    $("fixed-block").hidden = fixed.length === 0;
    if (fixed.length) renderCaseCards($("fixed-list"), fixed);

    const regressed = res.regressed_cases || [];
    $("regressed-block").hidden = regressed.length === 0;
    if (regressed.length) renderCaseCards($("regressed-list"), regressed);

    // Compact Platform Self-Improvement card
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
      heading.textContent = `Powered by RSI Engine Gen v${ml.active_generation || 1}`;
      const tag = document.createElement("span");
      tag.className = `pill ${ml.learned ? "live" : ""}`;
      tag.textContent = ml.learned
        ? `Upgrade queue: ${ml.pending_trajectories || 0}/${ml.auto_evolve_every || 5}`
        : "Private opt-out";
      top.append(heading, tag);
      mlCard.appendChild(top);

      if (Array.isArray(ml.accelerated_by) && ml.accelerated_by.length) {
        const p = document.createElement("p");
        p.className = "small-text muted";
        p.textContent = `Accelerated by ${ml.accelerated_by.length} proven GPU strategies from prior runs.`;
        mlCard.appendChild(p);
      }
      if (ml.trajectory_saved) {
        const p = document.createElement("p");
        p.className = "small-text";
        p.textContent = "This verified win made RSI Library smarter for future runs (anonymized metrics only).";
        mlCard.appendChild(p);
      }
    } else {
      mlBlock.hidden = true;
    }
  }

  // -------------------------------------------------------------------------
  // Polling & Launch Submission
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
      const loop = activeBackendLoop();
      const rawTarget = $("target-score-input").value.trim();
      const targetScore = rawTarget === "" ? null : Number(rawTarget);
      if (targetScore !== null && !Number.isFinite(targetScore)) {
        throw new Error("Target score must be a valid number.");
      }

      let payload;
      if (loop === "prompt") {
        const promptText = $("prompt-input").value.trim();
        const goal = $("prompt-goal").value.trim();
        if (!promptText) throw new Error("Enter a prompt to upgrade.");
        let train = (PROMPT_PRESETS[state.promptPreset] || PROMPT_PRESETS.router).train;
        let holdout;
        if (state.autoDraftOnRun) {
          btn.textContent = "Creating unseen test cases...";
          const drafted = await api("/v1/draft-tests", {
            method: "POST",
            body: {
              prompt: promptText,
              goal: goal || "Improve accuracy on edge cases",
              objective: $("objective-select").value,
              proposer_model: $("proposer-model-select").value || undefined,
            },
          });
          train = (drafted.task && drafted.task.train) || drafted.train || train;
          holdout = (drafted.task && drafted.task.holdout) || drafted.holdout || [];
          $("holdout-input").value = JSON.stringify(holdout, null, 2);
          state.promptScoring = drafted.scoring || {};
          state.autoDraftOnRun = false;
          updateUsageUI(drafted.usage);
        } else {
          holdout = parseJsonField("holdout-input", "Unseen test split");
        }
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
        const goalText = loop === "kernel-evolve"
          ? $("ke-goal").value.trim()
          : loop === "autoresearch"
          ? $("ar-goal").value.trim()
          : $("sp-instruction").value.trim();

        payload = {
          kind: "dl",
          loop,
          gpu: $("gpu-tier-select").value || "L4",
          max_trials: Number($("dl-trials").value || 2),
          budget_usd: Number($("dl-budget").value || 1.0),
          goal: goalText,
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
          const tableRows = readExamplesTable();
          if (tableRows.length < 2) {
            throw new Error("Add at least 2 Input → Right Answer examples in the table.");
          }
          let holdoutRows = parseJsonField("holdout-input", "Unseen test split");
          // If the user wrote their own custom examples (8+ rows) and didn't edit holdout JSON,
          // automatically create a clean unseen holdout split so beginners never hit JSON errors!
          if (state.customExamplesDirty && tableRows.length >= 8) {
            const splitAt = Math.max(2, tableRows.length - 6);
            holdoutRows = tableRows.slice(splitAt);
            payload.task = { train: tableRows.slice(0, splitAt), holdout: holdoutRows };
          } else {
            payload.task = { train: tableRows, holdout: holdoutRows };
          }
          payload.base_model = $("ft-base-model").value;
          payload.system_prompt = $("sp-instruction").value.trim() || "Follow the instructions accurately.";
          payload.objective = $("ft-objective").value;
          payload.scoring = parseJsonField("ft-scoring-json", "Scoring config");
          payload.lr = Number($("ft-lr").value || 0.0004);
          if (loop === "rlvr-grpo") {
            payload.steps = Number($("ft-steps").value || 6);
            payload.group_size = Number($("ft-group").value || 4);
          } else {
            payload.epochs = Number($("ft-epochs").value || 6);
          }
        }
      }

      btn.textContent = loop === "prompt" ? "Starting..." : "Spinning up cloud GPU...";
      const job = await api("/v1/optimize", { method: "POST", body: payload });
      renderJob(job);
      pollJob(job.id);
    } catch (err) {
      errEl.hidden = false;
      errEl.textContent = err.message || "Could not start run.";
      if (err.status === 402) {
        showBanner("Out of credits. Top up a compute credit pack on the My Models & Credits tab.", "warn");
      }
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  // -------------------------------------------------------------------------
  // Tab 2: Use in Chat & Apps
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
      `Use RSI Library to train a specialist AI on our support ticket codes (selfplay-sft on L4), wait until it hits 100% accuracy, and then test it with predict_model on "I cannot log in to view my March invoice".`;
    $("chat-ex-2").textContent =
      `Use RSI Library to speed up my PyTorch RMSNorm + SiLU function on an L4 GPU (kernel-evolve), verify exact numerical accuracy, and give me the speedup proof link and kernel.py download.`;
    $("chat-ex-3").textContent =
      `Use RSI Library to run Autoresearch on an L4 GPU until held-out error drops below 0.15, then show me the before/after error drop and winning train.py diff.`;

    if (state.activeCurlLoop === "predict") {
      const sampleJob = (state.activeJob && state.activeJob.predict_url)
        ? state.activeJob.predict_url
        : `${origin}/v1/models/<YOUR_JOB_ID>/predict`;
      $("curl-snippet").textContent =
        `curl -X POST ${sampleJob} \\\n` +
        `  -H "Authorization: Bearer ${key}" \\\n` +
        `  -H "Content-Type: application/json" \\\n` +
        `  -d '{"input": "I cannot sign in to view my invoice!", "compare_baseline": true}'`;
      return;
    }

    const bodies = {
      "selfplay-sft": { loop: "selfplay-sft", gpu: "L4", max_trials: 2, epochs: 6, budget_usd: 1.0 },
      "kernel-evolve": { loop: "kernel-evolve", gpu: "L4", max_trials: 2, budget_usd: 0.5 },
      autoresearch: { loop: "autoresearch", gpu: "L4", time_budget_sec: 15, max_trials: 2, budget_usd: 0.5 },
    };
    const body = bodies[state.activeCurlLoop] || bodies["selfplay-sft"];
    $("curl-snippet").textContent =
      `curl -X POST ${origin}/v1/optimize \\\n` +
      `  -H "Authorization: Bearer ${key}" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '${JSON.stringify(body)}'`;
  }

  // -------------------------------------------------------------------------
  // Tab 3: My Models, Credits & Live Engine Evolution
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
      ? "One-time Stripe Checkout top-up. Credits never expire and cover cloud GPUs + hosted model calls."
      : mode === "demo"
      ? "Test billing mode: click any pack to add instant test compute credits."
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
      $("b-workspace").textContent = "Click Start on any goal to get your instant $1.00 free workspace.";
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
        list.innerHTML = `<p class="muted small-text">No credit top-ups yet.</p>`;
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
      $("evo-queue").textContent = `${evo.pending_trajectories || 0} / ${evo.auto_evolve_every || 5}`;

      const badge = $("evo-badge");
      badge.hidden = false;
      const benchPct = evo.active_benchmark_score > 0
        ? ` · ${Math.round(evo.active_benchmark_score * 100)}% Meta-Bench`
        : ` · ${evo.strategies_count || 0} Playbooks`;
      badge.textContent = `Engine Gen v${evo.active_generation || 1}${benchPct}`;

      const pbList = $("evo-playbooks-list");
      pbList.innerHTML = "";
      for (const pb of (evo.top_playbooks || []).slice(0, 5)) {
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
        desc.textContent = pb.pattern.slice(0, 145);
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
      for (const tr of (evo.top_traps || []).slice(0, 3)) {
        const row = document.createElement("div");
        row.className = "history-row";
        const main = document.createElement("div");
        main.className = "run-row-main";
        const title = document.createElement("strong");
        title.className = "small-text";
        title.textContent = `${loopLabel(tr.loop)}: ${tr.title}`;
        const desc = document.createElement("span");
        desc.className = "muted small-text";
        desc.textContent = tr.pattern.slice(0, 145);
        main.append(title, desc);
        row.append(main);
        trapsList.appendChild(row);
      }
    } catch {
      // Non-fatal
    }
  }

  async function loadRuns() {
    const list = $("runs-list");
    if (!state.apiKey) {
      list.innerHTML = `<p class="muted small-text">Run any improvement on the Improve tab to see your trained models, hosted endpoints, and downloads here.</p>`;
      return;
    }
    try {
      const data = await api("/v1/jobs?limit=30");
      list.innerHTML = "";
      if (!data.jobs || !data.jobs.length) {
        list.innerHTML = `<p class="muted small-text">No models or runs yet.</p>`;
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
        sPill.textContent = j.state === "succeeded" ? (res.accepted ? "verified winner" : "completed") : j.state;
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
        openBtn.className = j.predict_url ? "btn primary small" : "btn secondary small";
        openBtn.textContent = j.predict_url ? "Test Live" : "Inspect";
        openBtn.addEventListener("click", async () => {
          const full = await api(`/v1/jobs/${j.id}`);
          switchTab("loops");
          renderJob(full);
          if (full.state === "queued" || full.state === "running") pollJob(full.id);
          else if (full.predict_url) $("playground-input").focus();
        });
        actions.appendChild(openBtn);

        if (j.download_url) {
          const dlBtn = document.createElement("button");
          dlBtn.type = "button";
          dlBtn.className = "btn secondary small";
          dlBtn.textContent = res.checkpoint_id ? "Weights .zip" : "Download";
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
        ? `${res.gpu_name || data.gpu || "Cloud GPU"} · ${res.gpu_seconds_total || 0}s GPU compute · ${data.goal || "Verified deep-learning RSI run"}`
        : "Verified holdout prompt improvement";

      card.innerHTML = "";
      const banner = document.createElement("div");
      banner.className = `verdict-banner ${verdict}`;
      banner.innerHTML = `
        <div class="verdict-top">
          <div class="btn-row">
            <span class="pill ${verdict === "improved" ? "live" : verdict === "promising" ? "demo" : ""}">${verdict === "improved" ? "Verified Winner!" : "Completed"}</span>
            ${isDl && res.gpu_name ? `<span class="pill gpu">${res.gpu_name} · ${res.gpu_seconds_total || 0}s</span>` : ""}
          </div>
          <span class="mono muted small-text">${data.usage && data.usage.spent_microusd ? "Cost: " + usd(data.usage.spent_microusd) : ""}</span>
        </div>
        <div class="score-hero">
          <div class="score-col"><span class="score-label">Before</span><strong>${formatMetric(baseMetric, metricName)}</strong></div>
          <span class="score-arrow">&rarr;</span>
          <div class="score-col"><span class="score-label">After</span><strong class="score-after">${formatMetric(candMetric, metricName)}</strong></div>
          <div class="score-delta">${formatDelta(baseMetric, candMetric, metricName)}</div>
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
          ? `Download Trained Weights .zip (${res.artifact_bytes ? (res.artifact_bytes / 1e6).toFixed(1) + " MB" : "LoRA"})`
          : `Download Verified ${res.download_filename || "winner.py"}`;
        actions.appendChild(dlBtn);
        card.appendChild(actions);
      }

      const curveCard = document.createElement("div");
      curveCard.className = "curve-card";
      const curveWrap = document.createElement("div");
      curveWrap.className = "curve-svg-wrap";
      if (renderCurve(curveWrap, { baseline: baseMetric, points: res.trials || [], metricName, direction, target: data.target_score })) {
        curveCard.appendChild(curveWrap);
        card.appendChild(curveCard);
      }

      if (res.checkpoint_id) {
        const blk = document.createElement("div");
        blk.className = "result-block";
        const h3 = document.createElement("h3");
        h3.textContent = "Load Trained Model (Python PEFT)";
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
        h3.textContent = "Before → After Diff";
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
        h3.textContent = "Unseen Cases Fixed";
        const wrap = document.createElement("div");
        wrap.className = "case-cards";
        renderCaseCards(wrap, res.fixed_cases);
        blk.append(h3, wrap);
        card.appendChild(blk);
      }
    } catch (err) {
      card.innerHTML = `<p class="error-text">${err.message || "Shared proof not found."}</p>`;
    }
  }

  // -------------------------------------------------------------------------
  // Session & Event Wiring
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
        showBanner("Saved API key was invalid. Click Start to create a fresh free workspace.", "warn");
      }
    }
  }

  function wireEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("#goal-cards .loop-card").forEach((btn) => {
      btn.addEventListener("click", () => selectGoal(btn.dataset.goal));
    });
    document.querySelectorAll(".switch-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadSpecialistStarter(btn.dataset.spMode));
    });

    $("add-example-btn").addEventListener("click", () => {
      addExampleRow("", "");
      state.customExamplesDirty = true;
    });
    $("reset-examples-btn").addEventListener("click", () => loadSpecialistStarter(state.specialistMode));

    document.querySelectorAll("#panel-prompt .chip[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => loadPromptPreset(btn.dataset.preset));
    });
    $("blank-prompt-btn").addEventListener("click", () => {
      $("prompt-input").value = "";
      $("prompt-goal").value = "";
      state.autoDraftOnRun = true;
      $("cases-badge").textContent = "Auto";
      $("cases-badge").className = "inline-badge auto";
      $("cases-hint").textContent = "Fresh unseen tests will be generated automatically when you click Start.";
    });
    $("prompt-input").addEventListener("input", () => {
      state.autoDraftOnRun = true;
      $("cases-badge").textContent = "Auto";
      $("cases-badge").className = "inline-badge auto";
      $("cases-hint").textContent = "Edited prompt — fresh unseen tests will be generated automatically on Start.";
    });

    $("gpu-tier-select").addEventListener("change", updateCostEstimate);
    $("dl-trials").addEventListener("input", updateCostEstimate);
    $("launch-form").addEventListener("submit", submitLaunch);

    $("playground-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = $("playground-input").value.trim();
      if (val) runPlaygroundPredict(val);
    });

    $("draft-btn").addEventListener("click", async () => {
      const status = $("draft-status");
      status.textContent = "Creating test cases...";
      try {
        await ensureApiKey();
        const drafted = await api("/v1/draft-tests", {
          method: "POST",
          body: {
            prompt: $("prompt-input").value.trim(),
            goal: $("prompt-goal").value.trim() || "Improve accuracy",
            objective: $("objective-select").value,
          },
        });
        const hoList = (drafted.task && drafted.task.holdout) || drafted.holdout || [];
        $("holdout-input").value = JSON.stringify(hoList, null, 2);
        state.promptScoring = drafted.scoring || {};
        state.autoDraftOnRun = false;
        updateUsageUI(drafted.usage);
        status.textContent = `Drafted ${hoList.length} unseen test cases.`;
      } catch (err) {
        status.textContent = err.message;
      }
    });

    $("cancel-btn").addEventListener("click", async () => {
      if (!state.activeJob) return;
      try {
        renderJob(await api(`/v1/jobs/${state.activeJob.id}/cancel`, { method: "POST" }));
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
      showBanner("Payment complete! Your compute credits are ready.", "ok");
      switchTab("runs");
    } else if (billingStatus === "cancelled") {
      showBanner("Checkout was cancelled — no charge was made.", "warn");
    }

    try {
      const info = await api("/public/info", { auth: false });
      state.publicInfo = info;
      populateCatalog(info);
      selectGoal("specialist");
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
