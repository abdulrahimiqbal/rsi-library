(() => {
  "use strict";

  const KEY_STORAGE = "rsi_library_api_key";
  const $ = (id) => document.getElementById(id);

  const PRESETS = {
    router: {
      label: "Support ticket router example",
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
        { input: "Why did my annual subscription renew automatically?", expected: "billing" },
        { input: "Where can I update my profile picture?", expected: "account" },
        { input: "The password reset link went to spam.", expected: "account" },
        { input: "My login code never arrives on my new phone.", expected: "account" },
        { input: "How do I invite a teammate to the dashboard?", expected: "account" },
        { input: "The billing page logs me out every time I open it.", expected: "account" },
        { input: "I cannot sign in to view my latest invoice.", expected: "account" },
        { input: "Our admin left; how do I take over the workspace?", expected: "account" },
      ],
    },
    rubric: {
      label: "Concise customer reply example (no expected answers needed)",
      prompt: "Write a helpful customer support reply to the incoming message.",
      goal: "Keep replies under 45 words, give one concrete next step, and never use 'guarantee' or 'promise'.",
      objective: "rubric",
      scoring: {
        max_words: 45,
        must_not_include: ["guarantee", "promise"],
        criteria: [
          "Directly addresses the customer issue",
          "Gives a concrete next step",
        ],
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
        { input: "Need a tax invoice with our company address." },
        { input: "2FA code keeps failing on my new phone." },
      ],
    },
    json: {
      label: "Structured JSON extractor example",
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
        { input: "Admin locked out before launch!", expected: '{"category":"account","urgent":true}' },
        { input: "Update my display name.", expected: '{"category":"account","urgent":false}' },
      ],
    },
  };

  const state = {
    apiKey: localStorage.getItem(KEY_STORAGE) || "",
    publicInfo: null,
    catalog: null,
    activeJob: null,
    pollTimer: null,
    autoDraftOnRun: false,
    loadedPreset: "router",
  };

  function usd(microusd) {
    const val = Number(microusd || 0) / 1_000_000;
    return val < 0.01 && val > 0 ? `$${val.toFixed(4)}` : `$${val.toFixed(2)}`;
  }

  function pct(score) {
    return typeof score === "number" ? `${Math.round(score * 100)}%` : "—";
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
    if (name === "billing") loadBilling();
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
      $("key-banner-sub").textContent = "Already pre-filled into the MCP, Chat, and curl snippets below.";
    } else {
      $("key-banner-title").textContent = "Get your free API key";
      $("key-banner-sub").textContent = "Instant $0.50 trial credit — no credit card required.";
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
    showBanner(`Free workspace created with ${usd(created.usage.remaining_microusd)} trial credit. Save your key on the "Use in Chat / API" tab anytime.`, "ok");
    return state.apiKey;
  }

  function populateSelects(info) {
    const optSel = $("optimizer-select");
    const prevOpt = optSel.value;
    optSel.innerHTML = "";
    for (const opt of info.optimizers || []) {
      const el = document.createElement("option");
      el.value = opt.id;
      el.textContent = opt.id === "auto" ? "Auto (recommended)" : `${opt.name} (${opt.id})`;
      optSel.appendChild(el);
    }
    if (prevOpt) optSel.value = prevOpt;
    updateOptimizerDesc();

    const targetSel = $("target-model-select");
    const propSel = $("proposer-model-select");
    const prevTarget = targetSel.value;
    const prevProp = propSel.value;
    targetSel.innerHTML = "";
    propSel.innerHTML = "";

    const sameOpt = document.createElement("option");
    sameOpt.value = "";
    sameOpt.textContent = "Same as target";
    propSel.appendChild(sameOpt);

    for (const m of info.models || []) {
      const tOpt = document.createElement("option");
      tOpt.value = m.id;
      tOpt.textContent = m.name;
      targetSel.appendChild(tOpt);

      const pOpt = document.createElement("option");
      pOpt.value = m.id;
      pOpt.textContent = m.name;
      propSel.appendChild(pOpt);
    }
    if (prevTarget && [...targetSel.options].some((o) => o.value === prevTarget)) targetSel.value = prevTarget;
    if (prevProp && [...propSel.options].some((o) => o.value === prevProp)) propSel.value = prevProp;

    const objSel = $("objective-select");
    const prevObj = objSel.value;
    objSel.innerHTML = "";
    for (const obj of info.objectives || []) {
      const el = document.createElement("option");
      el.value = obj.id;
      el.textContent = obj.name;
      objSel.appendChild(el);
    }
    if (prevObj) objSel.value = prevObj;

    const badge = $("mode-badge");
    badge.hidden = false;
    badge.textContent = info.mode === "demo" ? "Free Demo Mode" : "Live Models";
    badge.className = `pill ${info.mode === "demo" ? "demo" : "live"}`;
  }

  function updateOptimizerDesc() {
    const info = state.catalog || state.publicInfo;
    if (!info) return;
    const chosen = (info.optimizers || []).find((o) => o.id === $("optimizer-select").value);
    $("optimizer-desc").textContent = chosen ? chosen.description : "";
  }

  function updateObjectiveUI() {
    const obj = $("objective-select").value;
    $("rubric-box").hidden = obj !== "rubric";
    const needsExtra = obj === "judge" || obj === "json" || obj === "number";
    $("extra-scoring-box").hidden = !needsExtra;
    $("judge-rubric-wrap").hidden = obj !== "judge";
    $("json-fields-wrap").hidden = obj !== "json";
    $("number-tol-wrap").hidden = obj !== "number";
  }

  function updateTestStatus() {
    if (state.autoDraftOnRun) {
      $("cases-badge").textContent = "Auto-draft";
      $("cases-badge").className = "inline-badge auto";
      $("cases-hint").textContent = "We will automatically generate train & unseen holdout tests from your prompt and goal when you click Improve.";
      $("cases-count").textContent = "Auto on Run";
      return;
    }
    try {
      const train = JSON.parse($("train-input").value || "[]");
      const holdout = JSON.parse($("holdout-input").value || "[]");
      $("cases-badge").textContent = `${train.length + holdout.length} tests ready`;
      $("cases-badge").className = "inline-badge";
      $("cases-hint").textContent = `${train.length} training + ${holdout.length} unseen holdout cases (customize in Advanced).`;
      $("cases-count").textContent = `${train.length} train · ${holdout.length} holdout`;
    } catch {
      $("cases-badge").textContent = "Check JSON";
      $("cases-badge").className = "inline-badge auto";
      $("cases-hint").textContent = "Test JSON in Advanced settings needs fixing.";
      $("cases-count").textContent = "Invalid JSON";
    }
  }

  function applyScoringToUI(scoring = {}) {
    $("rubric-criteria").value = (scoring.criteria || []).join("\n");
    $("rubric-max-words").value = scoring.max_words || "";
    $("rubric-must-include").value = (scoring.must_include || []).join(", ");
    $("rubric-must-not").value = (scoring.must_not_include || []).join(", ");
    $("rubric-require-json").checked = Boolean(scoring.require_json);
    $("rubric-json-keys").value = (scoring.json_keys || []).join(", ");
    $("json-fields").value = (scoring.fields || []).join(", ");
    $("judge-rubric").value = scoring.rubric || "";
    $("number-tolerance").value = scoring.tolerance ?? "";
  }

  function loadPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;
    state.loadedPreset = name;
    state.autoDraftOnRun = false;
    document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.dataset.preset === name));
    $("chain-toggle").checked = false;
    $("prompt-input").hidden = false;
    $("steps-input").hidden = true;
    $("prompt-input").value = preset.prompt;
    $("goal-input").value = preset.goal;
    $("preset-status").textContent = preset.label;
    $("objective-select").value = preset.objective;
    updateObjectiveUI();
    applyScoringToUI(preset.scoring);
    $("train-input").value = JSON.stringify(preset.train, null, 2);
    $("holdout-input").value = JSON.stringify(preset.holdout, null, 2);
    updateTestStatus();
  }

  function startBlank() {
    state.loadedPreset = null;
    state.autoDraftOnRun = true;
    document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.id === "blank-btn"));
    $("chain-toggle").checked = false;
    $("prompt-input").hidden = false;
    $("steps-input").hidden = true;
    $("prompt-input").value = "";
    $("goal-input").value = "";
    $("preset-status").textContent = "Custom prompt";
    $("objective-select").value = "rubric";
    updateObjectiveUI();
    applyScoringToUI({});
    $("train-input").value = "[]";
    $("holdout-input").value = "[]";
    updateTestStatus();
    $("prompt-input").focus();
  }

  function readScoring(objective) {
    const splitCsv = (val) => val.split(",").map((s) => s.trim()).filter(Boolean);
    if (objective === "rubric") {
      const scoring = {};
      const criteria = $("rubric-criteria").value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (criteria.length) scoring.criteria = criteria;
      const maxWords = parseInt($("rubric-max-words").value, 10);
      if (!Number.isNaN(maxWords) && maxWords > 0) scoring.max_words = maxWords;
      const inc = splitCsv($("rubric-must-include").value);
      if (inc.length) scoring.must_include = inc;
      const exc = splitCsv($("rubric-must-not").value);
      if (exc.length) scoring.must_not_include = exc;
      if ($("rubric-require-json").checked) scoring.require_json = true;
      const keys = splitCsv($("rubric-json-keys").value);
      if (keys.length) scoring.json_keys = keys;
      return scoring;
    }
    if (objective === "json") {
      const fields = splitCsv($("json-fields").value);
      return fields.length ? { fields } : {};
    }
    if (objective === "judge") {
      const rubric = $("judge-rubric").value.trim();
      return rubric ? { rubric } : {};
    }
    if (objective === "number") {
      const tol = parseFloat($("number-tolerance").value);
      return !Number.isNaN(tol) && tol > 0 ? { tolerance: tol } : {};
    }
    return {};
  }

  function updateUsageUI(usage) {
    if (!usage) return;
    $("balance-text").textContent = usd(usage.remaining_microusd);
    $("b-remaining").textContent = usd(usage.remaining_microusd);
    $("b-spent").textContent = usd(usage.spent_microusd);
    $("b-limit").textContent = usd(usage.spend_limit_microusd);
  }

  async function refreshSession() {
    if (!state.apiKey) return;
    try {
      const cat = await api("/v1/catalog");
      state.catalog = cat;
      populateSelects(cat);
      updateUsageUI(cat.usage);
      $("b-workspace").textContent = `Workspace: ${cat.workspace_id}`;
      renderSnippets();
      loadHistory();
    } catch (err) {
      if (err.status === 401) {
        setApiKey("");
        showBanner("Your saved API key is invalid or revoked.", "warn");
      }
    }
  }

  function artifactToText(artifact) {
    if (!artifact) return "";
    if (artifact.type === "prompt") return artifact.text || "";
    if (artifact.type === "prompt-chain") {
      return (artifact.steps || []).map((s) => `[${s.name}]\n${s.text}`).join("\n\n");
    }
    return JSON.stringify(artifact, null, 2);
  }

  function renderDiff(diffText, container) {
    container.innerHTML = "";
    for (const line of (diffText || "").split("\n")) {
      const span = document.createElement("span");
      span.textContent = line;
      if (line.startsWith("+") && !line.startsWith("+++")) span.className = "diff-add";
      else if (line.startsWith("-") && !line.startsWith("---")) span.className = "diff-del";
      else if (line.startsWith("@@") || line.startsWith("---") || line.startsWith("+++")) span.className = "diff-hdr";
      container.appendChild(span);
    }
  }

  function renderCaseCards(cases, container) {
    container.innerHTML = "";
    for (const row of cases) {
      const card = document.createElement("div");
      card.className = "case-card";
      const inputEl = document.createElement("div");
      inputEl.className = "case-in";
      inputEl.textContent = row.input;
      const pair = document.createElement("div");
      pair.className = "case-pair";
      const before = document.createElement("div");
      before.className = "case-before";
      before.textContent = `Old (${pct(row.baseline_score)}): ${row.baseline_output || "(empty)"}`;
      const after = document.createElement("div");
      after.className = "case-after";
      after.textContent = `New (${pct(row.candidate_score)}): ${row.candidate_output || "(empty)"}`;
      pair.append(before, after);
      card.append(inputEl, pair);
      container.appendChild(card);
    }
  }

  function showProgress(title, sub = "", showCancel = false) {
    $("result-empty").hidden = true;
    $("result-live").hidden = false;
    $("progress-box").hidden = false;
    $("proof-summary").hidden = true;
    $("run-error-box").hidden = true;
    $("progress-title").textContent = title;
    $("progress-sub").textContent = sub;
    $("cancel-btn").hidden = !showCancel;
  }

  function renderJobResult(job) {
    state.activeJob = job;
    $("result-empty").hidden = true;
    $("result-live").hidden = false;

    const active = ["queued", "running", "cancel_requested"].includes(job.state);
    if (active) {
      const p = job.progress;
      const labels = {
        baseline_train: "Scoring your current prompt...",
        propose: "Writing an improved candidate...",
        candidate_train: "Testing candidate on training cases...",
        baseline_holdout: "Checking original prompt on unseen holdout...",
        candidate_holdout: "Verifying best candidate on unseen holdout...",
      };
      const title = p ? (labels[p.stage] || `Running (${p.stage})...`) : "Queued for optimization...";
      const sub = p ? `${p.calls} model calls · best training score ${pct(p.best_train)}` : "Starting worker...";
      showProgress(title, sub, true);
      return;
    }

    $("progress-box").hidden = true;
    if (job.error) {
      $("run-error-box").textContent = job.error;
      $("run-error-box").hidden = false;
    } else {
      $("run-error-box").hidden = true;
    }

    const res = job.result;
    $("proof-summary").hidden = !res;
    if (!res) return;

    const ev = res.evidence || {};
    const verdict = ev.verdict || (res.accepted ? "improved" : "not_improved");
    $("verdict-banner").className = `verdict-banner ${verdict}`;

    const badge = $("verdict-badge");
    const badgeLabels = {
      improved: "Verified Win",
      promising: "Promising (needs more tests)",
      inconclusive: "Inconclusive",
      not_improved: "No Gain — Original Kept",
    };
    badge.textContent = badgeLabels[verdict] || verdict;
    badge.className = `pill ${verdict === "improved" ? "live" : verdict === "promising" ? "demo" : ""}`;

    $("m-baseline").textContent = pct(res.baseline_holdout);
    $("m-candidate").textContent = pct(res.candidate_holdout);
    const deltaPts = Math.round(((res.candidate_holdout || 0) - (res.baseline_holdout || 0)) * 100);
    $("m-delta").textContent = `${deltaPts >= 0 ? "+" : ""}${deltaPts} pts`;
    const costMicro = job.usage ? job.usage.spent_microusd : 0;
    $("m-cost").textContent = costMicro > 0 ? `Cost: ${usd(costMicro)}` : "Free run";

    const pText = typeof ev.p_value === "number" ? `p = ${ev.p_value < 0.001 ? ev.p_value.toExponential(1) : ev.p_value.toFixed(4)}` : "";
    $("verdict-note").textContent = ev.note || `${ev.improved_cases || 0} unseen holdout cases improved, ${ev.regressed_cases || 0} regressed (${ev.cases || res.holdout_cases} total · ${pText}).`;

    $("winner-text").textContent = artifactToText(res.accepted ? res.artifact : res.candidate);
    $("copy-share-btn").hidden = !job.share_url;

    const hasDiff = Boolean(res.prompt_diff && res.prompt_diff.trim());
    $("diff-block").hidden = !hasDiff;
    if (hasDiff) renderDiff(res.prompt_diff, $("diff-view"));

    const fixed = res.fixed_cases || [];
    $("fixed-block").hidden = !fixed.length;
    if (fixed.length) renderCaseCards(fixed, $("fixed-list"));

    const regressed = res.regressed_cases || [];
    $("regressed-block").hidden = !regressed.length;
    if (regressed.length) renderCaseCards(regressed, $("regressed-list"));

    const route = res.routing || (job.request && job.request._routing) || {};
    $("m-routing").textContent = `Optimizer: ${res.method || route.method || "—"} · Target: ${route.target_model || route.model || "—"} · Proposer: ${route.proposer_model || route.model || "—"} · Calls: ${job.usage ? job.usage.calls : res.model_calls || "—"}`;
    $("trials-json").textContent = JSON.stringify({ evidence: ev, trials: res.trials || [] }, null, 2);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function startPolling(jobId) {
    stopPolling();
    state.pollTimer = setInterval(async () => {
      try {
        const job = await api(`/v1/jobs/${jobId}`);
        renderJobResult(job);
        if (!["queued", "running", "cancel_requested"].includes(job.state)) {
          stopPolling();
          const u = await api("/v1/usage");
          updateUsageUI(u.usage);
          loadHistory();
        }
      } catch {
        stopPolling();
      }
    }, 900);
  }

  async function draftTestsNow() {
    await ensureApiKey();
    const prompt = $("prompt-input").value.trim();
    if (!prompt) throw new Error("Write or paste your prompt first.");
    const failures = $("draft-failures").value.split("\n").map((s) => s.trim()).filter(Boolean);
    const body = {
      prompt,
      goal: $("goal-input").value.trim(),
      failures,
      objective: $("objective-select").value,
    };
    const prop = $("proposer-model-select").value;
    if (prop) body.proposer_model = prop;
    const drafted = await api("/v1/draft-tests", { method: "POST", body });
    $("objective-select").value = drafted.objective;
    updateObjectiveUI();
    applyScoringToUI(drafted.scoring || {});
    $("train-input").value = JSON.stringify(drafted.task.train, null, 2);
    $("holdout-input").value = JSON.stringify(drafted.task.holdout, null, 2);
    state.autoDraftOnRun = false;
    updateTestStatus();
    updateUsageUI(drafted.usage);
    return drafted;
  }

  async function loadHistory() {
    if (!state.apiKey) {
      $("recent-section").hidden = true;
      return;
    }
    try {
      const data = await api("/v1/jobs?limit=6");
      const list = $("history-list");
      list.innerHTML = "";
      if (!data.jobs.length) {
        $("recent-section").hidden = true;
        return;
      }
      $("recent-section").hidden = false;
      for (const job of data.jobs) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-card";
        const route = job.request._routing || {};
        const score = job.result ? `${pct(job.result.baseline_holdout)} → ${pct(job.result.candidate_holdout)}` : job.state;
        const verdict = job.result ? (job.result.accepted ? "Verified Win" : (job.result.verdict || job.state)) : job.state;
        btn.innerHTML = `
          <div class="history-top">
            <span class="pill ${job.result && job.result.accepted ? "live" : ""}">${verdict}</span>
            <strong class="mono">${score}</strong>
          </div>
          <div class="muted small-text">${route.method || job.request.method} · ${route.target_model || route.model || "auto"}</div>`;
        btn.addEventListener("click", async () => {
          const full = await api(`/v1/jobs/${job.id}`);
          renderJobResult(full);
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
        list.appendChild(btn);
      }
    } catch {
      $("recent-section").hidden = true;
    }
  }

  function renderSnippets() {
    const origin = window.location.origin;
    const key = state.apiKey || "YOUR_RSI_API_KEY";
    const models = (state.catalog || state.publicInfo || {}).models || [];
    const targetId = (models[0] && models[0].id) || "gemini-2-5-flash";
    const proposerId = (models.find((m) => m.role === "proposer") || models[0] || {}).id || targetId;

    $("mcp-endpoint-code").textContent = `${origin}/mcp`;
    $("mcp-config-snippet").textContent = JSON.stringify({
      mcpServers: {
        "rsi-library": {
          url: `${origin}/mcp`,
          headers: { Authorization: `Bearer ${key}` },
        },
      },
    }, null, 2);

    $("chat-prompt-snippet").textContent =
      `Use ${origin}/llms.txt with API key ${key}. Draft tests for my prompt below, confirm them with me, then optimize it on "${targetId}" and return the before/after holdout proof, diff, and share link:\n\n[PASTE YOUR PROMPT HERE]`;

    $("curl-snippet").textContent =
`curl -X POST ${origin}/v1/optimize \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "optimizer": "auto",
    "target_model": "${targetId}",
    "proposer_model": "${proposerId}",
    "prompt": "Classify support tickets as billing or account.",
    "objective": "normalized",
    "budget_usd": 0.25,
    "wait": true,
    "task": {
      "train": [{"input": "Resend invoice", "expected": "billing"}],
      "holdout": [
        {"input": "Duplicate charge", "expected": "billing"},
        {"input": "Reset password", "expected": "account"},
        {"input": "April receipt", "expected": "billing"},
        {"input": "Locked out after paying", "expected": "account"},
        {"input": "Cancel renewal", "expected": "billing"},
        {"input": "Invite teammate", "expected": "account"}
      ]
    }
  }'`;
  }

  async function loadBilling() {
    const info = state.catalog || state.publicInfo;
    if (!state.apiKey) {
      if (info) renderPacks(info.credit_packs || [], { stripe_enabled: info.stripe_enabled, mode: info.mode });
      $("payments-list").innerHTML = `<p class="muted small-text">Start free or connect your API key to view payment history.</p>`;
      return;
    }
    try {
      const data = await api("/v1/billing");
      updateUsageUI(data.usage);
      renderPacks(data.packs || [], data);
      const list = $("payments-list");
      list.innerHTML = "";
      if (!data.payments.length) {
        list.innerHTML = `<p class="muted small-text">No credit purchases yet.</p>`;
      } else {
        for (const p of data.payments) {
          const row = document.createElement("div");
          row.className = "history-row";
          row.innerHTML = `<div><strong>${p.pack_id} pack</strong> <span class="muted small-text">· ${new Date(p.created_at * 1000).toLocaleString()}</span></div><div><strong class="mono">+$${(p.credit_microusd / 1e6).toFixed(2)}</strong> <span class="pill live">${p.status}</span></div>`;
          list.appendChild(row);
        }
      }
    } catch (err) {
      $("billing-message").textContent = err.message;
    }
  }

  function renderPacks(packs, meta) {
    $("billing-mode-note").textContent = meta.stripe_enabled
      ? "Pay once via Stripe Checkout. Credits appear automatically in seconds."
      : (meta.mode === "demo"
        ? "Demo mode active — clicking any pack simulates an instant top-up with zero charge."
        : "Stripe Checkout activates once STRIPE_SECRET_KEY is configured.");

    const grid = $("packs-grid");
    grid.innerHTML = "";
    for (const pack of packs) {
      const card = document.createElement("div");
      card.className = `pack-card ${pack.id === "builder" ? "featured" : ""}`;
      card.innerHTML = `
        <div>
          <strong>${pack.name}</strong>
          <div class="pack-price">$${pack.price_usd.toFixed(0)}</div>
          <div class="pack-credit">$${pack.credit_usd.toFixed(0)} credit${pack.bonus_percent ? ` (+${pack.bonus_percent}% bonus)` : ""}</div>
          <p class="pack-desc">${pack.description}</p>
        </div>`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `btn ${pack.id === "builder" ? "primary" : "secondary"} small`;
      btn.textContent = meta.stripe_enabled ? `Buy ${pack.name}` : (meta.mode === "demo" ? `Simulate +$${pack.credit_usd.toFixed(0)}` : `Buy ${pack.name}`);
      btn.addEventListener("click", async () => {
        $("billing-message").textContent = "Opening checkout...";
        try {
          await ensureApiKey();
          const res = await api("/v1/billing/checkout", { method: "POST", body: { pack: pack.id } });
          if (res.mode === "demo" && res.credited) {
            updateUsageUI(res.usage);
            $("billing-message").textContent = `Demo top-up added +$${pack.credit_usd.toFixed(0)} to your balance.`;
            loadBilling();
          } else if (res.checkout_url) {
            window.location.href = res.checkout_url;
          }
        } catch (err) {
          $("billing-message").textContent = err.message;
        }
      });
      card.appendChild(btn);
      grid.appendChild(card);
    }
  }

  async function renderSharePage(shareId) {
    $("workspace-app").hidden = true;
    $("main-nav").hidden = true;
    $("connect-toggle-btn").hidden = true;
    $("share-view").hidden = false;
    const card = $("share-card");
    card.innerHTML = `<p class="muted">Loading verified proof...</p>`;
    try {
      const shared = await api(`/v1/share/${shareId}`, { auth: false });
      const res = shared.result;
      if (!res) {
        card.innerHTML = `<p>Status: <strong>${shared.state}</strong></p><p class="muted">${shared.error || "Still running — refresh shortly."}</p>`;
        return;
      }
      const ev = res.evidence || {};
      const deltaPts = Math.round(((res.candidate_holdout || 0) - (res.baseline_holdout || 0)) * 100);
      const route = res.routing || shared.routing || {};
      card.innerHTML = `
        <div class="verdict-banner ${ev.verdict || ""}">
          <div class="verdict-top">
            <span class="pill ${ev.verdict === "improved" ? "live" : ""}">${ev.verdict === "improved" ? "Verified Win" : (ev.verdict || "Completed")}</span>
            <span class="mono muted small-text">${route.method || res.method || ""} · ${route.target_model || route.model || ""}</span>
          </div>
          <div class="score-hero">
            <div class="score-col"><span class="score-label">Before</span><strong>${pct(res.baseline_holdout)}</strong></div>
            <span class="score-arrow">&rarr;</span>
            <div class="score-col"><span class="score-label">After</span><strong class="score-after">${pct(res.candidate_holdout)}</strong></div>
            <div class="score-delta">${deltaPts >= 0 ? "+" : ""}${deltaPts} pts</div>
          </div>
          <p class="verdict-note">${ev.note || `${ev.improved_cases || 0} unseen cases fixed, ${ev.regressed_cases || 0} regressed (p = ${typeof ev.p_value === "number" ? ev.p_value.toFixed(4) : "—"}).`}</p>
        </div>
        <div class="result-block"><h3>Improved prompt</h3><pre id="share-winner" class="code-box"></pre></div>
        <div class="result-block"><h3>What changed</h3><pre id="share-diff" class="diff-box"></pre></div>
        <div id="share-fixed-wrap" class="result-block" hidden><h3>Unseen cases fixed</h3><div id="share-fixed" class="case-cards"></div></div>`;
      $("share-winner").textContent = artifactToText(res.accepted ? res.artifact : res.candidate);
      renderDiff(res.prompt_diff || "(No prompt diff)", $("share-diff"));
      if (res.fixed_cases && res.fixed_cases.length) {
        $("share-fixed-wrap").hidden = false;
        renderCaseCards(res.fixed_cases, $("share-fixed"));
      }
    } catch (err) {
      card.innerHTML = `<p class="error-text">${err.message}</p>`;
    }
  }

  function wireEvents() {
    document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    $("balance-pill").addEventListener("click", () => switchTab("billing"));
    $("nudge-connect-btn").addEventListener("click", () => switchTab("connect"));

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
    });
    $("disconnect-btn").addEventListener("click", () => {
      stopPolling();
      setApiKey("");
      $("recent-section").hidden = true;
      showBanner("Signed out from this browser.", "warn");
    });

    $("create-key-btn").addEventListener("click", async () => {
      try { await ensureApiKey(); } catch (err) { showBanner(err.message, "warn"); }
    });
    $("billing-start-btn").addEventListener("click", async () => {
      try { await ensureApiKey(); loadBilling(); } catch (err) { showBanner(err.message, "warn"); }
    });
    $("copy-key-btn").addEventListener("click", () => {
      navigator.clipboard.writeText(state.apiKey);
      showBanner("Copied API key to clipboard.", "ok");
    });

    document.querySelectorAll(".chip[data-preset]").forEach((chip) => {
      chip.addEventListener("click", () => loadPreset(chip.dataset.preset));
    });
    $("blank-btn").addEventListener("click", startBlank);

    // If user significantly edits the prompt away from a loaded preset, switch cleanly to auto-draft unless they edited JSON manually
    $("prompt-input").addEventListener("input", () => {
      if (state.loadedPreset) {
        const orig = PRESETS[state.loadedPreset].prompt;
        if ($("prompt-input").value.trim() !== orig) {
          state.autoDraftOnRun = true;
          $("preset-status").textContent = "Custom prompt";
          updateTestStatus();
        }
      }
    });
    $("train-input").addEventListener("input", () => { state.autoDraftOnRun = false; updateTestStatus(); });
    $("holdout-input").addEventListener("input", () => { state.autoDraftOnRun = false; updateTestStatus(); });

    $("chain-toggle").addEventListener("change", () => {
      const chain = $("chain-toggle").checked;
      $("prompt-input").hidden = chain;
      $("steps-input").hidden = !chain;
      if (chain) { state.autoDraftOnRun = false; updateTestStatus(); }
    });
    $("optimizer-select").addEventListener("change", updateOptimizerDesc);
    $("objective-select").addEventListener("change", updateObjectiveUI);

    $("draft-btn").addEventListener("click", async () => {
      const btn = $("draft-btn");
      btn.disabled = true;
      $("draft-status").textContent = "Generating test cases...";
      try {
        const drafted = await draftTestsNow();
        $("draft-status").textContent = `Generated ${drafted.task.train.length} train + ${drafted.task.holdout.length} unseen holdout cases.`;
      } catch (err) {
        $("draft-status").textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    $("optimize-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("form-error").hidden = true;
      const btn = $("run-btn");
      btn.disabled = true;
      try {
        await ensureApiKey();
        if (state.autoDraftOnRun && !$("chain-toggle").checked) {
          showProgress("Step 1 of 2: Generating test cases...", "Building train and unseen holdout tests from your prompt & goal.");
          await draftTestsNow();
        }
        showProgress("Step 2 of 2: Optimizing & testing...", "Running revisions against training cases and verifying on unseen holdout.", false);

        const objective = $("objective-select").value;
        const train = JSON.parse($("train-input").value);
        const holdout = JSON.parse($("holdout-input").value);
        const payload = {
          optimizer: $("optimizer-select").value,
          target_model: $("target-model-select").value,
          objective,
          scoring: readScoring(objective),
          budget_usd: parseFloat($("budget-usd").value),
          max_trials: parseInt($("max-trials").value, 10),
          holdout_repeats: parseInt($("holdout-repeats").value, 10),
          task: { train, holdout },
        };
        const prop = $("proposer-model-select").value;
        if (prop) payload.proposer_model = prop;
        if ($("chain-toggle").checked) {
          payload.steps = JSON.parse($("steps-input").value);
        } else {
          payload.prompt = $("prompt-input").value;
        }
        const job = await api("/v1/optimize", { method: "POST", body: payload });
        renderJobResult(job);
        if (["queued", "running", "cancel_requested"].includes(job.state)) {
          startPolling(job.id);
        }
      } catch (err) {
        $("progress-box").hidden = true;
        $("form-error").textContent = err.message;
        $("form-error").hidden = false;
        if (err.status === 402) {
          showBanner("You've used your credits. Top up a pack on the Credits tab to keep optimizing.", "warn");
        }
      } finally {
        btn.disabled = false;
      }
    });

    $("cancel-btn").addEventListener("click", async () => {
      if (!state.activeJob || !state.activeJob.id) return;
      const updated = await api(`/v1/jobs/${state.activeJob.id}/cancel`, { method: "POST", body: {} });
      renderJobResult(updated);
    });
    $("copy-winner-btn").addEventListener("click", () => {
      navigator.clipboard.writeText($("winner-text").textContent);
      showBanner("Copied improved prompt to clipboard.", "ok");
    });
    $("copy-share-btn").addEventListener("click", () => {
      if (state.activeJob && state.activeJob.share_url) {
        navigator.clipboard.writeText(state.activeJob.share_url);
        showBanner(`Copied proof link: ${state.activeJob.share_url}`, "ok");
      }
    });
    $("refresh-history-btn").addEventListener("click", loadHistory);

    document.querySelectorAll(".copy-target").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = $(btn.dataset.copy);
        if (el) {
          navigator.clipboard.writeText(el.textContent);
          const orig = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => { btn.textContent = orig; }, 1200);
        }
      });
    });
  }

  async function init() {
    const shareMatch = window.location.pathname.match(/^\/runs\/(shr_[a-f0-9]{32})$/);
    if (shareMatch) {
      await renderSharePage(shareMatch[1]);
      return;
    }

    wireEvents();
    syncAuthUI();
    try {
      state.publicInfo = await api("/public/info", { auth: false });
      populateSelects(state.publicInfo);
      loadPreset("router");
      renderSnippets();
    } catch (err) {
      showBanner(`Could not load catalog: ${err.message}`, "warn");
    }

    const params = new URLSearchParams(window.location.search);
    if (params.get("billing") === "success") {
      showBanner("Payment received! Your credits have been added.", "ok");
      window.history.replaceState({}, "", "/");
    } else if (params.get("billing") === "cancelled") {
      showBanner("Checkout cancelled — no charge was made.", "warn");
      window.history.replaceState({}, "", "/");
    }

    if (state.apiKey) await refreshSession();
    if (window.location.hash === "#billing") switchTab("billing");
    else if (window.location.hash === "#connect") switchTab("connect");
  }

  init();
})();
