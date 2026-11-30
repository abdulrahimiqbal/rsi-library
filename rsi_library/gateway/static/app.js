(() => {
  "use strict";

  const KEY_STORAGE = "rsi_library_api_key";
  const $ = (id) => document.getElementById(id);

  const PRESETS = {
    router: {
      prompt: "Classify the support message as billing or account. Return only the label.",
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
    json: {
      prompt: "Classify the customer message into JSON with category (billing or account) and urgent (boolean).",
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
    rubric: {
      prompt: "Write a helpful customer support reply to the incoming message.",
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
  };

  const state = {
    apiKey: localStorage.getItem(KEY_STORAGE) || "",
    publicInfo: null,
    catalog: null,
    activeJob: null,
    pollTimer: null,
  };

  function usd(microusd) {
    const val = (Number(microusd || 0)) / 1_000_000;
    return val < 0.01 && val > 0 ? `$${val.toFixed(4)}` : `$${val.toFixed(2)}`;
  }

  function pct(score) {
    if (typeof score !== "number") return "—";
    return `${(score * 100).toFixed(1)}%`;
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
    if (name === "history" && state.apiKey) loadHistory();
    if (name === "billing" && state.apiKey) loadBilling();
    if (name === "connect") renderSnippets();
  }

  function setApiKey(key, { showCallout = false } = {}) {
    state.apiKey = key || "";
    if (state.apiKey) {
      localStorage.setItem(KEY_STORAGE, state.apiKey);
    } else {
      localStorage.removeItem(KEY_STORAGE);
    }
    $("onboarding").hidden = Boolean(state.apiKey);
    $("balance-pill").hidden = !state.apiKey;
    $("disconnect-btn").hidden = !state.apiKey;
    if (showCallout && state.apiKey) {
      $("new-key-value").textContent = state.apiKey;
      $("new-key-card").hidden = false;
    } else if (!state.apiKey) {
      $("new-key-card").hidden = true;
    }
    renderSnippets();
  }

  function populateSelects(info) {
    const optSel = $("optimizer-select");
    optSel.innerHTML = "";
    for (const opt of info.optimizers || []) {
      const el = document.createElement("option");
      el.value = opt.id;
      el.textContent = opt.id === "auto" ? "auto — Smart router" : `${opt.id} — ${opt.name}`;
      optSel.appendChild(el);
    }
    updateOptimizerDesc();

    const targetSel = $("target-model-select");
    const propSel = $("proposer-model-select");
    targetSel.innerHTML = "";
    propSel.innerHTML = "";

    const sameOpt = document.createElement("option");
    sameOpt.value = "";
    sameOpt.textContent = "Same as target model";
    propSel.appendChild(sameOpt);

    for (const m of info.models || []) {
      const tOpt = document.createElement("option");
      tOpt.value = m.id;
      tOpt.textContent = m.demo ? `${m.name}` : `${m.name} ($${(m.input_microusd_per_million / 1e6).toFixed(2)}/$${(m.output_microusd_per_million / 1e6).toFixed(2)} per 1M)`;
      targetSel.appendChild(tOpt);

      const pOpt = document.createElement("option");
      pOpt.value = m.id;
      pOpt.textContent = m.name;
      propSel.appendChild(pOpt);
    }

    const objSel = $("objective-select");
    objSel.innerHTML = "";
    for (const obj of info.objectives || []) {
      const el = document.createElement("option");
      el.value = obj.id;
      el.textContent = `${obj.name} (${obj.id})`;
      objSel.appendChild(el);
    }

    const modeBadge = $("mode-badge");
    modeBadge.hidden = false;
    modeBadge.textContent = info.mode === "demo" ? "Demo simulator" : "Live OpenRouter";
    modeBadge.className = `pill ${info.mode === "demo" ? "demo" : "live"}`;
    $("trial-amount").textContent = usd(info.free_trial_microusd);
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

  function updateCaseCount() {
    try {
      const train = JSON.parse($("train-input").value || "[]");
      const holdout = JSON.parse($("holdout-input").value || "[]");
      $("cases-count").textContent = `${train.length} train · ${holdout.length} holdout`;
    } catch {
      $("cases-count").textContent = "Invalid JSON";
    }
  }

  function loadPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;
    document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.dataset.preset === name));
    $("chain-toggle").checked = false;
    $("prompt-input").hidden = false;
    $("steps-input").hidden = true;
    $("prompt-input").value = preset.prompt;
    $("objective-select").value = preset.objective;
    updateObjectiveUI();

    $("rubric-criteria").value = (preset.scoring.criteria || []).join("\n");
    $("rubric-max-words").value = preset.scoring.max_words || "";
    $("rubric-must-include").value = (preset.scoring.must_include || []).join(", ");
    $("rubric-must-not").value = (preset.scoring.must_not_include || []).join(", ");
    $("rubric-require-json").checked = Boolean(preset.scoring.require_json);
    $("rubric-json-keys").value = (preset.scoring.json_keys || []).join(", ");
    $("json-fields").value = (preset.scoring.fields || []).join(", ");
    $("judge-rubric").value = preset.scoring.rubric || "";
    $("number-tolerance").value = preset.scoring.tolerance ?? "";

    $("train-input").value = JSON.stringify(preset.train, null, 2);
    $("holdout-input").value = JSON.stringify(preset.holdout, null, 2);
    updateCaseCount();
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
      $("b-workspace").textContent = `Workspace: ${cat.workspace_id} (${cat.role} key)`;
      renderSnippets();
    } catch (err) {
      if (err.status === 401) {
        setApiKey("");
        showBanner("Your saved API key is invalid or revoked. Create a new free key or paste another.", "warn");
      }
    }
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
      before.textContent = `Before (${pct(row.baseline_score)}): ${row.baseline_output || "(empty)"}`;
      const after = document.createElement("div");
      after.className = "case-after";
      after.textContent = `After (${pct(row.candidate_score)}): ${row.candidate_output || "(empty)"}`;
      pair.append(before, after);
      card.append(inputEl, pair);
      container.appendChild(card);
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

  function renderJobResult(job) {
    state.activeJob = job;
    $("result-empty").hidden = true;
    $("result-live").hidden = false;
    $("result-actions").hidden = false;

    const badge = $("run-state-badge");
    badge.textContent = job.state;
    badge.className = `pill ${job.state === "succeeded" ? "live" : job.state === "failed" ? "err" : "demo"}`;
    $("run-meta-id").textContent = job.id || job.share_id || "";

    const active = job.state === "queued" || job.state === "running" || job.state === "cancel_requested";
    $("cancel-btn").hidden = !active;
    $("copy-winner-btn").hidden = !job.result;
    $("copy-share-btn").hidden = !job.share_url;

    const prog = job.progress;
    $("run-stage-text").textContent = active
      ? (prog ? `Stage: ${prog.stage} · ${prog.calls} calls · best train ${pct(prog.best_train)}` : "Queued for worker...")
      : "";

    const errBox = $("run-error-box");
    if (job.error) {
      errBox.textContent = job.error;
      errBox.hidden = false;
    } else {
      errBox.hidden = true;
    }

    const res = job.result;
    $("proof-summary").hidden = !res;
    if (!res) return;

    const ev = res.evidence || {};
    const verdict = ev.verdict || (res.accepted ? "improved" : "not_improved");
    const vBanner = $("verdict-banner");
    vBanner.className = `verdict-banner ${verdict}`;
    const titles = {
      improved: "Proven improvement — safe to adopt",
      promising: "Promising signal — needs more holdout cases to confirm",
      inconclusive: "Inconclusive — original prompt kept",
      not_improved: "No holdout gain — original prompt kept",
    };
    $("verdict-title").textContent = titles[verdict] || verdict;
    const gainPct = ((ev.gain || 0) * 100).toFixed(1);
    $("verdict-note").textContent = ev.note || `${gainPct >= 0 ? "+" : ""}${gainPct} pts on ${ev.cases || res.holdout_cases} blind holdout cases (${ev.improved_cases || 0} fixed, ${ev.regressed_cases || 0} regressed).`;

    $("m-baseline").textContent = pct(res.baseline_holdout);
    $("m-candidate").textContent = pct(res.candidate_holdout);
    $("m-pvalue").textContent = typeof ev.p_value === "number" ? `p = ${ev.p_value < 0.001 ? ev.p_value.toExponential(1) : ev.p_value.toFixed(4)}` : "—";
    $("m-cost").textContent = usd(job.usage ? job.usage.spent_microusd : 0);

    const route = res.routing || (job.request && job.request._routing) || {};
    $("m-routing").textContent = `Optimizer: ${res.method || route.method || "—"} · Target: ${route.target_model || route.model || "—"} · Proposer: ${route.proposer_model || route.model || "—"} · Calls: ${job.usage ? job.usage.calls : res.model_calls || "—"}`;

    $("winner-text").textContent = artifactToText(res.accepted ? res.artifact : res.candidate);

    const hasDiff = Boolean(res.prompt_diff && res.prompt_diff.trim());
    $("diff-block").hidden = !hasDiff;
    if (hasDiff) renderDiff(res.prompt_diff, $("diff-view"));

    const fixed = res.fixed_cases || [];
    $("fixed-block").hidden = !fixed.length;
    if (fixed.length) renderCaseCards(fixed, $("fixed-list"));

    const regressed = res.regressed_cases || [];
    $("regressed-block").hidden = !regressed.length;
    if (regressed.length) renderCaseCards(regressed, $("regressed-list"));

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
          const usage = await api("/v1/usage");
          updateUsageUI(usage.usage);
        }
      } catch {
        stopPolling();
      }
    }, 1000);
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
      `Use ${origin}/llms.txt with API key ${key}. Draft tests for my prompt below, confirm them with me, then run optimize_prompt using target_model="${targetId}" and return the holdout proof, diff, and share link:\n\n[PASTE YOUR PROMPT HERE]`;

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

  async function loadHistory() {
    const box = $("history-list");
    if (!state.apiKey) {
      box.innerHTML = `<p class="muted">Connect or create a free key to view past runs.</p>`;
      return;
    }
    try {
      const data = await api("/v1/jobs?limit=30");
      box.innerHTML = "";
      if (!data.jobs.length) {
        box.innerHTML = `<p class="muted">No optimization runs yet. Start one on the Optimize tab.</p>`;
        return;
      }
      for (const job of data.jobs) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "history-row";
        const route = job.request._routing || {};
        const scoreText = job.result ? `${pct(job.result.baseline_holdout)} → ${pct(job.result.candidate_holdout)}` : job.state;
        const left = document.createElement("div");
        left.innerHTML = `<strong>${route.method || job.request.method}</strong> <span class="muted">· ${route.target_model || route.model || "auto"}</span><div class="hint mono">${job.id}</div>`;
        const right = document.createElement("div");
        right.innerHTML = `<span class="pill ${job.result && job.result.accepted ? "live" : ""}">${job.result ? (job.result.verdict || job.state) : job.state}</span> <strong class="mono">${scoreText}</strong>`;
        btn.append(left, right);
        btn.addEventListener("click", async () => {
          const full = await api(`/v1/jobs/${job.id}`);
          switchTab("optimize");
          renderJobResult(full);
          if (["queued", "running", "cancel_requested"].includes(full.state)) startPolling(full.id);
        });
        box.appendChild(btn);
      }
    } catch (err) {
      box.innerHTML = `<p class="error-text">${err.message}</p>`;
    }
  }

  async function loadBilling() {
    if (!state.apiKey) return;
    try {
      const data = await api("/v1/billing");
      updateUsageUI(data.usage);
      $("billing-mode-note").textContent = data.stripe_enabled
        ? "Instant top-up via Stripe Checkout. Credits are added automatically as soon as payment completes."
        : (data.mode === "demo"
          ? "Running in local demo mode — clicking any pack simulates an instant credit top-up with zero charge."
          : "Stripe Checkout activates automatically once STRIPE_SECRET_KEY is configured on this server.");

      const grid = $("packs-grid");
      grid.innerHTML = "";
      for (const pack of data.packs || []) {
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
        btn.textContent = data.stripe_enabled ? `Buy ${pack.name}` : (data.mode === "demo" ? `Simulate +$${pack.credit_usd.toFixed(0)}` : `Buy ${pack.name}`);
        btn.addEventListener("click", async () => {
          $("billing-message").textContent = "Creating checkout session...";
          try {
            const res = await api("/v1/billing/checkout", { method: "POST", body: { pack: pack.id } });
            if (res.mode === "demo" && res.credited) {
              updateUsageUI(res.usage);
              $("billing-message").textContent = `Demo mode: credited $${pack.credit_usd.toFixed(0)} to your workspace.`;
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

      const list = $("payments-list");
      list.innerHTML = "";
      if (!data.payments.length) {
        list.innerHTML = `<p class="muted">No credit purchases yet.</p>`;
      } else {
        for (const p of data.payments) {
          const row = document.createElement("div");
          row.className = "history-row static";
          row.innerHTML = `<div><strong>${p.pack_id} pack</strong> <span class="muted">· ${new Date(p.created_at * 1000).toLocaleString()}</span></div><div><strong class="mono">+$${(p.credit_microusd / 1e6).toFixed(2)}</strong> <span class="pill live">${p.status}</span></div>`;
          list.appendChild(row);
        }
      }
    } catch (err) {
      $("billing-message").textContent = err.message;
    }
  }

  async function renderSharePage(shareId) {
    $("workspace-app").hidden = true;
    $("main-nav").hidden = true;
    $("share-view").hidden = false;
    const card = $("share-card");
    card.innerHTML = `<p class="muted">Loading verified proof...</p>`;
    try {
      const shared = await api(`/v1/share/${shareId}`, { auth: false });
      const res = shared.result;
      if (!res) {
        card.innerHTML = `<p>Run state: <strong>${shared.state}</strong></p><p class="muted">${shared.error || "Optimization in progress — refresh shortly."}</p>`;
        return;
      }
      const ev = res.evidence || {};
      const route = res.routing || shared.routing || {};
      card.innerHTML = `
        <div class="verdict-banner ${ev.verdict || ""}">
          <strong>${ev.verdict === "improved" ? "Proven Improvement" : (ev.verdict || "Completed")}</strong>
          <p>${ev.note || `Holdout score moved from ${pct(res.baseline_holdout)} to ${pct(res.candidate_holdout)} across ${ev.cases || res.holdout_cases} blind cases.`}</p>
        </div>
        <div class="metrics-row">
          <div class="metric-card"><span class="metric-label">Baseline</span><strong>${pct(res.baseline_holdout)}</strong></div>
          <div class="metric-card"><span class="metric-label">Winner</span><strong>${pct(res.candidate_holdout)}</strong></div>
          <div class="metric-card"><span class="metric-label">p-value</span><strong>${typeof ev.p_value === "number" ? ev.p_value.toFixed(4) : "—"}</strong></div>
          <div class="metric-card"><span class="metric-label">Cost</span><strong>${usd(shared.usage ? shared.usage.spent_microusd : 0)}</strong></div>
        </div>
        <p class="hint">Optimizer: ${res.method || route.method || "—"} · Target: ${route.target_model || route.model || "—"} · Proposer: ${route.proposer_model || route.model || "—"}</p>
        <div class="result-block"><h3>Winning prompt</h3><pre id="share-winner" class="code-box"></pre></div>
        <div class="result-block"><h3>Prompt diff</h3><pre id="share-diff" class="diff-box"></pre></div>
        <div id="share-fixed-wrap" class="result-block" hidden><h3>Holdout cases fixed</h3><div id="share-fixed" class="case-cards"></div></div>`;
      $("share-winner").textContent = artifactToText(res.accepted ? res.artifact : res.candidate);
      renderDiff(res.prompt_diff || "(No prompt text diff)", $("share-diff"));
      if (res.fixed_cases && res.fixed_cases.length) {
        $("share-fixed-wrap").hidden = false;
        renderCaseCards(res.fixed_cases, $("share-fixed"));
      }
    } catch (err) {
      card.innerHTML = `<p class="error-text">${err.message}</p>`;
    }
  }

  function wireEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $("balance-pill").addEventListener("click", () => switchTab("billing"));
    $("disconnect-btn").addEventListener("click", () => {
      stopPolling();
      setApiKey("");
      showBanner("Disconnected API key from this browser.", "warn");
    });

    $("signup-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const btn = $("signup-btn");
      btn.disabled = true;
      try {
        const email = $("signup-email").value.trim();
        const created = await api("/v1/signup", { method: "POST", body: email ? { email } : {}, auth: false });
        setApiKey(created.api_key, { showCallout: true });
        await refreshSession();
        showBanner(`Workspace ready with ${usd(created.usage.remaining_microusd)} free credit.`, "ok");
      } catch (err) {
        showBanner(err.message, "warn");
      } finally {
        btn.disabled = false;
      }
    });

    $("connect-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const key = $("api-key-input").value.trim();
      if (!key) return;
      setApiKey(key);
      $("api-key-input").value = "";
      await refreshSession();
    });

    $("copy-new-key").addEventListener("click", () => navigator.clipboard.writeText($("new-key-value").textContent));
    $("dismiss-new-key").addEventListener("click", () => { $("new-key-card").hidden = true; });

    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => loadPreset(chip.dataset.preset));
    });
    $("chain-toggle").addEventListener("change", () => {
      const chain = $("chain-toggle").checked;
      $("prompt-input").hidden = chain;
      $("steps-input").hidden = !chain;
    });
    $("optimizer-select").addEventListener("change", updateOptimizerDesc);
    $("objective-select").addEventListener("change", updateObjectiveUI);
    $("train-input").addEventListener("input", updateCaseCount);
    $("holdout-input").addEventListener("input", updateCaseCount);

    $("draft-btn").addEventListener("click", async () => {
      if (!state.apiKey) {
        showBanner("Click 'Start free' above to get an instant key before drafting tests.", "warn");
        return;
      }
      const prompt = $("prompt-input").value.trim();
      if (!prompt) {
        $("draft-status").textContent = "Enter your starting prompt first.";
        return;
      }
      const btn = $("draft-btn");
      btn.disabled = true;
      $("draft-status").textContent = "Drafting realistic train & holdout tests...";
      try {
        const failures = $("draft-failures").value.split("\n").map((s) => s.trim()).filter(Boolean);
        const body = {
          prompt,
          goal: $("draft-goal").value.trim(),
          failures,
          objective: $("objective-select").value,
        };
        const prop = $("proposer-model-select").value;
        if (prop) body.proposer_model = prop;
        const drafted = await api("/v1/draft-tests", { method: "POST", body });
        $("objective-select").value = drafted.objective;
        updateObjectiveUI();
        if (drafted.scoring) {
          $("rubric-criteria").value = (drafted.scoring.criteria || []).join("\n");
          $("rubric-max-words").value = drafted.scoring.max_words || "";
          $("rubric-must-include").value = (drafted.scoring.must_include || []).join(", ");
          $("rubric-must-not").value = (drafted.scoring.must_not_include || []).join(", ");
          $("rubric-require-json").checked = Boolean(drafted.scoring.require_json);
          $("rubric-json-keys").value = (drafted.scoring.json_keys || []).join(", ");
          $("json-fields").value = (drafted.scoring.fields || []).join(", ");
        }
        $("train-input").value = JSON.stringify(drafted.task.train, null, 2);
        $("holdout-input").value = JSON.stringify(drafted.task.holdout, null, 2);
        updateCaseCount();
        updateUsageUI(drafted.usage);
        $("draft-status").textContent = `Drafted ${drafted.task.train.length} train + ${drafted.task.holdout.length} holdout cases. Review & click Run.`;
      } catch (err) {
        $("draft-status").textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    $("optimize-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("form-error").hidden = true;
      if (!state.apiKey) {
        $("form-error").textContent = "Click 'Start free' at the top to create an instant key before running.";
        $("form-error").hidden = false;
        return;
      }
      const btn = $("run-btn");
      btn.disabled = true;
      try {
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
        $("form-error").textContent = err.message;
        $("form-error").hidden = false;
        if (err.status === 402) {
          showBanner("Out of credits. Top up a pack on the Credits tab to keep optimizing.", "warn");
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
      showBanner("Copied winning prompt to clipboard.", "ok");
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
      showBanner("Payment complete! Your credits are being added to your workspace balance.", "ok");
      window.history.replaceState({}, "", "/");
    } else if (params.get("billing") === "cancelled") {
      showBanner("Checkout cancelled — no charge was made.", "warn");
      window.history.replaceState({}, "", "/");
    }

    if (state.apiKey) {
      setApiKey(state.apiKey);
      await refreshSession();
    }
    if (window.location.hash === "#billing") switchTab("billing");
    else if (window.location.hash === "#connect") switchTab("connect");
  }

  init();
})();
