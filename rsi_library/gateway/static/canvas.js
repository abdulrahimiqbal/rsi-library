(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const NODE_W = 248;
  const NODE_H = 136;
  const COL_GAP = 66;
  const ROW_GAP = 34;
  const COL_STEP = NODE_W + COL_GAP;
  const ROW_STEP = NODE_H + ROW_GAP;
  const PAD_X = 48;
  const PAD_Y = 48;

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  function formatMetric(val, metricName) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Number(val);
    if (metricName === "val_loss") return num >= 100 ? num.toFixed(2) : num.toFixed(4);
    if (metricName === "speedup") return `${num.toFixed(2)}x`;
    if (metricName === "holdout_accuracy" || metricName === "holdout") return `${Math.round(num * 100)}%`;
    return num.toFixed(3);
  }

  function formatDelta(base, cand, metricName) {
    if (typeof base !== "number" || typeof cand !== "number") return "";
    if (metricName === "val_loss") {
      if (base > 0) {
        const pctDrop = ((base - cand) / base) * 100;
        if (Math.abs(pctDrop) < 0.1) return "";
        return pctDrop >= 0 ? `-${pctDrop.toFixed(1)}%` : `+${Math.abs(pctDrop).toFixed(1)}%`;
      }
      return "";
    }
    if (metricName === "speedup") {
      return cand > 1.01 ? `${cand.toFixed(2)}x` : "";
    }
    const pts = Math.round((cand - base) * 100);
    if (pts === 0) return "0 pts";
    return pts > 0 ? `+${pts} pts` : `${pts} pts`;
  }

  function usd(microusd) {
    const val = Number(microusd || 0) / 1_000_000;
    if (val <= 0) return "$0.00";
    return val < 0.01 ? `$${val.toFixed(4)}` : `$${val.toFixed(2)}`;
  }

  function statusBadgeInfo(node) {
    if (node.is_champion && node.kind !== "baseline") {
      return { text: "Champion ★", cls: "champion" };
    }
    if (node.status === "baseline" || node.kind === "baseline") {
      return { text: "Start", cls: "baseline" };
    }
    if (node.status === "running") {
      return { text: node.phase === "proposing" ? "Thinking…" : "GPU Running…", cls: "running" };
    }
    if (node.status === "queued") {
      return { text: "Queued…", cls: "running" };
    }
    if (node.status === "kept") {
      return { text: "Improved", cls: "kept" };
    }
    if (node.status === "discarded" || node.status === "evaluated") {
      return { text: "Tried", cls: "discarded" };
    }
    if (node.status === "failed" || node.status === "invalid" || node.status === "duplicate") {
      return { text: node.status === "failed" ? "Skipped" : node.status, cls: "failed" };
    }
    return { text: String(node.status || ""), cls: "discarded" };
  }

  /**
   * Compute collision-free left-to-right DAG coordinates.
   * Champion-path / kept nodes stay on the top/main horizontal spine;
   * discarded trials and alternate branches fan neatly below.
   */
  function computeLayout(nodes, edges) {
    const byId = new Map();
    const children = new Map();
    const hasParent = new Set();

    for (const n of nodes) {
      byId.set(n.node_id, n);
      children.set(n.node_id, []);
    }

    const championEdgeSet = new Set();
    for (const e of edges) {
      if (byId.has(e.from) && byId.has(e.to)) {
        children.get(e.from).push(e.to);
        hasParent.add(e.to);
        if (e.on_champion_path) championEdgeSet.add(`${e.from}->${e.to}`);
      }
    }

    const roots = nodes.filter((n) => !hasParent.has(n.node_id));
    if (!roots.length && nodes.length) roots.push(nodes[0]);

    // Sort children so champion path stays first (top row), then running/kept, then branches, then discarded/failed
    const priority = (parentId, childId) => {
      const n = byId.get(childId);
      if (!n) return 99;
      if (championEdgeSet.has(`${parentId}->${childId}`) || n.is_champion) return 0;
      if (n.status === "running" || n.status === "queued") return 1;
      if (n.status === "kept") return 2;
      if (n.branch_index > 0) return 3;
      if (n.status === "discarded" || n.status === "evaluated") return 4;
      return 5;
    };
    for (const [pid, list] of children.entries()) {
      list.sort((a, b) => priority(pid, a) - priority(pid, b));
    }

    const pos = new Map();
    const occupied = new Set();
    const visited = new Set();

    function place(nodeId, col, preferredRow) {
      if (visited.has(nodeId)) return preferredRow;
      visited.add(nodeId);
      let row = preferredRow;
      while (occupied.has(`${col}:${row}`)) row += 1;
      occupied.add(`${col}:${row}`);
      pos.set(nodeId, {
        col,
        row,
        x: PAD_X + col * COL_STEP,
        y: PAD_Y + row * ROW_STEP,
      });

      const kids = children.get(nodeId) || [];
      let nextRow = row;
      for (let i = 0; i < kids.length; i++) {
        const targetRow = i === 0 ? row : nextRow + 1;
        const maxUsed = place(kids[i], col + 1, targetRow);
        nextRow = Math.max(nextRow, maxUsed);
      }
      return Math.max(row, nextRow);
    }

    let cursorRow = 0;
    for (const r of roots) {
      const used = place(r.node_id, 0, cursorRow);
      cursorRow = used + 1;
    }
    // Safety net for any disconnected nodes
    for (const n of nodes) {
      if (!visited.has(n.node_id)) {
        cursorRow = place(n.node_id, 0, cursorRow) + 1;
      }
    }

    let maxX = 0;
    let maxY = 0;
    for (const p of pos.values()) {
      maxX = Math.max(maxX, p.x + NODE_W + PAD_X);
      maxY = Math.max(maxY, p.y + NODE_H + PAD_Y);
    }
    return { pos, width: Math.max(640, maxX), height: Math.max(360, maxY) };
  }

  function createCanvas(mountEl, { onSelectNode = null, onQuickBranch = null, readOnly = false } = {}) {
    mountEl.innerHTML = "";
    mountEl.classList.add("rsi-canvas-root");

    // HUD top bar (status + zoom controls)
    const hud = document.createElement("div");
    hud.className = "canvas-hud";

    const statusGroup = document.createElement("div");
    statusGroup.className = "canvas-hud-left";
    const statusPill = document.createElement("span");
    statusPill.className = "canvas-status-pill";
    statusPill.textContent = "Ready";
    const metaPill = document.createElement("span");
    metaPill.className = "canvas-meta-pill mono";
    metaPill.hidden = true;
    statusGroup.append(statusPill, metaPill);

    const toolsGroup = document.createElement("div");
    toolsGroup.className = "canvas-hud-right";

    const zoomOutBtn = document.createElement("button");
    zoomOutBtn.type = "button";
    zoomOutBtn.className = "canvas-tool-btn";
    zoomOutBtn.title = "Zoom out";
    zoomOutBtn.textContent = "−";

    const zoomLabel = document.createElement("button");
    zoomLabel.type = "button";
    zoomLabel.className = "canvas-tool-btn mono";
    zoomLabel.title = "Reset zoom";
    zoomLabel.textContent = "100%";

    const zoomInBtn = document.createElement("button");
    zoomInBtn.type = "button";
    zoomInBtn.className = "canvas-tool-btn";
    zoomInBtn.title = "Zoom in";
    zoomInBtn.textContent = "+";

    const fitBtn = document.createElement("button");
    fitBtn.type = "button";
    fitBtn.className = "canvas-tool-btn";
    fitBtn.title = "Fit graph in view";
    fitBtn.textContent = "Fit";

    toolsGroup.append(zoomOutBtn, zoomLabel, zoomInBtn, fitBtn);
    hud.append(statusGroup, toolsGroup);

    // Viewport + transformable world
    const viewport = document.createElement("div");
    viewport.className = "canvas-viewport";

    const world = document.createElement("div");
    world.className = "canvas-world";

    const edgeSvg = svgEl("svg", { class: "canvas-edges", "aria-hidden": "true" });
    const nodesLayer = document.createElement("div");
    nodesLayer.className = "canvas-nodes";

    world.append(edgeSvg, nodesLayer);
    viewport.appendChild(world);

    // Legend bar (bottom-left)
    const legend = document.createElement("div");
    legend.className = "canvas-legend";
    legend.innerHTML =
      `<span class="leg-item"><i class="leg-dot champ"></i>Champion</span>` +
      `<span class="leg-item"><i class="leg-dot kept"></i>Improved</span>` +
      `<span class="leg-item"><i class="leg-dot running"></i>Live GPU</span>` +
      `<span class="leg-item"><i class="leg-dot tried"></i>Tried</span>`;

    mountEl.append(hud, viewport, legend);

    const view = {
      tx: 24,
      ty: 24,
      zoom: 1,
      userInteracted: false,
      lastNodeCount: 0,
      lastCanvasId: null,
      selectedNodeId: null,
      currentData: null,
      layout: { pos: new Map(), width: 640, height: 360 },
    };

    function applyTransform() {
      world.style.transform = `translate(${view.tx.toFixed(1)}px, ${view.ty.toFixed(1)}px) scale(${view.zoom.toFixed(3)})`;
      zoomLabel.textContent = `${Math.round(view.zoom * 100)}%`;
    }

    function setZoom(nextZoom, pivotX = null, pivotY = null) {
      const clamped = Math.max(0.45, Math.min(1.4, nextZoom));
      const rect = viewport.getBoundingClientRect();
      const cx = pivotX !== null ? pivotX : rect.width / 2;
      const cy = pivotY !== null ? pivotY : rect.height / 2;
      const wx = (cx - view.tx) / view.zoom;
      const wy = (cy - view.ty) / view.zoom;
      view.zoom = clamped;
      view.tx = cx - wx * clamped;
      view.ty = cy - wy * clamped;
      applyTransform();
    }

    function fit(force = false) {
      if (!force && view.userInteracted) return;
      const rect = viewport.getBoundingClientRect();
      const vw = Math.max(320, rect.width || 680);
      const vh = Math.max(320, rect.height || 460);
      const gw = view.layout.width || 640;
      const gh = view.layout.height || 360;
      const padTop = 58;
      const padBottom = 84;
      const availW = Math.max(240, vw - 40);
      const availH = Math.max(200, vh - padTop - padBottom);
      const scale = Math.max(0.55, Math.min(1.0, Math.min(availW / gw, availH / gh)));
      view.zoom = scale;
      view.tx = Math.max(16, (vw - gw * scale) / 2);
      view.ty = Math.max(padTop, padTop + (availH - gh * scale) / 2);
      applyTransform();
    }

    // Pan interactions on empty viewport background
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let origTx = 0;
    let origTy = 0;

    viewport.addEventListener("pointerdown", (e) => {
      if (e.target.closest(".canvas-node")) return;
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      origTx = view.tx;
      origTy = view.ty;
      viewport.classList.add("panning");
      try { viewport.setPointerCapture(e.pointerId); } catch {}
    });

    viewport.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      view.userInteracted = true;
      view.tx = origTx + (e.clientX - startX);
      view.ty = origTy + (e.clientY - startY);
      applyTransform();
    });

    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      viewport.classList.remove("panning");
    };
    viewport.addEventListener("pointerup", endDrag);
    viewport.addEventListener("pointercancel", endDrag);

    viewport.addEventListener("wheel", (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      view.userInteracted = true;
      const rect = viewport.getBoundingClientRect();
      const factor = e.deltaY < 0 ? 1.1 : 0.91;
      setZoom(view.zoom * factor, e.clientX - rect.left, e.clientY - rect.top);
    }, { passive: false });

    zoomInBtn.addEventListener("click", () => {
      view.userInteracted = true;
      setZoom(view.zoom * 1.15);
    });
    zoomOutBtn.addEventListener("click", () => {
      view.userInteracted = true;
      setZoom(view.zoom / 1.15);
    });
    zoomLabel.addEventListener("click", () => {
      view.userInteracted = false;
      setZoom(1);
      fit(true);
    });
    fitBtn.addEventListener("click", () => {
      view.userInteracted = false;
      fit(true);
    });

    function drawEdges(edges, posMap) {
      edgeSvg.innerHTML = "";
      edgeSvg.setAttribute("width", String(view.layout.width));
      edgeSvg.setAttribute("height", String(view.layout.height));
      edgeSvg.setAttribute("viewBox", `0 0 ${view.layout.width} ${view.layout.height}`);

      for (const e of edges) {
        const src = posMap.get(e.from);
        const dst = posMap.get(e.to);
        if (!src || !dst) continue;

        const x1 = src.x + NODE_W;
        const y1 = src.y + NODE_H / 2;
        const x2 = dst.x;
        const y2 = dst.y + NODE_H / 2;
        const dx = Math.max(36, Math.abs(x2 - x1) * 0.5);
        const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

        const cls = [
          "canvas-edge",
          e.kind === "active" ? "edge-active" : "",
          e.on_champion_path ? "edge-champion" : "",
          e.kind === "branch" && !e.on_champion_path ? "edge-branch" : "",
        ].filter(Boolean).join(" ");

        edgeSvg.appendChild(svgEl("path", { d, class: cls }));
        // Subtle anchor dot at target
        edgeSvg.appendChild(svgEl("circle", {
          cx: x2,
          cy: y2,
          r: e.on_champion_path || e.kind === "active" ? 4 : 3,
          class: `canvas-edge-dot ${e.on_champion_path ? "dot-champ" : e.kind === "active" ? "dot-active" : ""}`,
        }));
      }
    }

    function renderNodes(canvasData, posMap) {
      nodesLayer.innerHTML = "";
      const nodes = canvasData.nodes || [];
      const metricName = canvasData.metric_name || "holdout";

      // Find baseline metric for clean delta pills
      const baseNode = nodes.find((n) => n.kind === "baseline" && typeof n.metric === "number");
      const baseVal = baseNode ? baseNode.metric : null;

      for (const node of nodes) {
        const p = posMap.get(node.node_id);
        if (!p) continue;

        const badge = statusBadgeInfo(node);
        const isSelected = node.node_id === view.selectedNodeId;
        const isRunning = node.status === "running" || node.status === "queued";

        const card = document.createElement("div");
        card.className = [
          "canvas-node",
          `node-${badge.cls}`,
          isSelected ? "selected" : "",
          node.steered ? "steered" : "",
          node.is_preview ? "preview-node" : "",
        ].filter(Boolean).join(" ");
        card.setAttribute("role", "button");
        card.setAttribute("tabindex", "0");
        card.dataset.nodeId = node.node_id;
        card.style.left = `${p.x}px`;
        card.style.top = `${p.y}px`;
        card.style.width = `${NODE_W}px`;
        card.style.minHeight = `${NODE_H}px`;

        const head = document.createElement("div");
        head.className = "cn-head";
        const lbl = document.createElement("span");
        lbl.className = "cn-label mono";
        lbl.textContent = node.label || `R${node.trial_id}`;
        const pill = document.createElement("span");
        pill.className = `cn-badge badge-${badge.cls}`;
        pill.textContent = badge.text;
        head.append(lbl, pill);

        const metricRow = document.createElement("div");
        metricRow.className = "cn-metric-row";
        if (isRunning) {
          const pulse = document.createElement("span");
          pulse.className = "cn-pulse-dot";
          const phaseTxt = document.createElement("span");
          phaseTxt.className = "cn-live-phase";
          phaseTxt.textContent = node.phase === "proposing"
            ? "Designing upgrade…"
            : node.status === "queued"
            ? "Starting cloud GPU…"
            : `Running on ${node.gpu_name || "GPU"}…`;
          metricRow.append(pulse, phaseTxt);
        } else if (typeof node.metric === "number") {
          const score = document.createElement("strong");
          score.className = "cn-score mono";
          score.textContent = formatMetric(node.metric, node.metric_name || metricName);
          metricRow.appendChild(score);
          if (node.kind !== "baseline" && typeof baseVal === "number") {
            const delta = formatDelta(baseVal, node.metric, node.metric_name || metricName);
            if (delta) {
              const dEl = document.createElement("span");
              const good = node.direction === "lower" ? node.metric < baseVal : node.metric > baseVal;
              dEl.className = `cn-delta mono ${good ? "good" : "flat"}`;
              dEl.textContent = delta;
              metricRow.appendChild(dEl);
            }
          }
        } else if (node.is_preview) {
          const score = document.createElement("strong");
          score.className = "cn-score-preview";
          score.textContent = node.preview_metric || "Ready";
          metricRow.appendChild(score);
        } else {
          const score = document.createElement("span");
          score.className = "cn-score-empty";
          score.textContent = node.status === "failed" ? "Auto-recovered" : "—";
          metricRow.appendChild(score);
        }

        const summary = document.createElement("p");
        summary.className = "cn-summary";
        summary.textContent = node.plain_summary || node.hypothesis || "";

        const tagsRow = document.createElement("div");
        tagsRow.className = "cn-tags";
        const tags = Array.isArray(node.change_tags) ? node.change_tags.slice(0, 3) : [];
        for (const t of tags) {
          const tag = document.createElement("span");
          tag.className = `cn-tag ${t === "Steered" ? "tag-steered" : ""}`;
          tag.textContent = t === "Steered" ? "✦ Steered" : t;
          tagsRow.appendChild(tag);
        }
        if (typeof node.gpu_seconds === "number" && node.gpu_seconds > 0) {
          const sec = document.createElement("span");
          sec.className = "cn-gpu-sec mono";
          sec.textContent = `${node.gpu_seconds.toFixed(1)}s`;
          tagsRow.appendChild(sec);
        }

        card.append(head, metricRow, summary, tagsRow);

        if (!readOnly && node.can_branch && onQuickBranch) {
          const branchBtn = document.createElement("button");
          branchBtn.type = "button";
          branchBtn.className = "cn-quick-branch";
          branchBtn.textContent = "+ Branch";
          branchBtn.title = "Branch a new evolution path from this node";
          branchBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            selectNode(node.node_id, { focusBranch: true });
            onQuickBranch(node);
          });
          card.appendChild(branchBtn);
        }

        const activate = () => selectNode(node.node_id);
        card.addEventListener("click", activate);
        card.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            activate();
          }
        });

        nodesLayer.appendChild(card);
      }
    }

    function selectNode(nodeId, meta = {}) {
      view.selectedNodeId = nodeId;
      nodesLayer.querySelectorAll(".canvas-node").forEach((el) => {
        el.classList.toggle("selected", el.dataset.nodeId === nodeId);
      });
      if (view.currentData && onSelectNode) {
        const found = (view.currentData.nodes || []).find((n) => n.node_id === nodeId);
        if (found) onSelectNode(found, meta);
      }
    }

    function render(canvasData, { preserveSelection = true } = {}) {
      if (!canvasData || !Array.isArray(canvasData.nodes) || !canvasData.nodes.length) return;
      const isNewCanvas = view.lastCanvasId !== canvasData.canvas_id;
      const nodeCountChanged = view.lastNodeCount !== canvasData.nodes.length;
      view.currentData = canvasData;
      view.lastCanvasId = canvasData.canvas_id;
      view.lastNodeCount = canvasData.nodes.length;

      // Update HUD status
      if (canvasData.any_running) {
        statusPill.className = "canvas-status-pill live-running";
        statusPill.textContent = "Live Evolving on Cloud GPU…";
      } else if (canvasData.champion_node_id && typeof canvasData.champion_metric === "number") {
        statusPill.className = "canvas-status-pill live-done";
        statusPill.textContent = `Champion: ${formatMetric(canvasData.champion_metric, canvasData.metric_name)}`;
      } else {
        statusPill.className = "canvas-status-pill";
        statusPill.textContent = "Canvas Ready";
      }

      const bits = [];
      if (canvasData.branch_count > 1) bits.push(`${canvasData.branch_count} branches`);
      if (canvasData.total_gpu_seconds > 0) bits.push(`${canvasData.total_gpu_seconds}s GPU`);
      if (canvasData.total_spent_microusd > 0) bits.push(usd(canvasData.total_spent_microusd));
      metaPill.textContent = bits.join(" · ");
      metaPill.hidden = bits.length === 0;

      // Auto-select meaningful node when none selected or canvas switched
      const stillExists = preserveSelection && view.selectedNodeId && canvasData.nodes.some((n) => n.node_id === view.selectedNodeId);
      if (!stillExists) {
        const active = canvasData.nodes.find((n) => n.kind === "active");
        const champ = canvasData.nodes.find((n) => n.node_id === canvasData.champion_node_id);
        const last = canvasData.nodes[canvasData.nodes.length - 1];
        view.selectedNodeId = (active || champ || last).node_id;
      }

      view.layout = computeLayout(canvasData.nodes, canvasData.edges || []);
      drawEdges(canvasData.edges || [], view.layout.pos);
      renderNodes(canvasData, view.layout.pos);

      if (isNewCanvas) {
        view.userInteracted = false;
        requestAnimationFrame(() => fit(true));
      } else if (nodeCountChanged && !view.userInteracted) {
        requestAnimationFrame(() => fit(false));
      }

      const selected = canvasData.nodes.find((n) => n.node_id === view.selectedNodeId);
      if (selected && onSelectNode) {
        onSelectNode(selected, { silent: true });
      }
    }

    function renderPreview(template) {
      const m = template || { name: "Self-Improving AI", loop: "selfplay-sft", blurb: "Press Run to start live GPU evolution.", proof_badge: "Auto-evolve" };
      const isPrompt = m.loop === "prompt";
      const previewData = {
        canvas_id: `preview:${m.id || "default"}`,
        loop: m.loop,
        metric_name: m.loop === "autoresearch" ? "val_loss" : m.loop === "kernel-evolve" ? "speedup" : "holdout_accuracy",
        direction: m.loop === "autoresearch" ? "lower" : "higher",
        any_running: false,
        branch_count: 1,
        total_gpu_seconds: 0,
        total_spent_microusd: 0,
        champion_node_id: null,
        nodes: [
          {
            node_id: "preview:0",
            trial_id: 0,
            kind: "baseline",
            status: "baseline",
            label: "Start",
            is_preview: true,
            preview_metric: isPrompt ? "Starting Prompt" : "Starting Model",
            plain_summary: m.blurb || "Baseline measured automatically on untouched test cases.",
            change_tags: [m.tag || (isPrompt ? "Instant" : "Cloud GPU")],
            can_branch: false,
          },
          {
            node_id: "preview:1",
            trial_id: 1,
            kind: "trial",
            status: "kept",
            label: "Round 1 → N",
            is_preview: true,
            preview_metric: m.proof_badge || "Verified Gain",
            plain_summary: "AI mutates, tests on unseen data, keeps winners & lets you steer or branch any node.",
            change_tags: ["Live Evolution", "Click to Branch"],
            can_branch: false,
          },
        ],
        edges: [
          { from: "preview:0", to: "preview:1", kind: "active", on_champion_path: false },
        ],
      };
      view.lastCanvasId = null;
      view.selectedNodeId = "preview:0";
      view.currentData = previewData;
      statusPill.className = "canvas-status-pill";
      statusPill.textContent = "Ready — Press Run to watch live";
      metaPill.textContent = `${m.est_time || "~25s"} · ${m.est_cost || "~$0.02"}`;
      metaPill.hidden = false;
      view.layout = computeLayout(previewData.nodes, previewData.edges);
      drawEdges(previewData.edges, view.layout.pos);
      renderNodes(previewData, view.layout.pos);
      view.userInteracted = false;
      requestAnimationFrame(() => fit(true));
    }

    return {
      render,
      renderPreview,
      selectNode,
      fit: () => {
        view.userInteracted = false;
        fit(true);
      },
      getSelectedNodeId: () => view.selectedNodeId,
    };
  }

  window.RSICanvas = { createCanvas, formatMetric, formatDelta };
})();
