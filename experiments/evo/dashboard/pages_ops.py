"""Ops domain page module (`Ops` — Optimization Operators, Dual Evolution Curves, ga_natural Ecology & Convergence Audit)."""

from __future__ import annotations


def get_ops_page_css() -> str:
    return r"""
  /* Ops Domain: 5-Operator Spec Grid */
  .op-spec-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin-top: 4px;
  }
  @media (max-width: 1220px) {
    .op-spec-grid { grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
  }
  .op-card {
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 7px;
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 11px 9px;
    transition: border-color 0.14s ease, background 0.14s ease;
  }
  .op-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: transparent;
  }
  .op-card.op-active {
    background: var(--accent-soft);
    border-color: var(--border-strong);
  }
  .op-card.op-active::before {
    background: var(--accent);
  }
  .op-head {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .op-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .op-id {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--fg);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .op-state {
    display: inline-flex;
    align-items: center;
    font-size: 10.5px;
    color: var(--muted);
    white-space: nowrap;
    flex-shrink: 0;
  }
  .op-state .dot-status { width: 6px; height: 6px; margin-right: 4px; }
  .op-card.op-active .op-state { color: var(--accent); font-weight: 600; }
  .op-sub {
    font-size: 11px;
    font-weight: 500;
    color: var(--fg-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .op-params {
    font-size: 10.5px;
    color: var(--muted);
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 2px 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .op-mech {
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding-top: 2px;
    border-top: 1px solid var(--border);
  }
  .op-mech-row {
    display: flex;
    align-items: baseline;
    gap: 5px;
    font-size: 11px;
    line-height: 1.38;
    min-width: 0;
  }
  .op-mech-k {
    color: var(--muted);
    font-size: 10px;
    font-weight: 600;
    flex-shrink: 0;
  }
  .op-mech-v {
    color: var(--fg-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Ops Curves Toolbar, Callouts & Legend */
  .ops-title-wrap {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }
  .ops-title-ico {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--accent);
    flex-shrink: 0;
  }
  .ops-ctl-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 7px 10px;
    border-radius: 8px;
    background: var(--bg-soft);
    border: 1px solid var(--border);
  }
  .ops-ctl-lbl {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    color: var(--fg-secondary);
  }
  .ops-ctl-lbl select {
    height: 26px;
    font-size: 11.5px;
    background: var(--bg-card);
  }
  .ops-callout-warn {
    border-left-color: var(--warn);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .ops-leg-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
  }
  #opsCurveLegend.legend-scroll {
    margin-top: 6px;
    padding-top: 0;
    border-top: none;
  }
  .leg-item.leg-primary {
    font-weight: 600;
    box-shadow: inset 2px 0 0 var(--accent);
  }
  .leg-item.leg-muted {
    opacity: 0.56;
  }

  /* ga_natural Fold & 5-Column Meta Cards */
  .card.ops-card-compact { padding: 9px 14px; }
  .gn-fold { width: 100%; }
  .gn-summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    cursor: pointer;
    list-style: none;
    user-select: none;
  }
  .gn-summary::-webkit-details-marker { display: none; }
  .gn-sum-left {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    min-width: 0;
    flex-wrap: wrap;
  }
  .gn-sum-right {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .gn-chip {
    display: inline-flex;
    align-items: center;
    font-size: 10.5px;
    color: var(--muted);
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 1px 8px;
  }
  .ops-chev {
    color: var(--muted);
    transition: transform 0.16s ease;
  }
  .gn-fold[open] .ops-chev {
    transform: rotate(180deg);
  }
  .gn-stats {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .gn-stat {
    display: inline-flex;
    align-items: baseline;
    gap: 5px;
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
  }
  .meta-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 9px;
    margin: 4px 0 10px;
  }
  @media (max-width: 1080px) {
    .meta-grid { grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); }
  }
  .meta-card {
    position: relative;
    overflow: hidden;
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px 8px;
  }
  .meta-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--meta-stripe, var(--accent));
    opacity: 0.85;
  }
  .meta-val {
    font-size: 15px;
    font-weight: 700;
    color: var(--fg);
    margin: 3px 0 2px;
  }

  /* Trend Audit Status Dots & Neutral Drift Micro-Capsules */
  .ops-st {
    display: inline-flex;
    align-items: center;
    white-space: nowrap;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--fg);
  }
  .ops-st.is-muted { color: var(--muted); }
  .drift-list {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    align-items: center;
  }
  .drift-pill {
    display: inline-flex;
    align-items: baseline;
    gap: 4px;
    padding: 1px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--bg-soft);
    font-size: 11px;
    line-height: 1.4;
    white-space: nowrap;
  }
  .drift-name { font-weight: 600; color: var(--fg); }
  .drift-vals { color: var(--fg-secondary); }
  .drift-rho { color: var(--muted); font-size: 10.5px; }
"""


def get_ops_page_html() -> str:
    return r"""
  <!-- Page 2: Optimization Operator Domain -->
  <section id="page-ops" class="panel-hidden">
    <div class="card" id="opsSpecCard" style="margin-bottom:12px;"></div>
    <div class="card" id="opsCurvesCard" style="margin-bottom:12px;"></div>
    <div class="card" id="opsGaNaturalCard" style="margin-bottom:12px;"></div>
    <div class="card" id="opsTrendCard"></div>
  </section>
"""


def get_ops_page_js() -> str:
    return r"""
const OPS_SVG = {
  ops: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12.5h12"/><path d="M2.5 10.5l3.2-3.5 2.6 2 5.2-6"/><path d="M11 3h2.5v2.5"/></svg>',
  curves: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 2.5v11h12"/><path d="M4 11c1.7-3.8 3.3-5.4 5.1-5.4 1.5 0 2.5 1.3 4.4-2.6"/></svg>',
  torus: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="5.5"/><circle cx="8" cy="8" r="2"/><path d="M8 2.5v1.6M8 11.9v1.6M2.5 8h1.6M11.9 8h1.6"/></svg>',
  trend: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 13h11"/><path d="M3.5 9.5l3-3 2.5 1.8 3.5-4.8"/><circle cx="6.5" cy="6.5" r="1"/><circle cx="9" cy="8.3" r="1"/><circle cx="12.5" cy="3.5" r="1"/></svg>',
  chevron: '<svg class="ops-chev" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>',
};

function ensureOpsState() {
  if (!state.opsFocusMode) state.opsFocusMode = "top8";
}

function renderOpsPage() {
  ensureOpsState();
  const arms = filteredArms();
  const sel = getSelectedArm(false);
  renderOpsSpecCard(sel, arms);
  renderOpsCurvesCard(sel, arms);
  renderOpsGaNaturalCard(sel, arms);
  renderOpsTrendCard(sel, arms);
}

function renderOpsSpecCard(sel, arms) {
  const el = document.getElementById("opsSpecCard");
  if (!el) return;
  const opCat = (DATA.catalogs && DATA.catalogs.ops) || {};
  const activeOps = new Set(arms.map(a => a.op_id));
  const selOp = sel ? sel.op_id : "";
  const opKeys = ["meta4i_v3", "ga_natural", "textbook_ga", "shade_speciated", "es_nes"];
  for (const ok of Object.keys(opCat)) {
    if (!opKeys.includes(ok)) opKeys.push(ok);
  }

  const stripPrefix = (name, key) => {
    const s = String(name || key);
    const pfx = key + " · ";
    return s.startsWith(pfx) ? s.slice(pfx.length) : s;
  };

  el.innerHTML = `
    <div class="card-hdr">
      <div class="ops-title-wrap">
        <span class="ops-title-ico">${OPS_SVG.ops}</span>
        <span class="card-title">Ops 优化算子规格与黑盒对比</span>
        <span class="card-sub">焦点臂算子 <span class="mono">${escHtml(selOp || "—")}</span> · 零脑索引先验黑盒演化器</span>
      </div>
      <div class="mono muted" style="font-size:11px;">筛选覆盖: ${Array.from(activeOps).map(escHtml).join(" · ") || "—"}</div>
    </div>
    <div class="op-spec-grid">${opKeys.map(ok => {
      const sp = opCat[ok] || { op_id: ok, display_name: ok, category: "optimizer" };
      const isCur = ok === selOp;
      const isInSlice = activeOps.has(ok);
      const dotCls = isCur ? "dot-accent" : (isInSlice ? "dot-good" : "dot-muted");
      const stTxt = isCur ? "焦点臂在用" : (isInSlice ? "筛选集包含" : "对照可用");
      const subName = stripPrefix(sp.display_name || ok, ok);
      const selSummary = sp.selection || sp.category || "—";
      const varSummary = sp.variation || sp.description || "—";
      return `<div class="op-card ${isCur ? "op-active" : ""}">
        <div class="op-head">
          <div class="op-title-row">
            <strong class="mono op-id">${escHtml(ok)}</strong>
            <span class="op-state"><span class="dot-status ${dotCls}"></span>${stTxt}</span>
          </div>
          <div class="op-sub" title="${escHtml(subName)}">${escHtml(subName)}</div>
        </div>
        <div class="op-params mono">canon=${sp.supports_canonicalize ? "Y" : "N"} · resume=${sp.supports_resume ? "Y" : "N"} · pop=${sp.default_n_pop || 192}</div>
        <div class="op-mech">
          <div class="op-mech-row" title="${escHtml(selSummary)}"><span class="op-mech-k">选择</span><span class="op-mech-v">${escHtml(selSummary)}</span></div>
          <div class="op-mech-row" title="${escHtml(varSummary)}"><span class="op-mech-k">变异</span><span class="op-mech-v">${escHtml(varSummary)}</span></div>
        </div>
      </div>`;
    }).join("")}</div>`;
}

function buildCombinedCurveCatalog(arms) {
  const seen = new Map();
  for (const a of arms) {
    const v = verObj(a);
    const cat = (v && v.curve_catalog) || [];
    for (const item of cat) {
      if (!seen.has(item.key)) seen.set(item.key, item);
    }
    const ser = (a.curves && a.curves.series) || {};
    for (const sk of Object.keys(ser)) {
      if (!seen.has(sk) && ser[sk] && ser[sk].length) {
        seen.set(sk, { key: sk, label: sk, category: sk.startsWith("meta_") ? "meta" : "param" });
      }
    }
  }
  return Array.from(seen.values());
}

function pickDefaultOpsParam(catalog) {
  if (!catalog || !catalog.length) return "pop_abs_max";
  const pref = ["exc_eta_w", "exc_lam_u", "exc_sigma_w0", "gamma_d", "d_ticks", "sigma_w0", "meta_p_mut", "pop_abs_max"];
  const keys = new Set(catalog.map(c => c.key));
  for (const p of pref) { if (keys.has(p)) return p; }
  const firstParam = catalog.find(c => c.category !== "evo");
  return firstParam ? firstParam.key : catalog[0].key;
}

function computeOpsTopKeys(curveArms, limit = 8) {
  const vo = DATA.version_order || [];
  const ranked = curveArms.slice().sort((a, b) => {
    const ra = Number.isFinite(a.rank) ? a.rank : 9999;
    const rb = Number.isFinite(b.rank) ? b.rank : 9999;
    if (ra !== rb) return ra - rb;
    const va = vo.indexOf(a.version);
    const vb = vo.indexOf(b.version);
    if (va !== vb) return vb - va;
    const ba = (verObj(a) && verObj(a).spec.random_baseline) || 0;
    const bb = (verObj(b) && verObj(b).spec.random_baseline) || 0;
    return (b.primary_score - bb) - (a.primary_score - ba);
  });
  return new Set(ranked.slice(0, limit).map(armKey));
}

function resolveOpsFocusState(curveArms, vis, sel) {
  ensureOpsState();
  const selK = sel ? armKey(sel) : "";
  const selVis = Boolean(selK) && vis.some(a => armKey(a) === selK);
  const top8Set = computeOpsTopKeys(vis.length ? vis : curveArms, 8);
  const mode = state.opsFocusMode;

  let focusKeys = new Set();
  if (mode === "all") {
    focusKeys = new Set(vis.map(armKey));
  } else if (mode === "focus") {
    if (selVis) focusKeys.add(selK);
  } else {
    focusKeys = new Set(top8Set);
    if (selVis) focusKeys.add(selK);
  }
  return { mode, selK, selVis, focusKeys };
}

function syncOpsFocusUi(curveArms, vis, focusInfo) {
  const segEl = document.getElementById("opsFocusSeg");
  if (segEl) {
    segEl.querySelectorAll("button[data-ops-focus]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.opsFocus === focusInfo.mode);
    });
  }

  const statEl = document.getElementById("opsCurveStatusText");
  if (statEl) {
    const nVis = vis.length, nAll = curveArms.length, nFoc = focusInfo.focusKeys.size;
    const nMuted = Math.max(0, nVis - nFoc);
    if (!nVis) {
      statEl.textContent = `已隐藏全部 (0/${nAll} 臂)`;
    } else if (focusInfo.mode === "all" || nMuted === 0) {
      statEl.textContent = `显 ${nVis}/${nAll} · 聚焦高亮 ${nFoc} 臂`;
    } else if (focusInfo.mode === "focus") {
      statEl.textContent = `显 ${nVis}/${nAll} · 仅焦点高亮${focusInfo.selVis ? " (1)" : " (焦点未显示)"} · ${nMuted} 臂退隐 12%`;
    } else {
      statEl.textContent = `显 ${nVis}/${nAll} · 聚焦 Top-8+焦点 (${nFoc}) · ${nMuted} 臂退隐 12%`;
    }
  }

  const legStatsEl = document.getElementById("opsLegendStats");
  if (legStatsEl) {
    legStatsEl.textContent = `活跃聚焦 ${focusInfo.focusKeys.size} / 可见 ${vis.length} / 总 ${curveArms.length}`;
  }

  const legEl = document.getElementById("opsCurveLegend");
  if (legEl) {
    legEl.querySelectorAll("button.leg-item[data-arm-key]").forEach(btn => {
      const k = btn.dataset.armKey;
      const off = state.hiddenArmKeys.has(k);
      const isPrimary = !off && k === focusInfo.selK;
      const isFocused = !off && focusInfo.focusKeys.has(k);
      const isMuted = !off && focusInfo.mode !== "all" && !isFocused;
      btn.classList.toggle("off", off);
      btn.classList.toggle("active-focus", isFocused && (focusInfo.mode !== "all" || isPrimary));
      btn.classList.toggle("leg-primary", isPrimary);
      btn.classList.toggle("leg-muted", isMuted);
    });
  }
}

function renderOpsCurvesCard(sel, arms) {
  const el = document.getElementById("opsCurvesCard");
  if (!el) return;
  ensureOpsState();

  const prevLeg = document.getElementById("opsCurveLegend");
  const prevLegScroll = prevLeg ? prevLeg.scrollTop : 0;

  const curveArms = arms.filter(a => a.curves && a.curves.series && Object.keys(a.curves.series).length > 0);
  if (!curveArms.length) {
    el.innerHTML = `
      <div class="card-hdr">
        <div class="ops-title-wrap">
          <span class="ops-title-ico">${OPS_SVG.curves}</span>
          <span class="card-title">双联动演化曲线</span>
          <span class="card-sub">适应度 × 进化物理参数</span>
        </div>
      </div>
      <div class="callout-subtle">当前筛选臂未包含逐代演化轨迹（可能正在使用轻量冻结汇总 <code>celltype_v0_v5_unified_summary.json</code> 回退源）。</div>`;
    return;
  }

  const avail = buildCombinedCurveCatalog(curveArms);
  if (!avail.some(c => c.key === state.paramMetric)) state.paramMetric = pickDefaultOpsParam(avail);

  const catOrder = [["param", "物理与接线参数"], ["meta", "ga_natural 元基因"], ["fplast", "局部可塑性"], ["anatomy", "神经解剖统计"], ["evo", "演化过程指标"]];
  const byCat = new Map(catOrder.map(([k]) => [k, []]));
  for (const c of avail) {
    const b = byCat.has(c.category) ? c.category : "param";
    byCat.get(b).push(c);
  }
  const paramOptions = catOrder.map(([ck, clbl]) => {
    const items = byCat.get(ck) || [];
    if (!items.length) return "";
    return `<optgroup label="${clbl}">${items.map(c => `<option value="${escHtml(c.key)}" ${c.key===state.paramMetric?"selected":""}>${escHtml(c.label)}</option>`).join("")}</optgroup>`;
  }).join("");

  const nVers = new Set(curveArms.map(a => a.version)).size;
  const multiVer = nVers > 1;

  el.innerHTML = `
    <div class="card-hdr">
      <div class="ops-title-wrap">
        <span class="ops-title-ico">${OPS_SVG.curves}</span>
        <span class="card-title">双联动演化曲线</span>
        <span class="card-sub">适应度轨迹 × 进化物理 / 元参数</span>
      </div>
      <div class="ctl-grp">
        <div class="seg-group" id="opsFocusSeg" role="group" aria-label="曲线聚焦模式">
          <button type="button" class="seg-btn sm ${state.opsFocusMode==="top8"?"active":""}" data-ops-focus="top8">聚焦 Top-8</button>
          <button type="button" class="seg-btn sm ${state.opsFocusMode==="all"?"active":""}" data-ops-focus="all">全量高亮</button>
          <button type="button" class="seg-btn sm ${state.opsFocusMode==="focus"?"active":""}" data-ops-focus="focus">仅焦点</button>
        </div>
        <div class="ctl-grp" style="gap:5px;">
          <button type="button" class="btn sm" id="opsTop6Btn">仅显 Top-6</button>
          <button type="button" class="btn sm" id="opsShowAllBtn">全显筛选臂</button>
          <button type="button" class="btn sm" id="opsHideAllBtn">全隐藏</button>
        </div>
      </div>
    </div>
    <div class="ops-ctl-bar">
      <div class="ctl-grp">
        <label class="ops-ctl-lbl">适应度:
          <select id="opsFitSel">
            <option value="elite_ema" ${state.fitMetric==="elite_ema"?"selected":""}>精英验证分 elite_ema</option>
            <option value="mean_score" ${state.fitMetric==="mean_score"?"selected":""}>种群均分 mean_score</option>
            <option value="best_cur" ${state.fitMetric==="best_cur"?"selected":""}>单代最高 best_cur</option>
            <option value="dyn_dev_trace" ${state.fitMetric==="dyn_dev_trace"?"selected":""}>逐代精英验证迹 dyn_dev_trace</option>
          </select>
        </label>
        <label class="ops-ctl-lbl">口径:
          <select id="opsFitNormSel">
            <option value="raw" ${state.fitNormMode==="raw"?"selected":""}>原始训练分</option>
            <option value="gain" ${state.fitNormMode==="gain"?"selected":""}>相对随机基线增益 Δ</option>
          </select>
        </label>
        <label class="ops-ctl-lbl">物理/元参数:
          <select id="opsParamSel">${paramOptions}</select>
        </label>
        <label class="ops-ctl-lbl">尺度:
          <select id="opsParamScaleSel">
            <option value="linear" ${state.paramScale==="linear"?"selected":""}>线性</option>
            <option value="symlog" ${state.paramScale==="symlog"?"selected":""}>symlog</option>
          </select>
        </label>
        <label class="ops-ctl-lbl">平滑:
          <select id="opsSmoothSel">
            <option value="1" ${state.smooth===1?"selected":""}>1x</option>
            <option value="3" ${state.smooth===3?"selected":""}>3x</option>
            <option value="5" ${state.smooth===5?"selected":""}>5x</option>
          </select>
        </label>
      </div>
      <span class="mono muted" id="opsCurveStatusText" style="font-size:11px;"></span>
    </div>
    ${multiVer ? `<div class="callout-subtle" style="margin-top:8px;">跨版本对比提示：当前筛选覆盖 ${nVers} 个版本，建议切换「相对随机基线增益 Δ」或使用「聚焦 Top-8」观察各代冠军走势（未高亮臂自动退隐为 12% 背景线）。</div>` : ""}
    <div class="callout-subtle ops-callout-warn" id="opsParamOutlierCallout" style="display:none;margin-top:6px;"></div>
    <div class="chart-box">
      <canvas id="cvOpsFit" class="plot" style="height:260px;"></canvas>
      <div id="tipOpsFit" class="tooltip"></div>
    </div>
    <div class="chart-box">
      <canvas id="cvOpsParam" class="plot" style="height:250px;"></canvas>
      <div id="tipOpsParam" class="tooltip"></div>
    </div>
    <div class="ops-leg-hdr">
      <span class="muted" style="font-size:11px;">曲线图例（单击显隐 · 双击独显 · 高亮项为活跃聚焦臂）</span>
      <span class="mono muted" id="opsLegendStats" style="font-size:10.5px;"></span>
    </div>
    <div class="legend-scroll" id="opsCurveLegend"></div>`;

  document.getElementById("opsFitSel").onchange = e => { state.fitMetric = e.target.value; drawOpsCanvases(); };
  document.getElementById("opsFitNormSel").onchange = e => { state.fitNormMode = e.target.value; drawOpsCanvases(); };
  document.getElementById("opsParamSel").onchange = e => { state.paramMetric = e.target.value; drawOpsCanvases(); };
  document.getElementById("opsParamScaleSel").onchange = e => { state.paramScale = e.target.value; drawOpsCanvases(); };
  document.getElementById("opsSmoothSel").onchange = e => { state.smooth = parseInt(e.target.value, 10) || 1; drawOpsCanvases(); };

  document.querySelectorAll("#opsFocusSeg button[data-ops-focus]").forEach(btn => {
    btn.onclick = () => {
      state.opsFocusMode = btn.dataset.opsFocus;
      drawOpsCanvases(-1);
    };
  });

  document.getElementById("opsTop6Btn").onclick = () => {
    const keep = computeOpsTopKeys(curveArms, 6);
    state.hiddenArmKeys = new Set(allArmsFlat().map(armKey).filter(k => !keep.has(k)));
    if (state.opsFocusMode === "focus") state.opsFocusMode = "top8";
    renderOpsCurvesCard(sel, arms);
  };
  document.getElementById("opsShowAllBtn").onclick = () => {
    state.hiddenArmKeys.clear();
    renderOpsCurvesCard(sel, arms);
  };
  document.getElementById("opsHideAllBtn").onclick = () => {
    state.hiddenArmKeys = new Set(allArmsFlat().map(armKey));
    renderOpsCurvesCard(sel, arms);
  };

  const legEl = document.getElementById("opsCurveLegend");
  curveArms.forEach((a, idx) => {
    const k = armKey(a);
    const color = PALETTE[idx % PALETTE.length];
    const sp = verObj(a).spec;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "leg-item";
    btn.dataset.armKey = k;
    btn.title = "单击显隐 / 双击独显";
    btn.innerHTML = `<span class="leg-swatch" style="background:${color};"></span><span class="mono">[${a.version.toUpperCase()}] #${a.rank} ${escHtml(a.short_label)}</span><span class="mono muted">${fmtScore(a.primary_score, sp.score_format)}</span>`;
    btn.onclick = () => {
      if (state.hiddenArmKeys.has(k)) state.hiddenArmKeys.delete(k); else state.hiddenArmKeys.add(k);
      renderOpsCurvesCard(sel, arms);
    };
    btn.ondblclick = () => {
      const visNow = curveArms.filter(x => !state.hiddenArmKeys.has(armKey(x)));
      if (visNow.length === 1 && armKey(visNow[0]) === k) state.hiddenArmKeys.clear();
      else state.hiddenArmKeys = new Set(allArmsFlat().map(armKey).filter(id => id !== k));
      renderOpsCurvesCard(sel, arms);
    };
    legEl.appendChild(btn);
  });
  legEl.scrollTop = prevLegScroll;
  drawOpsCanvases(-1);
}

function drawOpsCanvases(hoverFrac = -1) {
  const cvFit = document.getElementById("cvOpsFit"), tipFit = document.getElementById("tipOpsFit");
  const cvParam = document.getElementById("cvOpsParam"), tipParam = document.getElementById("tipOpsParam");
  if (!cvFit || !cvParam) return;
  const curveArms = filteredArms().filter(a => a.curves && a.curves.series && Object.keys(a.curves.series).length > 0);
  const vis = curveArms.filter(a => !state.hiddenArmKeys.has(armKey(a)));
  const sel = getSelectedArm(false);
  const focusInfo = resolveOpsFocusState(curveArms, vis, sel);
  syncOpsFocusUi(curveArms, vis, focusInfo);

  const kSmooth = state.smooth;
  const fitSpecs = [], paramSpecs = [];
  let maxGen = 0;
  let refBase = null;
  const baselinesSeen = new Set();
  let maxParamAbs = 0;

  vis.forEach((a, idx) => {
    const k = armKey(a);
    const origIdx = curveArms.findIndex(x => armKey(x) === k);
    const color = PALETTE[(origIdx >= 0 ? origIdx : idx) % PALETTE.length];
    const vSp = verObj(a).spec;
    baselinesSeen.add(vSp.evo_score_baseline);
    const baseOff = state.fitNormMode === "gain" ? vSp.evo_score_baseline : 0.0;
    const dash = a.plast === "hand" && vSp.has_fplast ? [5, 3] : [];
    const width = k === focusInfo.selK ? 2.6 : (a.rank <= 3 ? 1.9 : 1.5);
    const focused = focusInfo.focusKeys.has(k);
    const gens = a.curves.gens || [];
    if (gens.length) maxGen = Math.max(maxGen, gens[gens.length - 1]);

    if (state.fitMetric === "dyn_dev_trace") {
      const raw = a.curves.series.dyn_dev_trace || [];
      if (raw.length) {
        const yAdj = raw.map(v => v - baseOff);
        fitSpecs.push({ key: k, label: `[${a.version.toUpperCase()}] #${a.rank} ${a.short_label}`, color, dash, width, focused, x: yAdj.map((_, i) => i), y: smoothArr(yAdj, kSmooth), rawY: yAdj });
      }
    } else {
      const raw = a.curves.series[state.fitMetric] || [];
      if (raw.length && gens.length === raw.length) {
        const yAdj = raw.map(v => v - baseOff);
        fitSpecs.push({ key: k, label: `[${a.version.toUpperCase()}] #${a.rank} ${a.short_label}`, color, dash, width, focused, x: gens, y: smoothArr(yAdj, kSmooth), rawY: yAdj });
      }
    }
    const pRaw = a.curves.series[state.paramMetric] || [];
    if (pRaw.length && gens.length === pRaw.length) {
      for (let i = 0; i < pRaw.length; i++) {
        const av = Math.abs(pRaw[i]);
        if (Number.isFinite(av) && av > maxParamAbs) maxParamAbs = av;
      }
      paramSpecs.push({ key: k, label: `[${a.version.toUpperCase()}] #${a.rank} ${a.short_label}`, color, dash, width, focused, x: gens, y: smoothArr(pRaw, kSmooth), rawY: pRaw });
    }
  });

  const outlierEl = document.getElementById("opsParamOutlierCallout");
  if (outlierEl) {
    if (state.paramScale === "linear" && maxParamAbs >= 1e5 && paramSpecs.length) {
      outlierEl.style.display = "flex";
      outlierEl.innerHTML =
        `<span>参数 <code class="mono">${escHtml(state.paramMetric)}</code> 存在量级达 <strong class="mono">${fmtNum(maxParamAbs)}</strong>（≥ 1e5）的离群值，线性刻度会压扁常规臂走势，建议切换为 <code>symlog</code> 尺度。</span>` +
        `<button type="button" class="btn sm" id="opsSwitchSymlogBtn">切换至 symlog</button>`;
      const swBtn = document.getElementById("opsSwitchSymlogBtn");
      if (swBtn) {
        swBtn.onclick = () => {
          state.paramScale = "symlog";
          const scSel = document.getElementById("opsParamScaleSel");
          if (scSel) scSel.value = "symlog";
          drawOpsCanvases(-1);
        };
      }
    } else {
      outlierEl.style.display = "none";
      outlierEl.innerHTML = "";
    }
  }

  if (state.fitNormMode === "gain") refBase = 0.0;
  else if (baselinesSeen.size === 1) refBase = Array.from(baselinesSeen)[0];

  const mutedCtx = focusInfo.mode !== "all";
  drawMultiLineChart(cvFit, tipFit, fitSpecs, {
    title: `适应度演化轨迹 · ${state.fitMetric} (${state.fitNormMode === "gain" ? "相对随机基线增益 Δ" : "训练回报口径"})`,
    refVal: refBase,
    refLabel: refBase !== null ? `随机基线 (${refBase})` : "",
    bands: maxGen > 0 ? [{ x0: maxGen * 0.5, x1: maxGen, color: "rgba(91, 156, 246, 0.04)" }] : [],
    vlines: maxGen > 0 ? [{ x: maxGen * 0.5, label: "趋势审查半程线" }] : [],
    xPrefix: "gen ",
    focusKey: focusInfo.selK,
    focusKeys: focusInfo.focusKeys,
    mutedContext: mutedCtx,
    muteAlpha: 0.12,
    hoverFrac,
    onHover: frac => drawOpsCanvases(frac),
  });
  drawMultiLineChart(cvParam, tipParam, paramSpecs, {
    title: `物理 / 元基因参数演化曲线 · ${state.paramMetric}`,
    yScale: state.paramScale,
    bands: maxGen > 0 ? [{ x0: maxGen * 0.5, x1: maxGen, color: "rgba(91, 156, 246, 0.04)" }] : [],
    xPrefix: "gen ",
    focusKey: focusInfo.selK,
    focusKeys: focusInfo.focusKeys,
    mutedContext: mutedCtx,
    muteAlpha: 0.12,
    hoverFrac,
    onHover: frac => drawOpsCanvases(frac),
  });
}

function renderOpsGaNaturalCard(sel, arms) {
  const el = document.getElementById("opsGaNaturalCard");
  if (!el) return;
  const gaArms = arms.filter(a => a.ops_data && a.ops_data.ga_natural && a.ops_data.ga_natural.has_meta_genes);
  if (!gaArms.length) {
    el.classList.add("ops-card-compact");
    el.innerHTML = `
      <details class="gn-fold">
        <summary class="gn-summary">
          <span class="gn-sum-left">
            <span class="ops-title-ico">${OPS_SVG.torus}</span>
            <span class="card-title">ga_natural 自然空间进化生态</span>
            <span class="gn-chip mono">历史 meta4i_v3 · 无元基因日志</span>
          </span>
          <span class="gn-sum-right">
            <span class="muted" style="font-size:11px;">V5.1 启用 · 展开说明</span>
            ${OPS_SVG.chevron}
          </span>
        </summary>
        <div class="callout-subtle" style="margin-top:8px;">
          当前筛选版本采用 4 岛周期迁移 + BLX-0.30 外环 <code>meta4i_v3</code>，不含可遗传分布元基因与衰老死亡日志。切换至 <code>V5.1</code> 或 <code>op_id = ga_natural</code> 运行目录时，此处将自动展示 <code>8×24</code> 环面网格拓扑、5 维对数元基因 (<code>l_geo, l_gen, p_mut, sigma_mut, nu_tail</code>) 均值/离散度演化及 Weibull 衰老统计 (<code>mean_age / mortality_cnt / child_win_cnt</code>)。
        </div>
      </details>`;
    return;
  }

  el.classList.remove("ops-card-compact");
  const target = (sel && sel.ops_data && sel.ops_data.ga_natural && sel.ops_data.ga_natural.has_meta_genes) ? sel : gaArms[0];
  const gn = target.ops_data.ga_natural;
  const mm = gn.final_meta_means || {};
  const ms = gn.final_meta_stds || {};
  const gridStr = Array.isArray(gn.grid_shape) ? gn.grid_shape.join("×") : "8×24";

  const metaDefs = [
    ["l_geo", "空间交配带宽 ℓ_geo", "[0.80, 3.50]", "var(--good)"],
    ["l_gen", "遗传隔离尺度 ℓ_gen", "[0.04, 0.80]", "var(--accent)"],
    ["p_mut", "逐位变异率 p_mut", "[1/D, 40/D]", "var(--purple)"],
    ["sigma_mut", "变异幅度 σ_mut", "[0.02, 2.00]", "var(--warn)"],
    ["nu_tail", "Student-t 自由度 ν", "[1.50, 30.0]", "var(--danger)"],
  ];

  const meanAgeStr = (gn.final_mean_age !== null && gn.final_mean_age !== undefined) ? Number(gn.final_mean_age).toFixed(2) : "—";
  const mortStr = gn.final_mortality_cnt ?? "—";
  const winStr = gn.final_child_win_cnt ?? "—";

  el.innerHTML = `
    <div class="card-hdr">
      <div class="ops-title-wrap">
        <span class="ops-title-ico">${OPS_SVG.torus}</span>
        <span class="card-title">ga_natural 自然空间进化生态 (${gaArms.length} 臂)</span>
        <span class="card-sub">焦点臂 <span class="mono">${escHtml(target.arm)}</span> · 环面 ${escHtml(gridStr)} · Weibull τ_life=${escHtml(gn.tau_life || 25)}</span>
      </div>
      <div class="gn-stats mono">
        <span class="gn-stat"><span class="muted">平均年龄</span><strong>${meanAgeStr}</strong></span>
        <span class="gn-stat"><span class="muted">末代衰老死亡</span><strong>${escHtml(mortStr)}</strong></span>
        <span class="gn-stat"><span class="muted">末代子代胜出</span><strong>${escHtml(winStr)}</strong></span>
      </div>
    </div>
    <div class="meta-grid">${metaDefs.map(([k, lbl, bnd, stripe]) => `
      <div class="meta-card" style="--meta-stripe:${stripe};">
        <div class="kpi-lbl">${lbl}</div>
        <div class="meta-val mono">${mm[k] !== undefined ? Number(mm[k]).toFixed(4) : "—"} <span class="muted" style="font-size:11px;font-weight:500;">± ${ms[k] !== undefined ? Number(ms[k]).toFixed(4) : "—"}</span></div>
        <div class="mono muted" style="font-size:10px;">边界 ${bnd}</div>
      </div>`).join("")}
    </div>
    <div class="chart-box">
      <canvas id="cvGaNaturalMeta" class="plot" style="height:220px;"></canvas>
      <div id="tipGaNaturalMeta" class="tooltip"></div>
    </div>`;

  drawGaNaturalMetaCanvas(target, -1);
}

function drawGaNaturalMetaCanvas(target, hoverFrac = -1) {
  const cv = document.getElementById("cvGaNaturalMeta"), tip = document.getElementById("tipGaNaturalMeta");
  if (!cv || !target || !target.curves) return;
  const gens = target.curves.gens || [], ser = target.curves.series || {};
  const specs = [];
  const metaPlot = [
    ["meta_l_geo", "l_geo", "#34d399"],
    ["meta_l_gen", "l_gen", "#5b9cf6"],
    ["meta_p_mut", "p_mut", "#a78bfa"],
    ["meta_sigma_mut", "sigma_mut", "#f0b429"],
    ["meta_nu_tail", "nu_tail", "#c084fc"],
    ["mean_age", "mean_age", "#f06565"],
  ];
  for (const [k, lbl, col] of metaPlot) {
    if (ser[k] && ser[k].length === gens.length) {
      specs.push({ key: k, label: lbl, color: col, width: 2.0, x: gens, y: smoothArr(ser[k], 3), rawY: ser[k] });
    }
  }
  drawMultiLineChart(cv, tip, specs, {
    title: `ga_natural 元基因与人口年龄生态曲线 · ${target.arm}`,
    yScale: "symlog",
    xPrefix: "gen ",
    mutedContext: false,
    hoverFrac,
    onHover: frac => drawGaNaturalMetaCanvas(target, frac),
  });
}

function opsTrendStatusDot(st) {
  if (st === "climbing") return `<span class="ops-st"><span class="dot-status dot-good"></span><span>仍在爬坡</span></span>`;
  if (st === "fake_plateau") return `<span class="ops-st"><span class="dot-status dot-warn"></span><span>伪平台·有趋势</span></span>`;
  if (st === "converged") return `<span class="ops-st"><span class="dot-status dot-accent"></span><span>收敛/慢尾</span></span>`;
  if (st === "unknown") return `<span class="ops-st is-muted"><span class="dot-status dot-muted"></span><span>无过程日志</span></span>`;
  return `<span class="ops-st is-muted"><span class="dot-status dot-muted"></span><span>停滞基线</span></span>`;
}

function renderOpsTrendCard(sel, arms) {
  const el = document.getElementById("opsTrendCard");
  if (!el) return;
  const sc = { climbing: 0, fake_plateau: 0, converged: 0, stuck: 0 };
  for (const a of arms) {
    const st = a.trend_audit && a.trend_audit.status;
    if (st && sc[st] !== undefined) sc[st]++;
  }
  const selK = sel ? armKey(sel) : "";

  const rowsHtml = arms.length
    ? arms.map(a => {
        const ta = a.trend_audit || {};
        const drifts = (ta.top_drifting_params || []).slice(0, 3).map(d =>
          `<span class="drift-pill mono"><span class="drift-name">${escHtml(d.param)}</span><span class="drift-vals">${fmtNum(d.mid_val)}→${fmtNum(d.end_val)}</span><span class="drift-rho">ρ=${d.spearman_rho>=0?"+":""}${d.spearman_rho.toFixed(2)}</span></span>`
        ).join("");
        const driftCell = drifts ? `<div class="drift-list">${drifts}</div>` : `<span class="muted" style="font-size:11px;">无显著定向漂移</span>`;
        const isSel = selK && selK === armKey(a);
        const elD = ta.elite_delta || 0, elR = ta.elite_rho || 0;
        const mnD = ta.mean_delta || 0, mnR = ta.mean_rho || 0;
        return `<tr class="${isSel ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;">
          <td class="mono" style="white-space:nowrap;">#${a.rank}</td>
          <td class="mono" style="white-space:nowrap;">${escHtml(a.version.toUpperCase())}</td>
          <td class="mono" style="white-space:nowrap;"><strong>${escHtml(a.arm)}</strong></td>
          <td class="mono" style="white-space:nowrap;">${escHtml(a.op_id)}</td>
          <td>${opsTrendStatusDot(ta.status)}</td>
          <td class="mono" style="white-space:nowrap;">${ta.mid_gen || 0}→${ta.end_gen || 0}</td>
          <td class="mono" style="white-space:nowrap;">${elD>=0?"+":""}${elD.toFixed(4)} <span class="muted">(${elR>=0?"+":""}${elR.toFixed(2)})</span></td>
          <td class="mono" style="white-space:nowrap;">${mnD>=0?"+":""}${mnD.toFixed(4)} <span class="muted">(${mnR>=0?"+":""}${mnR.toFixed(2)})</span></td>
          <td>${driftCell}</td>
        </tr>`;
      }).join("")
    : `<tr><td colspan="9" class="muted" style="text-align:center;padding:18px;">当前筛选条件下无匹配臂，请放宽顶部筛选条件。</td></tr>`;

  el.innerHTML = `
    <div class="card-hdr">
      <div class="ops-title-wrap">
        <span class="ops-title-ico">${OPS_SVG.trend}</span>
        <span class="card-title">去中性化参数收敛与假平台诊断</span>
        <span class="card-sub">后半程 Spearman ρ · 点击行锁定焦点臂</span>
      </div>
      <div class="mono muted" style="font-size:11px;">
        <span class="dot-status dot-good"></span>爬坡 ${sc.climbing} ·
        <span class="dot-status dot-warn"></span>伪平台 ${sc.fake_plateau} ·
        <span class="dot-status dot-accent"></span>收敛 ${sc.converged} ·
        <span class="dot-status dot-muted"></span>基线 ${sc.stuck}
      </div>
    </div>
    <div class="callout-subtle" style="margin-bottom:10px;">
      对称灭绝过滤：当 <code>Inhib% &lt; 1%</code> 或 <code>Exc% &lt; 1%</code> 时自动剔除失活 <code>glu4 / type5</code> 中性维；另剔除 <code>mlp</code> 中性 <code>exc_lam_w</code> 与非 <code>lif</code> 的 <code>lam_pre</code>。
    </div>
    <div class="tbl-scroll">
      <table>
        <thead><tr><th>#</th><th>版本</th><th>臂名</th><th>算子</th><th>状态</th><th>半程→终点</th><th>Elite Δ (ρ)</th><th>Mean Δ (ρ)</th><th>仍在定向漂移的有效物理参数（已去中性化）</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>`;
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => { tr.onclick = () => selectArm(tr.dataset.armKey); });
}
"""
