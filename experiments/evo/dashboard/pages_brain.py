"""Brain domain page module (Brain — Architecture, Anatomy, Adult Lifecycle, Plasticity & Brain Ablations)."""

from __future__ import annotations


def get_brain_page_css() -> str:
    return r"""
  .brain-top-bento {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 12px;
    margin-bottom: 12px;
    align-items: stretch;
  }
  .brain-top-bento.brain-bento-collapsed {
    grid-template-columns: 1fr;
  }
  @media (max-width: 540px) {
    .brain-top-bento { grid-template-columns: 1fr; }
  }
  .brain-title-wrap {
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .brain-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--accent);
    flex-shrink: 0;
  }
  .brain-pill-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    margin-bottom: 10px;
  }
  .brain-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--bg-soft);
    border: 1px solid var(--border);
    font-size: 11px;
    color: var(--fg-secondary);
    white-space: nowrap;
  }
  .brain-spec-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  @media (max-width: 520px) {
    .brain-spec-grid { grid-template-columns: 1fr; }
  }
  .brain-tile {
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    min-width: 0;
  }
  .brain-tile-val {
    font-weight: 650;
    font-size: 12px;
    line-height: 1.35;
    color: var(--fg);
    margin-top: 3px;
    word-break: break-word;
  }
  .brain-tile-sub {
    font-size: 11px;
    line-height: 1.4;
    color: var(--muted);
    margin-top: 3px;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }

  /* V5 G=4 Nuclei Progress Bars & Broadcast xcorr */
  .nuc-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .nuc-row {
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 9px;
  }
  .nuc-row-top {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .nuc-id {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    min-width: 54px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--fg);
  }
  .quota-bar-bg {
    flex: 1;
    height: 7px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.16);
    overflow: hidden;
  }
  .quota-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.2s ease;
  }
  .nuc-cnt {
    min-width: 92px;
    text-align: right;
    font-size: 11px;
    font-weight: 600;
    color: var(--fg);
  }
  .nuc-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 3px;
    font-size: 10.5px;
    color: var(--muted);
  }
  .xcorr-section {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
  }
  .xcorr-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 5px;
  }
  .xcorr-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg-soft);
    color: var(--fg-secondary);
    font-size: 10.5px;
  }
  .xcorr-pill.strong {
    border-color: rgba(91, 156, 246, 0.45);
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }

  /* Collapsed V0-V4 broadcast card */
  #brainBroadcastCard.is-collapsed {
    padding: 9px 14px;
  }
  .brain-nuc-details summary {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    cursor: pointer;
    list-style: none;
    user-select: none;
  }
  .brain-nuc-details summary::-webkit-details-marker {
    display: none;
  }
  .brain-nuc-sum-right {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--muted);
  }
  .brain-nuc-details[open] .chevron-icon {
    transform: rotate(180deg);
  }

  /* Status dot inline & sticky table sizing */
  .brain-status-inline {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--fg);
    white-space: nowrap;
  }
  .brain-scroll-sm { max-height: 340px; }
  .brain-scroll-md { max-height: 410px; }
  .brain-scroll-lg { max-height: 450px; }

  /* Diverging scientific heatmap */
  .brain-heat-tbl td.hc-td { padding: 3px 4px; }
  .brain-heat-cell {
    display: block;
    padding: 3px 6px;
    border-radius: 4px;
    font-weight: 500;
    color: var(--fg);
    white-space: nowrap;
    line-height: 1.35;
  }
  .brain-heat-cell.sig { font-weight: 700; }
  .brain-heat-cell.neutral { color: var(--muted); }
  .brain-heat-legend {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .brain-heat-sw {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .brain-heat-box {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 3px;
    border: 1px solid var(--border);
  }

  .brain-plast-block { margin-bottom: 14px; }
  .brain-plast-block:last-child { margin-bottom: 0; }
"""


def get_brain_page_html() -> str:
    return r"""
  <!-- Page 1: Brain Model Domain -->
  <section id="page-brain" class="panel-hidden">
    <div class="brain-top-bento" id="brainTopBento">
      <div class="card" id="brainSpecCard"></div>
      <div class="card" id="brainBroadcastCard"></div>
    </div>
    <div class="card" id="brainAnatomyCard" style="margin-bottom:12px;"></div>
    <div class="card" id="brainAdultCard" style="margin-bottom:12px;"></div>
    <div class="card" id="brainPlastCard" style="margin-bottom:12px;"></div>
    <div class="card" id="brainAblCard" style="margin-bottom:12px;"></div>
    <div class="card" id="brainExtraCard"></div>
  </section>
"""


def get_brain_page_js() -> str:
    return r"""
const BRAIN_SVG = {
  brain: (typeof SVG_ICONS !== "undefined" && SVG_ICONS.brain)
    ? SVG_ICONS.brain
    : '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="3.2" r="1.6"/><circle cx="3.5" cy="12" r="1.6"/><circle cx="12.5" cy="12" r="1.6"/><path d="M7.1 4.6L4.3 10.5M8.9 4.6L11.7 10.5M5.2 12h5.6"/></svg>',
  nuclei: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="5" cy="5" r="2.1"/><circle cx="11.2" cy="5.2" r="1.7"/><circle cx="5.2" cy="11.2" r="1.7"/><circle cx="11" cy="11" r="2.1"/></svg>',
  anatomy: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 8.5h2.7l1.8-4.5 2.5 8 1.9-5 1.3 1.5h2.8"/></svg>',
  lifecycle: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12.5h12"/><path d="M2.5 9.5c2-4 3.8-4.5 5.5-1s3.2 2 5.5-3.5"/></svg>',
  plasticity: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 5h4.5l2 6h4.5"/><path d="M2.5 11h4.5l2-6h4.5"/></svg>',
  ablation: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/></svg>',
  scaling: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 13.5h11M4 13.5V9M8 13.5V5.5M12 13.5V3"/></svg>',
  chevron: (typeof SVG_ICONS !== "undefined" && SVG_ICONS.chevron)
    ? SVG_ICONS.chevron
    : '<svg class="chevron-icon" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>',
};

function brainHdr(iconHtml, title, subHtml = "", rightHtml = "") {
  return `<div class="card-hdr">
    <div class="brain-title-wrap">
      <span class="brain-icon">${iconHtml}</span>
      <span class="card-title">${title}</span>
      ${subHtml ? `<span class="card-sub">${subHtml}</span>` : ""}
    </div>
    ${rightHtml ? `<div>${rightHtml}</div>` : ""}
  </div>`;
}

function brainAdultStatusCell(ad) {
  if (!ad || ad.regime === "none") {
    return `<span class="brain-status-inline muted"><span class="dot-status dot-muted"></span><span>未录分段</span></span>`;
  }
  const dotCls = ad.regime === "healthy"
    ? "dot-good"
    : (ad.regime === "explosion" ? "dot-danger" : "dot-purple");
  return `<span class="brain-status-inline"><span class="dot-status ${dotCls}"></span><span>${escHtml(ad.label)}</span></span>`;
}

function renderBrainPage() {
  if (state.adultFocusMode === undefined) state.adultFocusMode = "auto";
  const arms = filteredArms();
  const sel = getSelectedArm(false);
  renderBrainSpecCard(sel, arms);
  renderBrainBroadcastCard(sel, arms);
  renderBrainAnatomyCard(sel, arms);
  renderBrainAdultCard(sel, arms);
  renderBrainPlastCard(sel, arms);
  renderBrainAblationsCard(sel, arms);
  renderBrainExtraCard(sel, arms);
}

function renderBrainSpecCard(sel, arms) {
  const el = document.getElementById("brainSpecCard");
  if (!el) return;
  if (!sel) {
    el.innerHTML = brainHdr(BRAIN_SVG.brain, "BrainSpec 脑模型规格与焦点臂") +
      `<div class="muted">当前筛选条件下无匹配臂，请放宽顶部筛选条件。</div>`;
    return;
  }
  const bSpec = (DATA.catalogs && DATA.catalogs.brains && DATA.catalogs.brains[sel.brain_id]) || {};
  const bd = sel.brain_data || {};
  const vSp = verObj(sel).spec;
  const portsIn = bSpec.n_sens_ports || (sel.world_id === "pond_v5" || sel.world_id === "pond_homeostat" ? 20 : 16);
  const portsOut = bSpec.n_out_ports || 4;
  const wallOutDesc = sel.readout === "wall_2x4" ? "2×4 右壁 (4肌+g0/g1)" : `${portsOut} 路 (${sel.readout})`;
  const expectsRenv = bSpec.expects_external_r_env !== undefined
    ? Boolean(bSpec.expects_external_r_env)
    : (sel.world_id !== "pond_v5" && sel.world_id !== "pond_homeostat");
  const canCanon = Boolean(bSpec.supports_canonicalize);
  const bodyLabel = typeof fmtBodyLabel === "function" ? fmtBodyLabel(sel.body) : sel.body;
  const cellTypes = (bd.cell_types || vSp.cell_types || []).join(" / ") || "—";

  const armOpts = arms.map(a => {
    const k = armKey(a);
    const sp = verObj(a).spec;
    return `<option value="${escHtml(k)}" ${k === armKey(sel) ? "selected" : ""}>[${a.version.toUpperCase()}] #${a.rank} ${escHtml(a.arm)} (${fmtScore(a.primary_score, sp.score_format)})</option>`;
  }).join("");

  const selCtrl = `<label class="ctl-grp" style="font-size:11px;color:var(--muted);">焦点臂:
    <select id="brainArmSel" style="max-width:255px;">${armOpts}</select>
  </label>`;

  el.innerHTML =
    brainHdr(BRAIN_SVG.brain, "BrainSpec 脑模型规格与焦点锁定", `<span class="mono">${escHtml(sel.brain_id)}</span>`, selCtrl) +
    `<div class="brain-pill-row mono">
      <span class="brain-pill"><span class="dot-status dot-purple"></span>${sel.genome_dim}D 基因</span>
      <span class="brain-pill"><span class="dot-status dot-accent"></span>${portsIn}S → ${escHtml(wallOutDesc)}</span>
      <span class="brain-pill"><span class="dot-status ${expectsRenv ? "dot-warn" : "dot-good"}"></span>${expectsRenv ? "r_env 入脑" : "零外部 r_env"}</span>
      <span class="brain-pill"><span class="dot-status ${canCanon ? "dot-good" : "dot-muted"}"></span>${canCanon ? "支持核团重排" : "无核团重排"}</span>
    </div>
    <div class="brain-spec-grid">
      <div class="brain-tile">
        <div class="kpi-lbl">脑家族 / BrainSpec</div>
        <div class="brain-tile-val mono" title="${escHtml(bSpec.display_name || vSp.display_name)}">${escHtml(bSpec.display_name || vSp.display_name)}</div>
        <div class="brain-tile-sub">版本 ${sel.version.toUpperCase()} · #${sel.rank} · 盲测 ${fmtScore(sel.primary_score, vSp.score_format)}</div>
      </div>
      <div class="brain-tile">
        <div class="kpi-lbl">动力学 &amp; 端口形态</div>
        <div class="brain-tile-val mono">${escHtml(sel.act)} · ${escHtml(sel.trace)} · ${escHtml(sel.wire)}</div>
        <div class="brain-tile-sub">机身 ${escHtml(bodyLabel)} · 端口 ${escHtml(sel.port_mode)}</div>
      </div>
      <div class="brain-tile">
        <div class="kpi-lbl">细胞型分化</div>
        <div class="brain-tile-val mono" title="${escHtml(cellTypes)}">${escHtml(cellTypes)}</div>
        <div class="brain-tile-sub">可塑性模式 ${escHtml(sel.plast)} · 算子 ${escHtml(sel.op_id)}</div>
      </div>
      <div class="brain-tile">
        <div class="kpi-lbl">可塑性规律族</div>
        <div class="brain-tile-val mono" title="${escHtml(bSpec.plast_rule || sel.plast)}">${escHtml(bSpec.plast_rule || sel.plast)}</div>
        <div class="brain-tile-sub" title="${escHtml(bSpec.description || vSp.subtitle)}">${escHtml(bSpec.description || vSp.subtitle)}</div>
      </div>
    </div>`;

  const selEl = document.getElementById("brainArmSel");
  if (selEl) {
    selEl.onchange = e => selectArm(e.target.value);
  }
}

function renderBrainBroadcastCard(sel, arms) {
  const el = document.getElementById("brainBroadcastCard");
  const bento = document.getElementById("brainTopBento");
  if (!el) return;

  const auditArms = arms.filter(a => a.nuclei_audit || a.broadcast_audit);
  const selHasAudit = Boolean(sel && (sel.nuclei_audit || sel.broadcast_audit));
  const target = selHasAudit ? sel : null;

  if (!target) {
    el.classList.add("is-collapsed");
    if (bento) bento.classList.add("brain-bento-collapsed");
    const verTxt = sel ? sel.version.toUpperCase() : "当前筛选集";
    const jumpHint = auditArms.length
      ? `<button type="button" class="btn sm" id="brainJumpNucBtn" style="margin-top:7px;">切至 ${escHtml(auditArms[0].arm)} 查看 G=4 核团</button>`
      : "";
    el.innerHTML = `
      <details class="brain-nuc-details">
        <summary>
          <span class="brain-title-wrap">
            <span class="brain-icon">${BRAIN_SVG.nuclei}</span>
            <span class="card-title">G=4 高斯核团配额 &amp; 全局广播 (g0/g1)</span>
            <span class="badge b-stuck">V5+ 启用</span>
          </span>
          <span class="brain-nuc-sum-right">
            <span>${escHtml(verTxt)} 无独立核团路由 · 点击展开说明</span>
            ${BRAIN_SVG.chevron}
          </span>
        </summary>
        <div class="callout-subtle" style="margin-top:8px;">
          V0–V4 采用固定器官区或无核团均匀分布 U(0.02,0.98)³，无 <code>G=4</code> 核团配额与右壁 <code>g0/g1</code> 全局广播口。自 V5 起引入 <code>G=4</code> 高斯核团 + FiLM 调制与右壁 <code>2×4</code>（4 肌肉 + <code>g0/g1</code>）解码。
        </div>
        ${jumpHint}
      </details>`;
    const jumpBtn = document.getElementById("brainJumpNucBtn");
    if (jumpBtn && auditArms.length) {
      jumpBtn.onclick = () => selectArm(armKey(auditArms[0]));
    }
    return;
  }

  el.classList.remove("is-collapsed");
  if (bento) bento.classList.remove("brain-bento-collapsed");

  const na = target.nuclei_audit || (target.broadcast_audit && target.broadcast_audit.nuclei_audit) || {};
  const ba = target.broadcast_audit || {};
  const xc = ba.xcorr_audit || {};
  const perNuc = na.per_nucleus || [];
  const totalQuota = perNuc.reduce((s, n) => s + (n.quota || 0), 0) || 1;

  const nucHtml = perNuc.map((n, idx) => {
    const qVal = n.quota || 0;
    const pct = n.frac !== undefined ? (n.frac * 100) : (100 * qVal / totalQuota);
    const nid = n.nuc !== undefined ? n.nuc : (n.nuc_idx !== undefined ? n.nuc_idx : idx);
    const color = PALETTE[idx % PALETTE.length];
    const muTxt = Array.isArray(n.mu) ? n.mu.map(v => Number(v).toFixed(2)).join(", ") : "—";
    const filmTxt = Array.isArray(n.film_mean) ? n.film_mean.map(v => Number(v).toFixed(2)).join(", ") : "";
    const detailBits = [];
    if (n.inhib_frac !== undefined) detailBits.push(`Inh ${(n.inhib_frac * 100).toFixed(0)}%`);
    if (n.sigma !== undefined) detailBits.push(`σ=${Number(n.sigma).toFixed(3)}`);
    if (n.lam_u_mean !== undefined && qVal > 0) detailBits.push(`λu=${fmtNum(n.lam_u_mean)}`);
    if (n.s_W_mean !== undefined && qVal > 0) detailBits.push(`sW=${fmtNum(n.s_W_mean)}`);
    if (n.xcorr && n.xcorr.r_env) {
      detailBits.push(`p_nuc~r=${Number(n.xcorr.r_env.best_corr || 0).toFixed(2)}@${n.xcorr.r_env.best_lag || 0}`);
    }
    const tipStr = `Nuc ${nid}: μ=(${muTxt})${filmTxt ? ` | FiLM=[${filmTxt}]` : ""}`;
    return `<div class="nuc-row" title="${escHtml(tipStr)}">
      <div class="nuc-row-top">
        <span class="nuc-id mono"><span class="dot-status" style="background:${color};"></span>Nuc ${nid}</span>
        <div class="quota-bar-bg"><div class="quota-bar-fill" style="width:${Math.min(100, Math.max(0, pct)).toFixed(1)}%;background:${color};"></div></div>
        <span class="nuc-cnt mono">${qVal} <span class="muted">(${pct.toFixed(1)}%)</span></span>
      </div>
      <div class="nuc-meta mono">
        <span>μ=(${muTxt})</span>
        ${detailBits.map(b => `<span>${escHtml(b)}</span>`).join("")}
      </div>
    </div>`;
  }).join("");

  const xcItems = [];
  if (xc.g0_vs_r_env || xc.g1_vs_r_env || xc.g0_vs_poison_prev || xc.g0_vs_food_prev) {
    for (const [key, lbl] of [
      ["g0_vs_r_env", "g0~r_env"],
      ["g0_vs_food_prev", "g0~food"],
      ["g0_vs_poison_prev", "g0~poison"],
      ["g0_vs_u_season", "g0~season"],
      ["g1_vs_r_env", "g1~r_env"],
      ["g1_vs_food_prev", "g1~food"],
      ["g1_vs_poison_prev", "g1~poison"],
      ["g1_vs_u_season", "g1~season"],
    ]) {
      const o = xc[key];
      if (o && o.best_corr !== undefined) xcItems.push([lbl, o.lag0, o.best_corr, o.best_lag]);
    }
  } else if (xc.g0 || xc.g1) {
    for (const gk of ["g0", "g1"]) {
      const sub = xc[gk] || {};
      for (const [tk, o] of Object.entries(sub)) {
        if (o && typeof o === "object" && o.best_corr !== undefined) {
          xcItems.push([`${gk}~${tk}`, o.lag0, o.best_corr, o.best_lag]);
        }
      }
    }
  }

  const g0m = xc.g0_mean !== undefined ? xc.g0_mean : ba.g0_mean;
  const g0s = xc.g0_std !== undefined ? xc.g0_std : ba.g0_std;
  const g1m = xc.g1_mean !== undefined ? xc.g1_mean : ba.g1_mean;
  const g1s = xc.g1_std !== undefined ? xc.g1_std : ba.g1_std;

  const nucStats = [];
  if (na.nuc_ent !== undefined) nucStats.push(`ent=${Number(na.nuc_ent).toFixed(3)}`);
  if (na.film_norm !== undefined) nucStats.push(`FiLM=${Number(na.film_norm).toFixed(2)}`);
  if (na.film_inter_nuc_std !== undefined) nucStats.push(`inter=${Number(na.film_inter_nuc_std).toFixed(4)}`);
  const nucMetaBadge = nucStats.length
    ? `<span class="mono muted" style="font-size:11px;">${nucStats.join(" · ")}</span>`
    : "";

  el.innerHTML =
    brainHdr(BRAIN_SVG.nuclei, "G=4 核团配额 & 右壁广播 (g0/g1)", `<span class="mono">${escHtml(target.arm)}</span>`, nucMetaBadge) +
    `<div class="nuc-list">${nucHtml || '<div class="muted" style="font-size:11.5px;">暂无单核配额明细（仅记录熵与 FiLM 统计）。</div>'}</div>
    <div class="xcorr-section">
      <div class="mono muted" style="font-size:11px;">
        <strong style="color:var(--fg-secondary);">广播口:</strong>
        g0=${fmtNum(g0m)}±${fmtNum(g0s)} · g1=${fmtNum(g1m)}±${fmtNum(g1s)}
        ${Array.isArray(xc.p_nuc_means) ? " · p_nuc=[" + xc.p_nuc_means.map(v => Number(v).toFixed(2)).join(", ") + "]" : ""}
      </div>
      <div class="xcorr-wrap">
        ${xcItems.length ? xcItems.map(([lbl, l0, bc, bl]) => {
          const isStrong = Math.abs(bc) >= 0.20;
          return `<span class="xcorr-pill mono ${isStrong ? "strong" : ""}" title="lag0=${Number(l0 || 0).toFixed(3)} · peak=${Number(bc).toFixed(3)} at lag ${bl}"><span>${escHtml(lbl)}</span><strong>${Number(bc).toFixed(2)}@${bl}</strong></span>`;
        }).join("") : '<span class="muted" style="font-size:11px;">无交叉相关时序统计</span>'}
      </div>
    </div>`;
}

function renderBrainAnatomyCard(sel, arms) {
  const el = document.getElementById("brainAnatomyCard");
  if (!el) return;
  if (!arms.length) { el.innerHTML = ""; return; }
  const hasRewireLive = arms.some(a => a.live && a.live.rewire_cnt !== null && a.live.rewire_cnt !== undefined);
  const selKey = sel ? armKey(sel) : "";

  el.innerHTML =
    brainHdr(
      BRAIN_SVG.anatomy,
      `活体神经解剖与细胞型统计对照 (${arms.length} 臂)`,
      "未记录字段显示 — · 点击任意行锁定焦点臂"
    ) +
    `<div class="tbl-scroll brain-scroll-md">
      <table>
        <thead><tr>
          <th>#</th><th>版本</th><th>臂名</th><th>盲测分</th><th>Exc% / Inhib%</th>
          <th>活跃 S→M</th><th>发放密度 Fire%</th><th>常亮 Alw1%</th><th>饱和 Sat%</th>
          <th>负负积 NegNeg%</th><th>死电机 DeadMot%</th>
          ${hasRewireLive ? "<th>有效权 ActW%</th><th>重连数 (转正%)</th>" : ""}
        </tr></thead>
        <tbody>${arms.map(a => {
          const lv = a.live || {};
          const sf = verObj(a).spec.score_format;
          const k = armKey(a);
          const isSel = k === selKey;
          const s2mTxt = (lv.s2m_total_active !== null && lv.s2m_total_active !== undefined) ? String(lv.s2m_total_active) : "—";
          const rewCols = hasRewireLive
            ? `<td class="mono">${fmtPctOrDash(lv.active_pos, 1)}</td><td class="mono">${fmtCnt(lv.rewire_cnt)} (${fmtPctOrDash(lv.rewire_to_active_rate, 1)})</td>`
            : "";
          return `<tr class="arm-row ${isSel ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td>
            <td class="mono">${a.version.toUpperCase()}</td>
            <td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td class="mono">${fmtScore(a.primary_score, sf)}</td>
            <td class="mono">${(lv.exc_pct ?? 0).toFixed(1)}% / ${(lv.inhib_pct ?? 0).toFixed(1)}%</td>
            <td class="mono">${s2mTxt}</td>
            <td class="mono">${fmtPctOrDash(lv.firing_density, 1)}</td>
            <td class="mono">${fmtPctOrDash(lv.always_1_frac, 1)}</td>
            <td class="mono">${fmtPctOrDash(lv.sat_frac, 1)}</td>
            <td class="mono">${fmtPctOrDash(lv.neg_neg_frac, 1)}</td>
            <td class="mono">${fmtPctOrDash(lv.mot_dead_port_frac, 1)}</td>
            ${rewCols}
          </tr>`;
        }).join("")}</tbody>
      </table>
    </div>`;

  el.querySelectorAll("tr[data-arm-key]").forEach(tr => {
    tr.onclick = () => selectArm(tr.dataset.armKey);
  });
}

function renderBrainAdultCard(sel, arms) {
  const el = document.getElementById("brainAdultCard");
  if (!el) return;
  const adultArms = arms.filter(a => Array.isArray(a.adult_convergence) && a.adult_convergence.length > 0);
  if (!adultArms.length) {
    el.innerHTML =
      brainHdr(BRAIN_SVG.lifecycle, "12 段成体生命周期 (e, W, rewire)", "自 V3 起启用") +
      `<div class="muted">当前筛选臂未录制分段成体生命周期数据。</div>`;
    return;
  }

  const wOpts = [
    ["w_mid_mean_abs", "中层均值 |W_mid|mean（稳态 vs 权爆）"],
    ["w_mid_max_abs", "中层峰值 |W_mid|max（抓 bang-bang）"],
    ["w_mot_mean_abs", "运动均值 |W_mot|mean"],
    ["dw_seg_mean_abs", "突触总改动 |ΔW_seg|mean（抓后期冻结）"],
    ["active_pos_frac", "成体非负有效边占比 active_pos_frac"],
    ["rewire_cnt", "环形重连次数 rewire_cnt"],
    ["rewire_to_active", "重连转正突触数 rewire_to_active"],
    ["seg_score", "分段池塘得分 seg_score"],
  ];
  const eOpts = [
    ["e_mid_mean_abs", "中层资格迹均值 |e_mid|mean"],
    ["e_mid_max_abs", "中层资格迹峰值 |e_mid|max"],
    ["e_mot_mean_abs", "运动资格迹均值 |e_mot|mean"],
    ["de_seg_mean_abs", "分段迹变化 |Δe_seg|mean"],
    ["g0_mean", "全局广播 g0 均值"],
    ["g1_mean", "全局广播 g1 均值"],
    ["silent_zero_frac", "沉默零权边占比 silent_zero_frac"],
    ["firing_density", "发放密度 firing_density"],
  ];

  const hasKey = k => adultArms.some(a => a.adult_convergence.some(s => s[k] !== undefined));
  const wAvail = wOpts.filter(([k]) => hasKey(k));
  const eAvail = eOpts.filter(([k]) => hasKey(k));
  if (!wAvail.some(([k]) => k === state.adultMetricW) && wAvail.length) state.adultMetricW = wAvail[0][0];
  if (!eAvail.some(([k]) => k === state.adultMetricE) && eAvail.length) state.adultMetricE = eAvail[0][0];

  const visCount = adultArms.filter(a => !state.hiddenArmKeys.has(armKey(a))).length;
  const effMode = state.adultFocusMode === "top6"
    ? "top6"
    : (state.adultFocusMode === "all" ? "all" : (visCount > 8 || state.adultFocusMode === "focus" ? "focus" : "all"));
  const selK = sel ? armKey(sel) : "";
  const effFocusArm = (sel && adultArms.some(a => armKey(a) === selK)) ? sel : adultArms[0];
  const effFocusKey = effFocusArm ? armKey(effFocusArm) : "";

  const controlsHtml = `<div class="ctl-grp">
    <label style="font-size:11px;color:var(--muted);">上轨 W/重连:
      <select id="brainAdultWSel">${wAvail.map(([k, l]) => `<option value="${k}" ${state.adultMetricW === k ? "selected" : ""}>${l}</option>`).join("")}</select>
    </label>
    <label style="font-size:11px;color:var(--muted);">下轨 e/广播:
      <select id="brainAdultESel">${(eAvail.length ? eAvail : wAvail).map(([k, l]) => `<option value="${k}" ${state.adultMetricE === k ? "selected" : ""}>${l}</option>`).join("")}</select>
    </label>
    <label class="btn sm" style="gap:4px;"><input type="checkbox" id="brainAdultLogChk" ${state.adultLog ? "checked" : ""} /> symlog</label>
    <div class="seg-group" role="group" aria-label="曲线聚焦模式">
      <button type="button" class="seg-btn sm ${effMode === "focus" ? "active" : ""}" id="brainAdFocusBtn" title="高亮锁定臂，其余曲线以 13% 透明度背景参考">聚焦降噪</button>
      <button type="button" class="seg-btn sm ${effMode === "top6" ? "active" : ""}" id="brainAdTop6" title="仅显示排名 Top-6 与焦点臂">Top-6</button>
      <button type="button" class="seg-btn sm ${effMode === "all" ? "active" : ""}" id="brainAdAll" title="全亮显示当前筛选全部曲线">全显 <span class="seg-cnt">${adultArms.length}</span></button>
    </div>
  </div>`;

  const subHint = effMode === "focus" && visCount > 8
    ? `已聚焦 ${effFocusArm ? escHtml(effFocusArm.short_label) : "当前臂"}，其余 ${visCount - 1} 条退隐为背景参考`
    : `${visCount}/${adultArms.length} 臂可见 · 单击图例显隐 / 双击独显`;

  el.innerHTML =
    brainHdr(BRAIN_SVG.lifecycle, "12 段成体生命周期 (e, W, rewire) 双轨曲线与状态分类", subHint, controlsHtml) +
    `<div class="chart-box">
      <canvas id="cvBrainAdultW" class="plot" style="height:240px;"></canvas>
      <div id="tipBrainAdultW" class="tooltip"></div>
    </div>
    <div class="chart-box">
      <canvas id="cvBrainAdultE" class="plot" style="height:215px;"></canvas>
      <div id="tipBrainAdultE" class="tooltip"></div>
    </div>
    <div class="legend-scroll" id="brainAdultLegend"></div>
    <div class="tbl-scroll brain-scroll-sm" style="margin-top:10px;">
      <table>
        <thead><tr><th>#</th><th>版本</th><th>臂名</th><th>成体状态</th><th>末段 |W_mid|mean</th><th>全寿 |W_mid|max</th><th>全寿 |W_mot|max</th><th>ΔW 保留比</th></tr></thead>
        <tbody>${adultArms.map(a => {
          const segs = a.adult_convergence || [];
          const wmEnd = segs.length ? segs[segs.length - 1].w_mid_mean_abs : 0;
          const k = armKey(a);
          return `<tr class="${selK === k ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td>
            <td class="mono">${a.version.toUpperCase()}</td>
            <td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td>${brainAdultStatusCell(a.adult_summary)}</td>
            <td class="mono">${fmtNum(wmEnd)}</td>
            <td class="mono">${fmtNum(a.adult_summary.w_mid_max)}</td>
            <td class="mono">${fmtNum(a.adult_summary.w_mot_max)}</td>
            <td class="mono">${Number(a.adult_summary.dw_ratio || 0).toFixed(3)}</td>
          </tr>`;
        }).join("")}</tbody>
      </table>
    </div>`;

  document.getElementById("brainAdultWSel").onchange = e => { state.adultMetricW = e.target.value; drawBrainAdultCanvases(); };
  document.getElementById("brainAdultESel").onchange = e => { state.adultMetricE = e.target.value; drawBrainAdultCanvases(); };
  document.getElementById("brainAdultLogChk").onchange = e => { state.adultLog = e.target.checked; drawBrainAdultCanvases(); };

  document.getElementById("brainAdFocusBtn").onclick = () => {
    state.adultFocusMode = "focus";
    for (const a of adultArms) state.hiddenArmKeys.delete(armKey(a));
    renderBrainAdultCard(sel, arms);
  };
  document.getElementById("brainAdTop6").onclick = () => {
    state.adultFocusMode = "top6";
    const ranked = adultArms.slice().sort((a, b) => (a.rank - b.rank) || (b.primary_score - a.primary_score));
    const keep = new Set(ranked.slice(0, 6).map(armKey));
    if (effFocusKey) keep.add(effFocusKey);
    for (const a of adultArms) {
      const k = armKey(a);
      if (keep.has(k)) state.hiddenArmKeys.delete(k);
      else state.hiddenArmKeys.add(k);
    }
    renderBrainAdultCard(sel, arms);
  };
  document.getElementById("brainAdAll").onclick = () => {
    state.adultFocusMode = "all";
    for (const a of adultArms) state.hiddenArmKeys.delete(armKey(a));
    renderBrainAdultCard(sel, arms);
  };

  el.querySelectorAll("tr[data-arm-key]").forEach(tr => {
    tr.onclick = () => {
      state.hiddenArmKeys.delete(tr.dataset.armKey);
      selectArm(tr.dataset.armKey);
    };
  });

  const leg = document.getElementById("brainAdultLegend");
  adultArms.forEach((a, idx) => {
    const k = armKey(a);
    const color = PALETTE[idx % PALETTE.length];
    const off = state.hiddenArmKeys.has(k);
    const isFocus = k === effFocusKey;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "leg-item" + (off ? " off" : "") + (isFocus ? " active-focus" : "");
    btn.title = "单击显隐 / 双击独显";
    btn.innerHTML = `<span class="leg-swatch" style="background:${color};"></span><span class="mono">[${a.version.toUpperCase()}] #${a.rank} ${escHtml(a.short_label)}</span>`;
    btn.onclick = () => {
      if (state.hiddenArmKeys.has(k)) state.hiddenArmKeys.delete(k); else state.hiddenArmKeys.add(k);
      renderBrainAdultCard(sel, arms);
    };
    btn.ondblclick = () => {
      const vis = adultArms.filter(x => !state.hiddenArmKeys.has(armKey(x)));
      if (vis.length === 1 && armKey(vis[0]) === k) {
        for (const x of adultArms) state.hiddenArmKeys.delete(armKey(x));
      } else {
        for (const x of adultArms) {
          const xk = armKey(x);
          if (xk === k) state.hiddenArmKeys.delete(xk);
          else state.hiddenArmKeys.add(xk);
        }
      }
      renderBrainAdultCard(sel, arms);
    };
    leg.appendChild(btn);
  });
  drawBrainAdultCanvases();
}

function drawBrainAdultCanvases(hoverFrac = -1) {
  const cvW = document.getElementById("cvBrainAdultW"), tipW = document.getElementById("tipBrainAdultW");
  const cvE = document.getElementById("cvBrainAdultE"), tipE = document.getElementById("tipBrainAdultE");
  if (!cvW || !cvE) return;
  const adultArms = filteredArms().filter(a => Array.isArray(a.adult_convergence) && a.adult_convergence.length > 0);
  const vis = adultArms.filter(a => !state.hiddenArmKeys.has(armKey(a)));
  const sel = getSelectedArm(false);
  const selK = sel ? armKey(sel) : "";
  const effFocusArm = (sel && vis.some(a => armKey(a) === selK)) ? sel : vis[0];
  const effFocusKey = effFocusArm ? armKey(effFocusArm) : "";

  const buildSpecs = metric => vis.map((a, idx) => {
    const k = armKey(a);
    const origIdx = adultArms.findIndex(x => armKey(x) === k);
    const color = PALETTE[(origIdx >= 0 ? origIdx : idx) % PALETTE.length];
    const x = a.adult_convergence.map(s => 0.5 * (s.t_start + s.t_end));
    const y = a.adult_convergence.map(s => Number(s[metric] ?? 0));
    return {
      key: k,
      label: `[${a.version.toUpperCase()}] #${a.rank} ${a.short_label}`,
      color,
      width: k === effFocusKey ? 2.8 : 1.6,
      x,
      y,
      rawY: y,
    };
  });

  const mW = state.adultMetricW, mE = state.adultMetricE;
  const yModeW = (mW !== "seg_score" && state.adultLog) ? "symlog" : "linear";
  const yModeE = (mE !== "g0_mean" && mE !== "g1_mean" && state.adultLog) ? "symlog" : "linear";
  const onlyHomeo = vis.length > 0 && vis.every(a => a.world_id === "pond_homeostat");
  const vlines = onlyHomeo
    ? [{ x: 3600, label: "中寿反转" }]
    : [{ x: 2400, label: "S0→S1" }, { x: 3600, label: "中寿" }, { x: 4800, label: "S1→S2" }];
  const muteCtx = state.adultFocusMode === "all"
    ? false
    : (state.adultFocusMode === "focus" ? true : (vis.length > 8));

  drawMultiLineChart(cvW, tipW, buildSpecs(mW), {
    title: `成体权重 / 重连轨 · ${mW} (T=7,200 拍)`,
    yScale: yModeW,
    refVal: mW === "seg_score" ? 0.0 : null,
    refLabel: mW === "seg_score" ? "零分线" : "",
    vlines,
    xPrefix: "t ≈ ",
    focusKey: effFocusKey,
    mutedContext: muteCtx,
    muteAlpha: 0.13,
    hoverFrac,
    onHover: frac => drawBrainAdultCanvases(frac),
  });
  drawMultiLineChart(cvE, tipE, buildSpecs(mE), {
    title: `成体资格迹 / 广播轨 · ${mE}`,
    yScale: yModeE,
    vlines,
    xPrefix: "t ≈ ",
    focusKey: effFocusKey,
    mutedContext: muteCtx,
    muteAlpha: 0.13,
    hoverFrac,
    onHover: frac => drawBrainAdultCanvases(frac),
  });
}

function renderBrainPlastCard(sel, arms) {
  const el = document.getElementById("brainPlastCard");
  if (!el) return;
  const glu4Arms = arms.filter(a => a.f_plast && a.f_plast.plast_mode === "glu4");
  const gruArms = arms.filter(a => a.f_plast && a.f_plast.plast_mode === "gru2d");
  const mlpArms = arms.filter(a => a.f_plast && a.f_plast.has_fplast);
  const selKey = sel ? armKey(sel) : "";
  const blocks = [];

  const fmtGateQ = (qObj, gn) => {
    const g = qObj && qObj[gn];
    if (!g || g.med === undefined) return "—";
    return `${Number(g.p10).toFixed(2)}/${Number(g.med).toFixed(2)}/${Number(g.p90).toFixed(2)}`;
  };

  if (glu4Arms.length) {
    blocks.push(`<div class="brain-plast-block">
      ${brainHdr(BRAIN_SVG.plasticity, `V5/V5.1 双型 4-GLU + FiLM 分化与四门分位数 (${glu4Arms.length} 臂)`, "点击行锁定焦点臂")}
      <div class="tbl-scroll brain-scroll-sm"><table>
        <thead><tr><th>#</th><th>臂名</th><th>主导型 &amp; type5</th><th>||4-GLU|| (E/I &amp; 分化比)</th><th>||FiLM||</th><th>f_e [p10/med/p90]</th><th>f_W [p10/med/p90]</th><th>i_e / i_W med</th><th>e_hebb / 3f</th><th>清迹 Δe</th></tr></thead>
        <tbody>${glu4Arms.map(a => {
          const fp = a.f_plast || {};
          const dom = fp.dominant_type || (a.live && a.live.inhib_pct > a.live.exc_pct ? "inhib" : "exc");
          const t5 = (fp.type5_params && fp.type5_params[dom]) || {};
          const qg = fp.rollout_gate_quantiles || {};
          const qDom = qg[dom] || qg.overall || qg.all || {};
          const eN = fp.glu4_exc_norm, iN = fp.glu4_inhib_norm;
          const diffR = (eN && iN) ? (Math.abs(eN - iN) / Math.max(1e-6, 0.5 * (eN + iN))).toFixed(2) : "—";
          const normStr = (eN !== null && eN !== undefined && iN !== null && iN !== undefined)
            ? `E:${Number(eN).toFixed(1)} / I:${Number(iN).toFixed(1)} (Δ=${diffR})`
            : fmtNum(fp.glu4_norm);
          const ram = fp.reset_at_modulator || {};
          const clr = ram.clear_trace_on_mod !== undefined && ram.clear_trace_on_mod !== null ? Number(ram.clear_trace_on_mod).toFixed(2) : "—";
          const k = armKey(a);
          return `<tr class="${selKey === k ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td>
            <td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td class="mono"><strong>${dom === "inhib" ? "Inhib" : "Exc"}</strong> sW=${fmtNum(t5.s_W)}</td>
            <td class="mono">${normStr}</td>
            <td class="mono">${fp.film_norm !== null && fp.film_norm !== undefined ? Number(fp.film_norm).toFixed(2) : "—"}</td>
            <td class="mono">${fmtGateQ(qDom, "f_e")}</td>
            <td class="mono">${fmtGateQ(qDom, "f_W")}</td>
            <td class="mono">${qDom.i_e ? Number(qDom.i_e.med).toFixed(2) : "—"} / ${qDom.i_W ? Number(qDom.i_W.med).toFixed(2) : "—"}</td>
            <td class="mono">${fp.e_channel_hebb_corr !== undefined && fp.e_channel_hebb_corr !== null ? Number(fp.e_channel_hebb_corr).toFixed(2) : "—"} / ${fp.quadrant_three_factor_score !== undefined && fp.quadrant_three_factor_score !== null ? Number(fp.quadrant_three_factor_score).toFixed(2) : "—"}</td>
            <td class="mono">${clr}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>
    </div>`);
  }

  if (gruArms.length) {
    blocks.push(`<div class="brain-plast-block">
      ${brainHdr(BRAIN_SVG.plasticity, `V4 原味 2D GRU 四门分位数解析 (${gruArms.length} 臂 · 34D 共享规则)`, "点击行锁定焦点臂")}
      <div class="tbl-scroll brain-scroll-sm"><table>
        <thead><tr><th>#</th><th>臂名</th><th>主导型 &amp; type5</th><th>||GRU||</th><th>z_e [p10/med/p90]</th><th>z_W [p10/med/p90]</th><th>r_e [p10/med/p90]</th><th>r_W [p10/med/p90]</th><th>e_hebb / 3f</th><th>清迹 z_e (0→±0.2)</th></tr></thead>
        <tbody>${gruArms.map(a => {
          const fp = a.f_plast || {};
          const dom = fp.dominant_type || "exc";
          const t5 = (fp.type5_params && fp.type5_params[dom]) || {};
          const qg = fp.rollout_gate_quantiles || {};
          const qDom = qg[dom] || qg.overall || {};
          const rar = fp.reset_at_reward || {};
          const zRst = (rar.z_e_idle_r0 !== undefined && rar.z_e_reward_abs02 !== undefined)
            ? `${Number(rar.z_e_idle_r0).toFixed(2)}→${Number(rar.z_e_reward_abs02).toFixed(2)}` : "—";
          const k = armKey(a);
          return `<tr class="${selKey === k ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td>
            <td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td class="mono"><strong>${dom === "inhib" ? "Inhib" : "Exc"}</strong> sW=${fmtNum(t5.s_W)}</td>
            <td class="mono">${fp.gru_norm !== undefined && fp.gru_norm !== null ? Number(fp.gru_norm).toFixed(2) : "—"}</td>
            <td class="mono">${fmtGateQ(qDom, "z_e")}</td>
            <td class="mono">${fmtGateQ(qDom, "z_W")}</td>
            <td class="mono">${fmtGateQ(qDom, "r_e")}</td>
            <td class="mono">${fmtGateQ(qDom, "r_W")}</td>
            <td class="mono">${fp.e_channel_hebb_corr !== undefined && fp.e_channel_hebb_corr !== null ? Number(fp.e_channel_hebb_corr).toFixed(2) : "—"} / ${fp.quadrant_three_factor_score !== undefined && fp.quadrant_three_factor_score !== null ? Number(fp.quadrant_three_factor_score).toFixed(2) : "—"}</td>
            <td class="mono">${zRst}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>
    </div>`);
  }

  if (mlpArms.length) {
    const typeCols = ["exc", "inhib", "mot"].filter(tk => mlpArms.some(a => a.f_plast.origin_jacobian && Array.isArray(a.f_plast.origin_jacobian[tk])));
    const inNames = ((mlpArms[0].f_plast && mlpArms[0].f_plast.input_names) || ["δ·e", "e", "|e|W", "ρ²W"]).join(", ");
    blocks.push(`<div class="brain-plast-block">
      ${brainHdr(BRAIN_SVG.plasticity, `V2/V3 自由可塑性小网 f_plast 原点雅可比 J0..J3 (${mlpArms.length} 臂)`, `[${escHtml(inNames)}]`)}
      <div class="chart-box"><canvas id="cvBrainFplast" class="plot" style="height:250px;"></canvas></div>
      <div class="tbl-scroll brain-scroll-sm" style="margin-top:8px;"><table>
        <thead><tr><th>#</th><th>臂名</th><th>||base||</th>${typeCols.map(tk => `<th>${tk} 雅可比</th>`).join("")}<th>类型分化比</th></tr></thead>
        <tbody>${mlpArms.map(a => {
          const fp = a.f_plast, oj = fp.origin_jacobian || {};
          const k = armKey(a);
          return `<tr class="${selKey === k ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td><td class="mono"><strong>${escHtml(a.arm)}</strong></td><td class="mono">${(fp.base_norm || 0).toFixed(2)}</td>
            ${typeCols.map(tk => `<td class="mono">[${Array.isArray(oj[tk]) ? oj[tk].map(v => (v >= 0 ? "+" : "") + v.toFixed(2)).join(", ") : "—"}]</td>`).join("")}
            <td class="mono">${(fp.eff_type_diff_ratio || 0).toFixed(3)}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>
    </div>`);
  }

  if (!blocks.length) {
    blocks.push(
      brainHdr(BRAIN_SVG.plasticity, "可塑性规律解析") +
      `<div class="muted">当前筛选臂全部采用固定手写解析可塑性律 (hand)。</div>`
    );
  }
  el.innerHTML = blocks.join("");
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => {
    tr.onclick = () => selectArm(tr.dataset.armKey);
  });
  if (mlpArms.length) drawBrainFplastBars(mlpArms);
}

function drawBrainFplastBars(mlpArms) {
  const cv = document.getElementById("cvBrainFplast");
  if (!cv || !mlpArms.length) return;
  const { ctx, w, h } = setupCanvas(cv);
  const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid"),
        axisCol = cssVar("--axis"), canvasBg = cssVar("--canvas-bg"), accentSoft = cssVar("--accent-soft");
  const monoFont = getComputedStyle(document.body).getPropertyValue("--mono").trim() || "monospace";
  const sansFont = getComputedStyle(document.body).fontFamily;
  const topArms = mlpArms.slice(0, 8);
  const sel = getSelectedArm(false);
  const selK = sel ? armKey(sel) : "";
  const pad = { l: 54, r: 16, t: 32, b: 36 };
  const pw = Math.max(40, w - pad.l - pad.r), ph = Math.max(40, h - pad.t - pad.b);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = canvasBg;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = fg;
  ctx.font = "600 12px " + sansFont;
  ctx.textAlign = "left";
  ctx.fillText(`f_plast Exc 原点雅可比 J0..J3 (Top-${topArms.length})`, pad.l, 18);

  let maxAbs = 0.5;
  for (const a of topArms) {
    const je = (a.f_plast.origin_jacobian && a.f_plast.origin_jacobian.exc) || [];
    for (const v of je) maxAbs = Math.max(maxAbs, Math.abs(v));
  }
  maxAbs *= 1.12;
  const toY = v => pad.t + ph * (0.5 - 0.46 * (v / maxAbs));
  const y0 = toY(0);

  const ticks = typeof niceTicks === "function" ? niceTicks(-maxAbs, maxAbs, 5) : [-maxAbs, 0, maxAbs];
  ctx.font = "10.5px " + monoFont;
  for (const tv of ticks) {
    const py = toY(tv);
    if (py < pad.t - 2 || py > pad.t + ph + 2) continue;
    ctx.strokeStyle = Math.abs(tv) < 1e-6 ? axisCol : grid;
    ctx.lineWidth = Math.abs(tv) < 1e-6 ? 1.15 : 1;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.strokeStyle = axisCol;
    ctx.beginPath(); ctx.moveTo(pad.l - 4, py); ctx.lineTo(pad.l, py); ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.fillText(typeof fmtTickVal === "function" ? fmtTickVal(tv) : tv.toFixed(1), pad.l - 7, py + 3.5);
  }

  ctx.strokeStyle = axisCol;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.stroke();

  const barColors = ["#34d399", "#5b9cf6", "#f0b429", "#f06565"];
  const jLabels = ["J0: δ·e", "J1: e", "J2: |e|W", "J3: ρ²W"];
  ctx.font = "10.5px " + monoFont;
  ctx.textAlign = "left";
  const legStep = Math.min(92, Math.max(66, Math.floor((pw * 0.56) / 4)));
  const legStart = Math.max(pad.l + 240, w - pad.r - legStep * 4);
  if (w > 460) {
    jLabels.forEach((lbl, idx) => {
      const lx = legStart + idx * legStep;
      ctx.fillStyle = barColors[idx];
      ctx.fillRect(lx, 10, 8, 8);
      ctx.fillStyle = muted;
      ctx.fillText(lbl, lx + 12, 18);
    });
  }

  const grpW = pw / topArms.length;
  topArms.forEach((a, gi) => {
    const gx0 = pad.l + gi * grpW;
    const isSel = armKey(a) === selK;
    if (isSel) {
      ctx.fillStyle = accentSoft;
      ctx.fillRect(gx0 + 4, pad.t + 2, grpW - 8, ph - 4);
    }
    const je = (a.f_plast.origin_jacobian && a.f_plast.origin_jacobian.exc) || [0, 0, 0, 0];
    const gx = gx0 + grpW * 0.16;
    const bw = Math.max(4, (grpW * 0.68) / 4);
    for (let k = 0; k < 4; k++) {
      const val = je[k] || 0;
      const vy = toY(val);
      const bh = Math.abs(vy - y0);
      ctx.fillStyle = barColors[k];
      ctx.globalAlpha = isSel ? 1.0 : 0.88;
      ctx.fillRect(gx + k * bw + 1, Math.min(y0, vy), Math.max(3, bw - 2), Math.max(1, bh));
    }
    ctx.globalAlpha = 1.0;
    ctx.fillStyle = isSel ? fg : muted;
    ctx.font = (isSel ? "600 " : "") + "10px " + monoFont;
    ctx.textAlign = "center";
    const maxChars = Math.max(9, Math.min(16, Math.floor((grpW - 10) / 6.4)));
    ctx.fillText("#" + a.rank + " " + a.short_label.slice(0, maxChars), gx0 + grpW * 0.5, pad.t + ph + 16);
  });
  ctx.textAlign = "left";
}

function renderBrainAblationsCard(sel, arms) {
  const el = document.getElementById("brainAblCard");
  if (!el) return;
  const brainKeys = ["no_plast", "freeze_mid_plast", "no_rewire", "zero_glob", "zero_semi", "ablate_inhib", "ablate_mul", "ablate_gate", "ablate_mod", "euclid_topo", "tax_neg005"];
  const activeCols = brainKeys.filter(k => arms.some(a => a.ablations && a.ablations[k]));
  if (!activeCols.length) {
    el.innerHTML =
      brainHdr(BRAIN_SVG.ablation, "脑内机制因果消融热图") +
      `<div class="muted">当前筛选臂无脑内机制消融数据。</div>`;
    return;
  }
  const labels = {
    no_plast: "NoPl (关可塑)", freeze_mid_plast: "FrzM (冻中层)", no_rewire: "NoRew (禁重连)",
    zero_glob: "ZeroG (零全局)", zero_semi: "ZeroS (零核团)", ablate_inhib: "AblI (去抑制)",
    ablate_mul: "AblMul", ablate_gate: "AblGate", ablate_mod: "AblMod",
    euclid_topo: "Euc (纯欧氏)", tax_neg005: "Tax-0.05",
  };
  const legendHtml = `<div class="brain-heat-legend">
    <span class="brain-heat-sw"><span class="brain-heat-box" style="background:rgba(240,101,101,0.34);"></span>负效应</span>
    <span class="brain-heat-sw"><span class="brain-heat-box" style="background:rgba(148,163,184,0.12);"></span>中性 0</span>
    <span class="brain-heat-sw"><span class="brain-heat-box" style="background:rgba(52,211,153,0.32);"></span>正效应</span>
    <span class="mono">* p&lt;0.05 · ** p&lt;0.01 · *** p&lt;0.001</span>
  </div>`;
  const selKey = sel ? armKey(sel) : "";

  el.innerHTML =
    brainHdr(BRAIN_SVG.ablation, "脑内机制因果消融热图（Δ vs 基准）", "点击行锁定焦点臂", legendHtml) +
    `<div class="tbl-scroll brain-scroll-lg"><table class="heat-tbl brain-heat-tbl">
      <thead><tr><th>臂名</th><th>基准</th>${activeCols.map(k => `<th title="${k}">${labels[k] || k}</th>`).join("")}</tr></thead>
      <tbody>${arms.map(a => {
        const sp = verObj(a).spec, sf = sp.score_format, scale = sp.ablation_heat_scale || 0.10;
        const isSel = selKey === armKey(a);
        const cells = activeCols.map(k => {
          const ab = a.ablations && a.ablations[k];
          if (!ab) return `<td class="muted">—</td>`;
          const d = ab.delta;
          const intensity = Math.min(1.0, Math.abs(d) / Math.max(1e-6, scale));
          let bg = "rgba(148, 163, 184, 0.08)";
          let cls = "brain-heat-cell";
          if (d < -1e-4) {
            const alpha = (0.09 + 0.28 * intensity).toFixed(2);
            bg = `rgba(240, 101, 101, ${alpha})`;
          } else if (d > 1e-4) {
            const alpha = (0.09 + 0.26 * intensity).toFixed(2);
            bg = `rgba(52, 211, 153, ${alpha})`;
          } else {
            cls += " neutral";
          }
          if (ab.p_exact < 0.05) cls += " sig";
          const valTxt = fmtDelta1(d, sf);
          const ph = ab.p_holm !== undefined ? `, p_holm=${ab.p_holm.toExponential(1)}` : "";
          return `<td class="hc-td mono"><span class="${cls}" style="background:${bg};" title="${escHtml(a.arm)} | ${k}: score=${fmtScore(ab.score, sf)}, Δ=${valTxt}, p=${ab.p_exact.toExponential(1)}${ph}">${valTxt}${pStars(ab.p_exact)}</span></td>`;
        }).join("");
        return `<tr class="${isSel ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;"><td class="mono">[${a.version.toUpperCase()}] #${a.rank} <strong>${escHtml(a.arm)}</strong></td><td class="mono"><strong>${fmtScore(a.primary_score, sf)}</strong></td>${cells}</tr>`;
      }).join("")}</tbody>
    </table></div>`;
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => { tr.onclick = () => selectArm(tr.dataset.armKey); });
}

function renderBrainExtraCard(sel, arms) {
  const el = document.getElementById("brainExtraCard");
  if (!el) return;
  const exArms = arms.filter(a => a.extra_summary);
  if (!exArms.length) {
    el.innerHTML =
      brainHdr(BRAIN_SVG.scaling, "尺度缩放与损毁加试明细") +
      `<div class="muted">当前筛选臂暂无加试记录。</div>`;
    return;
  }
  const selKey = sel ? armKey(sel) : "";
  el.innerHTML =
    brainHdr(BRAIN_SVG.scaling, `神经元尺度缩放 (N=384 / 768 / 1152) 与 25% 损毁 / 内部 SNR 加试 (${exArms.length} 臂)`, "点击行锁定焦点臂") +
    `<div class="tbl-scroll brain-scroll-sm"><table>
      <thead><tr><th>#</th><th>版本</th><th>冠军臂</th><th>N=384</th><th>N=768</th><th>N=1152</th><th>25% 中层损伤 / Mirror B4 SNR</th></tr></thead>
      <tbody>${exArms.map(a => {
        const sf = verObj(a).spec.score_format;
        const es = a.extra_summary, bs = es.brain_scaling || {}, cols = es.extra_cols || [];
        const brainCol = cols.find(c => c.key === "lesion_25" || c.key === "mirror_b4_snr") || cols[cols.length - 1];
        const k = armKey(a);
        return `<tr class="${selKey === k ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;">
          <td class="mono">#${a.rank}</td>
          <td class="mono">${a.version.toUpperCase()}</td>
          <td class="mono"><strong>${escHtml(a.arm)}</strong></td>
          <td class="mono">${fmtScore(bs["384"], sf)}</td>
          <td class="mono">${fmtScore(bs["768"], sf)}</td>
          <td class="mono">${fmtScore(bs["1152"], sf)}</td>
          <td class="mono">${brainCol ? escHtml(brainCol.text) : "—"}</td>
        </tr>`;
      }).join("")}</tbody>
    </table></div>`;
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => { tr.onclick = () => selectArm(tr.dataset.armKey); });
}
"""
