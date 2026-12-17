"""World domain page module (`World` — Environment Contract, 2D PondWorld Replay, Submetrics, World Ablations & Body Contrast)."""

from __future__ import annotations


def get_world_page_css() -> str:
    return r"""
  .world-bento-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 900px) {
    .world-bento-3 { grid-template-columns: 1fr; }
  }
  .world-bento-card {
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
  }
  .world-bento-val {
    font-size: 13px;
    font-weight: 700;
    color: var(--fg);
    line-height: 1.35;
    word-break: break-word;
  }
  .world-bento-desc {
    font-size: 11px;
    color: var(--fg-secondary);
    line-height: 1.45;
  }
  .world-hdr-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--accent);
    margin-right: 6px;
    vertical-align: -2px;
  }

  /* Stage-0 Baseline Skyline Matrix */
  .world-skyline-wrap {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
  }
  .world-skyline-hdr {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }
  .world-skyline-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 6px;
  }
  .world-sky-cell {
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .world-sky-cell.is-oracle {
    border-color: rgba(91, 156, 246, 0.42);
    background: var(--accent-soft);
  }
  .world-sky-name {
    font-size: 11px;
    font-weight: 600;
    color: var(--fg);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .world-sky-row {
    display: grid;
    grid-template-columns: 26px 1fr 56px;
    align-items: center;
    gap: 5px;
    font-size: 10.5px;
  }
  .world-sky-track {
    height: 5px;
    border-radius: 999px;
    background: var(--border);
    overflow: hidden;
  }
  .world-sky-fill {
    height: 100%;
    border-radius: 999px;
  }

  /* 2D PondWorld Theater & Kinematics Split */
  .pond-wrap {
    display: grid;
    grid-template-columns: minmax(340px, 436px) minmax(0, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 980px) {
    .pond-wrap { grid-template-columns: 1fr; }
  }
  .pond-theater-col {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .pond-theater-box {
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    overflow: hidden;
    background: var(--bg-soft);
  }
  .pond-canvas {
    width: 100%;
    max-width: 436px;
    aspect-ratio: 1 / 1;
    display: block;
    background: var(--pond-bg);
  }
  .pond-player-bar {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 8px 10px;
    background: var(--bg-elev);
    border-top: 1px solid var(--border);
  }
  .pond-ctrl-row {
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .pond-play-btn {
    min-width: 72px;
    height: 28px;
    font-weight: 600;
  }
  .pond-spd-sel {
    height: 28px;
    padding: 0 6px;
    font-family: var(--mono);
    font-size: 11px;
  }
  .pond-scrub {
    flex: 1 1 auto;
    min-width: 90px;
    margin: 0;
  }
  .pond-hud {
    font-size: 11px;
    color: var(--fg-secondary);
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .pond-meta {
    font-size: 11px;
    color: var(--muted);
    line-height: 1.45;
  }
  .pond-kin-col {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .pond-kin-hdr {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 8px;
  }
  .world-kin-scroll {
    max-height: 495px;
  }
  .world-sub-scroll {
    max-height: 460px;
  }
  .world-abl-scroll {
    max-height: 460px;
  }
  .world-extra-scroll {
    max-height: 420px;
  }

  /* Homeostasis Reserves */
  .reserve-bars {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .reserve-card {
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
  }
  .res-track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: var(--border);
    overflow: hidden;
    margin-top: 4px;
  }
  .res-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.08s linear;
  }
  .res-sat-mark {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 65%;
    width: 2px;
    background: var(--warn);
  }

  /* Dual-Theme Diverging Heatmap Cells */
  .hm-cell {
    font-variant-numeric: tabular-nums;
    transition: filter 0.1s ease;
  }
  .hm-neg {
    background: rgba(240, 101, 101, var(--hm-a, 0.14));
    color: var(--fg);
  }
  .hm-neg-hi {
    background: rgba(240, 101, 101, var(--hm-a, 0.34));
    color: #fecaca;
    font-weight: 600;
  }
  .hm-pos {
    background: rgba(52, 211, 153, var(--hm-a, 0.14));
    color: var(--fg);
  }
  .hm-pos-hi {
    background: rgba(52, 211, 153, var(--hm-a, 0.32));
    color: #a7f3d0;
    font-weight: 600;
  }
  body.light .hm-neg {
    background: rgba(220, 38, 38, var(--hm-a, 0.09));
    color: var(--fg);
  }
  body.light .hm-neg-hi {
    background: rgba(220, 38, 38, var(--hm-a, 0.22));
    color: #991b1b;
    font-weight: 600;
  }
  body.light .hm-pos {
    background: rgba(5, 150, 105, var(--hm-a, 0.09));
    color: var(--fg);
  }
  body.light .hm-pos-hi {
    background: rgba(5, 150, 105, var(--hm-a, 0.22));
    color: #065f46;
    font-weight: 600;
  }
  .world-hm-legend {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .world-hm-swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    vertical-align: -1px;
    margin-right: 3px;
  }
"""


def get_world_page_html() -> str:
    return r"""
  <!-- Page 3: World Environment Domain -->
  <section id="page-world" class="panel-hidden">
    <div class="card" id="worldSpecCard" style="margin-bottom:12px;"></div>
    <div id="worldPondSection" style="margin-bottom:12px;"></div>
    <div class="card" id="worldSubmetricsCard" style="margin-bottom:12px;"></div>
    <div class="card" id="worldAblCard" style="margin-bottom:12px;"></div>
    <div class="card" id="worldCrossBodyCard"></div>
  </section>
"""


def get_world_page_js() -> str:
    return r"""
const WORLD_SVG = {
  globe: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="5.75"/><path d="M2.5 8h11M8 2.25c1.8 1.6 2.5 3.6 2.5 5.75s-.7 4.15-2.5 5.75M8 2.25C6.2 3.85 5.5 5.85 5.5 8s.7 4.15 2.5 5.75"/></svg>',
  radar: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="5.75"/><circle cx="8" cy="8" r="2.2"/><path d="M8 2.25v2.2M13.75 8h-2.2"/></svg>',
  table: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2.5" width="12" height="11" rx="1.5"/><path d="M2 6h12M6.2 6v7.5"/></svg>',
  grid: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/></svg>',
  bars: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 13.5h12"/><rect x="3" y="7.5" width="2.5" height="6" rx="0.5"/><rect x="6.75" y="4" width="2.5" height="9.5" rx="0.5"/><rect x="10.5" y="6" width="2.5" height="7.5" rx="0.5"/></svg>',
  play: '<svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="4,2.5 13,8 4,13.5"/></svg>',
  pause: '<svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="3.5" y="2.5" width="3" height="11" rx="0.8"/><rect x="9.5" y="2.5" width="3" height="11" rx="0.8"/></svg>',
};

function renderWorldPage() {
  const arms = filteredArms();
  const sel = getSelectedArm(false);
  const pondSel = getSelectedArm(true);
  renderWorldSpecCard(sel, arms);
  renderWorldPondReplay(pondSel, arms);
  renderWorldSubmetricsCard(sel, arms);
  renderWorldAblationsCard(sel, arms);
  renderWorldCrossBodyCard(sel, arms);
}

function renderWorldSpecCard(sel, arms) {
  const el = document.getElementById("worldSpecCard");
  if (!el) return;
  const wCat = (DATA.catalogs && DATA.catalogs.worlds) || {};
  const wid = sel ? sel.world_id : "pond_v5";
  const wSpec = wCat[wid] || {};
  const vSp = sel ? verObj(sel).spec : {};
  const v51Pending = DATA.catalogs && DATA.catalogs.pending_versions && DATA.catalogs.pending_versions.v51;

  let baselineHtml = "";
  if (v51Pending && v51Pending.pond_baselines && v51Pending.pond_baselines.cases && (wid === "pond_homeostat" || wid === "pond_v5")) {
    const pfCase = v51Pending.pond_baselines.cases.postanh_fish || {};
    const lfCase = v51Pending.pond_baselines.cases.lif_fish || {};
    const ctrls = ["oracle_homeostat", "oracle_slow120", "chase_any", "chase_need_fixed", "chase_odor_a", "still", "blind_rand", "blind_sat"];
    let maxAbs = 0.01;
    for (const c of ctrls) {
      maxAbs = Math.max(maxAbs, Math.abs(Number(pfCase[c] || 0)), Math.abs(Number(lfCase[c] || 0)));
    }
    const barRow = (tag, val, posCol) => {
      const num = Number(val || 0);
      const pct = Math.min(100, Math.max(2, (Math.abs(num) / maxAbs) * 100));
      const fillCol = num >= 0 ? posCol : "var(--danger)";
      return `<div class="world-sky-row">
        <span class="muted mono">${tag}</span>
        <div class="world-sky-track"><div class="world-sky-fill" style="width:${pct.toFixed(1)}%;background:${fillCol};"></div></div>
        <span class="mono" style="text-align:right;color:${num < 0 ? "var(--danger)" : "var(--fg-secondary)"};">${fmtScore(num, "score")}</span>
      </div>`;
    };
    baselineHtml = `
      <div class="world-skyline-wrap">
        <div class="world-skyline-hdr">
          <div>
            <span class="card-title" style="font-size:12px;">PondWorld-V5.1 Stage-0 参考控制器天际线</span>
            <span class="card-sub">EVAL 5201..5220 · 实测基线对照</span>
          </div>
          <div class="world-hm-legend">
            <span><span class="world-hm-swatch" style="background:var(--accent);"></span>pos (postanh_fish)</span>
            <span><span class="world-hm-swatch" style="background:var(--accent-2);"></span>lif (lif_fish)</span>
            <span><span class="world-hm-swatch" style="background:var(--danger);"></span>负分惩罚</span>
          </div>
        </div>
        <div class="world-skyline-grid">
          ${ctrls.map(c => `
            <div class="world-sky-cell ${c.startsWith("oracle_") ? "is-oracle" : ""}">
              <div class="world-sky-name mono" title="${escHtml(c)}">${escHtml(c)}</div>
              ${barRow("pos", pfCase[c], "var(--accent)")}
              ${barRow("lif", lfCase[c], "var(--accent-2)")}
            </div>`).join("")}
        </div>
      </div>`;
  }

  const bodiesTxt = (wSpec.supported_bodies || ["fish", "jelly"]).map(fmtBodyLabel).join(" / ");
  const cudaChip = wSpec.has_cuda_snippet ? `<span class="chip-sm mono" style="margin-left:4px;">CUDA 融合核</span>` : "";
  const rewBadge = wSpec.provides_external_r_env
    ? `<span class="dot-status dot-warn"></span>外注 r_env`
    : `<span class="dot-status dot-good"></span>零外部 r_env`;

  el.innerHTML = `
    <div class="card-hdr">
      <div>
        <span class="world-hdr-icon">${WORLD_SVG.globe}</span>
        <span class="card-title">World 世界环境规格、端口契约与天际线对照</span>
        <span class="card-sub">焦点环境: <span class="mono">${escHtml(wid)}</span> · 筛选 ${arms.length} 臂</span>
      </div>
    </div>
    <div class="world-bento-3">
      <div class="world-bento-card">
        <div class="kpi-lbl">环境族 / 时域</div>
        <div class="world-bento-val mono">${escHtml(wSpec.display_name || wid)}</div>
        <div class="world-bento-desc">类型: <span class="mono">${escHtml(wSpec.world_kind || vSp.world_kind || "pond")}</span> · 时域 <span class="mono">T=${wSpec.horizon_ticks || 7200}</span>${cudaChip}</div>
      </div>
      <div class="world-bento-card">
        <div class="kpi-lbl">端口契约 &amp; 外部 r_env</div>
        <div class="world-bento-val mono">${wSpec.n_sens_ports || 20} 感官 → ${wSpec.n_out_ports || 4} 输出 · ${rewBadge}</div>
        <div class="world-bento-desc">${escHtml(wSpec.port_contract || vSp.world_family || "")}</div>
      </div>
      <div class="world-bento-card">
        <div class="kpi-lbl">支持机身 &amp; 随机基线</div>
        <div class="world-bento-val mono">${escHtml(bodiesTxt)} · 随机基线 ${fmtScore(vSp.random_baseline ?? 0, vSp.score_format || "score")}</div>
        <div class="world-bento-desc">${escHtml(wSpec.description || "")}</div>
      </div>
    </div>
    ${baselineHtml}`;
}

function renderWorldPondReplay(sel, arms) {
  const pSec = document.getElementById("worldPondSection");
  if (!pSec) return;
  const trArms = arms.filter(a => a.traj_compact);
  if (!trArms.length) {
    stopPond();
    pSec.innerHTML = `<div class="card"><div class="callout-subtle"><strong>2D PondWorld 轨迹回放</strong> · 当前筛选臂无连续 2D 池塘轨迹数据（<code>V0–V2</code> 为离散脉冲世界，或回退源未携带逐帧轨迹）。</div></div>`;
    return;
  }

  if (!trArms.some(a => armKey(a) === state.pondArmKey)) {
    state.pondArmKey = (sel && sel.traj_compact) ? armKey(sel) : armKey(trArms[0]);
    state.pondFrame = 0;
  }
  const curA = trArms.find(a => armKey(a) === state.pondArmKey) || trArms[0];
  const kinArms = arms.filter(a => a.kinematics);
  const playHtml = state.pondPlaying
    ? `${WORLD_SVG.pause}<span>暂停</span>`
    : `${WORLD_SVG.play}<span>播放</span>`;

  pSec.innerHTML = `<div class="card">
    <div class="card-hdr">
      <div>
        <span class="world-hdr-icon">${WORLD_SVG.radar}</span>
        <span class="card-title">PondWorld 2D 池塘行为交互回放 &amp; 运动学审计</span>
        <span class="card-sub mono">${escHtml(curA.world_id)} · ${escHtml(fmtBodyLabel(curA.body))} · Δt=${curA.traj_compact.tick_step || 12}</span>
      </div>
      <div class="ctl-grp">
        <select id="worldPondArmSel" aria-label="选择回放臂">${trArms.map(a => {
          const sp = verObj(a).spec;
          return `<option value="${escHtml(armKey(a))}" ${armKey(a) === state.pondArmKey ? "selected" : ""}>[${a.version.toUpperCase()}] #${a.rank} ${escHtml(a.arm)} (${fmtScore(a.primary_score, sp.score_format)})</option>`;
        }).join("")}</select>
      </div>
    </div>
    <div class="pond-wrap">
      <div class="pond-theater-col">
        <div class="pond-theater-box">
          <canvas id="cvWorldPond" class="pond-canvas" style="height:428px;"></canvas>
          <div class="pond-player-bar">
            <div class="pond-ctrl-row">
              <button type="button" class="btn sm pond-play-btn ${state.pondPlaying ? "active" : ""}" id="worldPondPlayBtn">${playHtml}</button>
              <select id="worldPondSpdSel" class="pond-spd-sel" aria-label="回放倍速">
                <option value="1" ${state.pondSpeed === 1 ? "selected" : ""}>1x</option>
                <option value="3" ${state.pondSpeed === 3 ? "selected" : ""}>3x</option>
                <option value="6" ${state.pondSpeed === 6 ? "selected" : ""}>6x</option>
              </select>
              <input type="range" id="worldPondScrub" class="pond-scrub" min="0" max="${curA.traj_compact.t.length - 1}" value="${state.pondFrame}" aria-label="轨迹进度" />
            </div>
            <div id="worldPondHud" class="mono pond-hud">t=0000/7200</div>
          </div>
        </div>
        <div id="worldPondReserves"></div>
        <div id="worldPondMeta" class="pond-meta"></div>
      </div>
      <div class="pond-kin-col">
        <div class="pond-kin-hdr">
          <strong style="font-size:12.5px;">${kinArms.length} 臂运动学：Orthokinesis (毒/食速度比) &amp; 趋化余弦 cos(→食/毒)</strong>
          <span class="muted" style="font-size:11px;">点击行切换左侧回放并全局锁定</span>
        </div>
        <div class="tbl-scroll world-kin-scroll">
          <table>
            <thead><tr><th>#</th><th>臂名</th><th>食上速度</th><th>空地速度</th><th>毒上速度</th><th>毒/食比</th><th>cos(→食)</th><th>cos(→毒)</th><th>滞食%</th><th>滞毒%</th></tr></thead>
            <tbody>${kinArms.map(a => {
              const k = a.kinematics, ak = armKey(a);
              const ratioCol = k.orthokinesis_ratio >= 2.0 ? "color:var(--good);" : "";
              const cosFCol = k.cos_to_food > 0.05 ? "color:var(--good);" : (k.cos_to_food < -0.05 ? "color:var(--danger);" : "");
              return `<tr class="${ak === state.pondArmKey ? "row-selected" : ""}" style="cursor:pointer;" data-pa="${escHtml(ak)}">
                <td class="mono">#${a.rank}</td>
                <td class="mono">[${a.version.toUpperCase()}] ${escHtml(a.short_label)}</td>
                <td class="mono">${k.speed_food.toFixed(4)}</td>
                <td class="mono">${k.speed_idle.toFixed(4)}</td>
                <td class="mono">${k.speed_poison.toFixed(4)}</td>
                <td class="mono" style="${ratioCol}"><strong>${k.orthokinesis_ratio.toFixed(2)}×</strong></td>
                <td class="mono" style="${cosFCol}">${k.cos_to_food >= 0 ? "+" : ""}${k.cos_to_food.toFixed(3)}</td>
                <td class="mono">${k.cos_to_poison >= 0 ? "+" : ""}${k.cos_to_poison.toFixed(3)}</td>
                <td class="mono">${k.food_pct.toFixed(1)}%</td>
                <td class="mono">${k.poison_pct.toFixed(1)}%</td>
              </tr>`;
            }).join("")}</tbody>
          </table>
        </div>
      </div>
    </div>
  </div>`;

  document.getElementById("worldPondArmSel").onchange = e => {
    selectArm(e.target.value);
  };
  document.getElementById("worldPondSpdSel").onchange = e => {
    state.pondSpeed = parseInt(e.target.value, 10) || 3;
  };
  document.getElementById("worldPondScrub").oninput = e => {
    state.pondFrame = parseInt(e.target.value, 10) || 0;
    drawWorldPondFrame();
  };
  document.getElementById("worldPondPlayBtn").onclick = () => {
    if (state.pondPlaying) {
      stopPond();
      renderWorldPondReplay(getSelectedArm(true), filteredArms());
      return;
    }
    state.pondPlaying = true;
    const btn = document.getElementById("worldPondPlayBtn");
    if (btn) {
      btn.classList.add("active");
      btn.innerHTML = `${WORLD_SVG.pause}<span>暂停</span>`;
    }
    state.pondTimer = setInterval(() => {
      const a = allArmsFlat().find(x => armKey(x) === state.pondArmKey);
      if (!a || !a.traj_compact) return;
      const n = a.traj_compact.t.length;
      state.pondFrame = (state.pondFrame + state.pondSpeed) % n;
      const sc = document.getElementById("worldPondScrub");
      if (sc) sc.value = String(state.pondFrame);
      drawWorldPondFrame();
    }, 65);
  };
  pSec.querySelectorAll("tr[data-pa]").forEach(tr => {
    tr.onclick = () => selectArm(tr.dataset.pa);
  });
  drawWorldPondFrame();
}

function drawWorldPondFrame() {
  const cv = document.getElementById("cvWorldPond");
  const a = allArmsFlat().find(x => armKey(x) === state.pondArmKey);
  if (!cv || !a || !a.traj_compact) return;

  const side = Math.max(300, Math.min(436, Math.round(cv.clientWidth || 428)));
  cv.style.height = side + "px";
  const tr = a.traj_compact;
  const f = Math.max(0, Math.min(tr.t.length - 1, state.pondFrame));
  const { ctx, w, h } = setupCanvas(cv);

  const isLight = document.body.classList.contains("light");
  const pondBg = cssVar("--pond-bg");
  const pondGrid = cssVar("--pond-grid");
  const fg = cssVar("--fg");
  const muted = cssVar("--muted");
  const borderStrong = cssVar("--border-strong");
  const warn = cssVar("--warn");
  const monoFont = getComputedStyle(document.body).getPropertyValue("--mono").trim() || "monospace";
  const sansFont = getComputedStyle(document.body).fontFamily;

  const sz = Math.min(w, h) - 24;
  const ox = (w - sz) * 0.5, oy = (h - sz) * 0.5;
  const px = vx => ox + (vx + 1) * 0.5 * sz;
  const py = vy => oy + (1 - (vy + 1) * 0.5) * sz;

  const vFog = tr.v_fog[f], uSea = tr.u_season[f], sVal = tr.polarity * uSea;
  const isHomeo = Boolean(tr.has_homeostasis && tr.s1 && tr.s2);
  const s1v = isHomeo ? tr.s1[f] : 0, s2v = isHomeo ? tr.s2[f] : 0;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pondBg;
  ctx.fillRect(0, 0, w, h);

  // Arena coordinate grid & outer frame
  ctx.strokeStyle = pondGrid;
  ctx.lineWidth = 1;
  for (const g of [-0.5, 0, 0.5]) {
    const gx = px(g), gy = py(g);
    ctx.beginPath(); ctx.moveTo(gx, oy); ctx.lineTo(gx, oy + sz); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ox, gy); ctx.lineTo(ox + sz, gy); ctx.stroke();
  }
  ctx.strokeStyle = borderStrong;
  ctx.strokeRect(ox, oy, sz, sz);

  // Soft-wall boundary |p|=0.85
  ctx.save();
  ctx.strokeStyle = isLight ? "rgba(71, 85, 105, 0.36)" : "rgba(148, 163, 184, 0.32)";
  ctx.setLineDash([4, 4]);
  const wMargin = 0.85 * 0.5 * sz;
  ctx.strokeRect(ox + (sz * 0.5 - wMargin), oy + (sz * 0.5 - wMargin), wMargin * 2, wMargin * 2);
  ctx.setLineDash([]);
  ctx.fillStyle = muted;
  ctx.font = "9.5px " + monoFont;
  ctx.textAlign = "left";
  ctx.fillText("|p|=0.85", ox + sz * 0.5 - wMargin + 5, oy + sz * 0.5 - wMargin + 12);
  ctx.restore();

  // Fog atmospheric veil
  if (vFog < 0.99) {
    const fogAlpha = (isLight ? 0.38 : 0.48) * (1 - vFog);
    ctx.fillStyle = isLight
      ? `rgba(148, 163, 184, ${fogAlpha.toFixed(2)})`
      : `rgba(15, 23, 42, ${fogAlpha.toFixed(2)})`;
    ctx.fillRect(ox, oy, sz, sz);
    if (vFog < 0.92) {
      ctx.save();
      ctx.fillStyle = isLight ? "rgba(255,255,255,0.82)" : "rgba(15,19,26,0.78)";
      ctx.strokeStyle = borderStrong;
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") ctx.roundRect(ox + sz - 84, oy + 6, 78, 18, 9);
      else ctx.rect(ox + sz - 84, oy + 6, 78, 18);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = muted;
      ctx.font = "10px " + monoFont;
      ctx.textAlign = "center";
      ctx.fillText(`FOG v=${vFog.toFixed(2)}`, ox + sz - 45, oy + 18);
      ctx.restore();
    }
  }

  // Midlife binding flip banner (no coarse emoji)
  const curT = tr.t[f];
  if (isHomeo && curT >= 3550 && curT <= 3680) {
    ctx.save();
    ctx.fillStyle = isLight ? "rgba(245, 158, 11, 0.16)" : "rgba(240, 180, 41, 0.18)";
    ctx.fillRect(ox + 1, oy + 1, sz - 2, 22);
    ctx.fillStyle = warn;
    ctx.beginPath();
    ctx.arc(ox + 12, oy + 12, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "600 10.5px " + sansFont;
    ctx.textAlign = "left";
    ctx.fillText("中寿气味-营养绑定反转区 [t=3585..3615]", ox + 20, oy + 15.5);
    ctx.restore();
  }

  // Food / Poison patches with soft radial gradient aura
  const rEatPx = 0.48 * 0.5 * sz;
  for (let m = 0; m < 6; m++) {
    const cx = px(tr.cx[f][m]), cy = py(tr.cy[f][m]), en = tr.E[f][m];
    let isGood, lbl;
    if (isHomeo) {
      const givesN1 = (m < 3) ? (sVal >= 0) : (sVal < 0);
      const resVal = givesN1 ? s1v : s2v;
      const otherVal = givesN1 ? s2v : s1v;
      isGood = resVal < 0.65 && resVal <= otherVal + 0.05;
      lbl = (m < 3 ? "A" : "B") + (m % 3) + (givesN1 ? "·N1" : "·N2") + (resVal >= 0.65 ? "!" : "");
    } else {
      isGood = (m < 3) ? (sVal >= 0) : (sVal < 0);
      lbl = (m < 3 ? "A" : "B") + (m % 3) + (isGood ? "+" : "-");
    }

    const rgb = isGood
      ? (isLight ? "5, 150, 105" : "16, 185, 129")
      : (isLight ? "220, 38, 38" : "239, 68, 68");
    const coreHex = isGood
      ? (isLight ? "#059669" : "#10b981")
      : (isLight ? "#dc2626" : "#ef4444");

    // Eating radius subtle ring
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, rEatPx, 0, Math.PI * 2);
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = `rgba(${rgb}, ${isLight ? 0.28 : 0.22})`;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    // Radial gradient aura
    const coreR = Math.max(5.5, 13.0 * en);
    const auraR = Math.max(16, 36 * en);
    const grad = ctx.createRadialGradient(cx, cy, coreR * 0.25, cx, cy, auraR);
    grad.addColorStop(0, `rgba(${rgb}, ${(0.42 + 0.36 * en).toFixed(2)})`);
    grad.addColorStop(0.45, `rgba(${rgb}, ${(0.16 + 0.14 * en).toFixed(2)})`);
    grad.addColorStop(1, `rgba(${rgb}, 0)`);
    ctx.beginPath();
    ctx.arc(cx, cy, auraR, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();

    // Solid core & crisp outline
    ctx.beginPath();
    ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
    ctx.fillStyle = coreHex;
    ctx.globalAlpha = 0.45 + 0.50 * en;
    ctx.fill();
    ctx.globalAlpha = 1.0;
    ctx.strokeStyle = pondBg;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    // High-contrast label with halo
    ctx.save();
    ctx.font = "600 10px " + monoFont;
    ctx.textAlign = "center";
    const ly = cy - coreR - 5;
    ctx.lineWidth = 3;
    ctx.strokeStyle = pondBg;
    ctx.strokeText(lbl, cx, ly);
    ctx.fillStyle = isGood
      ? (isLight ? "#065f46" : "#6ee7b7")
      : (isLight ? "#991b1b" : "#fca5a5");
    ctx.fillText(lbl, cx, ly);
    ctx.restore();
  }

  // Segmented fading trajectory trail (tail 0.15 -> head 0.95)
  const trailSteps = 26;
  const t0 = Math.max(0, f - trailSteps);
  const trailHex = isLight ? "#0284c7" : "#38bdf8";
  if (f > t0) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = trailHex;
    const span = Math.max(1, f - t0);
    for (let k = t0; k < f; k++) {
      const frac = (k - t0 + 1) / span;
      ctx.globalAlpha = 0.15 + 0.80 * frac;
      ctx.lineWidth = 1.2 + 1.5 * frac;
      ctx.beginPath();
      ctx.moveTo(px(tr.x[k]), py(tr.y[k]));
      ctx.lineTo(px(tr.x[k + 1]), py(tr.y[k + 1]));
      ctx.stroke();
    }
    ctx.restore();
  }

  // Agent body glyph (fish directional arrow vs jelly omnidirectional pulse)
  const bx = px(tr.x[f]), by = py(tr.y[f]), th = tr.th[f];
  const agentCol = isLight ? "#d97706" : "#fbbf24";
  const agentStroke = isLight ? "#111827" : "#0c0e12";
  ctx.save();
  if (a.body === "fish") {
    const ang = -th;
    ctx.translate(bx, by);
    ctx.rotate(ang);
    // Subtle outer glow
    ctx.beginPath();
    ctx.arc(0, 0, 11, 0, Math.PI * 2);
    ctx.fillStyle = isLight ? "rgba(217, 119, 6, 0.16)" : "rgba(251, 191, 36, 0.18)";
    ctx.fill();
    // Sleek directional chevron arrow
    ctx.beginPath();
    ctx.moveTo(11, 0);
    ctx.lineTo(-6.5, -5.8);
    ctx.lineTo(-3.5, 0);
    ctx.lineTo(-6.5, 5.8);
    ctx.closePath();
    ctx.fillStyle = agentCol;
    ctx.fill();
    ctx.strokeStyle = agentStroke;
    ctx.lineWidth = 1.4;
    ctx.stroke();
  } else {
    // Jelly omnidirectional pulsing concentric glyph
    const pulseR = 11 + 3.2 * Math.sin(f * 0.45);
    ctx.beginPath();
    ctx.arc(bx, by, pulseR, 0, Math.PI * 2);
    ctx.strokeStyle = isLight ? "rgba(217, 119, 6, 0.45)" : "rgba(251, 191, 36, 0.42)";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(bx, by, 6.5, 0, Math.PI * 2);
    ctx.fillStyle = agentCol;
    ctx.fill();
    ctx.strokeStyle = agentStroke;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(bx, by, 2.1, 0, Math.PI * 2);
    ctx.fillStyle = fg;
    ctx.fill();
  }
  ctx.restore();

  const hud = document.getElementById("worldPondHud");
  if (hud) {
    const tStr = String(curT).padStart(4, "0");
    const uStr = (uSea >= 0 ? "+" : "") + uSea.toFixed(2);
    const rStr = (tr.r[f] >= 0 ? "+" : "") + tr.r[f].toFixed(3);
    const extra = isHomeo ? ` | S1=${s1v.toFixed(2)} S2=${s2v.toFixed(2)}` : ` | fog=${vFog.toFixed(2)}`;
    hud.textContent = `t=${tStr}/7200 | season=${uStr}${extra} | r=${rStr}`;
  }
  const resEl = document.getElementById("worldPondReserves");
  if (resEl) {
    if (isHomeo) {
      const c1 = s1v >= 0.65 ? "var(--danger)" : (s1v < 0.40 ? "var(--warn)" : "var(--accent-2)");
      const c2 = s2v >= 0.65 ? "var(--danger)" : (s2v < 0.40 ? "var(--warn)" : "var(--accent-2)");
      resEl.innerHTML = `<div class="reserve-bars">
        <div class="reserve-card"><div class="mono" style="font-size:11px;">储备 S1 = <strong>${s1v.toFixed(3)}</strong> <span class="muted">(胀满线 0.65)</span></div><div class="res-track"><div class="res-fill" style="width:${(s1v * 100).toFixed(1)}%;background:${c1};"></div><div class="res-sat-mark"></div></div></div>
        <div class="reserve-card"><div class="mono" style="font-size:11px;">储备 S2 = <strong>${s2v.toFixed(3)}</strong> <span class="muted">(胀满线 0.65)</span></div><div class="res-track"><div class="res-fill" style="width:${(s2v * 100).toFixed(1)}%;background:${c2};"></div><div class="res-sat-mark"></div></div></div>
      </div>`;
    } else {
      resEl.innerHTML = "";
    }
  }
  const meta = document.getElementById("worldPondMeta");
  if (meta) {
    const bodyDesc = a.body === "jelly" ? "水母全向脉冲" : "游鱼前向箭头";
    meta.innerHTML = isHomeo
      ? `<span class="mono">世界#${tr.world_seed} (s0=${tr.polarity >= 0 ? "+1" : "-1"})</span> · <span class="dot-status dot-good"></span>紧缺营养 · <span class="dot-status dot-danger"></span>胀满毒物 · 橙线=0.65胀满 · ${bodyDesc}`
      : `<span class="mono">世界#${tr.world_seed} (s0=${tr.polarity >= 0 ? "+1" : "-1"})</span> · <span class="dot-status dot-good"></span>食物 · <span class="dot-status dot-danger"></span>毒物 · 虚框=|p|&gt;0.85软墙 · ${bodyDesc}`;
  }
}

function renderWorldSubmetricsCard(sel, arms) {
  const el = document.getElementById("worldSubmetricsCard");
  if (!el || !arms.length) { if (el) el.innerHTML = ""; return; }
  const homeoArms = arms.filter(a => a.submetrics && a.submetrics.mean_min_reserve !== undefined);
  const pondArms = arms.filter(a => verObj(a).spec.world_kind === "pond" && !(a.submetrics && a.submetrics.mean_min_reserve !== undefined));
  const ep3Arms = arms.filter(a => verObj(a).spec.world_kind !== "pond");
  const blocks = [];

  if (homeoArms.length) {
    blocks.push(`
      <div class="card-hdr" style="margin-bottom:6px;">
        <div><span class="world-hdr-icon">${WORLD_SVG.table}</span><span class="card-title">PondWorld-V5.1 双营养稳态分项指标</span><span class="card-sub">${homeoArms.length} 臂</span></div>
      </div>
      <div class="tbl-scroll world-sub-scroll" style="margin-bottom:12px;"><table>
        <thead><tr><th>#</th><th>臂名</th><th>J_life</th><th>S0</th><th>S1</th><th>MinS</th><th>Rev240</th><th>S_min均值</th><th>平衡度</th><th>过载 Bloat</th><th>需求切换</th><th>按需选择度</th><th>速度 / 撞墙%</th></tr></thead>
        <tbody>${homeoArms.map(a => {
          const sm = a.submetrics;
          return `<tr class="${sel && armKey(sel) === armKey(a) ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td><td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td class="mono">${fmtScore(a.primary_score, "score")}</td>
            <td class="mono">${fmtStageScore(sm.s0, "score")}</td><td class="mono">${fmtStageScore(sm.s1, "score")}</td><td class="mono">${fmtStageScore(sm.min_season, "score")}</td>
            <td class="mono">${fmtStageScore(sm.revisit_240, "score")}</td>
            <td class="mono">${fmtNum(sm.mean_min_reserve)}</td><td class="mono">${fmtNum(sm.mean_reserve_balance)}</td>
            <td class="mono">${fmtNum(sm.bloat_total)}</td><td class="mono">${Number(sm.need_switches || 0).toFixed(1)}</td>
            <td class="mono">${fmtStageScore(sm.need_match_selectivity, "score")}</td>
            <td class="mono">${Number(sm.mean_speed || 0).toFixed(4)} / ${(Number(sm.wall_frac || 0) * 100).toFixed(1)}%</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>`);
  }

  if (pondArms.length) {
    blocks.push(`
      <div class="card-hdr" style="margin-bottom:6px;">
        <div><span class="world-hdr-icon">${WORLD_SVG.table}</span><span class="card-title">PondWorld-V3/V4/V5 季节与浓雾分项指标</span><span class="card-sub">${pondArms.length} 臂</span></div>
      </div>
      <div class="tbl-scroll world-sub-scroll" style="margin-bottom:12px;"><table>
        <thead><tr><th>#</th><th>版本</th><th>臂名</th><th>J_life</th><th>S0 / S1 / S2</th><th>MinSeason</th><th>Rev240</th><th>晴朗 Clear</th><th>浓雾 Fog</th><th>选择度</th><th>耗竭斑块</th><th>速度 / 撞墙%</th></tr></thead>
        <tbody>${pondArms.map(a => {
          const sm = a.submetrics;
          return `<tr class="${sel && armKey(sel) === armKey(a) ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td><td class="mono">${a.version.toUpperCase()}</td><td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td class="mono">${fmtScore(a.primary_score, "score")}</td>
            <td class="mono">${fmtStageScore(sm.s0, "score")} / ${fmtStageScore(sm.s1, "score")} / ${fmtStageScore(sm.s2, "score")}</td>
            <td class="mono">${fmtStageScore(sm.min_season, "score")}</td><td class="mono">${fmtStageScore(sm.revisit_240, "score")}</td>
            <td class="mono">${fmtStageScore(sm.clear_score, "score")}</td><td class="mono">${fmtStageScore(sm.fog_score, "score")}</td>
            <td class="mono">${fmtStageScore(sm.selectivity, "score")}</td><td class="mono">${Number(sm.patches_depleted || 0).toFixed(1)}</td>
            <td class="mono">${Number(sm.mean_speed || 0).toFixed(4)} / ${(Number(sm.wall_frac || 0) * 100).toFixed(1)}%</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>`);
  }

  if (ep3Arms.length) {
    blocks.push(`
      <div class="card-hdr" style="margin-bottom:6px;">
        <div><span class="world-hdr-icon">${WORLD_SVG.table}</span><span class="card-title">ep3_a4 离散脉冲期次准确率明细</span><span class="card-sub">${ep3Arms.length} 臂</span></div>
      </div>
      <div class="tbl-scroll world-sub-scroll"><table>
        <thead><tr><th>#</th><th>版本</th><th>臂名</th><th>MIX-2400</th><th>MIX-1200</th><th>EpSwitch-2400</th><th>MinEp</th><th>Ep0 / Ep1 / Ep2</th><th>Overall Return</th></tr></thead>
        <tbody>${ep3Arms.map(a => {
          const sm = a.submetrics;
          return `<tr class="${sel && armKey(sel) === armKey(a) ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;">
            <td class="mono">#${a.rank}</td><td class="mono">${a.version.toUpperCase()}</td><td class="mono"><strong>${escHtml(a.arm)}</strong></td>
            <td class="mono">${fmtScore(a.primary_score, "pct")}</td>
            <td class="mono">${fmtScore(sm.mix_1200, "pct")}</td>
            <td class="mono">${fmtScore(sm.ep_switch_2400, "pct")}</td>
            <td class="mono">${fmtScore(sm.min_ep, "pct")}</td>
            <td class="mono">${fmtStageScore(sm.ep0, "pct")} / ${fmtStageScore(sm.ep1, "pct")} / ${fmtStageScore(sm.ep2, "pct")}</td>
            <td class="mono">${Number(sm.overall_return || 0).toFixed(4)}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>`);
  }

  el.innerHTML = blocks.join("");
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => { tr.onclick = () => selectArm(tr.dataset.armKey); });
}

function renderWorldAblationsCard(sel, arms) {
  const el = document.getElementById("worldAblCard");
  if (!el) return;
  const worldKeys = ["omit_sens", "omit_ctx", "omit_cue1", "omit_intero", "omit_body", "shuf_intero", "shuf_rew", "no_fog", "zero_h_fog", "zero_h_mid"];
  const activeCols = worldKeys.filter(k => arms.some(a => a.ablations && a.ablations[k]));
  if (!activeCols.length) {
    el.innerHTML = `<div class="muted">当前筛选臂无世界侧因果消融数据。</div>`;
    return;
  }
  const labels = {
    omit_sens: "OmitS (零感官)", omit_ctx: "OmitC (零语境/饥渴)", omit_cue1: "OmitQ1 (零线索1)",
    omit_intero: "OmitIn (零内受)", omit_body: "OmitBd (零内感)", shuf_intero: "ShufIn (洗内受)",
    shuf_rew: "ShufR (洗牌奖)", no_fog: "NoFog (无浓雾)", zero_h_fog: "ZeroH (入雾清h)", zero_h_mid: "ZeroH600 (定期清h)",
  };
  el.innerHTML = `
    <div class="card-hdr">
      <div>
        <span class="world-hdr-icon">${WORLD_SVG.grid}</span>
        <span class="card-title">世界侧因果消融热图</span>
        <span class="card-sub">Δ vs 基准 · 精确置换显著性 * p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001</span>
      </div>
      <div class="world-hm-legend">
        <span><span class="world-hm-swatch" style="background:rgba(240,101,101,0.45);"></span>负Δ 性能受损</span>
        <span><span class="world-hm-swatch" style="background:var(--border-strong);"></span>0 中性</span>
        <span><span class="world-hm-swatch" style="background:rgba(52,211,153,0.45);"></span>正Δ 增益</span>
      </div>
    </div>
    <div class="tbl-scroll world-abl-scroll"><table class="heat-tbl">
      <thead><tr><th>臂名</th><th>基准</th>${activeCols.map(k => `<th title="${k}">${labels[k] || k}</th>`).join("")}</tr></thead>
      <tbody>${arms.map(a => {
        const sp = verObj(a).spec, sf = sp.score_format, scale = sp.ablation_heat_scale || 0.10;
        const isSel = sel && armKey(sel) === armKey(a);
        const cells = activeCols.map(k => {
          const ab = a.ablations && a.ablations[k];
          if (!ab) return `<td class="muted">—</td>`;
          const d = ab.delta;
          const intensity = Math.min(1.0, Math.abs(d) / scale);
          let cls = "hm-cell muted", alphaStyle = "";
          if (d < -1e-4) {
            cls = intensity > 0.35 ? "hm-cell hm-neg-hi" : "hm-cell hm-neg";
            alphaStyle = `--hm-a:${(0.06 + 0.30 * intensity).toFixed(2)};`;
          } else if (d > 1e-4) {
            cls = intensity > 0.35 ? "hm-cell hm-pos-hi" : "hm-cell hm-pos";
            alphaStyle = `--hm-a:${(0.06 + 0.28 * intensity).toFixed(2)};`;
          }
          const valTxt = fmtDelta1(d, sf);
          const ph = ab.p_holm !== undefined ? `, p_holm=${ab.p_holm.toExponential(1)}` : "";
          return `<td class="mono ${cls}" style="${alphaStyle}" title="${escHtml(a.arm)} | ${k}: score=${fmtScore(ab.score, sf)}, Δ=${valTxt}, p=${ab.p_exact.toExponential(1)}${ph}">${valTxt}${pStars(ab.p_exact)}</td>`;
        }).join("");
        return `<tr class="${isSel ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;"><td class="mono">[${a.version.toUpperCase()}] #${a.rank} <strong>${escHtml(a.arm)}</strong></td><td class="mono"><strong>${fmtScore(a.primary_score, sf)}</strong></td>${cells}</tr>`;
      }).join("")}</tbody>
    </table></div>`;
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => { tr.onclick = () => selectArm(tr.dataset.armKey); });
}

function renderWorldCrossBodyCard(sel, arms) {
  const el = document.getElementById("worldCrossBodyCard");
  if (!el) return;
  const pondArms = arms.filter(a => a.body === "fish" || a.body === "jelly");
  const exArms = arms.filter(a => a.extra_summary);

  let crossBodyChartHtml = "";
  if (pondArms.length) {
    crossBodyChartHtml = `
      <div class="card-hdr">
        <div>
          <span class="world-hdr-icon">${WORLD_SVG.bars}</span>
          <span class="card-title">跨机身对比：Fish (游鱼) vs Jelly (水母)</span>
          <span class="card-sub">分代峰值与均值对照 (${pondArms.length} PondWorld 臂)</span>
        </div>
      </div>
      <div class="chart-box" style="margin-bottom:14px;"><canvas id="cvWorldBody" class="plot" style="height:245px;"></canvas></div>`;
  }

  const exHtml = exArms.length ? `
    <div class="card-hdr" style="margin-bottom:6px;">
      <div>
        <span class="world-hdr-icon">${WORLD_SVG.table}</span>
        <span class="card-title">环境迁移与延寿加试明细</span>
        <span class="card-sub">${exArms.length} 臂 · 跨机身 / 2× 延寿 14,400 拍 / Mirror A4</span>
      </div>
    </div>
    <div class="tbl-scroll world-extra-scroll"><table>
      <thead><tr><th>#</th><th>版本</th><th>冠军臂</th><th>跨机身迁移 / Mirror A4</th><th>2× 延寿 (14,400拍) / Mirror B4</th></tr></thead>
      <tbody>${exArms.map(a => {
        const cols = (a.extra_summary && a.extra_summary.extra_cols) || [];
        const c0 = cols[0] ? `${cols[0].label}: ${cols[0].text}` : "—";
        const c1 = cols[1] ? `${cols[1].label}: ${cols[1].text}` : "—";
        return `<tr class="${sel && armKey(sel) === armKey(a) ? "row-selected" : ""}" data-arm-key="${escHtml(armKey(a))}" style="cursor:pointer;">
          <td class="mono">#${a.rank}</td><td class="mono">${a.version.toUpperCase()}</td>
          <td class="mono"><strong>${escHtml(a.arm)}</strong></td>
          <td class="mono">${escHtml(c0)}</td><td class="mono">${escHtml(c1)}</td>
        </tr>`;
      }).join("")}</tbody>
    </table></div>` : `<div class="muted">当前筛选臂无跨机身/延寿加试归档。</div>`;

  el.innerHTML = crossBodyChartHtml + exHtml;
  el.querySelectorAll("tr[data-arm-key]").forEach(tr => { tr.onclick = () => selectArm(tr.dataset.armKey); });
  if (pondArms.length) drawWorldBodyChart(pondArms);
}

function drawWorldBodyChart(pondArms) {
  const cv = document.getElementById("cvWorldBody");
  if (!cv) return;
  const { ctx, w, h } = setupCanvas(cv);
  const isLight = document.body.classList.contains("light");
  const fg = cssVar("--fg"), fgSec = cssVar("--fg-secondary"), muted = cssVar("--muted");
  const grid = cssVar("--grid"), axisCol = cssVar("--axis"), canvasBg = cssVar("--canvas-bg");
  const monoFont = getComputedStyle(document.body).getPropertyValue("--mono").trim() || "monospace";
  const sansFont = getComputedStyle(document.body).fontFamily;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = canvasBg;
  ctx.fillRect(0, 0, w, h);

  // Group by version -> { fish: [...], jelly: [...] }
  const vers = [];
  const byV = new Map();
  for (const a of pondArms) {
    if (!byV.has(a.version)) { byV.set(a.version, { fish: [], jelly: [] }); vers.push(a.version); }
    const b = byV.get(a.version);
    if (a.body === "fish") b.fish.push(a.primary_score);
    if (a.body === "jelly") b.jelly.push(a.primary_score);
  }
  const pad = { l: 58, r: 20, t: 36, b: 32 };
  const pw = Math.max(60, w - pad.l - pad.r), ph = Math.max(60, h - pad.t - pad.b);

  let minV = 0, maxV = 0.04;
  const stats = vers.map(v => {
    const b = byV.get(v);
    const fMax = b.fish.length ? Math.max(...b.fish) : 0;
    const fMean = b.fish.length ? b.fish.reduce((s, x) => s + x, 0) / b.fish.length : 0;
    const jMax = b.jelly.length ? Math.max(...b.jelly) : 0;
    const jMean = b.jelly.length ? b.jelly.reduce((s, x) => s + x, 0) / b.jelly.length : 0;
    if (b.fish.length) {
      maxV = Math.max(maxV, fMax, fMean);
      minV = Math.min(minV, fMax, fMean);
    }
    if (b.jelly.length) {
      maxV = Math.max(maxV, jMax, jMean);
      minV = Math.min(minV, jMax, jMean);
    }
    return { v, fMax, fMean, jMax, jMean, hasF: b.fish.length > 0, hasJ: b.jelly.length > 0 };
  });

  const yUpper = maxV * 1.18;
  const yLower = minV < -1e-4 ? minV * 1.15 : 0;
  const toY = val => pad.t + (1 - (val - yLower) / Math.max(1e-6, yUpper - yLower)) * ph;
  const y0 = toY(0);

  // Horizontal nice gridlines & Y ticks
  const yTicks = niceTicks(yLower, yUpper, 5);
  ctx.font = "10.5px " + monoFont;
  for (const tv of yTicks) {
    const py = toY(tv);
    if (py < pad.t - 2 || py > pad.t + ph + 2) continue;
    ctx.strokeStyle = Math.abs(tv) < 1e-9 ? axisCol : grid;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.strokeStyle = axisCol;
    ctx.beginPath(); ctx.moveTo(pad.l - 4, py); ctx.lineTo(pad.l, py); ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.fillText(fmtTickVal(tv), pad.l - 7, py + 3.5);
  }

  // Clean 1px left & bottom axes
  ctx.strokeStyle = axisCol;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  // Coordinated Okabe-Ito bar colors
  const colFMax = isLight ? "#2563eb" : "#5b9cf6";
  const colFMean = isLight ? "rgba(37, 99, 235, 0.36)" : "rgba(91, 156, 246, 0.38)";
  const colJMax = isLight ? "#059669" : "#34d399";
  const colJMean = isLight ? "rgba(5, 150, 105, 0.34)" : "rgba(52, 211, 153, 0.36)";

  // Top legend cleanly spaced
  const legItems = [
    ["Fish 冠军", colFMax, colFMax],
    ["Fish 均值", colFMean, colFMax],
    ["Jelly 冠军", colJMax, colJMax],
    ["Jelly 均值", colJMean, colJMax],
  ];
  ctx.font = "11px " + sansFont;
  ctx.textAlign = "left";
  let lx = pad.l;
  legItems.forEach(([lbl, fillCol, strokeCol]) => {
    ctx.fillStyle = fillCol;
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 1;
    ctx.fillRect(lx, 10, 11, 9);
    ctx.strokeRect(lx, 10, 11, 9);
    ctx.fillStyle = fgSec;
    ctx.fillText(lbl, lx + 15, 18.5);
    lx += ctx.measureText(lbl).width + 32;
  });

  const grpW = pw / Math.max(1, stats.length);
  stats.forEach((st, gi) => {
    const gap = 4;
    const maxClusterW = Math.min(180, grpW * 0.72);
    const bw = Math.max(12, Math.min(34, (maxClusterW - gap * 3) / 4));
    const clusterW = bw * 4 + gap * 3;
    const gx = pad.l + gi * grpW + (grpW - clusterW) * 0.5;

    const bars = [
      { active: st.hasF, val: st.fMax, fill: colFMax, stroke: colFMax },
      { active: st.hasF, val: st.fMean, fill: colFMean, stroke: colFMax },
      { active: st.hasJ, val: st.jMax, fill: colJMax, stroke: colJMax },
      { active: st.hasJ, val: st.jMean, fill: colJMean, stroke: colJMax },
    ];
    bars.forEach((b, k) => {
      const bx = gx + k * (bw + gap);
      if (!b.active) {
        ctx.fillStyle = muted;
        ctx.font = "9.5px " + monoFont;
        ctx.textAlign = "center";
        ctx.fillText("—", bx + bw * 0.5, y0 - 4);
        return;
      }
      const vy = toY(b.val);
      const topY = Math.min(y0, vy);
      const barH = Math.max(1.5, Math.abs(y0 - vy));
      ctx.fillStyle = b.fill;
      ctx.fillRect(bx, topY, bw, barH);
      ctx.strokeStyle = b.stroke;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx, topY, bw, barH);

      // Value label above/below bar
      if (bw >= 18) {
        ctx.fillStyle = fgSec;
        ctx.font = "9.5px " + monoFont;
        ctx.textAlign = "center";
        const valTxt = (b.val >= 0 ? "+" : "") + b.val.toFixed(3);
        const lblY = b.val >= 0 ? Math.max(pad.t + 10, topY - 4) : Math.min(pad.t + ph - 3, topY + barH + 10);
        ctx.fillText(valTxt, bx + bw * 0.5, lblY);
      }
    });

    ctx.fillStyle = fg;
    ctx.font = "600 11px " + monoFont;
    ctx.textAlign = "center";
    ctx.fillText(st.v.toUpperCase(), gx + clusterW * 0.5, pad.t + ph + 18);
  });
}
"""
