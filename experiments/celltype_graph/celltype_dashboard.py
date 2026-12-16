"""Universal zero-CDN offline HTML curve & diagnostics dashboard generator
for `06-celltype-graph` (`V0`, `V1`, `V2`, `V3`, `V4`, `V5`, and future versions).

All experimental data is loaded exclusively through :mod:`celltype_interface`,
so adding future versions automatically populates the UI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from experiments.celltype_graph.celltype_interface import (
    export_frozen_summary,
    load_all_versions,
)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>06-celltype-graph · 全版本通用演化与机理看板</title>
<style>
  :root {
    --bg: #0b1020;
    --bg-elev: #121931;
    --bg-card: #16203d;
    --bg-soft: #1b2749;
    --border: #2a3966;
    --fg: #e6ecff;
    --muted: #93a3c8;
    --accent: #38bdf8;
    --accent-2: #10b981;
    --warn: #f59e0b;
    --danger: #f43f5e;
    --purple: #a855f7;
    --grid: rgba(148, 163, 184, 0.14);
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  }
  body.light {
    --bg: #f4f7fb;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-soft: #eef2f9;
    --border: #d5dfef;
    --fg: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --accent-2: #059669;
    --warn: #d97706;
    --danger: #e11d48;
    --purple: #7c3aed;
    --grid: rgba(15, 23, 42, 0.10);
    --shadow: 0 4px 18px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.5;
  }
  .wrap { max-width: 1520px; margin: 0 auto; padding: 14px 18px 40px; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 16px; box-shadow: var(--shadow); margin-bottom: 12px;
  }
  .brand h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: 0.2px; }
  .brand p { margin: 2px 0 0; color: var(--muted); font-size: 12px; }
  .ver-tabs { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .btn {
    background: var(--bg-soft); color: var(--fg); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 10px; font-size: 12px; cursor: pointer;
    transition: all 0.15s ease; font-family: inherit;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }
  .btn.sm { padding: 3px 8px; font-size: 11px; border-radius: 6px; }
  .nav-tabs {
    display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px;
    border-bottom: 1px solid var(--border); padding-bottom: 8px;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px; margin-bottom: 12px;
  }
  .card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 11px 13px; box-shadow: var(--shadow);
  }
  .kpi-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 19px; font-weight: 700; font-family: var(--mono); margin: 3px 0 2px; }
  .kpi-sub { font-size: 11px; color: var(--muted); }
  .filter-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 12px; margin-bottom: 12px;
  }
  .chip {
    background: var(--bg-soft); color: var(--muted); border: 1px solid var(--border);
    border-radius: 999px; padding: 3px 9px; font-size: 11px; cursor: pointer;
  }
  .chip.active { background: rgba(56, 189, 248, 0.18); color: var(--accent); border-color: var(--accent); font-weight: 600; }
  .chip-sm {
    display: inline-block; background: var(--bg-soft); color: var(--fg); border: 1px solid var(--border);
    border-radius: 999px; padding: 1px 6px; font-size: 10px; margin: 1px 2px 1px 0; white-space: nowrap;
  }
  .badge {
    display: inline-block; padding: 1px 7px; border-radius: 999px;
    font-size: 11px; font-weight: 600; font-family: var(--sans); white-space: nowrap;
  }
  .b-climb { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
  .b-fake  { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
  .b-conv  { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); }
  .b-stuck { background: rgba(148, 163, 184, 0.15); color: var(--muted); border: 1px solid var(--border); }
  .b-exp   { background: rgba(244, 63, 94, 0.16); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.4); }
  .b-frz   { background: rgba(168, 85, 247, 0.16); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }
  body.light .b-climb { color: #047857; }
  body.light .b-fake  { color: #b45309; }
  body.light .b-conv  { color: #0369a1; }
  body.light .b-exp   { color: #be123c; }
  body.light .b-frz   { color: #6d28d9; }

  .tbl-wrap { overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); background: var(--bg-card); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th { background: var(--bg-soft); color: var(--muted); font-weight: 600; cursor: pointer; user-select: none; white-space: nowrap; }
  th:hover { color: var(--fg); }
  tr:hover td { background: rgba(56, 189, 248, 0.06); }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .row-flex { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: space-between; }
  .ctl-grp { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, input[type="range"] {
    background: var(--bg-soft); color: var(--fg); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 8px; font-size: 12px; font-family: inherit;
  }
  .chart-box { position: relative; width: 100%; margin-top: 8px; }
  canvas.plot { width: 100%; display: block; cursor: crosshair; border-radius: 8px; background: rgba(0, 0, 0, 0.08); }
  body.light canvas.plot { background: rgba(15, 23, 42, 0.025); }
  .tooltip {
    position: absolute; pointer-events: none; z-index: 20; display: none;
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 8px;
    padding: 7px 10px; font-size: 11px; box-shadow: var(--shadow); min-width: 210px; max-width: 310px;
  }
  .legend { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border); }
  .leg-item {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 7px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg-soft); font-size: 11px; cursor: pointer;
    user-select: none;
  }
  .leg-item.off { opacity: 0.35; }
  .leg-swatch { display: inline-block; width: 11px; height: 3px; border-radius: 2px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }
  .panel-hidden { display: none !important; }
  .heat-tbl td, .heat-tbl th { text-align: center; padding: 5px 6px; font-size: 11px; }
  .heat-tbl td:first-child, .heat-tbl th:first-child { text-align: left; white-space: nowrap; }
  .muted { color: var(--muted); }
  .pond-wrap { display: grid; grid-template-columns: minmax(340px, 470px) 1fr; gap: 14px; align-items: start; }
  @media (max-width: 900px) { .pond-wrap { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <h1 id="mainTitle">06-celltype-graph · 全版本通用演化与机理看板</h1>
      <p id="verSubtitle">加载中...</p>
    </div>
    <div class="ver-tabs" id="verTabs"></div>
  </div>

  <div class="kpi-grid" id="kpiGrid"></div>
  <div class="filter-bar" id="filterBar"></div>
  <div class="nav-tabs" id="navTabs"></div>

  <!-- Tab 0: Leaderboard & Trend Audit -->
  <section id="tab-leaderboard">
    <div class="card" style="margin-bottom:12px;">
      <div class="row-flex" style="margin-bottom:8px;">
        <div><strong>全量盲测排行榜 · 演化趋势与成体状态联合审计</strong> <span class="muted" style="font-size:11px;">（点击表头排序；点击行可在曲线页独显或高亮该臂）</span></div>
        <div class="ctl-grp">
          <button class="btn sm" id="exportCsvBtn">导出当前榜单 CSV</button>
        </div>
      </div>
      <div class="tbl-wrap">
        <table id="lbTable"><thead></thead><tbody></tbody></table>
      </div>
    </div>
    <div class="card">
      <div style="margin-bottom:8px;"><strong>去中性化参数收敛深度审计明细（后半程 Spearman ρ · 识别“真收敛 vs 伪平台仍在漂移”）</strong></div>
      <div class="tbl-wrap">
        <table id="trendTable"><thead><tr><th>#</th><th>臂名</th><th>状态</th><th>后半程起点→终点</th><th>Elite Δ (ρ)</th><th>Mean Δ (ρ)</th><th>仍在定向漂移的有效物理参数（已剔除中性维）</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
  </section>

  <!-- Tab 1: Dual Evolution & Parameter Curves -->
  <section id="tab-curves" class="panel-hidden">
    <div class="card">
      <div class="row-flex">
        <div class="ctl-grp">
          <label>适应度曲线:
            <select id="fitSel">
              <option value="elite_ema">精英验证分 elite_ema</option>
              <option value="mean_score">种群均分 mean_score</option>
              <option value="best_cur">单代最高 best_cur</option>
              <option value="dyn_dev_trace">逐代精英验证迹 dyn_dev_trace</option>
            </select>
          </label>
          <label>物理参数 / 解剖 / f_plast:
            <select id="paramSel"></select>
          </label>
          <label>Y轴尺度(参数):
            <select id="paramScaleSel">
              <option value="linear">线性</option>
              <option value="symlog">对称对数 symlog</option>
            </select>
          </label>
          <label>平滑:
            <select id="smoothSel">
              <option value="1">原始 (1x)</option>
              <option value="3" selected>3点加权平滑</option>
              <option value="5">5点平滑</option>
            </select>
          </label>
        </div>
        <div class="ctl-grp">
          <button class="btn sm" id="top6Btn">仅显 Top-6</button>
          <button class="btn sm" id="showAllBtn">全显筛选臂</button>
          <button class="btn sm" id="hideAllBtn">全隐藏</button>
        </div>
      </div>

      <div class="chart-box">
        <canvas id="cvFit" class="plot" style="height:265px;"></canvas>
        <div id="tipFit" class="tooltip"></div>
      </div>
      <div class="chart-box">
        <canvas id="cvParam" class="plot" style="height:255px;"></canvas>
        <div id="tipParam" class="tooltip"></div>
      </div>
      <div class="legend" id="curveLegend"></div>
    </div>
  </section>

  <!-- Tab 2: Adult Weight Lifecycle -->
  <section id="tab-adult" class="panel-hidden">
    <div class="card" id="adultCard"></div>
  </section>

  <!-- Tab 3: Causal Ablations & f_plast -->
  <section id="tab-ablation" class="panel-hidden">
    <div class="card" style="margin-bottom:12px;">
      <div class="row-flex" style="margin-bottom:8px;">
        <div id="ablHeatTitle"><strong>严格配对因果消融热力图（Δ vs 基准 + 精确置换显著性 * p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001）</strong></div>
      </div>
      <div class="tbl-wrap">
        <table id="ablHeatTable" class="heat-tbl"></table>
      </div>
    </div>
    <div class="card" id="fplastCard"></div>
  </section>

  <!-- Tab 4: Extra Exams & PondWorld Trajectory Replay -->
  <section id="tab-pond" class="panel-hidden">
    <div id="pondSection" style="margin-bottom:12px;"></div>
    <div class="card" id="extraCard"></div>
  </section>

  <!-- Cross-version Overview -->
  <section id="tab-cross" class="panel-hidden">
    <div class="grid-2" style="margin-bottom:12px;">
      <div class="card">
        <div style="margin-bottom:6px;" id="crossTblTitle"><strong>跨代里程碑总览：基因维度精简 vs 最高盲测分演进</strong></div>
        <div class="tbl-wrap"><table id="crossTbl"></table></div>
      </div>
      <div class="card">
        <div style="margin-bottom:6px;"><strong>全版本受控因子主效应对比</strong></div>
        <div id="factorialDiv"></div>
      </div>
    </div>
    <div class="card">
      <div style="margin-bottom:6px;"><strong>跨代代表架构曲线对比（相对随机基线增益）</strong></div>
      <div class="chart-box">
        <canvas id="cvCross" class="plot" style="height:280px;"></canvas>
        <div id="tipCross" class="tooltip"></div>
      </div>
    </div>
  </section>
</div>

<script id="unifiedData" type="application/json">__UNIFIED_DATA_JSON__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("unifiedData").textContent);

const PALETTE = [
  "#10b981", "#38bdf8", "#f59e0b", "#f43f5e", "#a855f7", "#06b6d4",
  "#ec4899", "#84cc16", "#eab308", "#3b82f6", "#fb7185", "#14b8a6",
  "#8b5cf6", "#f97316", "#22d3ee", "#ef4444", "#4ade80", "#60a5fa",
  "#c084fc", "#facc15", "#2dd4bf", "#fb923c", "#818cf8", "#94a3b8"
];

let state = {
  version: DATA.version_order[DATA.version_order.length - 1] || "v0",
  tab: "leaderboard",
  filters: {},
  hiddenArms: new Set(),
  sortKey: "primary_score",
  sortAsc: false,
  fitMetric: "elite_ema",
  paramMetric: "",
  paramScale: "linear",
  smooth: 3,
  adultMetric: "w_mid_mean_abs",
  adultLog: true,
  hoverIdx: -1,
  hoverAdultSeg: -1,
  pondArm: "",
  pondFrame: 0,
  pondPlaying: false,
  pondSpeed: 3,
  pondTimer: null,
};

function cssVar(name) {
  return getComputedStyle(document.body).getPropertyValue(name).trim() || "#94a3b8";
}
function fmtScore(val, fmt) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return fmt === "pct" ? (val * 100).toFixed(2) + "%" : (val >= 0 ? "+" : "") + val.toFixed(4);
}
function fmtStageScore(val, fmt) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return fmt === "pct" ? (val * 100).toFixed(1) + "%" : (val >= 0 ? "+" : "") + val.toFixed(3);
}
function fmtDelta1(d, fmt) {
  if (d === null || d === undefined || Number.isNaN(d)) return "—";
  return fmt === "pct" ? ((d >= 0 ? "+" : "") + (d * 100).toFixed(1) + "pp") : ((d >= 0 ? "+" : "") + d.toFixed(3));
}
function fmtPctOrDash(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return (val * 100).toFixed(digits) + "%";
}
function fmtNum(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const av = Math.abs(val);
  if (av >= 1e5 || (av > 0 && av < 1e-3)) return val.toExponential(2);
  if (av >= 100) return val.toFixed(1);
  return val.toFixed(3);
}
function fmtCnt(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const av = Math.abs(val);
  if (av >= 1e6) return (val / 1e6).toFixed(2) + "M";
  if (av >= 1e3) return (val / 1e3).toFixed(1) + "k";
  return Number(val).toFixed(1);
}
function versionRangeLabel() {
  const vo = DATA.version_order || [];
  if (!vo.length) return "";
  if (vo.length === 1) return vo[0].toUpperCase();
  return vo[0].toUpperCase() + "–" + vo[vo.length - 1].toUpperCase();
}
function totalArmsCount() {
  return (DATA.version_order || []).reduce((acc, vid) => {
    const v = DATA.versions[vid];
    return acc + (v && v.overview ? (v.overview.n_arms || 0) : 0);
  }, 0);
}
function pStars(p) {
  if (p < 0.001) return "***";
  if (p < 0.01) return "**";
  if (p < 0.05) return "*";
  return "";
}
function curVer() {
  return DATA.versions[state.version];
}
function filteredArms() {
  const v = curVer();
  if (!v) return [];
  return v.arms.filter(a => {
    for (const [fk, fv] of Object.entries(state.filters)) {
      if (!fv || fv === "all") continue;
      if (fk === "status" && a.trend_audit.status !== fv) return false;
      else if (fk === "adult" && a.adult_summary.regime !== fv) return false;
      else if (fk === "body" && a.body !== fv) return false;
      else if (fk === "act" && a.act !== fv) return false;
      else if (fk === "trace" && a.trace !== fv) return false;
      else if (fk === "wire" && a.wire !== fv) return false;
      else if (fk === "plast" && a.plast !== fv) return false;
      else if (fk === "readout" && a.readout !== fv) return false;
    }
    return true;
  });
}
function visiblePlotArms() {
  return filteredArms().filter(a => !state.hiddenArms.has(a.arm));
}
function smoothArr(arr, k) {
  if (!arr || k <= 1) return arr || [];
  const half = Math.floor(k / 2);
  return arr.map((_, i) => {
    let sum = 0, wt = 0;
    for (let d = -half; d <= half; d++) {
      const idx = Math.max(0, Math.min(arr.length - 1, i + d));
      const w = half + 1 - Math.abs(d);
      sum += w * arr[idx];
      wt += w;
    }
    return sum / wt;
  });
}
function mapY(v, mode) {
  if (mode === "symlog") {
    const s = v < 0 ? -1 : 1;
    return s * Math.log10(1 + Math.abs(v));
  }
  return v;
}
function invMapY(y, mode) {
  if (mode === "symlog") {
    const s = y < 0 ? -1 : 1;
    return s * (Math.pow(10, Math.abs(y)) - 1);
  }
  return y;
}

function buildVersionTabs() {
  const el = document.getElementById("verTabs");
  el.innerHTML = "";
  for (const vid of DATA.version_order) {
    const btn = document.createElement("button");
    btn.className = "btn" + (state.tab !== "cross" && state.version === vid ? " active" : "");
    btn.textContent = vid.toUpperCase() + " (" + DATA.versions[vid].overview.n_arms + "臂)";
    btn.onclick = () => {
      stopPond();
      state.version = vid;
      if (state.tab === "cross") state.tab = "leaderboard";
      state.filters = {};
      state.hiddenArms = new Set();
      const v = curVer();
      state.paramMetric = pickDefaultParam(v);
      state.pondArm = v.arms[0] ? v.arms[0].arm : "";
      state.pondFrame = 0;
      renderAll();
    };
    el.appendChild(btn);
  }
  const vRange = versionRangeLabel();
  const titleTxt = `06-celltype-graph · 全版本通用演化与机理看板 (${vRange})`;
  document.title = titleTxt;
  const h1 = document.getElementById("mainTitle");
  if (h1) h1.textContent = titleTxt;

  const cbtn = document.createElement("button");
  cbtn.className = "btn" + (state.tab === "cross" ? " active" : "");
  cbtn.textContent = "跨代总览 " + vRange;
  cbtn.onclick = () => { stopPond(); state.tab = "cross"; renderAll(); };
  el.appendChild(cbtn);

  const th = document.createElement("button");
  th.className = "btn sm";
  th.textContent = document.body.classList.contains("light") ? "深色" : "浅色";
  th.onclick = () => {
    document.body.classList.toggle("light");
    buildVersionTabs();
    drawActiveCharts();
  };
  el.appendChild(th);
}

function pickDefaultParam(v) {
  if (!v || !v.curve_catalog) return "pop_abs_max";
  const pref = ["exc_eta_w", "exc_lam_u", "exc_sigma_w0", "gamma_d", "d_ticks", "sigma_w0", "pop_abs_max"];
  const keys = new Set(v.curve_catalog.map(c => c.key));
  for (const p of pref) { if (keys.has(p)) return p; }
  const firstNonEvo = v.curve_catalog.find(c => c.category !== "evo");
  return firstNonEvo ? firstNonEvo.key : (v.curve_catalog[0] ? v.curve_catalog[0].key : "pop_abs_max");
}

function buildNavTabs() {
  const el = document.getElementById("navTabs");
  el.innerHTML = "";
  if (state.tab === "cross") return;
  const v = curVer();
  const defs = [
    ["leaderboard", "1. 总榜与收敛趋势审计"],
    ["curves", "2. 演化与基因参数曲线"],
    ["adult", "3. 活体解剖 & 成体权重 W(t)"],
    ["ablation", "4. 因果消融 & 局部可塑性"],
    ["pond", "5. 扩展加试 & 行为回放"],
  ];
  for (const [tid, lbl] of defs) {
    const b = document.createElement("button");
    b.className = "btn" + (state.tab === tid ? " active" : "");
    b.textContent = lbl;
    b.onclick = () => {
      if (state.tab === "pond" && tid !== "pond") stopPond();
      state.tab = tid;
      renderTabContent();
      buildNavTabs();
    };
    el.appendChild(b);
  }
}

function buildKPIs() {
  const el = document.getElementById("kpiGrid");
  el.innerHTML = "";
  if (state.tab === "cross") {
    el.style.display = "none";
    const vo = DATA.version_order || [];
    document.getElementById("verSubtitle").textContent =
      `专题 06-celltype-graph · ${vo.length} 个版本无流体多细胞图跨代总览 (${totalArmsCount()} 臂全部真实盲测数据)`;
    return;
  }
  el.style.display = "grid";
  const v = curVer();
  const sp = v.spec, ov = v.overview;
  document.getElementById("verSubtitle").textContent =
    `${sp.display_name} · ${sp.subtitle} · 环境: ${sp.world_family} · 算力: ${sp.hardware_summary}`;
  const sc = ov.status_counts || {};
  const ar = ov.adult_regime_counts || {};
  const cc = ov.causal_counts || {};
  const stg = (v.stage0_preflight && v.stage0_preflight.status === "passed")
    ? "PASS"
    : ((v.stage0_preflight && v.stage0_preflight.status) || "archived");
  const sub5 = sp.has_adult_convergence
    ? `成体: ${ar.healthy||0}稳态 / ${ar.explosion||0}权爆 / ${ar.early_freeze||0}冻结`
    : `成体分段: 未录 · 预检 ${stg}`;
  const hasInteroAbl = v.arms.some(a => a.ablations && a.ablations.shuf_intero);
  let causalKpi = `NoPl ${cc.no_plast_pass||0}/${ov.n_arms} · OmitCtx ${cc.omit_ctx_pass||0}/${ov.n_arms}`;
  if (hasInteroAbl) {
    const zeroGlobPass = v.arms.filter(a => a.ablations && a.ablations.zero_glob && a.ablations.zero_glob.delta < 0 && a.ablations.zero_glob.p_exact < 0.05).length;
    causalKpi = `NoPl ${cc.no_plast_pass||0}/${ov.n_arms} · ShufIn ${cc.shuf_rew_pass||0}/${ov.n_arms} · ZeroG ${zeroGlobPass}/${ov.n_arms}`;
  }
  const cards = [
    ["实验冠军 (" + sp.primary_metric_label + ")", fmtScore(ov.best_score, sp.score_format), ov.best_arm],
    ["全臂均值 / 中位数", fmtScore(ov.mean_score, sp.score_format) + " / " + fmtScore(ov.median_score, sp.score_format), `共 ${ov.n_arms} 臂 · 随机线 ${fmtScore(sp.random_baseline, sp.score_format)}`],
    ["基因组维度 / 代数", sp.dim_summary, `默认演化 ${sp.default_evo_gens} 代 · ${sp.cell_types.join(" / ")}`],
    ["演化收敛趋势统计", `${sc.climbing||0} 爬坡 / ${sc.fake_plateau||0} 伪平台`, `${sc.converged||0} 收敛 · ${sc.stuck||0} 滞留基线`],
    ["因果检验 & 成体健康", causalKpi, sub5],
  ];
  for (const [lbl, val, sub] of cards) {
    const d = document.createElement("div");
    d.className = "card";
    d.innerHTML = `<div class="kpi-lbl">${lbl}</div><div class="kpi-val">${val}</div><div class="kpi-sub">${sub}</div>`;
    el.appendChild(d);
  }
}

function buildFilterBar() {
  const el = document.getElementById("filterBar");
  el.innerHTML = "";
  if (state.tab === "cross") { el.style.display = "none"; return; }
  el.style.display = "flex";
  const v = curVer();
  const arms = v.arms;

  const groups = [];
  const uniq = fn => Array.from(new Set(arms.map(fn))).filter(Boolean);
  const bodies = uniq(a => a.body);
  if (bodies.length > 1) groups.push(["机身", "body", bodies]);
  const acts = uniq(a => a.act);
  if (acts.length > 1) groups.push(["激活", "act", acts]);
  const traces = uniq(a => a.trace);
  if (traces.length > 1) groups.push(["迹", "trace", traces]);
  const wires = uniq(a => a.wire);
  if (wires.length > 1) groups.push(["拓扑", "wire", wires]);
  const plasts = uniq(a => a.plast);
  if (plasts.length > 1) groups.push(["可塑性", "plast", plasts]);
  const ros = uniq(a => a.readout);
  if (ros.length > 1) groups.push(["读出", "readout", ros]);
  groups.push(["收敛", "status", ["climbing", "fake_plateau", "converged", "stuck"].filter(s => arms.some(a => a.trend_audit.status === s))]);
  if (v.spec.has_adult_convergence) {
    groups.push(["成体W", "adult", ["healthy", "explosion", "early_freeze"].filter(r => arms.some(a => a.adult_summary.regime === r))]);
  }

  const lblMap = {
    climbing: "仍在爬坡", fake_plateau: "伪平台·有趋势", converged: "收敛", stuck: "基线",
    healthy: "健康稳态", explosion: "权爆开关", early_freeze: "后期冻结",
  };
  const rst = document.createElement("button");
  rst.className = "chip" + (Object.values(state.filters).every(x => !x || x === "all") ? " active" : "");
  rst.textContent = `全部 (${arms.length})`;
  rst.onclick = () => { state.filters = {}; buildFilterBar(); renderTabContent(); };
  el.appendChild(rst);

  for (const [gname, fk, vals] of groups) {
    const sp = document.createElement("span");
    sp.className = "muted";
    sp.style.fontSize = "11px";
    sp.style.marginLeft = "6px";
    sp.textContent = gname + ":";
    el.appendChild(sp);
    for (const fv of vals) {
      const ch = document.createElement("button");
      const active = state.filters[fk] === fv;
      ch.className = "chip" + (active ? " active" : "");
      ch.textContent = lblMap[fv] || fv;
      ch.onclick = () => {
        state.filters[fk] = active ? "all" : fv;
        buildFilterBar();
        renderTabContent();
      };
      el.appendChild(ch);
    }
  }
}

function statusBadge(st) {
  const cls = st === "climbing" ? "b-climb" : (st === "fake_plateau" ? "b-fake" : (st === "converged" ? "b-conv" : "b-stuck"));
  const txt = st === "climbing" ? "仍在爬坡" : (st === "fake_plateau" ? "伪平台·有趋势" : (st === "converged" ? "收敛/慢尾" : "停滞基线"));
  return `<span class="badge ${cls}">${txt}</span>`;
}
function adultBadge(ad) {
  if (!ad || ad.regime === "none") return "";
  const cls = ad.regime === "healthy" ? "b-climb" : (ad.regime === "explosion" ? "b-exp" : "b-frz");
  return `<span class="badge ${cls}">${ad.label}</span>`;
}

function renderLeaderboardTab() {
  const v = curVer();
  const sp = v.spec;
  const sf = sp.score_format;
  let arms = filteredArms().slice();

  const valGetter = (a, k) => {
    if (k === "rank" || k === "primary_score") return a.primary_score;
    if (k === "arm") return a.arm;
    if (k === "config") return a.genome_dim;
    if (k === "stages") return (a.display_metrics && a.display_metrics.aux_primary !== undefined) ? a.display_metrics.aux_primary : 0;
    if (k === "causal") return a.ablations.no_plast ? a.ablations.no_plast.delta : 0;
    if (k === "live") return (a.live.firing_density !== null && a.live.firing_density !== undefined) ? a.live.firing_density : -1;
    if (k === "el_rho") return a.trend_audit.elite_rho;
    if (k === "adult") {
      if (a.adult_summary && a.adult_summary.regime !== "none") return a.adult_summary.w_mid_max || 0;
      return (a.display_metrics && a.display_metrics.final_pmax !== null && a.display_metrics.final_pmax !== undefined) ? a.display_metrics.final_pmax : 0;
    }
    return a.primary_score;
  };
  arms.sort((x, y) => {
    const vx = valGetter(x, state.sortKey), vy = valGetter(y, state.sortKey);
    if (typeof vx === "string") return state.sortAsc ? vx.localeCompare(vy) : vy.localeCompare(vx);
    return state.sortAsc ? (vx - vy) : (vy - vx);
  });

  const hasInteroAbl = v.arms.some(a => a.ablations && a.ablations.shuf_intero);
  const stageTitle = (sp.stage_labels || ["Ep0", "Ep1", "Ep2"]).join("/") + " | " + (sp.aux_metric_label || "Aux");
  const cols = [
    ["rank", "#"],
    ["arm", "臂名"],
    ["config", "配置标签"],
    ["primary_score", `${sp.primary_metric_label} ± std`],
    ["stages", stageTitle],
    ["causal", hasInteroAbl ? "核心消融 (NoPl / ShufIn / ZeroG)" : "核心消融 (NoPl / ShufR / OmitCtx)"],
    ["live", "活体神经 (Fire% / Alw1% / Inh%)"],
    ["el_rho", "演化趋势"],
    ["adult", "成体 W(t) / 基因幅值"],
  ];

  const thead = document.querySelector("#lbTable thead");
  thead.innerHTML = "<tr>" + cols.map(([k, title]) => `<th data-sk="${k}">${title}${state.sortKey === k ? (state.sortAsc ? " ↑" : " ↓") : ""}</th>`).join("") + "</tr>";
  thead.querySelectorAll("th").forEach(th => {
    th.onclick = () => {
      const k = th.dataset.sk;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else { state.sortKey = k; state.sortAsc = false; }
      renderLeaderboardTab();
    };
  });

  const fmtAblShort = ab => {
    if (!ab) return "—";
    return fmtDelta1(ab.delta, sf) + pStars(ab.p_exact);
  };

  const tbody = document.querySelector("#lbTable tbody");
  tbody.innerHTML = "";
  for (const a of arms) {
    const tr = document.createElement("tr");
    tr.style.cursor = "pointer";
    tr.title = "点击跳转到曲线页独显该臂";
    tr.onclick = () => {
      state.hiddenArms = new Set(v.arms.map(x => x.arm).filter(id => id !== a.arm));
      state.tab = "curves";
      buildNavTabs();
      renderTabContent();
    };
    const dm = a.display_metrics || {}, lv = a.live, ta = a.trend_audit, ad = a.adult_summary;
    const chips = (dm.config_chips || [`${a.genome_dim}D`, a.act, a.trace, a.plast]).map(c => `<span class="chip-sm mono">${c}</span>`).join("");
    const stVals = (dm.stages || [0, 0, 0]).map(x => fmtStageScore(x, sf)).join(" / ");
    const auxStr = `${fmtStageScore(dm.aux_primary, sf)} / ${fmtStageScore(dm.aux_secondary, sf)}`;
    const c4 = `${stVals} | ${auxStr}`;
    const c5 = hasInteroAbl
      ? `${fmtAblShort(a.ablations.no_plast)} / ${fmtAblShort(a.ablations.shuf_intero)} / ${fmtAblShort(a.ablations.zero_glob)}`
      : `${fmtAblShort(a.ablations.no_plast)} / ${fmtAblShort(a.ablations.shuf_rew)} / ${fmtAblShort(a.ablations.omit_ctx)}`;
    const c6 = `${fmtPctOrDash(lv.firing_density, 1)} / ${fmtPctOrDash(lv.always_1_frac, 1)} / ${lv.inhib_pct.toFixed(0)}%`;
    const c7 = `${statusBadge(ta.status)} <span class="mono muted" style="font-size:11px;">Δ${ta.elite_delta>=0?"+":""}${ta.elite_delta.toFixed(3)}</span>`;
    let c8 = "";
    if (ad && ad.regime !== "none") {
      c8 = `${adultBadge(ad)} <span class="mono muted" style="font-size:11px;">max=${fmtNum(ad.w_mid_max)}</span>`;
    } else {
      c8 = `<span class="badge b-stuck">未录分段</span> <span class="mono muted" style="font-size:11px;">pmax=${fmtNum(dm.final_pmax)}</span>`;
    }
    const stdStr = a.primary_std > 0 ? ` ± ${fmtScore(a.primary_std, sf).replace("+","")}` : "";
    tr.innerHTML = `<td class="mono">#${a.rank}</td><td class="mono"><strong>${a.arm}</strong></td><td>${chips}</td><td class="mono"><strong>${fmtScore(a.primary_score, sf)}</strong>${stdStr}</td><td class="mono">${c4}</td><td class="mono">${c5}</td><td class="mono">${c6}</td><td>${c7}</td><td>${c8}</td>`;
    tbody.appendChild(tr);
  }

  // Trend audit table (explicitly note training-fitness baseline)
  const trHead = document.querySelector("#trendTable thead");
  if (trHead) {
    trHead.innerHTML = `<tr><th>#</th><th>臂名</th><th>状态</th><th>后半程起点→终点</th><th>Elite Δ (训练分 · 基线=${sp.evo_score_baseline}) (ρ)</th><th>Mean Δ (ρ)</th><th>仍在定向漂移的有效物理参数（已剔除中性维）</th></tr>`;
  }
  const tb2 = document.querySelector("#trendTable tbody");
  tb2.innerHTML = "";
  for (const a of arms) {
    const ta = a.trend_audit;
    const drifts = (ta.top_drifting_params || []).slice(0, 3).map(d =>
      `<span class="mono" style="margin-right:8px;"><strong>${d.param}</strong>: ${fmtNum(d.mid_val)}→${fmtNum(d.end_val)} (ρ=${d.spearman_rho>=0?"+":""}${d.spearman_rho.toFixed(2)})</span>`
    ).join("") || `<span class="muted">无显著定向漂移</span>`;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="mono">#${a.rank}</td><td class="mono">${a.arm}</td><td>${statusBadge(ta.status)}</td><td class="mono">${ta.mid_gen}→${ta.end_gen}</td><td class="mono">${ta.elite_delta>=0?"+":""}${ta.elite_delta.toFixed(4)} (${ta.elite_rho>=0?"+":""}${ta.elite_rho.toFixed(2)})</td><td class="mono">${ta.mean_delta>=0?"+":""}${ta.mean_delta.toFixed(4)} (${ta.mean_rho>=0?"+":""}${ta.mean_rho.toFixed(2)})</td><td>${drifts}</td>`;
    tb2.appendChild(tr);
  }

  document.getElementById("exportCsvBtn").onclick = () => {
    const headers = ["rank", "arm", "version", "genome_dim", "body", "act", "trace", "plast", "primary_score", "status", "adult_regime", "final_pmax"];
    const lines = [headers.join(",")];
    for (const a of arms) {
      const dm = a.display_metrics || {};
      lines.push([a.rank, a.arm, a.version, a.genome_dim, a.body, a.act, a.trace, a.plast, a.primary_score, a.trend_audit.status, a.adult_summary.regime, dm.final_pmax ?? ""].join(","));
    }
    const blob = new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `celltype_${sp.version_id}_leaderboard.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };
}

function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(300, cv.clientWidth || 700);
  const h = parseInt(cv.style.height, 10) || 260;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawMultiLineChart(cv, tipEl, seriesSpecs, opts) {
  const { ctx, w, h } = setupCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid"), warn = cssVar("--warn");
  const pad = { l: 64, r: 18, t: 24, b: 30 };
  const pw = Math.max(40, w - pad.l - pad.r), ph = Math.max(40, h - pad.t - pad.b);

  ctx.fillStyle = fg;
  ctx.font = "600 12px " + getComputedStyle(document.body).fontFamily;
  ctx.fillText(opts.title || "", pad.l, 15);

  if (!seriesSpecs.length) {
    ctx.fillStyle = muted;
    ctx.fillText("暂无可见曲线（请在下方图例开启或切换参数）", pad.l + 20, pad.t + ph / 2);
    return;
  }

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  const scaleMode = opts.yScale || "linear";
  for (const s of seriesSpecs) {
    for (let i = 0; i < s.x.length; i++) {
      if (s.x[i] < xMin) xMin = s.x[i];
      if (s.x[i] > xMax) xMax = s.x[i];
      const mv = mapY(s.y[i], scaleMode);
      if (Number.isFinite(mv)) {
        if (mv < yMin) yMin = mv;
        if (mv > yMax) yMax = mv;
      }
    }
  }
  if (opts.refVal !== null && opts.refVal !== undefined) {
    const rm = mapY(opts.refVal, scaleMode);
    if (rm < yMin) yMin = rm;
    if (rm > yMax) yMax = rm;
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = 0; yMax = 1; }
  const ySpan = Math.max(1e-6, yMax - yMin);
  yMin -= ySpan * 0.06;
  yMax += ySpan * 0.08;
  const xSpan = Math.max(1, xMax - xMin);
  const toX = xv => pad.l + ((xv - xMin) / xSpan) * pw;
  const toY = mv => pad.t + (1 - (mv - yMin) / (yMax - yMin)) * ph;

  // Shaded audit / region bands
  if (opts.bands) {
    for (const b of opts.bands) {
      const bx0 = Math.max(pad.l, toX(b.x0)), bx1 = Math.min(pad.l + pw, toX(b.x1));
      if (bx1 > bx0) {
        ctx.fillStyle = b.color;
        ctx.fillRect(bx0, pad.t, bx1 - bx0, ph);
      }
    }
  }

  // Grid & axes
  ctx.strokeStyle = grid;
  ctx.lineWidth = 1;
  ctx.font = "11px var(--mono)";
  ctx.fillStyle = muted;
  for (let g = 0; g <= 4; g++) {
    const mv = yMin + (yMax - yMin) * (g / 4);
    const py = toY(mv);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    const rawV = invMapY(mv, scaleMode);
    ctx.fillText(fmtNum(rawV), 6, py + 4);
  }
  for (let g = 0; g <= 5; g++) {
    const xv = xMin + xSpan * (g / 5);
    const px = toX(xv);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    ctx.fillText(String(Math.round(xv)), px - 10, pad.t + ph + 16);
  }

  // Reference line
  if (opts.refVal !== null && opts.refVal !== undefined) {
    const ry = toY(mapY(opts.refVal, scaleMode));
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = warn;
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(pad.l, ry); ctx.lineTo(pad.l + pw, ry); ctx.stroke();
    ctx.fillStyle = warn;
    ctx.fillText(opts.refLabel || "", pad.l + 6, ry - 5);
    ctx.restore();
  }
  if (opts.vlines) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = muted;
    for (const vl of opts.vlines) {
      const vx = toX(vl.x);
      ctx.beginPath(); ctx.moveTo(vx, pad.t); ctx.lineTo(vx, pad.t + ph); ctx.stroke();
      ctx.fillStyle = muted;
      ctx.fillText(vl.label, vx + 3, pad.t + 12);
    }
    ctx.restore();
  }

  // Plot lines
  for (const s of seriesSpecs) {
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.8;
    if (s.dash && s.dash.length) ctx.setLineDash(s.dash);
    ctx.beginPath();
    for (let i = 0; i < s.x.length; i++) {
      const px = toX(s.x[i]);
      const py = toY(mapY(s.y[i], scaleMode));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Hover crosshair
  if (opts.hoverFrac !== null && opts.hoverFrac >= 0 && opts.hoverFrac <= 1) {
    const hxVal = xMin + opts.hoverFrac * xSpan;
    const hpx = toX(hxVal);
    ctx.save();
    ctx.strokeStyle = fg;
    ctx.globalAlpha = 0.45;
    ctx.beginPath(); ctx.moveTo(hpx, pad.t); ctx.lineTo(hpx, pad.t + ph); ctx.stroke();
    ctx.restore();

    const rows = [];
    for (const s of seriesSpecs) {
      if (!s.x.length) continue;
      let bestI = 0, bestD = Infinity;
      for (let i = 0; i < s.x.length; i++) {
        const d = Math.abs(s.x[i] - hxVal);
        if (d < bestD) { bestD = d; bestI = i; }
      }
      rows.push({ label: s.label, color: s.color, x: s.x[bestI], val: s.rawY ? s.rawY[bestI] : s.y[bestI] });
    }
    rows.sort((a, b) => b.val - a.val);
    if (rows.length) {
      tipEl.style.display = "block";
      tipEl.style.left = (hpx > w * 0.62 ? Math.max(8, hpx - 240) : Math.min(w - 230, hpx + 12)) + "px";
      tipEl.style.top = "28px";
      tipEl.innerHTML = `<div class="mono" style="font-weight:700;margin-bottom:3px;">${opts.xPrefix || "x="}${Math.round(rows[0].x)}</div>` +
        rows.slice(0, 10).map(r => `<div style="display:flex;justify-content:space-between;gap:10px;"><span style="color:${r.color};">● ${r.label}</span><span class="mono">${fmtNum(r.val)}</span></div>`).join("") +
        (rows.length > 10 ? `<div class="muted">... 另有 ${rows.length - 10} 项</div>` : "");
    }
  } else {
    tipEl.style.display = "none";
  }

  cv.onmousemove = ev => {
    const rect = cv.getBoundingClientRect();
    const frac = (ev.clientX - rect.left - pad.l) / pw;
    if (frac >= 0 && frac <= 1 && opts.onHover) opts.onHover(frac);
  };
  cv.onmouseleave = () => { if (opts.onHover) opts.onHover(-1); };
}

function renderCurvesTab() {
  const v = curVer();
  const fitSel = document.getElementById("fitSel");
  const paramSel = document.getElementById("paramSel");
  const paramScaleSel = document.getElementById("paramScaleSel");
  const smoothSel = document.getElementById("smoothSel");

  // Populate paramSel grouped cleanly via <optgroup>
  const avail = v.curve_catalog || [];
  if (!avail.some(c => c.key === state.paramMetric)) state.paramMetric = pickDefaultParam(v);
  const catOrder = [["param", "物理与接线参数"], ["fplast", "局部可塑性 f_plast"], ["anatomy", "神经解剖统计"], ["evo", "演化与 GA 过程指标"]];
  const byCat = new Map(catOrder.map(([k]) => [k, []]));
  for (const c of avail) {
    const bucket = byCat.has(c.category) ? c.category : "param";
    byCat.get(bucket).push(c);
  }
  paramSel.innerHTML = catOrder.map(([ck, clbl]) => {
    const items = byCat.get(ck) || [];
    if (!items.length) return "";
    return `<optgroup label="${clbl}">${items.map(c => `<option value="${c.key}" ${c.key === state.paramMetric ? "selected" : ""}>${c.label}</option>`).join("")}</optgroup>`;
  }).join("");
  fitSel.value = state.fitMetric;
  paramScaleSel.value = state.paramScale;
  smoothSel.value = String(state.smooth);

  fitSel.onchange = () => { state.fitMetric = fitSel.value; drawCurveCanvases(); };
  paramSel.onchange = () => { state.paramMetric = paramSel.value; drawCurveCanvases(); };
  paramScaleSel.onchange = () => { state.paramScale = paramScaleSel.value; drawCurveCanvases(); };
  smoothSel.onchange = () => { state.smooth = parseInt(smoothSel.value, 10) || 1; drawCurveCanvases(); };

  const fArms = filteredArms();
  document.getElementById("top6Btn").onclick = () => {
    const keep = new Set(fArms.slice(0, 6).map(a => a.arm));
    state.hiddenArms = new Set(v.arms.map(a => a.arm).filter(id => !keep.has(id)));
    renderCurvesTab();
  };
  document.getElementById("showAllBtn").onclick = () => { state.hiddenArms.clear(); renderCurvesTab(); };
  document.getElementById("hideAllBtn").onclick = () => {
    state.hiddenArms = new Set(v.arms.map(a => a.arm));
    renderCurvesTab();
  };

  // Build legend
  const legEl = document.getElementById("curveLegend");
  legEl.innerHTML = "";
  fArms.forEach((a, i) => {
    const color = PALETTE[(a.rank - 1) % PALETTE.length];
    const off = state.hiddenArms.has(a.arm);
    const btn = document.createElement("button");
    btn.className = "leg-item" + (off ? " off" : "");
    btn.title = "单击显隐 / 双击独显";
    btn.innerHTML = `<span class="leg-swatch" style="background:${color};"></span><span class="mono">#${a.rank} ${a.short_label}</span><span class="mono muted">${fmtScore(a.primary_score, v.spec.score_format)}</span>`;
    btn.onclick = () => {
      if (state.hiddenArms.has(a.arm)) state.hiddenArms.delete(a.arm);
      else state.hiddenArms.add(a.arm);
      renderCurvesTab();
    };
    btn.ondblclick = () => {
      const vis = visiblePlotArms();
      if (vis.length === 1 && vis[0].arm === a.arm) state.hiddenArms.clear();
      else state.hiddenArms = new Set(v.arms.map(x => x.arm).filter(id => id !== a.arm));
      renderCurvesTab();
    };
    legEl.appendChild(btn);
  });

  drawCurveCanvases();
}

function drawCurveCanvases(hoverFrac = -1) {
  const v = curVer();
  const vis = visiblePlotArms();
  const cvFit = document.getElementById("cvFit"), tipFit = document.getElementById("tipFit");
  const cvParam = document.getElementById("cvParam"), tipParam = document.getElementById("tipParam");
  const kSmooth = state.smooth;

  const fitSpecs = [];
  const paramSpecs = [];
  for (const a of vis) {
    const color = PALETTE[(a.rank - 1) % PALETTE.length];
    const dash = a.plast === "hand" && v.spec.has_fplast ? [5, 3] : [];
    const width = a.rank <= 3 ? 2.4 : 1.7;
    if (state.fitMetric === "dyn_dev_trace") {
      const raw = a.curves.series.dyn_dev_trace || [];
      if (raw.length) {
        const xs = raw.map((_, idx) => idx);
        fitSpecs.push({ label: `#${a.rank} ${a.short_label}`, color, dash, width, x: xs, y: smoothArr(raw, kSmooth), rawY: raw });
      }
    } else {
      const raw = a.curves.series[state.fitMetric] || [];
      if (raw.length && a.curves.gens.length === raw.length) {
        fitSpecs.push({ label: `#${a.rank} ${a.short_label}`, color, dash, width, x: a.curves.gens, y: smoothArr(raw, kSmooth), rawY: raw });
      }
    }
    const pRaw = a.curves.series[state.paramMetric] || [];
    if (pRaw.length && a.curves.gens.length === pRaw.length) {
      paramSpecs.push({ label: `#${a.rank} ${a.short_label}`, color, dash, width, x: a.curves.gens, y: smoothArr(pRaw, kSmooth), rawY: pRaw });
    }
  }

  const maxGen = vis.length && vis[0].curves.gens.length ? vis[0].curves.gens[vis[0].curves.gens.length - 1] : v.spec.default_evo_gens;
  const pItem = (v.curve_catalog || []).find(c => c.key === state.paramMetric);
  const pTitle = pItem ? pItem.label : state.paramMetric;

  drawMultiLineChart(cvFit, tipFit, fitSpecs, {
    title: `适应度曲线 · ${state.fitMetric}（训练回报口径，随机基线=${v.spec.evo_score_baseline} · 虚线=半程审查起点 gen ${Math.round(maxGen/2)}）`,
    refVal: v.spec.evo_score_baseline,
    refLabel: `随机基线 (${v.spec.evo_score_baseline})`,
    bands: [{ x0: maxGen * 0.5, x1: maxGen, color: "rgba(56, 189, 248, 0.045)" }],
    vlines: [{ x: maxGen * 0.5, label: "趋势审查半程线" }],
    xPrefix: "gen ",
    hoverFrac,
    onHover: frac => drawCurveCanvases(frac),
  });
  drawMultiLineChart(cvParam, tipParam, paramSpecs, {
    title: `物理参数与机制演化曲线 · ${pTitle}`,
    yScale: state.paramScale,
    bands: [{ x0: maxGen * 0.5, x1: maxGen, color: "rgba(56, 189, 248, 0.045)" }],
    xPrefix: "gen ",
    hoverFrac,
    onHover: frac => drawCurveCanvases(frac),
  });
}

function renderAdultTab() {
  const v = curVer();
  const card = document.getElementById("adultCard");
  const arms = filteredArms();

  const hasRewireLive = arms.some(a => a.live && a.live.rewire_cnt !== null && a.live.rewire_cnt !== undefined);
  const liveHtml = `<div style="margin-bottom:8px;"><strong>${v.spec.display_name} · 活体神经网络与解剖统计对照</strong> <span class="muted" style="font-size:11px;">（未记录字段统一显示 —，不再以假 0 掩盖）</span></div>
    <div class="tbl-wrap" style="margin-bottom:14px;"><table><thead><tr><th>#</th><th>臂名</th><th>盲测分</th><th>Exc% / Inhib%</th><th>活跃 S→M 节点</th><th>发放密度 Fire%</th><th>常亮癫痫 Alw1%</th><th>负负积 NegNeg%</th><th>死电机 DeadMot%</th>${hasRewireLive ? "<th>有效权 ActW%</th><th>重连数 / 转正率</th>" : ""}</tr></thead><tbody>` +
    arms.map(a => {
      const lv = a.live;
      const s2mTxt = (lv.s2m_total_active !== null && lv.s2m_total_active !== undefined) ? String(lv.s2m_total_active) : "—";
      const rewCol = hasRewireLive
        ? `<td class="mono">${fmtPctOrDash(lv.active_pos, 1)}</td><td class="mono">${fmtCnt(lv.rewire_cnt)} (${fmtPctOrDash(lv.rewire_to_active_rate, 1)})</td>`
        : "";
      return `<tr><td class="mono">#${a.rank}</td><td class="mono">${a.arm}</td><td class="mono">${fmtScore(a.primary_score, v.spec.score_format)}</td><td class="mono">${lv.exc_pct.toFixed(1)}% / ${lv.inhib_pct.toFixed(1)}%</td><td class="mono">${s2mTxt}</td><td class="mono">${fmtPctOrDash(lv.firing_density, 1)}</td><td class="mono">${fmtPctOrDash(lv.always_1_frac, 1)}</td><td class="mono">${fmtPctOrDash(lv.neg_neg_frac, 1)}</td><td class="mono">${fmtPctOrDash(lv.mot_dead_port_frac, 1)}</td>${rewCol}</tr>`;
    }).join("") +
    `</tbody></table></div>`;

  if (!v.spec.has_adult_convergence) {
    card.innerHTML = liveHtml +
      `<div style="padding:10px 12px;border-radius:8px;border:1px dashed var(--border);background:var(--bg-soft);"><strong>成体权重 W(t) 12 段生命周期</strong> <span class="muted">· 本版本未落盘 12 段成体 W(t) 分段审计（自 V3 起启用）。</span></div>`;
    return;
  }

  const metricOpts = [
    ["w_mid_mean_abs", "中层均值 |W_mid|mean（分清稳态 vs 权爆）"],
    ["w_mid_max_abs", "中层峰值 |W_mid|max（抓 bang-bang 开关）"],
    ["w_mot_mean_abs", "运动均值 |W_mot|mean"],
    ["w_mot_max_abs", "运动峰值 |W_mot|max"],
    ["dw_seg_mean_abs", "每600拍突触总改动 |ΔW_seg|mean（抓后期冻结）"],
    ["seg_score", "每600拍分段池塘得分 seg_score"],
  ];
  const hasTraceSeg = arms.some(a => a.adult_convergence && a.adult_convergence.length && a.adult_convergence[0].e_mid_mean_abs !== undefined);
  if (hasTraceSeg) {
    metricOpts.push(
      ["e_mid_mean_abs", "中层迹均值 |e_mid|mean（记忆通道）"],
      ["e_mid_max_abs", "中层迹峰值 |e_mid|max"],
      ["e_mot_mean_abs", "运动迹均值 |e_mot|mean"],
      ["de_seg_mean_abs", "每600拍迹变化 |Δe_seg|mean"],
    );
  }
  const hasV5Seg = arms.some(a => a.adult_convergence && a.adult_convergence.length && a.adult_convergence[0].active_pos_frac !== undefined);
  if (hasV5Seg) {
    metricOpts.push(
      ["active_pos_frac", "成体非负有效边占比 active_pos_frac"],
      ["silent_zero_frac", "成体沉默零权边占比 silent_zero_frac"],
      ["rewire_cnt", "每600拍环形重连次数 rewire_cnt"],
      ["rewire_to_active", "重连后转正突触数 rewire_to_active"],
      ["g0_mean", "右壁全局广播通道 g0 均值"],
      ["g1_mean", "右壁全局广播通道 g1 均值"],
    );
  }
  const adultTitle = hasTraceSeg ? "成体权重 W(t) / 资格迹 e(t) 12 段生命周期曲线与分型" : "成体权重 W(t) 12 段生命周期曲线与分型";
  card.innerHTML = liveHtml + `
    <div style="margin-bottom:8px;"><strong>${adultTitle}</strong></div>
    <div class="row-flex">
      <div class="ctl-grp">
        <label>成体分段指标:
          <select id="adultMetricSel">${metricOpts.map(([k, l]) => `<option value="${k}" ${state.adultMetric===k?"selected":""}>${l}</option>`).join("")}</select>
        </label>
        <label><input type="checkbox" id="adultLogChk" ${state.adultLog?"checked":""} /> log10 对数尺度</label>
      </div>
      <div class="ctl-grp">
        <button class="btn sm" id="adTop6Btn">仅显 Top-6</button>
        <button class="btn sm" id="adAllBtn">全显筛选臂</button>
      </div>
    </div>
    <div class="chart-box">
      <canvas id="cvAdult" class="plot" style="height:320px;"></canvas>
      <div id="tipAdult" class="tooltip"></div>
    </div>
    <div class="legend" id="adultLegend"></div>
    <div class="tbl-wrap" style="margin-top:12px;">
      <table><thead><tr><th>#</th><th>臂名</th><th>成体状态</th><th>末段 |W_mid|mean</th><th>全寿 |W_mid|max</th><th>全寿 |W_mot|max</th><th>ΔW₀→ΔW₁₁ 保留比</th></tr></thead><tbody>` +
    arms.map(a => {
      const segs = a.adult_convergence || [];
      const wmEnd = segs.length ? segs[segs.length-1].w_mid_mean_abs : 0;
      return `<tr><td class="mono">#${a.rank}</td><td class="mono">${a.arm}</td><td>${adultBadge(a.adult_summary)}</td><td class="mono">${fmtNum(wmEnd)}</td><td class="mono">${fmtNum(a.adult_summary.w_mid_max)}</td><td class="mono">${fmtNum(a.adult_summary.w_mot_max)}</td><td class="mono">${a.adult_summary.dw_ratio.toFixed(3)}</td></tr>`;
    }).join("") + `</tbody></table></div>`;

  document.getElementById("adultMetricSel").onchange = e => { state.adultMetric = e.target.value; drawAdultCanvas(); };
  document.getElementById("adultLogChk").onchange = e => { state.adultLog = e.target.checked; drawAdultCanvas(); };
  document.getElementById("adTop6Btn").onclick = () => {
    const keep = new Set(arms.slice(0, 6).map(a => a.arm));
    state.hiddenArms = new Set(v.arms.map(a => a.arm).filter(id => !keep.has(id)));
    renderAdultTab();
  };
  document.getElementById("adAllBtn").onclick = () => { state.hiddenArms.clear(); renderAdultTab(); };

  const leg = document.getElementById("adultLegend");
  arms.forEach(a => {
    const color = PALETTE[(a.rank - 1) % PALETTE.length];
    const off = state.hiddenArms.has(a.arm);
    const btn = document.createElement("button");
    btn.className = "leg-item" + (off ? " off" : "");
    btn.innerHTML = `<span class="leg-swatch" style="background:${color};"></span><span class="mono">#${a.rank} ${a.short_label}</span>`;
    btn.onclick = () => {
      if (state.hiddenArms.has(a.arm)) state.hiddenArms.delete(a.arm); else state.hiddenArms.add(a.arm);
      renderAdultTab();
    };
    btn.ondblclick = () => {
      const vis = visiblePlotArms();
      if (vis.length === 1 && vis[0].arm === a.arm) state.hiddenArms.clear();
      else state.hiddenArms = new Set(v.arms.map(x => x.arm).filter(id => id !== a.arm));
      renderAdultTab();
    };
    leg.appendChild(btn);
  });
  drawAdultCanvas();
}

function drawAdultCanvas(hoverFrac = -1) {
  const cv = document.getElementById("cvAdult"), tip = document.getElementById("tipAdult");
  if (!cv) return;
  const vis = visiblePlotArms();
  const isScore = state.adultMetric === "seg_score";
  const yMode = (!isScore && state.adultLog) ? "symlog" : "linear";
  const specs = vis.filter(a => a.adult_convergence && a.adult_convergence.length).map(a => {
    const color = PALETTE[(a.rank - 1) % PALETTE.length];
    const x = a.adult_convergence.map(s => 0.5 * (s.t_start + s.t_end));
    const y = a.adult_convergence.map(s => Number(s[state.adultMetric] || 0));
    return { label: `#${a.rank} ${a.short_label}`, color, width: a.rank <= 3 ? 2.4 : 1.7, x, y, rawY: y };
  });
  drawMultiLineChart(cv, tip, specs, {
    title: `成体 7,200 拍生命周期 (12 段 × 600 拍) · ${state.adultMetric}`,
    yScale: yMode,
    refVal: isScore ? 0.0 : null,
    refLabel: isScore ? "零分线" : "",
    vlines: [{ x: 2400, label: "S0→S1" }, { x: 4800, label: "S1→S2" }],
    xPrefix: "t ≈ ",
    hoverFrac,
    onHover: frac => drawAdultCanvas(frac),
  });
}

function renderAblationTab() {
  const v = curVer();
  const sp = v.spec;
  const sf = sp.score_format;
  const ablCols = v.ablation_catalog || [];
  const arms = filteredArms();
  const tbl = document.getElementById("ablHeatTable");
  const titleEl = document.getElementById("ablHeatTitle");
  if (titleEl) {
    const unitTxt = sf === "pct" ? "百分点 pp" : `${sp.primary_metric_label} 差值`;
    titleEl.innerHTML = `<strong>严格配对因果消融热力图（Δ vs 基准，单位：${unitTxt} · 精确置换显著性 * p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001）</strong>`;
  }

  const scale = sp.ablation_heat_scale || 0.12;
  let html = "<thead><tr><th>臂名</th><th>基准</th>" + ablCols.map(c => `<th title="${c.key}">${c.label}</th>`).join("") + "</tr></thead><tbody>";
  for (const a of arms) {
    html += `<tr><td class="mono">#${a.rank} <strong>${a.arm}</strong></td><td class="mono"><strong>${fmtScore(a.primary_score, sf)}</strong></td>`;
    for (const c of ablCols) {
      const ab = a.ablations[c.key];
      if (!ab) { html += `<td class="muted">—</td>`; continue; }
      const d = ab.delta;
      const alpha = Math.min(0.45, Math.abs(d) / scale * 0.42);
      const bg = d < -1e-4 ? `rgba(244,63,94,${alpha.toFixed(2)})` : (d > 1e-4 ? `rgba(16,185,129,${alpha.toFixed(2)})` : "transparent");
      const valTxt = fmtDelta1(d, sf);
      html += `<td class="mono" style="background:${bg};" title="${a.arm} | ${c.label}: score=${fmtScore(ab.score, sf)}, Δ=${valTxt}, p=${ab.p_exact.toExponential(1)}">${valTxt}${pStars(ab.p_exact)}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody>";
  tbl.innerHTML = html;

  const fpCard = document.getElementById("fplastCard");
  const mlpArms = arms.filter(a => a.f_plast && a.f_plast.has_fplast);
  const glu4Arms = arms.filter(a => a.f_plast && a.f_plast.plast_mode === "glu4");
  const gruArms = arms.filter(a => a.f_plast && a.f_plast.plast_mode === "gru2d");
  if (!mlpArms.length && glu4Arms.length) {
    const fmtGateQ = (qObj, gn) => {
      const g = qObj && qObj[gn];
      if (!g || g.med === undefined) return "—";
      return `${Number(g.p10).toFixed(2)}/${Number(g.med).toFixed(2)}/${Number(g.p90).toFixed(2)}`;
    };
    const fmtType5V5 = (fp, dom) => {
      const t5 = (fp.type5_params && fp.type5_params[dom]) || null;
      if (!t5 || t5.s_W === undefined) return "—";
      const bfe = t5.b_fe !== undefined ? Number(t5.b_fe).toFixed(1) : "—";
      const bfW = t5.b_fW !== undefined ? Number(t5.b_fW).toFixed(1) : "—";
      return `sW=${fmtNum(t5.s_W)} bf=(${bfe},${bfW})`;
    };
    fpCard.innerHTML = `<div style="margin-bottom:8px;"><strong>双型 4-GLU + u_rew 四门分位数与核团广播审计 (${glu4Arms.length} 臂 · 2×105D + FiLM + G=4 核团 + 右壁 2×4 全局口)</strong></div>` +
      `<div class="tbl-wrap"><table><thead><tr><th>#</th><th>臂名</th><th>盲测分</th><th>主导细胞型 &amp; type5</th><th>主导 4-GLU (E/I) / FiLM</th><th>f_e [p10/med/p90]</th><th>f_W [p10/med/p90]</th><th>i_e / i_W med</th><th>e_hebb / 3f</th><th>清迹 Δe_ret</th><th>重连 (转正%)</th><th>FiLM核间std / g0~r (peak@lag)</th></tr></thead><tbody>` +
      glu4Arms.map(a => {
        const fp = a.f_plast || {};
        const dom = fp.dominant_type || (a.live && a.live.inhib_pct > a.live.exc_pct ? "inhib" : "exc");
        const domLabel = dom === "inhib" ? "Inhib" : "Exc";
        const qg = fp.rollout_gate_quantiles || {};
        const qDom = qg[dom] || qg.overall || {};
        const ieMed = qDom.i_e && qDom.i_e.med !== undefined ? Number(qDom.i_e.med).toFixed(2) : "—";
        const iWMed = qDom.i_W && qDom.i_W.med !== undefined ? Number(qDom.i_W.med).toFixed(2) : "—";
        const ram = fp.reset_at_modulator || {};
        const clrMod = ram.clear_trace_on_mod !== undefined && ram.clear_trace_on_mod !== null ? Number(ram.clear_trace_on_mod).toFixed(2) : "—";
        const eh = fp.e_channel_hebb_corr !== null && fp.e_channel_hebb_corr !== undefined ? Number(fp.e_channel_hebb_corr).toFixed(2) : "—";
        const q3f = fp.quadrant_three_factor_score !== null && fp.quadrant_three_factor_score !== undefined ? Number(fp.quadrant_three_factor_score).toFixed(2) : "—";
        const gn = fp.glu4_norm !== null && fp.glu4_norm !== undefined ? Number(fp.glu4_norm).toFixed(2) : "—";
        const gNormTxt = (fp.glu4_exc_norm !== null && fp.glu4_exc_norm !== undefined && fp.glu4_inhib_norm !== null && fp.glu4_inhib_norm !== undefined)
          ? `${dom === "inhib" ? Number(fp.glu4_inhib_norm).toFixed(1) : Number(fp.glu4_exc_norm).toFixed(1)} (E:${Number(fp.glu4_exc_norm).toFixed(1)}/I:${Number(fp.glu4_inhib_norm).toFixed(1)})`
          : gn;
        const fn = fp.film_norm !== null && fp.film_norm !== undefined ? Number(fp.film_norm).toFixed(2) : "—";
        const rls = fp.rewire_live_summary || a.live || {};
        const rc = fmtCnt(rls.rewire_cnt);
        const rrate = rls.rewire_to_active_rate !== null && rls.rewire_to_active_rate !== undefined ? (Number(rls.rewire_to_active_rate) * 100).toFixed(1) + "%" : "—";
        const ba = a.broadcast_audit || fp.broadcast_audit || {};
        const nuc = ba.nuclei_audit || a.nuclei_audit || {};
        const xca = ba.xcorr_audit || {};
        const fstd = nuc.film_inter_nuc_std !== undefined && nuc.film_inter_nuc_std !== null ? Number(nuc.film_inter_nuc_std).toFixed(3) : "—";
        const grObj = xca.g0_vs_r_env || null;
        let g0r = "—";
        let g0rTitle = "";
        if (grObj && grObj.lag0 !== undefined) {
          g0r = Number(grObj.lag0).toFixed(2);
          if (grObj.best_corr !== undefined && grObj.best_lag !== undefined) {
            g0r += ` (${Number(grObj.best_corr).toFixed(2)}@${grObj.best_lag})`;
          }
          const g0p = xca.g0_vs_poison_prev;
          const g1r = xca.g1_vs_r_env;
          const pTxt = g0p && g0p.lag0 !== undefined ? `g0~pois: ${Number(g0p.lag0).toFixed(2)} (${Number(g0p.best_corr ?? g0p.lag0).toFixed(2)}@${g0p.best_lag ?? 0})` : "";
          const g1Txt = g1r && g1r.lag0 !== undefined ? `g1~r: ${Number(g1r.lag0).toFixed(2)} (${Number(g1r.best_corr ?? g1r.lag0).toFixed(2)}@${g1r.best_lag ?? 0})` : "";
          g0rTitle = [pTxt, g1Txt].filter(Boolean).join(" | ");
        } else if (grObj && grObj.max_abs_corr !== undefined) {
          g0r = Number(grObj.max_abs_corr).toFixed(2);
        }
        return `<tr><td class="mono">#${a.rank}</td><td class="mono">${a.arm}</td><td class="mono">${fmtScore(a.primary_score, sf)}</td><td class="mono"><strong>${domLabel}</strong> · ${fmtType5V5(fp, dom)}</td><td class="mono">${gNormTxt} / ${fn}</td><td class="mono">${fmtGateQ(qDom, "f_e")}</td><td class="mono">${fmtGateQ(qDom, "f_W")}</td><td class="mono">${ieMed} / ${iWMed}</td><td class="mono">${eh} / ${q3f}</td><td class="mono">${clrMod}</td><td class="mono">${rc} (${rrate})</td><td class="mono" title="${g0rTitle}">${fstd} / ${g0r}</td></tr>`;
      }).join("") + `</tbody></table></div>`;
    return;
  }
  if (!mlpArms.length && gruArms.length) {
    const fmtGateQ = (qObj, gn) => {
      const g = qObj && qObj[gn];
      if (!g || g.med === undefined) return "—";
      return `${Number(g.p10).toFixed(2)}/${Number(g.med).toFixed(2)}/${Number(g.p90).toFixed(2)}`;
    };
    const fmtType5Dom = (fp, dom) => {
      const t5 = (fp.type5_params && fp.type5_params[dom]) || null;
      if (!t5 || t5.s_W === undefined) return "—";
      return `sW=${fmtNum(t5.s_W)} bz=(${Number(t5.b_ze).toFixed(1)},${Number(t5.b_zW).toFixed(1)})`;
    };
    fpCard.innerHTML = `<div style="margin-bottom:8px;"><strong>原味 2D GRU 突触四门分位数与主导型机理审计 (${gruArms.length} 臂 · 34D 共享规则 + 逐节点 [s_W, b_ze, b_zW])</strong></div>` +
      `<div class="tbl-wrap"><table><thead><tr><th>#</th><th>臂名</th><th>盲测分</th><th>主导细胞型 &amp; type5</th><th>||GRU||</th><th>z_e [p10/med/p90]</th><th>z_W [p10/med/p90]</th><th>r_e [p10/med/p90]</th><th>r_W [p10/med/p90]</th><th>e_hebb</th><th>3f 相关</th><th>清迹 z_e (0→±0.2)</th></tr></thead><tbody>` +
      gruArms.map(a => {
        const fp = a.f_plast || {};
        const dom = fp.dominant_type || (a.live && a.live.inhib_pct > a.live.exc_pct ? "inhib" : "exc");
        const domLabel = dom === "inhib" ? "Inhib" : "Exc";
        const qg = fp.rollout_gate_quantiles || {};
        const qDom = qg[dom] || qg.overall || {};
        const rar = fp.reset_at_reward || {};
        const zRst = (rar.z_e_idle_r0 !== undefined && rar.z_e_reward_abs02 !== undefined)
          ? `${Number(rar.z_e_idle_r0).toFixed(2)}→${Number(rar.z_e_reward_abs02).toFixed(2)}`
          : "—";
        const eh = fp.e_channel_hebb_corr !== null && fp.e_channel_hebb_corr !== undefined ? Number(fp.e_channel_hebb_corr).toFixed(2) : "—";
        const q3f = fp.quadrant_three_factor_score !== null && fp.quadrant_three_factor_score !== undefined ? Number(fp.quadrant_three_factor_score).toFixed(2) : "—";
        const gn = fp.gru_norm !== null && fp.gru_norm !== undefined ? Number(fp.gru_norm).toFixed(2) : "—";
        return `<tr><td class="mono">#${a.rank}</td><td class="mono">${a.arm}</td><td class="mono">${fmtScore(a.primary_score, sf)}</td><td class="mono"><strong>${domLabel}</strong> · ${fmtType5Dom(fp, dom)}</td><td class="mono">${gn}</td><td class="mono">${fmtGateQ(qDom, "z_e")}</td><td class="mono">${fmtGateQ(qDom, "z_W")}</td><td class="mono">${fmtGateQ(qDom, "r_e")}</td><td class="mono">${fmtGateQ(qDom, "r_W")}</td><td class="mono">${eh}</td><td class="mono">${q3f}</td><td class="mono">${zRst}</td></tr>`;
      }).join("") + `</tbody></table></div>`;
    return;
  }
  if (!mlpArms.length) {
    fpCard.innerHTML = `<div class="muted">${sp.display_name} 无局部可塑性小网 f_plast（采用固定解析律）。</div>`;
    return;
  }
  const typeCols = ["exc", "inhib", "mot"].filter(tk =>
    mlpArms.some(a => a.f_plast && a.f_plast.origin_jacobian && Array.isArray(a.f_plast.origin_jacobian[tk]))
  );
  const inNames = ((mlpArms[0].f_plast && mlpArms[0].f_plast.input_names) || ["δ·e", "e", "|e|W", "ρ²W"]).join(", ");
  const typeLabels = { exc: "Exc", inhib: "Inhib", mot: "Motor" };

  fpCard.innerHTML = `<div style="margin-bottom:8px;"><strong>自由可塑性小网 f_plast 原点雅可比 ∂f/∂x(0) 与类型分化审计 (${mlpArms.length} 支学习律臂)</strong> <span class="muted" style="font-size:11px;">（输入: [${inNames}]）</span></div>` +
    `<div class="chart-box"><canvas id="cvFplast" class="plot" style="height:260px;"></canvas></div>` +
    `<div class="tbl-wrap" style="margin-top:10px;"><table><thead><tr><th>#</th><th>臂名</th><th>盲测分</th><th>基底 ||base||</th>` +
    typeCols.map(tk => `<th>${typeLabels[tk] || tk} 雅可比 [${inNames}]</th>`).join("") +
    `<th>类型分化比</th></tr></thead><tbody>` +
    mlpArms.map(a => {
      const fp = a.f_plast;
      const oj = fp.origin_jacobian || {};
      const tCells = typeCols.map(tk => {
        const vec = oj[tk];
        const s = Array.isArray(vec) ? vec.map(x => (x>=0?"+":"")+x.toFixed(2)).join(", ") : "—";
        return `<td class="mono">[${s}]</td>`;
      }).join("");
      return `<tr><td class="mono">#${a.rank}</td><td class="mono">${a.arm}</td><td class="mono">${fmtScore(a.primary_score, sf)}</td><td class="mono">${(fp.base_norm||0).toFixed(2)}</td>${tCells}<td class="mono">${(fp.eff_type_diff_ratio||0).toFixed(3)}</td></tr>`;
    }).join("") + `</tbody></table></div>`;
  drawFplastBars(mlpArms);
}

function drawFplastBars(mlpArms) {
  const cv = document.getElementById("cvFplast");
  if (!cv || !mlpArms.length) return;
  const { ctx, w, h } = setupCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid");
  const topArms = mlpArms.slice(0, 8);
  const pad = { l: 55, r: 16, t: 28, b: 44 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  let maxAbs = 1.0;
  for (const a of topArms) {
    const je = (a.f_plast.origin_jacobian && a.f_plast.origin_jacobian.exc) || [];
    for (const v of je) maxAbs = Math.max(maxAbs, Math.abs(v));
  }
  const toY = v => pad.t + ph * (0.5 - 0.45 * (v / maxAbs));
  const y0 = toY(0);
  ctx.strokeStyle = grid;
  ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + pw, y0); ctx.stroke();
  ctx.fillStyle = muted; ctx.font = "11px var(--mono)";
  ctx.fillText("+" + maxAbs.toFixed(1), 6, pad.t + 10);
  ctx.fillText("0.0", 6, y0 + 4);
  ctx.fillText("-" + maxAbs.toFixed(1), 6, pad.t + ph);

  const barColors = ["#10b981", "#38bdf8", "#f59e0b", "#f43f5e"];
  const jLabels = ["δ·e (三因子)", "e (二因子)", "|e|W (Hebb衰减)", "ρ²W (Oja刹车)"];
  jLabels.forEach((lbl, idx) => {
    ctx.fillStyle = barColors[idx];
    ctx.fillRect(pad.l + idx * 145, 8, 10, 8);
    ctx.fillStyle = fg;
    ctx.fillText(lbl, pad.l + idx * 145 + 14, 16);
  });

  const grpW = pw / topArms.length;
  topArms.forEach((a, gi) => {
    const je = (a.f_plast.origin_jacobian && a.f_plast.origin_jacobian.exc) || [0, 0, 0, 0];
    const gx = pad.l + gi * grpW + grpW * 0.14;
    const bw = (grpW * 0.72) / 4;
    for (let k = 0; k < 4; k++) {
      const val = je[k] || 0;
      const vy = toY(val);
      ctx.fillStyle = barColors[k];
      ctx.fillRect(gx + k * bw + 1, Math.min(y0, vy), Math.max(4, bw - 2), Math.abs(vy - y0));
    }
    ctx.fillStyle = fg;
    ctx.font = "10px var(--mono)";
    ctx.fillText("#" + a.rank + " " + a.short_label.slice(0, 12), gx, pad.t + ph + 16);
  });
}

function stopPond() {
  state.pondPlaying = false;
  if (state.pondTimer) { clearInterval(state.pondTimer); state.pondTimer = null; }
}

function renderPondAndExtraTab() {
  const v = curVer();
  const sf = v.spec.score_format;
  const pSec = document.getElementById("pondSection");
  const eCard = document.getElementById("extraCard");

  if (v.spec.has_trajectories) {
    const trArms = v.arms.filter(a => a.traj_compact);
    if (!trArms.some(a => a.arm === state.pondArm) && trArms.length) state.pondArm = trArms[0].arm;
    const curA = trArms.find(a => a.arm === state.pondArm) || trArms[0];
    const kinArms = filteredArms().filter(a => a.kinematics);

    pSec.innerHTML = `<div class="card">
      <div class="row-flex" style="margin-bottom:10px;">
        <div class="ctl-grp">
          <strong>PondWorld 2D 池塘行为交互回放 &amp; 动趋向性审计</strong>
          <select id="pondArmSel">${trArms.map(a => `<option value="${a.arm}" ${a.arm===state.pondArm?"selected":""}>#${a.rank} ${a.arm} (${fmtScore(a.primary_score, sf)})</option>`).join("")}</select>
          <button class="btn sm" id="pondPlayBtn">${state.pondPlaying ? "⏸ 暂停" : "▶ 播放"}</button>
          <select id="pondSpdSel">
            <option value="1" ${state.pondSpeed===1?"selected":""}>1x</option>
            <option value="3" ${state.pondSpeed===3?"selected":""}>3x</option>
            <option value="6" ${state.pondSpeed===6?"selected":""}>6x</option>
          </select>
        </div>
        <div class="ctl-grp" style="flex:1;min-width:220px;max-width:420px;">
          <input type="range" id="pondScrub" min="0" max="${curA && curA.traj_compact ? curA.traj_compact.t.length - 1 : 0}" value="${state.pondFrame}" style="width:100%;" />
          <span id="pondHud" class="mono" style="white-space:nowrap;">t=0</span>
        </div>
      </div>
      <div class="pond-wrap">
        <div>
          <canvas id="cvPond" style="width:100%;height:380px;display:block;border-radius:10px;border:1px solid var(--border);"></canvas>
          <div id="pondMeta" class="muted" style="font-size:11px;margin-top:6px;"></div>
        </div>
        <div>
          <div style="margin-bottom:6px;"><strong>${kinArms.length} 臂池塘运动学：食物刹车 vs 毒物逃离 (Orthokinesis) &amp; 趋化余弦</strong></div>
          <div class="tbl-wrap" style="max-height:390px;overflow-y:auto;">
            <table><thead><tr><th>#</th><th>臂名</th><th>食物上速度</th><th>空地速度</th><th>毒物上速度</th><th>毒/食比</th><th>cos(→食)</th><th>cos(→毒)</th><th>滞食%</th><th>滞毒%</th></tr></thead><tbody>` +
      kinArms.map(a => {
        const k = a.kinematics;
        return `<tr style="cursor:pointer;" data-pa="${a.arm}"><td class="mono">#${a.rank}</td><td class="mono">${a.short_label}</td><td class="mono">${k.speed_food.toFixed(4)}</td><td class="mono">${k.speed_idle.toFixed(4)}</td><td class="mono">${k.speed_poison.toFixed(4)}</td><td class="mono"><strong>${k.orthokinesis_ratio.toFixed(2)}×</strong></td><td class="mono">${k.cos_to_food>=0?"+":""}${k.cos_to_food.toFixed(3)}</td><td class="mono">${k.cos_to_poison>=0?"+":""}${k.cos_to_poison.toFixed(3)}</td><td class="mono">${k.food_pct.toFixed(1)}%</td><td class="mono">${k.poison_pct.toFixed(1)}%</td></tr>`;
      }).join("") + `</tbody></table></div></div></div></div>`;

    document.getElementById("pondArmSel").onchange = e => { state.pondArm = e.target.value; state.pondFrame = 0; drawPondFrame(); };
    document.getElementById("pondSpdSel").onchange = e => { state.pondSpeed = parseInt(e.target.value, 10) || 3; };
    document.getElementById("pondScrub").oninput = e => { state.pondFrame = parseInt(e.target.value, 10) || 0; drawPondFrame(); };
    document.getElementById("pondPlayBtn").onclick = () => {
      if (state.pondPlaying) { stopPond(); renderPondAndExtraTab(); return; }
      state.pondPlaying = true;
      document.getElementById("pondPlayBtn").textContent = "⏸ 暂停";
      state.pondTimer = setInterval(() => {
        const a = curVer().arms.find(x => x.arm === state.pondArm);
        if (!a || !a.traj_compact) return;
        const n = a.traj_compact.t.length;
        state.pondFrame = (state.pondFrame + state.pondSpeed) % n;
        const sc = document.getElementById("pondScrub");
        if (sc) sc.value = String(state.pondFrame);
        drawPondFrame();
      }, 65);
    };
    pSec.querySelectorAll("tr[data-pa]").forEach(tr => {
      tr.onclick = () => { state.pondArm = tr.dataset.pa; state.pondFrame = 0; renderPondAndExtraTab(); };
    });
    drawPondFrame();
  } else {
    pSec.innerHTML = `<div class="card"><span class="muted">${v.spec.display_name} · 环境为 <code>${v.spec.world_family}</code>，无连续 2D 池塘轨迹回放（自 V3 起启用）。</span></div>`;
  }

  // Unified extra exams table driven by extra_summary across ALL versions
  const exArms = v.arms.filter(a => a.extra_summary);
  if (!exArms.length) { eCard.innerHTML = `<div class="muted">当前版本暂无扩展加试归档。</div>`; return; }
  const firstCols = exArms[0].extra_summary.extra_cols || [];
  eCard.innerHTML = `<div style="margin-bottom:8px;"><strong>Top-K 冠军扩展加试与零样本泛化对比（${exArms.length} 臂）</strong></div>
    <div class="tbl-wrap"><table><thead><tr><th>#</th><th>冠军臂</th><th>N=384</th><th>N=768</th><th>N=1152</th>` +
    firstCols.map(c => `<th>${c.label}</th>`).join("") +
    `</tr></thead><tbody>` +
    exArms.map(a => {
      const es = a.extra_summary, bs = es.brain_scaling || {}, cols = es.extra_cols || [];
      return `<tr><td class="mono">#${a.rank}</td><td class="mono"><strong>${a.arm}</strong></td><td class="mono">${fmtScore(bs["384"], sf)}</td><td class="mono">${fmtScore(bs["768"], sf)}</td><td class="mono">${fmtScore(bs["1152"], sf)}</td>` +
        cols.map(c => `<td class="mono">${c.text || "—"}</td>`).join("") + `</tr>`;
    }).join("") + `</tbody></table></div>`;
}

function drawPondFrame() {
  const cv = document.getElementById("cvPond");
  const a = curVer().arms.find(x => x.arm === state.pondArm);
  if (!cv || !a || !a.traj_compact) return;
  const tr = a.traj_compact;
  const f = Math.max(0, Math.min(tr.t.length - 1, state.pondFrame));
  const { ctx, w, h } = setupCanvas(cv);
  const sz = Math.min(w, h) - 20;
  const ox = (w - sz) * 0.5, oy = (h - sz) * 0.5;
  const px = vx => ox + (vx + 1) * 0.5 * sz;
  const py = vy => oy + (1 - (vy + 1) * 0.5) * sz;

  const vFog = tr.v_fog[f], uSea = tr.u_season[f], sVal = tr.polarity * uSea;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#081226";
  ctx.fillRect(ox, oy, sz, sz);

  // Soft wall boundary |p| = 0.85
  ctx.strokeStyle = "rgba(148,163,184,0.35)";
  ctx.setLineDash([4, 4]);
  const wMargin = 0.85 * 0.5 * sz;
  ctx.strokeRect(ox + (sz * 0.5 - wMargin), oy + (sz * 0.5 - wMargin), wMargin * 2, wMargin * 2);
  ctx.setLineDash([]);

  // Fog veil
  if (vFog < 0.99) {
    ctx.fillStyle = `rgba(100, 116, 139, ${(0.55 * (1 - vFog)).toFixed(2)})`;
    ctx.fillRect(ox, oy, sz, sz);
  }

  // Patches 0..2 (A) and 3..5 (B)
  const rEatPx = 0.48 * 0.5 * sz;
  for (let m = 0; m < 6; m++) {
    const cx = px(tr.cx[f][m]), cy = py(tr.cy[f][m]), en = tr.E[f][m];
    const isFood = (m < 3) ? (sVal >= 0) : (sVal < 0);
    const col = isFood ? `rgba(16, 185, 129, ${(0.22 + 0.65 * en).toFixed(2)})` : `rgba(244, 63, 94, ${(0.22 + 0.65 * en).toFixed(2)})`;
    ctx.beginPath(); ctx.arc(cx, cy, rEatPx, 0, Math.PI * 2);
    ctx.strokeStyle = isFood ? "rgba(16,185,129,0.22)" : "rgba(244,63,94,0.22)";
    ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, Math.max(5, 16 * en), 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.fillStyle = "#fff"; ctx.font = "10px var(--mono)";
    ctx.fillText((m < 3 ? "A" : "B") + (m % 3) + (isFood ? "+" : "-"), cx - 10, cy - 10);
  }

  // Trail (last 18 frames)
  const t0 = Math.max(0, f - 18);
  ctx.beginPath();
  for (let k = t0; k <= f; k++) {
    const tx = px(tr.x[k]), ty = py(tr.y[k]);
    if (k === t0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
  }
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.0; ctx.stroke();

  // Body & heading
  const bx = px(tr.x[f]), by = py(tr.y[f]), th = tr.th[f];
  ctx.beginPath(); ctx.arc(bx, by, 7, 0, Math.PI * 2);
  ctx.fillStyle = "#fde047"; ctx.fill();
  ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.5; ctx.stroke();
  if (a.body === "fish") {
    ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + 15 * Math.cos(th), by - 15 * Math.sin(th));
    ctx.strokeStyle = "#fde047"; ctx.lineWidth = 2.5; ctx.stroke();
  }

  const hud = document.getElementById("pondHud");
  if (hud) hud.textContent = `t=${tr.t[f]}/7200 | 季节u=${uSea.toFixed(2)} | 雾v=${vFog.toFixed(2)} | r=${tr.r[f].toFixed(3)}`;
  const meta = document.getElementById("pondMeta");
  if (meta) meta.textContent = `世界#${tr.world_seed} (s0=${tr.polarity>=0?"+1":"-1"}) · 绿=当前食物 · 红=当前毒物 · 虚框=|p|>0.85软墙区 · ${a.body==="jelly"?"水母全向":"游鱼前向差速箭头"}`;
}

function renderCrossTab() {
  const cTitle = document.getElementById("crossTblTitle");
  if (cTitle) cTitle.innerHTML = `<strong>跨代里程碑总览：基因维度精简 vs 最高盲测分演进 (${versionRangeLabel()})</strong>`;
  const tbl = document.getElementById("crossTbl");
  let rows = "<thead><tr><th>版本</th><th>环境族</th><th>臂数</th><th>基因维</th><th>冠军臂</th><th>冠军盲测分</th><th>全臂均值 / 中位</th><th>代表机制与突破</th></tr></thead><tbody>";
  for (const vid of DATA.version_order) {
    const v = DATA.versions[vid], ov = v.overview, sp = v.spec;
    rows += `<tr><td class="mono"><strong>${vid.toUpperCase()}</strong></td><td class="mono">${sp.world_family}</td><td class="mono">${ov.n_arms}</td><td class="mono">${sp.dim_summary}</td><td class="mono">${ov.best_arm}</td><td class="mono"><strong>${fmtScore(ov.best_score, sp.score_format)}</strong></td><td class="mono">${fmtScore(ov.mean_score, sp.score_format)} / ${fmtScore(ov.median_score, sp.score_format)}</td><td>${sp.subtitle}</td></tr>`;
  }
  rows += "</tbody>";
  tbl.innerHTML = rows;

  const fDiv = document.getElementById("factorialDiv");
  let fHtml = "";
  for (const vid of DATA.version_order.slice().reverse()) {
    const v = DATA.versions[vid];
    if (!v || !v.factorial) continue;
    fHtml += `<div style="margin-bottom:8px;"><strong>${vid.toUpperCase()} 因子主效应 (${v.spec.primary_metric_label})</strong><div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;">`;
    for (const [fk, buckets] of Object.entries(v.factorial)) {
      const items = Object.entries(buckets).map(([k, st]) => `${k}: ${fmtScore(st.mean, v.spec.score_format)} (max ${fmtScore(st.max, v.spec.score_format)})`).join(" | ");
      fHtml += `<div class="chip" style="border-radius:6px;"><strong>${fk}</strong>: ${items}</div>`;
    }
    fHtml += "</div></div>";
  }
  fDiv.innerHTML = fHtml;

  // Cross-version champion progress curves (normalized to end-gen progress [0..1] on x, gain over random baseline on y)
  const cv = document.getElementById("cvCross"), tip = document.getElementById("tipCross");
  const crossSpecs = [];
  DATA.version_order.forEach((vid, i) => {
    const v = DATA.versions[vid];
    const champ = v.arms[0];
    if (!champ || !champ.curves.gens.length) return;
    const raw = champ.curves.series.elite_ema || [];
    const maxG = champ.curves.gens[champ.curves.gens.length - 1] || 1;
    const xPct = champ.curves.gens.map(g => (100.0 * g) / maxG);
    const yGain = raw.map(val => val - v.spec.evo_score_baseline);
    crossSpecs.push({
      label: `${vid.toUpperCase()} 冠军: ${champ.short_label}`,
      color: PALETTE[i % PALETTE.length],
      width: 2.3,
      x: xPct,
      y: smoothArr(yGain, 3),
      rawY: yGain,
    });
  });
  function drawCrossChart(hoverFrac = -1) {
    const title = `各代冠军训练期相对随机基线增益曲线（${versionRangeLabel()} · 横轴归一化演化进度 0%–100%）`;
    drawMultiLineChart(cv, tip, crossSpecs, {
      title,
      refVal: 0.0,
      refLabel: "随机基线 (Δ=0)",
      xPrefix: "进度 ",
      hoverFrac,
      onHover: frac => drawCrossChart(frac),
    });
  }
  drawCrossChart(-1);
}

function renderTabContent() {
  const sections = ["leaderboard", "curves", "adult", "ablation", "pond", "cross"];
  for (const s of sections) {
    const el = document.getElementById("tab-" + s);
    if (el) el.classList.toggle("panel-hidden", state.tab !== s);
  }
  if (state.tab === "leaderboard") renderLeaderboardTab();
  else if (state.tab === "curves") renderCurvesTab();
  else if (state.tab === "adult") renderAdultTab();
  else if (state.tab === "ablation") renderAblationTab();
  else if (state.tab === "pond") renderPondAndExtraTab();
  else if (state.tab === "cross") renderCrossTab();
}

function drawActiveCharts() {
  if (state.tab === "curves") drawCurveCanvases();
  else if (state.tab === "adult" && curVer().spec.has_adult_convergence) drawAdultCanvas();
  else if (state.tab === "ablation") {
    const mlpArms = filteredArms().filter(a => a.f_plast && a.f_plast.has_fplast);
    if (mlpArms.length) drawFplastBars(mlpArms);
  }
  else if (state.tab === "pond" && curVer().spec.has_trajectories) drawPondFrame();
  else if (state.tab === "cross") renderCrossTab();
}

function renderAll() {
  buildVersionTabs();
  buildKPIs();
  buildFilterBar();
  buildNavTabs();
  renderTabContent();
}

window.addEventListener("resize", () => drawActiveCharts());
state.paramMetric = pickDefaultParam(curVer());
if (curVer() && curVer().arms[0]) state.pondArm = curVer().arms[0].arm;
renderAll();
</script>
</body>
</html>
"""


def generate_dashboard_html(
    dataset: dict[str, Any],
    out_path: Path | str,
) -> Path:
    """Render self-contained offline interactive HTML dashboard from a loaded dataset."""
    compact_json = json.dumps(dataset, ensure_ascii=False, separators=(",", ":"))
    safe_json = compact_json.replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__UNIFIED_DATA_JSON__", safe_json)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(html.encode("utf-8"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="celltype_dashboard",
        description="Build universal zero-CDN offline HTML curve dashboard and optional frozen summary JSON across registered celltype_graph versions.",
    )
    parser.add_argument(
        "--versions",
        default="all",
        help="Comma-separated version IDs (e.g. 'v0,v1,v2,v3,v4,v5') or 'all'",
    )
    parser.add_argument(
        "--extra-run",
        action="append",
        default=[],
        help="Override runs directory for a version as 'version:path'",
    )
    parser.add_argument(
        "--out",
        default="docs/evidence/celltype-graph-v5/celltype_dashboard.html",
        help="Output HTML file path",
    )
    parser.add_argument(
        "--summary-out",
        default="docs/evidence/celltype-graph-v5/celltype_v0_v5_unified_summary.json",
        help="Output frozen unified summary JSON path (pass '' to skip)",
    )
    parser.add_argument(
        "--traj-stride",
        type=int,
        default=3,
        help="Trajectory frame downsample factor for PondWorld replay (default: 3)",
    )
    args = parser.parse_args(argv)

    req_versions = None if args.versions.strip().lower() == "all" else [
        v.strip().lower() for v in args.versions.split(",") if v.strip()
    ]
    overrides: dict[str, str] = {}
    for item in args.extra_run:
        if ":" not in item:
            raise ValueError(f"--extra-run must be 'version:path', got {item!r}")
        vid, path = item.split(":", 1)
        overrides[vid.strip().lower()] = path.strip()

    ds = load_all_versions(
        versions=req_versions,
        extra_runs=overrides or None,
        include_trajectories=True,
        traj_stride_downsample=max(1, int(args.traj_stride)),
    )
    out_html = generate_dashboard_html(ds, args.out)
    msg = (
        f"[celltype_dashboard] Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB) | "
        f"versions={ds['version_order']}"
    )
    if args.summary_out:
        out_sum = export_frozen_summary(ds, args.summary_out)
        msg += f" | summary={out_sum} ({out_sum.stat().st_size / 1024:.1f} KB)"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
