"""Unified zero-CDN offline single-file HTML dashboard assembler & CLI
for the modular three-domain (`Brain` / `Ops` / `World` + `Overview`) architecture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from experiments.evo.dashboard.interface import (
    export_frozen_summary,
    load_all_versions,
)
from experiments.evo.dashboard.pages_brain import (
    get_brain_page_css,
    get_brain_page_html,
    get_brain_page_js,
)
from experiments.evo.dashboard.pages_ops import (
    get_ops_page_css,
    get_ops_page_html,
    get_ops_page_js,
)
from experiments.evo.dashboard.pages_world import (
    get_world_page_css,
    get_world_page_html,
    get_world_page_js,
)
from experiments.evo.io_utils import _atomic_write_text


_BASE_CSS = r"""
  :root {
    --bg: #0c0e12;
    --bg-elev: #12151b;
    --bg-card: #161a22;
    --bg-soft: #1d222c;
    --bg-hover: rgba(255, 255, 255, 0.038);
    --border: rgba(255, 255, 255, 0.085);
    --border-strong: rgba(255, 255, 255, 0.16);
    --fg: #eef1f6;
    --fg-secondary: #b4bccb;
    --muted: #7c8698;
    --accent: #5b9cf6;
    --accent-soft: rgba(91, 156, 246, 0.14);
    --accent-2: #34d399;
    --good: #34d399;
    --good-soft: rgba(52, 211, 153, 0.13);
    --warn: #f0b429;
    --warn-soft: rgba(240, 180, 41, 0.14);
    --danger: #f06565;
    --danger-soft: rgba(240, 101, 101, 0.14);
    --purple: #a78bfa;
    --purple-soft: rgba(167, 139, 250, 0.14);
    --grid: rgba(255, 255, 255, 0.065);
    --axis: rgba(255, 255, 255, 0.18);
    --canvas-bg: #11141b;
    --pond-bg: #0f131a;
    --pond-grid: rgba(255, 255, 255, 0.055);
    --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 8px 24px rgba(0, 0, 0, 0.22);
    --mono: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    color-scheme: dark;
  }
  body.light {
    --bg: #f6f7f9;
    --bg-elev: #ffffff;
    --bg-card: #ffffff;
    --bg-soft: #f1f3f7;
    --bg-hover: rgba(15, 23, 42, 0.032);
    --border: #e3e7ef;
    --border-strong: #cdd4e0;
    --fg: #111827;
    --fg-secondary: #374151;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-soft: rgba(37, 99, 235, 0.09);
    --accent-2: #059669;
    --good: #059669;
    --good-soft: rgba(5, 150, 105, 0.10);
    --warn: #c27803;
    --warn-soft: rgba(194, 120, 3, 0.10);
    --danger: #dc2626;
    --danger-soft: rgba(220, 38, 38, 0.09);
    --purple: #7c3aed;
    --purple-soft: rgba(124, 58, 237, 0.09);
    --grid: rgba(15, 23, 42, 0.065);
    --axis: rgba(15, 23, 42, 0.18);
    --canvas-bg: #fafbfc;
    --pond-bg: #eef2f7;
    --pond-grid: rgba(15, 23, 42, 0.07);
    --shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.03);
    color-scheme: light;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--fg);
    font-family: var(--sans); font-size: 13px; line-height: 1.48;
    -webkit-font-smoothing: antialiased;
  }
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--muted); }

  /* Sticky Topbar Shell */
  .topbar-sticky {
    position: sticky; top: 0; z-index: 40;
    background: rgba(12, 14, 18, 0.86);
    backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }
  body.light .topbar-sticky { background: rgba(246, 247, 249, 0.88); }
  .topbar-inner {
    max-width: 1540px; margin: 0 auto; padding: 8px 18px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .brand { min-width: 0; flex: 1 1 260px; }
  .brand-title-row { display: flex; align-items: center; gap: 7px; }
  .brand-mark {
    display: inline-flex; align-items: center; justify-content: center;
    width: 22px; height: 22px; border-radius: 6px;
    background: var(--accent-soft); color: var(--accent);
    border: 1px solid rgba(91, 156, 246, 0.25); flex-shrink: 0;
  }
  .brand h1 {
    margin: 0; font-size: 14px; font-weight: 650; letter-spacing: -0.01em;
    color: var(--fg); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .brand p {
    margin: 1px 0 0; color: var(--muted); font-size: 11px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 560px;
  }
  .nav-tabs { display: flex; align-items: center; flex-shrink: 0; }
  .topbar-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
  .lock-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--bg-card); color: var(--fg-secondary);
    border: 1px solid var(--border-strong); border-radius: 999px;
    padding: 4px 10px; font-size: 11px; max-width: 260px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .lock-pill strong { color: var(--fg); font-weight: 600; }

  .wrap { max-width: 1540px; margin: 0 auto; padding: 12px 18px 40px; }

  /* Segmented Group, Buttons & Compact Inputs */
  .seg-group {
    display: inline-flex; flex-wrap: wrap; align-items: center; gap: 2px;
    background: var(--bg-soft); border: 1px solid var(--border);
    border-radius: 8px; padding: 2px;
  }
  .seg-btn {
    display: inline-flex; align-items: center; gap: 5px;
    background: transparent; color: var(--muted); border: 1px solid transparent;
    border-radius: 6px; padding: 4px 10px; font-size: 12px; font-weight: 500;
    cursor: pointer; font-family: inherit; transition: all 0.14s ease; white-space: nowrap;
  }
  .seg-btn:hover { color: var(--fg); background: var(--bg-hover); }
  .seg-btn.active {
    background: var(--bg-card); color: var(--fg); border-color: var(--border-strong);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.16); font-weight: 600;
  }
  body.light .seg-btn.active { box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08); }
  .seg-btn.active svg { color: var(--accent); }
  .seg-btn.sm { padding: 3px 8px; font-size: 11px; }
  .seg-cnt {
    font-size: 10px; color: var(--muted); font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .seg-btn.active .seg-cnt { color: var(--accent); }

  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 5px;
    background: var(--bg-soft); color: var(--fg-secondary); border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 10px; font-size: 12px; font-weight: 500;
    cursor: pointer; transition: all 0.14s ease; font-family: inherit; white-space: nowrap;
  }
  .btn:hover { border-color: var(--border-strong); color: var(--fg); background: var(--bg-hover); }
  .btn.active {
    background: var(--accent-soft); color: var(--accent);
    border-color: rgba(91, 156, 246, 0.45); font-weight: 600;
  }
  .btn.sm { padding: 3px 8px; font-size: 11px; border-radius: 6px; }
  .icon-btn { width: 30px; height: 30px; padding: 0; border-radius: 8px; }

  select, input[type="search"], input[type="text"] {
    background: var(--bg-soft); color: var(--fg); border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 8px; font-size: 12px; font-family: inherit;
    height: 28px; transition: border-color 0.14s ease, background 0.14s ease;
  }
  select:hover, input[type="search"]:hover, input[type="text"]:hover { border-color: var(--border-strong); }
  select:focus, input[type="search"]:focus, input[type="text"]:focus {
    outline: none; border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--accent-soft);
  }
  input[type="range"] {
    accent-color: var(--accent); cursor: pointer; background: transparent;
    border: none; padding: 0; height: 18px;
  }
  .search-box {
    position: relative; display: inline-flex; align-items: center;
  }
  .search-box svg {
    position: absolute; left: 8px; color: var(--muted); pointer-events: none;
  }
  .search-box input[type="search"] { padding-left: 26px; width: 220px; font-size: 11.5px; }

  /* Filter Bar & Collapsible Drawer */
  .filter-bar {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 7px 10px; margin-bottom: 12px; box-shadow: var(--shadow);
  }
  .filter-row { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .filter-row-main { justify-content: space-between; }
  .filter-ortho { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; flex: 1 1 auto; }
  .filter-actions { display: flex; align-items: center; gap: 6px; margin-left: auto; }
  .flt-sel-wrap {
    display: inline-flex; align-items: center; gap: 5px;
    background: var(--bg-soft); border: 1px solid var(--border); border-radius: 7px;
    padding: 0 4px 0 8px; height: 28px; transition: all 0.14s ease;
  }
  .flt-sel-wrap:hover { border-color: var(--border-strong); }
  .flt-sel-wrap.active { border-color: var(--accent); background: var(--accent-soft); }
  .flt-lbl { font-size: 11px; color: var(--muted); font-weight: 600; user-select: none; }
  .flt-sel-wrap.active .flt-lbl { color: var(--accent); }
  .flt-sel {
    border: none !important; background: transparent !important; box-shadow: none !important;
    height: 26px; padding: 0 4px; font-size: 11.5px; font-family: var(--mono);
    color: var(--fg); cursor: pointer; max-width: 155px;
  }
  .flt-sel option { background: var(--bg-elev); color: var(--fg); }
  .flt-badge {
    display: inline-flex; align-items: center; justify-content: center;
    min-width: 16px; height: 16px; padding: 0 4px; border-radius: 999px;
    background: var(--accent); color: #fff; font-size: 10px; font-weight: 700; font-family: var(--mono);
  }
  .chevron-icon { transition: transform 0.18s ease; }
  .btn.open .chevron-icon { transform: rotate(180deg); }

  .filter-drawer {
    display: none; flex-direction: column; gap: 6px;
    margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border);
  }
  .filter-drawer.open { display: flex; }
  .filter-facet-row { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
  .facet-grp { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-right: 8px; }
  .facet-lbl { font-size: 11px; color: var(--muted); font-weight: 500; margin-right: 2px; }

  .chip {
    background: var(--bg-soft); color: var(--fg-secondary); border: 1px solid var(--border);
    border-radius: 999px; padding: 2px 9px; font-size: 11px; cursor: pointer; font-family: inherit;
    transition: all 0.12s ease;
  }
  .chip:hover { border-color: var(--border-strong); color: var(--fg); }
  .chip.active {
    background: var(--accent-soft); color: var(--accent);
    border-color: rgba(91, 156, 246, 0.5); font-weight: 600;
  }
  .chip-sm {
    display: inline-block; background: var(--bg-soft); color: var(--fg-secondary);
    border: 1px solid var(--border); border-radius: 5px;
    padding: 1px 5px; font-size: 10px; line-height: 1.35; white-space: nowrap;
  }
  .chip-rows { display: flex; flex-direction: column; gap: 2px; }
  .chip-line { display: flex; flex-wrap: nowrap; gap: 3px; align-items: center; }

  /* Cards, Bento & Layout Helpers */
  .card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 13px 15px; box-shadow: var(--shadow);
  }
  .card-hdr {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 10px;
  }
  .card-title { font-size: 13px; font-weight: 600; color: var(--fg); }
  .card-sub { font-size: 11px; color: var(--muted); margin-left: 6px; }
  .bento-2 {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 14px;
  }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }
  @media (max-width: 540px) {
    .bento-2, .grid-2 { grid-template-columns: 1fr; }
  }
  .callout-subtle {
    border-left: 2px solid var(--accent); background: var(--bg-soft);
    color: var(--fg-secondary); padding: 6px 10px; border-radius: 0 6px 6px 0;
    font-size: 11px; line-height: 1.45;
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px; margin-bottom: 12px;
  }
  .kpi-card {
    position: relative; overflow: hidden;
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px 11px; box-shadow: var(--shadow);
  }
  .kpi-card::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: var(--kpi-stripe, var(--accent)); opacity: 0.85;
  }
  .kpi-lbl {
    font-size: 10.5px; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.05em; font-weight: 600;
  }
  .kpi-val {
    font-size: 20px; font-weight: 700; font-family: var(--mono);
    font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
    margin: 4px 0 3px; color: var(--fg);
  }
  .kpi-sub {
    font-size: 11px; color: var(--fg-secondary);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  /* Status Dots, Badges & Inline Ortho */
  .dot-status {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    margin-right: 5px; vertical-align: middle; flex-shrink: 0;
  }
  .dot-good { background: var(--good); }
  .dot-warn { background: var(--warn); }
  .dot-danger { background: var(--danger); }
  .dot-accent { background: var(--accent); }
  .dot-purple { background: var(--purple); }
  .dot-muted { background: var(--muted); }

  .ortho-inline {
    display: inline-flex; align-items: center; gap: 3px; white-space: nowrap;
    font-size: 11px; color: var(--fg-secondary);
  }
  .ortho-inline .dot-status { width: 6px; height: 6px; margin-right: 1px; }
  .ortho-2line {
    display: flex; flex-direction: column; gap: 1px; line-height: 1.28;
    font-size: 10.5px; color: var(--fg-secondary); white-space: nowrap;
  }
  .ortho-2line .ortho-l { display: inline-flex; align-items: center; gap: 3px; }
  .ortho-2line .dot-status { width: 5.5px; height: 5.5px; margin-right: 1px; }

  .badge {
    display: inline-flex; align-items: center; padding: 1px 7px; border-radius: 999px;
    font-size: 10.5px; font-weight: 600; font-family: var(--sans); white-space: nowrap;
  }
  .b-climb { background: var(--good-soft); color: var(--good); border: 1px solid rgba(52, 211, 153, 0.28); }
  .b-fake  { background: var(--warn-soft); color: var(--warn); border: 1px solid rgba(240, 180, 41, 0.28); }
  .b-conv  { background: var(--accent-soft); color: var(--accent); border: 1px solid rgba(91, 156, 246, 0.28); }
  .b-stuck { background: var(--bg-soft); color: var(--muted); border: 1px solid var(--border); }
  .b-exp   { background: var(--danger-soft); color: var(--danger); border: 1px solid rgba(240, 101, 101, 0.28); }
  .b-frz   { background: var(--purple-soft); color: var(--purple); border: 1px solid rgba(167, 139, 250, 0.28); }

  /* Tables & Sticky Scroll Containers */
  .tbl-wrap {
    overflow-x: auto; border-radius: 10px; border: 1px solid var(--border);
    background: var(--bg-card);
  }
  .tbl-scroll {
    max-height: 500px; overflow: auto; border-radius: 10px;
    border: 1px solid var(--border); background: var(--bg-card);
  }
  table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12px; }
  th, td {
    padding: 5px 8px; border-bottom: 1px solid var(--border);
    text-align: left; vertical-align: middle;
  }
  th {
    background: var(--bg-soft); color: var(--muted); font-size: 11px;
    font-weight: 600; cursor: pointer; user-select: none; white-space: nowrap;
    border-bottom: 1px solid var(--border-strong);
  }
  .tbl-scroll thead th { position: sticky; top: 0; z-index: 2; background: var(--bg-soft); }
  th:hover { color: var(--fg); }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr:hover td { background: var(--bg-hover); }
  tr.row-selected td {
    background: var(--accent-soft) !important;
    border-bottom-color: rgba(91, 156, 246, 0.35);
  }
  tr.row-selected td:first-child { box-shadow: inset 2px 0 0 var(--accent); }

  #ovLbTable th, #ovLbTable td { padding: 4px 6px; }
  #ovLbTable th { white-space: normal; line-height: 1.25; }
  #ovLbTable th small { display: block; font-size: 9.5px; font-weight: 500; color: var(--muted); opacity: 0.9; }
  #ovLbTable .chip-sm { padding: 0.5px 4px; font-size: 9.5px; }
  .ov-cell-2 { display: flex; flex-direction: column; gap: 1px; line-height: 1.25; white-space: nowrap; }

  .jump-grp { display: inline-flex; align-items: center; gap: 1px; white-space: nowrap; }
  .jump-link {
    background: transparent; border: 1px solid transparent; border-radius: 4px;
    color: var(--fg-secondary); font-size: 10.5px; font-weight: 500; font-family: var(--mono);
    padding: 2px 4px; cursor: pointer; transition: all 0.12s ease;
  }
  .jump-link:hover { color: var(--accent); background: var(--accent-soft); border-color: rgba(91, 156, 246, 0.25); }
  .jump-sep { color: var(--border-strong); font-size: 9.5px; user-select: none; }

  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .muted { color: var(--muted); }
  .row-flex { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: space-between; }
  .ctl-grp { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }

  /* Factorial Cards */
  .fact-block { margin-bottom: 10px; }
  .fact-block:last-child { margin-bottom: 0; }
  .fact-hdr { font-size: 11.5px; font-weight: 600; color: var(--fg); margin-bottom: 5px; }
  .fact-grid { display: flex; flex-direction: column; gap: 5px; }
  .fact-row {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    padding: 5px 8px; border-radius: 7px; background: var(--bg-soft); border: 1px solid var(--border);
  }
  .fact-key {
    font-size: 11px; font-weight: 600; color: var(--muted); min-width: 56px;
    font-family: var(--mono); text-transform: uppercase;
  }
  .fact-lvls { display: flex; flex-wrap: wrap; gap: 6px; flex: 1; }
  .fact-pill {
    display: inline-flex; align-items: baseline; gap: 5px;
    background: var(--bg-card); border: 1px solid var(--border); border-radius: 5px;
    padding: 2px 7px; font-size: 11px;
  }

  /* Charts, Frosted Tooltips & Scrollable Legends */
  .chart-box { position: relative; width: 100%; margin-top: 8px; }
  canvas.plot {
    width: 100%; display: block; cursor: crosshair; border-radius: 8px;
    background: var(--canvas-bg); border: 1px solid var(--border);
  }
  .tooltip {
    position: absolute; pointer-events: none; z-index: 25; display: none;
    background: rgba(18, 21, 27, 0.86);
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    border: 1px solid var(--border-strong); border-radius: 8px;
    padding: 8px 10px; font-size: 11px; box-shadow: var(--shadow);
    min-width: 220px; max-width: 340px; color: var(--fg);
  }
  body.light .tooltip { background: rgba(255, 255, 255, 0.88); }
  .tip-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-weight: 700; padding-bottom: 4px; margin-bottom: 4px;
    border-bottom: 1px solid var(--border);
  }
  .tip-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 1.5px 0; font-size: 11px;
  }
  .tip-row.is-focus { font-weight: 700; color: var(--fg); }
  .tip-left { display: inline-flex; align-items: center; gap: 5px; min-width: 0; }
  .tip-rank { font-size: 10px; min-width: 18px; color: var(--muted); }
  .tip-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
  .tip-lbl { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 195px; }
  .tip-val { font-variant-numeric: tabular-nums; flex-shrink: 0; }
  .tip-sep { margin-top: 4px; padding-top: 4px; border-top: 1px dashed var(--border-strong); }

  .legend {
    display: flex; flex-wrap: wrap; gap: 5px; margin-top: 10px; padding-top: 8px;
    border-top: 1px solid var(--border);
  }
  .legend-scroll {
    max-height: 92px; overflow-y: auto; display: flex; flex-wrap: wrap; gap: 5px;
    margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--border);
  }
  .leg-item {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 7px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--bg-soft); font-size: 11px; cursor: pointer;
    user-select: none; color: var(--fg-secondary); font-family: inherit;
    transition: border-color 0.12s ease, opacity 0.12s ease;
  }
  .leg-item:hover { border-color: var(--border-strong); color: var(--fg); }
  .leg-item.active-focus { border-color: var(--accent); background: var(--accent-soft); color: var(--fg); }
  .leg-item.off { opacity: 0.32; }
  .leg-swatch { display: inline-block; width: 11px; height: 3px; border-radius: 2px; flex-shrink: 0; }

  .panel-hidden { display: none !important; }
  .heat-tbl td, .heat-tbl th { text-align: center; padding: 5px 6px; font-size: 11px; }
  .heat-tbl td:first-child, .heat-tbl th:first-child { text-align: left; white-space: nowrap; }
"""

_SHARED_JS = r"""
"use strict";
const DATA = JSON.parse(document.getElementById("unifiedData").textContent);

const PALETTE = [
  "#5b9cf6", "#34d399", "#f0b429", "#f06565", "#a78bfa",
  "#22d3ee", "#fb923c", "#f472b6", "#a3e635", "#38bdf8",
  "#e879f9", "#14b8a6", "#fbbf24", "#818cf8", "#fb7185",
  "#2dd4bf", "#c084fc", "#4ade80", "#f87171", "#60a5fa"
];

const SVG_ICONS = {
  overview: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/></svg>',
  brain: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="3.2" r="1.6"/><circle cx="3.5" cy="12" r="1.6"/><circle cx="12.5" cy="12" r="1.6"/><path d="M7.1 4.6L4.3 10.5M8.9 4.6L11.7 10.5M5.2 12h5.6"/></svg>',
  ops: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12.5h12"/><path d="M2.5 10.5l3.2-3.5 2.6 2 5.2-6"/><path d="M11 3h2.5v2.5"/></svg>',
  world: '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="5.75"/><path d="M2.5 8h11M8 2.25c1.8 1.6 2.5 3.6 2.5 5.75s-.7 4.15-2.5 5.75M8 2.25C6.2 3.85 5.5 5.85 5.5 8s.7 4.15 2.5 5.75"/></svg>',
  sun: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="2.8"/><path d="M8 1.5v1.4M8 13.1v1.4M1.5 8h1.4M13.1 8h1.4M3.4 3.4l1 1M11.6 11.6l1 1M12.6 3.4l-1 1M4.4 11.6l-1 1"/></svg>',
  moon: '<svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.2 9.8A5.6 5.6 0 0 1 6.2 2.8a5.6 5.6 0 1 0 7 7z"/></svg>',
  chevron: '<svg class="chevron-icon" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>',
};

let state = {
  page: "overview",
  filters: {
    version: "all",
    brain: "all",
    world: "all",
    op: "all",
    body: "all",
    act: "all",
    trace: "all",
    wire: "all",
    plast: "all",
    status: "all",
    adult: "all",
  },
  filterDrawerOpen: false,
  ovSearch: "",
  ovChartMode: "curves",
  selectedArmKey: "",
  hiddenArmKeys: new Set(),
  sortKey: "version_rank",
  sortAsc: true,
  fitMetric: "elite_ema",
  fitNormMode: "raw",
  paramMetric: "",
  paramScale: "linear",
  smooth: 3,
  adultMetricW: "w_mid_mean_abs",
  adultMetricE: "e_mid_mean_abs",
  adultLog: true,
  pondArmKey: "",
  pondFrame: 0,
  pondPlaying: false,
  pondSpeed: 3,
  pondTimer: null,
};

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
function cssVar(name) {
  return getComputedStyle(document.body).getPropertyValue(name).trim() || "#7c8698";
}
function fmtBodyLabel(body) {
  return body === "ep3_a4" ? "discrete" : (body || "—");
}
function armKey(a) {
  return a ? (a.version + "::" + a.arm) : "";
}
function verObj(a) {
  return a ? DATA.versions[a.version] : null;
}
function allArmsFlat() {
  const out = [];
  for (const vid of (DATA.version_order || [])) {
    const v = DATA.versions[vid];
    if (v && Array.isArray(v.arms)) {
      for (const a of v.arms) out.push(a);
    }
  }
  return out;
}
function filteredArms() {
  const f = state.filters;
  return allArmsFlat().filter(a => {
    if (f.version !== "all" && a.version !== f.version) return false;
    if (f.brain !== "all" && a.brain_id !== f.brain) return false;
    if (f.world !== "all" && a.world_id !== f.world) return false;
    if (f.op !== "all" && a.op_id !== f.op) return false;
    if (f.body !== "all" && a.body !== f.body) return false;
    if (f.act !== "all" && a.act !== f.act) return false;
    if (f.trace !== "all" && a.trace !== f.trace) return false;
    if (f.wire !== "all" && a.wire !== f.wire) return false;
    if (f.plast !== "all" && a.plast !== f.plast) return false;
    if (f.status !== "all" && (!a.trend_audit || a.trend_audit.status !== f.status)) return false;
    if (f.adult !== "all" && (!a.adult_summary || a.adult_summary.regime !== f.adult)) return false;
    return true;
  });
}
function syncSelectionToFiltered() {
  const fArms = filteredArms();
  if (!fArms.length) return;
  if (!fArms.some(a => armKey(a) === state.selectedArmKey)) {
    state.selectedArmKey = armKey(fArms[0]);
  }
  const firstPond = fArms.find(a => a.traj_compact);
  if (firstPond && !fArms.some(a => armKey(a) === state.pondArmKey && a.traj_compact)) {
    state.pondArmKey = armKey(firstPond);
    state.pondFrame = 0;
  }
}
function getSelectedArm(preferPond = false) {
  const fArms = filteredArms();
  const pool = fArms.length ? fArms : allArmsFlat();
  const match = pool.find(a => armKey(a) === state.selectedArmKey);
  if (match && (!preferPond || match.traj_compact)) return match;
  if (preferPond) {
    const pMatch = pool.find(a => a.traj_compact);
    if (pMatch) return pMatch;
  }
  if (match) return match;
  return pool[0] || null;
}
function selectArm(key, jumpToPage = null) {
  if (!key) return;
  state.selectedArmKey = key;
  const arm = allArmsFlat().find(a => armKey(a) === key);
  if (arm && arm.traj_compact) {
    state.pondArmKey = key;
    state.pondFrame = 0;
  }
  if (jumpToPage) {
    if (state.page === "world" && jumpToPage !== "world") stopPond();
    state.page = jumpToPage;
  }
  renderAll();
}
function fmtScore(val, fmt) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return fmt === "pct" ? (val * 100).toFixed(2) + "%" : (val >= 0 ? "+" : "") + Number(val).toFixed(4);
}
function fmtStageScore(val, fmt) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return fmt === "pct" ? (val * 100).toFixed(1) + "%" : (val >= 0 ? "+" : "") + Number(val).toFixed(3);
}
function fmtDelta1(d, fmt) {
  if (d === null || d === undefined || Number.isNaN(d)) return "—";
  return fmt === "pct" ? ((d >= 0 ? "+" : "") + (d * 100).toFixed(1) + "pp") : ((d >= 0 ? "+" : "") + Number(d).toFixed(3));
}
function fmtPctOrDash(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return (Number(val) * 100).toFixed(digits) + "%";
}
function fmtNum(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const av = Math.abs(val);
  if (av >= 1e5 || (av > 0 && av < 1e-3)) return Number(val).toExponential(2);
  if (av >= 100) return Number(val).toFixed(1);
  return Number(val).toFixed(3);
}
function fmtTickVal(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "";
  if (Math.abs(val) < 1e-12) return "0";
  const av = Math.abs(val);
  if (av >= 1e5 || av < 1e-3) return Number(val).toExponential(1);
  if (av >= 100) return String(Math.round(val));
  if (av >= 1) return Number(val.toFixed(2)).toString();
  return Number(val.toFixed(3)).toString();
}
function fmtCnt(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const av = Math.abs(val);
  if (av >= 1e6) return (val / 1e6).toFixed(2) + "M";
  if (av >= 1e3) return (val / 1e3).toFixed(1) + "k";
  return Number(val).toFixed(1);
}
function pStars(p) {
  if (p < 0.001) return "***";
  if (p < 0.01) return "**";
  if (p < 0.05) return "*";
  return "";
}
function versionRangeLabel() {
  const vo = DATA.version_order || [];
  if (!vo.length) return "";
  if (vo.length === 1) return vo[0].toUpperCase();
  return vo[0].toUpperCase() + "–" + vo[vo.length - 1].toUpperCase();
}
function statusBadge(st) {
  const cls = st === "climbing" ? "b-climb" : (st === "fake_plateau" ? "b-fake" : (st === "converged" ? "b-conv" : "b-stuck"));
  const txt = st === "climbing" ? "仍在爬坡" : (st === "fake_plateau" ? "伪平台·有趋势" : (st === "converged" ? "收敛/慢尾" : "停滞基线"));
  return `<span class="badge ${cls}"><span class="dot-status" style="background:currentColor;"></span>${txt}</span>`;
}
function adultBadge(ad) {
  if (!ad || ad.regime === "none") return "";
  const cls = ad.regime === "healthy" ? "b-climb" : (ad.regime === "explosion" ? "b-exp" : "b-frz");
  return `<span class="badge ${cls}"><span class="dot-status" style="background:currentColor;"></span>${escHtml(ad.label)}</span>`;
}
function orthoBadges(a) {
  return `<span class="ortho-inline mono">` +
    `<span class="dot-status dot-purple"></span><span>${escHtml(a.brain_id)}</span>` +
    `<span class="muted">·</span>` +
    `<span class="dot-status dot-good"></span><span>${escHtml(a.world_id)}</span>` +
    `<span class="muted">·</span>` +
    `<span class="dot-status dot-warn"></span><span>${escHtml(a.op_id)}</span>` +
    `</span>`;
}
function orthoBadgesCompact(a) {
  return `<div class="ortho-2line mono">` +
    `<div class="ortho-l"><span class="dot-status dot-purple"></span><span>${escHtml(a.brain_id)}</span><span class="muted">·</span><span class="dot-status dot-good"></span><span>${escHtml(a.world_id)}</span></div>` +
    `<div class="ortho-l muted"><span class="dot-status dot-warn"></span><span>${escHtml(a.op_id)}</span></div>` +
    `</div>`;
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
function niceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 0.5, 1];
  if (Math.abs(maxVal - minVal) < 1e-12) {
    const d = Math.abs(minVal) > 1e-6 ? Math.abs(minVal) * 0.25 : 0.5;
    minVal -= d; maxVal += d;
  }
  const span = maxVal - minVal;
  const rawStep = span / Math.max(2, targetCount - 1);
  const pow10 = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const frac = rawStep / pow10;
  let niceFrac = 1;
  if (frac <= 1.15) niceFrac = 1;
  else if (frac <= 2.2) niceFrac = 2;
  else if (frac <= 3.0) niceFrac = 2.5;
  else if (frac <= 5.5) niceFrac = 5;
  else niceFrac = 10;
  const step = niceFrac * pow10;
  const start = Math.ceil((minVal - step * 1e-7) / step) * step;
  const end = Math.floor((maxVal + step * 1e-7) / step) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6 && ticks.length < 14; v += step) {
    const clean = Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(10));
    ticks.push(clean);
  }
  if (ticks.length < 2) return [minVal, (minVal + maxVal) * 0.5, maxVal];
  return ticks;
}
function symlogTicks(rawMin, rawMax, yMinMapped, yMaxMapped, toY) {
  const maxAbs = Math.max(Math.abs(rawMin), Math.abs(rawMax));
  if (maxAbs <= 2.2) {
    return niceTicks(rawMin, rawMax, 5).map(v => ({ raw: v, mapped: mapY(v, "symlog") }));
  }
  const cands = [0];
  const minExp = -2, maxExp = Math.ceil(Math.log10(maxAbs + 1));
  for (let p = minExp; p <= maxExp; p++) {
    const b = Math.pow(10, p);
    for (const m of [1, 3]) {
      const val = Number((m * b).toPrecision(6));
      if (val <= rawMax * 1.05 && val >= rawMin * 0.95) cands.push(val);
      if (-val >= rawMin * 1.05 && -val <= rawMax * 0.95) cands.push(-val);
    }
  }
  const unique = Array.from(new Set(cands)).sort((a, b) => a - b);
  const picked = [];
  let lastPy = Infinity;
  for (const raw of unique) {
    const mv = mapY(raw, "symlog");
    if (mv < yMinMapped - 1e-6 || mv > yMaxMapped + 1e-6) continue;
    const py = toY(mv);
    if (Math.abs(lastPy - py) >= 26) {
      picked.push({ raw, mapped: mv });
      lastPy = py;
    }
  }
  if (picked.length < 3) {
    return niceTicks(yMinMapped, yMaxMapped, 5).map(mv => ({ raw: invMapY(mv, "symlog"), mapped: mv }));
  }
  return picked;
}
function stopPond() {
  state.pondPlaying = false;
  if (state.pondTimer) { clearInterval(state.pondTimer); state.pondTimer = null; }
}
function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(300, cv.clientWidth || 720);
  const h = parseInt(cv.style.height, 10) || cv.clientHeight || 260;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/**
 * Shared scientific multi-series line chart renderer.
 * @param {HTMLCanvasElement|string} canvasOrId - Canvas element or its DOM id
 * @param {HTMLElement|string|null} tipOrId - Tooltip element or its DOM id
 * @param {Array<Object>} seriesList - [{ key?, label, color, width?, dash?, focused?, x, y, rawY? }]
 * @param {Object} cfg - { title?, yScale?, refVal?, refLabel?, bands?, vlines?, xPrefix?, focusKey?, focusKeys?, mutedContext?, muteAlpha?, hoverFrac?, onHover? }
 */
function drawMultiLineChart(canvasOrId, tipOrId, seriesList, cfg = {}) {
  const cv = typeof canvasOrId === "string" ? document.getElementById(canvasOrId) : canvasOrId;
  const tipEl = typeof tipOrId === "string" ? document.getElementById(tipOrId) : tipOrId;
  if (!cv) return;
  const opts = cfg || {};
  const seriesSpecs = Array.isArray(seriesList) ? seriesList : [];
  const { ctx, w, h } = setupCanvas(cv);
  const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid"),
        axisCol = cssVar("--axis"), warn = cssVar("--warn"), canvasBg = cssVar("--canvas-bg");
  const monoFont = getComputedStyle(document.body).getPropertyValue("--mono").trim() || "monospace";
  const sansFont = getComputedStyle(document.body).fontFamily;
  const pad = { l: 60, r: 18, t: 28, b: 28 };
  const pw = Math.max(40, w - pad.l - pad.r), ph = Math.max(40, h - pad.t - pad.b);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = canvasBg;
  ctx.fillRect(0, 0, w, h);

  if (opts.title) {
    ctx.fillStyle = fg;
    ctx.font = "600 12px " + sansFont;
    ctx.textAlign = "left";
    ctx.fillText(opts.title, pad.l, 17);
  }

  if (!seriesSpecs.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px " + sansFont;
    ctx.textAlign = "center";
    ctx.fillText("暂无可见曲线（请在下方图例开启或调整筛选参数）", pad.l + pw * 0.5, pad.t + ph * 0.5);
    ctx.textAlign = "left";
    if (tipEl) tipEl.style.display = "none";
    return;
  }

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  let rawMin = Infinity, rawMax = -Infinity;
  const scaleMode = opts.yScale || "linear";
  for (const s of seriesSpecs) {
    for (let i = 0; i < s.x.length; i++) {
      const xv = s.x[i], yv = s.y[i];
      if (!Number.isFinite(xv)) continue;
      if (xv < xMin) xMin = xv;
      if (xv > xMax) xMax = xv;
      const mv = mapY(yv, scaleMode);
      if (Number.isFinite(mv)) {
        if (mv < yMin) yMin = mv;
        if (mv > yMax) yMax = mv;
        if (yv < rawMin) rawMin = yv;
        if (yv > rawMax) rawMax = yv;
      }
    }
  }
  if (opts.refVal !== null && opts.refVal !== undefined && Number.isFinite(opts.refVal)) {
    const rm = mapY(opts.refVal, scaleMode);
    if (rm < yMin) yMin = rm;
    if (rm > yMax) yMax = rm;
    if (opts.refVal < rawMin) rawMin = opts.refVal;
    if (opts.refVal > rawMax) rawMax = opts.refVal;
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = 0; yMax = 1; rawMin = 0; rawMax = 1; }
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) { xMin = 0; xMax = 1; }
  if (xMin === xMax) { xMin -= 0.5; xMax += 0.5; }

  const ySpan = Math.max(1e-6, yMax - yMin);
  yMin -= ySpan * 0.06;
  yMax += ySpan * 0.08;
  rawMin = invMapY(yMin, scaleMode);
  rawMax = invMapY(yMax, scaleMode);
  const xSpan = Math.max(1e-9, xMax - xMin);
  const toX = xv => pad.l + ((xv - xMin) / xSpan) * pw;
  const toY = mv => pad.t + (1 - (mv - yMin) / (yMax - yMin)) * ph;

  // Background bands
  if (opts.bands) {
    for (const b of opts.bands) {
      const bx0 = Math.max(pad.l, toX(b.x0)), bx1 = Math.min(pad.l + pw, toX(b.x1));
      if (bx1 > bx0) {
        ctx.fillStyle = b.color;
        ctx.fillRect(bx0, pad.t, bx1 - bx0, ph);
      }
    }
  }

  // Horizontal nice gridlines + Y ticks
  const yTicks = scaleMode === "symlog"
    ? symlogTicks(rawMin, rawMax, yMin, yMax, toY)
    : niceTicks(yMin, yMax, 5).map(v => ({ raw: v, mapped: v }));

  ctx.font = "10.5px " + monoFont;
  for (const tk of yTicks) {
    const py = toY(tk.mapped);
    if (py < pad.t - 2 || py > pad.t + ph + 2) continue;
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.strokeStyle = axisCol;
    ctx.beginPath(); ctx.moveTo(pad.l - 4, py); ctx.lineTo(pad.l, py); ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.fillText(fmtTickVal(tk.raw), pad.l - 7, py + 3.5);
  }

  // X nice ticks along bottom axis
  const xTicks = niceTicks(xMin, xMax, 6);
  for (const xv of xTicks) {
    const px = toX(xv);
    if (px < pad.l - 2 || px > pad.l + pw + 2) continue;
    ctx.strokeStyle = axisCol;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(px, pad.t + ph); ctx.lineTo(px, pad.t + ph + 4); ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    const clampedX = Math.max(pad.l + 12, Math.min(pad.l + pw - 12, px));
    ctx.fillText(fmtTickVal(xv), clampedX, pad.t + ph + 16);
  }

  // Clean 1px left & bottom axes (no heavy box border)
  ctx.strokeStyle = axisCol;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  // Optional vertical marker lines (low-saturation dashed + top pill tag)
  if (opts.vlines) {
    ctx.save();
    ctx.font = "10px " + sansFont;
    for (const vl of opts.vlines) {
      if (vl.x < xMin || vl.x > xMax) continue;
      const vx = toX(vl.x);
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = axisCol;
      ctx.globalAlpha = 0.75;
      ctx.beginPath(); ctx.moveTo(vx, pad.t); ctx.lineTo(vx, pad.t + ph); ctx.stroke();
      ctx.globalAlpha = 0.85;
      ctx.fillStyle = muted;
      ctx.textAlign = vx > pad.l + pw - 60 ? "right" : "left";
      ctx.fillText(vl.label, vx + (vx > pad.l + pw - 60 ? -4 : 4), pad.t + 11);
    }
    ctx.restore();
  }

  // Optional reference horizontal line
  if (opts.refVal !== null && opts.refVal !== undefined && Number.isFinite(opts.refVal)) {
    const ry = toY(mapY(opts.refVal, scaleMode));
    if (ry >= pad.t && ry <= pad.t + ph) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = warn;
      ctx.globalAlpha = 0.75;
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(pad.l, ry); ctx.lineTo(pad.l + pw, ry); ctx.stroke();
      if (opts.refLabel) {
        ctx.fillStyle = warn;
        ctx.font = "10.5px " + monoFont;
        ctx.textAlign = "left";
        ctx.fillText(opts.refLabel, pad.l + 6, Math.max(pad.t + 12, ry - 5));
      }
      ctx.restore();
    }
  }

  // Focus & muted context resolution
  const focusKey = opts.focusKey || "";
  const focusSet = opts.focusKeys instanceof Set
    ? opts.focusKeys
    : (Array.isArray(opts.focusKeys) ? new Set(opts.focusKeys) : null);
  const isSeriesPrimary = s => Boolean(focusKey) && (s.key ? s.key === focusKey : s.label === focusKey);
  const isSeriesFocused = s => isSeriesPrimary(s) || Boolean(s.focused) || Boolean(focusSet && s.key && focusSet.has(s.key));
  const hasAnyFocus = seriesSpecs.some(isSeriesFocused);
  const muteSetting = opts.mutedContext === undefined ? "auto" : opts.mutedContext;
  const shouldMute = hasAnyFocus && (muteSetting === true || (muteSetting === "auto" && seriesSpecs.length > 10));
  const muteAlpha = typeof opts.muteAlpha === "number" ? opts.muteAlpha : 0.13;

  const drawCurve = (s, alpha, lineWidth, drawTerminalDot, drawHalo) => {
    ctx.save();
    ctx.beginPath();
    let started = false;
    let lastPx = null, lastPy = null;
    for (let i = 0; i < s.x.length; i++) {
      const xv = s.x[i], yv = s.y[i];
      const mv = mapY(yv, scaleMode);
      if (!Number.isFinite(xv) || !Number.isFinite(mv)) {
        started = false;
        continue;
      }
      const px = toX(xv), py = toY(mv);
      if (!started) { ctx.moveTo(px, py); started = true; }
      else ctx.lineTo(px, py);
      lastPx = px; lastPy = py;
    }
    if (s.dash && s.dash.length) ctx.setLineDash(s.dash);
    if (drawHalo) {
      ctx.strokeStyle = s.color;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = lineWidth + 3.5;
      ctx.stroke();
    }
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.stroke();

    if (drawTerminalDot && lastPx !== null && lastPy !== null) {
      ctx.setLineDash([]);
      ctx.globalAlpha = 1.0;
      ctx.beginPath();
      ctx.arc(lastPx, lastPy, 4, 0, Math.PI * 2);
      ctx.fillStyle = s.color;
      ctx.fill();
      ctx.strokeStyle = canvasBg;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
    ctx.restore();
  };

  // Pass 1: Muted background reference lines
  if (shouldMute) {
    for (const s of seriesSpecs) {
      if (!isSeriesFocused(s)) drawCurve(s, muteAlpha, 1.15, false, false);
    }
  }
  // Pass 2: Active non-primary lines
  for (const s of seriesSpecs) {
    const primary = isSeriesPrimary(s);
    const focused = isSeriesFocused(s);
    if (primary) continue;
    if (shouldMute && !focused) continue;
    drawCurve(s, 0.94, s.width || 1.8, false, false);
  }
  // Pass 3: Primary focused curve on top with >=2.5px + terminal dot
  for (const s of seriesSpecs) {
    if (isSeriesPrimary(s)) {
      drawCurve(s, 1.0, Math.max(2.5, s.width || 2.5), true, true);
    }
  }

  ctx.textAlign = "left";

  // Hover Crosshair + Frosted Tooltip
  if (tipEl && opts.hoverFrac !== null && opts.hoverFrac !== undefined && opts.hoverFrac >= 0 && opts.hoverFrac <= 1) {
    const hxVal = xMin + opts.hoverFrac * xSpan;
    const hpx = toX(hxVal);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = fg;
    ctx.globalAlpha = 0.38;
    ctx.lineWidth = 1;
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
      const val = s.rawY ? s.rawY[bestI] : s.y[bestI];
      const py = toY(mapY(s.y[bestI], scaleMode));
      rows.push({
        label: s.label,
        color: s.color,
        x: s.x[bestI],
        px: toX(s.x[bestI]),
        py,
        val,
        primary: isSeriesPrimary(s),
        focused: isSeriesFocused(s),
      });
    }
    rows.sort((a, b) => b.val - a.val);

    // Draw hover markers on visible focused / top curves
    const markerPool = shouldMute ? rows.filter(r => r.focused) : rows.slice(0, 8);
    for (const r of markerPool.slice(0, 8)) {
      if (!Number.isFinite(r.py)) continue;
      ctx.save();
      ctx.beginPath();
      ctx.arc(r.px, r.py, r.primary ? 4.2 : 3.0, 0, Math.PI * 2);
      ctx.fillStyle = r.color;
      ctx.fill();
      ctx.strokeStyle = canvasBg;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }

    if (rows.length) {
      const topRows = rows.slice(0, 8);
      const focusIdx = rows.findIndex(r => r.primary);
      const pinnedFocus = focusIdx >= 8 ? { row: rows[focusIdx], rank: focusIdx + 1 } : null;
      const tipW = 248;
      tipEl.style.display = "block";
      tipEl.style.left = (hpx > w * 0.60 ? Math.max(8, hpx - tipW - 14) : Math.min(w - tipW - 8, hpx + 12)) + "px";
      tipEl.style.top = "28px";
      const rowHtml = (r, rk) =>
        `<div class="tip-row ${r.primary ? "is-focus" : ""}">` +
        `<span class="tip-left"><span class="tip-rank mono">#${rk}</span><span class="tip-dot" style="background:${r.color};"></span><span class="tip-lbl">${escHtml(r.label)}</span></span>` +
        `<span class="tip-val mono">${fmtNum(r.val)}</span></div>`;
      tipEl.innerHTML =
        `<div class="tip-hdr mono"><span>${opts.xPrefix || "x="}${fmtTickVal(rows[0].x)}</span><span class="muted" style="font-weight:500;">${rows.length} 项</span></div>` +
        topRows.map((r, idx) => rowHtml(r, idx + 1)).join("") +
        (pinnedFocus ? `<div class="tip-sep">${rowHtml(pinnedFocus.row, pinnedFocus.rank)}</div>` : "") +
        (rows.length > 8 && !pinnedFocus ? `<div class="muted" style="margin-top:3px;font-size:10px;">另有 ${rows.length - 8} 项</div>` : "");
    }
  } else if (tipEl) {
    tipEl.style.display = "none";
  }

  cv.onmousemove = ev => {
    const rect = cv.getBoundingClientRect();
    const frac = (ev.clientX - rect.left - pad.l) / pw;
    if (frac >= 0 && frac <= 1 && opts.onHover) opts.onHover(frac);
    else if (opts.onHover) opts.onHover(-1);
  };
  cv.onmouseleave = () => { if (opts.onHover) opts.onHover(-1); };
}
"""

_SHELL_JS = r"""
function buildTopbar() {
  const vRange = versionRangeLabel();
  const titleTxt = vRange ? `EVO · 正交三域演化机理看板 (${vRange})` : "EVO · 正交三域演化机理看板";
  document.title = titleTxt;
  const h1 = document.getElementById("mainTitle");
  if (h1) h1.textContent = titleTxt;

  const subEl = document.getElementById("verSubtitle");
  if (subEl) {
    const curV = state.filters.version !== "all" ? DATA.versions[state.filters.version] : null;
    if (curV) {
      subEl.textContent = `${curV.spec.display_name} · ${curV.spec.subtitle} · 数据源: ${curV.data_source}`;
    } else {
      const fCnt = filteredArms().length, tCnt = allArmsFlat().length;
      const v51Pend = DATA.catalogs && DATA.catalogs.pending_versions && DATA.catalogs.pending_versions.v51;
      const v52Pend = DATA.catalogs && DATA.catalogs.pending_versions && DATA.catalogs.pending_versions.v52;
      const pendParts = [];
      if (v51Pend && (!DATA.versions || !DATA.versions.v51) && v51Pend.status !== "trained") pendParts.push("V5.1 Stage-0 预检通过待训");
      if (v52Pend && (!DATA.versions || !DATA.versions.v52) && v52Pend.status !== "trained") pendParts.push("V5.2 Stage-0 预检通过待训");
      const pend = pendParts.length ? (" · " + pendParts.join(" · ")) : "";
      subEl.textContent = `${(DATA.version_order || []).length} 个已评测版本 · ${fCnt}/${tCnt} 臂激活 · 四页全域同步${pend}`;
    }
  }

  const sel = getSelectedArm(false);
  const lockHost = document.getElementById("lockPillHost");
  if (lockHost) {
    lockHost.innerHTML = sel
      ? `<div class="lock-pill mono" title="当前全域锁定聚焦臂: ${escHtml(sel.arm)}"><span class="dot-status dot-accent"></span><strong>[${sel.version.toUpperCase()}] #${sel.rank}</strong><span>${escHtml(sel.arm)}</span></div>`
      : "";
  }

  const th = document.getElementById("themeToggleBtn");
  if (th) {
    const isLight = document.body.classList.contains("light");
    th.innerHTML = isLight ? SVG_ICONS.moon : SVG_ICONS.sun;
    th.title = isLight ? "切换为 Obsidian 深色主题" : "切换为 Paper 浅色主题";
    th.setAttribute("aria-label", th.title);
    th.onclick = () => {
      document.body.classList.toggle("light");
      buildTopbar();
      drawActiveCharts();
    };
  }
}

function buildFilterBar() {
  const verEl = document.getElementById("verTabs");
  if (verEl) {
    verEl.innerHTML = "";
    const allArms = allArmsFlat();
    const allBtn = document.createElement("button");
    allBtn.className = "seg-btn sm" + (state.filters.version === "all" ? " active" : "");
    allBtn.innerHTML = `全部 <span class="seg-cnt">${allArms.length}</span>`;
    allBtn.onclick = () => {
      state.filters.version = "all";
      syncSelectionToFiltered();
      renderAll();
    };
    verEl.appendChild(allBtn);

    for (const vid of (DATA.version_order || [])) {
      const v = DATA.versions[vid];
      const btn = document.createElement("button");
      btn.className = "seg-btn sm" + (state.filters.version === vid ? " active" : "");
      btn.innerHTML = `${vid.toUpperCase()} <span class="seg-cnt">${v.overview.n_arms}</span>`;
      btn.onclick = () => {
        state.filters.version = (state.filters.version === vid) ? "all" : vid;
        syncSelectionToFiltered();
        renderAll();
      };
      verEl.appendChild(btn);
    }
  }

  const all = allArmsFlat();
  const fArms = filteredArms();
  const uniqWithCount = fn => {
    const counts = new Map();
    for (const a of all) {
      const val = fn(a);
      if (val) counts.set(val, (counts.get(val) || 0) + 1);
    }
    return Array.from(counts.entries());
  };

  const orthoHost = document.getElementById("filterOrtho");
  if (orthoHost) {
    const orthoDefs = [
      ["Brain", "brain", uniqWithCount(a => a.brain_id)],
      ["World", "world", uniqWithCount(a => a.world_id)],
      ["Op", "op", uniqWithCount(a => a.op_id)],
    ];
    orthoHost.innerHTML = orthoDefs.map(([label, fk, entries]) => {
      const cur = state.filters[fk];
      const selId = `fltSelect_${fk}`;
      const optsHtml = `<option value="all">全部 (${entries.length})</option>` +
        entries.map(([val, cnt]) => `<option value="${escHtml(val)}" ${cur === val ? "selected" : ""}>${escHtml(val)} (${cnt})</option>`).join("");
      return `<label class="flt-sel-wrap ${cur !== "all" ? "active" : ""}" for="${selId}">` +
        `<span class="flt-lbl">${label}</span>` +
        `<select id="${selId}" name="flt_${fk}" class="flt-sel" data-ortho-key="${fk}" aria-label="${label} 正交筛选">${optsHtml}</select>` +
        `</label>`;
    }).join("");

    orthoHost.querySelectorAll("select[data-ortho-key]").forEach(sel => {
      sel.onchange = e => {
        state.filters[sel.dataset.orthoKey] = e.target.value;
        syncSelectionToFiltered();
        renderAll();
      };
    });
  }

  const secKeys = ["body", "act", "trace", "wire", "plast", "status", "adult"];
  const secActiveCnt = secKeys.filter(k => state.filters[k] !== "all").length;
  const anyActive = Object.values(state.filters).some(v => v !== "all") || Boolean(state.ovSearch.trim());

  const actHost = document.getElementById("filterActions");
  if (actHost) {
    actHost.innerHTML = "";
    const moreBtn = document.createElement("button");
    moreBtn.type = "button";
    moreBtn.id = "filterMoreBtn";
    moreBtn.className = "btn sm" + (state.filterDrawerOpen ? " open" : "") + (secActiveCnt > 0 ? " active" : "");
    moreBtn.innerHTML = `<span>更多筛选</span>` +
      (secActiveCnt > 0 ? `<span class="flt-badge">${secActiveCnt}</span>` : "") +
      SVG_ICONS.chevron;
    moreBtn.onclick = () => {
      state.filterDrawerOpen = !state.filterDrawerOpen;
      moreBtn.classList.toggle("open", state.filterDrawerOpen);
      const dr = document.getElementById("filterDrawer");
      if (dr) dr.classList.toggle("open", state.filterDrawerOpen);
    };
    actHost.appendChild(moreBtn);

    const rst = document.createElement("button");
    rst.type = "button";
    rst.className = "btn sm" + (anyActive ? " active" : "");
    rst.textContent = anyActive ? `重置筛选 (${fArms.length}/${all.length})` : `${fArms.length}/${all.length} 臂`;
    rst.onclick = () => {
      for (const k of Object.keys(state.filters)) state.filters[k] = "all";
      state.ovSearch = "";
      const sInp = document.getElementById("ovSearchInp");
      if (sInp) sInp.value = "";
      syncSelectionToFiltered();
      renderAll();
    };
    actHost.appendChild(rst);
  }

  const drawer = document.getElementById("filterDrawer");
  if (drawer) {
    drawer.innerHTML = "";
    drawer.classList.toggle("open", Boolean(state.filterDrawerOpen));
    const uniq = fn => Array.from(new Set(all.map(fn))).filter(Boolean);
    const facetGroups = [
      ["机身", "body", uniq(a => a.body)],
      ["激活", "act", uniq(a => a.act)],
      ["迹", "trace", uniq(a => a.trace)],
      ["拓扑", "wire", uniq(a => a.wire)],
      ["可塑性", "plast", uniq(a => a.plast)],
      ["趋势", "status", ["climbing", "fake_plateau", "converged", "stuck"].filter(s => all.some(a => a.trend_audit && a.trend_audit.status === s))],
      ["成体W", "adult", ["healthy", "explosion", "early_freeze"].filter(r => all.some(a => a.adult_summary && a.adult_summary.regime === r))],
    ].filter(([, , vals]) => vals.length > 1 || (vals.length === 1 && (vals[0] === "climbing" || vals[0] === "healthy")));

    const lblMap = {
      ep3_a4: "discrete",
      climbing: "仍在爬坡", fake_plateau: "伪平台·有趋势", converged: "收敛", stuck: "基线",
      healthy: "健康稳态", explosion: "权爆开关", early_freeze: "后期冻结",
    };

    const fRow = document.createElement("div");
    fRow.className = "filter-facet-row";
    for (const [gname, fk, vals] of facetGroups) {
      const grp = document.createElement("div");
      grp.className = "facet-grp";
      const lbl = document.createElement("span");
      lbl.className = "facet-lbl";
      lbl.textContent = gname + ":";
      grp.appendChild(lbl);
      for (const fv of vals) {
        const ch = document.createElement("button");
        ch.type = "button";
        const active = state.filters[fk] === fv;
        ch.className = "chip" + (active ? " active" : "");
        ch.textContent = lblMap[fv] || fv;
        ch.dataset.filterKey = fk;
        ch.dataset.filterVal = fv;
        ch.onclick = () => {
          state.filters[fk] = active ? "all" : fv;
          syncSelectionToFiltered();
          renderAll();
        };
        grp.appendChild(ch);
      }
      fRow.appendChild(grp);
    }
    drawer.appendChild(fRow);
  }
}

function buildNavTabs() {
  const el = document.getElementById("navTabs");
  if (!el) return;
  const defs = [
    ["overview", SVG_ICONS.overview, "Overview"],
    ["brain", SVG_ICONS.brain, "Brain"],
    ["ops", SVG_ICONS.ops, "Ops"],
    ["world", SVG_ICONS.world, "World"],
  ];
  el.innerHTML = `<div class="seg-group">${defs.map(([pid, icon, lbl]) =>
    `<button type="button" class="seg-btn ${state.page === pid ? "active" : ""}" data-page="${pid}">${icon}<span>${lbl}</span></button>`
  ).join("")}</div>`;

  el.querySelectorAll("button[data-page]").forEach(b => {
    b.onclick = () => {
      const pid = b.dataset.page;
      if (state.page === "world" && pid !== "world") stopPond();
      state.page = pid;
      buildNavTabs();
      renderPageContent();
    };
  });
}

function renderOverviewPage() {
  const arms = filteredArms();
  const sel = getSelectedArm(false);

  // 1) KPI cards with 2px top accent bar
  const kpiEl = document.getElementById("overviewKpiGrid");
  if (kpiEl) {
    const pondArms = arms.filter(a => verObj(a).spec.world_kind === "pond").slice().sort((a, b) => b.primary_score - a.primary_score);
    const ep3Arms = arms.filter(a => verObj(a).spec.world_kind !== "pond").slice().sort((a, b) => b.primary_score - a.primary_score);
    const bestPond = pondArms[0], bestEp3 = ep3Arms[0];
    const sc = { climbing: 0, fake_plateau: 0, converged: 0, stuck: 0 };
    const ar = { healthy: 0, explosion: 0, early_freeze: 0 };
    let noPlPass = 0;
    for (const a of arms) {
      if (a.trend_audit && sc[a.trend_audit.status] !== undefined) sc[a.trend_audit.status]++;
      if (a.adult_summary && ar[a.adult_summary.regime] !== undefined) ar[a.adult_summary.regime]++;
      if (a.ablations && a.ablations.no_plast && a.ablations.no_plast.delta < 0 && a.ablations.no_plast.p_exact < 0.05) noPlPass++;
    }
    const nBrains = new Set(arms.map(a => a.brain_id)).size;
    const nWorlds = new Set(arms.map(a => a.world_id)).size;
    const nOps = new Set(arms.map(a => a.op_id)).size;
    const sources = Array.from(new Set(arms.map(a => verObj(a).data_source || "disk_runs"))).join("+");
    const v51Pending = DATA.catalogs && DATA.catalogs.pending_versions && DATA.catalogs.pending_versions.v51;
    const v51Loaded = (DATA.version_order || []).includes("v51");
    const v51Card = v51Loaded
      ? ["V5.1 稳态实验已纳管", fmtScore(DATA.versions.v51.overview.best_score, "score"), DATA.versions.v51.overview.best_arm, "var(--good)"]
      : (v51Pending
        ? ["V5.1 Stage-0 预检态势", "PASS (待开训)", "oracle_homeostat +0.0893 · 2 臂 × 5,120 代", "var(--warn)"]
        : ["V5.1 扩展槽位", "待运行", "支持 ga_natural + PondWorld-V5.1 自动纳管", "var(--muted)"]);

    const v52Pending = DATA.catalogs && DATA.catalogs.pending_versions && DATA.catalogs.pending_versions.v52;
    const v52Loaded = (DATA.version_order || []).includes("v52");
    const v52Card = v52Loaded
      ? ["V5.2 饱食稳态已纳管", fmtScore(DATA.versions.v52.overview.best_score, "score"), DATA.versions.v52.overview.best_arm, "var(--good)"]
      : (v52Pending
        ? ["V5.2 Stage-0 预检态势", v52Pending.status === "stage0_passed_untrained" ? "PASS (待开训)" : "PENDING", "pond_satiety × ga_spatial 4×48 · 2 臂 × 5,120 代", "var(--warn)"]
        : null);

    const cards = [
      ["PondWorld 冠军 (J_life)", bestPond ? fmtScore(bestPond.primary_score, "score") : "—", bestPond ? `[${bestPond.version.toUpperCase()}] ${bestPond.arm}` : "当前筛选无 PondWorld 臂", "var(--accent)"],
      ["EP3 脉冲冠军 (MIX-2400)", bestEp3 ? fmtScore(bestEp3.primary_score, "pct") : "—", bestEp3 ? `[${bestEp3.version.toUpperCase()}] ${bestEp3.arm}` : "当前筛选无 EP3 臂", "var(--accent-2)"],
      ["正交覆盖与数据源", `${arms.length} 臂`, `${nBrains} Brain × ${nWorlds} World × ${nOps} Op (${sources || "disk"})`, "var(--purple)"],
      ["演化收敛 & 成体健康", `${sc.climbing}爬坡 / ${sc.fake_plateau}伪平台`, `${sc.converged}收敛 · 稳态=${ar.healthy} / 权爆=${ar.explosion} · NoPl=${noPlPass}/${arms.length}`, "var(--good)"],
      v51Card,
    ];
    if (v52Card) cards.push(v52Card);
    kpiEl.innerHTML = cards.map(([lbl, val, sub, stripe]) =>
      `<div class="kpi-card" style="--kpi-stripe:${stripe};"><div class="kpi-lbl">${lbl}</div><div class="kpi-val">${escHtml(val)}</div><div class="kpi-sub" title="${escHtml(sub)}">${escHtml(sub)}</div></div>`
    ).join("");
  }

  // 2) Full 82+ arm sortable & searchable leaderboard
  renderOverviewLeaderboard(arms, sel);

  // 3) Cross-version & Cross-architecture main effects
  const crossTbl = document.getElementById("ovCrossTbl");
  if (crossTbl) {
    let rows = "<thead><tr><th>版本</th><th>Brain / World / Op</th><th>臂数</th><th>基因维</th><th>冠军臂</th><th>冠军盲测分</th><th>全臂均值 / 中位</th></tr></thead><tbody>";
    for (const vid of (DATA.version_order || [])) {
      const v = DATA.versions[vid], ov = v.overview, sp = v.spec;
      rows += `<tr>
        <td class="mono"><strong>${vid.toUpperCase()}</strong></td>
        <td><span class="ortho-inline mono"><span class="dot-status dot-purple"></span>${escHtml(sp.default_brain_id||"")}<span class="muted">·</span><span class="dot-status dot-good"></span>${escHtml(sp.default_world_id||"")}<span class="muted">·</span><span class="dot-status dot-warn"></span>${escHtml(sp.default_op_id||"")}</span></td>
        <td class="mono">${ov.n_arms}</td>
        <td class="mono">${escHtml(sp.dim_summary)}</td>
        <td class="mono">${escHtml(ov.best_arm)}</td>
        <td class="mono"><strong>${fmtScore(ov.best_score, sp.score_format)}</strong></td>
        <td class="mono">${fmtScore(ov.mean_score, sp.score_format)} / ${fmtScore(ov.median_score, sp.score_format)}</td>
      </tr>`;
    }
    rows += "</tbody>";
    crossTbl.innerHTML = rows;
  }

  const factEl = document.getElementById("ovFactorialDiv");
  if (factEl) {
    let fHtml = "";
    for (const vid of (DATA.version_order || []).slice().reverse()) {
      const v = DATA.versions[vid];
      if (!v || !v.factorial) continue;
      if (state.filters.version !== "all" && state.filters.version !== vid) continue;
      fHtml += `<div class="fact-block"><div class="fact-hdr">${vid.toUpperCase()} 主效应 (${escHtml(v.spec.primary_metric_label)})</div><div class="fact-grid">`;
      for (const [fk, buckets] of Object.entries(v.factorial)) {
        const pills = Object.entries(buckets).map(([k, st]) =>
          `<span class="fact-pill mono"><strong>${escHtml(fmtBodyLabel(k))}</strong><span>${fmtScore(st.mean, v.spec.score_format)}</span><span class="muted">(max ${fmtScore(st.max, v.spec.score_format)})</span></span>`
        ).join("");
        fHtml += `<div class="fact-row"><span class="fact-key">${escHtml(fk)}</span><div class="fact-lvls">${pills}</div></div>`;
      }
      fHtml += `</div></div>`;
    }
    factEl.innerHTML = fHtml || `<div class="muted">暂无因子统计。</div>`;
  }

  const modeGrp = document.getElementById("ovChartModeGroup");
  if (modeGrp) {
    const hasAnyCurves = (DATA.version_order || []).some(vid => {
      const champ = DATA.versions[vid] && DATA.versions[vid].arms && DATA.versions[vid].arms[0];
      return champ && champ.curves && champ.curves.series && (champ.curves.series.elite_ema || []).length > 0;
    });
    if (!hasAnyCurves && state.ovChartMode === "curves") state.ovChartMode = "dist";
    modeGrp.querySelectorAll("button[data-ov-chart]").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.ovChart === state.ovChartMode);
      btn.disabled = btn.dataset.ovChart === "curves" && !hasAnyCurves;
      btn.onclick = () => {
        state.ovChartMode = btn.dataset.ovChart;
        modeGrp.querySelectorAll("button[data-ov-chart]").forEach(b => b.classList.toggle("active", b.dataset.ovChart === state.ovChartMode));
        drawOverviewCrossChart(-1);
      };
    });
  }

  drawOverviewCrossChart(-1);
}

function renderOverviewLeaderboard(armsArg = null, selArg = null) {
  const arms = armsArg || filteredArms();
  const sel = selArg || getSelectedArm(false);
  const q = (state.ovSearch || "").trim().toLowerCase();
  const matched = q ? arms.filter(a => {
    const hay = [a.arm, a.short_label, a.version, a.brain_id, a.world_id, a.op_id, fmtBodyLabel(a.body), a.act, a.trace, a.wire, a.plast].join(" ").toLowerCase();
    return hay.includes(q);
  }) : arms;

  const cntEl = document.getElementById("ovLbCount");
  if (cntEl) cntEl.textContent = q ? `${matched.length}/${arms.length} 匹配` : `${arms.length} 臂`;

  let sorted = matched.slice();
  const verIdx = v => Math.max(0, (DATA.version_order || []).indexOf(v));
  const valGetter = (a, k) => {
    if (k === "version_rank") return verIdx(a.version) * 1000 + a.rank;
    if (k === "version") return verIdx(a.version);
    if (k === "arm") return a.arm;
    if (k === "ortho") return a.brain_id + "/" + a.world_id + "/" + a.op_id;
    if (k === "config") return a.genome_dim;
    if (k === "primary_score") return a.primary_score;
    if (k === "norm_gain") return a.primary_score - (verObj(a).spec.random_baseline || 0);
    if (k === "causal") return (a.ablations && a.ablations.no_plast) ? a.ablations.no_plast.delta : 0;
    if (k === "live") return (a.live && a.live.firing_density !== null && a.live.firing_density !== undefined) ? a.live.firing_density : -1;
    if (k === "el_rho") return a.trend_audit ? a.trend_audit.elite_rho : 0;
    if (k === "adult") {
      if (a.adult_summary && a.adult_summary.regime !== "none") return a.adult_summary.w_mid_max || 0;
      return (a.display_metrics && a.display_metrics.final_pmax !== null && a.display_metrics.final_pmax !== undefined) ? a.display_metrics.final_pmax : 0;
    }
    return a.primary_score;
  };
  sorted.sort((x, y) => {
    const vx = valGetter(x, state.sortKey), vy = valGetter(y, state.sortKey);
    if (typeof vx === "string") return state.sortAsc ? vx.localeCompare(vy) : vy.localeCompare(vx);
    return state.sortAsc ? (vx - vy) : (vy - vx);
  });

  const cols = [
    ["version_rank", "#"],
    ["version", "代"],
    ["arm", "臂名"],
    ["ortho", "Brain · World<small>Op 算子</small>"],
    ["config", "结构标签"],
    ["primary_score", "盲测主分<small>mean ± std</small>"],
    ["norm_gain", "阶段分<small>辅助分</small>"],
    ["causal", "核心消融<small>NoPl / Shuf / Ctx|G</small>"],
    ["live", "活体<small>Fire / Alw1 / Inh</small>"],
    ["el_rho", "演化趋势<small>状态 / Δ</small>"],
    ["adult", "成体状态<small>Wmax / pmax</small>"],
  ];
  const thead = document.querySelector("#ovLbTable thead");
  thead.innerHTML = "<tr>" + cols.map(([k, title]) => `<th data-sk="${k}">${title}${state.sortKey === k ? (state.sortAsc ? " ↑" : " ↓") : ""}</th>`).join("") + "<th>细看</th></tr>";
  thead.querySelectorAll("th[data-sk]").forEach(th => {
    th.onclick = () => {
      const k = th.dataset.sk;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else { state.sortKey = k; state.sortAsc = (k === "version_rank" || k === "arm"); }
      renderOverviewLeaderboard();
    };
  });

  const tbody = document.querySelector("#ovLbTable tbody");
  const selK = sel ? armKey(sel) : "";
  if (!sorted.length) {
    tbody.innerHTML = `<tr><td colspan="${cols.length + 1}" class="muted" style="text-align:center;padding:18px;">无匹配臂，请清空搜索框或放宽顶部筛选条件。</td></tr>`;
  } else {
    tbody.innerHTML = sorted.map(a => {
      const sp = verObj(a).spec, sf = sp.score_format;
      const k = armKey(a), isSel = k === selK;
      const dm = a.display_metrics || {}, lv = a.live || {}, ta = a.trend_audit || {}, ad = a.adult_summary || {};
      const rawChips = (dm.config_chips || [`${a.genome_dim}D`, a.act, a.trace, a.plast]).map(c => c === "ep3_a4" ? "discrete" : c);
      let chipHtml = "";
      if (rawChips.length <= 4) {
        chipHtml = `<div class="chip-rows"><div class="chip-line">${rawChips.map(c => `<span class="chip-sm mono">${escHtml(c)}</span>`).join("")}</div></div>`;
      } else {
        const splitAt = Math.ceil(rawChips.length / 2);
        const r1 = rawChips.slice(0, splitAt).map(c => `<span class="chip-sm mono">${escHtml(c)}</span>`).join("");
        const r2 = rawChips.slice(splitAt).map(c => `<span class="chip-sm mono">${escHtml(c)}</span>`).join("");
        chipHtml = `<div class="chip-rows"><div class="chip-line">${r1}</div><div class="chip-line">${r2}</div></div>`;
      }
      const stVals = (dm.stages || []).map(x => fmtStageScore(x, sf)).join("/");
      const auxStr = `${fmtStageScore(dm.aux_primary, sf)}/${fmtStageScore(dm.aux_secondary, sf)}`;
      const fmtAb = ab => ab ? (fmtDelta1(ab.delta, sf) + pStars(ab.p_exact)) : "—";
      const abLeft = a.ablations && a.ablations.shuf_intero
        ? `${fmtAb(a.ablations.no_plast)} / ${fmtAb(a.ablations.shuf_intero)}`
        : `${fmtAb(a.ablations && a.ablations.no_plast)} / ${fmtAb(a.ablations && a.ablations.shuf_rew)}`;
      const abRight = a.ablations && a.ablations.shuf_intero
        ? (a.ablations.omit_satiety
          ? `Sat: ${fmtAb(a.ablations.omit_satiety)} / G: ${fmtAb(a.ablations.zero_glob)}`
          : `G: ${fmtAb(a.ablations.zero_glob)}`)
        : `Ctx: ${fmtAb(a.ablations && a.ablations.omit_ctx)}`;
      const liveStr = `${fmtPctOrDash(lv.firing_density, 1)} / ${fmtPctOrDash(lv.always_1_frac, 1)} / ${(lv.inhib_pct ?? 0).toFixed(0)}%`;
      const trDelta = `<span class="mono muted" style="font-size:10px;">Δ${(ta.elite_delta||0)>=0?"+":""}${(ta.elite_delta||0).toFixed(3)}</span>`;
      const adBadge = (ad.regime && ad.regime !== "none")
        ? adultBadge(ad)
        : `<span class="badge b-stuck"><span class="dot-status dot-muted"></span>未录分段</span>`;
      const adVal = (ad.regime && ad.regime !== "none")
        ? `<span class="mono muted" style="font-size:10px;">max=${fmtNum(ad.w_mid_max)}</span>`
        : `<span class="mono muted" style="font-size:10px;">pmax=${fmtNum(dm.final_pmax)}</span>`;
      const stdStr = a.primary_std > 0 ? `± ${fmtScore(a.primary_std, sf).replace("+","")}` : "";
      return `<tr class="${isSel ? "row-selected" : ""}" data-arm-key="${escHtml(k)}" style="cursor:pointer;" title="点击锁定高亮该臂供 Brain / Ops / World 三页细看">
        <td class="mono">#${a.rank}</td>
        <td class="mono"><strong>${a.version.toUpperCase()}</strong></td>
        <td class="mono" style="font-size:11.5px;"><strong>${escHtml(a.arm)}</strong></td>
        <td>${orthoBadgesCompact(a)}</td>
        <td>${chipHtml}</td>
        <td class="mono"><div class="ov-cell-2"><strong>${fmtScore(a.primary_score, sf)}</strong>${stdStr ? `<span class="muted" style="font-size:10px;">${stdStr}</span>` : ""}</div></td>
        <td class="mono" style="font-size:10.5px;"><div class="ov-cell-2"><span>${stVals}</span><span class="muted">${auxStr}</span></div></td>
        <td class="mono" style="font-size:10.5px;"><div class="ov-cell-2"><span>${abLeft}</span><span class="muted">${abRight}</span></div></td>
        <td class="mono" style="font-size:10.5px;white-space:nowrap;">${liveStr}</td>
        <td><div class="ov-cell-2"><span>${statusBadge(ta.status)}</span>${trDelta}</div></td>
        <td><div class="ov-cell-2"><span>${adBadge}</span>${adVal}</div></td>
        <td>
          <div class="jump-grp">
            <button type="button" class="jump-link jump-btn" data-arm-key="${escHtml(k)}" data-jump="brain" title="在 Brain 页细看">Brain</button>
            <span class="jump-sep">|</span>
            <button type="button" class="jump-link jump-btn" data-arm-key="${escHtml(k)}" data-jump="ops" title="在 Ops 页细看">Ops</button>
            <span class="jump-sep">|</span>
            <button type="button" class="jump-link jump-btn" data-arm-key="${escHtml(k)}" data-jump="world" title="在 World 页细看">World</button>
          </div>
        </td>
      </tr>`;
    }).join("");
  }

  tbody.querySelectorAll("tr[data-arm-key]").forEach(tr => {
    tr.onclick = ev => {
      if (ev.target && ev.target.closest(".jump-btn")) return;
      selectArm(tr.dataset.armKey);
    };
  });
  tbody.querySelectorAll("button.jump-btn").forEach(btn => {
    btn.onclick = ev => {
      ev.stopPropagation();
      selectArm(btn.dataset.armKey, btn.dataset.jump);
    };
  });

  // CSV Export
  const csvBtn = document.getElementById("ovExportCsvBtn");
  if (csvBtn) {
    csvBtn.onclick = () => {
      const headers = ["version", "rank", "arm", "brain_id", "world_id", "op_id", "genome_dim", "body", "act", "trace", "wire", "plast", "primary_score", "primary_std", "status", "adult_regime", "final_pmax"];
      const lines = [headers.join(",")];
      for (const a of sorted) {
        const dm = a.display_metrics || {};
        lines.push([a.version, a.rank, a.arm, a.brain_id, a.world_id, a.op_id, a.genome_dim, a.body, a.act, a.trace, a.wire, a.plast, a.primary_score, a.primary_std, (a.trend_audit||{}).status, (a.adult_summary||{}).regime, dm.final_pmax ?? ""].join(","));
      }
      const blob = new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `evo_dashboard_${state.filters.version}_${sorted.length}arms.csv`;
      link.click();
      URL.revokeObjectURL(url);
    };
  }
}

function drawOverviewCrossDistChart(hoverXFrac = -1) {
  const cv = document.getElementById("cvOvCross"), tip = document.getElementById("tipOvCross");
  if (!cv) return;
  const { ctx, w, h } = setupCanvas(cv);
  const fg = cssVar("--fg"), muted = cssVar("--muted"), grid = cssVar("--grid"),
        axisCol = cssVar("--axis"), warn = cssVar("--warn"), canvasBg = cssVar("--canvas-bg");
  const monoFont = getComputedStyle(document.body).getPropertyValue("--mono").trim() || "monospace";
  const sansFont = getComputedStyle(document.body).fontFamily;
  const pad = { l: 60, r: 18, t: 28, b: 34 };
  const pw = Math.max(40, w - pad.l - pad.r), ph = Math.max(40, h - pad.t - pad.b);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = canvasBg;
  ctx.fillRect(0, 0, w, h);

  const vers = DATA.version_order || [];
  if (!vers.length) {
    ctx.fillStyle = muted;
    ctx.font = "12px " + sansFont;
    ctx.textAlign = "center";
    ctx.fillText("暂无版本数据", pad.l + pw * 0.5, pad.t + ph * 0.5);
    ctx.textAlign = "left";
    if (tip) tip.style.display = "none";
    return;
  }

  const sel = getSelectedArm(false);
  const selK = sel ? armKey(sel) : "";

  const groups = vers.map((vid, idx) => {
    const v = DATA.versions[vid];
    const sp = v.spec, ov = v.overview;
    const base = sp.random_baseline || 0;
    const pts = (v.arms || []).map((a, ai) => ({
      arm: a.arm,
      key: armKey(a),
      rank: a.rank,
      raw: a.primary_score,
      gain: a.primary_score - base,
      jitter: (((ai * 37) % 11) - 5) * 0.08,
    }));
    const gains = pts.map(p => p.gain);
    const meanGain = gains.length ? gains.reduce((s, x) => s + x, 0) / gains.length : 0;
    const bestGain = gains.length ? Math.max(...gains) : 0;
    const minGain = gains.length ? Math.min(...gains) : 0;
    return {
      vid, idx, color: PALETTE[idx % PALETTE.length],
      sp, ov, pts, meanGain, bestGain, minGain,
    };
  });

  let yMin = 0, yMax = 0.05;
  for (const g of groups) {
    for (const p of g.pts) {
      if (p.gain < yMin) yMin = p.gain;
      if (p.gain > yMax) yMax = p.gain;
    }
  }
  const ySpan = Math.max(1e-4, yMax - yMin);
  yMin -= ySpan * 0.08;
  yMax += ySpan * 0.12;
  const toY = v => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

  ctx.fillStyle = fg;
  ctx.font = "600 12px " + sansFont;
  ctx.fillText(`跨代得分分布散点与均值柱图（${versionRangeLabel()} · 相对随机基线增益 Δ）`, pad.l, 17);

  const yTicks = niceTicks(yMin, yMax, 5);
  ctx.font = "10.5px " + monoFont;
  for (const tv of yTicks) {
    const py = toY(tv);
    if (py < pad.t - 2 || py > pad.t + ph + 2) continue;
    ctx.strokeStyle = grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.strokeStyle = axisCol;
    ctx.beginPath(); ctx.moveTo(pad.l - 4, py); ctx.lineTo(pad.l, py); ctx.stroke();
    ctx.fillStyle = muted; ctx.textAlign = "right";
    ctx.fillText(fmtTickVal(tv), pad.l - 7, py + 3.5);
  }

  ctx.strokeStyle = axisCol; ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, pad.t + ph); ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  const y0 = toY(0);
  if (y0 >= pad.t && y0 <= pad.t + ph) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = warn;
    ctx.globalAlpha = 0.65;
    ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + pw, y0); ctx.stroke();
    ctx.restore();
  }

  const grpW = pw / groups.length;
  const barW = Math.min(44, grpW * 0.36);

  groups.forEach((g, gi) => {
    const cx = pad.l + (gi + 0.5) * grpW;
    const my = toY(g.meanGain);
    const by0 = Math.max(pad.t, Math.min(pad.t + ph, y0));

    // Mean bar
    ctx.save();
    ctx.fillStyle = g.color;
    ctx.globalAlpha = 0.18;
    ctx.fillRect(cx - barW * 0.5, Math.min(by0, my), barW, Math.max(2, Math.abs(by0 - my)));
    ctx.globalAlpha = 0.85;
    ctx.strokeStyle = g.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(cx - barW * 0.55, my); ctx.lineTo(cx + barW * 0.55, my); ctx.stroke();
    ctx.restore();

    // Range whisker min..best
    const pyBest = toY(g.bestGain), pyMin = toY(g.minGain);
    ctx.save();
    ctx.strokeStyle = axisCol;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cx, pyBest); ctx.lineTo(cx, pyMin); ctx.stroke();
    ctx.restore();

    // Arm scatter dots
    for (const p of g.pts) {
      const px = cx + p.jitter * grpW * 0.72;
      const py = toY(p.gain);
      const isSel = p.key === selK;
      const isChamp = p.rank === 1;
      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, isSel ? 4.8 : (isChamp ? 3.8 : 2.7), 0, Math.PI * 2);
      ctx.fillStyle = g.color;
      ctx.globalAlpha = isSel || isChamp ? 1.0 : 0.72;
      ctx.fill();
      if (isSel) {
        ctx.strokeStyle = fg;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      } else if (isChamp) {
        ctx.strokeStyle = canvasBg;
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }
      ctx.restore();
    }

    // X label
    ctx.fillStyle = fg;
    ctx.font = "600 11px " + monoFont;
    ctx.textAlign = "center";
    ctx.fillText(g.vid.toUpperCase(), cx, pad.t + ph + 17);
    ctx.fillStyle = muted;
    ctx.font = "10px " + monoFont;
    ctx.fillText(`n=${g.ov.n_arms}`, cx, pad.t + ph + 29);
  });
  ctx.textAlign = "left";

  if (tip && hoverXFrac >= 0 && hoverXFrac <= 1) {
    const gIdx = Math.min(groups.length - 1, Math.max(0, Math.floor(hoverXFrac * groups.length)));
    const g = groups[gIdx];
    const cx = pad.l + (gIdx + 0.5) * grpW;
    tip.style.display = "block";
    const tipW = 248;
    tip.style.left = (cx > w * 0.60 ? Math.max(8, cx - tipW - 14) : Math.min(w - tipW - 8, cx + 14)) + "px";
    tip.style.top = "30px";
    const sf = g.sp.score_format;
    tip.innerHTML =
      `<div class="tip-hdr mono"><span style="color:${g.color};">${g.vid.toUpperCase()} · ${escHtml(g.sp.primary_metric_label)}</span><span class="muted">${g.ov.n_arms} 臂</span></div>` +
      `<div class="tip-row"><span>冠军臂</span><span class="mono">${escHtml(g.ov.best_arm)}</span></div>` +
      `<div class="tip-row"><span>冠军主分</span><span class="mono"><strong>${fmtScore(g.ov.best_score, sf)}</strong></span></div>` +
      `<div class="tip-row"><span>全臂均值</span><span class="mono">${fmtScore(g.ov.mean_score, sf)}</span></div>` +
      `<div class="tip-row"><span>增益范围 Δ</span><span class="mono">${fmtNum(g.minGain)} .. ${fmtNum(g.bestGain)}</span></div>`;
  } else if (tip) {
    tip.style.display = "none";
  }

  cv.onmousemove = ev => {
    const rect = cv.getBoundingClientRect();
    const frac = (ev.clientX - rect.left - pad.l) / pw;
    if (frac >= 0 && frac <= 1) drawOverviewCrossDistChart(frac);
    else drawOverviewCrossDistChart(-1);
  };
  cv.onmouseleave = () => drawOverviewCrossDistChart(-1);
}

function drawOverviewCrossChart(hoverFrac = -1) {
  if (state.ovChartMode === "dist") {
    drawOverviewCrossDistChart(hoverFrac);
    return;
  }
  const cv = document.getElementById("cvOvCross"), tip = document.getElementById("tipOvCross");
  if (!cv) return;
  const crossSpecs = [];
  (DATA.version_order || []).forEach((vid, i) => {
    const v = DATA.versions[vid];
    const champ = v && v.arms && v.arms[0];
    if (!champ || !champ.curves || !champ.curves.gens || !champ.curves.gens.length) return;
    const raw = champ.curves.series.elite_ema || [];
    if (!raw.length) return;
    const maxG = champ.curves.gens[champ.curves.gens.length - 1] || 1;
    const xPct = champ.curves.gens.map(g => (100.0 * g) / maxG);
    const yGain = raw.map(val => val - v.spec.evo_score_baseline);
    crossSpecs.push({
      key: vid,
      label: `${vid.toUpperCase()} 冠军: ${champ.short_label}`,
      color: PALETTE[i % PALETTE.length],
      width: 2.1,
      x: xPct,
      y: smoothArr(yGain, 3),
      rawY: yGain,
    });
  });
  if (!crossSpecs.length) {
    drawOverviewCrossDistChart(hoverFrac);
    return;
  }
  const sel = getSelectedArm(false);
  drawMultiLineChart(cv, tip, crossSpecs, {
    title: `各代冠军训练期相对随机基线增益曲线（${versionRangeLabel()} · 进度 0%–100%）`,
    refVal: 0.0,
    refLabel: "随机基线 (Δ=0)",
    xPrefix: "进度 ",
    focusKey: sel ? sel.version : "",
    mutedContext: false,
    hoverFrac,
    onHover: frac => drawOverviewCrossChart(frac),
  });
}

function renderPageContent() {
  const pages = ["overview", "brain", "ops", "world"];
  for (const p of pages) {
    const el = document.getElementById("page-" + p);
    if (el) el.classList.toggle("panel-hidden", state.page !== p);
  }
  if (state.page === "overview") renderOverviewPage();
  else if (state.page === "brain") renderBrainPage();
  else if (state.page === "ops") renderOpsPage();
  else if (state.page === "world") renderWorldPage();
}

function drawActiveCharts() {
  if (state.page === "overview") drawOverviewCrossChart(-1);
  else if (state.page === "brain") {
    if (typeof drawBrainAdultCanvases === "function") drawBrainAdultCanvases(-1);
    const mlpArms = filteredArms().filter(a => a.f_plast && a.f_plast.has_fplast);
    if (mlpArms.length && typeof drawBrainFplastBars === "function") drawBrainFplastBars(mlpArms);
  }
  else if (state.page === "ops") {
    if (typeof drawOpsCanvases === "function") drawOpsCanvases(-1);
    const gaArm = getSelectedArm(false);
    if (gaArm && gaArm.ops_data && gaArm.ops_data.ga_natural && gaArm.ops_data.ga_natural.has_meta_genes && typeof drawGaNaturalMetaCanvas === "function") {
      drawGaNaturalMetaCanvas(gaArm, -1);
    }
  }
  else if (state.page === "world") {
    if (typeof drawWorldPondFrame === "function") drawWorldPondFrame();
    const pondArms = filteredArms().filter(a => a.body === "fish" || a.body === "jelly");
    if (pondArms.length && typeof drawWorldBodyChart === "function") drawWorldBodyChart(pondArms);
  }
}

function renderAll() {
  buildTopbar();
  buildFilterBar();
  buildNavTabs();
  renderPageContent();
}

window.addEventListener("resize", () => drawActiveCharts());
(function initDashboard() {
  const all = allArmsFlat();
  const defVer = (DATA.version_order || [])[DATA.version_order.length - 1];
  const defArm = (defVer && DATA.versions[defVer] && DATA.versions[defVer].arms[0]) || all[0];
  if (defArm) state.selectedArmKey = armKey(defArm);
  const firstPond = all.find(a => a.traj_compact);
  if (firstPond) state.pondArmKey = (defArm && defArm.traj_compact) ? armKey(defArm) : armKey(firstPond);

  const searchInp = document.getElementById("ovSearchInp");
  if (searchInp) {
    searchInp.oninput = e => {
      state.ovSearch = e.target.value || "";
      renderOverviewLeaderboard();
    };
  }
  renderAll();
})();
"""


def build_dashboard_html(
    dataset: dict[str, Any],
    out_path: Path | str | None = None,
) -> str:
    """Assemble self-contained zero-CDN offline HTML from modular domain page components."""
    compact_json = json.dumps(dataset, ensure_ascii=False, separators=(",", ":"))
    safe_json = compact_json.replace("</", "<\\/")

    all_css = "\n".join(
        [
            _BASE_CSS,
            get_brain_page_css(),
            get_ops_page_css(),
            get_world_page_css(),
        ]
    )

    overview_html = r"""
  <!-- Page 0: Compact Overview & Full 82+ Leaderboard -->
  <section id="page-overview">
    <div class="kpi-grid" id="overviewKpiGrid"></div>
    <div class="card" style="margin-bottom:12px;">
      <div class="card-hdr">
        <div>
          <span class="card-title">全量盲测排行榜</span>
          <span class="card-sub">点击表头排序 · 点击行锁定臂供 Brain / Ops / World 细看</span>
        </div>
        <div class="ctl-grp">
          <div class="search-box">
            <svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><circle cx="7" cy="7" r="4.5"/><path d="M10.4 10.4L14 14"/></svg>
            <input type="search" id="ovSearchInp" name="ovSearch" aria-label="搜索臂名、Brain、World 或配置" placeholder="搜索臂名 / Brain / World / 配置..." autocomplete="off" />
          </div>
          <span class="muted mono" id="ovLbCount" style="font-size:11px;"></span>
          <button type="button" class="btn sm" id="ovExportCsvBtn">导出 CSV</button>
        </div>
      </div>
      <div class="tbl-scroll">
        <table id="ovLbTable"><thead></thead><tbody></tbody></table>
      </div>
    </div>
    <div class="bento-2" style="margin-bottom:12px;">
      <div class="card">
        <div class="card-hdr">
          <div><span class="card-title">跨代里程碑总览</span><span class="card-sub">基因维度 × 最高盲测分演进</span></div>
        </div>
        <div class="tbl-wrap"><table id="ovCrossTbl"></table></div>
      </div>
      <div class="card">
        <div class="card-hdr">
          <div><span class="card-title">跨架构与受控因子主效应对比</span></div>
        </div>
        <div id="ovFactorialDiv"></div>
      </div>
    </div>
    <div class="card">
      <div class="card-hdr">
        <div><span class="card-title">跨代冠军演进与全臂得分分布</span><span class="card-sub">相对随机基线增益 Δ</span></div>
        <div class="seg-group" id="ovChartModeGroup">
          <button type="button" class="seg-btn sm active" data-ov-chart="curves">训练增益曲线</button>
          <button type="button" class="seg-btn sm" data-ov-chart="dist">跨代分布散点</button>
        </div>
      </div>
      <div class="chart-box">
        <canvas id="cvOvCross" class="plot" style="height:260px;"></canvas>
        <div id="tipOvCross" class="tooltip"></div>
      </div>
    </div>
  </section>
"""

    all_js = "\n".join(
        [
            _SHARED_JS,
            get_brain_page_js(),
            get_ops_page_js(),
            get_world_page_js(),
            _SHELL_JS,
        ]
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>EVO · 正交三域演化机理看板</title>
<style>
{all_css}
</style>
</head>
<body>
<header class="topbar-sticky">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-title-row">
        <span class="brand-mark"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="3.5" cy="8" r="1.75"/><circle cx="12.5" cy="4" r="1.75"/><circle cx="12.5" cy="12" r="1.75"/><path d="M5.2 7.2L10.8 4.8M5.2 8.8L10.8 11.2"/></svg></span>
        <h1 id="mainTitle">EVO · 正交三域演化机理看板</h1>
      </div>
      <p id="verSubtitle">加载中...</p>
    </div>
    <nav class="nav-tabs" id="navTabs" aria-label="主导航"></nav>
    <div class="topbar-right">
      <div id="lockPillHost"></div>
      <button type="button" class="btn icon-btn" id="themeToggleBtn" title="切换浅色/深色主题" aria-label="切换主题"><svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="2.8"/><path d="M8 1.5v1.4M8 13.1v1.4M1.5 8h1.4M13.1 8h1.4M3.4 3.4l1 1M11.6 11.6l1 1M12.6 3.4l-1 1M4.4 11.6l-1 1"/></svg></button>
    </div>
  </div>
</header>

<div class="wrap">
  <section class="filter-bar" id="filterBar" aria-label="正交筛选器">
    <div class="filter-row filter-row-main">
      <div class="ver-tabs seg-group" id="verTabs"></div>
      <div class="filter-ortho" id="filterOrtho"></div>
      <div class="filter-actions" id="filterActions"></div>
    </div>
    <div class="filter-drawer" id="filterDrawer"></div>
  </section>

{overview_html}
{get_brain_page_html()}
{get_ops_page_html()}
{get_world_page_html()}
</div>

<script id="unifiedData" type="application/json">{safe_json}</script>
<script>
{all_js}
</script>
</body>
</html>
"""
    if out_path is not None:
        _atomic_write_text(Path(out_path), html)
    return html


def generate_dashboard_html(
    dataset: dict[str, Any],
    out_path: Path | str,
) -> Path:
    """Render and atomically write the unified zero-CDN offline HTML dashboard."""
    p = Path(out_path)
    build_dashboard_html(dataset, out_path=p)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evo_dashboard_builder",
        description="Build unified modular zero-CDN offline HTML dashboard across V0-V5.2 & data/evo/*.",
    )
    parser.add_argument(
        "--versions",
        default="all",
        help="Comma-separated version IDs (e.g. 'v0,v1,v2,v3,v4,v5,v51,v52') or 'all'",
    )
    parser.add_argument(
        "--extra-run",
        action="append",
        default=[],
        help="Override runs directory for a version as 'version:path'",
    )
    parser.add_argument(
        "--out",
        default="data/celltype-graph/evo_dashboard.html",
        help="Output HTML file path",
    )
    parser.add_argument(
        "--summary-out",
        default="",
        help="Optional output frozen unified summary JSON path",
    )
    parser.add_argument(
        "--traj-stride",
        type=int,
        default=3,
        help="Trajectory frame downsample factor for PondWorld replay (default: 3)",
    )
    parser.add_argument(
        "--no-frozen-fallback",
        action="store_true",
        default=False,
        help="Disable fallback to frozen docs/evidence summary when disk runs are missing",
    )
    parser.add_argument(
        "--no-evo-runs",
        action="store_true",
        default=False,
        help="Skip scanning custom data/evo/* directories",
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
        include_frozen_fallback=not bool(args.no_frozen_fallback),
        include_evo_runs=not bool(args.no_evo_runs),
    )
    out_html = generate_dashboard_html(ds, args.out)
    n_total_arms = sum(len(ds["versions"][v]["arms"]) for v in ds["version_order"])
    msg = (
        f"[evo_dashboard] Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB) | "
        f"versions={ds['version_order']} | total_arms={n_total_arms}"
    )
    if args.summary_out:
        out_sum = export_frozen_summary(ds, args.summary_out)
        msg += f" | summary={out_sum} ({out_sum.stat().st_size / 1024:.1f} KB)"
    print(msg)
    return 0


__all__ = [
    "build_dashboard_html",
    "generate_dashboard_html",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
