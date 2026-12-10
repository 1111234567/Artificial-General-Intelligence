"""Build a 100% offline, 60fps interactive 3D + 17-seed research workbench HTML for thetrybe T3.

Reads real evolved checkpoints from `runs/` (T2 6 seeds, T3 6 seeds) and `runs_ep3_ga/` (T3 ep3_a4 GA 5 seeds),
replays the 4 flagship T3 champions on held-out `EVAL_WORLD_SEEDS[0]` using exact `t3_slow_vortex.py` physics,
and emits a self-contained zero-CDN HTML file: `thetrybe_lab/t3_visualizer.html`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t3_slow_vortex as t3  # noqa: E402
from experiments.genomic_agent.litmus_worlds import PHASE_CUE1, PHASE_READY  # noqa: E402
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


def _downsample_staggered_4x4x4(
    gx: torch.Tensor,
    gy: torch.Tensor,
    gz: torch.Tensor,
) -> list[float]:
    """Convert `(1, 8, 8, 8)` MAC staggered velocity faces into compact `4x4x4x3` flat list."""
    b = int(gx.shape[0])
    vx_pad = torch.cat([gx, torch.zeros((b, 1, 8, 8), dtype=gx.dtype, device=gx.device)], dim=1)
    vy_pad = torch.cat([gy, torch.zeros((b, 8, 1, 8), dtype=gy.dtype, device=gy.device)], dim=2)
    vz_pad = torch.cat([gz, torch.zeros((b, 8, 8, 1), dtype=gz.dtype, device=gz.device)], dim=3)
    vc_x = 0.5 * (vx_pad[:, :-1, :, :] + vx_pad[:, 1:, :, :])
    vc_y = 0.5 * (vy_pad[:, :, :-1, :] + vy_pad[:, :, 1:, :])
    vc_z = 0.5 * (vz_pad[:, :, :, :-1] + vz_pad[:, :, :, 1:])
    vec8 = torch.stack([vc_x[0], vc_y[0], vc_z[0]], dim=-1)  # (8, 8, 8, 3)
    vec4 = vec8.view(4, 2, 4, 2, 4, 2, 3).mean(dim=(1, 3, 5))  # (4, 4, 4, 3)
    return [round(float(v), 4) for v in vec4.reshape(-1).tolist()]


def _rolling_curve(cm: torch.Tensor, ht: torch.Tensor, *, win: int = 24, stride: int = 4) -> list[float | None]:
    """Compute strided rolling commit accuracy `(T // stride,)` from traces."""
    cm_l = cm[:, 0].bool().tolist()
    ht_l = ht[:, 0].bool().tolist()
    recent: list[int] = []
    out: list[float | None] = []
    for k, (c, h_hit) in enumerate(zip(cm_l, ht_l)):
        if c:
            recent.append(1 if h_hit else 0)
            if len(recent) > win:
                recent.pop(0)
        if k % stride == stride - 1:
            out.append(round(sum(recent) / len(recent), 4) if recent else None)
    return out


def _capture_flagship_rollout(
    *,
    json_path: Path,
    model_id: str,
    title: str,
    badge: str,
    verdict: str,
    role_desc: str,
) -> dict[str, Any]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    cfg = d["config"]
    tr = d["train"]
    ab = d["ablations"]
    dec = tr["decoded_genome"]
    raw_g = torch.tensor(tr["best_raw_genome"], dtype=torch.float32)

    cpu = torch.device("cpu")
    world_tag = str(cfg["world"])
    era_len = 120
    n_mid = int(cfg.get("n_mid", 192))
    k_syn = int(cfg.get("k_syn", 32))
    max_d = int(cfg.get("max_d", 24))
    max_lsyn = float(cfg.get("max_lsyn", 0.0))
    fluid_substeps = int(cfg.get("fluid_substeps", 1))
    echo_steps = int(cfg.get("echo_steps", 2))
    mid_glob_weight = float(cfg.get("mid_glob_weight", 0.0))

    stream = t3.build_t1_stream(world_tag, [EVAL_WORLD_SEEDS[0]], split="eval", era_len=era_len, device=cpu)
    tot_t = int(stream.total_ticks)
    win_len = 64
    win_start = tot_t - win_len  # ticks 296..360 (late learned era 2)

    frames: list[dict[str, Any]] = []

    def _on_step(k: int, info: dict[str, Any]) -> None:
        if k < win_start:
            return
        ph = 2
        if stream.phase_unit is not None:
            raw_ph = int(stream.phase_unit[k, 0].item())
            ph = 0 if raw_ph == PHASE_CUE1 else (2 if raw_ph == PHASE_READY else 1)
        gx, gy, gz = info["grid_vx"], info["grid_vy"], info["grid_vz"]
        vel = info["vel"]
        v_norm = float(torch.sqrt((vel * vel).sum(dim=-1)).mean().item())
        vel_fb = info["vel_fb"]
        echo_v = float(torch.sqrt((vel_fb * vel_fb).sum(dim=-1)).mean().item())
        # Compute cell curl magnitude summary quickly
        fd = t3.compute_box_flow_diagnostics(gx, gy, gz, vel)
        echo_grid: list[float] = []
        if info["vx_e"] is not None:
            echo_grid = _downsample_staggered_4x4x4(info["vx_e"], info["vy_e"], info["vz_e"])

        frames.append(
            {
                "k": int(k),
                "ph": ph,
                "rdy": 1 if bool(info["rdy"][0].item()) else 0,
                "hit": 1 if bool(info["hit"][0].item()) else 0,
                "act": int(info["act"][0].item()),
                "tgt": int(info["tgt"][0].item()),
                "delta": round(float(info["delta"][0].item()), 4),
                "curl": round(float(fd["curl_rms"]), 4),
                "vn": round(v_norm, 4),
                "ev": round(echo_v, 5),
                "obs": [round(float(x), 3) for x in info["x_k"][0].tolist()],
                "h": [round(float(x), 3) for x in info["h"][0].tolist()],
                "pi": [round(float(x), 3) for x in info["pi"][0].tolist()],
                "vg": _downsample_staggered_4x4x4(gx, gy, gz),
                "eg": echo_grid,
            }
        )

    def _run_case(*, frozen: bool = False, zero_echo: bool = False, with_cb: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        st, gm = t3.init_t3_batch(
            raw_genomes=raw_g[None, :], birth_seeds=[61001],
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=cpu,
        )
        res = t3.run_t3_rollout(
            state=st, geom=gm, stream=stream,
            frozen_fluid=frozen, zero_echo=zero_echo,
            use_gumbel=True, gumbel_seed=424242,
            fluid_substeps=fluid_substeps, echo_steps=echo_steps,
            mid_glob_weight=mid_glob_weight, record_traces=True, backend="pytorch",
            step_callback=_on_step if with_cb else None,
        )
        return res, st, gm

    res_full, st_full, gm_full = _run_case(with_cb=True)
    res_frz, _, _ = _run_case(frozen=True)
    res_ne, _, _ = _run_case(zero_echo=True)

    pos_s = [[round(float(c), 4) for c in row] for row in t3.default_sensory_coords(16, 3, cpu).tolist()]
    pos_tis = [[round(float(c), 4) for c in row] for row in gm_full["pos_tis"][0].tolist()]

    # Pick strongest 180 learned synaptic connections for optional 3D edge overlay so user sees l_syn=2.68 shortcuts!
    edge_score = (gm_full["k_syn_hat"][0] * st_full["W"][0]).abs()
    flat_top_vals, flat_top_idx = torch.topk(edge_score.reshape(-1), k=min(180, edge_score.numel()))
    edges: list[list[float]] = []
    syn_nb0 = gm_full["syn_nb"][0]
    for flat_i, val in zip(flat_top_idx.tolist(), flat_top_vals.tolist()):
        dst_ti = flat_i // k_syn
        syn_r = flat_i % k_syn
        src_i = int(syn_nb0[dst_ti, syn_r].item())
        w_sign = 1 if float(st_full["W"][0, dst_ti, syn_r].item()) >= 0 else -1
        edges.append([src_i, 16 + dst_ti, round(val, 3), w_sign])

    # Ablation metrics from formal 20-world checkpoint
    def _abl(k: str) -> dict[str, float] | None:
        if k not in ab:
            return None
        return {
            "diff": round(float(ab[k]["delta_vs_full"]["diff_mean"]), 4),
            "p": float(ab[k]["delta_vs_full"]["p_exact"]),
        }

    return {
        "id": model_id,
        "world": world_tag,
        "seed": int(cfg["seed"]),
        "title": title,
        "badge": badge,
        "verdict": verdict,
        "role_desc": role_desc,
        "era_len": era_len,
        "win_start": win_start,
        "pos_s": pos_s,
        "pos_tis": pos_tis,
        "edges": edges,
        "frames": frames,
        "curves": {
            "ticks": [k + 1 for k in range(tot_t) if k % 4 == 3],
            "full": _rolling_curve(res_full["rec_cm"], res_full["rec_ht"]),
            "frozen": _rolling_curve(res_frz["rec_cm"], res_frz["rec_ht"]),
            "no_echo": _rolling_curve(res_ne["rec_cm"], res_ne["rec_ht"]),
        },
        "formal": {
            "best_val": round(float(tr["best_val_score"]), 4),
            "full_late3": round(float(ab["full"]["late3_mean_acc"]["mean"]), 4),
            "commit": round(float(ab["full"]["commit_acc"]["mean"]), 4),
            "curl_rms": round(float(ab["full"]["flow_diag"]["curl_rms"]), 4),
            "echo_v_rms": round(float(ab["full"]["flow_diag"]["echo_v_rms"]), 5),
            "dead_motor": round(float(ab["full"]["dead_motor_frac"]), 4),
            "frozen": _abl("frozen_fluid"),
            "no_fwd": _abl("no_fwd_flow"),
            "no_echo": _abl("no_echo"),
            "zero_force": _abl("zero_force"),
            "omit_cue1": _abl("omit_cue1"),
            "no_plast": round(float(ab["no_plasticity"]["commit_acc"]["mean"]), 4),
            "shuf_rew": round(float(ab["shuffled_reward"]["commit_acc"]["mean"]), 4),
            "genes": {k: round(float(v), 4) if isinstance(v, float) else int(v) for k, v in dec.items()},
        },
    }


def _collect_17_seed_stats() -> dict[str, Any]:
    runs_dir = _LAB_DIR / "runs"
    ep_dir = _LAB_DIR / "runs_ep3_ga"

    t2_rows: list[dict[str, Any]] = []
    for world in ("mirror_a", "mirror_s_long"):
        for s in (0, 1, 2):
            d = json.loads((runs_dir / f"t2_train_{world}_s{s}.json").read_text(encoding="utf-8"))
            ab = d["ablations"]
            t2_rows.append(
                {
                    "suite": "T2",
                    "world": world,
                    "seed": s,
                    "best_val": round(float(d["train"]["best_val_score"]), 4),
                    "full_late3": round(float(ab["full"]["late3_mean_acc"]["mean"]), 4),
                    "frozen": round(float(ab["frozen_fluid"]["delta_vs_full"]["diff_mean"]), 4),
                    "frozen_p": float(ab["frozen_fluid"]["delta_vs_full"]["p_exact"]),
                    "omit_cue1": round(float(ab["omit_cue1"]["delta_vs_full"]["diff_mean"]), 4) if "omit_cue1" in ab else None,
                    "curl_rms": round(float(ab["full"]["flow_diag"]["curl_rms"]), 4),
                    "dead_motor": round(float(ab["full"]["dead_motor_frac"]), 4),
                }
            )

    t3_rows: list[dict[str, Any]] = []
    t3_traces: list[dict[str, Any]] = []
    t3_genes_matrix: list[dict[str, Any]] = []
    for world in ("mirror_a", "mirror_s_long"):
        for s in (0, 1, 2):
            d = json.loads((runs_dir / f"t3_train_{world}_s{s}.json").read_text(encoding="utf-8"))
            ab = d["ablations"]
            tr = d["train"]
            dec = tr["decoded_genome"]
            raw_g = [round(float(x), 3) for x in tr["best_raw_genome"]]
            wall_hits = sum(1 for x in tr["best_raw_genome"] if abs(float(x)) >= 11.9)
            t3_rows.append(
                {
                    "suite": "T3",
                    "world": world,
                    "seed": s,
                    "label": f"{'MA' if world == 'mirror_a' else 'MSL'}-s{s}",
                    "best_val": round(float(tr["best_val_score"]), 4),
                    "full_late3": round(float(ab["full"]["late3_mean_acc"]["mean"]), 4),
                    "commit": round(float(ab["full"]["commit_acc"]["mean"]), 4),
                    "frozen": round(float(ab["frozen_fluid"]["delta_vs_full"]["diff_mean"]), 4),
                    "frozen_p": float(ab["frozen_fluid"]["delta_vs_full"]["p_exact"]),
                    "no_fwd": round(float(ab["no_fwd_flow"]["delta_vs_full"]["diff_mean"]), 4),
                    "no_fwd_p": float(ab["no_fwd_flow"]["delta_vs_full"]["p_exact"]),
                    "no_echo": round(float(ab["no_echo"]["delta_vs_full"]["diff_mean"]), 4),
                    "no_echo_p": float(ab["no_echo"]["delta_vs_full"]["p_exact"]),
                    "zero_force": round(float(ab["zero_force"]["delta_vs_full"]["diff_mean"]), 4),
                    "zero_force_p": float(ab["zero_force"]["delta_vs_full"]["p_exact"]),
                    "omit_cue1": round(float(ab["omit_cue1"]["delta_vs_full"]["diff_mean"]), 4) if "omit_cue1" in ab else None,
                    "omit_cue1_p": float(ab["omit_cue1"]["delta_vs_full"]["p_exact"]) if "omit_cue1" in ab else None,
                    "no_plast": round(float(ab["no_plasticity"]["commit_acc"]["mean"]), 4),
                    "shuf_rew": round(float(ab["shuffled_reward"]["commit_acc"]["mean"]), 4),
                    "curl_rms": round(float(ab["full"]["flow_diag"]["curl_rms"]), 4),
                    "echo_v_rms": round(float(ab["full"]["flow_diag"]["echo_v_rms"]), 5),
                    "dead_motor": round(float(ab["full"]["dead_motor_frac"]), 4),
                    "wall_sec": round(float(tr["train_wall_sec"]), 1),
                    "raw_wall_cnt": wall_hits,
                    "lsyn": round(float(dec["l_syn"]), 4),
                    "d_ticks": int(dec["d_ticks"]),
                }
            )
            t3_traces.append(
                {
                    "id": f"{world}_s{s}",
                    "label": f"{world} s{s}",
                    "world": world,
                    "points": [
                        {
                            "gen": int(pt["gen"]),
                            "val": round(float(pt["val_best"]), 4),
                            "dev": round(float(pt["dev_best"]), 4),
                            "curl": round(float(pt["curl_rms"]), 4),
                        }
                        for pt in tr["trace"]
                    ],
                }
            )
            t3_genes_matrix.append(
                {
                    "label": f"{'MA' if world == 'mirror_a' else 'MSL'}-s{s}",
                    "world": world,
                    "seed": s,
                    "raw": raw_g,
                    "decoded": {k: (int(v) if k == "d_ticks" else round(float(v), 4)) for k, v in dec.items()},
                }
            )

    ep_sum = json.loads((ep_dir / "t3_ep3_a4_ga_summary.json").read_text(encoding="utf-8"))
    ep_rows: list[dict[str, Any]] = []
    for row in ep_sum["per_seed"]:
        s = int(row["seed"])
        ep_rows.append(
            {
                "suite": "T3-ep3_a4-GA",
                "world": "ep3_a4",
                "seed": s,
                "label": f"ep3-s{s}",
                "d_ticks": int(row["d_ticks"]),
                "mix_1200": round(float(row["mix_exam_acc"]), 4),
                "mix_2400": round(float(row["eval2400_mix_exam_acc"]), 4),
                "ep_switch": round(float(row["ep_switch_acc"]), 4),
                "frozen_1200": round(float(row["frozen_delta"]), 4),
                "frozen_1200_p": float(row["frozen_p"]),
                "no_fwd_1200": round(float(row["no_fwd_delta"]), 4),
                "no_echo_1200": round(float(row["no_echo_delta"]), 4),
                "zero_force_1200": round(float(row["zero_force_delta"]), 4),
                "omit_cue1_1200": round(float(row["omit_cue1_delta"]), 4),
                "omit_ctx_1200": round(float(row["omit_ctx_delta"]), 4),
                "frozen_2400": round(float(row["eval2400_frozen_delta"]), 4),
                "omit_ctx_2400": round(float(row["eval2400_omit_ctx_delta"]), 4),
                "curl_rms": round(float(row["curl_rms"]), 4),
            }
        )

    funnel = [
        {"stage": "1. 训活不崩盘 (>0.25, 零脑死亡)", "t2_pct": 50, "t2_txt": "3/6 (50%)", "t3_pct": 100, "t3_txt": "11/11 (100%)", "note": "全员零脑死亡，稳定跨越随机基线"},
        {"stage": "2. 真工作记忆 (omit_cue1/ctx < 0)", "t2_pct": 0, "t2_txt": "0/3 (0%)", "t3_pct": 75, "t3_txt": "6/8 (75%)", "note": "ep3_a4 5/5 + mirror_a s0 通过真记忆体检"},
        {"stage": "3. 真用上 3D 流体 (frozen < 0)", "t2_pct": 17, "t2_txt": "1/6 (17%)", "t3_pct": 18, "t3_txt": "2/11 (18%)", "note": "仅 mirror_a 达 67%；其余被 l_syn=2.68 长边捷径绕开"},
        {"stage": "4. 全满贯 (真记忆+真流体+零撞墙)", "t2_pct": 0, "t2_txt": "0/6 (0%)", "t3_pct": 17, "t3_txt": "1/6 (17%)", "note": "仅 mirror_a s0 达成全满贯；推动方向 1 T3-Local 诞生"},
    ]

    return {
        "t2": t2_rows,
        "t3": t3_rows,
        "t3_traces": t3_traces,
        "t3_genes": t3_genes_matrix,
        "ep3": ep_rows,
        "funnel": funnel,
        "gene_names": list(t3.T3_GENOME_NAMES),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>thetrybe T3 · 双角色封闭盒 3D 流场实验室与 17 种子全景看板</title>
  <script>
    (function () {
      try {
        var saved = localStorage.getItem("thetrybe_t3_theme");
        var th = (saved === "light" || saved === "dark") ? saved : "dark";
        document.documentElement.setAttribute("data-theme", th);
      } catch (e) {}
    })();
  </script>
  <style>
    :root, [data-theme="dark"] {
      color-scheme: dark;
      --bg: #080c15;
      --surface: #0f172a;
      --surface-2: #162033;
      --stage-bg: #050810;
      --border: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(148, 163, 184, 0.34);
      --fg: #f1f5f9;
      --muted: #94a3b8;
      --subtle: #64748b;
      --primary: #38bdf8;
      --primary-bg: rgba(56, 189, 248, 0.14);
      --echo: #f472b6;
      --echo-bg: rgba(244, 114, 182, 0.14);
      --good: #34d399;
      --warn: #fbbf24;
      --bad: #f87171;
      --shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }
    [data-theme="light"] {
      color-scheme: light;
      --bg: #f1f5f9;
      --surface: #ffffff;
      --surface-2: #f8fafc;
      --stage-bg: #e2e8f0;
      --border: rgba(15, 23, 42, 0.11);
      --border-strong: rgba(15, 23, 42, 0.25);
      --fg: #0f172a;
      --muted: #475569;
      --subtle: #64748b;
      --primary: #0284c7;
      --primary-bg: rgba(2, 132, 199, 0.10);
      --echo: #db2777;
      --echo-bg: rgba(219, 39, 119, 0.10);
      --good: #059669;
      --warn: #d97706;
      --bad: #dc2626;
      --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
      line-height: 1.45;
      font-size: 14px;
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 40;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 18px;
      background: color-mix(in srgb, var(--surface) 88%, transparent);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand-badge {
      padding: 3px 9px;
      border-radius: 999px;
      background: var(--primary-bg);
      color: var(--primary);
      border: 1px solid color-mix(in srgb, var(--primary) 40%, transparent);
      font-weight: 700;
      font-size: 12px;
    }
    .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .nav-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .btn {
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--fg);
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 12.5px;
      font-weight: 600;
      transition: 0.15s ease;
    }
    .btn:hover { border-color: var(--primary); color: var(--primary); }
    .btn.active { background: var(--primary); color: #05101a; border-color: var(--primary); }
    .btn.echo-active { background: var(--echo); color: #fff; border-color: var(--echo); }
    .container { max-width: 1440px; margin: 0 auto; padding: 16px 18px 42px; display: flex; flex-direction: column; gap: 18px; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
      box-shadow: var(--shadow);
    }
    .card-title { margin: 0 0 10px; font-size: 15px; font-weight: 700; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
    .sub-muted { font-size: 12px; color: var(--muted); font-weight: 400; }
    .model-pills { display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 10px; }
    .pill {
      text-align: left;
      cursor: pointer;
      padding: 10px 12px;
      border-radius: 11px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--fg);
      transition: 0.15s ease;
    }
    .pill:hover { border-color: var(--primary); transform: translateY(-1px); }
    .pill.selected {
      border-color: var(--primary);
      background: color-mix(in srgb, var(--primary) 13%, var(--surface-2));
      box-shadow: 0 0 0 1px var(--primary) inset;
    }
    .pill-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-weight: 700; font-size: 13px; margin-bottom: 4px; }
    .tag { font-size: 11px; padding: 2px 7px; border-radius: 999px; font-weight: 700; }
    .tag.good { background: rgba(52, 211, 153, 0.16); color: var(--good); }
    .tag.bad { background: rgba(248, 113, 113, 0.16); color: var(--bad); }
    .tag.warn { background: rgba(251, 191, 36, 0.16); color: var(--warn); }
    .stage-grid { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(320px, 1fr); gap: 14px; }
    @media (max-width: 1040px) { .stage-grid { grid-template-columns: 1fr; } }
    .canvas-wrap {
      position: relative;
      background: var(--stage-bg);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      height: 520px;
    }
    #cv3d { width: 100%; height: 100%; display: block; cursor: grab; }
    #cv3d:active { cursor: grabbing; }
    .hud-tl {
      position: absolute; top: 10px; left: 10px;
      display: flex; gap: 6px; flex-wrap: wrap; pointer-events: none;
    }
    .hud-chip {
      padding: 4px 9px; border-radius: 8px;
      background: color-mix(in srgb, var(--surface) 82%, transparent);
      backdrop-filter: blur(8px);
      border: 1px solid var(--border);
      font-size: 12px; font-weight: 600;
    }
    .hud-br {
      position: absolute; bottom: 10px; right: 10px;
      display: flex; gap: 6px; flex-wrap: wrap;
    }
    .controls-bar {
      margin-top: 10px;
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
      justify-content: space-between;
    }
    .play-group { display: flex; align-items: center; gap: 8px; flex: 1; min-width: 260px; }
    input[type="range"] { flex: 1; accent-color: var(--primary); cursor: pointer; }
    .toggles-bar { margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px; }
    .telemetry { display: flex; flex-direction: column; gap: 10px; }
    .metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .kpi {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px;
    }
    .kpi-label { font-size: 11px; color: var(--muted); }
    .kpi-val { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
    .prob-row { display: flex; align-items: center; gap: 8px; margin-bottom: 5px; font-size: 12px; }
    .prob-track { flex: 1; height: 9px; border-radius: 999px; background: var(--surface-2); border: 1px solid var(--border); overflow: hidden; }
    .prob-fill { height: 100%; border-radius: 999px; transition: width 0.08s linear; }
    .chart-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px;
    }
    .chart-box canvas { width: 100%; display: block; }
    .explain-box {
      padding: 10px 12px;
      border-radius: 10px;
      background: var(--primary-bg);
      border: 1px solid color-mix(in srgb, var(--primary) 28%, transparent);
      font-size: 12.5px;
    }
    .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
    .funnel-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; }
    .funnel-card {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 11px; padding: 11px 12px;
    }
    .bar-pair { margin-top: 7px; font-size: 12px; }
    .bar-bg { height: 8px; border-radius: 999px; background: color-mix(in srgb, var(--border) 60%, transparent); overflow: hidden; margin-top: 3px; }
    .bar-fg { height: 100%; border-radius: 999px; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
    th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
    th:first-child, td:first-child { text-align: left; }
    th { color: var(--muted); font-weight: 600; background: var(--surface-2); }
    .gene-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; }
    .gene-cell {
      background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 7px 9px; font-size: 11.5px;
    }
    .gene-cell.wall { border-color: var(--bad); background: rgba(248, 113, 113, 0.12); }
    .gene-bar { height: 6px; border-radius: 999px; background: color-mix(in srgb, var(--border) 60%, transparent); margin: 4px 0; position: relative; }
    .gene-dot { width: 8px; height: 8px; border-radius: 50%; position: absolute; top: -1px; transform: translateX(-50%); }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-badge">thetrybe T3 · 路线 1A</span>
      <h1>双角色封闭盒 3D 流场实验室与 17 种子体检看板</h1>
      <span class="sub-muted">100% 离线自包含 · 60fps 连续粒子动画 · 无外部 CDN</span>
    </div>
    <div class="nav-actions">
      <a class="btn" href="#sec3d">3D 流体剧场</a>
      <a class="btn" href="#secBench">17 种子体检</a>
      <a class="btn" href="#secGenes">基因撞墙 X 光 &amp; T3-Local</a>
      <button id="themeBtn" class="btn">切换明/暗主题</button>
    </div>
  </header>

  <main class="container">
    <!-- Model Selector -->
    <section class="card" id="sec3d">
      <div class="card-title">
        <span>一、选择代表种子实时观看「角色 A 慢记忆涡旋 + 角色 B 顺流奖励回波」</span>
        <span class="sub-muted">已在盲测世界 EVAL-0 真实推演（末尾 64 拍连续插值渲染 · 拖拽旋转 / 滚轮缩放 / 空格暂停）</span>
      </div>
      <div id="modelPills" class="model-pills"></div>
    </section>

    <!-- 3D Viewport + Live Telemetry -->
    <section class="card">
      <div class="stage-grid">
        <div>
          <div class="canvas-wrap">
            <canvas id="cv3d"></canvas>
            <div class="hud-tl">
              <div id="hudPhase" class="hud-chip">阶段: -</div>
              <div id="hudTick" class="hud-chip mono">tick -</div>
              <div id="hudResult" class="hud-chip">-</div>
            </div>
            <div class="hud-br">
              <button class="btn cam-btn" data-cam="iso">等轴 3D</button>
              <button class="btn cam-btn" data-cam="xy">正视 X-Y</button>
              <button class="btn cam-btn" data-cam="xz">俯视 X-Z</button>
              <button class="btn cam-btn" data-cam="yz">侧视 Y-Z</button>
            </div>
          </div>

          <div class="controls-bar">
            <div class="play-group">
              <button id="playBtn" class="btn active">暂停</button>
              <input id="scrub" type="range" min="0" max="63" step="0.01" value="0" />
              <span id="scrubLbl" class="mono" style="font-size:12px; min-width:58px; text-align:right;">0 / 63</span>
            </div>
            <div style="display:flex; gap:5px; align-items:center;">
              <span class="sub-muted">倍速:</span>
              <button class="btn spd-btn" data-spd="0.35">0.35x</button>
              <button class="btn spd-btn active" data-spd="1">1x</button>
              <button class="btn spd-btn" data-spd="2">2x</button>
              <button class="btn spd-btn" data-spd="4">4x</button>
            </div>
          </div>

          <div class="toggles-bar">
            <button id="togVel" class="btn active">角色 A · 慢记忆涡旋场 &amp; 粒子</button>
            <button id="togEcho" class="btn echo-active">角色 B · 顺流奖励回波 (READY)</button>
            <button id="togMid" class="btn active">双极中层神经元 (192)</button>
            <button id="togPorts" class="btn active">输入壁 S(16) &amp; 运动壁 M(4)</button>
            <button id="togEdges" class="btn">强突触连线 (看捷径 vs 局部)</button>
          </div>
        </div>

        <div class="telemetry">
          <div class="metric-grid">
            <div class="kpi"><div class="kpi-label">3D 涡度 curl_rms</div><div id="kpiCurl" class="kpi-val">-</div></div>
            <div class="kpi"><div class="kpi-label">平均流速 |v|</div><div id="kpiVn" class="kpi-val">-</div></div>
            <div class="kpi"><div class="kpi-label">奖励回波 echo_v</div><div id="kpiEcho" class="kpi-val">-</div></div>
          </div>

          <div class="kpi">
            <div style="display:flex; justify-content:space-between; margin-bottom:6px; font-size:12px;">
              <strong>运动壁 M Softmax 动作概率分布 &amp; 本拍惩罚/奖励 δ</strong>
              <span id="kpiDelta" class="mono">δ = 0.000</span>
            </div>
            <div id="motorBars"></div>
          </div>

          <div class="chart-box">
            <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:4px;">
              <strong>同一盲测世界实时对照：完整模型 vs 冻住水 vs 关掉回波</strong>
              <span class="sub-muted">窗口=24 次作答</span>
            </div>
            <canvas id="cvCurves" height="150"></canvas>
          </div>

          <div id="explainBox" class="explain-box"></div>
        </div>
      </div>
    </section>

    <!-- Section 2: 17-Seed Research Audit -->
    <section class="card" id="secBench">
      <div class="card-title">
        <span>二、全 17 种子进化效率与 4 级优化成功率体检（T2 6 种子 vs T3 6 种子 vs ep3_a4 GA 5 种子）</span>
        <span class="sub-muted">诚实对照：训活 100%，但“必走流体”仍仅 18%</span>
      </div>
      <div id="funnelGrid" class="funnel-grid"></div>
    </section>

    <section class="grid-2">
      <div class="card">
        <div class="card-title">
          <span>三、因果消融瀑布对比（谁真靠流体、谁走捷径）</span>
          <div style="display:flex; gap:5px;">
            <button class="btn abl-tab active" data-tab="mirror_a">标准 T3 · mirror_a</button>
            <button class="btn abl-tab" data-tab="mirror_s_long">mirror_s_long</button>
            <button class="btn abl-tab" data-tab="ep3">ep3_a4 (1200)</button>
          </div>
        </div>
        <div class="chart-box"><canvas id="cvAbl" height="250"></canvas></div>
        <div id="ablNote" class="sub-muted" style="margin-top:8px;"></div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>四、标准 T3 · 60 代进化曲线（验证分 val_best &amp; 3D 涡度 curl）</span>
          <span class="sub-muted">悬停查看精确世代数值</span>
        </div>
        <div class="chart-box"><canvas id="cvEvo" height="250"></canvas></div>
        <div id="evoHover" class="sub-muted" style="margin-top:8px;">移动鼠标到曲线上查看各世代明细</div>
      </div>
    </section>

    <!-- Section 3: Gene Wall-Slam X-Ray + T3-Local Next -->
    <section class="card" id="secGenes">
      <div class="card-title">
        <span>五、18D 基因“撞墙 X 光”透视与「方向 1：`T3-Local` 禁捷径方案」</span>
        <div style="display:flex; gap:5px; flex-wrap:wrap;" id="geneSeedBtns"></div>
      </div>
      <div id="geneGrid" class="gene-grid"></div>
      <div class="explain-box" style="margin-top:12px;">
        <strong>为什么我们刚加了方向 1 <code>--preset local</code>（<code>T3-Local</code>）？</strong><br />
        上表红框一目了然：标准 T3 里 <strong>5/6 颗种子把 <code>l_syn</code> 顶到了 <code>2.68</code></strong>（相当于每个神经元直接连向全盒，完全不用等水流慢慢传），于是只有 18% 的种子真依赖 3D 流体。<br />
        <code>T3-Local</code> 直接做 5 刀手术且与 0B-spill NVRTC CUDA 核原生兼容：
        <strong>① <code>k_syn = 8</code></strong>（输入到输出最小跳数从 3 跳拉深到 5–7 跳）、
        <strong>② <code>max_lsyn = 0.15</code></strong>（物理掐死长边捷径）、
        <strong>③ <code>echo_steps = 3</code></strong>（回波多冲浪 1 步穿透深层）、
        <strong>④ <code>raw_bound = 5.0</code></strong>（防 SHADE 原始基因撞死 ±12 护栏）、
        <strong>⑤ <code>val_n = 16</code></strong>（把验证到盲测的过拟合落差砍半）。
      </div>

      <div class="table-wrap" style="margin-top:12px;">
        <table id="summaryTable"></table>
      </div>
    </section>
  </main>

  <script id="T3_VIZ_DATA" type="application/json">__PAYLOAD_JSON__</script>
  <script>
  (function () {
    const DATA = JSON.parse(document.getElementById("T3_VIZ_DATA").textContent);
    const MODELS = DATA.models;
    const STATS = DATA.stats;

    let curModelIdx = 0;
    let curTickF = 0.0;
    let playing = true;
    let speed = 1.0;
    let lastTs = performance.now();

    let camYaw = -0.62, camPitch = 0.36, camZoom = 1.08;
    let dragActive = false, dragX = 0, dragY = 0;

    const layers = { vel: true, echo: true, mid: true, ports: true, edges: false };
    let curAblTab = "mirror_a";
    let curGeneSeedIdx = 0;
    let evoHoverX = null;

    // 96 persistent advected particles inside [0.05, 0.95]^3
    const particles = Array.from({ length: 96 }, (_, i) => ({
      x: 0.08 + ((i * 37) % 84) / 100,
      y: 0.08 + ((i * 53) % 84) / 100,
      z: 0.08 + ((i * 71) % 84) / 100,
      age: (i % 60) / 60
    }));

    function cssVar(name) {
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }

    // Theme switch
    document.getElementById("themeBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
      const nxt = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", nxt);
      try { localStorage.setItem("thetrybe_t3_theme", nxt); } catch (e) {}
      drawCurves();
      drawAblChart();
      drawEvoChart();
    });

    // Build model pills
    const pillsEl = document.getElementById("modelPills");
    MODELS.forEach((m, idx) => {
      const btn = document.createElement("button");
      btn.className = "pill" + (idx === 0 ? " selected" : "");
      const cls = (m.formal.frozen && m.formal.frozen.p < 0.05) ? "good" : (m.formal.no_echo && m.formal.no_echo.p < 0.05 ? "warn" : "bad");
      const fTxt = m.formal.frozen ? `冻水 ${m.formal.frozen.diff >= 0 ? "+" : ""}${(m.formal.frozen.diff * 100).toFixed(1)}%` : "";
      const eTxt = m.formal.no_echo ? `关回波 ${m.formal.no_echo.diff >= 0 ? "+" : ""}${(m.formal.no_echo.diff * 100).toFixed(1)}%` : "";
      btn.innerHTML = `
        <div class="pill-head">
          <span>${m.title}</span>
          <span class="tag ${cls}">${m.badge}</span>
        </div>
        <div class="sub-muted">盲测 <b>${(m.formal.full_late3 * 100).toFixed(2)}%</b> · ${fTxt} · ${eTxt} · l_syn=${m.formal.genes.l_syn}</div>
      `;
      btn.addEventListener("click", () => {
        curModelIdx = idx;
        document.querySelectorAll(".pill").forEach((p, j) => p.classList.toggle("selected", j === idx));
        curTickF = 0;
        updateStaticPanel();
        drawCurves();
      });
      pillsEl.appendChild(btn);
    });

    function updateStaticPanel() {
      const m = MODELS[curModelIdx];
      document.getElementById("explainBox").innerHTML = `<b>当前模型物理剖析：</b>${m.verdict}<br><span class="sub-muted">${m.role_desc}</span>`;
    }

    // Play & speed & toggles & camera presets
    const playBtn = document.getElementById("playBtn");
    const scrub = document.getElementById("scrub");
    function setPlaying(v) {
      playing = v;
      playBtn.textContent = v ? "暂停" : "播放";
      playBtn.classList.toggle("active", v);
    }
    playBtn.addEventListener("click", () => setPlaying(!playing));
    scrub.addEventListener("input", () => {
      setPlaying(false);
      curTickF = parseFloat(scrub.value);
    });
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && document.activeElement.tagName !== "BUTTON" && document.activeElement.tagName !== "INPUT") {
        e.preventDefault();
        setPlaying(!playing);
      }
    });
    document.querySelectorAll(".spd-btn").forEach((b) => {
      b.addEventListener("click", () => {
        speed = parseFloat(b.dataset.spd);
        document.querySelectorAll(".spd-btn").forEach((x) => x.classList.toggle("active", x === b));
      });
    });
    document.querySelectorAll(".cam-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const c = b.dataset.cam;
        if (c === "iso") { camYaw = -0.62; camPitch = 0.36; camZoom = 1.08; }
        else if (c === "xy") { camYaw = 0.0; camPitch = 0.02; camZoom = 1.08; }
        else if (c === "xz") { camYaw = 0.0; camPitch = 1.48; camZoom = 1.08; }
        else if (c === "yz") { camYaw = Math.PI * 0.5; camPitch = 0.02; camZoom = 1.08; }
      });
    });

    function bindToggle(id, key, cls) {
      const el = document.getElementById(id);
      el.addEventListener("click", () => {
        layers[key] = !layers[key];
        el.classList.toggle(cls, layers[key]);
      });
    }
    bindToggle("togVel", "vel", "active");
    bindToggle("togEcho", "echo", "echo-active");
    bindToggle("togMid", "mid", "active");
    bindToggle("togPorts", "ports", "active");
    bindToggle("togEdges", "edges", "active");

    // 3D Orbit & Zoom
    const cv3d = document.getElementById("cv3d");
    cv3d.addEventListener("pointerdown", (e) => {
      dragActive = true; dragX = e.clientX; dragY = e.clientY;
      cv3d.setPointerCapture(e.pointerId);
    });
    cv3d.addEventListener("pointermove", (e) => {
      if (!dragActive) return;
      camYaw += (e.clientX - dragX) * 0.007;
      camPitch = Math.max(-1.52, Math.min(1.52, camPitch + (e.clientY - dragY) * 0.007));
      dragX = e.clientX; dragY = e.clientY;
    });
    cv3d.addEventListener("pointerup", () => { dragActive = false; });
    cv3d.addEventListener("wheel", (e) => {
      e.preventDefault();
      camZoom = Math.max(0.55, Math.min(2.2, camZoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }, { passive: false });

    function project(x, y, z, w, h) {
      const cx = x - 0.5, cy = y - 0.5, cz = z - 0.5;
      const cosY = Math.cos(camYaw), sinY = Math.sin(camYaw);
      const x1 = cx * cosY + cz * sinY;
      const z1 = -cx * sinY + cz * cosY;
      const cosP = Math.cos(camPitch), sinP = Math.sin(camPitch);
      const y2 = cy * cosP - z1 * sinP;
      const z2 = cy * sinP + z1 * cosP;
      const scale = Math.min(w, h) * 0.68 * camZoom;
      const persp = 2.6 / (2.6 + z2);
      return { sx: w * 0.5 + x1 * scale * persp, sy: h * 0.5 - y2 * scale * persp, z: z2, s: persp };
    }

    function lerpGridVec(vg, x, y, z) {
      const gx = Math.max(0, Math.min(2.999, x * 4 - 0.5));
      const gy = Math.max(0, Math.min(2.999, y * 4 - 0.5));
      const gz = Math.max(0, Math.min(2.999, z * 4 - 0.5));
      const i0 = Math.floor(gx), j0 = Math.floor(gy), k0 = Math.floor(gz);
      const tx = gx - i0, ty = gy - j0, tz = gz - k0;
      let vx = 0, vy = 0, vz = 0;
      for (let dx = 0; dx <= 1; dx++) {
        const wx = dx ? tx : 1 - tx;
        for (let dy = 0; dy <= 1; dy++) {
          const wy = dy ? ty : 1 - ty;
          for (let dz = 0; dz <= 1; dz++) {
            const w = wx * wy * (dz ? tz : 1 - tz);
            const idx = (((i0 + dx) * 4 + (j0 + dy)) * 4 + (k0 + dz)) * 3;
            vx += w * vg[idx]; vy += w * vg[idx + 1]; vz += w * vg[idx + 2];
          }
        }
      }
      return [vx, vy, vz];
    }

    // Track most recent READY echo snapshot so it pulses/decays smoothly instead of flickering 1 tick
    let cachedEchoGrid = null;
    let cachedEchoAge = 99;
    let lastEchoK = -1;

    function renderFrame(now) {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      const m = MODELS[curModelIdx];
      const frames = m.frames;
      const maxT = frames.length - 1;
      if (playing) {
        curTickF += dt * 3.2 * speed;
        if (curTickF > maxT) curTickF -= maxT;
        scrub.value = curTickF.toFixed(2);
      }

      const i0 = Math.min(maxT, Math.max(0, Math.floor(curTickF)));
      const i1 = Math.min(maxT, i0 + 1);
      const alpha = curTickF - i0;
      const f0 = frames[i0], f1 = frames[i1];
      document.getElementById("scrubLbl").textContent = `${f0.k} / ${frames[maxT].k}`;

      // Update echo decay memory
      if (f0.eg && f0.eg.length > 0 && f0.k !== lastEchoK) {
        cachedEchoGrid = f0.eg;
        cachedEchoAge = 0;
        lastEchoK = f0.k;
      } else {
        cachedEchoAge += dt * 2.2 * speed;
      }
      const echoPulse = (cachedEchoGrid && cachedEchoAge < 1.35) ? Math.max(0, 1 - cachedEchoAge / 1.35) : 0;

      // Resize HiDPI canvas
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = cv3d.clientWidth, h = cv3d.clientHeight;
      if (cv3d.width !== Math.round(w * dpr) || cv3d.height !== Math.round(h * dpr)) {
        cv3d.width = Math.round(w * dpr); cv3d.height = Math.round(h * dpr);
      }
      const ctx = cv3d.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      const fgCol = isLight ? "rgba(15,23,42," : "rgba(226,232,240,";

      // Draw [0, 1]^3 closed-box wireframe + S/M wall highlights
      const corners = [
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1]
      ].map(([x,y,z]) => project(x,y,z,w,h));
      const boxEdges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = fgCol + "0.24)";
      ctx.beginPath();
      for (const [a, b] of boxEdges) {
        ctx.moveTo(corners[a].sx, corners[a].sy);
        ctx.lineTo(corners[b].sx, corners[b].sy);
      }
      ctx.stroke();

      // Label S wall (x=0) and M wall (x=1)
      const pS = project(0, 1.05, 0.5, w, h), pM = project(1, 1.05, 0.5, w, h);
      ctx.font = "600 11px sans-serif";
      ctx.fillStyle = fgCol + "0.6)";
      ctx.fillText("输入壁 S (x=0)", pS.sx - 34, pS.sy);
      ctx.fillText("运动壁 M (x=1)", pM.sx - 34, pM.sy);

      // Optional strong synaptic edges
      if (layers.edges) {
        for (const [si, ti, sc, sgn] of m.edges) {
          const pA = si < 16 ? m.pos_s[si] : m.pos_tis[si - 16];
          const pB = m.pos_tis[ti - 16];
          const A = project(pA[0], pA[1], pA[2], w, h);
          const B = project(pB[0], pB[1], pB[2], w, h);
          ctx.strokeStyle = sgn > 0 ? "rgba(52,211,153,0.20)" : "rgba(248,113,113,0.20)";
          ctx.lineWidth = Math.min(2.2, 0.6 + sc * 0.6);
          ctx.beginPath();
          ctx.moveTo(A.sx, A.sy); ctx.lineTo(B.sx, B.sy);
          ctx.stroke();
        }
      }

      // Role A: Interpolated 4x4x4 Slow-Vortex Arrows + Advected Tracer Particles
      const curVg = new Float32Array(192);
      for (let j = 0; j < 192; j++) curVg[j] = f0.vg[j] * (1 - alpha) + f1.vg[j] * alpha;

      if (layers.vel) {
        // Compute adaptive visual arrow scale so weak & strong vortices remain legible
        let maxV = 1e-4;
        for (let idx = 0; idx < 192; idx += 3) {
          const mag = Math.hypot(curVg[idx], curVg[idx + 1], curVg[idx + 2]);
          if (mag > maxV) maxV = mag;
        }
        const visScale = Math.min(0.45, 0.12 / Math.max(0.02, maxV));
        ctx.lineWidth = 1.5;
        for (let ix = 0; ix < 4; ix++) {
          for (let iy = 0; iy < 4; iy++) {
            for (let iz = 0; iz < 4; iz++) {
              const x = (ix + 0.5) * 0.25, y = (iy + 0.5) * 0.25, z = (iz + 0.5) * 0.25;
              const base = ((ix * 4 + iy) * 4 + iz) * 3;
              const vx = curVg[base], vy = curVg[base + 1], vz = curVg[base + 2];
              const mag = Math.hypot(vx, vy, vz);
              if (mag < maxV * 0.06) continue;
              const p0 = project(x, y, z, w, h);
              const p1 = project(x + vx * visScale, y + vy * visScale, z + vz * visScale, w, h);
              const op = Math.min(0.88, 0.22 + 0.65 * (mag / maxV));
              ctx.strokeStyle = `rgba(56, 189, 248, ${op.toFixed(2)})`;
              ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
              ctx.fillStyle = `rgba(56, 189, 248, ${op.toFixed(2)})`;
              ctx.beginPath(); ctx.arc(p1.sx, p1.sy, 2.0 * p1.s, 0, Math.PI * 2); ctx.fill();
            }
          }
        }

        // Smooth 60fps tracer particles gliding along streamlines
        const advDt = dt * (playing ? 1.0 : 0.25) * speed;
        const pGain = Math.min(0.8, 0.14 / Math.max(0.015, maxV));
        for (const pt of particles) {
          const [vx, vy, vz] = lerpGridVec(curVg, pt.x, pt.y, pt.z);
          pt.x += vx * pGain * advDt;
          pt.y += vy * pGain * advDt;
          pt.z += vz * pGain * advDt;
          pt.age += dt * 0.35;
          if (pt.x < 0.03 || pt.x > 0.97 || pt.y < 0.03 || pt.y > 0.97 || pt.z < 0.03 || pt.z > 0.97 || pt.age > 1.0) {
            pt.x = 0.08 + Math.random() * 0.84;
            pt.y = 0.08 + Math.random() * 0.84;
            pt.z = 0.08 + Math.random() * 0.84;
            pt.age = 0;
          }
          const pr = project(pt.x, pt.y, pt.z, w, h);
          const prPrev = project(pt.x - vx * pGain * 0.05, pt.y - vy * pGain * 0.05, pt.z - vz * pGain * 0.05, w, h);
          const a = Math.sin(pt.age * Math.PI) * 0.82;
          ctx.strokeStyle = `rgba(103, 232, 249, ${a.toFixed(2)})`;
          ctx.lineWidth = 1.8 * pr.s;
          ctx.beginPath(); ctx.moveTo(prPrev.sx, prPrev.sy); ctx.lineTo(pr.sx, pr.sy); ctx.stroke();
        }
      }

      // Role B: Pulsing 3D Advected Volumetric Reward Echo Waves
      if (layers.echo && echoPulse > 0.02 && cachedEchoGrid) {
        let maxE = 1e-6;
        for (let idx = 0; idx < 192; idx += 3) {
          const em = Math.hypot(cachedEchoGrid[idx], cachedEchoGrid[idx + 1], cachedEchoGrid[idx + 2]);
          if (em > maxE) maxE = em;
        }
        const eScale = 0.16 / Math.max(1e-5, maxE);
        ctx.lineWidth = 2.2;
        for (let ix = 0; ix < 4; ix++) {
          for (let iy = 0; iy < 4; iy++) {
            for (let iz = 0; iz < 4; iz++) {
              const x = (ix + 0.5) * 0.25, y = (iy + 0.5) * 0.25, z = (iz + 0.5) * 0.25;
              const base = ((ix * 4 + iy) * 4 + iz) * 3;
              const ex = cachedEchoGrid[base], ey = cachedEchoGrid[base + 1], ez = cachedEchoGrid[base + 2];
              const em = Math.hypot(ex, ey, ez);
              if (em < maxE * 0.08) continue;
              const p0 = project(x, y, z, w, h);
              const p1 = project(x + ex * eScale * echoPulse, y + ey * eScale * echoPulse, z + ez * eScale * echoPulse, w, h);
              const op = Math.min(0.95, echoPulse * (0.35 + 0.65 * (em / maxE)));
              ctx.strokeStyle = `rgba(244, 114, 182, ${op.toFixed(2)})`;
              ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
              ctx.fillStyle = `rgba(251, 191, 36, ${op.toFixed(2)})`;
              ctx.beginPath(); ctx.arc(p1.sx, p1.sy, 2.7 * p1.s, 0, Math.PI * 2); ctx.fill();
            }
          }
        }
      }

      // Depth-sort nodes (S, Mid, M) for clean 3D occlusion
      const items = [];
      if (layers.mid) {
        for (let i = 0; i < 192; i++) {
          const p = m.pos_tis[i];
          const val = f0.h[i] * (1 - alpha) + f1.h[i] * alpha;
          const pr = project(p[0], p[1], p[2], w, h);
          items.push({ kind: "mid", val, ...pr });
        }
      }
      if (layers.ports) {
        for (let s = 0; s < 16; s++) {
          const p = m.pos_s[s];
          const val = f0.obs[s] * (1 - alpha) + f1.obs[s] * alpha;
          const pr = project(p[0], p[1], p[2], w, h);
          items.push({ kind: "s", val, ...pr });
        }
        for (let a = 0; a < 4; a++) {
          const p = m.pos_tis[192 + a];
          const val = f0.pi[a] * (1 - alpha) + f1.pi[a] * alpha;
          const pr = project(p[0], p[1], p[2], w, h);
          items.push({ kind: "m", idx: a, val, chosen: f0.act === a, tgt: f0.tgt === a, rdy: f0.rdy === 1, hit: f0.hit === 1, ...pr });
        }
      }
      items.sort((a, b) => b.z - a.z);

      for (const it of items) {
        if (it.kind === "mid") {
          const mag = Math.min(1, Math.abs(it.val));
          const r = (2.1 + mag * 3.8) * it.s;
          ctx.fillStyle = it.val >= 0
            ? `rgba(251, 191, 36, ${(0.28 + 0.65 * mag).toFixed(2)})`
            : `rgba(96, 165, 250, ${(0.28 + 0.65 * mag).toFixed(2)})`;
          ctx.beginPath(); ctx.arc(it.sx, it.sy, r, 0, Math.PI * 2); ctx.fill();
        } else if (it.kind === "s") {
          const mag = Math.min(1, Math.abs(it.val));
          const r = (3.4 + mag * 3.2) * it.s;
          ctx.fillStyle = it.val > 0.05 ? "#34d399" : (it.val < -0.05 ? "#f87171" : "rgba(148,163,184,0.45)");
          ctx.beginPath(); ctx.arc(it.sx, it.sy, r, 0, Math.PI * 2); ctx.fill();
        } else {
          const r = (5.2 + it.val * 5.0) * it.s;
          ctx.fillStyle = it.chosen ? (it.rdy ? (it.hit ? "#34d399" : "#f87171") : "#38bdf8") : "rgba(148,163,184,0.55)";
          ctx.beginPath(); ctx.arc(it.sx, it.sy, r, 0, Math.PI * 2); ctx.fill();
          if (it.tgt && it.rdy) {
            ctx.strokeStyle = "#fbbf24";
            ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(it.sx, it.sy, r + 3.2, 0, Math.PI * 2); ctx.stroke();
          }
          ctx.fillStyle = isLight ? "#0f172a" : "#f8fafc";
          ctx.font = "700 11px sans-serif";
          ctx.fillText(`M${it.idx}`, it.sx + r + 3, it.sy + 4);
        }
      }

      // Live HUD & KPIs
      const phNames = m.world === "mirror_s_long"
        ? ["结构重访作答 READY"]
        : ["CUE1 (记忆线索)", "DIST (抗干扰等待)", "READY (CUE2 异或作答)"];
      const phLabel = m.world === "mirror_s_long" ? phNames[0] : phNames[f0.ph];
      document.getElementById("hudPhase").textContent = `阶段: ${phLabel}`;
      document.getElementById("hudTick").textContent = `tick ${f0.k}`;
      const resEl = document.getElementById("hudResult");
      if (f0.rdy) {
        resEl.textContent = f0.hit ? `命中 ✓ (M${f0.act})` : `未中 ✗ (选M${f0.act} 应M${f0.tgt})`;
        resEl.style.color = f0.hit ? cssVar("--good") : cssVar("--bad");
      } else {
        resEl.textContent = "等待 READY";
        resEl.style.color = cssVar("--muted");
      }

      document.getElementById("kpiCurl").textContent = (f0.curl * (1 - alpha) + f1.curl * alpha).toFixed(4);
      document.getElementById("kpiVn").textContent = (f0.vn * (1 - alpha) + f1.vn * alpha).toFixed(4);
      document.getElementById("kpiEcho").textContent = f0.ev.toFixed(5);
      document.getElementById("kpiDelta").textContent = `δ = ${f0.delta >= 0 ? "+" : ""}${f0.delta.toFixed(3)}`;

      const barsHtml = [0, 1, 2, 3].map((a) => {
        const pv = (f0.pi[a] * (1 - alpha) + f1.pi[a] * alpha) * 100;
        const col = f0.rdy && f0.tgt === a ? "var(--good)" : (f0.act === a ? "var(--primary)" : "var(--subtle)");
        const star = (f0.rdy && f0.tgt === a) ? " ★" : "";
        return `<div class="prob-row"><span class="mono" style="width:34px;">M${a}${star}</span><div class="prob-track"><div class="prob-fill" style="width:${pv.toFixed(1)}%;background:${col};"></div></div><span class="mono" style="width:44px;text-align:right;">${pv.toFixed(1)}%</span></div>`;
      }).join("");
      document.getElementById("motorBars").innerHTML = barsHtml;

      requestAnimationFrame(renderFrame);
    }

    // 2D Chart 1: Rolling Curves (Full vs Frozen vs No-Echo)
    function drawCurves() {
      const cv = document.getElementById("cvCurves");
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = cv.clientWidth, h = 150;
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const m = MODELS[curModelIdx];
      const padL = 36, padR = 12, padT = 18, padB = 22;
      const pw = w - padL - padR, ph = h - padT - padB;
      const fg = cssVar("--muted"), grid = cssVar("--border");

      ctx.strokeStyle = grid; ctx.lineWidth = 1;
      for (const yv of [0.25, 0.5, 0.75]) {
        const yy = padT + ph * (1 - yv);
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
        ctx.fillStyle = fg; ctx.font = "10px monospace";
        ctx.fillText((yv * 100).toFixed(0) + "%", 3, yy + 3);
      }

      const series = [
        { key: "full", col: cssVar("--good"), lbl: "Full 完整" },
        { key: "frozen", col: cssVar("--bad"), lbl: "Frozen 冻水" },
        { key: "no_echo", col: cssVar("--echo"), lbl: "No-Echo 关回波" },
      ];
      series.forEach((sr, idx) => {
        const arr = m.curves[sr.key];
        ctx.strokeStyle = sr.col; ctx.lineWidth = 2;
        ctx.beginPath();
        let started = false;
        arr.forEach((v, i) => {
          if (v === null) return;
          const x = padL + (i / (arr.length - 1)) * pw;
          const y = padT + (1 - Math.max(0, Math.min(1, v))) * ph;
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = sr.col; ctx.font = "600 11px sans-serif";
        ctx.fillText("● " + sr.lbl, padL + idx * 108, 12);
      });
    }

    // Section 2 Funnel
    const funnelEl = document.getElementById("funnelGrid");
    STATS.funnel.forEach((f) => {
      const div = document.createElement("div");
      div.className = "funnel-card";
      div.innerHTML = `
        <div style="font-weight:700;font-size:13px;">${f.stage}</div>
        <div class="bar-pair">
          <div style="display:flex;justify-content:space-between;"><span class="sub-muted">T2</span><span class="mono">${f.t2_txt}</span></div>
          <div class="bar-bg"><div class="bar-fg" style="width:${f.t2_pct}%;background:var(--subtle);"></div></div>
        </div>
        <div class="bar-pair">
          <div style="display:flex;justify-content:space-between;"><span style="color:var(--primary);font-weight:700;">T3</span><span class="mono" style="font-weight:700;">${f.t3_txt}</span></div>
          <div class="bar-bg"><div class="bar-fg" style="width:${f.t3_pct}%;background:var(--primary);"></div></div>
        </div>
        <div class="sub-muted" style="margin-top:6px;">${f.note}</div>
      `;
      funnelEl.appendChild(div);
    });

    // Ablation Bar Chart
    document.querySelectorAll(".abl-tab").forEach((b) => {
      b.addEventListener("click", () => {
        curAblTab = b.dataset.tab;
        document.querySelectorAll(".abl-tab").forEach((x) => x.classList.toggle("active", x === b));
        drawAblChart();
      });
    });

    function drawAblChart() {
      const cv = document.getElementById("cvAbl");
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = cv.clientWidth, h = 250;
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      let rows, keys, minD = -0.28, maxD = 0.04;
      if (curAblTab === "mirror_a") {
        rows = STATS.t3.filter((r) => r.world === "mirror_a");
        keys = [["frozen", "冻水", "--bad"], ["no_echo", "关回波", "--echo"], ["no_fwd", "关读出", "--primary"], ["zero_force", "关推水", "--warn"], ["omit_cue1", "删CUE1", "--good"]];
        document.getElementById("ablNote").textContent = "结论：mirror_a 的 s0/s2 打出全项目最强全链路因果掉分（frozen -26%/-23%, no_echo -17.5%/-22%），但 s1 走长边捷径失效。";
      } else if (curAblTab === "mirror_s_long") {
        rows = STATS.t3.filter((r) => r.world === "mirror_s_long");
        keys = [["frozen", "冻水", "--bad"], ["no_echo", "关回波", "--echo"], ["no_fwd", "关读出", "--primary"], ["zero_force", "关推水", "--warn"]];
        minD = -0.07; maxD = 0.03;
        document.getElementById("ablNote").textContent = "结论：s0/s2 对回波显著依赖（-2.4% / -4.5%），但总冻水均未显著——l_syn=2.68 让它走捷径也能拿 49%。";
      } else {
        rows = STATS.ep3;
        keys = [["frozen_1200", "冻水", "--bad"], ["no_echo_1200", "关回波", "--echo"], ["omit_cue1_1200", "删CUE1", "--warn"], ["omit_ctx_1200", "删CTX", "--good"]];
        minD = -0.10; maxD = 0.02;
        document.getElementById("ablNote").textContent = "结论：ep3_a4 5/5 稳定记住规则与线索（omit_ctx 2400步 -9.8%），但 5/5 流体指标全部 ≈ 0，说明不限 l_syn 就必走突触捷径。";
      }

      const padL = 48, padR = 16, padT = 24, padB = 34;
      const pw = w - padL - padR, ph = h - padT - padB;
      const zeroY = padT + (maxD / (maxD - minD)) * ph;

      ctx.strokeStyle = cssVar("--border-strong"); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, zeroY); ctx.lineTo(w - padR, zeroY); ctx.stroke();
      ctx.fillStyle = cssVar("--muted"); ctx.font = "10px monospace";
      ctx.fillText("0%", 10, zeroY + 3);
      ctx.fillText((minD * 100).toFixed(0) + "%", 6, padT + ph);

      // Legend
      keys.forEach((k, i) => {
        ctx.fillStyle = cssVar(k[2]); ctx.font = "600 11px sans-serif";
        ctx.fillText("■ " + k[1], padL + i * 74, 14);
      });

      const grpW = pw / rows.length;
      const barW = Math.min(18, (grpW * 0.72) / keys.length);
      rows.forEach((r, ri) => {
        const cx = padL + ri * grpW + grpW * 0.5;
        const startX = cx - (keys.length * barW) * 0.5;
        keys.forEach((k, ki) => {
          const val = r[k[0]] ?? 0;
          const yVal = padT + ((maxD - val) / (maxD - minD)) * ph;
          ctx.fillStyle = cssVar(k[2]);
          ctx.fillRect(startX + ki * barW, Math.min(zeroY, yVal), barW - 2, Math.max(1.5, Math.abs(yVal - zeroY)));
        });
        ctx.fillStyle = cssVar("--fg"); ctx.font = "600 11px monospace";
        ctx.fillText(r.label, cx - 18, h - 10);
      });
    }

    // Evolution curves
    const cvEvo = document.getElementById("cvEvo");
    cvEvo.addEventListener("mousemove", (e) => {
      const rect = cvEvo.getBoundingClientRect();
      evoHoverX = (e.clientX - rect.left) / rect.width;
      drawEvoChart();
    });
    cvEvo.addEventListener("mouseleave", () => { evoHoverX = null; drawEvoChart(); });

    function drawEvoChart() {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = cvEvo.clientWidth, h = 250;
      cvEvo.width = Math.round(w * dpr); cvEvo.height = Math.round(h * dpr);
      const ctx = cvEvo.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const padL = 42, padR = 16, padT = 26, padB = 26;
      const pw = w - padL - padR, ph = h - padT - padB;
      const cols = ["#34d399", "#f87171", "#38bdf8", "#fbbf24", "#c084fc", "#fb923c"];

      ctx.strokeStyle = cssVar("--border"); ctx.lineWidth = 1;
      for (const yv of [0.25, 0.35, 0.45, 0.55]) {
        const yy = padT + (1 - (yv - 0.2) / 0.4) * ph;
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
        ctx.fillStyle = cssVar("--muted"); ctx.font = "10px monospace";
        ctx.fillText((yv * 100).toFixed(0) + "%", 5, yy + 3);
      }

      STATS.t3_traces.forEach((tr, ti) => {
        ctx.strokeStyle = cols[ti % cols.length]; ctx.lineWidth = 2;
        ctx.beginPath();
        tr.points.forEach((pt, pi) => {
          const x = padL + ((pt.gen - 1) / 59) * pw;
          const y = padT + (1 - Math.max(0, Math.min(1, (pt.val - 0.2) / 0.4))) * ph;
          if (pi === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.fillStyle = cols[ti % cols.length]; ctx.font = "600 10.5px monospace";
        ctx.fillText(tr.label.replace("mirror_", ""), padL + ti * 86, 14);
      });

      if (evoHoverX !== null) {
        const px = Math.max(padL, Math.min(w - padR, evoHoverX * w));
        const genEst = Math.max(1, Math.min(60, Math.round(1 + ((px - padL) / pw) * 59)));
        ctx.strokeStyle = cssVar("--fg"); ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, h - padB); ctx.stroke();
        ctx.setLineDash([]);
        const summary = STATS.t3_traces.map((tr) => {
          let bestPt = tr.points[0];
          for (const pt of tr.points) if (Math.abs(pt.gen - genEst) < Math.abs(bestPt.gen - genEst)) bestPt = pt;
          return `${tr.label.replace("mirror_", "")}:${(bestPt.val * 100).toFixed(1)}%(curl=${bestPt.curl.toFixed(2)})`;
        }).join(" | ");
        document.getElementById("evoHover").textContent = `Gen ~${genEst}: ${summary}`;
      }
    }

    // Gene X-ray Matrix & Summary Table
    const gBtnsEl = document.getElementById("geneSeedBtns");
    STATS.t3_genes.forEach((g, idx) => {
      const b = document.createElement("button");
      b.className = "btn" + (idx === 0 ? " active" : "");
      b.textContent = g.label;
      b.addEventListener("click", () => {
        curGeneSeedIdx = idx;
        gBtnsEl.querySelectorAll(".btn").forEach((x, j) => x.classList.toggle("active", j === idx));
        renderGenes();
      });
      gBtnsEl.appendChild(b);
    });

    function renderGenes() {
      const g = STATS.t3_genes[curGeneSeedIdx];
      const names = STATS.gene_names;
      const gridEl = document.getElementById("geneGrid");
      gridEl.innerHTML = names.map((nm, idx) => {
        const raw = g.raw[idx];
        const decKey = nm.replace(/_raw$/, "");
        const decVal = g.decoded[decKey];
        const hitWall = Math.abs(raw) >= 11.85 || (decKey === "l_syn" && decVal >= 2.60) || (decKey === "d_ticks" && decVal >= 24);
        const pct = Math.max(2, Math.min(98, ((raw + 12) / 24) * 100));
        return `
          <div class="gene-cell ${hitWall ? "wall" : ""}">
            <div style="display:flex;justify-content:space-between;font-weight:700;">
              <span class="mono">${decKey}</span>
              <span class="mono" style="color:${hitWall ? "var(--bad)" : "var(--primary)"};">${decVal}</span>
            </div>
            <div class="gene-bar"><div class="gene-dot" style="left:${pct.toFixed(1)}%;background:${hitWall ? "var(--bad)" : "var(--primary)"};"></div></div>
            <div class="sub-muted mono">raw=${raw}${hitWall ? " ⚠贴墙/顶格" : ""}</div>
          </div>
        `;
      }).join("");
    }

    function renderTable() {
      const tbl = document.getElementById("summaryTable");
      const head = `<tr><th>模型 / 种子</th><th>val</th><th>盲测 late3</th><th>冻水 frozen</th><th>关回波 no_echo</th><th>关读出 no_fwd</th><th>删 CUE1</th><th>l_syn</th><th>D</th><th>curl_rms</th><th>撞墙数</th></tr>`;
      const body = STATS.t3.map((r) => `
        <tr>
          <td class="mono"><b>${r.world} s${r.seed}</b></td>
          <td>${(r.best_val * 100).toFixed(2)}%</td>
          <td><b>${(r.full_late3 * 100).toFixed(2)}%</b></td>
          <td style="color:${r.frozen_p < 0.05 ? "var(--good)" : "var(--muted)"};">${(r.frozen * 100).toFixed(2)}% (p=${r.frozen_p})</td>
          <td style="color:${r.no_echo_p < 0.05 ? "var(--good)" : "var(--muted)"};">${(r.no_echo * 100).toFixed(2)}% (p=${r.no_echo_p})</td>
          <td>${(r.no_fwd * 100).toFixed(2)}% (p=${r.no_fwd_p})</td>
          <td>${r.omit_cue1 === null ? "—" : (r.omit_cue1 * 100).toFixed(2) + "% (p=" + r.omit_cue1_p + ")"}</td>
          <td style="color:${r.lsyn >= 2.6 ? "var(--bad)" : "var(--fg)"};">${r.lsyn}</td>
          <td>${r.d_ticks}</td>
          <td>${r.curl_rms}</td>
          <td style="color:${r.raw_wall_cnt > 0 ? "var(--bad)" : "var(--good)"};">${r.raw_wall_cnt}/18</td>
        </tr>
      `).join("");
      tbl.innerHTML = head + body;
    }

    updateStaticPanel();
    drawCurves();
    drawAblChart();
    drawEvoChart();
    renderGenes();
    renderTable();
    window.addEventListener("resize", () => { drawCurves(); drawAblChart(); drawEvoChart(); });
    requestAnimationFrame(renderFrame);
  })();
  </script>
</body>
</html>
"""


def main() -> None:
    runs_dir = _LAB_DIR / "runs"
    flagships = [
        {
            "json_path": runs_dir / "t3_train_mirror_a_s0.json",
            "model_id": "mirror_a_s0",
            "title": "Mirror A · s0（全满贯冠军）",
            "badge": "全链路显著 ✓",
            "verdict": "唯一达成「真记忆 + 全流体显著 + 零撞墙」的全满贯样本：冻住流体跌 -25.95% (p=2e-6)，删第一线索跌 -2.92%！",
            "role_desc": "你可以看到明显的青色 3D 慢涡旋粒子流 + READY 拍紫红回波顺流打穿盒芯，M 壁概率条稳准锁向正确目标 ★。",
        },
        {
            "json_path": runs_dir / "t3_train_mirror_a_s2.json",
            "model_id": "mirror_a_s2",
            "title": "Mirror A · s2（双角色强流体）",
            "badge": "双角色显著 ✓",
            "verdict": "双角色流体最强：冻水跌 -23.04%、关回波跌 -22.03%、关前向读出跌 -6.59%，唯一没把 l_syn 顶满墙角（l_syn=1.40）。",
            "role_desc": "切开关「强突触连线」对照它和 s1，能直观看到局部涡旋是如何带着奖励回波逆传进中层神经元的。",
        },
        {
            "json_path": runs_dir / "t3_train_mirror_a_s1.json",
            "model_id": "mirror_a_s1",
            "title": "Mirror A · s1（反面对照：长边捷径）",
            "badge": "突触捷径 ✗",
            "verdict": "典型反面教材：虽然有极强涡度 curl=0.744，但 l_syn 顶死 2.68 且 D=3，冻住流体完全不显著（p=0.189）。",
            "role_desc": "打开「强突触连线」你会看到大量跨越整个盒子的直线连接——这正是我们要用 T3-Local（max_lsyn=0.15）掐掉的作弊旁路。",
        },
        {
            "json_path": runs_dir / "t3_train_mirror_s_long_s2.json",
            "model_id": "mirror_s_long_s2",
            "title": "Mirror S-Long · s2（翻倍救活）",
            "badge": "回波显著 ✓",
            "verdict": "从 T2 的 27% 直接拉升至 49.33%（dead_motor=0%），关掉奖励回波显著跌 -4.54% (p=6.1e-5)，但 l_syn=2.68 仍偏大。",
            "role_desc": "结构重访任务每拍都在做 READY 结算，回波频率极高；但 D 顶满 24 步且 l_syn 顶满 2.68，限制了进一步冲 60%。",
        },
    ]

    print("Replaying 4 flagship T3 champions on EVAL_WORLD_SEEDS[0] ...", flush=True)
    models = [_capture_flagship_rollout(**spec) for spec in flagships]
    stats = _collect_17_seed_stats()
    payload = {"models": models, "stats": stats}
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)

    out_path = _LAB_DIR / "t3_visualizer.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
