"""Merge evolved thetrybe T3 models into the V2-V7 MAC-NS unified 3D workbench.

Reads the baseline unified workbench HTML pages from `origin/thetrybe-t1`, runs
real PyTorch rollouts for the 6 formal T3 seeds across `mirror_a` and
`mirror_s_long` on the exact shared `world_seed=5201` 32-keyframe timeline,
packs Role A slow vortex + Role B reward echo fields into `mac_ns_flow_v2`,
updates the 4-tab navigation bar across all workbench pages, and writes the
offline workbench under `/Users/thetrybe/Desktop/agi/thetrybe_lab/workbench/`.
"""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parent
REPO_DIR = LAB_DIR.parent / "Artificial-General-Intelegence"
RUNS_DIR = LAB_DIR / "runs"
OUT_DIR = LAB_DIR / "workbench"
T3_VIZ_PATH = LAB_DIR / "t3_visualizer.html"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import t3_slow_vortex as t3  # noqa: E402

SOURCE_REF = "origin/thetrybe-t1"
SOURCE_PREFIX = "docs/evidence/mac-ns-fluid-v1"
NAV_LINK_2 = '<a href="flow_3d_unified.html" class="nav-link{active}">2. 统一 3D 流场 (V2–V7 + T3)</a>'
NAV_LINK_4 = '<a href="t3_diagnostics.html" class="nav-link{active}">4. T3 17种子体检与基因 X 光</a>'

T3_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "model_id": "T3_A0",
        "world_tag": "mirror_a",
        "seed": 0,
        "group": "T3_A",
        "json_path": RUNS_DIR / "t3_train_mirror_a_s0.json",
        "label": "T3_A_s0 (全满贯冠军★)",
        "short_label": "T3_A_s0 全满贯★",
        "diag_note": (
            "18D 双角色封闭盒全满贯冠军（20盲测 0.5098，0/18 撞墙）：冻住流体暴跌 -0.2595 (p=2e-6)、"
            "关奖励回波暴跌 -0.1752 (p=2e-6)、去前向流掉 -0.0491、屏蔽 Cue1 掉 -0.0291。"
            "角色 A 形成真 3D 慢涡旋记忆（curl=0.3832），角色 B 回波顺流穿透盒芯传回信度。"
        ),
    },
    {
        "model_id": "T3_A2",
        "world_tag": "mirror_a",
        "seed": 2,
        "group": "T3_A",
        "json_path": RUNS_DIR / "t3_train_mirror_a_s2.json",
        "label": "T3_A_s2 (双角色强流体)",
        "short_label": "T3_A_s2 双角色✓",
        "diag_note": (
            "双角色强流体耦合样本（20盲测 0.4803）：冻住流体掉 -0.2304 (p=2e-6)、关奖励回波掉 -0.2203 (p=2e-6)、"
            "去前向流掉 -0.0659 (p=4.9e-4)、去神经体力掉 -0.0276 (p=0.038)，三维涡量高达 curl=0.6763，"
            "说明 Role A + Role B 同时进入实时计算主链（仅 Cue1 短记忆偏弱）。"
        ),
    },
    {
        "model_id": "T3_A1",
        "world_tag": "mirror_a",
        "seed": 1,
        "group": "T3_A",
        "json_path": RUNS_DIR / "t3_train_mirror_a_s1.json",
        "label": "T3_A_s1 (突触捷径对照)",
        "short_label": "T3_A_s1 捷径对照",
        "diag_note": (
            "同任务走突触捷径的反面对照（20盲测 0.4741）：虽然流体也有强涡量（curl=0.7441），"
            "但 l_syn 拉满到上限 2.6801（仅 3 跳直连）并压低 c_v2u，"
            "冻住流体仅 -0.0226、关回波仅 -0.0006，证明大模型高长边下仍可能绕开流体。"
        ),
    },
    {
        "model_id": "T3_S2",
        "world_tag": "mirror_s_long",
        "seed": 2,
        "group": "T3_S",
        "json_path": RUNS_DIR / "t3_train_mirror_s_long_s2.json",
        "label": "T3_S_s2 (回波显著 49.3%★)",
        "short_label": "T3_S_s2 回波★",
        "diag_note": (
            "Mirror S-Long 上相对 T2（0.25~0.28）翻倍救活且死马达清零（20盲测 0.4933，dead_motor=0.000）："
            "关角色 B 奖励回波显著掉 -0.0454 (p=0.0045)，证明纯局部顺流回波能改善长任务；"
            "但当前 l_syn 撞墙 2.6801、D=24，正向读流尚未成主记忆通道（frz=-0.0132）。"
        ),
    },
    {
        "model_id": "T3_S0",
        "world_tag": "mirror_s_long",
        "seed": 0,
        "group": "T3_S",
        "json_path": RUNS_DIR / "t3_train_mirror_s_long_s0.json",
        "label": "T3_S_s0 (回波显著 48.5%)",
        "short_label": "T3_S_s0 回波✓",
        "diag_note": (
            "Mirror S-Long 回波显著样本（20盲测 0.4850，dead_motor=0.000）：关奖励回波掉 -0.0242 (p=0.0031)，"
            "去前向流 +0.0039、冻结 -0.0095，主力仍靠 l_syn=2.6801 的长突触链。"
        ),
    },
    {
        "model_id": "T3_S1",
        "world_tag": "mirror_s_long",
        "seed": 1,
        "group": "T3_S",
        "json_path": RUNS_DIR / "t3_train_mirror_s_long_s1.json",
        "label": "T3_S_s1 (突触主导 47.8%)",
        "short_label": "T3_S_s1 突触",
        "diag_note": (
            "Mirror S-Long 纯突触主导样本（20盲测 0.4777，dead_motor=0.000）：冻结 +0.0069、关回波 +0.0152，"
            "与 s0/s2 一起证明当前需要 T3-Local（K=8, max_lsyn=0.15）强制封死突触捷径。"
        ),
    },
]


def _finite(val: float, name: str = "") -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite scalar {name or 'value'}: {val}")
    return x


def _round_finite(val: float, digits: int = 5, name: str = "") -> float:
    return round(_finite(val, name), digits)


def quantize_sym_u8(arr: np.ndarray) -> tuple[bytes, float]:
    """Symmetric `[-scale, +scale] -> [1, 255]` uint8 quantization (`128` = zero)."""
    scale = _finite(float(np.abs(arr).max()), "sym_scale")
    if scale <= 1e-30:
        return bytes([128] * int(arr.size)), 0.0
    q = np.rint((arr / scale) * 127.0 + 128.0).clip(1.0, 255.0).astype(np.uint8)
    return q.tobytes(), scale


def quantize_range_u8(arr: np.ndarray) -> tuple[bytes, float, float]:
    """Affine `[mn, mx] -> [0, 255]` uint8 quantization."""
    mn = _finite(float(arr.min()), "range_min")
    mx = _finite(float(arr.max()), "range_max")
    span = mx - mn
    if span <= 1e-30:
        return bytes([0] * int(arr.size)), mn, mx
    q = np.rint(((arr - mn) / span) * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return q.tobytes(), mn, mx


def quantize_nonneg_u8(arr: np.ndarray) -> tuple[bytes, float]:
    """Non-negative `[0, scale] -> [0, 255]` uint8 quantization."""
    mx = _finite(float(np.maximum(arr, 0.0).max()), "nonneg_max")
    if mx <= 1e-30:
        return bytes([0] * int(arr.size)), 0.0
    q = np.rint((np.maximum(arr, 0.0) / mx) * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return q.tobytes(), mx


def quantize_unit_u8(arr: np.ndarray) -> bytes:
    """Unit-range `[0, 1] -> [0, 255]` uint8 quantization."""
    q = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return q.tobytes()


def _cell_center_8(
    gvx: torch.Tensor, gvy: torch.Tensor, gvz: torch.Tensor
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average staggered closed-box 8^3 MAC faces onto cell centers."""
    dev = gvx.device
    vx_pad = torch.cat([gvx, torch.zeros((1, 8, 8), dtype=gvx.dtype, device=dev)], dim=0)
    vy_pad = torch.cat([gvy, torch.zeros((8, 1, 8), dtype=gvy.dtype, device=dev)], dim=1)
    vz_pad = torch.cat([gvz, torch.zeros((8, 8, 1), dtype=gvz.dtype, device=dev)], dim=2)
    ux_c = (0.5 * (vx_pad[:-1] + vx_pad[1:])).detach().cpu().numpy().reshape(512)
    uy_c = (0.5 * (vy_pad[:, :-1] + vy_pad[:, 1:])).detach().cpu().numpy().reshape(512)
    uz_c = (0.5 * (vz_pad[:, :, :-1] + vz_pad[:, :, 1:])).detach().cpu().numpy().reshape(512)
    return ux_c, uy_c, uz_c


def _curl_max_box8(ux_c: np.ndarray, uy_c: np.ndarray, uz_c: np.ndarray) -> float:
    """Compute interior cell-centered vorticity magnitude peak matching `mac_ns_dashboard.py`."""
    u = ux_c.reshape(8, 8, 8)
    v = uy_c.reshape(8, 8, 8)
    w = uz_c.reshape(8, 8, 8)
    s = 4.0  # 0.5 * grid_n(=8)
    dw_dy = (w[1:-1, 2:, 1:-1] - w[1:-1, :-2, 1:-1]) * s
    dv_dz = (v[1:-1, 1:-1, 2:] - v[1:-1, 1:-1, :-2]) * s
    du_dz = (u[1:-1, 1:-1, 2:] - u[1:-1, 1:-1, :-2]) * s
    dw_dx = (w[2:, 1:-1, 1:-1] - w[:-2, 1:-1, 1:-1]) * s
    dv_dx = (v[2:, 1:-1, 1:-1] - v[:-2, 1:-1, 1:-1]) * s
    du_dy = (u[1:-1, 2:, 1:-1] - u[1:-1, :-2, 1:-1]) * s
    cx, cy, cz = dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy
    return _finite(float(np.sqrt(cx * cx + cy * cy + cz * cz).max()), "curl_max")


def _extract_t3_top_syn_edges(
    *,
    pos_tis: np.ndarray,
    pos_s: np.ndarray,
    syn_nb: np.ndarray,
    w_mat: np.ndarray,
    k_syn_hat: np.ndarray,
    top_k: int = 160,
) -> list[list[Any]]:
    """Extract top-K strongest effective directed synapses `[src, dst, g_norm, dx, dist, sign]`."""
    p_dim = int(pos_s.shape[0])
    pos_all = np.concatenate([pos_s, pos_tis], axis=0).astype(np.float64)
    d_vec = pos_tis[:, None, :] - pos_all[syn_nb]
    dist = np.sqrt((d_vec * d_vec).sum(axis=-1))
    g_eff = np.abs(w_mat.astype(np.float64)) * k_syn_hat.astype(np.float64)
    flat_g = g_eff.ravel()
    k_edge = min(int(top_k), int(flat_g.size))
    top_idx = np.argsort(flat_g)[-k_edge:][::-1]
    g_top_max = max(1e-12, float(flat_g[top_idx[0]]))
    n_syn = int(syn_nb.shape[1])
    edges: list[list[Any]] = []
    for idx_f in top_idx:
        ti = int(idx_f // n_syn)
        kk = int(idx_f % n_syn)
        edges.append(
            [
                int(syn_nb[ti, kk]),
                int(p_dim + ti),
                round(float(flat_g[idx_f]) / g_top_max, 3),
                round(float(d_vec[ti, kk, 0]), 3),
                round(float(dist[ti, kk]), 3),
                1 if float(w_mat[ti, kk]) >= 0.0 else -1,
            ]
        )
    return edges


def _read_git_evidence_file(relpath: str) -> str:
    """Read an evidence HTML file from `origin/thetrybe-t1` without mutating the repo."""
    return subprocess.check_output(
        ["git", "-C", str(REPO_DIR), "show", f"{SOURCE_REF}:{SOURCE_PREFIX}/{relpath}"]
    ).decode("utf-8")


def _extract_t3_model(
    spec: dict[str, Any],
    *,
    k_frames: list[int],
    world_seed: int,
    ref_pos_s: np.ndarray,
    ref_pos_mot: np.ndarray,
    ref_pos_mid: np.ndarray,
) -> dict[str, Any]:
    """Run one evolved T3 checkpoint on `world_seed` and pack `mac_ns_flow_v2` fields."""
    data = json.loads(spec["json_path"].read_text(encoding="utf-8"))
    cfg = data["config"]
    train = data["train"]
    ab = data["ablations"]

    device = torch.device("cpu")
    raw_g = torch.tensor(train["best_raw_genome"], dtype=torch.float32, device=device)[None, :]
    stream = t3.build_t1_stream(
        spec["world_tag"],
        [int(world_seed)],
        split="eval",
        era_len=1200,
        device=device,
    )
    sb, gb = t3.init_t3_batch(
        raw_genomes=raw_g,
        birth_seeds=stream.unit_seeds,
        n_mid=int(cfg.get("n_mid", 192)),
        k_syn=int(cfg.get("k_syn", 32)),
        max_d=int(cfg.get("max_d", 24)),
        max_lsyn=float(cfg.get("max_lsyn", 0.0)),
        device=device,
    )

    pos_tis_0 = gb["pos_tis"][0].detach().cpu().numpy()
    pos_s_0 = t3.default_sensory_coords(t3.PORT_DIM, 3, device=device).numpy()
    assert np.allclose(pos_s_0, ref_pos_s, atol=1e-6), f"S coord mismatch for {spec['model_id']}"
    assert np.allclose(pos_tis_0[192:], ref_pos_mot, atol=1e-6), f"M coord mismatch for {spec['model_id']}"
    assert np.allclose(pos_tis_0[:192], ref_pos_mid, atol=2e-4), f"Mid coord mismatch for {spec['model_id']}"

    k_set = set(k_frames)
    raw_chunks: list[bytes] = []
    frame_meta: list[dict[str, Any]] = []
    rdy_hist: list[int] = []
    hit_hist: list[int] = []

    echo_v_latest = np.zeros((512,), dtype=np.float32)
    echo_p_latest = np.zeros((512,), dtype=np.float32)
    last_delta = 0.0
    last_w = sb["W"][0].detach().cpu().numpy().copy()

    g_vmax = 0.0
    g_curl_max = 0.0
    g_pmin = float("inf")
    g_pmax = float("-inf")
    g_dp_max = 0.0
    g_dm_max = 0.0

    def _capture_frame(
        k_cur: int,
        *,
        gvx: torch.Tensor,
        gvy: torch.Tensor,
        gvz: torch.Tensor,
        gp: torch.Tensor,
        vel_t: torch.Tensor,
        h_t: torch.Tensor,
        w_t: torch.Tensor,
        vel_fb_t: torch.Tensor,
        dp_arr: np.ndarray,
        dm_arr: np.ndarray,
        act_val: int,
        hit_val: int,
        delta_val: float,
    ) -> None:
        nonlocal g_vmax, g_curl_max, g_pmin, g_pmax, g_dp_max, g_dm_max
        ux_c, uy_c, uz_c = _cell_center_8(gvx, gvy, gvz)
        p_np = gp.detach().cpu().numpy().reshape(512).astype(np.float32)
        h_mag = np.clip(np.abs(h_t.detach().cpu().numpy().reshape(196)), 0.0, 1.0)

        vmag_cell = _finite(float(np.sqrt(ux_c * ux_c + uy_c * uy_c + uz_c * uz_c).max()), "vmag_cell")
        g_vmax = max(g_vmax, vmag_cell)
        g_curl_max = max(g_curl_max, _curl_max_box8(ux_c, uy_c, uz_c))

        b_vx, s_vx = quantize_sym_u8(ux_c)
        b_vy, s_vy = quantize_sym_u8(uy_c)
        b_vz, s_vz = quantize_sym_u8(uz_c)
        b_p, p_min, p_max = quantize_range_u8(p_np)
        b_h = quantize_unit_u8(h_mag)
        b_dp, dp_max = quantize_nonneg_u8(dp_arr)
        b_dm, dm_max = quantize_nonneg_u8(dm_arr)

        g_pmin = min(g_pmin, p_min)
        g_pmax = max(g_pmax, p_max)
        g_dp_max = max(g_dp_max, dp_max)
        g_dm_max = max(g_dm_max, dm_max)

        chunk = b_vx + b_vy + b_vz + b_p + b_h + b_dp + b_dm
        raw_chunks.append(chunk)

        fd = t3.compute_box_flow_diagnostics(gvx[None], gvy[None], gvz[None], vel_t[None])
        vn = torch.sqrt((vel_t * vel_t).sum(dim=-1))
        vx_align = float((vel_t[:, 0] / vn.clamp_min(1e-8)).mean().item())
        transv = float(torch.sqrt(vel_t[:, 1] ** 2 + vel_t[:, 2] ** 2).mean().item())
        w_rms = float(torch.sqrt((w_t.to(torch.float64) ** 2).mean()).item())

        p3d = p_np.reshape(8, 8, 8)
        p_io_drop = _round_finite(float(p3d[0].mean() - p3d[-1].mean()), 5, "p_io_drop")
        era_cur = 0 if k_cur <= 1200 else (1 if k_cur <= 2400 else 2)

        acc_val: float | None = None
        if k_cur > 0 and rdy_hist:
            cm_w = sum(rdy_hist[-50:])
            ht_w = sum(hit_hist[-50:])
            acc_val = _round_finite(float(ht_w) / float(cm_w), 4, "acc") if cm_w > 0 else None

        fb_norm = torch.sqrt((vel_fb_t * vel_fb_t).sum(dim=-1))
        frame_meta.append(
            {
                "k": int(k_cur),
                "era": int(era_cur),
                "s_vx": float(f"{s_vx:.6g}"),
                "s_vy": float(f"{s_vy:.6g}"),
                "s_vz": float(f"{s_vz:.6g}"),
                "p_min": float(f"{p_min:.6g}"),
                "p_max": float(f"{p_max:.6g}"),
                "v_norm": round(fd["v_norm_mean"], 5),
                "vx_align": round(vx_align, 4),
                "transv": round(transv, 5),
                "vx_efrac": round(fd["vx_energy_frac"], 5),
                "spatial_div": round(fd["spatial_dir_diversity"], 5),
                "curl_rms": round(fd["curl_rms"], 5),
                "p_mean": round(float(p_np.mean()), 5),
                "p_abs_mean": round(float(np.abs(p_np).mean()), 5),
                "p_io_drop": p_io_drop,
                "div_rms": round(fd["div_rms"], 5),
                "W_rms": round(w_rms, 5),
                "acc": acc_val,
                "act": int(act_val),
                "hit": int(hit_val),
                "dp_max": float(f"{dp_max:.6g}"),
                "dm_max": float(f"{dm_max:.6g}"),
                "dp_sat": 0.0,
                "dm_sat": 0.0,
                "m_dye": round(float(fb_norm.mean().item()), 5),
                "m_std": round(float(fb_norm.std(unbiased=False).item()), 5),
                "u_bias": round(float(delta_val), 4),
            }
        )

    # Frame k=0 (birth zero state)
    _capture_frame(
        0,
        gvx=sb["grid_vx"][0],
        gvy=sb["grid_vy"][0],
        gvz=sb["grid_vz"][0],
        gp=sb["grid_p"][0],
        vel_t=sb["vel"][0],
        h_t=sb["h"][0],
        w_t=sb["W"][0],
        vel_fb_t=sb["vel_fb"][0],
        dp_arr=echo_v_latest,
        dm_arr=echo_p_latest,
        act_val=-1,
        hit_val=-1,
        delta_val=0.0,
    )

    def _on_step(k: int, info: dict[str, Any]) -> None:
        nonlocal echo_v_latest, echo_p_latest, last_delta, last_w
        rdy_i = int(bool(info["rdy"][0].item()))
        hit_i = int(bool(info["hit"][0].item())) if rdy_i else 0
        rdy_hist.append(rdy_i)
        hit_hist.append(hit_i)

        if info["vx_e"] is not None:
            ex, ey, ez = _cell_center_8(info["vx_e"][0], info["vy_e"][0], info["vz_e"][0])
            echo_v_latest = np.sqrt(ex * ex + ey * ey + ez * ez).astype(np.float32)
            echo_p_latest = np.abs(info["p_e"][0].detach().cpu().numpy().reshape(512)).astype(np.float32)
            last_delta = float(info["delta"][0].item())

        k_cur = int(k) + 1
        if k_cur == k_frames[-1]:
            last_w = info["W"][0].detach().cpu().numpy().copy()

        if k_cur in k_set:
            _capture_frame(
                k_cur,
                gvx=info["grid_vx"][0],
                gvy=info["grid_vy"][0],
                gvz=info["grid_vz"][0],
                gp=info["grid_p"][0],
                vel_t=info["vel"][0],
                h_t=info["h"][0],
                w_t=info["W"][0],
                vel_fb_t=info["vel_fb"][0],
                dp_arr=echo_v_latest,
                dm_arr=echo_p_latest,
                act_val=int(info["act"][0].item()),
                hit_val=hit_i if rdy_i else -1,
                delta_val=last_delta,
            )

    t3.run_t3_rollout(
        state=sb,
        geom=gb,
        stream=stream,
        k_start=0,
        k_end=int(k_frames[-1]),
        plastic=True,
        use_gumbel=True,
        gumbel_seed=12345,
        fluid_substeps=int(cfg.get("fluid_substeps", 1)),
        echo_steps=int(cfg.get("echo_steps", 2)),
        mid_glob_weight=float(cfg.get("mid_glob_weight", 0.0)),
        backend="pytorch",
        step_callback=_on_step,
    )

    assert len(raw_chunks) == len(k_frames), f"Expected {len(k_frames)} frames, got {len(raw_chunks)}"
    stride = len(raw_chunks[0])
    assert stride == 3268, f"Expected stride=3268, got {stride}"
    raw_bytes = b"".join(raw_chunks)

    # Normalize dp_sat / dm_sat onto [0, 1] for the sparkline echo curve
    dp_scale = max(g_dp_max, 1e-12)
    dm_scale = max(g_dm_max, 1e-12)
    for fm in frame_meta:
        fm["dp_sat"] = round(float(fm["dp_max"]) / dp_scale, 4)
        fm["dm_sat"] = round(float(fm["dm_max"]) / dm_scale, 4)

    syn_edges = _extract_t3_top_syn_edges(
        pos_tis=pos_tis_0,
        pos_s=pos_s_0,
        syn_nb=gb["syn_nb"][0].detach().cpu().numpy(),
        w_mat=last_w,
        k_syn_hat=gb["k_syn_hat"][0].detach().cpu().numpy(),
        top_k=160,
    )

    full_fd = ab["full"]["flow_diag"]
    late_frames = [fm for fm in frame_meta if fm["k"] >= 100]
    vx_efrac_m = round(float(full_fd.get("vx_energy_frac", np.mean([fm["vx_efrac"] for fm in late_frames]))), 4)
    sp_div_m = round(float(full_fd.get("spatial_dir_diversity", np.mean([fm["spatial_div"] for fm in late_frames]))), 4)
    curl_m = round(float(full_fd.get("curl_rms", np.mean([fm["curl_rms"] for fm in late_frames]))), 4)

    extra_abls: list[dict[str, Any]] = []
    for abl_key, abl_lbl in (
        ("no_echo", "关奖励回波 no_echo"),
        ("no_fwd_flow", "去前向流体 no_fwd"),
        ("omit_cue1", "屏蔽 Cue1"),
        ("no_plasticity", "无塑性 no_plast"),
        ("shuffled_reward", "打乱奖励 shuf_R"),
    ):
        if abl_key in ab and "delta_vs_full" in ab[abl_key]:
            extra_abls.append(
                {
                    "name": abl_lbl,
                    "delta": round(float(ab[abl_key]["delta_vs_full"]["diff_mean"]), 4),
                }
            )

    decoded_genome = {k: float(f"{float(v):.6g}") for k, v in train["decoded_genome"].items()}
    eval_12 = round(float(ab["full"]["late3_mean_acc"]["mean"]), 4)
    frz_delta = round(float(ab["frozen_fluid"]["delta_vs_full"]["diff_mean"]), 4)
    zf_delta = round(float(ab["zero_force"]["delta_vs_full"]["diff_mean"]), 4)

    model_obj: dict[str, Any] = {
        "id": spec["model_id"],
        "variant_id": "t3_dual_role_192",
        "version_group": "T3",
        "group": spec["group"],
        "seed": int(spec["seed"]),
        "label": spec["label"],
        "short_label": spec["short_label"],
        "boundary_mode": "closed_box",
        "forcing_mode": "closed_loop_neuron_body_force",
        "has_dye": True,
        "grid_n": 8,
        "n_mid": 192,
        "n_tis": 196,
        "world_tag": spec["world_tag"],
        "geom_id": "g1",
        "stride": stride,
        "eval_1200_late3": eval_12,
        "eval_2400_late3": None,
        "omit_sensory_acc": None,
        "frz_delta": frz_delta,
        "zf_delta": zf_delta,
        "extra_ablations": extra_abls,
        "dir_disp": 0.0,
        "vx_efrac": vx_efrac_m,
        "spatial_div": sp_div_m,
        "curl_rms": curl_m,
        "era_shift_01": 0.0,
        "diag_note": spec["diag_note"],
        "genome": decoded_genome,
        "global_v_max": float(f"{g_vmax:.6g}"),
        "global_curl_max": float(f"{g_curl_max:.6g}"),
        "global_p_min": float(f"{g_pmin:.6g}"),
        "global_p_max": float(f"{g_pmax:.6g}"),
        "global_dp_max": float(f"{g_dp_max:.6g}"),
        "global_dm_max": float(f"{g_dm_max:.6g}"),
        "syn_edges": syn_edges,
        "frames": frame_meta,
        "bin_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }
    print(
        f"  [{spec['model_id']} / {spec['world_tag']}] eval12={eval_12:.4f} frz={frz_delta:+.4f} "
        f"curl={curl_m:.4f} g_vmax={g_vmax:.4f} echo_max={g_dp_max:.6f}",
        flush=True,
    )
    return model_obj


def _update_nav_links(html: str, *, active_page: int) -> str:
    """Update the 4-tab navigation bar cleanly in an existing MAC-NS workbench page."""
    pattern = re.compile(r'<div class="nav-links">\s*.*?\s*</div>', re.S)
    m = pattern.search(html)
    if not m:
        raise ValueError("Could not find <div class=\"nav-links\"> block")
    new_nav = "\n".join(
        [
            '<div class="nav-links">',
            f'      <a href="convergence_curves.html" class="nav-link{" active" if active_page == 1 else ""}">1. V0–V2 收敛曲线</a>',
            f'      {NAV_LINK_2.format(active=" active" if active_page == 2 else "")}',
            f'      <a href="v6_convergence_depth.html" class="nav-link{" active" if active_page == 3 else ""}">3. V6 收敛与深度诊断</a>',
            f'      {NAV_LINK_4.format(active=" active" if active_page == 4 else "")}',
            '    </div>',
        ]
    )
    return html[: m.start()] + new_nav + html[m.end() :]


def _replace_once(src: str, target: str, replacement: str, label: str) -> str:
    """Replace an exact unique substring or raise immediately."""
    cnt = src.count(target)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence of [{label}], found {cnt}")
    return src.replace(target, replacement, 1)


def _patch_unified_html(html: str, payload: dict[str, Any]) -> str:
    """Inject merged payload and apply minimal surgical T3 + null-safe JS upgrades."""
    html = _update_nav_links(html, active_page=2)

    # 1. Add helper functions for null-safe eval score & T3 channel labeling
    helper_block = """      function primaryEvalScore(m) {
        if (!m) return null;
        if (m.eval_2400_late3 !== null && m.eval_2400_late3 !== undefined) return m.eval_2400_late3;
        return (m.eval_1200_late3 !== null && m.eval_1200_late3 !== undefined) ? m.eval_1200_late3 : null;
      }
      function primaryEvalTag(m) {
        if (m && m.eval_2400_late3 !== null && m.eval_2400_late3 !== undefined) return "2400";
        return "1200";
      }
      function isT3Model(m) {
        return Boolean(m && m.variant_id === "t3_dual_role_192");
      }
      function fmtEvalText(v) {
        return (v === null || v === undefined) ? "—" : v.toFixed(4);
      }
"""
    html = _replace_once(
        html,
        "      const defaultSingle = (META.default_model_id && MODELS[META.default_model_id]) ? META.default_model_id : MODEL_ORDER[0];\n"
        "      const defaultLeft = MODELS.V7_0 ? \"V7_0\" : (MODELS.V6_2 ? \"V6_2\" : (MODELS.V3_1 ? \"V3_1\" : MODEL_ORDER[0]));\n"
        "      const defaultRight = MODELS.V6_2 ? \"V6_2\" : (MODELS.V4_2 ? \"V4_2\" : (MODEL_ORDER[1] || MODEL_ORDER[0]));",
        helper_block
        + "      const defaultSingle = (META.default_model_id && MODELS[META.default_model_id]) ? META.default_model_id : MODEL_ORDER[0];\n"
        + "      const defaultLeft = MODELS.T3_A0 ? \"T3_A0\" : (MODELS.V7_0 ? \"V7_0\" : (MODELS.V6_2 ? \"V6_2\" : MODEL_ORDER[0]));\n"
        + "      const defaultRight = MODELS.T3_A1 ? \"T3_A1\" : (MODELS.V6_2 ? \"V6_2\" : (MODEL_ORDER[1] || MODEL_ORDER[0]));",
        "defaultLeft/Right helpers",
    )

    # 2. T3-aware scalar channel titles in getScalarStats
    html = _replace_once(
        html,
        '        if (state.scalarMode === "dp" && field.dp) {\n'
        '          if (field.isDelta) {\n'
        '            const lim = Math.max(Math.abs(field.deltaMeta.dpMin), Math.abs(field.deltaMeta.dpMax), 1e-12);\n'
        '            return { arr: field.dp, minV: -lim, maxV: lim, signed: true, mode: "dp", title: "Δ正染色 dp" };\n'
        '          }\n'
        '          const maxV = state.scaleMode === "global" ? (model.global_dp_max || field.meta.dp_max || 0) : (field.meta.dp_max || 0);\n'
        '          return { arr: field.dp, minV: 0, maxV, signed: false, mode: "dp", title: "正染色 dp" };\n'
        '        }\n'
        '        if (state.scalarMode === "dm" && field.dm) {\n'
        '          if (field.isDelta) {\n'
        '            const lim = Math.max(Math.abs(field.deltaMeta.dmMin), Math.abs(field.deltaMeta.dmMax), 1e-12);\n'
        '            return { arr: field.dm, minV: -lim, maxV: lim, signed: true, mode: "dm", title: "Δ负染色 dm" };\n'
        '          }\n'
        '          const maxV = state.scaleMode === "global" ? (model.global_dm_max || field.meta.dm_max || 0) : (field.meta.dm_max || 0);\n'
        '          return { arr: field.dm, minV: 0, maxV, signed: false, mode: "dm", title: "负染色 dm" };\n'
        '        }',
        '        if (state.scalarMode === "dp" && field.dp) {\n'
        '          const lblDp = isT3Model(model) ? "回波流速 |v_echo|" : "正染色 dp";\n'
        '          if (field.isDelta) {\n'
        '            const lim = Math.max(Math.abs(field.deltaMeta.dpMin), Math.abs(field.deltaMeta.dpMax), 1e-12);\n'
        '            return { arr: field.dp, minV: -lim, maxV: lim, signed: true, mode: "dp", title: `Δ${lblDp}` };\n'
        '          }\n'
        '          const maxV = state.scaleMode === "global" ? (model.global_dp_max || field.meta.dp_max || 0) : (field.meta.dp_max || 0);\n'
        '          return { arr: field.dp, minV: 0, maxV, signed: false, mode: "dp", title: lblDp };\n'
        '        }\n'
        '        if (state.scalarMode === "dm" && field.dm) {\n'
        '          const lblDm = isT3Model(model) ? "回波压力 |p_echo|" : "负染色 dm";\n'
        '          if (field.isDelta) {\n'
        '            const lim = Math.max(Math.abs(field.deltaMeta.dmMin), Math.abs(field.deltaMeta.dmMax), 1e-12);\n'
        '            return { arr: field.dm, minV: -lim, maxV: lim, signed: true, mode: "dm", title: `Δ${lblDm}` };\n'
        '          }\n'
        '          const maxV = state.scaleMode === "global" ? (model.global_dm_max || field.meta.dm_max || 0) : (field.meta.dm_max || 0);\n'
        '          return { arr: field.dm, minV: 0, maxV, signed: false, mode: "dm", title: lblDm };\n'
        '        }',
        "getScalarStats T3 labels",
    )

    # 3. Telemetry & badges null-safe + T3 labels
    html = _replace_once(
        html,
        '          const forceStr = m.variant_id === "v7_pure_768"\n'
        '            ? "纯不可压缩 NS + 虚空流 (14D)"\n'
        '            : (m.forcing_mode === "closed_loop_io_source_sink" ? "S/M 虚空源汇 (29D)" : (m.forcing_mode === "closed_loop_neuron_body_force" ? "闭环神经体力" : "开环感觉壁泵"));\n'
        '          document.getElementById("hdr-badge-topo").textContent = `${topoStr} · ${getGridN(m)}³/${getNMid(m)}N · ${m.world_tag || "mirror_s_long"} · ${forceStr}`;\n'
        '          document.getElementById("hdr-badge-score").textContent = `EVAL-1200: ${m.eval_1200_late3.toFixed(4)} · EVAL-2400: ${m.eval_2400_late3.toFixed(4)}`;',
        '          const forceStr = m.variant_id === "t3_dual_role_192"\n'
        '            ? "角色A慢涡旋 + 角色B奖励回波 (18D)"\n'
        '            : (m.variant_id === "v7_pure_768"\n'
        '              ? "纯不可压缩 NS + 虚空流 (14D)"\n'
        '              : (m.forcing_mode === "closed_loop_io_source_sink" ? "S/M 虚空源汇 (29D)" : (m.forcing_mode === "closed_loop_neuron_body_force" ? "闭环神经体力" : "开环感觉壁泵")));\n'
        '          document.getElementById("hdr-badge-topo").textContent = `${topoStr} · ${getGridN(m)}³/${getNMid(m)}N · ${m.world_tag || "mirror_s_long"} · ${forceStr}`;\n'
        '          document.getElementById("hdr-badge-score").textContent = isT3Model(m)\n'
        '            ? `EVAL-1200 (20盲测): ${fmtEvalText(m.eval_1200_late3)}`\n'
        '            : `EVAL-1200: ${fmtEvalText(m.eval_1200_late3)} · EVAL-2400: ${fmtEvalText(m.eval_2400_late3)}`;',
        "single header badge",
    )

    html = _replace_once(
        html,
        '          const dyeBox = document.getElementById("tel-dye-box");\n'
        '          dyeBox.classList.toggle("hidden", !m.has_dye);\n'
        '          if (m.has_dye) {\n'
        '            const dCards = [\n'
        '              ["正染色峰值 / 饱和", `${fmtNum(f.dp_max)} / ${fmtNum(f.dp_sat)}`],\n'
        '              ["负染色峰值 / 饱和", `${fmtNum(f.dm_max)} / ${fmtNum(f.dm_sat)}`],\n'
        '              ["m_dye ± 空间std", `${fmtNum(f.m_dye)} ± ${fmtNum(f.m_std)}`],\n'
        '              ["膜偏置均值 u_bias", fmtNum(f.u_bias)],\n'
        '            ];\n'
        '            document.getElementById("tel-dye-grid").innerHTML = dCards\n'
        '              .map(([k, v]) => `<div class="tel-cell"><div class="tel-k">${k}</div><div class="tel-v mono">${v}</div></div>`)\n'
        '              .join("");\n'
        '          }\n'
        '\n'
        '          document.getElementById("ind-title").textContent = `${m.label || m.id}`;\n'
        '          document.getElementById("ind-eval").textContent = `2400: ${m.eval_2400_late3.toFixed(4)}`;',
        '          const dyeBox = document.getElementById("tel-dye-box");\n'
        '          dyeBox.classList.toggle("hidden", !m.has_dye);\n'
        '          if (m.has_dye) {\n'
        '            const dyeTitle = dyeBox.querySelector(".ctrl-lbl");\n'
        '            if (dyeTitle) dyeTitle.textContent = isT3Model(m) ? "T3 角色B 奖励回波实时状态" : "Arm C 双染色通道实时状态";\n'
        '            const dCards = isT3Model(m) ? [\n'
        '              ["回波峰值流速 |v_echo|", `${fmtNum(f.dp_max)} (${(f.dp_sat * 100).toFixed(0)}%)`],\n'
        '              ["回波峰值压力 |p_echo|", `${fmtNum(f.dm_max)} (${(f.dm_sat * 100).toFixed(0)}%)`],\n'
        '              ["神经元回波均值 v_fb", `${fmtNum(f.m_dye)} ± ${fmtNum(f.m_std)}`],\n'
        '              ["最新奖惩误差 δ", fmtNum(f.u_bias)],\n'
        '            ] : [\n'
        '              ["正染色峰值 / 饱和", `${fmtNum(f.dp_max)} / ${fmtNum(f.dp_sat)}`],\n'
        '              ["负染色峰值 / 饱和", `${fmtNum(f.dm_max)} / ${fmtNum(f.dm_sat)}`],\n'
        '              ["m_dye ± 空间std", `${fmtNum(f.m_dye)} ± ${fmtNum(f.m_std)}`],\n'
        '              ["膜偏置均值 u_bias", fmtNum(f.u_bias)],\n'
        '            ];\n'
        '            document.getElementById("tel-dye-grid").innerHTML = dCards\n'
        '              .map(([k, v]) => `<div class="tel-cell"><div class="tel-k">${k}</div><div class="tel-v mono">${v}</div></div>`)\n'
        '              .join("");\n'
        '          }\n'
        '\n'
        '          document.getElementById("ind-title").textContent = `${m.label || m.id}`;\n'
        '          document.getElementById("ind-eval").textContent = `${primaryEvalTag(m)}: ${fmtEvalText(primaryEvalScore(m))}`;',
        "tel-dye-box and ind-eval",
    )

    html = _replace_once(
        html,
        '          document.getElementById("spark-dye-tag").classList.toggle("hidden", !m.has_dye);',
        '          const spTag = document.getElementById("spark-dye-tag");\n'
        '          spTag.classList.toggle("hidden", !m.has_dye);\n'
        '          if (m.has_dye) spTag.innerHTML = `<span class="leg-dot" style="background:var(--c2)"></span>${isT3Model(m) ? "角色B回波" : "dp_sat"}`;',
        "single spark-dye-tag",
    )

    html = _replace_once(
        html,
        '          document.getElementById("hdr-badge-score").textContent = `${lblA}: ${A.m.eval_2400_late3.toFixed(4)} vs ${lblB}: ${B.m.eval_2400_late3.toFixed(4)}`;',
        '          document.getElementById("hdr-badge-score").textContent = `${lblA}: ${fmtEvalText(primaryEvalScore(A.m))} vs ${lblB}: ${fmtEvalText(primaryEvalScore(B.m))}`;',
        "split header score",
    )

    html = _replace_once(
        html,
        '            ["EVAL-2400", A.m.eval_2400_late3, B.m.eval_2400_late3, true],',
        '            ["盲测主分 (1200/2400)", primaryEvalScore(A.m), primaryEvalScore(B.m), true],',
        "split table score",
    )

    html = _replace_once(
        html,
        '          document.getElementById("split-note-title-a").textContent = `左: ${A.m.label || state.leftId} (${bA})`;\n'
        '          document.getElementById("split-eval-a").textContent = `2400 = ${A.m.eval_2400_late3.toFixed(4)}`;\n'
        '          document.getElementById("split-note-a").textContent = A.m.diag_note || "—";\n'
        '          document.getElementById("split-note-title-b").textContent = `右: ${B.m.label || state.rightId} (${bB})`;\n'
        '          document.getElementById("split-eval-b").textContent = `2400 = ${B.m.eval_2400_late3.toFixed(4)}`;\n'
        '          document.getElementById("split-note-b").textContent = B.m.diag_note || "—";\n'
        '\n'
        '          document.getElementById("spark-dye-tag").classList.toggle("hidden", !B.m.has_dye);',
        '          document.getElementById("split-note-title-a").textContent = `左: ${A.m.label || state.leftId} (${bA})`;\n'
        '          document.getElementById("split-eval-a").textContent = `${primaryEvalTag(A.m)} = ${fmtEvalText(primaryEvalScore(A.m))}`;\n'
        '          document.getElementById("split-note-a").textContent = A.m.diag_note || "—";\n'
        '          document.getElementById("split-note-title-b").textContent = `右: ${B.m.label || state.rightId} (${bB})`;\n'
        '          document.getElementById("split-eval-b").textContent = `${primaryEvalTag(B.m)} = ${fmtEvalText(primaryEvalScore(B.m))}`;\n'
        '          document.getElementById("split-note-b").textContent = B.m.diag_note || "—";\n'
        '\n'
        '          const spTagB = document.getElementById("spark-dye-tag");\n'
        '          spTagB.classList.toggle("hidden", !B.m.has_dye);\n'
        '          if (B.m.has_dye) spTagB.innerHTML = `<span class="leg-dot" style="background:var(--c2)"></span>${isT3Model(B.m) ? "角色B回波" : "dp_sat"}`;',
        "split notes and spark-dye-tag",
    )

    # 4. Dynamic dp / dm button labels in syncButtons()
    html = _replace_once(
        html,
        '        const activeDye = state.compareMode\n'
        '          ? (MODELS[state.leftId].has_dye || MODELS[state.rightId].has_dye)\n'
        '          : MODELS[state.modelId].has_dye;\n'
        '        document.querySelectorAll(".scalar-btn").forEach((b) => {\n'
        '          const isDye = b.dataset.scalar === "dp" || b.dataset.scalar === "dm";\n'
        '          b.disabled = isDye && !activeDye;\n'
        '          b.classList.toggle("btn-active", b.dataset.scalar === state.scalarMode);\n'
        '        });',
        '        const curA = MODELS[state.compareMode ? state.leftId : state.modelId];\n'
        '        const curB = state.compareMode ? MODELS[state.rightId] : null;\n'
        '        const activeDye = curA.has_dye || Boolean(curB && curB.has_dye);\n'
        '        const activeT3 = isT3Model(curA) || isT3Model(curB);\n'
        '        document.querySelectorAll(".scalar-btn").forEach((b) => {\n'
        '          const isDye = b.dataset.scalar === "dp" || b.dataset.scalar === "dm";\n'
        '          if (b.dataset.scalar === "dp") b.textContent = activeT3 ? "回波流速 |v_echo|" : "正染色 dp";\n'
        '          if (b.dataset.scalar === "dm") b.textContent = activeT3 ? "回波压力 |p_echo|" : "负染色 dm";\n'
        '          b.disabled = isDye && !activeDye;\n'
        '          b.classList.toggle("btn-active", b.dataset.scalar === state.scalarMode);\n'
        '        });',
        "syncButtons scalar labels",
    )

    # 5. Update page title & embedded payload JSON
    title_raw = str(payload["meta"]["title"])
    title_esc = title_raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = re.sub(r"<title>.*?</title>", f"<title>{title_esc}</title>", html, count=1, flags=re.S)
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = re.sub(
        r'<script id="flow3d-data" type="application/json">.*?</script>',
        lambda _: f'<script id="flow3d-data" type="application/json">{payload_json}</script>',
        html,
        count=1,
        flags=re.S,
    )
    return html


def _build_t3_diagnostics_page(raw_t3_html: str) -> str:
    """Attach the unified 4-tab MAC-NS topbar onto `t3_visualizer.html`."""
    nav_css = """    .macns-nav-links {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 4px;
    }
    .macns-nav-link {
      font-size: 12px;
      font-weight: 500;
      padding: 5px 10px;
      border-radius: 7px;
      text-decoration: none;
      color: var(--muted);
      transition: all 0.14s ease;
    }
    .macns-nav-link:hover {
      color: var(--fg);
      background: rgba(148, 163, 184, 0.12);
    }
    .macns-nav-link.active {
      background: var(--primary);
      color: #06131f;
      font-weight: 600;
    }
"""
    html = _replace_once(
        raw_t3_html,
        "    .topbar {",
        nav_css + "    .topbar {",
        "t3_diagnostics nav css",
    )
    old_nav = (
        '    <div class="nav-actions">\n'
        '      <a class="btn" href="#sec3d">3D 流体剧场</a>\n'
        '      <a class="btn" href="#secBench">17 种子体检</a>\n'
        '      <a class="btn" href="#secGenes">基因撞墙 X 光 &amp; T3-Local</a>\n'
        '      <button id="themeBtn" class="btn">切换明/暗主题</button>\n'
        '    </div>'
    )
    new_nav = (
        '    <div class="macns-nav-links">\n'
        '      <a href="convergence_curves.html" class="macns-nav-link">1. V0–V2 收敛曲线</a>\n'
        '      <a href="flow_3d_unified.html" class="macns-nav-link">2. 统一 3D 流场 (V2–V7 + T3)</a>\n'
        '      <a href="v6_convergence_depth.html" class="macns-nav-link">3. V6 收敛与深度诊断</a>\n'
        '      <a href="t3_diagnostics.html" class="macns-nav-link active">4. T3 17种子体检与基因 X 光</a>\n'
        '    </div>\n'
        '    <div class="nav-actions">\n'
        '      <a class="btn" href="#sec3d">3D 流体剧场</a>\n'
        '      <a class="btn" href="#secBench">17 种子体检</a>\n'
        '      <a class="btn" href="#secGenes">基因撞墙 X 光 &amp; T3-Local</a>\n'
        '      <button id="themeBtn" class="btn">切换明/暗主题</button>\n'
        '    </div>'
    )
    return _replace_once(html, old_nav, new_nav, "t3_diagnostics topbar nav")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Reading baseline V2-V7 unified workbench from origin/thetrybe-t1...", flush=True)
    flow_html = _read_git_evidence_file("flow_3d_unified.html")
    conv_html = _read_git_evidence_file("convergence_curves.html")
    v6_html = _read_git_evidence_file("v6_convergence_depth.html")

    m = re.search(r'<script id="flow3d-data" type="application/json">(.*?)</script>', flow_html, re.S)
    if not m:
        raise ValueError("Missing flow3d-data JSON block in baseline flow_3d_unified.html")
    payload = json.loads(m.group(1).replace("<\\/", "</"))

    meta = payload["meta"]
    k_frames = [int(k) for k in meta["k_frames"]]
    world_seed = int(meta["world_seed"])
    ref_pos_s = np.asarray(payload["world"]["pos_s"], dtype=np.float32)
    ref_pos_mot = np.asarray(payload["world"]["pos_mot"], dtype=np.float32)
    ref_pos_mid = np.asarray(payload["geoms"]["g1"], dtype=np.float32)

    print(f"2. Extracting {len(T3_MODEL_SPECS)} formal T3 models at world_seed={world_seed} ({len(k_frames)} frames)...", flush=True)
    t3_models: dict[str, dict[str, Any]] = {}
    t3_ids: list[str] = []
    for spec in T3_MODEL_SPECS:
        mod = _extract_t3_model(
            spec,
            k_frames=k_frames,
            world_seed=world_seed,
            ref_pos_s=ref_pos_s,
            ref_pos_mot=ref_pos_mot,
            ref_pos_mid=ref_pos_mid,
        )
        t3_models[spec["model_id"]] = mod
        t3_ids.append(spec["model_id"])

    t3_groups = [
        {
            "id": "T3_A",
            "label": "T3 Mirror A (双角色封闭盒)",
            "desc": "18D 零暗自激 + 角色A慢涡旋记忆 + 角色B顺流奖励回波（s0 全满贯 50.98% / frz -25.95% / 0 撞墙）",
        },
        {
            "id": "T3_S",
            "label": "T3 Mirror S (双角色封闭盒)",
            "desc": "18D 双角色封闭盒在 Mirror S-Long 相对 T2 翻倍救活（47.8%~49.3%，dead_motor=0.0%，s0/s2 回波显著）",
        },
    ]

    meta["groups"] = t3_groups + list(meta["groups"])
    meta["model_order"] = t3_ids + list(meta["model_order"])
    meta["default_model_id"] = "T3_A0"
    meta["title"] = "MAC Navier-Stokes V2–V7 + thetrybe T3 统一 3D 流场对比浏览器"
    meta["subtitle"] = (
        "统一覆盖 T3 (双角色慢涡旋 + 奖励回波) · V7 (16³ 纯 NS 14D) · V6 (虚空源汇 8³/16³) · "
        "V4 (封闭盒) · V3 (周期) · V2 (Arm A/B/C)，支持单屏探索与同轴双屏实时对照"
    )
    payload["models"] = {**t3_models, **payload["models"]}

    assert len(payload["models"]) == 29, f"Expected 29 models, got {len(payload['models'])}"
    assert payload["models"]["T3_A0"]["curl_rms"] > 0.0
    assert payload["models"]["T3_A0"]["global_dp_max"] > 0.0
    for mid, mo in payload["models"].items():
        raw_decoded = base64.b64decode(mo["bin_b64"])
        assert len(raw_decoded) == len(k_frames) * int(mo["stride"]), f"Byte length mismatch for {mid}"

    print("3. Rendering 4-page workbench HTML bundle...", flush=True)
    unified_out = _patch_unified_html(flow_html, payload)
    conv_out = _update_nav_links(conv_html, active_page=1)
    v6_out = _update_nav_links(v6_html, active_page=3)
    t3_diag_out = _build_t3_diagnostics_page(T3_VIZ_PATH.read_text(encoding="utf-8"))

    (OUT_DIR / "flow_3d_unified.html").write_text(unified_out, encoding="utf-8")
    (OUT_DIR / "convergence_curves.html").write_text(conv_out, encoding="utf-8")
    (OUT_DIR / "v6_convergence_depth.html").write_text(v6_out, encoding="utf-8")
    (OUT_DIR / "t3_diagnostics.html").write_text(t3_diag_out, encoding="utf-8")

    for name in ("flow_3d_unified.html", "convergence_curves.html", "v6_convergence_depth.html", "t3_diagnostics.html"):
        p = OUT_DIR / name
        print(f"  wrote {p} ({p.stat().st_size:,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
