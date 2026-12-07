"""Unified 3D MAC Navier-Stokes trajectory extractor and interactive HTML dashboard generator.

Works exclusively through :mod:`experiments.genomic_agent.mac_ns_interface` so V2 (Arms A/B/C),
V3 (closed-loop neuron body force), V4 (6-walled closed box), and any future registered variants
share one version-agnostic extraction pipeline and one data-driven 3D HTML viewer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import base64
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent.mac_ns_interface import (
    get_mac_ns_variant,
)

DEFAULT_K_FRAMES: tuple[int, ...] = (
    0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 60, 100, 101, 102, 103,
    300, 600, 1199, 1200, 1201, 1204, 1210, 1250, 1800, 2399, 2400, 2401, 2404, 2420, 3000, 3600,
)

GROUP_CATALOG: dict[str, dict[str, str]] = {
    "V4": {
        "id": "V4",
        "label": "V4 六壁封闭盒",
        "desc": "25D 闭环神经体力 + 六壁刚性边界 [0,1]^3（无 Y/Z 环面传送）",
    },
    "V3": {
        "id": "V3",
        "label": "V3 闭环周期",
        "desc": "25D 闭环神经体力 + Y/Z 周期环面边界（移除感觉壁泵压）",
    },
    "V2_C": {
        "id": "V2_C",
        "label": "V2 Arm C (双染色)",
        "desc": "36D 开环感觉壁泵压 + 正/负染色（dp/dm）平流与可塑性门控",
    },
    "V2_B": {
        "id": "V2_B",
        "label": "V2 Arm B (带符号)",
        "desc": "24D 开环感觉壁泵压 + 带符号激励基因 c_sgn",
    },
    "V2_A": {
        "id": "V2_A",
        "label": "V2 Arm A (开环基准)",
        "desc": "23D 开环感觉壁绝对值泵压对照基线",
    },
}


@dataclass(frozen=True)
class ModelTrajectorySpec:
    """Declarative specification for extracting one evolved checkpoint into a 3D HTML dashboard."""

    model_id: str
    variant_id: str
    seed: int
    group: str
    label: str
    short_label: str
    ckpt_path: Path
    results_json_path: Path
    diag_note: str


def _finite(val: float, name: str = "") -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value for {name or 'metric'}: {val}")
    return x


def _round_finite(val: float, digits: int = 5, name: str = "") -> float:
    return round(_finite(val, name), digits)


def quantize_sym_u8(arr: np.ndarray) -> tuple[bytes, float]:
    """Symmetric ``[-scale, +scale] -> [1, 255]`` uint8 quantization (``128`` = exact zero)."""
    scale = _finite(float(np.abs(arr).max()), "sym_scale")
    if scale <= 1e-30:
        return np.full(arr.shape, 128, dtype=np.uint8).tobytes(), 0.0
    q = np.rint(np.clip(arr / scale, -1.0, 1.0) * 127.0).astype(np.int32) + 128
    q = np.clip(q, 1, 255).astype(np.uint8)
    return q.tobytes(), scale


def quantize_range_u8(arr: np.ndarray) -> tuple[bytes, float, float]:
    """Min-max ``[vmin, vmax] -> [0, 255]`` uint8 quantization."""
    vmin = _finite(float(arr.min()), "range_min")
    vmax = _finite(float(arr.max()), "range_max")
    span = vmax - vmin
    if span <= 1e-30:
        return np.zeros(arr.shape, dtype=np.uint8).tobytes(), vmin, vmax
    q = np.rint(np.clip((arr - vmin) / span, 0.0, 1.0) * 255.0).astype(np.uint8)
    return q.tobytes(), vmin, vmax


def quantize_nonneg_u8(arr: np.ndarray) -> tuple[bytes, float]:
    """Non-negative ``[0, vmax] -> [0, 255]`` uint8 quantization."""
    vmax = _finite(float(max(0.0, float(arr.max()))), "nonneg_max")
    if vmax <= 1e-30:
        return np.zeros(arr.shape, dtype=np.uint8).tobytes(), 0.0
    q = np.rint(np.clip(arr / vmax, 0.0, 1.0) * 255.0).astype(np.uint8)
    return q.tobytes(), vmax


def quantize_unit_u8(arr: np.ndarray) -> bytes:
    """Unit-interval ``[0, 1] -> [0, 255]`` uint8 quantization."""
    return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8).tobytes()


def default_mac_ns_specs(repo_root: Path | str, preset: str = "all") -> tuple[list[ModelTrajectorySpec], str]:
    """Return curated :class:`ModelTrajectorySpec` list and default active ``model_id`` for a preset."""
    root = Path(repo_root)
    ev_dir = root / "docs" / "evidence" / "mac-ns-fluid-v1"
    data_dir = root / "data" / "mac-ns-fluid"

    def _mk(
        model_id: str,
        variant_id: str,
        seed: int,
        group: str,
        label: str,
        short_label: str,
        diag_note: str,
    ) -> ModelTrajectorySpec:
        adapter = get_mac_ns_variant(variant_id)
        return ModelTrajectorySpec(
            model_id=model_id,
            variant_id=variant_id,
            seed=seed,
            group=group,
            label=label,
            short_label=short_label,
            ckpt_path=data_dir / adapter.spec.default_ckpt_dir_relpath / adapter.spec.default_ckpt_pattern.format(seed=seed),
            results_json_path=ev_dir / adapter.spec.default_results_relpath,
            diag_note=diag_note,
        )

    catalog: dict[str, ModelTrajectorySpec] = {
        "V4_2": _mk(
            "V4_2", "v4_box", 2, "V4",
            "V4_s2 (封闭盒真涡旋)", "V4_s2 涡旋",
            "唯一自发涌现真实 3D 封闭盒涡旋的个体（curl=0.2568, spatial_div=0.9591, vx_E=21.1%）；但演化把流场耦合权 beta_flow_pl 压低到 0.2964 躲避壁面回弹，冻结流场仅掉 -0.0074（p=0.256）。",
        ),
        "V4_1": _mk(
            "V4_1", "v4_box", 1, "V4",
            "V4_s1 (封闭盒 x-喷流)", "V4_s1 喷流",
            "V4 中唯一真正依赖封闭盒流场干活的种子（冻结流场暴跌 -0.2198, p=2e-6; EVAL-1200=0.4628）；但空间方向散度坍缩至 0.0675（一维 x-喷流），并演化出高 nu=1.0、v_sat_pl=2.53e9 抹平流速调节。",
        ),
        "V4_0": _mk(
            "V4_0", "v4_box", 0, "V4",
            "V4_s0 (封闭盒旁路)", "V4_s0 旁路",
            "通过将流场耦合 beta_flow_pl 降至 0.0940 完全绕过封闭盒流场的逃逸个体；冻结流场几乎不掉分（+0.0047, p=0.394），靠纯突触可塑性维持在 0.4343 / 0.4668。",
        ),
        "V3_1": _mk(
            "V3_1", "v3_neuforce", 1, "V3",
            "V3_s1 (闭环冠军★)", "V3_s1 冠军★",
            "闭环神经体力冠军（EVAL-1200=0.5613, 死机率 0%）。演化出 c_f=(+3.62, -7.77)、v_sat=0、强横流与强跨试次换向（dir_disp=0.9756）；冻结流场暴跌 -0.3259（p=2e-6），流场真正承接路由计算。",
        ),
        "V3_2": _mk(
            "V3_2", "v3_neuforce", 2, "V3",
            "V3_s2 (闭环强涡旋)", "V3_s2 涡旋",
            "闭环神经体力强涡旋（EVAL-2400=0.5410, c_s=61.3, mu_visc=0.69）。具备极高跨通道对比度（0.9246）与活跃 3D 压力涡旋瓣，冻结流场掉分 -0.2170（p=2e-6）。",
        ),
        "V3_0": _mk(
            "V3_0", "v3_neuforce", 0, "V3",
            "V3_s0 (闭环高粘性)", "V3_s0 高粘",
            "闭环神经体力高粘性个体（c_f=(+2.76, -3.15), mu_visc=8.06e8）。高粘性使速度在空间高度匀化，但整体风向仍随试次重构（dir_disp=0.9417），冻结流场直接跌回随机（-0.2524, p=2e-6）。",
        ),
        "C_2": _mk(
            "C_2", "v2_arm_c", 2, "V2_C",
            "C_s2 (V2 总冠军★)", "C_s2 冠军★",
            "V2 总冠军（EVAL-2400=0.6268）。gamma_dp=8e-6 导致正染色无衰减全盒平坦累积，实际退化为全局静态偏置 u_bias=+10.34（m_std=0.0000；去染色掉分 -0.1246，冻结速度场 +0.0012）。",
        ),
        "C_0": _mk(
            "C_0", "v2_arm_c", 0, "V2_C",
            "C_s0 (染色空间异质)", "C_s0 异质",
            "Arm C 唯一保持染色空间异质性的个体（gamma_dp=0.4063, m_std=0.2262）：dm 随深度指数衰减；但消融显示去掉全部染色反而 +0.0140，染色并未提供正收益。",
        ),
        "C_1": _mk(
            "C_1", "v2_arm_c", 1, "V2_C",
            "C_s1 (负染色饱和平流)", "C_s1 饱和",
            "负染色高注入立刻饱和（c_in_dm=1.33e5, dm_sat≈1.0, m_std=0.0000），流场与染色在 k=1→100 经历较长预热斜坡后收敛至 EVAL-2400=0.5907。",
        ),
        "B_0": _mk(
            "B_0", "v2_arm_b", 0, "V2_B",
            "B_s0 (开环带符号)", "B_s0",
            "Arm B（24D 开环带符号激发，EVAL-1200=0.5514, 2400=0.5807）。几乎无跨试次流向重塑（dir_disp=0.0031），冻结流场（+0.0007）或清零 c_sgn（+0.0131）均无显着掉分。",
        ),
        "B_1": _mk(
            "B_1", "v2_arm_b", 1, "V2_B",
            "B_s1 (开环带符号)", "B_s1",
            "Arm B seed 1（EVAL-1200=0.5438, 2400=0.5873）。保留极弱试次波动（dir_disp=0.0435），但冻结流场（+0.0026）与关闭 c_sgn（+0.0087）均不造成性能衰退。",
        ),
        "B_2": _mk(
            "B_2", "v2_arm_b", 2, "V2_B",
            "B_s2 (开环无界漂移)", "B_s2",
            "Arm B seed 2（EVAL-1200=0.5421, 2400=0.5856）。演化出极端物理标度但流向恒定（dir_disp=0.0022），冻结流场变化 +0.0029（p=0.574）。",
        ),
        "A_0": _mk(
            "A_0", "v2_arm_a", 0, "V2_A",
            "A_s0 (开环基准)", "A_s0 基准",
            "开环绝对值对照基线（仅感知壁压力泵）。盲测稳在 0.5637 / 0.5830，但跨试次风向一成不变（dir_disp=0.0114），冻结流场后性能零下降（-0.0073, p=0.413）。",
        ),
        "A_1": _mk(
            "A_1", "v2_arm_a", 1, "V2_A",
            "A_s1 (开环稳态)", "A_s1",
            "Arm A seed 1（EVAL-1200=0.5332, 2400=0.5457）。低方差稳态开环管道流（dir_disp=0.0024），冻结流场变化 +0.0107。",
        ),
        "A_2": _mk(
            "A_2", "v2_arm_a", 2, "V2_A",
            "A_s2 (开环强流)", "A_s2",
            "Arm A seed 2（EVAL-1200=0.5559, 2400=0.5881）。高轴向速度稳态风（dir_disp=0.0023），冻结流场变化 +0.0139。",
        ),
    }

    if preset == "all":
        order = ["V4_2", "V4_1", "V4_0", "V3_1", "V3_2", "V3_0", "C_2", "C_0", "C_1", "B_0", "B_1", "B_2", "A_0", "A_1", "A_2"]
        default_id = "V4_2"
    elif preset == "v4_vs_v3":
        order = ["V4_2", "V4_1", "V4_0", "V3_1"]
        default_id = "V4_2"
    elif preset == "champions":
        order = ["V4_2", "V4_1", "V3_1", "V3_2", "C_2", "A_0"]
        default_id = "V4_2"
    else:
        raise ValueError(f"Unknown preset={preset!r}; expected 'all', 'v4_vs_v3', or 'champions'")

    return [catalog[k] for k in order], default_id


def _extract_ablations(m12: dict[str, Any]) -> tuple[float, float | None, list[dict[str, Any]]]:
    frz = round(float(m12["frozen_fluid_1200"]["delta_vs_full"]["diff_mean"]), 4)
    zf_node = m12.get("zero_force_1200")
    zf = round(float(zf_node["delta_vs_full"]["diff_mean"]), 4) if isinstance(zf_node, dict) else None
    extras: list[dict[str, Any]] = []
    extra_keys = (
        ("zero_cfneg_1200", "去抑制体力 zero_cfneg"),
        ("zero_csgn_1200", "去符号驱动 zero_csgn"),
        ("zero_dye_all_1200", "去全染色 zero_dye"),
        ("zero_dye_u_only_1200", "去染色直控 u_bias"),
        ("zero_dye_pl_only_1200", "去染色可塑性门控"),
    )
    for k, label in extra_keys:
        node = m12.get(k)
        if isinstance(node, dict) and "delta_vs_full" in node:
            extras.append({"name": label, "delta": round(float(node["delta_vs_full"]["diff_mean"]), 4)})
    return frz, zf, extras


def _curl_max_on_grid(ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, boundary_mode: str) -> float:
    u3 = ux.reshape(8, 8, 8)
    v3 = uy.reshape(8, 8, 8)
    w3 = uz.reshape(8, 8, 8)

    # x always has solid sensory/motor end walls
    dvdx = np.empty_like(v3)
    dwdx = np.empty_like(w3)
    dvdx[0] = (v3[1] - v3[0]) * 8.0
    dvdx[-1] = (v3[-1] - v3[-2]) * 8.0
    dvdx[1:-1] = (v3[2:] - v3[:-2]) * 4.0
    dwdx[0] = (w3[1] - w3[0]) * 8.0
    dwdx[-1] = (w3[-1] - w3[-2]) * 8.0
    dwdx[1:-1] = (w3[2:] - w3[:-2]) * 4.0

    if boundary_mode == "periodic_yz":
        dudy = (np.roll(u3, -1, axis=1) - np.roll(u3, 1, axis=1)) * 4.0
        dwdy = (np.roll(w3, -1, axis=1) - np.roll(w3, 1, axis=1)) * 4.0
        dudz = (np.roll(u3, -1, axis=2) - np.roll(u3, 1, axis=2)) * 4.0
        dvdz = (np.roll(v3, -1, axis=2) - np.roll(v3, 1, axis=2)) * 4.0
    else:
        dudy = np.empty_like(u3)
        dwdy = np.empty_like(w3)
        dudy[:, 0, :] = (u3[:, 1, :] - u3[:, 0, :]) * 8.0
        dudy[:, -1, :] = (u3[:, -1, :] - u3[:, -2, :]) * 8.0
        dudy[:, 1:-1, :] = (u3[:, 2:, :] - u3[:, :-2, :]) * 4.0
        dwdy[:, 0, :] = (w3[:, 1, :] - w3[:, 0, :]) * 8.0
        dwdy[:, -1, :] = (w3[:, -1, :] - w3[:, -2, :]) * 8.0
        dwdy[:, 1:-1, :] = (w3[:, 2:, :] - w3[:, :-2, :]) * 4.0

        dudz = np.empty_like(u3)
        dvdz = np.empty_like(v3)
        dudz[:, :, 0] = (u3[:, :, 1] - u3[:, :, 0]) * 8.0
        dudz[:, :, -1] = (u3[:, :, -1] - u3[:, :, -2]) * 8.0
        dudz[:, :, 1:-1] = (u3[:, :, 2:] - u3[:, :, :-2]) * 4.0
        dvdz[:, :, 0] = (v3[:, :, 1] - v3[:, :, 0]) * 8.0
        dvdz[:, :, -1] = (v3[:, :, -1] - v3[:, :, -2]) * 8.0
        dvdz[:, :, 1:-1] = (v3[:, :, 2:] - v3[:, :, :-2]) * 4.0

    cx = dwdy - dvdz
    cy = dudz - dwdx
    cz = dvdx - dudy
    return _finite(float(np.sqrt(cx * cx + cy * cy + cz * cz).max()), "curl_max")


@torch.no_grad()
def extract_unified_payload(
    specs: Sequence[ModelTrajectorySpec],
    *,
    world_seed: int | None = None,
    k_frames: Sequence[int] = DEFAULT_K_FRAMES,
    device: torch.device | None = None,
    title: str = "MAC Navier-Stokes V2 / V3 / V4 统一 3D 流场对比浏览器",
    subtitle: str = "统一覆盖 V2 (Arm A/B/C) · V3 (闭环 Y/Z 周期) · V4 (六壁刚性封闭盒 [0,1]^3)，同一盲测世界实时对比边界拓扑、3D 涡旋、双染色与因果机制",
    default_model_id: str | None = None,
) -> dict[str, Any]:
    """Run all specified checkpoints on one canonical ``mirror_s_long`` world and package compact payload JSON."""
    if not specs:
        raise ValueError("specs must contain at least one ModelTrajectorySpec")
    k_list = tuple(int(k) for k in k_frames)
    if len(k_list) < 2 or k_list[0] != 0 or any(k_list[i] >= k_list[i + 1] for i in range(len(k_list) - 1)):
        raise ValueError(f"k_frames must be strictly increasing starting at 0, got {k_list}")

    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    if "5070" in gpu_name:
        raise RuntimeError(f"Refusing unauthorized GPU {gpu_name}")

    w_seed = int(v2.EVAL_WORLD_SEEDS[0] if world_seed is None else world_seed)
    stream = v2.build_dynamic_dev_stream("mirror_s_long", [w_seed], split="eval", era_len=1200, device=device)
    score_mask = v2.build_late_score_mask(stream.total_ticks, stream.world_ref.era_bounds, device=device)
    b_size = int(stream.b_unit)
    p_dim = int(stream.world_ref.port_dim)
    n_mid = 192
    a_dim = int(stream.world_ref.action_dim)
    seeds = list(stream.unit_seeds)
    max_k = k_list[-1]

    obs_cpu = stream.obs_unit[:, 0].detach().cpu().numpy()
    tgt_cpu = stream.target_unit[:, 0].detach().cpu().numpy()
    rdy_cpu = stream.ready_unit[:, 0].detach().cpu().numpy()

    world_frames: list[dict[str, Any]] = []
    for k_cur in k_list:
        if k_cur == 0:
            world_frames.append({"k": 0, "era": 0, "obs": [0.0] * p_dim, "tgt": int(tgt_cpu[0]), "rdy": int(rdy_cpu[0])})
        else:
            ti = k_cur - 1
            era = 0 if ti < 1200 else (1 if ti < 2400 else 2)
            world_frames.append(
                {
                    "k": int(k_cur),
                    "era": int(era),
                    "obs": [round(float(v), 3) for v in obs_cpu[ti].tolist()],
                    "tgt": int(tgt_cpu[ti]),
                    "rdy": int(rdy_cpu[ti]),
                }
            )

    ref_pos_np: np.ndarray | None = None
    pos_s: list[list[float]] = []
    pos_mid: list[list[float]] = []
    pos_mot: list[list[float]] = []

    models: dict[str, dict[str, Any]] = {}
    groups_seen: dict[str, dict[str, str]] = {}
    model_order: list[str] = []

    for spec in specs:
        if spec.model_id in models:
            raise ValueError(f"Duplicate model_id={spec.model_id!r}")
        adapter = get_mac_ns_variant(spec.variant_id)
        genome = adapter.load_genome_checkpoint(spec.ckpt_path)
        dec_1d = adapter.decode_genome(genome)
        g_sum = adapter.format_genome_summary(dec_1d)
        res_seed = adapter.load_seed_result(spec.results_json_path, spec.seed)

        g_batch = genome[None, :].expand(b_size, adapter.spec.dim).contiguous().to(device)
        sb, pb = adapter.init_batch(
            raw_genomes=g_batch, birth_seeds=seeds, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=device
        )
        pos_np = pb["pos_src_u"][pb["geom_id_b"].long()][0].detach().cpu().numpy().copy()
        if ref_pos_np is None:
            ref_pos_np = pos_np
            pos_s = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in pos_np[:p_dim]]
            pos_mid = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in pos_np[p_dim : p_dim + n_mid]]
            pos_mot = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in pos_np[p_dim + n_mid :]]
        else:
            if not np.allclose(pos_np, ref_pos_np, atol=1e-6):
                raise AssertionError(f"Neuron coordinate mismatch in {spec.model_id} ({spec.variant_id})")

        rec_rew = torch.empty((max_k, b_size), dtype=torch.float32, device=device)
        rec_cm = torch.empty((max_k, b_size), dtype=torch.uint8, device=device)
        rec_ht = torch.empty((max_k, b_size), dtype=torch.uint8, device=device)

        raw_chunks: list[bytes] = []
        frame_meta: list[dict[str, Any]] = []
        g_vmax = 0.0
        g_curl_max = 0.0
        g_pmin = float("inf")
        g_pmax = float("-inf")
        g_dp_max = 0.0
        g_dm_max = 0.0

        def _capture(k_cur: int) -> None:
            nonlocal g_vmax, g_curl_max, g_pmin, g_pmax, g_dp_max, g_dm_max
            snap = adapter.extract_field_snapshot(sb, pb, dec=dec_1d, batch_idx=0)
            ux_np, uy_np, uz_np = snap["ux_c"], snap["uy_c"], snap["uz_c"]
            p_np, h_np = snap["p_grid"], snap["h_node"]
            m_vals = snap["metrics"]

            vmag_cell = _finite(float(np.sqrt(ux_np * ux_np + uy_np * uy_np + uz_np * uz_np).max()), "vmag_cell")
            g_vmax = max(g_vmax, vmag_cell)
            g_curl_max = max(g_curl_max, _curl_max_on_grid(ux_np, uy_np, uz_np, adapter.spec.boundary_mode))

            b_vx, s_vx = quantize_sym_u8(ux_np)
            b_vy, s_vy = quantize_sym_u8(uy_np)
            b_vz, s_vz = quantize_sym_u8(uz_np)
            b_p, p_min, p_max = quantize_range_u8(p_np)
            b_h = quantize_unit_u8(h_np)
            g_pmin = min(g_pmin, p_min)
            g_pmax = max(g_pmax, p_max)

            chunk = b_vx + b_vy + b_vz + b_p + b_h

            if k_cur == 0:
                acc_val: float | None = None
                act_val = -1
                hit_val = -1
                era_cur = 0
            else:
                ti = k_cur - 1
                era_cur = 0 if ti < 1200 else (1 if ti < 2400 else 2)
                k0_w = max(0, k_cur - 50)
                cm_w = int(rec_cm[k0_w:k_cur, 0].sum().item())
                ht_w = int(rec_ht[k0_w:k_cur, 0].sum().item())
                acc_val = _round_finite(float(ht_w) / float(cm_w), 4, "acc") if cm_w > 0 else None
                hit_val = int(rec_ht[ti, 0].item()) if int(rdy_cpu[ti]) else -1
                act_val = int(np.argmax(snap["u_eff"][n_mid:]))
                if hit_val == 1:
                    act_val = int(tgt_cpu[ti])

            f_entry: dict[str, Any] = {
                "k": int(k_cur),
                "era": int(era_cur),
                "s_vx": float(f"{s_vx:.6g}"),
                "s_vy": float(f"{s_vy:.6g}"),
                "s_vz": float(f"{s_vz:.6g}"),
                "p_min": float(f"{p_min:.6g}"),
                "p_max": float(f"{p_max:.6g}"),
                "v_norm": round(m_vals["v_norm"], 5),
                "vx_align": round(m_vals["vx_align"], 4),
                "transv": round(m_vals["transv"], 5),
                "vx_efrac": round(m_vals["vx_efrac"], 5),
                "spatial_div": round(m_vals["spatial_div"], 5),
                "curl_rms": round(m_vals["curl_rms"], 5),
                "p_mean": round(m_vals["p_mean"], 5),
                "p_abs_mean": round(m_vals["p_abs_mean"], 5),
                "div_rms": round(m_vals["div_rms"], 5),
                "W_rms": round(m_vals["W_rms"], 5),
                "acc": acc_val,
                "act": int(act_val),
                "hit": int(hit_val),
            }

            if adapter.spec.has_dye and snap["dp_grid"] is not None and snap["dm_grid"] is not None:
                b_dp, dp_max = quantize_nonneg_u8(snap["dp_grid"])
                b_dm, dm_max = quantize_nonneg_u8(snap["dm_grid"])
                g_dp_max = max(g_dp_max, dp_max)
                g_dm_max = max(g_dm_max, dm_max)
                chunk += b_dp + b_dm
                f_entry.update(
                    {
                        "dp_max": float(f"{dp_max:.6g}"),
                        "dm_max": float(f"{dm_max:.6g}"),
                        "dp_sat": round(m_vals["dp_sat"], 4),
                        "dm_sat": round(m_vals["dm_sat"], 4),
                        "m_dye": round(m_vals["m_dye"], 4),
                        "m_std": round(m_vals["m_std"], 4),
                        "u_bias": round(m_vals["u_bias"], 5),
                    }
                )

            raw_chunks.append(chunk)
            frame_meta.append(f_entry)

        _capture(0)
        k_prev = 0
        for k_cur in k_list[1:]:
            adapter.rollout(
                b_size=b_size,
                k_start=k_prev,
                k_end=k_cur,
                plastic=True,
                omit_sensory=False,
                frozen_fluid=False,
                r_hit=1.0,
                r_miss=-1.0,
                r_off=0.0,
                obs_unit=stream.obs_unit,
                tgt_unit=stream.target_unit,
                rdy_unit=stream.ready_unit,
                score_mask=score_mask,
                shuffled_rewards=None,
                state_bufs=sb,
                param_bufs=pb,
                rec_rew=rec_rew,
                rec_cm=rec_cm,
                rec_ht=rec_ht,
                chunk_trials=min(1200, max(1, k_cur - k_prev)),
                backend="auto",
            )
            _capture(k_cur)
            k_prev = k_cur

        stride = len(raw_chunks[0])
        raw_bytes = b"".join(raw_chunks)
        assert len(raw_bytes) == len(k_list) * stride

        m_diag = res_seed["mac_flow_diag_E1_val4"]
        frz_delta, zf_delta, extra_abls = _extract_ablations(res_seed["mechanism_ablations_1200_reps4"])
        late_frames = [fm for fm in frame_meta if fm["k"] >= 100] or [fm for fm in frame_meta if fm["k"] > 0]

        def _diag_or_traj(diag_key: str, frame_key: str) -> float:
            if diag_key in m_diag:
                return round(float(m_diag[diag_key]), 4)
            return round(float(np.mean([fm[frame_key] for fm in late_frames])), 4)

        vx_ef_m = _diag_or_traj("vx_energy_frac", "vx_efrac")
        sp_div_m = _diag_or_traj("spatial_dir_diversity", "spatial_div")
        curl_m = _diag_or_traj("curl_rms", "curl_rms")

        m_obj: dict[str, Any] = {
            "id": spec.model_id,
            "variant_id": spec.variant_id,
            "version_group": adapter.spec.version_group,
            "group": spec.group,
            "seed": int(spec.seed),
            "label": spec.label,
            "short_label": spec.short_label,
            "boundary_mode": adapter.spec.boundary_mode,
            "forcing_mode": adapter.spec.forcing_mode,
            "has_dye": bool(adapter.spec.has_dye),
            "stride": int(stride),
            "eval_1200_late3": round(float(res_seed["eval_1200"]["late3_mean_acc_300"]["mean"]), 4),
            "eval_2400_late3": round(float(res_seed["eval_2400"]["late3_mean_acc_300"]["mean"]), 4),
            "frz_delta": frz_delta,
            "zf_delta": zf_delta,
            "extra_ablations": extra_abls,
            "dir_disp": round(float(m_diag["mid_v_dir_trial_dispersion"]), 4),
            "vx_efrac": vx_ef_m,
            "spatial_div": sp_div_m,
            "curl_rms": curl_m,
            "era_shift_01": round(float(m_diag.get("flow_era_shift_0to1_l2", 0.0)), 4),
            "diag_note": spec.diag_note,
            "genome": g_sum,
            "global_v_max": float(f"{g_vmax:.6g}"),
            "global_curl_max": float(f"{g_curl_max:.6g}"),
            "global_p_min": float(f"{g_pmin:.6g}"),
            "global_p_max": float(f"{g_pmax:.6g}"),
            "frames": frame_meta,
            "bin_b64": base64.b64encode(raw_bytes).decode("ascii"),
        }
        if adapter.spec.has_dye:
            m_obj["global_dp_max"] = float(f"{g_dp_max:.6g}")
            m_obj["global_dm_max"] = float(f"{g_dm_max:.6g}")

        models[spec.model_id] = m_obj
        model_order.append(spec.model_id)
        if spec.group not in groups_seen:
            groups_seen[spec.group] = GROUP_CATALOG.get(
                spec.group,
                {"id": spec.group, "label": spec.group, "desc": f"{spec.group} 流场演化对比组"},
            )
        print(
            f"  [{spec.model_id}] e12={m_obj['eval_1200_late3']:.4f} e24={m_obj['eval_2400_late3']:.4f} "
            f"frz={frz_delta:+.4f} curl={curl_m:.4f} spDiv={sp_div_m:.4f} vxE={vx_ef_m:.3f}",
            flush=True,
        )

    def_id = default_model_id if (default_model_id and default_model_id in models) else model_order[0]
    return {
        "meta": {
            "schema_version": "mac_ns_flow_v2",
            "title": title,
            "subtitle": subtitle,
            "default_model_id": def_id,
            "groups": list(groups_seen.values()),
            "model_order": model_order,
            "world_seed": w_seed,
            "world_tag": "mirror_s_long",
            "gpu": gpu_name,
            "k_frames": list(k_list),
            "n_frames": len(k_list),
            "era_bounds": [0, 1200, 2400, 3600],
            "extract_sec": round(time.perf_counter() - t0, 2),
        },
        "world": {"pos_s": pos_s, "pos_mid": pos_mid, "pos_mot": pos_mot, "frames": world_frames},
        "models": models,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <!-- BUILD_STATUS: UNIFIED_V2_V3_V4 -->
  <title>__HTML_TITLE__</title>
  <style>
    :root {
      --background: #f8fafc; --foreground: #0f172a;
      --card: #ffffff; --card-foreground: #0f172a;
      --secondary: #e2e8f0; --secondary-foreground: #1e293b;
      --muted: #f1f5f9; --muted-foreground: #475569;
      --border: #cbd5e1;
      --primary: #2563eb; --primary-foreground: #ffffff;
      --chart-1: #2563eb; --chart-2: #d97706; --chart-3: #059669;
      --chart-5: #db2777; --chart-6: #0891b2;
      --success: #10b981; --warning: #f59e0b; --error: #ef4444;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --background: #0b1120; --foreground: #f1f5f9;
        --card: #111827; --card-foreground: #f1f5f9;
        --secondary: #1e293b; --secondary-foreground: #e2e8f0;
        --muted: #1e293b; --muted-foreground: #94a3b8;
        --border: #334155;
        --primary: #3b82f6; --primary-foreground: #ffffff;
        --chart-1: #60a5fa; --chart-2: #fbbf24; --chart-3: #34d399;
        --chart-5: #f472b6; --chart-6: #22d3ee;
        --success: #34d399; --warning: #fbbf24; --error: #f87171;
      }
    }
  </style>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-5 py-4 space-y-3 min-w-0">
    <!-- Header & Unified Switcher -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 space-y-2.5">
      <div class="flex flex-wrap items-start justify-between gap-2">
        <div class="space-y-1 min-w-0">
          <h1 id="hdr-title" class="text-base sm:text-lg font-semibold tracking-tight">—</h1>
          <p id="hdr-sub" class="text-xs text-[var(--muted-foreground)]">—</p>
        </div>
        <div class="flex flex-wrap items-center gap-1.5 text-xs">
          <span id="hdr-badge-boundary" class="px-2.5 py-1 rounded-full border border-[var(--border)] font-medium">—</span>
          <span id="hdr-badge-forcing" class="px-2.5 py-1 rounded-full border border-[var(--border)] font-medium">—</span>
          <span id="hdr-badge-score" class="px-2.5 py-1 rounded-full bg-[var(--secondary)] text-[var(--secondary-foreground)] font-medium tabular-nums">—</span>
          <span id="hdr-badge-frz" class="px-2.5 py-1 rounded-full border border-[var(--border)] font-medium tabular-nums">—</span>
        </div>
      </div>

      <!-- Group Tabs + Model Pills -->
      <div class="pt-2 border-t border-[var(--border)] space-y-2 text-xs">
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-[var(--muted-foreground)] font-medium shrink-0">阶段筛选:</span>
          <div id="group-tabs" class="flex flex-wrap items-center gap-1.5"></div>
          <span id="group-desc" class="text-[var(--muted-foreground)] ml-1 hidden sm:inline"></span>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <span class="text-[var(--muted-foreground)] font-medium shrink-0">个体模型:</span>
          <div id="model-pills" class="flex flex-wrap items-center gap-1.5 min-w-0"></div>
        </div>
      </div>
    </header>

    <!-- Main Split -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3 min-w-0">
      <!-- Left 8 cols -->
      <div class="lg:col-span-8 space-y-3 min-w-0">
        <!-- Controls -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2 text-xs">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex flex-wrap items-center gap-1.5">
              <span class="text-[var(--muted-foreground)] font-medium">视角:</span>
              <button data-cam="iso" class="cam-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">3D 透视</button>
              <button data-cam="xy" class="cam-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">俯视 X-Y</button>
              <button data-cam="xz" class="cam-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">侧视 X-Z</button>
              <button data-cam="yz" class="cam-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">正视 Y-Z (感知壁)</button>
              <label class="inline-flex items-center gap-1 px-2 py-1 rounded border border-[var(--border)] cursor-pointer select-none">
                <input id="chk-autorot" type="checkbox" class="accent-[var(--primary)]" />
                <span>自动旋转</span>
              </label>
            </div>
            <div class="flex flex-wrap items-center gap-1.5">
              <span class="text-[var(--muted-foreground)] font-medium">速度通道:</span>
              <button data-vmode="full" class="vmode-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">完整流场</button>
              <button data-vmode="transv5" class="vmode-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">横向放大 ×5</button>
              <button data-vmode="transv_only" class="vmode-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">仅横向 (vx=0)</button>
            </div>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border)]">
            <div class="flex flex-wrap items-center gap-1.5">
              <span class="text-[var(--muted-foreground)] font-medium">标量层:</span>
              <button data-scalar="vmag" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">流速 |v|</button>
              <button data-scalar="vx" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">轴向 vx (±x)</button>
              <button data-scalar="p" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">内部压力 p</button>
              <button data-scalar="curl" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">三维涡量 |∇×v|</button>
              <button data-scalar="dp" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">正染色 dp</button>
              <button data-scalar="dm" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">负染色 dm</button>
              <button data-scalar="off" class="scalar-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">关闭</button>
            </div>

            <div class="flex flex-wrap items-center gap-1.5">
              <button data-fstyle="voxel" class="fstyle-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">3D 体素云</button>
              <button data-fstyle="slice" class="fstyle-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">2D 切片热图</button>
              <span class="mx-0.5 text-[var(--border)]">|</span>
              <button data-scale="frame" class="scale-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">当前帧自适应</button>
              <button data-scale="global" class="scale-btn px-2 py-1 rounded border border-[var(--border)] cursor-pointer">全寿命固定标尺</button>
            </div>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border)]">
            <div class="flex flex-wrap items-center gap-2">
              <label class="inline-flex items-center gap-1.5 cursor-pointer select-none">
                <input id="chk-particles" type="checkbox" checked class="accent-[var(--primary)]" />
                <span>粒子流线 (按真实边界运行)</span>
              </label>
              <label class="inline-flex items-center gap-1.5 cursor-pointer select-none">
                <input id="chk-arrows" type="checkbox" checked class="accent-[var(--primary)]" />
                <span>3D 矢量箭头</span>
              </label>
              <label class="inline-flex items-center gap-1.5 cursor-pointer select-none">
                <input id="chk-neurons" type="checkbox" checked class="accent-[var(--primary)]" />
                <span>神经元与端口</span>
              </label>
            </div>

            <div id="slice-controls" class="hidden flex-wrap items-center gap-1.5">
              <span class="text-[var(--muted-foreground)]">切片轴:</span>
              <button data-saxis="x" class="saxis-btn px-2 py-0.5 rounded border border-[var(--border)] cursor-pointer">X</button>
              <button data-saxis="y" class="saxis-btn px-2 py-0.5 rounded border border-[var(--border)] cursor-pointer">Y</button>
              <button data-saxis="z" class="saxis-btn px-2 py-0.5 rounded border border-[var(--border)] cursor-pointer">Z</button>
              <input id="rng-slice" type="range" min="0" max="7" value="3" class="w-24 accent-[var(--primary)]" />
              <span id="lbl-slice" class="font-mono tabular-nums text-[var(--muted-foreground)]">层 3/7</span>
            </div>
          </div>
        </div>

        <!-- 3D Canvas -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-2 space-y-2">
          <div id="stage-wrap" class="relative w-full h-[380px] sm:h-[460px] lg:h-[510px] rounded-lg border border-[var(--border)] bg-[var(--background)] overflow-hidden select-none">
            <canvas id="canvas-3d" class="w-full h-full block cursor-grab active:cursor-grabbing"></canvas>

            <div class="pointer-events-none absolute top-2.5 left-2.5 px-2.5 py-1.5 rounded-lg bg-[var(--card)]/85 border border-[var(--border)] text-xs space-y-0.5 backdrop-blur-sm">
              <div id="hud-overlay-title" class="font-semibold tabular-nums">—</div>
              <div id="hud-overlay-sub" class="text-[var(--muted-foreground)] font-mono tabular-nums">—</div>
            </div>

            <div id="colorbar-box" class="pointer-events-none absolute top-2.5 right-2.5 px-2.5 py-1.5 rounded-lg bg-[var(--card)]/85 border border-[var(--border)] text-xs space-y-1 backdrop-blur-sm">
              <div id="cbar-title" class="font-medium text-right">—</div>
              <div class="flex items-center gap-1.5">
                <span id="cbar-min" class="font-mono tabular-nums text-[var(--muted-foreground)]">0</span>
                <div id="cbar-grad" class="w-20 h-2.5 rounded-sm border border-[var(--border)]"></div>
                <span id="cbar-max" class="font-mono tabular-nums text-[var(--muted-foreground)]">1</span>
              </div>
            </div>

            <div class="pointer-events-none absolute bottom-2 left-2.5 px-2 py-0.5 rounded bg-[var(--card)]/75 text-xs text-[var(--muted-foreground)]">
              左键拖拽旋转 · 滚轮缩放 · 双击复位 · 箭头蓝=+x/红=-x · 实线框=刚性壁 / 虚线棱=Y/Z周期传送
            </div>
          </div>

          <!-- Sparkline & Scrubber -->
          <div class="px-1 pt-1 space-y-2 text-xs">
            <div class="relative w-full h-16 rounded border border-[var(--border)] bg-[var(--background)] overflow-hidden">
              <canvas id="canvas-spark" class="w-full h-full block cursor-pointer"></canvas>
              <div class="pointer-events-none absolute top-1 left-2 text-xs text-[var(--muted-foreground)]">
                全寿命轨迹: <span class="text-[var(--chart-1)] font-medium">流速 v_norm</span> · <span class="text-[var(--chart-3)] font-medium">命中率 acc</span> · <span id="spark-extra-tag" class="text-[var(--chart-2)] font-medium">涡量 curl</span>
              </div>
            </div>

            <div class="flex flex-wrap items-center gap-2">
              <div class="flex items-center gap-1 shrink-0">
                <button id="btn-play" class="px-3 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-medium cursor-pointer">播放</button>
                <button id="btn-prev" class="px-2 py-1 rounded border border-[var(--border)] cursor-pointer">◀ 上一帧</button>
                <button id="btn-next" class="px-2 py-1 rounded border border-[var(--border)] cursor-pointer">下一帧 ▶</button>
                <button id="btn-speed" class="px-2 py-1 rounded border border-[var(--border)] font-mono cursor-pointer">1×</button>
              </div>
              <input id="rng-frame" type="range" min="0" max="31" value="12" class="flex-1 min-w-[140px] accent-[var(--primary)] cursor-pointer" />
              <span id="lbl-frame" class="font-mono tabular-nums text-xs shrink-0">—</span>
            </div>

            <div class="flex flex-wrap items-center gap-1" id="milestone-bar"></div>
          </div>
        </div>
      </div>

      <!-- Right 4 cols -->
      <div class="lg:col-span-4 space-y-3 min-w-0 text-xs">
        <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
          <div class="flex items-center justify-between gap-2">
            <h2 class="text-sm font-semibold">当前帧流场与行为遥测</h2>
            <span id="tel-decision" class="px-2 py-0.5 rounded bg-[var(--secondary)] text-[var(--secondary-foreground)] font-mono tabular-nums">—</span>
          </div>
          <div id="tel-grid" class="grid grid-cols-2 gap-2 tabular-nums"></div>
          <div id="tel-dye-box" class="hidden pt-2 border-t border-[var(--border)] space-y-1.5">
            <div class="text-xs font-medium text-[var(--muted-foreground)]">Arm C 双染色遥测</div>
            <div id="tel-dye-grid" class="grid grid-cols-2 gap-2 tabular-nums"></div>
          </div>
        </section>

        <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
          <div class="flex items-center justify-between gap-2">
            <h2 class="text-sm font-semibold" id="ind-title">—</h2>
            <span id="ind-eval" class="font-mono tabular-nums text-[var(--muted-foreground)]">—</span>
          </div>
          <div id="causal-badges" class="grid grid-cols-2 gap-1.5 font-mono tabular-nums"></div>
          <p id="ind-note" class="text-xs text-[var(--muted-foreground)] leading-relaxed bg-[var(--background)] border border-[var(--border)] rounded-lg p-2"></p>
          <div id="genome-grid" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-2 gap-1.5 font-mono tabular-nums"></div>
        </section>

        <section class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-1.5 text-[var(--muted-foreground)]">
          <h2 class="text-sm font-semibold text-[var(--foreground)]">统一对比观测指引</h2>
          <p>• <strong class="text-[var(--foreground)]">V4 封闭盒三种子分裂</strong>：`V4_s2` 出现真 3D 涡旋但把耦合压低（`frz=-0.0074`）；`V4_s1` 真用流场（`frz=-0.2198`）却坍缩成一维 x-喷流；`V4_s0` 靠 `beta=0.094` 逃逸。</p>
          <p>• <strong class="text-[var(--foreground)]">V3 vs V2 A/B/C</strong>：切到 `V3_s1` 点 `k=100→101→102` 可见整盒风向随试次翻转（`dir_disp=0.9756, frz=-0.3259`）；`A_0`（开环）流向纹丝不动（`0.0114`）；`C_2`（染色冠军）靠全局平坦正染色当静态偏置 `u_bias=+10.3`。</p>
        </section>
      </div>
    </div>
  </div>

  <script id="flow3d-data" type="application/json">__FLOW3D_PAYLOAD_JSON__</script>
  <script>
    (function () {
      const DATA = JSON.parse(document.getElementById("flow3d-data").textContent);
      const META = DATA.meta;
      const WORLD = DATA.world;
      const MODELS = DATA.models;
      const K_FRAMES = META.k_frames;
      const MODEL_ORDER = META.model_order || Object.keys(MODELS);
      const GROUPS = META.groups || [];
      const N_TIS = WORLD.pos_mid.length + WORLD.pos_mot.length;
      const DYE_OFFSET = 2048 + N_TIS;

      const state = {
        groupFilter: "ALL",
        modelId: (META.default_model_id && MODELS[META.default_model_id]) ? META.default_model_id : MODEL_ORDER[0],
        frameIdx: Math.max(0, K_FRAMES.indexOf(100) >= 0 ? K_FRAMES.indexOf(100) : Math.min(1, K_FRAMES.length - 1)),
        playing: false,
        speed: 1,
        velMode: "full",
        scalarMode: "vmag", // vmag | vx | p | curl | dp | dm | off
        fieldStyle: "voxel", // voxel | slice
        scaleMode: "frame",
        sliceAxis: "x",
        sliceIdx: 3,
        showParticles: true,
        showArrows: true,
        showNeurons: true,
        autoRotate: false,
        yaw: -1.05,
        pitch: 0.40,
        zoom: 1.05,
      };

      const decodedCache = {};
      const probeCanvas = document.createElement("canvas");
      probeCanvas.width = 1; probeCanvas.height = 1;
      const probeCtx = probeCanvas.getContext("2d", { willReadFrequently: true });

      function cssToRgb(cssStr) {
        if (!cssStr) return [128, 128, 128];
        probeCtx.clearRect(0, 0, 1, 1);
        probeCtx.fillStyle = "#808080";
        probeCtx.fillStyle = cssStr;
        probeCtx.fillRect(0, 0, 1, 1);
        const d = probeCtx.getImageData(0, 0, 1, 1).data;
        return [d[0], d[1], d[2]];
      }

      function mixRgb(a, b, t) {
        const u = Math.max(0, Math.min(1, t));
        return [
          Math.round(a[0] + (b[0] - a[0]) * u),
          Math.round(a[1] + (b[1] - a[1]) * u),
          Math.round(a[2] + (b[2] - a[2]) * u),
        ];
      }

      function rgbStr(rgb, alpha) {
        return alpha === undefined ? `rgb(${rgb[0]},${rgb[1]},${rgb[2]})` : `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
      }

      let PAL = {};
      function refreshPalette() {
        const cs = getComputedStyle(document.documentElement);
        const g = (v, fb) => cs.getPropertyValue(v).trim() || fb;
        const bgRgb = cssToRgb(g("--background", "#ffffff"));
        const lum = 0.299 * bgRgb[0] + 0.587 * bgRgb[1] + 0.114 * bgRgb[2];
        const isDark = lum < 128;
        PAL = {
          isDark,
          bgRgb,
          fg: g("--foreground", isDark ? "#f8fafc" : "#111827"),
          muted: g("--muted-foreground", isDark ? "#94a3b8" : "#6b7280"),
          mutedRgb: cssToRgb(g("--muted-foreground", isDark ? "#94a3b8" : "#6b7280")),
          border: g("--border", isDark ? "#334155" : "#e5e7eb"),
          c1: g("--chart-1", "#3b82f6"),
          c2: g("--chart-2", "#f59e0b"),
          c3: g("--chart-3", "#10b981"),
          c1Rgb: cssToRgb(g("--chart-1", "#3b82f6")),
          c2Rgb: cssToRgb(g("--chart-2", "#f59e0b")),
          c3Rgb: cssToRgb(g("--chart-3", "#10b981")),
          c5Rgb: cssToRgb(g("--chart-5", "#ec4899")),
          c6Rgb: cssToRgb(g("--chart-6", "#06b6d4")),
          posRgb: cssToRgb(g("--success", "#10b981")),
          warnRgb: cssToRgb(g("--warning", "#f59e0b")),
          negRgb: cssToRgb(g("--error", "#ef4444")),
        };
      }

      function fmtNum(v) {
        if (v === null || v === undefined || Number.isNaN(v)) return "—";
        const av = Math.abs(v);
        if (av === 0) return "0";
        if (av >= 1e4 || (av > 0 && av < 1e-3)) return v.toExponential(2);
        if (av >= 100) return v.toFixed(1);
        return v.toFixed(4).replace(/\\.?0+$/, "");
      }

      function decodeModelBytes(id) {
        if (decodedCache[id]) return decodedCache[id];
        const bin = atob(MODELS[id].bin_b64);
        const arr = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
        decodedCache[id] = arr;
        return arr;
      }

      function getFrameField(id, fIdx) {
        const m = MODELS[id];
        const raw = decodeModelBytes(id);
        const fm = m.frames[fIdx];
        const base = fIdx * m.stride;

        const vx = new Float32Array(512);
        const vy = new Float32Array(512);
        const vz = new Float32Array(512);
        const p = new Float32Array(512);
        const h = new Float32Array(N_TIS);
        const svx = fm.s_vx / 127.0;
        const svy = fm.s_vy / 127.0;
        const svz = fm.s_vz / 127.0;
        const pSpan = (fm.p_max - fm.p_min) / 255.0;

        for (let i = 0; i < 512; i++) {
          vx[i] = (raw[base + i] - 128) * svx;
          vy[i] = (raw[base + 512 + i] - 128) * svy;
          vz[i] = (raw[base + 1024 + i] - 128) * svz;
          p[i] = fm.p_min + raw[base + 1536 + i] * pSpan;
        }
        for (let i = 0; i < N_TIS; i++) h[i] = raw[base + 2048 + i] / 255.0;

        let dp = null, dm = null;
        if (m.has_dye) {
          dp = new Float32Array(512);
          dm = new Float32Array(512);
          const sdp = (fm.dp_max || 0) / 255.0;
          const sdm = (fm.dm_max || 0) / 255.0;
          for (let i = 0; i < 512; i++) {
            dp[i] = raw[base + DYE_OFFSET + i] * sdp;
            dm[i] = raw[base + DYE_OFFSET + 512 + i] * sdm;
          }
        }
        return { vx, vy, vz, p, h, dp, dm, meta: fm };
      }

      function wrap01(v) { return v - Math.floor(v); }
      function clampCoord(v) { return Math.max(0.0, Math.min(7.0, v * 8.0 - 0.5)); }

      function sampleTrilinear(arr, x, y, z, isPeriodicYZ) {
        const sx = clampCoord(x);
        const i0 = Math.min(6, Math.floor(sx)), tx = sx - i0, i1 = i0 + 1;
        let j0, j1, ty, k0, k1, tz;
        if (isPeriodicYZ) {
          const sy = wrap01(y) * 8.0 - 0.5, j0f = Math.floor(sy);
          ty = sy - j0f; j0 = (j0f + 8) & 7; j1 = (j0 + 1) & 7;
          const sz = wrap01(z) * 8.0 - 0.5, k0f = Math.floor(sz);
          tz = sz - k0f; k0 = (k0f + 8) & 7; k1 = (k0 + 1) & 7;
        } else {
          const sy = clampCoord(y);
          j0 = Math.min(6, Math.floor(sy)); ty = sy - j0; j1 = j0 + 1;
          const sz = clampCoord(z);
          k0 = Math.min(6, Math.floor(sz)); tz = sz - k0; k1 = k0 + 1;
        }
        const wx0 = 1.0 - tx, wy0 = 1.0 - ty, wz0 = 1.0 - tz;
        const v00 = wz0 * arr[(i0 << 6) | (j0 << 3) | k0] + tz * arr[(i0 << 6) | (j0 << 3) | k1];
        const v01 = wz0 * arr[(i0 << 6) | (j1 << 3) | k0] + tz * arr[(i0 << 6) | (j1 << 3) | k1];
        const v10 = wz0 * arr[(i1 << 6) | (j0 << 3) | k0] + tz * arr[(i1 << 6) | (j0 << 3) | k1];
        const v11 = wz0 * arr[(i1 << 6) | (j1 << 3) | k0] + tz * arr[(i1 << 6) | (j1 << 3) | k1];
        return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
      }

      function computeCurlField(field, model) {
        const out = new Float32Array(512);
        const isPer = model.boundary_mode === "periodic_yz";
        const transvOnly = state.velMode === "transv_only";
        const tScale = state.velMode === "transv5" ? 5.0 : 1.0;
        const uAt = (i, j, k) => transvOnly ? 0.0 : field.vx[(i << 6) | (j << 3) | k];
        const vAt = (i, j, k) => field.vy[(i << 6) | (j << 3) | k] * tScale;
        const wAt = (i, j, k) => field.vz[(i << 6) | (j << 3) | k] * tScale;
        let mx = 0.0;
        for (let ix = 0; ix < 8; ix++) {
          const xm = Math.max(0, ix - 1), xp = Math.min(7, ix + 1);
          const dxS = (ix === 0 || ix === 7) ? 8.0 : 4.0;
          for (let iy = 0; iy < 8; iy++) {
            const ym = isPer ? ((iy + 7) & 7) : Math.max(0, iy - 1);
            const yp = isPer ? ((iy + 1) & 7) : Math.min(7, iy + 1);
            const dyS = (!isPer && (iy === 0 || iy === 7)) ? 8.0 : 4.0;
            for (let iz = 0; iz < 8; iz++) {
              const zm = isPer ? ((iz + 7) & 7) : Math.max(0, iz - 1);
              const zp = isPer ? ((iz + 1) & 7) : Math.min(7, iz + 1);
              const dzS = (!isPer && (iz === 0 || iz === 7)) ? 8.0 : 4.0;

              const dvdx = (vAt(xp, iy, iz) - vAt(xm, iy, iz)) * dxS;
              const dwdx = (wAt(xp, iy, iz) - wAt(xm, iy, iz)) * dxS;
              const dudy = (uAt(ix, yp, iz) - uAt(ix, ym, iz)) * dyS;
              const dwdy = (wAt(ix, yp, iz) - wAt(ix, ym, iz)) * dyS;
              const dudz = (uAt(ix, iy, zp) - uAt(ix, iy, zm)) * dzS;
              const dvdz = (vAt(ix, iy, zp) - vAt(ix, iy, zm)) * dzS;

              const cx = dwdy - dvdz, cy = dudz - dwdx, cz = dvdx - dudy;
              const mag = Math.sqrt(cx * cx + cy * cy + cz * cz);
              out[(ix << 6) | (iy << 3) | iz] = mag;
              if (mag > mx) mx = mag;
            }
          }
        }
        return { arr: out, mx };
      }

      function sampleColormap(t, signedMode) {
        const u = Math.max(0, Math.min(1, t));
        if (signedMode) {
          const mid = PAL.isDark ? [45, 55, 72] : [229, 231, 235];
          return u < 0.5 ? mixRgb(PAL.c6Rgb, mid, u * 2.0) : mixRgb(mid, PAL.c2Rgb, (u - 0.5) * 2.0);
        }
        return u < 0.55 ? mixRgb(PAL.c6Rgb, PAL.c2Rgb, u / 0.55) : mixRgb(PAL.c2Rgb, PAL.c5Rgb, (u - 0.55) / 0.45);
      }

      const NUM_PARTICLES = 260;
      const TRAIL_LEN = 11;
      const particles = [];
      function seedParticle(p, isPeriodicYZ) {
        const x = 0.04 + Math.random() * 0.90;
        const y = isPeriodicYZ ? Math.random() : (0.04 + Math.random() * 0.92);
        const z = isPeriodicYZ ? Math.random() : (0.04 + Math.random() * 0.92);
        p.x = x; p.y = y; p.z = z;
        p.age = Math.floor(Math.random() * 45);
        p.maxAge = 70 + Math.floor(Math.random() * 70);
        p.trail = [[x, y, z]];
      }
      for (let i = 0; i < NUM_PARTICLES; i++) {
        const p = {};
        seedParticle(p, false);
        particles.push(p);
      }

      function computeCamera(w, h) {
        const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
        const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
        const dir = [cp * cy, cp * sy, sp];
        const right = [-sy, cy, 0];
        const up = [-sp * cy, -sp * sy, cp];
        const focal = Math.min(w, h) * 1.45 * state.zoom;
        const camDist = 2.55;
        return {
          proj(x, y, z) {
            const dx = x - 0.5, dy = y - 0.5, dz = z - 0.5;
            const px = dx * right[0] + dy * right[1] + dz * right[2];
            const py = dx * up[0] + dy * up[1] + dz * up[2];
            const pz = dx * dir[0] + dy * dir[1] + dz * dir[2];
            const depth = camDist - pz;
            const k = focal / Math.max(0.25, depth);
            return { sx: w * 0.5 + px * k, sy: h * 0.5 - py * k, k, depth };
          }
        };
      }

      function getScalarStats(field, model) {
        if (state.scalarMode === "off") return null;
        if (state.scalarMode === "vmag") {
          const out = new Float32Array(512);
          let mx = 0;
          const tScale = state.velMode === "transv5" ? 5.0 : 1.0;
          const xOn = state.velMode === "transv_only" ? 0.0 : 1.0;
          for (let i = 0; i < 512; i++) {
            const vx = field.vx[i] * xOn, vy = field.vy[i] * tScale, vz = field.vz[i] * tScale;
            const mag = Math.sqrt(vx * vx + vy * vy + vz * vz);
            out[i] = mag;
            if (mag > mx) mx = mag;
          }
          const maxV = state.scaleMode === "global" && state.velMode === "full" ? Math.max(mx, model.global_v_max) : mx;
          return { arr: out, minV: 0, maxV, signed: false, title: state.velMode === "transv_only" ? "横向流速 |v_yz|" : "流速 |v|" };
        }
        if (state.scalarMode === "vx") {
          const lim = state.scaleMode === "global" ? model.global_v_max : Math.max(field.meta.s_vx, 1e-12);
          return { arr: field.vx, minV: -lim, maxV: lim, signed: true, title: "轴向速度 vx (±x)" };
        }
        if (state.scalarMode === "curl") {
          const c = computeCurlField(field, model);
          const maxV = state.scaleMode === "global" && state.velMode === "full" ? Math.max(c.mx, model.global_curl_max || c.mx) : c.mx;
          return { arr: c.arr, minV: 0, maxV, signed: false, title: "三维涡量 |∇×v|" };
        }
        if (state.scalarMode === "dp" && field.dp) {
          const maxV = state.scaleMode === "global" ? (model.global_dp_max || 0) : (field.meta.dp_max || 0);
          return { arr: field.dp, minV: 0, maxV, signed: false, title: "正染色 dp" };
        }
        if (state.scalarMode === "dm" && field.dm) {
          const maxV = state.scaleMode === "global" ? (model.global_dm_max || 0) : (field.meta.dm_max || 0);
          return { arr: field.dm, minV: 0, maxV, signed: false, title: "负染色 dm" };
        }
        let minV = state.scaleMode === "global" ? model.global_p_min : field.meta.p_min;
        let maxV = state.scaleMode === "global" ? model.global_p_max : field.meta.p_max;
        const isSigned = (minV < -1e-12 && maxV > 1e-12);
        if (isSigned) {
          const lim = Math.max(Math.abs(minV), Math.abs(maxV));
          minV = -lim; maxV = lim;
        }
        return { arr: field.p, minV, maxV, signed: isSigned, title: "内部压力 p" };
      }

      let currentField = null;
      let lastTs = 0;
      let playAccum = 0;

      function stepParticles(dt, field, model) {
        const meta = field.meta;
        if (meta.v_norm <= 1e-12 && meta.transv <= 1e-12) return;
        const isPer = model.boundary_mode === "periodic_yz";
        const transvOnly = state.velMode === "transv_only";
        const transvMult = state.velMode === "transv5" ? 5.0 : 1.0;

        let refV = meta.v_norm;
        if (transvOnly) refV = Math.max(meta.transv, Math.max(meta.s_vy, meta.s_vz), 1e-12);
        else if (state.scaleMode === "global") refV = Math.max(model.global_v_max * 0.55, 1e-12);
        else refV = Math.max(meta.v_norm, 1e-12);
        const speedGain = (0.48 / refV) * dt;

        for (const p of particles) {
          const ux = transvOnly ? 0.0 : sampleTrilinear(field.vx, p.x, p.y, p.z, isPer);
          const uy = sampleTrilinear(field.vy, p.x, p.y, p.z, isPer) * transvMult;
          const uz = sampleTrilinear(field.vz, p.x, p.y, p.z, isPer) * transvMult;
          p.x += ux * speedGain;
          const ny = p.y + uy * speedGain, nz = p.z + uz * speedGain;
          p.y = isPer ? wrap01(ny) : ny;
          p.z = isPer ? wrap01(nz) : nz;
          p.age++;
          const hitX = p.x > 0.97 || p.x < 0.02;
          const hitYZ = !isPer && (p.y > 0.98 || p.y < 0.02 || p.z > 0.98 || p.z < 0.02);
          if (p.age > p.maxAge || hitX || hitYZ) {
            seedParticle(p, isPer);
          } else {
            p.trail.push([p.x, p.y, p.z]);
            if (p.trail.length > TRAIL_LEN) p.trail.shift();
          }
        }
      }

      function render3D(ts) {
        const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000.0) : 0.016;
        lastTs = ts;
        if (state.playing) {
          playAccum += dt * state.speed;
          if (playAccum >= 0.70) {
            playAccum -= 0.70;
            setFrame((state.frameIdx + 1) % K_FRAMES.length);
          }
        }
        if (state.autoRotate) state.yaw += dt * 0.35;

        const model = MODELS[state.modelId];
        const isPer = model.boundary_mode === "periodic_yz";
        if (!currentField || currentField._id !== state.modelId || currentField._fIdx !== state.frameIdx) {
          currentField = getFrameField(state.modelId, state.frameIdx);
          currentField._id = state.modelId;
          currentField._fIdx = state.frameIdx;
        }
        if (state.showParticles) stepParticles(dt, currentField, model);

        const canvas = document.getElementById("canvas-3d");
        const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (w > 0 && h > 0) {
          const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
          if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
          const ctx = canvas.getContext("2d");
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          const cam = computeCamera(w, h);
          const drawQuad = (pts, rgb, alpha) => {
            const q = pts.map((pt) => cam.proj(pt[0], pt[1], pt[2]));
            ctx.fillStyle = rgbStr(rgb, alpha);
            ctx.beginPath();
            ctx.moveTo(q[0].sx, q[0].sy); ctx.lineTo(q[1].sx, q[1].sy);
            ctx.lineTo(q[2].sx, q[2].sy); ctx.lineTo(q[3].sx, q[3].sy);
            ctx.closePath(); ctx.fill();
          };
          drawQuad([[0,0,0],[0,1,0],[0,1,1],[0,0,1]], PAL.c1Rgb, PAL.isDark ? 0.08 : 0.06);
          drawQuad([[1,0,0],[1,1,0],[1,1,1],[1,0,1]], PAL.c3Rgb, PAL.isDark ? 0.07 : 0.05);
          if (!isPer) {
            const wallAlpha = PAL.isDark ? 0.045 : 0.032;
            drawQuad([[0,0,0],[1,0,0],[1,0,1],[0,0,1]], PAL.warnRgb, wallAlpha);
            drawQuad([[0,1,0],[1,1,0],[1,1,1],[0,1,1]], PAL.warnRgb, wallAlpha);
            drawQuad([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], PAL.warnRgb, wallAlpha);
            drawQuad([[0,0,1],[1,0,1],[1,1,1],[0,1,1]], PAL.warnRgb, wallAlpha);
          }

          const corners = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]].map((c) => cam.proj(c[0], c[1], c[2]));
          const wallEdges = [[0,3],[3,7],[7,4],[4,0],[1,2],[2,6],[6,5],[5,1]];
          const spanEdges = [[0,1],[2,3],[4,5],[6,7]];
          ctx.strokeStyle = PAL.border;
          ctx.lineWidth = isPer ? 1.2 : 1.35;
          ctx.setLineDash([]);
          ctx.beginPath();
          for (const [a, b] of (isPer ? wallEdges : wallEdges.concat(spanEdges))) {
            ctx.moveTo(corners[a].sx, corners[a].sy);
            ctx.lineTo(corners[b].sx, corners[b].sy);
          }
          ctx.stroke();
          if (isPer) {
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            for (const [a, b] of spanEdges) {
              ctx.moveTo(corners[a].sx, corners[a].sy);
              ctx.lineTo(corners[b].sx, corners[b].sy);
            }
            ctx.stroke();
            ctx.setLineDash([]);
          }

          const items = [];
          const sc = getScalarStats(currentField, model);
          updateColorbar(sc);

          if (sc) {
            const span = Math.max(1e-30, sc.maxV - sc.minV);
            if (state.fieldStyle === "slice") {
              const sIdx = state.sliceIdx, coordC = (sIdx + 0.5) * 0.125, d = 0.0625;
              for (let a = 0; a < 8; a++) {
                for (let b = 0; b < 8; b++) {
                  const ix = state.sliceAxis === "x" ? sIdx : a;
                  const iy = state.sliceAxis === "y" ? sIdx : (state.sliceAxis === "x" ? a : b);
                  const iz = state.sliceAxis === "z" ? sIdx : b;
                  const val = sc.arr[(ix << 6) | (iy << 3) | iz];
                  const t = Math.max(0, Math.min(1, (val - sc.minV) / span));
                  const ca = (a + 0.5) * 0.125, cb = (b + 0.5) * 0.125;
                  let pts;
                  if (state.sliceAxis === "x") pts = [[coordC, ca-d, cb-d],[coordC, ca+d, cb-d],[coordC, ca+d, cb+d],[coordC, ca-d, cb+d]];
                  else if (state.sliceAxis === "y") pts = [[ca-d, coordC, cb-d],[ca+d, coordC, cb-d],[ca+d, coordC, cb+d],[ca-d, coordC, cb+d]];
                  else pts = [[ca-d, cb-d, coordC],[ca+d, cb-d, coordC],[ca+d, cb+d, coordC],[ca-d, cb+d, coordC]];
                  const pp = pts.map((pt) => cam.proj(pt[0], pt[1], pt[2]));
                  const depth = (pp[0].depth + pp[1].depth + pp[2].depth + pp[3].depth) * 0.25;
                  const mag = sc.signed ? Math.abs(t - 0.5) * 2.0 : t;
                  items.push({ kind: "quad", depth, pp, fill: rgbStr(sampleColormap(t, sc.signed), 0.24 + 0.58 * mag) });
                }
              }
            } else {
              for (let ix = 0; ix < 8; ix++) for (let iy = 0; iy < 8; iy++) for (let iz = 0; iz < 8; iz++) {
                const val = sc.arr[(ix << 6) | (iy << 3) | iz];
                const t = Math.max(0, Math.min(1, (val - sc.minV) / span));
                const mag = sc.signed ? Math.abs(t - 0.5) * 2.0 : t;
                if (mag < 0.06) continue;
                const pProj = cam.proj((ix + 0.5) * 0.125, (iy + 0.5) * 0.125, (iz + 0.5) * 0.125);
                items.push({
                  kind: "voxel", depth: pProj.depth + 0.02, sx: pProj.sx, sy: pProj.sy,
                  r: (0.014 + 0.042 * mag) * pProj.k,
                  fill: rgbStr(sampleColormap(t, sc.signed), 0.07 + 0.36 * mag * mag),
                });
              }
            }
          }

          if (state.showArrows && (currentField.meta.v_norm > 1e-12 || currentField.meta.transv > 1e-12)) {
            const transvOnly = state.velMode === "transv_only";
            const tMult = state.velMode === "transv5" ? 5.0 : 1.0;
            const axX = state.fieldStyle === "slice" && state.sliceAxis === "x" ? [state.sliceIdx] : [0, 2, 4, 6];
            const axY = state.fieldStyle === "slice" && state.sliceAxis === "y" ? [state.sliceIdx] : [0, 2, 4, 6];
            const axZ = state.fieldStyle === "slice" && state.sliceAxis === "z" ? [state.sliceIdx] : [0, 2, 4, 6];

            let refMax = 1e-12;
            for (const ix of axX) for (const iy of axY) for (const iz of axZ) {
              const id = (ix << 6) | (iy << 3) | iz;
              const vx = transvOnly ? 0 : currentField.vx[id], vy = currentField.vy[id] * tMult, vz = currentField.vz[id] * tMult;
              const m = Math.sqrt(vx * vx + vy * vy + vz * vz);
              if (m > refMax) refMax = m;
            }
            if (state.scaleMode === "global" && state.velMode === "full") refMax = Math.max(refMax, model.global_v_max);
            const arrowScale = 0.16 / refMax;
            for (const ix of axX) for (const iy of axY) for (const iz of axZ) {
              const id = (ix << 6) | (iy << 3) | iz;
              const vx = transvOnly ? 0 : currentField.vx[id], vy = currentField.vy[id] * tMult, vz = currentField.vz[id] * tMult;
              const m = Math.sqrt(vx * vx + vy * vy + vz * vz);
              const t = Math.min(1, m / refMax);
              if (t < 0.03) continue;
              const x0 = (ix + 0.5) * 0.125, y0 = (iy + 0.5) * 0.125, z0 = (iz + 0.5) * 0.125;
              const p0 = cam.proj(x0, y0, z0), p1 = cam.proj(x0 + vx * arrowScale, y0 + vy * arrowScale, z0 + vz * arrowScale);
              const col = vx >= 0 ? PAL.c1Rgb : PAL.negRgb;
              items.push({ kind: "arrow", depth: (p0.depth + p1.depth) * 0.5, x0: p0.sx, y0: p0.sy, x1: p1.sx, y1: p1.sy, stroke: rgbStr(col, 0.58 + 0.38 * t), lw: 1.1 + 1.1 * t });
            }
          }

          if (state.showNeurons) {
            const wf = WORLD.frames[state.frameIdx];
            const nMid = WORLD.pos_mid.length;
            for (let q = 0; q < WORLD.pos_s.length; q++) {
              const pt = WORLD.pos_s[q], pr = cam.proj(pt[0], pt[1], pt[2]);
              const sv = wf.obs[q] || 0, mag = Math.min(1, Math.abs(sv));
              const col = sv > 0.01 ? PAL.posRgb : (sv < -0.01 ? PAL.negRgb : PAL.mutedRgb);
              items.push({ kind: "port", depth: pr.depth - 0.01, sx: pr.sx, sy: pr.sy, r: (0.014 + 0.016 * mag) * pr.k, fill: rgbStr(col, 0.35 + 0.62 * mag) });
            }
            for (let i = 0; i < nMid; i++) {
              const pt = WORLD.pos_mid[i], pr = cam.proj(pt[0], pt[1], pt[2]);
              const hv = currentField.h[i] || 0;
              items.push({ kind: "dot", depth: pr.depth, sx: pr.sx, sy: pr.sy, r: (0.0055 + 0.014 * hv) * pr.k, fill: rgbStr(mixRgb(PAL.mutedRgb, PAL.warnRgb, Math.min(1, hv * 2.2)), 0.30 + 0.70 * hv) });
            }
            for (let a = 0; a < WORLD.pos_mot.length; a++) {
              const pt = WORLD.pos_mot[a], pr = cam.proj(pt[0], pt[1], pt[2]);
              const hv = currentField.h[nMid + a] || 0;
              const isAct = currentField.meta.act === a, isTgt = wf.rdy && wf.tgt === a;
              const ringCol = isAct ? (currentField.meta.hit === 1 ? PAL.posRgb : PAL.negRgb) : (isTgt ? PAL.c1Rgb : null);
              items.push({ kind: "motor", depth: pr.depth - 0.01, sx: pr.sx, sy: pr.sy, r: (0.016 + 0.014 * hv) * pr.k, fill: rgbStr(mixRgb(PAL.c3Rgb, PAL.warnRgb, hv), 0.72 + 0.25 * hv), ring: ringCol ? rgbStr(ringCol, 0.95) : null });
            }
          }

          if (state.showParticles) {
            for (const p of particles) {
              const head = p.trail[p.trail.length - 1];
              const hp = cam.proj(head[0], head[1], head[2]);
              const projTrail = [];
              for (let i = 0; i < p.trail.length; i++) {
                const tp = p.trail[i], prev = i > 0 ? p.trail[i - 1] : null;
                const jump = prev && (Math.abs(tp[0] - prev[0]) > 0.35 || Math.abs(tp[1] - prev[1]) > 0.35 || Math.abs(tp[2] - prev[2]) > 0.35);
                const cp = cam.proj(tp[0], tp[1], tp[2]);
                projTrail.push({ sx: cp.sx, sy: cp.sy, jump });
              }
              items.push({ kind: "particle", depth: hp.depth, trail: projTrail, sx: hp.sx, sy: hp.sy, r: 0.0065 * hp.k });
            }
          }

          items.sort((a, b) => b.depth - a.depth);
          const partCol = PAL.isDark ? [125, 211, 252] : [3, 105, 161];
          for (const it of items) {
            if (it.kind === "quad") {
              ctx.fillStyle = it.fill;
              ctx.beginPath();
              ctx.moveTo(it.pp[0].sx, it.pp[0].sy); ctx.lineTo(it.pp[1].sx, it.pp[1].sy);
              ctx.lineTo(it.pp[2].sx, it.pp[2].sy); ctx.lineTo(it.pp[3].sx, it.pp[3].sy);
              ctx.closePath(); ctx.fill();
            } else if (it.kind === "voxel" || it.kind === "dot") {
              ctx.fillStyle = it.fill;
              ctx.beginPath(); ctx.arc(it.sx, it.sy, Math.max(1.2, it.r), 0, Math.PI * 2); ctx.fill();
            } else if (it.kind === "port") {
              ctx.fillStyle = it.fill;
              const s = Math.max(3, it.r * 1.7);
              ctx.fillRect(it.sx - s * 0.5, it.sy - s * 0.5, s, s);
              ctx.strokeStyle = PAL.border; ctx.lineWidth = 0.8;
              ctx.strokeRect(it.sx - s * 0.5, it.sy - s * 0.5, s, s);
            } else if (it.kind === "motor") {
              const rad = Math.max(3.5, it.r);
              ctx.fillStyle = it.fill;
              ctx.beginPath(); ctx.arc(it.sx, it.sy, rad, 0, Math.PI * 2); ctx.fill();
              if (it.ring) {
                ctx.strokeStyle = it.ring; ctx.lineWidth = 2.2;
                ctx.beginPath(); ctx.arc(it.sx, it.sy, rad + 3.2, 0, Math.PI * 2); ctx.stroke();
              }
            } else if (it.kind === "arrow") {
              ctx.strokeStyle = it.stroke; ctx.fillStyle = it.stroke; ctx.lineWidth = it.lw;
              ctx.beginPath(); ctx.moveTo(it.x0, it.y0); ctx.lineTo(it.x1, it.y1); ctx.stroke();
              const dx = it.x1 - it.x0, dy = it.y1 - it.y0, len = Math.hypot(dx, dy);
              if (len > 4) {
                const ux = dx / len, uy = dy / len, hl = Math.min(6, len * 0.42);
                ctx.beginPath();
                ctx.moveTo(it.x1, it.y1);
                ctx.lineTo(it.x1 - ux * hl - uy * hl * 0.48, it.y1 - uy * hl + ux * hl * 0.48);
                ctx.lineTo(it.x1 - ux * hl + uy * hl * 0.48, it.y1 - uy * hl - ux * hl * 0.48);
                ctx.closePath(); ctx.fill();
              }
            } else if (it.kind === "particle") {
              for (let i = 1; i < it.trail.length; i++) {
                if (it.trail[i].jump) continue;
                const frac = i / it.trail.length;
                ctx.strokeStyle = rgbStr(partCol, 0.14 + 0.58 * frac);
                ctx.lineWidth = 1.0 + 1.1 * frac;
                ctx.beginPath(); ctx.moveTo(it.trail[i - 1].sx, it.trail[i - 1].sy); ctx.lineTo(it.trail[i].sx, it.trail[i].sy); ctx.stroke();
              }
              ctx.fillStyle = rgbStr(partCol, 0.92);
              ctx.beginPath(); ctx.arc(it.sx, it.sy, Math.max(1.6, it.r), 0, Math.PI * 2); ctx.fill();
            }
          }

          ctx.font = "12px sans-serif";
          ctx.fillStyle = PAL.muted;
          ctx.textBaseline = "middle"; ctx.textAlign = "center";
          const lblS = cam.proj(-0.04, 0.5, -0.06), lblM = cam.proj(1.04, 0.5, -0.06), lblY = cam.proj(0.5, 1.07, 0), lblZ = cam.proj(0, 0, 1.07);
          ctx.fillText(isPer ? "x=0 感知壁" : "x=0 刚性感知壁", lblS.sx, lblS.sy);
          ctx.fillText(isPer ? "x=1 运动壁" : "x=1 刚性运动壁", lblM.sx, lblM.sy);
          ctx.fillText(isPer ? "+Y (周期)" : "+Y (刚性壁)", lblY.sx, lblY.sy);
          ctx.fillText(isPer ? "+Z (周期)" : "+Z (刚性壁)", lblZ.sx, lblZ.sy);
        }
        requestAnimationFrame(render3D);
      }

      function updateColorbar(sc) {
        const box = document.getElementById("colorbar-box");
        if (!sc) { box.classList.add("hidden"); return; }
        box.classList.remove("hidden");
        document.getElementById("cbar-title").textContent = `${sc.title} (${state.scaleMode === "global" ? "全寿命标尺" : "当前帧"})`;
        document.getElementById("cbar-min").textContent = fmtNum(sc.minV);
        document.getElementById("cbar-max").textContent = fmtNum(sc.maxV);
        const c0 = rgbStr(sampleColormap(0, sc.signed)), c5 = rgbStr(sampleColormap(0.5, sc.signed)), c1 = rgbStr(sampleColormap(1, sc.signed));
        document.getElementById("cbar-grad").style.background = `linear-gradient(90deg, ${c0}, ${c5}, ${c1})`;
      }

      function drawSparkline() {
        const canvas = document.getElementById("canvas-spark");
        const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (w <= 0 || h <= 0) return;
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const m = MODELS[state.modelId], frames = m.frames, n = frames.length;
        const padX = 8, padY = 16, pw = w - padX * 2, ph = h - padY - 6;
        const xAt = (i) => padX + (i / Math.max(1, n - 1)) * pw;

        ctx.strokeStyle = PAL.border; ctx.setLineDash([3, 3]);
        for (const kMark of [1200, 2400]) {
          const idx = K_FRAMES.indexOf(kMark);
          if (idx >= 0) { const x = xAt(idx); ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, h - 4); ctx.stroke(); }
        }
        ctx.setLineDash([]);

        const plotLine = (vals, minV, maxV, stroke) => {
          const sp = Math.max(1e-12, maxV - minV);
          ctx.strokeStyle = stroke; ctx.lineWidth = 1.6; ctx.beginPath();
          let started = false;
          for (let i = 0; i < n; i++) {
            const v = vals[i];
            if (v === null || v === undefined) { started = false; continue; }
            const x = xAt(i), y = padY + ph - ((v - minV) / sp) * ph;
            if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
          }
          ctx.stroke();
        };

        let vMax = 1e-12;
        for (const f of frames) if (f.v_norm > vMax) vMax = f.v_norm;
        plotLine(frames.map((f) => f.v_norm), 0, vMax, PAL.c1);
        plotLine(frames.map((f) => f.acc), 0, 1.0, PAL.c3);
        if (m.has_dye) {
          plotLine(frames.map((f) => f.dp_sat), 0, 1.0, PAL.c2);
          document.getElementById("spark-extra-tag").textContent = "正染色饱和 dp_sat";
        } else {
          let cMax = 1e-12;
          for (const f of frames) if ((f.curl_rms || 0) > cMax) cMax = f.curl_rms;
          plotLine(frames.map((f) => f.curl_rms || 0), 0, cMax, PAL.c2);
          document.getElementById("spark-extra-tag").textContent = "三维涡量 curl_rms";
        }

        const cx = xAt(state.frameIdx);
        ctx.strokeStyle = PAL.fg; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(cx, 2); ctx.lineTo(cx, h - 2); ctx.stroke();
      }

      function renderTelemetry() {
        const m = MODELS[state.modelId], f = m.frames[state.frameIdx], wf = WORLD.frames[state.frameIdx];
        const bText = m.boundary_mode === "closed_box" ? "6壁封闭盒 [0,1]^3" : "Y/Z 周期环面边界";
        const fText = m.forcing_mode === "closed_loop_neuron_body_force" ? "闭环神经体力" : "开环感觉壁泵";
        document.getElementById("hdr-badge-boundary").textContent = bText;
        document.getElementById("hdr-badge-forcing").textContent = fText;
        document.getElementById("hdr-badge-score").textContent = `EVAL-1200: ${m.eval_1200_late3.toFixed(4)} · 2400: ${m.eval_2400_late3.toFixed(4)}`;
        document.getElementById("hdr-badge-frz").textContent = `冻结流场 frz: ${m.frz_delta >= 0 ? "+" : ""}${m.frz_delta.toFixed(4)}`;
        document.getElementById("hud-overlay-title").textContent = `${m.label} · k = ${f.k} · Era ${f.era}`;
        document.getElementById("hud-overlay-sub").textContent = `v_norm=${fmtNum(f.v_norm)} · curl=${fmtNum(f.curl_rms)} · vx_align=${fmtNum(f.vx_align)}`;
        document.getElementById("lbl-frame").textContent = `帧 ${state.frameIdx}/${K_FRAMES.length - 1} · k=${f.k}`;
        const rng = document.getElementById("rng-frame");
        rng.max = String(K_FRAMES.length - 1);
        rng.value = String(state.frameIdx);

        let decText = "出生静止态";
        if (f.k > 0) decText = wf.rdy ? `动作 M${f.act} / 目标 M${wf.tgt} · ${f.hit === 1 ? "命中✓" : "未中✗"}` : `非计分步 (act=M${f.act})`;
        document.getElementById("tel-decision").textContent = decText;

        const cards = [
          ["试次 k / Era", `${f.k} / Era ${f.era}`],
          ["近 50 步命中率", f.acc === null ? "—" : `${(f.acc * 100).toFixed(1)}%`],
          ["神经元流速 v_norm", fmtNum(f.v_norm)],
          ["三维涡量 curl_rms", fmtNum(f.curl_rms)],
          ["空间散度 spatial_div", fmtNum(f.spatial_div)],
          ["轴向能量占比 vx_E", f.vx_efrac === undefined ? "—" : `${(f.vx_efrac * 100).toFixed(1)}%`],
          ["网格平均 |p|", fmtNum(f.p_abs_mean)],
          ["突触范数 W_rms", fmtNum(f.W_rms)],
        ];
        document.getElementById("tel-grid").innerHTML = cards
          .map(([k, v]) => `<div class="rounded-lg border border-[var(--border)] bg-[var(--background)] px-2.5 py-1.5"><div class="text-xs text-[var(--muted-foreground)]">${k}</div><div class="font-mono font-semibold">${v}</div></div>`)
          .join("");

        const dyeBox = document.getElementById("tel-dye-box");
        dyeBox.classList.toggle("hidden", !m.has_dye);
        if (m.has_dye) {
          const dCards = [
            ["正染色峰值 / 饱和", `${fmtNum(f.dp_max)} / ${fmtNum(f.dp_sat)}`],
            ["负染色峰值 / 饱和", `${fmtNum(f.dm_max)} / ${fmtNum(f.dm_sat)}`],
            ["m_dye ± 空间 std", `${fmtNum(f.m_dye)} ± ${fmtNum(f.m_std)}`],
            ["动态直控 u_bias", fmtNum(f.u_bias)],
          ];
          document.getElementById("tel-dye-grid").innerHTML = dCards
            .map(([k, v]) => `<div class="rounded-lg border border-[var(--border)] bg-[var(--background)] px-2.5 py-1.5"><div class="text-xs text-[var(--muted-foreground)]">${k}</div><div class="font-mono font-semibold">${v}</div></div>`)
            .join("");
        }

        document.querySelectorAll(".ms-btn").forEach((b) => {
          const act = Number(b.dataset.k) === f.k;
          b.classList.toggle("bg-[var(--primary)]", act);
          b.classList.toggle("text-[var(--primary-foreground)]", act);
        });
      }

      function renderModelMeta() {
        const m = MODELS[state.modelId];
        document.getElementById("ind-title").textContent = m.label;
        document.getElementById("ind-eval").textContent = `1200: ${m.eval_1200_late3.toFixed(4)} · 2400: ${m.eval_2400_late3.toFixed(4)}`;
        document.getElementById("ind-note").textContent = m.diag_note || "—";

        const causal = [
          ["冻结流场 frz", `${m.frz_delta >= 0 ? "+" : ""}${m.frz_delta.toFixed(4)}`],
          ["去神经体力 zeroF", m.zf_delta === null || m.zf_delta === undefined ? "不适用 (开环)" : `${m.zf_delta >= 0 ? "+" : ""}${m.zf_delta.toFixed(4)}`],
          ["试次流向离散度", fmtNum(m.dir_disp)],
          ["空间方向散度 (均)", fmtNum(m.spatial_div)],
          ["三维涡量 curl (均)", fmtNum(m.curl_rms)],
          ["跨 Era0→1 流场变化", fmtNum(m.era_shift_01)],
        ];
        if (Array.isArray(m.extra_ablations)) {
          for (const ex of m.extra_ablations) {
            causal.push([ex.name, `${ex.delta >= 0 ? "+" : ""}${ex.delta.toFixed(4)}`]);
          }
        }
        document.getElementById("causal-badges").innerHTML = causal
          .map(([k, v]) => `<div class="rounded bg-[var(--background)] border border-[var(--border)] px-2 py-1"><div class="text-xs text-[var(--muted-foreground)]">${k}</div><div class="font-semibold">${v}</div></div>`)
          .join("");

        const pairs = Object.entries(m.genome).map(([k, v]) => `<div class="flex justify-between gap-1 px-2 py-1 rounded bg-[var(--background)] border border-[var(--border)]"><span class="text-[var(--muted-foreground)] truncate">${k}</span><span class="font-semibold">${fmtNum(v)}</span></div>`);
        document.getElementById("genome-grid").innerHTML = pairs.join("");
      }

      function renderSwitchers() {
        const groupBox = document.getElementById("group-tabs");
        groupBox.innerHTML = "";
        const allBtn = document.createElement("button");
        allBtn.dataset.gid = "ALL";
        allBtn.className = "grp-tab px-2.5 py-1 rounded-lg border border-[var(--border)] cursor-pointer transition-colors";
        allBtn.textContent = `全部 (${MODEL_ORDER.length})`;
        allBtn.onclick = () => { state.groupFilter = "ALL"; renderSwitchers(); };
        groupBox.appendChild(allBtn);

        for (const g of GROUPS) {
          const b = document.createElement("button");
          b.dataset.gid = g.id;
          b.className = "grp-tab px-2.5 py-1 rounded-lg border border-[var(--border)] cursor-pointer transition-colors";
          b.textContent = g.label;
          b.onclick = () => {
            state.groupFilter = g.id;
            const cur = MODELS[state.modelId];
            if (!cur || cur.group !== g.id) {
              const firstId = MODEL_ORDER.find((id) => MODELS[id].group === g.id);
              if (firstId) setModel(firstId);
            }
            renderSwitchers();
          };
          groupBox.appendChild(b);
        }

        const pillBox = document.getElementById("model-pills");
        pillBox.innerHTML = "";
        for (const id of MODEL_ORDER) {
          const m = MODELS[id];
          if (state.groupFilter !== "ALL" && m.group !== state.groupFilter) continue;
          const b = document.createElement("button");
          b.dataset.mid = id;
          b.className = "model-pill px-2.5 py-1 rounded-full border border-[var(--border)] cursor-pointer transition-colors";
          b.textContent = state.groupFilter === "ALL" ? m.short_label : m.label;
          b.onclick = () => setModel(id);
          pillBox.appendChild(b);
        }

        const gInfo = GROUPS.find((g) => g.id === state.groupFilter);
        document.getElementById("group-desc").textContent = gInfo ? gInfo.desc : "跨版本全部演化个体横向切换";
        syncButtons();
      }

      function syncButtons() {
        const mCur = MODELS[state.modelId];
        document.querySelectorAll(".grp-tab").forEach((b) => {
          const act = b.dataset.gid === state.groupFilter;
          b.classList.toggle("bg-[var(--secondary)]", act);
          b.classList.toggle("font-semibold", act);
        });
        document.querySelectorAll(".model-pill").forEach((b) => {
          const act = b.dataset.mid === state.modelId;
          b.classList.toggle("bg-[var(--primary)]", act);
          b.classList.toggle("text-[var(--primary-foreground)]", act);
        });
        document.querySelectorAll(".vmode-btn").forEach((b) => {
          const act = b.dataset.vmode === state.velMode;
          b.classList.toggle("bg-[var(--secondary)]", act);
          b.classList.toggle("font-semibold", act);
        });
        document.querySelectorAll(".scalar-btn").forEach((b) => {
          const isDyeBtn = b.dataset.scalar === "dp" || b.dataset.scalar === "dm";
          b.classList.toggle("hidden", isDyeBtn && !mCur.has_dye);
          const act = b.dataset.scalar === state.scalarMode;
          b.classList.toggle("bg-[var(--primary)]", act);
          b.classList.toggle("text-[var(--primary-foreground)]", act);
        });
        document.querySelectorAll(".fstyle-btn").forEach((b) => {
          const act = b.dataset.fstyle === state.fieldStyle;
          b.classList.toggle("bg-[var(--secondary)]", act);
          b.classList.toggle("font-semibold", act);
        });
        document.querySelectorAll(".scale-btn").forEach((b) => {
          const act = b.dataset.scale === state.scaleMode;
          b.classList.toggle("bg-[var(--secondary)]", act);
          b.classList.toggle("font-semibold", act);
        });
        document.querySelectorAll(".saxis-btn").forEach((b) => {
          const act = b.dataset.saxis === state.sliceAxis;
          b.classList.toggle("bg-[var(--primary)]", act);
          b.classList.toggle("text-[var(--primary-foreground)]", act);
        });
        const sCtrl = document.getElementById("slice-controls");
        sCtrl.classList.toggle("hidden", state.fieldStyle !== "slice");
        sCtrl.classList.toggle("flex", state.fieldStyle === "slice");
        document.getElementById("lbl-slice").textContent = `层 ${state.sliceIdx}/7`;
      }

      function setFrame(idx) {
        state.frameIdx = Math.max(0, Math.min(K_FRAMES.length - 1, idx));
        currentField = getFrameField(state.modelId, state.frameIdx);
        currentField._id = state.modelId;
        currentField._fIdx = state.frameIdx;
        renderTelemetry();
        drawSparkline();
      }

      function setModel(id) {
        state.modelId = id;
        const m = MODELS[id];
        if (!m.has_dye && (state.scalarMode === "dp" || state.scalarMode === "dm")) {
          state.scalarMode = "vmag";
        }
        const isPer = m.boundary_mode === "periodic_yz";
        for (const p of particles) seedParticle(p, isPer);
        currentField = getFrameField(state.modelId, state.frameIdx);
        currentField._id = state.modelId;
        currentField._fIdx = state.frameIdx;
        renderModelMeta();
        renderTelemetry();
        syncButtons();
        drawSparkline();
      }

      function initMilestones() {
        const bar = document.getElementById("milestone-bar");
        const candidates = [
          [0, "k=0"], [1, "k=1"], [8, "k=8"], [100, "k=100"], [101, "k=101"], [102, "k=102"], [103, "k=103"],
          [1200, "Era1 k=1200"], [2400, "Era2 k=2400"], [3600, "终局 k=3600"],
        ];
        bar.innerHTML = '<span class="text-[var(--muted-foreground)] mr-1">关键时刻:</span>';
        for (const [kVal, txt] of candidates) {
          if (!K_FRAMES.includes(kVal)) continue;
          const b = document.createElement("button");
          b.dataset.k = String(kVal);
          b.className = "ms-btn px-2 py-0.5 rounded border border-[var(--border)] cursor-pointer";
          b.textContent = txt;
          b.onclick = () => { const idx = K_FRAMES.indexOf(kVal); if (idx >= 0) setFrame(idx); };
          bar.appendChild(b);
        }
      }

      document.getElementById("hdr-title").textContent = META.title || "MAC NS 统一 3D 流场看板";
      document.getElementById("hdr-sub").textContent = META.subtitle || "";

      const c3d = document.getElementById("canvas-3d");
      let dragging = false, lastX = 0, lastY = 0;
      c3d.addEventListener("mousedown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; state.autoRotate = false; document.getElementById("chk-autorot").checked = false; });
      window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lastX, dy = e.clientY - lastY;
        lastX = e.clientX; lastY = e.clientY;
        state.yaw -= dx * 0.008;
        state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.008));
      });
      window.addEventListener("mouseup", () => { dragging = false; });
      c3d.addEventListener("wheel", (e) => { e.preventDefault(); state.zoom = Math.max(0.65, Math.min(2.35, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08))); }, { passive: false });
      c3d.addEventListener("dblclick", () => { state.yaw = -1.05; state.pitch = 0.40; state.zoom = 1.05; });
      c3d.addEventListener("touchstart", (e) => { if (e.touches.length === 1) { dragging = true; lastX = e.touches[0].clientX; lastY = e.touches[0].clientY; state.autoRotate = false; document.getElementById("chk-autorot").checked = false; } }, { passive: true });
      c3d.addEventListener("touchmove", (e) => { if (!dragging || e.touches.length !== 1) return; e.preventDefault(); const dx = e.touches[0].clientX - lastX, dy = e.touches[0].clientY - lastY; lastX = e.touches[0].clientX; lastY = e.touches[0].clientY; state.yaw -= dx * 0.008; state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.008)); }, { passive: false });
      c3d.addEventListener("touchend", () => { dragging = false; });

      document.querySelectorAll(".cam-btn").forEach((b) => {
        b.onclick = () => {
          const m = b.dataset.cam; state.autoRotate = false; document.getElementById("chk-autorot").checked = false;
          if (m === "iso") { state.yaw = -1.05; state.pitch = 0.40; state.zoom = 1.05; }
          else if (m === "xy") { state.yaw = -Math.PI / 2; state.pitch = 1.44; state.zoom = 1.05; }
          else if (m === "xz") { state.yaw = -Math.PI / 2; state.pitch = 0.0; state.zoom = 1.08; }
          else if (m === "yz") { state.yaw = Math.PI - 0.02; state.pitch = 0.03; state.zoom = 1.08; }
        };
      });
      document.querySelectorAll(".vmode-btn").forEach((b) => { b.onclick = () => { state.velMode = b.dataset.vmode; syncButtons(); }; });
      document.querySelectorAll(".scalar-btn").forEach((b) => { b.onclick = () => { state.scalarMode = b.dataset.scalar; syncButtons(); }; });
      document.querySelectorAll(".fstyle-btn").forEach((b) => { b.onclick = () => { state.fieldStyle = b.dataset.fstyle; syncButtons(); }; });
      document.querySelectorAll(".scale-btn").forEach((b) => { b.onclick = () => { state.scaleMode = b.dataset.scale; syncButtons(); }; });
      document.querySelectorAll(".saxis-btn").forEach((b) => { b.onclick = () => { state.sliceAxis = b.dataset.saxis; syncButtons(); }; });
      document.getElementById("rng-slice").oninput = (e) => { state.sliceIdx = Number(e.target.value); syncButtons(); };
      document.getElementById("chk-particles").onchange = (e) => { state.showParticles = e.target.checked; };
      document.getElementById("chk-arrows").onchange = (e) => { state.showArrows = e.target.checked; };
      document.getElementById("chk-neurons").onchange = (e) => { state.showNeurons = e.target.checked; };
      document.getElementById("chk-autorot").onchange = (e) => { state.autoRotate = e.target.checked; };

      const speeds = [0.5, 1, 2, 4]; let spIdx = 1;
      document.getElementById("btn-play").onclick = () => { state.playing = !state.playing; document.getElementById("btn-play").textContent = state.playing ? "暂停" : "播放"; };
      document.getElementById("btn-prev").onclick = () => { state.playing = false; document.getElementById("btn-play").textContent = "播放"; setFrame(state.frameIdx - 1); };
      document.getElementById("btn-next").onclick = () => { state.playing = false; document.getElementById("btn-play").textContent = "播放"; setFrame(state.frameIdx + 1); };
      document.getElementById("btn-speed").onclick = () => { spIdx = (spIdx + 1) % speeds.length; state.speed = speeds[spIdx]; document.getElementById("btn-speed").textContent = `${state.speed}×`; };
      document.getElementById("rng-frame").oninput = (e) => { state.playing = false; document.getElementById("btn-play").textContent = "播放"; setFrame(Number(e.target.value)); };
      document.getElementById("canvas-spark").addEventListener("click", (e) => {
        const rect = e.target.getBoundingClientRect();
        setFrame(Math.round(Math.max(0, Math.min(1, (e.clientX - rect.left - 8) / Math.max(1, rect.width - 16))) * (K_FRAMES.length - 1)));
      });
      window.addEventListener("resize", drawSparkline);
      window.addEventListener("themechange", () => { refreshPalette(); drawSparkline(); });

      refreshPalette();
      initMilestones();
      renderSwitchers();
      setModel(state.modelId);
      setFrame(state.frameIdx);
      requestAnimationFrame(render3D);
    })();
  </script>
</body>
</html>
"""


def render_unified_flow_html(payload: dict[str, Any]) -> str:
    """Render a self-contained interactive 3D HTML dashboard from an extracted ``mac_ns_flow_v2`` payload."""
    meta = payload.get("meta", {})
    if meta.get("schema_version") != "mac_ns_flow_v2":
        raise ValueError(f"Unexpected payload schema_version={meta.get('schema_version')!r}")
    title_raw = str(meta.get("title") or "MAC Navier-Stokes 统一 3D 流场对比浏览器")
    title_esc = title_raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    payload_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__HTML_TITLE__", title_esc).replace("__FLOW3D_PAYLOAD_JSON__", payload_json)


def _split_spec_fields(spec_str: str) -> list[str]:
    """Split colon-separated `--spec` fields while preserving Windows drive prefixes (e.g. ``C:\\...``)."""
    raw_parts = spec_str.split(":")
    merged: list[str] = []
    i = 0
    while i < len(raw_parts):
        tok = raw_parts[i]
        if len(tok) == 1 and tok.isalpha() and i + 1 < len(raw_parts) and (
            raw_parts[i + 1].startswith("\\") or raw_parts[i + 1].startswith("/")
        ):
            merged.append(f"{tok}:{raw_parts[i + 1]}")
            i += 2
        else:
            merged.append(tok)
            i += 1
    if len(merged) > 8:
        merged = merged[:7] + [":".join(merged[7:])]
    return merged


def _parse_custom_spec(spec_str: str) -> ModelTrajectorySpec:
    """Parse ``variant_id:ckpt:results_json:seed[:model_id[:group[:label[:diag_note]]]]``."""
    parts = _split_spec_fields(spec_str)
    if len(parts) < 4:
        raise ValueError(f"--spec requires at least 'variant_id:ckpt:results_json:seed', got {spec_str!r}")
    variant_id, ckpt_s, res_s, seed_s = parts[0], parts[1], parts[2], parts[3]
    seed = int(seed_s)
    adapter = get_mac_ns_variant(variant_id)
    model_id = parts[4] if len(parts) >= 5 and parts[4] else f"{variant_id}_s{seed}"
    group = parts[5] if len(parts) >= 6 and parts[5] else adapter.spec.version_group
    label = parts[6] if len(parts) >= 7 and parts[6] else f"{model_id} ({adapter.spec.display_name})"
    note = parts[7] if len(parts) >= 8 and parts[7] else f"自定义模型 {model_id} ({adapter.spec.variant_id}, seed={seed})"
    return ModelTrajectorySpec(
        model_id=model_id,
        variant_id=variant_id,
        seed=seed,
        group=group,
        label=label,
        short_label=model_id,
        ckpt_path=Path(ckpt_s),
        results_json_path=Path(res_s),
        diag_note=note,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract MAC NS trajectories and render unified 3D interactive HTML dashboard.")
    parser.add_argument("--preset", choices=("all", "v4_vs_v3", "champions"), default="all", help="Built-in model set preset")
    parser.add_argument("--spec", action="append", default=[], help="Custom model spec 'variant_id:ckpt:results_json:seed[:model_id[:group[:label[:diag_note]]]]'")
    parser.add_argument("--out", default="", help="Output HTML path (defaults to docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html)")
    parser.add_argument("--payload-out", default="", help="Optional intermediate JSON payload path")
    parser.add_argument("--world-seed", type=int, default=int(v2.EVAL_WORLD_SEEDS[0]), help="Eval world seed (default: first EVAL_WORLD_SEEDS)")
    parser.add_argument("--default-model", default="", help="Initial active model_id in the HTML viewer")
    parser.add_argument("--device", default="", help="Torch device (e.g. cuda:0 or cpu)")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    dev = torch.device(args.device) if args.device else None

    if args.spec:
        specs = [_parse_custom_spec(s) for s in args.spec]
        def_id = args.default_model or specs[0].model_id
    else:
        specs, def_id = default_mac_ns_specs(repo_root, preset=args.preset)
        if args.default_model:
            def_id = args.default_model

    print(f"Extracting {len(specs)} MAC NS models (default={def_id}) on world_seed={args.world_seed} ...", flush=True)
    payload = extract_unified_payload(specs, world_seed=args.world_seed, device=dev, default_model_id=def_id)

    if args.payload_out:
        p_out = Path(args.payload_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print(f"Saved payload JSON: {p_out} ({p_out.stat().st_size} bytes)", flush=True)

    html_str = render_unified_flow_html(payload)
    out_path = Path(args.out) if args.out else (repo_root / "docs" / "evidence" / "mac-ns-fluid-v1" / "flow_3d_unified.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_str, encoding="utf-8")
    print(f"Saved unified HTML: {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
