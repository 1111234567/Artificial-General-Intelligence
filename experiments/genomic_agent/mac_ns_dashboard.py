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
from experiments.genomic_agent import mac_ns_v6_ioflow as v6
from experiments.genomic_agent import mac_ns_v7_pure as v7
from experiments.genomic_agent.mac_ns_interface import (
    MacNSAdapter,
    get_mac_ns_variant,
)

DEFAULT_K_FRAMES: tuple[int, ...] = (
    0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 60, 100, 101, 102, 103,
    300, 600, 1199, 1200, 1201, 1204, 1210, 1250, 1800, 2399, 2400, 2401, 2404, 2420, 3000, 3600,
)

GROUP_CATALOG: dict[str, dict[str, str]] = {
    "V7": {
        "id": "V7",
        "label": "V7 纯净 NS (16³, 14D)",
        "desc": "14D 纯不可压缩 Chorin 投影 + 16³ 封闭盒 + 768/K=8 局部图 + 零暗自激 (mirror_a4 盲测 24.08%/24.62%，omit_S=0.0%)",
    },
    "V6_16": {
        "id": "V6_16",
        "label": "V6 16³ Mirror A",
        "desc": "29D 16³ 封闭盒 768/K=32 在旧 2 类不平衡 Mirror A 的诊断对照（50% 盲猜天花板）",
    },
    "V6_A": {
        "id": "V6_A",
        "label": "V6 Mirror A (8³)",
        "desc": "29D 8³ 封闭盒 192/K=32 在旧 Mirror A 的 3 种子诊断对照（揭示 50% 盲猜与 v_sat/c_s 退化）",
    },
    "V6": {
        "id": "V6",
        "label": "V6 虚空源汇 (Mirror S)",
        "desc": "29D 8³ 六壁封闭盒 + S(x=0)/M(x=1) 虚空流源汇 (4 基因) + 中层体力（56.33% / 59.85%）",
    },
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
    world_tag: str = "mirror_s_long"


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
        *,
        world_tag: str = "mirror_s_long",
        ckpt_relpath: str | None = None,
        results_relpath: str | None = None,
    ) -> ModelTrajectorySpec:
        adapter = get_mac_ns_variant(variant_id)
        rel = results_relpath if results_relpath is not None else adapter.spec.default_results_relpath
        res_path = (ev_dir / rel) if (ev_dir / rel).is_file() else (data_dir / rel)
        ckpt_path = (
            (data_dir / ckpt_relpath)
            if ckpt_relpath is not None
            else (data_dir / adapter.spec.default_ckpt_dir_relpath / adapter.spec.default_ckpt_pattern.format(seed=seed))
        )
        return ModelTrajectorySpec(
            model_id=model_id,
            variant_id=variant_id,
            seed=seed,
            group=group,
            label=label,
            short_label=short_label,
            ckpt_path=ckpt_path,
            results_json_path=res_path,
            diag_note=diag_note,
            world_tag=world_tag,
        )

    catalog: dict[str, ModelTrajectorySpec] = {
        "V7_0": _mk(
            "V7_0", "v7_pure_768", 0, "V7",
            "V7_s0 (16³ 纯净NS★)", "V7_s0 纯NS★",
            "14D 纯不可压缩 Chorin 投影（16³ / 768 / K=8 纯局部，mirror_a4 平衡四选一：EVAL-1200=0.2408, 2400=0.2462, D=55）。"
            "零暗自激（omit_sensory=0.00%），盒内维持强 3D 湍涡 v=(1.07/1.01/0.73), curl=12.71, sp_dir_div=0.990；"
            "去 IO 流掉 -24.08%，冻结流场掉 -11.48%，去中层体力掉 -5.13%，屏蔽 Cue1 掉 -0.79%。",
            world_tag="mirror_a4",
        ),
        "V6G16_0": _mk(
            "V6G16_0", "v6_grid16_768", 0, "V6_16",
            "V6G16_s0 (16³ 768/K32 Mirror A)", "V6_16 s0",
            "16³ 768/K=32 在旧 2 类不平衡 Mirror A 上的诊断个体（EVAL-1200=0.4885, 2400=0.4936, D=1）。"
            "演化将 c_s=0, nu=0, gamma_p=0 关闭流场驱动（v=0, curl=0），omit_cue1=+0.38% 证实其利用二分类不平衡走 50% 盲猜捷径。",
            world_tag="mirror_a",
        ),
        "V6A_0": _mk(
            "V6A_0", "v6_ioflow_192", 0, "V6_A",
            "V6A_s0 (8³ Mirror A 强涡解耦)", "V6A_s0 强涡",
            "8³ 192/K=32 在旧 Mirror A 的 seed 0（EVAL-1200=0.4811, 2400=0.4927, D=1）。"
            "盒内自发形成高速三维涡旋（v=16.06, curl=139.75, sp_dir_div=0.949），但演化将 v_sat=4.35e10, beta_flow_pl=0 解耦神经路由（冻结 +0.60%，zero_io=0.00%，omit_cue1=+0.77%）。",
            world_tag="mirror_a",
            ckpt_relpath="ioflow_v6_runs/ioflow_box192_k32_mirror_a_s0.pt",
            results_relpath="ioflow_v6_runs/ns_mac_v6_box192_k32_mirror_a_results.json",
        ),
        "V6A_1": _mk(
            "V6A_1", "v6_ioflow_192", 1, "V6_A",
            "V6A_s1 (8³ Mirror A 停流盲猜)", "V6A_s1 停流",
            "8³ 192/K=32 在旧 Mirror A 的 seed 1（EVAL-1200=0.4939, 2400=0.4997, D=1）。"
            "演化将 c_s=0, nu=0 彻底关闭流场（v=0, curl=0），冻结/去流均 0.00% 变化，停留在 50% 盲猜上限。",
            world_tag="mirror_a",
            ckpt_relpath="ioflow_v6_runs/ioflow_box192_k32_mirror_a_s1.pt",
            results_relpath="ioflow_v6_runs/ns_mac_v6_box192_k32_mirror_a_results.json",
        ),
        "V6A_2": _mk(
            "V6A_2", "v6_ioflow_192", 2, "V6_A",
            "V6A_s2 (8³ Mirror A 停流盲猜)", "V6A_s2 停流",
            "8³ 192/K=32 在旧 Mirror A 的 seed 2（EVAL-1200=0.4919, 2400=0.4910, D=1）。"
            "mu_visc=0、流场趋零（v=0, curl=0），冻结与去流变化均为 0.00%，omit_cue1=-0.86%。",
            world_tag="mirror_a",
            ckpt_relpath="ioflow_v6_runs/ioflow_box192_k32_mirror_a_s2.pt",
            results_relpath="ioflow_v6_runs/ns_mac_v6_box192_k32_mirror_a_results.json",
        ),
        "V6_2": _mk(
            "V6_2", "v6_ioflow_192", 2, "V6",
            "V6_s2 (瞬时Stokes势流★)", "V6_s2 势流★",
            "准静态 Stokes 势流指南针（EVAL-1200=0.5611, 2400=0.6033, D=31）：nu=0.99, gamma_p=0.99, mu_visc=607.6，零涡量零记忆，每拍直接用 S 入流/M 出流在盒内拉出线性压差，前向有效边权 93.1%（去 IO 流暴跌 -24.50%，去中层体力仅 -0.06%）。",
        ),
        "V6_1": _mk(
            "V6_1", "v6_ioflow_192", 1, "V6",
            "V6_s1 (无粘壁面强流)", "V6_s1 压积聚",
            "无粘壁面强流体制（EVAL-1200=0.5724, 2400=0.5982, D=80）：nu≈0, gamma_p=0, beta_flow_pl=0，关闭流场可塑性门控，仅凭单位方向矢量 c_alpha*(v_hat·u_ij) 路由；感/动壁速度高而盒心接近零（去 IO 流 -24.68%）。",
        ),
        "V6_0": _mk(
            "V6_0", "v6_ioflow_192", 0, "V6",
            "V6_s0 (有粘平流环流)", "V6_s0 平流",
            "有粘平流环流体制（EVAL-1200=0.5563, 2400=0.5940, D=46）：唯一保留温和粘度/平流（mu_visc=0.265, mu_adv=5.67, curl=0.161）和微弱流场门控（beta=0.075）的 V6 种子；去 IO 流掉 -22.62%，去中层体力仅 -0.75%。",
        ),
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
        order = [
            "V7_0", "V6G16_0", "V6A_0", "V6A_1", "V6A_2",
            "V6_2", "V6_1", "V6_0",
            "V4_2", "V4_1", "V4_0",
            "V3_1", "V3_2", "V3_0",
            "C_2", "C_0", "C_1",
            "B_0", "B_1", "B_2",
            "A_0", "A_1", "A_2",
        ]
        default_id = "V7_0"
    elif preset == "v7_vs_v6":
        order = ["V7_0", "V6G16_0", "V6A_0", "V6_2", "V6_0"]
        default_id = "V7_0"
    elif preset == "v6_vs_v4":
        order = ["V6_2", "V6_1", "V6_0", "V4_2", "V4_1", "V3_1"]
        default_id = "V6_2"
    elif preset == "v4_vs_v3":
        order = ["V4_2", "V4_1", "V4_0", "V3_1"]
        default_id = "V4_2"
    elif preset == "champions":
        order = ["V7_0", "V6_2", "V6_1", "V4_2", "V4_1", "V3_1", "V3_2", "C_2", "A_0"]
        default_id = "V7_0"
    else:
        raise ValueError(f"Unknown preset={preset!r}; expected 'all', 'v7_vs_v6', 'v6_vs_v4', 'v4_vs_v3', or 'champions'")

    return [catalog[k] for k in order], default_id


def _extract_ablations(m12: dict[str, Any]) -> tuple[float | None, float | None, list[dict[str, Any]]]:
    frz_node = m12.get("frozen_fluid_1200")
    frz = round(float(frz_node["delta_vs_full"]["diff_mean"]), 4) if isinstance(frz_node, dict) and "delta_vs_full" in frz_node else None
    zf_node = m12.get("zero_force_1200")
    zf = round(float(zf_node["delta_vs_full"]["diff_mean"]), 4) if isinstance(zf_node, dict) and "delta_vs_full" in zf_node else None
    extras: list[dict[str, Any]] = []
    extra_keys = (
        ("zero_io_only_1200", "去 IO 流 zero_io"),
        ("zero_mid_force_only_1200", "去中层体力 zero_mid"),
        ("zero_all_forcing_1200", "全去流 zero_all"),
        ("omit_cue1_1200", "屏蔽 Cue1 (omit_cue1)"),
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


def _curl_max_on_grid(
    ux: np.ndarray, uy: np.ndarray, uz: np.ndarray, boundary_mode: str, grid_n: int = 8
) -> float:
    gn = int(grid_n)
    inv1 = float(gn)
    inv2 = 0.5 * float(gn)
    u3 = ux.reshape(gn, gn, gn)
    v3 = uy.reshape(gn, gn, gn)
    w3 = uz.reshape(gn, gn, gn)

    # x always has solid sensory/motor end walls
    dvdx = np.empty_like(v3)
    dwdx = np.empty_like(w3)
    dvdx[0] = (v3[1] - v3[0]) * inv1
    dvdx[-1] = (v3[-1] - v3[-2]) * inv1
    dvdx[1:-1] = (v3[2:] - v3[:-2]) * inv2
    dwdx[0] = (w3[1] - w3[0]) * inv1
    dwdx[-1] = (w3[-1] - w3[-2]) * inv1
    dwdx[1:-1] = (w3[2:] - w3[:-2]) * inv2

    if boundary_mode == "periodic_yz":
        dudy = (np.roll(u3, -1, axis=1) - np.roll(u3, 1, axis=1)) * inv2
        dwdy = (np.roll(w3, -1, axis=1) - np.roll(w3, 1, axis=1)) * inv2
        dudz = (np.roll(u3, -1, axis=2) - np.roll(u3, 1, axis=2)) * inv2
        dvdz = (np.roll(v3, -1, axis=2) - np.roll(v3, 1, axis=2)) * inv2
    else:
        dudy = np.empty_like(u3)
        dwdy = np.empty_like(w3)
        dudy[:, 0, :] = (u3[:, 1, :] - u3[:, 0, :]) * inv1
        dudy[:, -1, :] = (u3[:, -1, :] - u3[:, -2, :]) * inv1
        dudy[:, 1:-1, :] = (u3[:, 2:, :] - u3[:, :-2, :]) * inv2
        dwdy[:, 0, :] = (w3[:, 1, :] - w3[:, 0, :]) * inv1
        dwdy[:, -1, :] = (w3[:, -1, :] - w3[:, -2, :]) * inv1
        dwdy[:, 1:-1, :] = (w3[:, 2:, :] - w3[:, :-2, :]) * inv2

        dudz = np.empty_like(u3)
        dvdz = np.empty_like(v3)
        dudz[:, :, 0] = (u3[:, :, 1] - u3[:, :, 0]) * inv1
        dudz[:, :, -1] = (u3[:, :, -1] - u3[:, :, -2]) * inv1
        dudz[:, :, 1:-1] = (u3[:, :, 2:] - u3[:, :, :-2]) * inv2
        dvdz[:, :, 0] = (v3[:, :, 1] - v3[:, :, 0]) * inv1
        dvdz[:, :, -1] = (v3[:, :, -1] - v3[:, :, -2]) * inv1
        dvdz[:, :, 1:-1] = (v3[:, :, 2:] - v3[:, :, :-2]) * inv2

    cx = dwdy - dvdz
    cy = dudz - dwdx
    cz = dvdx - dudy
    return _finite(float(np.sqrt(cx * cx + cy * cy + cz * cz).max()), "curl_max")


def _extract_top_syn_edges(
    adapter: MacNSAdapter,
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    p_dim: int,
    boundary_mode: str,
    top_k: int = 160,
) -> list[list[Any]]:
    """Extract top-K strongest directed effective synapses `[src, dst, g_norm, dx, dist, sign_w]`."""
    adapter.sync_W_T(sb, pb)
    g_idx0 = int(pb["geom_id_b"][0].item())
    pos0 = pb["pos_src_u"][g_idx0].detach().cpu().numpy().astype(np.float64)
    nb0 = pb["syn_nb_uT"][g_idx0].transpose(0, 1).detach().cpu().numpy()
    W0 = sb["W_T"][0].transpose(0, 1).detach().cpu().numpy().astype(np.float64)
    vel0 = np.stack(
        [
            sb["vel_x"][0].detach().cpu().numpy(),
            sb["vel_y"][0].detach().cpu().numpy(),
            sb["vel_z"][0].detach().cpu().numpy(),
        ],
        axis=-1,
    ).astype(np.float64)

    d_vec0 = pos0[p_dim:, None, :] - pos0[nb0]
    if boundary_mode == "periodic_yz":
        d_vec0[..., 1:] = d_vec0[..., 1:] - np.round(d_vec0[..., 1:])
    d20 = (d_vec0 * d_vec0).sum(axis=-1)
    dist0 = np.sqrt(d20)
    inv_d0 = np.where(d20 > 1e-12, 1.0 / np.sqrt(np.maximum(d20, 1e-12)), 0.0)
    u_ji0 = np.rint(np.clip(d_vec0 * inv_d0[..., None], -1.0, 1.0) * 32767.0) * (1.0 / 32767.0)
    if "k_syn_hat_T" in pb:
        k_hat0 = pb["k_syn_hat_T"][0].transpose(0, 1).detach().cpu().numpy().astype(np.float64)
        ca0 = float(pb["c_alpha_b"][0].item())
        vs0 = float(pb["v_sat_b"][0].item())
        vh0 = vel0 / np.sqrt((vel0 * vel0).sum(axis=-1, keepdims=True) + vs0 * vs0)
        dot_a0 = ca0 * (vh0[:, None, :] * u_ji0).sum(axis=-1)
        a_raw0 = np.exp(dot_a0 - dot_a0.max(axis=-1, keepdims=True))
        a2_sum0 = np.maximum((k_hat0 * a_raw0) ** 2, 0.0).sum(axis=-1, keepdims=True)
        alpha0 = a_raw0 / np.sqrt(np.maximum(a2_sum0, 1e-12))
        geff0 = np.abs(W0) * k_hat0 * alpha0
    else:
        g_r = np.maximum(0.0, (vel0[:, None, :] * u_ji0).sum(axis=-1))
        geff0 = np.abs(W0) * g_r

    flat_g = geff0.ravel()
    k_edge = min(int(top_k), int(flat_g.size))
    top_idx = np.argsort(flat_g)[-k_edge:][::-1]
    g_top_max = max(1e-12, float(flat_g[top_idx[0]]))
    n_syn = int(nb0.shape[1])
    edges: list[list[Any]] = []
    for idx_f in top_idx:
        ti = int(idx_f // n_syn)
        kk = int(idx_f % n_syn)
        edges.append(
            [
                int(nb0[ti, kk]),
                int(p_dim + ti),
                round(float(flat_g[idx_f]) / g_top_max, 3),
                round(float(d_vec0[ti, kk, 0]), 3),
                round(float(dist0[ti, kk]), 3),
                1 if float(W0[ti, kk]) >= 0.0 else -1,
            ]
        )
    return edges


@torch.no_grad()
def extract_unified_payload(
    specs: Sequence[ModelTrajectorySpec],
    *,
    world_seed: int | None = None,
    k_frames: Sequence[int] = DEFAULT_K_FRAMES,
    device: torch.device | None = None,
    title: str = "MAC Navier-Stokes V2–V7 统一 3D 流场对比浏览器",
    subtitle: str = "统一覆盖 V7 (16³ 纯不可压缩 NS 14D) · V6 (虚空源汇 8³/16³) · V4 (封闭盒) · V3 (闭环 Y/Z 周期) · V2 (Arm A/B/C)，实时对比边界拓扑、3D 涡旋、IO 源汇与有效长边突触",
    default_model_id: str | None = None,
) -> dict[str, Any]:
    """Run all specified checkpoints across their target worlds and package a compact payload JSON."""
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
    max_k = k_list[-1]

    world_cache: dict[str, dict[str, Any]] = {}
    worlds_frames: dict[str, dict[str, Any]] = {}

    def _get_world_ctx(world_tag: str) -> dict[str, Any]:
        wt = str(world_tag)
        if wt in world_cache:
            return world_cache[wt]
        if wt == "mirror_s_long":
            stream = v2.build_dynamic_dev_stream("mirror_s_long", [w_seed], split="eval", era_len=1200, device=device)
        elif wt == "mirror_a":
            stream = v6.build_v6_stream("mirror_a", [w_seed], split="eval", era_len=1200, device=device)
        elif wt == "mirror_a4":
            stream = v7.build_v7_stream("mirror_a4", [w_seed], split="eval", era_len=1200, device=device)
        else:
            raise ValueError(f"Unsupported world_tag={wt!r}")

        score_mask = v2.build_late_score_mask(stream.total_ticks, stream.world_ref.era_bounds, device=device)
        obs_cpu = stream.obs_unit[:, 0].detach().cpu().numpy()
        tgt_cpu = stream.target_unit[:, 0].detach().cpu().numpy()
        rdy_cpu = stream.ready_unit[:, 0].detach().cpu().numpy()
        p_dim_w = int(stream.world_ref.port_dim)

        w_frames: list[dict[str, Any]] = []
        for k_cur in k_list:
            if k_cur == 0:
                w_frames.append({"k": 0, "era": 0, "obs": [0.0] * p_dim_w, "tgt": int(tgt_cpu[0]), "rdy": int(rdy_cpu[0])})
            else:
                ti = k_cur - 1
                era = 0 if ti < 1200 else (1 if ti < 2400 else 2)
                w_frames.append(
                    {
                        "k": int(k_cur),
                        "era": int(era),
                        "obs": [round(float(v), 3) for v in obs_cpu[ti].tolist()],
                        "tgt": int(tgt_cpu[ti]),
                        "rdy": int(rdy_cpu[ti]),
                    }
                )
        ctx = {
            "stream": stream,
            "score_mask": score_mask,
            "b_size": int(stream.b_unit),
            "p_dim": p_dim_w,
            "a_dim": int(stream.world_ref.action_dim),
            "seeds": list(stream.unit_seeds),
            "obs_cpu": obs_cpu,
            "tgt_cpu": tgt_cpu,
            "rdy_cpu": rdy_cpu,
            "frames": w_frames,
        }
        world_cache[wt] = ctx
        worlds_frames[wt] = {"frames": w_frames}
        return ctx

    ref_s_np: np.ndarray | None = None
    ref_mot_np: np.ndarray | None = None
    pos_s: list[list[float]] = []
    pos_mot: list[list[float]] = []
    default_pos_mid: list[list[float]] = []
    geom_bank: list[tuple[str, np.ndarray]] = []
    extra_geoms: dict[str, list[list[float]]] = {}

    models: dict[str, dict[str, Any]] = {}
    groups_seen: dict[str, dict[str, str]] = {}
    model_order: list[str] = []

    for spec in specs:
        if spec.model_id in models:
            raise ValueError(f"Duplicate model_id={spec.model_id!r}")
        w_ctx = _get_world_ctx(spec.world_tag)
        stream = w_ctx["stream"]
        score_mask = w_ctx["score_mask"]
        b_size = int(w_ctx["b_size"])
        p_dim = int(w_ctx["p_dim"])
        a_dim = int(w_ctx["a_dim"])
        seeds = w_ctx["seeds"]
        obs_cpu = w_ctx["obs_cpu"]
        tgt_cpu = w_ctx["tgt_cpu"]
        rdy_cpu = w_ctx["rdy_cpu"]

        adapter = get_mac_ns_variant(spec.variant_id)
        grid_n = int(adapter.spec.grid_shape[0])
        n_mid = int(adapter.spec.default_n_mid)
        genome = adapter.load_genome_checkpoint(spec.ckpt_path)
        dec_1d = adapter.decode_genome(genome)
        g_sum = adapter.format_genome_summary(dec_1d)
        res_seed = adapter.load_seed_result(spec.results_json_path, spec.seed)

        g_batch = genome[None, :].expand(b_size, adapter.spec.dim).contiguous().to(device)
        sb, pb = adapter.init_batch(
            raw_genomes=g_batch, birth_seeds=seeds, port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=device
        )
        pos_np = pb["pos_src_u"][pb["geom_id_b"].long()][0].detach().cpu().numpy().copy()
        cur_s_np = pos_np[:p_dim]
        cur_mid_np = pos_np[p_dim : p_dim + n_mid]
        cur_mot_np = pos_np[p_dim + n_mid :]
        if ref_s_np is None or ref_mot_np is None:
            ref_s_np = cur_s_np
            ref_mot_np = cur_mot_np
            pos_s = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in cur_s_np]
            pos_mot = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in cur_mot_np]
        else:
            if not np.allclose(cur_s_np, ref_s_np, atol=1e-6) or not np.allclose(cur_mot_np, ref_mot_np, atol=1e-6):
                raise AssertionError(f"S/M port coordinate mismatch in {spec.model_id} ({spec.variant_id})")

        gkey: str | None = None
        for existing_key, existing_arr in geom_bank:
            if existing_arr.shape == cur_mid_np.shape and np.allclose(existing_arr, cur_mid_np, atol=1e-6):
                gkey = existing_key
                break
        if gkey is None:
            mid_list = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in cur_mid_np]
            if not geom_bank:
                gkey = "default"
                default_pos_mid = mid_list
            else:
                gkey = f"g{len(extra_geoms) + 1}"
                extra_geoms[gkey] = mid_list
            geom_bank.append((gkey, cur_mid_np))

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
            g_curl_max = max(
                g_curl_max, _curl_max_on_grid(ux_np, uy_np, uz_np, adapter.spec.boundary_mode, grid_n=grid_n)
            )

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
                mot_scores = snap["u_eff"][n_mid:]
                if spec.variant_id == "v7_pure_768":
                    best_v = float(mot_scores.max())
                    tie_cnt = int((mot_scores == best_v).sum())
                    act_val = int(np.argmax(mot_scores)) if (best_v > 0.0 and tie_cnt == 1) else -1
                else:
                    act_val = int(np.argmax(mot_scores))
                if hit_val == 1:
                    act_val = int(tgt_cpu[ti])

            p3d = p_np.reshape(grid_n, grid_n, grid_n)
            p_io_drop = _round_finite(float(p3d[0].mean() - p3d[grid_n - 1].mean()), 5, "p_io_drop")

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
                "p_io_drop": p_io_drop,
                "div_rms": round(m_vals["div_rms"], 5),
                "W_rms": round(m_vals["W_rms"], 5),
                "acc": acc_val,
                "act": int(act_val),
                "hit": int(hit_val),
            }
            if adapter.spec.forcing_mode == "closed_loop_io_source_sink":
                if k_cur == 0:
                    f_entry["q_s"] = [0.0] * p_dim
                    f_entry["q_m"] = [0.0] * a_dim
                else:
                    ti = k_cur - 1
                    cio_sp = float(dec_1d["c_io_s_pos"].item())
                    cio_sn = float(dec_1d["c_io_s_neg"].item())
                    f_entry["q_s"] = [_round_finite(cio_sp * max(float(v), 0.0) + cio_sn * max(-float(v), 0.0), 3, "q_s") for v in obs_cpu[ti]]
                    if "c_io_m" in dec_1d:
                        cio_m = float(dec_1d["c_io_m"].item())
                        h_mot = snap["h_node"][n_mid:]
                        f_entry["q_m"] = [_round_finite(cio_m * float(v), 3, "q_m") for v in h_mot]
                    else:
                        cio_mp = float(dec_1d["c_io_m_pos"].item())
                        cio_mn = float(dec_1d["c_io_m_neg"].item())
                        u_m = np.tanh(snap["u_eff"][n_mid:])
                        f_entry["q_m"] = [_round_finite(cio_mp * max(float(v), 0.0) + cio_mn * max(-float(v), 0.0), 3, "q_m") for v in u_m]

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

        chunk_cap = 10 if (grid_n >= 16 and device.type == "cuda" and sys.platform == "win32") else 1200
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
                chunk_trials=min(chunk_cap, max(1, k_cur - k_prev)),
                backend="auto",
            )
            _capture(k_cur)
            k_prev = k_cur

        stride = len(raw_chunks[0])
        raw_bytes = b"".join(raw_chunks)
        assert len(raw_bytes) == len(k_list) * stride

        m_diag = res_seed.get("mac_flow_diag_E1_val4") or res_seed.get("live_flow_diag") or {}
        frz_delta, zf_delta, extra_abls = _extract_ablations(res_seed["mechanism_ablations_1200_reps4"])
        cc_node = res_seed.get("causal_controls_1200_reps2") or {}
        omit_s_node = cc_node.get("omit_sensory") or cc_node.get("omit_sensory_1200")
        omit_s_acc = (
            round(float(omit_s_node["late3_mean_acc_300"]["mean"]), 4)
            if isinstance(omit_s_node, dict) and "late3_mean_acc_300" in omit_s_node
            else None
        )
        late_frames = [fm for fm in frame_meta if fm["k"] >= 100] or [fm for fm in frame_meta if fm["k"] > 0]

        def _diag_or_traj(diag_keys: tuple[str, ...], frame_key: str) -> float:
            for dk in diag_keys:
                if dk in m_diag:
                    return round(float(m_diag[dk]), 4)
            return round(float(np.mean([fm[frame_key] for fm in late_frames])), 4)

        vx_ef_m = _diag_or_traj(("vx_energy_frac", "ex"), "vx_efrac")
        sp_div_m = _diag_or_traj(("spatial_dir_diversity", "sp_dir_div"), "spatial_div")
        curl_m = _diag_or_traj(("curl_rms",), "curl_rms")
        dir_disp_m = round(float(m_diag.get("mid_v_dir_trial_dispersion", 0.0)), 4)
        syn_edges = _extract_top_syn_edges(
            adapter, sb, pb, p_dim=p_dim, boundary_mode=adapter.spec.boundary_mode, top_k=160
        )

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
            "grid_n": grid_n,
            "n_mid": n_mid,
            "n_tis": n_mid + a_dim,
            "world_tag": spec.world_tag,
            "geom_id": gkey,
            "stride": int(stride),
            "eval_1200_late3": round(float(res_seed["eval_1200"]["late3_mean_acc_300"]["mean"]), 4),
            "eval_2400_late3": round(float(res_seed["eval_2400"]["late3_mean_acc_300"]["mean"]), 4),
            "omit_sensory_acc": omit_s_acc,
            "frz_delta": frz_delta,
            "zf_delta": zf_delta,
            "extra_ablations": extra_abls,
            "dir_disp": dir_disp_m,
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
            "syn_edges": syn_edges,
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
        frz_txt = f"{frz_delta:+.4f}" if frz_delta is not None else (f"{extra_abls[0]['delta']:+.4f}" if extra_abls else "n/a")
        print(
            f"  [{spec.model_id} {grid_n}^3/{spec.world_tag}] e12={m_obj['eval_1200_late3']:.4f} e24={m_obj['eval_2400_late3']:.4f} "
            f"abl0={frz_txt} curl={curl_m:.4f} spDiv={sp_div_m:.4f} vxE={vx_ef_m:.3f}",
            flush=True,
        )

    def_id = default_model_id if (default_model_id and default_model_id in models) else model_order[0]
    default_wtag = "mirror_s_long" if "mirror_s_long" in worlds_frames else specs[0].world_tag
    default_world_frames = worlds_frames[default_wtag]["frames"]
    return {
        "meta": {
            "schema_version": "mac_ns_flow_v2",
            "title": title,
            "subtitle": subtitle,
            "default_model_id": def_id,
            "groups": list(groups_seen.values()),
            "model_order": model_order,
            "world_seed": w_seed,
            "world_tag": default_wtag,
            "gpu": gpu_name,
            "k_frames": list(k_list),
            "n_frames": len(k_list),
            "era_bounds": [0, 1200, 2400, 3600],
            "extract_sec": round(time.perf_counter() - t0, 2),
        },
        "world": {"pos_s": pos_s, "pos_mid": default_pos_mid, "pos_mot": pos_mot, "frames": default_world_frames},
        "worlds": worlds_frames,
        "geoms": extra_geoms,
        "models": models,
    }


_HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <!-- BUILD_STATUS: UNIFIED_V2_V3_V4_V6_V7 -->
  <title>__HTML_TITLE__</title>
  <script>
(function () {
  try {
    var saved = localStorage.getItem("mac_ns_theme");
    var theme = (saved === "light" || saved === "dark") ? saved : "dark";
    document.documentElement.setAttribute("data-theme", theme);
  } catch (e) {
    document.documentElement.setAttribute("data-theme", "dark");
  }
})();
</script>
  <style>
:root, [data-theme="dark"] {
  color-scheme: dark;
  --bg: #090d16;
  --surface: #111827;
  --surface-2: #162033;
  --stage-bg: #060a12;
  --border: rgba(148, 163, 184, 0.16);
  --border-strong: rgba(148, 163, 184, 0.34);
  --fg: #f1f5f9;
  --muted: #94a3b8;
  --subtle: #64748b;
  --primary: #38bdf8;
  --primary-fg: #06131f;
  --secondary: rgba(56, 189, 248, 0.13);
  --secondary-fg: #e2e8f0;
  --good: #34d399;
  --warn: #fbbf24;
  --bad: #f87171;
  --c1: #38bdf8;
  --c2: #fbbf24;
  --c3: #34d399;
  --c4: #a78bfa;
  --c5: #fb7185;
  --c6: #22d3ee;
  --shadow: 0 12px 32px rgba(2, 6, 23, 0.55);
  --code-bg: rgba(148, 163, 184, 0.14);
}
[data-theme="light"] {
  color-scheme: light;
  --bg: #f4f6fa;
  --surface: #ffffff;
  --surface-2: #f8fafc;
  --stage-bg: #eef2f7;
  --border: rgba(15, 23, 42, 0.12);
  --border-strong: rgba(15, 23, 42, 0.26);
  --fg: #0f172a;
  --muted: #475569;
  --subtle: #64748b;
  --primary: #0284c7;
  --primary-fg: #ffffff;
  --secondary: rgba(2, 132, 199, 0.11);
  --secondary-fg: #0f172a;
  --good: #059669;
  --warn: #d97706;
  --bad: #dc2626;
  --c1: #0284c7;
  --c2: #d97706;
  --c3: #059669;
  --c4: #7c3aed;
  --c5: #e11d48;
  --c6: #0891b2;
  --shadow: 0 10px 26px rgba(15, 23, 42, 0.10);
  --code-bg: rgba(15, 23, 42, 0.07);
}

*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", Roboto, sans-serif;
  font-size: 13px;
  line-height: 1.48;
  -webkit-font-smoothing: antialiased;
}
code, .mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
code {
  font-size: 0.92em;
  padding: 1px 5px;
  border-radius: 5px;
  background: var(--code-bg);
  color: var(--fg);
}
.tabular { font-variant-numeric: tabular-nums; }
.hidden { display: none !important; }
.muted { color: var(--muted); }
.subtle { color: var(--subtle); }
.truncate { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.page-wrap {
  max-width: 1440px;
  margin: 0 auto;
  padding: 12px 16px 24px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

/* Top Navigation Bar */
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 14px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-weight: 700;
  font-size: 13px;
  letter-spacing: -0.01em;
}
.brand-dot {
  width: 9px;
  height: 9px;
  border-radius: 999px;
  background: linear-gradient(135deg, var(--c1), var(--c3));
  box-shadow: 0 0 10px var(--c1);
}
.nav-links {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.nav-link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 8px;
  border: 1px solid transparent;
  color: var(--muted);
  text-decoration: none;
  font-size: 12px;
  font-weight: 500;
  transition: background 0.15s, color 0.15s, border-color 0.15s;
}
.nav-link:hover {
  color: var(--fg);
  background: var(--surface-2);
  border-color: var(--border);
}
.nav-link.active {
  color: var(--primary-fg);
  background: var(--primary);
  border-color: var(--primary);
  font-weight: 600;
}
.topbar-right {
  display: flex;
  align-items: center;
  gap: 8px;
  position: relative;
}

/* Cards */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
}
.card-tight {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px;
}
.card-inset {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 8px 10px;
}
.sep-top {
  border-top: 1px solid var(--border);
  padding-top: 10px;
  margin-top: 10px;
}

/* Headings & Badges */
.h1 {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.015em;
}
.h2 {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
}
.subline {
  margin: 3px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  background: var(--secondary);
  color: var(--secondary-fg);
  border: 1px solid var(--border);
  white-space: nowrap;
}
.badge-outline {
  background: var(--surface-2);
  color: var(--fg);
}
.badge-good {
  background: rgba(52, 211, 153, 0.14);
  color: var(--good);
  border-color: rgba(52, 211, 153, 0.35);
}
.badge-warn {
  background: rgba(251, 191, 36, 0.14);
  color: var(--warn);
  border-color: rgba(251, 191, 36, 0.35);
}
.badge-bad {
  background: rgba(248, 113, 113, 0.15);
  color: var(--bad);
  border-color: rgba(248, 113, 113, 0.35);
}

/* Buttons & Pills */
button, .btn {
  font: inherit;
  color: var(--fg);
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  transition: background 0.14s, border-color 0.14s, color 0.14s, opacity 0.14s;
  white-space: nowrap;
}
button:hover:not(:disabled), .btn:hover:not(:disabled) {
  border-color: var(--border-strong);
  background: var(--secondary);
}
button:disabled {
  opacity: 0.38;
  cursor: not-allowed;
}
.btn-primary, .btn-active {
  background: var(--primary) !important;
  color: var(--primary-fg) !important;
  border-color: var(--primary) !important;
  font-weight: 600;
}
.btn-sec-active {
  background: var(--secondary) !important;
  color: var(--fg) !important;
  border-color: var(--primary) !important;
  font-weight: 600;
}
.btn-sm { padding: 3px 8px; font-size: 11.5px; }
.pill {
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  background: var(--surface-2);
  border: 1px solid var(--border);
}
.pill.active {
  background: var(--primary);
  color: var(--primary-fg);
  border-color: var(--primary);
  font-weight: 600;
}

/* Inputs & Sliders */
label.chk-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 9px;
  border-radius: 7px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  font-size: 12px;
  cursor: pointer;
  user-select: none;
  white-space: nowrap;
}
label.chk-pill:hover { border-color: var(--border-strong); }
input[type="checkbox"] {
  accent-color: var(--primary);
  margin: 0;
  cursor: pointer;
}
input[type="range"] {
  accent-color: var(--primary);
  cursor: pointer;
  margin: 0;
}
select.ui-select {
  font: inherit;
  font-size: 12px;
  color: var(--fg);
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 4px 8px;
  cursor: pointer;
}

/* Grids & Flex Helpers */
.row-between {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
}
.row-wrap {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.grid-12 {
  display: grid;
  grid-template-columns: 1fr;
  gap: 12px;
  align-items: start;
}
@media (min-width: 1080px) {
  .grid-12 { grid-template-columns: minmax(0, 8fr) minmax(0, 4fr); }
}
.stack { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.chart-grid-3 {
  display: grid;
  grid-template-columns: 1fr;
  gap: 12px;
}
@media (min-width: 720px) {
  .chart-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (min-width: 1160px) {
  .chart-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
.chart-grid-4 {
  display: grid;
  grid-template-columns: 1fr;
  gap: 12px;
}
@media (min-width: 720px) {
  .chart-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (min-width: 1200px) {
  .chart-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
}
.split-stage-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 8px;
}
@media (min-width: 780px) {
  .split-stage-grid.is-split { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.grid-2col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 7px;
}

/* Floating Glass Tooltip & Popover */
.floating-tip {
  position: fixed;
  z-index: 9999;
  pointer-events: none;
  min-width: 210px;
  max-width: 320px;
  background: rgba(15, 23, 42, 0.92);
  color: #f8fafc;
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-radius: 10px;
  padding: 8px 10px;
  font-size: 11.5px;
  box-shadow: var(--shadow);
  backdrop-filter: blur(10px);
}
[data-theme="light"] .floating-tip {
  background: rgba(255, 255, 255, 0.95);
  color: #0f172a;
  border-color: rgba(15, 23, 42, 0.16);
}
.popover {
  position: absolute;
  top: calc(100% + 8px);
  right: 0;
  z-index: 200;
  width: 290px;
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 12px;
  box-shadow: var(--shadow);
}
.kbd {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px;
}

/* Tables */
.table-wrap { overflow-x: auto; }
table.ui-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  text-align: left;
}
table.ui-table th {
  padding: 7px 10px;
  border-bottom: 1px solid var(--border-strong);
  color: var(--muted);
  font-weight: 600;
  white-space: nowrap;
}
table.ui-table td {
  padding: 6px 10px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
table.ui-table tbody tr:hover {
  background: var(--secondary);
}
</style>
  <style>
.ctrl-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
}
.ctrl-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}
.ctrl-lbl {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--muted);
  margin-right: 2px;
}
.vp-box {
  position: relative;
  width: 100%;
  height: 510px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: var(--stage-bg);
  overflow: hidden;
  user-select: none;
}
.is-split .vp-box {
  height: 450px;
}
.vp-box canvas {
  width: 100%;
  height: 100%;
  display: block;
  cursor: grab;
}
.vp-box canvas:active { cursor: grabbing; }
.hud-overlay {
  pointer-events: none;
  position: absolute;
  top: 10px;
  left: 10px;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(15, 23, 42, 0.80);
  border: 1px solid rgba(148, 163, 184, 0.24);
  color: #f8fafc;
  font-size: 11.5px;
  backdrop-filter: blur(8px);
}
[data-theme="light"] .hud-overlay {
  background: rgba(255, 255, 255, 0.90);
  border-color: rgba(15, 23, 42, 0.14);
  color: #0f172a;
}
.cbar-box {
  pointer-events: none;
  position: absolute;
  top: 10px;
  right: 10px;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(15, 23, 42, 0.80);
  border: 1px solid rgba(148, 163, 184, 0.24);
  color: #f8fafc;
  font-size: 11.5px;
  backdrop-filter: blur(8px);
}
[data-theme="light"] .cbar-box {
  background: rgba(255, 255, 255, 0.90);
  border-color: rgba(15, 23, 42, 0.14);
  color: #0f172a;
}
.cbar-grad {
  width: 82px;
  height: 10px;
  border-radius: 3px;
  border: 1px solid var(--border-strong);
}
.stage-hint {
  pointer-events: none;
  position: absolute;
  bottom: 8px;
  left: 10px;
  padding: 3px 8px;
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.74);
  color: #cbd5e1;
  font-size: 11px;
  backdrop-filter: blur(6px);
}
[data-theme="light"] .stage-hint {
  background: rgba(255, 255, 255, 0.96);
  color: #0f172a;
  font-weight: 500;
  border: 1px solid rgba(15, 23, 42, 0.22);
}
.is-split .hud-overlay {
  top: 8px;
  left: 8px;
  max-width: calc(100% - 172px);
  padding: 5px 8px;
  font-size: 10.5px;
}
.is-split .hud-overlay > div {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.is-split .cbar-box {
  top: 8px;
  right: 8px;
  max-width: 152px;
  padding: 5px 7px;
  font-size: 10.5px;
}
.is-split .cbar-grad { width: 50px; }
.is-split .stage-hint {
  max-width: calc(100% - 82px);
  font-size: 10px;
}
#compare-table.compact-table th,
#compare-table.compact-table td {
  padding: 5px 6px;
  font-size: 11px;
}
#compare-table.compact-table th {
  white-space: normal;
  line-height: 1.25;
}
.delta-banner {
  pointer-events: none;
  position: absolute;
  bottom: 36px;
  left: 50%;
  transform: translateX(-50%);
  padding: 5px 12px;
  border-radius: 8px;
  background: rgba(251, 191, 36, 0.18);
  border: 1px solid rgba(251, 191, 36, 0.45);
  color: var(--warn);
  font-size: 11.5px;
  font-weight: 600;
  white-space: nowrap;
  backdrop-filter: blur(8px);
}
.spark-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11.5px;
  color: var(--muted);
}
.spark-leg { display: inline-flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.leg-dot { width: 8px; height: 8px; border-radius: 999px; display: inline-block; margin-right: 4px; }
.spark-wrap {
  position: relative;
  width: 100%;
  height: 68px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  overflow: hidden;
}
.spark-wrap canvas { width: 100%; height: 100%; display: block; cursor: pointer; }
.slice-panel-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
}
@media (min-width: 720px) {
  .slice-panel-grid.is-split { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.slice-card {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.slice-canvas-wrap {
  width: 184px;
  height: 184px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--stage-bg);
  overflow: hidden;
  flex-shrink: 0;
}
.slice-canvas-wrap canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
.tel-cell {
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  padding: 6px 9px;
}
.tel-k { font-size: 11px; color: var(--muted); }
.tel-v { font-size: 12.5px; font-weight: 600; margin-top: 1px; }
.genome-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  padding: 4px 8px;
  border-radius: 7px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  font-size: 11.5px;
}
.compare-pick-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
</style>
</head>
<body>
  <div class="page-wrap">
      <nav class="topbar">
    <div class="brand">
      <span class="brand-dot"></span>
      <span>MAC-NS 科研可视化工作台</span>
    </div>
    <div class="nav-links">
      <a href="convergence_curves.html" class="nav-link">1. V0–V2 收敛曲线</a>
      <a href="flow_3d_unified.html" class="nav-link active">2. 统一 3D 流场 (V2–V7)</a>
      <a href="v6_convergence_depth.html" class="nav-link">3. V6 收敛与深度诊断</a>
    </div>
    <div class="topbar-right">
      <button id="btn-shortcuts" class="btn-sm" title="查看快捷键">? 快捷键</button>
      <div id="shortcuts-pop" class="popover hidden">
        <div style="font-weight:600;margin-bottom:6px;">键盘快捷键</div>
        <div style="display:grid;grid-template-columns:auto 1fr;gap:5px 10px;align-items:center;font-size:11.5px;">
          <span class="kbd">Space</span><span class="muted">播放 / 暂停</span>
          <span class="kbd">← / →</span><span class="muted">上一帧 / 下一帧</span>
          <span class="kbd">C</span><span class="muted">切换单屏 / 双屏对比</span>
          <span class="kbd">D</span><span class="muted">开关帧间差分 Δ</span>
          <span class="kbd">R</span><span class="muted">复位 3D 视角</span>
          <span class="kbd">1–9</span><span class="muted">快速切换个体模型</span>
        </div>
      </div>
      <button id="btn-theme" class="btn-sm" title="切换深色 / 浅色主题">☀ 浅色主题</button>
    </div>
  </nav>

    <!-- Header & Group / Model Switcher -->
    <header class="card stack">
      <div class="row-between">
        <div style="min-width:0;flex:1;">
          <h1 id="page-title" class="h1">—</h1>
          <p id="page-subtitle" class="subline">—</p>
        </div>
        <div class="row-wrap">
          <button id="btn-mode-single" class="btn-active">单视口</button>
          <button id="btn-mode-split">双屏对比</button>
          <span id="hdr-badge-topo" class="badge badge-outline">边界: —</span>
          <span id="hdr-badge-score" class="badge tabular">EVAL: —</span>
          <span id="hdr-badge-frz" class="badge tabular">冻结流场 frz: —</span>
          <span id="hdr-badge-era" class="badge badge-outline tabular">k = 0 · Era 0</span>
        </div>
      </div>

      <!-- Single View: Group Filter + Model Pills -->
      <div id="single-model-bar" class="sep-top stack" style="gap:8px;">
        <div class="row-wrap">
          <span class="ctrl-lbl">版本分组:</span>
          <div id="group-tabs" class="row-wrap"></div>
          <span id="group-desc" class="muted" style="font-size:11.5px;margin-left:4px;"></span>
        </div>
        <div class="row-wrap">
          <span class="ctrl-lbl">切换个体:</span>
          <div id="model-pills" class="row-wrap"></div>
        </div>
      </div>

      <!-- Split Compare Pickers -->
      <div id="split-model-bar" class="sep-top compare-pick-bar hidden">
        <span class="ctrl-lbl">左视口:</span>
        <select id="sel-left" class="ui-select"></select>
        <button id="btn-swap" class="btn-sm" title="交换左右模型">⇄ 交换</button>
        <span class="ctrl-lbl">右视口:</span>
        <select id="sel-right" class="ui-select"></select>
        <label class="chk-pill">
          <input id="chk-shared-scale" type="checkbox" />
          <span>统一左右色标</span>
        </label>
        <span id="shared-scale-warn" class="badge badge-warn hidden">量级差异 &gt;10×，建议取消统一色标</span>
      </div>
    </header>

    <!-- Main Split Workspace -->
    <div class="grid-12">
      <!-- Left 8 cols -->
      <div class="stack">
        <!-- Controls Panel -->
        <div class="card stack">
          <div class="ctrl-row">
            <div class="ctrl-group">
              <span class="ctrl-lbl">视角:</span>
              <button data-cam="iso" class="cam-btn btn-sm">3D 透视</button>
              <button data-cam="xy" class="cam-btn btn-sm">俯视 X-Y</button>
              <button data-cam="xz" class="cam-btn btn-sm">侧视 X-Z</button>
              <button data-cam="yz" class="cam-btn btn-sm">正视 Y-Z (感知壁)</button>
              <label class="chk-pill">
                <input id="chk-autorot" type="checkbox" />
                <span>自动旋转</span>
              </label>
            </div>
            <div class="ctrl-group">
              <span class="ctrl-lbl">速度通道:</span>
              <button data-vmode="full" class="vmode-btn btn-sm">完整流场</button>
              <button data-vmode="transv5" class="vmode-btn btn-sm">横向放大 ×5</button>
              <button data-vmode="transv_only" class="vmode-btn btn-sm">仅横向 (vx=0)</button>
            </div>
          </div>

          <div class="ctrl-row sep-top">
            <div class="ctrl-group">
              <span class="ctrl-lbl">标量场:</span>
              <button data-scalar="vmag" class="scalar-btn btn-sm">流速 |v|</button>
              <button data-scalar="vx" class="scalar-btn btn-sm">双向轴向 vx</button>
              <button data-scalar="curl" class="scalar-btn btn-sm">涡量 |∇×v|</button>
              <button data-scalar="p" class="scalar-btn btn-sm">内部压力 p</button>
              <button data-scalar="dp" class="scalar-btn btn-sm">正染色 dp</button>
              <button data-scalar="dm" class="scalar-btn btn-sm">负染色 dm</button>
              <button data-scalar="off" class="scalar-btn btn-sm">关闭</button>
            </div>
            <div class="ctrl-group">
              <button data-fstyle="voxel" class="fstyle-btn btn-sm">3D 体素云</button>
              <button data-fstyle="slice" class="fstyle-btn btn-sm">2D 切片热图</button>
              <span class="subtle">|</span>
              <button data-scale="frame" class="scale-btn btn-sm">当前帧自适应</button>
              <button data-scale="global" class="scale-btn btn-sm">全寿命固定标尺</button>
              <button id="btn-delta" class="btn-sm" title="查看相对上一关键帧的变化 Δ">帧间差分 Δ</button>
            </div>
          </div>

          <div class="ctrl-row sep-top">
            <div class="ctrl-group">
              <label class="chk-pill"><input id="chk-particles" type="checkbox" checked /><span>3D 流线 (静:丝带 / 播:粒子)</span></label>
              <label class="chk-pill"><input id="chk-arrows" type="checkbox" checked /><span>3D 矢量箭头</span></label>
              <label class="chk-pill"><input id="chk-neurons" type="checkbox" checked /><span>神经元与端口</span></label>
              <label class="chk-pill"><input id="chk-iohalo" type="checkbox" checked /><span>IO 源/汇光晕</span></label>
              <label class="chk-pill"><input id="chk-edges" type="checkbox" checked /><span>Top 长边突触</span></label>
              <div id="edge-topk-wrap" class="ctrl-group" style="gap:4px;">
                <button data-topk="40" class="topk-btn btn-sm">40</button>
                <button data-topk="80" class="topk-btn btn-sm">80</button>
                <button data-topk="160" class="topk-btn btn-sm">160</button>
                <span id="edge-stats" class="badge badge-outline tabular" style="font-size:11px;padding:2px 7px;">—</span>
              </div>
            </div>

            <div class="ctrl-group">
              <span class="ctrl-lbl">粒子</span>
              <select id="sel-pcount" class="ui-select">
                <option value="160">160</option>
                <option value="300" selected>300</option>
                <option value="480">480</option>
              </select>
              <span class="ctrl-lbl">体素阈值</span>
              <input id="rng-vthresh" type="range" min="0" max="0.8" step="0.02" value="0.22" style="width:72px;" />
              <span id="lbl-vthresh" class="mono tabular muted" style="font-size:11px;min-width:28px;">0.22</span>
              <span class="ctrl-lbl">透明度</span>
              <input id="rng-vopacity" type="range" min="0.1" max="1" step="0.05" value="0.50" style="width:68px;" />
              <span id="lbl-vopacity" class="mono tabular muted" style="font-size:11px;min-width:28px;">0.50</span>
            </div>
          </div>

          <div id="slice-controls" class="ctrl-row sep-top hidden">
            <div class="ctrl-group">
              <span class="ctrl-lbl">2D 切片轴:</span>
              <button data-saxis="x" class="saxis-btn btn-sm">X (感知→运动)</button>
              <button data-saxis="y" class="saxis-btn btn-sm">Y</button>
              <button data-saxis="z" class="saxis-btn btn-sm">Z</button>
              <input id="rng-slice" type="range" min="0" max="7" value="3" style="width:120px;" />
              <span id="lbl-slice" class="mono tabular muted" style="font-size:11.5px;">层 3/7</span>
            </div>
            <span class="muted" style="font-size:11.5px;">下方同步显示双线性插值 2D 正交切片放大图与精确网格读数</span>
          </div>
        </div>

        <!-- 3D Viewport(s) -->
        <div class="card-tight stack">
          <div id="stage-grid" class="split-stage-grid">
            <!-- Viewport A -->
            <div id="vp-a" class="vp-box">
              <canvas id="canvas-3d-a"></canvas>
              <div class="hud-overlay">
                <div id="hud-title-a" style="font-weight:700;" class="tabular">—</div>
                <div id="hud-sub-a" class="mono tabular" style="opacity:0.86;font-size:11px;">—</div>
              </div>
              <div id="cbar-box-a" class="cbar-box">
                <div id="cbar-title-a" style="font-weight:600;text-align:right;">—</div>
                <div class="row-wrap" style="gap:6px;margin-top:3px;">
                  <span id="cbar-min-a" class="mono tabular" style="font-size:10.5px;">0</span>
                  <div id="cbar-grad-a" class="cbar-grad"></div>
                  <span id="cbar-max-a" class="mono tabular" style="font-size:10.5px;">1</span>
                </div>
              </div>
              <div id="delta-k0-a" class="delta-banner hidden">k=0 为初始帧，无上一帧可差分；请切换至 k≥1（如 k=100→101）</div>
              <div class="stage-hint">左键/单指拖拽旋转 · 滚轮缩放 · 双击复位 · 悬停节点探针 · 实框=封闭盒 / 虚框=Y/Z周期</div>
            </div>

            <!-- Viewport B (Split Compare) -->
            <div id="vp-b" class="vp-box hidden">
              <canvas id="canvas-3d-b"></canvas>
              <div class="hud-overlay">
                <div id="hud-title-b" style="font-weight:700;" class="tabular">—</div>
                <div id="hud-sub-b" class="mono tabular" style="opacity:0.86;font-size:11px;">—</div>
              </div>
              <div id="cbar-box-b" class="cbar-box">
                <div id="cbar-title-b" style="font-weight:600;text-align:right;">—</div>
                <div class="row-wrap" style="gap:6px;margin-top:3px;">
                  <span id="cbar-min-b" class="mono tabular" style="font-size:10.5px;">0</span>
                  <div id="cbar-grad-b" class="cbar-grad"></div>
                  <span id="cbar-max-b" class="mono tabular" style="font-size:10.5px;">1</span>
                </div>
              </div>
              <div id="delta-k0-b" class="delta-banner hidden">k=0 为初始帧，无上一帧可差分；请切换至 k≥1</div>
            </div>
          </div>

          <!-- Dedicated 2D Orthogonal Slice Inspector -->
          <div id="slice-2d-panel" class="card-inset stack hidden">
            <div class="row-between">
              <span class="h2">2D 正交切片放大检验图（双线性平滑热图 + 平面速度矢量）</span>
              <span id="slice-hover-readout" class="mono tabular muted" style="font-size:11.5px;">移动鼠标到切片上查看精确网格值</span>
            </div>
            <div id="slice-panel-grid" class="slice-panel-grid">
              <div id="slice-card-a" class="slice-card">
                <div class="slice-canvas-wrap"><canvas id="canvas-slice-a"></canvas></div>
                <div class="stack" style="gap:4px;font-size:11.5px;">
                  <div id="slice-lbl-a" style="font-weight:700;">—</div>
                  <div id="slice-meta-a" class="muted mono tabular">—</div>
                </div>
              </div>
              <div id="slice-card-b" class="slice-card hidden">
                <div class="slice-canvas-wrap"><canvas id="canvas-slice-b"></canvas></div>
                <div class="stack" style="gap:4px;font-size:11.5px;">
                  <div id="slice-lbl-b" style="font-weight:700;">—</div>
                  <div id="slice-meta-b" class="muted mono tabular">—</div>
                </div>
              </div>
            </div>
          </div>

          <!-- Sparkline Legend (ABOVE canvas) + Timeline -->
          <div class="stack" style="gap:7px;padding:2px 4px;">
            <div class="spark-head">
              <div class="spark-leg">
                <span>全寿命轨迹:</span>
                <span><span class="leg-dot" style="background:var(--c1)"></span>流速 v_norm</span>
                <span><span class="leg-dot" style="background:var(--c3)"></span>命中率 acc</span>
                <span id="spark-dye-tag" class="hidden"><span class="leg-dot" style="background:var(--c2)"></span>dp_sat</span>
              </div>
              <span id="spark-hover-info" class="mono tabular muted">点击或拖动定位试次</span>
            </div>
            <div class="spark-wrap">
              <canvas id="canvas-spark"></canvas>
            </div>

            <div class="row-wrap" style="gap:8px;">
              <div class="row-wrap">
                <button id="btn-play" class="btn-primary">▶ 播放动画</button>
                <button id="btn-prev" title="上一关键帧">◀</button>
                <button id="btn-next" title="下一关键帧">▶</button>
                <button id="btn-speed" class="mono">1×</button>
                <label class="chk-pill"><input id="chk-loop" type="checkbox" checked /><span>循环</span></label>
              </div>
              <input id="rng-frame" type="range" min="0" max="1" step="0.01" value="0" style="flex:1;min-width:140px;" />
              <span id="lbl-frame" class="mono tabular muted" style="font-size:12px;">—</span>
            </div>

            <div class="row-wrap" id="chapter-bar"></div>
          </div>
        </div>
      </div>

      <!-- Right 4 cols -->
      <div class="stack">
        <!-- Single Telemetry -->
        <section id="sec-tel-single" class="card stack">
          <div class="row-between">
            <h2 class="h2">当前帧流场与行为遥测</h2>
            <span id="tel-decision" class="badge tabular">—</span>
          </div>
          <div id="tel-grid" class="grid-2col tabular"></div>
          <div id="tel-dye-box" class="hidden sep-top stack" style="gap:6px;">
            <div class="ctrl-lbl">Arm C 双染色通道实时状态</div>
            <div id="tel-dye-grid" class="grid-2col tabular"></div>
          </div>
        </section>

        <!-- Split Comparison Telemetry Table -->
        <section id="sec-tel-split" class="card stack hidden">
          <div class="row-between">
            <h2 class="h2">双屏实时指标对比</h2>
            <span id="split-k-badge" class="badge tabular">—</span>
          </div>
          <div class="table-wrap">
            <table id="compare-table" class="ui-table compact-table tabular"></table>
          </div>
        </section>

        <!-- Single Diagnosis & Genome -->
        <section id="sec-meta-single" class="card stack">
          <div class="row-between">
            <h2 class="h2" id="ind-title">—</h2>
            <span id="ind-eval" class="mono tabular muted" style="font-size:11.5px;">—</span>
          </div>
          <div id="causal-badges" class="grid-2col tabular"></div>
          <p id="ind-note" class="card-inset muted" style="margin:0;font-size:12px;line-height:1.55;"></p>
          <div id="genome-grid" class="grid-2col mono tabular"></div>
        </section>

        <!-- Split Diagnosis Comparison -->
        <section id="sec-meta-split" class="card stack hidden">
          <h2 class="h2">左右个体机制与边界诊断对照</h2>
          <div class="stack" style="gap:8px;">
            <div class="card-inset stack" style="gap:4px;">
              <div class="row-between">
                <strong id="split-note-title-a" style="color:var(--c1);">左</strong>
                <span id="split-eval-a" class="mono tabular muted" style="font-size:11px;">—</span>
              </div>
              <p id="split-note-a" class="muted" style="margin:0;font-size:11.5px;"></p>
            </div>
            <div class="card-inset stack" style="gap:4px;">
              <div class="row-between">
                <strong id="split-note-title-b" style="color:var(--c3);">右</strong>
                <span id="split-eval-b" class="mono tabular muted" style="font-size:11px;">—</span>
              </div>
              <p id="split-note-b" class="muted" style="margin:0;font-size:11.5px;"></p>
            </div>
          </div>
        </section>

        <section class="card stack" style="gap:6px;">
          <h2 class="h2">统一对比观测指引</h2>
          <div class="muted" style="font-size:12px;line-height:1.55;">
            <p style="margin:0 0 4px;">• <strong>V7 纯净不可压缩 NS (16³ / 14D / mirror_a4 ★)</strong>：仅保留 5 项纯净机制（无稳态阈值/可压缩补丁/二阶学习）。在平衡四选一任务上取得 <code>EVAL=0.2408/0.2462</code> 且零暗自激（<code>omit_sensory=0.00%</code>）；切换至 <code>16³</code> 切片热图与涡量场，可见全盒三维涡旋（<code>curl=12.71, sp_dir_div=0.990</code>），冻结流场掉 <code>-11.48%</code>、去中层体力掉 <code>-5.13%</code>。</p>
            <p style="margin:0 0 4px;">• <strong>V6 Mirror A 诊断对照 (8³ 与 16³)</strong>：可在 <code>V6_A</code>（<code>V6A_s0..s2</code>）与 <code>V6_16</code> 查看旧 2 类不平衡 Mirror A 下的 50% 盲猜退化：<code>V6A_s0</code> 虽涌现高速涡旋（<code>curl=139.75</code>）却用 <code>v_sat=4.35e10</code> 解耦；<code>V6A_s1/s2</code> 与 <code>V6G16_s0</code> 则直接压零流场（<code>v=0</code>）。</p>
            <p style="margin:0 0 4px;">• <strong>V6 虚空源汇封闭盒 (Mirror S, 59.85%)</strong>：<code>V6_s2</code> 退化为瞬时 Stokes 势流指南针（<code>curl=0</code>），<code>V6_s1</code> 为无粘壁面强流而 <code>V6_s0</code> 保留温和涡旋；开「Top 长边突触」+「IO 源/汇光晕」可见壁面压差将 93% 有效突触扭向前向。</p>
            <p style="margin:0 0 4px;">• <strong>边界线框与边色编码</strong>：<code>closed_box</code>（V4/V6/V7）全盒 12 条棱为实线并执行六壁粒子碰撞；<code>periodic_yz</code>（V2/V3）沿周期方向显示虚线并执行环面回卷；突触长边蓝=前向/红=反向，IO 绿/红光晕=S/M 源汇。</p>
            <p style="margin:0;">• <strong>V2 Arm C 染色与 V3/V4 对照</strong>：双屏可自由混比 <code>8³</code> 与 <code>16³</code>；查看 <code>C_0</code> vs <code>C_2</code> 选「正染色 <code>dp</code>」，查看 <code>V3_1</code> vs <code>V4_2</code> 选「涡量 <code>|∇×v|</code>」。</p>
          </div>
        </section>
      </div>
    </div>
  </div>

  <!-- 3D Hover Node Probe Tooltip -->
  <div id="probe-tooltip" class="floating-tip hidden tabular"></div>

  <script id="flow3d-data" type="application/json">__FLOW3D_PAYLOAD_JSON__</script>

  <script>
    (function () {
      const DATA = JSON.parse(document.getElementById("flow3d-data").textContent);
      const META = DATA.meta || {};
      const WORLD = DATA.world;
      const WORLDS = DATA.worlds || {};
      const GEOMS = DATA.geoms || {};
      const MODELS = DATA.models;
      const GROUPS = META.groups || [];
      const K_FRAMES = META.k_frames || [0];
      const MODEL_ORDER = META.model_order || Object.keys(MODELS);

      const allPosCache = {};
      function getGridN(m) { return (m && m.grid_n) ? Number(m.grid_n) : 8; }
      function getNMid(m) { return (m && m.n_mid) ? Number(m.n_mid) : WORLD.pos_mid.length; }
      function getNTis(m) { return (m && m.n_tis) ? Number(m.n_tis) : (getNMid(m) + WORLD.pos_mot.length); }
      function getPosMid(m) {
        const gid = (m && m.geom_id && GEOMS[m.geom_id]) ? m.geom_id : "default";
        return (gid !== "default" && GEOMS[gid]) ? GEOMS[gid] : WORLD.pos_mid;
      }
      function getAllPos(m) {
        const gid = (m && m.geom_id && GEOMS[m.geom_id]) ? m.geom_id : "default";
        if (!allPosCache[gid]) allPosCache[gid] = WORLD.pos_s.concat(getPosMid(m), WORLD.pos_mot);
        return allPosCache[gid];
      }
      function getWorldFrames(m) {
        const wt = m && m.world_tag;
        return (wt && WORLDS[wt] && WORLDS[wt].frames) ? WORLDS[wt].frames : WORLD.frames;
      }
      function activeSliceMax() {
        const mA = MODELS[state.compareMode ? state.leftId : state.modelId];
        const mB = state.compareMode ? MODELS[state.rightId] : null;
        return Math.max(getGridN(mA), mB ? getGridN(mB) : 8) - 1;
      }
      function mapSliceIdxForGrid(G) {
        const sMax = Math.max(1, activeSliceMax());
        const frac = Math.max(0, Math.min(1, state.sliceIdx / sMax));
        return Math.max(0, Math.min(G - 1, Math.round(frac * (G - 1))));
      }

      const defaultSingle = (META.default_model_id && MODELS[META.default_model_id]) ? META.default_model_id : MODEL_ORDER[0];
      const defaultLeft = MODELS.V7_0 ? "V7_0" : (MODELS.V6_2 ? "V6_2" : (MODELS.V3_1 ? "V3_1" : MODEL_ORDER[0]));
      const defaultRight = MODELS.V6_2 ? "V6_2" : (MODELS.V4_2 ? "V4_2" : (MODEL_ORDER[1] || MODEL_ORDER[0]));
      const k100Idx = K_FRAMES.indexOf(100);
      const defaultFrameIdx = k100Idx >= 0 ? k100Idx : Math.min(6, K_FRAMES.length - 1);

      const state = {
        compareMode: false,
        groupFilter: "ALL",
        modelId: defaultSingle,
        leftId: defaultLeft,
        rightId: defaultRight,
        sharedCompareScale: false,
        playhead: defaultFrameIdx,
        chapterId: "all",
        chapterStart: 0,
        chapterEnd: Math.max(0, K_FRAMES.length - 1),
        loop: true,
        endHold: 0,
        lastTelTs: 0,
        playing: false,
        speed: 1,
        velMode: "full",
        scalarMode: "vmag",
        fieldStyle: "voxel",
        scaleMode: "frame",
        deltaMode: false,
        sliceAxis: "x",
        sliceIdx: 3,
        showParticles: true,
        showArrows: true,
        showNeurons: true,
        showIoHalo: true,
        showSynEdges: true,
        edgeTopK: 80,
        autoRotate: false,
        particleCount: 300,
        voxelThresh: 0.22,
        voxelOpacity: 0.50,
        yaw: -1.05,
        pitch: 0.40,
        zoom: 1.05,
        sparkHoverIdx: null,
      };

      const decodedCache = {};
      const fieldCache = {};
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
        const isDark = document.documentElement.getAttribute("data-theme") !== "light";
        PAL = {
          isDark,
          fg: g("--fg", isDark ? "#f1f5f9" : "#0f172a"),
          fgRgb: cssToRgb(g("--fg", isDark ? "#f1f5f9" : "#0f172a")),
          muted: g("--muted", isDark ? "#94a3b8" : "#475569"),
          mutedRgb: cssToRgb(g("--muted", isDark ? "#94a3b8" : "#475569")),
          border: g("--border", "rgba(148,163,184,0.16)"),
          borderStrong: g("--border-strong", "rgba(148,163,184,0.34)"),
          c1: g("--c1", "#38bdf8"),
          c2: g("--c2", "#fbbf24"),
          c3: g("--c3", "#34d399"),
          c1Rgb: cssToRgb(g("--c1", "#38bdf8")),
          c2Rgb: cssToRgb(g("--c2", "#fbbf24")),
          c3Rgb: cssToRgb(g("--c3", "#34d399")),
          c4Rgb: cssToRgb(g("--c4", "#a78bfa")),
          c5Rgb: cssToRgb(g("--c5", "#fb7185")),
          c6Rgb: cssToRgb(g("--c6", "#22d3ee")),
          posRgb: cssToRgb(g("--good", "#34d399")),
          warnRgb: cssToRgb(g("--warn", "#fbbf24")),
          negRgb: cssToRgb(g("--bad", "#f87171")),
        };
      }

      function fmtNum(v) {
        if (v === null || v === undefined || Number.isNaN(v)) return "—";
        const av = Math.abs(v);
        if (av === 0) return "0";
        if (av >= 1e4 || (av > 0 && av < 1e-3)) return v.toExponential(2);
        if (av >= 100) return v.toFixed(1);
        return v.toFixed(4).replace(/\.?0+$/, "");
      }

      function decodeModelBytes(id) {
        if (decodedCache[id]) return decodedCache[id];
        const bin = atob(MODELS[id].bin_b64);
        const arr = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
        decodedCache[id] = arr;
        return arr;
      }

      function computeCurlMag(vx, vy, vz, isPer, gridN) {
        const G = gridN || 8;
        const G2 = G * G;
        const N3 = G2 * G;
        const gm1 = G - 1;
        const curl = new Float32Array(N3);
        let sumSq = 0, mx = 0;
        const inv1 = G;
        const inv2 = G * 0.5;
        for (let ix = 0; ix < G; ix++) {
          const xp = ix < gm1 ? ix + 1 : gm1;
          const xm = ix > 0 ? ix - 1 : 0;
          const xs = (ix === 0 || ix === gm1) ? inv1 : inv2;
          for (let iy = 0; iy < G; iy++) {
            const yp = isPer ? ((iy + 1) % G) : (iy < gm1 ? iy + 1 : gm1);
            const ym = isPer ? ((iy + gm1) % G) : (iy > 0 ? iy - 1 : 0);
            const ys = (!isPer && (iy === 0 || iy === gm1)) ? inv1 : inv2;
            for (let iz = 0; iz < G; iz++) {
              const zp = isPer ? ((iz + 1) % G) : (iz < gm1 ? iz + 1 : gm1);
              const zm = isPer ? ((iz + gm1) % G) : (iz > 0 ? iz - 1 : 0);
              const zs = (!isPer && (iz === 0 || iz === gm1)) ? inv1 : inv2;
              const idx = ix * G2 + iy * G + iz;
              const dVz_dy = (vz[ix * G2 + yp * G + iz] - vz[ix * G2 + ym * G + iz]) * ys;
              const dVy_dz = (vy[ix * G2 + iy * G + zp] - vy[ix * G2 + iy * G + zm]) * zs;
              const dVx_dz = (vx[ix * G2 + iy * G + zp] - vx[ix * G2 + iy * G + zm]) * zs;
              const dVz_dx = (vz[xp * G2 + iy * G + iz] - vz[xm * G2 + iy * G + iz]) * xs;
              const dVy_dx = (vy[xp * G2 + iy * G + iz] - vy[xm * G2 + iy * G + iz]) * xs;
              const dVx_dy = (vx[ix * G2 + yp * G + iz] - vx[ix * G2 + ym * G + iz]) * ys;
              const cx = dVz_dy - dVy_dz;
              const cy = dVx_dz - dVz_dx;
              const cz = dVy_dx - dVx_dy;
              const mag = Math.sqrt(cx * cx + cy * cy + cz * cz);
              curl[idx] = mag;
              sumSq += mag * mag;
              if (mag > mx) mx = mag;
            }
          }
        }
        return { curl, curl_rms: Math.sqrt(sumSq / N3), curl_max: mx };
      }

      function decodeRawFrame(id, fIdx) {
        const key = `raw:${id}:${fIdx}`;
        if (fieldCache[key]) return fieldCache[key];
        const m = MODELS[id];
        const raw = decodeModelBytes(id);
        const fm = m.frames[fIdx];
        const base = fIdx * m.stride;
        const G = getGridN(m);
        const N3 = G * G * G;
        const nTis = getNTis(m);

        const vx = new Float32Array(N3);
        const vy = new Float32Array(N3);
        const vz = new Float32Array(N3);
        const p = new Float32Array(N3);
        const h = new Float32Array(nTis);
        const svx = fm.s_vx / 127.0;
        const svy = fm.s_vy / 127.0;
        const svz = fm.s_vz / 127.0;
        const pSpan = (fm.p_max - fm.p_min) / 255.0;
        const offVy = N3, offVz = N3 * 2, offP = N3 * 3, offH = N3 * 4;

        let vSq = 0;
        for (let i = 0; i < N3; i++) {
          vx[i] = (raw[base + i] - 128) * svx;
          vy[i] = (raw[base + offVy + i] - 128) * svy;
          vz[i] = (raw[base + offVz + i] - 128) * svz;
          p[i] = fm.p_min + raw[base + offP + i] * pSpan;
          vSq += vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
        }
        for (let i = 0; i < nTis; i++) h[i] = raw[base + offH + i] / 255.0;

        let dp = null, dm = null;
        if (m.has_dye) {
          dp = new Float32Array(N3);
          dm = new Float32Array(N3);
          const sdp = (fm.dp_max || 0) / 255.0;
          const sdm = (fm.dm_max || 0) / 255.0;
          const offDp = offH + nTis, offDm = offDp + N3;
          for (let i = 0; i < N3; i++) {
            dp[i] = raw[base + offDp + i] * sdp;
            dm[i] = raw[base + offDm + i] * sdm;
          }
        }
        const isPer = m.boundary_mode === "periodic_yz";
        const { curl, curl_rms, curl_max } = computeCurlMag(vx, vy, vz, isPer, G);
        const res = {
          vx, vy, vz, p, h, dp, dm, curl, curl_rms, curl_max,
          gridN: G, nCells: N3, nTis,
          v_grid_rms: Math.sqrt(vSq / N3),
          dv_rms: 0, rel_change: 0, isDelta: false,
          meta: fm,
        };
        fieldCache[key] = res;
        return res;
      }

      function getEffectiveField(id, fIdx) {
        if (!state.deltaMode || fIdx === 0) return decodeRawFrame(id, fIdx);
        const key = `delta:${id}:${fIdx}`;
        if (fieldCache[key]) return fieldCache[key];

        const m = MODELS[id];
        const curr = decodeRawFrame(id, fIdx);
        const prev = decodeRawFrame(id, fIdx - 1);
        const G = curr.gridN, N3 = curr.nCells, nTis = curr.nTis;
        const vx = new Float32Array(N3);
        const vy = new Float32Array(N3);
        const vz = new Float32Array(N3);
        const p = new Float32Array(N3);
        const h = new Float32Array(nTis);
        let dvSq = 0;
        let pMin = Infinity, pMax = -Infinity, sVx = 0, sVy = 0, sVz = 0;
        for (let i = 0; i < N3; i++) {
          vx[i] = curr.vx[i] - prev.vx[i];
          vy[i] = curr.vy[i] - prev.vy[i];
          vz[i] = curr.vz[i] - prev.vz[i];
          p[i] = curr.p[i] - prev.p[i];
          dvSq += vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i];
          if (p[i] < pMin) pMin = p[i];
          if (p[i] > pMax) pMax = p[i];
          if (Math.abs(vx[i]) > sVx) sVx = Math.abs(vx[i]);
          if (Math.abs(vy[i]) > sVy) sVy = Math.abs(vy[i]);
          if (Math.abs(vz[i]) > sVz) sVz = Math.abs(vz[i]);
        }
        for (let i = 0; i < nTis; i++) h[i] = curr.h[i] - prev.h[i];

        let dp = null, dm = null, dpMin = 0, dpMax = 0, dmMin = 0, dmMax = 0;
        if (curr.dp && prev.dp) {
          dp = new Float32Array(N3);
          dm = new Float32Array(N3);
          dpMin = Infinity; dpMax = -Infinity; dmMin = Infinity; dmMax = -Infinity;
          for (let i = 0; i < N3; i++) {
            dp[i] = curr.dp[i] - prev.dp[i];
            dm[i] = curr.dm[i] - prev.dm[i];
            if (dp[i] < dpMin) dpMin = dp[i];
            if (dp[i] > dpMax) dpMax = dp[i];
            if (dm[i] < dmMin) dmMin = dm[i];
            if (dm[i] > dmMax) dmMax = dm[i];
          }
        }
        const isPer = m.boundary_mode === "periodic_yz";
        const { curl, curl_rms, curl_max } = computeCurlMag(vx, vy, vz, isPer, G);
        const dv_rms = Math.sqrt(dvSq / N3);
        const rel_change = dv_rms / Math.max(curr.v_grid_rms, 1e-12);
        const res = {
          vx, vy, vz, p, h, dp, dm, curl, curl_rms, curl_max,
          gridN: G, nCells: N3, nTis,
          v_grid_rms: dv_rms,
          dv_rms, rel_change, isDelta: true,
          deltaMeta: { pMin, pMax, sVx, sVy, sVz, dpMin, dpMax, dmMin, dmMax },
          meta: curr.meta,
        };
        fieldCache[key] = res;
        return res;
      }

      const pDim = (WORLD.frames[0] && WORLD.frames[0].obs) ? WORLD.frames[0].obs.length : 16;
      function makeInterpBuf(nCells, nTis) {
        const nc = nCells || 512;
        const nt = nTis || 196;
        return {
          nCells: nc,
          nTis: nt,
          vx: new Float32Array(nc),
          vy: new Float32Array(nc),
          vz: new Float32Array(nc),
          p: new Float32Array(nc),
          h: new Float32Array(nt),
          dp: new Float32Array(nc),
          dm: new Float32Array(nc),
          obs: new Float32Array(pDim),
        };
      }
      function ensureInterpBuf(vp, nCells, nTis) {
        if (!vp.interpBuf || vp.interpBuf.nCells !== nCells || vp.interpBuf.nTis !== nTis) {
          vp.interpBuf = makeInterpBuf(nCells, nTis);
        }
        return vp.interpBuf;
      }

      function lerpMeta(m0, m1, s, u, i0, i1) {
        const nearest = u < 0.5 ? m0 : m1;
        const mixOpt = (a, b) => (a === null || a === undefined || b === null || b === undefined)
          ? (u < 0.5 ? a : b)
          : (a + (b - a) * s);
        const out = {
          k: Math.round(m0.k + (m1.k - m0.k) * u),
          era: nearest.era,
          s_vx: m0.s_vx + (m1.s_vx - m0.s_vx) * s,
          s_vy: m0.s_vy + (m1.s_vy - m0.s_vy) * s,
          s_vz: m0.s_vz + (m1.s_vz - m0.s_vz) * s,
          p_min: m0.p_min + (m1.p_min - m0.p_min) * s,
          p_max: m0.p_max + (m1.p_max - m0.p_max) * s,
          v_norm: m0.v_norm + (m1.v_norm - m0.v_norm) * s,
          vx_align: m0.vx_align + (m1.vx_align - m0.vx_align) * s,
          transv: m0.transv + (m1.transv - m0.transv) * s,
          vx_efrac: mixOpt(m0.vx_efrac, m1.vx_efrac),
          spatial_div: mixOpt(m0.spatial_div, m1.spatial_div),
          p_mean: m0.p_mean + (m1.p_mean - m0.p_mean) * s,
          p_abs_mean: mixOpt(m0.p_abs_mean, m1.p_abs_mean),
          p_io_drop: mixOpt(m0.p_io_drop, m1.p_io_drop),
          div_rms: m0.div_rms + (m1.div_rms - m0.div_rms) * s,
          W_rms: m0.W_rms + (m1.W_rms - m0.W_rms) * s,
          acc: mixOpt(m0.acc, m1.acc),
          act: nearest.act,
          hit: nearest.hit,
        };
        if (Array.isArray(m0.q_s) && Array.isArray(m1.q_s)) {
          out.q_s = m0.q_s.map((v, idx) => v + ((m1.q_s[idx] || 0) - v) * s);
        } else if (Array.isArray(nearest.q_s)) {
          out.q_s = nearest.q_s;
        }
        if (Array.isArray(m0.q_m) && Array.isArray(m1.q_m)) {
          out.q_m = m0.q_m.map((v, idx) => v + ((m1.q_m[idx] || 0) - v) * s);
        } else if (Array.isArray(nearest.q_m)) {
          out.q_m = nearest.q_m;
        }
        if (m0.dp_max !== undefined || m1.dp_max !== undefined) {
          out.dp_max = mixOpt(m0.dp_max || 0, m1.dp_max || 0);
          out.dm_max = mixOpt(m0.dm_max || 0, m1.dm_max || 0);
          out.dp_sat = mixOpt(m0.dp_sat || 0, m1.dp_sat || 0);
          out.dm_sat = mixOpt(m0.dm_sat || 0, m1.dm_sat || 0);
          out.m_dye = mixOpt(m0.m_dye || 0, m1.m_dye || 0);
          out.m_std = mixOpt(m0.m_std || 0, m1.m_std || 0);
          out.u_bias = mixOpt(m0.u_bias || 0, m1.u_bias || 0);
        }
        return out;
      }

      function getInterpolatedFrame(vp, id, playhead) {
        const m = MODELS[id];
        const wfList = getWorldFrames(m);
        const n = K_FRAMES.length;
        const clamped = Math.max(0, Math.min(n - 1, playhead));
        const i0 = Math.floor(clamped);
        const i1 = Math.min(n - 1, i0 + 1);
        const u = clamped - i0;
        const f0 = getEffectiveField(id, i0);
        const wf0 = wfList[i0];
        if (u <= 1e-4 || i0 === i1) {
          return {
            field: f0,
            obs: wf0.obs,
            wf: wf0,
            i0, i1: i0, u: 0,
            kDisp: K_FRAMES[i0],
            eraDisp: wf0.era,
            isGapJump: false,
          };
        }
        const s = u * u * (3 - 2 * u);
        const f1 = getEffectiveField(id, i1);
        const wf1 = wfList[i1];
        const G = f0.gridN, N3 = f0.nCells, nTis = f0.nTis;
        const buf = ensureInterpBuf(vp, N3, nTis);
        const isPer = m.boundary_mode === "periodic_yz";

        for (let i = 0; i < N3; i++) {
          buf.vx[i] = f0.vx[i] + (f1.vx[i] - f0.vx[i]) * s;
          buf.vy[i] = f0.vy[i] + (f1.vy[i] - f0.vy[i]) * s;
          buf.vz[i] = f0.vz[i] + (f1.vz[i] - f0.vz[i]) * s;
          buf.p[i] = f0.p[i] + (f1.p[i] - f0.p[i]) * s;
        }
        for (let i = 0; i < nTis; i++) {
          buf.h[i] = f0.h[i] + (f1.h[i] - f0.h[i]) * s;
        }
        let dp = null, dm = null;
        if (f0.dp && f1.dp) {
          dp = buf.dp; dm = buf.dm;
          for (let i = 0; i < N3; i++) {
            dp[i] = f0.dp[i] + (f1.dp[i] - f0.dp[i]) * s;
            dm[i] = f0.dm[i] + (f1.dm[i] - f0.dm[i]) * s;
          }
        }
        for (let q = 0; q < pDim; q++) {
          buf.obs[q] = (wf0.obs[q] || 0) + ((wf1.obs[q] || 0) - (wf0.obs[q] || 0)) * s;
        }

        const { curl, curl_rms, curl_max } = computeCurlMag(buf.vx, buf.vy, buf.vz, isPer, G);
        const isDelta = f0.isDelta || f1.isDelta;
        let deltaMeta = null;
        if (isDelta) {
          const dm0 = f0.deltaMeta || { pMin: f0.meta.p_min, pMax: f0.meta.p_max, sVx: f0.meta.s_vx, sVy: f0.meta.s_vy, sVz: f0.meta.s_vz, dpMin: 0, dpMax: f0.meta.dp_max || 0, dmMin: 0, dmMax: f0.meta.dm_max || 0 };
          const dm1 = f1.deltaMeta || { pMin: f1.meta.p_min, pMax: f1.meta.p_max, sVx: f1.meta.s_vx, sVy: f1.meta.s_vy, sVz: f1.meta.s_vz, dpMin: 0, dpMax: f1.meta.dp_max || 0, dmMin: 0, dmMax: f1.meta.dm_max || 0 };
          deltaMeta = {
            pMin: dm0.pMin + (dm1.pMin - dm0.pMin) * s,
            pMax: dm0.pMax + (dm1.pMax - dm0.pMax) * s,
            sVx: dm0.sVx + (dm1.sVx - dm0.sVx) * s,
            sVy: dm0.sVy + (dm1.sVy - dm0.sVy) * s,
            sVz: dm0.sVz + (dm1.sVz - dm0.sVz) * s,
            dpMin: dm0.dpMin + (dm1.dpMin - dm0.dpMin) * s,
            dpMax: dm0.dpMax + (dm1.dpMax - dm0.dpMax) * s,
            dmMin: dm0.dmMin + (dm1.dmMin - dm0.dmMin) * s,
            dmMax: dm0.dmMax + (dm1.dmMax - dm0.dmMax) * s,
          };
        }

        const wfNear = u < 0.5 ? wf0 : wf1;
        const field = {
          vx: buf.vx, vy: buf.vy, vz: buf.vz, p: buf.p, h: buf.h, dp, dm,
          curl, curl_rms, curl_max,
          gridN: G, nCells: N3, nTis,
          v_grid_rms: f0.v_grid_rms + (f1.v_grid_rms - f0.v_grid_rms) * s,
          dv_rms: f0.dv_rms + (f1.dv_rms - f0.dv_rms) * s,
          rel_change: f0.rel_change + (f1.rel_change - f0.rel_change) * s,
          isDelta, deltaMeta,
          meta: lerpMeta(f0.meta, f1.meta, s, u, i0, i1),
        };
        return {
          field,
          obs: buf.obs,
          wf: wfNear,
          i0, i1, u,
          kDisp: Math.round(K_FRAMES[i0] + (K_FRAMES[i1] - K_FRAMES[i0]) * u),
          eraDisp: wfNear.era,
          isGapJump: (K_FRAMES[i1] - K_FRAMES[i0]) > 10,
        };
      }

      function wrap01(v) { return v - Math.floor(v); }
      function clamp01(v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

      function sampleTrilinear(arr, x, y, z, isPer, gridN) {
        const G = gridN || 8;
        const G2 = G * G;
        const gm1 = G - 1.0, gm2 = Math.max(0, G - 2);
        const sx = Math.max(0.0, Math.min(gm1, x * G - 0.5));
        const i0 = Math.min(gm2, Math.floor(sx)), tx = sx - i0, i1 = i0 + 1;
        let j0, j1, ty, k0, k1, tz;
        if (isPer) {
          const sy = wrap01(y) * G - 0.5, j0f = Math.floor(sy);
          ty = sy - j0f; j0 = ((j0f % G) + G) % G; j1 = (j0 + 1) % G;
          const sz = wrap01(z) * G - 0.5, k0f = Math.floor(sz);
          tz = sz - k0f; k0 = ((k0f % G) + G) % G; k1 = (k0 + 1) % G;
        } else {
          const sy = Math.max(0.0, Math.min(gm1, y * G - 0.5));
          j0 = Math.min(gm2, Math.floor(sy)); ty = sy - j0; j1 = j0 + 1;
          const sz = Math.max(0.0, Math.min(gm1, z * G - 0.5));
          k0 = Math.min(gm2, Math.floor(sz)); tz = sz - k0; k1 = k0 + 1;
        }
        const wx0 = 1.0 - tx, wy0 = 1.0 - ty, wz0 = 1.0 - tz;
        const v00 = wz0 * arr[i0 * G2 + j0 * G + k0] + tz * arr[i0 * G2 + j0 * G + k1];
        const v01 = wz0 * arr[i0 * G2 + j1 * G + k0] + tz * arr[i0 * G2 + j1 * G + k1];
        const v10 = wz0 * arr[i1 * G2 + j0 * G + k0] + tz * arr[i1 * G2 + j0 * G + k1];
        const v11 = wz0 * arr[i1 * G2 + j1 * G + k0] + tz * arr[i1 * G2 + j1 * G + k1];
        return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
      }

      function sampleSliceBilinear(arr, axis, sIdx, uNorm, vNorm, gridN) {
        const G = gridN || 8;
        const G2 = G * G;
        const gm1 = G - 1.0, gm2 = Math.max(0, G - 2);
        const fa = Math.max(0, Math.min(gm1, uNorm * G - 0.5));
        const fb = Math.max(0, Math.min(gm1, vNorm * G - 0.5));
        const a0 = Math.min(gm2, Math.floor(fa)), ta = fa - a0, a1 = a0 + 1;
        const b0 = Math.min(gm2, Math.floor(fb)), tb = fb - b0, b1 = b0 + 1;
        const getV = (a, b) => {
          const ix = axis === "x" ? sIdx : a;
          const iy = axis === "y" ? sIdx : (axis === "x" ? a : b);
          const iz = axis === "z" ? sIdx : b;
          return arr[ix * G2 + iy * G + iz];
        };
        const v00 = getV(a0, b0), v10 = getV(a1, b0), v01 = getV(a0, b1), v11 = getV(a1, b1);
        return (1 - ta) * ((1 - tb) * v00 + tb * v01) + ta * ((1 - tb) * v10 + tb * v11);
      }

      function sampleColormap(t, mode, signedMode) {
        const u = Math.max(0, Math.min(1, t));
        if (signedMode) {
          const mid = PAL.isDark ? [42, 52, 68] : [226, 232, 240];
          return u < 0.5 ? mixRgb(PAL.c6Rgb, mid, u * 2.0) : mixRgb(mid, PAL.c2Rgb, (u - 0.5) * 2.0);
        }
        if (mode === "dp") {
          const low = PAL.isDark ? [18, 46, 36] : [222, 248, 236];
          return u < 0.5 ? mixRgb(low, PAL.c3Rgb, u * 2.0) : mixRgb(PAL.c3Rgb, [250, 224, 66], (u - 0.5) * 2.0);
        }
        if (mode === "dm") {
          const low = PAL.isDark ? [48, 22, 38] : [252, 232, 242];
          return u < 0.5 ? mixRgb(low, PAL.c5Rgb, u * 2.0) : mixRgb(PAL.c5Rgb, PAL.c2Rgb, (u - 0.5) * 2.0);
        }
        if (mode === "curl") {
          const low = PAL.isDark ? [34, 24, 62] : [237, 233, 254];
          return u < 0.5 ? mixRgb(low, PAL.c4Rgb, u * 2.0) : mixRgb(PAL.c4Rgb, PAL.c2Rgb, (u - 0.5) * 2.0);
        }
        return u < 0.55 ? mixRgb(PAL.c6Rgb, PAL.c2Rgb, u / 0.55) : mixRgb(PAL.c2Rgb, PAL.c5Rgb, (u - 0.55) / 0.45);
      }

      function getScalarStats(field, model) {
        if (state.scalarMode === "off") return null;
        if (state.scalarMode === "curl") {
          const maxV = (!field.isDelta && state.scaleMode === "global")
            ? Math.max(field.curl_max, model.global_curl_max || field.curl_max)
            : field.curl_max;
          return { arr: field.curl, minV: 0, maxV, signed: false, mode: "curl", title: field.isDelta ? "Δ涡量 |∇×Δv|" : "涡量 |∇×v|" };
        }
        if (state.scalarMode === "vmag") {
          const N3 = field.nCells || field.vx.length;
          const out = new Float32Array(N3);
          let mx = 0;
          const tScale = state.velMode === "transv5" ? 5.0 : 1.0;
          const xOn = state.velMode === "transv_only" ? 0.0 : 1.0;
          for (let i = 0; i < N3; i++) {
            const vx = field.vx[i] * xOn, vy = field.vy[i] * tScale, vz = field.vz[i] * tScale;
            const mag = Math.sqrt(vx * vx + vy * vy + vz * vz);
            out[i] = mag;
            if (mag > mx) mx = mag;
          }
          const maxV = (!field.isDelta && state.scaleMode === "global" && state.velMode === "full") ? Math.max(mx, model.global_v_max) : mx;
          const baseT = state.velMode === "transv_only" ? "横向流速 |v_yz|" : "流速 |v|";
          return { arr: out, minV: 0, maxV, signed: false, mode: "vmag", title: field.isDelta ? `Δ${baseT}` : baseT };
        }
        if (state.scalarMode === "vx") {
          const frameLim = field.isDelta ? Math.max(field.deltaMeta.sVx, 1e-12) : Math.max(field.meta.s_vx, 1e-12);
          const lim = (!field.isDelta && state.scaleMode === "global") ? model.global_v_max : frameLim;
          return { arr: field.vx, minV: -lim, maxV: lim, signed: true, mode: "vx", title: field.isDelta ? "Δ轴向速度 vx" : "轴向速度 vx (±x)" };
        }
        if (state.scalarMode === "dp" && field.dp) {
          if (field.isDelta) {
            const lim = Math.max(Math.abs(field.deltaMeta.dpMin), Math.abs(field.deltaMeta.dpMax), 1e-12);
            return { arr: field.dp, minV: -lim, maxV: lim, signed: true, mode: "dp", title: "Δ正染色 dp" };
          }
          const maxV = state.scaleMode === "global" ? (model.global_dp_max || field.meta.dp_max || 0) : (field.meta.dp_max || 0);
          return { arr: field.dp, minV: 0, maxV, signed: false, mode: "dp", title: "正染色 dp" };
        }
        if (state.scalarMode === "dm" && field.dm) {
          if (field.isDelta) {
            const lim = Math.max(Math.abs(field.deltaMeta.dmMin), Math.abs(field.deltaMeta.dmMax), 1e-12);
            return { arr: field.dm, minV: -lim, maxV: lim, signed: true, mode: "dm", title: "Δ负染色 dm" };
          }
          const maxV = state.scaleMode === "global" ? (model.global_dm_max || field.meta.dm_max || 0) : (field.meta.dm_max || 0);
          return { arr: field.dm, minV: 0, maxV, signed: false, mode: "dm", title: "负染色 dm" };
        }
        // Pressure p
        let minV = field.isDelta ? field.deltaMeta.pMin : (state.scaleMode === "global" ? model.global_p_min : field.meta.p_min);
        let maxV = field.isDelta ? field.deltaMeta.pMax : (state.scaleMode === "global" ? model.global_p_max : field.meta.p_max);
        const isSigned = field.isDelta || (minV < -1e-12 && maxV > 1e-12);
        if (isSigned) {
          const lim = Math.max(Math.abs(minV), Math.abs(maxV), 1e-12);
          minV = -lim; maxV = lim;
        }
        return { arr: field.p, minV, maxV, signed: isSigned, mode: "p", title: field.isDelta ? "Δ压力 p" : "压力 p" };
      }

      function seedParticle(p, isPer, uniformX) {
        const x = isPer
          ? (uniformX ? 0.04 + Math.random() * 0.90 : 0.04 + Math.random() * 0.25)
          : (0.06 + Math.random() * 0.88);
        p.x = x;
        p.y = isPer ? Math.random() : (0.06 + Math.random() * 0.88);
        p.z = isPer ? Math.random() : (0.06 + Math.random() * 0.88);
        p.age = Math.floor(Math.random() * 45);
        p.maxAge = 75 + Math.floor(Math.random() * 75);
        p.trail = [[p.x, p.y, p.z]];
        p.vx = 0; p.spd = 0;
      }
      function makeParticlePool(n, isPer) {
        const arr = [];
        for (let i = 0; i < n; i++) { const p = {}; seedParticle(p, isPer, true); arr.push(p); }
        return arr;
      }

      const viewports = {
        a: {
          key: "a",
          canvas: document.getElementById("canvas-3d-a"),
          sliceCanvas: document.getElementById("canvas-slice-a"),
          particles: makeParticlePool(state.particleCount, MODELS[defaultSingle].boundary_mode === "periodic_yz"),
          interpBuf: makeInterpBuf(Math.pow(getGridN(MODELS[defaultSingle]), 3), getNTis(MODELS[defaultSingle])),
          streamCache: null,
          hitTargets: [],
          hoverTarget: null,
          lastFrame: null,
          lastField: null,
          lastScalar: null,
        },
        b: {
          key: "b",
          canvas: document.getElementById("canvas-3d-b"),
          sliceCanvas: document.getElementById("canvas-slice-b"),
          particles: makeParticlePool(state.particleCount, MODELS[defaultRight].boundary_mode === "periodic_yz"),
          interpBuf: makeInterpBuf(Math.pow(getGridN(MODELS[defaultRight]), 3), getNTis(MODELS[defaultRight])),
          streamCache: null,
          hitTargets: [],
          hoverTarget: null,
          lastFrame: null,
          lastField: null,
          lastScalar: null,
        },
      };

      const STREAM_SEEDS = [];
      for (const sx of [0.14, 0.38, 0.62, 0.86]) {
        for (const sy of [0.14, 0.38, 0.62, 0.86]) {
          for (const sz of [0.18, 0.50, 0.82]) {
            STREAM_SEEDS.push([sx, sy, sz]);
          }
        }
      }

      function computeStaticStreamlines(vp, modelId, field, model) {
        const isPer = model.boundary_mode === "periodic_yz";
        const cacheKey = `${modelId}:${Math.round(state.playhead * 100)}:${state.velMode}:${state.deltaMode ? 1 : 0}:${isPer ? 1 : 0}`;
        if (vp.streamCache && vp.streamCache.key === cacheKey) return vp.streamCache.lines;

        const G = field.gridN || getGridN(model);
        const transvOnly = state.velMode === "transv_only";
        const transvMult = state.velMode === "transv5" ? 5.0 : 1.0;
        const refV = Math.max(field.isDelta ? field.dv_rms : field.meta.v_norm, field.meta.transv, 1e-12);
        const ds = 0.030;
        const sampleDir = (px, py, pz) => {
          const cx = clamp01(px);
          const cy = isPer ? py : clamp01(py);
          const cz = isPer ? pz : clamp01(pz);
          const ux = transvOnly ? 0.0 : sampleTrilinear(field.vx, cx, cy, cz, isPer, G);
          const uy = sampleTrilinear(field.vy, cx, cy, cz, isPer, G) * transvMult;
          const uz = sampleTrilinear(field.vz, cx, cy, cz, isPer, G) * transvMult;
          const mag = Math.sqrt(ux * ux + uy * uy + uz * uz);
          if (mag < 1e-9) return null;
          return [ux / mag, uy / mag, uz / mag, ux, mag];
        };

        const traceBranch = (sx, sy, sz, dirSign, maxSteps) => {
          const pts = [];
          let x = sx, y = sy, z = sz;
          for (let st = 0; st < maxSteps; st++) {
            const d1 = sampleDir(x, y, z);
            if (!d1) break;
            const mx = x + dirSign * d1[0] * ds * 0.5;
            const my = isPer ? wrap01(y + dirSign * d1[1] * ds * 0.5) : (y + dirSign * d1[1] * ds * 0.5);
            const mz = isPer ? wrap01(z + dirSign * d1[2] * ds * 0.5) : (z + dirSign * d1[2] * ds * 0.5);
            const d2 = sampleDir(mx, my, mz);
            if (!d2) break;
            let nx = x + dirSign * d2[0] * ds;
            let ny = y + dirSign * d2[1] * ds;
            let nz = z + dirSign * d2[2] * ds;
            if (isPer) {
              ny = wrap01(ny);
              nz = wrap01(nz);
            }
            const outX = nx < 0.015 || nx > 0.985;
            const outYZ = !isPer && (ny < 0.015 || ny > 0.985 || nz < 0.015 || nz > 0.985);
            if (outX || outYZ) {
              nx = clamp01(nx);
              if (!isPer) { ny = clamp01(ny); nz = clamp01(nz); }
              pts.push([nx, ny, nz, d2[3], Math.min(1, d2[4] / (refV * 1.6))]);
              break;
            }
            pts.push([nx, ny, nz, d2[3], Math.min(1, d2[4] / (refV * 1.6))]);
            x = nx; y = ny; z = nz;
          }
          return pts;
        };

        const lines = [];
        for (const [sx, sy, sz] of STREAM_SEEDS) {
          const d0 = sampleDir(sx, sy, sz);
          if (!d0) continue;
          const bwd = traceBranch(sx, sy, sz, -1, 6);
          const fwd = traceBranch(sx, sy, sz, 1, 14);
          if (bwd.length + fwd.length < 2) continue;
          const pts = [];
          for (let i = bwd.length - 1; i >= 0; i--) pts.push(bwd[i]);
          pts.push([sx, sy, sz, d0[3], Math.min(1, d0[4] / (refV * 1.6))]);
          for (let i = 0; i < fwd.length; i++) pts.push(fwd[i]);
          const mid = pts[Math.floor(pts.length * 0.5)];
          lines.push({ pts, vxMid: mid[3], spdMid: mid[4] });
        }
        vp.streamCache = { key: cacheKey, lines };
        return lines;
      }

      function syncParticlePoolSize() {
        const mA = MODELS[state.compareMode ? state.leftId : state.modelId];
        const mB = MODELS[state.rightId];
        const specs = [[viewports.a, mA], [viewports.b, mB]];
        for (const [vp, mod] of specs) {
          const isPer = mod && mod.boundary_mode === "periodic_yz";
          while (vp.particles.length < state.particleCount) {
            const p = {}; seedParticle(p, isPer, true); vp.particles.push(p);
          }
          if (vp.particles.length > state.particleCount) vp.particles.length = state.particleCount;
        }
      }

      function computeCamera(w, h) {
        const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
        const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
        const dir = [cp * cy, cp * sy, sp];
        const right = [-sy, cy, 0];
        const up = [-sp * cy, -sp * sy, cp];
        const focal = Math.min(w, h) * 1.44 * state.zoom;
        const camDist = 2.55;
        return {
          dir, right, up, focal, camDist,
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

      function stepParticles(pool, dt, field, model) {
        const refBase = field.isDelta ? field.dv_rms : field.meta.v_norm;
        if (refBase <= 1e-12 && field.meta.transv <= 1e-12) return;
        const isPer = model.boundary_mode === "periodic_yz";
        const transvOnly = state.velMode === "transv_only";
        const transvMult = state.velMode === "transv5" ? 5.0 : 1.0;

        let refV = refBase;
        if (transvOnly) refV = Math.max(field.meta.transv, Math.max(field.meta.s_vy, field.meta.s_vz), 1e-12);
        else if (!field.isDelta && state.scaleMode === "global") refV = Math.max(model.global_v_max * 0.55, 1e-12);
        else refV = Math.max(refBase, 1e-12);

        const G = field.gridN || getGridN(model);
        const speedGain = (0.48 / refV) * dt;
        const sampleVel = (px, py, pz) => {
          const cx = clamp01(px);
          const cy = isPer ? py : clamp01(py);
          const cz = isPer ? pz : clamp01(pz);
          const ux = transvOnly ? 0.0 : sampleTrilinear(field.vx, cx, cy, cz, isPer, G);
          const uy = sampleTrilinear(field.vy, cx, cy, cz, isPer, G) * transvMult;
          const uz = sampleTrilinear(field.vz, cx, cy, cz, isPer, G) * transvMult;
          return [ux, uy, uz];
        };

        for (const p of pool) {
          const v1 = sampleVel(p.x, p.y, p.z);
          const mx = p.x + v1[0] * speedGain * 0.5;
          const my = isPer ? wrap01(p.y + v1[1] * speedGain * 0.5) : (p.y + v1[1] * speedGain * 0.5);
          const mz = isPer ? wrap01(p.z + v1[2] * speedGain * 0.5) : (p.z + v1[2] * speedGain * 0.5);
          const v2 = sampleVel(mx, my, mz);

          p.x += v2[0] * speedGain;
          p.y = isPer ? wrap01(p.y + v2[1] * speedGain) : (p.y + v2[1] * speedGain);
          p.z = isPer ? wrap01(p.z + v2[2] * speedGain) : (p.z + v2[2] * speedGain);
          p.vx = v2[0];
          p.spd = Math.min(1.0, Math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]) / (refV * 1.6));
          p.age++;

          const hitWallX = p.x > 0.975 || p.x < 0.015;
          const hitWallYZ = !isPer && (p.y > 0.985 || p.y < 0.015 || p.z > 0.985 || p.z < 0.015);
          if (p.age > p.maxAge || hitWallX || hitWallYZ) {
            seedParticle(p, isPer, transvOnly || !isPer);
          } else {
            p.trail.push([p.x, p.y, p.z]);
            if (p.trail.length > 11) p.trail.shift();
          }
        }
      }

      function drawTriadGizmo(ctx, w, h, cam) {
        const cx = w - 42, cy = h - 42, len = 22;
        const axes = [
          { vec: [1, 0, 0], lbl: "+X", col: PAL.c1 },
          { vec: [0, 1, 0], lbl: "+Y", col: PAL.c3 },
          { vec: [0, 0, 1], lbl: "+Z", col: PAL.c2 },
        ];
        const items = axes.map((a) => {
          const px = a.vec[0] * cam.right[0] + a.vec[1] * cam.right[1] + a.vec[2] * cam.right[2];
          const py = a.vec[0] * cam.up[0] + a.vec[1] * cam.up[1] + a.vec[2] * cam.up[2];
          const pz = a.vec[0] * cam.dir[0] + a.vec[1] * cam.dir[1] + a.vec[2] * cam.dir[2];
          return { ...a, sx: cx + px * len, sy: cy - py * len, pz };
        }).sort((a, b) => a.pz - b.pz);

        ctx.save();
        ctx.fillStyle = PAL.isDark ? "rgba(15,23,42,0.58)" : "rgba(255,255,255,0.82)";
        ctx.strokeStyle = PAL.border;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(cx, cy, 30, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

        ctx.font = "600 10px sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        for (const a of items) {
          ctx.strokeStyle = a.col; ctx.lineWidth = 1.8;
          ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(a.sx, a.sy); ctx.stroke();
          ctx.fillStyle = a.col;
          ctx.fillText(a.lbl, cx + (a.sx - cx) * 1.28, cy + (a.sy - cy) * 1.28);
        }
        ctx.restore();
      }

      const CUBE_CORNERS = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
      // [cornerA, cornerB, face1, face2, isYZPeriodicEdge]
      const CUBE_EDGES = [
        [0,1,0,3,true], [1,2,0,4,false], [2,3,0,5,true], [3,0,0,2,false],
        [4,5,1,3,true], [5,6,1,4,false], [6,7,1,5,true], [7,4,1,2,false],
        [0,4,2,3,false], [1,5,4,3,false], [2,6,4,5,false], [3,7,2,5,false],
      ];
      const FACE_NORMALS = [[0,0,-1], [0,0,1], [-1,0,0], [0,-1,0], [1,0,0], [0,1,0]];

      function renderViewport(vp, modelId, dt, sharedBounds) {
        const model = MODELS[modelId];
        const isPer = model.boundary_mode === "periodic_yz";
        const snap = getInterpolatedFrame(vp, modelId, state.playhead);
        const field = snap.field;
        vp.lastFrame = snap;
        vp.lastField = field;
        if (state.playing && state.showParticles) stepParticles(vp.particles, dt, field, model);

        const canvas = vp.canvas;
        const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (w <= 0 || h <= 0) return;
        const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
        if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }

        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const cam = computeCamera(w, h);
        const drawEndWall = (xv, rgb, alpha) => {
          const q0 = cam.proj(xv, 0, 0), q1 = cam.proj(xv, 1, 0), q2 = cam.proj(xv, 1, 1), q3 = cam.proj(xv, 0, 1);
          ctx.fillStyle = rgbStr(rgb, alpha);
          ctx.beginPath();
          ctx.moveTo(q0.sx, q0.sy); ctx.lineTo(q1.sx, q1.sy); ctx.lineTo(q2.sx, q2.sy); ctx.lineTo(q3.sx, q3.sy);
          ctx.closePath(); ctx.fill();
        };
        drawEndWall(0, PAL.c1Rgb, PAL.isDark ? 0.08 : 0.06);
        drawEndWall(1, PAL.c3Rgb, PAL.isDark ? 0.07 : 0.05);

        // Boundary-aware depth-cued wireframe: closed_box = rigid solid walls; periodic_yz = dashed Y/Z edges
        const corners = CUBE_CORNERS.map((c) => cam.proj(c[0], c[1], c[2]));
        const faceFront = FACE_NORMALS.map((n) => n[0]*cam.dir[0] + n[1]*cam.dir[1] + n[2]*cam.dir[2] > 0);
        ctx.save();
        for (const [a, b, f1, f2, isXAxisEdge] of CUBE_EDGES) {
          const isFront = faceFront[f1] || faceFront[f2];
          if (isPer) {
            // In periodic_yz, X=0 and X=1 end-walls are solid; Y/Z wrapping edges (along X or Y/Z wrap) are dashed
            ctx.setLineDash(isXAxisEdge ? [4, 4] : []);
          } else {
            ctx.setLineDash(isFront ? [] : [3, 3]);
          }
          ctx.strokeStyle = rgbStr(PAL.fgRgb, isFront ? (PAL.isDark ? 0.42 : 0.36) : (PAL.isDark ? 0.14 : 0.16));
          ctx.lineWidth = !isPer && isFront ? 1.3 : (isFront ? 1.15 : 0.9);
          ctx.beginPath();
          ctx.moveTo(corners[a].sx, corners[a].sy);
          ctx.lineTo(corners[b].sx, corners[b].sy);
          ctx.stroke();
        }
        ctx.restore();

        let sc = getScalarStats(field, model);
        if (sc && sharedBounds) sc = { ...sc, minV: sharedBounds.minV, maxV: sharedBounds.maxV };
        vp.lastScalar = sc;
        updateViewportColorbar(vp.key, sc);

        const items = [];
        const newHits = [];

        const G = field.gridN || getGridN(model);
        const G2 = G * G;
        const invG = 1.0 / G;

        if (sc) {
          const span = Math.max(1e-30, sc.maxV - sc.minV);
          if (state.fieldStyle === "slice") {
            const sIdx = mapSliceIdxForGrid(G), coordC = (sIdx + 0.5) * invG, N = G >= 16 ? 24 : 16, step = 1.0 / N;
            for (let ia = 0; ia < N; ia++) for (let ib = 0; ib < N; ib++) {
              const u0 = ia * step, u1 = (ia + 1) * step, uc = (ia + 0.5) * step;
              const v0 = ib * step, v1 = (ib + 1) * step, vc = (ib + 0.5) * step;
              const val = sampleSliceBilinear(sc.arr, state.sliceAxis, sIdx, uc, vc, G);
              const t = Math.max(0, Math.min(1, (val - sc.minV) / span));
              const mag = sc.signed ? Math.abs(t - 0.5) * 2.0 : t;
              let pts;
              if (state.sliceAxis === "x") pts = [[coordC, u0, v0],[coordC, u1, v0],[coordC, u1, v1],[coordC, u0, v1]];
              else if (state.sliceAxis === "y") pts = [[u0, coordC, v0],[u1, coordC, v0],[u1, coordC, v1],[u0, coordC, v1]];
              else pts = [[u0, v0, coordC],[u1, v0, coordC],[u1, v1, coordC],[u0, v1, coordC]];
              const pp = pts.map((pt) => cam.proj(pt[0], pt[1], pt[2]));
              const depth = (pp[0].depth + pp[1].depth + pp[2].depth + pp[3].depth) * 0.25;
              items.push({ kind: "quad", depth, pp, fill: rgbStr(sampleColormap(t, sc.mode, sc.signed), 0.28 + 0.56 * mag) });
            }
          } else {
            const vRadScale = 8.0 / G;
            for (let ix = 0; ix < G; ix++) for (let iy = 0; iy < G; iy++) for (let iz = 0; iz < G; iz++) {
              const val = sc.arr[ix * G2 + iy * G + iz];
              const t = Math.max(0, Math.min(1, (val - sc.minV) / span));
              const mag = sc.signed ? Math.abs(t - 0.5) * 2.0 : t;
              if (mag < state.voxelThresh) continue;
              const pProj = cam.proj((ix + 0.5) * invG, (iy + 0.5) * invG, (iz + 0.5) * invG);
              const normMag = (mag - state.voxelThresh) / Math.max(0.05, 1.0 - state.voxelThresh);
              items.push({
                kind: "voxel", depth: pProj.depth + 0.02, sx: pProj.sx, sy: pProj.sy,
                r: (0.008 + 0.026 * mag) * vRadScale * pProj.k,
                fill: rgbStr(sampleColormap(t, sc.mode, sc.signed), state.voxelOpacity * (0.14 + 0.76 * normMag * normMag)),
              });
            }
          }
        }

        if (state.showSynEdges && Array.isArray(model.syn_edges)) {
          const allPos = getAllPos(model);
          const lim = Math.min(state.edgeTopK, model.syn_edges.length);
          for (let ei = 0; ei < lim; ei++) {
            const e = model.syn_edges[ei];
            const pSrc = allPos[e[0]], pDst = allPos[e[1]];
            if (!pSrc || !pDst) continue;
            if (isPer && (Math.abs(pSrc[1] - pDst[1]) > 0.5 || Math.abs(pSrc[2] - pDst[2]) > 0.5)) continue;
            const q0 = cam.proj(pSrc[0], pSrc[1], pSrc[2]), q1 = cam.proj(pDst[0], pDst[1], pDst[2]);
            const col = e[3] > 0 ? PAL.c1Rgb : PAL.negRgb;
            items.push({
              kind: "synedge",
              depth: (q0.depth + q1.depth) * 0.5 + 0.01,
              x0: q0.sx, y0: q0.sy, x1: q1.sx, y1: q1.sy,
              stroke: rgbStr(col, 0.11 + 0.36 * e[2]),
              lw: 0.65 + 1.15 * e[2],
            });
          }
        }

        const vCheck = field.isDelta ? field.dv_rms : field.meta.v_norm;
        if (state.showArrows && (vCheck > 1e-12 || field.meta.transv > 1e-12)) {
          const transvOnly = state.velMode === "transv_only";
          const tMult = state.velMode === "transv5" ? 5.0 : 1.0;
          const sIdxA = mapSliceIdxForGrid(G);
          const volAx = G >= 16 ? [1, 5, 9, 13] : [0, 2, 4, 6];
          const slcAx = G >= 16 ? [1, 3, 5, 7, 9, 11, 13, 15] : [0, 2, 4, 6];
          const isSlice = state.fieldStyle === "slice";
          const axX = isSlice && state.sliceAxis === "x" ? [sIdxA] : (isSlice ? slcAx : volAx);
          const axY = isSlice && state.sliceAxis === "y" ? [sIdxA] : (isSlice ? slcAx : volAx);
          const axZ = isSlice && state.sliceAxis === "z" ? [sIdxA] : (isSlice ? slcAx : volAx);

          let refMax = 1e-12;
          for (const ix of axX) for (const iy of axY) for (const iz of axZ) {
            const id = ix * G2 + iy * G + iz;
            const vx = transvOnly ? 0 : field.vx[id], vy = field.vy[id] * tMult, vz = field.vz[id] * tMult;
            const m = Math.sqrt(vx * vx + vy * vy + vz * vz);
            if (m > refMax) refMax = m;
          }
          if (!field.isDelta && state.scaleMode === "global" && state.velMode === "full") {
            refMax = Math.max(refMax, model.global_v_max);
          }
          const arrowScale = 0.155 / refMax;
          const isClosedLoop = model.forcing_mode === "closed_loop_neuron_body_force" || model.forcing_mode === "closed_loop_io_source_sink";
          for (const ix of axX) for (const iy of axY) for (const iz of axZ) {
            const id = ix * G2 + iy * G + iz;
            const vx = transvOnly ? 0 : field.vx[id], vy = field.vy[id] * tMult, vz = field.vz[id] * tMult;
            const m = Math.sqrt(vx * vx + vy * vy + vz * vz);
            const t = Math.min(1, m / refMax);
            if (t < 0.03) continue;
            const x0 = (ix + 0.5) * invG, y0 = (iy + 0.5) * invG, z0 = (iz + 0.5) * invG;
            const p0 = cam.proj(x0, y0, z0), p1 = cam.proj(x0 + vx * arrowScale, y0 + vy * arrowScale, z0 + vz * arrowScale);
            const col = isClosedLoop ? (vx >= 0 ? PAL.c1Rgb : PAL.negRgb) : sampleColormap(t, "vmag", false);
            items.push({ kind: "arrow", depth: (p0.depth + p1.depth) * 0.5, x0: p0.sx, y0: p0.sy, x1: p1.sx, y1: p1.sy, stroke: rgbStr(col, 0.65 + 0.32 * t), lw: 1.1 + 1.15 * t });
          }
        }

        if (state.showNeurons || state.showIoHalo) {
          const wf = snap.wf;
          const fm = field.meta;
          const obsArr = snap.obs;
          const posMid = getPosMid(model);
          const nMid = posMid.length;
          const midRadScale = nMid > 300 ? 0.68 : 1.0;
          let maxQ = 1e-6;
          if (Array.isArray(fm.q_s)) for (const v of fm.q_s) maxQ = Math.max(maxQ, Math.abs(v));
          if (Array.isArray(fm.q_m)) for (const v of fm.q_m) maxQ = Math.max(maxQ, Math.abs(v));
          for (let q = 0; q < WORLD.pos_s.length; q++) {
            const pt = WORLD.pos_s[q], pr = cam.proj(pt[0], pt[1], pt[2]);
            const sv = obsArr[q] || 0, mag = Math.min(1, Math.abs(sv));
            if (state.showNeurons) {
              const col = sv > 0.01 ? PAL.posRgb : (sv < -0.01 ? PAL.negRgb : PAL.mutedRgb);
              const isHover = vp.hoverTarget && vp.hoverTarget.kind === "S" && vp.hoverTarget.idx === q;
              items.push({ kind: "port", depth: pr.depth - 0.01, sx: pr.sx, sy: pr.sy, r: (0.013 + 0.015 * mag) * pr.k, fill: rgbStr(col, 0.42 + 0.55 * mag), isHover });
              newHits.push({ kind: "S", idx: q, pt, sx: pr.sx, sy: pr.sy, val: sv });
            }
            if (state.showIoHalo && Array.isArray(fm.q_s) && Math.abs(fm.q_s[q]) > 1e-4) {
              const qn = Math.min(1, Math.abs(fm.q_s[q]) / maxQ);
              const hCol = fm.q_s[q] >= 0 ? PAL.posRgb : PAL.negRgb;
              items.push({ kind: "halo", depth: pr.depth - 0.02, sx: pr.sx, sy: pr.sy, r: (0.022 + 0.036 * qn) * pr.k, stroke: rgbStr(hCol, 0.40 + 0.52 * qn), fill: rgbStr(hCol, 0.14 + 0.22 * qn) });
            }
          }
          if (state.showNeurons) {
            for (let i = 0; i < nMid; i++) {
              const pt = posMid[i], pr = cam.proj(pt[0], pt[1], pt[2]);
              const hv = field.h[i] || 0;
              const mag = Math.min(1, Math.abs(hv) * (field.isDelta ? 3.0 : 1.5));
              const col = field.isDelta ? (hv >= 0 ? PAL.posRgb : PAL.negRgb) : mixRgb(PAL.mutedRgb, PAL.warnRgb, mag);
              const isHover = vp.hoverTarget && vp.hoverTarget.kind === "N" && vp.hoverTarget.idx === i;
              items.push({ kind: "dot", depth: pr.depth, sx: pr.sx, sy: pr.sy, r: (0.005 + 0.012 * Math.min(1, Math.abs(hv))) * midRadScale * pr.k, fill: rgbStr(col, 0.28 + 0.68 * Math.min(1, Math.abs(hv))), isHover });
              newHits.push({ kind: "N", idx: i, pt, sx: pr.sx, sy: pr.sy, val: hv });
            }
          }
          for (let a = 0; a < WORLD.pos_mot.length; a++) {
            const pt = WORLD.pos_mot[a], pr = cam.proj(pt[0], pt[1], pt[2]);
            const hv = field.h[nMid + a] || 0;
            if (state.showIoHalo && Array.isArray(fm.q_m) && Math.abs(fm.q_m[a]) > 1e-4) {
              const qn = Math.min(1, Math.abs(fm.q_m[a]) / maxQ);
              const hCol = fm.q_m[a] >= 0 ? PAL.posRgb : PAL.negRgb;
              items.push({ kind: "halo", depth: pr.depth - 0.02, sx: pr.sx, sy: pr.sy, r: (0.028 + 0.048 * qn) * pr.k, stroke: rgbStr(hCol, 0.45 + 0.50 * qn), fill: rgbStr(hCol, 0.16 + 0.24 * qn) });
            }
            if (state.showNeurons) {
              const isAct = fm.act === a, isTgt = wf.rdy && wf.tgt === a;
              const ringCol = isAct ? (fm.hit === 1 ? PAL.posRgb : PAL.negRgb) : (isTgt ? PAL.c1Rgb : null);
              const isHover = vp.hoverTarget && vp.hoverTarget.kind === "M" && vp.hoverTarget.idx === a;
              items.push({ kind: "motor", depth: pr.depth - 0.01, sx: pr.sx, sy: pr.sy, r: (0.015 + 0.013 * Math.abs(hv)) * pr.k, fill: rgbStr(mixRgb(PAL.c3Rgb, PAL.warnRgb, Math.min(1, Math.abs(hv))), 0.76 + 0.22 * Math.min(1, Math.abs(hv))), ring: ringCol ? rgbStr(ringCol, 0.95) : null, isHover });
              newHits.push({ kind: "M", idx: a, pt, sx: pr.sx, sy: pr.sy, val: hv, isAct, isTgt });
            }
          }
        }
        vp.hitTargets = newHits;

        if (state.showParticles) {
          const isClosedLoop = model.forcing_mode === "closed_loop_neuron_body_force" || model.forcing_mode === "closed_loop_io_source_sink";
          if (state.playing) {
            for (const p of vp.particles) {
              const head = p.trail[p.trail.length - 1];
              const hp = cam.proj(head[0], head[1], head[2]);
              const projTrail = [];
              for (let i = 0; i < p.trail.length; i++) {
                const tp = p.trail[i], prev = i > 0 ? p.trail[i - 1] : null;
                const jump = prev && (Math.abs(tp[0] - prev[0]) > 0.35 || Math.abs(tp[1] - prev[1]) > 0.35 || Math.abs(tp[2] - prev[2]) > 0.35);
                const cp = cam.proj(tp[0], tp[1], tp[2]);
                projTrail.push({ sx: cp.sx, sy: cp.sy, jump });
              }
              const pCol = isClosedLoop ? (p.vx >= 0 ? PAL.c1Rgb : PAL.negRgb) : sampleColormap(p.spd, "vmag", false);
              items.push({ kind: "particle", depth: hp.depth, trail: projTrail, sx: hp.sx, sy: hp.sy, r: 0.0058 * hp.k, col: pCol });
            }
          } else {
            const ribbons = computeStaticStreamlines(vp, modelId, field, model);
            for (const rb of ribbons) {
              const projPts = [];
              let dSum = 0;
              for (let i = 0; i < rb.pts.length; i++) {
                const tp = rb.pts[i], prev = i > 0 ? rb.pts[i - 1] : null;
                const jump = prev && (Math.abs(tp[0] - prev[0]) > 0.35 || Math.abs(tp[1] - prev[1]) > 0.35 || Math.abs(tp[2] - prev[2]) > 0.35);
                const cp = cam.proj(tp[0], tp[1], tp[2]);
                dSum += cp.depth;
                projPts.push({ sx: cp.sx, sy: cp.sy, jump });
              }
              const rCol = isClosedLoop ? (rb.vxMid >= 0 ? PAL.c1Rgb : PAL.negRgb) : sampleColormap(rb.spdMid, "vmag", false);
              items.push({ kind: "ribbon", depth: dSum / rb.pts.length, projPts, col: rCol });
            }
          }
        }

        items.sort((a, b) => b.depth - a.depth);
        for (const it of items) {
          if (it.kind === "quad") {
            ctx.fillStyle = it.fill;
            ctx.beginPath();
            ctx.moveTo(it.pp[0].sx, it.pp[0].sy); ctx.lineTo(it.pp[1].sx, it.pp[1].sy);
            ctx.lineTo(it.pp[2].sx, it.pp[2].sy); ctx.lineTo(it.pp[3].sx, it.pp[3].sy);
            ctx.closePath(); ctx.fill();
          } else if (it.kind === "voxel" || it.kind === "dot") {
            const rad = Math.max(1.2, it.r);
            ctx.fillStyle = it.fill;
            ctx.beginPath(); ctx.arc(it.sx, it.sy, rad, 0, Math.PI * 2); ctx.fill();
            if (it.isHover) { ctx.strokeStyle = PAL.fg; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(it.sx, it.sy, rad + 3.5, 0, Math.PI * 2); ctx.stroke(); }
          } else if (it.kind === "synedge") {
            ctx.strokeStyle = it.stroke; ctx.lineWidth = it.lw;
            ctx.beginPath(); ctx.moveTo(it.x0, it.y0); ctx.lineTo(it.x1, it.y1); ctx.stroke();
          } else if (it.kind === "halo") {
            ctx.fillStyle = it.fill; ctx.strokeStyle = it.stroke; ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.arc(it.sx, it.sy, Math.max(5, it.r), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          } else if (it.kind === "port") {
            ctx.fillStyle = it.fill;
            const s = Math.max(3.2, it.r * 1.7);
            ctx.fillRect(it.sx - s * 0.5, it.sy - s * 0.5, s, s);
            ctx.strokeStyle = it.isHover ? PAL.fg : PAL.borderStrong; ctx.lineWidth = it.isHover ? 2 : 0.8;
            ctx.strokeRect(it.sx - s * 0.5, it.sy - s * 0.5, s, s);
          } else if (it.kind === "motor") {
            const rad = Math.max(3.8, it.r);
            ctx.fillStyle = it.fill;
            ctx.beginPath(); ctx.arc(it.sx, it.sy, rad, 0, Math.PI * 2); ctx.fill();
            if (it.ring || it.isHover) {
              ctx.strokeStyle = it.isHover ? PAL.fg : it.ring; ctx.lineWidth = it.isHover ? 2.5 : 2.1;
              ctx.beginPath(); ctx.arc(it.sx, it.sy, rad + 3.2, 0, Math.PI * 2); ctx.stroke();
            }
          } else if (it.kind === "arrow") {
            ctx.strokeStyle = it.stroke; ctx.fillStyle = it.stroke; ctx.lineWidth = it.lw;
            ctx.beginPath(); ctx.moveTo(it.x0, it.y0); ctx.lineTo(it.x1, it.y1); ctx.stroke();
            const dx = it.x1 - it.x0, dy = it.y1 - it.y0, len = Math.hypot(dx, dy);
            if (len > 4) {
              const ux = dx / len, uy = dy / len, hl = Math.min(6, len * 0.42);
              ctx.beginPath(); ctx.moveTo(it.x1, it.y1);
              ctx.lineTo(it.x1 - ux * hl - uy * hl * 0.48, it.y1 - uy * hl + ux * hl * 0.48);
              ctx.lineTo(it.x1 - ux * hl + uy * hl * 0.48, it.y1 - uy * hl - ux * hl * 0.48);
              ctx.closePath(); ctx.fill();
            }
          } else if (it.kind === "particle") {
            for (let i = 1; i < it.trail.length; i++) {
              if (it.trail[i].jump) continue;
              const frac = i / it.trail.length;
              ctx.strokeStyle = rgbStr(it.col, 0.14 + 0.58 * frac); ctx.lineWidth = 0.9 + 1.15 * frac;
              ctx.beginPath(); ctx.moveTo(it.trail[i - 1].sx, it.trail[i - 1].sy); ctx.lineTo(it.trail[i].sx, it.trail[i].sy); ctx.stroke();
            }
            ctx.fillStyle = rgbStr(it.col, 0.95);
            ctx.beginPath(); ctx.arc(it.sx, it.sy, Math.max(1.5, it.r), 0, Math.PI * 2); ctx.fill();
          } else if (it.kind === "ribbon") {
            const pts = it.projPts;
            for (let i = 1; i < pts.length; i++) {
              if (pts[i].jump) continue;
              const frac = i / pts.length;
              ctx.strokeStyle = rgbStr(it.col, 0.22 + 0.66 * frac);
              ctx.lineWidth = 0.95 + 1.1 * frac;
              ctx.beginPath(); ctx.moveTo(pts[i - 1].sx, pts[i - 1].sy); ctx.lineTo(pts[i].sx, pts[i].sy); ctx.stroke();
            }
            if (pts.length >= 2 && !pts[pts.length - 1].jump) {
              const pPrev = pts[pts.length - 2], pTip = pts[pts.length - 1];
              const dx = pTip.sx - pPrev.sx, dy = pTip.sy - pPrev.sy, len = Math.hypot(dx, dy);
              if (len > 2) {
                const ux = dx / len, uy = dy / len, hl = 4.6;
                ctx.fillStyle = rgbStr(it.col, 0.92);
                ctx.beginPath(); ctx.moveTo(pTip.sx, pTip.sy);
                ctx.lineTo(pTip.sx - ux * hl - uy * hl * 0.45, pTip.sy - uy * hl + ux * hl * 0.45);
                ctx.lineTo(pTip.sx - ux * hl + uy * hl * 0.45, pTip.sy - uy * hl - ux * hl * 0.45);
                ctx.closePath(); ctx.fill();
              }
            }
          }
        }

        ctx.font = "11.5px sans-serif";
        ctx.fillStyle = PAL.muted;
        ctx.textBaseline = "middle"; ctx.textAlign = "center";
        const lblS = cam.proj(-0.04, 0.5, -0.07), lblM = cam.proj(1.04, 0.5, -0.07);
        ctx.fillText("x=0 感知壁", lblS.sx, lblS.sy);
        ctx.fillText("x=1 运动壁", lblM.sx, lblM.sy);
        drawTriadGizmo(ctx, w, h, cam);

        if (state.fieldStyle === "slice") draw2DSliceCanvas(vp, modelId, field, sc);
      }

      function draw2DSliceCanvas(vp, modelId, field, sc) {
        const canvas = vp.sliceCanvas;
        if (!canvas || canvas.closest(".hidden")) return;
        const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (w <= 0 || h <= 0) return;
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const G = field.gridN || getGridN(MODELS[modelId]);
        const G2 = G * G;
        const sIdx = mapSliceIdxForGrid(G), N = G >= 16 ? 48 : 32, cellW = w / N, cellH = h / N;
        if (sc) {
          const span = Math.max(1e-30, sc.maxV - sc.minV);
          for (let ia = 0; ia < N; ia++) for (let ib = 0; ib < N; ib++) {
            const val = sampleSliceBilinear(sc.arr, state.sliceAxis, sIdx, (ia + 0.5) / N, (ib + 0.5) / N, G);
            const t = Math.max(0, Math.min(1, (val - sc.minV) / span));
            ctx.fillStyle = rgbStr(sampleColormap(t, sc.mode, sc.signed));
            ctx.fillRect(ia * cellW, h - (ib + 1) * cellH, Math.ceil(cellW), Math.ceil(cellH));
          }
        }
        const tMult = state.velMode === "transv5" ? 5.0 : 1.0;
        const xOn = state.velMode === "transv_only" ? 0 : 1;
        let maxV = 1e-12;
        const vecs = [];
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) {
          const ix = state.sliceAxis === "x" ? sIdx : a;
          const iy = state.sliceAxis === "y" ? sIdx : (state.sliceAxis === "x" ? a : b);
          const iz = state.sliceAxis === "z" ? sIdx : b;
          const id = ix * G2 + iy * G + iz;
          const vx = field.vx[id] * xOn, vy = field.vy[id] * tMult, vz = field.vz[id] * tMult;
          const va = state.sliceAxis === "x" ? vy : vx;
          const vb = state.sliceAxis === "z" ? vy : vz;
          const m = Math.hypot(va, vb);
          if (m > maxV) maxV = m;
          vecs.push({ a, b, va, vb, m });
        }
        const scale = (w / G) * 0.42 / maxV;
        ctx.strokeStyle = "rgba(255,255,255,0.85)";
        ctx.lineWidth = G >= 16 ? 0.9 : 1.1;
        for (const v of vecs) {
          if (v.m / maxV < 0.03) continue;
          const x0 = ((v.a + 0.5) / G) * w, y0 = h - ((v.b + 0.5) / G) * h;
          ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0 + v.va * scale, y0 - v.vb * scale); ctx.stroke();
        }
      }

      function updateTimelineAndHud(snapA, snapB) {
        const ph = state.playhead;
        const i0 = snapA.i0, i1 = snapA.i1, u = snapA.u;
        const kDisp = snapA.kDisp, eraDisp = snapA.eraDisp;

        document.getElementById("hdr-badge-era").textContent = `k = ${kDisp} · Era ${eraDisp}`;
        if (snapA.isGapJump && u > 0.01 && u < 0.99) {
          document.getElementById("lbl-frame").textContent = `快进 k=${K_FRAMES[i0]}→${K_FRAMES[i1]} (${ph.toFixed(1)}/${K_FRAMES.length - 1})`;
        } else {
          document.getElementById("lbl-frame").textContent = `k = ${kDisp} · 帧 ${ph.toFixed(1)}/${K_FRAMES.length - 1}`;
        }
        document.getElementById("rng-frame").max = String(Math.max(0, K_FRAMES.length - 1));
        document.getElementById("rng-frame").value = ph.toFixed(2);

        const showK0Warn = state.deltaMode && ph < 0.01;
        document.getElementById("delta-k0-a").classList.toggle("hidden", !showK0Warn);
        document.getElementById("delta-k0-b").classList.toggle("hidden", !(showK0Warn && state.compareMode));

        const fillHud = (vpKey, mId, snap) => {
          const m = MODELS[mId];
          const field = snap.field;
          const f = field.meta;
          const lbl = m.short_label || m.label || mId;
          const prefix = field.isDelta ? "Δ " : "";
          const gapNote = (snap.isGapJump && snap.u > 0.01 && snap.u < 0.99) ? " (插值过渡)" : "";
          document.getElementById(`hud-title-${vpKey}`).textContent = `${prefix}${lbl} · k=${snap.kDisp} · Era ${snap.eraDisp}${gapNote}`;
          if (field.isDelta) {
            document.getElementById(`hud-sub-${vpKey}`).textContent = `||Δv||=${fmtNum(field.dv_rms)} · 相对=${(field.rel_change * 100).toFixed(1)}% · curl=${fmtNum(field.curl_rms)}`;
          } else {
            document.getElementById(`hud-sub-${vpKey}`).textContent = `v=${fmtNum(f.v_norm)} · curl=${fmtNum(field.curl_rms)} · align=${fmtNum(f.vx_align)}`;
          }
        };
        if (!state.compareMode) {
          fillHud("a", state.modelId, snapA);
        } else {
          fillHud("a", state.leftId, snapA);
          if (snapB) fillHud("b", state.rightId, snapB);
        }
      }

      function renderAll3D(ts) {
        const dt = renderAll3D.lastTs ? Math.min(0.05, (ts - renderAll3D.lastTs) / 1000.0) : 0.016;
        renderAll3D.lastTs = ts;

        let advanced = false;
        if (state.playing) {
          if (state.chapterEnd <= state.chapterStart) {
            setPlaying(false);
          } else if (state.endHold > 0) {
            state.endHold -= dt;
            if (state.endHold <= 0) {
              state.endHold = 0;
              state.playhead = state.chapterStart;
              advanced = true;
            }
          } else {
            state.playhead += dt * state.speed * 1.35;
            if (state.playhead >= state.chapterEnd) {
              state.playhead = state.chapterEnd;
              if (state.loop) state.endHold = 0.35;
              else setPlaying(false);
            }
            advanced = true;
          }
        }
        if (state.autoRotate) state.yaw += dt * 0.35;

        let sharedBounds = null;
        if (state.compareMode && state.sharedCompareScale) {
          const saObj = getInterpolatedFrame(viewports.a, state.leftId, state.playhead);
          const sbObj = getInterpolatedFrame(viewports.b, state.rightId, state.playhead);
          const sa = getScalarStats(saObj.field, MODELS[state.leftId]);
          const sb = getScalarStats(sbObj.field, MODELS[state.rightId]);
          if (sa && sb) sharedBounds = { minV: Math.min(sa.minV, sb.minV), maxV: Math.max(sa.maxV, sb.maxV) };
        }

        if (state.compareMode) {
          renderViewport(viewports.a, state.leftId, dt, sharedBounds);
          renderViewport(viewports.b, state.rightId, dt, sharedBounds);
        } else {
          renderViewport(viewports.a, state.modelId, dt, null);
        }

        if (advanced) {
          updateTimelineAndHud(viewports.a.lastFrame, viewports.b.lastFrame);
          drawSparkline();
          if (ts - state.lastTelTs >= 85) {
            state.lastTelTs = ts;
            renderTelemetryAndMeta(true);
          }
        }
        requestAnimationFrame(renderAll3D);
      }

      function updateViewportColorbar(vpKey, sc) {
        const box = document.getElementById(`cbar-box-${vpKey}`);
        if (!sc) { box.classList.add("hidden"); return; }
        box.classList.remove("hidden");
        document.getElementById(`cbar-title-${vpKey}`).textContent = `${sc.title} (${state.scaleMode === "global" && !state.deltaMode ? "全寿命" : "当前帧"})`;
        document.getElementById(`cbar-min-${vpKey}`).textContent = fmtNum(sc.minV);
        document.getElementById(`cbar-max-${vpKey}`).textContent = fmtNum(sc.maxV);
        const c0 = rgbStr(sampleColormap(0, sc.mode, sc.signed));
        const c5 = rgbStr(sampleColormap(0.5, sc.mode, sc.signed));
        const c1 = rgbStr(sampleColormap(1, sc.mode, sc.signed));
        document.getElementById(`cbar-grad-${vpKey}`).style.background = `linear-gradient(90deg, ${c0}, ${c5}, ${c1})`;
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

        const activeId = state.compareMode ? state.rightId : state.modelId;
        const m = MODELS[activeId];
        const frames = m.frames, n = frames.length;
        const padX = 10, padY = 8, pw = w - padX * 2, ph = h - padY * 2;
        const xAt = (i) => padX + (i / Math.max(1, n - 1)) * pw;

        const idx1200 = K_FRAMES.indexOf(1200), idx2400 = K_FRAMES.indexOf(2400);
        if (idx1200 >= 0 && idx2400 >= 0) {
          ctx.fillStyle = PAL.border; ctx.globalAlpha = 0.24;
          ctx.fillRect(xAt(idx1200), 0, xAt(idx2400) - xAt(idx1200), h);
          ctx.globalAlpha = 1;
        }
        if (state.chapterId !== "all" && state.chapterEnd > state.chapterStart) {
          ctx.fillStyle = PAL.c1; ctx.globalAlpha = 0.14;
          ctx.fillRect(xAt(state.chapterStart), 0, xAt(state.chapterEnd) - xAt(state.chapterStart), h);
          ctx.globalAlpha = 1;
        }
        ctx.strokeStyle = PAL.borderStrong; ctx.setLineDash([3, 3]);
        for (const kMark of [1200, 2400]) {
          const idx = K_FRAMES.indexOf(kMark);
          if (idx >= 0) { const x = xAt(idx); ctx.beginPath(); ctx.moveTo(x, 2); ctx.lineTo(x, h - 2); ctx.stroke(); }
        }
        ctx.setLineDash([]);

        const plotLine = (vals, minV, maxV, stroke) => {
          const sp = Math.max(1e-12, maxV - minV);
          ctx.strokeStyle = stroke; ctx.lineWidth = 1.8; ctx.beginPath();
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
        if (m.has_dye) plotLine(frames.map((f) => f.dp_sat), 0, 1.0, PAL.c2);

        if (state.sparkHoverIdx !== null) {
          const hx = xAt(state.sparkHoverIdx);
          ctx.strokeStyle = PAL.muted; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(hx, 2); ctx.lineTo(hx, h - 2); ctx.stroke();
        }
        const cx = xAt(state.playhead);
        ctx.strokeStyle = PAL.fg; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(cx, 1); ctx.lineTo(cx, h - 1); ctx.stroke();
      }

      function primaryAblation(m) {
        if (m.frz_delta !== null && m.frz_delta !== undefined) {
          return { name: "冻结流场 frz", shortName: "frz", delta: m.frz_delta };
        }
        if (Array.isArray(m.extra_ablations) && m.extra_ablations.length > 0) {
          const ex = m.extra_ablations[0];
          return { name: ex.name, shortName: ex.name, delta: ex.delta };
        }
        return null;
      }

      function renderTelemetryAndMeta(skipHudUpdate) {
        const snapA = viewports.a.lastFrame || getInterpolatedFrame(viewports.a, state.compareMode ? state.leftId : state.modelId, state.playhead);
        const snapB = state.compareMode ? (viewports.b.lastFrame || getInterpolatedFrame(viewports.b, state.rightId, state.playhead)) : null;
        if (!skipHudUpdate) updateTimelineAndHud(snapA, snapB);

        const kVal = snapA.kDisp;
        const eraVal = snapA.eraDisp;
        const wf = snapA.wf;

        if (!state.compareMode) {
          const m = MODELS[state.modelId];
          const field = snapA.field;
          const f = field.meta;
          const topoStr = m.boundary_mode === "closed_box" ? "6壁封闭盒 [0,1]³" : "Y/Z 周期环面";
          const forceStr = m.variant_id === "v7_pure_768"
            ? "纯不可压缩 NS + 虚空流 (14D)"
            : (m.forcing_mode === "closed_loop_io_source_sink" ? "S/M 虚空源汇 (29D)" : (m.forcing_mode === "closed_loop_neuron_body_force" ? "闭环神经体力" : "开环感觉壁泵"));
          document.getElementById("hdr-badge-topo").textContent = `${topoStr} · ${getGridN(m)}³/${getNMid(m)}N · ${m.world_tag || "mirror_s_long"} · ${forceStr}`;
          document.getElementById("hdr-badge-score").textContent = `EVAL-1200: ${m.eval_1200_late3.toFixed(4)} · EVAL-2400: ${m.eval_2400_late3.toFixed(4)}`;
          const pAbl = primaryAblation(m);
          document.getElementById("hdr-badge-frz").textContent = pAbl ? `${pAbl.shortName}: ${pAbl.delta >= 0 ? "+" : ""}${pAbl.delta.toFixed(4)}` : "—";

          let decText = "出生静止态";
          if (f.k > 0) {
            const actStr = f.act >= 0 ? `M${f.act}` : "无输出";
            decText = wf.rdy ? `动作 ${actStr} / 目标 M${wf.tgt} · ${f.hit === 1 ? "命中✓" : "未中✗"}` : `非计分步 (${f.act >= 0 ? "act=" + actStr : "无输出"})`;
          }
          const decEl = document.getElementById("tel-decision");
          decEl.textContent = decText;
          decEl.className = "badge tabular " + (f.k === 0 || !wf.rdy ? "" : (f.hit === 1 ? "badge-good" : "badge-bad"));

          const cards = [
            ["试次 k / Era", `${f.k} / Era ${f.era}`],
            ["近 50 步命中率", f.acc === null ? "—" : `${(f.acc * 100).toFixed(1)}%`],
            [field.isDelta ? "帧间变化 ||Δv||" : "神经元流速 v_norm", fmtNum(field.isDelta ? field.dv_rms : f.v_norm)],
            [field.isDelta ? "相对变化率" : "轴向对齐 vx_align", field.isDelta ? `${(field.rel_change * 100).toFixed(1)}%` : fmtNum(f.vx_align)],
            ["涡量均方根 curl_rms", fmtNum(field.curl_rms)],
            ["轴向能量占比 vx_E", f.vx_efrac === undefined ? "—" : `${(f.vx_efrac * 100).toFixed(1)}%`],
            ["空间散度 spatial_div", fmtNum(f.spatial_div)],
            ["横向速度 transv", fmtNum(f.transv)],
            ["进出口压差 Δp_IO", f.p_io_drop !== undefined ? fmtNum(f.p_io_drop) : fmtNum(f.p_abs_mean !== undefined ? f.p_abs_mean : f.p_mean)],
            ["MAC 散度 / W_rms", `${fmtNum(f.div_rms)} / ${fmtNum(f.W_rms)}`],
          ];
          if (Array.isArray(f.q_s) && Array.isArray(f.q_m)) {
            const qs = f.q_s.reduce((a, b) => a + b, 0), qm = f.q_m.reduce((a, b) => a + b, 0);
            cards.push(["S 壁净入流 ∑q_S", fmtNum(qs)], ["M 壁净出流 ∑q_M", fmtNum(qm)]);
          }
          document.getElementById("tel-grid").innerHTML = cards
            .map(([k, v]) => `<div class="tel-cell"><div class="tel-k">${k}</div><div class="tel-v mono">${v}</div></div>`)
            .join("");

          const dyeBox = document.getElementById("tel-dye-box");
          dyeBox.classList.toggle("hidden", !m.has_dye);
          if (m.has_dye) {
            const dCards = [
              ["正染色峰值 / 饱和", `${fmtNum(f.dp_max)} / ${fmtNum(f.dp_sat)}`],
              ["负染色峰值 / 饱和", `${fmtNum(f.dm_max)} / ${fmtNum(f.dm_sat)}`],
              ["m_dye ± 空间std", `${fmtNum(f.m_dye)} ± ${fmtNum(f.m_std)}`],
              ["膜偏置均值 u_bias", fmtNum(f.u_bias)],
            ];
            document.getElementById("tel-dye-grid").innerHTML = dCards
              .map(([k, v]) => `<div class="tel-cell"><div class="tel-k">${k}</div><div class="tel-v mono">${v}</div></div>`)
              .join("");
          }

          document.getElementById("ind-title").textContent = `${m.label || m.id}`;
          document.getElementById("ind-eval").textContent = `2400: ${m.eval_2400_late3.toFixed(4)}`;
          document.getElementById("ind-note").textContent = m.diag_note || "—";

          const causal = [];
          if (m.frz_delta !== null && m.frz_delta !== undefined) {
            causal.push(["冻结流场 frz", `${m.frz_delta >= 0 ? "+" : ""}${m.frz_delta.toFixed(4)}`]);
          }
          if (m.omit_sensory_acc !== null && m.omit_sensory_acc !== undefined) {
            causal.push(["无输入盲跑 omit_S", `${(m.omit_sensory_acc * 100).toFixed(2)}%`]);
          }
          if (m.zf_delta !== null && m.zf_delta !== undefined) {
            causal.push(["去神经体力 zeroF", `${m.zf_delta >= 0 ? "+" : ""}${m.zf_delta.toFixed(4)}`]);
          } else if (m.forcing_mode === "open_loop_sensory_pump") {
            causal.push(["去神经体力 zeroF", "不适用 (开环)"]);
          }
          if (Array.isArray(m.extra_ablations)) {
            for (const ex of m.extra_ablations) {
              causal.push([ex.name, `${ex.delta >= 0 ? "+" : ""}${ex.delta.toFixed(4)}`]);
            }
          }
          causal.push(
            ["试次流向离散度", fmtNum(m.dir_disp)],
            ["空间方向散度 (均)", fmtNum(m.spatial_div)],
            ["三维涡量 curl (均)", fmtNum(m.curl_rms)],
            ["轴向能占比 vx_E", `${(m.vx_efrac * 100).toFixed(1)}%`]
          );
          document.getElementById("causal-badges").innerHTML = causal
            .map(([k, v]) => `<div class="tel-cell"><div class="tel-k">${k}</div><div class="tel-v mono">${v}</div></div>`)
            .join("");

          document.getElementById("genome-grid").innerHTML = Object.entries(m.genome)
            .map(([k, v]) => `<div class="genome-item"><span class="muted truncate">${k}</span><span style="font-weight:700;">${fmtNum(v)}</span></div>`)
            .join("");

          document.getElementById("spark-dye-tag").classList.toggle("hidden", !m.has_dye);
          const edgeStatEl = document.getElementById("edge-stats");
          if (edgeStatEl) {
            if (Array.isArray(m.syn_edges) && m.syn_edges.length > 0) {
              const sub = m.syn_edges.slice(0, state.edgeTopK);
              const fwdN = sub.filter((e) => e[3] > 0).length;
              const meanLen = sub.reduce((acc, e) => acc + e[4], 0) / sub.length;
              edgeStatEl.textContent = `前向 ${((fwdN / sub.length) * 100).toFixed(0)}% · 均长 ${meanLen.toFixed(2)}`;
            } else {
              edgeStatEl.textContent = "—";
            }
          }
        } else {
          const Am = MODELS[state.leftId], Bm = MODELS[state.rightId];
          const A = { m: Am, field: snapA.field, f: snapA.field.meta };
          const B = { m: Bm, field: snapB.field, f: snapB.field.meta };
          const lblA = A.m.short_label || state.leftId;
          const lblB = B.m.short_label || state.rightId;
          const bA = A.m.boundary_mode === "closed_box" ? "封闭盒" : "Y/Z周期";
          const bB = B.m.boundary_mode === "closed_box" ? "封闭盒" : "Y/Z周期";
          const pA = primaryAblation(A.m), pB = primaryAblation(B.m);

          document.getElementById("hdr-badge-topo").textContent = `${bA} vs ${bB}`;
          document.getElementById("hdr-badge-score").textContent = `${lblA}: ${A.m.eval_2400_late3.toFixed(4)} vs ${lblB}: ${B.m.eval_2400_late3.toFixed(4)}`;
          document.getElementById("hdr-badge-frz").textContent = `主消融: ${pA ? pA.delta.toFixed(3) : "—"} vs ${pB ? pB.delta.toFixed(3) : "—"}`;
          document.getElementById("split-k-badge").textContent = `k = ${kVal} · Era ${eraVal}`;

          const edgeStatEl = document.getElementById("edge-stats");
          if (edgeStatEl) {
            const fwdPct = (mod) => {
              if (!Array.isArray(mod.syn_edges) || mod.syn_edges.length === 0) return "—";
              const sub = mod.syn_edges.slice(0, state.edgeTopK);
              return `${((sub.filter((e) => e[3] > 0).length / sub.length) * 100).toFixed(0)}%`;
            };
            edgeStatEl.textContent = `前向 ${fwdPct(A.m)} vs ${fwdPct(B.m)}`;
          }

          const ratio = Math.max(A.m.global_v_max, 1e-12) / Math.max(B.m.global_v_max, 1e-12);
          document.getElementById("shared-scale-warn").classList.toggle("hidden", !(state.sharedCompareScale && (ratio > 10 || ratio < 0.1)));

          const cmpRows = [
            ["EVAL-2400", A.m.eval_2400_late3, B.m.eval_2400_late3, true],
            ["近 50 步 acc", A.f.acc === null ? null : A.f.acc * 100, B.f.acc === null ? null : B.f.acc * 100, true, "%"],
            [state.deltaMode ? "||Δv||_rms" : "v_norm", state.deltaMode ? A.field.dv_rms : A.f.v_norm, state.deltaMode ? B.field.dv_rms : B.f.v_norm, false],
            ["curl_rms", A.field.curl_rms, B.field.curl_rms, false],
            ["vx_E 占比", A.f.vx_efrac === undefined ? null : A.f.vx_efrac * 100, B.f.vx_efrac === undefined ? null : B.f.vx_efrac * 100, true, "%"],
            ["spatial_div", A.f.spatial_div, B.f.spatial_div, true],
            ["vx_align", A.f.vx_align, B.f.vx_align, true],
            ["主因果消融", pA ? pA.delta : null, pB ? pB.delta : null, true],
            ["dir_disp", A.m.dir_disp, B.m.dir_disp, true],
          ];
          if (A.f.p_io_drop !== undefined || B.f.p_io_drop !== undefined) {
            cmpRows.push(["Δp_IO 压差", A.f.p_io_drop ?? null, B.f.p_io_drop ?? null, true]);
          }
          let th = `<thead><tr><th>指标</th><th style="color:var(--c1)">${lblA}</th><th style="color:var(--c3)">${lblB}</th><th>差值/倍比</th></tr></thead><tbody>`;
          for (const [name, va, vb, showDiff, unit] of cmpRows) {
            const u = unit || "";
            const sa = (va === null || va === undefined) ? "—" : `${fmtNum(va)}${u}`;
            const sb = (vb === null || vb === undefined) ? "—" : `${fmtNum(vb)}${u}`;
            let diffStr = "—";
            if (va !== null && va !== undefined && vb !== null && vb !== undefined) {
              if (showDiff) {
                const d = vb - va;
                diffStr = `${d >= 0 ? "+" : ""}${fmtNum(d)}${u}`;
              } else {
                const r = Math.abs(vb) / Math.max(Math.abs(va), 1e-12);
                diffStr = `${r >= 100 ? r.toExponential(1) : r.toFixed(2)}×`;
              }
            }
            th += `<tr><td>${name}</td><td class="mono">${sa}</td><td class="mono">${sb}</td><td class="mono muted">${diffStr}</td></tr>`;
          }
          th += "</tbody>";
          document.getElementById("compare-table").innerHTML = th;

          document.getElementById("split-note-title-a").textContent = `左: ${A.m.label || state.leftId} (${bA})`;
          document.getElementById("split-eval-a").textContent = `2400 = ${A.m.eval_2400_late3.toFixed(4)}`;
          document.getElementById("split-note-a").textContent = A.m.diag_note || "—";
          document.getElementById("split-note-title-b").textContent = `右: ${B.m.label || state.rightId} (${bB})`;
          document.getElementById("split-eval-b").textContent = `2400 = ${B.m.eval_2400_late3.toFixed(4)}`;
          document.getElementById("split-note-b").textContent = B.m.diag_note || "—";

          document.getElementById("spark-dye-tag").classList.toggle("hidden", !B.m.has_dye);
        }

        if (state.fieldStyle === "slice") {
          const mA = MODELS[state.compareMode ? state.leftId : state.modelId];
          const gA = getGridN(mA);
          document.getElementById("slice-lbl-a").textContent = `${mA.short_label || mA.id} (${state.sliceAxis.toUpperCase()}=${mapSliceIdxForGrid(gA)}/${gA - 1})`;
          document.getElementById("slice-meta-a").textContent = `v_norm=${fmtNum(snapA.field.meta.v_norm)} · curl=${fmtNum(snapA.field.curl_rms)}`;
          if (state.compareMode && snapB) {
            const mB = MODELS[state.rightId];
            const gB = getGridN(mB);
            document.getElementById("slice-lbl-b").textContent = `${mB.short_label || mB.id} (${state.sliceAxis.toUpperCase()}=${mapSliceIdxForGrid(gB)}/${gB - 1})`;
            document.getElementById("slice-meta-b").textContent = `v_norm=${fmtNum(snapB.field.meta.v_norm)} · curl=${fmtNum(snapB.field.curl_rms)}`;
          }
        }
      }

      function renderGroupAndModelSwitchers() {
        const groupBox = document.getElementById("group-tabs");
        groupBox.innerHTML = "";
        const allBtn = document.createElement("button");
        allBtn.dataset.gid = "ALL";
        allBtn.className = "group-tab btn-sm" + (state.groupFilter === "ALL" ? " btn-active" : "");
        allBtn.textContent = `全部 (${MODEL_ORDER.length})`;
        allBtn.onclick = () => { state.groupFilter = "ALL"; renderGroupAndModelSwitchers(); };
        groupBox.appendChild(allBtn);

        for (const g of GROUPS) {
          const b = document.createElement("button");
          b.dataset.gid = g.id;
          b.className = "group-tab btn-sm" + (state.groupFilter === g.id ? " btn-active" : "");
          b.textContent = g.label;
          b.onclick = () => {
            state.groupFilter = g.id;
            const cur = MODELS[state.modelId];
            if (!cur || cur.group !== g.id) {
              const firstId = MODEL_ORDER.find((id) => MODELS[id].group === g.id);
              if (firstId) setModel(firstId);
            }
            renderGroupAndModelSwitchers();
          };
          groupBox.appendChild(b);
        }

        const gInfo = GROUPS.find((g) => g.id === state.groupFilter);
        document.getElementById("group-desc").textContent = gInfo ? gInfo.desc : "跨版本全部演化个体横向切换";

        const pillBox = document.getElementById("model-pills");
        pillBox.innerHTML = "";
        for (const id of MODEL_ORDER) {
          const m = MODELS[id];
          if (state.groupFilter !== "ALL" && m.group !== state.groupFilter) continue;
          const b = document.createElement("button");
          b.dataset.mid = id;
          b.className = "pill model-pill" + (id === state.modelId ? " active" : "");
          b.textContent = state.groupFilter === "ALL" ? (m.short_label || m.label || id) : (m.label || id);
          b.onclick = () => setModel(id);
          pillBox.appendChild(b);
        }
      }

      function buildDynamicControls() {
        document.getElementById("page-title").textContent = META.title || "MAC Navier-Stokes 统一 3D 流场对比浏览器";
        document.getElementById("page-subtitle").textContent = META.subtitle || "";

        // Chapter movie bar (dynamic for both 32-frame production and 2-frame synthetic test)
        const chBar = document.getElementById("chapter-bar");
        chBar.innerHTML = '<span class="ctrl-lbl">动画章节:</span>';
        const nMax = Math.max(0, K_FRAMES.length - 1);
        const idxOf = (k, fb) => { const j = K_FRAMES.indexOf(k); return j >= 0 ? j : fb; };
        const chapters = K_FRAMES.length <= 6
          ? [{ id: "all", label: "完整过程", s: 0, e: nMax }]
          : [
              { id: "all", label: "完整全片 (0→3600)", s: 0, e: nMax },
              { id: "birth", label: "出生建立 (0→8)", s: idxOf(0, 0), e: idxOf(8, Math.min(6, nMax)) },
              { id: "trials", label: "逐试次重塑 (100→103)", s: idxOf(100, 0), e: idxOf(103, nMax) },
              { id: "era1", label: "Era 1 切换 (1199→1210)", s: idxOf(1199, 0), e: idxOf(1210, nMax) },
              { id: "era2", label: "Era 2 切换 (2399→2420)", s: idxOf(2399, 0), e: idxOf(2420, nMax) },
              { id: "steady", label: "后期稳态 (2420→3600)", s: idxOf(2420, 0), e: idxOf(3600, nMax) },
            ];
        for (const ch of chapters) {
          const b = document.createElement("button");
          b.dataset.chid = ch.id;
          b.className = "ch-btn btn-sm" + (ch.id === state.chapterId ? " btn-active" : "");
          b.textContent = ch.label;
          b.onclick = () => {
            state.chapterId = ch.id;
            state.chapterStart = ch.s;
            state.chapterEnd = Math.max(ch.s, ch.e);
            state.endHold = 0;
            updateChapterButtons();
            setPlayhead(ch.s);
            if (ch.e > ch.s) setPlaying(true);
            else setPlaying(false);
          };
          chBar.appendChild(b);
        }

        // Split <select> options grouped by GROUPS
        const selL = document.getElementById("sel-left");
        const selR = document.getElementById("sel-right");
        const populateSelect = (sel) => {
          sel.innerHTML = "";
          if (GROUPS.length) {
            for (const g of GROUPS) {
              const ids = MODEL_ORDER.filter((id) => MODELS[id].group === g.id);
              if (!ids.length) continue;
              const og = document.createElement("optgroup");
              og.label = g.label;
              for (const id of ids) {
                const o = document.createElement("option");
                o.value = id; o.textContent = MODELS[id].label || MODELS[id].short_label || id;
                og.appendChild(o);
              }
              sel.appendChild(og);
            }
          }
          // Fallback for any models without matching group
          for (const id of MODEL_ORDER) {
            if (!sel.querySelector(`option[value="${id}"]`)) {
              const o = document.createElement("option");
              o.value = id; o.textContent = MODELS[id].label || MODELS[id].short_label || id;
              sel.appendChild(o);
            }
          }
        };
        populateSelect(selL);
        populateSelect(selR);
        selL.value = state.leftId;
        selR.value = state.rightId;
        selL.onchange = () => { state.leftId = selL.value; viewports.a.streamCache = null; syncParticlePoolSize(); setPlayhead(state.playhead); syncButtons(); };
        selR.onchange = () => { state.rightId = selR.value; viewports.b.streamCache = null; syncParticlePoolSize(); setPlayhead(state.playhead); syncButtons(); };
      }

      function syncButtons() {
        document.getElementById("btn-mode-single").classList.toggle("btn-active", !state.compareMode);
        document.getElementById("btn-mode-split").classList.toggle("btn-active", state.compareMode);
        document.getElementById("single-model-bar").classList.toggle("hidden", state.compareMode);
        document.getElementById("split-model-bar").classList.toggle("hidden", !state.compareMode);

        document.getElementById("stage-grid").classList.toggle("is-split", state.compareMode);
        document.getElementById("vp-b").classList.toggle("hidden", !state.compareMode);
        document.getElementById("sec-tel-single").classList.toggle("hidden", state.compareMode);
        document.getElementById("sec-meta-single").classList.toggle("hidden", state.compareMode);
        document.getElementById("sec-tel-split").classList.toggle("hidden", !state.compareMode);
        document.getElementById("sec-meta-split").classList.toggle("hidden", !state.compareMode);

        document.querySelectorAll(".model-pill").forEach((b) => b.classList.toggle("active", b.dataset.mid === state.modelId));
        document.querySelectorAll(".vmode-btn").forEach((b) => b.classList.toggle("btn-sec-active", b.dataset.vmode === state.velMode));

        const activeDye = state.compareMode
          ? (MODELS[state.leftId].has_dye || MODELS[state.rightId].has_dye)
          : MODELS[state.modelId].has_dye;
        document.querySelectorAll(".scalar-btn").forEach((b) => {
          const isDye = b.dataset.scalar === "dp" || b.dataset.scalar === "dm";
          b.disabled = isDye && !activeDye;
          b.classList.toggle("btn-active", b.dataset.scalar === state.scalarMode);
        });
        document.querySelectorAll(".fstyle-btn").forEach((b) => b.classList.toggle("btn-sec-active", b.dataset.fstyle === state.fieldStyle));
        document.querySelectorAll(".scale-btn").forEach((b) => b.classList.toggle("btn-sec-active", b.dataset.scale === state.scaleMode));
        document.getElementById("btn-delta").classList.toggle("btn-active", state.deltaMode);
        document.querySelectorAll(".saxis-btn").forEach((b) => b.classList.toggle("btn-active", b.dataset.saxis === state.sliceAxis));
        document.querySelectorAll(".topk-btn").forEach((b) => b.classList.toggle("btn-sec-active", Number(b.dataset.topk) === state.edgeTopK));
        const tw = document.getElementById("edge-topk-wrap");
        if (tw) tw.classList.toggle("hidden", !state.showSynEdges);

        const isSlice = state.fieldStyle === "slice";
        document.getElementById("slice-controls").classList.toggle("hidden", !isSlice);
        document.getElementById("slice-2d-panel").classList.toggle("hidden", !isSlice);
        document.getElementById("slice-panel-grid").classList.toggle("is-split", state.compareMode);
        document.getElementById("slice-card-b").classList.toggle("hidden", !state.compareMode);
        const sMax = activeSliceMax();
        if (state.sliceIdx > sMax) state.sliceIdx = sMax;
        const rngSlice = document.getElementById("rng-slice");
        if (rngSlice) {
          rngSlice.max = String(sMax);
          rngSlice.value = String(state.sliceIdx);
        }
        document.getElementById("lbl-slice").textContent = `层 ${state.sliceIdx}/${sMax}`;
      }

      function updateChapterButtons() {
        document.querySelectorAll(".ch-btn").forEach((b) => b.classList.toggle("btn-active", b.dataset.chid === state.chapterId));
      }

      function setPlayhead(ph) {
        state.playhead = Math.max(0, Math.min(Math.max(0, K_FRAMES.length - 1), ph));
        viewports.a.lastFrame = getInterpolatedFrame(viewports.a, state.compareMode ? state.leftId : state.modelId, state.playhead);
        viewports.b.lastFrame = state.compareMode ? getInterpolatedFrame(viewports.b, state.rightId, state.playhead) : null;
        renderTelemetryAndMeta(false);
        drawSparkline();
      }

      function stepKeyFrame(dir) {
        setPlaying(false);
        const ph = state.playhead;
        let target;
        if (dir < 0) target = (ph - Math.floor(ph) > 0.02) ? Math.floor(ph) : Math.floor(ph) - 1;
        else target = (Math.ceil(ph) - ph > 0.02) ? Math.ceil(ph) : Math.ceil(ph) + 1;
        setPlayhead(target);
      }

      function setModel(id) {
        state.modelId = id;
        if (!MODELS[id].has_dye && (state.scalarMode === "dp" || state.scalarMode === "dm")) {
          state.scalarMode = "vmag";
        }
        viewports.a.streamCache = null;
        viewports.a.lastFrame = getInterpolatedFrame(viewports.a, id, state.playhead);
        renderGroupAndModelSwitchers();
        renderTelemetryAndMeta(false);
        syncButtons();
        drawSparkline();
      }

      function setCompareMode(on) {
        state.compareMode = on;
        viewports.a.hoverTarget = null;
        viewports.b.hoverTarget = null;
        viewports.a.streamCache = null;
        viewports.b.streamCache = null;
        document.getElementById("probe-tooltip").classList.add("hidden");
        viewports.a.lastFrame = getInterpolatedFrame(viewports.a, on ? state.leftId : state.modelId, state.playhead);
        viewports.b.lastFrame = on ? getInterpolatedFrame(viewports.b, state.rightId, state.playhead) : null;
        renderTelemetryAndMeta(false);
        syncButtons();
        drawSparkline();
      }

      document.getElementById("btn-swap").onclick = () => {
        const tmp = state.leftId; state.leftId = state.rightId; state.rightId = tmp;
        document.getElementById("sel-left").value = state.leftId;
        document.getElementById("sel-right").value = state.rightId;
        viewports.a.streamCache = null; viewports.b.streamCache = null;
        setPlayhead(state.playhead); syncButtons();
      };
      document.getElementById("chk-shared-scale").onchange = (e) => {
        state.sharedCompareScale = e.target.checked;
        renderTelemetryAndMeta();
      };

      const probeTip = document.getElementById("probe-tooltip");
      let dragging = false, lastX = 0, lastY = 0;

      function attachViewportEvents(vp) {
        const c = vp.canvas;
        c.addEventListener("mousedown", (e) => {
          dragging = true; lastX = e.clientX; lastY = e.clientY;
          state.autoRotate = false; document.getElementById("chk-autorot").checked = false;
          probeTip.classList.add("hidden");
        });
        c.addEventListener("wheel", (e) => {
          e.preventDefault();
          state.zoom = Math.max(0.65, Math.min(2.35, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
        }, { passive: false });
        c.addEventListener("dblclick", () => { state.yaw = -1.05; state.pitch = 0.40; state.zoom = 1.05; });
        c.addEventListener("touchstart", (e) => {
          if (e.touches.length === 1) { dragging = true; lastX = e.touches[0].clientX; lastY = e.touches[0].clientY; state.autoRotate = false; document.getElementById("chk-autorot").checked = false; }
        }, { passive: true });
        c.addEventListener("touchmove", (e) => {
          if (!dragging || e.touches.length !== 1) return;
          e.preventDefault();
          const dx = e.touches[0].clientX - lastX, dy = e.touches[0].clientY - lastY;
          lastX = e.touches[0].clientX; lastY = e.touches[0].clientY;
          state.yaw -= dx * 0.008;
          state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.008));
        }, { passive: false });
        c.addEventListener("touchend", () => { dragging = false; });

        c.addEventListener("mousemove", (e) => {
          if (dragging || !state.showNeurons) { vp.hoverTarget = null; probeTip.classList.add("hidden"); return; }
          const rect = c.getBoundingClientRect();
          const mx = e.clientX - rect.left, my = e.clientY - rect.top;
          let best = null, bestD = 14 * 14;
          for (const ht of vp.hitTargets) {
            const d2 = (ht.sx - mx) * (ht.sx - mx) + (ht.sy - my) * (ht.sy - my);
            if (d2 < bestD) { bestD = d2; best = ht; }
          }
          vp.hoverTarget = best;
          if (!best || !vp.lastField) { probeTip.classList.add("hidden"); return; }

          const activeMod = MODELS[state.compareMode ? (vp.key === "a" ? state.leftId : state.rightId) : state.modelId];
          const isPer = activeMod.boundary_mode === "periodic_yz";
          const f = vp.lastField;
          const activeG = f.gridN || getGridN(activeMod);
          const [px, py, pz] = best.pt;
          const vx = sampleTrilinear(f.vx, px, py, pz, isPer, activeG);
          const vy = sampleTrilinear(f.vy, px, py, pz, isPer, activeG);
          const vz = sampleTrilinear(f.vz, px, py, pz, isPer, activeG);
          const vm = Math.sqrt(vx * vx + vy * vy + vz * vz);
          const pv = sampleTrilinear(f.p, px, py, pz, isPer, activeG);
          const nodeName = best.kind === "S" ? `感觉端口 S${best.idx}` : (best.kind === "M" ? `运动端口 M${best.idx}` : `中间神经元 N${best.idx}`);
          const valLbl = best.kind === "S" ? `刺激 obs = ${fmtNum(best.val)}` : `激活 h = ${fmtNum(best.val)}`;
          let ioRow = "";
          if (best.kind === "S" && Array.isArray(f.meta.q_s) && best.idx < f.meta.q_s.length) {
            const qv = f.meta.q_s[best.idx];
            if (Number.isFinite(qv)) {
              ioRow = `<div class="mono" style="margin-top:2px;color:${qv >= 0 ? "var(--good)" : "var(--bad)"};">IO q_S = ${qv >= 0 ? "+" : ""}${fmtNum(qv)} (${qv >= 0 ? "喷水入流" : "抽水出流"})</div>`;
            }
          } else if (best.kind === "M" && Array.isArray(f.meta.q_m) && best.idx < f.meta.q_m.length) {
            const qv = f.meta.q_m[best.idx];
            if (Number.isFinite(qv)) {
              ioRow = `<div class="mono" style="margin-top:2px;color:${qv >= 0 ? "var(--good)" : "var(--bad)"};">IO q_M = ${qv >= 0 ? "+" : ""}${fmtNum(qv)} (${qv >= 0 ? "喷水入流" : "抽水出流"})</div>`;
            }
          }
          let dyeRow = "";
          if (f.dp && f.dm) {
            dyeRow = `<div class="mono" style="margin-top:2px;">dp=${fmtNum(sampleTrilinear(f.dp, px, py, pz, isPer, activeG))} · dm=${fmtNum(sampleTrilinear(f.dm, px, py, pz, isPer, activeG))}</div>`;
          }
          probeTip.innerHTML = `
            <div style="font-weight:700;margin-bottom:3px;">${nodeName}</div>
            <div class="mono" style="opacity:0.85;">pos=(${px.toFixed(2)}, ${py.toFixed(2)}, ${pz.toFixed(2)})</div>
            <div class="mono" style="color:var(--c1);">${valLbl}</div>
            ${ioRow}
            <div class="mono" style="margin-top:3px;">v=(${fmtNum(vx)}, ${fmtNum(vy)}, ${fmtNum(vz)})</div>
            <div class="mono">|v|=${fmtNum(vm)} · p=${fmtNum(pv)}</div>
            ${dyeRow}
          `;
          probeTip.classList.remove("hidden");
          const tw = probeTip.offsetWidth || 220, th = probeTip.offsetHeight || 110;
          let lx = e.clientX + 14, ly = e.clientY + 14;
          if (lx + tw > window.innerWidth - 10) lx = e.clientX - tw - 14;
          if (ly + th > window.innerHeight - 10) ly = Math.max(10, e.clientY - th - 14);
          probeTip.style.left = `${lx}px`;
          probeTip.style.top = `${ly}px`;
        });
        c.addEventListener("mouseleave", () => { vp.hoverTarget = null; probeTip.classList.add("hidden"); });

        vp.sliceCanvas.addEventListener("mousemove", (e) => {
          if (!vp.lastField) return;
          const rect = vp.sliceCanvas.getBoundingClientRect();
          const u = Math.max(0, Math.min(0.999, (e.clientX - rect.left) / rect.width));
          const v = Math.max(0, Math.min(0.999, 1.0 - (e.clientY - rect.top) / rect.height));
          const f = vp.lastField;
          const activeMod = MODELS[state.compareMode ? (vp.key === "a" ? state.leftId : state.rightId) : state.modelId];
          const G = f.gridN || getGridN(activeMod);
          const G2 = G * G;
          const a = Math.floor(u * G), b = Math.floor(v * G);
          const s = mapSliceIdxForGrid(G);
          const ix = state.sliceAxis === "x" ? s : a;
          const iy = state.sliceAxis === "y" ? s : (state.sliceAxis === "x" ? a : b);
          const iz = state.sliceAxis === "z" ? s : b;
          const id = ix * G2 + iy * G + iz;
          const sVal = vp.lastScalar ? vp.lastScalar.arr[id] : null;
          const sTxt = vp.lastScalar ? `${vp.lastScalar.title}=${fmtNum(sVal)} · ` : "";
          document.getElementById("slice-hover-readout").textContent =
            `网格 (${ix},${iy},${iz}) · ${sTxt}v=(${fmtNum(f.vx[id])}, ${fmtNum(f.vy[id])}, ${fmtNum(f.vz[id])})`;
        });
      }

      attachViewportEvents(viewports.a);
      attachViewportEvents(viewports.b);

      window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lastX, dy = e.clientY - lastY;
        lastX = e.clientX; lastY = e.clientY;
        state.yaw -= dx * 0.008;
        state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.008));
      });
      window.addEventListener("mouseup", () => { dragging = false; });

      document.getElementById("btn-mode-single").onclick = () => setCompareMode(false);
      document.getElementById("btn-mode-split").onclick = () => setCompareMode(true);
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
      document.querySelectorAll(".scalar-btn").forEach((b) => { b.onclick = () => { if (!b.disabled) { state.scalarMode = b.dataset.scalar; syncButtons(); } }; });
      document.querySelectorAll(".fstyle-btn").forEach((b) => { b.onclick = () => { state.fieldStyle = b.dataset.fstyle; syncButtons(); }; });
      document.querySelectorAll(".scale-btn").forEach((b) => { b.onclick = () => { state.scaleMode = b.dataset.scale; syncButtons(); }; });
      document.getElementById("btn-delta").onclick = () => {
        state.deltaMode = !state.deltaMode;
        viewports.a.streamCache = null; viewports.b.streamCache = null;
        setPlayhead(state.playhead);
        syncButtons();
      };
      document.querySelectorAll(".saxis-btn").forEach((b) => { b.onclick = () => { state.sliceAxis = b.dataset.saxis; syncButtons(); }; });
      document.querySelectorAll(".topk-btn").forEach((b) => { b.onclick = () => { state.edgeTopK = Number(b.dataset.topk); syncButtons(); renderTelemetryAndMeta(true); }; });
      document.getElementById("rng-slice").oninput = (e) => { state.sliceIdx = Number(e.target.value); syncButtons(); };
      document.getElementById("chk-particles").onchange = (e) => { state.showParticles = e.target.checked; };
      document.getElementById("chk-arrows").onchange = (e) => { state.showArrows = e.target.checked; };
      document.getElementById("chk-neurons").onchange = (e) => { state.showNeurons = e.target.checked; };
      document.getElementById("chk-iohalo").onchange = (e) => { state.showIoHalo = e.target.checked; };
      document.getElementById("chk-edges").onchange = (e) => { state.showSynEdges = e.target.checked; syncButtons(); };
      document.getElementById("chk-autorot").onchange = (e) => { state.autoRotate = e.target.checked; };
      document.getElementById("sel-pcount").onchange = (e) => { state.particleCount = Number(e.target.value); syncParticlePoolSize(); };
      document.getElementById("rng-vthresh").oninput = (e) => {
        state.voxelThresh = Number(e.target.value);
        document.getElementById("lbl-vthresh").textContent = state.voxelThresh.toFixed(2);
      };
      document.getElementById("rng-vopacity").oninput = (e) => {
        state.voxelOpacity = Number(e.target.value);
        document.getElementById("lbl-vopacity").textContent = state.voxelOpacity.toFixed(2);
      };

      const speeds = [0.5, 1, 2, 4]; let spIdx = 1;
      function setPlaying(p) {
        state.playing = p;
        state.endHold = 0;
        if (p && (state.playhead < state.chapterStart || state.playhead >= state.chapterEnd)) {
          state.playhead = state.chapterStart;
        }
        document.getElementById("btn-play").textContent = state.playing ? "⏸ 暂停" : "▶ 播放动画";
        if (!p) {
          viewports.a.streamCache = null;
          viewports.b.streamCache = null;
          setPlayhead(state.playhead);
        }
      }
      document.getElementById("btn-play").onclick = () => setPlaying(!state.playing);
      document.getElementById("btn-prev").onclick = () => stepKeyFrame(-1);
      document.getElementById("btn-next").onclick = () => stepKeyFrame(1);
      document.getElementById("btn-speed").onclick = () => {
        spIdx = (spIdx + 1) % speeds.length; state.speed = speeds[spIdx];
        document.getElementById("btn-speed").textContent = `${state.speed}×`;
      };
      document.getElementById("chk-loop").onchange = (e) => { state.loop = e.target.checked; };
      document.getElementById("rng-frame").oninput = (e) => { setPlaying(false); setPlayhead(Number(e.target.value)); };

      const sparkC = document.getElementById("canvas-spark");
      let sparkDragging = false;
      function sparkPosToPlayhead(clientX) {
        const rect = sparkC.getBoundingClientRect();
        const frac = Math.max(0, Math.min(1, (clientX - rect.left - 10) / Math.max(1, rect.width - 20)));
        return frac * Math.max(0, K_FRAMES.length - 1);
      }
      sparkC.addEventListener("mousedown", (e) => {
        sparkDragging = true;
        setPlaying(false);
        setPlayhead(sparkPosToPlayhead(e.clientX));
      });
      window.addEventListener("mousemove", (e) => {
        if (!sparkDragging) return;
        setPlayhead(sparkPosToPlayhead(e.clientX));
      });
      window.addEventListener("mouseup", () => { sparkDragging = false; });
      sparkC.addEventListener("mousemove", (e) => {
        const ph = sparkPosToPlayhead(e.clientX);
        const idx = Math.round(ph);
        state.sparkHoverIdx = idx;
        const activeId = state.compareMode ? state.rightId : state.modelId;
        const fm = MODELS[activeId].frames[idx];
        document.getElementById("spark-hover-info").textContent = `预览 k=${fm.k} · v=${fmtNum(fm.v_norm)} · acc=${fm.acc === null ? "—" : (fm.acc * 100).toFixed(1) + "%"}`;
        drawSparkline();
      });
      sparkC.addEventListener("mouseleave", () => {
        state.sparkHoverIdx = null;
        document.getElementById("spark-hover-info").textContent = "点击或拖动定位试次";
        drawSparkline();
      });

      window.addEventListener("keydown", (e) => {
        const tag = (e.target && e.target.tagName) || "";
        if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
        if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
        else if (e.key === "ArrowLeft") { e.preventDefault(); stepKeyFrame(-1); }
        else if (e.key === "ArrowRight") { e.preventDefault(); stepKeyFrame(1); }
        else if (e.key === "r" || e.key === "R") { state.yaw = -1.05; state.pitch = 0.40; state.zoom = 1.05; }
        else if (e.key === "c" || e.key === "C") { setCompareMode(!state.compareMode); }
        else if (e.key === "d" || e.key === "D") {
          state.deltaMode = !state.deltaMode;
          viewports.a.streamCache = null; viewports.b.streamCache = null;
          setPlayhead(state.playhead); syncButtons();
        }
        else if (e.key >= "1" && e.key <= "9") {
          const idx = Number(e.key) - 1;
          if (!state.compareMode && idx < MODEL_ORDER.length) setModel(MODEL_ORDER[idx]);
        }
      });

      
      function applyThemeBtnLabel() {
        var btn = document.getElementById("btn-theme");
        if (!btn) return;
        var dark = document.documentElement.getAttribute("data-theme") !== "light";
        btn.textContent = dark ? "☀ 浅色主题" : "☾ 深色主题";
      }
      var themeBtn = document.getElementById("btn-theme");
      if (themeBtn) {
        applyThemeBtnLabel();
        themeBtn.addEventListener("click", function () {
          var cur = document.documentElement.getAttribute("data-theme") || "dark";
          var next = cur === "dark" ? "light" : "dark";
          document.documentElement.setAttribute("data-theme", next);
          try { localStorage.setItem("mac_ns_theme", next); } catch (e) {}
          applyThemeBtnLabel();
          window.dispatchEvent(new CustomEvent("themechange", { detail: { theme: next } }));
        });
      }
      var scBtn = document.getElementById("btn-shortcuts");
      var scPop = document.getElementById("shortcuts-pop");
      if (scBtn && scPop) {
        scBtn.addEventListener("click", function (ev) {
          ev.stopPropagation();
          scPop.classList.toggle("hidden");
        });
        document.addEventListener("click", function (ev) {
          if (!scPop.contains(ev.target) && ev.target !== scBtn) scPop.classList.add("hidden");
        });
      }


      window.addEventListener("resize", drawSparkline);
      window.addEventListener("themechange", () => { refreshPalette(); drawSparkline(); });

      refreshPalette();
      buildDynamicControls();
      renderGroupAndModelSwitchers();
      setModel(state.modelId);
      setPlayhead(state.playhead);
      requestAnimationFrame(renderAll3D);
    })();
  </script>
</body>
</html>'''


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
    parser.add_argument("--preset", choices=("all", "v7_vs_v6", "v6_vs_v4", "v4_vs_v3", "champions"), default="all", help="Built-in model set preset")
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
