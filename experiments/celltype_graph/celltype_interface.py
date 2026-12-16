"""Unified version registry, runtime adapter, data loader, convergence auditor, and CLI
for all `06-celltype-graph` experiments (`V0`, `V1`, `V2`, `V3`, `V4`, `V5`, and future versions).

Design goals:
- Version-agnostic runtime dispatch (`init_genome`, `make_zero_degenerate_genome`,
  `decode_genome`, `develop_batch`, `load_checkpoint`, `dispatch_g4_cli`).
- Version-agnostic archive normalization (`load_version_dataset`, `load_all_versions`)
  covering V0 (12 arms), V1 (10 arms), V2 (12 arms), V3 (24 arms), V4 (12 arms), and V5 (12 arms).
- Honest convergence & mechanism auditing:
  - De-neutralized evolutionary parameter trend audit (`stuck` / `climbing` /
    `fake_plateau` / `converged`) using exact Spearman rank correlation on late gens
    (filtering out neutral dims for both extinct `Exc` and extinct `Inhib`).
  - Adult weight $W(t)$ & eligibility trace $e(t)$ lifecycle regime classification
    (`healthy` / `explosion` / `early_freeze`) when `adult_convergence` segments exist (V3/V4/V5).
  - Unified `f_plast` origin Jacobian (V2/V3), vanilla 2D GRU audit (V4), and dual 4-GLU /
    nuclei broadcast audit (V5).
  - PondWorld trajectory kinematics (`orthokinesis`, chemotaxis `cos(->food/poison)`)
    and lightweight downsampled trajectory extraction for interactive replay.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.celltype_graph import (
    celltype_v0_g4 as g0,
    celltype_v0_model as m0,
    celltype_v1_g4 as g1,
    celltype_v1_model as m1,
    celltype_v2_g4 as g2,
    celltype_v2_model as m2,
    celltype_v3_g4 as g3,
    celltype_v3_model as m3,
    celltype_v4_g4 as g4,
    celltype_v4_model as m4,
    celltype_v5_g4 as g5,
    celltype_v5_model as m5,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_ROOT: Path = REPO_ROOT / "data" / "celltype-graph"

_BOOKKEEPING_GEN_KEYS: frozenset[str] = frozenset(
    {
        "gen",
        "sec_per_gen",
        "mean_score",
        "elite_ema",
        "elite_age",
        "best_cur",
        "valid_cnt",
        "total_cnt",
        "newc_acc",
        "div_acc",
        "step_scale",
        "max_stag",
        "global_std",
        "pop_abs_max",
        "unique_d",
    }
)

_CURVE_META: dict[str, tuple[str, str]] = {
    # Evolutionary fitness & population health
    "elite_ema": ("精英验证分 elite_ema", "evo"),
    "mean_score": ("种群均分 mean_score", "evo"),
    "best_cur": ("单代最高 best_cur", "evo"),
    "dyn_dev_trace": ("逐代精英验证迹 dyn_dev_trace", "evo"),
    "pop_abs_max": ("种群最大基因幅值 pmax", "evo"),
    "global_std": ("种群基因分散度 global_std", "evo"),
    "step_scale": ("演化步长缩放 step_scale", "evo"),
    "max_stag": ("最长停滞代数 max_stag", "evo"),
    "unique_d": ("种群唯一 D_b 个数", "evo"),
    "sec_per_gen": ("单代耗时 sec/gen", "evo"),
    "elite_age": ("精英延续代数 elite_age", "evo"),
    "valid_cnt": ("有效评估个体数 valid_cnt", "evo"),
    "total_cnt": ("种群个体总数 total_cnt", "evo"),
    "newc_acc": ("交叉新样本率 newc_acc", "evo"),
    "div_acc": ("多样性保留率 div_acc", "evo"),
    # Biophysical & wiring parameters
    "d_ticks": ("展开微步数 D_b", "param"),
    "gamma_d": ("空间距离惩罚 gamma_d", "param"),
    "lam_r": ("奖赏基线衰减率 lam_r", "param"),
    "lam_pre": ("LIF/Diff 前迹衰减 lam_pre", "param"),
    "sigma_w0": ("统一初权尺度 sigma_w0", "param"),
    "a_act": ("统一激活增益 a_act", "param"),
    "lam_u": ("统一膜漏积分率 lam_u", "param"),
    "eta_w": ("统一学习率 eta_w", "param"),
    "lam_e_tick": ("统一资格迹衰减 lam_e", "param"),
    "lam_w": ("统一稳态权重衰减 lam_w", "param"),
    "kappa_delta": ("RPE 双曲陡度 kappa_delta", "param"),
    "beta_glob": ("全局对比系数 beta_glob", "param"),
    "temp_wta": ("Soft-WTA 温度 temp_wta", "param"),
    "exc_sigma_w0": ("Exc 初权尺度 exc_sigma_w0", "param"),
    "exc_a_act": ("Exc 激活增益 exc_a_act", "param"),
    "exc_lam_u": ("Exc 膜漏率 exc_lam_u", "param"),
    "exc_eta_w": ("Exc 学习率 exc_eta_w", "param"),
    "exc_lam_e": ("Exc 资格迹衰减 exc_lam_e", "param"),
    "exc_lam_w": ("Exc 权重衰减 exc_lam_w (mlp中性)", "param"),
    "exc_s_W": ("Exc 目标权幅 exc_s_W", "param"),
    "exc_b_ze": ("Exc 迹门偏置 exc_b_ze", "param"),
    "exc_b_zW": ("Exc 权门偏置 exc_b_zW", "param"),
    "exc_b_fe": ("Exc 迹忘偏置 exc_b_fe", "param"),
    "exc_b_fW": ("Exc 权忘偏置 exc_b_fW", "param"),
    "inh_sigma_w0": ("Inhib 初权尺度 inh_sigma_w0", "param"),
    "inh_lam_u": ("Inhib 膜漏率 inh_lam_u", "param"),
    "inh_eta_w": ("Inhib 学习率 inh_eta_w", "param"),
    "inh_s_W": ("Inhib 目标权幅 inh_s_W", "param"),
    "inh_b_ze": ("Inhib 迹门偏置 inh_b_ze", "param"),
    "inh_b_zW": ("Inhib 权门偏置 inh_b_zW", "param"),
    "inh_b_fe": ("Inhib 迹忘偏置 inh_b_fe", "param"),
    "inh_b_fW": ("Inhib 权忘偏置 inh_b_fW", "param"),
    "mot_eta_w": ("Motor 学习率 mot_eta_w", "param"),
    # Anatomy & plasticity evolution diagnostics
    "inhib_frac": ("中层抑制神经元占比 Inhib%", "anatomy"),
    "exc_frac": ("中层兴奋/Drive 占比 Exc%", "anatomy"),
    "s2m_total_active": ("S->M 活跃通路总节点数", "anatomy"),
    "block_std_0": ("Block 0 种群标准差", "anatomy"),
    "block_std_1": ("Block 1 (g_cell/核团) 标准差", "anatomy"),
    "block_std_2": ("Block 2 (f_wire/表征) 标准差", "anatomy"),
    "block_std_3": ("Block 3 (规则/f_wire) 标准差", "anatomy"),
    "block_std_4": ("Block 4 (Exc 4-GLU) 标准差", "anatomy"),
    "block_std_5": ("Block 5 (Inhib 4-GLU) 标准差", "anatomy"),
    "gru_norm": ("共享 2D GRU 权范数 gru_norm", "fplast"),
    "glu4_norm": ("4-GLU 总权范数 glu4_norm", "fplast"),
    "glu4_exc_norm": ("Exc 4-GLU 权范数", "fplast"),
    "glu4_inhib_norm": ("Inhib 4-GLU 权范数", "fplast"),
    "film_norm": ("核团 FiLM 调制范数 film_norm", "fplast"),
    "fp_base_norm": ("f_plast 共享基底 L2 范数", "fplast"),
    "fp_delta_exc_ratio": ("Exc 残差分化比 ||ΔExc||/||base||", "fplast"),
    "fp_delta_inh_ratio": ("Inhib 残差分化比 ||ΔInh||/||base||", "fplast"),
    "fp_eff_diff_ratio": ("Exc/Inhib 有效规律差异度", "fplast"),
    "fp_j0_de": ("f_plast ∂f/∂(δ·e) (Exc)", "fplast"),
    "fp_j1_e": ("f_plast ∂f/∂e (Exc)", "fplast"),
    "fp_j2_ew": ("f_plast ∂f/∂(|e|W) (Exc)", "fplast"),
    "fp_j3_rw": ("f_plast ∂f/∂(ρ²W) (Exc)", "fplast"),
}

_ABLATION_LABELS: dict[str, str] = {
    "omit_intero": "OmitIn (零内受)",
    "shuf_intero": "ShufIn (洗内受)",
    "zero_glob": "ZeroG (零全局)",
    "zero_semi": "ZeroS (零核团)",
    "no_rewire": "NoRew (禁重连)",
    "no_plast": "NoPl (关可塑)",
    "shuf_rew": "ShufR (洗牌奖)",
    "omit_sens": "OmitS (零感官)",
    "omit_ctx": "OmitC (零语境)",
    "omit_cue1": "OmitQ1 (零线索1)",
    "no_fog": "NoFog (无浓雾)",
    "zero_h_fog": "ZeroH (入雾清h)",
    "freeze_mid_plast": "FrzM (冻中层)",
    "euclid_topo": "Euc (纯欧氏)",
    "ablate_inhib": "AblI (去抑制)",
    "ablate_mul": "AblMul (去Mul)",
    "ablate_gate": "AblGate (去Gate)",
    "ablate_mod": "AblMod (去Mod)",
    "tax_neg005": "Tax-0.05 (代谢税)",
}


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return float(default)
    return x if math.isfinite(x) else float(default)


def _round_list(vals: Sequence[float], digits: int = 5) -> list[float]:
    return [round(_finite(v), digits) for v in vals]


def _opt_float(src: dict[str, Any] | None, key: str, digits: int = 4) -> float | None:
    """Return rounded finite float if present and non-null, else None."""
    if not isinstance(src, dict) or key not in src or src[key] is None:
        return None
    try:
        val = float(src[key])
    except (TypeError, ValueError):
        return None
    return round(val, digits) if math.isfinite(val) else None


def _pick_opt_float(sources: Sequence[dict[str, Any] | None], key: str, digits: int = 4) -> float | None:
    """Return the first non-null finite float for `key` across candidate mappings."""
    for src in sources:
        val = _opt_float(src, key, digits)
        if val is not None:
            return val
    return None


def _opt_int(src: dict[str, Any] | None, key: str) -> int | None:
    """Return integer if present and non-null, else None."""
    if not isinstance(src, dict) or key not in src or src[key] is None:
        return None
    try:
        return int(src[key])
    except (TypeError, ValueError):
        return None


def _spearman_rho(vals: Sequence[float]) -> float:
    """Compute Spearman rank correlation with sample index ``0..n-1`` (tie-safe)."""
    n = len(vals)
    if n < 4:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return 0.0
    if float(arr.max() - arr.min()) <= 1e-12:
        return 0.0
    # Fractional average ranks via argsort of argsort + tie averaging
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    x = np.arange(n, dtype=np.float64)
    dx = x - x.mean()
    dy = ranks - ranks.mean()
    denom = float(np.sqrt((dx * dx).sum() * (dy * dy).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((dx * dy).sum() / denom)


def _short_arm_label(arm: str) -> str:
    s = arm
    for prefix in ("v5_", "v4_", "v3_", "v2_", "v1_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    s = s.replace("postanh", "pos").replace("bitanh", "bi").replace("jelly", "jel")
    s = s.replace("5type", "5t").replace("state", "st").replace("diff", "df")
    s = s.replace("_static", "_st").replace("_rewire", "_rw")
    s = s.replace("hand", "H").replace("mlp", "M").replace("gru2d", "G2")
    return s


@dataclass(frozen=True)
class CelltypeVersionSpec:
    """Declarative specification for one `06-celltype-graph` experiment generation."""

    version_id: str
    display_name: str
    subtitle: str
    world_family: str
    primary_metric_key: str
    primary_metric_label: str
    score_format: str
    random_baseline: float
    evo_score_baseline: float
    default_evo_gens: int
    default_runs_relpath: str
    doc_relpath: str
    cell_types: tuple[str, ...]
    has_microticks: bool
    has_fplast: bool
    has_adult_convergence: bool
    has_trajectories: bool
    summary_filenames: tuple[str, ...] = ()
    dim_summary: str = ""
    hardware_summary: str = ""
    world_kind: str = "ep3"
    stage_labels: tuple[str, str, str] = ("Ep0", "Ep1", "Ep2")
    aux_metric_label: str = "MinEp / MIX-1200"
    ablation_heat_scale: float = 0.12


def _ev_stat(ev_block: dict[str, Any], key: str, field: str = "mean", default: float = 0.0) -> float:
    """Safely extract scalar or `{mean, std}` stat from an evaluation dictionary."""
    if not isinstance(ev_block, dict) or key not in ev_block:
        return float(default)
    val = ev_block[key]
    if isinstance(val, dict):
        return _finite(val.get(field, default), default)
    if field == "mean":
        return _finite(val, default)
    return float(default)


@dataclass(frozen=True)
class CelltypeArmSpec:
    """Version-agnostic specification describing one experimental arm."""

    arm_id: str
    version_id: str
    short_label: str
    genome_dim: int
    body_mode: str
    act_mode: str
    trace_mode: str
    plast_mode: str
    readout_mode: str
    port_mode: str
    allowed_types: tuple[int, ...]
    filter_tags: tuple[str, ...] = ()
    wire_mode: str = "static"


@dataclass
class CelltypeVersionAdapter:
    """Runtime + archive adapter unifying one `06-celltype-graph` version."""

    spec: CelltypeVersionSpec
    arms: dict[str, CelltypeArmSpec]
    arm_order: tuple[str, ...]
    _init_genome_fn: Callable[[CelltypeArmSpec], torch.Tensor]
    _zero_degen_fn: Callable[[CelltypeArmSpec, torch.Tensor | None], torch.Tensor]
    _decode_fn: Callable[[CelltypeArmSpec, torch.Tensor], dict[str, torch.Tensor]]
    _develop_fn: Callable[..., dict[str, Any]]
    _g4_main: Callable[[list[str] | None], Any]
    _summary_eval_key: str
    _result_eval_key: str
    _result_ablation_key: str
    _ablation_score_key: str

    def init_genome(self, arm_id: str) -> torch.Tensor:
        return self._init_genome_fn(self.arms[arm_id])

    def make_zero_degenerate_genome(
        self, arm_id: str, base_g: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._zero_degen_fn(self.arms[arm_id], base_g)

    def decode_genome(self, arm_id: str, raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._decode_fn(self.arms[arm_id], raw_g)

    def develop_batch(
        self,
        arm_id: str,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return self._develop_fn(
            self.arms[arm_id],
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=n_mid,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
        )


def _build_v0_adapter() -> CelltypeVersionAdapter:
    spec = CelltypeVersionSpec(
        version_id="v0",
        display_name="V0 · 5 类细胞 + 固定器官区 (425D)",
        subtitle="脱离 3D 流体，4 核团 5 类极简神经元（Drive/Mul/Gate/Inhib/Mod），3 读出对照",
        world_family="ep3_a4 (pulse, era=2400)",
        primary_metric_key="mix_exam_acc",
        primary_metric_label="MIX-2400",
        score_format="pct",
        random_baseline=0.25,
        evo_score_baseline=-0.50,
        default_evo_gens=360,
        default_runs_relpath="data/celltype-graph/v0_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v0.md",
        cell_types=("Drive", "Mul", "Gate", "Inhib", "Mod"),
        has_microticks=True,
        has_fplast=False,
        has_adult_convergence=False,
        has_trajectories=False,
        summary_filenames=("v10b_g4_summary.json", "celltype_v0_g4_summary.json"),
        dim_summary="425D",
        hardware_summary="Colab gpu-g4 (7.18 h)",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m0.ALL_V10B_ARMS:
        cell_mode, readout, port_mode, allowed = m0.parse_v10b_arm(arm_id)
        tags = tuple(
            sorted(
                {
                    "v0",
                    cell_mode,
                    readout,
                    port_mode,
                    "ro4" if readout == "ro4_direct" else readout,
                }
            )
        )
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v0",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(m0.V10B_DIM),
            body_mode="ep3_a4",
            act_mode="bitanh",
            trace_mode="state",
            plast_mode="hand",
            readout_mode=str(readout),
            port_mode=str(port_mode),
            allowed_types=tuple(int(t) for t in allowed),
            filter_tags=tags,
        )

    def _dev_v0(
        arm_spec: CelltypeArmSpec,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return m0.develop_v10b_batch(
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=int(n_mid),
            readout=arm_spec.readout_mode,
            allowed_types=arm_spec.allowed_types,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m0.ALL_V10B_ARMS),
        _init_genome_fn=lambda _a: m0.init_v10b_genome(),
        _zero_degen_fn=lambda _a, bg: m0.make_v10b_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: m0.decode_v10b_genome(g),
        _develop_fn=_dev_v0,
        _g4_main=g0.main,
        _summary_eval_key="mix_2400",
        _result_eval_key="eval_2400",
        _result_ablation_key="ablations_2400",
        _ablation_score_key="mix_exam_acc",
    )


def _build_v1_adapter() -> CelltypeVersionAdapter:
    spec = CelltypeVersionSpec(
        version_id="v1",
        display_name="V1 · Dale E/I 真分家 + 三路激活 (455D)",
        subtitle="严格 Dale 正负权、BLX-0.30 零截断、BiTanh/PosTanh/LIF 与差分迹对照",
        world_family="ep3_a4 (pulse, era=2400)",
        primary_metric_key="mix_exam_acc",
        primary_metric_label="MIX-2400",
        score_format="pct",
        random_baseline=0.25,
        evo_score_baseline=-0.50,
        default_evo_gens=360,
        default_runs_relpath="data/celltype-graph/v1_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v1.md",
        cell_types=("Exc", "Inhib", "Mul", "Gate", "Mod"),
        has_microticks=True,
        has_fplast=False,
        has_adult_convergence=False,
        has_trajectories=False,
        summary_filenames=("celltype_v1_g4_summary.json",),
        dim_summary="455D",
        hardware_summary="Colab gpu-g4 (1.41 h)",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m1.ALL_V1_ARMS:
        act_mode, trace_mode, port_mode, allowed = m1.parse_v1_arm(arm_id)
        tags = tuple(
            sorted(
                {
                    "v1",
                    str(act_mode),
                    str(trace_mode),
                    str(port_mode),
                    "ei2" if len(allowed) == 2 else "type5",
                }
            )
        )
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v1",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(m1.V1_DIM),
            body_mode="ep3_a4",
            act_mode=str(act_mode),
            trace_mode=str(trace_mode),
            plast_mode="hand",
            readout_mode="ro4_direct",
            port_mode=str(port_mode),
            allowed_types=tuple(int(t) for t in allowed),
            filter_tags=tags,
        )

    def _dev_v1(
        arm_spec: CelltypeArmSpec,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return m1.develop_v1_batch(
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=int(n_mid),
            allowed_types=arm_spec.allowed_types,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m1.ALL_V1_ARMS),
        _init_genome_fn=lambda _a: m1.init_v1_genome(),
        _zero_degen_fn=lambda _a, bg: m1.make_v1_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: m1.decode_v1_genome(g),
        _develop_fn=_dev_v1,
        _g4_main=g1.main,
        _summary_eval_key="mix_2400",
        _result_eval_key="eval_2400",
        _result_ablation_key="ablations_2400",
        _ablation_score_key="mix_exam_acc",
    )


def _build_v2_adapter() -> CelltypeVersionAdapter:
    spec = CelltypeVersionSpec(
        version_id="v2",
        display_name="V2 · 全员减法 + 3 类独立 f_plast (156D/216D)",
        subtitle="无核团 U(0.02,0.98)³、全激活统一 RC 方程、3×20D f_plast 对打手写律 (12 臂)",
        world_family="ep3_a4 (pulse, era=2400)",
        primary_metric_key="mix_exam_acc",
        primary_metric_label="MIX-2400",
        score_format="pct",
        random_baseline=0.25,
        evo_score_baseline=-0.50,
        default_evo_gens=420,
        default_runs_relpath="data/celltype-graph/v2_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v2.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=True,
        has_fplast=True,
        has_adult_convergence=False,
        has_trajectories=False,
        summary_filenames=("celltype_v2_g4_summary.json",),
        dim_summary="156D / 216D",
        hardware_summary="Colab gpu-g4 (2.02 h, 196 核 0B spill)",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m2.ALL_V2_ARMS:
        act_mode, trace_mode, plast_mode, port_mode, allowed = m2.parse_v2_arm(arm_id)
        dim = m2.get_v2_dim(plast_mode)
        tags = tuple(sorted({"v2", str(act_mode), str(trace_mode), str(plast_mode)}))
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v2",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(dim),
            body_mode="ep3_a4",
            act_mode=str(act_mode),
            trace_mode=str(trace_mode),
            plast_mode=str(plast_mode),
            readout_mode="ro4_direct",
            port_mode=str(port_mode),
            allowed_types=tuple(int(t) for t in allowed),
            filter_tags=tags,
        )

    def _dev_v2(
        arm_spec: CelltypeArmSpec,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return m2.develop_v2_batch(
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=int(n_mid),
            allowed_types=arm_spec.allowed_types,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m2.ALL_V2_ARMS),
        _init_genome_fn=lambda a: m2.init_v2_genome(act_mode=a.act_mode, plast_mode=a.plast_mode),
        _zero_degen_fn=lambda a, bg: m2.make_v2_zero_degenerate_genome(bg, plast_mode=a.plast_mode),
        _decode_fn=lambda _a, g: m2.decode_v2_genome(g),
        _develop_fn=_dev_v2,
        _g4_main=g2.main,
        _summary_eval_key="mix_2400",
        _result_eval_key="eval_2400",
        _result_ablation_key="ablations_2400",
        _ablation_score_key="mix_exam_acc",
    )


def _build_v3_adapter() -> CelltypeVersionAdapter:
    spec = CelltypeVersionSpec(
        version_id="v3",
        display_name="V3 · 纯真拍 2D 池塘 PondWorld (150D/210D)",
        subtitle="Db≡1 无微拍、去运动特权普通神经元、共享基底+残差 f_plast、水母 vs 游鱼 24 臂 × 1280 代",
        world_family="PondWorld (T=7200, 3 季 + 浓雾)",
        primary_metric_key="j_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.0,
        evo_score_baseline=0.0,
        default_evo_gens=1280,
        default_runs_relpath="data/celltype-graph/v3_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v3.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("celltype_v3_g4_summary.json",),
        dim_summary="150D / 210D",
        hardware_summary="AutoDL 2×RTX 4090 (3.65 h, 388 核 0B spill)",
        world_kind="pond",
        stage_labels=("S0", "S1", "S2"),
        aux_metric_label="Rev240 / Fog",
        ablation_heat_scale=0.08,
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m3.ALL_V3_ARMS:
        parsed = m3.parse_v3_arm(arm_id)
        dim = m3.get_v3_dim(parsed.plast_mode)
        tags = tuple(
            sorted(
                {
                    "v3",
                    parsed.body_mode,
                    parsed.act_mode,
                    parsed.trace_mode,
                    parsed.plast_mode,
                }
            )
        )
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v3",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(dim),
            body_mode=str(parsed.body_mode),
            act_mode=str(parsed.act_mode),
            trace_mode=str(parsed.trace_mode),
            plast_mode=str(parsed.plast_mode),
            readout_mode="direct_muscle",
            port_mode="typed",
            allowed_types=(0, 1),
            filter_tags=tags,
        )

    def _dev_v3(
        arm_spec: CelltypeArmSpec,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return m3.develop_v3_batch(
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=int(n_mid),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m3.ALL_V3_ARMS),
        _init_genome_fn=lambda a: m3.init_v3_genome(act_mode=a.act_mode, plast_mode=a.plast_mode),
        _zero_degen_fn=lambda a, bg: m3.make_v3_zero_degenerate_genome(bg, plast_mode=a.plast_mode),
        _decode_fn=lambda _a, g: m3.decode_v3_genome(g),
        _develop_fn=_dev_v3,
        _g4_main=g3.main,
        _summary_eval_key="j_life",
        _result_eval_key="eval_7200",
        _result_ablation_key="ablations",
        _ablation_score_key="j_life",
    )


def _build_v4_adapter() -> CelltypeVersionAdapter:
    spec = CelltypeVersionSpec(
        version_id="v4",
        display_name="V4 · 减法收口原味 2D GRU (183D)",
        subtitle="去hand/去lam_r/去人工乘积，共享 34D 原味 2D GRU + 逐节点 s_W/b_z，档 1 全维 DE × 2560 代",
        world_family="PondWorld (T=7200, 3 季 + 浓雾)",
        primary_metric_key="j_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.0,
        evo_score_baseline=0.0,
        default_evo_gens=2560,
        default_runs_relpath="data/celltype-graph/v4_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v4.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("celltype_v4_g4_summary.json",),
        dim_summary="183D",
        hardware_summary="AutoDL 8×4090 + 2×4090D (11.34 GPU-h / ¥25.43, 196 核 0B spill)",
        world_kind="pond",
        stage_labels=("S0", "S1", "S2"),
        aux_metric_label="Rev240 / Fog",
        ablation_heat_scale=0.08,
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m4.ALL_V4_ARMS:
        parsed = m4.parse_v4_arm(arm_id)
        tags = tuple(
            sorted(
                {
                    "v4",
                    parsed.body_mode,
                    parsed.act_mode,
                    parsed.trace_mode,
                    parsed.plast_mode,
                }
            )
        )
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v4",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(m4.V4_DIM),
            body_mode=str(parsed.body_mode),
            act_mode=str(parsed.act_mode),
            trace_mode=str(parsed.trace_mode),
            plast_mode=str(parsed.plast_mode),
            readout_mode="direct_muscle",
            port_mode="typed",
            allowed_types=(0, 1),
            filter_tags=tags,
        )

    def _dev_v4(
        arm_spec: CelltypeArmSpec,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return m4.develop_v4_batch(
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=int(n_mid),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m4.ALL_V4_ARMS),
        _init_genome_fn=lambda a: m4.init_v4_genome(act_mode=a.act_mode),
        _zero_degen_fn=lambda _a, bg: m4.make_zero_degen_v4_genome(bg),
        _decode_fn=lambda _a, g: m4.decode_v4_genome(g),
        _develop_fn=_dev_v4,
        _g4_main=g4.main,
        _summary_eval_key="j_life",
        _result_eval_key="eval_7200",
        _result_ablation_key="ablations",
        _ablation_score_key="j_life",
    )


def _build_v5_adapter() -> CelltypeVersionAdapter:
    spec = CelltypeVersionSpec(
        version_id="v5",
        display_name="V5 · 412D 4-GLU 解耦与环形重连生态脑",
        subtitle="412D 统一基因 + 双型 105D 4-GLU + 环形无冲突重连 u_rew + G=4 核团广播 + 右壁 2×4 (4 肌肉 + g0/g1)",
        world_family="PondWorld-V5 (T=7200, 3 季 + 浓雾 + Zone 4 原味摄食)",
        primary_metric_key="j_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.0,
        evo_score_baseline=0.0,
        default_evo_gens=int(m5.V5_DEFAULT_EVO_GENS),
        default_runs_relpath="data/celltype-graph/v5_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v5.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("celltype_v5_g4_summary.json",),
        dim_summary="412D",
        hardware_summary="RTX 4060 Ti 预检 + AutoDL RTX 4090 (5 实例 10+2 波次, 12 臂 × 2560 代, 0B spill, ¥51.65)",
        world_kind="pond",
        stage_labels=("S0", "S1", "S2"),
        aux_metric_label="Rev240 / Fog",
        ablation_heat_scale=0.08,
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m5.ALL_V5_ARMS:
        parsed = m5.parse_v5_arm(arm_id)
        tags = tuple(
            sorted(
                {
                    "v5",
                    parsed.body_mode,
                    parsed.act_mode,
                    parsed.wire_mode,
                    parsed.plast_mode,
                }
            )
        )
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v5",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(m5.V5_DIM),
            body_mode=str(parsed.body_mode),
            act_mode=str(parsed.act_mode),
            trace_mode="state",
            plast_mode=str(parsed.plast_mode),
            readout_mode="wall_2x4",
            port_mode="fixed",
            allowed_types=(0, 1),
            filter_tags=tags,
            wire_mode=str(parsed.wire_mode),
        )

    def _dev_v5(
        arm_spec: CelltypeArmSpec,
        raw_genomes: torch.Tensor,
        *,
        birth_seeds: list[int] | tuple[int, ...] | int,
        n_mid: int = 768,
        euclid_topo: bool = False,
        zero_birth_mu: bool = False,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        return m5.develop_v5_batch(
            raw_genomes,
            birth_seeds=birth_seeds,
            n_mid=int(n_mid),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            wire_mode=arm_spec.wire_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
            device=device,
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m5.ALL_V5_ARMS),
        _init_genome_fn=lambda a: m5.init_v5_genome(act_mode=a.act_mode),
        _zero_degen_fn=lambda _a, bg: m5.make_v5_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: m5.decode_v5_genome(g),
        _develop_fn=_dev_v5,
        _g4_main=g5.main,
        _summary_eval_key="j_life",
        _result_eval_key="eval_7200",
        _result_ablation_key="ablations",
        _ablation_score_key="j_life",
    )


CELLTYPE_REGISTRY: dict[str, CelltypeVersionAdapter] = {}


def register_celltype_version(adapter: CelltypeVersionAdapter) -> None:
    """Register (or replace) a `CelltypeVersionAdapter` in `CELLTYPE_REGISTRY`."""
    CELLTYPE_REGISTRY[adapter.spec.version_id] = adapter


for _builder in (_build_v0_adapter, _build_v1_adapter, _build_v2_adapter, _build_v3_adapter, _build_v4_adapter, _build_v5_adapter):
    register_celltype_version(_builder())


def list_versions() -> tuple[str, ...]:
    """Return registered `06-celltype-graph` version IDs in registration order."""
    return tuple(CELLTYPE_REGISTRY.keys())


def get_version_adapter(version_id: str) -> CelltypeVersionAdapter:
    """Lookup adapter for a registered version ID (`v0`, `v1`, `v2`, `v3`, ...)."""
    v = str(version_id).strip().lower()
    if v not in CELLTYPE_REGISTRY:
        raise KeyError(f"Unknown celltype_graph version {version_id!r}; expected one of {list_versions()}")
    return CELLTYPE_REGISTRY[v]


def resolve_version_for_arm(arm_id: str) -> str:
    """Infer the owning registered version ID for any canonical `arm_id`."""
    key = str(arm_id).strip()
    for vid, adapter in CELLTYPE_REGISTRY.items():
        if key in adapter.arms:
            return vid
    raise KeyError(f"Unknown celltype_graph arm {arm_id!r} across versions {list_versions()}")


def list_arms(version: str | None = None) -> list[CelltypeArmSpec]:
    """Return ordered list of `CelltypeArmSpec` across all or one version."""
    if version is not None and str(version).lower() != "all":
        adp = get_version_adapter(version)
        return [adp.arms[a] for a in adp.arm_order]
    out: list[CelltypeArmSpec] = []
    for vid in list_versions():
        adp = CELLTYPE_REGISTRY[vid]
        out.extend(adp.arms[a] for a in adp.arm_order)
    return out


def get_arm_spec(arm_id: str, *, version: str | None = None) -> CelltypeArmSpec:
    """Return `CelltypeArmSpec` for an arm ID (auto-resolving version if omitted)."""
    vid = resolve_version_for_arm(arm_id) if version is None else str(version).lower()
    adp = get_version_adapter(vid)
    if arm_id not in adp.arms:
        raise KeyError(f"Arm {arm_id!r} does not belong to version {vid!r}")
    return adp.arms[arm_id]


def init_genome(arm_id: str, *, version: str | None = None) -> torch.Tensor:
    """Initialize a reference FP32 genome tensor for any V0–V4 arm."""
    spec = get_arm_spec(arm_id, version=version)
    return get_version_adapter(spec.version_id).init_genome(spec.arm_id)


def make_zero_degenerate_genome(
    arm_id: str,
    base_g: torch.Tensor | None = None,
    *,
    version: str | None = None,
) -> torch.Tensor:
    """Construct the topology zero-degenerate genome for any V0–V4 arm."""
    spec = get_arm_spec(arm_id, version=version)
    return get_version_adapter(spec.version_id).make_zero_degenerate_genome(spec.arm_id, base_g)


def decode_genome(
    arm_id: str,
    raw_g: torch.Tensor,
    *,
    version: str | None = None,
) -> dict[str, torch.Tensor]:
    """Decode unconstrained raw genome into physical/network tensors for any V0–V4 arm."""
    spec = get_arm_spec(arm_id, version=version)
    return get_version_adapter(spec.version_id).decode_genome(spec.arm_id, raw_g)


def develop_batch(
    arm_id: str,
    raw_genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    n_mid: int = 768,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Deterministically develop a batch of sparse directed graphs for any V0–V4 arm."""
    spec = get_arm_spec(arm_id, version=version)
    return get_version_adapter(spec.version_id).develop_batch(
        spec.arm_id,
        raw_genomes,
        birth_seeds=birth_seeds,
        n_mid=n_mid,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=device,
    )


def load_checkpoint(ckpt_path: Path | str, *, version: str | None = None) -> dict[str, Any]:
    """Load any V0–V4 `.pt` checkpoint, validate genome shape/finiteness, and return metadata."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported checkpoint payload type {type(obj).__name__} in {p}")
    arm = str(obj.get("arm", ""))
    vid = resolve_version_for_arm(arm) if (version is None and arm) else str(version or "v3").lower()
    arm_spec = get_arm_spec(arm, version=vid)
    raw = obj.get("genome", obj.get("best_genome"))
    if raw is None:
        raise KeyError(f"Checkpoint {p} missing 'genome'")
    g = torch.as_tensor(raw, dtype=torch.float32, device="cpu").detach().reshape(-1).contiguous()
    if int(g.numel()) != arm_spec.genome_dim:
        raise ValueError(f"{arm} expects dim={arm_spec.genome_dim}, got {int(g.numel())} in {p}")
    if not bool(torch.isfinite(g).all().item()):
        raise ValueError(f"Non-finite genome tensor in {p}")
    return {
        "arm": arm,
        "version": vid,
        "arm_spec": arm_spec,
        "train_seed": int(obj.get("train_seed", 0)),
        "evo_gens": int(obj.get("evo_gens", 0)),
        "n_mid": int(obj.get("n_mid", 768)),
        "genome": g,
        "tlog": obj.get("tlog"),
    }


def dispatch_g4_cli(version: str, argv: list[str] | None = None) -> int:
    """Forward CLI arguments to a specific version's `celltype_v*_g4.main` entrypoint."""
    adp = get_version_adapter(version)
    saved_argv = list(sys_argv_backup()) if argv is not None else None
    try:
        if argv is not None:
            import sys

            sys.argv = [f"celltype_{adp.spec.version_id}_g4", *argv]
        adp._g4_main()
        return 0
    finally:
        if saved_argv is not None:
            import sys

            sys.argv = saved_argv


def sys_argv_backup() -> list[str]:
    import sys

    return list(sys.argv)


# ---------------------------------------------------------------------------
# Unified f_plast & Evolutionary / Adult Convergence Auditors
# ---------------------------------------------------------------------------

def compute_v2_fplast_audit(raw_genome: Sequence[float] | torch.Tensor) -> dict[str, Any]:
    """Compute V3-compatible origin Jacobian & norm audit for a V2 `mlp` genome."""
    g = torch.as_tensor(raw_genome, dtype=torch.float32, device="cpu").reshape(-1)
    if int(g.numel()) != m2.V2_DIM_MLP:
        return {"plast_mode": "hand", "has_fplast": False}
    dec = m2.decode_v2_genome(g)
    w1 = dec["W1_pl"]  # (3, 4, 4) for Exc, Inhib, Motor
    w2 = dec["W2_pl"]  # (3, 4)
    w2_norms: dict[str, float] = {}
    jacs: dict[str, list[float]] = {}
    type_norms: list[float] = []
    for idx, pname in enumerate(("exc", "inhib", "mot")):
        w2_norms[pname] = round(float(torch.linalg.vector_norm(w2[idx]).item()), 5)
        nrm = float(torch.sqrt((w1[idx] ** 2).sum() + (w2[idx] ** 2).sum()).item())
        type_norms.append(nrm)
        j_vec = torch.mv(w1[idx].T, w2[idx])
        jacs[pname] = [round(float(v), 5) for v in j_vec.tolist()]
    eff_diff = float(torch.sqrt(((w1[0] - w1[1]) ** 2).sum() + ((w2[0] - w2[1]) ** 2).sum()).item())
    eff_mean = 0.5 * max(1e-8, type_norms[0] + type_norms[1])
    base_mean = sum(type_norms) / 3.0
    return {
        "plast_mode": "mlp",
        "has_fplast": True,
        "input_names": ["L*e", "e", "|e|*W", "rho^2*W"],
        "base_norm": round(base_mean, 5),
        "eff_type_diff_ratio": round(eff_diff / max(1e-8, eff_mean), 5),
        "w2_pl_norms": w2_norms,
        "origin_jacobian": jacs,
    }


def _extract_gen_series(
    gen_log: list[dict[str, Any]],
    dyn_dev_trace: Sequence[float] | None,
) -> tuple[list[int], dict[str, list[float]]]:
    """Flatten heterogeneous `gen_log` entries into normalized numeric series aligned on `gens`."""
    gens: list[int] = []
    series: dict[str, list[float]] = {}
    if not gen_log:
        if dyn_dev_trace:
            series["dyn_dev_trace"] = _round_list(dyn_dev_trace, 5)
        return gens, series

    # Discover all scalar numeric keys present across gen_log
    scalar_keys: list[str] = []
    seen: set[str] = set()
    for row in gen_log:
        for k, v in row.items():
            if k == "gen" or k in seen:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                seen.add(k)
                scalar_keys.append(k)

    for k in scalar_keys:
        series[k] = []

    has_node_frac = any(isinstance(r.get("node_frac"), (list, tuple)) for r in gen_log)
    has_block_stds = any(isinstance(r.get("block_stds"), (list, tuple)) for r in gen_log)
    has_fp = any(isinstance(r.get("f_plast_audit"), dict) and r["f_plast_audit"].get("has_fplast") for r in gen_log)
    if has_node_frac:
        series["exc_frac"] = []
        series["inhib_frac"] = []
    n_blocks = max((len(r.get("block_stds", [])) for r in gen_log if isinstance(r.get("block_stds"), (list, tuple))), default=0)
    for bi in range(n_blocks):
        series[f"block_std_{bi}"] = []
    if has_fp:
        for fk in (
            "fp_base_norm",
            "fp_delta_exc_ratio",
            "fp_delta_inh_ratio",
            "fp_eff_diff_ratio",
            "fp_j0_de",
            "fp_j1_e",
            "fp_j2_ew",
            "fp_j3_rw",
        ):
            series[fk] = []

    for row in gen_log:
        gens.append(int(row.get("gen", len(gens))))
        for k in scalar_keys:
            series[k].append(round(_finite(row.get(k, 0.0)), 6))
        if has_node_frac:
            nf = row.get("node_frac")
            if isinstance(nf, (list, tuple)) and len(nf) >= 2:
                series["exc_frac"].append(round(_finite(nf[0]) * 100.0, 2))
                # V0 node_frac[3] is Inhib, node_frac[0] is Drive; V1 node_frac[1] is Inhib; V2/V3 node_frac[1] is Inhib
                inh_idx = 3 if len(nf) >= 5 and "sigma_w0" in row else 1
                series["inhib_frac"].append(round(_finite(nf[inh_idx]) * 100.0, 2))
            elif isinstance(nf, (list, tuple)) and len(nf) == 1:
                series["exc_frac"].append(round(_finite(nf[0]) * 100.0, 2))
                series["inhib_frac"].append(0.0)
            else:
                series["exc_frac"].append(0.0)
                series["inhib_frac"].append(0.0)
        for bi in range(n_blocks):
            bs = row.get("block_stds")
            val = bs[bi] if isinstance(bs, (list, tuple)) and bi < len(bs) else 0.0
            series[f"block_std_{bi}"].append(round(_finite(val), 4))
        if has_fp:
            fp = row.get("f_plast_audit") or {}
            dr = fp.get("residual_diff_ratio") or {}
            oj = (fp.get("origin_jacobian") or {}).get("exc") or [0.0, 0.0, 0.0, 0.0]
            series["fp_base_norm"].append(round(_finite(fp.get("base_norm")), 4))
            series["fp_delta_exc_ratio"].append(round(_finite(dr.get("exc")), 4))
            series["fp_delta_inh_ratio"].append(round(_finite(dr.get("inhib")), 4))
            series["fp_eff_diff_ratio"].append(round(_finite(fp.get("eff_type_diff_ratio")), 4))
            series["fp_j0_de"].append(round(_finite(oj[0] if len(oj) > 0 else 0.0), 4))
            series["fp_j1_e"].append(round(_finite(oj[1] if len(oj) > 1 else 0.0), 4))
            series["fp_j2_ew"].append(round(_finite(oj[2] if len(oj) > 2 else 0.0), 4))
            series["fp_j3_rw"].append(round(_finite(oj[3] if len(oj) > 3 else 0.0), 4))

    if dyn_dev_trace:
        series["dyn_dev_trace"] = _round_list(dyn_dev_trace, 5)
    return gens, series


def analyze_evolution_trends(
    gens: Sequence[int],
    series: dict[str, list[float]],
    *,
    arm_spec: CelltypeArmSpec,
    spec: CelltypeVersionSpec,
    primary_score: float,
    final_inhib_frac: float | None = None,
    final_exc_frac: float | None = None,
) -> dict[str, Any]:
    """Audit post-midpoint evolution slopes & de-neutralized parameter trends (`stuck` / `climbing` / `fake_plateau` / `converged`)."""
    n = len(gens)
    if n < 6 or "elite_ema" not in series or "mean_score" not in series:
        return {
            "status": "unknown",
            "status_label": "无过程日志",
            "mid_gen": 0,
            "end_gen": int(gens[-1]) if gens else 0,
            "elite_delta": 0.0,
            "elite_rho": 0.0,
            "mean_delta": 0.0,
            "mean_rho": 0.0,
            "top_drifting_params": [],
        }

    mid_idx = max(0, n // 2 - 1)
    end_idx = n - 1
    mid_gen = int(gens[mid_idx])
    end_gen = int(gens[end_idx])
    el_tail = series["elite_ema"][mid_idx:]
    mn_tail = series["mean_score"][mid_idx:]
    el_delta = float(el_tail[-1] - el_tail[0])
    mn_delta = float(mn_tail[-1] - mn_tail[0])
    el_rho = _spearman_rho(el_tail)
    mn_rho = _spearman_rho(mn_tail)

    # Identify strictly non-neutral parameter series for this arm (symmetric Exc & Inhib extinction checks)
    inhib_alive = True
    if final_inhib_frac is not None:
        inhib_alive = float(final_inhib_frac) >= 0.01
    elif "inhib_frac" in series and series["inhib_frac"]:
        inhib_alive = max(series["inhib_frac"][mid_idx:]) >= 1.0

    exc_alive = True
    if final_exc_frac is not None:
        exc_alive = float(final_exc_frac) >= 0.01
    elif "exc_frac" in series and series["exc_frac"]:
        exc_alive = max(series["exc_frac"][mid_idx:]) >= 1.0

    exclude_keys = set(_BOOKKEEPING_GEN_KEYS) | {
        "dyn_dev_trace",
        "exc_frac",
        "inhib_frac",
        "s2m_total_active",
    }
    if arm_spec.plast_mode == "mlp":
        exclude_keys.add("exc_lam_w")
    if arm_spec.act_mode != "lif":
        exclude_keys.add("lam_pre")
    if not inhib_alive or (3 not in arm_spec.allowed_types and 1 not in arm_spec.allowed_types):
        exclude_keys.update(
            {
                "inh_sigma_w0",
                "inh_lam_u",
                "inh_eta_w",
                "inh_s_W",
                "inh_b_ze",
                "inh_b_zW",
                "inh_b_fe",
                "inh_b_fW",
                "glu4_inhib_norm",
                "glu4_norm",
            }
        )
    if not exc_alive or (0 not in arm_spec.allowed_types):
        exclude_keys.update(
            {
                "exc_sigma_w0",
                "exc_lam_u",
                "exc_eta_w",
                "exc_lam_e",
                "exc_lam_w",
                "exc_a_act",
                "exc_s_W",
                "exc_b_ze",
                "exc_b_zW",
                "exc_b_fe",
                "exc_b_fW",
                "glu4_exc_norm",
                "glu4_norm",
            }
        )
    if arm_spec.readout_mode != "ro4_wta":
        exclude_keys.add("temp_wta")

    drifts: list[dict[str, Any]] = []
    for key, arr in series.items():
        if key in exclude_keys or key.startswith("block_std_") or len(arr) != n:
            continue
        tail = arr[mid_idx:]
        rho = _spearman_rho(tail)
        v0 = float(tail[0])
        v1 = float(tail[-1])
        denom = max(abs(v0), abs(v1), 1e-4)
        rel = abs(v1 - v0) / denom
        if abs(rho) >= 0.65 and rel >= 0.06:
            drifts.append(
                {
                    "param": key,
                    "label": _CURVE_META.get(key, (key, "param"))[0],
                    "mid_val": round(v0, 5),
                    "end_val": round(v1, 5),
                    "rel_change": round(rel, 4),
                    "spearman_rho": round(rho, 3),
                }
            )
    drifts.sort(key=lambda d: abs(d["spearman_rho"]) * (1.0 + min(2.0, d["rel_change"])), reverse=True)

    # Version-calibrated significance thresholds
    if spec.world_kind == "pond":
        stuck_thresh = 0.012
        climb_thresh = 0.008
    else:
        stuck_thresh = 0.268
        climb_thresh = 0.025

    strong_param_drift = any(abs(d["spearman_rho"]) >= 0.72 and d["rel_change"] >= 0.08 for d in drifts)

    if primary_score < stuck_thresh and max(el_delta, mn_delta) < climb_thresh:
        status = "stuck"
        status_label = "停滞基线"
    elif (el_delta >= climb_thresh and el_rho >= 0.50) or (mn_delta >= climb_thresh and mn_rho >= 0.55):
        status = "climbing"
        status_label = "仍在爬坡"
    elif strong_param_drift:
        status = "fake_plateau"
        status_label = "伪平台·参数在漂"
    else:
        status = "converged"
        status_label = "收敛/慢尾"

    return {
        "status": status,
        "status_label": status_label,
        "mid_gen": mid_gen,
        "end_gen": end_gen,
        "elite_mid": round(float(el_tail[0]), 5),
        "elite_end": round(float(el_tail[-1]), 5),
        "elite_delta": round(el_delta, 5),
        "elite_rho": round(el_rho, 3),
        "mean_mid": round(float(mn_tail[0]), 5),
        "mean_end": round(float(mn_tail[-1]), 5),
        "mean_delta": round(mn_delta, 5),
        "mean_rho": round(mn_rho, 3),
        "top_drifting_params": drifts[:5],
    }


def _classify_adult_regime(segs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 12-segment adult $W(t)$ trajectory into healthy / explosion / early_freeze."""
    if not segs:
        return {"regime": "none", "label": "无成体分段", "w_mid_mean_max": 0.0, "w_mid_max": 0.0, "w_mot_max": 0.0, "dw_ratio": 0.0}
    w_mid_mean_max = max(float(s.get("w_mid_mean_abs", 0.0)) for s in segs)
    w_mid_max = max(float(s.get("w_mid_max_abs", 0.0)) for s in segs)
    w_mot_max = max(float(s.get("w_mot_max_abs", 0.0)) for s in segs)
    dw0 = float(segs[0].get("dw_seg_mean_abs", 0.0))
    dw_last = float(segs[-1].get("dw_seg_mean_abs", 0.0))
    dw_ratio = dw_last / max(1e-12, dw0)
    if w_mid_mean_max >= 10.0 or w_mid_max >= 500.0 or w_mot_max >= 500.0:
        regime, label = "explosion", "权爆开关"
    elif dw_ratio <= 0.03 or dw_last < 1e-4:
        regime, label = "early_freeze", "后期冻结"
    else:
        regime, label = "healthy", "健康稳态"
    return {
        "regime": regime,
        "label": label,
        "w_mid_mean_max": round(w_mid_mean_max, 5),
        "w_mid_max": round(w_mid_max, 5),
        "w_mot_max": round(w_mot_max, 5),
        "dw0": round(dw0, 6),
        "dw_last": round(dw_last, 6),
        "dw_ratio": round(dw_ratio, 4),
    }


def compute_pond_kinematics_and_compact_traj(
    traj: dict[str, Any],
    *,
    stride_downsample: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute PondWorld orthokinesis & chemotaxis kinematics and build compact replay payload."""
    data = traj.get("data", {})
    stride = int(traj.get("stride", 12))
    polarities = [float(p) for p in traj.get("polarities", [1.0, -1.0])]
    xs_all = data.get("x", [])
    ys_all = data.get("y", [])
    ths_all = data.get("th", [])
    cxs_all = data.get("cx", [])
    cys_all = data.get("cy", [])
    es_all = data.get("E", [])
    vfog_all = data.get("v_fog", [])
    usea_all = data.get("u_season", [])
    r_all = data.get("r", [])

    sp_food: list[float] = []
    sp_idle: list[float] = []
    sp_pois: list[float] = []
    cos_food: list[float] = []
    cos_pois: list[float] = []
    n_food = n_pois = n_wall = n_tot = 0

    for wi in range(min(len(xs_all), len(polarities))):
        pol = polarities[wi]
        xs, ys = xs_all[wi], ys_all[wi]
        cxs, cys = cxs_all[wi], cys_all[wi]
        uss = usea_all[wi]
        nf = len(xs)
        for t in range(nf - 1):
            vx = (xs[t + 1] - xs[t]) / max(1, stride)
            vy = (ys[t + 1] - ys[t]) / max(1, stride)
            spd = math.hypot(vx, vy)
            s_val = pol * uss[t]
            f_idx = (0, 1, 2) if s_val >= 0.0 else (3, 4, 5)
            p_idx = (3, 4, 5) if s_val >= 0.0 else (0, 1, 2)

            df_min = 9.9
            fx_t = fy_t = 0.0
            for m in f_idx:
                dx = cxs[t][m] - xs[t]
                dy = cys[t][m] - ys[t]
                d = math.hypot(dx, dy)
                if d < df_min:
                    df_min = d
                    fx_t, fy_t = dx, dy

            dp_min = 9.9
            px_t = py_t = 0.0
            for m in p_idx:
                dx = cxs[t][m] - xs[t]
                dy = cys[t][m] - ys[t]
                d = math.hypot(dx, dy)
                if d < dp_min:
                    dp_min = d
                    px_t, py_t = dx, dy

            n_tot += 1
            if abs(xs[t]) > 0.85 or abs(ys[t]) > 0.85:
                n_wall += 1
            on_food = df_min < 0.48
            on_pois = dp_min < 0.48
            if on_food and not on_pois:
                sp_food.append(spd)
                n_food += 1
            elif on_pois and not on_food:
                sp_pois.append(spd)
                n_pois += 1
            elif not on_food and not on_pois:
                sp_idle.append(spd)
                if spd > 1e-4:
                    if df_min > 1e-4:
                        cos_food.append((vx * fx_t + vy * fy_t) / (spd * df_min))
                    if dp_min > 1e-4:
                        cos_pois.append((vx * px_t + vy * py_t) / (spd * dp_min))

    sf = float(sum(sp_food) / len(sp_food)) if sp_food else 0.0
    si = float(sum(sp_idle) / len(sp_idle)) if sp_idle else 0.0
    spo = float(sum(sp_pois) / len(sp_pois)) if sp_pois else 0.0
    kinematics = {
        "speed_food": round(sf, 5),
        "speed_idle": round(si, 5),
        "speed_poison": round(spo, 5),
        "orthokinesis_ratio": round(spo / max(1e-5, sf), 3) if sp_food else 0.0,
        "cos_to_food": round(float(sum(cos_food) / len(cos_food)) if cos_food else 0.0, 4),
        "cos_to_poison": round(float(sum(cos_pois) / len(cos_pois)) if cos_pois else 0.0, 4),
        "food_pct": round(100.0 * n_food / max(1, n_tot), 2),
        "poison_pct": round(100.0 * n_pois / max(1, n_tot), 2),
        "wall_pct": round(100.0 * n_wall / max(1, n_tot), 2),
    }

    # Compact World-0 trajectory payload for 2D canvas replay
    step = max(1, int(stride_downsample))
    w0_len = len(xs_all[0]) if xs_all else 0
    idx = list(range(0, w0_len, step))
    compact = {
        "world_seed": int((traj.get("world_seeds") or [5201])[0]),
        "polarity": float(polarities[0]) if polarities else 1.0,
        "tick_step": stride * step,
        "t": [int(i * stride) for i in idx],
        "x": [round(_finite(xs_all[0][i]), 3) for i in idx],
        "y": [round(_finite(ys_all[0][i]), 3) for i in idx],
        "th": [round(_finite(ths_all[0][i]), 3) for i in idx],
        "v_fog": [round(_finite(vfog_all[0][i]), 2) for i in idx],
        "u_season": [round(_finite(usea_all[0][i]), 2) for i in idx],
        "r": [round(_finite(r_all[0][i]), 4) for i in idx],
        "cx": [[round(_finite(v), 3) for v in cxs_all[0][i]] for i in idx],
        "cy": [[round(_finite(v), 3) for v in cys_all[0][i]] for i in idx],
        "E": [[round(_finite(v), 2) for v in es_all[0][i]] for i in idx],
    }
    return kinematics, compact


def _find_summary_file(runs_dir: Path, spec: CelltypeVersionSpec) -> Path | None:
    for fn in spec.summary_filenames:
        p = runs_dir / fn
        if p.is_file():
            return p
    for p in sorted(runs_dir.glob("*summary*.json")):
        if p.is_file():
            return p
    return None


def _compute_factorial_effects(
    arms: list[dict[str, Any]],
    version_id: str,
    *,
    world_kind: str | None = None,
) -> dict[str, Any]:
    """Compute factor-level mean/median/best breakdowns across a version's arms."""
    if not arms:
        return {}
    if world_kind == "pond" or version_id == "v3":
        cand_keys = ("body", "act", "wire", "trace", "plast")
        factor_keys = tuple(fk for fk in cand_keys if len({str(a.get(fk, "")) for a in arms if fk in a}) > 1) or cand_keys
    elif version_id == "v2":
        factor_keys = ("act", "trace", "plast")
    elif version_id == "v1":
        factor_keys = ("act", "trace", "port_mode")
    else:
        factor_keys = ("readout", "port_mode")

    out: dict[str, dict[str, dict[str, float | int]]] = {}
    for fk in factor_keys:
        buckets: dict[str, list[float]] = {}
        for a in arms:
            val = str(a.get(fk, ""))
            buckets.setdefault(val, []).append(float(a["primary_score"]))
        out[fk] = {}
        for k, scores in buckets.items():
            s_arr = sorted(scores)
            n = len(s_arr)
            med = s_arr[n // 2] if n % 2 == 1 else 0.5 * (s_arr[n // 2 - 1] + s_arr[n // 2])
            out[fk][k] = {
                "count": n,
                "mean": round(sum(s_arr) / n, 5),
                "median": round(med, 5),
                "max": round(max(s_arr), 5),
                "min": round(min(s_arr), 5),
            }
    return out


def _build_extra_summary(
    extra_exams: dict[str, Any] | None,
    *,
    score_format: str,
    world_kind: str,
) -> dict[str, Any] | None:
    """Normalize per-version Top-K extra exams into a uniform cross-version structure."""
    if not isinstance(extra_exams, dict) or not extra_exams:
        return None
    bs_raw = extra_exams.get("brain_scaling") or {}
    brain_scaling: dict[str, float | None] = {}
    for n_key in ("384", "768", "1152"):
        node = bs_raw.get(n_key)
        val: float | None = None
        if isinstance(node, dict):
            if world_kind == "pond" and "j_life" in node:
                val = _opt_float(node, "j_life", 5)
            else:
                raw_v = node.get("mix_2400")
                if raw_v is None and isinstance(node.get("summary"), dict):
                    mix_d = node["summary"].get("mix_exam_acc")
                    if isinstance(mix_d, dict):
                        raw_v = mix_d.get("mean")
                if raw_v is None:
                    raw_v = node.get("acc_2400")
                if raw_v is None:
                    raw_v = node.get("j_life")
                if raw_v is not None:
                    fv = _finite(raw_v, float("nan"))
                    if math.isfinite(fv):
                        val = round(fv, 5)
        brain_scaling[n_key] = val

    def _fmt(v: float | None) -> str:
        if v is None:
            return "—"
        return f"{v * 100.0:.2f}%" if score_format == "pct" else f"{v:+.4f}"

    extra_cols: list[dict[str, str]] = []
    if world_kind == "pond" or any(k in extra_exams for k in ("cross_body", "extended_life", "lesion_25")):
        cb = extra_exams.get("cross_body") or {}
        el = extra_exams.get("extended_life") or {}
        ls = extra_exams.get("lesion_25") or {}
        cb_txt = (
            f"{cb.get('source_body', '?')}→{cb.get('target_body', '?')}: {_fmt(_opt_float(cb, 'j_life', 5))}"
            if cb
            else "—"
        )
        el_txt = (
            f"{_fmt(_opt_float(el, 'j_life', 5))} (后半{_fmt(_opt_float(el, 'second_half_score', 5))})"
            if el
            else "—"
        )
        ret = _opt_float(ls, "retention_ratio", 4)
        ls_txt = (
            f"{_fmt(_opt_float(ls, 'j_life', 5))} ({ret * 100.0:.1f}%)" if ls and ret is not None else "—"
        )
        extra_cols = [
            {"key": "cross_body", "label": "跨机身迁移", "text": cb_txt},
            {"key": "extended_life", "label": "2× 延寿 (14,400拍)", "text": el_txt},
            {"key": "lesion_25", "label": "25% 中层损伤 (保持率)", "text": ls_txt},
        ]
    else:
        ma = extra_exams.get("mirror_a4") or {}
        mb = extra_exams.get("mirror_b4") or {}
        snr = _opt_float(mb, "internal_snr", 3)
        snr_db = _opt_float(mb, "internal_snr_db", 2)
        snr_txt = f"{snr:.2f}× ({snr_db:.1f} dB)" if snr is not None and snr_db is not None else "—"
        extra_cols = [
            {"key": "mirror_a4", "label": "Mirror A4 (2400)", "text": _fmt(_opt_float(ma, "acc_2400", 5))},
            {"key": "mirror_b4", "label": "Mirror B4 (2400)", "text": _fmt(_opt_float(mb, "acc_2400", 5))},
            {"key": "mirror_b4_snr", "label": "Mirror B4 内部 SNR", "text": snr_txt},
        ]

    return {"brain_scaling": brain_scaling, "extra_cols": extra_cols}


def load_version_dataset(
    version_id: str,
    *,
    runs_dir: Path | str | None = None,
    repo_root: Path | str | None = None,
    include_trajectories: bool = True,
    traj_stride_downsample: int = 3,
) -> dict[str, Any]:
    """Load and normalize any `06-celltype-graph` runs directory into one canonical schema."""
    adp = get_version_adapter(version_id)
    spec = adp.spec
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    rdir = Path(runs_dir) if runs_dir is not None else (root / spec.default_runs_relpath)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Runs directory for {spec.version_id} not found: {rdir}")

    summary_path = _find_summary_file(rdir, spec)
    summary_json: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path is not None else {}
    )
    summary_lb = {row["arm"]: row for row in summary_json.get("leaderboard", []) if "arm" in row}
    summary_extras = summary_json.get("top_k_extra_exams") or summary_json.get("top3_extra_exams") or {}

    has_multi_wire = len({a.wire_mode for a in adp.arms.values()}) > 1
    has_multi_readout = len({a.readout_mode for a in adp.arms.values()}) > 1
    has_multi_port = len({a.port_mode for a in adp.arms.values()}) > 1
    has_multi_types = len({tuple(a.allowed_types) for a in adp.arms.values()}) > 1

    # Load all *_results.json
    arm_records: list[dict[str, Any]] = []
    seen_curve_keys: list[str] = []
    seen_curve_set: set[str] = set()
    seen_abl_keys: list[str] = []
    seen_abl_set: set[str] = set()

    for rf in sorted(rdir.glob("*_results.json")):
        rj = json.loads(rf.read_text(encoding="utf-8"))
        arm = str(rj.get("arm") or rf.name.replace("_s0_results.json", "").replace("_results.json", ""))
        seed = int(rj.get("train_seed", 0))
        if arm in adp.arms:
            arm_spec = adp.arms[arm]
        else:
            # Forward-compatibility fallback if an unknown arm matches this version
            arm_spec = CelltypeArmSpec(
                arm_id=arm,
                version_id=spec.version_id,
                short_label=_short_arm_label(arm),
                genome_dim=int(rj.get("config", {}).get("genome_dim", len(rj.get("raw_genome", [])))),
                body_mode=str(rj.get("body", rj.get("config", {}).get("body_mode", spec.version_id))),
                act_mode=str(rj.get("act", rj.get("config", {}).get("act_mode", "bitanh"))),
                trace_mode=str(rj.get("trace", rj.get("config", {}).get("trace_mode", "state"))),
                plast_mode=str(rj.get("plast", rj.get("plast_mode", "hand"))),
                readout_mode=str(rj.get("config", {}).get("readout", "direct_muscle")),
                port_mode=str(rj.get("config", {}).get("port_mode", "typed")),
                allowed_types=tuple(int(t) for t in rj.get("config", {}).get("allowed_types", (0, 1))),
                filter_tags=(spec.version_id,),
                wire_mode=str(rj.get("wire", rj.get("config", {}).get("wire_mode", "static"))),
            )

        # Normalize evaluation metrics
        ev_block = rj.get(adp._result_eval_key, {})
        lb_row = summary_lb.get(arm, {})
        if spec.world_kind == "pond":
            raw_pm = rj.get("j_life")
            if raw_pm is None:
                raw_pm = _ev_stat(ev_block, "j_life", "mean", _finite(lb_row.get("j_life", 0.0)))
            primary_score = _finite(raw_pm)
            primary_std = _ev_stat(ev_block, "j_life", "std", 0.0)
            wm_dict = rj.get("world_means", {})
            wm_list = wm_dict.get("j_life", []) if isinstance(wm_dict, dict) else []
            min_w = round(min(wm_list), 5) if wm_list else round(primary_score, 5)
            max_w = round(max(wm_list), 5) if wm_list else round(primary_score, 5)
            fail_frac = round(sum(1 for x in wm_list if x <= 0.0) / max(1, len(wm_list)), 4) if wm_list else 0.0

            s0_v = round(_ev_stat(ev_block, "s0_score"), 5)
            s1_v = round(_ev_stat(ev_block, "s1_score"), 5)
            s2_v = round(_ev_stat(ev_block, "s2_score"), 5)
            rev_v = round(_ev_stat(ev_block, "revisit_240"), 5)
            fog_v = round(_ev_stat(ev_block, "fog_score"), 5)
            submetrics = {
                "j_life": round(primary_score, 5),
                "s0": s0_v,
                "s1": s1_v,
                "s2": s2_v,
                "min_season": round(_ev_stat(ev_block, "min_season"), 5),
                "revisit_240": rev_v,
                "clear_score": round(_ev_stat(ev_block, "clear_score"), 5),
                "fog_score": fog_v,
                "selectivity": round(_ev_stat(ev_block, "selectivity"), 5),
                "patches_depleted": round(_ev_stat(ev_block, "patches_depleted"), 5),
                "mean_speed": round(_ev_stat(ev_block, "mean_speed"), 5),
                "wall_frac": round(_ev_stat(ev_block, "wall_frac"), 5),
                "eff_mean": round(_ev_stat(ev_block, "eff_mean"), 5),
            }
            ms_evals = rj.get("milestone_evals")
            if isinstance(ms_evals, dict) and isinstance(ms_evals.get("1280"), dict):
                j1280 = _opt_float(ms_evals["1280"], "j_life", 5)
                if j1280 is not None:
                    submetrics["j_life_1280"] = j1280
            stages = [s0_v, s1_v, s2_v]
            aux_primary = rev_v
            aux_secondary = fog_v
        else:
            primary_score = _ev_stat(
                ev_block,
                spec.primary_metric_key,
                "mean",
                _finite(lb_row.get(adp._summary_eval_key, 0.0)),
            )
            primary_std = _ev_stat(ev_block, spec.primary_metric_key, "std", 0.0)
            ev12 = rj.get("eval_1200", {})
            ep0 = round(_ev_stat(ev_block, "ep0_mix_acc", "mean", primary_score), 5)
            ep1 = round(_ev_stat(ev_block, "ep1_mix_acc", "mean", primary_score), 5)
            ep2 = round(_ev_stat(ev_block, "ep2_mix_acc", "mean", primary_score), 5)
            min_w = round(_ev_stat(ev_block, "mix_exam_min_ep_acc", "mean", primary_score), 5)
            max_w = round(max(ep0, ep1, ep2), 5)
            fail_frac = 0.0
            mix_1200_v = round(_ev_stat(ev12, "mix_exam_acc", "mean", _finite(lb_row.get("mix_1200", 0.0))), 5)
            submetrics = {
                "mix_2400": round(primary_score, 5),
                "mix_1200": mix_1200_v,
                "ep_switch_2400": round(_ev_stat(ev_block, "ep_switch_acc"), 5),
                "min_ep": min_w,
                "overall_return": round(_ev_stat(ev_block, "overall_return"), 5),
                "ep0": ep0,
                "ep1": ep1,
                "ep2": ep2,
            }
            stages = [ep0, ep1, ep2]
            aux_primary = min_w
            aux_secondary = mix_1200_v

        # Live diagnostics & anatomy (never fake missing fields as 0)
        ls = rj.get("live_stats") or rj.get("live_diagnostics") or lb_row.get("live_diag") or {}
        if not isinstance(ls, dict):
            ls = {}
        nf = rj.get("node_frac", [0.0, 0.0])
        if spec.version_id == "v0":
            inh_pct = round(_finite(nf[3] if len(nf) >= 5 else 0.0) * 100.0, 2)
            exc_pct = round(_finite(nf[0] if len(nf) >= 1 else 0.0) * 100.0, 2)
        else:
            inh_pct = round(_finite(nf[1] if len(nf) >= 2 else 0.0) * 100.0, 2)
            exc_pct = round(_finite(nf[0] if len(nf) >= 1 else 0.0) * 100.0, 2)

        s2m_val = _opt_int(rj, "s2m_total_active")
        if s2m_val is None and isinstance(rj.get("active_s2m_node_counts"), (list, tuple)) and len(rj["active_s2m_node_counts"]) > 0:
            s2m_val = int(sum(int(x) for x in rj["active_s2m_node_counts"]))

        mot_dead = _pick_opt_float((ls, rj), "mot_dead_port_frac", 4)
        if mot_dead is None:
            mot_dead = _opt_float(rj, "dead_motor_frac_2400", 4)

        has_live_diag = bool(ls) or ("firing_density" in rj)
        live = {
            "has_live_diag": has_live_diag,
            "alive_frac": _pick_opt_float((ls, rj), "alive_frac", 4),
            "firing_density": _pick_opt_float((ls, rj), "firing_density", 4),
            "always_1_frac": _pick_opt_float((ls, rj), "always_1_frac", 4),
            "sat_frac": _pick_opt_float((ls, rj), "sat_frac", 4),
            "neg_neg_frac": _pick_opt_float((ls, rj), "neg_neg_frac", 4),
            "dw_active_frac": _pick_opt_float((ls, rj), "dw_active_frac", 4),
            "exc_pct": exc_pct,
            "inhib_pct": inh_pct,
            "s2m_total_active": s2m_val,
            "mot_types": list(rj.get("mot_types", [])),
            "glob_types": list(rj.get("glob_types", [])) if "glob_types" in rj else [],
            "mot_dead_port_frac": mot_dead,
            "rewire_cnt": _pick_opt_float((ls, rj), "rewire_cnt", 2),
            "rewire_to_active": _pick_opt_float((ls, rj), "rewire_to_active", 2),
            "rewire_to_active_rate": _pick_opt_float((ls, rj), "rewire_to_active_rate", 4),
            "active_pos": _pick_opt_float((ls, rj), "active_pos", 4),
            "silent_zero": _pick_opt_float((ls, rj), "silent_zero", 4),
            "final_active_pos": _pick_opt_float((ls, rj), "final_active_pos", 4),
            "final_silent_zero": _pick_opt_float((ls, rj), "final_silent_zero", 4),
        }

        # Gen log curves & evolutionary trend audit
        tlog = rj.get("train_log", {})
        gen_log = tlog.get("gen_log", [])
        dyn_trace = tlog.get("dyn_dev_trace", [])
        gens, series = _extract_gen_series(gen_log, dyn_trace)
        for sk in series:
            if sk not in seen_curve_set:
                seen_curve_set.add(sk)
                seen_curve_keys.append(sk)

        trend_audit = analyze_evolution_trends(
            gens,
            series,
            arm_spec=arm_spec,
            spec=spec,
            primary_score=primary_score,
            final_inhib_frac=(inh_pct / 100.0),
            final_exc_frac=(exc_pct / 100.0),
        )

        # Adult W(t) lifecycle (V3 / PondWorld)
        adult_segs = rj.get("adult_convergence", [])
        adult_summary = _classify_adult_regime(adult_segs)

        # Causal ablations
        raw_abl = rj.get(adp._result_ablation_key, {})
        ablations: dict[str, dict[str, float]] = {}
        for ak, av in raw_abl.items():
            if not isinstance(av, dict):
                continue
            if ak not in seen_abl_set:
                seen_abl_set.add(ak)
                seen_abl_keys.append(ak)
            ablations[ak] = {
                "score": round(_finite(av.get(adp._ablation_score_key, 0.0)), 5),
                "delta": round(_finite(av.get("delta", 0.0)), 5),
                "p_exact": float(av.get("p_exact", 1.0)),
            }

        # f_plast / 2D-GRU / 4-GLU audit (V3 from JSON; V2 on-the-fly; V4 from gru2d_audit; V5 from glu4_audit)
        f_plast = rj.get("f_plast_audit")
        if f_plast is None and arm_spec.plast_mode == "mlp" and "raw_genome" in rj:
            f_plast = compute_v2_fplast_audit(rj["raw_genome"])
        elif f_plast is None and isinstance(rj.get("glu4_audit"), dict):
            g4_aud = rj["glu4_audit"]
            dom_type = "inhib" if inh_pct > exc_pct else "exc"
            ana_aud = g4_aud
            if "per_type_analytical" not in g4_aud and "raw_genome" in rj:
                ana_aud = m5.compute_v5_glu4_audit(
                    torch.as_tensor(rj["raw_genome"], dtype=torch.float32),
                    pond_batch=None,
                    dominant_type=dom_type,
                )
            raw_pta = ana_aud.get("per_type_analytical")
            per_type_summary = None
            if isinstance(raw_pta, dict):
                per_type_summary = {}
                for tk in ("exc", "inhib"):
                    t_blk = raw_pta.get(tk)
                    if isinstance(t_blk, dict):
                        per_type_summary[tk] = {
                            "quadrant_three_factor_score": t_blk.get("quadrant_three_factor_score"),
                            "quadrant_three_factor_score_op_mean": t_blk.get("quadrant_three_factor_score_op_mean"),
                            "e_channel_hebb_corr": t_blk.get("e_channel_hebb_corr"),
                            "reset_at_modulator": t_blk.get("reset_at_modulator"),
                        }
            f_plast = {
                "plast_mode": "glu4",
                "has_fplast": False,
                "dominant_type": ana_aud.get("dominant_type", dom_type),
                "glu4_norm": g4_aud.get("glu4_norm"),
                "glu4_exc_norm": g4_aud.get("glu4_exc_norm"),
                "glu4_inhib_norm": g4_aud.get("glu4_inhib_norm"),
                "film_norm": g4_aud.get("film_norm"),
                "type5_params": ana_aud.get("type5_params") or g4_aud.get("type5_params"),
                "quadrant_three_factor_score": ana_aud.get("quadrant_three_factor_score"),
                "quadrant_three_factor_score_op_mean": ana_aud.get("quadrant_three_factor_score_op_mean"),
                "e_channel_hebb_corr": ana_aud.get("e_channel_hebb_corr"),
                "reset_at_modulator": ana_aud.get("reset_at_modulator"),
                "per_type_summary": per_type_summary,
                "rollout_gate_quantiles": g4_aud.get("rollout_gate_quantiles"),
                "developed_type5_means": g4_aud.get("developed_type5_means"),
                "rewire_live_summary": g4_aud.get("rewire_live_summary"),
            }
        elif f_plast is None and isinstance(rj.get("gru2d_audit"), dict):
            ga_aud = rj["gru2d_audit"]
            dom_type = "inhib" if inh_pct > exc_pct else "exc"
            ana_aud = ga_aud
            if "per_type_analytical" not in ga_aud and "raw_genome" in rj:
                ana_aud = m4.compute_v4_gru2d_audit(
                    torch.as_tensor(rj["raw_genome"], dtype=torch.float32),
                    pond_batch=None,
                    dominant_type=dom_type,
                )
            raw_pta = ana_aud.get("per_type_analytical")
            per_type_summary = None
            if isinstance(raw_pta, dict):
                per_type_summary = {}
                for tk in ("exc", "inhib"):
                    t_blk = raw_pta.get(tk)
                    if isinstance(t_blk, dict):
                        per_type_summary[tk] = {
                            "quadrant_three_factor_score": t_blk.get("quadrant_three_factor_score"),
                            "quadrant_three_factor_score_op_mean": t_blk.get("quadrant_three_factor_score_op_mean"),
                            "e_channel_hebb_corr": t_blk.get("e_channel_hebb_corr"),
                            "reset_at_reward": t_blk.get("reset_at_reward"),
                        }
            f_plast = {
                "plast_mode": "gru2d",
                "has_fplast": False,
                "dominant_type": ana_aud.get("dominant_type", dom_type),
                "gru_norm": ga_aud.get("gru_norm"),
                "type5_params": ana_aud.get("type5_params") or ga_aud.get("type5_params"),
                "quadrant_three_factor_score": ana_aud.get("quadrant_three_factor_score"),
                "quadrant_three_factor_score_op_mean": ana_aud.get("quadrant_three_factor_score_op_mean"),
                "e_channel_hebb_corr": ana_aud.get("e_channel_hebb_corr"),
                "reset_at_reward": ana_aud.get("reset_at_reward"),
                "per_type_summary": per_type_summary,
                "rollout_gate_quantiles": ga_aud.get("rollout_gate_quantiles"),
                "developed_type5_means": ga_aud.get("developed_type5_means"),
            }
        elif f_plast is None:
            f_plast = {"plast_mode": arm_spec.plast_mode, "has_fplast": False}

        # Extra exams (file or summary fallback)
        ex_key = f"{arm}_s{seed}"
        ex_file = rdir / f"{ex_key}_extra_exams.json"
        if ex_file.is_file():
            extra_exams = json.loads(ex_file.read_text(encoding="utf-8"))
        else:
            extra_exams = summary_extras.get(ex_key)
        extra_summary = _build_extra_summary(
            extra_exams,
            score_format=spec.score_format,
            world_kind=spec.world_kind,
        )

        # Trajectories & PondWorld kinematics (V3+)
        kinematics: dict[str, Any] | None = None
        traj_compact: dict[str, Any] | None = None
        traj_file = rdir / f"{arm}_s{seed}_traj.json"
        if traj_file.is_file() and (include_trajectories or spec.world_kind == "pond"):
            tr_raw = json.loads(traj_file.read_text(encoding="utf-8"))
            kinematics, traj_c = compute_pond_kinematics_and_compact_traj(
                tr_raw, stride_downsample=traj_stride_downsample
            )
            if include_trajectories:
                traj_compact = traj_c

        # Uniform display_metrics & config_chips across all versions
        chips: list[str] = [f"{arm_spec.genome_dim}D"]
        if spec.world_kind == "pond":
            chips.append(arm_spec.body_mode)
        chips.extend([arm_spec.act_mode, arm_spec.trace_mode, arm_spec.plast_mode])
        if has_multi_wire:
            chips.append(arm_spec.wire_mode)
        if has_multi_types and spec.world_kind != "pond":
            chips.append(f"{len(arm_spec.allowed_types)}type")
        if has_multi_readout or arm_spec.readout_mode not in ("direct_muscle", "ro4_direct"):
            chips.append(arm_spec.readout_mode)
        if has_multi_port or arm_spec.port_mode != "typed":
            chips.append(arm_spec.port_mode)

        pmax_series = series.get("pop_abs_max") or []
        final_pmax = round(float(pmax_series[-1]), 3) if pmax_series else None

        display_metrics = {
            "config_chips": chips,
            "stages": stages,
            "aux_primary": aux_primary,
            "aux_secondary": aux_secondary,
            "final_pmax": final_pmax,
        }

        tags = set(arm_spec.filter_tags)
        tags.add(f"status_{trend_audit['status']}")
        if adult_summary["regime"] != "none":
            tags.add(f"adult_{adult_summary['regime']}")

        arm_records.append(
            {
                "arm": arm,
                "version": spec.version_id,
                "seed": seed,
                "short_label": arm_spec.short_label,
                "body": arm_spec.body_mode,
                "act": arm_spec.act_mode,
                "trace": arm_spec.trace_mode,
                "wire": arm_spec.wire_mode,
                "plast": arm_spec.plast_mode,
                "readout": arm_spec.readout_mode,
                "port_mode": arm_spec.port_mode,
                "genome_dim": arm_spec.genome_dim,
                "filter_tags": sorted(tags),
                "primary_score": round(primary_score, 5),
                "primary_std": round(primary_std, 5),
                "primary_min_world": min_w,
                "primary_max_world": max_w,
                "fail_world_frac": fail_frac,
                "submetrics": submetrics,
                "display_metrics": display_metrics,
                "live": live,
                "trend_audit": trend_audit,
                "adult_summary": adult_summary,
                "adult_convergence": adult_segs,
                "ablations": ablations,
                "f_plast": f_plast,
                "broadcast_audit": rj.get("broadcast_audit"),
                "nuclei_audit": rj.get("nuclei_audit"),
                "extra_exams": extra_exams,
                "extra_summary": extra_summary,
                "kinematics": kinematics,
                "curves": {"gens": gens, "series": series},
                "traj_compact": traj_compact,
            }
        )

    arm_records.sort(key=lambda x: x["primary_score"], reverse=True)
    for idx, rec in enumerate(arm_records, 1):
        rec["rank"] = idx

    # Order curve metrics cleanly with evo -> param -> anatomy -> fplast
    cat_order = {"evo": 0, "param": 1, "anatomy": 2, "fplast": 3}
    curve_catalog = []
    for k in seen_curve_keys:
        lbl, cat = _CURVE_META.get(k, (k, "param"))
        curve_catalog.append({"key": k, "label": lbl, "category": cat})
    curve_catalog.sort(key=lambda c: (cat_order.get(c["category"], 9), seen_curve_keys.index(c["key"])))

    ablation_catalog = [
        {"key": k, "label": _ABLATION_LABELS.get(k, k)}
        for k in seen_abl_keys
    ]

    scores_sorted = sorted(r["primary_score"] for r in arm_records)
    n_arms = len(scores_sorted)
    median_sc = (
        0.5 * (scores_sorted[n_arms // 2 - 1] + scores_sorted[n_arms // 2])
        if n_arms > 0 and n_arms % 2 == 0
        else (scores_sorted[n_arms // 2] if n_arms > 0 else 0.0)
    )
    status_counts: dict[str, int] = {}
    regime_counts: dict[str, int] = {}
    for r in arm_records:
        st = r["trend_audit"]["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        rg = r["adult_summary"]["regime"]
        if rg != "none":
            regime_counts[rg] = regime_counts.get(rg, 0) + 1

    def _pass_cnt(ab_key: str) -> int:
        return sum(
            1
            for r in arm_records
            if (ab_key in r["ablations"])
            and float(r["ablations"][ab_key].get("delta", 0.0)) < 0.0
            and float(r["ablations"][ab_key].get("p_exact", 1.0)) < 0.05
        )

    causal_counts = {
        "no_plast_pass": _pass_cnt("no_plast"),
        "shuf_rew_pass": _pass_cnt("shuf_rew") if "shuf_rew" in seen_abl_set else _pass_cnt("shuf_intero"),
        "omit_ctx_pass": _pass_cnt("omit_ctx"),
    }

    return {
        "spec": {
            "version_id": spec.version_id,
            "display_name": spec.display_name,
            "subtitle": spec.subtitle,
            "world_family": spec.world_family,
            "world_kind": spec.world_kind,
            "stage_labels": list(spec.stage_labels),
            "aux_metric_label": spec.aux_metric_label,
            "ablation_heat_scale": spec.ablation_heat_scale,
            "primary_metric_key": spec.primary_metric_key,
            "primary_metric_label": spec.primary_metric_label,
            "score_format": spec.score_format,
            "random_baseline": spec.random_baseline,
            "evo_score_baseline": spec.evo_score_baseline,
            "default_evo_gens": spec.default_evo_gens,
            "default_runs_relpath": spec.default_runs_relpath,
            "doc_relpath": spec.doc_relpath,
            "cell_types": list(spec.cell_types),
            "has_microticks": spec.has_microticks,
            "has_fplast": spec.has_fplast,
            "has_adult_convergence": spec.has_adult_convergence,
            "has_trajectories": spec.has_trajectories,
            "dim_summary": spec.dim_summary,
            "hardware_summary": spec.hardware_summary,
        },
        "overview": {
            "n_arms": n_arms,
            "best_arm": arm_records[0]["arm"] if arm_records else "",
            "best_score": arm_records[0]["primary_score"] if arm_records else 0.0,
            "mean_score": round(sum(scores_sorted) / max(1, n_arms), 5),
            "median_score": round(median_sc, 5),
            "status_counts": status_counts,
            "adult_regime_counts": regime_counts,
            "causal_counts": causal_counts,
        },
        "curve_catalog": curve_catalog,
        "ablation_catalog": ablation_catalog,
        "factorial": _compute_factorial_effects(arm_records, spec.version_id, world_kind=spec.world_kind),
        "stage0_preflight": {
            "status": summary_json.get("stage0_preflight", {}).get("status", "unknown"),
            "gpu": summary_json.get("stage0_preflight", {}).get("gpu", ""),
        },
        "arms": arm_records,
    }


def load_all_versions(
    *,
    versions: Sequence[str] | None = None,
    extra_runs: dict[str, Path | str] | None = None,
    repo_root: Path | str | None = None,
    include_trajectories: bool = True,
    traj_stride_downsample: int = 3,
) -> dict[str, Any]:
    """Load and bundle multiple `06-celltype-graph` versions into one unified payload."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    req_versions = list(versions) if versions is not None else list(list_versions())
    overrides = extra_runs or {}
    loaded: dict[str, Any] = {}
    order: list[str] = []
    for vid in req_versions:
        rdir = overrides.get(vid)
        adp = get_version_adapter(vid)
        candidate = Path(rdir) if rdir is not None else (root / adp.spec.default_runs_relpath)
        if (not candidate.is_dir()) or (not any(candidate.glob("*_results.json"))):
            continue
        loaded[vid] = load_version_dataset(
            vid,
            runs_dir=candidate,
            repo_root=root,
            include_trajectories=include_trajectories,
            traj_stride_downsample=traj_stride_downsample,
        )
        order.append(vid)
    return {
        "schema": "celltype_graph_unified_v1",
        "version_order": order,
        "versions": loaded,
    }


def export_frozen_summary(dataset: dict[str, Any], out_path: Path | str) -> Path:
    """Strip heavy per-tick/per-gen curves and write a compact frozen JSON archive."""
    compact_versions: dict[str, Any] = {}
    for vid, vdata in dataset.get("versions", {}).items():
        compact_arms = []
        for arm in vdata.get("arms", []):
            row = {
                k: v
                for k, v in arm.items()
                if k not in ("curves", "traj_compact", "adult_convergence")
            }
            compact_arms.append(row)
        compact_versions[vid] = {
            "spec": vdata["spec"],
            "overview": vdata["overview"],
            "factorial": vdata["factorial"],
            "stage0_preflight": vdata["stage0_preflight"],
            "arms": compact_arms,
        }
    payload = {
        "schema": "celltype_graph_unified_frozen_summary_v1",
        "version_order": list(dataset.get("version_order", [])),
        "versions": compact_versions,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    p.write_bytes(text.encode("utf-8"))
    return p


# ---------------------------------------------------------------------------
# Unified CLI Entrypoint
# ---------------------------------------------------------------------------

def _fmt_score(val: float, score_format: str) -> str:
    return f"{val * 100.0:6.2f}%" if score_format == "pct" else f"{val:+.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="celltype_interface",
        description="Unified interface, archive auditor, G4 launcher, and curve dashboard CLI for 06-celltype-graph (V0-V5).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List registered versions and arms")
    p_list.add_argument("--version", default="all", help="all | v0 | v1 | v2 | v3 | v4 | v5")

    p_insp = sub.add_parser("inspect", help="Inspect leaderboard, convergence trends, and adult regimes from disk")
    p_insp.add_argument("--version", default="v3", help="v0 | v1 | v2 | v3 | v4 | v5")
    p_insp.add_argument("--runs-dir", default=None, help="Override runs directory path")
    p_insp.add_argument("--arm", default=None, help="Show detailed report for one specific arm")

    p_g4 = sub.add_parser("g4", help="Dispatch to version-specific celltype_v*_g4 runner")
    p_g4.add_argument("--version", required=True, help="v0 | v1 | v2 | v3 | v4 | v5")
    p_g4.add_argument("g4_args", nargs=argparse.REMAINDER, help="Arguments passed after --")

    p_dash = sub.add_parser("dashboard", help="Build unified offline interactive HTML dashboard")
    p_dash.add_argument("--versions", default="all", help="Comma-separated versions or 'all'")
    p_dash.add_argument(
        "--out",
        default="docs/evidence/celltype-graph-v5/celltype_dashboard.html",
        help="Output HTML file path",
    )
    p_dash.add_argument(
        "--summary-out",
        default=None,
        help="Optional output path for frozen unified JSON summary",
    )

    args = parser.parse_args(argv)

    if args.cmd == "list":
        ver_filter = None if args.version == "all" else [args.version]
        vids = ver_filter or list(list_versions())
        for vid in vids:
            adp = get_version_adapter(vid)
            arms = list_arms(vid)
            dims = sorted({a.genome_dim for a in arms})
            print(f"[{vid}] {adp.spec.display_name} | arms={len(arms)} | dims={dims} | metric={adp.spec.primary_metric_label}")
            for a in arms:
                print(
                    f"   - {a.arm_id:28s} dim={a.genome_dim:3d} body={a.body_mode:6s} "
                    f"act={a.act_mode:7s} trace={a.trace_mode:5s} wire={a.wire_mode:6s} plast={a.plast_mode:4s}"
                )
        return 0

    if args.cmd == "inspect":
        adp = get_version_adapter(args.version)
        rdir_chk = Path(args.runs_dir) if args.runs_dir is not None else (REPO_ROOT / adp.spec.default_runs_relpath)
        if args.runs_dir is None and ((not rdir_chk.is_dir()) or (not any(rdir_chk.glob("*_results.json")))):
            arms_v = list_arms(adp.spec.version_id)
            print(f"=== {adp.spec.display_name} ({len(arms_v)} arms configured; 0 evaluated runs on disk yet) ===")
            print(f"Default runs dir: {rdir_chk}")
            pf_p = rdir_chk / "stage0_preflight.json"
            if pf_p.is_file():
                try:
                    pf_j = json.loads(pf_p.read_text(encoding="utf-8"))
                    print(f"Stage 0 preflight: status={pf_j.get('status')} gpu={pf_j.get('gpu')}")
                except Exception:
                    pass
            for a in arms_v:
                if args.arm and a.arm_id != args.arm:
                    continue
                print(
                    f"   - {a.arm_id:28s} dim={a.genome_dim:3d} body={a.body_mode:6s} "
                    f"act={a.act_mode:7s} wire={a.wire_mode:6s} plast={a.plast_mode:4s}"
                )
            return 0
        ds = load_version_dataset(
            args.version,
            runs_dir=args.runs_dir,
            include_trajectories=False,
        )
        spec = ds["spec"]
        sf = spec["score_format"]
        print(f"=== {spec['display_name']} ({ds['overview']['n_arms']} arms) ===")
        print(f"Status counts: {ds['overview']['status_counts']} | Adult regimes: {ds['overview']['adult_regime_counts']}")
        for rec in ds["arms"]:
            if args.arm and rec["arm"] != args.arm:
                continue
            ta = rec["trend_audit"]
            ad = rec["adult_summary"]
            drifts = ", ".join(f"{d['param']}(ρ={d['spearman_rho']:+.2f})" for d in ta["top_drifting_params"][:2])
            print(
                f"#{rec['rank']:02d} {rec['arm']:28s} {_fmt_score(rec['primary_score'], sf)} "
                f"[{ta['status_label']:10s} dEl={ta['elite_delta']:+.4f} ρ={ta['elite_rho']:+.2f}] "
                + (f"[W:{ad['label']} wM={ad['w_mid_max']:.2g} dw={ad['dw_ratio']:.2f}] " if ad["regime"] != "none" else "")
                + (f"drift: {drifts}" if drifts else "")
            )
            if args.arm:
                print("  submetrics:", rec["submetrics"])
                print("  live:", rec["live"])
                print("  ablations:", {k: (v["score"], v["delta"], v["p_exact"]) for k, v in rec["ablations"].items()})
                if rec["f_plast"].get("has_fplast"):
                    print("  f_plast:", rec["f_plast"])
                if rec["kinematics"]:
                    print("  kinematics:", rec["kinematics"])
        return 0

    if args.cmd == "g4":
        fwd = list(args.g4_args)
        if fwd and fwd[0] == "--":
            fwd = fwd[1:]
        return dispatch_g4_cli(args.version, fwd)

    if args.cmd == "dashboard":
        from experiments.celltype_graph import celltype_dashboard

        dash_argv = ["--versions", str(args.versions), "--out", str(args.out)]
        if args.summary_out:
            dash_argv.extend(["--summary-out", str(args.summary_out)])
        return int(celltype_dashboard.main(dash_argv))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
