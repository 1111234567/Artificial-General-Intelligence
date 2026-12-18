"""Universal version registry, dual-source data loader, orthogonal normalizer, and convergence auditor
for the modular `experiments.evo.dashboard` suite (`V0`, `V1`, `V2`, `V3`, `V4`, `V5`, `V5.1`, `V5.2`, `V6`, `V6.1`, and `data/evo/*`).

Design goals:
- Full parity with the canonical 82-arm `V0–V5` baseline suite across all versions:
  exact de-neutralized Spearman rank trend auditing (with symmetric Exc/Inhib extinction filtering),
  12-segment adult $W(t)$ / $e(t)$ / rewire regime classification (`healthy` / `explosion` / `early_freeze`),
  `f_plast` / `gru2d` / `glu4` + broadcast/nuclei decoding, and 2D PondWorld kinematics.
- Seamless dual-source loading:
  1) Prefer on-disk runs (`data/celltype-graph/v{0..5,51}_g4_runs` and custom `data/evo/*` run dirs);
  2) Automatically fall back to frozen `docs/evidence/celltype-graph-v5/celltype_v0_v5_unified_summary.json`
     when any `v0..v5` runs directory is absent.
- Orthogonal metadata & three-domain split on every arm record:
  explicit `brain_id`, `world_id`, `op_id`, `version_id` alongside normalized
  `brain_data`, `ops_data`, and `world_data` sub-blocks (while retaining all legacy fields).
- Full `V5.1` compatibility (`ga_natural` 5-D heritable meta-genes, Weibull senescence logs,
  dual-nutrient homeostasis `S1/S2/bloat/need_switches`, `delta_j_life` & `p_holm` ablations),
  degrading gracefully to the 82-arm `V0–V5` dataset when V5.1 training/eval runs are not yet present.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.evo.io_utils import _atomic_write_json, _json_sanitize, _resolve_repo_root


REPO_ROOT: Path = _resolve_repo_root(marker="experiments/evo/dashboard/interface.py")
DATA_ROOT: Path = REPO_ROOT / "data" / "celltype-graph"
EVO_DATA_ROOT: Path = REPO_ROOT / "data" / "evo"
FROZEN_SUMMARY_PATH: Path = (
    REPO_ROOT / "docs" / "evidence" / "celltype-graph-v5" / "celltype_v0_v5_unified_summary.json"
)


def _lazy_import(mod_name: str) -> Any:
    import importlib

    return importlib.import_module(mod_name)


# Lazy model accessors so data loading works cleanly even in minimal environments
_MODEL_MODULES: dict[str, Any] = {}


def _get_model_module(key: str) -> Any:
    if key in _MODEL_MODULES:
        return _MODEL_MODULES[key]
    mapping = {
        "m0": "experiments.evo.brains.celltype_v0",
        "m1": "experiments.evo.brains.celltype_v1",
        "m2": "experiments.evo.brains.celltype_v2",
        "m3": "experiments.evo.brains.celltype_v3",
        "m4": "experiments.evo.brains.celltype_v4",
        "m5": "experiments.evo.brains.celltype_v5",
        "m51": "experiments.evo.brains.celltype_v5",
        "m52": "experiments.evo.brains.celltype_v5",
        "m6": "experiments.evo.brains.celltype_v6",
        "m61": "experiments.evo.brains.celltype_v61",
        "g0": "experiments.evo.runner",
        "g1": "experiments.evo.runner",
        "g2": "experiments.evo.runner",
        "g3": "experiments.evo.runner",
        "g4": "experiments.evo.runner",
        "g5": "experiments.evo.runner",
        "g51": "experiments.evo.runner",
        "g52": "experiments.evo.runner",
        "g6": "experiments.evo.runner",
        "g61": "experiments.evo.runner",
    }
    mod = _lazy_import(mapping[key])
    _MODEL_MODULES[key] = mod
    return mod


_RUNNER_PRESET_CMDS: frozenset[str] = frozenset(
    {"inspect", "preflight", "pack", "run", "train", "eval", "extra", "summary"}
)
_RUNNER_NO_PRESET_CMDS: frozenset[str] = frozenset({"list", "dashboard"})


def _build_runner_argv(
    version_id: str,
    argv: Sequence[str] | None = None,
    *,
    runner_mod: Any | None = None,
) -> list[str]:
    """Normalize legacy `--mode` or subcommand args and inject `--preset <version_id>`."""
    import sys

    rmod = runner_mod if runner_mod is not None else _get_model_module("g0")
    raw = list(sys.argv[1:] if argv is None else argv)
    norm_fn = getattr(rmod, "_normalize_legacy_mode_argv", None)
    norm = list(norm_fn(raw)) if callable(norm_fn) else list(raw)

    all_cmds = _RUNNER_PRESET_CMDS | _RUNNER_NO_PRESET_CMDS
    if norm and norm[0] not in all_cmds:
        if norm[0] == "--preset" and len(norm) >= 3 and norm[2] in all_cmds:
            norm = [norm[2], "--preset", norm[1], *norm[3:]]
        elif norm[0].startswith("--preset=") and len(norm) >= 2 and norm[1] in all_cmds:
            norm = [norm[1], norm[0], *norm[2:]]

    if norm and norm[0] in _RUNNER_PRESET_CMDS:
        has_preset = any(tok == "--preset" or tok.startswith("--preset=") for tok in norm[1:])
        if has_preset:
            return norm
        return [norm[0], "--preset", version_id, *norm[1:]]

    return norm


def _dispatch_runner_cli(version_id: str, g_key: str, argv: list[str] | None = None) -> int:
    """Invoke `experiments.evo.runner.main` with `--preset <version_id>` injected."""
    runner_mod = _get_model_module(g_key)
    fwd_argv = _build_runner_argv(version_id, argv, runner_mod=runner_mod)
    return int(runner_mod.main(fwd_argv) or 0)


_BOOKKEEPING_GEN_KEYS: frozenset[str] = frozenset(
    {
        "gen",
        "sec_per_gen",
        "elapsed_sec",
        "mean_score",
        "pop_mean",
        "best_dyn_dev",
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
        "mean_age",
        "max_age",
        "mortality_cnt",
        "child_win_cnt",
        "beat_cnt",
        "k0_frac",
        "med_mut_k",
        "max_mut_k",
        "nuc_ent",
        "meta_l_geo",
        "meta_l_gen",
        "meta_p_mut",
        "meta_sigma_mut",
        "meta_nu_tail",
        "meta_std_l_geo",
        "meta_std_l_gen",
        "meta_std_p_mut",
        "meta_std_sigma_mut",
        "meta_std_nu_tail",
    }
)

_CURVE_META: dict[str, tuple[str, str]] = {
    # Evolutionary fitness & population health
    "elite_ema": ("精英验证分 elite_ema", "evo"),
    "mean_score": ("种群均分 mean_score", "evo"),
    "pop_mean": ("种群均分 pop_mean", "evo"),
    "best_cur": ("单代最高 best_cur", "evo"),
    "best_dyn_dev": ("历史最佳验证分 best_dyn_dev", "evo"),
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
    "mean_age": ("种群平均年龄 mean_age", "evo"),
    "max_age": ("种群最大年龄 max_age", "evo"),
    "mortality_cnt": ("每代衰老死亡数 mortality_cnt", "evo"),
    "child_win_cnt": ("每代子代胜出数 child_win_cnt", "evo"),
    "beat_cnt": ("每代邻域优胜次数 beat_cnt", "evo"),
    "k0_frac": ("零步长交叉占比 k0_frac", "evo"),
    "med_mut_k": ("变异块数中位数 med_mut_k", "evo"),
    "max_mut_k": ("最大变异块数 max_mut_k", "evo"),
    # ga_natural 5-D heritable distribution meta-genes
    "meta_l_geo": ("元基因 空间交配带宽 l_geo", "meta"),
    "meta_l_gen": ("元基因 遗传隔离尺度 l_gen", "meta"),
    "meta_p_mut": ("元基因 逐位点变异率 p_mut", "meta"),
    "meta_sigma_mut": ("元基因 变异幅度 sigma_mut", "meta"),
    "meta_nu_tail": ("元基因 Student-t 自由度 nu_tail", "meta"),
    "meta_std_l_geo": ("元基因分散度 std(l_geo)", "meta"),
    "meta_std_l_gen": ("元基因分散度 std(l_gen)", "meta"),
    "meta_std_p_mut": ("元基因分散度 std(p_mut)", "meta"),
    "meta_std_sigma_mut": ("元基因分散度 std(sigma_mut)", "meta"),
    "meta_std_nu_tail": ("元基因分散度 std(nu_tail)", "meta"),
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
    "nuc_ent": ("核团配额熵 nuc_ent", "anatomy"),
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
    "omit_body": "OmitBd (零机身内感)",
    "zero_glob": "ZeroG (零全局)",
    "zero_loc": "ZeroLoc (零局域)",
    "zero_hidden_regions": "ZeroHid (去隐核团)",
    "zero_semi": "ZeroS (零核团)",
    "no_rewire": "NoRew (禁重连)",
    "no_plast": "NoPl (关可塑)",
    "shuf_rew": "ShufR (洗牌奖)",
    "omit_sens": "OmitS (零感官)",
    "omit_ctx": "OmitC (零语境/饥渴)",
    "omit_satiety": "OmitSat (零饱食内感)",
    "omit_shadow": "OmitShd (去阴影)",
    "omit_cue1": "OmitQ1 (零线索1)",
    "no_fog": "NoFog (无浓雾)",
    "zero_h_fog": "ZeroH (入雾清h)",
    "zero_h_mid": "ZeroH600 (中层定期清h)",
    "freeze_mid_plast": "FrzM (冻中层)",
    "euclid_topo": "Euc (纯欧氏)",
    "ablate_inhib": "AblI (去抑制)",
    "ablate_mul": "AblMul (去Mul)",
    "ablate_gate": "AblGate (去Gate)",
    "ablate_mod": "AblMod (去Mod)",
    "tax_neg005": "Tax-0.05 (代谢税)",
}

BRAIN_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "no_rewire",
    "zero_glob",
    "zero_loc",
    "zero_hidden_regions",
    "zero_semi",
    "ablate_inhib",
    "ablate_mul",
    "ablate_gate",
    "ablate_mod",
    "euclid_topo",
    "tax_neg005",
)

WORLD_ABLATION_KEYS: tuple[str, ...] = (
    "omit_sens",
    "omit_ctx",
    "omit_satiety",
    "omit_shadow",
    "omit_cue1",
    "omit_intero",
    "omit_body",
    "shuf_intero",
    "shuf_rew",
    "no_fog",
    "zero_h_fog",
    "zero_h_mid",
)

_DEFAULT_BRAIN_CATALOG: dict[str, dict[str, Any]] = {
    "celltype_v0": {
        "brain_id": "celltype_v0",
        "display_name": "Celltype V0 · 5 类细胞固定器官区 (425D)",
        "family": "celltype_graph",
        "version_tag": "v0",
        "genome_dim": 425,
        "world_kind": "ep3",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "expects_external_r_env": True,
        "supported_worlds": ["ep3_a4", "mirror_a", "mirror_b"],
        "supports_bodies": ["ep3_a4"],
        "supports_canonicalize": False,
        "plast_rule": "hand (4-factor analytical)",
        "description": "4 固定核团 × 5 类细胞 (Drive/Mul/Gate/Inhib/Mod)，Db 微步展开 + 3 种读出对照。",
    },
    "celltype_v1": {
        "brain_id": "celltype_v1",
        "display_name": "Celltype V1 · Dale E/I 分家 + 三路激活 (455D)",
        "family": "celltype_graph",
        "version_tag": "v1",
        "genome_dim": 455,
        "world_kind": "ep3",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "expects_external_r_env": True,
        "supported_worlds": ["ep3_a4"],
        "supports_bodies": ["ep3_a4"],
        "supports_canonicalize": False,
        "plast_rule": "hand (Dale E/I)",
        "description": "严格 Dale 正负权分家、BiTanh/PosTanh/LIF 三路激活与 state/diff 迹对照。",
    },
    "celltype_v2": {
        "brain_id": "celltype_v2",
        "display_name": "Celltype V2 · 全员减法 + 3 类 f_plast (156D/216D)",
        "family": "celltype_graph",
        "version_tag": "v2",
        "genome_dim": 216,
        "world_kind": "ep3",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "expects_external_r_env": True,
        "supported_worlds": ["ep3_a4"],
        "supports_bodies": ["ep3_a4"],
        "supports_canonicalize": False,
        "plast_rule": "hand / 3×20D f_plast MLP",
        "description": "无固定核团 U(0.02,0.98)³、全激活统一 RC 方程，3×20D f_plast 对打手写律。",
    },
    "celltype_v3": {
        "brain_id": "celltype_v3",
        "display_name": "Celltype V3 · 纯真拍池塘 + 共享基底 f_plast (150D/210D)",
        "family": "celltype_graph",
        "version_tag": "v3",
        "genome_dim": 210,
        "world_kind": "pond",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "expects_external_r_env": True,
        "supported_worlds": ["pond_v3"],
        "supports_bodies": ["fish", "jelly"],
        "supports_canonicalize": False,
        "plast_rule": "hand / shared+residual f_plast",
        "description": "Db≡1 无微拍、去运动特权普通神经元、共享基底+残差 f_plast、水母 vs 游鱼。",
    },
    "celltype_v4": {
        "brain_id": "celltype_v4",
        "display_name": "Celltype V4 · 减法收口原味 2D GRU (183D)",
        "family": "celltype_graph",
        "version_tag": "v4",
        "genome_dim": 183,
        "world_kind": "pond",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "expects_external_r_env": True,
        "supported_worlds": ["pond_v3"],
        "supports_bodies": ["fish", "jelly"],
        "supports_canonicalize": False,
        "plast_rule": "34D vanilla 2D GRU (z_e, z_W, r_e, r_W)",
        "description": "去 hand/lam_r/人工乘积，共享 34D 原味 2D GRU + 逐节点 [s_W, b_ze, b_zW]。",
    },
    "celltype_v5": {
        "brain_id": "celltype_v5",
        "display_name": "Celltype V5/V5.1/V5.2 · 412D 4-GLU 解耦与环形重连脑",
        "family": "celltype_graph",
        "version_tag": "v5",
        "genome_dim": 412,
        "world_kind": "pond",
        "n_sens_ports": 20,
        "n_out_ports": 4,
        "expects_external_r_env": False,
        "supported_worlds": ["pond_v5", "pond_homeostat", "pond_satiety"],
        "supports_bodies": ["fish", "jelly"],
        "supports_canonicalize": True,
        "plast_rule": "Dual 105D 4-GLU (f_e, f_W, i_e, i_W) + u_rew + G=4 FiLM",
        "description": "G=4 高斯核团 + 右壁 2×4 (4 肌肉 + g0/g1 全局广播) + 纯非负 w∈[0,1] + 双型 4-GLU + u_rew；V5.1/V5.2 100% 冻结复用。",
    },
    "celltype_v6": {
        "brain_id": "celltype_v6",
        "display_name": "Celltype V6 · 4-Region 异质脉冲脑",
        "family": "celltype_graph",
        "version_tag": "v6",
        "genome_dim": 1633,
        "world_kind": "pond",
        "n_sens_ports": 17,
        "n_out_ports": 2,
        "expects_external_r_env": False,
        "supported_worlds": ["pond_v6"],
        "supports_bodies": ["fish"],
        "supports_canonicalize": False,
        "plast_rule": "4-region E/I celltype plasticity (8x 9D 4-GLU + 1-Gate GRU)",
        "description": "V6 4-Region celltype graph brain with local+global neuromodulation and 1633D dimensionless bounds.",
    },
    "celltype_v61": {
        "brain_id": "celltype_v61",
        "display_name": "Celltype V6.1 · 菱形无跳接 4-Region 纯 LIF 脑",
        "family": "celltype_graph",
        "version_tag": "v61",
        "genome_dim": 1633,
        "world_kind": "pond",
        "n_sens_ports": 17,
        "n_out_ports": 2,
        "expects_external_r_env": False,
        "supported_worlds": ["pond_v61"],
        "supports_bodies": ["fish"],
        "supports_canonicalize": False,
        "plast_rule": "Diamond 4-region E/I plasticity (8x 9D 4-GLU + zeroable max(0,tanh) 1-Gate GRU, K_cand=64, g_theta=-0.7)",
        "description": "V6.1 diamond 4-region pure LIF + zeroable 1-Gate GRU brain with K_cand=64 local wiring and 1633D dimensionless bounds.",
    },
}

_DEFAULT_WORLD_CATALOG: dict[str, dict[str, Any]] = {
    "ep3_a4": {
        "world_id": "ep3_a4",
        "display_name": "ep3_a4 · 三期离散脉冲记忆世界",
        "world_kind": "ep3",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "provides_external_r_env": True,
        "supported_bodies": ["ep3_a4"],
        "horizon_ticks": 2400,
        "has_cuda_snippet": False,
        "port_contract": "16 离散脉冲输入口（线索/语境/外奖） → 4 动作读出口",
        "description": "3 纪元切换离散决策任务（MIX-2400），直接向脑注入外部奖赏信号。",
    },
    "pond_v3": {
        "world_id": "pond_v3",
        "display_name": "PondWorld-V3/V4 · 连续 2D 池塘（外注 r_env）",
        "world_kind": "pond",
        "n_sens_ports": 16,
        "n_out_ports": 4,
        "provides_external_r_env": True,
        "supported_bodies": ["fish", "jelly"],
        "horizon_ticks": 7200,
        "has_cuda_snippet": False,
        "port_contract": "0..3 嗅羽A | 4..7 嗅羽B | 8..11 墙触须 | 12..15 季节/外部奖赏 r_env → 4 肌肉",
        "description": "T=7200 连续 2D 池塘，3 季绑定反转 + 120 拍周期浓雾，向脑提供外部 r_env。",
    },
    "pond_v5": {
        "world_id": "pond_v5",
        "display_name": "PondWorld-V5 · 零外奖内感受池塘",
        "world_kind": "pond",
        "n_sens_ports": 20,
        "n_out_ports": 4,
        "provides_external_r_env": False,
        "supported_bodies": ["fish", "jelly"],
        "horizon_ticks": 7200,
        "has_cuda_snippet": True,
        "port_contract": "0..3 嗅A | 4..7 嗅B | 8..11 墙距 | 12..15 季节语境 | 16..19 原味摄食 [g_food, g_poison]（零外部 r_env）→ 4 肌肉",
        "description": "彻底移除外部 r_env 入脑；Zone 4 仅传原味摄食/中毒感官，120 拍浓雾 + 3 季反转。",
    },
    "pond_homeostat": {
        "world_id": "pond_homeostat",
        "display_name": "PondWorld-V5.1 · 无雾双营养稳态池塘",
        "world_kind": "pond",
        "n_sens_ports": 20,
        "n_out_ports": 4,
        "provides_external_r_env": False,
        "supported_bodies": ["fish"],
        "horizon_ticks": 7200,
        "has_cuda_snippet": True,
        "port_contract": "0..3 嗅A | 4..7 嗅B | 8..11 墙距 | 12..15 饥渴驱力 [d1,d1,d2,d2] | 16..19 缓解/痛苦 [g_relief, g_distress] → 4 肌肉",
        "description": "撤除浓雾 (v_fog≡1.0)，双营养稳态 (S1, S2) + 胀满阈值 S_sat=0.65 毒性 + t=3600 单次绑定反转，c_effort=0.0020。",
    },
    "pond_satiety": {
        "world_id": "pond_satiety",
        "display_name": "PondWorld-V5.2 · 1D 有符号饱食稳态池塘",
        "world_kind": "pond",
        "n_sens_ports": 20,
        "n_out_ports": 4,
        "provides_external_r_env": False,
        "supported_bodies": ["fish"],
        "horizon_ticks": 7200,
        "has_cuda_snippet": True,
        "port_contract": "0..3 嗅A | 4..7 嗅B | 8..11 墙距 | 12..15 连续反转+饱食 [u_flip, s_pos, s_neg, -u_flip] | 16..19 摄食生理信号 [r_plus, r_minus] → 4 肌肉",
        "description": "1D 有符号饱食 s∈[-1,+1]（稳态带宽 |s|<=0.45，过饱/饥饿扣分）+ 对称余弦连续反转 + 20 平衡世界。",
    },
    "pond_v6": {
        "world_id": "pond_v6",
        "display_name": "PondWorld-V6 · 遮蔽阴影池塘",
        "world_kind": "pond",
        "n_sens_ports": 17,
        "n_out_ports": 2,
        "provides_external_r_env": False,
        "supported_bodies": ["fish"],
        "horizon_ticks": 3600,
        "has_cuda_snippet": True,
        "port_contract": "V6 17-port raw sensory -> 2 fish fin motor ports",
        "description": "V6 pond environment with dual-nutrient satiety/shadow occlusion and honest bloat dynamics.",
    },
    "pond_v61": {
        "world_id": "pond_v61",
        "display_name": "PondWorld-V6.1 · 均匀出生守恒腐臭池塘",
        "world_kind": "pond",
        "n_sens_ports": 17,
        "n_out_ports": 2,
        "provides_external_r_env": False,
        "supported_bodies": ["fish"],
        "horizon_ticks": 3600,
        "has_cuda_snippet": True,
        "port_contract": "V6.1 17-port raw sensory -> 2 fish fin motor ports",
        "description": "V6.1 pond environment with uniform [-0.74,0.74]^2 spawn, 0.5*(k4+k5) conserved rotten odor, and 10-controller ladder.",
    },
}

_DEFAULT_OP_CATALOG: dict[str, dict[str, Any]] = {
    "meta4i_v3": {
        "op_id": "meta4i_v3",
        "display_name": "meta4i_v3 · 4 岛迁移 + BLX-0.30 演化外环",
        "category": "island_ga",
        "supports_canonicalize": True,
        "supports_resume": True,
        "default_n_pop": 192,
        "selection": "4 岛锦标赛 + 周期环迁 (migrate_every=10)",
        "variation": "块重组 + BLX-0.30 线性外推交叉 + 停滞自适应步长",
        "description": "V0–V5 历史全量 82 臂统一采用的外环演化算子。",
    },
    "ga_natural": {
        "op_id": "ga_natural",
        "display_name": "ga_natural · 8×24 环面空间自然遗传外环",
        "category": "spatial_natural_ga",
        "supports_canonicalize": True,
        "supports_resume": True,
        "default_n_pop": 192,
        "selection": "K_geo · K_gen · W_fit 双光滑生殖隔离 + Weibull 衰老死亡 (τ=25)",
        "variation": "5 维可遗传对数元基因 + 零外推同源片段交叉 + 局域 Student-t 重尾变异",
        "description": "V5.1 无脑索引先验、100% 相位不变的纯黑盒自然空间进化算子。",
    },
    "ga_spatial": {
        "op_id": "ga_spatial",
        "display_name": "ga_spatial · 4×48 空间年龄替换自然遗传外环",
        "category": "spatial_natural_ga",
        "supports_canonicalize": True,
        "supports_resume": True,
        "default_n_pop": 192,
        "selection": "4×48 网格空间邻域竞争 + 年龄上限老化替换",
        "variation": "同源块交叉 + 局域扰动变异 + 周期精英动态验证",
        "description": "V5.2 PondWorld-V5.2 饱食稳态演化采用的空间年龄替换遗传算子。",
    },
    "textbook_ga": {
        "op_id": "textbook_ga",
        "display_name": "textbook_ga · 标准锦标赛 + SBX 遗传算法",
        "category": "classical_ga",
        "supports_canonicalize": True,
        "supports_resume": False,
        "default_n_pop": 192,
        "selection": "精英保留 + K=3 锦标赛选择",
        "variation": "模拟二进制交叉 SBX (η_c=5) + 高斯扰动变异",
        "description": "经典无分岛教科书 GA 对照算子。",
    },
    "shade_speciated": {
        "op_id": "shade_speciated",
        "display_name": "shade_speciated · 物种化自适应差分进化",
        "category": "adaptive_de",
        "supports_canonicalize": True,
        "supports_resume": False,
        "default_n_pop": 192,
        "selection": "兼容半径动态分物种 + 外部历史归档",
        "variation": "current-to-pbest/1 + Lehmer 均值历史记忆池 (M_F, M_CR)",
        "description": "连续实值高维空间高效自适应差分进化算子。",
    },
    "es_nes": {
        "op_id": "es_nes",
        "display_name": "es_nes · 对偶采样对角自然演化策略",
        "category": "evolution_strategy",
        "supports_canonicalize": False,
        "supports_resume": False,
        "default_n_pop": 192,
        "selection": "反义扰动对 + 中心化秩效用加权",
        "variation": "对角高斯采样 (center ± σ·ε) + Adam 梯度更新",
        "description": "无种群交叉的纯自然梯度演化策略对照算子。",
    },
    "ga_spatial_v6": {
        "op_id": "ga_spatial_v6",
        "display_name": "ga_spatial_v6 · 无量纲空间遗传算子",
        "category": "spatial_natural_ga",
        "supports_canonicalize": False,
        "supports_resume": True,
        "default_n_pop": 384,
        "selection": "6x64 2D spatial torus competition + Weibull age-replacement",
        "variation": "Dimensionless [-1, 1]^dim homologous crossover + power-law heavy-tail mutation",
        "description": "V6 dimensionless [-1, 1]^dim spatial evolutionary outer loop supporting multi-GPU batch sharding.",
    },
    "ga_spatial_v61": {
        "op_id": "ga_spatial_v61",
        "display_name": "ga_spatial_v61 · CRN 多数票无量纲空间遗传算子",
        "category": "spatial_natural_ga",
        "supports_canonicalize": False,
        "supports_resume": True,
        "default_n_pop": 512,
        "selection": "8x64 2D spatial torus + no-exempt Weibull senescence + CRN >=3/4 world majority replacement",
        "variation": "Dimensionless [-1, 1]^dim homologous crossover + scale-invariant p_mut=0.5*D^(-u) binomial Student-t mutation",
        "description": "V6.1 dimensionless [-1, 1]^dim spatial evolutionary outer loop with CRN majority voting and zero champion exemption.",
    },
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
    for prefix in ("v61_", "v52_", "v51_", "v5_", "v4_", "v3_", "v2_", "v1_"):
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
    """Declarative specification for one `06-celltype-graph` / `evo` experiment generation."""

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
    default_brain_id: str = ""
    default_world_id: str = ""
    default_op_id: str = "meta4i_v3"
    eval_milestones: tuple[int, ...] = ()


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
    brain_id: str = ""
    world_id: str = ""
    op_id: str = "meta4i_v3"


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
    m0 = _get_model_module("m0")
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
        default_brain_id="celltype_v0",
        default_world_id="ep3_a4",
        default_op_id="meta4i_v3",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m0.ALL_V10B_ARMS:
        cell_mode, readout, port_mode, allowed = m0.parse_v10b_arm(arm_id)
        tags = tuple(sorted({"v0", cell_mode, readout, port_mode, "ro4" if readout == "ro4_direct" else readout}))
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
            brain_id="celltype_v0",
            world_id="ep3_a4",
            op_id="meta4i_v3",
        )

    def _dev_v0(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m0").develop_v10b_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            readout=arm_spec.readout_mode,
            allowed_types=arm_spec.allowed_types,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m0.ALL_V10B_ARMS),
        _init_genome_fn=lambda _a: _get_model_module("m0").init_v10b_genome(),
        _zero_degen_fn=lambda _a, bg: _get_model_module("m0").make_v10b_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: _get_model_module("m0").decode_v10b_genome(g),
        _develop_fn=_dev_v0,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v0", "g0", argv),
        _summary_eval_key="mix_2400",
        _result_eval_key="eval_2400",
        _result_ablation_key="ablations_2400",
        _ablation_score_key="mix_exam_acc",
    )


def _build_v1_adapter() -> CelltypeVersionAdapter:
    m1 = _get_model_module("m1")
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
        default_brain_id="celltype_v1",
        default_world_id="ep3_a4",
        default_op_id="meta4i_v3",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m1.ALL_V1_ARMS:
        act_mode, trace_mode, port_mode, allowed = m1.parse_v1_arm(arm_id)
        tags = tuple(sorted({"v1", str(act_mode), str(trace_mode), str(port_mode), "ei2" if len(allowed) == 2 else "type5"}))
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
            brain_id="celltype_v1",
            world_id="ep3_a4",
            op_id="meta4i_v3",
        )

    def _dev_v1(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m1").develop_v1_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m1.ALL_V1_ARMS),
        _init_genome_fn=lambda _a: _get_model_module("m1").init_v1_genome(),
        _zero_degen_fn=lambda _a, bg: _get_model_module("m1").make_v1_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: _get_model_module("m1").decode_v1_genome(g),
        _develop_fn=_dev_v1,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v1", "g1", argv),
        _summary_eval_key="mix_2400",
        _result_eval_key="eval_2400",
        _result_ablation_key="ablations_2400",
        _ablation_score_key="mix_exam_acc",
    )


def _build_v2_adapter() -> CelltypeVersionAdapter:
    m2 = _get_model_module("m2")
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
        default_brain_id="celltype_v2",
        default_world_id="ep3_a4",
        default_op_id="meta4i_v3",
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
            brain_id="celltype_v2",
            world_id="ep3_a4",
            op_id="meta4i_v3",
        )

    def _dev_v2(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m2").develop_v2_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m2.ALL_V2_ARMS),
        _init_genome_fn=lambda a: _get_model_module("m2").init_v2_genome(act_mode=a.act_mode, plast_mode=a.plast_mode),
        _zero_degen_fn=lambda a, bg: _get_model_module("m2").make_v2_zero_degenerate_genome(bg, plast_mode=a.plast_mode),
        _decode_fn=lambda _a, g: _get_model_module("m2").decode_v2_genome(g),
        _develop_fn=_dev_v2,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v2", "g2", argv),
        _summary_eval_key="mix_2400",
        _result_eval_key="eval_2400",
        _result_ablation_key="ablations_2400",
        _ablation_score_key="mix_exam_acc",
    )


def _build_v3_adapter() -> CelltypeVersionAdapter:
    m3 = _get_model_module("m3")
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
        default_brain_id="celltype_v3",
        default_world_id="pond_v3",
        default_op_id="meta4i_v3",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m3.ALL_V3_ARMS:
        parsed = m3.parse_v3_arm(arm_id)
        dim = m3.get_v3_dim(parsed.plast_mode)
        tags = tuple(sorted({"v3", parsed.body_mode, parsed.act_mode, parsed.trace_mode, parsed.plast_mode}))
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
            brain_id="celltype_v3",
            world_id="pond_v3",
            op_id="meta4i_v3",
        )

    def _dev_v3(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m3").develop_v3_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m3.ALL_V3_ARMS),
        _init_genome_fn=lambda a: _get_model_module("m3").init_v3_genome(act_mode=a.act_mode, plast_mode=a.plast_mode),
        _zero_degen_fn=lambda a, bg: _get_model_module("m3").make_v3_zero_degenerate_genome(bg, plast_mode=a.plast_mode),
        _decode_fn=lambda _a, g: _get_model_module("m3").decode_v3_genome(g),
        _develop_fn=_dev_v3,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v3", "g3", argv),
        _summary_eval_key="j_life",
        _result_eval_key="eval_7200",
        _result_ablation_key="ablations",
        _ablation_score_key="j_life",
    )


def _build_v4_adapter() -> CelltypeVersionAdapter:
    m4 = _get_model_module("m4")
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
        default_brain_id="celltype_v4",
        default_world_id="pond_v3",
        default_op_id="meta4i_v3",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m4.ALL_V4_ARMS:
        parsed = m4.parse_v4_arm(arm_id)
        tags = tuple(sorted({"v4", parsed.body_mode, parsed.act_mode, parsed.trace_mode, parsed.plast_mode}))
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
            brain_id="celltype_v4",
            world_id="pond_v3",
            op_id="meta4i_v3",
        )

    def _dev_v4(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m4").develop_v4_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            trace_mode=arm_spec.trace_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m4.ALL_V4_ARMS),
        _init_genome_fn=lambda a: _get_model_module("m4").init_v4_genome(act_mode=a.act_mode),
        _zero_degen_fn=lambda _a, bg: _get_model_module("m4").make_zero_degen_v4_genome(bg),
        _decode_fn=lambda _a, g: _get_model_module("m4").decode_v4_genome(g),
        _develop_fn=_dev_v4,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v4", "g4", argv),
        _summary_eval_key="j_life",
        _result_eval_key="eval_7200",
        _result_ablation_key="ablations",
        _ablation_score_key="j_life",
    )


def _build_v5_adapter() -> CelltypeVersionAdapter:
    m5 = _get_model_module("m5")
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
        default_brain_id="celltype_v5",
        default_world_id="pond_v5",
        default_op_id="meta4i_v3",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m5.ALL_V5_ARMS:
        parsed = m5.parse_v5_arm(arm_id)
        tags = tuple(sorted({"v5", parsed.body_mode, parsed.act_mode, parsed.wire_mode, parsed.plast_mode}))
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
            brain_id="celltype_v5",
            world_id="pond_v5",
            op_id="meta4i_v3",
        )

    def _dev_v5(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m5").develop_v5_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            wire_mode=arm_spec.wire_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m5.ALL_V5_ARMS),
        _init_genome_fn=lambda a: _get_model_module("m5").init_v5_genome(act_mode=a.act_mode),
        _zero_degen_fn=lambda _a, bg: _get_model_module("m5").make_v5_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: _get_model_module("m5").decode_v5_genome(g),
        _develop_fn=_dev_v5,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v5", "g5", argv),
        _summary_eval_key="j_life",
        _result_eval_key="eval_7200",
        _result_ablation_key="ablations",
        _ablation_score_key="j_life",
    )


def _build_v51_adapter() -> CelltypeVersionAdapter:
    m51 = _get_model_module("m51")
    spec = CelltypeVersionSpec(
        version_id="v51",
        display_name="V5.1 · 冻结 412D 脑 × PondWorld-V5.1 双营养稳态 × ga_natural (2 臂)",
        subtitle="100% 冻结 V5 412D 脑；世界撤除浓雾改双营养稳态 (S1/S2/胀满毒) + 8×24 环面空间 ga_natural × 5120 代",
        world_family="PondWorld-V5.1 (T=7200, 无雾双营养稳态 + t=3600 单次反转)",
        primary_metric_key="J_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.00031,
        evo_score_baseline=0.0,
        default_evo_gens=int(m51.V51_DEFAULT_EVO_GENS),
        default_runs_relpath="data/celltype-graph/v51_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v51.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("v51_summary.json", "celltype_v51_g4_summary.json"),
        dim_summary="412D",
        hardware_summary="RTX 4060 Ti Stage 0 预检 PASS (32+4 核 0B spill) + 5120 代 2×4090 预算",
        world_kind="pond",
        stage_labels=("S0", "S1", "MinS"),
        aux_metric_label="Rev240 / S_min",
        ablation_heat_scale=0.08,
        default_brain_id="celltype_v5",
        default_world_id="pond_homeostat",
        default_op_id="ga_natural",
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in m51.ALL_V51_ARMS:
        sp = m51.parse_v51_arm(arm_id)
        tags = tuple(sorted({"v51", sp.body_name, sp.act_name, sp.wire_name, sp.plast_name, "ga_natural"}))
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v51",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(m51.V5_DIM),
            body_mode=str(sp.body_name),
            act_mode=str(sp.act_name),
            trace_mode="state",
            plast_mode=str(sp.plast_name),
            readout_mode="wall_2x4",
            port_mode="fixed",
            allowed_types=(0, 1),
            filter_tags=tags,
            wire_mode=str(sp.wire_name),
            brain_id="celltype_v5",
            world_id="pond_homeostat",
            op_id="ga_natural",
        )

    def _dev_v51(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m5").develop_v5_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            wire_mode=arm_spec.wire_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=tuple(m51.ALL_V51_ARMS),
        _init_genome_fn=lambda a: _get_model_module("m5").init_v5_genome(act_mode=a.act_mode),
        _zero_degen_fn=lambda _a, bg: _get_model_module("m5").make_v5_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: _get_model_module("m5").decode_v5_genome(g),
        _develop_fn=_dev_v51,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v51", "g51", argv),
        _summary_eval_key="J_life",
        _result_eval_key="baseline",
        _result_ablation_key="ablations",
        _ablation_score_key="abl_j_life",
    )


def _build_v52_adapter() -> CelltypeVersionAdapter:
    m52 = _get_model_module("m52")
    default_gens = int(getattr(m52, "V52_DEFAULT_EVO_GENS", 5120))
    v52_arms_list = tuple(getattr(m52, "ALL_V52_ARMS", ("v52_fish_postanh_rewire", "v52_fish_lif_rewire")))
    spec = CelltypeVersionSpec(
        version_id="v52",
        display_name="V5.2 · 冻结 412D 脑 × PondWorld-V5.2 饱食稳态 × ga_spatial (2 臂)",
        subtitle="100% 冻结 V5 412D 脑；1D 有符号饱食稳态 [-1,+1] + 对称连续反转 + 4×48 ga_spatial × 5120 代",
        world_family="PondWorld-V5.2 (T=7200, 1D 有符号饱食稳态 + 连续反转)",
        primary_metric_key="J_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.0,
        evo_score_baseline=0.0,
        default_evo_gens=default_gens,
        default_runs_relpath="data/celltype-graph/v52_g4_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v52.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("v52_summary.json", "celltype_v52_g4_summary.json"),
        dim_summary="412D",
        hardware_summary="4×48 ga_spatial × 5120 代 (2×eval milestones: 2560, 5120)",
        world_kind="pond",
        stage_labels=("S0", "S1", "MinEp"),
        aux_metric_label="InBand / Flip240",
        ablation_heat_scale=0.08,
        default_brain_id="celltype_v5",
        default_world_id="pond_satiety",
        default_op_id="ga_spatial",
        eval_milestones=(2560, 5120),
    )
    arms: dict[str, CelltypeArmSpec] = {}
    parse_v52_fn = getattr(m52, "parse_v52_arm", None)
    for arm_id in v52_arms_list:
        if callable(parse_v52_fn):
            sp = parse_v52_fn(arm_id)
            body_name = str(sp.body_name)
            act_name = str(sp.act_name)
            wire_name = str(sp.wire_name)
            plast_name = str(sp.plast_name)
        else:
            body_name = "fish"
            act_name = "lif" if "_lif" in arm_id else "postanh"
            wire_name = "rewire"
            plast_name = "glu4"
        tags = tuple(sorted({"v52", body_name, act_name, wire_name, plast_name, "ga_spatial"}))
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v52",
            short_label=_short_arm_label(arm_id),
            genome_dim=int(getattr(m52, "V5_DIM", 412)),
            body_mode=body_name,
            act_mode=act_name,
            trace_mode="state",
            plast_mode=plast_name,
            readout_mode="wall_2x4",
            port_mode="fixed",
            allowed_types=(0, 1),
            filter_tags=tags,
            wire_mode=wire_name,
            brain_id="celltype_v5",
            world_id="pond_satiety",
            op_id="ga_spatial",
        )

    def _dev_v52(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        return _get_model_module("m5").develop_v5_batch(
            raw_genomes,
            birth_seeds=kw["birth_seeds"],
            n_mid=int(kw.get("n_mid", 768)),
            allowed_types=arm_spec.allowed_types,
            body_mode=arm_spec.body_mode,
            act_mode=arm_spec.act_mode,
            wire_mode=arm_spec.wire_mode,
            plast_mode=arm_spec.plast_mode,
            euclid_topo=bool(kw.get("euclid_topo", False)),
            zero_birth_mu=bool(kw.get("zero_birth_mu", False)),
            device=kw.get("device"),
            use_cuda_dev=False,
        )

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=v52_arms_list,
        _init_genome_fn=lambda a: _get_model_module("m5").init_v5_genome(act_mode=a.act_mode),
        _zero_degen_fn=lambda _a, bg: _get_model_module("m5").make_v5_zero_degenerate_genome(bg),
        _decode_fn=lambda _a, g: _get_model_module("m5").decode_v5_genome(g),
        _develop_fn=_dev_v52,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v52", "g52", argv),
        _summary_eval_key="J_life",
        _result_eval_key="baseline",
        _result_ablation_key="ablations",
        _ablation_score_key="abl_j_life",
    )


def _try_get_v6_module() -> Any | None:
    try:
        return _get_model_module("m6")
    except Exception:
        return None


def _build_v6_adapter() -> CelltypeVersionAdapter:
    m6 = _try_get_v6_module()
    default_gens = int(getattr(m6, "V6_DEFAULT_EVO_GENS", 5120))
    v6_arms_list = tuple(getattr(m6, "ALL_V6_ARMS", ("v6_fish_lif_4reg",)))
    default_dim = int(getattr(m6, "V6_DIM", 1633)) if m6 is not None else 1633
    spec = CelltypeVersionSpec(
        version_id="v6",
        display_name="V6 · 4-Region 异质脉冲脑 × PondWorld-V6 × ga_spatial_v6 (1 臂)",
        subtitle="4-Region Exc/Inhib + PondWorld-V6 阴影遮蔽 + 384 ga_spatial_v6 × 5120 代",
        world_family="PondWorld-V6 (T=3600, 遮蔽/饱食稳态)",
        primary_metric_key="J_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.0,
        evo_score_baseline=0.0,
        default_evo_gens=default_gens,
        default_runs_relpath="data/celltype-graph/v6_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v6.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("v6_summary.json", "celltype_v6_summary.json"),
        dim_summary=f"{default_dim}D",
        hardware_summary="384 ga_spatial_v6 × 5120 代 (5×eval milestones: 640, 1280, 2560, 3840, 5120)",
        world_kind="pond",
        stage_labels=("S0", "S1", "MinEp"),
        aux_metric_label="InBand / URot",
        ablation_heat_scale=0.08,
        default_brain_id="celltype_v6",
        default_world_id="pond_v6",
        default_op_id="ga_spatial_v6",
        eval_milestones=(640, 1280, 2560, 3840, 5120),
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in v6_arms_list:
        tags = tuple(sorted({"v6", "fish", "lif", "4reg", "static", "ga_spatial_v6"}))
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v6",
            short_label=_short_arm_label(arm_id),
            genome_dim=default_dim,
            body_mode="fish",
            act_mode="lif",
            trace_mode="state",
            plast_mode="4reg",
            readout_mode="region_mot",
            port_mode="fixed",
            allowed_types=(0, 1),
            filter_tags=tags,
            wire_mode="static",
            brain_id="celltype_v6",
            world_id="pond_v6",
            op_id="ga_spatial_v6",
        )

    def _dev_v6(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        _ = arm_spec
        mod = _get_model_module("m6")
        dev_fn = getattr(mod, "develop_v6_batch", None)
        if dev_fn is None:
            dev_fn = mod.BRAIN_ENTRY.develop_batch
        raw_bseeds = kw.get("birth_seeds")
        return dev_fn(
            raw_genomes,
            birth_seeds=(42 if raw_bseeds is None else raw_bseeds),
            n_mid=int(kw.get("n_mid", 768)),
            euclid_topo=bool(kw.get("euclid_topo", False)),
            device=kw.get("device"),
        )

    def _zero_v6(_a: CelltypeArmSpec, bg: Any) -> torch.Tensor:
        mod = _get_model_module("m6")
        dev = bg.device if torch.is_tensor(bg) else "cpu"
        fn = getattr(mod, "make_v6_zero_degenerate_genome", None)
        if callable(fn):
            return fn(device=dev)
        be_fn = getattr(getattr(mod, "BRAIN_ENTRY", None), "make_zero_degenerate_genome", None)
        return be_fn(device=dev) if callable(be_fn) else torch.zeros((default_dim,), dtype=torch.float32, device=dev)

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=v6_arms_list,
        _init_genome_fn=lambda a: (
            _get_model_module("m6").init_v6_genome(arm=a.arm_id)
            if hasattr(_get_model_module("m6"), "init_v6_genome")
            else _get_model_module("m6").BRAIN_ENTRY.init_genome(arm=a.arm_id)
        ),
        _zero_degen_fn=_zero_v6,
        _decode_fn=lambda _a, g: (
            _get_model_module("m6").decode_v6_genome(g)
            if hasattr(_get_model_module("m6"), "decode_v6_genome")
            else _get_model_module("m6").BRAIN_ENTRY.decode_genome(g)
        ),
        _develop_fn=_dev_v6,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v6", "g6", argv),
        _summary_eval_key="J_life",
        _result_eval_key="baseline",
        _result_ablation_key="ablations",
        _ablation_score_key="abl_j_life",
    )


_V6_ADAPTER_CACHE: CelltypeVersionAdapter | None = None
_V6_ADAPTER_LOADED_M6: bool = False


def _get_v6_adapter() -> CelltypeVersionAdapter:
    global _V6_ADAPTER_CACHE, _V6_ADAPTER_LOADED_M6
    has_m6 = _try_get_v6_module() is not None
    if _V6_ADAPTER_CACHE is None or (has_m6 and not _V6_ADAPTER_LOADED_M6):
        _V6_ADAPTER_CACHE = _build_v6_adapter()
        _V6_ADAPTER_LOADED_M6 = has_m6
    return _V6_ADAPTER_CACHE


def _try_get_v61_module() -> Any | None:
    try:
        return _get_model_module("m61")
    except Exception:
        return None


def _build_v61_adapter() -> CelltypeVersionAdapter:
    m61 = _try_get_v61_module()
    default_gens = int(getattr(m61, "V61_DEFAULT_EVO_GENS", 20480))
    v61_arms_list = tuple(getattr(m61, "ALL_V61_ARMS", ("v61_fish_lif_4reg",)))
    default_dim = int(getattr(m61, "V61_DIM", 1633)) if m61 is not None else 1633
    spec = CelltypeVersionSpec(
        version_id="v61",
        display_name="V6.1 · 菱形无跳接 4-Region 纯 LIF 脑 × PondWorld-V6.1 × ga_spatial_v61 (1 臂)",
        subtitle="Diamond 4-Region + K_cand=64 + 可归零 1-Gate GRU + PondWorld-V6.1 + 512 (8x64) ga_spatial_v61 × 20480 代",
        world_family="PondWorld-V6.1 (T=3600, 均匀出生/守恒腐臭/遮蔽饱食)",
        primary_metric_key="J_life",
        primary_metric_label="J_life",
        score_format="score",
        random_baseline=0.0,
        evo_score_baseline=0.0,
        default_evo_gens=default_gens,
        default_runs_relpath="data/celltype-graph/v61_runs",
        doc_relpath="docs/experiments/06-celltype-graph/celltype-graph-v61.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=False,
        has_fplast=True,
        has_adult_convergence=True,
        has_trajectories=True,
        summary_filenames=("v61_summary.json", "celltype_v61_summary.json"),
        dim_summary=f"{default_dim}D",
        hardware_summary="512 (8x64) ga_spatial_v61 × 20480 代 (7×eval milestones: 640, 1280, 2560, 5120, 10240, 15360, 20480)",
        world_kind="pond",
        stage_labels=("S0", "S1", "MinEp"),
        aux_metric_label="InBand / URot",
        ablation_heat_scale=0.08,
        default_brain_id="celltype_v61",
        default_world_id="pond_v61",
        default_op_id="ga_spatial_v61",
        eval_milestones=(640, 1280, 2560, 5120, 10240, 15360, 20480),
    )
    arms: dict[str, CelltypeArmSpec] = {}
    for arm_id in v61_arms_list:
        tags = tuple(sorted({"v61", "fish", "lif", "4reg", "static", "ga_spatial_v61"}))
        arms[arm_id] = CelltypeArmSpec(
            arm_id=arm_id,
            version_id="v61",
            short_label=_short_arm_label(arm_id),
            genome_dim=default_dim,
            body_mode="fish",
            act_mode="lif",
            trace_mode="state",
            plast_mode="4reg",
            readout_mode="region_mot",
            port_mode="fixed",
            allowed_types=(0, 1),
            filter_tags=tags,
            wire_mode="static",
            brain_id="celltype_v61",
            world_id="pond_v61",
            op_id="ga_spatial_v61",
        )

    def _dev_v61(arm_spec: CelltypeArmSpec, raw_genomes: torch.Tensor, **kw: Any) -> dict[str, Any]:
        _ = arm_spec
        mod = _get_model_module("m61")
        dev_fn = getattr(mod, "develop_v61_batch", None)
        if dev_fn is None:
            dev_fn = mod.BRAIN_ENTRY.develop_batch
        raw_bseeds = kw.get("birth_seeds")
        return dev_fn(
            raw_genomes,
            birth_seeds=(42 if raw_bseeds is None else raw_bseeds),
            n_mid=int(kw.get("n_mid", 768)),
            euclid_topo=bool(kw.get("euclid_topo", False)),
            device=kw.get("device"),
        )

    def _zero_v61(_a: CelltypeArmSpec, bg: Any) -> torch.Tensor:
        mod = _get_model_module("m61")
        dev = bg.device if torch.is_tensor(bg) else "cpu"
        fn = getattr(mod, "make_v61_zero_degenerate_genome", None)
        if callable(fn):
            return fn(device=dev)
        be_fn = getattr(getattr(mod, "BRAIN_ENTRY", None), "make_zero_degenerate_genome", None)
        return be_fn(device=dev) if callable(be_fn) else torch.zeros((default_dim,), dtype=torch.float32, device=dev)

    return CelltypeVersionAdapter(
        spec=spec,
        arms=arms,
        arm_order=v61_arms_list,
        _init_genome_fn=lambda a: (
            _get_model_module("m61").init_v61_genome(arm=a.arm_id)
            if hasattr(_get_model_module("m61"), "init_v61_genome")
            else _get_model_module("m61").BRAIN_ENTRY.init_genome(arm=a.arm_id)
        ),
        _zero_degen_fn=_zero_v61,
        _decode_fn=lambda _a, g: (
            _get_model_module("m61").decode_v61_genome(g)
            if hasattr(_get_model_module("m61"), "decode_v61_genome")
            else _get_model_module("m61").BRAIN_ENTRY.decode_genome(g)
        ),
        _develop_fn=_dev_v61,
        _g4_main=lambda argv=None: _dispatch_runner_cli("v61", "g61", argv),
        _summary_eval_key="J_life",
        _result_eval_key="baseline",
        _result_ablation_key="ablations",
        _ablation_score_key="abl_j_life",
    )


_V61_ADAPTER_CACHE: CelltypeVersionAdapter | None = None
_V61_ADAPTER_LOADED_M61: bool = False


def _get_v61_adapter() -> CelltypeVersionAdapter:
    global _V61_ADAPTER_CACHE, _V61_ADAPTER_LOADED_M61
    has_m61 = _try_get_v61_module() is not None
    if _V61_ADAPTER_CACHE is None or (has_m61 and not _V61_ADAPTER_LOADED_M61):
        _V61_ADAPTER_CACHE = _build_v61_adapter()
        _V61_ADAPTER_LOADED_M61 = has_m61
    return _V61_ADAPTER_CACHE


CELLTYPE_REGISTRY: dict[str, CelltypeVersionAdapter] = {}


def register_celltype_version(adapter: CelltypeVersionAdapter) -> None:
    """Register (or replace) a `CelltypeVersionAdapter` in `CELLTYPE_REGISTRY`."""
    CELLTYPE_REGISTRY[adapter.spec.version_id] = adapter


for _builder in (
    _build_v0_adapter,
    _build_v1_adapter,
    _build_v2_adapter,
    _build_v3_adapter,
    _build_v4_adapter,
    _build_v5_adapter,
    _build_v51_adapter,
    _build_v52_adapter,
):
    register_celltype_version(_builder())


def list_versions() -> tuple[str, ...]:
    """Return registered `06-celltype-graph` version IDs in registration order."""
    return tuple(CELLTYPE_REGISTRY.keys())


def get_version_adapter(version_id: str) -> CelltypeVersionAdapter:
    """Lookup adapter for a registered version ID (`v0`, `v1`, `v2`, `v3`, `v4`, `v5`, `v51`, `v52`, or optional `v6`/`v61`)."""
    v = str(version_id).strip().lower()
    if v in CELLTYPE_REGISTRY:
        return CELLTYPE_REGISTRY[v]
    if v == "v6":
        return _get_v6_adapter()
    if v in ("v61", "v6.1", "v6_1"):
        return _get_v61_adapter()
    raise KeyError(f"Unknown celltype_graph version {version_id!r}; expected one of {list_versions()}")


def resolve_version_for_arm(arm_id: str) -> str:
    """Infer the owning registered version ID for any canonical `arm_id`."""
    key = str(arm_id).strip()
    for vid, adapter in CELLTYPE_REGISTRY.items():
        if key in adapter.arms:
            return vid
    v6_adp = _get_v6_adapter()
    if key in v6_adp.arms:
        return "v6"
    v61_adp = _get_v61_adapter()
    if key in v61_adp.arms:
        return "v61"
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
    spec = get_arm_spec(arm_id, version=version)
    return get_version_adapter(spec.version_id).init_genome(spec.arm_id)


def make_zero_degenerate_genome(
    arm_id: str,
    base_g: torch.Tensor | None = None,
    *,
    version: str | None = None,
) -> torch.Tensor:
    spec = get_arm_spec(arm_id, version=version)
    return get_version_adapter(spec.version_id).make_zero_degenerate_genome(spec.arm_id, base_g)


def decode_genome(
    arm_id: str,
    raw_g: torch.Tensor,
    *,
    version: str | None = None,
) -> dict[str, torch.Tensor]:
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
    """Load any V0–V5.2 `.pt` checkpoint, validate genome shape/finiteness, and return metadata."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported checkpoint payload type {type(obj).__name__} in {p}")
    arm = str(obj.get("v52_arm") or obj.get("v51_arm") or obj.get("arm", ""))
    vid = resolve_version_for_arm(arm) if (version is None and arm) else str(version or "v3").lower()
    arm_spec = get_arm_spec(arm, version=vid)
    raw = obj.get("raw_genome", obj.get("genome", obj.get("best_genome")))
    if raw is None:
        raise KeyError(f"Checkpoint {p} missing 'genome'/'raw_genome'")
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
        "tlog": obj.get("tlog", obj.get("train_log")),
    }


def dispatch_g4_cli(version: str, argv: list[str] | None = None) -> int:
    """Forward CLI arguments to `experiments.evo.runner.main` for a specific preset version."""
    adp = get_version_adapter(version)
    rc = adp._g4_main(argv)
    return int(rc or 0)


# ---------------------------------------------------------------------------
# Unified f_plast & Evolutionary / Adult Convergence Auditors
# ---------------------------------------------------------------------------


def compute_v2_fplast_audit(raw_genome: Sequence[float] | torch.Tensor) -> dict[str, Any]:
    """Compute V3-compatible origin Jacobian & norm audit for a V2 `mlp` genome."""
    m2 = _get_model_module("m2")
    g = torch.as_tensor(raw_genome, dtype=torch.float32, device="cpu").reshape(-1)
    if int(g.numel()) != m2.V2_DIM_MLP:
        return {"plast_mode": "hand", "has_fplast": False}
    dec = m2.decode_v2_genome(g)
    w1 = dec["W1_pl"]
    w2 = dec["W2_pl"]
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
    """Flatten heterogeneous `gen_log` entries (including V5.1 `meta_means`/`meta_stds`) into numeric series."""
    gens: list[int] = []
    series: dict[str, list[float]] = {}
    if not gen_log:
        if dyn_dev_trace:
            series["dyn_dev_trace"] = _round_list(dyn_dev_trace, 5)
        return gens, series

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
    has_fp = any(isinstance(r.get("f_plast_audit"), dict) and r["f_plast_audit"].get("has_fplast") for r in gen_log)
    has_meta_means = any(isinstance(r.get("meta_means"), dict) for r in gen_log)
    has_meta_stds = any(isinstance(r.get("meta_stds"), dict) for r in gen_log)

    if has_node_frac:
        series["exc_frac"] = []
        series["inhib_frac"] = []

    n_blocks = max((len(r.get("block_stds", [])) for r in gen_log if isinstance(r.get("block_stds"), (list, tuple))), default=0)
    for bi in range(n_blocks):
        series[f"block_std_{bi}"] = []

    meta_names = ("l_geo", "l_gen", "p_mut", "sigma_mut", "nu_tail")
    if has_meta_means:
        for mn in meta_names:
            series[f"meta_{mn}"] = []
    if has_meta_stds:
        for mn in meta_names:
            series[f"meta_std_{mn}"] = []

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
        if has_meta_means:
            mm = row.get("meta_means") or {}
            for mn in meta_names:
                series[f"meta_{mn}"].append(round(_finite(mm.get(mn, 0.0)), 5))
        if has_meta_stds:
            ms = row.get("meta_stds") or {}
            for mn in meta_names:
                series[f"meta_std_{mn}"].append(round(_finite(ms.get(mn, 0.0)), 5))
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
    if "mean_score" not in series and "pop_mean" in series:
        series["mean_score"] = list(series["pop_mean"])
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


def _normalize_adult_segments(raw_adult: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Normalize V3/V4/V5 list[dict] or V5.1 dict{checkpoints: [...]} into uniform segment dicts."""
    if isinstance(raw_adult, list):
        return raw_adult, None
    if isinstance(raw_adult, dict):
        ckpts = raw_adult.get("checkpoints")
        if not isinstance(ckpts, list):
            return [], None
        segs: list[dict[str, Any]] = []
        for idx, cp in enumerate(ckpts):
            if not isinstance(cp, dict):
                continue
            act_p = _finite(cp.get("active_pos", 0.0))
            rc = _finite(cp.get("rewire_cnt_mean", cp.get("rewire_cnt", 0.0)))
            rr = _finite(cp.get("rewire_to_active_rate", 0.0))
            segs.append(
                {
                    "seg": idx,
                    "t_start": int(cp.get("t_start", 0)),
                    "t_end": int(cp.get("t_end", 0)),
                    "dw_seg_mean_abs": _finite(cp.get("dw_mean_step", 0.0)),
                    "dw_mean_from_init": _finite(cp.get("dw_mean_from_init", 0.0)),
                    "w_mid_mean_abs": act_p,
                    "w_mid_max_abs": 1.0 if act_p > 0.0 else 0.0,
                    "w_mot_max_abs": 1.0,
                    "active_pos_frac": act_p,
                    "silent_zero_frac": max(0.0, 1.0 - act_p),
                    "rewire_cnt": rc,
                    "rewire_to_active": rc * rr,
                    "rewire_to_active_rate": rr,
                    "firing_density": _finite(cp.get("firing_density", 0.0)),
                    "nb_changed_step_frac": _finite(cp.get("nb_changed_step_frac", 0.0)),
                    "nb_changed_init_frac": _finite(cp.get("nb_changed_init_frac", 0.0)),
                }
            )
        meta = {
            "total_ticks": _opt_int(raw_adult, "total_ticks"),
            "n_worlds": _opt_int(raw_adult, "n_worlds"),
            "final_dw_from_init": _opt_float(raw_adult, "final_dw_from_init", 6),
            "final_nb_changed_frac": _opt_float(raw_adult, "final_nb_changed_frac", 6),
        }
        return segs, meta
    return [], None


def _classify_adult_regime(segs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 12-segment (or checkpointed) adult $W(t)$ trajectory into healthy / explosion / early_freeze."""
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


def compute_v51_kinematics_and_compact_traj(
    traj_sample: dict[str, Any],
    *,
    total_ticks: int = 7200,
    world_seed: int = 5201,
    polarity: float = 1.0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compute kinematics and compact replay payload from a V5.1/V5.2 single-world `traj_sample`."""
    xs = traj_sample.get("x")
    if not isinstance(xs, list) or len(xs) < 2:
        return None, None
    n = len(xs)
    ys = traj_sample.get("y", [0.0] * n)
    ths = traj_sample.get("th", [0.0] * n)
    cxs = traj_sample.get("cx", [[0.0] * 6] * n)
    cys = traj_sample.get("cy", [[0.0] * 6] * n)
    es = traj_sample.get("E", [[1.0] * 6] * n)
    vfog = traj_sample.get("v_fog", [1.0] * n)
    usea = traj_sample.get("u_season", traj_sample.get("u_flip", [1.0] * n))
    rs = traj_sample.get("r", [0.0] * n)
    has_s12 = isinstance(traj_sample.get("s1"), list) and isinstance(traj_sample.get("s2"), list)
    has_s_single = (not has_s12) and isinstance(traj_sample.get("s"), list)
    s1s = traj_sample.get("s1", [0.5] * n)
    s2s = traj_sample.get("s2", [0.5] * n)
    s_single = traj_sample.get("s", [0.0] * n)

    stride_eff = max(1, int(round(float(total_ticks) / float(max(1, n - 1)))))
    t_vals = [min(int(total_ticks), int(round(i * float(total_ticks - 1) / float(max(1, n - 1))))) for i in range(n)]

    sp_food: list[float] = []
    sp_idle: list[float] = []
    sp_pois: list[float] = []
    cos_food: list[float] = []
    cos_pois: list[float] = []
    n_food = n_pois = n_wall = n_tot = 0

    for t in range(n - 1):
        dt_t = max(1, t_vals[t + 1] - t_vals[t])
        vx = (_finite(xs[t + 1]) - _finite(xs[t])) / dt_t
        vy = (_finite(ys[t + 1]) - _finite(ys[t])) / dt_t
        spd = math.hypot(vx, vy)
        s_val = float(polarity) * _finite(usea[t], 1.0)
        if has_s12:
            need_1 = _finite(s1s[t], 0.5) <= _finite(s2s[t], 0.5)
            target_a = (s_val >= 0.0 and need_1) or (s_val < 0.0 and not need_1)
        else:
            target_a = s_val >= 0.0
        f_idx = (0, 1, 2) if target_a else (3, 4, 5)
        p_idx = (3, 4, 5) if target_a else (0, 1, 2)

        df_min, fx_t, fy_t = 9.9, 0.0, 0.0
        for m in f_idx:
            dx = _finite(cxs[t][m]) - _finite(xs[t])
            dy = _finite(cys[t][m]) - _finite(ys[t])
            d = math.hypot(dx, dy)
            if d < df_min:
                df_min, fx_t, fy_t = d, dx, dy

        dp_min, px_t, py_t = 9.9, 0.0, 0.0
        for m in p_idx:
            dx = _finite(cxs[t][m]) - _finite(xs[t])
            dy = _finite(cys[t][m]) - _finite(ys[t])
            d = math.hypot(dx, dy)
            if d < dp_min:
                dp_min, px_t, py_t = d, dx, dy

        n_tot += 1
        if abs(_finite(xs[t])) > 0.85 or abs(_finite(ys[t])) > 0.85:
            n_wall += 1
        on_f = df_min < 0.48
        on_p = dp_min < 0.48
        if on_f and not on_p:
            sp_food.append(spd)
            n_food += 1
        elif on_p and not on_f:
            sp_pois.append(spd)
            n_pois += 1
        elif not on_f and not on_p:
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
    compact: dict[str, Any] = {
        "world_seed": int(world_seed),
        "polarity": float(polarity),
        "tick_step": stride_eff,
        "has_homeostasis": bool(has_s12),
        "t": t_vals,
        "x": [round(_finite(v), 3) for v in xs],
        "y": [round(_finite(v), 3) for v in ys],
        "th": [round(_finite(v), 3) for v in ths],
        "v_fog": [round(_finite(v), 2) for v in vfog],
        "u_season": [round(_finite(v), 2) for v in usea],
        "r": [round(_finite(v), 4) for v in rs],
        "cx": [[round(_finite(v), 3) for v in row] for row in cxs],
        "cy": [[round(_finite(v), 3) for v in row] for row in cys],
        "E": [[round(_finite(v), 2) for v in row] for row in es],
    }
    if has_s12:
        compact["s1"] = [round(_finite(v), 3) for v in s1s]
        compact["s2"] = [round(_finite(v), 3) for v in s2s]
    elif has_s_single:
        compact["s"] = [round(_finite(v), 3) for v in s_single]
    return kinematics, compact


def _find_summary_file(runs_dir: Path, spec: CelltypeVersionSpec) -> Path | None:
    for fn in spec.summary_filenames:
        p = runs_dir / fn
        if p.is_file():
            return p
        p_sub = runs_dir / "summary" / fn
        if p_sub.is_file():
            return p_sub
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
    if world_kind == "pond" or version_id in ("v3", "v4", "v5", "v51", "v52"):
        cand_keys = ("body", "act", "wire", "trace", "plast", "op_id")
        factor_keys = tuple(fk for fk in cand_keys if len({str(a.get(fk, "")) for a in arms if fk in a and a.get(fk)}) > 1) or cand_keys[:4]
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
            if world_kind == "pond" and ("j_life" in node or "J_life" in node):
                val = _pick_opt_float((node,), "j_life", 5)
                if val is None:
                    val = _opt_float(node, "J_life", 5)
            else:
                raw_v = node.get("mix_2400")
                if raw_v is None and isinstance(node.get("summary"), dict):
                    mix_d = node["summary"].get("mix_exam_acc")
                    if isinstance(mix_d, dict):
                        raw_v = mix_d.get("mean")
                if raw_v is None:
                    raw_v = node.get("acc_2400", node.get("j_life", node.get("J_life")))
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
        cb_score = _pick_opt_float((cb,), "j_life", 5)
        if cb_score is None:
            cb_score = _opt_float(cb, "J_life", 5)
        cb_txt = (
            f"{cb.get('source_body', '?')}→{cb.get('target_body', '?')}: {_fmt(cb_score)}"
            if cb
            else "—"
        )
        el_score = _pick_opt_float((el,), "j_life", 5)
        if el_score is None:
            el_score = _opt_float(el, "J_life", 5)
        el_sub = _opt_float(el, "second_half_score", 5)
        if el_sub is not None:
            el_txt = f"{_fmt(el_score)} (后半{_fmt(el_sub)})" if el else "—"
        elif el and _opt_float(el, "retention_vs_7200", 4) is not None:
            ret7 = float(_opt_float(el, "retention_vs_7200", 4) or 0.0)
            el_txt = f"{_fmt(el_score)} ({ret7 * 100.0:.1f}%)"
        else:
            el_txt = _fmt(el_score) if el else "—"
        ls_score = _pick_opt_float((ls,), "j_life", 5)
        if ls_score is None:
            ls_score = _opt_float(ls, "J_life", 5)
        ret = _opt_float(ls, "retention_ratio", 4)
        if ret is None:
            ret = _opt_float(ls, "retention_vs_intact", 4)
        ls_txt = f"{_fmt(ls_score)} ({ret * 100.0:.1f}%)" if ls and ret is not None else "—"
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


def _resolve_arm_orthogonal_ids(
    arm_spec: CelltypeArmSpec,
    spec: CelltypeVersionSpec,
    rj: dict[str, Any],
    tlog: dict[str, Any],
) -> tuple[str, str, str, str]:
    """Resolve canonical `(version_id, brain_id, world_id, op_id)` for an arm record."""
    version_id = str(rj.get("version_id") or spec.version_id or arm_spec.version_id)
    brain_id = str(rj.get("brain_id") or arm_spec.brain_id or spec.default_brain_id or f"celltype_{version_id}")
    world_id = str(rj.get("world_id") or arm_spec.world_id or spec.default_world_id)
    if not world_id:
        wt = str(tlog.get("world_tag", "")).lower()
        if "satiety" in wt or "v52" in wt:
            world_id = "pond_satiety"
        elif "homeostat" in wt or "v51" in wt:
            world_id = "pond_homeostat"
        elif "v5" in wt:
            world_id = "pond_v5"
        elif spec.world_kind == "pond":
            world_id = "pond_v3"
        else:
            world_id = "ep3_a4"
    op_id = str(
        rj.get("op_id")
        or rj.get("ga_version")
        or tlog.get("ga_version")
        or tlog.get("op_id")
        or arm_spec.op_id
        or spec.default_op_id
        or "meta4i_v3"
    )
    if op_id == "ga":
        op_id = "meta4i_v3"
    return version_id, brain_id, world_id, op_id


def _build_domain_split(
    record: dict[str, Any],
    *,
    spec_dict: dict[str, Any],
    arm_spec: CelltypeArmSpec | None = None,
    rj: dict[str, Any] | None = None,
    tlog: dict[str, Any] | None = None,
    adult_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Construct clean normalized `(brain_data, ops_data, world_data)` domain sub-blocks for an arm."""
    rj = rj or {}
    tlog = tlog or {}
    ablations = record.get("ablations") or {}
    extra = record.get("extra_exams") or {}
    curves = record.get("curves") or {}
    series = curves.get("series") or {}
    gens = curves.get("gens") or []
    gen_log = tlog.get("gen_log") or []

    # 1) Brain domain sub-block
    brain_abls = {k: v for k, v in ablations.items() if k in BRAIN_ABLATION_KEYS}
    extra_brain: dict[str, Any] = {}
    for k in ("brain_scaling", "lesion_25", "mirror_b4"):
        if isinstance(extra, dict) and k in extra and extra[k]:
            extra_brain[k] = extra[k]

    brain_data = {
        "brain_id": record["brain_id"],
        "genome_dim": record["genome_dim"],
        "body": record["body"],
        "act": record["act"],
        "trace": record["trace"],
        "wire": record["wire"],
        "plast": record["plast"],
        "readout": record["readout"],
        "port_mode": record["port_mode"],
        "cell_types": list(spec_dict.get("cell_types", [])),
        "allowed_types": list(arm_spec.allowed_types) if arm_spec is not None else [],
        "anatomy": record["live"],
        "nuclei_audit": record.get("nuclei_audit"),
        "broadcast_audit": record.get("broadcast_audit"),
        "adult_summary": record["adult_summary"],
        "adult_convergence": record.get("adult_convergence", []),
        "adult_convergence_meta": adult_meta,
        "f_plast": record.get("f_plast"),
        "ablations_brain": brain_abls,
        "extra_exams_brain": extra_brain,
    }

    # 2) Ops domain sub-block
    has_meta_genes = (
        record["op_id"] == "ga_natural"
        or "final_meta_means" in tlog
        or "final_meta_means" in rj
        or any(k.startswith("meta_") for k in series)
    )
    last_gl = gen_log[-1] if gen_log and isinstance(gen_log[-1], dict) else {}
    ga_nat_info: dict[str, Any] = {
        "has_meta_genes": bool(has_meta_genes),
        "grid_shape": tlog.get("grid_shape") or rj.get("grid_shape"),
        "tau_life": tlog.get("tau_life"),
        "cross_mean": tlog.get("cross_mean"),
        "meta_tau": tlog.get("meta_tau"),
        "beta_fit": tlog.get("beta_fit"),
        "neighbor_repl_r": tlog.get("neighbor_repl_r"),
        "final_meta_means": tlog.get("final_meta_means") or rj.get("final_meta_means") or last_gl.get("meta_means"),
        "final_meta_stds": tlog.get("final_meta_stds") or rj.get("final_meta_stds") or last_gl.get("meta_stds"),
        "final_mean_age": _opt_float(last_gl, "mean_age", 3) if last_gl else (round(float(series["mean_age"][-1]), 3) if series.get("mean_age") else None),
        "final_mortality_cnt": _opt_int(last_gl, "mortality_cnt") if last_gl else (int(series["mortality_cnt"][-1]) if series.get("mortality_cnt") else None),
        "final_child_win_cnt": _opt_int(last_gl, "child_win_cnt") if last_gl else (int(series["child_win_cnt"][-1]) if series.get("child_win_cnt") else None),
    }
    ops_data = {
        "op_id": record["op_id"],
        "optimizer": str(tlog.get("optimizer") or record["op_id"]),
        "n_pop": _opt_int(tlog, "n_pop"),
        "n_islands": _opt_int(tlog, "n_islands"),
        "evo_gens": _opt_int(tlog, "evo_gens") or (int(gens[-1]) if gens else spec_dict.get("default_evo_gens")),
        "train_sec": _opt_float(tlog, "train_sec", 2) or _opt_float(rj, "train_sec", 2),
        "mean_sec_per_gen": _opt_float(tlog, "mean_sec_per_gen", 3),
        "final_val_dev_score": _opt_float(tlog, "final_val_dev_score", 5) or _opt_float(rj, "final_val_dev_score", 5),
        "init_best_dyn_dev": _opt_float(tlog, "init_best_dyn_dev", 5),
        "worker_gpu": tlog.get("worker_gpu"),
        "gen0_stats": tlog.get("gen0_stats"),
        "trend_audit": record["trend_audit"],
        "curves": curves,
        "ga_natural": ga_nat_info,
        "convergence_audit": tlog.get("convergence_audit"),
    }

    # 3) World domain sub-block
    world_abls = {k: v for k, v in ablations.items() if k in WORLD_ABLATION_KEYS}
    extra_world: dict[str, Any] = {}
    for k in ("cross_body", "extended_life", "mirror_a4"):
        if isinstance(extra, dict) and k in extra and extra[k]:
            extra_world[k] = extra[k]

    world_data = {
        "world_id": record["world_id"],
        "world_kind": spec_dict.get("world_kind", "ep3"),
        "world_family": spec_dict.get("world_family", ""),
        "primary_metric_label": spec_dict.get("primary_metric_label", "score"),
        "score_format": spec_dict.get("score_format", "score"),
        "random_baseline": spec_dict.get("random_baseline", 0.0),
        "submetrics": record["submetrics"],
        "kinematics": record.get("kinematics"),
        "traj_compact": record.get("traj_compact"),
        "ablations_world": world_abls,
        "extra_exams_world": extra_world,
    }
    return brain_data, ops_data, world_data


def _normalize_fplast_block(
    rj: dict[str, Any],
    arm_spec: CelltypeArmSpec,
    *,
    inh_pct: float,
    exc_pct: float,
) -> dict[str, Any]:
    f_plast = rj.get("f_plast_audit")
    if f_plast is None and arm_spec.plast_mode == "mlp" and "raw_genome" in rj:
        return compute_v2_fplast_audit(rj["raw_genome"])
    if f_plast is None and isinstance(rj.get("glu4_audit"), dict):
        g4_aud = rj["glu4_audit"]
        dom_type = "inhib" if inh_pct > exc_pct else "exc"
        ana_aud = g4_aud
        if "per_type_analytical" not in g4_aud and "raw_genome" in rj:
            m5 = _get_model_module("m5")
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
        return {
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
    if f_plast is None and isinstance(rj.get("gru2d_audit"), dict):
        ga_aud = rj["gru2d_audit"]
        dom_type = "inhib" if inh_pct > exc_pct else "exc"
        ana_aud = ga_aud
        if "per_type_analytical" not in ga_aud and "raw_genome" in rj:
            m4 = _get_model_module("m4")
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
        return {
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
    if f_plast is None:
        return {"plast_mode": arm_spec.plast_mode, "has_fplast": False}
    return f_plast


def _spec_to_dict(spec: CelltypeVersionSpec) -> dict[str, Any]:
    out = {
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
        "default_brain_id": spec.default_brain_id,
        "default_world_id": spec.default_world_id,
        "default_op_id": spec.default_op_id,
    }
    if spec.eval_milestones:
        out["eval_milestones"] = list(spec.eval_milestones)
    return out


def _build_arm_record_common(
    *,
    rj: dict[str, Any],
    arm: str,
    seed: int,
    arm_spec: CelltypeArmSpec,
    spec: CelltypeVersionSpec,
    adp: CelltypeVersionAdapter,
    rdir: Path,
    summary_lb: dict[str, Any],
    summary_extras: dict[str, Any],
    include_trajectories: bool,
    traj_stride_downsample: int,
    seen_curve_keys: list[str],
    seen_curve_set: set[str],
    seen_abl_keys: list[str],
    seen_abl_set: set[str],
    has_multi_wire: bool,
    has_multi_readout: bool,
    has_multi_port: bool,
    has_multi_types: bool,
    is_v51_layout: bool = False,
) -> dict[str, Any]:
    """Normalize one run JSON (`*_results.json` or V5.1 `eval/*.json` + `train_logs/*.json`) into canonical schema."""
    ev_block = rj.get(adp._result_eval_key, {})
    lb_row = summary_lb.get(arm, {})
    is_satiety = False
    is_homeostat = False
    milestone_evals_out: dict[str, Any] | None = None
    satiety_preflight_out: dict[str, Any] | None = None

    if spec.world_kind == "pond":
        is_satiety = (
            spec.version_id in ("v52", "v6", "v61")
            or str(rj.get("world_id", arm_spec.world_id or spec.default_world_id)) in ("pond_satiety", "pond_v6", "pond_v61")
            or "in_band_frac" in ev_block
            or "satiety_selectivity" in ev_block
            or "mean_s" in ev_block
            or "u_rot_sum" in ev_block
            or "bite_sum" in ev_block
        )
        is_homeostat = (not is_satiety) and (
            is_v51_layout
            or "mean_min_reserve" in ev_block
            or "need_match_selectivity" in ev_block
            or "j_life_mean" in rj
        )
        if is_satiety:
            raw_pm = rj.get("j_life_mean", rj.get("j_life", rj.get("J_life")))
            if raw_pm is None:
                raw_pm = _ev_stat(
                    ev_block,
                    "J_life",
                    "mean",
                    _ev_stat(ev_block, "j_life", "mean", _finite(lb_row.get("J_life", lb_row.get("j_life", 0.0)))),
                )
            primary_score = _finite(raw_pm)
            wm_dict = rj.get("world_means", {})
            wm_raw = wm_dict.get("j_life", wm_dict.get("J_life", [])) if isinstance(wm_dict, dict) else []
            wm_list = [
                float(x)
                for x in (wm_raw if isinstance(wm_raw, (list, tuple)) else [])
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            ]
            if len(wm_list) >= 2:
                wm_mean = sum(wm_list) / len(wm_list)
                primary_std = math.sqrt(sum((x - wm_mean) ** 2 for x in wm_list) / (len(wm_list) - 1))
            else:
                sum_blk = rj.get("summary") if isinstance(rj.get("summary"), dict) else {}
                sum_jl = sum_blk.get("j_life") if isinstance(sum_blk.get("j_life"), dict) else {}
                raw_world_std = sum_jl.get("std")
                if raw_world_std is not None and math.isfinite(_finite(raw_world_std, float("nan"))):
                    primary_std = _finite(raw_world_std, 0.0)
                else:
                    ev_std = _ev_stat(ev_block, "J_life", "std", _ev_stat(ev_block, "j_life", "std", float("nan")))
                    if math.isfinite(ev_std):
                        primary_std = ev_std
                    else:
                        primary_std = _finite(rj.get("j_life_std", 0.0))

            s0_v = round(_ev_stat(ev_block, "s0_score"), 5)
            s1_v = round(_ev_stat(ev_block, "s1_score"), 5)
            s2_v = round(_ev_stat(ev_block, "s2_score"), 5)
            s3_v = round(_ev_stat(ev_block, "s3_score"), 5)
            min_ep_v = round(_ev_stat(ev_block, "min_epoch_score", "mean", _ev_stat(ev_block, "min_season_score")), 5)
            flip_v = round(_ev_stat(ev_block, "flip_240"), 5)
            rev_v = round(_ev_stat(ev_block, "rev240_score", "mean", _ev_stat(ev_block, "revisit_240")), 5)
            mean_s_v = round(_ev_stat(ev_block, "mean_s"), 5)
            in_band_v = round(_ev_stat(ev_block, "in_band_frac"), 5)
            bloat_v = round(_ev_stat(ev_block, "bloat_frac"), 5)
            starve_v = round(_ev_stat(ev_block, "starve_frac"), 5)
            sat_sel_v = round(_ev_stat(ev_block, "satiety_selectivity"), 5)
            submetrics = {
                "j_life": round(primary_score, 5),
                "s0": s0_v,
                "s1": s1_v,
                "s2": s2_v,
                "s3": s3_v,
                "min_epoch_score": min_ep_v,
                "min_season": min_ep_v,
                "flip_240": flip_v,
                "revisit_240": rev_v,
                "mean_s": mean_s_v,
                "in_band_frac": in_band_v,
                "bloat_frac": bloat_v,
                "starve_frac": starve_v,
                "satiety_selectivity": sat_sel_v,
                "food_eat_sum": round(_ev_stat(ev_block, "food_eat_sum", "mean", _ev_stat(ev_block, "food_sum")), 4),
                "poison_eat_sum": round(_ev_stat(ev_block, "poison_eat_sum", "mean", _ev_stat(ev_block, "pois_sum")), 4),
                "patches_depleted": round(_ev_stat(ev_block, "patches_depleted"), 5),
                "mean_speed": round(_ev_stat(ev_block, "mean_speed"), 5),
                "wall_frac": round(_ev_stat(ev_block, "wall_frac"), 5),
                "eff_mean": round(_ev_stat(ev_block, "eff_mean", "mean", _ev_stat(ev_block, "effort_mean")), 5),
                "max_abs_p": round(_ev_stat(ev_block, "max_abs_p"), 5),
                "mot_sat_frac": round(_ev_stat(ev_block, "mot_sat_frac"), 5),
            }
            for v6_k, aliases in (
                ("u_rot_sum", ("u_rot_sum",)),
                ("bite_sum", ("bite_sum",)),
                ("mot_rate", ("mot_rate", "mot_fire_rate")),
                ("glob_rate", ("glob_rate", "glob_fire_rate")),
                ("mot_fire_rate", ("mot_fire_rate", "mot_rate")),
                ("glob_fire_rate", ("glob_fire_rate", "glob_rate")),
                ("s1_in_band_frac", ("s1_in_band_frac",)),
                ("s2_in_band_frac", ("s2_in_band_frac",)),
                ("bloat_honest_frac", ("bloat_honest_frac",)),
                ("world_sens_diff_mean_abs", ("world_sens_diff_mean_abs", "mean_abs_m_diff")),
                ("world_sens_diff_tick_frac", ("world_sens_diff_tick_frac", "diff_tick_frac")),
            ):
                if spec.version_id in ("v6", "v61") or any(ak in ev_block or ak in rj for ak in aliases):
                    for ak in aliases:
                        v6_raw = ev_block.get(ak, rj.get(ak))
                        if v6_raw is not None:
                            v6_val = _ev_stat(ev_block, ak, "mean", _finite(rj.get(ak, float("nan")), float("nan")))
                            if math.isfinite(v6_val):
                                submetrics[v6_k] = round(v6_val, 5)
                                break
            if rj.get("j_life_std") is not None:
                trial_std = _opt_float(rj, "j_life_std", 5)
                if trial_std is not None:
                    submetrics["j_life_trial_std"] = trial_std
            ms_evals = rj.get("milestone_evals")
            if isinstance(ms_evals, dict):
                milestone_evals_out = ms_evals
                for gen_k, ms_doc in ms_evals.items():
                    if not isinstance(ms_doc, dict):
                        continue
                    ms_base = ms_doc.get("baseline") if isinstance(ms_doc.get("baseline"), dict) else {}
                    raw_ms = ms_doc.get("j_life_mean")
                    if raw_ms is None:
                        raw_ms = ms_doc.get("j_life")
                    if raw_ms is None:
                        raw_ms = ms_doc.get("J_life")
                    if raw_ms is None:
                        raw_ms = ms_base.get("J_life", ms_base.get("j_life"))
                    if raw_ms is not None:
                        ms_val = _finite(raw_ms, float("nan"))
                        if math.isfinite(ms_val):
                            submetrics[f"j_life_{gen_k}"] = round(ms_val, 5)
            if "j_life_2560" not in submetrics and lb_row.get("j_life_2560") is not None:
                submetrics["j_life_2560"] = round(_finite(lb_row.get("j_life_2560")), 5)
            if wm_list:
                min_w = round(min(wm_list), 5)
                max_w = round(max(wm_list), 5)
                fail_frac = round(sum(1 for x in wm_list if x <= 0.0) / len(wm_list), 4)
            else:
                min_w = min_ep_v
                max_w = max(s0_v, s1_v, s2_v, s3_v)
                fail_frac = round(_finite(rj.get("fail_world_frac", 0.0)), 4)
            if isinstance(rj.get("stage0_preflight"), dict):
                satiety_preflight_out = dict(rj["stage0_preflight"])
            else:
                for pf_cand in (rdir / "preflight.json", rdir / "stage0_preflight.json", rdir / "logs" / "autodl_stage0_preflight.json"):
                    if pf_cand.is_file():
                        try:
                            loaded_pf = json.loads(pf_cand.read_text(encoding="utf-8"))
                            if isinstance(loaded_pf, dict):
                                satiety_preflight_out = loaded_pf
                                break
                        except Exception:
                            pass
            stages = [s0_v, s1_v, min_ep_v]
            aux_primary = in_band_v
            aux_secondary = flip_v
        elif is_homeostat:
            raw_pm = rj.get("j_life_mean", rj.get("j_life"))
            if raw_pm is None:
                raw_pm = _ev_stat(ev_block, "J_life", "mean", _finite(lb_row.get("J_life", 0.0)))
            primary_score = _finite(raw_pm)
            sum_blk = rj.get("summary") if isinstance(rj.get("summary"), dict) else {}
            sum_jl = sum_blk.get("j_life") if isinstance(sum_blk.get("j_life"), dict) else {}
            raw_world_std = sum_jl.get("std")
            if raw_world_std is not None and math.isfinite(_finite(raw_world_std, float("nan"))):
                primary_std = _finite(raw_world_std, 0.0)
            else:
                ev_std = _ev_stat(ev_block, "J_life", "std", float("nan"))
                if math.isfinite(ev_std):
                    primary_std = ev_std
                else:
                    primary_std = _finite(rj.get("j_life_std", 0.0))
            s0_v = round(_ev_stat(ev_block, "s0_score"), 5)
            s1_v = round(_ev_stat(ev_block, "s1_score"), 5)
            min_s = round(_ev_stat(ev_block, "min_season_score"), 5)
            rev_v = round(_ev_stat(ev_block, "rev240_score"), 5)
            min_res = round(_ev_stat(ev_block, "mean_min_reserve"), 5)
            submetrics = {
                "j_life": round(primary_score, 5),
                "s0": s0_v,
                "s1": s1_v,
                "min_season": min_s,
                "revisit_240": rev_v,
                "mean_min_reserve": min_res,
                "mean_reserve_balance": round(_ev_stat(ev_block, "mean_reserve_balance"), 5),
                "bloat_total": round(_ev_stat(ev_block, "bloat_total"), 5),
                "need_switches": round(_ev_stat(ev_block, "need_switches"), 3),
                "need_match_selectivity": round(_ev_stat(ev_block, "need_match_selectivity"), 5),
                "patches_depleted": round(_ev_stat(ev_block, "patches_depleted"), 5),
                "mean_speed": round(_ev_stat(ev_block, "mean_speed"), 5),
                "wall_frac": round(_ev_stat(ev_block, "wall_frac"), 5),
                "eff_mean": round(_ev_stat(ev_block, "effort_mean"), 5),
                "mot_sat_frac": round(_ev_stat(ev_block, "mot_sat_frac"), 5),
                "food_sum": round(_ev_stat(ev_block, "food_sum"), 4),
                "pois_sum": round(_ev_stat(ev_block, "pois_sum"), 4),
            }
            if rj.get("j_life_std") is not None:
                trial_std = _opt_float(rj, "j_life_std", 5)
                if trial_std is not None:
                    submetrics["j_life_trial_std"] = trial_std
            ms_evals = rj.get("milestone_evals")
            if isinstance(ms_evals, dict):
                milestone_evals_out = ms_evals
                for gen_k, ms_doc in ms_evals.items():
                    if not isinstance(ms_doc, dict):
                        continue
                    ms_base = ms_doc.get("baseline") if isinstance(ms_doc.get("baseline"), dict) else {}
                    raw_ms = ms_doc.get("j_life_mean")
                    if raw_ms is None:
                        raw_ms = ms_doc.get("j_life")
                    if raw_ms is None:
                        raw_ms = ms_doc.get("J_life")
                    if raw_ms is None:
                        raw_ms = ms_base.get("J_life", ms_base.get("j_life"))
                    if raw_ms is not None:
                        ms_val = _finite(raw_ms, float("nan"))
                        if math.isfinite(ms_val):
                            submetrics[f"j_life_{gen_k}"] = round(ms_val, 5)
            wm_dict = rj.get("world_means", {})
            wm_raw = wm_dict.get("j_life", []) if isinstance(wm_dict, dict) else []
            wm_list = [
                float(x)
                for x in (wm_raw if isinstance(wm_raw, (list, tuple)) else [])
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            ]
            if wm_list:
                min_w = round(min(wm_list), 5)
                max_w = round(max(wm_list), 5)
                fail_frac = round(sum(1 for x in wm_list if x <= 0.0) / len(wm_list), 4)
            else:
                min_w = min_s
                max_w = max(s0_v, s1_v)
                fail_frac = 0.0
            stages = [s0_v, s1_v, min_s]
            aux_primary = rev_v
            aux_secondary = min_res
        else:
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

    # Live diagnostics & anatomy (handles V0-V5 and nested V5.1 `live_diagnostics.live_stats`)
    ld_top = rj.get("live_diagnostics") if isinstance(rj.get("live_diagnostics"), dict) else {}
    ls_top = rj.get("live_stats") if isinstance(rj.get("live_stats"), dict) else {}
    ld_inner = ld_top.get("live_stats") if isinstance(ld_top.get("live_stats"), dict) else {}
    ls = ls_top or ld_inner or ld_top or (lb_row.get("live_diag") if isinstance(lb_row.get("live_diag"), dict) else {}) or {}

    nf = rj.get("node_frac") or ld_top.get("node_frac") or [0.0, 0.0]
    nf_is_dict_without_frac = False
    if isinstance(nf, (list, tuple)):
        if spec.version_id == "v0":
            inh_pct = round(_finite(nf[3] if len(nf) >= 5 else 0.0) * 100.0, 2)
            exc_pct = round(_finite(nf[0] if len(nf) >= 1 else 0.0) * 100.0, 2)
        else:
            inh_pct = round(_finite(nf[1] if len(nf) >= 2 else 0.0) * 100.0, 2)
            exc_pct = round(_finite(nf[0] if len(nf) >= 1 else 0.0) * 100.0, 2)
    elif isinstance(nf, dict):
        if "inhib_frac" in nf or "exc_frac" in nf:
            inh_pct = round(_finite(nf.get("inhib_frac", 0.0)) * 100.0, 2)
            exc_pct = round(_finite(nf.get("exc_frac", 0.0)) * 100.0, 2)
        else:
            nf_is_dict_without_frac = True
            inh_raw = nf.get("inhib_fire_rates", nf.get("inhib_rates", rj.get("inhib_rates", rj.get("inhib_fire_rates"))))
            if isinstance(inh_raw, (list, tuple)) and inh_raw:
                inh_pct = round((sum(_finite(x) for x in inh_raw) / len(inh_raw)) * 100.0, 2)
            elif inh_raw is not None:
                inh_pct = round(_finite(inh_raw) * 100.0, 2)
            else:
                inh_pct = 0.0
            exc_pct = 0.0
    else:
        inh_pct = 0.0
        exc_pct = 0.0

    s2m_val = _opt_int(rj, "s2m_total_active")
    if s2m_val is None:
        s2m_val = _opt_int(ld_top, "s2m_total_active")
    if s2m_val is None:
        cnts = rj.get("active_s2m_node_counts") or ld_top.get("active_s2m_node_counts")
        if isinstance(cnts, (list, tuple)) and len(cnts) > 0:
            s2m_val = int(sum(int(x) for x in cnts))

    mot_dead = _pick_opt_float((ls, rj, ld_top), "mot_dead_port_frac", 4)
    if mot_dead is None:
        mot_dead = _opt_float(rj, "dead_motor_frac_2400", 4)

    has_live_diag = bool(ls) or ("firing_density" in rj) or ("firing_density" in ld_inner)
    glob_types_val = rj.get("glob_types") if "glob_types" in rj else ld_top.get("glob_types")
    live = {
        "has_live_diag": has_live_diag,
        "alive_frac": _pick_opt_float((ls, rj, ev_block), "alive_frac", 4),
        "firing_density": _pick_opt_float((ls, rj, ev_block), "firing_density", 4),
        "always_1_frac": _pick_opt_float((ls, rj, ev_block), "always_1_frac", 4),
        "sat_frac": _pick_opt_float((ls, rj, ev_block), "sat_frac", 4),
        "neg_neg_frac": _pick_opt_float((ls, rj, ev_block), "neg_neg_frac", 4),
        "dw_active_frac": _pick_opt_float((ls, rj, ev_block), "dw_active_frac", 4),
        "exc_pct": exc_pct,
        "inhib_pct": inh_pct,
        "s2m_total_active": s2m_val,
        "mot_types": list(rj.get("mot_types", ld_top.get("mot_types", []))),
        "glob_types": list(glob_types_val) if isinstance(glob_types_val, (list, tuple)) else [],
        "mot_dead_port_frac": mot_dead,
        "rewire_cnt": _pick_opt_float((ls, rj, ev_block), "rewire_cnt", 2),
        "rewire_to_active": _pick_opt_float((ls, rj, ev_block), "rewire_to_active", 2),
        "rewire_to_active_rate": _pick_opt_float((ls, rj, ev_block), "rewire_to_active_rate", 4),
        "active_pos": _pick_opt_float((ls, rj, ev_block), "active_pos", 4),
        "silent_zero": _pick_opt_float((ls, rj, ev_block), "silent_zero", 4),
        "final_active_pos": _pick_opt_float((ls, rj, ev_block), "final_active_pos", 4),
        "final_silent_zero": _pick_opt_float((ls, rj, ev_block), "final_silent_zero", 4),
    }
    for ir_k, aliases in (("inhib_rates", ("inhib_rates", "inhib_fire_rates")), ("inhib_rates_int", ("inhib_rates_int",))):
        ir_raw = None
        for ak in aliases:
            ir_raw = ls.get(ak)
            if ir_raw is None:
                ir_raw = rj.get(ak, ld_top.get(ak, ev_block.get(ak)))
            if ir_raw is not None:
                break
        if isinstance(ir_raw, (list, tuple)):
            live[ir_k] = [round(_finite(x), 4) for x in ir_raw]
        elif ir_raw is not None:
            live[ir_k] = round(_finite(ir_raw), 4)

    tlog = rj.get("train_log") if isinstance(rj.get("train_log"), dict) else {}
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
        final_inhib_frac=(None if nf_is_dict_without_frac else (inh_pct / 100.0)),
        final_exc_frac=(None if nf_is_dict_without_frac else (exc_pct / 100.0)),
    )

    adult_segs, adult_meta = _normalize_adult_segments(rj.get("adult_convergence", []))
    adult_summary = _classify_adult_regime(adult_segs)

    # Causal ablations (preserving exact V0-V5 values AND normalizing V5.1 `delta_j_life = base - abl` + `p_holm`)
    raw_abl = rj.get(adp._result_ablation_key, {})
    ablations: dict[str, dict[str, Any]] = {}
    for ak, av in raw_abl.items():
        if not isinstance(av, dict):
            continue
        if ak not in seen_abl_set:
            seen_abl_set.add(ak)
            seen_abl_keys.append(ak)
        ab_score = _finite(av.get(adp._ablation_score_key, av.get("j_life", av.get("J_life", 0.0))))
        if "delta" in av:
            ab_delta = _finite(av.get("delta", 0.0))
        elif "delta_j_life" in av:
            # V5.1 stores `delta_j_life = base_abl_mean - ab_mean`, invert sign so negative delta means loss
            ab_delta = -_finite(av.get("delta_j_life", 0.0))
        else:
            ab_delta = ab_score - primary_score
        ab_entry: dict[str, Any] = {
            "score": round(ab_score, 5),
            "delta": round(ab_delta, 5),
            "p_exact": float(av.get("p_exact", 1.0)),
        }
        if "p_holm" in av and av["p_holm"] is not None:
            ab_entry["p_holm"] = float(av["p_holm"])
        ablations[ak] = ab_entry

    f_plast = _normalize_fplast_block(rj, arm_spec, inh_pct=inh_pct, exc_pct=exc_pct)

    ex_key = f"{arm}_s{seed}"
    ex_file = rdir / f"{ex_key}_extra_exams.json"
    ex_file_v51 = rdir / "extra" / f"{ex_key}_extra.json"
    if ex_file.is_file():
        extra_exams = json.loads(ex_file.read_text(encoding="utf-8"))
    elif ex_file_v51.is_file():
        extra_exams = json.loads(ex_file_v51.read_text(encoding="utf-8"))
    else:
        extra_exams = summary_extras.get(ex_key)
    extra_summary = _build_extra_summary(
        extra_exams,
        score_format=spec.score_format,
        world_kind=spec.world_kind,
    )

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
    elif isinstance(rj.get("traj_sample"), dict) and (include_trajectories or spec.world_kind == "pond"):
        kinematics, traj_c = compute_v51_kinematics_and_compact_traj(
            rj["traj_sample"],
            total_ticks=int(rj.get("total_ticks", 7200)),
        )
        if include_trajectories:
            traj_compact = traj_c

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

    version_id, brain_id, world_id, op_id = _resolve_arm_orthogonal_ids(arm_spec, spec, rj, tlog)
    tags = set(arm_spec.filter_tags)
    tags.add(f"status_{trend_audit['status']}")
    tags.add(f"op_{op_id}")
    if adult_summary["regime"] != "none":
        tags.add(f"adult_{adult_summary['regime']}")

    ba_raw = rj.get("broadcast_audit")
    na_raw = rj.get("nuclei_audit")
    if na_raw is None and isinstance(ba_raw, dict):
        na_raw = ba_raw.get("nuclei_audit")

    record: dict[str, Any] = {
        "arm": arm,
        "version": spec.version_id,
        "version_id": version_id,
        "brain_id": brain_id,
        "world_id": world_id,
        "op_id": op_id,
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
        "broadcast_audit": ba_raw,
        "nuclei_audit": na_raw,
        "extra_exams": extra_exams,
        "extra_summary": extra_summary,
        "kinematics": kinematics,
        "curves": {"gens": gens, "series": series},
        "traj_compact": traj_compact,
    }
    if (is_satiety or is_homeostat or is_v51_layout) and milestone_evals_out is not None:
        record["milestone_evals"] = milestone_evals_out
    if is_satiety and satiety_preflight_out is not None:
        record["stage0_preflight"] = satiety_preflight_out
    spec_dict = _spec_to_dict(spec)
    b_data, o_data, w_data = _build_domain_split(
        record, spec_dict=spec_dict, arm_spec=arm_spec, rj=rj, tlog=tlog, adult_meta=adult_meta
    )
    record["brain_data"] = b_data
    record["ops_data"] = o_data
    record["world_data"] = w_data
    return record


def _finalize_version_payload(
    *,
    spec: CelltypeVersionSpec,
    arm_records: list[dict[str, Any]],
    seen_curve_keys: list[str],
    seen_abl_keys: list[str],
    summary_json: dict[str, Any],
    data_source: str,
) -> dict[str, Any]:
    arm_records.sort(key=lambda x: x["primary_score"], reverse=True)
    for idx, rec in enumerate(arm_records, 1):
        rec["rank"] = idx

    cat_order = {"evo": 0, "meta": 1, "param": 2, "anatomy": 3, "fplast": 4}
    curve_catalog = []
    for k in seen_curve_keys:
        lbl, cat = _CURVE_META.get(k, (k, "param"))
        curve_catalog.append({"key": k, "label": lbl, "category": cat})
    curve_catalog.sort(key=lambda c: (cat_order.get(c["category"], 9), seen_curve_keys.index(c["key"])))

    ablation_catalog = [{"key": k, "label": _ABLATION_LABELS.get(k, k)} for k in seen_abl_keys]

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

    seen_abl_set = set(seen_abl_keys)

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
        "data_source": data_source,
        "spec": _spec_to_dict(spec),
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
            "status": summary_json.get("stage0_preflight", {}).get("status", "passed" if summary_json.get("passed") else "unknown"),
            "gpu": summary_json.get("stage0_preflight", {}).get("gpu", summary_json.get("gpu_name", "")),
        },
        "arms": arm_records,
    }


def _collect_v51_run_payloads(rdir: Path) -> list[tuple[str, int, dict[str, Any]]]:
    """Discover V5.1 `eval/*.json` + `train_logs/*.json` or `*_results.json` payloads cleanly."""
    rfs = sorted(rdir.glob("*_results.json"))
    if rfs:
        out: list[tuple[str, int, dict[str, Any]]] = []
        for rf in rfs:
            rj = json.loads(rf.read_text(encoding="utf-8"))
            arm = str(rj.get("arm") or rf.name.replace("_s0_results.json", "").replace("_results.json", ""))
            seed = int(rj.get("train_seed", rj.get("seed", 0)))
            out.append((arm, seed, rj))
        return out

    # V5.1 `eval/` layout: pick `_final.json` (or highest eval_gen) per (arm, seed)
    eval_dir = rdir / "eval"
    tlog_dir = rdir / "train_logs"
    chosen_evals: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    milestones_by_key: dict[tuple[str, int], dict[str, Any]] = {}

    if eval_dir.is_dir():
        for ef in sorted(eval_dir.glob("*.json")):
            try:
                ej = json.loads(ef.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(ej, dict) or "baseline" not in ej:
                continue
            arm = str(ej.get("arm") or ef.stem.split("_s")[0])
            seed = int(ej.get("seed", 0))
            key = (arm, seed)
            is_final = ef.stem.endswith("_final")
            gen_val = int(ej.get("eval_gen", 999999 if is_final else 0))
            if not is_final:
                milestones_by_key.setdefault(key, {})[str(gen_val)] = ej.get("baseline", {})
            priority = 10_000_000 + gen_val if is_final else gen_val
            if key not in chosen_evals or priority > chosen_evals[key][0]:
                chosen_evals[key] = (priority, ej)

    # Load train_logs indexed by (arm, seed)
    tlogs_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if tlog_dir.is_dir():
        for tf in sorted(tlog_dir.glob("*.json")):
            try:
                tl = json.loads(tf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(tl, dict):
                continue
            arm = str(tl.get("v61_arm") or tl.get("v6_arm") or tl.get("v52_arm") or tl.get("v51_arm") or tl.get("arm") or tf.stem.split("_s")[0])
            seed = int(tl.get("train_seed", 0))
            tlogs_by_key[(arm, seed)] = tl

    results: list[tuple[str, int, dict[str, Any]]] = []
    all_keys = sorted(set(chosen_evals.keys()) | set(tlogs_by_key.keys()))
    for arm, seed in all_keys:
        if (arm, seed) in chosen_evals:
            rj = dict(chosen_evals[(arm, seed)][1])
        else:
            # Train log exists without eval yet
            tl = tlogs_by_key[(arm, seed)]
            rj = {
                "arm": arm,
                "seed": seed,
                "world_id": tl.get("world_id", tl.get("world_tag", "")),
                "op_id": tl.get("op_id", tl.get("ga_version", "")),
                "j_life_mean": tl.get("final_val_dev_score", 0.0),
                "j_life_std": 0.0,
                "baseline": {"J_life": tl.get("final_val_dev_score", 0.0)},
                "ablations": {},
                "live_diagnostics": tl.get("selected_dev_stats") or {},
                "glu4_audit": tl.get("glu4_audit"),
                "broadcast_audit": tl.get("broadcast_audit"),
                "nuclei_audit": tl.get("nuclei_audit"),
            }
        if (arm, seed) in tlogs_by_key and "train_log" not in rj:
            rj["train_log"] = tlogs_by_key[(arm, seed)]
        if (arm, seed) in milestones_by_key and "milestone_evals" not in rj:
            rj["milestone_evals"] = milestones_by_key[(arm, seed)]
        results.append((arm, seed, rj))
    if not results:
        for sum_cand in (
            rdir / "v61_summary.json",
            rdir / "summary" / "v61_summary.json",
            rdir / "v6_summary.json",
            rdir / "summary" / "v6_summary.json",
        ):
            if not sum_cand.is_file():
                continue
            try:
                sdoc = json.loads(sum_cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(sdoc, dict):
                continue
            per_arm = sdoc.get("per_arm")
            if isinstance(per_arm, dict) and per_arm:
                for arm_k, arm_blk in per_arm.items():
                    runs_blk = arm_blk.get("runs") if isinstance(arm_blk, dict) else None
                    if isinstance(runs_blk, dict) and runs_blk:
                        for seed_k, run_doc in sorted(runs_blk.items()):
                            if isinstance(run_doc, dict):
                                rj = dict(run_doc)
                                rj.setdefault("arm", str(arm_k))
                                rj.setdefault("seed", int(run_doc.get("seed", seed_k)))
                                if sdoc.get("world_id") and "world_id" not in rj:
                                    rj["world_id"] = sdoc["world_id"]
                                if sdoc.get("op_id") and "op_id" not in rj:
                                    rj["op_id"] = sdoc["op_id"]
                                results.append((str(arm_k), int(rj["seed"]), rj))
                if results:
                    break
            lb = sdoc.get("leaderboard")
            if isinstance(lb, list):
                for row in lb:
                    if isinstance(row, dict) and row.get("arm"):
                        arm_k = str(row["arm"])
                        seed_i = int(row.get("best_seed", row.get("seed", 0)))
                        results.append(
                            (
                                arm_k,
                                seed_i,
                                {
                                    "arm": arm_k,
                                    "seed": seed_i,
                                    "j_life": row.get("J_life", row.get("j_life")),
                                    "baseline": dict(row),
                                    "ablations": dict(row.get("ablations_summary") or {}),
                                    "live_diagnostics": dict(row.get("live_diagnostics") or {}),
                                    "milestone_evals": dict(row.get("milestone_evals") or {}),
                                },
                            )
                        )
                if results:
                    break
    return results


_PREFLIGHT_RELPATHS: tuple[str, ...] = (
    "preflight.json",
    "stage0_preflight.json",
    "logs/autodl_stage0_preflight.json",
)


def _find_preflight_file(rdir: Path) -> Path | None:
    """Return the first Stage-0 preflight JSON found inside `rdir`, if any."""
    for rel in _PREFLIGHT_RELPATHS:
        cand = rdir / rel
        if cand.is_file():
            return cand
    return None


def _uses_subdir_eval_layout(spec: CelltypeVersionSpec, rdir: Path) -> bool:
    """Return True when `rdir` uses the `eval/` + `train_logs/` subdirectory layout."""
    return (spec.version_id in ("v51", "v52", "v6", "v61")) or (
        (rdir / "eval").is_dir() and not any(rdir.glob("*_results.json"))
    )


def _resolve_v52_runs_dir(root: Path, default_relpath: str = "data/celltype-graph/v52_g4_runs") -> Path:
    """Prefer `data/celltype-graph/v52_10k_runs` when present for V5.2, falling back to `v52_g4_runs`."""
    cand_10k = root / "data" / "celltype-graph" / "v52_10k_runs"
    cand_g4 = root / default_relpath
    if _has_disk_results(cand_10k, "v52"):
        return cand_10k
    if _has_disk_results(cand_g4, "v52"):
        return cand_g4
    if cand_10k.is_dir() and (_find_preflight_file(cand_10k) is not None or not cand_g4.is_dir()):
        return cand_10k
    return cand_g4


def _resolve_default_runs_dir(root: Path, vid: str, spec: CelltypeVersionSpec) -> Path:
    """Resolve default runs directory for `vid`, preferring `v52_10k_runs` for V5.2."""
    if vid == "v52":
        return _resolve_v52_runs_dir(root, spec.default_runs_relpath)
    if vid == "v6":
        return root / "data" / "celltype-graph" / "v6_runs"
    if vid == "v61":
        return root / "data" / "celltype-graph" / "v61_runs"
    return root / spec.default_runs_relpath


def _resolve_v52_runtime_spec(
    spec: CelltypeVersionSpec,
    payloads: list[tuple[str, int, dict[str, Any]]],
    summary_lb: dict[str, Any] | None = None,
) -> CelltypeVersionSpec:
    """Return a non-mutating copy of the V5.2 spec reflecting actual loaded gens and milestones."""
    observed_gens: list[int] = []
    observed_milestones: set[int] = set()
    for _arm, _seed, rj in payloads:
        tl = rj.get("train_log") if isinstance(rj.get("train_log"), dict) else {}
        for cand in (
            _opt_int(tl, "evo_gens"),
            _opt_int(rj, "eval_gen"),
            _opt_int(rj, "evo_gens"),
        ):
            if cand is not None and cand > 0:
                observed_gens.append(cand)
        gl = tl.get("gen_log")
        if isinstance(gl, list) and gl and isinstance(gl[-1], dict):
            last_g = _opt_int(gl[-1], "gen")
            if last_g is not None and last_g > 0:
                observed_gens.append(last_g)
        ms_evals = rj.get("milestone_evals")
        if isinstance(ms_evals, dict):
            for mk in ms_evals.keys():
                try:
                    mg = int(mk)
                except (TypeError, ValueError):
                    continue
                if mg > 0:
                    observed_milestones.add(mg)

    if not observed_milestones and isinstance(summary_lb, dict):
        for row in summary_lb.values():
            if not isinstance(row, dict):
                continue
            for rk in row.keys():
                if isinstance(rk, str) and rk.startswith("j_life_"):
                    suffix = rk[len("j_life_") :]
                    if suffix.isdigit() and int(suffix) > 0:
                        observed_milestones.add(int(suffix))

    actual_gens = max(observed_gens) if observed_gens else spec.default_evo_gens
    actual_milestones = tuple(sorted(observed_milestones)) if observed_milestones else spec.eval_milestones

    subtitle = spec.subtitle
    gen_pat = f"× {spec.default_evo_gens} 代"
    if gen_pat in subtitle:
        subtitle = subtitle.replace(gen_pat, f"× {actual_gens} 代")
    elif not subtitle.endswith(f"{actual_gens} 代"):
        subtitle = f"{subtitle} × {actual_gens} 代"

    if actual_milestones:
        ms_str = ", ".join(str(g) for g in actual_milestones)
        hardware_summary = f"4×48 ga_spatial × {actual_gens} 代 ({len(actual_milestones)}×eval milestones: {ms_str})"
    else:
        hardware_summary = f"4×48 ga_spatial × {actual_gens} 代"

    return replace(
        spec,
        default_evo_gens=actual_gens,
        eval_milestones=actual_milestones,
        subtitle=subtitle,
        hardware_summary=hardware_summary,
    )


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
    rdir = Path(runs_dir) if runs_dir is not None else _resolve_default_runs_dir(root, spec.version_id, spec)
    if not rdir.is_dir():
        raise FileNotFoundError(f"Runs directory for {spec.version_id} not found: {rdir}")

    summary_path = _find_summary_file(rdir, spec)
    summary_json: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path is not None else {}
    )
    if not summary_json and (rdir / "preflight.json").is_file():
        summary_json = json.loads((rdir / "preflight.json").read_text(encoding="utf-8"))
    if not isinstance(summary_json.get("stage0_preflight"), dict) or not summary_json.get("stage0_preflight"):
        pf_dict: dict[str, Any] | None = (
            summary_json["preflight"] if isinstance(summary_json.get("preflight"), dict) else None
        )
        if pf_dict is None:
            pf_cand = _find_preflight_file(rdir)
            if pf_cand is not None:
                try:
                    loaded_pf = json.loads(pf_cand.read_text(encoding="utf-8"))
                except Exception:
                    loaded_pf = None
                if isinstance(loaded_pf, dict):
                    pf_dict = loaded_pf
        if isinstance(pf_dict, dict):
            pf_norm = dict(pf_dict)
            if "status" not in pf_norm:
                pf_norm["status"] = "passed" if pf_norm.get("passed") else "unknown"
            if "gpu" not in pf_norm:
                pf_gpu = pf_norm.get("gpu_name") or ""
                if not pf_gpu and isinstance(pf_norm.get("benchmark"), dict):
                    for b_entry in pf_norm["benchmark"].values():
                        if isinstance(b_entry, dict) and b_entry.get("gpu"):
                            pf_gpu = str(b_entry["gpu"])
                            break
                pf_norm["gpu"] = pf_gpu
            summary_json["stage0_preflight"] = pf_norm
    summary_lb = {row["arm"]: row for row in summary_json.get("leaderboard", []) if "arm" in row}
    summary_extras = summary_json.get("top_k_extra_exams") or summary_json.get("top3_extra_exams") or {}

    has_multi_wire = len({a.wire_mode for a in adp.arms.values()}) > 1
    has_multi_readout = len({a.readout_mode for a in adp.arms.values()}) > 1
    has_multi_port = len({a.port_mode for a in adp.arms.values()}) > 1
    has_multi_types = len({tuple(a.allowed_types) for a in adp.arms.values()}) > 1

    arm_records: list[dict[str, Any]] = []
    seen_curve_keys: list[str] = []
    seen_curve_set: set[str] = set()
    seen_abl_keys: list[str] = []
    seen_abl_set: set[str] = set()

    is_v51_layout = _uses_subdir_eval_layout(spec, rdir)
    if is_v51_layout:
        payloads = _collect_v51_run_payloads(rdir)
    else:
        payloads = []
        for rf in sorted(rdir.glob("*_results.json")):
            rj = json.loads(rf.read_text(encoding="utf-8"))
            arm = str(rj.get("arm") or rf.name.replace("_s0_results.json", "").replace("_results.json", ""))
            seed = int(rj.get("train_seed", rj.get("seed", 0)))
            payloads.append((arm, seed, rj))

    if spec.version_id == "v52" and is_v51_layout and payloads:
        spec = _resolve_v52_runtime_spec(spec, payloads, summary_lb=summary_lb)

    for arm, seed, rj in payloads:
        if arm in adp.arms:
            arm_spec = adp.arms[arm]
        else:
            arm_spec = CelltypeArmSpec(
                arm_id=arm,
                version_id=spec.version_id,
                short_label=_short_arm_label(arm),
                genome_dim=int(rj.get("config", {}).get("genome_dim", len(rj.get("raw_genome", [])) or 412)),
                body_mode=str(rj.get("body", rj.get("body_mode", rj.get("config", {}).get("body_mode", spec.version_id)))),
                act_mode=str(rj.get("act", rj.get("act_mode", rj.get("config", {}).get("act_mode", "bitanh")))),
                trace_mode=str(rj.get("trace", rj.get("config", {}).get("trace_mode", "state"))),
                plast_mode=str(rj.get("plast", rj.get("plast_mode", "hand"))),
                readout_mode=str(rj.get("config", {}).get("readout", "direct_muscle")),
                port_mode=str(rj.get("config", {}).get("port_mode", "typed")),
                allowed_types=tuple(int(t) for t in rj.get("config", {}).get("allowed_types", (0, 1))),
                filter_tags=(spec.version_id,),
                wire_mode=str(rj.get("wire", rj.get("wire_mode", rj.get("config", {}).get("wire_mode", "static")))),
                brain_id=str(rj.get("brain_id", spec.default_brain_id)),
                world_id=str(rj.get("world_id", spec.default_world_id)),
                op_id=str(rj.get("op_id", rj.get("ga_version", spec.default_op_id))),
            )

        rec = _build_arm_record_common(
            rj=rj,
            arm=arm,
            seed=seed,
            arm_spec=arm_spec,
            spec=spec,
            adp=adp,
            rdir=rdir,
            summary_lb=summary_lb,
            summary_extras=summary_extras,
            include_trajectories=include_trajectories,
            traj_stride_downsample=traj_stride_downsample,
            seen_curve_keys=seen_curve_keys,
            seen_curve_set=seen_curve_set,
            seen_abl_keys=seen_abl_keys,
            seen_abl_set=seen_abl_set,
            has_multi_wire=has_multi_wire,
            has_multi_readout=has_multi_readout,
            has_multi_port=has_multi_port,
            has_multi_types=has_multi_types,
            is_v51_layout=is_v51_layout,
        )
        arm_records.append(rec)

    return _finalize_version_payload(
        spec=spec,
        arm_records=arm_records,
        seen_curve_keys=seen_curve_keys,
        seen_abl_keys=seen_abl_keys,
        summary_json=summary_json,
        data_source="disk_runs",
    )


def _normalize_frozen_version(vid: str, frozen_v: dict[str, Any]) -> dict[str, Any]:
    """Enrich a version loaded from frozen unified summary JSON with orthogonal metadata & domain splits."""
    spec_dict = dict(frozen_v.get("spec") or {})
    adp = CELLTYPE_REGISTRY.get(vid)
    if adp is not None:
        spec_dict.setdefault("default_brain_id", adp.spec.default_brain_id)
        spec_dict.setdefault("default_world_id", adp.spec.default_world_id)
        spec_dict.setdefault("default_op_id", adp.spec.default_op_id)

    abl_keys: list[str] = []
    abl_seen: set[str] = set()
    enriched_arms: list[dict[str, Any]] = []
    for raw_arm in frozen_v.get("arms", []):
        arm = dict(raw_arm)
        arm.setdefault("version", vid)
        arm.setdefault("version_id", vid)
        arm.setdefault("brain_id", spec_dict.get("default_brain_id", f"celltype_{vid}"))
        arm.setdefault("world_id", spec_dict.get("default_world_id", "pond_v3" if spec_dict.get("world_kind") == "pond" else "ep3_a4"))
        arm.setdefault("op_id", spec_dict.get("default_op_id", "meta4i_v3"))
        arm.setdefault("curves", {"gens": [], "series": {}})
        arm.setdefault("adult_convergence", [])
        arm.setdefault("traj_compact", None)
        for ak in (arm.get("ablations") or {}).keys():
            if ak not in abl_seen:
                abl_seen.add(ak)
                abl_keys.append(ak)
        arm_spec = adp.arms.get(arm["arm"]) if adp is not None else None
        b_data, o_data, w_data = _build_domain_split(
            arm, spec_dict=spec_dict, arm_spec=arm_spec, rj={}, tlog={}, adult_meta=None
        )
        arm["brain_data"] = b_data
        arm["ops_data"] = o_data
        arm["world_data"] = w_data
        enriched_arms.append(arm)

    return {
        "data_source": "frozen_summary",
        "spec": spec_dict,
        "overview": dict(frozen_v.get("overview") or {}),
        "curve_catalog": list(frozen_v.get("curve_catalog") or []),
        "ablation_catalog": list(frozen_v.get("ablation_catalog") or [{"key": k, "label": _ABLATION_LABELS.get(k, k)} for k in abl_keys]),
        "factorial": dict(frozen_v.get("factorial") or {}),
        "stage0_preflight": dict(frozen_v.get("stage0_preflight") or {}),
        "arms": enriched_arms,
    }


def _load_custom_evo_dir(
    sub_dir: Path,
    *,
    include_trajectories: bool = True,
    traj_stride_downsample: int = 3,
) -> tuple[str, dict[str, Any]] | None:
    """Load custom `data/evo/<subdir>` runs produced by the unified `evo` orchestrator."""
    rfs = sorted(sub_dir.glob("*_results.json"))
    eval_dir = sub_dir / "eval"
    has_eval = eval_dir.is_dir() and any(eval_dir.glob("*.json"))
    if not rfs and not has_eval:
        return None

    ver_id = f"evo_{sub_dir.name}".lower()
    if rfs:
        first = json.loads(rfs[0].read_text(encoding="utf-8"))
    else:
        first_ef = sorted(eval_dir.glob("*.json"))[0]
        first = json.loads(first_ef.read_text(encoding="utf-8"))

    w_kind = "pond" if ("j_life" in first or "j_life_mean" in first or "baseline" in first or "eval_7200" in first) else "ep3"
    spec = CelltypeVersionSpec(
        version_id=ver_id,
        display_name=f"EVO · {sub_dir.name}",
        subtitle=f"自定义正交实验运行目录 data/evo/{sub_dir.name}",
        world_family=str(first.get("world_id", "pond_v5" if w_kind == "pond" else "ep3_a4")),
        primary_metric_key="J_life" if "baseline" in first else ("j_life" if w_kind == "pond" else "mix_exam_acc"),
        primary_metric_label="J_life" if w_kind == "pond" else "MIX-2400",
        score_format="score" if w_kind == "pond" else "pct",
        random_baseline=0.0 if w_kind == "pond" else 0.25,
        evo_score_baseline=0.0 if w_kind == "pond" else -0.50,
        default_evo_gens=int(first.get("evo_gens", 2560)),
        default_runs_relpath=str(sub_dir),
        doc_relpath="docs/design.md",
        cell_types=("Exc", "Inhib"),
        has_microticks=(w_kind != "pond"),
        has_fplast=True,
        has_adult_convergence=(w_kind == "pond"),
        has_trajectories=(w_kind == "pond"),
        dim_summary=str(first.get("genome_dim", "412")) + "D",
        hardware_summary=str(first.get("worker_gpu", "Local/AutoDL")),
        world_kind=w_kind,
        stage_labels=("S0", "S1", "S2") if w_kind == "pond" else ("Ep0", "Ep1", "Ep2"),
        aux_metric_label="Rev240 / MinS" if w_kind == "pond" else "MinEp / MIX-1200",
        ablation_heat_scale=0.08 if w_kind == "pond" else 0.12,
        default_brain_id=str(first.get("brain_id", "celltype_v5")),
        default_world_id=str(first.get("world_id", "pond_homeostat" if w_kind == "pond" else "ep3_a4")),
        default_op_id=str(first.get("op_id", first.get("ga_version", "ga_natural"))),
    )
    adp = CelltypeVersionAdapter(
        spec=spec,
        arms={},
        arm_order=(),
        _init_genome_fn=lambda _a: torch.zeros(1),
        _zero_degen_fn=lambda _a, _bg: torch.zeros(1),
        _decode_fn=lambda _a, g: {"raw": g},
        _develop_fn=lambda _a, _g, **_kw: {},
        _g4_main=lambda _argv=None: 0,
        _summary_eval_key="j_life" if w_kind == "pond" else "mix_2400",
        _result_eval_key="baseline" if "baseline" in first else ("eval_7200" if w_kind == "pond" else "eval_2400"),
        _result_ablation_key="ablations" if "ablations" in first else "ablations_2400",
        _ablation_score_key="abl_j_life" if "baseline" in first else ("j_life" if w_kind == "pond" else "mix_exam_acc"),
    )

    payloads = _collect_v51_run_payloads(sub_dir)
    if not payloads:
        return None

    arm_records: list[dict[str, Any]] = []
    seen_curve_keys: list[str] = []
    seen_curve_set: set[str] = set()
    seen_abl_keys: list[str] = []
    seen_abl_set: set[str] = set()

    for arm, seed, rj in payloads:
        arm_spec = CelltypeArmSpec(
            arm_id=arm,
            version_id=ver_id,
            short_label=_short_arm_label(arm),
            genome_dim=int(rj.get("genome_dim", len(rj.get("raw_genome", [])) or 412)),
            body_mode=str(rj.get("body", rj.get("body_mode", "fish"))),
            act_mode=str(rj.get("act", rj.get("act_mode", "postanh"))),
            trace_mode=str(rj.get("trace", "state")),
            plast_mode=str(rj.get("plast", rj.get("plast_mode", "glu4"))),
            readout_mode="wall_2x4",
            port_mode="fixed",
            allowed_types=(0, 1),
            filter_tags=(ver_id,),
            wire_mode=str(rj.get("wire", rj.get("wire_mode", "rewire"))),
            brain_id=str(rj.get("brain_id", spec.default_brain_id)),
            world_id=str(rj.get("world_id", spec.default_world_id)),
            op_id=str(rj.get("op_id", rj.get("ga_version", spec.default_op_id))),
        )
        rec = _build_arm_record_common(
            rj=rj,
            arm=arm,
            seed=seed,
            arm_spec=arm_spec,
            spec=spec,
            adp=adp,
            rdir=sub_dir,
            summary_lb={},
            summary_extras={},
            include_trajectories=include_trajectories,
            traj_stride_downsample=traj_stride_downsample,
            seen_curve_keys=seen_curve_keys,
            seen_curve_set=seen_curve_set,
            seen_abl_keys=seen_abl_keys,
            seen_abl_set=seen_abl_set,
            has_multi_wire=True,
            has_multi_readout=False,
            has_multi_port=False,
            has_multi_types=False,
            is_v51_layout=has_eval,
        )
        arm_records.append(rec)

    payload = _finalize_version_payload(
        spec=spec,
        arm_records=arm_records,
        seen_curve_keys=seen_curve_keys,
        seen_abl_keys=seen_abl_keys,
        summary_json={},
        data_source="evo_disk_runs",
    )
    return ver_id, payload


def load_spec_catalogs(repo_root: Path | None = None) -> dict[str, Any]:
    """Return unified Brain / World / Op spec catalogs, enriching from `experiments.evo.{brains,worlds,ops}` when present."""
    root = repo_root or REPO_ROOT
    brains = {k: dict(v) for k, v in _DEFAULT_BRAIN_CATALOG.items()}
    worlds = {k: dict(v) for k, v in _DEFAULT_WORLD_CATALOG.items()}
    ops = {k: dict(v) for k, v in _DEFAULT_OP_CATALOG.items()}

    # Dynamically merge live registered specs if Wave-1 sibling packages exist
    try:
        brains_mod = _lazy_import("experiments.evo.brains")
        if hasattr(brains_mod, "list_brains"):
            for b in brains_mod.list_brains():
                sp = getattr(b, "spec", b)
                bid = getattr(sp, "brain_id", None)
                if bid:
                    brains[bid] = {**brains.get(bid, {}), **_json_sanitize(sp)}
    except Exception:
        pass

    try:
        worlds_mod = _lazy_import("experiments.evo.worlds")
        if hasattr(worlds_mod, "list_worlds"):
            for w in worlds_mod.list_worlds():
                sp = getattr(w, "spec", w)
                wid = getattr(sp, "world_id", None)
                if wid:
                    worlds[wid] = {**worlds.get(wid, {}), **_json_sanitize(sp)}
    except Exception:
        pass

    try:
        ops_mod = _lazy_import("experiments.evo.ops")
        if hasattr(ops_mod, "list_op_specs"):
            for sp in ops_mod.list_op_specs():
                oid = getattr(sp, "op_id", None)
                if oid:
                    ops[oid] = {**ops.get(oid, {}), **_json_sanitize(sp)}
        elif hasattr(ops_mod, "OP_REGISTRY"):
            for oid, entry in ops_mod.OP_REGISTRY.items():
                sp = getattr(entry, "spec", entry)
                if oid:
                    ops[oid] = {**ops.get(oid, {}), **_json_sanitize(sp)}
    except Exception:
        pass

    # Attach V5.1 / V5.2 Stage-0 preflight baselines if available on disk
    pending_versions: dict[str, Any] = {}
    v51_rdir = root / "data" / "celltype-graph" / "v51_g4_runs"
    v51_pf = v51_rdir / "preflight.json"
    v51_autodl_pf = v51_rdir / "logs" / "autodl_stage0_preflight.json"
    pf_path = v51_pf if v51_pf.is_file() else (v51_autodl_pf if v51_autodl_pf.is_file() else None)
    v51_trained = _has_disk_results(v51_rdir, "v51")
    if pf_path is not None:
        try:
            pf = json.loads(pf_path.read_text(encoding="utf-8"))
            if v51_trained:
                v51_status = "trained"
            elif pf.get("passed"):
                v51_status = "stage0_passed_untrained"
            else:
                v51_status = "stage0_pending"
            cuda_par = pf.get("cuda_parity")
            if not isinstance(cuda_par, dict) and isinstance(pf.get("details"), dict):
                cuda_par = pf["details"].get("v51_cuda_parity")
            kern_res = pf.get("kernel_resources")
            if kern_res is None and isinstance(pf.get("details"), dict):
                kern_res = pf["details"].get("v51_kernel_resources")
            pending_versions["v51"] = {
                "version_id": "v51",
                "display_name": CELLTYPE_REGISTRY["v51"].spec.display_name,
                "status": v51_status,
                "arms": list(CELLTYPE_REGISTRY["v51"].arm_order),
                "pond_baselines": pf.get("pond_baselines"),
                "gen0_lif_survival": pf.get("gen0_lif_survival"),
                "cuda_parity": {
                    k: cuda_par.get(k)
                    for k in ("passed", "n_ablations", "max_pos_diff", "max_rew_diff", "max_W_diff", "chunk_state_diff", "dual_perm_max_diff")
                }
                if isinstance(cuda_par, dict)
                else None,
                "kernel_resources": kern_res,
                "benchmark": pf.get("benchmark"),
                "wall_sec": pf.get("wall_sec"),
            }
        except Exception:
            pass
    elif v51_trained:
        pending_versions["v51"] = {
            "version_id": "v51",
            "display_name": CELLTYPE_REGISTRY["v51"].spec.display_name,
            "status": "trained",
            "arms": list(CELLTYPE_REGISTRY["v51"].arm_order),
        }

    v52_rdir = _resolve_v52_runs_dir(root)
    v52_pf_path = _find_preflight_file(v52_rdir)
    v52_trained = _has_disk_results(v52_rdir, "v52")
    if v52_pf_path is not None and not v52_trained:
        try:
            pf52 = json.loads(v52_pf_path.read_text(encoding="utf-8"))
            v52_status = "stage0_passed_untrained" if pf52.get("passed") else "stage0_pending"
            cuda_par52 = pf52.get("cuda_parity")
            if not isinstance(cuda_par52, dict) and isinstance(pf52.get("details"), dict):
                cuda_par52 = pf52["details"].get("v52_cuda_parity")
            kern_res52 = pf52.get("kernel_resources")
            if kern_res52 is None and isinstance(pf52.get("details"), dict):
                kern_res52 = pf52["details"].get("v52_kernel_resources")
            pending_versions["v52"] = {
                "version_id": "v52",
                "display_name": CELLTYPE_REGISTRY["v52"].spec.display_name,
                "status": v52_status,
                "arms": list(CELLTYPE_REGISTRY["v52"].arm_order),
                "pond_baselines": pf52.get("pond_baselines"),
                "gen0_lif_survival": pf52.get("gen0_lif_survival"),
                "cuda_parity": {
                    k: cuda_par52.get(k)
                    for k in ("passed", "n_ablations", "max_pos_diff", "max_rew_diff", "max_W_diff", "chunk_state_diff", "dual_perm_max_diff")
                }
                if isinstance(cuda_par52, dict)
                else None,
                "kernel_resources": kern_res52,
                "grid_shape": pf52.get("spatial_grid") or pf52.get("grid_shape"),
                "benchmark": pf52.get("benchmark"),
                "wall_sec": pf52.get("wall_sec"),
            }
        except Exception:
            pass

    v6_rdir = root / "data" / "celltype-graph" / "v6_runs"
    v6_pf_path = _find_preflight_file(v6_rdir)
    v6_trained = _has_disk_results(v6_rdir, "v6")
    if v6_pf_path is not None and not v6_trained:
        try:
            pf6 = json.loads(v6_pf_path.read_text(encoding="utf-8"))
            v6_adp = _get_v6_adapter()
            pending_versions["v6"] = {
                "version_id": "v6",
                "display_name": v6_adp.spec.display_name,
                "status": "stage0_passed_untrained" if pf6.get("passed") else "stage0_pending",
                "arms": list(v6_adp.arm_order),
                "pond_baselines": pf6.get("pond_baselines"),
                "gen0_lif_survival": pf6.get("gen0_lif_survival"),
                "grid_shape": pf6.get("spatial_grid") or pf6.get("grid_shape"),
                "benchmark": pf6.get("benchmark"),
                "wall_sec": pf6.get("wall_sec"),
            }
        except Exception:
            pass

    v61_rdir = root / "data" / "celltype-graph" / "v61_runs"
    v61_pf_path = _find_preflight_file(v61_rdir)
    v61_trained = _has_disk_results(v61_rdir, "v61")
    if v61_pf_path is not None and not v61_trained:
        try:
            pf61 = json.loads(v61_pf_path.read_text(encoding="utf-8"))
            v61_adp = _get_v61_adapter()
            pending_versions["v61"] = {
                "version_id": "v61",
                "display_name": v61_adp.spec.display_name,
                "status": "stage0_passed_untrained" if pf61.get("passed") else "stage0_pending",
                "arms": list(v61_adp.arm_order),
                "pond_baselines": pf61.get("pond_baselines"),
                "gen0_lif_survival": pf61.get("gen0_lif_survival"),
                "world_sens_diff": pf61.get("world_sens_diff"),
                "diamond_topology": pf61.get("diamond_topology"),
                "grid_shape": pf61.get("spatial_grid") or pf61.get("grid_shape"),
                "benchmark": pf61.get("benchmark"),
                "wall_sec": pf61.get("wall_sec"),
            }
        except Exception:
            pass

    return {
        "brains": brains,
        "worlds": worlds,
        "ops": ops,
        "pending_versions": pending_versions,
    }


def _has_disk_results(candidate: Path, vid: str) -> bool:
    if not candidate.is_dir():
        return False
    if any(candidate.glob("*_results.json")):
        return True
    if vid in ("v51", "v52", "v6", "v61"):
        ev_dir = candidate / "eval"
        tl_dir = candidate / "train_logs"
        if ev_dir.is_dir() and any(ev_dir.glob("*.json")):
            return True
        if tl_dir.is_dir() and any(tl_dir.glob("*.json")):
            return True
        if vid == "v6" and (
            (candidate / "v6_summary.json").is_file()
            or (candidate / "summary" / "v6_summary.json").is_file()
        ):
            return True
        if vid == "v61" and (
            (candidate / "v61_summary.json").is_file()
            or (candidate / "summary" / "v61_summary.json").is_file()
        ):
            return True
    return False


def load_all_versions(
    *,
    versions: Sequence[str] | None = None,
    extra_runs: dict[str, Path | str] | None = None,
    repo_root: Path | str | None = None,
    include_trajectories: bool = True,
    traj_stride_downsample: int = 3,
    include_frozen_fallback: bool = True,
    include_evo_runs: bool = True,
) -> dict[str, Any]:
    """Load and bundle all available experiment versions using dual-source resolution."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    req_versions = [str(v).strip().lower() for v in versions] if versions is not None else list(list_versions())
    overrides = extra_runs or {}
    loaded: dict[str, Any] = {}
    order: list[str] = []

    frozen_cache: dict[str, Any] | None = None
    frozen_path = root / "docs" / "evidence" / "celltype-graph-v5" / "celltype_v0_v5_unified_summary.json"

    for vid in req_versions:
        rdir = overrides.get(vid)
        adp = get_version_adapter(vid)
        if rdir is not None:
            cand_p = Path(rdir)
            candidate = cand_p if (cand_p.is_absolute() or cand_p.exists()) else (root / cand_p)
        else:
            candidate = _resolve_default_runs_dir(root, vid, adp.spec)
        if _has_disk_results(candidate, vid):
            loaded[vid] = load_version_dataset(
                vid,
                runs_dir=candidate,
                repo_root=root,
                include_trajectories=include_trajectories,
                traj_stride_downsample=traj_stride_downsample,
            )
            order.append(vid)
        elif include_frozen_fallback and vid in ("v0", "v1", "v2", "v3", "v4", "v5") and frozen_path.is_file():
            if frozen_cache is None:
                frozen_cache = json.loads(frozen_path.read_text(encoding="utf-8"))
            f_ver = (frozen_cache.get("versions") or {}).get(vid)
            if isinstance(f_ver, dict) and f_ver.get("arms"):
                loaded[vid] = _normalize_frozen_version(vid, f_ver)
                order.append(vid)

    # Optional V6 / V6.1 disk scans (`data/celltype-graph/v{6,61}_runs` or explicit `extra_runs`)
    for opt_vid, get_opt_adp in (("v6", _get_v6_adapter), ("v61", _get_v61_adapter)):
        if (versions is None or opt_vid in overrides) and opt_vid not in loaded:
            opt_adp = get_opt_adp()
            opt_override = overrides.get(opt_vid)
            if opt_override is not None:
                cand_p = Path(opt_override)
                opt_cand = cand_p if (cand_p.is_absolute() or cand_p.exists()) else (root / cand_p)
            else:
                opt_cand = _resolve_default_runs_dir(root, opt_vid, opt_adp.spec)
            if _has_disk_results(opt_cand, opt_vid):
                loaded[opt_vid] = load_version_dataset(
                    opt_vid,
                    runs_dir=opt_cand,
                    repo_root=root,
                    include_trajectories=include_trajectories,
                    traj_stride_downsample=traj_stride_downsample,
                )
                order.append(opt_vid)

    # Scan custom `data/evo/*` run directories when requested and not restricted to explicit subset
    if include_evo_runs and versions is None:
        evo_dir = root / "data" / "evo"
        if evo_dir.is_dir():
            for sub in sorted(evo_dir.iterdir()):
                if not sub.is_dir() or sub.name.startswith(("_", ".")):
                    continue
                res = _load_custom_evo_dir(
                    sub,
                    include_trajectories=include_trajectories,
                    traj_stride_downsample=traj_stride_downsample,
                )
                if res is not None:
                    ev_vid, ev_payload = res
                    if ev_vid not in loaded:
                        loaded[ev_vid] = ev_payload
                        order.append(ev_vid)

    return {
        "schema": "celltype_graph_unified_v1",
        "version_order": order,
        "versions": loaded,
        "catalogs": load_spec_catalogs(root),
    }


def extract_canonical_82_baseline(dataset: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical V0–V5 baseline payload matching Wave-0 snapshot hash schema."""
    base_order = [v for v in ("v0", "v1", "v2", "v3", "v4", "v5") if v in dataset.get("versions", {})]
    versions_out: dict[str, Any] = {}
    total = 0
    for vid in base_order:
        arms = dataset["versions"][vid].get("arms", [])
        total += len(arms)
        versions_out[vid] = {
            "n_arms": len(arms),
            "arm_order": [a["arm"] for a in arms],
            "arms": [
                {
                    "arm": a["arm"],
                    "primary_score": a["primary_score"],
                    "primary_std": a["primary_std"],
                    "rank": a["rank"],
                    "genome_dim": a["genome_dim"],
                }
                for a in arms
            ],
        }
    return {
        "schema": "celltype_graph_unified_v1",
        "version_order": base_order,
        "total_arms": total,
        "versions": versions_out,
    }


def canonical_82_sha256(dataset: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over the V0–V5 82-arm baseline payload."""
    payload = extract_canonical_82_baseline(dataset)
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def export_frozen_summary(dataset: dict[str, Any], out_path: Path | str) -> Path:
    """Strip heavy per-tick/per-gen curves and write a compact frozen JSON archive."""
    compact_versions: dict[str, Any] = {}
    for vid, vdata in dataset.get("versions", {}).items():
        compact_arms = []
        for arm in vdata.get("arms", []):
            row = {
                k: v
                for k, v in arm.items()
                if k not in ("curves", "traj_compact", "adult_convergence", "brain_data", "ops_data", "world_data")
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
    _atomic_write_json(p, payload, indent=2)
    return p


def _fmt_score(val: float, score_format: str) -> str:
    return f"{val * 100.0:6.2f}%" if score_format == "pct" else f"{val:+.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evo_dashboard_interface",
        description="Unified interface, dual-source archive auditor, and HTML dashboard CLI for V0-V5.1 & data/evo.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List registered versions and arms")
    p_list.add_argument("--version", default="all")

    p_insp = sub.add_parser("inspect", help="Inspect leaderboard, orthogonal tags, and convergence from disk/frozen")
    p_insp.add_argument("--version", default="v5")
    p_insp.add_argument("--runs-dir", default=None)
    p_insp.add_argument("--arm", default=None)

    p_g4 = sub.add_parser("g4", help="Dispatch to preset-specific experiments.evo.runner")
    p_g4.add_argument("--version", required=True)
    p_g4.add_argument("g4_args", nargs=argparse.REMAINDER)

    p_dash = sub.add_parser("dashboard", help="Build unified offline interactive HTML dashboard")
    p_dash.add_argument("--versions", default="all")
    p_dash.add_argument("--out", default="data/celltype-graph/evo_dashboard.html")
    p_dash.add_argument("--summary-out", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "list":
        vids = list(list_versions()) if args.version == "all" else [args.version]
        for vid in vids:
            adp = get_version_adapter(vid)
            arms = list_arms(vid)
            dims = sorted({a.genome_dim for a in arms})
            print(f"[{vid}] {adp.spec.display_name} | arms={len(arms)} | dims={dims} | brain={adp.spec.default_brain_id} world={adp.spec.default_world_id} op={adp.spec.default_op_id}")
        return 0

    if args.cmd == "inspect":
        ds = load_all_versions(
            versions=None if args.version == "all" else [args.version],
            extra_runs={args.version: args.runs_dir} if args.runs_dir else None,
            include_trajectories=False,
        )
        for vid in ds["version_order"]:
            vdata = ds["versions"][vid]
            spec = vdata["spec"]
            sf = spec["score_format"]
            print(f"=== {spec['display_name']} ({vdata['overview']['n_arms']} arms, source={vdata.get('data_source')}) ===")
            for rec in vdata["arms"]:
                if args.arm and rec["arm"] != args.arm:
                    continue
                ta = rec["trend_audit"]
                print(
                    f"#{rec['rank']:02d} {rec['arm']:28s} {_fmt_score(rec['primary_score'], sf)} "
                    f"[{rec['brain_id']}/{rec['world_id']}/{rec['op_id']}] [{ta['status_label']}]"
                )
        return 0

    if args.cmd == "g4":
        fwd = list(args.g4_args)
        if fwd and fwd[0] == "--":
            fwd = fwd[1:]
        return dispatch_g4_cli(args.version, fwd)

    if args.cmd == "dashboard":
        from experiments.evo.dashboard import builder

        dash_argv = ["--versions", str(args.versions), "--out", str(args.out)]
        if args.summary_out:
            dash_argv.extend(["--summary-out", str(args.summary_out)])
        return int(builder.main(dash_argv))

    return 1


__all__ = [
    "REPO_ROOT",
    "DATA_ROOT",
    "EVO_DATA_ROOT",
    "FROZEN_SUMMARY_PATH",
    "BRAIN_ABLATION_KEYS",
    "WORLD_ABLATION_KEYS",
    "CelltypeVersionSpec",
    "CelltypeArmSpec",
    "CelltypeVersionAdapter",
    "CELLTYPE_REGISTRY",
    "register_celltype_version",
    "list_versions",
    "get_version_adapter",
    "resolve_version_for_arm",
    "list_arms",
    "get_arm_spec",
    "init_genome",
    "make_zero_degenerate_genome",
    "decode_genome",
    "develop_batch",
    "load_checkpoint",
    "dispatch_g4_cli",
    "compute_v2_fplast_audit",
    "analyze_evolution_trends",
    "compute_pond_kinematics_and_compact_traj",
    "compute_v51_kinematics_and_compact_traj",
    "load_version_dataset",
    "load_all_versions",
    "load_spec_catalogs",
    "extract_canonical_82_baseline",
    "canonical_82_sha256",
    "export_frozen_summary",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
