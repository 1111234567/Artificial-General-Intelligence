"""CellType-V6.1 Diamond 4-Region Pure LIF Brain Wrapper, Multi-GPU Scheduler & Brain Registry.

Implements the V6.1 brain module (`celltype_v61`) strictly decoupled from V0-V6:
- Dimensionless `1,633D` genome on `[-1, 1]^1633` with `1` canonical arm: `v61_fish_lif_4reg`
  (`g_theta - 0.7`, `b_type - 0.5`, `b_i - 3.0`, `w0_mode = "sigmoid"`, `K_cand = 64`).
- Symmetric diamond 4-region white matter (`R0 <-> {R1, R2} <-> R3` + `R1 <-> R2`, zero `R0 <-> R3`
  direct links, `min_hops == 6`, zero `<6`-hop shortcuts) and single-sided zeroable `1-Gate GRU`
  weight target `w_{t+1} = (1 - i_1)*w_t + i_1*max(0, tanh(z_{h,1}))`.
- `eval_candidates_v61`: supports returning per-world CRN scores `[M, n_dev]` when
  `return_per_world=True` so `ga_spatial_v61` performs CRN `>= 3/4` majority replacement across
  both single-GPU and multi-GPU shards.
- Full `EVAL 5201..5220 x eval_reps` evaluation with all `11` orthogonal core ablations
  (`zero_hidden_regions` explicitly annotated as diamond topology integrity check), plus
  `world_sens_diff` telemetry (same `birth_seed`, world `5201` vs `5202`, `mean_abs_m_diff`,
  `diff_tick_frac`) in `live_diagnostics` and `stage0_diagnostics`.
- Stage-0 6-gate `preflight_verify_v61` and `BRAIN_ENTRY` registration.
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any, Sequence
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch

from experiments.continual_benchmark import stats as cstats
from experiments.evo.brains.base import BrainEntry, resolve_device_or_auto
from experiments.evo.brains.celltype_v61_kernel import (
    DEFAULT_N_MID,
    V61_A_PORTS,
    V61_ANCHOR_BI,
    V61_ANCHOR_BTYPE,
    V61_ANCHOR_GTHETA,
    V61_CELL_DIM,
    V61_DIM,
    V61_DYN_DIM,
    V61_G_GLOB,
    V61_K_CAND,
    V61_K_IN,
    V61_N_MIDS,
    V61_N_OUT,
    V61_PLAST_DIM,
    V61_PORT_DYN_DIM,
    V61_P_SENS,
    V61_R,
    V61_REG_DIM,
    V61_T_TOTAL,
    V61_TYPE_DIM,
    V61_WIRE_DIM,
    check_v61_diamond_topology,
    compute_s_to_motor_reachability,
    compute_v61_r0_s_col_counts,
    compute_v61_world_sens_diff,
    compute_world_sens_diff_from_m_log,
    decode_v61_genome,
    decode_v61_genomes,
    develop_v61_batch,
    enforce_pure_fp32,
    get_v61_gpu_profile_info,
    move_v61_dev_bufs,
    permute_v61_dev_bufs,
    probe_all_v61_kernels,
    run_v61_rollout_cuda,
    run_v61_rollout_multi_gpu,
    run_v61_rollout_torch,
    slice_v61_dev_bufs,
    suggest_v61_chunk_trials,
    suggest_v61_max_eval_b,
    validate_v61_n_mid,
    verify_v61_cuda_parity,
)
from experiments.evo.ops import run_op
from experiments.evo.spec import BrainSpec
from experiments.evo.worlds import pond_v61

enforce_pure_fp32()

# ==============================================================================
# Constants & Canonical Specs
# ==============================================================================

V61_ALL_ARMS: tuple[str, ...] = ("v61_fish_lif_4reg",)
ALL_V61_ARMS: tuple[str, ...] = V61_ALL_ARMS
DEFAULT_V61_ARM: str = "v61_fish_lif_4reg"

V61_ARM_SPECS: dict[str, dict[str, Any]] = {
    "v61_fish_lif_4reg": {
        "arm": "v61_fish_lif_4reg",
        "act_mode": "lif",
        "body_mode": "fish",
        "wire_mode": "static",
        "plastic": True,
        "n_reg": 4,
    },
}

_V61_ARM_ALIASES: dict[str, str] = {
    "v61_fish_lif_4reg": "v61_fish_lif_4reg",
    "fish_lif_4reg": "v61_fish_lif_4reg",
    "v61": "v61_fish_lif_4reg",
    "v6.1": "v61_fish_lif_4reg",
    "fish": "v61_fish_lif_4reg",
    "default": "v61_fish_lif_4reg",
}

V61_DEFAULT_EVO_GENS: int = 5120
V61_MILESTONE_GENS: tuple[int, ...] = (640, 1280, 2560, 3840, 5120)

V61_DEV_WORLD_SEEDS: tuple[int, ...] = tuple(
    int(x) for x in getattr(pond_v61, "V61_DEV_WORLD_SEEDS", getattr(pond_v61, "DEV_WORLD_SEEDS", range(1001, 1005)))
)
V61_VAL_DEV_SEEDS: tuple[int, ...] = tuple(
    int(x) for x in getattr(pond_v61, "V61_VAL_DEV_SEEDS", getattr(pond_v61, "VAL_DEV_WORLD_SEEDS", range(10000, 10016)))
)
V61_EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(
    int(x) for x in getattr(pond_v61, "V61_EVAL_WORLD_SEEDS", getattr(pond_v61, "EVAL_WORLD_SEEDS", range(5201, 5221)))
)

V61_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
    "zero_glob",
    "zero_loc",
    "zero_hidden_regions",
    "zero_h_mid",
    "shuf_intero",
    "omit_satiety",
    "omit_shadow",
)
V61_ABLATION_ANNOTATIONS: dict[str, str] = {
    "zero_hidden_regions": (
        "Diamond topology integrity check: zeroes R1 and R2 outputs, severing all S->motor white-matter paths."
    ),
}
V61_STAGE0_ABLATIONS: tuple[str, ...] = ("omit_sens", "zero_inter_bus", "zero_hidden_regions")

BRAIN_SPEC = BrainSpec(
    brain_id="celltype_v61",
    display_name="CellType-V6.1 (Diamond 4-Region Pure LIF + Zeroable 1-Gate GRU)",
    family="celltype",
    version_tag="v61",
    genome_dim=V61_DIM,
    world_kind="pond",
    n_sens_ports=V61_P_SENS,
    n_out_ports=V61_A_PORTS,
    expects_external_r_env=False,
    supported_worlds=("pond_v61",),
    supports_bodies=("fish",),
    supports_canonicalize=False,
    description=(
        "Diamond 4-region pure LIF + zeroable 1-Gate GRU brain "
        "(1,633D genome, g_theta=-0.7 anchor, K_cand=64, w0=sigmoid, PondWorld-V6.1)"
    ),
)
V61_BRAIN_SPEC = BRAIN_SPEC


# ==============================================================================
# Arm Parsing, Bounds & Genome Initialization
# ==============================================================================

def parse_v61_arm(arm: str = DEFAULT_V61_ARM) -> dict[str, Any]:
    """Validate and resolve a V6.1 arm name into its canonical descriptor."""
    key = str(arm).strip()
    canon = _V61_ARM_ALIASES.get(key.lower(), key)
    if canon not in V61_ARM_SPECS:
        raise ValueError(f"Unsupported V6.1 arm {arm!r}; expected one of {V61_ALL_ARMS}")
    return dict(V61_ARM_SPECS[canon])


def make_v61_bounds(
    arm: str = DEFAULT_V61_ARM,
    *,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dimensionless bounds `(-1, +1)^1633` for `arm`."""
    parse_v61_arm(arm)
    dev = resolve_device_or_auto(device) if device is not None else torch.device("cpu")
    lo = -torch.ones((V61_DIM,), dtype=torch.float32, device=dev)
    hi = torch.ones((V61_DIM,), dtype=torch.float32, device=dev)
    return lo, hi


def make_v61_zero_degenerate_genome(
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Return the `0^1633` physical zero-point reference genome (anchors baked into decode)."""
    dev = resolve_device_or_auto(device) if device is not None else torch.device("cpu")
    return torch.zeros((V61_DIM,), dtype=torch.float32, device=dev)


def init_v61_genome(
    arm: str = DEFAULT_V61_ARM,
    *,
    seed: int = 0,
    init_mode: str = "lhs",
    zero_degenerate: bool = False,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Initialize one `1,633D` V6.1 genome on `[-1, 1]^1633` (or `0^1633` if `zero_degenerate`)."""
    parse_v61_arm(arm)
    dev = resolve_device_or_auto(device) if device is not None else torch.device("cpu")
    if bool(zero_degenerate) or str(init_mode).strip().lower() in {"zero", "zeros", "zero_degenerate"}:
        return torch.zeros((V61_DIM,), dtype=torch.float32, device=dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    g = torch.rand((V61_DIM,), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    return g.to(device=dev, dtype=torch.float32)


def init_v61_population(
    n: int,
    *,
    seed: int = 0,
    arm: str = DEFAULT_V61_ARM,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Generate stratified Latin Hypercube samples in `[-1, 1]^{N x 1633}`."""
    parse_v61_arm(arm)
    n_i = int(n)
    if n_i <= 0:
        raise ValueError(f"Population size n must be positive, got {n_i}")
    dev = resolve_device_or_auto(device) if device is not None else torch.device("cpu")
    rng = np.random.default_rng(int(seed))
    out = np.empty((n_i, V61_DIM), dtype=np.float32)
    base = np.arange(n_i, dtype=np.float64)
    for d in range(V61_DIM):
        perm = rng.permutation(n_i)
        u = (base + rng.random(n_i)) / float(n_i)
        out[perm, d] = (2.0 * u - 1.0).astype(np.float32)
    return torch.from_numpy(out).to(device=dev, dtype=torch.float32)


# ==============================================================================
# Rollout & Live Diagnostics Helpers
# ==============================================================================

def _normalize_eval_devices(
    eval_devices: Sequence[torch.device | str] | None,
    fallback_device: torch.device,
) -> list[torch.device]:
    if not eval_devices:
        return [fallback_device]
    out: list[torch.device] = []
    for d in eval_devices:
        out.append(resolve_device_or_auto(d))
    return out if out else [fallback_device]


def _resolve_backend(backend: str, device: torch.device) -> str:
    b_str = str(backend).strip().lower()
    if b_str == "auto":
        return "cuda" if device.type == "cuda" else "torch"
    if b_str not in {"cuda", "torch", "cpu"}:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'cuda', or 'torch'")
    if b_str == "cuda" and device.type != "cuda":
        raise RuntimeError(f"backend='cuda' requested on non-CUDA device {device}")
    return "torch" if b_str == "cpu" else b_str


def _build_ablation_kwargs(ablation_key: str | None) -> tuple[bool, dict[str, bool]]:
    """Map canonical ablation key to `(euclid_topo, rollout_flag_kwargs)`."""
    flags: dict[str, bool] = {
        "no_plast": False,
        "freeze_mid_plast": False,
        "omit_sens": False,
        "omit_satiety": False,
        "zero_h_mid": False,
        "ablate_inhib": False,
        "shuf_intero": False,
        "zero_glob": False,
        "zero_loc": False,
        "zero_hidden_regions": False,
        "omit_shadow": False,
        "zero_inter_bus": False,
    }
    if not ablation_key or ablation_key == "baseline":
        return False, flags
    key = str(ablation_key).strip()
    if key == "euclid_topo":
        return True, flags
    if key not in flags:
        raise ValueError(f"Unknown V6.1 ablation key {ablation_key!r}")
    flags[key] = True
    return False, flags


def _extract_pond_batch_for_rollout(
    pond_batch: pond_v61.PondV61CleanBatch,
    world_seeds: Sequence[int] | None,
    device: torch.device,
) -> pond_v61.PondV61CleanBatch:
    _ = world_seeds
    return pond_batch if pond_batch.device == device else pond_batch.to(device)


def _repeat_developed_buffers(dev_bufs: dict[str, Any], repeats: int) -> dict[str, Any]:
    """Repeat every `[B, ...]` batch tensor in `dev_bufs` `repeats` times along `dim=0`."""
    r = int(repeats)
    if r == 1:
        return dev_bufs
    out: dict[str, Any] = dict(dev_bufs)
    b = int(dev_bufs["B"])
    out["B"] = b * r
    for k, v in dev_bufs.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == b:
            out[k] = v.repeat_interleave(r, dim=0)
    return out


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return float(default)
    if torch.is_tensor(val):
        if val.numel() == 0:
            return float(default)
        return float(val.detach().to(dtype=torch.float64).mean().item())
    if isinstance(val, np.ndarray):
        return float(np.mean(val)) if val.size > 0 else float(default)
    return float(val)


def _as_int(val: Any, default: int = 0) -> int:
    if val is None:
        return int(default)
    if torch.is_tensor(val):
        return int(val.detach().min().item()) if val.numel() > 0 else int(default)
    return int(val)


def _as_float_list(val: Any, length: int = 4) -> list[float]:
    if val is None:
        return [0.0] * length
    if torch.is_tensor(val):
        t = val.detach().to(dtype=torch.float64)
        if t.ndim >= 2:
            t = t.mean(dim=0)
        return [float(x) for x in t.reshape(-1).tolist()]
    if isinstance(val, np.ndarray):
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim >= 2:
            arr = arr.mean(axis=0)
        return [float(x) for x in arr.reshape(-1).tolist()]
    return [float(x) for x in val]


def _scalarize_live_stats(live_stats: dict[str, Any] | None) -> dict[str, Any]:
    if not live_stats:
        return {}
    mot_r = _as_float(live_stats.get("mot_fire_rate"))
    glob_r = _as_float(live_stats.get("glob_fire_rate"))
    return {
        "mot_fire_rate": mot_r,
        "glob_fire_rate": glob_r,
        "reg_fire_rates": _as_float_list(live_stats.get("reg_fire_rates"), 4),
        "int_fire_rates": _as_float_list(live_stats.get("int_fire_rates"), 4),
        "inhib_fire_rates": _as_float_list(live_stats.get("inhib_fire_rates"), 4),
        "exc_fire_rates": _as_float_list(live_stats.get("exc_fire_rates"), 4),
        "w_mean": _as_float(live_stats.get("w_mean")),
        "w_std": _as_float(live_stats.get("w_std")),
        "w_zero_frac": _as_float(live_stats.get("w_zero_frac")),
        "alive_frac": _as_float(live_stats.get("alive_frac")),
        "firing_density": _as_float(live_stats.get("firing_density")),
        "always_1_frac": _as_float(live_stats.get("always_1_frac")),
        "mot_alive_frac": _as_float(live_stats.get("mot_alive_frac")),
        "mot_dead_port_frac": _as_float(live_stats.get("mot_dead_port_frac")),
        "active_pos_frac": _as_float(live_stats.get("active_pos_frac")),
        "dw_active_frac": _as_float(live_stats.get("dw_active_frac")),
    }


def _rollout_summary_fields(out: dict[str, Any]) -> dict[str, Any]:
    skip = {"backend", "t_done", "final_state", "live_stats", "traj", "rew_trace", "intero_trace"}
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in out.items() if k not in skip}


def _extract_summary_metrics(
    summary: dict[str, Any],
    live_stats: dict[str, Any] | None,
    pond_batch: pond_v61.PondV61CleanBatch,
) -> dict[str, Any]:
    """Extract clean scalar & array metrics matching `runner.py` and dashboard conventions."""
    j_vec = summary["J_life"].detach().to(dtype=torch.float64).cpu().numpy()
    s0_t = pond_batch.s0_val.detach().to(dtype=torch.float64).cpu().numpy()
    b_pond = int(s0_t.shape[0])
    b_tot = int(j_vec.shape[0])
    s0_rep = np.tile(s0_t, b_tot // b_pond) if (b_tot >= b_pond and b_tot % b_pond == 0) else s0_t

    pos_mask = s0_rep > 0.0
    neg_mask = s0_rep < 0.0
    pol_pos = float(np.mean(j_vec[pos_mask])) if np.any(pos_mask) else float("nan")
    pol_neg = float(np.mean(j_vec[neg_mask])) if np.any(neg_mask) else float("nan")

    s1_band = _as_float(summary.get("s1_in_band_frac", summary.get("in_band1_frac", summary.get("in_band_1"))))
    s2_band = _as_float(summary.get("s2_in_band_frac", summary.get("in_band2_frac", summary.get("in_band_2"))))
    in_band_frac = _as_float(summary.get("in_band_frac"), 0.5 * (s1_band + s2_band))

    j_mean = float(np.mean(j_vec))
    metrics: dict[str, Any] = {
        "J_life": j_mean,
        "j_life": j_mean,
        "s0_score": pol_pos,
        "s1_score": pol_neg,
        "pol_pos": pol_pos,
        "pol_neg": pol_neg,
        "in_band_frac": in_band_frac,
        "s1_in_band_frac": s1_band,
        "s2_in_band_frac": s2_band,
        "bloat_honest_frac": _as_float(summary.get("bloat_honest_frac")),
        "u_rot_sum": _as_float(summary.get("u_rot_sum")),
        "bite_sum": _as_float(summary.get("bite_sum")),
        "p_pred_sum": _as_float(summary.get("p_pred_sum")),
        "g1_sum": _as_float(summary.get("g1_sum")),
        "g2_sum": _as_float(summary.get("g2_sum")),
        "eff_mean": _as_float(summary.get("eff_mean")),
        "wall_frac": _as_float(summary.get("wall_frac")),
        "patches_depleted": _as_float(summary.get("patches_depleted", summary.get("resp_cnt"))),
        "max_abs_p": _as_float(summary.get("max_abs_p")),
        "ov_tick_frac": _as_float(summary.get("ov_tick_frac")),
        "ov_resp_frac": _as_float(summary.get("ov_resp_frac")),
        "shadow_frac": _as_float(summary.get("shadow_frac", summary.get("shadow_tick_frac"))),
        "strike_frac": _as_float(summary.get("strike_frac", summary.get("strike_tick_frac"))),
    }

    if live_stats:
        ls = _scalarize_live_stats(live_stats)
        mot_r = float(ls["mot_fire_rate"])
        glob_r = float(ls["glob_fire_rate"])
        reg_r = list(ls["reg_fire_rates"])
        int_r = list(ls["int_fire_rates"])
        inh_r = list(ls["inhib_fire_rates"])
        metrics.update(
            {
                "mot_fire_rate": mot_r,
                "mot_rate": mot_r,
                "glob_fire_rate": glob_r,
                "glob_rate": glob_r,
                "reg_fire_rates": reg_r,
                "int_fire_rates": int_r,
                "inhib_fire_rates": inh_r,
                "inhib_rates": inh_r,
                "inhib_rates_int": inh_r,
                "w_mean": float(ls["w_mean"]),
                "w_std": float(ls["w_std"]),
                "w_zero_frac": float(ls["w_zero_frac"]),
                "alive_frac": float(ls["alive_frac"]),
                "firing_density": float(ls["firing_density"]),
                "always_1_frac": float(ls["always_1_frac"]),
                "mot_alive_frac": float(ls["mot_alive_frac"]),
                "mot_dead_port_frac": float(ls["mot_dead_port_frac"]),
                "active_pos_frac": float(ls["active_pos_frac"]),
            }
        )
    return metrics


def run_v61_rollout(
    dev_bufs: dict[str, Any],
    pond_batch: pond_v61.PondV61CleanBatch,
    *,
    backend: str = "auto",
    plastic: bool = True,
    no_plast: bool = False,
    freeze_mid_plast: bool = False,
    omit_sens: bool = False,
    omit_satiety: bool = False,
    zero_h_mid: bool = False,
    ablate_inhib: bool = False,
    shuf_intero: bool = False,
    zero_glob: bool = False,
    zero_loc: bool = False,
    zero_hidden_regions: bool = False,
    omit_shadow: bool = False,
    zero_inter_bus: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    shuf_intero_perm: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
    eval_devices: Sequence[torch.device | str] | None = None,
) -> dict[str, Any]:
    """Unified V6.1 rollout dispatcher supporting CUDA, PyTorch FP32, and multi-GPU sharding."""
    enforce_pure_fp32()
    dev = dev_bufs["nb_pk"].device
    b_mode = _resolve_backend(backend, dev)
    kwargs: dict[str, Any] = {
        "nb_pk": dev_bufs["nb_pk"],
        "W_init": dev_bufs["W0"],
        "n_dyn4": dev_bufs["n_dyn4"],
        "rule_idx": dev_bufs["rule_idx"],
        "node_type": dev_bufs["node_type"],
        "plast_w": dev_bufs["plast_w"],
        "lam_p_S": dev_bufs["lam_p_S"],
        "n_mid": int(dev_bufs["n_mid"]),
        "plastic": bool(plastic),
        "no_plast": bool(no_plast),
        "freeze_mid_plast": bool(freeze_mid_plast),
        "omit_sens": bool(omit_sens),
        "omit_satiety": bool(omit_satiety),
        "zero_h_mid": bool(zero_h_mid),
        "ablate_inhib": bool(ablate_inhib),
        "shuf_intero": bool(shuf_intero),
        "zero_glob": bool(zero_glob),
        "zero_loc": bool(zero_loc),
        "zero_hidden_regions": bool(zero_hidden_regions),
        "omit_shadow": bool(omit_shadow),
        "zero_inter_bus": bool(zero_inter_bus),
        "shuf_intero_ext": shuf_intero_ext,
        "shuf_intero_perm": shuf_intero_perm,
        "lesion_mask": lesion_mask,
        "total_ticks": total_ticks,
        "return_rew_trace": bool(return_rew_trace),
        "return_intero_trace": bool(return_intero_trace),
        "return_traj_stride": int(return_traj_stride),
        "return_final_state": bool(return_final_state),
        "return_live_stats": bool(return_live_stats),
        "init_state": init_state,
    }
    devs = _normalize_eval_devices(eval_devices, dev)
    if (
        len(devs) >= 2
        and b_mode == "cuda"
        and all(d.type == "cuda" for d in devs)
        and int(dev_bufs["B"]) >= len(devs)
        and init_state is None
    ):
        return run_v61_rollout_multi_gpu(
            dev_bufs,
            pond_batch,
            eval_devices=devs,
            backend="cuda",
            gpu_profile=gpu_profile,
            chunk_trials=chunk_trials,
            plastic=plastic,
            no_plast=no_plast,
            freeze_mid_plast=freeze_mid_plast,
            omit_sens=omit_sens,
            omit_satiety=omit_satiety,
            zero_h_mid=zero_h_mid,
            ablate_inhib=ablate_inhib,
            shuf_intero=shuf_intero,
            zero_glob=zero_glob,
            zero_loc=zero_loc,
            zero_hidden_regions=zero_hidden_regions,
            omit_shadow=omit_shadow,
            zero_inter_bus=zero_inter_bus,
            shuf_intero_ext=shuf_intero_ext,
            shuf_intero_perm=shuf_intero_perm,
            lesion_mask=lesion_mask,
            total_ticks=total_ticks,
            return_rew_trace=return_rew_trace,
            return_intero_trace=return_intero_trace,
            return_traj_stride=return_traj_stride,
            return_final_state=return_final_state,
            return_live_stats=return_live_stats,
        )
    pb_dev = _extract_pond_batch_for_rollout(pond_batch, None, dev)
    if b_mode == "cuda":
        return run_v61_rollout_cuda(
            pb_dev,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            **kwargs,
        )
    return run_v61_rollout_torch(pb_dev, **kwargs)


def _summarize_decoded_genome(dec: dict[str, Any]) -> dict[str, Any]:
    pd = dec["port_dyn"]
    b_types = [float(r["b_type"].mean().item()) for r in dec["regions"]]
    b_is = [float(t["b_i"].mean().item()) for r in dec["regions"] for t in r["types"]]
    g_ths = [float(t["g_theta"].mean().item()) for r in dec["regions"] for t in r["types"]]
    return {
        "theta_mot": float(pd["theta_mot"].mean().item()),
        "theta_glob": float(pd["theta_glob"].mean().item()),
        "lam_p_S": float(pd["lam_p_S"].mean().item()),
        "b_i_mean": float(sum(b_is) / len(b_is)),
        "b_type_mean": float(sum(b_types) / len(b_types)),
        "g_theta_mean": float(sum(g_ths) / len(g_ths)),
    }


@torch.no_grad()
def measure_v61_world_sens_diff(
    genomes: torch.Tensor,
    *,
    birth_seeds: Sequence[int] | int = 42,
    world_seeds: tuple[int, int] = (5201, 5202),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V61_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: str | torch.device | None = None,
    euclid_topo: bool = False,
) -> dict[str, Any]:
    """Compare motor outputs `m_log` across worlds `5201` vs `5202` under identical `birth_seeds`."""
    enforce_pure_fp32()
    if len(world_seeds) != 2:
        raise ValueError(f"Expected 2 world seeds for world_sens_diff, got {world_seeds!r}")
    g_in = genomes.detach()
    if g_in.ndim == 1:
        g_in = g_in.unsqueeze(0)
    if g_in.ndim != 2 or int(g_in.shape[1]) != V61_DIM:
        raise ValueError(f"Expected [B, {V61_DIM}] genomes, got shape {tuple(genomes.shape)}")

    dev = resolve_device_or_auto(device if device is not None else (g_in.device if g_in.device.type == "cuda" else None))
    b_mode = _resolve_backend(backend, dev)
    g = g_in.to(device=dev, dtype=torch.float32)
    b_g = int(g.shape[0])
    t_ticks = int(total_ticks)

    dev_bufs = develop_v61_batch(
        g,
        birth_seeds=birth_seeds,
        n_mid=int(n_mid),
        euclid_topo=bool(euclid_topo),
        device=dev,
    )
    dev_pair = _repeat_developed_buffers(dev_bufs, 2)
    pb = pond_v61.build_v61_pond_batch(
        [int(world_seeds[0]), int(world_seeds[1])],
        total_ticks=t_ticks,
        polarities=polarities,
        body_mode="fish",
        device=dev,
    )
    out = run_v61_rollout(
        dev_pair,
        pb,
        backend=b_mode,
        total_ticks=t_ticks,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        return_traj_stride=1,
        return_live_stats=True,
    )
    m_log = out["traj"]["m_log"].detach().to(dtype=torch.float32).reshape(b_g, 2, t_ticks, V61_A_PORTS)
    abs_diff = (m_log[:, 0] - m_log[:, 1]).abs()
    per_genome_abs = compute_world_sens_diff_from_m_log(m_log[:, 0], m_log[:, 1])
    per_genome_tick_frac = (abs_diff.amax(dim=-1) > 1e-6).to(dtype=torch.float32).mean(dim=-1)

    mot_cnt = out["live_stats"]["mot_fire_cnt"].reshape(b_g, 2, V61_A_PORTS).sum(dim=(1, 2))
    alive_mask = mot_cnt > 0
    alive_cnt = int(alive_mask.sum().item())

    mean_abs = float(per_genome_abs.mean().item()) if b_g > 0 else 0.0
    diff_tick = float(per_genome_tick_frac.mean().item()) if b_g > 0 else 0.0
    mean_abs_alive = float(per_genome_abs[alive_mask].mean().item()) if alive_cnt > 0 else 0.0
    diff_tick_alive = float(per_genome_tick_frac[alive_mask].mean().item()) if alive_cnt > 0 else 0.0

    return {
        "world_seeds": [int(world_seeds[0]), int(world_seeds[1])],
        "birth_seed": int(birth_seeds) if isinstance(birth_seeds, int) else [int(x) for x in birth_seeds],
        "total_ticks": t_ticks,
        "n_genomes": b_g,
        "world_sens_diff": mean_abs,
        "mean_abs_m_diff": mean_abs,
        "diff_tick_frac": diff_tick,
        "world_sens_diff_alive": mean_abs_alive,
        "diff_tick_frac_alive": diff_tick_alive,
        "world_sens_diff_max": float(per_genome_abs.max().item()) if b_g > 0 else 0.0,
        "diff_tick_frac_max": float(per_genome_tick_frac.max().item()) if b_g > 0 else 0.0,
        "mot_alive_count": alive_cnt,
        "j_life": out["J_life"].detach().cpu().reshape(b_g, 2),
    }


def measure_v61_live_diagnostics(
    genome: torch.Tensor,
    *,
    world_seeds: Sequence[int] = V61_DEV_WORLD_SEEDS,
    birth_seed: int = 42,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = 300,
    euclid_topo: bool = False,
    zero_birth_mu: bool | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Develop a single `1,633D` genome and measure diamond topology, activity & `world_sens_diff`."""
    dev = resolve_device_or_auto(device)
    g = genome.detach().to(device=dev, dtype=torch.float32)
    if g.ndim == 2 and g.shape[0] == 1:
        g = g[0]
    if g.ndim != 1 or g.shape[0] != V61_DIM:
        raise ValueError(f"Expected 1,633D genome, got {tuple(g.shape)}")

    seeds = [int(s) for s in world_seeds]
    n_w = len(seeds)
    pb = pond_v61.build_v61_pond_batch(
        seeds, total_ticks=int(total_ticks), body_mode="fish", device=dev
    )
    dev_one = develop_v61_batch(
        g.unsqueeze(0),
        birth_seeds=int(birth_seed),
        n_mid=int(n_mid),
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=dev,
    )
    reach = compute_s_to_motor_reachability(dev_one)
    diamond_topo = check_v61_diamond_topology(dev_one)
    r0_s_cols = compute_v61_r0_s_col_counts(dev_one)
    dev_b = _repeat_developed_buffers(dev_one, n_w)
    out = run_v61_rollout(
        dev_b,
        pb,
        backend=backend,
        total_ticks=int(total_ticks),
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        return_live_stats=True,
    )
    live = _scalarize_live_stats(out.get("live_stats"))
    metrics = _extract_summary_metrics(out, out.get("live_stats"), pb)
    decoded = decode_v61_genome(g)
    ws_info = measure_v61_world_sens_diff(
        g,
        birth_seeds=int(birth_seed),
        world_seeds=(5201, 5202),
        n_mid=int(n_mid),
        total_ticks=int(total_ticks),
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
        euclid_topo=euclid_topo,
    )
    ws_payload = {
        "birth_seed": int(birth_seed),
        "world_seeds": [5201, 5202],
        "total_ticks": int(total_ticks),
        "mean_abs_m_diff": float(ws_info["mean_abs_m_diff"]),
        "diff_tick_frac": float(ws_info["diff_tick_frac"]),
        "world_sens_diff": float(ws_info["world_sens_diff"]),
    }
    return {
        "n_mid": int(n_mid),
        "total_ticks": int(total_ticks),
        "world_seeds": seeds,
        "metrics": metrics,
        "live_stats": live,
        "reachability": reach,
        "diamond_topology": diamond_topo,
        "r0_s_col_counts": r0_s_cols,
        "topology": {
            "port_repair_cnt": _as_int(dev_one["port_repair_cnt"]),
            "s_out_min": _as_int(dev_one["s_out_min"]),
            "in_out_min": _as_int(dev_one["in_out_min"]),
            "shortcut_cnt": _as_int(dev_one["shortcut_cnt"]),
            "r0_to_r3_edges": int(diamond_topo["r0_to_r3_edges"]),
            "r3_to_r0_edges": int(diamond_topo["r3_to_r0_edges"]),
            "min_hops_s_to_motor": int(diamond_topo["min_hops_s_to_motor"]),
            "k_cand": V61_K_CAND,
        },
        "world_sens_diff": ws_payload,
        "world_sens_diff_mean_abs": float(ws_info["mean_abs_m_diff"]),
        "world_sens_diff_tick_frac": float(ws_info["diff_tick_frac"]),
        "decode_stats": _summarize_decoded_genome(decoded),
    }


# ==============================================================================
# Batched Candidate Evaluation & Multi-GPU Zero-Sync Sharding
# ==============================================================================

def _normalize_birth_seeds_arg(
    birth_seeds: int | Sequence[int] | torch.Tensor,
    n_cand: int,
    *,
    cross_all: bool = False,
) -> tuple[list[int], int]:
    """Return `(flat_birth_seeds_len_C_times_K, K_births_per_cand)`."""
    if isinstance(birth_seeds, int) or (torch.is_tensor(birth_seeds) and birth_seeds.ndim == 0):
        bs = int(birth_seeds.item() if torch.is_tensor(birth_seeds) else birth_seeds)
        return [bs] * n_cand, 1
    if torch.is_tensor(birth_seeds):
        if birth_seeds.ndim == 2:
            if int(birth_seeds.shape[0]) != n_cand:
                raise ValueError(f"Expected 2D birth_seeds with rows={n_cand}, got {tuple(birth_seeds.shape)}")
            k_b = int(birth_seeds.shape[1])
            flat = [int(x) for x in birth_seeds.reshape(-1).tolist()]
            return flat, k_b
        seq = [int(x) for x in birth_seeds.reshape(-1).tolist()]
    else:
        seq = [int(x) for x in birth_seeds]

    if not seq:
        raise ValueError("birth_seeds cannot be empty")
    if cross_all:
        flat = [bs for _ in range(n_cand) for bs in seq]
        return flat, len(seq)
    if len(seq) == 1:
        return seq * n_cand, 1
    if len(seq) == n_cand:
        return seq, 1
    # Fallback: treat as shared K birth seeds applied to every candidate.
    flat = [bs for _ in range(n_cand) for bs in seq]
    return flat, len(seq)


def _eval_cand_shard_on_device(
    cand_slice: torch.Tensor,
    birth_flat_slice: list[int],
    k_births: int,
    pond_batch_template: pond_v61.PondV61CleanBatch,
    world_seeds: Sequence[int] | None,
    *,
    n_mid: int,
    euclid_topo: bool,
    zero_birth_mu: bool | None,
    total_ticks: int,
    chunk_trials: int | None,
    gpu_profile: str,
    backend: str,
    target_device: torch.device,
    rollout_kwargs: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Develop `[C_sub, 1633]` and run all `C_sub * k_births * n_worlds` trials on `target_device`."""
    enforce_pure_fp32()
    c_sub = int(cand_slice.shape[0])
    n_w = int(pond_batch_template.batch_size)
    if target_device.type == "cuda":
        with torch.cuda.device(target_device):
            return _eval_cand_shard_inner(
                cand_slice,
                birth_flat_slice,
                k_births,
                pond_batch_template,
                world_seeds,
                c_sub=c_sub,
                n_w=n_w,
                n_mid=n_mid,
                euclid_topo=euclid_topo,
                zero_birth_mu=zero_birth_mu,
                total_ticks=total_ticks,
                chunk_trials=chunk_trials,
                gpu_profile=gpu_profile,
                backend=backend,
                target_device=target_device,
                rollout_kwargs=rollout_kwargs,
            )
    return _eval_cand_shard_inner(
        cand_slice,
        birth_flat_slice,
        k_births,
        pond_batch_template,
        world_seeds,
        c_sub=c_sub,
        n_w=n_w,
        n_mid=n_mid,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        total_ticks=total_ticks,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        target_device=target_device,
        rollout_kwargs=rollout_kwargs,
    )


def _eval_cand_shard_inner(
    cand_slice: torch.Tensor,
    birth_flat_slice: list[int],
    k_births: int,
    pond_batch_template: pond_v61.PondV61CleanBatch,
    world_seeds: Sequence[int] | None,
    *,
    c_sub: int,
    n_w: int,
    n_mid: int,
    euclid_topo: bool,
    zero_birth_mu: bool | None,
    total_ticks: int,
    chunk_trials: int | None,
    gpu_profile: str,
    backend: str,
    target_device: torch.device,
    rollout_kwargs: dict[str, Any] | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    g_dev = cand_slice.detach().to(device=target_device, dtype=torch.float32)
    g_dev_rep = g_dev.repeat_interleave(k_births, dim=0) if k_births > 1 else g_dev
    bs_t = torch.tensor(birth_flat_slice, dtype=torch.int64, device=target_device)

    dev_cb = develop_v61_batch(
        g_dev_rep,
        birth_seeds=bs_t,
        n_mid=int(n_mid),
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=zero_birth_mu,
        device=target_device,
    )
    dev_all = _repeat_developed_buffers(dev_cb, n_w)
    pb_dev = _extract_pond_batch_for_rollout(pond_batch_template, world_seeds, target_device)
    if int(pb_dev.total_ticks) != int(total_ticks):
        pb_dev = dc_replace(pb_dev, total_ticks=int(total_ticks))

    r_kw = dict(rollout_kwargs or {})
    out = run_v61_rollout(
        dev_all,
        pb_dev,
        backend=backend,
        total_ticks=int(total_ticks),
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        **r_kw,
    )
    j_flat = out["J_life"].detach().to(dtype=torch.float32)
    trial_j = j_flat.reshape(c_sub, k_births, n_w).cpu()
    j_cand = trial_j.reshape(c_sub, k_births * n_w).mean(dim=1)
    return j_cand, {
        "trial_j_life": trial_j,
        "per_world_scores": trial_j.mean(dim=1),
        "summary": _rollout_summary_fields(out),
        "port_repair_cnt": _as_int(dev_cb["port_repair_cnt"]),
        "s_out_min": _as_int(dev_cb["s_out_min"]),
        "in_out_min": _as_int(dev_cb["in_out_min"]),
        "shortcut_cnt": _as_int(dev_cb["shortcut_cnt"]),
    }


def eval_candidates_v61(
    genomes: torch.Tensor,
    *,
    arm: str = DEFAULT_V61_ARM,
    world_seeds: Sequence[int] | None = None,
    world_batch: pond_v61.PondV61CleanBatch | None = None,
    birth_seeds: int | Sequence[int] | torch.Tensor = 42,
    cross_birth_seeds: bool = False,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: str | torch.device | None = None,
    eval_devices: Sequence[torch.device | str] | None = None,
    return_details: bool = False,
    return_per_world: bool = False,
    rollout_kwargs: dict[str, Any] | None = None,
) -> torch.Tensor | dict[str, Any]:
    """Evaluate `[C, 1633]` candidate genomes with optional CRN per-world `[C, n_dev]` output and multi-GPU sharding."""
    enforce_pure_fp32()
    parse_v61_arm(arm)
    validate_v61_n_mid(int(n_mid))

    g_in = genomes
    single = False
    if g_in.ndim == 1:
        g_in = g_in.unsqueeze(0)
        single = True
    if g_in.ndim != 2 or g_in.shape[1] != V61_DIM:
        raise ValueError(f"Expected genomes shape [C, {V61_DIM}], got {tuple(g_in.shape)}")

    c_tot = int(g_in.shape[0])
    main_dev = resolve_device_or_auto(device if device is not None else (g_in.device if g_in.device.type == "cuda" else None))
    devs = _normalize_eval_devices(eval_devices, main_dev)

    if world_batch is not None:
        pb_tmpl = world_batch
        t_ticks = int(total_ticks if total_ticks is not None else pb_tmpl.total_ticks)
        w_seeds = tuple(int(s) for s in pb_tmpl.world_seed.detach().cpu().tolist())
    else:
        w_seeds = tuple(int(s) for s in (world_seeds if world_seeds is not None else V61_DEV_WORLD_SEEDS))
        t_ticks = int(total_ticks if total_ticks is not None else V61_T_TOTAL)
        pb_tmpl = pond_v61.build_v61_pond_batch(
            w_seeds,
            total_ticks=t_ticks,
            body_mode="fish",
            device=devs[0],
        )

    birth_flat, k_b = _normalize_birth_seeds_arg(birth_seeds, c_tot, cross_all=cross_birth_seeds)
    n_w = int(pb_tmpl.batch_size)
    b_mode = _resolve_backend(backend, devs[0])
    out_dev = g_in.device if g_in.device.type != "meta" else torch.device("cpu")

    # Single-GPU / single-candidate path (or delegate to trial-sharded multi-GPU when C=1 & B>=len(devs))
    if len(devs) == 1 or c_tot < 2:
        if len(devs) >= 2 and c_tot == 1 and k_b * n_w >= len(devs) and b_mode == "cuda":
            dev_one = develop_v61_batch(
                g_in.to(device=devs[0], dtype=torch.float32).repeat_interleave(k_b, dim=0),
                birth_seeds=torch.tensor(birth_flat, dtype=torch.int64, device=devs[0]),
                n_mid=int(n_mid),
                euclid_topo=bool(euclid_topo),
                zero_birth_mu=zero_birth_mu,
                device=devs[0],
            )
            dev_all = _repeat_developed_buffers(dev_one, n_w)
            out = run_v61_rollout(
                dev_all,
                pb_tmpl,
                backend=b_mode,
                total_ticks=t_ticks,
                chunk_trials=chunk_trials,
                gpu_profile=gpu_profile,
                eval_devices=devs,
                **(rollout_kwargs or {}),
            )
            j_flat = out["J_life"].detach().to(dtype=torch.float32)
            trial_j = j_flat.reshape(1, k_b, n_w).cpu()
            j_cand = trial_j.reshape(1, k_b * n_w).mean(dim=1)
            pw_cand = trial_j.mean(dim=1)
            scores_out = (j_cand[0] if single else j_cand).to(device=out_dev)
            pw_out = (pw_cand[0] if single else pw_cand).to(device=out_dev)
            if not return_details:
                return pw_out if return_per_world else scores_out
            return {
                "scores": scores_out,
                "per_world_scores": pw_out,
                "trial_j_life": trial_j,
                "summary": _rollout_summary_fields(out),
            }

        j_cand, info = _eval_cand_shard_on_device(
            g_in,
            birth_flat,
            k_b,
            pb_tmpl,
            w_seeds,
            n_mid=int(n_mid),
            euclid_topo=bool(euclid_topo),
            zero_birth_mu=zero_birth_mu,
            total_ticks=t_ticks,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=b_mode,
            target_device=devs[0],
            rollout_kwargs=rollout_kwargs,
        )
        pw_cand = info["per_world_scores"]
        scores_out = (j_cand[0] if single else j_cand).to(device=out_dev)
        pw_out = (pw_cand[0] if single else pw_cand).to(device=out_dev)
        if not return_details:
            return pw_out if return_per_world else scores_out
        return {"scores": scores_out, "per_world_scores": pw_out, **info}

    # Candidate-sharded multi-GPU zero-sync ThreadPoolExecutor
    n_workers = min(len(devs), c_tot)
    g_cpu = g_in.detach().cpu()
    slices: list[tuple[int, int, torch.device]] = []
    base = c_tot // n_workers
    rem = c_tot % n_workers
    cur = 0
    for idx in range(n_workers):
        cnt = base + (1 if idx < rem else 0)
        slices.append((cur, cur + cnt, devs[idx]))
        cur += cnt

    def _run_slice(item: tuple[int, int, torch.device]) -> tuple[int, torch.Tensor, dict[str, Any]]:
        s, e, d_target = item
        j_sub, inf_sub = _eval_cand_shard_on_device(
            g_cpu[s:e],
            birth_flat[s * k_b : e * k_b],
            k_b,
            pb_tmpl,
            w_seeds,
            n_mid=int(n_mid),
            euclid_topo=bool(euclid_topo),
            zero_birth_mu=zero_birth_mu,
            total_ticks=t_ticks,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=_resolve_backend(backend, d_target),
            target_device=d_target,
            rollout_kwargs=rollout_kwargs,
        )
        return s, j_sub, inf_sub

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_slice, slices))
    results.sort(key=lambda x: x[0])

    j_all = torch.cat([r[1] for r in results], dim=0).to(device=out_dev)
    pw_all = torch.cat([r[2]["per_world_scores"] for r in results], dim=0).to(device=out_dev)
    scores_out = j_all[0] if single else j_all
    pw_out = pw_all[0] if single else pw_all
    if not return_details:
        return pw_out if return_per_world else scores_out

    merged_summary: dict[str, Any] = {}
    for k in results[0][2]["summary"]:
        vals = [r[2]["summary"][k] for r in results]
        merged_summary[k] = torch.cat(vals, dim=0) if torch.is_tensor(vals[0]) else vals
    return {
        "scores": scores_out,
        "per_world_scores": pw_out,
        "trial_j_life": torch.cat([r[2]["trial_j_life"] for r in results], dim=0),
        "summary": merged_summary,
        "port_repair_cnt": sum(int(r[2]["port_repair_cnt"]) for r in results),
        "s_out_min": min(int(r[2]["s_out_min"]) for r in results),
        "in_out_min": min(int(r[2]["in_out_min"]) for r in results),
        "shortcut_cnt": sum(int(r[2]["shortcut_cnt"]) for r in results),
    }


def eval_v61_on_pond(
    genome: torch.Tensor,
    *,
    world_seeds: Sequence[int] = V61_EVAL_WORLD_SEEDS,
    reps: int = 1,
    birth_base: int = 9001,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V61_T_TOTAL,
    euclid_topo: bool = False,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: str | torch.device | None = None,
    eval_devices: Sequence[torch.device | str] | None = None,
    return_intero_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = True,
    lesion_mask: torch.Tensor | None = None,
    rollout_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one `1,633D` genome across `len(world_seeds) x reps` trials, returning world means & metrics."""
    enforce_pure_fp32()
    dev = resolve_device_or_auto(device)
    devs = _normalize_eval_devices(eval_devices, dev)
    g = genome.detach().to(device=devs[0], dtype=torch.float32)
    if g.ndim == 2 and g.shape[0] == 1:
        g = g[0]

    w_seeds = [int(s) for s in world_seeds]
    n_w = len(w_seeds)
    n_r = int(reps)
    birth_list = [int(birth_base) + r * 1009 for r in range(n_r)]

    pb = pond_v61.build_v61_pond_batch(
        w_seeds,
        total_ticks=int(total_ticks),
        body_mode="fish",
        device=devs[0],
    )
    bs_t = torch.tensor(birth_list, dtype=torch.int64, device=devs[0])
    g_rep = g.unsqueeze(0).expand(n_r, -1)
    dev_reps = develop_v61_batch(
        g_rep,
        birth_seeds=bs_t,
        n_mid=int(n_mid),
        euclid_topo=bool(euclid_topo),
        device=devs[0],
    )
    dev_all = _repeat_developed_buffers(dev_reps, n_w)

    les_full: torch.Tensor | None = None
    if lesion_mask is not None:
        lm = lesion_mask.to(device=devs[0], dtype=torch.float32)
        if lm.ndim == 1:
            les_full = lm.unsqueeze(0).expand(n_r * n_w, -1)
        elif lm.shape[0] == n_r:
            les_full = lm.repeat_interleave(n_w, dim=0)
        elif lm.shape[0] == n_r * n_w:
            les_full = lm
        else:
            raise ValueError(f"Incompatible lesion_mask shape {tuple(lm.shape)} for n_r={n_r}, n_w={n_w}")

    r_kw = dict(rollout_kwargs or {})
    if return_intero_trace:
        r_kw["return_intero_trace"] = True
    if return_traj_stride > 0:
        r_kw["return_traj_stride"] = int(return_traj_stride)
    if return_final_state:
        r_kw["return_final_state"] = True
    if return_live_stats:
        r_kw["return_live_stats"] = True
    if les_full is not None:
        r_kw["lesion_mask"] = les_full

    use_devs = devs if not (return_intero_trace or return_final_state or return_traj_stride > 0) else None
    out = run_v61_rollout(
        dev_all,
        pb,
        backend=backend,
        total_ticks=int(total_ticks),
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        eval_devices=use_devs,
        **r_kw,
    )
    j_mat = out["J_life"].detach().to(dtype=torch.float64).cpu().reshape(n_r, n_w)
    world_means = [float(x) for x in j_mat.mean(dim=0).tolist()]
    live_scalar = _scalarize_live_stats(out.get("live_stats"))
    metrics = _extract_summary_metrics(out, out.get("live_stats"), pb)
    return {
        "world_means": world_means,
        "trial_j_life": j_mat,
        "metrics": metrics,
        "summary": _rollout_summary_fields(out),
        "live_stats": live_scalar,
        "intero_trace": out.get("intero_trace"),
        "traj": out.get("traj"),
        "final_state": out.get("final_state"),
        "topology": {
            "port_repair_cnt": _as_int(dev_reps["port_repair_cnt"]),
            "s_out_min": _as_int(dev_reps["s_out_min"]),
            "in_out_min": _as_int(dev_reps["in_out_min"]),
            "shortcut_cnt": _as_int(dev_reps["shortcut_cnt"]),
        },
        "pond_batch": pb,
        "total_ticks": int(total_ticks),
        "n_mid": int(n_mid),
    }


# ==============================================================================
# Spatial Evolution Training (`ga_spatial_v61`)
# ==============================================================================

def train_v61_arm(
    arm: str = DEFAULT_V61_ARM,
    *,
    world_id: str = "pond_v61",
    op_id: str = "ga_spatial_v61",
    train_seed: int = 0,
    evo_gens: int = V61_DEFAULT_EVO_GENS,
    n_pop: int = 384,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V61_T_TOTAL,
    chunk_trials: int | None = None,
    milestone_gens: Sequence[int] = V61_MILESTONE_GENS,
    milestone_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    state_out: str | Path | None = None,
    resume_from: str | Path | None = None,
    resume: bool = True,
    gpu_profile: str = "auto",
    device: str | torch.device | None = None,
    eval_devices: Sequence[torch.device | str] | None = None,
    val_dev_seeds: Sequence[int] = V61_VAL_DEV_SEEDS,
    log_every: int = 10,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train one `celltype_v61` arm via `ga_spatial_v61` with CRN per-world majority & multi-GPU sharding."""
    enforce_pure_fp32()
    arm_info = parse_v61_arm(arm)
    arm_canon = arm_info["arm"]
    if str(world_id) != "pond_v61":
        raise ValueError(f"celltype_v61 only supports world_id='pond_v61', got {world_id!r}")
    if str(op_id) != "ga_spatial_v61":
        raise ValueError(f"celltype_v61 uses op_id='ga_spatial_v61', got {op_id!r}")
    validate_v61_n_mid(int(n_mid))

    main_dev = resolve_device_or_auto(device)
    devs = _normalize_eval_devices(eval_devices, main_dev)
    t_ticks = int(total_ticks)

    if chunk_trials is None or int(chunk_trials) <= 0:
        b_est = max(1, (int(n_pop) * int(n_dev)) // max(1, len(devs)))
        eff_chunk = suggest_v61_chunk_trials(
            gpu_profile=gpu_profile, total_ticks=t_ticks, b_size=b_est, n_mid=int(n_mid)
        )
    else:
        eff_chunk = int(chunk_trials)

    _stream_cache: dict[tuple[tuple[int, ...], int, str], pond_v61.PondV61CleanBatch] = {}

    def _build_stream_fn(
        _gen_idx: int,
        w_seeds: Sequence[int],
        _phase: str,
        t_ticks_arg: int,
        dev_arg: Any,
    ) -> pond_v61.PondV61CleanBatch:
        d_res = resolve_device_or_auto(dev_arg if dev_arg is not None else devs[0])
        key = (tuple(int(s) for s in w_seeds), int(t_ticks_arg), str(d_res))
        if key not in _stream_cache:
            _stream_cache[key] = pond_v61.build_v61_pond_batch(
                list(key[0]),
                total_ticks=key[1],
                body_mode="fish",
                device=d_res,
            )
        return _stream_cache[key]

    def _resolve_stream(
        stream_or_seeds: Any, t_use: int
    ) -> tuple[pond_v61.PondV61CleanBatch | None, Sequence[int] | None]:
        if isinstance(stream_or_seeds, pond_v61.PondV61CleanBatch):
            return stream_or_seeds, None
        return None, [int(s) for s in stream_or_seeds]

    def _eval_batch_fn(
        cand_stack: torch.Tensor,
        stream_g: Any,
        b_seeds_g: Any,
        _gen_idx: int = 0,
        total_ticks_override: int | None = None,
        return_per_world: bool = False,
    ) -> torch.Tensor:
        t_use = int(total_ticks_override if total_ticks_override is not None else t_ticks)
        wb, ws = _resolve_stream(stream_g, t_use)
        return eval_candidates_v61(
            cand_stack,
            arm=arm_canon,
            world_batch=wb,
            world_seeds=ws,
            birth_seeds=b_seeds_g,
            cross_birth_seeds=False,
            n_mid=int(n_mid),
            total_ticks=t_use,
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            backend="cuda" if devs[0].type == "cuda" else "torch",
            device=devs[0],
            eval_devices=devs,
            return_per_world=bool(return_per_world),
        )

    def _final_eval_fn(
        cand_stack: torch.Tensor,
        val_stream: Any,
        val_b_seeds: Any,
        _gen_idx: int = -1,
        total_ticks_override: int | None = None,
        return_per_world: bool = False,
    ) -> torch.Tensor:
        t_use = int(total_ticks_override if total_ticks_override is not None else t_ticks)
        wb, ws = _resolve_stream(val_stream, t_use)
        return eval_candidates_v61(
            cand_stack,
            arm=arm_canon,
            world_batch=wb,
            world_seeds=ws,
            birth_seeds=val_b_seeds,
            cross_birth_seeds=True,
            n_mid=int(n_mid),
            total_ticks=t_use,
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            backend="cuda" if devs[0].type == "cuda" else "torch",
            device=devs[0],
            eval_devices=devs,
            return_per_world=bool(return_per_world),
        )

    def _decode_summary_fn(rep_x: torch.Tensor, _pop_x: torch.Tensor | None = None) -> tuple[dict[str, float], str]:
        g_use = rep_x[0] if (rep_x.ndim == 2) else rep_x
        dev_b = develop_v61_batch(
            g_use.detach().to(device=devs[0], dtype=torch.float32).unsqueeze(0),
            birth_seeds=int(train_seed) * 101 + 7,
            n_mid=int(n_mid),
            device=devs[0],
        )
        reach = compute_s_to_motor_reachability(dev_b)
        topo = check_v61_diamond_topology(dev_b)
        dec_sum = _summarize_decoded_genome(decode_v61_genome(g_use))
        fields = {
            "port_repair_cnt": float(_as_int(dev_b["port_repair_cnt"])),
            "s_out_min": float(_as_int(dev_b["s_out_min"])),
            "in_out_min": float(_as_int(dev_b["in_out_min"])),
            "shortcut_cnt": float(_as_int(dev_b["shortcut_cnt"])),
            "r0_to_r3_edges": float(topo["r0_to_r3_edges"]),
            "r3_to_r0_edges": float(topo["r3_to_r0_edges"]),
            "s_to_mot_reach_frac": float(reach["reachable_s_to_motor_frac"]),
            "s_to_mot_min_hops": float(reach["min_hops_s_to_motor"]),
            "b_type_mean": float(dec_sum["b_type_mean"]),
            "g_theta_mean": float(dec_sum["g_theta_mean"]),
            "b_i_mean": float(dec_sum["b_i_mean"]),
        }
        msg = (
            f"gth={fields['g_theta_mean']:+.2f} bty={fields['b_type_mean']:+.2f} "
            f"reach={fields['s_to_mot_reach_frac']:.2f} hops={int(fields['s_to_mot_min_hops'])}"
        )
        return fields, msg

    m_dir_path = Path(milestone_dir) if milestone_dir is not None else None
    if m_dir_path is not None:
        m_dir_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_dir_path is not None:
        ckpt_dir_path.mkdir(parents=True, exist_ok=True)

    eff_state_out = Path(state_out) if state_out is not None else (
        (ckpt_dir_path / f"{arm_canon}_s{int(train_seed)}_op_state.pt") if ckpt_dir_path is not None else None
    )
    eff_resume_from: Path | None = None
    if bool(resume):
        if resume_from is not None and Path(resume_from).exists():
            eff_resume_from = Path(resume_from)
        elif eff_state_out is not None and eff_state_out.exists():
            eff_resume_from = eff_state_out

    def _milestone_cb(gen_i: int, best_g: torch.Tensor, ms_payload: dict[str, Any] | float | None = None) -> None:
        if m_dir_path is None:
            return
        g_cpu = best_g.detach().to(device="cpu", dtype=torch.float32)
        meta_dict = dict(ms_payload) if isinstance(ms_payload, dict) else {}
        score_val = (
            float(ms_payload)
            if isinstance(ms_payload, (int, float))
            else float(meta_dict.get("best_fit", meta_dict.get("score", 0.0)))
        )
        out_ckpt = m_dir_path / f"{arm_canon}_s{int(train_seed)}_g{int(gen_i)}.pt"
        payload = {
            "genome": g_cpu,
            "raw_genome": g_cpu,
            "arm": arm_canon,
            "world_id": str(world_id),
            "op_id": str(op_id),
            "train_seed": int(train_seed),
            "gen": int(gen_i),
            "genome_dim": V61_DIM,
            "n_mid": int(n_mid),
            "score": score_val,
            "meta": meta_dict,
        }
        tmp = out_ckpt.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_ckpt)

    t0 = time.perf_counter()
    res = run_op(
        "ga_spatial_v61",
        eval_batch_fn=_eval_batch_fn,
        dim=V61_DIM,
        final_eval_fn=_final_eval_fn,
        n_pop=int(n_pop),
        n_gens=int(evo_gens),
        train_seed=int(train_seed),
        state_out=str(eff_state_out) if eff_state_out is not None else None,
        resume_from=str(eff_resume_from) if eff_resume_from is not None else None,
        arm_tag=arm_canon,
        banner_title=f"V6.1 {arm_canon} s{int(train_seed)}",
        world_tag=str(world_id),
        n_dev=int(n_dev),
        total_ticks=t_ticks,
        device=str(devs[0]),
        resume=bool(resume),
        log_every=int(log_every),
        milestone_gens=tuple(int(g) for g in milestone_gens),
        milestone_cb=_milestone_cb,
        val_dev_seeds=tuple(int(s) for s in val_dev_seeds[:16]),
        decode_summary_fn=_decode_summary_fn,
        build_stream_fn=_build_stream_fn,
    )
    train_wall_sec = time.perf_counter() - t0
    best_g = res.best_genome.detach().to(device="cpu", dtype=torch.float32)
    meta: dict[str, Any] = {
        "arm": arm_canon,
        "world_id": str(world_id),
        "op_id": str(op_id),
        "act_mode": "lif",
        "body_mode": "fish",
        "wire_mode": "static",
        "train_seed": int(train_seed),
        "evo_gens": int(evo_gens),
        "n_pop": int(n_pop),
        "n_dev": int(n_dev),
        "n_mid": int(n_mid),
        "total_ticks": t_ticks,
        "chunk_trials": eff_chunk,
        "best_score": float(res.best_score),
        "best_val_dev_score": float(res.best_score),
        "final_pop": res.final_pop,
        "final_scores": res.final_scores,
        "tlog": res.tlog,
        "op_meta": res.op_meta,
        "train_wall_sec": float(train_wall_sec),
        "eval_devices": [str(d) for d in devs],
    }
    return best_g, meta


# ==============================================================================
# Full Evaluation + 11 Core Orthogonal Ablations + world_sens_diff & Stage 0
# ==============================================================================

def evaluate_v61_full(
    genome: torch.Tensor,
    *,
    arm: str = DEFAULT_V61_ARM,
    world_id: str = "pond_v61",
    eval_reps: int = 4,
    abl_reps: int = 2,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V61_T_TOTAL,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    verify_world_baselines: bool = False,
    device: str | torch.device | None = None,
    eval_devices: Sequence[torch.device | str] | None = None,
) -> dict[str, Any]:
    """Run full V6.1 evaluation on `EVAL 5201..5220 x eval_reps`, `11` Holm ablations, and `world_sens_diff`."""
    enforce_pure_fp32()
    arm_info = parse_v61_arm(arm)
    arm_canon = arm_info["arm"]
    if str(world_id) != "pond_v61":
        raise ValueError(f"celltype_v61 only supports world_id='pond_v61', got {world_id!r}")
    validate_v61_n_mid(int(n_mid))

    t0 = time.perf_counter()
    dev = resolve_device_or_auto(device)
    devs = _normalize_eval_devices(eval_devices, dev)
    g_cpu = genome.detach().to(device="cpu", dtype=torch.float32)
    if g_cpu.ndim == 2 and g_cpu.shape[0] == 1:
        g_cpu = g_cpu[0]
    if g_cpu.ndim != 1 or g_cpu.shape[0] != V61_DIM:
        raise ValueError(f"Expected 1,633D genome, got {tuple(g_cpu.shape)}")

    eval_seeds = list(V61_EVAL_WORLD_SEEDS)
    t_ticks = int(total_ticks)
    if chunk_trials is None or int(chunk_trials) <= 0:
        eff_chunk = suggest_v61_chunk_trials(
            gpu_profile=gpu_profile,
            total_ticks=t_ticks,
            b_size=max(1, (len(eval_seeds) * int(eval_reps)) // max(1, len(devs))),
            n_mid=int(n_mid),
        )
    else:
        eff_chunk = int(chunk_trials)

    # 1. Baseline evaluation (`EVAL 5201..5220 x eval_reps`)
    base_res = eval_v61_on_pond(
        g_cpu,
        world_seeds=eval_seeds,
        reps=int(eval_reps),
        birth_base=9001,
        n_mid=int(n_mid),
        total_ticks=t_ticks,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        device=devs[0],
        eval_devices=devs,
        return_live_stats=True,
    )
    base_metrics = dict(base_res["metrics"])
    base_world_means = list(base_res["world_means"])
    base_j_mat = base_res["trial_j_life"]
    j_mean = float(base_metrics["J_life"])
    j_std = float(np.std(np.asarray(base_world_means, dtype=np.float64), ddof=1)) if len(base_world_means) > 1 else 0.0

    # Sample trajectory & adult weights on rep 0
    sample_res = eval_v61_on_pond(
        g_cpu,
        world_seeds=eval_seeds[:2],
        reps=1,
        birth_base=9001,
        n_mid=int(n_mid),
        total_ticks=t_ticks,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        device=devs[0],
        eval_devices=None,
        return_traj_stride=10,
        return_final_state=True,
        return_live_stats=True,
    )

    # 2. Paired baseline reference for ablations (`abl_reps` using same birth seeds 9001 + r*1009)
    abl_r = int(abl_reps)
    clean_abl = eval_v61_on_pond(
        g_cpu,
        world_seeds=eval_seeds,
        reps=abl_r,
        birth_base=9001,
        n_mid=int(n_mid),
        total_ticks=t_ticks,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        device=devs[0],
        eval_devices=None,
        return_intero_trace=True,
        return_live_stats=True,
    )
    base_abl_wm = list(clean_abl["world_means"])
    intero_trace = clean_abl["intero_trace"]
    shuf_perm = pond_v61.build_v61_shuf_intero_perm(
        seed=777001,
        total_ticks=t_ticks,
        batch_size=int(intero_trace.shape[0]),
        device=devs[0],
    )

    # 3. Run all 11 orthogonal core ablations
    ablations: dict[str, dict[str, Any]] = {}
    raw_pvals: dict[str, float] = {}
    for ak in V61_ABLATION_KEYS:
        euc_topo, flag_kw = _build_ablation_kwargs(ak)
        extra_rk = dict(flag_kw)
        if ak == "shuf_intero":
            extra_rk["shuf_intero_ext"] = intero_trace
            extra_rk["shuf_intero_perm"] = shuf_perm
        abl_out = eval_v61_on_pond(
            g_cpu,
            world_seeds=eval_seeds,
            reps=abl_r,
            birth_base=9001,
            n_mid=int(n_mid),
            total_ticks=t_ticks,
            euclid_topo=euc_topo,
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            device=devs[0],
            eval_devices=devs if ak != "shuf_intero" else None,
            return_live_stats=True,
            rollout_kwargs=extra_rk,
        )
        abl_wm = list(abl_out["world_means"])
        abl_m = dict(abl_out["metrics"])
        diffs = [float(b - a) for b, a in zip(base_abl_wm, abl_wm)]
        p_exact = float(cstats.exact_paired_sign_perm_pvalue(diffs))
        dz = float(cstats.paired_cohens_dz(diffs))
        ci_lo, ci_hi = cstats.bootstrap_ci95(diffs)
        base_abl_mean = float(np.mean(base_abl_wm))
        abl_mean = float(abl_m["J_life"])
        raw_pvals[ak] = p_exact
        entry: dict[str, Any] = {
            "base_j_life": base_abl_mean,
            "abl_j_life": abl_mean,
            "j_life": abl_mean,
            "J_life": abl_mean,
            "delta_j_life": float(base_abl_mean - abl_mean),
            "p_exact": p_exact,
            "cohens_dz": dz,
            "ci95_low": float(ci_lo),
            "ci95_high": float(ci_hi),
            "world_means": abl_wm,
            "s0_score": abl_m["s0_score"],
            "s1_score": abl_m["s1_score"],
            "u_rot_sum": abl_m["u_rot_sum"],
            "bite_sum": abl_m["bite_sum"],
            "s1_in_band_frac": abl_m["s1_in_band_frac"],
            "s2_in_band_frac": abl_m["s2_in_band_frac"],
            "bloat_honest_frac": abl_m["bloat_honest_frac"],
            "mot_fire_rate": abl_m.get("mot_fire_rate", 0.0),
            "glob_fire_rate": abl_m.get("glob_fire_rate", 0.0),
            "reg_fire_rates": abl_m.get("reg_fire_rates"),
            "inhib_fire_rates": abl_m.get("inhib_fire_rates"),
            "w_mean": abl_m.get("w_mean", 0.0),
            "w_zero_frac": abl_m.get("w_zero_frac", 0.0),
        }
        if ak in V61_ABLATION_ANNOTATIONS:
            entry["annotation"] = V61_ABLATION_ANNOTATIONS[ak]
            entry["role"] = "diamond_topology_integrity_check"
        ablations[ak] = entry

    holm_map = cstats.holm_bonferroni_adjust(raw_pvals)
    for ak, adj_p in holm_map.items():
        ablations[ak]["p_holm"] = float(adj_p)

    # 4. Stage 0 diagnostic checks (`omit_sens`, `zero_inter_bus`, `zero_hidden_regions`, `world_sens_diff`)
    stage0_diag: dict[str, Any] = {}
    for sk in V61_STAGE0_ABLATIONS:
        _, sk_flags = _build_ablation_kwargs(sk)
        sk_out = eval_v61_on_pond(
            g_cpu,
            world_seeds=eval_seeds,
            reps=1,
            birth_base=9001,
            n_mid=int(n_mid),
            total_ticks=min(600, t_ticks),
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            device=devs[0],
            eval_devices=devs,
            return_live_stats=True,
            rollout_kwargs=sk_flags,
        )
        sk_entry: dict[str, Any] = {
            "j_life": float(sk_out["metrics"]["J_life"]),
            "reg_fire_rates": sk_out["metrics"].get("reg_fire_rates"),
            "mot_fire_rate": sk_out["metrics"].get("mot_fire_rate"),
            "glob_fire_rate": sk_out["metrics"].get("glob_fire_rate"),
        }
        if sk in V61_ABLATION_ANNOTATIONS:
            sk_entry["annotation"] = V61_ABLATION_ANNOTATIONS[sk]
        stage0_diag[sk] = sk_entry

    # `world_sens_diff` across worlds 5201 vs 5202 under identical birth_seed=9001 over full eval ticks
    ws_full = measure_v61_world_sens_diff(
        g_cpu,
        birth_seeds=9001,
        world_seeds=(5201, 5202),
        n_mid=int(n_mid),
        total_ticks=t_ticks,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        device=devs[0],
    )
    ws_diag = {
        "birth_seed": 9001,
        "world_seeds": [5201, 5202],
        "total_ticks": t_ticks,
        "mean_abs_m_diff": float(ws_full["mean_abs_m_diff"]),
        "diff_tick_frac": float(ws_full["diff_tick_frac"]),
        "world_sens_diff": float(ws_full["world_sens_diff"]),
    }
    stage0_diag["world_sens_diff"] = dict(ws_diag)

    if verify_world_baselines:
        stage0_diag["pond_baselines"] = pond_v61.verify_v61_pond_baselines(device="cpu")

    # Adult convergence & live diagnostics summary
    live_d = dict(base_res.get("live_stats") or {})
    final_st = sample_res.get("final_state") or {}
    w_fin = final_st.get("W", final_st.get("edge_w"))
    adult_conv = {
        "w_mean": float(base_metrics.get("w_mean", 0.0)),
        "w_std": float(base_metrics.get("w_std", 0.0)),
        "w_zero_frac": float(base_metrics.get("w_zero_frac", 0.0)),
    }
    if torch.is_tensor(w_fin) and w_fin.numel() > 0:
        w_f64 = w_fin.detach().to(dtype=torch.float64)
        adult_conv["sample_w_mean"] = float(w_f64.mean().item())
        adult_conv["sample_w_std"] = float(w_f64.std().item())
        adult_conv["sample_w_zero_frac"] = float((w_f64 <= 1e-6).to(dtype=torch.float64).mean().item())

    diag_one = measure_v61_live_diagnostics(
        g_cpu,
        world_seeds=eval_seeds[:4],
        birth_seed=9001,
        n_mid=int(n_mid),
        total_ticks=min(300, t_ticks),
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        device=devs[0],
    )
    diag_one["world_sens_diff"] = dict(ws_diag)
    diag_one["world_sens_diff_mean_abs"] = float(ws_diag["mean_abs_m_diff"])
    diag_one["world_sens_diff_tick_frac"] = float(ws_diag["diff_tick_frac"])

    base_metrics["world_sens_diff_mean_abs"] = float(ws_diag["mean_abs_m_diff"])
    base_metrics["world_sens_diff_tick_frac"] = float(ws_diag["diff_tick_frac"])

    eval_wall = time.perf_counter() - t0
    reg_fr = list(base_metrics.get("reg_fire_rates", [0.0, 0.0, 0.0, 0.0]))
    int_fr = list(base_metrics.get("int_fire_rates", [0.0, 0.0, 0.0, 0.0]))
    inh_fr = list(base_metrics.get("inhib_fire_rates", [0.0, 0.0, 0.0, 0.0]))

    return {
        "arm": arm_canon,
        "world_id": str(world_id),
        "act_mode": "lif",
        "body_mode": "fish",
        "wire_mode": "static",
        "n_mid": int(n_mid),
        "total_ticks": t_ticks,
        "n_worlds": len(eval_seeds),
        "eval_reps": int(eval_reps),
        "abl_reps": abl_r,
        "config": {
            "arm": arm_canon,
            "n_mid": int(n_mid),
            "total_ticks": t_ticks,
            "eval_reps": int(eval_reps),
            "abl_reps": abl_r,
            "chunk_trials": eff_chunk,
            "eval_devices": [str(d) for d in devs],
        },
        "baseline": base_metrics,
        "summary": base_metrics,
        "j_life": j_mean,
        "J_life": j_mean,
        "j_life_mean": j_mean,
        "j_life_std": j_std,
        "world_means": base_world_means,
        "trial_j_life": base_j_mat.tolist(),
        "live_diagnostics": diag_one,
        "live_stats": live_d,
        "world_sens_diff": ws_diag,
        "node_frac": {
            "mot_fire_rate": float(base_metrics.get("mot_fire_rate", 0.0)),
            "glob_fire_rate": float(base_metrics.get("glob_fire_rate", 0.0)),
            "reg_fire_rates": reg_fr,
            "int_fire_rates": int_fr,
            "inhib_fire_rates": inh_fr,
        },
        "reg_fire_rates": reg_fr,
        "int_fire_rates": int_fr,
        "inhib_fire_rates": inh_fr,
        "inhib_rates": inh_fr,
        "inhib_rates_int": inh_fr,
        "mot_fire_rate": float(base_metrics.get("mot_fire_rate", 0.0)),
        "glob_fire_rate": float(base_metrics.get("glob_fire_rate", 0.0)),
        "ablations": ablations,
        "traj_sample": (
            {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in sample_res["traj"].items()}
            if isinstance(sample_res.get("traj"), dict)
            else (sample_res["traj"].detach().cpu() if torch.is_tensor(sample_res.get("traj")) else None)
        ),
        "adult_convergence": adult_conv,
        "stage0_diagnostics": stage0_diag,
        "raw_genome": g_cpu,
        "eval_wall_sec": float(eval_wall),
    }


# ==============================================================================
# Extra Exams (`brain_scaling`, `extended_life`, `lesion_25`)
# ==============================================================================

def _build_per_region_lesion_mask(
    batch_size: int,
    n_mid: int,
    lesion_frac: float,
    *,
    seed: int = 202607,
    device: torch.device,
) -> tuple[torch.Tensor, list[int]]:
    """Build deterministic `[B, sum(n_int_reg)]` mask marking `lesion_frac` free internals per region.

    Note: `1.0` marks a lesioned internal neuron, `0.0` marks an intact neuron.
    """
    _, _, n_int_reg, _ = validate_v61_n_mid(int(n_mid))
    n_int_tot = sum(n_int_reg)
    mask = torch.zeros((int(batch_size), n_int_tot), dtype=torch.float32, device="cpu")
    rng = np.random.default_rng(int(seed))
    n_les_per_reg: list[int] = []
    offset = 0
    for r in range(V61_R):
        n_int_r = int(n_int_reg[r])
        n_les_r = max(1, min(n_int_r, int(round(float(lesion_frac) * float(n_int_r)))))
        chosen = rng.choice(n_int_r, size=n_les_r, replace=False)
        for idx in chosen:
            mask[:, offset + int(idx)] = 1.0
        n_les_per_reg.append(n_les_r)
        offset += n_int_r
    return mask.to(device=device), n_les_per_reg


def run_v61_extra_exams(
    genome: torch.Tensor,
    *,
    arm: str = DEFAULT_V61_ARM,
    world_id: str = "pond_v61",
    world_tag: str | None = None,
    seed_tag: str | None = None,
    eval_reps: int = 2,
    n_mid: int = DEFAULT_N_MID,
    era_len: int | None = None,
    total_ticks: int = V61_T_TOTAL,
    long_ticks: int = 14400,
    lesion_frac: float = 0.25,
    scale_mids: Sequence[int] = V61_N_MIDS,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    device: str | torch.device | None = None,
    eval_devices: Sequence[torch.device | str] | None = None,
) -> dict[str, Any]:
    """Run V6.1 extra exams: `brain_scaling {384,768,1152}`, `extended_life {7200,14400}`, `lesion_25`."""
    enforce_pure_fp32()
    arm_canon = parse_v61_arm(arm)["arm"]
    if str(world_id) != "pond_v61":
        raise ValueError(f"celltype_v61 only supports world_id='pond_v61', got {world_id!r}")
    _ = (world_tag, seed_tag, era_len)

    t0 = time.perf_counter()
    dev = resolve_device_or_auto(device)
    devs = _normalize_eval_devices(eval_devices, dev)
    g_cpu = genome.detach().to(device="cpu", dtype=torch.float32)
    if g_cpu.ndim == 2 and g_cpu.shape[0] == 1:
        g_cpu = g_cpu[0]
    eval_seeds = list(V61_EVAL_WORLD_SEEDS)
    reps_i = int(eval_reps)

    # 1. Brain Scaling (`{384, 768, 1152}`), keeping `768` as shared native baseline reference.
    mids_list = [int(m) for m in scale_mids]
    if 768 not in mids_list:
        mids_list = sorted(set(mids_list) | {768})
    scale_results: dict[str, dict[str, Any]] = {}
    native_768: dict[str, Any] | None = None

    ordered_mids = [768] + [m for m in mids_list if m != 768]
    for nm in ordered_mids:
        validate_v61_n_mid(nm)
        c_nm = (
            int(chunk_trials)
            if (chunk_trials is not None and int(chunk_trials) > 0)
            else suggest_v61_chunk_trials(
                gpu_profile=gpu_profile,
                total_ticks=int(total_ticks),
                b_size=max(1, (len(eval_seeds) * reps_i) // max(1, len(devs))),
                n_mid=nm,
            )
        )
        r_nm = eval_v61_on_pond(
            g_cpu,
            world_seeds=eval_seeds,
            reps=reps_i,
            birth_base=9001,
            n_mid=nm,
            total_ticks=int(total_ticks),
            chunk_trials=c_nm,
            gpu_profile=gpu_profile,
            device=devs[0],
            eval_devices=devs,
            return_live_stats=True,
        )
        if nm == 768:
            native_768 = r_nm
        scale_results[str(nm)] = {
            "n_mid": int(nm),
            "j_life": float(r_nm["metrics"]["J_life"]),
            "J_life": float(r_nm["metrics"]["J_life"]),
            "world_means": list(r_nm["world_means"]),
            "summary": dict(r_nm["metrics"]),
            "live_stats": dict(r_nm.get("live_stats") or {}),
        }

    assert native_768 is not None
    wm_768 = list(native_768["world_means"])
    j_768 = float(native_768["metrics"]["J_life"])
    for nm_key, entry in scale_results.items():
        diffs = [float(a - b) for a, b in zip(entry["world_means"], wm_768)]
        entry["delta_vs_768"] = float(entry["j_life"] - j_768)
        entry["p_exact_vs_768"] = 1.0 if nm_key == "768" else float(cstats.exact_paired_sign_perm_pvalue(diffs))

    # 2. Extended Life (`7200` and `long_ticks=14400`)
    if int(n_mid) == 768:
        base_native = native_768
    else:
        c_native = (
            int(chunk_trials)
            if (chunk_trials is not None and int(chunk_trials) > 0)
            else suggest_v61_chunk_trials(
                gpu_profile=gpu_profile,
                total_ticks=int(total_ticks),
                b_size=max(1, (len(eval_seeds) * reps_i) // max(1, len(devs))),
                n_mid=int(n_mid),
            )
        )
        base_native = eval_v61_on_pond(
            g_cpu,
            world_seeds=eval_seeds,
            reps=reps_i,
            birth_base=9001,
            n_mid=int(n_mid),
            total_ticks=int(total_ticks),
            chunk_trials=c_native,
            gpu_profile=gpu_profile,
            device=devs[0],
            eval_devices=devs,
            return_live_stats=True,
        )
    j_3600 = float(base_native["metrics"]["J_life"])

    ext_ticks = sorted(set([7200, int(long_ticks)]))
    ext_dict: dict[str, Any] = {
        str(int(total_ticks)): {
            "total_ticks": int(total_ticks),
            "j_life": j_3600,
            "J_life": j_3600,
            "world_means": list(base_native["world_means"]),
            "summary": dict(base_native["metrics"]),
        }
    }
    for lt in ext_ticks:
        c_lt = (
            int(chunk_trials)
            if (chunk_trials is not None and int(chunk_trials) > 0)
            else suggest_v61_chunk_trials(
                gpu_profile=gpu_profile,
                total_ticks=int(lt),
                b_size=max(1, (len(eval_seeds) * reps_i) // max(1, len(devs))),
                n_mid=int(n_mid),
            )
        )
        r_lt = eval_v61_on_pond(
            g_cpu,
            world_seeds=eval_seeds,
            reps=reps_i,
            birth_base=9001,
            n_mid=int(n_mid),
            total_ticks=int(lt),
            chunk_trials=c_lt,
            gpu_profile=gpu_profile,
            device=devs[0],
            eval_devices=devs,
            return_live_stats=True,
        )
        j_lt = float(r_lt["metrics"]["J_life"])
        ext_dict[str(lt)] = {
            "total_ticks": int(lt),
            "j_life": j_lt,
            "J_life": j_lt,
            "world_means": list(r_lt["world_means"]),
            "summary": dict(r_lt["metrics"]),
            "live_stats": dict(r_lt.get("live_stats") or {}),
            "retention_vs_3600": float(j_lt / j_3600) if abs(j_3600) > 1e-8 else 0.0,
        }

    key_long = str(int(long_ticks))
    j_long = float(ext_dict[key_long]["j_life"])
    j_7200 = float(ext_dict.get("7200", ext_dict[key_long])["j_life"])
    ext_dict["j_life"] = j_long
    ext_dict["J_life"] = j_long
    ext_dict["retention_vs_3600"] = float(j_long / j_3600) if abs(j_3600) > 1e-8 else 0.0
    ext_dict["retention_vs_7200"] = float(j_long / j_7200) if abs(j_7200) > 1e-8 else 0.0
    ext_dict["retention_ratio"] = ext_dict["retention_vs_3600"]

    # 3. Lesion 25% of free internal neurons in each region
    c_les = (
        int(chunk_trials)
        if (chunk_trials is not None and int(chunk_trials) > 0)
        else suggest_v61_chunk_trials(
            gpu_profile=gpu_profile,
            total_ticks=int(total_ticks),
            b_size=max(1, (len(eval_seeds) * reps_i) // max(1, len(devs))),
            n_mid=int(n_mid),
        )
    )
    les_mask, n_les_per_reg = _build_per_region_lesion_mask(
        reps_i * len(eval_seeds), int(n_mid), float(lesion_frac), seed=202607, device=devs[0]
    )
    r_les = eval_v61_on_pond(
        g_cpu,
        world_seeds=eval_seeds,
        reps=reps_i,
        birth_base=9001,
        n_mid=int(n_mid),
        total_ticks=int(total_ticks),
        chunk_trials=c_les,
        gpu_profile=gpu_profile,
        device=devs[0],
        eval_devices=devs,
        return_live_stats=True,
        lesion_mask=les_mask,
    )
    j_les = float(r_les["metrics"]["J_life"])
    wm_intact = list(base_native["world_means"])
    wm_les = list(r_les["world_means"])
    diffs_les = [float(a - b) for a, b in zip(wm_intact, wm_les)]
    les_dict = {
        "lesion_frac": float(lesion_frac),
        "n_lesioned_per_reg": list(n_les_per_reg),
        "n_lesioned": int(sum(n_les_per_reg)),
        "j_life": j_les,
        "J_life": j_les,
        "intact_j_life": j_3600,
        "delta_vs_intact": float(j_3600 - j_les),
        "p_exact_vs_intact": float(cstats.exact_paired_sign_perm_pvalue(diffs_les)),
        "retention_ratio": float(j_les / j_3600) if abs(j_3600) > 1e-8 else 0.0,
        "world_means": wm_les,
        "summary": dict(r_les["metrics"]),
        "live_stats": dict(r_les.get("live_stats") or {}),
    }

    return {
        "arm": arm_canon,
        "world_id": str(world_id),
        "n_mid": int(n_mid),
        "eval_reps": reps_i,
        "total_ticks": int(total_ticks),
        "long_ticks": int(long_ticks),
        "brain_scaling": scale_results,
        "cross_body": None,
        "extended_life": ext_dict,
        "lesion_25": les_dict,
        "extra_wall_sec": float(time.perf_counter() - t0),
    }


# ==============================================================================
# Stage 0 6-Gate Preflight Verification & Multi-GPU Parity
# ==============================================================================

def preflight_verify_v61(
    target: Any = None,
    world_id: str = "pond_v61",
    world_entry: Any = None,
    op_id: str = "ga_spatial_v61",
    arm: str = DEFAULT_V61_ARM,
    n_pop: int = 384,
    n_mid: int = DEFAULT_N_MID,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all 6 Stage-0 V6.1 preflight gates on CUDA (`0 B spill`, parity, WDDM, 10-controller ladder, diamond, world_sens_diff)."""
    enforce_pure_fp32()
    _ = (target, world_entry)
    dev = resolve_device_or_auto(device)
    if dev.type != "cuda":
        raise RuntimeError(f"preflight_verify_v61 requires CUDA device, got {dev}")
    arm_canon = parse_v61_arm(arm)["arm"]

    # Gate 1: Zero-spill across {384,768,1152}, K_cand=64 dev_wire parity, diamond min_hops=6,
    #         max(0, tanh(z_h1)) forced decay, all 11 ablations, dual_perm==0.0, multi-GPU, WDDM < 1.0s.
    parity_rep = verify_v61_cuda_parity(
        device=dev,
        n_mid=DEFAULT_N_MID,
        n_ticks=max(96, int(n_ticks)),
        gpu_profile=gpu_profile,
        verbose=verbose,
    )
    all_zero_spill = bool(parity_rep.get("all_zero_spill", False))
    all_parity_ok = bool(parity_rep.get("passed", False))
    decay_zero_ok = (
        float(parity_rep.get("zeroable_decay_zero_frac", 0.0)) == 1.0
        and float(parity_rep.get("zeroable_decay_err", 1.0)) < 1e-6
    )

    # Gate 2: Multi-GPU candidate-sharded parity (`1D` scores AND `return_per_world=True` `[M, n_dev]`)
    g_pair = init_v61_population(4, seed=202612, device="cpu")
    pb_4 = pond_v61.build_v61_pond_batch(list(V61_DEV_WORLD_SEEDS), total_ticks=64, body_mode="fish", device=dev)
    s_single = eval_candidates_v61(
        g_pair,
        world_batch=pb_4,
        birth_seeds=42,
        n_mid=768,
        total_ticks=64,
        gpu_profile=gpu_profile,
        device=dev,
        eval_devices=None,
    )
    s_multi = eval_candidates_v61(
        g_pair,
        world_batch=pb_4,
        birth_seeds=42,
        n_mid=768,
        total_ticks=64,
        gpu_profile=gpu_profile,
        device=dev,
        eval_devices=[dev, dev],
    )
    pw_single = eval_candidates_v61(
        g_pair,
        world_batch=pb_4,
        birth_seeds=42,
        n_mid=768,
        total_ticks=64,
        gpu_profile=gpu_profile,
        device=dev,
        eval_devices=None,
        return_per_world=True,
    )
    pw_multi = eval_candidates_v61(
        g_pair,
        world_batch=pb_4,
        birth_seeds=42,
        n_mid=768,
        total_ticks=64,
        gpu_profile=gpu_profile,
        device=dev,
        eval_devices=[dev, dev],
        return_per_world=True,
    )
    cand_multi_gpu_max_diff = max(
        float((s_single.cpu() - s_multi.cpu()).abs().max().item()),
        float((pw_single.cpu() - pw_multi.cpu()).abs().max().item()),
    )
    pw_shape_ok = tuple(pw_single.shape) == (4, len(V61_DEV_WORLD_SEEDS))

    # Gate 3: PondWorld-V6.1 10-controller baseline verification (`blind_circle < chase_any`, 0% overlap, etc.)
    pond_bl = pond_v61.verify_v61_pond_baselines(device="cpu", verbose=verbose)
    pond_bl_ok = bool(pond_bl.get("passed", pond_bl.get("ok", pond_bl.get("all_ok", False))))

    # Spatial grid check for `op_id == "ga_spatial_v61"`
    grid_shape: tuple[int, int] | None = None
    if str(op_id) == "ga_spatial_v61":
        from experiments.evo.ops.ga_spatial_v61 import resolve_v61_spatial_grid

        grid_shape = tuple(int(x) for x in resolve_v61_spatial_grid(int(n_pop)))

    # Gate 4: Stage 0 Dark-Room (`omit_sens == 0.0`), Inter-Bus Cut (`zero_inter_bus`), & Diamond Integrity (`zero_hidden_regions`)
    smoke_mid = 768 if int(n_mid) in (192, 768) else int(n_mid)
    validate_v61_n_mid(smoke_mid)
    g_one = init_v61_genome(arm, seed=17, device=dev)
    pb_s0 = pond_v61.build_v61_pond_batch(list(V61_DEV_WORLD_SEEDS), total_ticks=120, body_mode="fish", device=dev)
    dev_one = develop_v61_batch(g_one.unsqueeze(0), birth_seeds=42, n_mid=smoke_mid, device=dev)
    dev_4 = _repeat_developed_buffers(dev_one, len(V61_DEV_WORLD_SEEDS))
    out_omit_sens = run_v61_rollout(dev_4, pb_s0, omit_sens=True, total_ticks=120, gpu_profile=gpu_profile, return_live_stats=True)
    out_zero_bus = run_v61_rollout(dev_4, pb_s0, zero_inter_bus=True, total_ticks=120, gpu_profile=gpu_profile, return_live_stats=True)
    out_zero_hid = run_v61_rollout(dev_4, pb_s0, zero_hidden_regions=True, total_ticks=120, gpu_profile=gpu_profile, return_live_stats=True)
    ls_omit = _scalarize_live_stats(out_omit_sens.get("live_stats"))
    ls_bus = _scalarize_live_stats(out_zero_bus.get("live_stats"))
    ls_hid = _scalarize_live_stats(out_zero_hid.get("live_stats"))
    omit_sens_max_rate = max(
        list(ls_omit["reg_fire_rates"]) + [float(ls_omit["mot_fire_rate"]), float(ls_omit["glob_fire_rate"])]
    )
    zero_bus_reg_rates = list(ls_bus["reg_fire_rates"])
    zero_inter_bus_ok = (max(zero_bus_reg_rates[1:]) == 0.0) and (float(ls_bus["mot_fire_rate"]) == 0.0)
    zero_hid_reg_rates = list(ls_hid["reg_fire_rates"])
    zero_hidden_regions_ok = (
        max(zero_hid_reg_rates[1:3]) == 0.0 and float(ls_hid["mot_fire_rate"]) == 0.0
    )

    # Gate 5: Gen = 0 LHS[-1, 1]^1633 Living Organism Smoke (`N = 192`, `N_mid = 768`, `T = 300`, `4` DEV worlds)
    #         + Diamond invariants (`min_hops == 6`, `0` shortcuts, `0` R0<->R3 edges, `K_cand = 64`, `R0 S cols`)
    smoke_pop = min(192, max(16, int(n_pop)))
    g_smoke = init_v61_population(smoke_pop, seed=2026, device="cpu").to(device=dev)
    b_seeds_smoke = torch.arange(100, 100 + smoke_pop, dtype=torch.int64, device=dev)
    dev_smoke = develop_v61_batch(
        g_smoke,
        birth_seeds=b_seeds_smoke,
        n_mid=smoke_mid,
        k_cand=V61_K_CAND,
        w0_mode="sigmoid",
        device=dev,
    )
    reach_smoke = compute_s_to_motor_reachability(dev_smoke)
    diamond_smoke = check_v61_diamond_topology(dev_smoke)
    r0_cols_smoke = compute_v61_r0_s_col_counts(dev_smoke)
    w0_zero_frac = float((dev_smoke["W0"] <= 1e-6).to(dtype=torch.float64).mean().item())

    pb_smoke = pond_v61.build_v61_pond_batch(list(V61_DEV_WORLD_SEEDS), total_ticks=300, body_mode="fish", device=dev)
    c_smoke = suggest_v61_chunk_trials(gpu_profile=gpu_profile, total_ticks=300, b_size=smoke_pop, n_mid=smoke_mid)
    out_smoke = run_v61_rollout(
        dev_smoke,
        pb_smoke,
        total_ticks=300,
        chunk_trials=c_smoke,
        gpu_profile=gpu_profile,
        return_live_stats=True,
    )
    ls_smoke = _scalarize_live_stats(out_smoke.get("live_stats"))
    sum_smoke = _extract_summary_metrics(out_smoke, out_smoke.get("live_stats"), pb_smoke)
    a1_vec = out_smoke["live_stats"]["always_1_frac"].detach().to(dtype=torch.float64)
    a1_median = float(a1_vec.median().item())
    a1_zero_frac = float((a1_vec == 0.0).to(dtype=torch.float64).mean().item())

    # Gate 6: `world_sens_diff` telemetry on `g_smoke` (same birth_seeds, world 5201 vs 5202, T=300)
    ws_smoke = measure_v61_world_sens_diff(
        g_smoke,
        birth_seeds=b_seeds_smoke.tolist(),
        world_seeds=(5201, 5202),
        n_mid=smoke_mid,
        total_ticks=300,
        chunk_trials=suggest_v61_chunk_trials(gpu_profile=gpu_profile, total_ticks=300, b_size=2 * smoke_pop, n_mid=smoke_mid),
        gpu_profile=gpu_profile,
        backend="cuda",
        device=dev,
    )
    world_sens_diff_ok = (
        float(ws_smoke["mean_abs_m_diff"]) > 0.0
        and float(ws_smoke["diff_tick_frac"]) > 0.0
        and int(ws_smoke["mot_alive_count"]) > 0
        and float(ws_smoke["world_sens_diff_alive"]) > 0.0
    )

    gen0_smoke = {
        "n_genomes": int(smoke_pop),
        "n_mid": int(smoke_mid),
        "k_cand": int(V61_K_CAND),
        "w0_mode": "sigmoid",
        "g_theta_anchor": float(V61_ANCHOR_GTHETA),
        "total_ticks": 300,
        "j_life_mean": float(sum_smoke["J_life"]),
        "u_rot_sum": float(sum_smoke["u_rot_sum"]),
        "bite_sum": float(sum_smoke["bite_sum"]),
        "alive_frac": float(ls_smoke["alive_frac"]),
        "firing_density": float(ls_smoke["firing_density"]),
        "always_1_frac": float(ls_smoke["always_1_frac"]),
        "always_1_frac_median": a1_median,
        "always_1_frac_zero_frac": a1_zero_frac,
        "mot_alive_frac": float(ls_smoke["mot_alive_frac"]),
        "mot_dead_port_frac": float(ls_smoke["mot_dead_port_frac"]),
        "reg_fire_rates": [float(x) for x in ls_smoke["reg_fire_rates"]],
        "inhib_fire_rates": [float(x) for x in ls_smoke["inhib_fire_rates"]],
        "mot_fire_rate": float(ls_smoke["mot_fire_rate"]),
        "glob_fire_rate": float(ls_smoke["glob_fire_rate"]),
        "w0_mean": float(dev_smoke["W0"].mean().item()),
        "w0_zero_frac": w0_zero_frac,
        "w_mean": float(ls_smoke["w_mean"]),
        "w_zero_frac": float(ls_smoke["w_zero_frac"]),
        "reachable_s_to_motor_frac": float(reach_smoke["reachable_s_to_motor_frac"]),
        "min_hops_s_to_motor": int(diamond_smoke["min_hops_s_to_motor"]),
        "max_min_hops_s_to_motor": int(reach_smoke["max_min_hops_s_to_motor"]),
        "r0_to_r3_edges": int(diamond_smoke["r0_to_r3_edges"]),
        "r3_to_r0_edges": int(diamond_smoke["r3_to_r0_edges"]),
        "port_repair_total": _as_int(dev_smoke["port_repair_cnt"]),
        "port_repair_mean": float(_as_int(dev_smoke["port_repair_cnt"])) / float(smoke_pop),
        "s_out_min_global": _as_int(dev_smoke["s_out_min"]),
        "in_out_min_global": _as_int(dev_smoke["in_out_min"]),
        "shortcut_total": _as_int(dev_smoke["shortcut_cnt"]),
        "r0_s_col_counts": r0_cols_smoke,
        "world_sens_diff": {
            "world_seeds": list(ws_smoke["world_seeds"]),
            "total_ticks": int(ws_smoke["total_ticks"]),
            "mean_abs_m_diff": float(ws_smoke["mean_abs_m_diff"]),
            "diff_tick_frac": float(ws_smoke["diff_tick_frac"]),
            "world_sens_diff_alive": float(ws_smoke["world_sens_diff_alive"]),
            "diff_tick_frac_alive": float(ws_smoke["diff_tick_frac_alive"]),
            "mot_alive_count": int(ws_smoke["mot_alive_count"]),
        },
    }

    gpu_info = get_v61_gpu_profile_info(gpu_profile=gpu_profile, device=dev)
    wddm_info = dict(parity_rep.get("wddm_check") or {})
    bm_info = dict(parity_rep.get("benchmark") or {})
    all_wddm_ok = bool(wddm_info.get("under_1s", False))
    diamond_ok = (
        bool(diamond_smoke["passed"])
        and int(diamond_smoke["r0_to_r3_edges"]) == 0
        and int(diamond_smoke["r3_to_r0_edges"]) == 0
        and int(diamond_smoke["shortcut_cnt"]) == 0
        and int(diamond_smoke["min_hops_s_to_motor"]) == 6
        and int(parity_rep.get("min_hops_n768", 0)) == 6
        and int(diamond_smoke["s_out_min"]) >= 1
        and int(diamond_smoke["in_out_min"]) >= 1
        and min(r0_cols_smoke["cols_0_to_3_mean_per_brain"]) > 0.0
    )
    gen0_alive_ok = (
        (w0_zero_frac == 0.0)
        and (0.0 <= float(ls_smoke["w_zero_frac"]) < 0.95)
        and (a1_median < 0.10)
        and (float(ls_smoke["alive_frac"]) > 0.15)
        and (float(reach_smoke["reachable_s_to_motor_frac"]) > 0.30)
    )
    gates = {
        "gate1_zero_spill_parity_wddm_gru": bool(all_zero_spill and all_parity_ok and all_wddm_ok and decay_zero_ok),
        "gate2_multi_gpu_cand_crn_parity": bool((cand_multi_gpu_max_diff == 0.0) and pw_shape_ok),
        "gate3_pond_10_controller_ladder": bool(pond_bl_ok),
        "gate4_diamond_and_bus_cuts": bool(
            diamond_ok and (omit_sens_max_rate == 0.0) and zero_inter_bus_ok and zero_hidden_regions_ok
        ),
        "gate5_gen0_lhs_survival": bool(gen0_alive_ok),
        "gate6_world_sens_diff": bool(world_sens_diff_ok),
    }
    all_ok = all(gates.values())
    if not all_ok:
        raise RuntimeError(f"V6.1 preflight gates failed: gates={gates}")

    return {
        "ok": bool(all_ok),
        "passed": bool(all_ok),
        "gates": gates,
        "brain_id": "celltype_v61",
        "world_id": str(world_id),
        "op_id": str(op_id),
        "arm": arm_canon,
        "grid_shape": grid_shape,
        "k_cand": int(V61_K_CAND),
        "g_theta_anchor": float(V61_ANCHOR_GTHETA),
        "w0_mode": "sigmoid",
        "gpu_profile": gpu_info,
        "all_zero_spill": bool(all_zero_spill),
        "all_parity_ok": bool(all_parity_ok),
        "all_wddm_under_1s": bool(all_wddm_ok),
        "decay_zero_ok": bool(decay_zero_ok),
        "cand_multi_gpu_max_diff": float(cand_multi_gpu_max_diff),
        "diamond_topology": diamond_smoke,
        "omit_sens_max_rate": float(omit_sens_max_rate),
        "zero_inter_bus_reg_rates": zero_bus_reg_rates,
        "zero_inter_bus_ok": bool(zero_inter_bus_ok),
        "zero_hidden_regions_reg_rates": zero_hid_reg_rates,
        "zero_hidden_regions_ok": bool(zero_hidden_regions_ok),
        "pond_baselines": pond_bl,
        "world_baselines": pond_bl,
        "world_sens_diff": gen0_smoke["world_sens_diff"],
        "gen0_lif_survival": gen0_smoke,
        "benchmark": {
            "n_mid_768_speedup": float(bm_info.get("speedup_x", 0.0)),
            "n_mid_768_cuda_sec": float(bm_info.get("cuda_sec", 0.0)),
            "n_mid_768_torch_sec": float(bm_info.get("torch_sec", 0.0)),
            "n_mid_768_wddm_launch_sec": float(wddm_info.get("launch_sec", 0.0)),
            "n_mid_768_chunk_trials": int(wddm_info.get("chunk_trials", 0)),
        },
        "details": {
            "gates": gates,
            "parity_report": parity_rep,
            "cand_multi_gpu_max_diff": float(cand_multi_gpu_max_diff),
            "omit_sens_max_rate": float(omit_sens_max_rate),
            "zero_inter_bus_reg_rates": zero_bus_reg_rates,
            "zero_hidden_regions_reg_rates": zero_hid_reg_rates,
            "diamond_topology": diamond_smoke,
            "gen0_smoke": gen0_smoke,
        },
    }


def summarize_v61_runs(
    target: Any = None,
    runs_dir: str | Path = ".",
    out_dir: str | Path | None = None,
    preset_id: str = "v61",
    brain_id: str = "celltype_v61",
    world_id: str = "pond_v61",
    op_id: str = "ga_spatial_v61",
    arms: Sequence[str] = V61_ALL_ARMS,
    seeds: Sequence[int] = (),
    gpu_profile: str = "auto",
    verbose: bool = True,
    wall_sec: float = 0.0,
) -> dict[str, Any]:
    """Delegate V6.1 summary generation to `experiments.evo.runner.build_v61_summary`."""
    _ = (target, preset_id, brain_id, world_id, op_id, arms, seeds, gpu_profile, wall_sec)
    from experiments.evo.runner import build_v61_summary

    return build_v61_summary(out_dir if out_dir is not None else runs_dir, verbose=verbose)


# ==============================================================================
# Registry Entry (`BrainEntry`)
# ==============================================================================

BRAIN_ENTRY = BrainEntry(
    spec=BRAIN_SPEC,
    make_bounds=make_v61_bounds,
    init_genome=init_v61_genome,
    decode_genome=decode_v61_genome,
    develop_batch=develop_v61_batch,
    eval_candidates=eval_candidates_v61,
    evaluate_full=evaluate_v61_full,
    train_arm=train_v61_arm,
    make_zero_degenerate_genome=make_v61_zero_degenerate_genome,
    preflight_fn=preflight_verify_v61,
    run_extra_exams=run_v61_extra_exams,
    summarize_fn=summarize_v61_runs,
    pack_files=(
        "experiments/evo/brains/celltype_v61.py",
        "experiments/evo/brains/celltype_v61_kernel.py",
    ),
    arm_specs=V61_ARM_SPECS,
    default_arm=DEFAULT_V61_ARM,
    extra={
        "version_code": "v61",
        "supports_multi_gpu_sharding": True,
        "supports_per_world_crn": True,
        "v61_ablations": V61_ABLATION_KEYS,
        "legacy_names": ("celltype_v61_model",),
    },
)

BRAIN_ENTRIES: tuple[BrainEntry, ...] = (BRAIN_ENTRY,)


def get_brain_entries() -> tuple[BrainEntry, ...]:
    return BRAIN_ENTRIES


__all__ = [
    "ALL_V61_ARMS",
    "BRAIN_ENTRIES",
    "BRAIN_ENTRY",
    "BRAIN_SPEC",
    "DEFAULT_N_MID",
    "DEFAULT_V61_ARM",
    "V61_ABLATION_ANNOTATIONS",
    "V61_ABLATION_KEYS",
    "V61_ALL_ARMS",
    "V61_ANCHOR_BI",
    "V61_ANCHOR_BTYPE",
    "V61_ANCHOR_GTHETA",
    "V61_ARM_SPECS",
    "V61_A_PORTS",
    "V61_BRAIN_SPEC",
    "V61_CELL_DIM",
    "V61_DEFAULT_EVO_GENS",
    "V61_DEV_WORLD_SEEDS",
    "V61_DIM",
    "V61_DYN_DIM",
    "V61_EVAL_WORLD_SEEDS",
    "V61_G_GLOB",
    "V61_K_CAND",
    "V61_K_IN",
    "V61_MILESTONE_GENS",
    "V61_N_MIDS",
    "V61_N_OUT",
    "V61_PLAST_DIM",
    "V61_PORT_DYN_DIM",
    "V61_P_SENS",
    "V61_R",
    "V61_REG_DIM",
    "V61_STAGE0_ABLATIONS",
    "V61_TYPE_DIM",
    "V61_T_TOTAL",
    "V61_VAL_DEV_SEEDS",
    "V61_WIRE_DIM",
    "check_v61_diamond_topology",
    "compute_s_to_motor_reachability",
    "compute_v61_r0_s_col_counts",
    "compute_v61_world_sens_diff",
    "compute_world_sens_diff_from_m_log",
    "decode_v61_genome",
    "decode_v61_genomes",
    "develop_v61_batch",
    "eval_candidates_v61",
    "eval_v61_on_pond",
    "evaluate_v61_full",
    "get_brain_entries",
    "init_v61_genome",
    "init_v61_population",
    "make_v61_bounds",
    "make_v61_zero_degenerate_genome",
    "measure_v61_live_diagnostics",
    "measure_v61_world_sens_diff",
    "parse_v61_arm",
    "permute_v61_dev_bufs",
    "preflight_verify_v61",
    "run_v61_extra_exams",
    "run_v61_rollout",
    "summarize_v61_runs",
    "train_v61_arm",
]
