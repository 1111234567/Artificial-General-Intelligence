"""Standalone 3-arm controlled Speciated SHADE ablation (V2) on `mirror_s_long`:
  - Arm A (`mac_v2_abs`,    23D): Unbounded viscous 8x8x8 MAC NS fluid + L2 beam + hbar,
                                  unsigned `c_in * P2G(|obs|)` pressure pump, ALL coupling constants in genome.
  - Arm B (`mac_v2_signed`, 24D): Adds unbounded real `c_sgn * P2G(obs)` signed pressure source/sink.
  - Arm C (`mac_v2_dye`,    36D): Adds dual non-negative transported passive dyes `C+` (`relu(obs)`) and `C-` (`relu(-obs)`)
                                  advected & diffused on the 8x8x8 MAC grid with asymmetric plasticity & bias gating.

All runs use:
  - Per-era late mean fitness (last 25% of each era via external read-only `score_mask`, zero era-ID leak into agent/fluid)
  - Larger population (`n_pop=96, evo_gens=80, n_dev=4, 3 seeds`) with scaled speciation (`min_sp=6, max_sp=12`)
  - Hardware-accelerated NVRTC kernel for BOTH RTX 4060 Ti (`sm_89`) and Colab Tesla T4 (`sm_75`):
      * `384` threads/block, `2 blocks/SM` (`<= 80` regs/thread, `0B` spill, `<= 32.5 KB` smem -> `2 blocks/SM` on T4 64 KB!)
      * Coalesced `(U, 16, 2*n_mid)` + `(U, a_dim*32)` `short4` L2 geometry & vectorized `float2 wk_mL=(W, ks)`
      * Single-pass fast beam Step A (`12` `eh` regs + `sh_tmp_pool`) + 4-warp motor + Fused Spectral Step C+D + 4-lane/parallel Step E
      * Single-launch full rollout on Linux (no WDDM TDR), WDDM-safe chunking on Windows
      * Sorted full-batch dispatch (`1024 // w_per_cand`)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any


def _resolve_repo_root(cli_root: str | None = None) -> Path:
    cands: list[Path] = []
    if cli_root:
        cands.append(Path(cli_root))
    env_r = os.environ.get("AGI_REPO_ROOT", "").strip()
    if env_r:
        cands.append(Path(env_r))
    cands.append(Path(__file__).resolve().parents[2])
    for p in cands:
        if (p / "experiments" / "genomic_agent" / "world.py").is_file():
            return p.resolve()
    raise FileNotFoundError(f"Could not locate experiments/genomic_agent/world.py in {cands}")


def _preparse_repo_root() -> Path:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--repo-root", type=str, default=None)
    ns, _ = ap.parse_known_args()
    return _resolve_repo_root(ns.repo_root)


REPO_ROOT = _preparse_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from experiments.genomic_agent.highres_fluid_genetics import (
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    _sample_cauchy_pos,
    _sample_norm_unit,
    build_dynamic_dev_stream,
    dynamic_dev_seeds,
    update_shade_memory,
)
from experiments.genomic_agent.highres_fluid_kernel import _init_nvrtc
from experiments.genomic_agent.laminar_fluid_kernel import (
    init_laminar_fluid_batch,
    permute_laminar_state_and_params,
)
from experiments.genomic_agent.minimal_ablation_study import (
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS

DATA_DIR = REPO_ROOT / "data" / "mac-ns-fluid"
BASELINE_CKPT_PATH = DATA_DIR / "neg_weight_shade_ckpt.pt"
GRAPH_NS_CKPT_PATH = DATA_DIR / "ns_bleed_hbar_ckpt.pt"
MAC_V1_CKPT_PATH = DATA_DIR / "ns_mac_hbar_ckpt.pt"

MAC_N: int = 8
MAC_CELLS: int = 512

ARM_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "name": "mac_v2_abs",
        "arm_mode": 0,
        "dim": 23,
        "blocks": (slice(0, 7), slice(7, 13), slice(13, 23)),
    },
    "B": {
        "name": "mac_v2_signed",
        "arm_mode": 1,
        "dim": 24,
        "blocks": (slice(0, 7), slice(7, 13), slice(13, 24)),
    },
    "C": {
        "name": "mac_v2_dye",
        "arm_mode": 2,
        "dim": 36,
        "blocks": (slice(0, 7), slice(7, 13), slice(13, 23), slice(23, 36)),
    },
}
NAME_TO_ARM_KEY: dict[str, str] = {v["name"]: k for k, v in ARM_SPECS.items()}
ALL_METRICS_V2: tuple[str, ...] = PROBE_METRICS + (
    "era2_late_acc",
    "late3_mean_acc_300",
    "late3_mean_acc_100",
    "dead_motor_frac",
)

_V2_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]] = {}
_OLD_BASE_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]] = {}


def normalize_arm_key(arm: str) -> str:
    s = str(arm).strip()
    if s.upper() in ARM_SPECS:
        return s.upper()
    if s in NAME_TO_ARM_KEY:
        return NAME_TO_ARM_KEY[s]
    raise ValueError(f"Unknown arm {arm!r}")


def _logit(p: float) -> float:
    pc = min(0.9999, max(0.0001, float(p)))
    return math.log(pc / (1.0 - pc))


def _build_spectral_tables_np() -> dict[str, np.ndarray]:
    n = 8
    inv_h2 = float(n * n)
    m = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]

    scale_n = np.where(m == 0, math.sqrt(1.0 / n), 0.5)
    q_dct2 = (scale_n * np.cos(math.pi * m * (i + 0.5) / n)).astype(np.float32)
    lam_n = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)

    m7 = np.arange(1, n, dtype=np.float64)[:, None]
    k7 = np.arange(1, n, dtype=np.float64)[None, :]
    q_dst1 = (0.5 * np.sin(math.pi * m7 * k7 / n)).astype(np.float32)
    lam_d = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(1, n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)

    q_per = np.zeros((n, n), dtype=np.float64)
    j = np.arange(n, dtype=np.float64)
    q_per[0, :] = math.sqrt(1.0 / n)
    q_per[1, :] = 0.5 * np.cos(2.0 * math.pi * 1.0 * j / n)
    q_per[2, :] = 0.5 * np.sin(2.0 * math.pi * 1.0 * j / n)
    q_per[3, :] = 0.5 * np.cos(2.0 * math.pi * 2.0 * j / n)
    q_per[4, :] = 0.5 * np.sin(2.0 * math.pi * 2.0 * j / n)
    q_per[5, :] = 0.5 * np.cos(2.0 * math.pi * 3.0 * j / n)
    q_per[6, :] = 0.5 * np.sin(2.0 * math.pi * 3.0 * j / n)
    q_per[7, :] = math.sqrt(1.0 / n) * ((-1.0) ** j)
    k_per = np.array([0, 1, 1, 2, 2, 3, 3, 4], dtype=np.float64)
    lam_p = (4.0 * inv_h2 * (np.sin(math.pi * k_per / n) ** 2)).astype(np.float32)

    dx_eig = (16.0 * np.sin(math.pi * np.arange(1, n, dtype=np.float64) / 16.0)).astype(np.float32)
    per_partner = np.array([0, 2, 1, 4, 3, 6, 5, 7], dtype=np.int32)
    s2 = math.sqrt(2.0)
    dp_a = np.array(
        [0.0, 4.0 * s2 - 8.0, 4.0 * s2 - 8.0, -8.0, -8.0, -4.0 * s2 - 8.0, -4.0 * s2 - 8.0, -16.0],
        dtype=np.float32,
    )
    dp_b = np.array(
        [0.0, 4.0 * s2, -4.0 * s2, 8.0, -8.0, 4.0 * s2, -4.0 * s2, 0.0],
        dtype=np.float32,
    )
    return {
        "q_dct2": q_dct2,
        "lam_n": lam_n,
        "q_dst1": q_dst1,
        "lam_d": lam_d,
        "q_per": q_per.astype(np.float32),
        "lam_p": lam_p,
        "dx_eig": dx_eig,
        "per_partner": per_partner,
        "dp_a": dp_a,
        "dp_b": dp_b,
    }


_SPEC_NP = _build_spectral_tables_np()


def _c_f32(x: float) -> str:
    s = f"{float(x):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _format_c_1d(arr: np.ndarray, name: str) -> str:
    vals = ", ".join(_c_f32(float(x)) for x in arr.reshape(-1))
    return f"__constant__ float {name}[{arr.size}] = {{{vals}}};"


def _format_c_1i(arr: np.ndarray, name: str) -> str:
    vals = ", ".join(str(int(x)) for x in arr.reshape(-1))
    return f"__constant__ int {name}[{arr.size}] = {{{vals}}};"


def _format_c_2d(arr: np.ndarray, name: str) -> str:
    r, c = arr.shape
    rows = ["{" + ", ".join(_c_f32(float(x)) for x in arr[ri]) + "}" for ri in range(r)]
    return f"__constant__ float {name}[{r}][{c}] = {{\n    " + ",\n    ".join(rows) + "\n};"


def _wrap01_torch(w: torch.Tensor) -> torch.Tensor:
    r = w - torch.floor(w)
    return torch.where(torch.isfinite(r) & (r >= 0.0) & (r < 1.0), r, torch.zeros_like(r))


def build_late_score_mask(
    total_ticks: int,
    era_bounds: tuple[int, ...],
    *,
    late_frac: float = 0.25,
    device: torch.device,
) -> torch.Tensor:
    """External per-era late evaluation mask; never visible to neural/fluid dynamics."""
    mask = torch.zeros((int(total_ticks),), dtype=torch.uint8, device=device)
    for b0, b1 in zip(era_bounds[:-1], era_bounds[1:]):
        tail = max(1, int(round((int(b1) - int(b0)) * float(late_frac))))
        mask[max(int(b0), int(b1) - tail) : int(b1)] = 1
    assert int(mask.sum().item()) > 0
    return mask


# ---------------------------------------------------------------------------
# Genome encoding/decoding (23D / 24D / 36D) — ALL parameters evolvable
# ---------------------------------------------------------------------------

def make_v2_init_center(arm: str) -> torch.Tensor:
    ak = normalize_arm_key(arm)
    vals: list[float] = [
        # Block 0 (0..6): Fast neural & synaptic
        math.log(20.0),    # 0: d_ticks >= 1
        math.log(1.10),    # 1: sigma_w0
        _logit(0.60),      # 2: lam_u
        math.log(0.05),    # 3: h_target
        math.log(0.035),   # 4: eta_th_trial
        _logit(0.01),      # 5: lam_th_trial
        math.log(0.45),    # 6: l_syn (synaptic only)
        # Block 1 (7..12): Trial plasticity & baseline
        math.log(3.00),    # 7: headroom
        math.log(0.50),    # 8: lr_abs
        _logit(0.75),      # 9: lam_c_trial
        _logit(0.55),      # 10: lam_e_trial
        _logit(0.08),      # 11: lam_hbar_trial
        _logit(0.06),      # 12: lam_r
        # Block 2 (13..22): Unbounded viscous MAC NS + all coupling parameters
        _logit(0.18),      # 13: nu
        _logit(0.10),      # 14: gamma_p
        math.log(0.15),    # 15: c_s
        math.log(0.005),   # 16: mu_visc
        math.log(0.10),    # 17: mu_adv
        math.log(1.50),    # 18: c_in
        2.0,               # 19: c_alpha
        math.log(1.0),     # 20: v_sat (beam velocity saturation scale)
        math.log(1.0),     # 21: v_sat_pl (plasticity velocity gate scale)
        _logit(0.80),      # 22: beta_flow_pl (0 -> decoupled, 1 -> pure vhat gating)
    ]
    if ak == "B":
        vals.append(0.0)   # 23: c_sgn in R (zero prior bias)
    elif ak == "C":
        vals.extend(
            [
                _logit(0.08),      # 23: gamma_dp
                _logit(0.08),      # 24: gamma_dm
                math.log(0.0005),  # 25: kappa_dp
                math.log(0.0005),  # 26: kappa_dm
                math.log(0.25),    # 27: mu_adv_dp
                math.log(0.25),    # 28: mu_adv_dm
                math.log(1.0),     # 29: c_in_dp
                math.log(1.0),     # 30: c_in_dm
                0.0,               # 31: w_pl_dp
                0.0,               # 32: w_pl_dm
                0.0,               # 33: b_pl_dye (2*sigmoid(0) = 1.0 neutral)
                0.0,               # 34: w_u_dp
                0.0,               # 35: w_u_dm
            ]
        )
    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == int(ARM_SPECS[ak]["dim"])
    return out


def decode_v2_genome(raw_g: torch.Tensor, arm: str) -> dict[str, torch.Tensor]:
    ak = normalize_arm_key(arm)
    exp_dim = int(ARM_SPECS[ak]["dim"])
    if int(raw_g.shape[-1]) != exp_dim:
        raise ValueError(f"Expected dim={exp_dim} for arm {ak}, got {raw_g.shape[-1]}")

    d_ticks_raw = torch.round(torch.exp(raw_g[..., 0])).clamp_min(1.0)
    d_ticks = torch.clamp(d_ticks_raw, max=1e6).to(torch.int32)
    d_f = d_ticks.to(torch.float32)

    sigma_w0 = torch.exp(raw_g[..., 1])
    lam_u = torch.sigmoid(raw_g[..., 2])
    h_target = torch.exp(raw_g[..., 3])
    eta_th_trial = torch.exp(raw_g[..., 4])
    eta_th = eta_th_trial / d_f
    lam_th_trial = torch.sigmoid(raw_g[..., 5])
    lth_c = lam_th_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_th = -torch.expm1(torch.log1p(-lth_c) / d_f)
    l_syn = torch.exp(raw_g[..., 6]).clamp_min(1e-6)

    headroom = torch.exp(raw_g[..., 7]).clamp_min(1e-12)
    w_scale = sigma_w0 * (1.0 + headroom)
    z_init_std = 0.5 * torch.log1p(2.0 / headroom)

    lr_abs = torch.exp(raw_g[..., 8])
    eta_w = lr_abs / w_scale.clamp_min(1e-20)

    lam_c_trial = torch.sigmoid(raw_g[..., 9])
    lc_c = lam_c_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_c = -torch.expm1(torch.log1p(-lc_c) / d_f)

    lam_e_trial = torch.sigmoid(raw_g[..., 10])
    le_c = lam_e_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_e = -torch.expm1(torch.log1p(-le_c) / d_f)

    lam_hbar_trial = torch.sigmoid(raw_g[..., 11])
    lhb_c = lam_hbar_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_hbar = -torch.expm1(torch.log1p(-lhb_c) / d_f)

    lam_r = torch.sigmoid(raw_g[..., 12])

    nu = torch.sigmoid(raw_g[..., 13])
    gamma_p = torch.sigmoid(raw_g[..., 14])
    c_s = torch.exp(raw_g[..., 15])
    mu_visc = torch.exp(raw_g[..., 16])
    mu_adv = torch.exp(raw_g[..., 17])
    c_in = torch.exp(raw_g[..., 18])
    c_alpha = raw_g[..., 19]
    v_sat = torch.exp(raw_g[..., 20])
    v_sat_pl = torch.exp(raw_g[..., 21])
    beta_flow_pl = torch.sigmoid(raw_g[..., 22])

    zeros = torch.zeros_like(c_in)
    c_sgn = raw_g[..., 23] if ak == "B" else zeros

    if ak == "C":
        gamma_dp = torch.sigmoid(raw_g[..., 23])
        gamma_dm = torch.sigmoid(raw_g[..., 24])
        kappa_dp = torch.exp(raw_g[..., 25])
        kappa_dm = torch.exp(raw_g[..., 26])
        mu_adv_dp = torch.exp(raw_g[..., 27])
        mu_adv_dm = torch.exp(raw_g[..., 28])
        c_in_dp = torch.exp(raw_g[..., 29])
        c_in_dm = torch.exp(raw_g[..., 30])
        w_pl_dp = raw_g[..., 31]
        w_pl_dm = raw_g[..., 32]
        b_pl_dye = raw_g[..., 33]
        w_u_dp = raw_g[..., 34]
        w_u_dm = raw_g[..., 35]
    else:
        gamma_dp = zeros
        gamma_dm = zeros
        kappa_dp = zeros
        kappa_dm = zeros
        mu_adv_dp = zeros
        mu_adv_dm = zeros
        c_in_dp = zeros
        c_in_dm = zeros
        w_pl_dp = zeros
        w_pl_dm = zeros
        b_pl_dye = zeros
        w_u_dp = zeros
        w_u_dm = zeros

    return {
        "z_init_std": z_init_std,
        "lam_u": lam_u,
        "lam_c": lam_c,
        "lam_e": lam_e,
        "eta_w": eta_w,
        "w_scale": w_scale,
        "beta_neg": lam_hbar,
        "h_target": h_target,
        "eta_th": eta_th,
        "lam_th": lam_th,
        "l_syn": l_syn,
        "lam_r": lam_r,
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "nu": nu,
        "gamma_p": gamma_p,
        "c_s": c_s,
        "mu_visc": mu_visc,
        "mu_adv": mu_adv,
        "c_in": c_in,
        "c_alpha": c_alpha,
        "v_sat": v_sat,
        "v_sat_pl": v_sat_pl,
        "beta_flow_pl": beta_flow_pl,
        "c_sgn": c_sgn,
        "gamma_dp": gamma_dp,
        "gamma_dm": gamma_dm,
        "kappa_dp": kappa_dp,
        "kappa_dm": kappa_dm,
        "mu_adv_dp": mu_adv_dp,
        "mu_adv_dm": mu_adv_dm,
        "c_in_dp": c_in_dp,
        "c_in_dm": c_in_dm,
        "w_pl_dp": w_pl_dp,
        "w_pl_dm": w_pl_dm,
        "b_pl_dye": b_pl_dye,
        "w_u_dp": w_u_dp,
        "w_u_dm": w_u_dm,
        "sigma_w0": sigma_w0,
        "eta_th_trial": eta_th_trial,
        "lam_th_trial": lam_th_trial,
        "headroom": headroom,
        "lr_abs": lr_abs,
        "lam_c_trial": lam_c_trial,
        "lam_e_trial": lam_e_trial,
        "lam_hbar_trial": lam_hbar_trial,
        "lam_hbar": lam_hbar,
    }


def v2_genome_to_phenotype_vec(raw_g: torch.Tensor, arm: str) -> torch.Tensor:
    ak = normalize_arm_key(arm)
    dec = decode_v2_genome(raw_g, ak)

    def _p(t: torch.Tensor) -> torch.Tensor:
        return torch.tanh(0.5 * torch.log(t.clamp_min(1e-12)))

    cols: list[torch.Tensor] = [
        _p(dec["d_ticks"].to(torch.float32)),
        _p(dec["sigma_w0"]),
        dec["lam_u"],
        _p(dec["h_target"]),
        _p(dec["eta_th_trial"]),
        dec["lam_th_trial"],
        _p(dec["l_syn"]),
        _p(dec["headroom"]),
        _p(dec["lr_abs"]),
        dec["lam_c_trial"],
        dec["lam_e_trial"],
        dec["lam_hbar_trial"],
        dec["lam_r"],
        dec["nu"],
        dec["gamma_p"],
        _p(dec["c_s"]),
        _p(dec["mu_visc"]),
        _p(dec["mu_adv"]),
        _p(dec["c_in"]),
        torch.tanh(0.5 * dec["c_alpha"]),
        _p(dec["v_sat"]),
        _p(dec["v_sat_pl"]),
        dec["beta_flow_pl"],
    ]
    if ak == "B":
        cols.append(torch.tanh(0.5 * dec["c_sgn"]))
    elif ak == "C":
        cols.extend(
            [
                dec["gamma_dp"],
                dec["gamma_dm"],
                _p(dec["kappa_dp"]),
                _p(dec["kappa_dm"]),
                _p(dec["mu_adv_dp"]),
                _p(dec["mu_adv_dm"]),
                _p(dec["c_in_dp"]),
                _p(dec["c_in_dm"]),
                torch.tanh(0.5 * dec["w_pl_dp"]),
                torch.tanh(0.5 * dec["w_pl_dm"]),
                torch.tanh(0.5 * dec["b_pl_dye"]),
                torch.tanh(0.5 * dec["w_u_dp"]),
                torch.tanh(0.5 * dec["w_u_dm"]),
            ]
        )
    return torch.stack(cols, dim=-1)


def format_decoded_v2_genome(g_cpu: torch.Tensor, arm: str) -> dict[str, Any]:
    ak = normalize_arm_key(arm)
    dec = decode_v2_genome(g_cpu, ak)
    skip = {"d_ticks_raw"}
    if ak != "B":
        skip.add("c_sgn")
    if ak != "C":
        skip.update(
            {
                "gamma_dp", "gamma_dm", "kappa_dp", "kappa_dm",
                "mu_adv_dp", "mu_adv_dm", "c_in_dp", "c_in_dm",
                "w_pl_dp", "w_pl_dm", "b_pl_dye", "w_u_dp", "w_u_dm",
            }
        )
    res: dict[str, Any] = {}
    for k, v in dec.items():
        if k in skip:
            continue
        res[k] = int(v.item()) if k == "d_ticks" else round(float(v.item()), 6)
    return res


# ---------------------------------------------------------------------------
# Speciated SHADE for scaled population (`n_pop=96`, species in [6, 12])
# ---------------------------------------------------------------------------

def speciate_population_scaled(
    phenos: torch.Tensor,
    scores: torch.Tensor,
    compat_thresh: float,
    *,
    min_sp: int = 6,
    max_sp: int = 12,
) -> tuple[list[list[int]], float]:
    order = torch.argsort(scores, descending=True).tolist()
    leaders: list[torch.Tensor] = []
    species: list[list[int]] = []
    for idx in order:
        p = phenos[idx]
        if not leaders:
            leaders.append(p)
            species.append([idx])
            continue
        dists = [float(torch.norm(p - lv, p=2).item()) for lv in leaders]
        best_s = int(np.argmin(dists))
        if dists[best_s] <= compat_thresh:
            species[best_s].append(idx)
        else:
            leaders.append(p)
            species.append([idx])
    k_sp = len(species)
    new_thresh = float(compat_thresh)
    if k_sp < int(min_sp):
        new_thresh = max(0.15, new_thresh * 0.90)
    elif k_sp > int(max_sp):
        new_thresh = min(8.0, new_thresh * 1.12)
    return species, new_thresh


def generate_shade_offspring_blocks(
    *,
    pop: torch.Tensor,
    phenos: torch.Tensor,
    species: list[list[int]],
    archive: list[tuple[torch.Tensor, torch.Tensor]],
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    compat_thresh: float,
    rng: torch.Generator,
    block_slices: tuple[slice, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    h_sz = int(mem_f.numel())
    offspring = torch.empty_like(pop)
    f_used = torch.empty((n_pop,), dtype=torch.float32)
    cr_used = torch.empty((n_pop,), dtype=torch.float32)

    species_leaders = [phenos[sp[0]] for sp in species]
    elites_pool = [sp[0] for sp in species]
    ind_to_sp: dict[int, int] = {}
    for s_idx, sp in enumerate(species):
        for i_m in sp:
            ind_to_sp[i_m] = s_idx

    arch_phenos = torch.stack([a[1] for a in archive], dim=0) if archive else None
    arch_genomes = torch.stack([a[0] for a in archive], dim=0) if archive else None

    for i in range(n_pop):
        s_idx = ind_to_sp[i]
        sp = species[s_idx]
        r_h = int(torch.randint(0, h_sz, (), generator=rng).item())
        f_i = _sample_cauchy_pos(rng, float(mem_f[r_h].item()), 0.1)
        cr_raw = float(mem_cr[r_h].item())
        cr_i = 0.0 if cr_raw < 0.0 else _sample_norm_unit(rng, cr_raw, 0.1)
        f_used[i] = f_i
        cr_used[i] = cr_i

        p_top = max(1, int(math.ceil(0.35 * len(sp))))
        pb_idx = sp[int(torch.randint(0, p_top, (), generator=rng).item())]
        x_i = pop[i]
        x_pbest = pop[pb_idx]

        if arch_phenos is not None and arch_genomes is not None:
            d_arch = torch.norm(arch_phenos - species_leaders[s_idx][None, :], p=2, dim=-1)
            keep_a = torch.nonzero(d_arch <= 1.25 * compat_thresh, as_tuple=False).squeeze(-1)
            arch_sub = arch_genomes[keep_a] if keep_a.numel() > 0 else torch.empty((0, dim), dtype=torch.float32)
        else:
            arch_sub = torch.empty((0, dim), dtype=torch.float32)

        sp_others = [m for m in sp if m != i]
        if len(sp_others) >= 2:
            perm_r = torch.randperm(len(sp_others), generator=rng)
            r1 = pop[sp_others[int(perm_r[0].item())]]
            cands_r2 = [pop[sp_others[k]] for k in range(len(sp_others)) if k != int(perm_r[0].item())]
            for a_row in arch_sub:
                cands_r2.append(a_row)
            r2 = cands_r2[int(torch.randint(0, len(cands_r2), (), generator=rng).item())]
            v_i = x_i + f_i * (x_pbest - x_i) + f_i * (r1 - r2)
        elif len(sp_others) == 1:
            r1 = pop[sp_others[0]]
            if arch_sub.shape[0] > 0:
                r2 = arch_sub[int(torch.randint(0, arch_sub.shape[0], (), generator=rng).item())]
                v_i = x_i + f_i * (x_pbest - x_i) + f_i * (r1 - r2)
            else:
                v_i = x_i + f_i * (x_pbest - x_i) + 0.15 * f_i * torch.randn((dim,), generator=rng, dtype=torch.float32)
        else:
            other_all = [j for j in range(n_pop) if j != i]
            if len(other_all) >= 2 and float(torch.rand((), generator=rng).item()) < 0.25:
                o1, o2 = torch.randperm(len(other_all), generator=rng)[:2].tolist()
                v_i = x_i + 0.35 * f_i * (pop[other_all[o1]] - pop[other_all[o2]])
            else:
                v_i = x_i + 0.20 * torch.randn((dim,), generator=rng, dtype=torch.float32)
                f_used[i] = -1.0

        u_i = x_i.clone()
        if float(torch.rand((), generator=rng).item()) < 0.40:
            other_elites = [el for si_e, el in enumerate(elites_pool) if si_e != s_idx]
            use_migrant = (len(other_elites) > 0) and (float(torch.rand((), generator=rng).item()) < 0.15)
            if use_migrant:
                donor = pop[other_elites[int(torch.randint(0, len(other_elites), (), generator=rng).item())]]
                f_used[i] = -1.0
            else:
                donor = v_i
            b_keep = int(torch.randint(0, len(block_slices), (), generator=rng).item())
            for b_id, sl in enumerate(block_slices):
                if b_id == b_keep or float(torch.rand((), generator=rng).item()) < cr_i:
                    u_i[sl] = donor[sl]
        else:
            j_rand = int(torch.randint(0, dim, (), generator=rng).item())
            mask = torch.rand((dim,), generator=rng, dtype=torch.float32) < cr_i
            mask[j_rand] = True
            u_i = torch.where(mask, v_i, x_i)
        offspring[i] = u_i

    return offspring, f_used, cr_used


def apply_shade_selection_step_scaled(
    *,
    pop: torch.Tensor,
    offspring: torch.Tensor,
    phenos: torch.Tensor,
    ema_scores: torch.Tensor,
    p_scores: torch.Tensor,
    o_scores: torch.Tensor,
    f_used: torch.Tensor,
    cr_used: torch.Tensor,
    archive: list[tuple[torch.Tensor, torch.Tensor]],
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    mem_ptr: int,
    compat_thresh: float,
    hof: list[tuple[float, torch.Tensor]],
    gen_idx: int,
    rng: torch.Generator,
    arm: str,
    min_sp: int = 6,
    max_sp: int = 12,
) -> tuple[torch.Tensor, list[list[int]], float, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, int, list[tuple[float, torch.Tensor]]]:
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f: list[float] = []
    impr_f: list[float] = []
    succ_cr: list[float] = []
    impr_cr: list[float] = []

    for i in range(n_pop):
        ps = float(p_scores[i].item())
        os_v = float(o_scores[i].item())
        prev_ema = float(ema_scores[i].item())
        if os_v >= ps and os_v > -1e5:
            if ps > -1e5:
                archive.append((pop[i].clone(), phenos[i].clone()))
            pop[i] = offspring[i].clone()
            ema_scores[i] = os_v if (ps <= -1e5 or prev_ema <= -1e5) else (0.5 * prev_ema + 0.5 * os_v)
            p_scores[i] = os_v
            if os_v > ps and ps > -1e5:
                gain = os_v - ps
                succ_cr.append(float(cr_used[i].item()))
                impr_cr.append(gain)
                if float(f_used[i].item()) > 0.0:
                    succ_f.append(float(f_used[i].item()))
                    impr_f.append(gain)
        else:
            if ps <= -1e5:
                ema_scores[i] = ps
            elif prev_ema <= -1e5:
                ema_scores[i] = ps
            else:
                ema_scores[i] = 0.7 * prev_ema + 0.3 * ps

    max_arch = 2 * n_pop
    if len(archive) > max_arch:
        keep_idx = torch.randperm(len(archive), generator=rng)[:max_arch].tolist()
        archive = [archive[k] for k in keep_idx]

    mem_f, mem_cr, mem_ptr = update_shade_memory(
        mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
        succ_f=succ_f, impr_f=impr_f, succ_cr=succ_cr, impr_cr=impr_cr,
    )

    if gen_idx % 8 == 0:
        elite_order = torch.argsort(ema_scores, descending=True).tolist()
        valid_elites = [idx for idx in elite_order if float(ema_scores[idx].item()) > -1e5]
        lethal_slots = [idx for idx in range(n_pop) if float(p_scores[idx].item()) <= -1e5]
        if valid_elites:
            for l_i, slot in enumerate(lethal_slots):
                src_e = pop[valid_elites[l_i % min(4, len(valid_elites))]]
                pop[slot] = src_e + 0.15 * torch.randn((dim,), generator=rng, dtype=torch.float32)
                ema_scores[slot] = -1e6

    new_phenos = v2_genome_to_phenotype_vec(pop, arm)
    species, compat_thresh = speciate_population_scaled(
        new_phenos, ema_scores, compat_thresh, min_sp=min_sp, max_sp=max_sp
    )

    g_best = int(torch.argmax(p_scores).item())
    g_best_sc = float(p_scores[g_best].item())
    if g_best_sc > -1e5:
        cand_vec = pop[g_best].clone()
        merged_idx = -1
        for h_i, (_, h_vec) in enumerate(hof):
            if float(torch.norm(cand_vec - h_vec, p=2).item()) <= 1e-4:
                merged_idx = h_i
                break
        if merged_idx >= 0:
            if g_best_sc > hof[merged_idx][0]:
                hof[merged_idx] = (g_best_sc, cand_vec)
        else:
            hof.append((g_best_sc, cand_vec))
        hof.sort(key=lambda x: x[0], reverse=True)
        hof = hof[:16]

    return new_phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof


# ---------------------------------------------------------------------------
# Coalesced layout helpers & state/param initialization
# ---------------------------------------------------------------------------

def _to_s16_unit(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.clamp(-1.0, 1.0) * 32767.0).to(torch.int16)


def _pack_t_to_l(arr: torch.Tensor) -> torch.Tensor:
    """Convert `(M, 32, n_tis, ...)` -> warp-coalesced `(M, 8, n_tis*4, ...)` matching `m = lane4*8 + r`."""
    sh = arr.shape
    m_b = int(sh[0])
    n_t = int(sh[2])
    tail = sh[3:]
    # Original m = lane4*8 + r -> (m_b, 4[lane4], 8[r], n_t[i], ...) -> (m_b, 8[r], n_t[i], 4[lane4], ...)
    v = arr.reshape(m_b, 4, 8, n_t, *tail).permute(0, 2, 3, 1, *range(4, 4 + len(tail)))
    return v.reshape(m_b, 8, n_t * 4, *tail).contiguous()


def _unpack_l_to_t(arr: torch.Tensor, n_tis: int) -> torch.Tensor:
    sh = arr.shape
    m_b = int(sh[0])
    tail = sh[3:]
    v = arr.reshape(m_b, 8, n_tis, 4, *tail).permute(0, 3, 1, 2, *range(4, 4 + len(tail)))
    return v.reshape(m_b, 32, n_tis, *tail).contiguous()


def _split_pack_384(arr: torch.Tensor, n_mid: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split `(M, 32, n_tis, ...)` into mid `(M, 16, n_mid*2, ...)` (`lane2`, `r`) and motor `(M, a_dim*32, ...)`."""
    m_b = int(arr.shape[0])
    tail = arr.shape[3:]
    arr_m = arr[:, :, :n_mid]
    arr_a = arr[:, :, n_mid:]
    p_m = (
        arr_m.reshape(m_b, 2, 16, n_mid, *tail)
        .permute(0, 2, 3, 1, *range(4, 4 + len(tail)))
        .reshape(m_b, 16, n_mid * 2, *tail)
        .contiguous()
    )
    p_a = (
        arr_a.permute(0, 2, 1, *range(3, 3 + len(tail)))
        .reshape(m_b, -1, *tail)
        .contiguous()
    )
    return p_m, p_a


def pack_v2_coalesced_buffers(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    n_mid = int(pb["n_mid"])
    n_tis = int(pb["n_tis"])
    u_len = int(pb["syn_nb_uT"].shape[0])
    ux_s16 = _to_s16_unit(pb["syn_ux_uT"])
    uy_s16 = _to_s16_unit(pb["syn_uy_uT"])
    uz_s16 = _to_s16_unit(pb["syn_uz_uT"])
    nb_s16 = pb["syn_nb_uT"].to(torch.int16)
    u4_uT = torch.stack([ux_s16, uy_s16, uz_s16, nb_s16], dim=-1).reshape(u_len, 32, n_tis, 4)

    pb["syn_u4_mL"], pb["syn_u4_aL"] = _split_pack_384(u4_uT, n_mid)
    k_mL, pb["k_syn_aL"] = _split_pack_384(pb["k_syn_hat_T"], n_mid)
    w_mL, sb["W_aL"] = _split_pack_384(sb["W_T"], n_mid)
    sb["wk_mL"] = torch.stack([w_mL, k_mL], dim=-1).contiguous()
    sb["ce_mL"], sb["ce_aL"] = _split_pack_384(sb["ce_mat_T"], n_mid)


def sync_W_T_from_L(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    n_mid = int(pb["n_mid"])
    a_dim = int(pb["action_dim"])
    b_size = int(sb["wk_mL"].shape[0])
    w_m = sb["wk_mL"][..., 0].reshape(b_size, 16, n_mid, 2).permute(0, 3, 1, 2).reshape(b_size, 32, n_mid)
    w_a = sb["W_aL"].reshape(b_size, a_dim, 32).permute(0, 2, 1)
    sb["W_T"] = torch.cat([w_m, w_a], dim=2).contiguous()

    ce_m = sb["ce_mL"].reshape(b_size, 16, n_mid, 2, 2).permute(0, 3, 1, 2, 4).reshape(b_size, 32, n_mid, 2)
    ce_a = sb["ce_aL"].reshape(b_size, a_dim, 32, 2).permute(0, 2, 1, 3)
    sb["ce_mat_T"] = torch.cat([ce_m, ce_a], dim=2).contiguous()


def init_mac_v2_arm_batch(
    *,
    arm: str,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ak = normalize_arm_key(arm)
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    dec = decode_v2_genome(g_dev, ak)

    sb, pb = init_laminar_fluid_batch(
        b_size=b_size,
        space_dim=3,
        port_dim=int(port_dim),
        n_mid=int(n_mid),
        action_dim=int(action_dim),
        birth_seeds=birth_seeds,
        device=device,
        z_init_std=dec["z_init_std"],
        lam_u=dec["lam_u"],
        lam_c=dec["lam_c"],
        lam_e=dec["lam_e"],
        eta_w=dec["eta_w"],
        w_scale=dec["w_scale"],
        beta_neg=dec["lam_hbar"],
        h_target=dec["h_target"],
        eta_th=dec["eta_th"],
        lam_th=dec["lam_th"],
        l_syn=dec["l_syn"],
        lam_r=dec["lam_r"],
        nu=dec["nu"],
        mu_visc=dec["mu_visc"],
        c_f_pos=0.0,
        c_f_neg=0.0,
        c_alpha=dec["c_alpha"],
        d_ticks=dec["d_ticks"],
        node_param_fn=None,
    )

    n_mid_v = int(pb["n_mid"])
    a_dim_v = int(pb["action_dim"])
    assert n_mid_v <= 192 and a_dim_v <= 4, f"n_mid={n_mid_v} > 192 or a_dim={a_dim_v} > 4 exceeds 384t limits"

    sb["h_bar"] = torch.zeros_like(sb["h"])
    sb["p"] = torch.zeros_like(sb["h"])
    sb["grid_p"] = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device)
    sb["grid_vx"] = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device)
    sb["grid_vy"] = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device)
    sb["grid_vz"] = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device)
    sb["grid_dp"] = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device)
    sb["grid_dm"] = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device)
    sb["score_sum"] = torch.zeros((b_size,), dtype=torch.float32, device=device)

    # Scalar per-organism copies (eliminating 9 per-node shared arrays)
    for dst_k, src_k in (
        ("lam_u_b", "lam_u"),
        ("lam_c_b", "lam_c"),
        ("lam_e_b", "lam_e"),
        ("eta_w_b", "eta_w"),
        ("w_scale_b", "w_scale"),
        ("lam_hb_b", "lam_hbar"),
        ("h_target_b", "h_target"),
        ("eta_th_b", "eta_th"),
        ("lam_th_b", "lam_th"),
        ("lam_r_b", "lam_r"),
        ("nu_b", "nu"),
        ("gamma_p_b", "gamma_p"),
        ("c_s_b", "c_s"),
        ("mu_visc_b", "mu_visc"),
        ("mu_adv_b", "mu_adv"),
        ("c_in_b", "c_in"),
        ("c_alpha_b", "c_alpha"),
        ("v_sat_b", "v_sat"),
        ("v_sat_pl_b", "v_sat_pl"),
        ("beta_flow_pl_b", "beta_flow_pl"),
        ("c_sgn_b", "c_sgn"),
        ("gamma_dp_b", "gamma_dp"),
        ("gamma_dm_b", "gamma_dm"),
        ("kappa_dp_b", "kappa_dp"),
        ("kappa_dm_b", "kappa_dm"),
        ("mu_adv_dp_b", "mu_adv_dp"),
        ("mu_adv_dm_b", "mu_adv_dm"),
        ("c_in_dp_b", "c_in_dp"),
        ("c_in_dm_b", "c_in_dm"),
        ("w_pl_dp_b", "w_pl_dp"),
        ("w_pl_dm_b", "w_pl_dm"),
        ("b_pl_dye_b", "b_pl_dye"),
        ("w_u_dp_b", "w_u_dp"),
        ("w_u_dm_b", "w_u_dm"),
    ):
        pb[dst_k] = dec[src_k].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()

    pack_v2_coalesced_buffers(sb, pb)
    return sb, pb


def permute_mac_v2_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sync_W_T_from_L(sb, pb)
    sb_p, pb_p = permute_laminar_state_and_params(sb, pb, port_perm=port_perm, action_perm=action_perm)
    dev = sb["h"].device
    n_mid = int(pb["n_mid"])
    ap = action_perm.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    sb_p["h_bar"] = sb["h_bar"][:, tis_perm].contiguous()
    sb_p["p"] = sb["p"][:, tis_perm].contiguous()
    for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "grid_dp", "grid_dm", "score_sum"):
        sb_p[gk] = sb[gk].clone()
    pack_v2_coalesced_buffers(sb_p, pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# Hardware-Accelerated V2 NVRTC CUDA Kernel (sm_89 4060 Ti & sm_75 Tesla T4)
# ---------------------------------------------------------------------------

def _build_v2_cuda_source() -> str:
    spec_consts = "\n".join(
        [
            _format_c_1d(_SPEC_NP["lam_n"], "c_lam_N"),
            _format_c_1d(_SPEC_NP["lam_d"], "c_lam_D"),
            _format_c_1d(_SPEC_NP["lam_p"], "c_lam_P"),
            _format_c_1d(_SPEC_NP["dx_eig"], "c_dx_eig"),
            _format_c_1i(_SPEC_NP["per_partner"], "c_per_partner"),
            _format_c_1d(_SPEC_NP["dp_a"], "c_dp_a"),
            _format_c_1d(_SPEC_NP["dp_b"], "c_dp_b"),
        ]
    )
    body = r"""
#define ARM_MODE __ARM_MODE__
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define EDGES_PER_T 16
#define BLOCK_THREADS 384
#define MIN_BLKS ((COLLECT_DIAG || FROZEN_FLUID) ? 1 : 2)
#define MAX_TIS 196
#define MAX_MID 192
#define MAX_SRC 212
#define MAX_P 16
#define MAX_A 4
#define EH_REGS 12
#define MAC_N 8
#define MAC_CELLS 512
#define INV_S16 (1.0f / 32767.0f)

#define ISQ8 0.35355339059327376f
#define S2H  0.70710678118654752f
#define C8_1 0.46193976625564338f
#define C8_3 0.19134171618254489f
#define C16_1 0.49039264020161522f
#define C16_3 0.41573480615127262f
#define C16_5 0.27778511650980111f
#define C16_7 0.09754516100806413f

__SPECTRAL_CONSTS__

__device__ __forceinline__ float wrap01(float w) {
    float r = w - floorf(w);
    if (!isfinite(r) || r < 0.0f || r >= 1.0f) r = 0.0f;
    return r;
}

__device__ __forceinline__ int mac_idx(int ix, int iy, int iz) {
    return (ix << 6) | ((iy & 7) << 3) | (iz & 7);
}

__device__ __forceinline__ float get_vx(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 8) return 0.0f;
    return sh_vx[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float sample_vx(const float* sh_vx, float x, float y, float z) {
    float sx = fminf(8.0f, fmaxf(0.0f, x * 8.0f));
    int i0 = min(7, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f - 0.5f;
    if (!isfinite(sy)) sy = 0.0f;
    float j0f = floorf(sy);
    float ty = sy - j0f;
    int j0 = ((int)j0f) & 7;
    int j1 = (j0 + 1) & 7;

    float sz = z * 8.0f - 0.5f;
    if (!isfinite(sz)) sz = 0.0f;
    float k0f = floorf(sz);
    float tz = sz - k0f;
    int k0 = ((int)k0f) & 7;
    int k1 = (k0 + 1) & 7;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vx(sh_vx, i0, j0, k0) + tz * get_vx(sh_vx, i0, j0, k1);
    float v01 = wz0 * get_vx(sh_vx, i0, j1, k0) + tz * get_vx(sh_vx, i0, j1, k1);
    float v10 = wz0 * get_vx(sh_vx, i1, j0, k0) + tz * get_vx(sh_vx, i1, j0, k1);
    float v11 = wz0 * get_vx(sh_vx, i1, j1, k0) + tz * get_vx(sh_vx, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy(const float* sh_vy, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f;
    if (!isfinite(sy)) sy = 0.0f;
    float j0f = floorf(sy);
    float ty = sy - j0f;
    int j0 = ((int)j0f) & 7;
    int j1 = (j0 + 1) & 7;

    float sz = z * 8.0f - 0.5f;
    if (!isfinite(sz)) sz = 0.0f;
    float k0f = floorf(sz);
    float tz = sz - k0f;
    int k0 = ((int)k0f) & 7;
    int k1 = (k0 + 1) & 7;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_vy[mac_idx(i0, j0, k0)] + tz * sh_vy[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_vy[mac_idx(i0, j1, k0)] + tz * sh_vy[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_vy[mac_idx(i1, j0, k0)] + tz * sh_vy[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_vy[mac_idx(i1, j1, k0)] + tz * sh_vy[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vz(const float* sh_vz, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f - 0.5f;
    if (!isfinite(sy)) sy = 0.0f;
    float j0f = floorf(sy);
    float ty = sy - j0f;
    int j0 = ((int)j0f) & 7;
    int j1 = (j0 + 1) & 7;

    float sz = z * 8.0f;
    if (!isfinite(sz)) sz = 0.0f;
    float k0f = floorf(sz);
    float tz = sz - k0f;
    int k0 = ((int)k0f) & 7;
    int k1 = (k0 + 1) & 7;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_vz[mac_idx(i0, j0, k0)] + tz * sh_vz[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_vz[mac_idx(i0, j1, k0)] + tz * sh_vz[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_vz[mac_idx(i1, j0, k0)] + tz * sh_vz[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_vz[mac_idx(i1, j1, k0)] + tz * sh_vz[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_p(const float* sh_p, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f - 0.5f;
    if (!isfinite(sy)) sy = 0.0f;
    float j0f = floorf(sy);
    float ty = sy - j0f;
    int j0 = ((int)j0f) & 7;
    int j1 = (j0 + 1) & 7;

    float sz = z * 8.0f - 0.5f;
    if (!isfinite(sz)) sz = 0.0f;
    float k0f = floorf(sz);
    float tz = sz - k0f;
    int k0 = ((int)k0f) & 7;
    int k1 = (k0 + 1) & 7;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx(i0, j0, k0)] + tz * sh_p[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx(i0, j1, k0)] + tz * sh_p[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx(i1, j0, k0)] + tz * sh_p[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx(i1, j1, k0)] + tz * sh_p[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

#if ARM_MODE == 2
__device__ __forceinline__ void sample_dye_pair(
    const float* sh_dp, const float* sh_dm, float x, float y, float z, float& out_dp, float& out_dm
) {
    out_dp = sample_p(sh_dp, x, y, z);
    out_dm = sample_p(sh_dm, x, y, z);
}
#endif

__device__ __forceinline__ void dft8_fwd(float r[8]) {
    float e0 = r[0] + r[4], o0 = r[0] - r[4];
    float e1 = r[2] + r[6], o1 = r[2] - r[6];
    float s1 = r[1] + r[7], d1 = r[1] - r[7];
    float s3 = r[3] + r[5], d3 = r[3] - r[5];
    float ss = s1 + s3, sd = (s1 - s3) * S2H;
    float dd = (d1 + d3) * S2H, ds = d1 - d3;
    float ee = e0 + e1;
    r[0] = (ee + ss) * ISQ8;
    r[1] = (o0 + sd) * 0.5f;
    r[2] = (o1 + dd) * 0.5f;
    r[3] = (e0 - e1) * 0.5f;
    r[4] = ds * 0.5f;
    r[5] = (o0 - sd) * 0.5f;
    r[6] = (-o1 + dd) * 0.5f;
    r[7] = (ee - ss) * ISQ8;
}

__device__ __forceinline__ void dft8_inv(float r[8]) {
    float ee = (r[0] + r[7]) * ISQ8;
    float ss = (r[0] - r[7]) * ISQ8;
    float y1h = 0.5f * r[1], y5h = 0.5f * r[5];
    float y2h = 0.5f * r[2], y6h = 0.5f * r[6];
    float y3h = 0.5f * r[3], y4h = 0.5f * r[4];
    float e0 = ee + y3h, e1 = ee - y3h;
    float o0 = y1h + y5h, sd = (y1h - y5h) * S2H;
    float o1 = y2h - y6h, dd = (y2h + y6h) * S2H;
    float s1 = ss + sd, s3 = ss - sd;
    float d1 = dd + y4h, d3 = dd - y4h;
    r[0] = e0 + o0;
    r[1] = s1 + d1;
    r[2] = e1 + o1;
    r[3] = s3 + d3;
    r[4] = e0 - o0;
    r[5] = s3 - d3;
    r[6] = e1 - o1;
    r[7] = s1 - d1;
}

__device__ __forceinline__ void dct2_fwd(float r[8]) {
    float o0, o1, o2, o3;
    {
        float p0 = r[0] + r[7], p1 = r[1] + r[6], p2 = r[2] + r[5], p3 = r[3] + r[4];
        float ep0 = p0 + p3, ep1 = p1 + p2, em0 = p0 - p3, em1 = p1 - p2;
        o0 = (ep0 + ep1) * ISQ8;
        o1 = C8_1 * em0 + C8_3 * em1;
        o2 = (ep0 - ep1) * ISQ8;
        o3 = C8_3 * em0 - C8_1 * em1;
    }
    float m0 = r[0] - r[7], m1 = r[1] - r[6], m2 = r[2] - r[5], m3 = r[3] - r[4];
    r[0] = o0; r[2] = o1; r[4] = o2; r[6] = o3;
    r[1] = C16_1 * m0 + C16_3 * m1 + C16_5 * m2 + C16_7 * m3;
    r[3] = C16_3 * m0 - C16_7 * m1 - C16_1 * m2 - C16_5 * m3;
    r[5] = C16_5 * m0 - C16_1 * m1 + C16_7 * m2 + C16_3 * m3;
    r[7] = C16_7 * m0 - C16_5 * m1 + C16_3 * m2 - C16_1 * m3;
}

__device__ __forceinline__ void dct2_inv(float r[8]) {
    float p0, p1, p2, p3;
    {
        float ep0 = (r[0] + r[4]) * ISQ8;
        float ep1 = (r[0] - r[4]) * ISQ8;
        float em0 = C8_1 * r[2] + C8_3 * r[6];
        float em1 = C8_3 * r[2] - C8_1 * r[6];
        p0 = ep0 + em0; p3 = ep0 - em0;
        p1 = ep1 + em1; p2 = ep1 - em1;
    }
    float r1 = r[1], r3 = r[3], r5 = r[5], r7 = r[7];
    float m0 = C16_1 * r1 + C16_3 * r3 + C16_5 * r5 + C16_7 * r7;
    float m1 = C16_3 * r1 - C16_7 * r3 - C16_1 * r5 - C16_5 * r7;
    float m2 = C16_5 * r1 - C16_1 * r3 + C16_7 * r5 + C16_3 * r7;
    float m3 = C16_7 * r1 - C16_5 * r3 + C16_3 * r5 - C16_1 * r7;
    r[0] = p0 + m0; r[1] = p1 + m1; r[2] = p2 + m2; r[3] = p3 + m3;
    r[4] = p3 - m3; r[5] = p2 - m2; r[6] = p1 - m1; r[7] = p0 - m0;
}

__device__ __forceinline__ void dst1_sym(float r[8]) {
    // Operates on r[1..7], leaves r[0] untouched
    float p1 = r[1] + r[7], p2 = r[2] + r[6], p3 = r[3] + r[5];
    float d1 = r[1] - r[7], d2 = r[2] - r[6], d3 = r[3] - r[5];
    float x4 = r[4];
    float t0 = C8_3 * p1 + C8_1 * p3;
    float t1 = C8_1 * p1 - C8_3 * p3;
    float sp = ISQ8 * p2 + 0.5f * x4;
    float sm = ISQ8 * p2 - 0.5f * x4;
    float ds = ISQ8 * (d1 + d3);
    float d2h = 0.5f * d2;
    r[1] = t0 + sp;
    r[2] = ds + d2h;
    r[3] = t1 + sm;
    r[4] = 0.5f * (d1 - d3);
    r[5] = t1 - sm;
    r[6] = ds - d2h;
    r[7] = t0 - sp;
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v2_abc_chunk(
    int k_start,
    int k_end,
    int B,
    int n_mid,
    int n_tis,
    int n_src,
    int p_dim,
    int a_dim,
    const int* __restrict__ d_ticks_b,
    int omit_sensory,
    int shuf_mode,
    float r_hit,
    float r_miss,
    float r_off,
    const float* __restrict__ obs_unit,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ score_mask,
    int b_unit,
    const float* __restrict__ shuf_r,
    const int* __restrict__ geom_id_b,
    const float* __restrict__ pos_src_u,
    const short4* __restrict__ syn_u4_mL,
    float2* __restrict__ wk_mL,
    const short4* __restrict__ syn_u4_aL,
    const float* __restrict__ k_syn_aL,
    const float* __restrict__ lam_u_b,
    const float* __restrict__ lam_c_b,
    const float* __restrict__ lam_e_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ w_scale_b,
    const float* __restrict__ lam_hb_b,
    const float* __restrict__ h_target_b,
    const float* __restrict__ eta_th_b,
    const float* __restrict__ lam_th_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ gamma_p_b,
    const float* __restrict__ c_s_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ mu_adv_b,
    const float* __restrict__ c_in_b,
    const float* __restrict__ c_alpha_b,
    const float* __restrict__ v_sat_b,
    const float* __restrict__ v_sat_pl_b,
    const float* __restrict__ beta_flow_pl_b,
    const float* __restrict__ c_sgn_b,
    const float* __restrict__ gamma_dp_b,
    const float* __restrict__ gamma_dm_b,
    const float* __restrict__ kappa_dp_b,
    const float* __restrict__ kappa_dm_b,
    const float* __restrict__ mu_adv_dp_b,
    const float* __restrict__ mu_adv_dm_b,
    const float* __restrict__ c_in_dp_b,
    const float* __restrict__ c_in_dm_b,
    const float* __restrict__ w_pl_dp_b,
    const float* __restrict__ w_pl_dm_b,
    const float* __restrict__ b_pl_dye_b,
    const float* __restrict__ w_u_dp_b,
    const float* __restrict__ w_u_dm_b,
    float2* __restrict__ ce_mL,
    float* __restrict__ W_aL,
    float2* __restrict__ ce_aL,
    float* __restrict__ g_u,
    float* __restrict__ g_h,
    float* __restrict__ g_theta,
    float* __restrict__ g_hbar,
    float* __restrict__ g_p,
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
    float* __restrict__ g_vel_z,
    float* __restrict__ g_grid_p,
    float* __restrict__ g_grid_vx,
    float* __restrict__ g_grid_vy,
    float* __restrict__ g_grid_vz,
    float* __restrict__ g_grid_dp,
    float* __restrict__ g_grid_dm,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_score_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_acc,
    float* __restrict__ diag_max_w
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    // Neural shared arrays
    __shared__ float sh_h[2][MAX_SRC];
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_theta[MAX_TIS];
    __shared__ float sh_hbar[MAX_TIS];
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
    __shared__ float sh_vel_z[MAX_TIS];
    __shared__ float sh_u_eff_m[MAX_A];
    __shared__ float sh_spx[MAX_P];
    __shared__ float sh_spy[MAX_P];
    __shared__ float sh_spz[MAX_P];
    __shared__ int   sh_sp_ord[MAX_P];
    // Motor edge state in SMEM (0 extra regs for motor edges)
    __shared__ float sh_mw[MAX_A * 32];
#if PLASTIC
    __shared__ float sh_mcx[MAX_A * 32];
    __shared__ float sh_mcy[MAX_A * 32];
#endif

    // 8x8x8 MAC staggered grid
    __shared__ float sh_p_grid[MAC_CELLS];
    __shared__ float sh_vx[MAC_CELLS];
    __shared__ float sh_vy[MAC_CELLS];
    __shared__ float sh_vz[MAC_CELLS];
#if ARM_MODE != 2
    __shared__ float sh_sp_grid[MAC_CELLS];
#endif
    __shared__ float sh_tmp_pool[3 * MAC_CELLS];
    #define sh_tmp_x (sh_tmp_pool)
    #define sh_tmp_y (sh_tmp_pool + MAC_CELLS)
    #define sh_tmp_z (sh_tmp_pool + 2 * MAC_CELLS)

#if ARM_MODE == 2
    __shared__ float sh_dp[MAC_CELLS];
    __shared__ float sh_dm[MAC_CELLS];
    __shared__ float sh_sdp[MAC_CELLS];
    __shared__ float sh_sdm[MAC_CELLS];
    __shared__ float sh_dye_ubias[MAX_TIS];
#if PLASTIC
    __shared__ float sh_dye_m[MAX_TIS];
#endif
#endif

    // Block scalars (all parameters shared across tissue)
    __shared__ float sh_lam_u, sh_lam_c, sh_lam_e, sh_eta_w, sh_w_scale;
    __shared__ float sh_lam_hb, sh_h_target, sh_eta_th, sh_lam_th, sh_lam_r;
    __shared__ float sh_nu, sh_gp, sh_cs, sh_mv, sh_ma, sh_cin, sh_calpha;
    __shared__ float sh_vsat2, sh_vsatpl2, sh_bfpl;
#if ARM_MODE == 1
    __shared__ float sh_csgn;
#endif
#if ARM_MODE == 2
    __shared__ float sh_gdp, sh_gdm, sh_kdp, sh_kdm, sh_madp, sh_madm;
    __shared__ float sh_cindp, sh_cindm, sh_wpldp, sh_wpldm, sh_bpldye, sh_wudp, sh_wudm;
#endif
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum, sh_p_dc;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_n4, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks;

#if COLLECT_DIAG
    __shared__ float sh_wred[2][12];
    __shared__ float sh_wred2[2][12];
    __shared__ float sh_wmax[12];
    __shared__ double sh_acc_vx;
    __shared__ double sh_acc_vn;
    __shared__ float sh_max_w_blk;
#endif

#if PLASTIC
    float cx_r[EDGES_PER_T];
    float cy_r[EDGES_PER_T];
#endif

    if (tid == 0) {
        int g0 = geom_id_b[b];
        sh_g = g0;
        sh_lam_u = lam_u_b[b];
        sh_lam_c = lam_c_b[b];
        sh_lam_e = lam_e_b[b];
        sh_eta_w = eta_w_b[b];
        sh_w_scale = w_scale_b[b];
        sh_lam_hb = lam_hb_b[b];
        sh_h_target = h_target_b[b];
        sh_eta_th = eta_th_b[b];
        sh_lam_th = lam_th_b[b];
        sh_lam_r = lam_r_b[b];
        sh_nu = nu_b[b];
        sh_gp = gamma_p_b[b];
        sh_cs = c_s_b[b];
        sh_mv = mu_visc_b[b];
        sh_ma = mu_adv_b[b];
        sh_cin = c_in_b[b];
        sh_calpha = c_alpha_b[b];
        float vs = v_sat_b[b];
        float vs_pl = v_sat_pl_b[b];
        sh_vsat2 = vs * vs;
        sh_vsatpl2 = vs_pl * vs_pl;
        sh_bfpl = beta_flow_pl_b[b];
#if ARM_MODE == 1
        sh_csgn = c_sgn_b[b];
#endif
#if ARM_MODE == 2
        sh_gdp = gamma_dp_b[b];
        sh_gdm = gamma_dm_b[b];
        sh_kdp = kappa_dp_b[b];
        sh_kdm = kappa_dm_b[b];
        sh_madp = mu_adv_dp_b[b];
        sh_madm = mu_adv_dm_b[b];
        sh_cindp = c_in_dp_b[b];
        sh_cindm = c_in_dm_b[b];
        sh_wpldp = w_pl_dp_b[b];
        sh_wpldm = w_pl_dm_b[b];
        sh_bpldye = b_pl_dye_b[b];
        sh_wudp = w_u_dp_b[b];
        sh_wudm = w_u_dm_b[b];
#endif
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_p_dc = 0.0f;
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_n4 = n_mid * 2;
        sh_g_ebase = g0 * (EDGES_PER_T * sh_n4);
        sh_b_ebase = b * (EDGES_PER_T * sh_n4);
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
#if COLLECT_DIAG
        sh_acc_vx = 0.0;
        sh_acc_vn = 0.0;
        sh_max_w_blk = diag_max_w ? diag_max_w[b] : 0.0f;
#endif
    }

    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        sh_u[tid] = g_u[bt];
        sh_theta[tid] = g_theta[bt];
        sh_hbar[tid] = g_hbar[bt];
        sh_vel_x[tid] = g_vel_x[bt];
        sh_vel_y[tid] = g_vel_y[bt];
        sh_vel_z[tid] = g_vel_z[bt];
        sh_h[0][p_dim + tid] = g_h[bt];
    }
    if (tid < p_dim) {
        int ps_idx = (geom_id_b[b] * n_src + tid) * 3;
        sh_spx[tid] = pos_src_u[ps_idx + 0];
        sh_spy[tid] = pos_src_u[ps_idx + 1];
        sh_spz[tid] = pos_src_u[ps_idx + 2];
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6;
        sh_p_grid[c] = g_grid_p[bg];
        sh_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[c] = g_grid_vy[bg];
        sh_vz[c] = g_grid_vz[bg];
#if ARM_MODE == 2
        sh_dp[c] = g_grid_dp[bg];
        sh_dm[c] = g_grid_dm[bg];
#endif
    }
#if PLASTIC
    if (tid < n_mid * 2) {
        int b_eb = b * (EDGES_PER_T * BLOCK_THREADS);
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int b_idx = b_eb + r * BLOCK_THREADS + tid;
            float2 ce = ce_mL[b_idx];
            cx_r[r] = ce.x;
            cy_r[r] = ce.y;
        }
    }
#endif
    if (tid < a_dim * 32) {
        int ai = b * (a_dim * 32) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        float2 ce = ce_aL[ai];
        sh_mcx[tid] = ce.x;
        sh_mcy[tid] = ce.y;
#endif
    }
    __syncthreads();

#if ARM_MODE == 2
    // Initialize neuron dye bias/gate from initial g_grid_dp/dm (critical for 2-chunk continuation!)
    if (tid < n_tis) {
        int ps0 = (sh_g * n_src + p_dim + tid) * 3;
        float dp0 = 0.0f, dm0 = 0.0f;
        sample_dye_pair(sh_dp, sh_dm, pos_src_u[ps0], pos_src_u[ps0 + 1], pos_src_u[ps0 + 2], dp0, dm0);
        float dpp = fmaxf(0.0f, dp0);
        float dmp = fmaxf(0.0f, dm0);
        float dpn = dpp / (dpp + 1.0f);
        float dmn = dmp / (dmp + 1.0f);
        sh_dye_ubias[tid] = sh_wudp * dpn + sh_wudm * dmn;
#if PLASTIC
        sh_dye_m[tid] = 2.0f / (1.0f + __expf(-(sh_wpldp * dpn + sh_wpldm * dmn + sh_bpldye)));
#endif
    }
#endif

    // Canonical coordinate sort of sensory ports for exact 0.0 port-permutation invariance in P2G
    if (tid == 0) {
        for (int q = 0; q < p_dim; ++q) sh_sp_ord[q] = q;
        for (int q = 1; q < p_dim; ++q) {
            int key = sh_sp_ord[q];
            float kx = sh_spx[key], ky = sh_spy[key], kz = sh_spz[key];
            int pos = q - 1;
            while (pos >= 0) {
                int c = sh_sp_ord[pos];
                float cx = sh_spx[c], cy = sh_spy[c], cz = sh_spz[c];
                bool greater = (cx > kx) || (cx == kx && cy > ky) || (cx == kx && cy == ky && cz > kz);
                if (!greater) break;
                sh_sp_ord[pos + 1] = c;
                --pos;
            }
            sh_sp_ord[pos + 1] = key;
        }
    }
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];
            sh_h[0][tid] = sv;
            sh_h[1][tid] = sv;
        }
        __syncthreads();

#if !FROZEN_FLUID
        // Once-per-trial ordered 3D trilinear sensory P2G
        for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
            int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
            float sp_cell = 0.0f;
#if ARM_MODE == 1
            float sg_cell = 0.0f;
#endif
#if ARM_MODE == 2
            float sdp_cell = 0.0f, sdm_cell = 0.0f;
#endif
            float fx_c = (float)ix, fy_c = (float)iy, fz_c = (float)iz;
            #pragma unroll 1
            for (int ord = 0; ord < p_dim; ++ord) {
                int p = sh_sp_ord[ord];
                float gx = fminf(7.0f, fmaxf(0.0f, sh_spx[p] * 8.0f - 0.5f));
                float wx = fmaxf(0.0f, 1.0f - fabsf(gx - fx_c));
                if (wx > 0.0f) {
                    float dy = (wrap01(sh_spy[p]) * 8.0f - 0.5f) - fy_c;
                    dy -= 8.0f * floorf(dy * 0.125f + 0.5f);
                    float wy = fmaxf(0.0f, 1.0f - fabsf(dy));
                    float dz = (wrap01(sh_spz[p]) * 8.0f - 0.5f) - fz_c;
                    dz -= 8.0f * floorf(dz * 0.125f + 0.5f);
                    float wz = fmaxf(0.0f, 1.0f - fabsf(dz));
                    float w_tr = wx * wy * wz;
                    float sv = sh_h[cur][p];
#if ARM_MODE != 2
                    sp_cell += w_tr * fabsf(sv);
#endif
#if ARM_MODE == 1
                    sg_cell += w_tr * sv;
#endif
#if ARM_MODE == 2
                    sdp_cell += w_tr * fmaxf(sv, 0.0f);
                    sdm_cell += w_tr * fmaxf(-sv, 0.0f);
#endif
                }
            }
#if ARM_MODE == 1
            sh_sp_grid[c] = sh_cin * sp_cell + sh_csgn * sg_cell;
#elif ARM_MODE == 0
            sh_sp_grid[c] = sh_cin * sp_cell;
#endif
#if ARM_MODE == 2
            sh_sdp[c] = sdp_cell;
            sh_sdm[c] = sdm_cell;
#endif
        }
        __syncthreads();
#endif

        #pragma unroll 1
        for (int tau = 0; tau < sh_dticks; ++tau) {
            int nxt = cur ^ 1;

            // --- Step A1 (384t): 192 mid neurons (2 threads/neuron, single-pass, 12 eh regs + 4 sh_tmp_pool) ---
            {
                int i = tid >> 1;
                int lane2 = tid & 1;
                float a2_sum = 0.0f;
                float syn_raw = 0.0f;
#if PLASTIC
                float eh_r[EH_REGS];
#endif
                {
                    int g_eb = sh_g_ebase, b_eb = sh_b_ebase;
                    float calpha = sh_calpha;
                    float vhx = 0.0f, vhy = 0.0f, vhz = 0.0f;
                    {
                        float vx_o = sh_vel_x[i], vy_o = sh_vel_y[i], vz_o = sh_vel_z[i];
                        float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + sh_vsat2) * (calpha * INV_S16);
                        vhx = vx_o * sc_v;
                        vhy = vy_o * sc_v;
                        vhz = vz_o * sc_v;
                    }
                    float max_dot = 0.0f;
                    if (fabsf(calpha) > 25.0f) {
                        max_dot = -1e30f;
                        {
                            #pragma unroll 1
                            for (int r = 0; r < EDGES_PER_T; ++r) {
                                short4 u4 = __ldg(&syn_u4_mL[g_eb + r * BLOCK_THREADS + tid]);
                                max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
                            }
                        }
                        max_dot = fmaxf(max_dot, __shfl_xor_sync(0xffffffffu, max_dot, 1));
                    }
                    {
                        #pragma unroll
                        for (int r = 0; r < EDGES_PER_T; ++r) {
                            int off = r * BLOCK_THREADS + tid;
                            short4 u4 = __ldg(&syn_u4_mL[g_eb + off]);
                            float2 wk = wk_mL[b_eb + off];
                            float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
                            float eh = e_r * sh_h[cur][(int)u4.w];
#if PLASTIC
                            if (r < EH_REGS) eh_r[r] = eh;
                            else sh_tmp_pool[(r - EH_REGS) * BLOCK_THREADS + tid] = eh;
#endif
                            float ke = wk.y * e_r;
                            a2_sum += ke * ke;
                            syn_raw += wk.y * wk.x * eh;
                        }
                    }
                }
                a2_sum += __shfl_xor_sync(0xffffffffu, a2_sum, 1);
                syn_raw += __shfl_xor_sync(0xffffffffu, syn_raw, 1);
                float inv_anorm = rsqrtf(fmaxf(a2_sum, (fabsf(sh_calpha) > 25.0f) ? 1e-12f : 1e-34f));
                {
                    float s_trace_i;
                    {
                        float p_lu = sh_lam_u;
                        float u_i = (1.0f - p_lu) * sh_u[i] + p_lu * (syn_raw * inv_anorm);
                        float th_i = sh_theta[i];
#if ARM_MODE == 2
                        float u_eff_i = u_i + th_i + sh_dye_ubias[i];
#else
                        float u_eff_i = u_i + th_i;
#endif
                        float hp_i = fmaxf(tanhf(u_eff_i), 0.0f);
                        float hb_i = sh_hbar[i];
                        s_trace_i = hp_i - hb_i;
                        if (lane2 == 0) {
                            sh_u[i] = u_i;
                            sh_theta[i] = (1.0f - sh_lam_th) * th_i + sh_eta_th * (sh_h_target - hp_i);
                            float p_lhb = sh_lam_hb;
                            sh_hbar[i] = (1.0f - p_lhb) * hb_i + p_lhb * hp_i;
                            sh_h[nxt][p_dim + i] = hp_i;
                        }
                    }
#if PLASTIC
                    float p_lc = sh_lam_c, om_lc = 1.0f - p_lc;
                    float sc_q = p_lc * s_trace_i * inv_anorm;
                    float p_le = sh_lam_e, om_le = 1.0f - p_le;
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        float eh = (r < EH_REGS) ? eh_r[r] : sh_tmp_pool[(r - EH_REGS) * BLOCK_THREADS + tid];
                        float cx = om_lc * cx_r[r] + sc_q * eh;
                        float cy = om_le * cy_r[r] + p_le * cx;
                        cx_r[r] = cx;
                        cy_r[r] = cy;
                    }
#endif
                }
            }

            // --- Step A2 (384t): 4 motor neurons (full warps tid < a_dim * 32, 1 edge/thread) ---
            if (tid < a_dim * 32) {
                int am_i = tid >> 5;
                int ni = n_mid + am_i;
                int l32 = tid & 31;
                float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
                float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + sh_vsat2) * (sh_calpha * INV_S16);
                short4 u4 = __ldg(&syn_u4_aL[sh_g * (a_dim * 32) + tid]);
                float ks = __ldg(&k_syn_aL[b * (a_dim * 32) + tid]);
                float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
                float md = dot_a;
                for (int ow = 16; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
                float e_r = __expf(dot_a - md);
                float eh = e_r * sh_h[cur][(int)u4.w];
                float ke = ks * e_r;
                float a2m = ke * ke;
                float srm = ks * sh_mw[tid] * eh;
                for (int ow = 16; ow > 0; ow >>= 1) {
                    a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
                    srm += __shfl_xor_sync(0xffffffffu, srm, ow);
                }
                float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
                float p_lu = sh_lam_u;
                float um = (1.0f - p_lu) * sh_u[ni] + p_lu * (srm * inv_m);
                float thm = sh_theta[ni];
#if ARM_MODE == 2
                float uem = um + thm + sh_dye_ubias[ni];
#else
                float uem = um + thm;
#endif
                float hpm = fmaxf(tanhf(uem), 0.0f);
                float hbm = sh_hbar[ni];
                if (l32 == 0) {
                    sh_u[ni] = um;
                    sh_theta[ni] = (1.0f - sh_lam_th) * thm + sh_eta_th * (sh_h_target - hpm);
                    float p_lhb = sh_lam_hb;
                    sh_hbar[ni] = (1.0f - p_lhb) * hbm + p_lhb * hpm;
                    sh_h[nxt][p_dim + ni] = hpm;
                    sh_u_eff_m[am_i] = uem;
                }
#if PLASTIC
                float p_lc = sh_lam_c, p_le = sh_lam_e;
                float cx = (1.0f - p_lc) * sh_mcx[tid] + (p_lc * (hpm - hbm) * inv_m) * eh;
                float cy = (1.0f - p_le) * sh_mcy[tid] + p_le * cx;
                sh_mcx[tid] = cx;
                sh_mcy[tid] = cy;
#endif
            }
#if PLASTIC || FROZEN_FLUID
            __syncthreads();
#endif

#if !FROZEN_FLUID
            // --- Step B1 (Arm C only): Advect + Leak + Inject Dyes using Helmholtz-projected velocity ---
#if ARM_MODE == 2
            {
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    int iyp = (iy + 1) & 7;
                    int izp = (iz + 1) & 7;
                    float xc = ((float)ix + 0.5f) * 0.125f;
                    float yc = ((float)iy + 0.5f) * 0.125f;
                    float zc = ((float)iz + 0.5f) * 0.125f;
                    float ux_c = 0.5f * (get_vx(sh_vx, ix, iy, iz) + get_vx(sh_vx, ix + 1, iy, iz));
                    float uy_c = 0.5f * (sh_vy[c] + sh_vy[mac_idx(ix, iyp, iz)]);
                    float uz_c = 0.5f * (sh_vz[c] + sh_vz[mac_idx(ix, iy, izp)]);

                    float madp = sh_madp;
                    sh_tmp_x[c] = sample_p(
                        sh_dp,
                        fminf(1.0f, fmaxf(0.0f, xc - madp * ux_c)),
                        yc - madp * uy_c,
                        zc - madp * uz_c
                    );
                    float madm = sh_madm;
                    sh_tmp_y[c] = sample_p(
                        sh_dm,
                        fminf(1.0f, fmaxf(0.0f, xc - madm * ux_c)),
                        yc - madm * uy_c,
                        zc - madm * uz_c
                    );
                }
                __syncthreads();
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    sh_dp[c] = (1.0f - sh_gdp) * sh_tmp_x[c] + sh_cindp * sh_sdp[c];
                    sh_dm[c] = (1.0f - sh_gdm) * sh_tmp_y[c] + sh_cindm * sh_sdm[c];
                }
                __syncthreads();
            }
#endif

            // --- Step B2: Semi-Lagrangian Velocity Advection (results directly in sh_tmp_{x,y,z}) ---
            {
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float ma = sh_ma;
                    float xc = ((float)ix + 0.5f) * 0.125f;
                    float yc = ((float)iy + 0.5f) * 0.125f;
                    float zc = ((float)iz + 0.5f) * 0.125f;
                    int iym = (iy - 1) & 7;
                    int iyp = (iy + 1) & 7;
                    int izm = (iz - 1) & 7;
                    int izp = (iz + 1) & 7;

                    float avx = 0.0f;
                    if (ix >= 1) {
                        float ux = sh_vx[c];
                        float uy = 0.25f * (sh_vy[mac_idx(ix - 1, iy, iz)] + sh_vy[c]
                                          + sh_vy[mac_idx(ix - 1, iyp, iz)] + sh_vy[mac_idx(ix, iyp, iz)]);
                        float uz = 0.25f * (sh_vz[mac_idx(ix - 1, iy, iz)] + sh_vz[c]
                                          + sh_vz[mac_idx(ix - 1, iy, izp)] + sh_vz[mac_idx(ix, iy, izp)]);
                        avx = sample_vx(
                            sh_vx,
                            fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * ux)),
                            yc - ma * uy,
                            zc - ma * uz
                        );
                    }
                    sh_tmp_x[c] = avx;

                    {
                        float ux = 0.25f * (get_vx(sh_vx, ix, iym, iz) + get_vx(sh_vx, ix + 1, iym, iz)
                                          + get_vx(sh_vx, ix, iy, iz)  + get_vx(sh_vx, ix + 1, iy, iz));
                        float uy = sh_vy[c];
                        float uz = 0.25f * (sh_vz[mac_idx(ix, iym, iz)] + sh_vz[c]
                                          + sh_vz[mac_idx(ix, iym, izp)] + sh_vz[mac_idx(ix, iy, izp)]);
                        sh_tmp_y[c] = sample_vy(
                            sh_vy,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            (float)iy * 0.125f - ma * uy,
                            zc - ma * uz
                        );
                    }

                    {
                        float ux = 0.25f * (get_vx(sh_vx, ix, iy, izm) + get_vx(sh_vx, ix + 1, iy, izm)
                                          + get_vx(sh_vx, ix, iy, iz)  + get_vx(sh_vx, ix + 1, iy, iz));
                        float uy = 0.25f * (sh_vy[mac_idx(ix, iy, izm)] + sh_vy[mac_idx(ix, iyp, izm)]
                                          + sh_vy[c] + sh_vy[mac_idx(ix, iyp, iz)]);
                        float uz = sh_vz[c];
                        sh_tmp_z[c] = sample_vz(
                            sh_vz,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            yc - ma * uy,
                            (float)iz * 0.125f - ma * uz
                        );
                    }

#if ARM_MODE == 2
                    sh_p_grid[c] = (1.0f - sh_gp) * sh_p_grid[c] + sh_cin * (sh_sdp[c] + sh_sdm[c]);
#else
                    sh_p_grid[c] = (1.0f - sh_gp) * sh_p_grid[c] + sh_sp_grid[c];
#endif
                }
                __syncthreads();
            }

            // --- Step C+D (+ Dye Diffusion): Fused Spectral Solver via In-Register Butterflies ---
            {
#if ARM_MODE == 2
                int n_spec_lines = 384;
#else
                int n_spec_lines = 256;
#endif
                // 1) z_fwd: reads adv_v from sh_tmp_{x,y,z} & p_star from sh_p_grid (+ dp, dm) -> writes sh_v*, sh_p_grid (, sh_dp, sh_dm)
                if (tid < n_spec_lines) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int base = line << 3;
#if ARM_MODE == 2
                    const float* src_ptr = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : ((f == 3) ? sh_p_grid : ((f == 4) ? sh_dp : sh_dm))));
                    float*       dst_ptr = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz    : ((f == 3) ? sh_p_grid : ((f == 4) ? sh_dp : sh_dm))));
#else
                    const float* src_ptr = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : sh_p_grid));
                    float*       dst_ptr = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz    : sh_p_grid));
#endif
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = src_ptr[base | t];
                    dft8_fwd(r);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dst_ptr[base | t] = r[t];
                }
                __syncthreads();

                // 2) y_fwd
                if (tid < n_spec_lines) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int base = ((line >> 3) << 6) | (line & 7);
#if ARM_MODE == 2
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : ((f == 3) ? sh_p_grid : ((f == 4) ? sh_dp : sh_dm))));
#else
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
#endif
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
                    dft8_fwd(r);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
                }
                __syncthreads();

                // 3) x_fwd + viscous decay (+ fused dye implicit diffusion & x_inv for f==4,5!)
                if (tid < n_spec_lines) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int ky = line >> 3, kz = line & 7;
                    float lam_yz = c_lam_P[ky] + c_lam_P[kz];
#if ARM_MODE == 2
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : ((f == 3) ? sh_p_grid : ((f == 4) ? sh_dp : sh_dm))));
#else
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
#endif
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[(t << 6) | line];

                    if (f == 0) {
                        r[0] = 0.0f;
                        dst1_sym(r);
                        float om_nu = 1.0f - sh_nu, mv = sh_mv;
                        #pragma unroll
                        for (int m = 1; m < 8; ++m) {
                            r[m] *= __fdividef(om_nu, 1.0f + mv * (c_lam_D[m - 1] + lam_yz));
                        }
                    } else {
                        dct2_fwd(r);
                        if (f == 1 || f == 2) {
                            float om_nu = 1.0f - sh_nu, mv = sh_mv;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                float lt = c_lam_N[m] + lam_yz;
                                r[m] *= (lt <= 0.0f) ? om_nu : __fdividef(om_nu, 1.0f + mv * lt);
                            }
                        } else if (f == 3) {
                            if (line == 0) sh_p_dc = r[0];
                        } else {
#if ARM_MODE == 2
                            float kd = (f == 4) ? sh_kdp : sh_kdm;
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                float lt = c_lam_N[m] + lam_yz;
                                if (lt > 0.0f) r[m] = __fdividef(r[m], 1.0f + kd * lt);
                            }
                            dct2_inv(r);
#endif
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) ptr[(m << 6) | line] = r[m];
                }
                __syncthreads();

                // 4) Spectral Divergence + Helmholtz -> sh_tmp_x
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float dv = (ix >= 1) ? (c_dx_eig[ix - 1] * sh_vx[c]) : 0.0f;
                    int py_m = c_per_partner[iy];
                    dv += c_dp_a[iy] * sh_vy[c] + c_dp_b[iy] * sh_vy[(ix << 6) | (py_m << 3) | iz];
                    int pz_m = c_per_partner[iz];
                    dv += c_dp_a[iz] * sh_vz[c] + c_dp_b[iz] * sh_vz[(ix << 6) | (iy << 3) | pz_m];

                    float ap = sh_p_grid[c];
                    float cs = sh_cs;
                    float q_h;
                    if (c == 0) {
                        q_h = (cs <= 1.0f) ? ap : 0.0f;
                    } else {
                        float lam = c_lam_N[ix] + c_lam_P[iy] + c_lam_P[iz];
                        if (cs <= 1.0f) {
                            q_h = __fdividef(ap - cs * dv, 1.0f + (cs * cs) * lam);
                        } else {
                            float inv_cs = __fdividef(1.0f, cs);
                            q_h = __fdividef(ap * inv_cs - dv, inv_cs * inv_cs + lam);
                        }
                    }
                    sh_tmp_x[c] = q_h;
                }
                __syncthreads();

                // 5) Spectral Grad + x_inv for (vx, vy, vz, p) (concurrently with dye y_inv for tid 256..383)
                if (tid < 256) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int ky = line >> 3, kz = line & 7;
                    float cs = sh_cs;
                    float gsc = (cs <= 1.0f) ? cs : 1.0f;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];

                    if (f == 0) {
                        r[0] = 0.0f;
                        #pragma unroll
                        for (int m = 1; m < 8; ++m) {
                            int idx = (m << 6) | line;
                            r[m] = ptr[idx] + gsc * c_dx_eig[m - 1] * sh_tmp_x[idx];
                        }
                        dst1_sym(r);
                    } else if (f == 1) {
                        int py_m = c_per_partner[ky];
                        int pline = (py_m << 3) | kz;
                        float ay = c_dp_a[ky], by = c_dp_b[ky];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            int idx = (m << 6) | line;
                            int idx_p = (m << 6) | pline;
                            r[m] = ptr[idx] + gsc * (ay * sh_tmp_x[idx] - by * sh_tmp_x[idx_p]);
                        }
                        dct2_inv(r);
                    } else if (f == 2) {
                        int pz_m = c_per_partner[kz];
                        int pline = (ky << 3) | pz_m;
                        float az = c_dp_a[kz], bz = c_dp_b[kz];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            int idx = (m << 6) | line;
                            int idx_p = (m << 6) | pline;
                            r[m] = ptr[idx] + gsc * (az * sh_tmp_x[idx] - bz * sh_tmp_x[idx_p]);
                        }
                        dct2_inv(r);
                    } else {
                        if (cs <= 1.0f) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line];
                        } else {
                            float inv_cs = __fdividef(1.0f, cs);
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line] * inv_cs;
                            if (line == 0) r[0] = sh_p_dc;
                        }
                        dct2_inv(r);
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
                }
#if ARM_MODE == 2
                else {
                    int d_idx = tid - 256;
                    int fd = d_idx >> 6, line = d_idx & 63;
                    int base = ((line >> 3) << 6) | (line & 7);
                    float* dptr = (fd == 0) ? sh_dp : sh_dm;
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = dptr[base | (t << 3)];
                    dft8_inv(r);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dptr[base | (t << 3)] = r[t];
                }
#endif
                __syncthreads();

                // 6) y_inv for (vx, vy, vz, p) (concurrently with dye z_inv for tid 256..383)
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63;
                    int base = ((line >> 3) << 6) | (line & 7);
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
                    dft8_inv(r);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
                }
#if ARM_MODE == 2
                else {
                    int d_idx = tid - 256;
                    int fd = d_idx >> 6, line = d_idx & 63;
                    int base = line << 3;
                    float* dptr = (fd == 0) ? sh_dp : sh_dm;
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = dptr[base | t];
                    dft8_inv(r);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dptr[base | t] = r[t];
                }
#endif
                __syncthreads();

                // 7) z_inv for (vx, vy, vz, p)
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63;
                    int base = line << 3;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | t];
                    dft8_inv(r);
                    bool zero_x0 = (f == 0 && (line >> 3) == 0);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | t] = zero_x0 ? 0.0f : r[t];
                }
                __syncthreads();
            }
#endif

            // --- Step E (384t): Trilinear G2P Velocity & Dye Sampling + Diag Reduction ---
            {
#if COLLECT_DIAG
                float dvx = 0.0f;
                float dvn = 0.0f;
#endif
                if (tid < n_tis) {
                    int ps = (sh_g * n_src + p_dim + tid) * 3;
                    float px = __ldg(&pos_src_u[ps + 0]);
                    float py = __ldg(&pos_src_u[ps + 1]);
                    float pz = __ldg(&pos_src_u[ps + 2]);
                    float px_c = fminf(0.9375f, fmaxf(0.0625f, px));
                    float vxn = sample_vx(sh_vx, px_c, py, pz);
                    float vyn = sample_vy(sh_vy, px, py, pz);
                    float vzn = sample_vz(sh_vz, px, py, pz);
                    sh_vel_x[tid] = vxn;
                    sh_vel_y[tid] = vyn;
                    sh_vel_z[tid] = vzn;
#if COLLECT_DIAG
                    dvx = vxn;
                    dvn = sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
#endif
                }
#if ARM_MODE == 2
                else {
                    for (int ni = tid - n_tis; ni < n_tis; ni += (BLOCK_THREADS - n_tis)) {
                        int ps = (sh_g * n_src + p_dim + ni) * 3;
                        float dp_v = 0.0f, dm_v = 0.0f;
                        sample_dye_pair(
                            sh_dp, sh_dm,
                            __ldg(&pos_src_u[ps + 0]), __ldg(&pos_src_u[ps + 1]), __ldg(&pos_src_u[ps + 2]),
                            dp_v, dm_v
                        );
                        float dpp = fmaxf(0.0f, dp_v);
                        float dmp = fmaxf(0.0f, dm_v);
                        float dpn = dpp / (dpp + 1.0f);
                        float dmn = dmp / (dmp + 1.0f);
                        sh_dye_ubias[ni] = sh_wudp * dpn + sh_wudm * dmn;
#if PLASTIC
                        sh_dye_m[ni] = 2.0f / (1.0f + __expf(-(sh_wpldp * dpn + sh_wpldm * dmn + sh_bpldye)));
#endif
                    }
                }
#endif
#if COLLECT_DIAG
                for (int off_w = 16; off_w > 0; off_w >>= 1) {
                    dvx += __shfl_down_sync(0xffffffffu, dvx, off_w);
                    dvn += __shfl_down_sync(0xffffffffu, dvn, off_w);
                }
                if ((tid & 31) == 0) {
                    sh_wred[nxt][tid >> 5] = dvx;
                    sh_wred2[nxt][tid >> 5] = dvn;
                }
#endif
            }

            __syncthreads();
            cur = nxt;

#if COLLECT_DIAG
            if (tid == 0) {
                float svx = 0.0f, svn = 0.0f;
                int n_warps = BLOCK_THREADS >> 5;
                for (int w = 0; w < n_warps; ++w) {
                    svx += sh_wred[cur][w];
                    svn += sh_wred2[cur][w];
                }
                float inv_n = 1.0f / (float)n_tis;
                sh_acc_vx += (double)(svx * inv_n);
                sh_acc_vn += (double)(svn * inv_n);
            }
#endif

            if (tau == sh_dticks - 1) {
                if (tid == 0) {
                    int ww = sh_ww;
                    int rdy = (int)rdy_unit[k * b_unit + ww];
                    int best_a = 0;
                    float best_v = sh_u_eff_m[0];
                    int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                    for (int a = 1; a < a_dim; ++a) {
                        float val = sh_u_eff_m[a];
                        if (val > 0.0f) ++pos_cnt;
                        if (val > best_v) {
                            best_v = val;
                            best_a = a;
                        }
                    }
                    int hit = (rdy && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                    float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                    sh_r_sum += r_env;
                    if (score_mask && score_mask[k]) sh_score_sum += r_env;
                    if (rdy) {
                        if (best_v <= 0.0f) ++sh_dead_sum;
                        sh_act_sum += pos_cnt;
                    }
                    if (rec_rew) rec_rew[k * B + b] = r_env;
                    if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                    if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                    sh_delta = 0.0f;
                    if (PLASTIC && rdy) {
                        float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                        sh_delta = r_eff - sh_r_bar;
                        float p_lr = sh_lam_r;
                        sh_r_bar = (1.0f - p_lr) * sh_r_bar + p_lr * r_eff;
                    }
                }
#if PLASTIC
                __syncthreads();
                float dl = sh_delta;
                if (dl != 0.0f) {
#if COLLECT_DIAG
                    float local_mw = 0.0f;
#endif
                    if (tid < n_mid * 2) {
                        int i = tid >> 1;
                        float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float p_bfpl = sh_bfpl;
                        float g_flow = (1.0f - p_bfpl) + p_bfpl * (sqrtf(v2) * rsqrtf(v2 + sh_vsatpl2));
#if ARM_MODE == 2
                        float ew_eff = sh_eta_w * g_flow * sh_dye_m[i];
#else
                        float ew_eff = sh_eta_w * g_flow;
#endif
                        float p_ws = sh_w_scale;
                        int b_eb = sh_b_ebase;
                        #pragma unroll
                        for (int r = 0; r < EDGES_PER_T; ++r) {
                            int bi = b_eb + r * BLOCK_THREADS + tid;
                            float d_rew = dl * cy_r[r];
                            float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                            float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                            float2 wk = wk_mL[bi];
                            float w_new = wk.x * exp_g + p_ws * sgn * (1.0f - exp_g);
                            wk.x = w_new;
                            wk_mL[bi] = wk;
#if COLLECT_DIAG
                            local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                        }
                    }
                    if (tid < a_dim * 32) {
                        int ni = n_mid + (tid >> 5);
                        float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float p_bfpl = sh_bfpl;
                        float g_flow = (1.0f - p_bfpl) + p_bfpl * (sqrtf(v2) * rsqrtf(v2 + sh_vsatpl2));
#if ARM_MODE == 2
                        float ew_eff = sh_eta_w * g_flow * sh_dye_m[ni];
#else
                        float ew_eff = sh_eta_w * g_flow;
#endif
                        float d_rew = dl * sh_mcy[tid];
                        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        float w_new = sh_mw[tid] * exp_g + sh_w_scale * sgn * (1.0f - exp_g);
                        sh_mw[tid] = w_new;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                    }
#if COLLECT_DIAG
                    for (int off_w = 16; off_w > 0; off_w >>= 1) {
                        local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
                    }
                    if ((tid & 31) == 0) sh_wmax[tid >> 5] = local_mw;
                    __syncthreads();
                    if (tid == 0) {
                        int n_warps = BLOCK_THREADS >> 5;
                        float mw = sh_max_w_blk;
                        for (int w = 0; w < n_warps; ++w) mw = fmaxf(mw, sh_wmax[w]);
                        sh_max_w_blk = mw;
                    }
#endif
                }
#endif
            }
        }
    }

#if PLASTIC
    if (tid < n_mid * 2) {
        int b_eb = sh_b_ebase;
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            ce_mL[b_eb + r * BLOCK_THREADS + tid] = make_float2(cx_r[r], cy_r[r]);
        }
    }
    if (tid < a_dim * 32) {
        int ai = b * (a_dim * 32) + tid;
        W_aL[ai] = sh_mw[tid];
        ce_aL[ai] = make_float2(sh_mcx[tid], sh_mcy[tid]);
    }
#endif
    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        int psf = (sh_g * n_src + p_dim + tid) * 3;
        g_u[bt] = sh_u[tid];
        g_h[bt] = sh_h[cur][p_dim + tid];
        g_theta[bt] = sh_theta[tid];
        g_hbar[bt] = sh_hbar[tid];
        g_p[bt] = sample_p(sh_p_grid, pos_src_u[psf + 0], pos_src_u[psf + 1], pos_src_u[psf + 2]);
        g_vel_x[bt] = sh_vel_x[tid];
        g_vel_y[bt] = sh_vel_y[tid];
        g_vel_z[bt] = sh_vel_z[tid];
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6;
        g_grid_p[bg] = sh_p_grid[c];
        g_grid_vx[bg] = (ix >= 1) ? sh_vx[c] : 0.0f;
        g_grid_vy[bg] = sh_vy[c];
        g_grid_vz[bg] = sh_vz[c];
#if ARM_MODE == 2
        g_grid_dp[bg] = sh_dp[c];
        g_grid_dm[bg] = sh_dm[c];
#endif
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_score_sum[b] = sh_score_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
#if COLLECT_DIAG
        if (diag_acc) {
            diag_acc[b * 2 + 0] += (float)sh_acc_vx;
            diag_acc[b * 2 + 1] += (float)sh_acc_vn;
        }
        if (diag_max_w) diag_max_w[b] = sh_max_w_blk;
#endif
    }
    #undef sh_tmp_x
    #undef sh_tmp_y
    #undef sh_tmp_z
}
"""
    return body.replace("__SPECTRAL_CONSTS__", spec_consts)


_V2_CUDA_TEMPLATE = _build_v2_cuda_source()


def _get_v2_kernel(
    *,
    arm_mode: int,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    device: torch.device,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    am = int(arm_mode)
    pl = int(bool(plastic))
    dg = int(bool(collect_diag))
    fr = int(bool(frozen_fluid))
    key = (maj, min_, am, pl, dg, fr)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    if key in _V2_KERNEL_CACHE:
        _, fn, attrs = _V2_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    src = (
        _V2_CUDA_TEMPLATE.replace("__ARM_MODE__", str(am))
        .replace("__PLASTIC__", str(pl))
        .replace("__DIAG__", str(dg))
        .replace("__FROZEN__", str(fr))
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"ns_mac_v2_abc|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|am={am}|pl={pl}|dg={dg}|fr={fr}|{src}".encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    raw_bytes: bytes | None = None
    for ext in (".cubin", ".ptx"):
        cpath = cache_dir / f"ns_mac_v2_{digest}{ext}"
        if cpath.is_file():
            raw_bytes = cpath.read_bytes()
            break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v2_abc.cu", 0, None, None) == 0
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"))
        rc_comp = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        ext = ".cubin"
        if rc_comp == 0:
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
        if not raw_bytes:
            ext = ".ptx"
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v2_abc.cu", 0, None, None) == 0
            opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
            if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile failed:\n{lbuf.value.decode('utf-8', errors='replace')}")
            sz = ctypes.c_size_t()
            assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv2_{digest}_", dir=str(cache_dir))
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_name, cache_dir / f"ns_mac_v2_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v2_abc_chunk") == 0

    shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
    # CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
    # carveout=100 -> 64KB SMEM / 32KB L1 on T4 (sm_75), 100KB SMEM / 28KB L1 on Ada (sm_89)
    # Fastest measured on 4060 Ti (16.55s) and unlocks 2 blocks/SM for A/B/C <= 32768B on T4
    carveout_pct = 100
    assert nvcuda.cuFuncSetAttribute(fn, 9, carveout_pct) == 0, f"cuFuncSetAttribute(CARVEOUT={carveout_pct}) failed"
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int
    blks_sm = ctypes.c_int()
    assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(blks_sm), fn, 384, 0) == 0

    max_optin = int(props.shared_memory_per_block_optin)
    attrs = {
        "shared_bytes": int(shm.value),
        "dyn_shared_bytes": 0,
        "total_shared_bytes": int(shm.value),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "block_threads": 384,
        "active_blks_per_sm": int(blks_sm.value),
    }
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V2(am={am},pl={pl},dg={dg},fr={fr}): {attrs}"
    assert attrs["total_shared_bytes"] <= max_optin, f"Smem {attrs['total_shared_bytes']} > optin {max_optin}: {attrs}"
    if pl == 1 and dg == 0 and fr == 0:
        assert attrs["total_shared_bytes"] * 2 <= 65536, f"2-block SMEM {attrs['total_shared_bytes']*2} > T4 65536: {attrs}"
        assert attrs["active_blks_per_sm"] >= 2, f"Expected >=2 blocks/SM, got {attrs}"
    _V2_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v2_rollout_cuda(
    *,
    arm: str,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    score_mask: torch.Tensor | None,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_max_w: torch.Tensor | None = None,
    chunk_trials: int = 1200,
) -> None:
    ak = normalize_arm_key(arm)
    am = int(ARM_SPECS[ak]["arm_mode"])
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    n_mid = int(param_bufs["n_mid"])
    assert int(n_mid) == 192, f"384-thread kernel requires n_mid==192, got {n_mid}"
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    p_dim = int(param_bufs["port_dim"])
    a_dim = int(param_bufs["action_dim"])

    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, _ = _get_v2_kernel(
        arm_mode=am, plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid, device=dev
    )

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
    obs_c = obs_unit.contiguous()
    tgt_c = tgt_unit.to(torch.int32).contiguous()
    rdy_c = rdy_unit.to(torch.uint8).contiguous()
    mask_ptr = score_mask.to(torch.uint8).contiguous().data_ptr() if score_mask is not None else 0
    pos_src_c = param_bufs["pos_src_u"].contiguous()
    shuf_ptr = shuffled_rewards.contiguous().data_ptr() if shuffled_rewards is not None else 0
    shuf_mode = 1 if shuffled_rewards is not None else 0
    rec_rew_ptr = rec_rew.data_ptr() if rec_rew is not None else 0
    rec_cm_ptr = rec_cm.data_ptr() if rec_cm is not None else 0
    rec_ht_ptr = rec_ht.data_ptr() if rec_ht is not None else 0
    diag_acc_ptr = diag_acc.contiguous().data_ptr() if diag_acc is not None else 0
    diag_mw_ptr = diag_max_w.contiguous().data_ptr() if diag_max_w is not None else 0

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    if sys.platform != "win32":
        eff_chunk = max(1, min(int(chunk_trials), int(k_end) - int(k_start)))
    else:
        d_mean_est = max(1.0, float(d_ticks_t.to(torch.float32).mean().item()))
        d_max_est = max(1, int(d_ticks_t.max().item()))
        wddm_by_total = max(1, int(8_000_000 // max(1, int(b_size * d_mean_est))))
        wddm_by_single = max(1, int(80_000 // d_max_est))
        eff_chunk = max(1, min(int(chunk_trials), wddm_by_total, wddm_by_single))

    for ks in range(int(k_start), int(k_end), eff_chunk):
        ke = min(int(k_end), ks + eff_chunk)
        c_args: list[Any] = [
            ctypes.c_int(ks),
            ctypes.c_int(ke),
            ctypes.c_int(b_size),
            ctypes.c_int(n_mid),
            ctypes.c_int(n_tis),
            ctypes.c_int(n_src),
            ctypes.c_int(p_dim),
            ctypes.c_int(a_dim),
            ctypes.c_void_p(d_ticks_t.data_ptr()),
            ctypes.c_int(int(omit_sensory)),
            ctypes.c_int(shuf_mode),
            ctypes.c_float(float(r_hit)),
            ctypes.c_float(float(r_miss)),
            ctypes.c_float(float(r_off)),
            ctypes.c_void_p(obs_c.data_ptr()),
            ctypes.c_void_p(tgt_c.data_ptr()),
            ctypes.c_void_p(rdy_c.data_ptr()),
            ctypes.c_void_p(mask_ptr),
            ctypes.c_int(b_unit),
            ctypes.c_void_p(shuf_ptr),
            ctypes.c_void_p(param_bufs["geom_id_b"].data_ptr()),
            ctypes.c_void_p(pos_src_c.data_ptr()),
            ctypes.c_void_p(param_bufs["syn_u4_mL"].data_ptr()),
            ctypes.c_void_p(state_bufs["wk_mL"].data_ptr()),
            ctypes.c_void_p(param_bufs["syn_u4_aL"].data_ptr()),
            ctypes.c_void_p(param_bufs["k_syn_aL"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_u_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_c_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_e_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_w_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_scale_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_hb_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["h_target_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_th_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_th_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_r_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["nu_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["gamma_p_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_s_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_visc_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_adv_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_in_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_alpha_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["v_sat_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["v_sat_pl_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["beta_flow_pl_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_sgn_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["gamma_dp_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["gamma_dm_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["kappa_dp_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["kappa_dm_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_adv_dp_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_adv_dm_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_in_dp_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_in_dm_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_pl_dp_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_pl_dm_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["b_pl_dye_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_u_dp_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_u_dm_b"].data_ptr()),
            ctypes.c_void_p(state_bufs["ce_mL"].data_ptr()),
            ctypes.c_void_p(state_bufs["W_aL"].data_ptr()),
            ctypes.c_void_p(state_bufs["ce_aL"].data_ptr()),
            ctypes.c_void_p(state_bufs["u"].data_ptr()),
            ctypes.c_void_p(state_bufs["h"].data_ptr()),
            ctypes.c_void_p(state_bufs["theta"].data_ptr()),
            ctypes.c_void_p(state_bufs["h_bar"].data_ptr()),
            ctypes.c_void_p(state_bufs["p"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_x"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_y"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_z"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_p"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vx"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vy"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vz"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_dp"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_dm"].data_ptr()),
            ctypes.c_void_p(state_bufs["r_bar"].data_ptr()),
            ctypes.c_void_p(state_bufs["reward_sum"].data_ptr()),
            ctypes.c_void_p(state_bufs["score_sum"].data_ptr()),
            ctypes.c_void_p(state_bufs["dead_cnt"].data_ptr()),
            ctypes.c_void_p(state_bufs["act_cnt"].data_ptr()),
            ctypes.c_void_p(rec_rew_ptr),
            ctypes.c_void_p(rec_cm_ptr),
            ctypes.c_void_p(rec_ht_ptr),
            ctypes.c_void_p(diag_acc_ptr),
            ctypes.c_void_p(diag_mw_ptr),
        ]
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(
            fn, b_size, 1, 1, 384, 1, 1, 0, stream, kparams, None
        )
        assert rc == 0, f"cuLaunchKernel failed with code {rc}"


# ---------------------------------------------------------------------------
# Independent Pure-FP32 PyTorch Reference (for A/B/C parity & frozen verification)
# ---------------------------------------------------------------------------

def _torch_sample_mac_vx(vx: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    b = vx.shape[0]
    b_idx = torch.arange(b, device=vx.device)[:, None]
    sx = torch.clamp(x * 8.0, 0.0, 8.0)
    i0 = torch.clamp(torch.floor(sx).to(torch.long), 0, 7)
    tx = sx - i0.to(torch.float32)
    i1 = i0 + 1

    sy = _wrap01_torch(y) * 8.0 - 0.5
    j0f = torch.floor(sy)
    ty = sy - j0f
    j0 = (j0f.to(torch.long) + 8) & 7
    j1 = (j0 + 1) & 7

    sz = _wrap01_torch(z) * 8.0 - 0.5
    k0f = torch.floor(sz)
    tz = sz - k0f
    k0 = (k0f.to(torch.long) + 8) & 7
    k1 = (k0 + 1) & 7

    vx_pad = torch.cat(
        [torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=vx.device), vx[:, 1:, :, :], torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=vx.device)],
        dim=1,
    )
    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * vx_pad[b_idx, i0, j0, k0] + tz * vx_pad[b_idx, i0, j0, k1]
    v01 = wz0 * vx_pad[b_idx, i0, j1, k0] + tz * vx_pad[b_idx, i0, j1, k1]
    v10 = wz0 * vx_pad[b_idx, i1, j0, k0] + tz * vx_pad[b_idx, i1, j0, k1]
    v11 = wz0 * vx_pad[b_idx, i1, j1, k0] + tz * vx_pad[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def _torch_sample_mac_center(field: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, axis_face: str) -> torch.Tensor:
    b = field.shape[0]
    b_idx = torch.arange(b, device=field.device)[:, None]
    sx = torch.clamp(x * 8.0 - 0.5, 0.0, 7.0)
    i0 = torch.clamp(torch.floor(sx).to(torch.long), 0, 6)
    tx = sx - i0.to(torch.float32)
    i1 = i0 + 1

    if axis_face == "y":
        sy = _wrap01_torch(y) * 8.0
        j0f = torch.floor(sy)
        ty = sy - j0f
        j0 = j0f.to(torch.long) & 7
    else:
        sy = _wrap01_torch(y) * 8.0 - 0.5
        j0f = torch.floor(sy)
        ty = sy - j0f
        j0 = (j0f.to(torch.long) + 8) & 7
    j1 = (j0 + 1) & 7

    if axis_face == "z":
        sz = _wrap01_torch(z) * 8.0
        k0f = torch.floor(sz)
        tz = sz - k0f
        k0 = k0f.to(torch.long) & 7
    else:
        sz = _wrap01_torch(z) * 8.0 - 0.5
        k0f = torch.floor(sz)
        tz = sz - k0f
        k0 = (k0f.to(torch.long) + 8) & 7
    k1 = (k0 + 1) & 7

    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * field[b_idx, i0, j0, k0] + tz * field[b_idx, i0, j0, k1]
    v01 = wz0 * field[b_idx, i0, j1, k0] + tz * field[b_idx, i0, j1, k1]
    v10 = wz0 * field[b_idx, i1, j0, k0] + tz * field[b_idx, i1, j0, k1]
    v11 = wz0 * field[b_idx, i1, j1, k0] + tz * field[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def mac_v2_step_torch(
    *,
    p_grid: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    vz: torch.Tensor,
    sp_grid: torch.Tensor,
    nu: torch.Tensor,
    gamma_p: torch.Tensor,
    c_s: torch.Tensor,
    mu_visc: torch.Tensor,
    mu_adv: torch.Tensor,
    dp: torch.Tensor | None = None,
    dm: torch.Tensor | None = None,
    sdp: torch.Tensor | None = None,
    sdm: torch.Tensor | None = None,
    gamma_dp: torch.Tensor | None = None,
    gamma_dm: torch.Tensor | None = None,
    kappa_dp: torch.Tensor | None = None,
    kappa_dm: torch.Tensor | None = None,
    mu_adv_dp: torch.Tensor | None = None,
    mu_adv_dm: torch.Tensor | None = None,
    c_in_dp: torch.Tensor | None = None,
    c_in_dm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    dev = p_grid.device
    b = int(p_grid.shape[0])
    vx = torch.cat([torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev), vx[:, 1:, :, :]], dim=1)

    q_dct2 = torch.from_numpy(_SPEC_NP["q_dct2"]).to(dev)
    q_dst1 = torch.from_numpy(_SPEC_NP["q_dst1"]).to(dev)
    q_per = torch.from_numpy(_SPEC_NP["q_per"]).to(dev)
    lam_n = torch.from_numpy(_SPEC_NP["lam_n"]).to(dev)
    lam_d = torch.from_numpy(_SPEC_NP["lam_d"]).to(dev)
    lam_p = torch.from_numpy(_SPEC_NP["lam_p"]).to(dev)

    gx = torch.arange(8, dtype=torch.float32, device=dev)
    xc_3d = ((gx + 0.5) * 0.125)[:, None, None].expand(8, 8, 8).reshape(1, 512)
    yc_3d = ((gx + 0.5) * 0.125)[None, :, None].expand(8, 8, 8).reshape(1, 512)
    zc_3d = ((gx + 0.5) * 0.125)[None, None, :].expand(8, 8, 8).reshape(1, 512)
    xf_3d = (gx * 0.125)[:, None, None].expand(8, 8, 8).reshape(1, 512)
    yf_3d = (gx * 0.125)[None, :, None].expand(8, 8, 8).reshape(1, 512)
    zf_3d = (gx * 0.125)[None, None, :].expand(8, 8, 8).reshape(1, 512)

    def _spec_fwd_yz(f: torch.Tensor) -> torch.Tensor:
        return torch.einsum("jy,bxyk->bxjk", q_per, torch.einsum("kz,bxyz->bxyk", q_per, f))

    def _spec_inv_yz(fh: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kz,bxyk->bxyz", q_per, torch.einsum("jy,bxjk->bxyk", q_per, fh))

    lam_yz = lam_p[None, None, :, None] + lam_p[None, None, None, :]
    lam_n3 = lam_n[None, :, None, None] + lam_yz

    # Optional dye step (using current Helmholtz-projected velocity BEFORE velocity advection)
    dp_n, dm_n = None, None
    if dp is not None and dm is not None and sdp is not None and sdm is not None:
        assert gamma_dp is not None and gamma_dm is not None
        assert kappa_dp is not None and kappa_dm is not None
        assert mu_adv_dp is not None and mu_adv_dm is not None
        assert c_in_dp is not None and c_in_dm is not None
        vx_spad0 = torch.cat([vx, torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)], dim=1)
        ux_c = (0.5 * (vx_spad0[:, :-1] + vx_spad0[:, 1:])).reshape(b, 512)
        uy_c = (0.5 * (vy + torch.roll(vy, shifts=-1, dims=2))).reshape(b, 512)
        uz_c = (0.5 * (vz + torch.roll(vz, shifts=-1, dims=3))).reshape(b, 512)

        def _adv_diff_dye(d_arr: torch.Tensor, s_arr: torch.Tensor, gd: torch.Tensor, kd: torch.Tensor, mad: torch.Tensor, cd: torch.Tensor) -> torch.Tensor:
            m1 = mad[:, None]
            adv_d = _torch_sample_mac_center(
                d_arr,
                torch.clamp(xc_3d - m1 * ux_c, 0.0, 1.0),
                _wrap01_torch(yc_3d - m1 * uy_c),
                _wrap01_torch(zc_3d - m1 * uz_c),
                "p",
            ).reshape(b, 8, 8, 8)
            d_star = (1.0 - gd[:, None, None, None]) * adv_d + cd[:, None, None, None] * s_arr
            d_hat = torch.einsum("mi,bijk->bmjk", q_dct2, _spec_fwd_yz(d_star))
            diff_sc = 1.0 / (1.0 + kd[:, None, None, None] * lam_n3)
            d_hat = torch.where(lam_n3 > 0.0, d_hat * diff_sc, d_hat)
            return _spec_inv_yz(torch.einsum("mi,bmjk->bijk", q_dct2, d_hat))

        dp_n = _adv_diff_dye(dp, sdp, gamma_dp, kappa_dp, mu_adv_dp, c_in_dp)
        dm_n = _adv_diff_dye(dm, sdm, gamma_dm, kappa_dm, mu_adv_dm, c_in_dm)

    # Step B: Semi-Lagrangian velocity advection
    ma = mu_adv[:, None]
    vy_yp = torch.roll(vy, shifts=-1, dims=2)
    vz_zp = torch.roll(vz, shifts=-1, dims=3)
    vz_ym = torch.roll(vz, shifts=1, dims=2)
    vy_zm = torch.roll(vy, shifts=1, dims=3)

    vx_pad_x = torch.cat([vx, torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)], dim=1)
    uy_at_x = 0.25 * (vy[:, :-1] + vy[:, 1:] + vy_yp[:, :-1] + vy_yp[:, 1:])
    uz_at_x = 0.25 * (vz[:, :-1] + vz[:, 1:] + vz_zp[:, :-1] + vz_zp[:, 1:])
    adv_vx_int = _torch_sample_mac_vx(
        vx,
        torch.clamp(xf_3d[:, 64:] - ma * vx[:, 1:].reshape(b, 448), 0.0, 1.0),
        _wrap01_torch(yc_3d[:, 64:] - ma * uy_at_x.reshape(b, 448)),
        _wrap01_torch(zc_3d[:, 64:] - ma * uz_at_x.reshape(b, 448)),
    ).reshape(b, 7, 8, 8)
    adv_vx = torch.cat([torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev), adv_vx_int], dim=1)

    vx_ym = torch.roll(vx_pad_x, shifts=1, dims=2)
    ux_at_y = 0.25 * (vx_ym[:, :-1] + vx_ym[:, 1:] + vx_pad_x[:, :-1] + vx_pad_x[:, 1:])
    uz_at_y = 0.25 * (vz_ym + vz + torch.roll(vz_ym, shifts=-1, dims=3) + vz_zp)
    adv_vy = _torch_sample_mac_center(
        vy,
        torch.clamp(xc_3d - ma * ux_at_y.reshape(b, 512), 0.0, 1.0),
        _wrap01_torch(yf_3d - ma * vy.reshape(b, 512)),
        _wrap01_torch(zc_3d - ma * uz_at_y.reshape(b, 512)),
        "y",
    ).reshape(b, 8, 8, 8)

    vx_zm = torch.roll(vx_pad_x, shifts=1, dims=3)
    ux_at_z = 0.25 * (vx_zm[:, :-1] + vx_zm[:, 1:] + vx_pad_x[:, :-1] + vx_pad_x[:, 1:])
    uy_at_z = 0.25 * (vy_zm + torch.roll(vy_zm, shifts=-1, dims=2) + vy + vy_yp)
    adv_vz = _torch_sample_mac_center(
        vz,
        torch.clamp(xc_3d - ma * ux_at_z.reshape(b, 512), 0.0, 1.0),
        _wrap01_torch(yc_3d - ma * uy_at_z.reshape(b, 512)),
        _wrap01_torch(zf_3d - ma * vz.reshape(b, 512)),
        "z",
    ).reshape(b, 8, 8, 8)

    # Step C+D
    om_nu = (1.0 - nu)[:, None, None, None]
    mv = mu_visc[:, None, None, None]
    lam_vx = lam_d[None, :, None, None] + lam_yz
    vx_s = torch.cat(
        [
            torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev),
            _spec_inv_yz(torch.einsum("mi,bmjk->bijk", q_dst1, torch.einsum("mi,bijk->bmjk", q_dst1, _spec_fwd_yz(adv_vx[:, 1:])) * (om_nu / (1.0 + mv * lam_vx)))),
        ],
        dim=1,
    )
    visc_sc = torch.where(lam_n3 <= 0.0, om_nu, om_nu / (1.0 + mv * lam_n3))
    vy_s = _spec_inv_yz(torch.einsum("mi,bmjk->bijk", q_dct2, torch.einsum("mi,bijk->bmjk", q_dct2, _spec_fwd_yz(adv_vy)) * visc_sc))
    vz_s = _spec_inv_yz(torch.einsum("mi,bmjk->bijk", q_dct2, torch.einsum("mi,bijk->bmjk", q_dct2, _spec_fwd_yz(adv_vz)) * visc_sc))

    p_star = (1.0 - gamma_p[:, None, None, None]) * p_grid + sp_grid
    vx_spad = torch.cat([vx_s, torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)], dim=1)
    div_v = (
        (vx_spad[:, 1:] - vx_spad[:, :-1])
        + (torch.roll(vy_s, shifts=-1, dims=2) - vy_s)
        + (torch.roll(vz_s, shifts=-1, dims=3) - vz_s)
    ) * 8.0

    p_hat = torch.einsum("mi,bijk->bmjk", q_dct2, _spec_fwd_yz(p_star))
    d_hat = torch.einsum("mi,bijk->bmjk", q_dct2, _spec_fwd_yz(div_v))
    p_dc = p_hat[:, 0, 0, 0].clone()

    cs4 = c_s[:, None, None, None]
    is_dc = torch.zeros((1, 8, 8, 8), dtype=torch.bool, device=dev)
    is_dc[0, 0, 0, 0] = True
    is_sm = cs4 <= 1.0
    inv_cs = 1.0 / cs4.clamp_min(1e-30)

    q_hat = torch.where(
        is_sm,
        (p_hat - cs4 * d_hat) / (1.0 + (cs4 * cs4) * lam_n3),
        (p_hat * inv_cs - d_hat) / (inv_cs * inv_cs + lam_n3.clamp_min(1e-12)),
    )
    q_hat = torch.where(is_dc, torch.where(is_sm, p_hat, torch.zeros_like(p_hat)), q_hat)

    q_space = _spec_inv_yz(torch.einsum("mi,bmjk->bijk", q_dct2, q_hat))
    grad_sc = torch.where(is_sm, cs4 * 8.0, torch.full_like(cs4, 8.0))
    vx_n = torch.cat(
        [torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev), vx_s[:, 1:] - grad_sc * (q_space[:, 1:] - q_space[:, :-1])],
        dim=1,
    )
    vy_n = vy_s - grad_sc * (q_space - torch.roll(q_space, shifts=1, dims=2))
    vz_n = vz_s - grad_sc * (q_space - torch.roll(q_space, shifts=1, dims=3))
    p_n = torch.where(is_sm, q_space, q_space * inv_cs + p_dc[:, None, None, None] * (1.0 / math.sqrt(512.0)))
    return p_n, vx_n, vy_n, vz_n, dp_n, dm_n


@torch.no_grad()
def run_mac_v2_rollout_torch(
    *,
    arm: str,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    score_mask: torch.Tensor | None,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_max_w: torch.Tensor | None = None,
    quantize_u_s16: bool = True,
) -> None:
    ak = normalize_arm_key(arm)
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    assert int(n_mid) == 192, f"384-thread kernel requires n_mid==192, got {n_mid}"
    n_tis = int(param_bufs["n_tis"])

    sync_W_T_from_L(state_bufs, param_bufs)

    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)
    pos_s = pos_src[:, :p_dim, :]
    pos_tis = pos_src[:, p_dim:, :]

    ord_list: list[list[int]] = []
    pos_s_cpu = pos_src[:, :p_dim, :].detach().cpu()
    for bi in range(b_size):
        coords_b = [(float(pos_s_cpu[bi, q, 0]), float(pos_s_cpu[bi, q, 1]), float(pos_s_cpu[bi, q, 2]), q) for q in range(p_dim)]
        coords_b.sort()
        ord_list.append([c[3] for c in coords_b])
    sp_ord_b = torch.tensor(ord_list, dtype=torch.long, device=dev)
    b_sp = torch.arange(b_size, device=dev)[:, None]
    pos_s_ord = pos_s[b_sp, sp_ord_b]

    syn_nb = param_bufs["syn_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()
    k_syn_hat = param_bufs["k_syn_hat_T"].transpose(1, 2)
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_nb = pos_src[b_idx, syn_nb]

    d_ji = pos_tis[:, :, None, :] - pos_nb
    d_ji = torch.cat([d_ji[..., :1], d_ji[..., 1:] - torch.round(d_ji[..., 1:])], dim=-1)
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_d_ji = torch.where(d2_ji > 1e-12, torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_d_ji[..., None]
    if quantize_u_s16:
        u_ji = torch.round(u_ji.clamp(-1.0, 1.0) * 32767.0) * (1.0 / 32767.0)

    W = state_bufs["W_T"].transpose(1, 2).clone()
    c_mat = state_bufs["ce_mat_T"][..., 0].transpose(1, 2).clone()
    e_mat = state_bufs["ce_mat_T"][..., 1].transpose(1, 2).clone()
    u = state_bufs["u"].clone()
    h = state_bufs["h"].clone()
    theta = state_bufs["theta"].clone()
    h_bar = state_bufs["h_bar"].clone()
    vel = torch.stack([state_bufs["vel_x"], state_bufs["vel_y"], state_bufs["vel_z"]], dim=-1)
    vnorm = torch.sqrt((vel * vel).sum(dim=-1))

    grid_p = state_bufs["grid_p"].reshape(b_size, 8, 8, 8).clone()
    grid_vx = state_bufs["grid_vx"].reshape(b_size, 8, 8, 8).clone()
    grid_vy = state_bufs["grid_vy"].reshape(b_size, 8, 8, 8).clone()
    grid_vz = state_bufs["grid_vz"].reshape(b_size, 8, 8, 8).clone()
    grid_dp = state_bufs["grid_dp"].reshape(b_size, 8, 8, 8).clone()
    grid_dm = state_bufs["grid_dm"].reshape(b_size, 8, 8, 8).clone()

    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    score_sum = state_bufs["score_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    lam_u = param_bufs["lam_u_b"][:, None]
    lam_c = param_bufs["lam_c_b"][:, None, None]
    lam_e = param_bufs["lam_e_b"][:, None, None]
    eta_w = param_bufs["eta_w_b"][:, None]
    w_scale = param_bufs["w_scale_b"][:, None, None]
    lam_hbar = param_bufs["lam_hb_b"][:, None]
    h_target = param_bufs["h_target_b"][:, None]
    eta_th = param_bufs["eta_th_b"][:, None]
    lam_th = param_bufs["lam_th_b"][:, None]
    lam_r = param_bufs["lam_r_b"]

    nu = param_bufs["nu_b"]
    gamma_p = param_bufs["gamma_p_b"]
    c_s = param_bufs["c_s_b"]
    mu_visc = param_bufs["mu_visc_b"]
    mu_adv = param_bufs["mu_adv_b"]
    c_in = param_bufs["c_in_b"]
    c_alpha = param_bufs["c_alpha_b"][:, None, None]
    vsat2 = (param_bufs["v_sat_b"] ** 2)[:, None, None]
    vsatpl2 = (param_bufs["v_sat_pl_b"] ** 2)[:, None]
    bfpl = param_bufs["beta_flow_pl_b"][:, None]
    c_sgn = param_bufs["c_sgn_b"]

    gamma_dp = param_bufs["gamma_dp_b"]
    gamma_dm = param_bufs["gamma_dm_b"]
    kappa_dp = param_bufs["kappa_dp_b"]
    kappa_dm = param_bufs["kappa_dm_b"]
    mu_adv_dp = param_bufs["mu_adv_dp_b"]
    mu_adv_dm = param_bufs["mu_adv_dm_b"]
    c_in_dp = param_bufs["c_in_dp_b"]
    c_in_dm = param_bufs["c_in_dm_b"]
    w_pl_dp = param_bufs["w_pl_dp_b"][:, None]
    w_pl_dm = param_bufs["w_pl_dm_b"][:, None]
    b_pl_dye = param_bufs["b_pl_dye_b"][:, None]
    w_u_dp = param_bufs["w_u_dp_b"][:, None]
    w_u_dm = param_bufs["w_u_dm_b"][:, None]

    # Initial dye sampling (matching kernel entry initialization)
    if ak == "C":
        dp0 = torch.clamp_min(_torch_sample_mac_center(grid_dp, pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2], "p"), 0.0)
        dm0 = torch.clamp_min(_torch_sample_mac_center(grid_dm, pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2], "p"), 0.0)
        dpn = dp0 / (dp0 + 1.0)
        dmn = dm0 / (dm0 + 1.0)
        dye_ubias = w_u_dp * dpn + w_u_dm * dmn
        dye_m = 2.0 * torch.sigmoid(w_pl_dp * dpn + w_pl_dm * dmn + b_pl_dye)
    else:
        dye_ubias = torch.zeros((b_size, n_tis), device=dev)
        dye_m = torch.ones((b_size, n_tis), device=dev)

    acc_vx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    max_w_v = W.abs().amax(dim=(1, 2)) if diag_max_w is None else diag_max_w.clone()

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size)
    max_d = int(d_ticks_t.max().item())
    b_world_idx = torch.arange(b_size, device=dev) % int(obs_unit.shape[1])

    gx_c = torch.arange(8, dtype=torch.float32, device=dev)
    fx_c = gx_c[:, None, None].expand(8, 8, 8).reshape(1, 512)
    fy_c = gx_c[None, :, None].expand(8, 8, 8).reshape(1, 512)
    fz_c = gx_c[None, None, :].expand(8, 8, 8).reshape(1, 512)

    for k in range(int(k_start), int(k_end)):
        x_k = torch.zeros((b_size, p_dim), device=dev) if omit_sensory else obs_unit[k, b_world_idx]
        tgt_k = tgt_unit[k, b_world_idx].to(torch.int64)
        rdy_k = rdy_unit[k, b_world_idx].bool()
        sc_m = bool(score_mask[k].item()) if score_mask is not None else False

        if not frozen_fluid:
            x_k_ord = x_k[b_sp, sp_ord_b]
            sp_flat = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
            sg_flat = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
            sdp_flat = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
            sdm_flat = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
            for q_o in range(p_dim):
                gx_q = torch.clamp(pos_s_ord[:, q_o, 0:1] * 8.0 - 0.5, 0.0, 7.0)
                wx_q = torch.clamp_min(1.0 - torch.abs(gx_q - fx_c), 0.0)
                dy_q = (_wrap01_torch(pos_s_ord[:, q_o, 1:2]) * 8.0 - 0.5) - fy_c
                dy_q = dy_q - 8.0 * torch.floor(dy_q * 0.125 + 0.5)
                wy_q = torch.clamp_min(1.0 - torch.abs(dy_q), 0.0)
                dz_q = (_wrap01_torch(pos_s_ord[:, q_o, 2:3]) * 8.0 - 0.5) - fz_c
                dz_q = dz_q - 8.0 * torch.floor(dz_q * 0.125 + 0.5)
                wz_q = torch.clamp_min(1.0 - torch.abs(dz_q), 0.0)
                w_tr = wx_q * wy_q * wz_q
                sv_q = x_k_ord[:, q_o : q_o + 1]
                sp_flat = sp_flat + w_tr * sv_q.abs()
                if ak == "B":
                    sg_flat = sg_flat + w_tr * sv_q
                if ak == "C":
                    sdp_flat = sdp_flat + w_tr * torch.clamp_min(sv_q, 0.0)
                    sdm_flat = sdm_flat + w_tr * torch.clamp_min(-sv_q, 0.0)

            sp_grid = (c_in[:, None] * sp_flat + (c_sgn[:, None] * sg_flat if ak == "B" else 0.0)).reshape(b_size, 8, 8, 8)
            sdp_grid = sdp_flat.reshape(b_size, 8, 8, 8) if ak == "C" else None
            sdm_grid = sdm_flat.reshape(b_size, 8, 8, 8) if ak == "C" else None
        else:
            sp_grid = sdp_grid = sdm_grid = None

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            act4 = active_b[:, None, None, None]
            is_commit_b = tau == (d_ticks_t - 1)

            src = torch.cat([x_k, h], dim=1)
            src_nb = src[b_idx, syn_nb]
            vh = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + vsat2)
            dot_a = c_alpha * (vh[:, :, None, :] * u_ji).sum(dim=-1)
            dot_shift = dot_a - dot_a.amax(dim=-1, keepdim=True)
            a_raw = torch.exp(dot_shift)
            a2_sum = ((k_syn_hat * a_raw) ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            alpha_t = a_raw * torch.rsqrt(a2_sum)
            q_mat = alpha_t * src_nb
            syn = (k_syn_hat * W * q_mat).sum(dim=-1)

            u = torch.where(act2, (1.0 - lam_u) * u + lam_u * syn, u)
            u_eff = u + theta + dye_ubias
            tu = torch.tanh(u_eff)
            hp = torch.clamp_min(tu, 0.0)
            s_trace = hp - h_bar
            h_bar = torch.where(act2, (1.0 - lam_hbar) * h_bar + lam_hbar * hp, h_bar)
            h = torch.where(act2, hp, h)
            theta = torch.where(act2, (1.0 - lam_th) * theta + eta_th * (h_target - hp), theta)

            if plastic:
                c_mat = torch.where(act3, (1.0 - lam_c) * c_mat + lam_c * (s_trace[:, :, None] * q_mat), c_mat)
                e_mat = torch.where(act3, (1.0 - lam_e) * e_mat + lam_e * c_mat, e_mat)

            if not frozen_fluid:
                p_n, vx_n, vy_n, vz_n, dp_n, dm_n = mac_v2_step_torch(
                    p_grid=grid_p, vx=grid_vx, vy=grid_vy, vz=grid_vz, sp_grid=sp_grid,
                    nu=nu, gamma_p=gamma_p, c_s=c_s, mu_visc=mu_visc, mu_adv=mu_adv,
                    dp=grid_dp if ak == "C" else None, dm=grid_dm if ak == "C" else None,
                    sdp=sdp_grid, sdm=sdm_grid,
                    gamma_dp=gamma_dp, gamma_dm=gamma_dm, kappa_dp=kappa_dp, kappa_dm=kappa_dm,
                    mu_adv_dp=mu_adv_dp, mu_adv_dm=mu_adv_dm, c_in_dp=c_in_dp, c_in_dm=c_in_dm,
                )
                grid_p = torch.where(act4, p_n, grid_p)
                grid_vx = torch.where(act4, vx_n, grid_vx)
                grid_vy = torch.where(act4, vy_n, grid_vy)
                grid_vz = torch.where(act4, vz_n, grid_vz)
                if ak == "C":
                    assert dp_n is not None and dm_n is not None
                    grid_dp = torch.where(act4, dp_n, grid_dp)
                    grid_dm = torch.where(act4, dm_n, grid_dm)

            px, py, pz = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]
            px_c = torch.clamp(px, 0.0625, 0.9375)
            vel_new = torch.stack(
                [
                    _torch_sample_mac_vx(grid_vx, px_c, py, pz),
                    _torch_sample_mac_center(grid_vy, px, py, pz, "y"),
                    _torch_sample_mac_center(grid_vz, px, py, pz, "z"),
                ],
                dim=-1,
            )
            vel = torch.where(act3, vel_new, vel)
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))

            if ak == "C":
                dp_pos = torch.clamp_min(_torch_sample_mac_center(grid_dp, px, py, pz, "p"), 0.0)
                dm_pos = torch.clamp_min(_torch_sample_mac_center(grid_dm, px, py, pz, "p"), 0.0)
                dpn = dp_pos / (dp_pos + 1.0)
                dmn = dm_pos / (dm_pos + 1.0)
                dye_ubias = torch.where(act2, w_u_dp * dpn + w_u_dm * dmn, dye_ubias)
                dye_m = torch.where(act2, 2.0 * torch.sigmoid(w_pl_dp * dpn + w_pl_dm * dmn + b_pl_dye), dye_m)

            acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1), acc_vx)
            acc_vn = torch.where(active_b, acc_vn + vnorm.mean(dim=-1), acc_vn)

            delta = torch.zeros((b_size,), device=dev)
            if bool(is_commit_b.any().item()):
                m_log = u_eff[:, n_mid:]
                act = torch.argmax(m_log, dim=-1)
                hit = rdy_k & (act == tgt_k)
                r_env = torch.where(rdy_k, torch.where(hit, float(r_hit), float(r_miss)), float(r_off))
                reward_sum = torch.where(is_commit_b, reward_sum + r_env, reward_sum)
                if sc_m:
                    score_sum = torch.where(is_commit_b, score_sum + r_env, score_sum)
                dead_cnt = torch.where(is_commit_b & rdy_k & (m_log.amax(dim=-1) <= 0.0), dead_cnt + 1.0, dead_cnt)
                act_cnt = torch.where(is_commit_b & rdy_k, act_cnt + (m_log > 0.0).float().sum(dim=-1), act_cnt)
                if rec_rew is not None:
                    rec_rew[k] = torch.where(is_commit_b, r_env, rec_rew[k])
                if rec_cm is not None:
                    rec_cm[k] = torch.where(is_commit_b, rdy_k, rec_cm[k])
                if rec_ht is not None:
                    rec_ht[k] = torch.where(is_commit_b, hit, rec_ht[k])
                if plastic:
                    r_eff = shuffled_rewards[k] if shuffled_rewards is not None else r_env
                    commit_rdy = is_commit_b & rdy_k
                    delta = torch.where(commit_rdy, r_eff - r_bar, 0.0)
                    r_bar = torch.where(commit_rdy, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)

            if plastic:
                do_w_b = is_commit_b & (delta != 0.0)
                if bool(do_w_b.any().item()):
                    d_rew = delta[:, None, None] * e_mat
                    g_flow = (1.0 - bfpl) + bfpl * (vnorm * torch.rsqrt(vnorm * vnorm + vsatpl2))
                    ew_eff = eta_w * g_flow * (dye_m if ak == "C" else 1.0)
                    gamma = ew_eff[:, :, None] * d_rew.abs()
                    exp_g = torch.exp(-gamma)
                    w_new = W * exp_g + w_scale * torch.sign(d_rew) * (1.0 - exp_g)
                    W = torch.where(do_w_b[:, None, None], w_new, W)
                    max_w_v = torch.where(do_w_b, torch.maximum(max_w_v, W.abs().amax(dim=(1, 2))), max_w_v)

    p_tis = _torch_sample_mac_center(grid_p, pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2], "p")
    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 0].copy_(c_mat.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 1].copy_(e_mat.transpose(1, 2))
    pack_v2_coalesced_buffers(state_bufs, param_bufs)
    state_bufs["u"].copy_(u)
    state_bufs["h"].copy_(h)
    state_bufs["theta"].copy_(theta)
    state_bufs["h_bar"].copy_(h_bar)
    state_bufs["p"].copy_(p_tis)
    state_bufs["vel_x"].copy_(vel[..., 0])
    state_bufs["vel_y"].copy_(vel[..., 1])
    state_bufs["vel_z"].copy_(vel[..., 2])
    state_bufs["grid_p"].copy_(grid_p.reshape(b_size, 512))
    state_bufs["grid_vx"].copy_(grid_vx.reshape(b_size, 512))
    state_bufs["grid_vy"].copy_(grid_vy.reshape(b_size, 512))
    state_bufs["grid_vz"].copy_(grid_vz.reshape(b_size, 512))
    state_bufs["grid_dp"].copy_(grid_dp.reshape(b_size, 512))
    state_bufs["grid_dm"].copy_(grid_dm.reshape(b_size, 512))
    state_bufs["r_bar"].copy_(r_bar)
    state_bufs["reward_sum"].copy_(reward_sum)
    state_bufs["score_sum"].copy_(score_sum)
    state_bufs["dead_cnt"].copy_(dead_cnt)
    state_bufs["act_cnt"].copy_(act_cnt)
    if diag_acc is not None:
        diag_acc[:, 0] += acc_vx
        diag_acc[:, 1] += acc_vn
    if diag_max_w is not None:
        diag_max_w.copy_(max_w_v)


# ---------------------------------------------------------------------------
# Old-Algorithm T4-Safe Baseline (for apples-to-apples T4 single-chip speedup measurement)
# ---------------------------------------------------------------------------

def _get_old_logic_t4_baseline_kernel(device: torch.device) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]:
    """Old un-fused 28-barrier / 39-matmul / 4-pass Step-A logic adapted only to fit <=64 KB smem on T4."""
    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    maj, min_ = int(props.major), int(props.minor)
    key = (maj, min_)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    if key in _OLD_BASE_KERNEL_CACHE:
        _, fn, attrs = _OLD_BASE_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    spec_consts = "\n".join(
        [
            _format_c_2d(_SPEC_NP["q_dct2"], "c_Q_dct2"),
            _format_c_2d(_SPEC_NP["q_dst1"], "c_Q_dst1"),
            _format_c_2d(_SPEC_NP["q_per"], "c_Q_per"),
            _format_c_1d(_SPEC_NP["lam_n"], "c_lam_N"),
            _format_c_1d(_SPEC_NP["lam_d"], "c_lam_D"),
            _format_c_1d(_SPEC_NP["lam_p"], "c_lam_P"),
        ]
    )
    src = spec_consts + r"""
#define EDGES_PER_T 8
#define BLOCK_THREADS 800
#define MAX_TIS 200
#define MAX_SRC 232
#define MAX_P 32
#define MAC_CELLS 512
#define INV_S16 (1.0f / 32767.0f)
#define INV_SQRT_512 0.04419417382415922f

__device__ __forceinline__ float wrap01(float w) {
    float r = w - floorf(w);
    if (!isfinite(r) || r < 0.0f || r >= 1.0f) r = 0.0f;
    return r;
}
__device__ __forceinline__ int mac_idx(int ix, int iy, int iz) { return (ix << 6) | ((iy & 7) << 3) | (iz & 7); }
__device__ __forceinline__ float get_vx(const float* sh_vx, int ix, int iy, int iz) { return (ix <= 0 || ix >= 8) ? 0.0f : sh_vx[mac_idx(ix, iy, iz)]; }

__device__ __forceinline__ float sample_vx(const float* sh_vx, float x, float y, float z) {
    float sx = fminf(8.0f, fmaxf(0.0f, x * 8.0f)); int i0 = min(7, max(0, (int)floorf(sx))); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = wrap01(y) * 8.0f - 0.5f; float j0f = floorf(sy); float ty = sy - j0f; int j0 = ((int)j0f + 8) & 7; int j1 = (j0 + 1) & 7;
    float sz = wrap01(z) * 8.0f - 0.5f; float k0f = floorf(sz); float tz = sz - k0f; int k0 = ((int)k0f + 8) & 7; int k1 = (k0 + 1) & 7;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vx(sh_vx, i0, j0, k0) + tz * get_vx(sh_vx, i0, j0, k1);
    float v01 = wz0 * get_vx(sh_vx, i0, j1, k0) + tz * get_vx(sh_vx, i0, j1, k1);
    float v10 = wz0 * get_vx(sh_vx, i1, j0, k0) + tz * get_vx(sh_vx, i1, j0, k1);
    float v11 = wz0 * get_vx(sh_vx, i1, j1, k0) + tz * get_vx(sh_vx, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}
__device__ __forceinline__ float sample_vy(const float* sh_vy, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f)); int i0 = min(6, max(0, (int)floorf(sx))); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = wrap01(y) * 8.0f; float j0f = floorf(sy); float ty = sy - j0f; int j0 = ((int)j0f) & 7; int j1 = (j0 + 1) & 7;
    float sz = wrap01(z) * 8.0f - 0.5f; float k0f = floorf(sz); float tz = sz - k0f; int k0 = ((int)k0f + 8) & 7; int k1 = (k0 + 1) & 7;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_vy[mac_idx(i0, j0, k0)] + tz * sh_vy[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_vy[mac_idx(i0, j1, k0)] + tz * sh_vy[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_vy[mac_idx(i1, j0, k0)] + tz * sh_vy[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_vy[mac_idx(i1, j1, k0)] + tz * sh_vy[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}
__device__ __forceinline__ float sample_vz(const float* sh_vz, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f)); int i0 = min(6, max(0, (int)floorf(sx))); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = wrap01(y) * 8.0f - 0.5f; float j0f = floorf(sy); float ty = sy - j0f; int j0 = ((int)j0f + 8) & 7; int j1 = (j0 + 1) & 7;
    float sz = wrap01(z) * 8.0f; float k0f = floorf(sz); float tz = sz - k0f; int k0 = ((int)k0f) & 7; int k1 = (k0 + 1) & 7;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_vz[mac_idx(i0, j0, k0)] + tz * sh_vz[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_vz[mac_idx(i0, j1, k0)] + tz * sh_vz[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_vz[mac_idx(i1, j0, k0)] + tz * sh_vz[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_vz[mac_idx(i1, j1, k0)] + tz * sh_vz[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}
__device__ __forceinline__ float sample_p(const float* sh_p, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f)); int i0 = min(6, max(0, (int)floorf(sx))); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = wrap01(y) * 8.0f - 0.5f; float j0f = floorf(sy); float ty = sy - j0f; int j0 = ((int)j0f + 8) & 7; int j1 = (j0 + 1) & 7;
    float sz = wrap01(z) * 8.0f - 0.5f; float k0f = floorf(sz); float tz = sz - k0f; int k0 = ((int)k0f + 8) & 7; int k1 = (k0 + 1) & 7;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx(i0, j0, k0)] + tz * sh_p[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx(i0, j1, k0)] + tz * sh_p[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx(i1, j0, k0)] + tz * sh_p[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx(i1, j1, k0)] + tz * sh_p[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1) old_mac_t4_base(
    int k_start, int k_end, int B, int n_mid, int n_tis, int n_src, int p_dim, int a_dim,
    const int* __restrict__ d_ticks_b, float r_hit, float r_miss,
    const float* __restrict__ obs_unit, const int* __restrict__ tgt_unit, const unsigned char* __restrict__ rdy_unit, int b_unit,
    const int* __restrict__ geom_id_b, const float* __restrict__ pos_src_u, const short4* __restrict__ syn_u4_uL,
    const float* __restrict__ k_syn_hat_L,
    const float* __restrict__ lam_u_v, const float* __restrict__ lam_c_v, const float* __restrict__ lam_e_v,
    const float* __restrict__ eta_w_v, const float* __restrict__ w_scale_v, const float* __restrict__ lam_hb_v,
    const float* __restrict__ h_target_v, const float* __restrict__ eta_th_v, const float* __restrict__ lam_th_v,
    const float* __restrict__ lam_r_b, const float* __restrict__ nu_b, const float* __restrict__ gamma_p_b,
    const float* __restrict__ c_s_b, const float* __restrict__ mu_visc_b, const float* __restrict__ mu_adv_b,
    const float* __restrict__ c_in_b, const float* __restrict__ c_alpha_b,
    float* __restrict__ W_L, float2* __restrict__ ce_mat_L,
    float* __restrict__ g_u, float* __restrict__ g_h, float* __restrict__ g_theta, float* __restrict__ g_hbar, float* __restrict__ g_p,
    float* __restrict__ g_vel_x, float* __restrict__ g_vel_y, float* __restrict__ g_vel_z,
    float* __restrict__ g_grid_p, float* __restrict__ g_grid_vx, float* __restrict__ g_grid_vy, float* __restrict__ g_grid_vz,
    float* __restrict__ g_r_bar, float* __restrict__ g_reward_sum
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int i = tid >> 2;
    int lane4 = tid & 3;
    bool active = (i < n_tis);
    int g = geom_id_b[b];
    int n4 = n_tis * 4;
    int g_edge_base = g * (EDGES_PER_T * n4);
    int b_edge_base = b * (EDGES_PER_T * n4);
    int w_world = b % b_unit;
    int my_d_ticks = d_ticks_b[b];

    __shared__ float4 sh_node[2][MAX_SRC];
    __shared__ float sh_u[MAX_TIS], sh_theta[MAX_TIS], sh_hbar[MAX_TIS], sh_u_eff[MAX_TIS], sh_vnorm[MAX_TIS];
    __shared__ float sh_px[MAX_TIS], sh_py[MAX_TIS], sh_pz[MAX_TIS];
    __shared__ float sh_spx[MAX_P], sh_spy[MAX_P], sh_spz[MAX_P];
    __shared__ int sh_sp_ord[MAX_P];
    __shared__ float sh_p_lu[MAX_TIS], sh_p_lc[MAX_TIS], sh_p_le[MAX_TIS], sh_p_ew[MAX_TIS], sh_p_ws[MAX_TIS];
    __shared__ float sh_p_lhb[MAX_TIS], sh_p_htgt[MAX_TIS], sh_p_eth[MAX_TIS], sh_p_lth[MAX_TIS];
    __shared__ float sh_p_grid[MAC_CELLS], sh_vx[MAC_CELLS], sh_vy[MAC_CELLS], sh_vz[MAC_CELLS];
    __shared__ float sh_sp_grid[MAC_CELLS], sh_tmp_x[MAC_CELLS], sh_tmp_y[MAC_CELLS], sh_tmp_z[MAC_CELLS];
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_lam_r, sh_nu, sh_gp, sh_cs, sh_mv, sh_ma, sh_cin, sh_calpha, sh_p_dc;

    float w_r[EDGES_PER_T], ks_r[EDGES_PER_T], cx_r[EDGES_PER_T], cy_r[EDGES_PER_T];
    int ix = tid >> 6, iy = (tid >> 3) & 7, iz = tid & 7;

    if (active && lane4 == 0) {
        int bt = b * n_tis + i;
        int ps_idx = (g * n_src + p_dim + i) * 3;
        sh_u[i] = g_u[bt]; sh_theta[i] = g_theta[bt]; sh_hbar[i] = g_hbar[bt];
        sh_px[i] = pos_src_u[ps_idx + 0]; sh_py[i] = pos_src_u[ps_idx + 1]; sh_pz[i] = pos_src_u[ps_idx + 2];
        sh_node[0][p_dim + i] = make_float4(g_vel_x[bt], g_vel_y[bt], g_vel_z[bt], g_h[bt]);
        sh_p_lu[i] = lam_u_v[bt]; sh_p_lc[i] = lam_c_v[bt]; sh_p_le[i] = lam_e_v[bt];
        sh_p_ew[i] = eta_w_v[bt]; sh_p_ws[i] = w_scale_v[bt]; sh_p_lhb[i] = lam_hb_v[bt];
        sh_p_htgt[i] = h_target_v[bt]; sh_p_eth[i] = eta_th_v[bt]; sh_p_lth[i] = lam_th_v[bt];
    }
    if (tid < p_dim) {
        int ps_idx = (g * n_src + tid) * 3;
        sh_spx[tid] = pos_src_u[ps_idx + 0]; sh_spy[tid] = pos_src_u[ps_idx + 1]; sh_spz[tid] = pos_src_u[ps_idx + 2];
    }
    if (tid < MAC_CELLS) {
        int bg = b * MAC_CELLS + tid;
        sh_p_grid[tid] = g_grid_p[bg]; sh_vx[tid] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[tid] = g_grid_vy[bg]; sh_vz[tid] = g_grid_vz[bg];
    }
    if (tid == 0) {
        sh_r_bar = g_r_bar[b]; sh_r_sum = g_reward_sum[b]; sh_lam_r = lam_r_b[b];
        sh_nu = nu_b[b]; sh_gp = gamma_p_b[b]; sh_cs = c_s_b[b]; sh_mv = mu_visc_b[b];
        sh_ma = mu_adv_b[b]; sh_cin = c_in_b[b]; sh_calpha = c_alpha_b[b];
        sh_p_dc = 0.0f; sh_delta = 0.0f;
    }
    if (active) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int b_idx = b_edge_base + r * n4 + tid;
            w_r[r] = W_L[b_idx]; ks_r[r] = k_syn_hat_L[b_idx];
            float2 ce = ce_mat_L[b_idx]; cx_r[r] = ce.x; cy_r[r] = ce.y;
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int q = 0; q < p_dim; ++q) sh_sp_ord[q] = q;
        for (int q = 1; q < p_dim; ++q) {
            int key = sh_sp_ord[q]; float kx = sh_spx[key], ky = sh_spy[key], kz = sh_spz[key];
            int pos = q - 1;
            while (pos >= 0) {
                int c = sh_sp_ord[pos];
                bool greater = (sh_spx[c] > kx) || (sh_spx[c] == kx && sh_spy[c] > ky) || (sh_spx[c] == kx && sh_spy[c] == ky && sh_spz[c] > kz);
                if (!greater) break;
                sh_sp_ord[pos + 1] = c; --pos;
            }
            sh_sp_ord[pos + 1] = key;
        }
    }
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            float4 s4 = make_float4(0.0f, 0.0f, 0.0f, obs_unit[(k * b_unit + w_world) * p_dim + tid]);
            sh_node[0][tid] = s4; sh_node[1][tid] = s4;
        }
        __syncthreads();
        if (tid < MAC_CELLS) {
            float sp_cell = 0.0f; float fx_c = (float)ix, fy_c = (float)iy, fz_c = (float)iz;
            #pragma unroll 1
            for (int ord = 0; ord < p_dim; ++ord) {
                int p = sh_sp_ord[ord];
                float wx = fmaxf(0.0f, 1.0f - fabsf(fminf(7.0f, fmaxf(0.0f, sh_spx[p] * 8.0f - 0.5f)) - fx_c));
                if (wx > 0.0f) {
                    float dy = (wrap01(sh_spy[p]) * 8.0f - 0.5f) - fy_c; dy -= 8.0f * floorf(dy * 0.125f + 0.5f);
                    float dz = (wrap01(sh_spz[p]) * 8.0f - 0.5f) - fz_c; dz -= 8.0f * floorf(dz * 0.125f + 0.5f);
                    sp_cell += (wx * fmaxf(0.0f, 1.0f - fabsf(dy)) * fmaxf(0.0f, 1.0f - fabsf(dz))) * fabsf(sh_node[cur][p].w);
                }
            }
            sh_sp_grid[tid] = sp_cell;
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < my_d_ticks; ++tau) {
            int nxt = cur ^ 1;
            {
                float max_dot = -1e30f, vhx = 0.0f, vhy = 0.0f, vhz = 0.0f;
                if (active) {
                    float4 v_old = sh_node[cur][p_dim + i];
                    float sc_v = rsqrtf(v_old.x * v_old.x + v_old.y * v_old.y + v_old.z * v_old.z + 1.0f) * (sh_calpha * INV_S16);
                    vhx = v_old.x * sc_v; vhy = v_old.y * sc_v; vhz = v_old.z * sc_v;
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        short4 u4 = syn_u4_uL[g_edge_base + r * n4 + tid];
                        max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
                    }
                }
                max_dot = fmaxf(max_dot, __shfl_xor_sync(0xffffffffu, max_dot, 1));
                max_dot = fmaxf(max_dot, __shfl_xor_sync(0xffffffffu, max_dot, 2));
                float a2_sum = 0.0f;
                if (active) {
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        short4 u4 = syn_u4_uL[g_edge_base + r * n4 + tid];
                        float ka = ks_r[r] * __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
                        a2_sum += ka * ka;
                    }
                }
                a2_sum += __shfl_xor_sync(0xffffffffu, a2_sum, 1);
                a2_sum += __shfl_xor_sync(0xffffffffu, a2_sum, 2);
                float inv_anorm = rsqrtf(fmaxf(a2_sum, 1e-12f));
                float syn_p = 0.0f;
                if (active) {
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        short4 u4 = syn_u4_uL[g_edge_base + r * n4 + tid];
                        float alpha_t = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot) * inv_anorm;
                        syn_p += ks_r[r] * w_r[r] * alpha_t * sh_node[cur][(int)u4.w].w;
                    }
                }
                syn_p += __shfl_xor_sync(0xffffffffu, syn_p, 1);
                syn_p += __shfl_xor_sync(0xffffffffu, syn_p, 2);
                if (active) {
                    float p_lu = sh_p_lu[i], u_i = (1.0f - p_lu) * sh_u[i] + p_lu * syn_p;
                    float th_i = sh_theta[i], u_eff_i = u_i + th_i;
                    float hp_i = fmaxf(tanhf(u_eff_i), 0.0f), hb_i = sh_hbar[i];
                    float s_trace_i = hp_i - hb_i;
                    if (lane4 == 0) {
                        sh_u[i] = u_i; sh_theta[i] = (1.0f - sh_p_lth[i]) * th_i + sh_p_eth[i] * (sh_p_htgt[i] - hp_i);
                        sh_hbar[i] = (1.0f - sh_p_lhb[i]) * hb_i + sh_p_lhb[i] * hp_i;
                        sh_u_eff[i] = u_eff_i; sh_node[nxt][p_dim + i].w = hp_i;
                    }
                    float om_lc = 1.0f - sh_p_lc[i], lc_st = sh_p_lc[i] * s_trace_i, p_le = sh_p_le[i], om_le = 1.0f - p_le;
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        short4 u4 = syn_u4_uL[g_edge_base + r * n4 + tid];
                        float q_ij = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot) * inv_anorm * sh_node[cur][(int)u4.w].w;
                        float cx = om_lc * cx_r[r] + lc_st * q_ij;
                        cx_r[r] = cx; cy_r[r] = om_le * cy_r[r] + p_le * cx;
                    }
                }
            }
            // Old Step B
            if (tid < MAC_CELLS) {
                float ma = sh_ma, xc = ((float)ix + 0.5f) * 0.125f, yc = ((float)iy + 0.5f) * 0.125f, zc = ((float)iz + 0.5f) * 0.125f;
                int iym = (iy - 1) & 7, iyp = (iy + 1) & 7, izm = (iz - 1) & 7, izp = (iz + 1) & 7;
                float avx = 0.0f;
                if (ix >= 1) {
                    float uy = 0.25f * (sh_vy[mac_idx(ix - 1, iy, iz)] + sh_vy[tid] + sh_vy[mac_idx(ix - 1, iyp, iz)] + sh_vy[mac_idx(ix, iyp, iz)]);
                    float uz = 0.25f * (sh_vz[mac_idx(ix - 1, iy, iz)] + sh_vz[tid] + sh_vz[mac_idx(ix - 1, iy, izp)] + sh_vz[mac_idx(ix, iy, izp)]);
                    avx = sample_vx(sh_vx, fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * sh_vx[tid])), wrap01(yc - ma * uy), wrap01(zc - ma * uz));
                }
                sh_tmp_x[tid] = avx;
                float ux_y = 0.25f * (get_vx(sh_vx, ix, iym, iz) + get_vx(sh_vx, ix + 1, iym, iz) + get_vx(sh_vx, ix, iy, iz) + get_vx(sh_vx, ix + 1, iy, iz));
                float uz_y = 0.25f * (sh_vz[mac_idx(ix, iym, iz)] + sh_vz[tid] + sh_vz[mac_idx(ix, iym, izp)] + sh_vz[mac_idx(ix, iy, izp)]);
                sh_tmp_y[tid] = sample_vy(sh_vy, fminf(1.0f, fmaxf(0.0f, xc - ma * ux_y)), wrap01((float)iy * 0.125f - ma * sh_vy[tid]), wrap01(zc - ma * uz_y));
                float ux_z = 0.25f * (get_vx(sh_vx, ix, iy, izm) + get_vx(sh_vx, ix + 1, iy, izm) + get_vx(sh_vx, ix, iy, iz) + get_vx(sh_vx, ix + 1, iy, iz));
                float uy_z = 0.25f * (sh_vy[mac_idx(ix, iy, izm)] + sh_vy[mac_idx(ix, iyp, izm)] + sh_vy[tid] + sh_vy[mac_idx(ix, iyp, iz)]);
                sh_tmp_z[tid] = sample_vz(sh_vz, fminf(1.0f, fmaxf(0.0f, xc - ma * ux_z)), wrap01(yc - ma * uy_z), wrap01((float)iz * 0.125f - ma * sh_vz[tid]));
            }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_vx[tid] = (ix >= 1) ? sh_tmp_x[tid] : 0.0f; sh_vy[tid] = sh_tmp_y[tid]; sh_vz[tid] = sh_tmp_z[tid]; }
            __syncthreads();

            // Old Step C (39 matmuls + 28 barriers total)
            float ax = 0.0f, ay = 0.0f, az = 0.0f;
            if (tid < MAC_CELLS) { int row = (ix << 6) | (iy << 3); for (int t = 0; t < 8; ++t) { float w = c_Q_per[iz][t]; int id = row | t; ax += w * sh_vx[id]; ay += w * sh_vy[id]; az += w * sh_vz[id]; } }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_tmp_x[tid] = ax; sh_tmp_y[tid] = ay; sh_tmp_z[tid] = az; }
            __syncthreads();
            ax = ay = az = 0.0f;
            if (tid < MAC_CELLS) { int bx = (ix << 6) | iz; for (int t = 0; t < 8; ++t) { float w = c_Q_per[iy][t]; int id = bx | (t << 3); ax += w * sh_tmp_x[id]; ay += w * sh_tmp_y[id]; az += w * sh_tmp_z[id]; } }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_vx[tid] = ax; sh_vy[tid] = ay; sh_vz[tid] = az; }
            __syncthreads();
            ax = ay = az = 0.0f;
            if (tid < MAC_CELLS) {
                int cyz = (iy << 3) | iz; float lyz = c_lam_P[iy] + c_lam_P[iz], om = 1.0f - sh_nu, mv = sh_mv;
                if (ix >= 1) { for (int t = 0; t < 7; ++t) ax += c_Q_dst1[ix - 1][t] * sh_vx[((t + 1) << 6) | cyz]; ax *= om / (1.0f + mv * (c_lam_D[ix - 1] + lyz)); }
                for (int t = 0; t < 8; ++t) { float w = c_Q_dct2[ix][t]; int id = (t << 6) | cyz; ay += w * sh_vy[id]; az += w * sh_vz[id]; }
                float lt = c_lam_N[ix] + lyz, invd = (lt <= 0.0f) ? om : (om / (1.0f + mv * lt)); ay *= invd; az *= invd;
            }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_tmp_x[tid] = ax; sh_tmp_y[tid] = ay; sh_tmp_z[tid] = az; }
            __syncthreads();
            ax = ay = az = 0.0f;
            if (tid < MAC_CELLS) {
                int cyz = (iy << 3) | iz;
                if (ix >= 1) for (int t = 0; t < 7; ++t) ax += c_Q_dst1[t][ix - 1] * sh_tmp_x[((t + 1) << 6) | cyz];
                for (int t = 0; t < 8; ++t) { float w = c_Q_dct2[t][ix]; int id = (t << 6) | cyz; ay += w * sh_tmp_y[id]; az += w * sh_tmp_z[id]; }
            }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_vx[tid] = ax; sh_vy[tid] = ay; sh_vz[tid] = az; }
            __syncthreads();
            ax = ay = az = 0.0f;
            if (tid < MAC_CELLS) { int bx = (ix << 6) | iz; for (int t = 0; t < 8; ++t) { float w = c_Q_per[t][iy]; int id = bx | (t << 3); ax += w * sh_vx[id]; ay += w * sh_vy[id]; az += w * sh_vz[id]; } }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_tmp_x[tid] = ax; sh_tmp_y[tid] = ay; sh_tmp_z[tid] = az; }
            __syncthreads();
            ax = ay = az = 0.0f;
            if (tid < MAC_CELLS) { int row = (ix << 6) | (iy << 3); for (int t = 0; t < 8; ++t) { float w = c_Q_per[t][iz]; int id = row | t; ax += w * sh_tmp_x[id]; ay += w * sh_tmp_y[id]; az += w * sh_tmp_z[id]; } }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_vx[tid] = (ix >= 1) ? ax : 0.0f; sh_vy[tid] = ay; sh_vz[tid] = az; }
            __syncthreads();

            // Old Step D
            if (tid < MAC_CELLS) {
                sh_p_grid[tid] = (1.0f - sh_gp) * sh_p_grid[tid] + sh_cin * sh_sp_grid[tid];
                sh_tmp_z[tid] = (get_vx(sh_vx, ix + 1, iy, iz) - get_vx(sh_vx, ix, iy, iz)
                                 + sh_vy[mac_idx(ix, iy + 1, iz)] - sh_vy[tid]
                                 + sh_vz[mac_idx(ix, iy, iz + 1)] - sh_vz[tid]) * 8.0f;
            }
            __syncthreads();
            float ap = 0.0f, ad = 0.0f;
            if (tid < MAC_CELLS) { int row = (ix << 6) | (iy << 3); for (int t = 0; t < 8; ++t) { float w = c_Q_per[iz][t]; int id = row | t; ap += w * sh_p_grid[id]; ad += w * sh_tmp_z[id]; } }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_tmp_x[tid] = ap; sh_tmp_y[tid] = ad; }
            __syncthreads();
            ap = ad = 0.0f;
            if (tid < MAC_CELLS) { int bx = (ix << 6) | iz; for (int t = 0; t < 8; ++t) { float w = c_Q_per[iy][t]; int id = bx | (t << 3); ap += w * sh_tmp_x[id]; ad += w * sh_tmp_y[id]; } }
            __syncthreads();
            if (tid < MAC_CELLS) { sh_p_grid[tid] = ap; sh_tmp_z[tid] = ad; }
            __syncthreads();
            float q_hat = 0.0f;
            if (tid < MAC_CELLS) {
                int cyz = (iy << 3) | iz; ap = ad = 0.0f;
                for (int t = 0; t < 8; ++t) { float w = c_Q_dct2[ix][t]; int id = (t << 6) | cyz; ap += w * sh_p_grid[id]; ad += w * sh_tmp_z[id]; }
                float cs = sh_cs;
                if (tid == 0) { sh_p_dc = ap; q_hat = (cs <= 1.0f) ? ap : 0.0f; }
                else {
                    float lam = c_lam_N[ix] + c_lam_P[iy] + c_lam_P[iz];
                    q_hat = (cs <= 1.0f) ? ((ap - cs * ad) / (1.0f + cs * cs * lam)) : ((ap / cs - ad) / (1.0f / (cs * cs) + lam));
                }
            }
            __syncthreads();
            if (tid < MAC_CELLS) sh_tmp_x[tid] = q_hat;
            __syncthreads();
            ap = 0.0f; if (tid < MAC_CELLS) { int cyz = (iy << 3) | iz; for (int t = 0; t < 8; ++t) ap += c_Q_dct2[t][ix] * sh_tmp_x[(t << 6) | cyz]; }
            __syncthreads();
            if (tid < MAC_CELLS) sh_tmp_y[tid] = ap;
            __syncthreads();
            ap = 0.0f; if (tid < MAC_CELLS) { int bx = (ix << 6) | iz; for (int t = 0; t < 8; ++t) ap += c_Q_per[t][iy] * sh_tmp_y[bx | (t << 3)]; }
            __syncthreads();
            if (tid < MAC_CELLS) sh_tmp_x[tid] = ap;
            __syncthreads();
            ap = 0.0f; if (tid < MAC_CELLS) { int row = (ix << 6) | (iy << 3); for (int t = 0; t < 8; ++t) ap += c_Q_per[t][iz] * sh_tmp_x[row | t]; }
            __syncthreads();
            if (tid < MAC_CELLS) sh_p_grid[tid] = ap;
            __syncthreads();
            if (tid < MAC_CELLS) {
                float cs = sh_cs, gs = (cs <= 1.0f) ? (cs * 8.0f) : 8.0f, pc = sh_p_grid[tid];
                if (ix >= 1) sh_vx[tid] -= gs * (pc - sh_p_grid[tid - 64]);
                sh_vy[tid] -= gs * (pc - sh_p_grid[mac_idx(ix, iy - 1, iz)]);
                sh_vz[tid] -= gs * (pc - sh_p_grid[mac_idx(ix, iy, iz - 1)]);
            }
            __syncthreads();
            if (tid < MAC_CELLS && sh_cs > 1.0f) sh_p_grid[tid] = sh_p_grid[tid] / sh_cs + sh_p_dc * INV_SQRT_512;
            __syncthreads();

            if (active && lane4 == 0) {
                float px = sh_px[i], py = sh_py[i], pz = sh_pz[i];
                float4 nf = sh_node[nxt][p_dim + i];
                nf.x = sample_vx(sh_vx, fminf(0.9375f, fmaxf(0.0625f, px)), py, pz);
                nf.y = sample_vy(sh_vy, px, py, pz); nf.z = sample_vz(sh_vz, px, py, pz);
                sh_node[nxt][p_dim + i] = nf;
                sh_vnorm[i] = sqrtf(nf.x * nf.x + nf.y * nf.y + nf.z * nf.z);
            }
            __syncthreads();
            cur = nxt;

            if (tau == my_d_ticks - 1) {
                if (tid == 0) {
                    int rdy = (int)rdy_unit[k * b_unit + w_world], best_a = 0;
                    float best_v = sh_u_eff[n_mid];
                    for (int a = 1; a < a_dim; ++a) { float val = sh_u_eff[n_mid + a]; if (val > best_v) { best_v = val; best_a = a; } }
                    float r_env = (rdy && (best_a == tgt_unit[k * b_unit + w_world])) ? r_hit : r_miss;
                    sh_r_sum += r_env;
                    sh_delta = rdy ? (r_env - sh_r_bar) : 0.0f;
                    if (rdy) sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_env;
                }
                __syncthreads();
                float dl = sh_delta;
                if (dl != 0.0f && active) {
                    float vn_c = sh_vnorm[i], ew_flow = sh_p_ew[i] * (vn_c * rsqrtf(vn_c * vn_c + 1.0f)), p_ws = sh_p_ws[i];
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        float d_rew = dl * cy_r[r], exp_g = __expf(-(ew_flow * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        w_r[r] = w_r[r] * exp_g + p_ws * sgn * (1.0f - exp_g);
                    }
                }
            }
        }
    }
    if (active) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int b_idx = b_edge_base + r * n4 + tid;
            W_L[b_idx] = w_r[r]; ce_mat_L[b_idx] = make_float2(cx_r[r], cy_r[r]);
        }
        if (lane4 == 0) {
            int bt = b * n_tis + i; float4 nf = sh_node[cur][p_dim + i];
            g_u[bt] = sh_u[i]; g_h[bt] = nf.w; g_theta[bt] = sh_theta[i]; g_hbar[bt] = sh_hbar[i];
            g_p[bt] = sample_p(sh_p_grid, sh_px[i], sh_py[i], sh_pz[i]);
            g_vel_x[bt] = nf.x; g_vel_y[bt] = nf.y; g_vel_z[bt] = nf.z;
        }
    }
    if (tid < MAC_CELLS) {
        int bg = b * MAC_CELLS + tid;
        g_grid_p[bg] = sh_p_grid[tid]; g_grid_vx[bg] = (ix >= 1) ? sh_vx[tid] : 0.0f; g_grid_vy[bg] = sh_vy[tid]; g_grid_vz[bg] = sh_vz[tid];
    }
    if (tid == 0) { g_r_bar[b] = sh_r_bar; g_reward_sum[b] = sh_r_sum; }
}
"""
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"old_base.cu", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"))
    rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
    raw_bytes = None
    if rc == 0:
        sz = ctypes.c_size_t()
        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
    if not raw_bytes:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"old_base.cu", 0, None, None) == 0
        opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
        if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
            lsz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
            lbuf = ctypes.create_string_buffer(max(1, lsz.value))
            nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"Old base compile failed:\n{lbuf.value.decode('utf-8', errors='replace')}")
        sz = ctypes.c_size_t()
        assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
        buf = ctypes.create_string_buffer(sz.value)
        assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
        raw_bytes = buf.raw
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"old_mac_t4_base") == 0
    shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
    attrs = {"shared_bytes": int(shm.value), "local_spill_bytes": int(loc.value), "num_regs": int(regs.value)}
    _OLD_BASE_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


def run_old_baseline_benchmark(device: torch.device, n_mid: int = 192) -> dict[str, Any]:
    nvcuda, fn, attrs = _get_old_logic_t4_baseline_kernel(device)
    g0 = make_v2_init_center("A")
    g0[0] = math.log(72.0)
    g96 = g0[None, :].repeat(96, 1)
    seeds = dynamic_dev_seeds(0, 1, 4)
    stream_b = build_dynamic_dev_stream("mirror_s_long", seeds, split="dev", era_len=1200, device=device)

    b_size = 384
    batched_g = g96[:, None, :].expand(96, 4, g0.numel()).reshape(b_size, g0.numel()).contiguous()
    b_seeds = [6017 * 31 + w for _ in range(96) for w in range(4)]
    sb, pb = init_mac_v2_arm_batch(arm="A", raw_genomes=batched_g, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)

    n_tis = int(pb["n_tis"])
    n_src = int(pb["n_src"])
    u_len = int(pb["syn_nb_uT"].shape[0])
    old_u4_uT = torch.stack(
        [_to_s16_unit(pb["syn_ux_uT"]), _to_s16_unit(pb["syn_uy_uT"]), _to_s16_unit(pb["syn_uz_uT"]), pb["syn_nb_uT"].to(torch.int16)],
        dim=-1,
    ).reshape(u_len, 32, n_tis, 4)
    old_u4_uL = _pack_t_to_l(old_u4_uT).contiguous()
    old_k_hat_L = _pack_t_to_l(pb["k_syn_hat_T"]).contiguous()
    old_W_L = _pack_t_to_l(sb["W_T"]).contiguous()
    old_ce_mat_L = _pack_t_to_l(sb["ce_mat_T"]).contiguous()

    d_ticks_t = pb["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).contiguous()
    obs_c = stream_b.obs_unit.contiguous()
    tgt_c = stream_b.target_unit.to(torch.int32).contiguous()
    rdy_c = stream_b.ready_unit.to(torch.uint8).contiguous()
    stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    def _expand_n(v: torch.Tensor) -> torch.Tensor:
        return v[:, None].expand(b_size, n_tis).contiguous()

    lu_v = _expand_n(pb["lam_u_b"])
    lc_v = _expand_n(pb["lam_c_b"])
    le_v = _expand_n(pb["lam_e_b"])
    ew_v = _expand_n(pb["eta_w_b"])
    ws_v = _expand_n(pb["w_scale_b"])
    lhb_v = _expand_n(pb["lam_hb_b"])
    htgt_v = _expand_n(pb["h_target_b"])
    eth_v = _expand_n(pb["eta_th_b"])
    lth_v = _expand_n(pb["lam_th_b"])

    def _launch(ks: int, ke: int) -> None:
        c_args = [
            ctypes.c_int(ks), ctypes.c_int(ke), ctypes.c_int(b_size), ctypes.c_int(n_mid), ctypes.c_int(n_tis),
            ctypes.c_int(n_src), ctypes.c_int(16), ctypes.c_int(4), ctypes.c_void_p(d_ticks_t.data_ptr()),
            ctypes.c_float(float(stream_b.r_hit)), ctypes.c_float(float(stream_b.r_miss)),
            ctypes.c_void_p(obs_c.data_ptr()), ctypes.c_void_p(tgt_c.data_ptr()), ctypes.c_void_p(rdy_c.data_ptr()), ctypes.c_int(4),
            ctypes.c_void_p(pb["geom_id_b"].data_ptr()), ctypes.c_void_p(pb["pos_src_u"].data_ptr()),
            ctypes.c_void_p(old_u4_uL.data_ptr()), ctypes.c_void_p(old_k_hat_L.data_ptr()),
            ctypes.c_void_p(lu_v.data_ptr()), ctypes.c_void_p(lc_v.data_ptr()), ctypes.c_void_p(le_v.data_ptr()),
            ctypes.c_void_p(ew_v.data_ptr()), ctypes.c_void_p(ws_v.data_ptr()), ctypes.c_void_p(lhb_v.data_ptr()),
            ctypes.c_void_p(htgt_v.data_ptr()), ctypes.c_void_p(eth_v.data_ptr()), ctypes.c_void_p(lth_v.data_ptr()),
            ctypes.c_void_p(pb["lam_r_b"].data_ptr()), ctypes.c_void_p(pb["nu_b"].data_ptr()), ctypes.c_void_p(pb["gamma_p_b"].data_ptr()),
            ctypes.c_void_p(pb["c_s_b"].data_ptr()), ctypes.c_void_p(pb["mu_visc_b"].data_ptr()), ctypes.c_void_p(pb["mu_adv_b"].data_ptr()),
            ctypes.c_void_p(pb["c_in_b"].data_ptr()), ctypes.c_void_p(pb["c_alpha_b"].data_ptr()),
            ctypes.c_void_p(old_W_L.data_ptr()), ctypes.c_void_p(old_ce_mat_L.data_ptr()),
            ctypes.c_void_p(sb["u"].data_ptr()), ctypes.c_void_p(sb["h"].data_ptr()), ctypes.c_void_p(sb["theta"].data_ptr()),
            ctypes.c_void_p(sb["h_bar"].data_ptr()), ctypes.c_void_p(sb["p"].data_ptr()),
            ctypes.c_void_p(sb["vel_x"].data_ptr()), ctypes.c_void_p(sb["vel_y"].data_ptr()), ctypes.c_void_p(sb["vel_z"].data_ptr()),
            ctypes.c_void_p(sb["grid_p"].data_ptr()), ctypes.c_void_p(sb["grid_vx"].data_ptr()), ctypes.c_void_p(sb["grid_vy"].data_ptr()), ctypes.c_void_p(sb["grid_vz"].data_ptr()),
            ctypes.c_void_p(sb["r_bar"].data_ptr()), ctypes.c_void_p(sb["reward_sum"].data_ptr()),
        ]
        kp = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(fn, b_size, 1, 1, 800, 1, 1, 0, stream, kp, None)
        assert rc == 0, rc

    _launch(0, 10)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    # Run 600 trials and scale x6 if Windows TDR risk, or full 3600 on Linux
    if sys.platform != "win32":
        _launch(0, 3600)
        torch.cuda.synchronize(device)
        sec_3600 = time.perf_counter() - t0
    else:
        for ks in range(0, 3600, 90):
            _launch(ks, min(3600, ks + 90))
        torch.cuda.synchronize(device)
        sec_3600 = time.perf_counter() - t0
    return {"sec_d72_384": round(sec_3600, 3), "attrs": attrs}


# ---------------------------------------------------------------------------
# Preflight & Benchmark Gates
# ---------------------------------------------------------------------------

def benchmark_v2_throughput(device: torch.device, *, n_mid: int = 192, include_old_baseline: bool = False) -> dict[str, Any]:
    seeds = dynamic_dev_seeds(0, 1, 4)
    stream_b = build_dynamic_dev_stream("mirror_s_long", seeds, split="dev", era_len=1200, device=device)
    score_mask = build_late_score_mask(stream_b.total_ticks, stream_b.world_ref.era_bounds, device=device)
    b_size = 384
    b_seeds = [6017 * 31 + w for _ in range(96) for w in range(4)]

    out: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "arms": {}}
    rng = torch.Generator(device="cpu").manual_seed(777)
    for ak in ("A", "B", "C"):
        c0 = make_v2_init_center(ak)
        # Warmup
        _ = eval_v2_candidates(
            arm=ak, cand_vecs=c0[None, :].repeat(8, 1), birth_seeds_reps=[6017],
            stream_dev=stream_b, score_mask=score_mask, n_mid=n_mid, chunk_trials=1200, max_d_ticks=96, device=device,
        )
        torch.cuda.synchronize(device)

        # Uniform D=72, 96 cands x 4 worlds = 384 rollouts
        g_d72 = c0.clone()
        g_d72[0] = math.log(72.0)
        batched_72 = g_d72[None, None, :].expand(96, 4, c0.numel()).reshape(b_size, c0.numel()).contiguous()
        sb, pb = init_mac_v2_arm_batch(arm=ak, raw_genomes=batched_72, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        run_mac_v2_rollout_cuda(
            arm=ak, b_size=b_size, k_start=0, k_end=3600, plastic=True, omit_sensory=False,
            r_hit=stream_b.r_hit, r_miss=stream_b.r_miss, r_off=stream_b.r_off,
            obs_unit=stream_b.obs_unit, tgt_unit=stream_b.target_unit, rdy_unit=stream_b.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=1200,
        )
        torch.cuda.synchronize(device)
        sec_72 = time.perf_counter() - t0

        # Init-dist 96 cands x 4 worlds
        cands_i = c0[None, :] + 0.45 * torch.randn((96, c0.numel()), generator=rng, dtype=torch.float32)
        cands_i[0].copy_(c0)
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        _ = eval_v2_candidates(
            arm=ak, cand_vecs=cands_i, birth_seeds_reps=[6017], stream_dev=stream_b, score_mask=score_mask,
            n_mid=n_mid, chunk_trials=1200, max_d_ticks=96, device=device,
        )
        torch.cuda.synchronize(device)
        sec_init = time.perf_counter() - t2
        mticks_s = (b_size * 3600 * 72) / max(1e-6, sec_72) / 1e6
        out["arms"][ak] = {
            "d72_384_sec": round(sec_72, 3),
            "init96_384_sec": round(sec_init, 3),
            "rollout_Mticks_per_s": round(mticks_s, 3),
        }
        print(
            f"  [BENCH Arm {ak}] D=72 (384 rollouts): {sec_72:.3f}s ({mticks_s:.3f} M ticks/s) | init-dist (384): {sec_init:.3f}s",
            flush=True,
        )

    if include_old_baseline:
        old_b = run_old_baseline_benchmark(device, n_mid=n_mid)
        out["old_t4_baseline"] = old_b
        print(f"  [BENCH Old-Logic Baseline] D=72 (384 rollouts): {old_b['sec_d72_384']:.3f}s (regs={old_b['attrs']['num_regs']}, spill={old_b['attrs']['local_spill_bytes']}B)", flush=True)
        for ak in ("A", "B", "C"):
            sp = old_b["sec_d72_384"] / out["arms"][ak]["d72_384_sec"]
            out["arms"][ak]["speedup_vs_old_t4"] = round(sp, 3)
            print(f"    Arm {ak} speedup vs old T4 baseline: {sp:.2f}x", flush=True)
            if ak in ("A", "B") or ("4060 Ti" in out["gpu"]):
                assert sp >= 2.0, f"Arm {ak} speedup vs 4-field old baseline {sp:.2f}x < 2.00x!"

    if "4060 Ti" in out["gpu"]:
        for ak in ("A", "B", "C"):
            sp40 = 41.366 / out["arms"][ak]["d72_384_sec"]
            sp_init = 12.248 / out["arms"][ak]["init96_384_sec"]
            out["arms"][ak]["speedup_vs_v1_4060ti_d72"] = round(sp40, 3)
            out["arms"][ak]["speedup_vs_v1_4060ti_init"] = round(sp_init, 3)
            print(f"    Arm {ak} vs 4060 Ti V1: D=72 {sp40:.2f}x ({out['arms'][ak]['d72_384_sec']:.2f}s vs 41.366s) | init {sp_init:.2f}x", flush=True)
            assert sp40 >= 2.0, f"Arm {ak} 4060 Ti D=72 speedup {sp40:.2f}x < 2.00x!"
            assert sp_init >= 2.0, f"Arm {ak} 4060 Ti init speedup {sp_init:.2f}x < 2.00x!"

    return out


def preflight_verify(device: torch.device, n_mid: int = 192, *, run_bench: bool = True, include_old_baseline: bool = False) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"=== PREFLIGHT V2 (A/B/C ALL-IN-GENOME + DYE, GPU={torch.cuda.get_device_name(0)}) ===", flush=True)

    props = torch.cuda.get_device_properties(0)
    max_optin = int(props.shared_memory_per_block_optin)

    # 1. Compile all kernel variants & enforce 0B spill & opt-in smem limits
    attrs: dict[str, Any] = {}
    for ak in ("A", "B", "C"):
        am = int(ARM_SPECS[ak]["arm_mode"])
        for pl_k in (True, False):
            for dg_k in (False, True):
                for fr_k in (False, True):
                    if fr_k and (not pl_k or dg_k):
                        continue
                    tag = f"v2_{ak}_pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
                    _, _, ka = _get_v2_kernel(arm_mode=am, plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k, device=device)
                    assert ka["local_spill_bytes"] == 0, f"Spill in {tag}: {ka}"
                    assert ka["total_shared_bytes"] <= max_optin, f"Smem overflow in {tag}: {ka} > {max_optin}"
                    attrs[tag] = ka
                    if not dg_k and not fr_k and pl_k:
                        print(
                            f"  kernel {tag:18s}: regs={ka['num_regs']:2d}, shm={ka['shared_bytes']:5d}B (cap={max_optin}B), spill=0B, blks/SM={ka['active_blks_per_sm']}",
                            flush=True,
                        )

    # 2. Spectral butterfly & Step C+D (+ Arm C Dye) PyTorch & CUDA parity across wide parameter regimes
    dyn0 = dynamic_dev_seeds(0, 0, 4)
    s_par = build_dynamic_dev_stream("mirror_s_long", dyn0, split="dev", era_len=1200, device=device)
    b_par, k_par = 4, 8
    obs_par = s_par.obs_unit[:k_par, :b_par].contiguous()
    tgt_par = s_par.target_unit[:k_par, :b_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par, :b_par].contiguous()
    mask_par = torch.tensor([0, 0, 1, 1, 0, 1, 0, 1], dtype=torch.uint8, device=device)

    rng = torch.Generator(device="cpu").manual_seed(20261206)
    b_seeds = [101, 102, 103, 104]

    def _fill_test_genes(g: torch.Tensor, ak: str) -> torch.Tensor:
        r = g[None, :].repeat(b_par, 1)
        r[:, 0] = torch.tensor([math.log(5.0), math.log(12.0), math.log(7.0), math.log(19.0)], dtype=torch.float32)
        r[:, 11] = torch.tensor([_logit(0.05), _logit(0.95), _logit(0.50), _logit(0.15)], dtype=torch.float32)
        r[:, 13] = torch.tensor([_logit(0.05), _logit(0.25), _logit(0.60), _logit(0.15)], dtype=torch.float32)
        r[:, 14] = torch.tensor([_logit(0.04), _logit(0.12), _logit(0.35), _logit(0.08)], dtype=torch.float32)
        r[:, 15] = torch.tensor([math.log(0.12), math.log(5.0), math.log(0.85), math.log(250.0)], dtype=torch.float32)
        r[:, 16] = torch.tensor([math.log(0.002), math.log(0.05), math.log(1.2), math.log(20.0)], dtype=torch.float32)
        r[:, 17] = torch.tensor([math.log(0.05), math.log(0.35), math.log(0.02), math.log(0.6)], dtype=torch.float32)
        r[:, 18] = torch.tensor([math.log(0.5), math.log(3.0), math.log(1.2), math.log(6.0)], dtype=torch.float32)
        r[:, 19] = torch.tensor([2.5, 0.0, -1.8, 4.0], dtype=torch.float32)
        r[:, 20] = torch.tensor([math.log(0.3), math.log(2.5), math.log(0.8), math.log(5.0)], dtype=torch.float32)
        r[:, 21] = torch.tensor([math.log(0.2), math.log(1.5), math.log(3.0), math.log(0.5)], dtype=torch.float32)
        r[:, 22] = torch.tensor([_logit(0.05), _logit(0.95), _logit(0.50), _logit(0.80)], dtype=torch.float32)
        if ak == "B":
            r[:, 23] = torch.tensor([2.5, -3.5, 0.0, 5.0], dtype=torch.float32)
        elif ak == "C":
            r[:, 23] = torch.tensor([_logit(0.05), _logit(0.20), _logit(0.08), _logit(0.15)], dtype=torch.float32)
            r[:, 24] = torch.tensor([_logit(0.12), _logit(0.04), _logit(0.10), _logit(0.25)], dtype=torch.float32)
            r[:, 25] = torch.tensor([math.log(0.001), math.log(0.02), math.log(0.5), math.log(5.0)], dtype=torch.float32)
            r[:, 26] = torch.tensor([math.log(0.005), math.log(0.001), math.log(0.2), math.log(2.0)], dtype=torch.float32)
            r[:, 27] = torch.tensor([math.log(0.2), math.log(0.5), math.log(0.1), math.log(0.8)], dtype=torch.float32)
            r[:, 28] = torch.tensor([math.log(0.4), math.log(0.1), math.log(0.3), math.log(0.6)], dtype=torch.float32)
            r[:, 29] = torch.tensor([math.log(1.0), math.log(2.5), math.log(0.8), math.log(3.0)], dtype=torch.float32)
            r[:, 30] = torch.tensor([math.log(1.5), math.log(0.7), math.log(2.0), math.log(1.2)], dtype=torch.float32)
            r[:, 31] = torch.tensor([1.5, -1.2, 0.8, -2.0], dtype=torch.float32)
            r[:, 32] = torch.tensor([-1.5, 1.0, -0.4, 2.2], dtype=torch.float32)
            r[:, 33] = torch.tensor([-0.5, 0.7, 0.0, -1.0], dtype=torch.float32)
            r[:, 34] = torch.tensor([0.3, -0.25, 0.15, -0.4], dtype=torch.float32)
            r[:, 35] = torch.tensor([-0.3, 0.20, -0.10, 0.35], dtype=torch.float32)
        return r

    parity_out: dict[str, Any] = {}
    perm_out: dict[str, Any] = {}

    for ak in ("A", "B", "C"):
        raw_p = _fill_test_genes(make_v2_init_center(ak), ak)
        sb_cu, pb_cu = init_mac_v2_arm_batch(arm=ak, raw_genomes=raw_p, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        sb_pt, pb_pt = init_mac_v2_arm_batch(arm=ak, raw_genomes=raw_p, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        rr_cu = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
        rh_cu = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rr_pt, rh_pt = torch.zeros_like(rr_cu), torch.zeros_like(rh_cu)
        da_cu = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        da_pt = torch.zeros_like(da_cu)
        dw_cu = sb_cu["W_T"].abs().amax(dim=(1, 2)).contiguous()
        dw_pt = dw_cu.clone()

        for ks_c, ke_c in ((0, 4), (4, 8)):
            run_mac_v2_rollout_cuda(
                arm=ak, b_size=b_par, k_start=ks_c, k_end=ke_c, plastic=True, omit_sensory=False,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
                state_bufs=sb_cu, param_bufs=pb_cu, rec_rew=rr_cu, rec_ht=rh_cu, diag_acc=da_cu, diag_max_w=dw_cu, chunk_trials=4,
            )
            run_mac_v2_rollout_torch(
                arm=ak, b_size=b_par, k_start=ks_c, k_end=ke_c, plastic=True, omit_sensory=False,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
                state_bufs=sb_pt, param_bufs=pb_pt, rec_rew=rr_pt, rec_ht=rh_pt, diag_acc=da_pt, diag_max_w=dw_pt, quantize_u_s16=True,
            )

        sync_W_T_from_L(sb_cu, pb_cu)
        sync_W_T_from_L(sb_pt, pb_pt)
        s_hit = int((rh_cu ^ rh_pt).sum().item())
        s_w = float((sb_cu["W_T"] - sb_pt["W_T"]).abs().max().item())
        s_vel = max(float((sb_cu[vk] - sb_pt[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        s_gp = float((sb_cu["grid_p"] - sb_pt["grid_p"]).abs().max().item())
        s_gv = max(float((sb_cu[vk] - sb_pt[vk]).abs().max().item()) for vk in ("grid_vx", "grid_vy", "grid_vz"))
        s_gd = max(float((sb_cu[dk] - sb_pt[dk]).abs().max().item()) for dk in ("grid_dp", "grid_dm"))
        s_sc = float((sb_cu["score_sum"] - sb_pt["score_sum"]).abs().max().item())
        s_hb = float((sb_cu["h_bar"] - sb_pt["h_bar"]).abs().max().item())
        s_da = float((da_cu - da_pt).abs().max().item())
        s_dw = float((dw_cu - dw_pt).abs().max().item())
        assert s_hit == 0 and s_w < 5e-5 and s_vel < 5e-5 and s_gp < 5e-5 and s_gv < 5e-5 and s_gd < 5e-5 and s_sc < 1e-5 and s_hb < 1e-5 and s_da < 5e-4 and s_dw < 5e-5, (
            ak, s_hit, s_w, s_vel, s_gp, s_gv, s_gd, s_sc, s_hb, s_da, s_dw
        )
        # Verify dye non-negativity
        if ak == "C":
            min_dp = float(sb_cu["grid_dp"].min().item())
            min_dm = float(sb_cu["grid_dm"].min().item())
            assert min_dp >= -1e-6 and min_dm >= -1e-6, (min_dp, min_dm)
        parity_out[ak] = {"hit": s_hit, "w": s_w, "vel": s_vel, "gp": s_gp, "gv": s_gv, "gd": s_gd, "score_sum": s_sc}
        print(f"  parity Arm {ak}: hit={s_hit}, w={s_w:.2e}, vel={s_vel:.2e}, gp={s_gp:.2e}, gv={s_gv:.2e}, gd={s_gd:.2e}, score={s_sc:.2e} PASS", flush=True)

        # Dual (S+M) permutation equivariance == 0.0
        pp = torch.randperm(16, generator=rng).to(device)
        ap = torch.randperm(4, generator=rng).to(device)
        inv_ap = torch.argsort(ap)
        sb_a, pb_a = init_mac_v2_arm_batch(arm=ak, raw_genomes=raw_p, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        sb_b, pb_b = permute_mac_v2_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
        rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rh_b = torch.zeros_like(rh_a)
        run_mac_v2_rollout_cuda(
            arm=ak, b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
            state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8,
        )
        run_mac_v2_rollout_cuda(
            arm=ak, b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par].contiguous(), rdy_unit=rdy_par, score_mask=mask_par,
            shuffled_rewards=None, state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8,
        )
        sync_W_T_from_L(sb_a, pb_a)
        sync_W_T_from_L(sb_b, pb_b)
        tis_p = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)
        dp_hit = int((rh_a ^ rh_b).sum().item())
        dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
        dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "grid_dp", "grid_dm", "score_sum"))
        assert dp_hit == 0 and dp_w == 0.0 and dp_vel == 0.0 and dp_g == 0.0, (ak, dp_hit, dp_w, dp_vel, dp_g)
        perm_out[ak] = {"hit": dp_hit, "w": dp_w, "vel": dp_vel, "grid_score": dp_g}
        print(f"  dual_perm Arm {ak}: hit={dp_hit}, w={dp_w:.1e}, vel={dp_vel:.1e}, grid/dye/score={dp_g:.1e} PASS", flush=True)

    # 3. Exact nested reduction invariants: B(c_sgn=0)==A and C(zero dye weights)==A, plus asym 3D adv & frozen parity
    raw_a = _fill_test_genes(make_v2_init_center("A"), "A")
    raw_b0 = torch.cat([raw_a, torch.zeros((b_par, 1), dtype=torch.float32)], dim=-1)
    c0_c = make_v2_init_center("C")
    raw_c0 = torch.cat([raw_a, c0_c[None, 23:].repeat(b_par, 1)], dim=-1)
    # raw_c0 already has w_pl_dp=0, w_pl_dm=0, b_pl_dye=0, w_u_dp=0, w_u_dm=0 -> 2*sigmoid(0)=1, u_bias=0
    sb_ref, pb_ref = init_mac_v2_arm_batch(arm="A", raw_genomes=raw_a, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    run_mac_v2_rollout_cuda(
        arm="A", b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off, obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par,
        score_mask=mask_par, shuffled_rewards=None, state_bufs=sb_ref, param_bufs=pb_ref, chunk_trials=8,
    )
    sync_W_T_from_L(sb_ref, pb_ref)
    for tag_n, ak_t, g_t in (("B(c_sgn=0)==A", "B", raw_b0), ("C(zero_weights)==A", "C", raw_c0)):
        sb_t, pb_t = init_mac_v2_arm_batch(arm=ak_t, raw_genomes=g_t, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        run_mac_v2_rollout_cuda(
            arm=ak_t, b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off, obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par,
            score_mask=mask_par, shuffled_rewards=None, state_bufs=sb_t, param_bufs=pb_t, chunk_trials=8,
        )
        sync_W_T_from_L(sb_t, pb_t)
        d_w = float((sb_t["W_T"] - sb_ref["W_T"]).abs().max().item())
        d_r = float((sb_t["score_sum"] - sb_ref["score_sum"]).abs().max().item())
        assert d_w == 0.0 and d_r == 0.0, (tag_n, d_w, d_r)
        print(f"  nested invariant {tag_n}: W_T_diff={d_w:.1e}, score_diff={d_r:.1e} PASS", flush=True)

    # 4. Asymmetric random-3D-velocity advection + Arm C frozen_fluid CUDA vs PyTorch parity
    g_asym = torch.Generator(device="cpu").manual_seed(999111)
    raw_ac = _fill_test_genes(make_v2_init_center("C"), "C")[:2].clone()
    raw_ac[:, 0] = torch.tensor([math.log(5.0), math.log(7.0)], dtype=torch.float32)
    asym_p = torch.randn((2, 512), generator=g_asym, dtype=torch.float32).to(device)
    asym_vx = torch.randn((2, 512), generator=g_asym, dtype=torch.float32).to(device); asym_vx[:, :64] = 0.0
    asym_vy = torch.randn((2, 512), generator=g_asym, dtype=torch.float32).to(device)
    asym_vz = torch.randn((2, 512), generator=g_asym, dtype=torch.float32).to(device)
    asym_dp = torch.rand((2, 512), generator=g_asym, dtype=torch.float32).to(device)
    asym_dm = torch.rand((2, 512), generator=g_asym, dtype=torch.float32).to(device)

    for fr_mode in (False, True):
        sb_ac, pb_ac = init_mac_v2_arm_batch(arm="C", raw_genomes=raw_ac, birth_seeds=[201, 202], port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        sb_ap, pb_ap = init_mac_v2_arm_batch(arm="C", raw_genomes=raw_ac, birth_seeds=[201, 202], port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        for st in (sb_ac, sb_ap):
            st["grid_p"].copy_(asym_p); st["grid_vx"].copy_(asym_vx); st["grid_vy"].copy_(asym_vy); st["grid_vz"].copy_(asym_vz)
            st["grid_dp"].copy_(asym_dp); st["grid_dm"].copy_(asym_dm)
        run_mac_v2_rollout_cuda(
            arm="C", b_size=2, k_start=0, k_end=3, plastic=True, omit_sensory=False, frozen_fluid=fr_mode,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off, obs_unit=obs_par[:3, :2].contiguous(),
            tgt_unit=tgt_par[:3, :2].contiguous(), rdy_unit=rdy_par[:3, :2].contiguous(), score_mask=mask_par[:3],
            shuffled_rewards=None, state_bufs=sb_ac, param_bufs=pb_ac, chunk_trials=3,
        )
        run_mac_v2_rollout_torch(
            arm="C", b_size=2, k_start=0, k_end=3, plastic=True, omit_sensory=False, frozen_fluid=fr_mode,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off, obs_unit=obs_par[:3, :2].contiguous(),
            tgt_unit=tgt_par[:3, :2].contiguous(), rdy_unit=rdy_par[:3, :2].contiguous(), score_mask=mask_par[:3],
            shuffled_rewards=None, state_bufs=sb_ap, param_bufs=pb_ap, quantize_u_s16=True,
        )
        sync_W_T_from_L(sb_ac, pb_ac)
        sync_W_T_from_L(sb_ap, pb_ap)
        dw_f = float((sb_ac["W_T"] - sb_ap["W_T"]).abs().max().item())
        gd_f = max(float((sb_ac[dk] - sb_ap[dk]).abs().max().item()) for dk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "grid_dp", "grid_dm"))
        assert dw_f < 5e-5 and gd_f < 5e-5, (fr_mode, dw_f, gd_f)
        print(f"  asym3D+C frozen={int(fr_mode)} parity: W_T={dw_f:.2e}, grid/dye={gd_f:.2e} PASS", flush=True)

    bench_res = benchmark_v2_throughput(device, n_mid=n_mid, include_old_baseline=include_old_baseline) if run_bench else None
    return {"attrs": attrs, "parity": parity_out, "dual_perm": perm_out, "benchmark": bench_res}


# ---------------------------------------------------------------------------
# Candidate Evaluation & Speciated SHADE Training (Per-Era Late Mean Fitness)
# ---------------------------------------------------------------------------

def eval_v2_candidates(
    *,
    arm: str,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    device: torch.device,
) -> torch.Tensor:
    ak = normalize_arm_key(arm)
    dim = int(ARM_SPECS[ak]["dim"])
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_v2_genome(cand_vecs, ak)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(cand_vecs).all(dim=-1)
    for k, v in dec.items():
        if k != "d_ticks":
            fin_mask = fin_mask & torch.isfinite(v)
    valid_mask = fin_mask & (d_raw <= float(max_d_ticks))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores

    order_local = torch.argsort(d_cands[valid_idx], descending=True)
    sorted_idx = valid_idx[order_local]
    cand_sorted = cand_vecs[sorted_idx]

    w_per_cand = n_reps * n_dev
    max_cands_launch = max(1, 1024 // w_per_cand)
    k_total = int(stream_dev.total_ticks)
    mask_denom = max(1.0, float(score_mask.to(torch.float32).sum().item()))

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(v_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, dim).reshape(b_tot, dim).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        sb, pb = init_mac_v2_arm_batch(
            arm=ak, raw_genomes=batched_g, birth_seeds=b_seeds_flat,
            port_dim=int(stream_dev.port_dim), n_mid=n_mid, action_dim=int(stream_dev.action_dim), device=device,
        )
        run_mac_v2_rollout_cuda(
            arm=ak, b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
        )
        raw_ret = (sb["score_sum"] / mask_denom).detach().cpu().to(torch.float32)
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    return scores


def train_mac_v2_arm_shade(
    *,
    arm: str,
    world_tag: str,
    train_seed: int,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    era_len: int,
    device: torch.device,
    partial_out: Path | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    ak = normalize_arm_key(arm)
    spec = ARM_SPECS[ak]
    dim = int(spec["dim"])
    blocks = spec["blocks"]

    center_init = make_v2_init_center(ak)
    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = center_init[None, :] + 0.45 * torch.randn((n_pop, dim), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    phenos = v2_genome_to_phenotype_vec(pop, ak)

    val_stream = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = build_late_score_mask(val_stream.total_ticks, val_stream.world_ref.era_bounds, device=device)

    seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = build_dynamic_dev_stream(world_tag, seeds_0, split="dev", era_len=era_len, device=device)
    b_seeds_0 = [6_000 + int(train_seed) * 100]
    scores = eval_v2_candidates(
        arm=ak, cand_vecs=pop, birth_seeds_reps=b_seeds_0, stream_dev=stream_0, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
    )
    ema_scores = scores.clone()

    compat_thresh = 1.25 * math.sqrt(float(dim) / 20.0)
    species, compat_thresh = speciate_population_scaled(phenos, ema_scores, compat_thresh, min_sp=6, max_sp=12)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.50, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.70, dtype=torch.float32)
    mem_ptr = 0

    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []
    start_gen = 1

    if partial_out is not None and partial_out.is_file():
        st = torch.load(partial_out, map_location="cpu", weights_only=False)
        if st.get("arm") == ak and st.get("train_seed") == int(train_seed) and st.get("n_pop") == int(n_pop):
            pop = st["pop"].clone()
            phenos = v2_genome_to_phenotype_vec(pop, ak)
            ema_scores = st["ema_scores"].clone()
            p_scores = st["p_scores"].clone()
            species = st["species"]
            compat_thresh = float(st["compat_thresh"])
            archive = st["archive"]
            mem_f = st["mem_f"].clone()
            mem_cr = st["mem_cr"].clone()
            mem_ptr = int(st["mem_ptr"])
            hof = st["hof"]
            dev_trace = list(st["dev_trace"])
            species_counts = list(st["species_counts"])
            gen_times = list(st["gen_times"])
            rng.set_state(st["rng_state"])
            start_gen = int(st["last_gen"]) + 1
            print(f"\nResumed [{spec['name']} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== V2 SHADE [{spec['name']} | seed={train_seed}] (gens={evo_gens}, pop={n_pop}, D_dim={dim}, fitness=per_era_late25, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=blocks,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = build_dynamic_dev_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v2_candidates(
            arm=ak, cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g, score_mask=score_mask,
            n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = apply_shade_selection_step_scaled(
            pop=pop, offspring=offspring, phenos=phenos, ema_scores=ema_scores,
            p_scores=p_scores, o_scores=o_scores, f_used=f_used, cr_used=cr_used,
            archive=archive, mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
            compat_thresh=compat_thresh, hof=hof, gen_idx=gen_idx, rng=rng, arm=ak, min_sp=6, max_sp=12,
        )
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        g_best_idx = int(torch.argmax(p_scores).item())
        g_best_sc = float(p_scores[g_best_idx].item())

        if gen_idx % 10 == 0 or gen_idx == int(evo_gens):
            dev_trace.append(round(g_best_sc, 4))
            db = decode_v2_genome(pop[g_best_idx], ak)
            extra = ""
            if ak == "B":
                extra = f" | csgn={float(db['c_sgn'].item()):+.3f}"
            elif ak == "C":
                extra = f" | wpl=({float(db['w_pl_dp'].item()):+.2f},{float(db['w_pl_dm'].item()):+.2f}) wu=({float(db['w_u_dp'].item()):+.2f},{float(db['w_u_dm'].item()):+.2f})"
            print(
                f"  [{ak}-s{train_seed}] gen={gen_idx:2d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={int(db['d_ticks'].item()):2d} | ls={float(db['l_syn'].item()):.2f} "
                f"| bf={float(db['beta_flow_pl'].item()):.2f} | cs={float(db['c_s'].item()):.2f}{extra}",
                flush=True,
            )
        if partial_out is not None and (gen_idx % 20 == 0):
            partial_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = partial_out.with_suffix(".tmp")
            torch.save(
                {
                    "arm": ak, "train_seed": int(train_seed), "n_pop": int(n_pop), "last_gen": gen_idx,
                    "pop": pop, "ema_scores": ema_scores, "p_scores": p_scores, "species": species,
                    "compat_thresh": compat_thresh, "archive": archive, "mem_f": mem_f, "mem_cr": mem_cr,
                    "mem_ptr": mem_ptr, "hof": hof, "dev_trace": dev_trace, "species_counts": species_counts,
                    "gen_times": gen_times, "rng_state": rng.get_state(),
                },
                tmp_p,
            )
            os.replace(tmp_p, partial_out)

    cand_pool: list[torch.Tensor] = [pop[sp[0]] for sp in species[:8] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(g for _, g in hof[:8])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        if all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_v2_candidates(
        arm=ak, cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_v2_genome(selected, ak)
    t_end = time.perf_counter()

    if partial_out is not None and partial_out.is_file():
        partial_out.unlink()

    return selected, {
        "arm": ak,
        "arm_name": spec["name"],
        "train_seed": int(train_seed),
        "worker_gpu": torch.cuda.get_device_name(0),
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "init_best_dyn_dev": round(float(scores[best_idx_0].item()), 5),
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "selected_d_ticks": int(dec_sel["d_ticks"].item()),
        "species_count_range": [int(min(species_counts)), int(max(species_counts))],
        "archive_size": len(archive),
        "dyn_dev_trace": dev_trace,
    }


# ---------------------------------------------------------------------------
# Full Evaluation, Causal/Mechanism Ablations, and Flow/Dye Diagnostics
# ---------------------------------------------------------------------------

def eval_v2_arm_on_stream(
    *,
    arm: str,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    n_reps: int,
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    shuffled_rewards: torch.Tensor | None = None,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    ak = normalize_arm_key(arm)
    dim = int(ARM_SPECS[ak]["dim"])
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = build_late_score_mask(k_total, stream.world_ref.era_bounds, device=device)

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, dim).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]

    sb, pb = init_mac_v2_arm_batch(
        arm=ak, raw_genomes=g_batch, birth_seeds=b_seeds,
        port_dim=int(stream.port_dim), n_mid=n_mid, action_dim=int(stream.action_dim), device=device,
    )
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "grid_dp", "grid_dm"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v2_rollout_cuda(
        arm=ak, b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=False, frozen_fluid=frozen_fluid,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=score_mask, shuffled_rewards=shuffled_rewards, state_bufs=sb, param_bufs=pb,
        rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=chunk_trials,
    )

    rows = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    b0, b1, b2, b3 = stream.world_ref.era_bounds
    era_l = max(1, b1 - b0)
    tail300 = max(1, era_l // 4)
    tail100 = 100
    ht_f = rec_ht.float()
    per_world: list[dict[str, float]] = []
    for wi in range(n_eval):
        rep_idxs = [r * n_eval + wi for r in range(n_reps)]
        row_d = {m: float(np.mean([float(rows[ri][m]) for ri in rep_idxs])) for m in PROBE_METRICS}
        e2_late = float(ht_f[max(b2, b3 - tail100) : b3, rep_idxs].mean().item())
        l3_300 = float(
            np.mean(
                [
                    float(ht_f[max(b0, b1 - tail300) : b1, rep_idxs].mean().item()),
                    float(ht_f[max(b1, b2 - tail300) : b2, rep_idxs].mean().item()),
                    float(ht_f[max(b2, b3 - tail300) : b3, rep_idxs].mean().item()),
                ]
            )
        )
        l3_100 = float(np.mean([row_d["era0_late_acc"], row_d["era1_late_acc"], e2_late]))
        row_d["era2_late_acc"] = e2_late
        row_d["late3_mean_acc_300"] = l3_300
        row_d["late3_mean_acc_100"] = l3_100
        per_world.append(row_d)

    ready_per_world = max(1.0, float(stream.ready_unit.to(torch.float32).sum().item()) / float(n_eval))
    dead_motor = float(sb["dead_cnt"].mean().item()) / ready_per_world
    summary = {m: _summarize_vector([pw[m] for pw in per_world]) for m in (PROBE_METRICS + ("era2_late_acc", "late3_mean_acc_300", "late3_mean_acc_100"))}
    summary["dead_motor_frac"] = round(dead_motor, 5)
    return summary, per_world, rec_rew


def run_reward_offset_audit_v2(
    *,
    arm: str,
    genome: torch.Tensor,
    world_tag: str,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
) -> dict[str, Any]:
    s_00 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=0.00, era_len=1200, device=device)
    s_tax = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=-0.05, era_len=1200, device=device)
    s_p50 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=+0.50, era_len=1200, device=device)
    out: dict[str, Any] = {}
    for tag, strm in (("offset_0.00", s_00), ("offset_-0.05", s_tax), ("offset_+0.50", s_p50)):
        sm, _, _ = eval_v2_arm_on_stream(
            arm=arm, genome=genome, stream=strm, train_seed=train_seed,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=True,
        )
        out[tag] = {
            "late3_mean_acc_300": round(float(sm["late3_mean_acc_300"]["mean"]), 5),
            "commit_acc": round(float(sm["commit_acc"]["mean"]), 5),
            "dead_motor_frac": sm["dead_motor_frac"],
        }
    return out


def run_depth_and_flow_diagnosis_v2(
    *,
    arm: str,
    genome: torch.Tensor,
    val_stream_4: Any,
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, torch.Tensor]]:
    ak = normalize_arm_key(arm)
    dim = int(ARM_SPECS[ak]["dim"])
    b_size = int(val_stream_4.b_unit)
    seeds = list(val_stream_4.unit_seeds)
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_size, dim).contiguous()
    sb, pb = init_mac_v2_arm_batch(
        arm=ak, raw_genomes=g_batch, birth_seeds=seeds,
        port_dim=int(val_stream_4.port_dim), n_mid=n_mid, action_dim=int(val_stream_4.action_dim), device=device,
    )
    score_mask = build_late_score_mask(val_stream_4.total_ticks, val_stream_4.world_ref.era_bounds, device=device)
    sync_W_T_from_L(sb, pb)
    W_0 = sb["W_T"].clone()

    run_mac_v2_rollout_cuda(
        arm=ak, b_size=b_size, k_start=0, k_end=1200, plastic=True, omit_sensory=False,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    sync_W_T_from_L(sb, pb)
    W_1200 = sb["W_T"].clone()

    run_mac_v2_rollout_cuda(
        arm=ak, b_size=b_size, k_start=1200, k_end=2360, plastic=True, omit_sensory=False,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )

    h_s, v_s, vx_s, p_s, hb_s = [], [], [], [], []
    gp_s, gvx_s, gvy_s, gvz_s, gdp_s, gdm_s = [], [], [], [], [], []
    for k_t in range(2360, 2400):
        run_mac_v2_rollout_cuda(
            arm=ak, b_size=b_size, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False,
            r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
            obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=1,
        )
        h_s.append(sb["h"].clone())
        v_s.append(torch.sqrt(sb["vel_x"] ** 2 + sb["vel_y"] ** 2 + sb["vel_z"] ** 2))
        vx_s.append(sb["vel_x"].clone())
        p_s.append(sb["p"].clone())
        hb_s.append(sb["h_bar"].clone())
        gp_s.append(sb["grid_p"].reshape(b_size, 8, 8, 8).clone())
        gvx_s.append(sb["grid_vx"].reshape(b_size, 8, 8, 8).clone())
        gvy_s.append(sb["grid_vy"].reshape(b_size, 8, 8, 8).clone())
        gvz_s.append(sb["grid_vz"].reshape(b_size, 8, 8, 8).clone())
        gdp_s.append(sb["grid_dp"].reshape(b_size, 8, 8, 8).clone())
        gdm_s.append(sb["grid_dm"].reshape(b_size, 8, 8, 8).clone())

    sync_W_T_from_L(sb, pb)
    W_2400 = sb["W_T"].clone()
    th_2400 = sb["theta"].clone()

    h_avg = torch.stack(h_s, dim=0).mean(dim=0)
    v_avg = torch.stack(v_s, dim=0).mean(dim=0)
    vx_avg = torch.stack(vx_s, dim=0).mean(dim=0)
    p_avg = torch.stack(p_s, dim=0).mean(dim=0)
    hb_avg = torch.stack(hb_s, dim=0).mean(dim=0)

    gp_t = torch.stack(gp_s, dim=0)
    gvx_t = torch.stack(gvx_s, dim=0)
    gvy_t = torch.stack(gvy_s, dim=0)
    gvz_t = torch.stack(gvz_s, dim=0)
    gdp_t = torch.stack(gdp_s, dim=0)
    gdm_t = torch.stack(gdm_s, dim=0)

    run_mac_v2_rollout_cuda(
        arm=ak, b_size=b_size, k_start=2400, k_end=3600, plastic=True, omit_sensory=False,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    sync_W_T_from_L(sb, pb)
    W_3600 = sb["W_T"].clone()

    gid = pb["geom_id_b"].long()
    p_dim = int(val_stream_4.port_dim)
    pos_tis = pb["pos_src_u"][gid, p_dim:, :]
    pos_x = pos_tis[..., 0]
    is_mid = (torch.arange(n_mid + 4, device=device)[None, :] < n_mid).expand(b_size, -1)

    bins = [
        ("[0.0,0.2)", (pos_x < 0.2) & is_mid),
        ("[0.2,0.4)", (pos_x >= 0.2) & (pos_x < 0.4) & is_mid),
        ("[0.4,0.6)", (pos_x >= 0.4) & (pos_x < 0.6) & is_mid),
        ("[0.6,0.8)", (pos_x >= 0.6) & (pos_x < 0.8) & is_mid),
        ("[0.8,1.0)", (pos_x >= 0.8) & is_mid),
        ("motor(1.0)", ~is_mid),
    ]
    dW_e0 = (W_1200 - W_0).transpose(1, 2)
    dW_e1 = (W_2400 - W_1200).transpose(1, 2)
    dW_e2 = (W_3600 - W_2400).transpose(1, 2)
    W_t24 = W_2400.transpose(1, 2)

    out_bins: list[dict[str, Any]] = []
    for label, mask in bins:
        w_m = W_t24[mask]
        vn_m = float(v_avg[mask].mean().item())
        vx_m = float(vx_avg[mask].mean().item())
        out_bins.append(
            {
                "bin": label,
                "n_nodes": int(mask.sum().item()),
                "v_norm": round(vn_m, 5),
                "vx_align": round((vx_m / vn_m) if vn_m > 1e-8 else 0.0, 4),
                "p_mean": round(float(p_avg[mask].mean().item()), 5),
                "h_pos": round(float(h_avg[mask].mean().item()), 5),
                "h_bar": round(float(hb_avg[mask].mean().item()), 5),
                "W_mean": round(float(w_m.mean().item()), 4),
                "f_neg": round(float((w_m < 0.0).float().mean().item()), 4),
                "dW_E0_rms": round(float(dW_e0[mask].pow(2).mean().sqrt().item()), 5),
                "dW_E1_rms": round(float(dW_e1[mask].pow(2).mean().sqrt().item()), 5),
                "dW_E2_rms": round(float(dW_e2[mask].pow(2).mean().sqrt().item()), 5),
                "theta_rms_end": round(float(th_2400[mask].pow(2).mean().sqrt().item()), 4),
            }
        )

    gvx_pad = torch.cat([gvx_t, torch.zeros((40, b_size, 1, 8, 8), device=device)], dim=2)
    div_g = ((gvx_pad[:, :, 1:] - gvx_pad[:, :, :-1]) + (torch.roll(gvy_t, -1, 3) - gvy_t) + (torch.roll(gvz_t, -1, 4) - gvz_t)) * 8.0
    vx_mid = gvx_t[:, :, 3:5, :, :]
    p_mid = gp_t[:, :, 3:5, :, :]
    vx_rms_mid = max(1e-8, float(vx_mid.pow(2).mean().sqrt().item()))
    p_rms_mid = max(1e-8, float(p_mid.pow(2).mean().sqrt().item()))
    v_dir_norm = torch.sqrt(vx_mid**2 + gvy_t[:, :, 3:5]**2 + gvz_t[:, :, 3:5]**2).clamp_min(1e-8)
    ux_mid = vx_mid / v_dir_norm
    uy_mid = gvy_t[:, :, 3:5] / v_dir_norm
    uz_mid = gvz_t[:, :, 3:5] / v_dir_norm
    v_dir_trial_disp = float(torch.sqrt(ux_mid.std(dim=0)**2 + uy_mid.std(dim=0)**2 + uz_mid.std(dim=0)**2).mean().item())

    mac_diag: dict[str, Any] = {
        "grid_p_depth_x": [round(float(gp_t[:, :, ix_k].mean().item()), 4) for ix_k in range(8)],
        "grid_vx_face_x": [round(float(gvx_t[:, :, ix_k].mean().item()), 4) for ix_k in range(1, 8)],
        "div_rms": round(float(div_g.pow(2).mean().sqrt().item()), 5),
        "transverse_speed_mean": round(float(torch.sqrt(gvy_t**2 + gvz_t**2).mean().item()), 5),
        "mid_depth_vx_contrast": round(float(vx_mid.std(dim=(-2, -1)).mean().item()) / vx_rms_mid, 5),
        "mid_depth_p_contrast": round(float(p_mid.std(dim=(-2, -1)).mean().item()) / p_rms_mid, 5),
        "mid_vx_trial_std_norm": round(float(vx_mid.std(dim=0).mean().item()) / vx_rms_mid, 5),
        "mid_p_trial_std_norm": round(float(p_mid.std(dim=0).mean().item()) / p_rms_mid, 5),
        "mid_v_dir_trial_dispersion": round(v_dir_trial_disp, 5),
    }

    if ak == "C":
        dp_mid, dm_mid = gdp_t[:, :, 3:5], gdm_t[:, :, 3:5]
        dp_mot, dm_mot = gdp_t[:, :, 7:8], gdm_t[:, :, 7:8]
        mid_diff_c = ((dp_mid - dm_mid) / (dp_mid + dm_mid + 1e-6)).pow(2).mean().sqrt().item()
        mot_diff_c = ((dp_mot - dm_mot) / (dp_mot + dm_mot + 1e-6)).pow(2).mean().sqrt().item()
        mid_trial_s = (dp_mid - dm_mid).std(dim=0).mean().item() / max(1e-6, (dp_mid + dm_mid).mean().item())
        mot_trial_s = (dp_mot - dm_mot).std(dim=0).mean().item() / max(1e-6, (dp_mot + dm_mot).mean().item())

        # Compute actual m_dye and u_bias variance across the 40 sampled trials
        dec = decode_v2_genome(genome, "C")
        px, py, pz = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]
        m_list, ub_list = [], []
        for t_i in range(40):
            dpn_t = torch.clamp_min(_torch_sample_mac_center(gdp_t[t_i], px, py, pz, "p"), 0.0)
            dmn_t = torch.clamp_min(_torch_sample_mac_center(gdm_t[t_i], px, py, pz, "p"), 0.0)
            dpn_t = dpn_t / (dpn_t + 1.0)
            dmn_t = dmn_t / (dmn_t + 1.0)
            m_list.append(2.0 * torch.sigmoid(float(dec["w_pl_dp"]) * dpn_t + float(dec["w_pl_dm"]) * dmn_t + float(dec["b_pl_dye"])))
            ub_list.append(float(dec["w_u_dp"]) * dpn_t + float(dec["w_u_dm"]) * dmn_t)
        m_all = torch.stack(m_list, dim=0)
        ub_all = torch.stack(ub_list, dim=0)
        mac_diag.update(
            {
                "grid_dp_depth_x": [round(float(gdp_t[:, :, ix_k].mean().item()), 4) for ix_k in range(8)],
                "grid_dm_depth_x": [round(float(gdm_t[:, :, ix_k].mean().item()), 4) for ix_k in range(8)],
                "mid_dye_diff_contrast": round(float(mid_diff_c), 5),
                "motor_dye_diff_contrast": round(float(mot_diff_c), 5),
                "mid_dye_trial_std": round(float(mid_trial_s), 5),
                "motor_dye_trial_std": round(float(mot_trial_s), 5),
                "neuron_m_dye_mean": round(float(m_all.mean().item()), 5),
                "neuron_m_dye_trial_std": round(float(m_all.std(dim=0).mean().item()), 5),
                "neuron_m_dye_spatial_std": round(float(m_all.std(dim=-1).mean().item()), 5),
                "neuron_u_bias_trial_std": round(float(ub_all.std(dim=0).mean().item()), 5),
            }
        )

    steady_fields = {
        "grid_p": gp_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_vx": gvx_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_vy": gvy_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_vz": gvz_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_dp": gdp_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_dm": gdm_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
    }
    return out_bins, mac_diag, steady_fields


def evaluate_all_runs(
    *,
    runs_dir: Path,
    out_json: Path,
    n_mid: int = 192,
    chunk_trials: int = 1200,
    eval_reps: int = 4,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    world_tag = "mirror_s_long"
    eval_1200 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    val_stream_4 = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS[:4], split="dev", era_len=1200, device=device)
    bench_summary = benchmark_v2_throughput(device, n_mid=n_mid, include_old_baseline=False)

    arms_out: dict[str, Any] = {}
    agg_pw_1200: dict[str, dict[str, list[float]]] = {}
    agg_pw_2400: dict[str, dict[str, list[float]]] = {}
    eval_cache_path = runs_dir / "eval_cache.pt"
    eval_cache: dict[str, Any] = torch.load(eval_cache_path, map_location="cpu", weights_only=False) if eval_cache_path.is_file() else {}

    for ak in ("A", "B", "C"):
        arm_name = str(ARM_SPECS[ak]["name"])
        per_seed_res: dict[str, Any] = {}
        pw12_by_seed: list[list[dict[str, float]]] = []
        pw24_by_seed: list[list[dict[str, float]]] = []

        for s in (0, 1, 2):
            ck_path = runs_dir / f"{ak}_s{s}.pt"
            if not ck_path.is_file():
                raise FileNotFoundError(f"Missing trained checkpoint: {ck_path}")
            tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
            g_champ = tr_data["genome"].clone()
            tlog = tr_data["tlog"]

            ec_key = f"{ak}_s{s}_eval"
            if ec_key in eval_cache:
                s_res = eval_cache[ec_key]
            else:
                print(f"\n=== EVALUATING [{arm_name} | seed={s}] ===", flush=True)
                ev12, pw12, rew12 = eval_v2_arm_on_stream(
                    arm=ak, genome=g_champ, stream=eval_1200, train_seed=s,
                    n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
                )
                ev24, pw24, _ = eval_v2_arm_on_stream(
                    arm=ak, genome=g_champ, stream=eval_2400, train_seed=s,
                    n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
                )
                np12, _, _ = eval_v2_arm_on_stream(
                    arm=ak, genome=g_champ, stream=eval_1200, train_seed=s,
                    n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=False,
                )
                perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + s)
                t_perm = torch.randperm(eval_1200.total_ticks, generator=perm_gen).to(device)
                shuf_r = rew12[:, : 2 * int(eval_1200.b_unit)][t_perm].contiguous()
                shuf12, _, _ = eval_v2_arm_on_stream(
                    arm=ak, genome=g_champ, stream=eval_1200, train_seed=s,
                    n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=True, shuffled_rewards=shuf_r,
                )
                depth_bins, mac_diag, steady_fields = run_depth_and_flow_diagnosis_v2(
                    arm=ak, genome=g_champ, val_stream_4=val_stream_4, n_mid=n_mid, chunk_trials=chunk_trials, device=device,
                )
                # Mechanism knockouts on EVAL-1200 (n=20, reps=4 for crisp paired deltas)
                frz12, pw_frz12, _ = eval_v2_arm_on_stream(
                    arm=ak, genome=g_champ, stream=eval_1200, train_seed=s,
                    n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device,
                    plastic=True, frozen_fluid=True, frozen_fields=steady_fields,
                )
                mech_ab: dict[str, Any] = {
                    "frozen_fluid_1200": {
                        "summary": frz12,
                        "delta_vs_full": _paired_comparison(
                            [pw["late3_mean_acc_300"] for pw in pw_frz12],
                            [pw["late3_mean_acc_300"] for pw in pw12],
                        ),
                    }
                }
                if ak == "B":
                    g_z = g_champ.clone(); g_z[23] = 0.0
                    zc12, pw_zc12, _ = eval_v2_arm_on_stream(
                        arm="B", genome=g_z, stream=eval_1200, train_seed=s,
                        n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
                    )
                    mech_ab["zero_csgn_1200"] = {
                        "summary": zc12,
                        "delta_vs_full": _paired_comparison(
                            [pw["late3_mean_acc_300"] for pw in pw_zc12],
                            [pw["late3_mean_acc_300"] for pw in pw12],
                        ),
                    }
                elif ak == "C":
                    for ktag, idxs in (
                        ("zero_dye_all_1200", (31, 32, 33, 34, 35)),
                        ("zero_dye_pl_only_1200", (31, 32, 33)),
                        ("zero_dye_u_only_1200", (34, 35)),
                    ):
                        g_z = g_champ.clone()
                        for gi in idxs:
                            g_z[gi] = 0.0
                        zk12, pw_zk12, _ = eval_v2_arm_on_stream(
                            arm="C", genome=g_z, stream=eval_1200, train_seed=s,
                            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
                        )
                        mech_ab[ktag] = {
                            "summary": zk12,
                            "delta_vs_full": _paired_comparison(
                                [pw["late3_mean_acc_300"] for pw in pw_zk12],
                                [pw["late3_mean_acc_300"] for pw in pw12],
                            ),
                        }

                rew_audit = run_reward_offset_audit_v2(
                    arm=ak, genome=g_champ, world_tag=world_tag, train_seed=s, n_mid=n_mid, chunk_trials=chunk_trials, device=device,
                )
                s_res = {
                    "train_log": tlog,
                    "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
                    "decoded_genome": format_decoded_v2_genome(g_champ, ak),
                    "eval_1200": ev12,
                    "eval_2400": ev24,
                    "pw1200": pw12,
                    "pw2400": pw24,
                    "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12},
                    "mechanism_ablations_1200_reps4": mech_ab,
                    "reward_offset_audit": rew_audit,
                    "depth_profile_E1_val4": depth_bins,
                    "mac_flow_diag_E1_val4": mac_diag,
                }
                eval_cache[ec_key] = s_res
                tmp_ec = eval_cache_path.with_suffix(".tmp")
                torch.save(eval_cache, tmp_ec)
                os.replace(tmp_ec, eval_cache_path)

            print(
                f"  [{arm_name} s{s}] EVAL-1200 late3_300={s_res['eval_1200']['late3_mean_acc_300']['mean']:.4f} "
                f"commit={s_res['eval_1200']['commit_acc']['mean']:.4f} "
                f"(E0={s_res['eval_1200']['era0_late_acc']['mean']:.4f} E1={s_res['eval_1200']['era1_late_acc']['mean']:.4f} "
                f"E2={s_res['eval_1200']['era2_late_acc']['mean']:.4f} rev4={s_res['eval_1200']['revisit_first4_acc']['mean']:.4f}) "
                f"| EVAL-2400 late3_300={s_res['eval_2400']['late3_mean_acc_300']['mean']:.4f}",
                flush=True,
            )
            pw12_by_seed.append(s_res["pw1200"])
            pw24_by_seed.append(s_res["pw2400"])
            s_res_clean = {k: v for k, v in s_res.items() if k not in ("pw1200", "pw2400")}
            per_seed_res[str(s)] = s_res_clean

        n_w = len(pw12_by_seed[0])
        agg_pw_1200[ak] = {
            m: [float(np.mean([pw12_by_seed[si][wi][m] for si in range(3)])) for wi in range(n_w)]
            for m in ("overall_return", "commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc")
        }
        agg_pw_2400[ak] = {
            m: [float(np.mean([pw24_by_seed[si][wi][m] for si in range(3)])) for wi in range(n_w)]
            for m in ("overall_return", "commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc")
        }

        seed_stats_12 = {}
        seed_stats_24 = {}
        for m in ("commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc"):
            vals12 = [float(per_seed_res[str(si)]["eval_1200"][m]["mean"]) for si in (0, 1, 2)]
            vals24 = [float(per_seed_res[str(si)]["eval_2400"][m]["mean"]) for si in (0, 1, 2)]
            seed_stats_12[m] = {"per_seed": [round(v, 5) for v in vals12], "mean": round(float(np.mean(vals12)), 5), "std": round(float(np.std(vals12, ddof=1)), 5), "min": round(float(min(vals12)), 5)}
            seed_stats_24[m] = {"per_seed": [round(v, 5) for v in vals24], "mean": round(float(np.mean(vals24)), 5), "std": round(float(np.std(vals24, ddof=1)), 5), "min": round(float(min(vals24)), 5)}

        arms_out[ak] = {
            "arm_name": arm_name,
            "per_seed": per_seed_res,
            "seed_stats_1200": seed_stats_12,
            "seed_stats_2400": seed_stats_24,
            "world_agg_1200": {m: _summarize_vector(v) for m, v in agg_pw_1200[ak].items()},
            "world_agg_2400": {m: _summarize_vector(v) for m, v in agg_pw_2400[ak].items()},
        }

    # Head-to-head paired comparisons across A, B, C (world-averaged across 3 seeds)
    paired_abc: dict[str, Any] = {}
    for pair_key, a1, a2 in (("B_vs_A", "B", "A"), ("C_vs_A", "C", "A"), ("C_vs_B", "C", "B")):
        paired_abc[pair_key] = {
            "eval_1200": {m: _paired_comparison(agg_pw_1200[a1][m], agg_pw_1200[a2][m]) for m in agg_pw_1200[a1]},
            "eval_2400": {m: _paired_comparison(agg_pw_2400[a1][m], agg_pw_2400[a2][m]) for m in agg_pw_2400[a1]},
        }

    # Historical baselines comparison
    paired_vs_hist: dict[str, Any] = {}
    for ck_path, ref_names in (
        (BASELINE_CKPT_PATH, ("control_bneg", "hbar_only")),
        (GRAPH_NS_CKPT_PATH, ("ns_hbar_vhat",)),
        (MAC_V1_CKPT_PATH, ("mac_ns_hbar_vhat",)),
    ):
        if not ck_path.is_file():
            continue
        rck = torch.load(ck_path, map_location="cpu", weights_only=False)
        for rn in ref_names:
            ek = f"eval::{rn}"
            if ek not in rck:
                continue
            rpw12 = rck[ek]["pw1200"]
            rpw24 = rck[ek]["pw2400"]
            paired_vs_hist[rn] = {}
            for ak in ("A", "B", "C"):
                paired_vs_hist[rn][ak] = {
                    "eval_1200": {m: _paired_comparison(agg_pw_1200[ak][m], [float(x[m]) for x in rpw12]) for m in ("overall_return", "commit_acc", "era0_late_acc", "era1_late_acc", "revisit_first4_acc")},
                    "eval_2400": {m: _paired_comparison(agg_pw_2400[ak][m], [float(x[m]) for x in rpw24]) for m in ("overall_return", "commit_acc", "era0_late_acc", "era1_late_acc", "revisit_first4_acc")},
                }

    payload = {
        "config": {
            "world_tag": world_tag,
            "evo_gens": 80,
            "n_pop": 96,
            "n_dev": 4,
            "seeds": [0, 1, 2],
            "fitness": "per_era_late_25pct",
            "eval_gpu": torch.cuda.get_device_name(0),
        },
        "benchmark": bench_summary,
        "arms": arms_out,
        "paired_abc": paired_abc,
        "paired_vs_baselines": paired_vs_hist,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V2 A/B/C full results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--include-old-baseline", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-all", action="store_true")
    parser.add_argument("--arm", type=str, default="A")
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=80)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--ckpt-out", type=str, default=None)
    parser.add_argument("--partial-out", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "abc_v2_runs"))
    parser.add_argument("--out-json", type=str, default=str(DATA_DIR / "ns_mac_v2_abc_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"

    if args.preflight_only:
        preflight_verify(device, n_mid=args.n_mid, run_bench=True, include_old_baseline=args.include_old_baseline)
        print("V2 preflight passed cleanly.", flush=True)
        return

    if args.bench_only:
        benchmark_v2_throughput(device, n_mid=args.n_mid, include_old_baseline=args.include_old_baseline)
        return

    if args.train:
        ak = normalize_arm_key(args.arm)
        runs_dir = Path(args.runs_dir)
        ckpt_path = Path(args.ckpt_out) if args.ckpt_out else (runs_dir / f"{ak}_s{args.train_seed}.pt")
        partial_path = Path(args.partial_out) if args.partial_out else (runs_dir / f"{ak}_s{args.train_seed}_partial.pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if ckpt_path.is_file():
            print(f"Checkpoint already exists: {ckpt_path}", flush=True)
            return
        g_champ, tlog = train_mac_v2_arm_shade(
            arm=ak, world_tag="mirror_s_long", train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev, n_mid=args.n_mid,
            chunk_trials=1200, max_d_ticks=96, era_len=args.era_len, device=device, partial_out=partial_path,
        )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save({"arm": ak, "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog}, tmp_c)
        os.replace(tmp_c, ckpt_path)
        print(f"Saved trained checkpoint to {ckpt_path}", flush=True)
        return

    if args.eval_all:
        evaluate_all_runs(
            runs_dir=Path(args.runs_dir), out_json=Path(args.out_json),
            n_mid=args.n_mid, chunk_trials=1200, eval_reps=args.eval_reps, device=device,
        )
        return

    raise SystemExit("Specify one of --preflight-only, --bench-only, --train, or --eval-all")


if __name__ == "__main__":
    main()
