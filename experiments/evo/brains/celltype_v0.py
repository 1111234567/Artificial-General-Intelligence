"""Celltype Graph V0 (06-celltype-graph): 425D 5-Cell-Type Developmental Genome, 3D Organ-Zone World Streams, Pure-FP32 Reference Rollout & Meta4i-v3 GA Driver.

Strict architecture (zero unapproved patches: no theta, h_target, h_bar, e_rms, bistable bifurcation,
dual baseline, or forced 4% species floor):
  - Genome (`V10B_DIM = 425`, 7 modular blocks):
      Block 0 [0:12]    (12D): d_ticks, bg6 (sigma_w0, a_act, lam_u_logit, eta_w, lam_e_tick, lam_w),
                               lam_r, kappa_delta, beta_glob, gamma_d, temp_wta.
      Block 1 [12:56]   (44D): 4 x 11D 3D Gaussian nuclei (mu_xyz, log_sigma, log_w_mix, nuc6[6]),
                               canonicalized by ascending mu_x with synchronized W1_cell[:, 1:5] permutation.
      Block 2 [56:157] (101D): g_cell (6->6(tanh)->3(tanh), 63D) + W_node (6x3, 18D) + W_type (5x3, 15D) + b_type (5D).
      Blocks 3..6 [157:425] (4 x 67D = 268D): 4 parallel wiring branches f_wire (10->5(tanh)->2).
  - Dynamic-N_mid 3D Development (`n_mid` arbitrary, e.g. 192 / 384 / 768 / 1152):
      Fixed receiver in-degree `K_IN = 12` chosen from `K_CAND = 32` nearest neighbors;
      0 self-loops, 0 S->M shortcuts, M->I efference copy allowed, deterministic <=64 resample for s_out_min >= 1;
      5 cell types: Drive(0), Mul(1), Gate(2), Inhib(3, non-negative W), Mod(4, adult-frozen W & W_mod_in).
  - 4-Line Forward Dynamics + 1-Line Outer-Step-Decoupled Trace + 3 Readouts (`ro4_direct`, `ro2_sign`, `ro4_wta`)
    + Reward-Modulated `Mod`-Cell Credit Assignment (r_bar initialized to r_off for exact tax_neg005 shift invariance).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

_CAND_ROOT = Path(__file__).resolve().parents[3]
if str(_CAND_ROOT) not in sys.path:
    sys.path.insert(0, str(_CAND_ROOT))
from experiments.evo.io_utils import _resolve_repo_root  # noqa: E402

REPO_ROOT: Path = _resolve_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR: Path = REPO_ROOT / "data" / "celltype-graph"

from experiments.continual_benchmark import stats as cstats  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_ioflow as v6  # noqa: E402
from experiments.genomic_agent import mac_ns_v7_pure as v7  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402

# ---------------------------------------------------------------------------
# Exported Architecture Constants, Cell Types, Readouts, Ablations & 12 Arms
# ---------------------------------------------------------------------------

P_DIM: int = 16
K_IN: int = 12
K_CAND: int = 32
DEFAULT_N_MID: int = 768
MAX_D_TICKS: int = 48

N_NUCLEI: int = 4
NUC_DIM: int = 11
N_ZONES: int = 1 + N_NUCLEI  # 5 (bg + 4 nuclei)
Z_CELL_DIM: int = 3
CELL_IN_DIM: int = N_ZONES + 1  # 6 (pi_5 + xi_1)
CELL_HID_DIM: int = 6
CELL_MLP_DIM: int = CELL_IN_DIM * CELL_HID_DIM + CELL_HID_DIM + CELL_HID_DIM * Z_CELL_DIM + Z_CELL_DIM  # 63
W_NODE_DIM: int = 6 * Z_CELL_DIM  # 18
W_TYPE_DIM: int = 5 * Z_CELL_DIM + 5  # 20

N_BRANCHES: int = 4
WIRE_IN_DIM: int = 2 * Z_CELL_DIM + 4  # 10 (z_i[3], z_j[3], u_{i->j}[3], d_tilde[1])
WIRE_HID_DIM: int = 5
WIRE_OUT_DIM: int = 2  # (delta_a, delta_mu)
WIRE_BR_DIM: int = WIRE_IN_DIM * WIRE_HID_DIM + WIRE_HID_DIM + WIRE_HID_DIM * WIRE_OUT_DIM + WIRE_OUT_DIM  # 67

OFF_BASE: int = 0
OFF_NUC: int = 12
OFF_CELL: int = 56
OFF_WNODE: int = 119
OFF_WTYPE: int = 137
OFF_WIRE: int = 157
V10B_DIM: int = 425

assert OFF_NUC == OFF_BASE + 12
assert OFF_CELL == OFF_NUC + N_NUCLEI * NUC_DIM
assert OFF_WNODE == OFF_CELL + CELL_MLP_DIM
assert OFF_WTYPE == OFF_WNODE + W_NODE_DIM
assert OFF_WIRE == OFF_WTYPE + W_TYPE_DIM
assert V10B_DIM == OFF_WIRE + N_BRANCHES * WIRE_BR_DIM

V10B_BLOCKS: tuple[slice, ...] = (
    slice(0, 12),      # Block 0: base scalar + bg6 (12D)
    slice(12, 56),     # Block 1: 4 x 11D Gaussian nuclei (44D)
    slice(56, 157),    # Block 2: g_cell (63D) + W_node (18D) + W_type/b_type (20D)
    slice(157, 224),   # Block 3: wire branch 0 (67D)
    slice(224, 291),   # Block 4: wire branch 1 (67D)
    slice(291, 358),   # Block 5: wire branch 2 (67D)
    slice(358, 425),   # Block 6: wire branch 3 (67D)
)
V10B_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2)
V10B_WHOLE_BLOCKS: tuple[int, ...] = (2, 3, 4, 5, 6)
V10B_BG6_IDX: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

TYPE_DRIVE: int = 0
TYPE_MUL: int = 1
TYPE_GATE: int = 2
TYPE_INHIB: int = 3
TYPE_MOD: int = 4
N_CELL_TYPES: int = 5
CELL_TYPE_NAMES: tuple[str, ...] = ("drive", "mul", "gate", "inhib", "mod")

READOUT_MAP: dict[str, int] = {
    "ro4_direct": 0,
    "ro2_sign": 1,
    "ro4_wta": 2,
}
READOUT_NAMES: tuple[str, ...] = ("ro4_direct", "ro2_sign", "ro4_wta")

PHASE_CUE1: int = int(v7.PHASE_CUE1)   # 0
PHASE_DIST: int = int(v7.PHASE_DIST)   # 1
PHASE_CUE2: int = int(v7.PHASE_CUE2)   # 2
PHASE_READY: int = int(v7.PHASE_READY)  # 3
PHASE_CTX: int = int(v9_ga.PHASE_CTX)  # 4

# Ablation & runtime bitmask shared 1:1 with `celltype_v0_kernel.py`
ABL_NO_PLAST: int = 1 << 0
ABL_OMIT_SENSORY: int = 1 << 1
ABL_OMIT_CTX: int = 1 << 2
ABL_OMIT_CUE1: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_MUL: int = 1 << 5
ABL_GATE: int = 1 << 6
ABL_INHIB: int = 1 << 7
ABL_MOD: int = 1 << 8
ABL_PAIRED_HALVES: int = 1 << 9
ABL_HOLD_INPUT: int = 1 << 10

ALL_PORT_MODES: tuple[str, ...] = ("typed", "full_perm")
ALL_WORLDS: tuple[str, ...] = ("ep3_a4", "mirror_a4", "mirror_b4")
ALL_INPUT_MODES: tuple[str, ...] = ("pulse", "clamped")

# 12 standard G4 arms -> (cell_mode, readout, port_mode, allowed_types)
ARM_SPECS: dict[str, tuple[str, str, str, tuple[int, ...]]] = {
    # Group A (typed 3D organ zones, 3 readouts x {drive_only, 5type})
    "a1_drive_ro4": ("drive_only", "ro4_direct", "typed", (TYPE_DRIVE,)),
    "a2_5type_ro4": ("5type", "ro4_direct", "typed", (TYPE_DRIVE, TYPE_MUL, TYPE_GATE, TYPE_INHIB, TYPE_MOD)),
    "a3_drive_ro2": ("drive_only", "ro2_sign", "typed", (TYPE_DRIVE,)),
    "a4_5type_ro2": ("5type", "ro2_sign", "typed", (TYPE_DRIVE, TYPE_MUL, TYPE_GATE, TYPE_INHIB, TYPE_MOD)),
    "a5_drive_wta": ("drive_only", "ro4_wta", "typed", (TYPE_DRIVE,)),
    "a6_5type_wta": ("5type", "ro4_wta", "typed", (TYPE_DRIVE, TYPE_MUL, TYPE_GATE, TYPE_INHIB, TYPE_MOD)),
    # Group B (typed, ro4_direct, single non-Drive cell type causal addition)
    "b1_inhib_ro4": ("drive+inhib", "ro4_direct", "typed", (TYPE_DRIVE, TYPE_INHIB)),
    "b2_gate_ro4": ("drive+gate", "ro4_direct", "typed", (TYPE_DRIVE, TYPE_GATE)),
    "b3_mul_ro4": ("drive+mul", "ro4_direct", "typed", (TYPE_DRIVE, TYPE_MUL)),
    "b4_mod_ro4": ("drive+mod", "ro4_direct", "typed", (TYPE_DRIVE, TYPE_MOD)),
    # Group C (full 16-port random permutation)
    "c1_5type_ro4_perm": ("5type", "ro4_direct", "full_perm", (TYPE_DRIVE, TYPE_MUL, TYPE_GATE, TYPE_INHIB, TYPE_MOD)),
    "c2_5type_wta_perm": ("5type", "ro4_wta", "full_perm", (TYPE_DRIVE, TYPE_MUL, TYPE_GATE, TYPE_INHIB, TYPE_MOD)),
}
ALL_V10B_ARMS: tuple[str, ...] = tuple(ARM_SPECS.keys())

EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(int(s) for s in v7.EVAL_WORLD_SEEDS)
VAL_DEV_SEEDS: tuple[int, ...] = tuple(int(s) for s in v7.VAL_DEV_SEEDS)
dynamic_dev_seeds = v7.dynamic_dev_seeds

_V10B_SEED_CACHE: OrderedDict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V10B_SEED_CACHE: int = 128


def parse_v10b_arm(name: str) -> tuple[str, str, str, tuple[int, ...]]:
    """Parse standard V10-B arm name into `(cell_mode, readout, port_mode, allowed_types)`."""
    key = str(name).strip().lower()
    if key not in ARM_SPECS:
        raise ValueError(f"Unknown V10-B arm {name!r}; expected one of {ALL_V10B_ARMS}")
    return ARM_SPECS[key]


def normalize_readout(readout: str | int) -> tuple[str, int, int]:
    """Normalize readout spec into `(readout_name, readout_mode_id, a_ports)`."""
    if isinstance(readout, int):
        if readout not in (0, 1, 2):
            raise ValueError(f"Unknown readout_mode={readout}; expected 0, 1, or 2")
        name = READOUT_NAMES[readout]
        return name, readout, (2 if readout == 1 else 4)
    key = str(readout).strip().lower()
    if key not in READOUT_MAP:
        raise ValueError(f"Unknown readout {readout!r}; expected one of {tuple(READOUT_MAP.keys())}")
    rid = READOUT_MAP[key]
    return key, rid, (2 if rid == 1 else 4)


def pack_ablate_flags(
    *,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_inhib: bool = False,
    ablate_mod: bool = False,
    paired_halves: bool = False,
    input_mode: str = "pulse",
) -> int:
    """Pack boolean rollout/ablation flags into the 11-bit mask shared with `celltype_v0_kernel`."""
    im = str(input_mode).strip().lower()
    if im == "hold":
        im = "clamped"
    if im not in ALL_INPUT_MODES:
        raise ValueError(f"Unknown input_mode={input_mode!r}; expected one of {ALL_INPUT_MODES} (or 'hold')")
    flags = 0
    if not plastic:
        flags |= ABL_NO_PLAST
    if omit_sensory:
        flags |= ABL_OMIT_SENSORY
    if omit_ctx:
        flags |= ABL_OMIT_CTX
    if omit_cue1:
        flags |= ABL_OMIT_CUE1
    if freeze_mid_plast:
        flags |= ABL_FREEZE_MID_PLAST
    if ablate_mul:
        flags |= ABL_MUL
    if ablate_gate:
        flags |= ABL_GATE
    if ablate_inhib:
        flags |= ABL_INHIB
    if ablate_mod:
        flags |= ABL_MOD
    if paired_halves:
        flags |= ABL_PAIRED_HALVES
    if im == "clamped":
        flags |= ABL_HOLD_INPUT
    return flags


def enforce_pure_fp32() -> None:
    """Disable TF32 globally to enforce strict IEEE-754 FP32 arithmetic."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# 425D Genome Canonicalization, Initialization, Bounds & Decoding
# ---------------------------------------------------------------------------

def _logit(p: float) -> float:
    pc = min(0.999999, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def canonicalize_nuclei_by_x(raw_g: torch.Tensor) -> torch.Tensor:
    """Sort the 4 Gaussian nuclei by ascending `mu_x` and permute `W1_cell[:, 1:5]` identically (0.0 drift)."""
    if int(raw_g.shape[-1]) != V10B_DIM:
        raise ValueError(f"Expected 425D V10-B genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0).clone() if squeeze_out else raw_g.clone()
    b_size = int(g.shape[0])

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, N_NUCLEI, NUC_DIM)
    order = torch.argsort(nucs[:, :, 0], dim=1, stable=True)  # (B, 4)
    idx_nuc = order[:, :, None].expand(b_size, N_NUCLEI, NUC_DIM)
    g[:, OFF_NUC:OFF_CELL] = torch.gather(nucs, 1, idx_nuc).reshape(b_size, N_NUCLEI * NUC_DIM)

    # W1_cell is stored at [OFF_CELL : OFF_CELL + 36] with shape (B, 6_out, 6_in), cols = [bg, nuc0..3, xi]
    w1_end = OFF_CELL + CELL_HID_DIM * CELL_IN_DIM
    w1 = g[:, OFF_CELL:w1_end].reshape(b_size, CELL_HID_DIM, CELL_IN_DIM)
    idx_col = order[:, None, :].expand(b_size, CELL_HID_DIM, N_NUCLEI)
    w1_sorted = w1.clone()
    w1_sorted[:, :, 1 : 1 + N_NUCLEI] = torch.gather(w1[:, :, 1 : 1 + N_NUCLEI], 2, idx_col)
    g[:, OFF_CELL:w1_end] = w1_sorted.reshape(b_size, CELL_HID_DIM * CELL_IN_DIM)
    return g[0] if squeeze_out else g


def init_v10b_genome() -> torch.Tensor:
    """Neutral canonical 425D V10-B genome (`lam_u=0.5`, `beta_glob=1.0`, `W_node=0`, `b_type=[0.8,0,0,0,0]`, near-zero wire tail)."""
    g = torch.zeros((V10B_DIM,), dtype=torch.float32)
    # Block 0 [0..11]
    g[0] = math.log(12.0)         # d_ticks = 12
    g[1] = math.log(1.0)          # sigma_w0 = 1.0 (std = 1/sqrt(12) per synapse)
    g[2] = math.log(1.0)          # a_act = 1.0
    g[3] = 0.0                    # lam_u raw = 0.0 -> sigmoid(0.0) = 0.5
    g[4] = math.log(0.05)         # eta_w = 0.05
    g[5] = _logit(0.25)           # lam_e_tick = 0.25
    g[6] = _logit(0.01)           # lam_w = 0.01
    g[7] = _logit(0.08)           # lam_r = 0.08
    g[8] = math.log(1.0)          # kappa_delta = 1.0
    g[9] = 1.0                    # beta_glob = 1.0
    g[10] = 0.0                   # gamma_d = 1.0
    g[11] = math.log(0.5)         # temp_wta = 0.5

    # Block 1 [12..55]: 4 ordered Gaussian nuclei spaced along x
    bg6 = g[1:7].clone()
    mu_xs = (_logit(0.2), _logit(0.4), _logit(0.6), _logit(0.8))
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        g[off + 0] = mu_xs[k]
        g[off + 1] = 0.0
        g[off + 2] = 0.0
        g[off + 3] = math.log(0.20)
        g[off + 4] = 0.0
        g[off + 5 : off + 11] = bg6

    # Block 2 [56..156]: g_cell = 0, W_node = 0, W_type = 0, b_type = [0.8, 0, 0, 0, 0]
    g[OFF_WTYPE + 5 * Z_CELL_DIM] = 0.8
    # Blocks 3..6 [157..424]: f_wire output layers = 0.0
    return canonicalize_nuclei_by_x(g)


def make_v10b_zero_degenerate_genome(base_g: torch.Tensor | None = None) -> torch.Tensor:
    """Build exact zero-degenerate 425D genome -> pure Euclidean 12-NN, zero-mean Gaussian weights, 100% Drive."""
    g = init_v10b_genome() if base_g is None else canonicalize_nuclei_by_x(base_g.to(dtype=torch.float32).clone())
    bg6 = g[1:7].clone()
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        g[off + 5 : off + 11] = bg6
    g[10] = 0.0  # gamma_d = 1.0 > 0
    g[OFF_WNODE:OFF_WTYPE] = 0.0  # W_node = 0
    g[OFF_WTYPE : OFF_WTYPE + 5 * Z_CELL_DIM] = 0.0  # W_type = 0
    g[OFF_WTYPE + 5 * Z_CELL_DIM : OFF_WIRE] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    # Zero f_wire output layers (W2, b2) across all 4 branches -> exact delta_a == 0, delta_mu == 0
    for m in range(N_BRANCHES):
        bm = OFF_WIRE + m * WIRE_BR_DIM
        g[bm + 55 : bm + 67] = 0.0
    return canonicalize_nuclei_by_x(g)


def make_wide_v10b_bounds() -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-prior wide multi-scale LHS scatter bounds for 425D V10-B genomes (unconstrained after gen 0)."""
    low = torch.zeros((V10B_DIM,), dtype=torch.float32)
    high = torch.zeros((V10B_DIM,), dtype=torch.float32)

    # Block 0 [0..11]
    low[0], high[0] = math.log(2.0), math.log(float(MAX_D_TICKS))  # d_ticks in [2, 48]
    low[1], high[1] = -2.0, 2.0        # sigma_w0 in [0.135, 7.39]
    low[2], high[2] = -2.5, 2.5        # a_act in [0.082, 12.18]
    low[3], high[3] = -3.0, 3.0        # lam_u_logit in [-3, 3] (center 0.0 -> 0.5)
    low[4], high[4] = -5.5, 1.5        # eta_w in [0.0041, 4.48]
    low[5], high[5] = -4.0, 4.0        # lam_e_tick in [0.018, 0.982]
    low[6], high[6] = -7.0, 1.0        # lam_w in [0.0009, 0.731]
    low[7], high[7] = -4.5, 1.0        # lam_r in [0.011, 0.731]
    low[8], high[8] = -2.0, 2.5        # kappa_delta in [0.135, 12.18]
    low[9], high[9] = -2.0, 3.0        # beta_glob in [-2.0, 3.0]
    low[10], high[10] = -1.0, 1.5      # gamma_d in [0.368, 4.48]
    low[11], high[11] = -3.5, 1.5      # temp_wta in [0.030, 4.48]

    # Block 1 [12..55]: 4 x 11D Gaussian nuclei
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        low[off : off + 3], high[off : off + 3] = -2.5, 2.5
        low[off + 3], high[off + 3] = -2.8, -0.5
        low[off + 4], high[off + 4] = -2.5, 2.0
        low[off + 5 : off + 11] = low[1:7]
        high[off + 5 : off + 11] = high[1:7]

    # Block 2 [56..156]: g_cell (63D) + W_node (18D) + W_type (15D) + b_type (5D)
    p = OFF_CELL
    low[p : p + 36], high[p : p + 36] = -1.5, 1.5      # cell_w1 (6x6)
    p += 36
    low[p : p + 6], high[p : p + 6] = -0.75, 0.75      # cell_b1 (6)
    p += 6
    low[p : p + 18], high[p : p + 18] = -1.5, 1.5      # cell_w2 (3x6)
    p += 18
    low[p : p + 3], high[p : p + 3] = -0.75, 0.75      # cell_b2 (3)
    p += 3
    assert p == OFF_WNODE
    low[OFF_WNODE:OFF_WTYPE], high[OFF_WNODE:OFF_WTYPE] = -0.6, 0.6  # W_node (6x3)
    low[OFF_WTYPE : OFF_WTYPE + 15], high[OFF_WTYPE : OFF_WTYPE + 15] = -1.5, 1.5  # W_type (5x3)
    # b_type: Drive centered around +0.8, other 4 types centered around 0.0
    bt_off = OFF_WTYPE + 15
    low[bt_off], high[bt_off] = -0.2, 1.8
    low[bt_off + 1 : bt_off + 5], high[bt_off + 1 : bt_off + 5] = -1.0, 1.0

    # Blocks 3..6 [157..424]: 4 x 67D parallel wiring branches
    for m in range(N_BRANCHES):
        bm = OFF_WIRE + m * WIRE_BR_DIM
        low[bm : bm + 50], high[bm : bm + 50] = -1.2, 1.2       # W1 (5x10)
        low[bm + 50 : bm + 55], high[bm + 50 : bm + 55] = -0.6, 0.6  # b1 (5)
        low[bm + 55 : bm + 60], high[bm + 55 : bm + 60] = -0.6, 0.6  # W2_a (5)
        low[bm + 60 : bm + 65], high[bm + 60 : bm + 65] = -0.3, 0.3  # W2_mu (5)
        low[bm + 65 : bm + 67], high[bm + 65 : bm + 67] = -0.15, 0.15  # b2 (2)
    return low, high


def decode_v10b_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode unconstrained 425D V10-B genome tensor `(..., 425)` into physical & MLP parameter tensors."""
    if int(raw_g.shape[-1]) != V10B_DIM:
        raise ValueError(f"Expected 425D V10-B genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    d_clamped = torch.exp(g[:, 0].clamp(-2.0, math.log(float(MAX_D_TICKS))))
    d_ticks = torch.round(d_clamped).clamp(1.0, float(MAX_D_TICKS)).to(torch.int32)
    d_ticks_raw = torch.exp(g[:, 0].clamp(-20.0, 20.0))

    bg_raw6 = g[:, 1:7]  # (B, 6)
    sigma_w0 = torch.exp(g[:, 1].clamp(-12.0, 12.0))
    a_act = torch.exp(g[:, 2].clamp(-12.0, 12.0))
    lam_u_logit = g[:, 3].clamp(-15.0, 15.0)
    lam_u = torch.sigmoid(lam_u_logit)
    eta_w = torch.exp(g[:, 4].clamp(-12.0, 12.0))
    lam_e_tick = torch.sigmoid(g[:, 5])
    lam_w = torch.sigmoid(g[:, 6])

    lam_r = torch.sigmoid(g[:, 7])
    kappa_delta = torch.exp(g[:, 8].clamp(-12.0, 12.0))
    beta_glob = g[:, 9]
    gamma_d = torch.exp(g[:, 10].clamp(-12.0, 12.0))
    temp_wta = torch.exp(g[:, 11].clamp(-12.0, 12.0))

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, N_NUCLEI, NUC_DIM)
    nuc_mu = torch.sigmoid(nucs[:, :, 0:3])
    nuc_sigma = torch.exp(nucs[:, :, 3].clamp(-12.0, 12.0))
    nuc_w_mix_raw = nucs[:, :, 4]
    nuc_w_mix = torch.exp(nuc_w_mix_raw.clamp(-45.0, 20.0))
    nuc_raw6 = nucs[:, :, 5:11]  # (B, 4, 6)

    p = OFF_CELL
    cell_w1 = g[:, p : p + 36].reshape(b_size, CELL_HID_DIM, CELL_IN_DIM)
    p += 36
    cell_b1 = g[:, p : p + 6]
    p += 6
    cell_w2 = g[:, p : p + 18].reshape(b_size, Z_CELL_DIM, CELL_HID_DIM)
    p += 18
    cell_b2 = g[:, p : p + 3]
    p += 3
    assert p == OFF_WNODE
    w_node = g[:, OFF_WNODE:OFF_WTYPE].reshape(b_size, 6, Z_CELL_DIM)
    w_type = g[:, OFF_WTYPE : OFF_WTYPE + 5 * Z_CELL_DIM].reshape(b_size, N_CELL_TYPES, Z_CELL_DIM)
    b_type = g[:, OFF_WTYPE + 5 * Z_CELL_DIM : OFF_WIRE]  # (B, 5)

    wire_raw = g[:, OFF_WIRE:V10B_DIM].reshape(b_size, N_BRANCHES, WIRE_BR_DIM)
    wire_w1 = wire_raw[:, :, 0:50].reshape(b_size, N_BRANCHES, WIRE_HID_DIM, WIRE_IN_DIM)
    wire_b1 = wire_raw[:, :, 50:55]
    wire_w2 = wire_raw[:, :, 55:65].reshape(b_size, N_BRANCHES, WIRE_OUT_DIM, WIRE_HID_DIM)
    wire_b2 = wire_raw[:, :, 65:67]

    out: dict[str, torch.Tensor] = {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "sigma_w0": sigma_w0,
        "a_act": a_act,
        "lam_u_logit": lam_u_logit,
        "lam_u": lam_u,
        "eta_w": eta_w,
        "lam_e_tick": lam_e_tick,
        "lam_w": lam_w,
        "lam_r": lam_r,
        "kappa_delta": kappa_delta,
        "beta_glob": beta_glob,
        "gamma_d": gamma_d,
        "temp_wta": temp_wta,
        "bg_raw6": bg_raw6,
        "nuc_mu": nuc_mu,
        "nuc_sigma": nuc_sigma,
        "nuc_w_mix_raw": nuc_w_mix_raw,
        "nuc_w_mix": nuc_w_mix,
        "nuc_raw6": nuc_raw6,
        "cell_w1": cell_w1,
        "cell_b1": cell_b1,
        "cell_w2": cell_w2,
        "cell_b2": cell_b2,
        "w_node": w_node,
        "w_type": w_type,
        "b_type": b_type,
        "wire_w1": wire_w1,
        "wire_b1": wire_b1,
        "wire_w2": wire_w2,
        "wire_b2": wire_b2,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


# ---------------------------------------------------------------------------
# Dynamic-N_mid 3D Birth Development: Adaptive Lattice + 4 Nuclei + 5 Cell Types
# ---------------------------------------------------------------------------

def v10b_sensory_coords(device: torch.device | str = "cpu") -> torch.Tensor:
    """Left-wall S (x=0), 4x4 grid: iz = idx // 4, iy = idx % 4, (0, (iy+0.5)/4, (iz+0.5)/4)."""
    idx = torch.arange(P_DIM, dtype=torch.float32, device=device)
    iy = (idx % 4.0 + 0.5) / 4.0
    iz = (torch.floor(idx / 4.0) + 0.5) / 4.0
    ix = torch.zeros_like(iy)
    return torch.stack([ix, iy, iz], dim=-1).contiguous()  # (16, 3)


def v10b_motor_coords(a_ports: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Right-wall M (x=1): a_ports=4 -> 2x2 (0.25/0.75); a_ports=2 -> (1, 0.5, 0.25/0.75)."""
    ap = int(a_ports)
    if ap == 4:
        pts = [
            [1.0, 0.25, 0.25],
            [1.0, 0.75, 0.25],
            [1.0, 0.25, 0.75],
            [1.0, 0.75, 0.75],
        ]
    elif ap == 2:
        pts = [
            [1.0, 0.50, 0.25],
            [1.0, 0.50, 0.75],
        ]
    else:
        raise ValueError(f"Unsupported a_ports={a_ports}; expected 2 or 4")
    return torch.tensor(pts, dtype=torch.float32, device=device).contiguous()


def _adaptive_bg_grid_axis(n_mid: int) -> tuple[int, int, int]:
    """Return `(axis_n, n_bg, n_fg)` with `n_bg = axis_n^3 ~= round(0.28 * n_mid)` (`n_mid=768 -> 6^3=216, 552`)."""
    nm = int(n_mid)
    if nm < K_CAND:
        raise ValueError(f"n_mid={nm} must be >= K_CAND={K_CAND}")
    target_bg = max(1, int(round(nm * 0.28)))
    ax_n = max(1, int(round(target_bg ** (1.0 / 3.0))))
    while ax_n > 1 and (ax_n ** 3) > nm:
        ax_n -= 1
    n_bg = ax_n ** 3
    n_fg = nm - n_bg
    return ax_n, n_bg, n_fg


def _v10b_bg_lattice_coords(ax_n: int, device: torch.device) -> torch.Tensor:
    ax = (torch.arange(ax_n, dtype=torch.float32, device=device) + 0.5) / float(ax_n)
    gx, gy, gz = torch.meshgrid(ax, ax, ax, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(ax_n ** 3, 3).contiguous()


def _get_or_build_v10b_seed_tpl(
    sk: int,
    n_mid: int,
    a_ports: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(eps_fg [n_fg,3], xi_node [n_src], eps_w [n_tis,12], eps_mod [n_mid,a_ports])`."""
    key = (int(sk), int(n_mid), int(a_ports))
    if key in _V10B_SEED_CACHE:
        _V10B_SEED_CACHE.move_to_end(key)
        return _V10B_SEED_CACHE[key]
    _, _, n_fg = _adaptive_bg_grid_axis(n_mid)
    n_tis = int(n_mid) + int(a_ports)
    n_src = P_DIM + n_tis
    gen = torch.Generator(device="cpu").manual_seed(int(sk))
    eps_fg = torch.randn((n_fg, 3), generator=gen, dtype=torch.float32)
    xi_node = torch.randn((n_src,), generator=gen, dtype=torch.float32)
    eps_w = torch.randn((n_tis, K_IN), generator=gen, dtype=torch.float32)
    eps_mod = torch.randn((int(n_mid), int(a_ports)), generator=gen, dtype=torch.float32)
    val = (eps_fg, xi_node, eps_w, eps_mod)
    _V10B_SEED_CACHE[key] = val
    _V10B_SEED_CACHE.move_to_end(key)
    while len(_V10B_SEED_CACHE) > MAX_V10B_SEED_CACHE:
        _V10B_SEED_CACHE.popitem(last=False)
    return val


def _sample_v10b_pos_mid(
    *,
    nuc_mu: torch.Tensor,         # (B, 4, 3)
    nuc_sigma: torch.Tensor,      # (B, 4)
    nuc_w_mix_raw: torch.Tensor,  # (B, 4)
    eps_fg: torch.Tensor,         # (B, n_fg, 3)
    n_mid: int,
) -> torch.Tensor:
    """Build `(B, n_mid, 3)` tissue coords = adaptive cubic lattice bg + largest-remainder 4-Gaussian reflected fg."""
    b_size = int(nuc_mu.shape[0])
    dev = nuc_mu.device
    ax_n, n_bg, n_fg = _adaptive_bg_grid_axis(n_mid)
    bg_pos = _v10b_bg_lattice_coords(ax_n, dev)[None, :, :].expand(b_size, n_bg, 3)
    if n_fg == 0:
        return bg_pos.contiguous()

    probs = torch.softmax(nuc_w_mix_raw, dim=-1)  # (B, 4)
    exact = probs * float(n_fg)
    quotas = torch.floor(exact).to(torch.long)
    rem = exact - quotas.to(torch.float32)
    deficit = n_fg - quotas.sum(dim=-1)
    order_rem = torch.argsort(rem, dim=-1, descending=True, stable=True)
    rank_rem = torch.argsort(order_rem, dim=-1)
    quotas = quotas + (rank_rem < deficit[:, None]).to(torch.long)

    ends = torch.cumsum(quotas, dim=-1)  # (B, 4)
    slots = torch.arange(n_fg, dtype=torch.long, device=dev)[None, :, None]
    g_of_m = (slots >= ends[:, None, :-1]).sum(dim=-1)  # (B, n_fg) in {0, 1, 2, 3}
    mu_m = torch.gather(nuc_mu, 1, g_of_m[..., None].expand(b_size, n_fg, 3))
    sig_m = torch.gather(nuc_sigma, 1, g_of_m)[..., None]
    fg_pos = v7._reflect_closed_box01(mu_m + sig_m * eps_fg)
    return torch.cat([bg_pos, fg_pos], dim=1).contiguous()


def _eval_parallel_wire_fused(
    e_feat: torch.Tensor,   # (C, E, 10)
    wire_w1: torch.Tensor,  # (C, 4, 5, 10)
    wire_b1: torch.Tensor,  # (C, 4, 5)
    wire_w2: torch.Tensor,  # (C, 4, 2, 5)
    wire_b2: torch.Tensor,  # (C, 4, 2)
) -> torch.Tensor:
    """Fused 4-branch shallow MLP evaluation returning summed `(delta_a, delta_mu)` of shape `(C, E, 2)`."""
    c_sz = int(e_feat.shape[0])
    w1_cat_t = wire_w1.reshape(c_sz, N_BRANCHES * WIRE_HID_DIM, WIRE_IN_DIM).transpose(1, 2).contiguous()
    b1_cat = wire_b1.reshape(c_sz, 1, N_BRANCHES * WIRE_HID_DIM)
    q_cat = torch.tanh(torch.bmm(e_feat, w1_cat_t) + b1_cat)
    w2_cat_t = wire_w2.transpose(2, 3).reshape(c_sz, N_BRANCHES * WIRE_HID_DIM, WIRE_OUT_DIM).contiguous()
    b2_sum = wire_b2.sum(dim=1, keepdim=True)
    return torch.bmm(q_cat, w2_cat_t) + b2_sum


def _compute_s_out_counts(nb_src_mid: torch.Tensor) -> torch.Tensor:
    """Return `(B, P_DIM)` outgoing edge count from each sensory port `0..15` into middle neurons."""
    b_size = int(nb_src_mid.shape[0])
    dev = nb_src_mid.device
    flat = nb_src_mid.reshape(b_size, -1)  # (B, n_mid * 12)
    is_s = flat < P_DIM
    safe_idx = torch.where(is_s, flat.clamp(0, P_DIM - 1), torch.zeros_like(flat))
    counts = torch.zeros((b_size, P_DIM), dtype=torch.int32, device=dev)
    counts.scatter_add_(1, safe_idx.to(torch.long), is_s.to(torch.int32))
    return counts


def _develop_v10b_core(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    n_mid: int,
    a_ports: int,
    allowed_types: tuple[int, ...],
    euclid_topo: bool,
    zero_birth_mu: bool,
    device: torch.device,
    chunk_b: int = 32,
) -> dict[str, torch.Tensor]:
    """Core batched 3D development pass for a given `(dec, seeds)` slice."""
    b_size = len(seeds)
    n_tis = n_mid + a_ports
    n_src = P_DIM + n_tis
    if n_src > 4096:
        raise ValueError(f"N_src={n_src} exceeds 12-bit packing capacity (4096)")

    # Gather deterministic birth-seed templates
    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    local_idx: list[int] = []
    for sk in seeds:
        isk = int(sk)
        if isk not in uniq_map:
            uniq_map[isk] = len(uniq_seeds)
            uniq_seeds.append(isk)
        local_idx.append(uniq_map[isk])
    tpls = [_get_or_build_v10b_seed_tpl(sk, n_mid, a_ports) for sk in uniq_seeds]
    idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
    eps_fg = torch.stack([t[0] for t in tpls], dim=0).to(device).index_select(0, idx_t)
    xi_node = torch.stack([t[1] for t in tpls], dim=0).to(device).index_select(0, idx_t)
    eps_w = torch.stack([t[2] for t in tpls], dim=0).to(device).index_select(0, idx_t)
    eps_mod = torch.stack([t[3] for t in tpls], dim=0).to(device).index_select(0, idx_t)

    # 1) Positions: S(16) + Mid(n_mid) + M(a_ports)
    pos_s = v10b_sensory_coords(device)[None, :, :].expand(b_size, P_DIM, 3)
    pos_m = v10b_motor_coords(a_ports, device)[None, :, :].expand(b_size, a_ports, 3)
    pos_mid = _sample_v10b_pos_mid(
        nuc_mu=dec["nuc_mu"],
        nuc_sigma=dec["nuc_sigma"],
        nuc_w_mix_raw=dec["nuc_w_mix_raw"],
        eps_fg=eps_fg,
        n_mid=n_mid,
    )
    pos_src = torch.cat([pos_s, pos_mid, pos_m], dim=1).contiguous()  # (B, N_src, 3)

    # 2) 4-Gaussian + bg RBF zone membership -> g_cell -> z_cell
    d_ng = pos_src[:, :, None, :] - dec["nuc_mu"][:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (dec["nuc_sigma"] * dec["nuc_sigma"]).clamp_min(1e-24)[:, None, :]
    w_nuc = dec["nuc_w_mix"][:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    w_bg = torch.ones((b_size, n_src, 1), dtype=torch.float32, device=device)
    w_all = torch.cat([w_bg, w_nuc], dim=-1)
    pi_n = w_all / w_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (B, N_src, 5)

    c_in = torch.cat([pi_n, xi_node[:, :, None]], dim=-1)  # (B, N_src, 6)
    h_cell = torch.tanh(torch.bmm(c_in, dec["cell_w1"].transpose(1, 2)) + dec["cell_b1"][:, None, :])
    z_cell = torch.tanh(torch.bmm(h_cell, dec["cell_w2"].transpose(1, 2)) + dec["cell_b2"][:, None, :])  # (B, N_src, 3)

    # 3) Node physical parameters (6D per tissue node)
    bg6 = dec["bg_raw6"][:, None, :]  # (B, 1, 6)
    nuc6 = dec["nuc_raw6"]            # (B, 4, 6)
    raw6_n = bg6 + torch.einsum("bng,bgk->bnk", pi_n[..., 1:], nuc6 - bg6) + torch.bmm(z_cell, dec["w_node"].transpose(1, 2))
    raw6_tis = raw6_n[:, P_DIM:, :]   # (B, N_tis, 6)

    sigma_w0_tis = torch.exp(raw6_tis[..., 0].clamp(-12.0, 12.0)).contiguous()
    a_act_tis = torch.exp(raw6_tis[..., 1].clamp(-12.0, 12.0)).contiguous()
    lam_u_logit_tis = raw6_tis[..., 2].clamp(-15.0, 15.0).contiguous()
    eta_w_tis = torch.exp(raw6_tis[..., 3].clamp(-12.0, 12.0)).contiguous()
    lam_e_tick_tis = torch.sigmoid(raw6_tis[..., 4]).contiguous()
    lam_w_tis = torch.sigmoid(raw6_tis[..., 5]).contiguous()

    # 4) Cell types (Mid from W_type @ z_mid + b_type masked to allowed_types; S & M fixed Drive=0)
    z_mid = z_cell[:, P_DIM : P_DIM + n_mid, :]  # (B, n_mid, 3)
    type_logits = torch.bmm(z_mid, dec["w_type"].transpose(1, 2)) + dec["b_type"][:, None, :]  # (B, n_mid, 5)
    allow_mask = torch.zeros((N_CELL_TYPES,), dtype=torch.bool, device=device)
    for t_id in allowed_types:
        allow_mask[int(t_id)] = True
    masked_logits = type_logits.masked_fill(~allow_mask[None, None, :], float("-inf"))
    cell_type_mid = torch.argmax(masked_logits, dim=-1).to(torch.int32).contiguous()  # (B, n_mid)
    zeros_s = torch.zeros((b_size, P_DIM), dtype=torch.int32, device=device)
    zeros_m = torch.zeros((b_size, a_ports), dtype=torch.int32, device=device)
    cell_type_src = torch.cat([zeros_s, cell_type_mid, zeros_m], dim=1).contiguous()  # (B, N_src)

    # 5) Chunked receiver K_CAND=32 NN -> 4-branch f_wire -> top K_IN=12 incoming edges
    nb_src_chunks: list[torch.Tensor] = []
    mu_chunks: list[torch.Tensor] = []
    ti_ar = torch.arange(n_tis, dtype=torch.long, device=device)
    rank_bias = torch.arange(K_CAND, dtype=torch.float32, device=device) * (1e-5 / float(K_CAND))

    for cs in range(0, b_size, chunk_b):
        ce = min(b_size, cs + chunk_b)
        c_sz = ce - cs
        pos_c = pos_src[cs:ce]              # (C, N_src, 3)
        pos_tis_c = pos_c[:, P_DIM:, :]     # (C, N_tis, 3)
        c_ar = torch.arange(c_sz, dtype=torch.long, device=device)[:, None, None]

        # Receiver (N_tis) -> Sender candidate pool (N_src)
        d_mat = torch.cdist(pos_tis_c, pos_c, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")  # (C, N_tis, N_src)
        d_mat[:, ti_ar, P_DIM + ti_ar] = float("inf")  # No self-loops
        d_mat[:, n_mid:, :P_DIM] = float("inf")        # Strictly zero S->M shortcuts
        cand_dist, cand_src = torch.topk(d_mat, K_CAND, dim=-1, largest=False, sorted=True)  # (C, N_tis, 32)

        pos_send = pos_c[c_ar, cand_src]               # (C, N_tis, 32, 3)
        d_vec = pos_tis_c[:, :, None, :] - pos_send    # u_{i->j}: sender i -> receiver j
        d2_cand = (d_vec * d_vec).sum(dim=-1)
        inv_d = torch.where(d2_cand > 1e-12, torch.rsqrt(d2_cand.clamp_min(1e-12)), 0.0)
        u_cand = d_vec * inv_d[..., None]
        d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        d_tilde = cand_dist / d_bar

        z_c = z_cell[cs:ce]
        z_send = z_c[c_ar, cand_src]                   # (C, N_tis, 32, 3)
        z_recv = z_c[:, P_DIM:, None, :].expand(c_sz, n_tis, K_CAND, Z_CELL_DIM)
        e_cand = torch.cat([z_send, z_recv, u_cand, d_tilde[..., None]], dim=-1).reshape(
            c_sz, n_tis * K_CAND, WIRE_IN_DIM
        )
        out_wire = _eval_parallel_wire_fused(
            e_cand,
            dec["wire_w1"][cs:ce],
            dec["wire_b1"][cs:ce],
            dec["wire_w2"][cs:ce],
            dec["wire_b2"][cs:ce],
        ).reshape(c_sz, n_tis, K_CAND, WIRE_OUT_DIM)

        delta_a = out_wire[..., 0]
        delta_mu = out_wire[..., 1]

        if euclid_topo:
            sel_local = torch.arange(K_IN, dtype=torch.long, device=device)[None, None, :].expand(c_sz, n_tis, K_IN)
        else:
            gamma_d_c = dec["gamma_d"][cs:ce, None, None]
            score_a = -gamma_d_c * d_tilde + delta_a - rank_bias[None, None, :]
            _, sel_local = torch.topk(score_a, K_IN, dim=-1, largest=True, sorted=True)  # (C, N_tis, 12)

        nb_src_c = torch.gather(cand_src, 2, sel_local).to(torch.int32)
        mu_c = torch.zeros((c_sz, n_tis, K_IN), dtype=torch.float32, device=device) if zero_birth_mu else torch.gather(delta_mu, 2, sel_local)
        nb_src_chunks.append(nb_src_c)
        mu_chunks.append(mu_c)

    nb_src = torch.cat(nb_src_chunks, dim=0).contiguous()  # (B, N_tis, 12)
    mu_syn = torch.cat(mu_chunks, dim=0).contiguous()      # (B, N_tis, 12)

    # Pack nb_pk = (src_type << 12) | src_idx and compute W0 (Inhib edges non-negative)
    b_ar3 = torch.arange(b_size, dtype=torch.long, device=device)[:, None, None]
    nb_type = cell_type_src[b_ar3, nb_src.to(torch.long)]  # (B, N_tis, 12) int32
    nb_pk = ((nb_type << 12) | nb_src).to(torch.int32).contiguous()
    inv_sqrt_k = 1.0 / math.sqrt(float(K_IN))
    w0 = (mu_syn + sigma_w0_tis[:, :, None] * eps_w) * inv_sqrt_k
    w0 = torch.where(nb_type == TYPE_INHIB, w0.abs(), w0).contiguous()

    # 6) Mod-cell neuromodulatory input weights W_mod_in[B, N_mid, 4] via same f_wire on (z_M, z_mid, u_{M->mid}, d_tilde)
    pos_m_c = pos_src[:, P_DIM + n_mid :, :]           # (B, a_ports, 3)
    pos_mid_c = pos_src[:, P_DIM : P_DIM + n_mid, :]   # (B, n_mid, 3)
    d_vec_mod = pos_mid_c[:, :, None, :] - pos_m_c[:, None, :, :]  # (B, n_mid, a_ports, 3) M -> mid
    d2_mod = (d_vec_mod * d_vec_mod).sum(dim=-1)
    dist_mod = torch.sqrt(d2_mod.clamp_min(1e-12))
    inv_d_mod = torch.where(d2_mod > 1e-12, torch.rsqrt(d2_mod.clamp_min(1e-12)), 0.0)
    u_mod = d_vec_mod * inv_d_mod[..., None]
    d_tilde_mod = dist_mod / dist_mod.mean(dim=-1, keepdim=True).clamp_min(1e-8)

    z_m_exp = z_cell[:, P_DIM + n_mid :, :].unsqueeze(1).expand(b_size, n_mid, a_ports, Z_CELL_DIM)
    z_mid_exp = z_mid.unsqueeze(2).expand(b_size, n_mid, a_ports, Z_CELL_DIM)
    e_mod = torch.cat([z_m_exp, z_mid_exp, u_mod, d_tilde_mod[..., None]], dim=-1).reshape(
        b_size, n_mid * a_ports, WIRE_IN_DIM
    )
    out_mod = _eval_parallel_wire_fused(
        e_mod, dec["wire_w1"], dec["wire_b1"], dec["wire_w2"], dec["wire_b2"]
    ).reshape(b_size, n_mid, a_ports, WIRE_OUT_DIM)
    mu_mod = torch.zeros((b_size, n_mid, a_ports), dtype=torch.float32, device=device) if zero_birth_mu else out_mod[..., 1]
    inv_sqrt_ap = 1.0 / math.sqrt(float(a_ports))
    w_mod_raw = (mu_mod + sigma_w0_tis[:, :n_mid, None] * eps_mod) * inv_sqrt_ap
    is_mod_mid = (cell_type_mid == TYPE_MOD)[:, :, None]
    w_mod_active = torch.where(is_mod_mid, w_mod_raw, torch.zeros_like(w_mod_raw))
    if a_ports == 4:
        w_mod_in = w_mod_active.contiguous()
    else:
        pad2 = torch.zeros((b_size, n_mid, 2), dtype=torch.float32, device=device)
        w_mod_in = torch.cat([w_mod_active, pad2], dim=-1).contiguous()

    s_out_cnt = _compute_s_out_counts(nb_src[:, :n_mid, :])
    s_out_min_b = s_out_cnt.amin(dim=-1)  # (B,) int32

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "cell_type_mid": cell_type_mid,
        "cell_type_src": cell_type_src,
        "nb_pk": nb_pk,
        "W0": w0,
        "W_mod_in": w_mod_in,
        "sigma_w0": sigma_w0_tis,
        "a_act": a_act_tis,
        "lam_u_logit": lam_u_logit_tis,
        "eta_w": eta_w_tis,
        "lam_e_tick": lam_e_tick_tis,
        "lam_w": lam_w_tis,
        "s_out_min_b": s_out_min_b,
        "eps_w": eps_w,
    }


def _repair_missing_sensory_edges_single(
    *,
    b_idx: int,
    core: dict[str, torch.Tensor],
    dec: dict[str, torch.Tensor],
    n_mid: int,
    zero_birth_mu: bool,
) -> None:
    """Deterministic last-resort fallback after 64 resamples: wire any orphan S port to its nearest mid node."""
    dev = core["pos_src"].device
    nb_pk_b = core["nb_pk"][b_idx]  # (N_tis, 12)
    nb_src_mid = (nb_pk_b[:n_mid] & 0xFFF).to(torch.long)  # (n_mid, 12)
    s_counts = _compute_s_out_counts(nb_src_mid[None, :, :])[0]  # (16,)
    missing_s = torch.nonzero(s_counts < 1, as_tuple=False).squeeze(-1).tolist()
    if not missing_s:
        return

    pos_s = core["pos_src"][b_idx, :P_DIM, :]            # (16, 3)
    pos_mid = core["pos_src"][b_idx, P_DIM : P_DIM + n_mid, :]  # (n_mid, 3)
    z_c = core["z_cell"][b_idx]                          # (N_src, 3)
    inv_sqrt_k = 1.0 / math.sqrt(float(K_IN))

    used_mid: set[int] = set()
    for s_id in missing_s:
        d_vec_all = pos_mid - pos_s[s_id][None, :]  # (n_mid, 3)
        d2_all = (d_vec_all * d_vec_all).sum(dim=-1)
        order_j = torch.argsort(d2_all, stable=True).tolist()
        j_pick = None
        for j in order_j:
            row_srcs = nb_src_mid[j].tolist()
            if s_id not in row_srcs and j not in used_mid:
                j_pick = j
                break
        if j_pick is None:
            for j in order_j:
                if s_id not in nb_src_mid[j].tolist():
                    j_pick = j
                    break
        assert j_pick is not None
        used_mid.add(j_pick)

        # Replace the lowest-priority incoming slot (slot K_IN - 1) on mid neuron j_pick with sensory port s_id
        slot = K_IN - 1
        # Avoid overwriting the only edge of another sensory port if possible
        for sl_try in range(K_IN - 1, -1, -1):
            old_src = int(nb_src_mid[j_pick, sl_try].item())
            if old_src >= P_DIM or int(s_counts[old_src].item()) > 1:
                slot = sl_try
                if old_src < P_DIM:
                    s_counts[old_src] -= 1
                break
        s_counts[s_id] += 1
        nb_src_mid[j_pick, slot] = s_id
        # S ports are strictly TYPE_DRIVE (0), so packed value == s_id
        core["nb_pk"][b_idx, j_pick, slot] = int(s_id)

        if zero_birth_mu:
            mu_val = 0.0
        else:
            dv = pos_mid[j_pick] - pos_s[s_id]
            d2 = float((dv * dv).sum().item())
            u_ij = dv / math.sqrt(max(d2, 1e-12)) if d2 > 1e-12 else torch.zeros((3,), dtype=torch.float32, device=dev)
            e_1 = torch.cat(
                [z_c[s_id], z_c[P_DIM + j_pick], u_ij, torch.ones((1,), dtype=torch.float32, device=dev)],
                dim=-1,
            ).reshape(1, 1, WIRE_IN_DIM)
            out_1 = _eval_parallel_wire_fused(
                e_1,
                dec["wire_w1"][b_idx : b_idx + 1],
                dec["wire_b1"][b_idx : b_idx + 1],
                dec["wire_w2"][b_idx : b_idx + 1],
                dec["wire_b2"][b_idx : b_idx + 1],
            )
            mu_val = float(out_1[0, 0, 1].item())
        sig_j = float(core["sigma_w0"][b_idx, j_pick].item())
        eps_val = float(core["eps_w"][b_idx, j_pick, slot].item())
        core["W0"][b_idx, j_pick, slot] = (mu_val + sig_j * eps_val) * inv_sqrt_k

    core["s_out_min_b"][b_idx] = _compute_s_out_counts((core["nb_pk"][b_idx, :n_mid] & 0xFFF)[None, :, :]).amin()


def develop_v10b_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    n_mid: int = DEFAULT_N_MID,
    readout: str = "ro4_direct",
    allowed_types: tuple[int, ...] | list[int] = (0, 1, 2, 3, 4),
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Develop a batch of 425D V10-B genomes into dynamic-`n_mid` 3D 5-cell-type neural tissue."""
    enforce_pure_fp32()
    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes
    b_size = int(g_in.shape[0])
    if isinstance(birth_seeds, int):
        seeds_l = [int(birth_seeds)] * b_size if b_size == 1 else []
    else:
        seeds_l = [int(s) for s in birth_seeds]
    if len(seeds_l) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(seeds_l)}")

    dev = torch.device(g_in.device if device is None else device)
    ro_name, ro_mode, a_ports = normalize_readout(readout)
    allow_tup = tuple(sorted(set(int(t) for t in allowed_types)))
    if not allow_tup or any(t < 0 or t >= N_CELL_TYPES for t in allow_tup):
        raise ValueError(f"Invalid allowed_types={allowed_types!r}")

    g_can = canonicalize_nuclei_by_x(g_in.to(device=dev, dtype=torch.float32))
    dec = decode_v10b_genome(g_can)
    nm = int(n_mid)
    n_tis = nm + a_ports
    n_src = P_DIM + n_tis

    core = _develop_v10b_core(
        dec=dec,
        seeds=seeds_l,
        n_mid=nm,
        a_ports=a_ports,
        allowed_types=allow_tup,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=dev,
    )

    # Deterministic <=64 resamples for any organism with s_out_min == 0
    bad_idxs = [b for b in range(b_size) if int(core["s_out_min_b"][b].item()) < 1]
    max_attempts = 64
    resample_steps = 0
    for attempt in range(1, max_attempts):
        if not bad_idxs:
            break
        resample_steps = attempt
        idx_t = torch.tensor(bad_idxs, dtype=torch.long, device=dev)
        sub_dec = {k: v.index_select(0, idx_t) for k, v in dec.items()}
        sub_seeds = [seeds_l[b] + attempt * 1_000_003 for b in bad_idxs]
        sub_core = _develop_v10b_core(
            dec=sub_dec,
            seeds=sub_seeds,
            n_mid=nm,
            a_ports=a_ports,
            allowed_types=allow_tup,
            euclid_topo=bool(euclid_topo),
            zero_birth_mu=bool(zero_birth_mu),
            device=dev,
        )
        still_bad: list[int] = []
        for pos_i, orig_b in enumerate(bad_idxs):
            if int(sub_core["s_out_min_b"][pos_i].item()) >= 1 or attempt == max_attempts - 1:
                for ck in (
                    "pos_src", "z_cell", "cell_type_mid", "cell_type_src", "nb_pk", "W0",
                    "W_mod_in", "sigma_w0", "a_act", "lam_u_logit", "eta_w", "lam_e_tick",
                    "lam_w", "s_out_min_b", "eps_w",
                ):
                    core[ck][orig_b] = sub_core[ck][pos_i]
            if int(sub_core["s_out_min_b"][pos_i].item()) < 1:
                still_bad.append(orig_b)
        bad_idxs = still_bad

    fallback_cnt = 0
    for orig_b in bad_idxs:
        _repair_missing_sensory_edges_single(
            b_idx=orig_b, core=core, dec=dec, n_mid=nm, zero_birth_mu=bool(zero_birth_mu)
        )
        fallback_cnt += 1

    # Hard structural invariants
    nb_src_m = (core["nb_pk"][:, nm:, :] & 0xFFF)
    s_to_m_shortcuts = int((nb_src_m < P_DIM).sum().item())
    assert s_to_m_shortcuts == 0, f"Forbidden S->M shortcuts detected: {s_to_m_shortcuts}"
    s_out_min = int(core["s_out_min_b"].amin().item())
    assert s_out_min >= 1, f"Failed to guarantee s_out_min >= 1 (got {s_out_min})"

    return {
        "b_size": b_size,
        "port_dim": P_DIM,
        "n_mid": nm,
        "a_ports": a_ports,
        "n_tis": n_tis,
        "n_src": n_src,
        "k_in": K_IN,
        "readout": ro_name,
        "readout_mode": ro_mode,
        "allowed_types": allow_tup,
        "pos_src": core["pos_src"],
        "cell_type_mid": core["cell_type_mid"],
        "cell_type_src": core["cell_type_src"],
        "nb_pk": core["nb_pk"],
        "W0": core["W0"],
        "W_mod_in": core["W_mod_in"],
        "a_act": core["a_act"],
        "lam_u_logit": core["lam_u_logit"],
        "eta_w": core["eta_w"],
        "lam_e_tick": core["lam_e_tick"],
        "lam_w": core["lam_w"],
        "d_ticks": dec["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous(),
        "lam_r": dec["lam_r"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "kappa_delta": dec["kappa_delta"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "beta_glob": dec["beta_glob"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "temp_wta": dec["temp_wta"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "s_out_min": s_out_min,
        "s_out_min_b": core["s_out_min_b"],
        "s_out_resample_steps": resample_steps,
        "s_out_fallback_cnt": fallback_cnt,
    }


def compute_v10b_dev_stats(dev_bufs: dict[str, Any]) -> dict[str, Any]:
    """Compute developmental health diagnostics: `node_frac[5]`, `edge_frac[5]`, `ctx_zone_types[5]`, `obs_zone_types[5]`."""
    n_mid = int(dev_bufs["n_mid"])
    ct_mid = dev_bufs["cell_type_mid"].detach().cpu()        # (B, n_mid)
    nb_pk = dev_bufs["nb_pk"].detach().cpu()                 # (B, N_tis, 12)
    nb_type = ((nb_pk >> 12) & 0x7).to(torch.long)
    nb_src_mid = (nb_pk[:, :n_mid, :] & 0xFFF).to(torch.long)

    # 1) Node type fractions across all middle neurons
    tot_nodes = max(1, int(ct_mid.numel()))
    node_frac = [round(float((ct_mid == t).sum().item()) / float(tot_nodes), 5) for t in range(N_CELL_TYPES)]

    # 2) Edge sender-type fractions across all N_tis * 12 incoming synapses
    tot_edges = max(1, int(nb_type.numel()))
    edge_frac = [round(float((nb_type == t).sum().item()) / float(tot_edges), 5) for t in range(N_CELL_TYPES)]

    # 3) 1-hop cortical target zones: CTX organ zone (S ports 10..15) vs primary OBS organ zone (S ports 0..9)
    in_ctx_zone = ((nb_src_mid >= 10) & (nb_src_mid < P_DIM)).any(dim=-1)  # (B, n_mid)
    in_obs_zone = (nb_src_mid < 10).any(dim=-1)                            # (B, n_mid)
    ctx_cnt = int(in_ctx_zone.sum().item())
    obs_cnt = int(in_obs_zone.sum().item())
    ctx_zone_types = [
        round(float(((ct_mid == t) & in_ctx_zone).sum().item()) / float(max(1, ctx_cnt)), 5)
        for t in range(N_CELL_TYPES)
    ]
    obs_zone_types = [
        round(float(((ct_mid == t) & in_obs_zone).sum().item()) / float(max(1, obs_cnt)), 5)
        for t in range(N_CELL_TYPES)
    ]

    return {
        "n_mid": n_mid,
        "a_ports": int(dev_bufs["a_ports"]),
        "readout": str(dev_bufs["readout"]),
        "allowed_types": list(dev_bufs["allowed_types"]),
        "s_to_m_shortcuts": int(dev_bufs["s_to_m_shortcuts"]),
        "s_out_min": int(dev_bufs["s_out_min"]),
        "ctx_zone_nodes_mean": round(float(ctx_cnt) / float(max(1, int(ct_mid.shape[0]))), 2),
        "obs_zone_nodes_mean": round(float(obs_cnt) / float(max(1, int(ct_mid.shape[0]))), 2),
        "node_frac": node_frac,
        "edge_frac": edge_frac,
        "ctx_zone_types": ctx_zone_types,
        "obs_zone_types": obs_zone_types,
    }


# ---------------------------------------------------------------------------
# 3D Organ-Zone World Streams (`ep3_a4`, `mirror_a4`, `mirror_b4`)
# ---------------------------------------------------------------------------

@dataclass
class V10BStream:
    """Unified V10-B world stream supporting `typed` 3D organ zones and `full_perm`."""

    world_tag: str
    split: str
    port_mode: str
    a_ports: int
    input_mode: str
    reward_offset: float
    device: torch.device
    unit_seeds: list[int]
    b_unit: int
    world_ref: Any
    cfg: Any
    port_dim: int
    action_dim: int
    total_ticks: int
    r_hit: float
    r_miss: float
    r_off: float
    obs_unit: torch.Tensor       # (T, B_unit, 16) float32
    target_unit: torch.Tensor    # (T, B_unit) int64
    ready_unit: torch.Tensor     # (T, B_unit) bool
    phase_unit: torch.Tensor     # (T, B_unit) int8


def _infer_split_for_seeds(seeds: list[int], split: str | None) -> str:
    if split is not None:
        s_norm = str(split).strip().lower()
        if s_norm not in ("dev", "eval"):
            raise ValueError(f"Unknown split={split!r}; expected 'dev' or 'eval'")
        return s_norm
    eval_set = set(EVAL_WORLD_SEEDS)
    in_eval = [int(s) in eval_set for s in seeds]
    if all(in_eval):
        return "eval"
    if not any(in_eval):
        return "dev"
    raise ValueError(f"Mixed dev and eval seeds in a single stream call: {seeds}")


def _encode_typed_organ_zones(
    *,
    seeds: list[int],
    noise_s: torch.Tensor,         # (B_unit, T, 16) float32
    cue_t: torch.Tensor,           # (T, B_unit) float32
    dist_t: torch.Tensor,          # (T, B_unit) float32
    rdy_t: torch.Tensor,           # (T, B_unit) float32
    ctx_t: torch.Tensor | None,    # (T, B_unit, 3) float32 or None
) -> torch.Tensor:
    """Build `(T, B_unit, 16)` typed 3D organ-zone observations.

    - Primary observation organ zone (physical ports `0..9`, 5 differential pairs):
        Slots `(0,1), (2,3), (4,5), (6,7), (8,9)` receive per-world randomly permuted
        `[CUE, DIST, READY, 0, 0]` pairs with independent random polarity flips `+-1`.
        Guarantees no physical dodging of DIST and exact 25% `no_plast` ceiling.
    - Context organ zone (physical ports `10..15`, 3 differential pairs):
        Slots `(10,11), (12,13), (14,15)` receive per-world randomly permuted
        `[CTX0, CTX1, CTX2]` pairs with independent random polarity flips `+-1` (or noise if `ctx_t is None`).
    """
    tot_t, b_unit = int(cue_t.shape[0]), int(cue_t.shape[1])
    obs = noise_s[:, :tot_t, :].permute(1, 0, 2).clone()  # (T, B_unit, 16)
    zero_col = torch.zeros((tot_t,), dtype=torch.float32)

    for bi, s in enumerate(seeds):
        g_rng = torch.Generator(device="cpu").manual_seed(int(s) * 104729 + 193)
        # Primary observation zone: ports 0..9 (5 differential pairs)
        obs_sigs = (cue_t[:, bi], dist_t[:, bi], rdy_t[:, bi], zero_col, zero_col)
        obs_perm = torch.randperm(5, generator=g_rng).tolist()
        obs_signs = (torch.randint(0, 2, (5,), generator=g_rng) * 2 - 1).to(torch.float32).tolist()
        for slot_i in range(5):
            sig = obs_sigs[obs_perm[slot_i]] * float(obs_signs[slot_i])
            p0 = 2 * slot_i
            obs[:, bi, p0].add_(sig)
            obs[:, bi, p0 + 1].sub_(sig)

        # Context organ zone: ports 10..15 (3 differential pairs)
        if ctx_t is not None:
            ctx_perm = torch.randperm(3, generator=g_rng).tolist()
            ctx_signs = (torch.randint(0, 2, (3,), generator=g_rng) * 2 - 1).to(torch.float32).tolist()
            for slot_c in range(3):
                sig_c = ctx_t[:, bi, ctx_perm[slot_c]] * float(ctx_signs[slot_c])
                p0 = 10 + 2 * slot_c
                obs[:, bi, p0].add_(sig_c)
                obs[:, bi, p0 + 1].sub_(sig_c)
    return obs.contiguous()


def build_v10b_stream(
    world: str,
    seeds: list[int] | tuple[int, ...],
    *,
    era_len: int | None = None,
    port_mode: str = "typed",
    a_ports: int = 4,
    input_mode: str = "pulse",
    split: str | None = None,
    reward_offset: float = 0.0,
    device: torch.device | str = "cpu",
) -> V10BStream:
    """Build GPU-ready V10-B stream for `ep3_a4`, `mirror_a4`, or `mirror_b4` with `typed` or `full_perm` ports."""
    wtag = str(world).strip().lower()
    if wtag not in ALL_WORLDS:
        raise ValueError(f"Unknown V10-B world={world!r}; expected one of {ALL_WORLDS}")
    pmode = str(port_mode).strip().lower()
    if pmode not in ALL_PORT_MODES:
        raise ValueError(f"Unknown port_mode={port_mode!r}; expected one of {ALL_PORT_MODES}")
    imode = str(input_mode).strip().lower()
    if imode == "hold":
        imode = "clamped"
    if imode not in ALL_INPUT_MODES:
        raise ValueError(f"Unknown input_mode={input_mode!r}; expected one of {ALL_INPUT_MODES} (or 'hold')")
    ap = int(a_ports)
    if ap not in (2, 4):
        raise ValueError(f"Expected a_ports in (2, 4), got {a_ports}")

    seeds_l = [int(s) for s in seeds]
    if not seeds_l:
        raise ValueError("seeds must be non-empty")
    eff_split = _infer_split_for_seeds(seeds_l, split)
    if eff_split == "dev":
        v7._assert_disjoint_dev_seeds(seeds_l)
    else:
        for s in seeds_l:
            v7._check_world_seed_split(s, "eval")

    dev = torch.device(device)
    e_l = 1200 if era_len is None else int(era_len)

    if wtag == "ep3_a4":
        tot_t = 3 * e_l
        cfg = v9_ga.ThreeEpisodePulseJoint4Config(
            port_dim=P_DIM,
            action_dim=4,
            total_ticks=tot_t,
            train_frac=0.60,
            block_min_trials=20,
            block_max_trials=40,
            delay_choices=(1, 2),
            reward_offset=float(reward_offset),
        )
        w_ref = v9_ga.ThreeEpisodePulseJoint4World(seeds_l, split=eff_split, config=cfg, device="cpu")
        if pmode == "full_perm":
            obs_cpu = w_ref._obs_stream
        else:
            # Re-extract exact unpermuted cue/dist/rdy/ctx signals from the world timeline
            phase_t = w_ref._phase_stream  # (T, B_unit)
            cue_t = torch.zeros((tot_t, len(seeds_l)), dtype=torch.float32)
            dist_t = torch.zeros((tot_t, len(seeds_l)), dtype=torch.float32)
            rdy_t = (phase_t == PHASE_READY).to(torch.float32)
            ctx_t = w_ref._ctx_sig_stream  # (T, B_unit, 3)

            # Invert port_perm on w_ref._obs_stream - noise to recover exact cue & dist cleanly
            inv_pp = torch.argsort(w_ref.port_perm.cpu(), dim=1)
            unperm = torch.gather(
                w_ref._obs_stream, 2, inv_pp[None, :, :].expand(tot_t, len(seeds_l), P_DIM)
            ) - w_ref._noise_stream[:, :tot_t, :].permute(1, 0, 2)
            cue_t = 0.5 * (unperm[:, :, 0] - unperm[:, :, 1])
            dist_t = 0.5 * (unperm[:, :, 2] - unperm[:, :, 3])
            obs_cpu = _encode_typed_organ_zones(
                seeds=seeds_l,
                noise_s=w_ref._noise_stream,
                cue_t=cue_t,
                dist_t=dist_t,
                rdy_t=rdy_t,
                ctx_t=ctx_t,
            )

        return V10BStream(
            world_tag="ep3_a4",
            split=eff_split,
            port_mode=pmode,
            a_ports=ap,
            input_mode=imode,
            reward_offset=float(reward_offset),
            device=dev,
            unit_seeds=seeds_l,
            b_unit=len(seeds_l),
            world_ref=w_ref,
            cfg=cfg,
            port_dim=P_DIM,
            action_dim=4,
            total_ticks=tot_t,
            r_hit=float(cfg.hit_reward + cfg.reward_offset),
            r_miss=float(cfg.miss_penalty + cfg.reward_offset),
            r_off=float(cfg.reward_offset),
            obs_unit=obs_cpu.to(dev).contiguous(),
            target_unit=w_ref._tgt_stream.to(dev).contiguous(),
            ready_unit=w_ref._rdy_stream.to(dev).contiguous(),
            phase_unit=w_ref._phase_stream.to(device=dev, dtype=torch.int8).contiguous(),
        )

    if wtag == "mirror_a4":
        st7 = v7.build_v7_stream(
            "mirror_a4", seeds_l, split=eff_split, reward_offset=float(reward_offset), era_len=e_l, device=torch.device("cpu")
        )
        if pmode == "full_perm":
            obs_cpu = st7.obs_unit
        else:
            w_ref = st7.world_ref
            tot_t = int(st7.total_ticks)
            inv_pp = torch.argsort(w_ref.port_perm.cpu(), dim=1)
            unperm = torch.gather(
                st7.obs_unit, 2, inv_pp[None, :, :].expand(tot_t, len(seeds_l), P_DIM)
            ) - w_ref._noise_stream.cpu()[:, :tot_t, :].permute(1, 0, 2)
            cue_t = 0.5 * (unperm[:, :, 0] - unperm[:, :, 1])
            dist_t = 0.5 * (unperm[:, :, 2] - unperm[:, :, 3])
            rdy_t = st7.ready_unit.to(torch.float32)
            obs_cpu = _encode_typed_organ_zones(
                seeds=seeds_l,
                noise_s=w_ref._noise_stream.cpu(),
                cue_t=cue_t,
                dist_t=dist_t,
                rdy_t=rdy_t,
                ctx_t=None,
            )
        return V10BStream(
            world_tag="mirror_a4",
            split=eff_split,
            port_mode=pmode,
            a_ports=ap,
            input_mode=imode,
            reward_offset=float(reward_offset),
            device=dev,
            unit_seeds=seeds_l,
            b_unit=len(seeds_l),
            world_ref=st7.world_ref,
            cfg=st7.cfg,
            port_dim=P_DIM,
            action_dim=4,
            total_ticks=int(st7.total_ticks),
            r_hit=float(st7.r_hit),
            r_miss=float(st7.r_miss),
            r_off=float(st7.r_off),
            obs_unit=obs_cpu.to(dev).contiguous(),
            target_unit=st7.target_unit.to(dev).contiguous(),
            ready_unit=st7.ready_unit.to(dev).contiguous(),
            phase_unit=st7.phase_unit.to(device=dev, dtype=torch.int8).contiguous(),
        )

    # mirror_b4: 16-port equal-amplitude Rademacher sea (3 active signal ports + 13 distractors)
    stb = v7.build_dynamic_dev_stream(
        "mirror_b4", seeds_l, split=eff_split, reward_offset=float(reward_offset), era_len=e_l, device=dev
    )
    phase_b = torch.full((int(stb.total_ticks), int(stb.b_unit)), PHASE_READY, dtype=torch.int8, device=dev)
    return V10BStream(
        world_tag="mirror_b4",
        split=eff_split,
        port_mode=pmode,
        a_ports=ap,
        input_mode=imode,
        reward_offset=float(reward_offset),
        device=dev,
        unit_seeds=seeds_l,
        b_unit=int(stb.b_unit),
        world_ref=stb.world_ref,
        cfg=stb.cfg,
        port_dim=int(stb.port_dim),
        action_dim=int(stb.action_dim),
        total_ticks=int(stb.total_ticks),
        r_hit=float(stb.r_hit),
        r_miss=float(stb.r_miss),
        r_off=float(stb.r_off),
        obs_unit=stb.obs_unit.to(dev).contiguous(),
        target_unit=stb.target_unit.to(dev).contiguous(),
        ready_unit=stb.ready_unit.to(dev).contiguous(),
        phase_unit=phase_b,
    )


# ---------------------------------------------------------------------------
# Pure-FP32 Order-Invariant Helpers, Deterministic PCG Gumbel & State Permute
# ---------------------------------------------------------------------------

def sorted_sum4_torch(x4: torch.Tensor) -> torch.Tensor:
    """Bit-exact 5-comparator sorting network 4-way sum `(a+b)+(c+d)` matching CUDA `sorted_sum4`."""
    a = x4[..., 0]
    b = x4[..., 1]
    c = x4[..., 2]
    d = x4[..., 3]
    a1, b1 = torch.minimum(a, b), torch.maximum(a, b)
    c1, d1 = torch.minimum(c, d), torch.maximum(c, d)
    a2, c2 = torch.minimum(a1, c1), torch.maximum(a1, c1)
    b2, d2 = torch.minimum(b1, d1), torch.maximum(b1, d1)
    b3, c3 = torch.minimum(b2, c2), torch.maximum(b2, c2)
    return (a2 + b3) + (c3 + d2)


def pcg_u01_torch(
    gumbel_seed: int,
    b_eff: torch.Tensor,
    k: torch.Tensor,
    m: torch.Tensor,
) -> torch.Tensor:
    """Stateless 32-bit hash matching CUDA `pcg_u01` bit-for-bit, returning exact 23-bit float32 `u in [2^-24, 1-2^-24]`."""
    mask = 0xFFFFFFFF
    s = int(gumbel_seed) & mask
    b_i = b_eff.to(torch.int64) & mask
    k_i = k.to(torch.int64) & mask
    m_i = m.to(torch.int64) & mask

    x0 = (s * 747796405 + 1274126177) & mask
    x = x0 ^ ((b_i * 374761393) & mask)
    x = (((x >> 16) ^ x) * 0x45D9F3B) & mask
    x = x ^ (((k_i * 668265263) + (m_i * 1597334677)) & mask)
    x = (((x >> 16) ^ x) * 0x45D9F3B) & mask
    x = ((x >> 16) ^ x) & mask
    return ((x >> 9).to(torch.float32) + 0.5) * (1.0 / 8388608.0)


def init_v10b_state(dev_bufs: dict[str, Any], *, r_off: float = 0.0) -> dict[str, torch.Tensor]:
    """Allocate fresh V10-B adult rollout state buffers (`r_bar` initialized strictly to `r_off`)."""
    w0 = dev_bufs["W0"]
    dev = w0.device
    b_size = int(dev_bufs["b_size"])
    n_tis = int(dev_bufs["n_tis"])
    return {
        "W": w0.clone(),
        "e": torch.zeros((b_size, n_tis, K_IN), dtype=torch.float32, device=dev),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev),
        "r_bar": torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=dev),
    }


def map_v10b_target(
    tgt: torch.Tensor,
    action_perm: torch.Tensor,
    readout_mode: int | str,
) -> torch.Tensor:
    """Map 4-class target actions under motor port permutation `action_perm` for `ro4_*` or `ro2_sign`."""
    _, ro_id, a_ports = normalize_readout(readout_mode)
    ap = action_perm.to(device=tgt.device, dtype=torch.long)
    if int(ap.numel()) != a_ports:
        raise ValueError(f"Expected action_perm of length {a_ports} for readout_mode={ro_id}, got {ap.numel()}")
    if ro_id == 1:
        # ro2_sign: act = 2*(u0>0) + (u1>0); swapping ports swaps bit 0 and bit 1
        if int(ap[0].item()) == 0 and int(ap[1].item()) == 1:
            return tgt.clone()
        return ((tgt & 1) << 1) | ((tgt >> 1) & 1)
    inv_ap = torch.argsort(ap)
    return inv_ap[tgt.to(torch.long)]


def permute_v10b_state_and_params(
    dev_bufs: dict[str, Any],
    *,
    state_bufs: dict[str, torch.Tensor] | None = None,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    """Permute sensory ports S and motor ports M identically across `dev_bufs` (and optional `state_bufs`)."""
    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    a_ports = int(dev_bufs["a_ports"])
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    if int(pp.numel()) != P_DIM or int(ap.numel()) != a_ports:
        raise ValueError(f"Expected port_perm({P_DIM}) and action_perm({a_ports}), got {pp.numel()}, {ap.numel()}")

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    tis_perm = torch.cat([mid_ar, n_mid + ap], dim=0)
    src_perm = torch.cat([pp, P_DIM + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(torch.long)
    type_old = nb_old & (~0xFFF)
    src_new = inv_src[src_old]
    nb_new = (type_old | src_new)[:, tis_perm, :].contiguous()

    w_mod_old = dev_bufs["W_mod_in"]
    w_mod_new = w_mod_old.clone()
    w_mod_new[:, :, :a_ports] = w_mod_old[:, :, ap]

    dev_p: dict[str, Any] = dict(dev_bufs)
    dev_p["pos_src"] = dev_bufs["pos_src"][:, src_perm, :].contiguous()
    dev_p["cell_type_src"] = dev_bufs["cell_type_src"][:, src_perm].contiguous()
    dev_p["nb_pk"] = nb_new
    dev_p["W0"] = dev_bufs["W0"][:, tis_perm, :].contiguous()
    dev_p["W_mod_in"] = w_mod_new.contiguous()
    for kn in ("a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
        dev_p[kn] = dev_bufs[kn][:, tis_perm].contiguous()

    sb_p: dict[str, torch.Tensor] | None = None
    if state_bufs is not None:
        sb_p = {}
        for k, v in state_bufs.items():
            if k in ("W", "e"):
                sb_p[k] = v[:, tis_perm, :].contiguous()
            elif k in ("u", "h"):
                sb_p[k] = v[:, tis_perm].contiguous()
            else:
                sb_p[k] = v.clone()
    return dev_p, sb_p


# ---------------------------------------------------------------------------
# Pure-PyTorch Reference Rollout & Unified CUDA/Torch Dispatcher
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_v10b_rollout_torch(
    *,
    nb_pk: torch.Tensor,          # (B, N_tis, 12) int32
    W0: torch.Tensor,             # (B, N_tis, 12) float32
    W_mod_in: torch.Tensor,       # (B, N_mid, 4) float32
    a_act: torch.Tensor,          # (B, N_tis) float32
    lam_u_logit: torch.Tensor,    # (B, N_tis) float32
    eta_w: torch.Tensor,          # (B, N_tis) float32
    lam_e_tick: torch.Tensor,     # (B, N_tis) float32
    lam_w: torch.Tensor,          # (B, N_tis) float32
    d_ticks: torch.Tensor,        # (B,) int32
    lam_r: torch.Tensor,          # (B,) float32
    kappa_delta: torch.Tensor,    # (B,) float32
    beta_glob: torch.Tensor,      # (B,) float32
    temp_wta: torch.Tensor,       # (B,) float32
    obs_unit: torch.Tensor,       # (K, B_unit, 16) float32
    target_unit: torch.Tensor,    # (K, B_unit) int64/int32
    ready_unit: torch.Tensor,     # (K, B_unit) bool/uint8
    phase_unit: torch.Tensor | None = None,        # (K, B_unit) int8
    score_mask: torch.Tensor | None = None,        # (K,) uint8/bool
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    readout_mode: int = 0,
    ablate_flags: int = 0,
    shuffled_rewards: torch.Tensor | None = None,  # (K, B) float32
    gumbel_seed: int = 20261212,
    gumbel_u: torch.Tensor | None = None,          # (K, B, 4) float32 optional override
    k_start: int = 0,
    k_end: int | None = None,
    record_traces: bool = False,
    return_state: bool = False,
    state_bufs: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Exact pure-FP32 PyTorch reference implementation matching `celltype_v0_kernel.py` equation-for-equation."""
    enforce_pure_fp32()
    dev = nb_pk.device
    b_size, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    assert k_in == K_IN
    n_mid = int(W_mod_in.shape[1])
    a_ports = 2 if int(readout_mode) == 1 else 4
    assert n_tis == n_mid + a_ports
    n_src = P_DIM + n_tis
    b_unit = int(obs_unit.shape[1])
    k_tot = int(obs_unit.shape[0])
    ks = int(k_start)
    ke = k_tot if k_end is None else int(k_end)
    k_len = ke - ks

    plastic = (ablate_flags & ABL_NO_PLAST) == 0
    omit_sensory = (ablate_flags & ABL_OMIT_SENSORY) != 0
    omit_ctx = (ablate_flags & ABL_OMIT_CTX) != 0
    omit_cue1 = (ablate_flags & ABL_OMIT_CUE1) != 0
    freeze_mid_plast = (ablate_flags & ABL_FREEZE_MID_PLAST) != 0
    abl_mul = (ablate_flags & ABL_MUL) != 0
    abl_gate = (ablate_flags & ABL_GATE) != 0
    abl_inhib = (ablate_flags & ABL_INHIB) != 0
    abl_mod = (ablate_flags & ABL_MOD) != 0
    paired_halves = (ablate_flags & ABL_PAIRED_HALVES) != 0
    hold_input = (ablate_flags & ABL_HOLD_INPUT) != 0

    if state_bufs is None:
        W = W0.clone()
        e = torch.zeros((b_size, n_tis, K_IN), dtype=torch.float32, device=dev)
        u = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        r_bar = torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev)
        reward_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        score_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        dead_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        act_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    else:
        W = state_bufs["W"]
        e = state_bufs["e"]
        u = state_bufs["u"]
        h = state_bufs["h"]
        r_bar = state_bufs["r_bar"]
        reward_sum = state_bufs["reward_sum"]
        score_sum = state_bufs["score_sum"]
        dead_cnt = state_bufs["dead_cnt"]
        act_cnt = state_bufs["act_cnt"]

    rec_rew = torch.zeros((k_len, b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.zeros((k_len, b_size), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.zeros((k_len, b_size), dtype=torch.bool, device=dev) if record_traces else None

    # Pre-unpack neighbor source indices and cell-type masks once
    nb_src = (nb_pk & 0xFFF).to(torch.long)            # (B, N_tis, 12)
    nb_src_flat = nb_src.reshape(b_size, n_tis * K_IN)
    nb_type = (nb_pk >> 12) & 0x7
    is_drv = nb_type == TYPE_DRIVE
    is_mul = nb_type == TYPE_MUL
    is_gate = nb_type == TYPE_GATE
    is_inh = nb_type == TYPE_INHIB
    is_mod = nb_type == TYPE_MOD
    is_non_mod = ~is_mod

    w_idx_b = torch.arange(b_size, dtype=torch.long, device=dev) % b_unit
    d_ticks_i = d_ticks.to(device=dev, dtype=torch.int32).clamp_min(1)
    max_d = int(d_ticks_i.max().item())
    inv_d = (1.0 / d_ticks_i.to(torch.float32))[:, None, None]  # (B, 1, 1)
    om_lam_e = (1.0 - lam_e_tick)[:, :, None]                   # (B, N_tis, 1)
    zeros_obs = torch.zeros((b_size, P_DIM), dtype=torch.float32, device=dev)
    zeros_s = torch.zeros((b_size, P_DIM), dtype=torch.float32, device=dev)
    zeros_m = torch.zeros((b_size, a_ports), dtype=torch.float32, device=dev)

    # Precompute deterministic Gumbel stream for ro4_wta when not overridden
    gumbel_noise_all: torch.Tensor | None = None
    if int(readout_mode) == 2:
        if gumbel_u is not None:
            u_g = gumbel_u.to(device=dev, dtype=torch.float32)
            if int(u_g.shape[0]) == k_tot and (ks > 0 or ke < k_tot):
                u_g = u_g[ks:ke]
            gumbel_noise_all = -torch.log(-torch.log(u_g.clamp(5e-8, 1.0 - 5e-8)))
        else:
            b_eff_vec = torch.arange(b_size, dtype=torch.int64, device=dev)
            if paired_halves and (b_size % 2 == 0):
                b_eff_vec = b_eff_vec % (b_size // 2)
            k_vec = torch.arange(ks, ke, dtype=torch.int64, device=dev)
            m_vec = torch.arange(4, dtype=torch.int64, device=dev)
            u_g = pcg_u01_torch(gumbel_seed, b_eff_vec[None, :, None], k_vec[:, None, None], m_vec[None, None, :])
            gumbel_noise_all = -torch.log(-torch.log(u_g))

    shuf_full = shuffled_rewards.to(device=dev, dtype=torch.float32) if shuffled_rewards is not None else None
    sc_mask_b = score_mask.to(device=dev, dtype=torch.bool) if score_mask is not None else None
    rdy_u_bool = ready_unit.to(device=dev, dtype=torch.bool)
    tgt_u_long = target_unit.to(device=dev, dtype=torch.long)
    ph_u = phase_unit.to(device=dev, dtype=torch.int8) if phase_unit is not None else None

    for k in range(ks, ke):
        k_loc = k - ks
        # 0) Sensory frame for tick k
        if omit_sensory:
            obs_k = zeros_obs
        else:
            obs_k = obs_unit[k].index_select(0, w_idx_b)  # (B, 16)
            if ph_u is not None and (omit_ctx or omit_cue1):
                ph_k = ph_u[k].index_select(0, w_idx_b)
                zero_frame = torch.zeros((b_size,), dtype=torch.bool, device=dev)
                if omit_ctx:
                    zero_frame = zero_frame | (ph_k == PHASE_CTX)
                if omit_cue1:
                    zero_frame = zero_frame | (ph_k == PHASE_CUE1)
                if bool(zero_frame.any().item()):
                    obs_k = torch.where(zero_frame[:, None], zeros_obs, obs_k)

        # 1) Microstep loop tau = 0 .. D_b - 1
        for tau in range(max_d):
            active = tau < d_ticks_i  # (B,)
            s_cur = obs_k if (tau == 0 or hold_input) else zeros_obs
            h_src = torch.cat([s_cur, h], dim=1)  # (B, N_src)
            h_i = torch.gather(h_src, 1, nb_src_flat).view(b_size, n_tis, K_IN)
            wh = W * h_i

            # Four-pathway accumulation (Mod edges skipped in forward)
            z_drv = torch.where(is_drv, wh, 0.0).sum(dim=-1)
            z_mul = torch.zeros_like(z_drv) if abl_mul else torch.where(is_mul, wh, 0.0).sum(dim=-1)
            z_gate = torch.zeros_like(z_drv) if abl_gate else torch.where(is_gate, wh, 0.0).sum(dim=-1)
            if abl_inhib:
                z_inh = torch.zeros_like(z_drv)
            else:
                z_inh = torch.where(is_inh, W.clamp_min(0.0) * (h_i * h_i), 0.0).sum(dim=-1)

            z_eff = (1.0 + torch.tanh(z_mul)) * z_drv / (1.0 + z_inh)
            alpha = torch.sigmoid(lam_u_logit + z_gate)
            u_next = (1.0 - alpha) * u + alpha * z_eff
            h_next = torch.tanh(a_act * u_next)

            # Eligibility trace (non-Mod edges only): decay once at tau==0, accumulate (1/D)*h_j*h_i every microstep
            e_base = torch.where(is_non_mod, e * om_lam_e, 0.0) if tau == 0 else e
            e_next = torch.where(is_non_mod, e_base + inv_d * (h_next[:, :, None] * h_i), 0.0)

            if max_d == 1 or bool(active.all().item()):
                u = u_next
                h = h_next
                e = e_next
            else:
                a2 = active[:, None]
                a3 = active[:, None, None]
                u = torch.where(a2, u_next, u)
                h = torch.where(a2, h_next, h)
                e = torch.where(a3, e_next, e)

        # 2) End-of-tick motor readout + zero-dark hard gate
        u_m = u[:, n_mid : n_mid + a_ports]  # (B, a_ports)
        u_fin = torch.isfinite(u_m).all(dim=-1)
        u_max_abs = u_m.abs().amax(dim=-1)
        valid_act = u_fin & (u_max_abs > 0.0)

        d_m = torch.zeros((b_size, 4), dtype=torch.float32, device=dev)
        if int(readout_mode) == 0:
            # ro4_direct: argmax u_m, d_m = one_hot - 0.25
            act_raw = torch.argmax(u_m, dim=-1)
            one_hot = torch.nn.functional.one_hot(act_raw, num_classes=4).to(torch.float32)
            d_m = torch.where(valid_act[:, None], one_hot - 0.25, 0.0)
        elif int(readout_mode) == 1:
            # ro2_sign: act = 2*(u0>0) + (u1>0), d_m = sign(u_m) in {+1, -1}
            pos0 = u_m[:, 0] > 0.0
            pos1 = u_m[:, 1] > 0.0
            act_raw = pos0.to(torch.long) * 2 + pos1.to(torch.long)
            sgn = torch.where(u_m > 0.0, 1.0, -1.0)
            d_m[:, :2] = torch.where(valid_act[:, None], sgn, 0.0)
        else:
            # ro4_wta: order-invariant algebraic softmax + deterministic Gumbel-Max
            u_mean = 0.25 * sorted_sum4_torch(u_m)
            s_m = (u_m - u_mean[:, None]) / temp_wta[:, None].clamp_min(1e-6)
            phi_m = (1.0 + s_m * torch.rsqrt(1.0 + s_m * s_m))
            phi_m = phi_m * phi_m
            phi_sum = sorted_sum4_torch(phi_m)
            p_m = phi_m / phi_sum[:, None]
            assert gumbel_noise_all is not None
            g_k = gumbel_noise_all[k_loc]  # (B, 4)
            logits_g = torch.log(p_m.clamp_min(1e-20)) + g_k
            act_raw = torch.argmax(logits_g, dim=-1)
            one_hot = torch.nn.functional.one_hot(act_raw, num_classes=4).to(torch.float32)
            d_m = torch.where(valid_act[:, None], one_hot - p_m, 0.0)

        act = torch.where(valid_act, act_raw, torch.full_like(act_raw, -1))

        # 3) Environment settlement
        rdy_k = rdy_u_bool[k].index_select(0, w_idx_b)
        tgt_k = tgt_u_long[k].index_select(0, w_idx_b)
        is_hit = rdy_k & valid_act & (act == tgt_k)

        r_true = torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev)
        r_true = torch.where(rdy_k & is_hit, float(r_hit), r_true)
        r_true = torch.where(rdy_k & (~is_hit), float(r_miss), r_true)

        reward_sum = reward_sum + r_true
        if sc_mask_b is not None and bool(sc_mask_b[k].item()):
            score_sum = score_sum + torch.where(rdy_k, r_true, 0.0)
        act_cnt = act_cnt + rdy_k.to(torch.float32)
        dead_cnt = dead_cnt + (rdy_k & (~valid_act)).to(torch.float32)

        if record_traces:
            assert rec_rew is not None and rec_cm is not None and rec_ht is not None
            rec_rew[k_loc] = r_true
            rec_cm[k_loc] = rdy_k
            rec_ht[k_loc] = is_hit

        # 4) Settlement-tick plasticity (strictly when plastic & rdy_k & valid_act)
        if plastic:
            do_up = rdy_k & valid_act
            if bool(do_up.any().item()):
                r_eff = shuf_full[k] if shuf_full is not None else r_true
                delta = torch.tanh(kappa_delta * (r_eff - r_bar))
                r_bar = torch.where(do_up, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)

                # Mod-cell feedback h_mod_eff (non-Mod rows have W_mod_in == 0 -> exact 0)
                if abl_mod:
                    h_mod_mid = torch.zeros((b_size, n_mid), dtype=torch.float32, device=dev)
                else:
                    if a_ports == 4:
                        s_mod = sorted_sum4_torch(W_mod_in * d_m[:, None, :])  # (B, n_mid)
                    else:
                        s_mod = W_mod_in[:, :, 0] * d_m[:, None, 0] + W_mod_in[:, :, 1] * d_m[:, None, 1]
                    h_mod_mid = torch.tanh(a_act[:, :n_mid] * s_mod)
                h_mod_src = torch.cat([zeros_s, h_mod_mid, zeros_m], dim=1)  # (B, N_src)
                h_mod_i = torch.gather(h_mod_src, 1, nb_src_flat).view(b_size, n_tis, K_IN)
                z_mod = torch.where(is_mod, W * h_mod_i, 0.0).sum(dim=-1)    # (B, N_tis)

                # Local credit signal L_j
                l_mid = delta[:, None] * (beta_glob[:, None] + torch.tanh(z_mod[:, :n_mid]))
                if int(readout_mode) == 1:
                    l_mot = delta[:, None].expand(b_size, a_ports)
                else:
                    l_mot = delta[:, None] * d_m[:, :a_ports]
                l_tis = torch.cat([l_mid, l_mot], dim=1)  # (B, N_tis)

                # Weight update (Mod edges stay frozen; Inhib edges clamped >= 0; optional freeze_mid_plast)
                w_cand = (1.0 - lam_w[:, :, None] * (h * h)[:, :, None]) * W + eta_w[:, :, None] * torch.tanh(
                    l_tis[:, :, None] * e
                )
                w_cand = torch.where(is_inh, w_cand.clamp_min(0.0), w_cand)
                up_mask = do_up[:, None, None] & is_non_mod
                if freeze_mid_plast:
                    mot_only = torch.zeros((1, n_tis, 1), dtype=torch.bool, device=dev)
                    mot_only[:, n_mid:, :] = True
                    up_mask = up_mask & mot_only
                W = torch.where(up_mask, w_cand, W)

    if state_bufs is not None:
        state_bufs["W"].copy_(W)
        state_bufs["e"].copy_(e)
        state_bufs["u"].copy_(u)
        state_bufs["h"].copy_(h)
        state_bufs["r_bar"].copy_(r_bar)
        state_bufs["reward_sum"].copy_(reward_sum)
        state_bufs["score_sum"].copy_(score_sum)
        state_bufs["dead_cnt"].copy_(dead_cnt)
        state_bufs["act_cnt"].copy_(act_cnt)

    out: dict[str, Any] = {
        "reward_sum": reward_sum,
        "score_sum": score_sum,
        "dead_cnt": dead_cnt,
        "act_cnt": act_cnt,
        "rec_rew": rec_rew,
        "rec_cm": rec_cm,
        "rec_ht": rec_ht,
        "backend": "torch",
    }
    if return_state:
        out["W"] = W
        out["e"] = e
        out["u"] = u
        out["h"] = h
        out["r_bar"] = r_bar
    return out


def _try_import_v10b_kernel() -> Any | None:
    try:
        from experiments.evo.brains import celltype_v0_kernel as k10b

        return k10b
    except ImportError:
        return None


def run_v10b_rollout(
    dev_bufs: dict[str, Any],
    stream: Any,
    *,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_inhib: bool = False,
    ablate_mod: bool = False,
    paired_halves: bool = False,
    input_mode: str | None = None,
    score_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    gumbel_seed: int = 20261212,
    gumbel_u: torch.Tensor | None = None,
    k_start: int = 0,
    k_end: int | None = None,
    record_traces: bool = False,
    return_state: bool = False,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Unified V10-B rollout dispatcher: runs NVRTC CUDA kernel on CUDA when available, or pure-FP32 PyTorch reference."""
    im = str(getattr(stream, "input_mode", "pulse") if input_mode is None else input_mode).strip().lower()
    flags = pack_ablate_flags(
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_mul=ablate_mul,
        ablate_gate=ablate_gate,
        ablate_inhib=ablate_inhib,
        ablate_mod=ablate_mod,
        paired_halves=paired_halves,
        input_mode=im,
    )
    dev = dev_bufs["nb_pk"].device
    b_req = str(backend).strip().lower()
    use_cuda = False
    k10b = None
    if b_req in ("cuda", "nvrtc"):
        if dev.type != "cuda":
            raise RuntimeError(f"backend={backend!r} requested, but tensors are on {dev}")
        k10b = _try_import_v10b_kernel()
        if k10b is None:
            raise ImportError("celltype_v0_kernel.py is not available for backend='cuda'")
        use_cuda = True
    elif b_req == "auto":
        if dev.type == "cuda":
            k10b = _try_import_v10b_kernel()
            use_cuda = k10b is not None
    elif b_req not in ("torch", "pytorch", "cpu"):
        raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'cuda', or 'torch'")

    ks = int(k_start)
    ke = int(stream.total_ticks) if k_end is None else int(k_end)
    obs_u = stream.obs_unit[ks:ke] if (ks > 0 or ke < int(stream.total_ticks)) else stream.obs_unit
    tgt_u = stream.target_unit[ks:ke] if (ks > 0 or ke < int(stream.total_ticks)) else stream.target_unit
    rdy_u = stream.ready_unit[ks:ke] if (ks > 0 or ke < int(stream.total_ticks)) else stream.ready_unit
    ph_u = getattr(stream, "phase_unit", None)
    if ph_u is not None and (ks > 0 or ke < int(stream.total_ticks)):
        ph_u = ph_u[ks:ke]
    sm_u = score_mask[ks:ke] if (score_mask is not None and (ks > 0 or ke < int(stream.total_ticks))) else score_mask
    shuf_u = (
        shuffled_rewards[ks:ke]
        if (shuffled_rewards is not None and int(shuffled_rewards.shape[0]) == int(stream.total_ticks) and (ks > 0 or ke < int(stream.total_ticks)))
        else shuffled_rewards
    )
    gumbel_u_eff = (
        gumbel_u[ks:ke]
        if (gumbel_u is not None and int(gumbel_u.shape[0]) == int(stream.total_ticks) and (ks > 0 or ke < int(stream.total_ticks)))
        else gumbel_u
    )

    if use_cuda and k10b is not None:
        if ks != 0:
            raise ValueError("CUDA full-rollout entry expects k_start==0 (slice stream before calling or use backend='torch')")
        res = k10b.run_v10b_rollout_cuda(
            nb_pk=dev_bufs["nb_pk"],
            W0=dev_bufs["W0"],
            W_mod_in=dev_bufs["W_mod_in"],
            a_act=dev_bufs["a_act"],
            lam_u_logit=dev_bufs["lam_u_logit"],
            eta_w=dev_bufs["eta_w"],
            lam_e_tick=dev_bufs["lam_e_tick"],
            lam_w=dev_bufs["lam_w"],
            d_ticks=dev_bufs["d_ticks"],
            lam_r=dev_bufs["lam_r"],
            kappa_delta=dev_bufs["kappa_delta"],
            beta_glob=dev_bufs["beta_glob"],
            temp_wta=dev_bufs["temp_wta"],
            obs_unit=obs_u.contiguous(),
            target_unit=tgt_u.contiguous(),
            ready_unit=rdy_u.contiguous(),
            phase_unit=ph_u.contiguous() if ph_u is not None else None,
            score_mask=sm_u.contiguous() if sm_u is not None else None,
            r_hit=float(stream.r_hit),
            r_miss=float(stream.r_miss),
            r_off=float(stream.r_off),
            readout_mode=int(dev_bufs["readout_mode"]),
            ablate_flags=int(flags),
            shuffled_rewards=shuf_u.contiguous() if shuf_u is not None else None,
            gumbel_seed=int(gumbel_seed),
            gumbel_u=gumbel_u_eff.contiguous() if gumbel_u_eff is not None else None,
            input_mode=im,
            gpu_profile=str(gpu_profile),
            chunk_trials=chunk_trials,
            record_traces=bool(record_traces),
            return_state=bool(return_state),
        )
        res.setdefault("backend", "cuda")
        return res

    return run_v10b_rollout_torch(
        nb_pk=dev_bufs["nb_pk"],
        W0=dev_bufs["W0"],
        W_mod_in=dev_bufs["W_mod_in"],
        a_act=dev_bufs["a_act"],
        lam_u_logit=dev_bufs["lam_u_logit"],
        eta_w=dev_bufs["eta_w"],
        lam_e_tick=dev_bufs["lam_e_tick"],
        lam_w=dev_bufs["lam_w"],
        d_ticks=dev_bufs["d_ticks"],
        lam_r=dev_bufs["lam_r"],
        kappa_delta=dev_bufs["kappa_delta"],
        beta_glob=dev_bufs["beta_glob"],
        temp_wta=dev_bufs["temp_wta"],
        obs_unit=stream.obs_unit,
        target_unit=stream.target_unit,
        ready_unit=stream.ready_unit,
        phase_unit=getattr(stream, "phase_unit", None),
        score_mask=score_mask,
        r_hit=float(stream.r_hit),
        r_miss=float(stream.r_miss),
        r_off=float(stream.r_off),
        readout_mode=int(dev_bufs["readout_mode"]),
        ablate_flags=int(flags),
        shuffled_rewards=shuffled_rewards,
        gumbel_seed=int(gumbel_seed),
        gumbel_u=gumbel_u,
        k_start=ks,
        k_end=ke,
        record_traces=bool(record_traces),
        return_state=bool(return_state),
    )


# ---------------------------------------------------------------------------
# Candidate Evaluation, 12-Probe Blind Eval, Preflight & Meta4i-v3 Training
# ---------------------------------------------------------------------------

def _suggest_max_eval_b(device: torch.device, n_mid: int, gpu_profile: str = "auto") -> int:
    if device.type != "cuda":
        return 64
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    gp = str(gpu_profile).strip().lower()
    is_sm120 = (gp == "sm120") or (gp == "auto" and int(props.major) >= 12)
    base = 1024 if is_sm120 else 512
    scale = max(1.0, float(n_mid) / float(DEFAULT_N_MID))
    return max(32, int(base // scale))


def eval_v10b_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: V10BStream,
    score_mask: torch.Tensor,
    readout: str = "ro4_direct",
    allowed_types: tuple[int, ...] = (0, 1, 2, 3, 4),
    n_mid: int = DEFAULT_N_MID,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device,
) -> torch.Tensor:
    """Evaluate 425D V10-B candidates in LPT-sorted waves by descending `d_ticks`."""
    enforce_pure_fp32()
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    g_can = canonicalize_nuclei_by_x(cand_vecs.to(dtype=torch.float32))
    dec = decode_v10b_genome(g_can)
    d_cands = dec["d_ticks"]
    fin_mask = torch.isfinite(g_can).all(dim=-1)
    for k, v in dec.items():
        if k != "d_ticks":
            v_fin = torch.isfinite(v)
            while v_fin.ndim > fin_mask.ndim:
                v_fin = v_fin.all(dim=-1)
            fin_mask = fin_mask & v_fin
    valid_mask = fin_mask & (d_cands <= int(max_d_ticks))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores

    order_local = torch.argsort(d_cands[valid_idx], descending=True, stable=True)
    sorted_idx = valid_idx[order_local]
    cand_sorted = g_can[sorted_idx]

    w_per_cand = n_reps * n_dev
    max_eval_b = _suggest_max_eval_b(device, n_mid, gpu_profile=gpu_profile)
    max_cands_launch = max(1, max_eval_b // w_per_cand)
    ready_cnt_u = (stream_dev.ready_unit.bool() & score_mask[:, None].bool()).to(torch.float32).sum(dim=0).clamp_min(1.0)

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        ed = min(v_tot, st + max_cands_launch)
        c_sub = cand_sorted[st:ed]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V10B_DIM).reshape(b_tot, V10B_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]

        dev_b = develop_v10b_batch(
            batched_g,
            birth_seeds=b_seeds_flat,
            n_mid=n_mid,
            readout=readout,
            allowed_types=allowed_types,
            device=device,
        )
        res = run_v10b_rollout(
            dev_b,
            stream_dev,
            plastic=True,
            input_mode=input_mode,
            score_mask=score_mask,
            record_traces=False,
            return_state=False,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
        )
        raw_ret = (
            (res["score_sum"].reshape(k_c, n_reps, n_dev) / ready_cnt_u[None, None, :])
            .reshape(k_c, w_per_cand)
            .detach()
            .cpu()
            .to(torch.float32)
        )
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    return scores


def eval_v10b_on_stream(
    *,
    genome: torch.Tensor,
    stream: V10BStream,
    readout: str = "ro4_direct",
    allowed_types: tuple[int, ...] = (0, 1, 2, 3, 4),
    n_mid: int = DEFAULT_N_MID,
    eval_reps: int = 4,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    freeze_mid_plast: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_inhib: bool = False,
    ablate_mod: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    input_mode: str | None = None,
    gumbel_seed: int = 20261212,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a single 425D V10-B genome on a given world stream with any ablation flag combination."""
    dev = stream.device if device is None else torch.device(device)
    n_w = int(stream.b_unit)
    reps = int(eval_reps)
    b_tot = n_w * reps
    g_can = canonicalize_nuclei_by_x(genome.to(device=dev, dtype=torch.float32))
    g_bat = g_can[None, :].expand(b_tot, V10B_DIM).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(reps) for w in range(n_w)]

    dev_b = develop_v10b_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=n_mid,
        readout=readout,
        allowed_types=allowed_types,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=dev,
    )
    res = run_v10b_rollout(
        dev_b,
        stream,
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_mul=ablate_mul,
        ablate_gate=ablate_gate,
        ablate_inhib=ablate_inhib,
        ablate_mod=ablate_mod,
        input_mode=input_mode,
        shuffled_rewards=shuffled_rewards,
        gumbel_seed=gumbel_seed,
        record_traces=True,
        return_state=False,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
    )
    rec_rew = res["rec_rew"]
    rec_cm = res["rec_cm"]
    rec_ht = res["rec_ht"]
    pw = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    metrics_keys = list(pw[0].keys())
    per_rep_world: dict[str, list[list[float]]] = {
        k: [[float(pw[r * n_w + wi][k]) for wi in range(n_w)] for r in range(reps)]
        for k in metrics_keys
    }
    world_means: dict[str, list[float]] = {k: [] for k in metrics_keys}
    for wi in range(n_w):
        for k in metrics_keys:
            vals = [per_rep_world[k][r][wi] for r in range(reps)]
            world_means[k].append(float(np.mean(vals)))
    ddof = 1 if n_w > 1 else 0
    summary = {
        k: {"mean": round(float(np.mean(v)), 5), "std": round(float(np.std(v, ddof=ddof)), 5)}
        for k, v in world_means.items()
    }
    dev_stats = compute_v10b_dev_stats(dev_b)
    return {
        "summary": summary,
        "world_means": world_means,
        "per_rep_world": per_rep_world,
        "rec_rew": rec_rew,
        "dev_stats": dev_stats,
        "dead_motor_frac": round(float(res["dead_cnt"].sum().item() / max(1.0, float(rec_cm.sum().item()))), 5),
        "backend": res.get("backend", backend),
    }


def evaluate_v10b_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    readout: str | None = None,
    port_mode: str | None = None,
    allowed_types: tuple[int, ...] | list[int] | None = None,
    world_tag: str = "ep3_a4",
    eval_seeds: list[int] | tuple[int, ...] = EVAL_WORLD_SEEDS,
    eval_reps: int = 4,
    abl_reps: int = 2,
    n_mid: int = DEFAULT_N_MID,
    era_short: int = 1200,
    era_long: int = 2400,
    input_mode: str = "pulse",
    run_1200: bool = True,
    run_2400: bool = True,
    run_ablations: bool = True,
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Full V10-B blind evaluation (`1200/2400` dual horizons + 12 causal probes + developmental cell-type diagnostics)."""
    if arm is not None:
        cell_mode, ro_a, pm_a, allow_a = parse_v10b_arm(arm)
        eff_ro = ro_a if readout is None else str(readout)
        eff_pm = pm_a if port_mode is None else str(port_mode)
        eff_allow = allow_a if allowed_types is None else tuple(int(x) for x in allowed_types)
    else:
        cell_mode = "custom"
        eff_ro = "ro4_direct" if readout is None else str(readout)
        eff_pm = "typed" if port_mode is None else str(port_mode)
        eff_allow = (0, 1, 2, 3, 4) if allowed_types is None else tuple(int(x) for x in allowed_types)

    ro_name, _, a_ports = normalize_readout(eff_ro)
    dev = torch.device(device)
    primary_m = "mix_exam_acc" if str(world_tag).strip().lower() == "ep3_a4" else "commit_acc"
    t0 = time.perf_counter()

    g = canonicalize_nuclei_by_x(genome.to(dtype=torch.float32).detach().cpu())
    out: dict[str, Any] = {
        "config": {
            "arm": arm,
            "cell_mode": cell_mode,
            "readout": ro_name,
            "port_mode": eff_pm,
            "allowed_types": list(eff_allow),
            "n_mid": int(n_mid),
            "a_ports": a_ports,
            "world": str(world_tag),
            "input_mode": str(input_mode),
            "eval_seeds": [int(s) for s in eval_seeds],
            "eval_reps": int(eval_reps),
            "abl_reps": int(abl_reps),
            "era_short": int(era_short),
            "era_long": int(era_long),
        },
        "primary_metric": primary_m,
        "raw_genome": [round(float(x), 6) for x in g.tolist()],
    }

    if run_1200:
        st_12 = build_v10b_stream(
            world_tag, eval_seeds, era_len=int(era_short), port_mode=eff_pm,
            a_ports=a_ports, input_mode=input_mode, device=dev,
        )
        e12 = eval_v10b_on_stream(
            genome=g, stream=st_12, readout=ro_name, allowed_types=eff_allow, n_mid=n_mid,
            eval_reps=eval_reps, input_mode=input_mode, chunk_trials=chunk_trials,
            gpu_profile=gpu_profile, backend=backend, device=dev,
        )
        out["eval_1200"] = e12["summary"]
        out["dead_motor_frac_1200"] = e12["dead_motor_frac"]
        out["dev_stats"] = e12["dev_stats"]

    if run_2400 or run_ablations:
        st_24 = build_v10b_stream(
            world_tag, eval_seeds, era_len=int(era_long), port_mode=eff_pm,
            a_ports=a_ports, input_mode=input_mode, device=dev,
        )
        e24 = eval_v10b_on_stream(
            genome=g, stream=st_24, readout=ro_name, allowed_types=eff_allow, n_mid=n_mid,
            eval_reps=eval_reps, input_mode=input_mode, chunk_trials=chunk_trials,
            gpu_profile=gpu_profile, backend=backend, device=dev,
        )
        out["eval_2400"] = e24["summary"]
        out["dead_motor_frac_2400"] = e24["dead_motor_frac"]
        out["dev_stats"] = e24["dev_stats"]

        if run_ablations:
            n_eval = int(st_24.b_unit)
            eff_ar = min(int(abl_reps), int(eval_reps))
            perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(seed_tag))
            shuf_r = e24["rec_rew"][:, : eff_ar * n_eval].clone()
            for wi in range(n_eval):
                rdy_idx = torch.nonzero(st_24.ready_unit[:, wi], as_tuple=False).squeeze(-1)
                if rdy_idx.numel() > 1:
                    for rep in range(eff_ar):
                        col = rep * n_eval + wi
                        p_r = torch.randperm(int(rdy_idx.numel()), generator=perm_gen).to(dev)
                        shuf_r[rdy_idx, col] = shuf_r[rdy_idx[p_r], col]

            abl_specs: dict[str, dict[str, Any]] = {
                "no_plast": dict(plastic=False),
                "shuf_rew": dict(shuffled_rewards=shuf_r),
                "omit_sens": dict(omit_sensory=True),
                "omit_ctx": dict(omit_ctx=True),
                "omit_cue1": dict(omit_cue1=True),
                "euclid_topo": dict(euclid_topo=True),
                "freeze_mid_plast": dict(freeze_mid_plast=True),
                "ablate_mul": dict(ablate_mul=True),
                "ablate_gate": dict(ablate_gate=True),
                "ablate_inhib": dict(ablate_inhib=True),
                "ablate_mod": dict(ablate_mod=True),
            }
            abl_24: dict[str, Any] = {}
            # Strictly pair ablations & tax_neg005 against the exact same first `eff_ar` birth-seed reps of e24
            base_24_abl = np.mean(np.asarray(e24["per_rep_world"][primary_m][:eff_ar], dtype=np.float64), axis=0)
            for aname, kw in abl_specs.items():
                er = eval_v10b_on_stream(
                    genome=g, stream=st_24, readout=ro_name, allowed_types=eff_allow, n_mid=n_mid,
                    eval_reps=eff_ar, input_mode=input_mode, chunk_trials=chunk_trials,
                    gpu_profile=gpu_profile, backend=backend, device=dev, **kw,
                )
                arr = np.array(er["world_means"][primary_m], dtype=np.float64)
                diff = arr - base_24_abl
                p_ex = float(cstats.exact_paired_sign_perm_pvalue(diff))
                abl_24[aname] = {
                    primary_m: er["summary"][primary_m]["mean"],
                    "delta": round(float(diff.mean()), 5),
                    "p_exact": round(p_ex, 6),
                    "dead_motor_frac": er["dead_motor_frac"],
                }

            # 12th probe: tax_neg005 exact reward-shift invariance
            st_tax = build_v10b_stream(
                world_tag, eval_seeds, era_len=int(era_long), port_mode=eff_pm,
                a_ports=a_ports, input_mode=input_mode, reward_offset=-0.05, device=dev,
            )
            e_tax = eval_v10b_on_stream(
                genome=g, stream=st_tax, readout=ro_name, allowed_types=eff_allow, n_mid=n_mid,
                eval_reps=eff_ar, input_mode=input_mode, chunk_trials=chunk_trials,
                gpu_profile=gpu_profile, backend=backend, device=dev,
            )
            arr_tax = np.array(e_tax["world_means"][primary_m], dtype=np.float64)
            diff_tax = arr_tax - base_24_abl
            abl_24["tax_neg005"] = {
                primary_m: e_tax["summary"][primary_m]["mean"],
                "delta": round(float(diff_tax.mean()), 5),
                "max_world_abs_diff": round(float(np.max(np.abs(diff_tax))), 6),
                "p_exact": round(float(cstats.exact_paired_sign_perm_pvalue(diff_tax)), 6),
                "dead_motor_frac": e_tax["dead_motor_frac"],
            }
            out["ablations_2400"] = abl_24

    ds = out["dev_stats"]
    out["node_frac"] = ds["node_frac"]
    out["edge_frac"] = ds["edge_frac"]
    out["ctx_zone_types"] = ds["ctx_zone_types"]
    out["obs_zone_types"] = ds["obs_zone_types"]
    out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


def preflight_verify_v10b(
    device: torch.device | str = "cuda",
    *,
    world_tag: str = "ep3_a4",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    check_cuda_parity: bool = True,
) -> dict[str, Any]:
    """Stage-0 hard gate preflight: zero-degeneracy, canonicalization, topology, 3-readout parity/spill, dark=0, tax=0, dual_perm=0, scale 384/768/1152."""
    enforce_pure_fp32()
    dev = torch.device(device)
    props_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"\n=== PREFLIGHT V10-B (425D 5-Cell-Type | world={world_tag} | device={dev} [{props_name}]) ===", flush=True)
    report: dict[str, Any] = {"device": str(dev), "gpu_name": props_name}

    # 1) Zero-degenerate Euclidean pure Drive check
    g_deg = make_v10b_zero_degenerate_genome()
    d_full = develop_v10b_batch(g_deg, birth_seeds=[42], n_mid=DEFAULT_N_MID, readout="ro4_direct", device=dev)
    d_euc = develop_v10b_batch(g_deg, birth_seeds=[42], n_mid=DEFAULT_N_MID, readout="ro4_direct", euclid_topo=True, zero_birth_mu=True, device=dev)
    assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
    assert bool((d_full["cell_type_src"] == TYPE_DRIVE).all().item())
    assert d_full["s_to_m_shortcuts"] == 0 and d_full["s_out_min"] >= 1
    print(f"  [1] zero-degeneracy & topology: s_to_m=0, s_out_min={d_full['s_out_min']}, pure_drive=True PASS", flush=True)

    # 2) canonicalize_nuclei_by_x zero-drift check on 4 heterogeneous non-chaotic 5-type organisms
    rng = torch.Generator(device="cpu").manual_seed(20261212)
    lo, hi = make_wide_v10b_bounds()
    g_lhs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng)
    g_base = init_v10b_genome()
    g_rand = g_base[None, :].repeat(4, 1)
    g_rand[:, 0] = torch.tensor([math.log(6.0), math.log(8.0), math.log(10.0), math.log(12.0)], dtype=torch.float32)
    g_rand[:, 1] = torch.tensor([math.log(0.75), math.log(0.95), math.log(1.10), math.log(0.85)], dtype=torch.float32)
    g_rand[:, 2] = torch.tensor([math.log(0.90), math.log(1.10), math.log(0.80), math.log(1.05)], dtype=torch.float32)
    g_rand[:, 3] = torch.tensor([-0.3, 0.0, 0.4, -0.1], dtype=torch.float32)
    g_rand[:, 4] = torch.tensor([math.log(0.05), math.log(0.08), math.log(0.04), math.log(0.06)], dtype=torch.float32)
    g_rand[:, 9] = torch.tensor([0.8, 1.0, 1.2, 0.5], dtype=torch.float32)
    g_rand[:, OFF_NUC:OFF_CELL] = g_base[OFF_NUC:OFF_CELL] + 0.15 * torch.randn((4, OFF_CELL - OFF_NUC), generator=rng)
    g_rand[:, OFF_CELL:] = g_lhs[:, OFF_CELL:] * 0.5
    # Ensure all 5 cell types are well-represented across the 4 preflight organisms
    g_rand[:, OFF_WTYPE + 5 * Z_CELL_DIM : OFF_WIRE] = torch.tensor([0.2, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    g_rand = canonicalize_nuclei_by_x(g_rand)
    g0 = g_rand[0]
    perm_n = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    g_shuf = g0.clone()
    g_shuf[OFF_NUC:OFF_CELL] = g_shuf[OFF_NUC:OFF_CELL].view(N_NUCLEI, NUC_DIM)[perm_n].reshape(-1)
    w1c = g_shuf[OFF_CELL : OFF_CELL + 36].view(CELL_HID_DIM, CELL_IN_DIM).clone()
    w1c[:, 1:5] = w1c[:, 1:5][:, perm_n]
    g_shuf[OFF_CELL : OFF_CELL + 36] = w1c.reshape(-1)
    d_c1 = develop_v10b_batch(g0, birth_seeds=[77], n_mid=DEFAULT_N_MID, readout="ro4_direct", device=dev)
    d_c2 = develop_v10b_batch(g_shuf, birth_seeds=[77], n_mid=DEFAULT_N_MID, readout="ro4_direct", device=dev)
    assert int((d_c1["nb_pk"] != d_c2["nb_pk"]).sum().item()) == 0
    assert float((d_c1["W0"] - d_c2["W0"]).abs().max().item()) == 0.0
    assert float((d_c1["W_mod_in"] - d_c2["W_mod_in"]).abs().max().item()) == 0.0
    print("  [2] canonicalize_nuclei_by_x exact invariance: nb_diff=0, W0_diff=0.0, W_mod_diff=0.0 PASS", flush=True)

    # 3) All 3 readouts: dark=0, tax_neg005=0, dual_perm=0 (+ CUDA vs Torch parity if CUDA available)
    k_p = 40
    st_base = build_v10b_stream(world_tag, [5101, 5102, 5103, 5104], era_len=60, port_mode="typed", input_mode=input_mode, device=dev)
    st_tax = build_v10b_stream(world_tag, [5101, 5102, 5103, 5104], era_len=60, port_mode="typed", input_mode=input_mode, reward_offset=-0.05, device=dev)
    k10b = _try_import_v10b_kernel() if (check_cuda_parity and dev.type == "cuda") else None
    parity_report: dict[str, Any] = {}

    for ro_name in READOUT_NAMES:
        _, ro_mode, ap_len = normalize_readout(ro_name)
        db = develop_v10b_batch(g_rand, birth_seeds=[101, 102, 103, 104], n_mid=DEFAULT_N_MID, readout=ro_name, device=dev)
        # 3a) Zero-dark self-ignition check
        r_dk = run_v10b_rollout(
            db, st_base, k_end=k_p, plastic=True, omit_sensory=True, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend="cuda" if k10b is not None else "torch",
        )
        assert float(r_dk["h"].abs().max().item()) == 0.0
        assert float(r_dk["u"].abs().max().item()) == 0.0
        assert int(r_dk["rec_ht"].sum().item()) == 0

        # 3b) tax_neg005 exact shift invariance
        r_b0 = run_v10b_rollout(
            db, st_base, k_end=k_p, plastic=True, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend="cuda" if k10b is not None else "torch",
        )
        r_tx = run_v10b_rollout(
            db, st_tax, k_end=k_p, plastic=True, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend="cuda" if k10b is not None else "torch",
        )
        tax_hit_diff = int((r_b0["rec_ht"] ^ r_tx["rec_ht"]).sum().item())
        tax_w_diff = float((r_b0["W"] - r_tx["W"]).abs().max().item())
        assert tax_hit_diff == 0 and tax_w_diff < 1e-5, (ro_name, tax_hit_diff, tax_w_diff)

        # 3c) Pure-FP32 dual_perm equivariance
        pp = torch.randperm(P_DIM, generator=rng).to(dev)
        ap = torch.tensor([1, 0], dtype=torch.long, device=dev) if ap_len == 2 else torch.tensor([2, 0, 3, 1], dtype=torch.long, device=dev)
        db_p, _ = permute_v10b_state_and_params(db, port_perm=pp, action_perm=ap)
        st_p = V10BStream(
            **{
                **st_base.__dict__,
                "obs_unit": st_base.obs_unit[:, :, pp].contiguous(),
                "target_unit": map_v10b_target(st_base.target_unit, ap, ro_mode).contiguous(),
            }
        )
        g_u_base = None
        g_u_perm = None
        if ro_mode == 2:
            b_v = torch.arange(4, dtype=torch.int64, device=dev)
            k_v = torch.arange(k_p, dtype=torch.int64, device=dev)
            m_v = torch.arange(4, dtype=torch.int64, device=dev)
            g_u_base = pcg_u01_torch(20261212, b_v[None, :, None], k_v[:, None, None], m_v[None, None, :]).contiguous()
            g_u_perm = g_u_base[:, :, ap].contiguous()
        r_dp1 = run_v10b_rollout(
            db, st_base, k_end=k_p, plastic=True, gumbel_u=g_u_base, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend="cuda" if k10b is not None else "torch",
        )
        r_dp2 = run_v10b_rollout(
            db_p, st_p, k_end=k_p, plastic=True, gumbel_u=g_u_perm, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend="cuda" if k10b is not None else "torch",
        )
        mid_ar = torch.arange(DEFAULT_N_MID, dtype=torch.long, device=dev)
        tis_p = torch.cat([mid_ar, DEFAULT_N_MID + ap], dim=0)
        dp_hit = int((r_dp1["rec_ht"] ^ r_dp2["rec_ht"]).sum().item())
        dp_h = float((r_dp1["h"][:, tis_p] - r_dp2["h"]).abs().max().item())
        dp_w = float((r_dp1["W"][:, tis_p, :] - r_dp2["W"]).abs().max().item())
        assert dp_hit == 0 and dp_h < 1e-5 and dp_w < 1e-5, (ro_name, dp_hit, dp_h, dp_w)

        # 3d) PyTorch vs CUDA parity + zero register spill
        p_info: dict[str, Any] = {"tax_w_diff": tax_w_diff, "dp_hit": dp_hit, "dp_h": dp_h, "dp_w": dp_w}
        if k10b is not None:
            r_pt = run_v10b_rollout(
                db, st_base, k_end=k_p, plastic=True, record_traces=True, return_state=True, backend="torch"
            )
            dhit = int((r_b0["rec_ht"] ^ r_pt["rec_ht"]).sum().item())
            dh = float((r_b0["h"] - r_pt["h"]).abs().max().item())
            dw = float((r_b0["W"] - r_pt["W"]).abs().max().item())
            attrs = k10b.get_v10b_kernel_attrs(n_mid=DEFAULT_N_MID, readout_mode=ro_mode, gpu_profile=gpu_profile)
            assert int(attrs["local_spill_bytes"]) == 0 and dhit == 0 and dh < 2e-5 and dw < 2e-5, (
                ro_name, attrs, dhit, dh, dw
            )
            p_info.update({"cuda_hit_diff": dhit, "cuda_h_diff": dh, "cuda_w_diff": dw, "kernel_attrs": attrs})
        parity_report[ro_name] = p_info
        print(f"  [3:{ro_name}] dark=0, tax_w={tax_w_diff:.1e}, dual_perm(hit={dp_hit},h={dp_h:.1e},w={dp_w:.1e}) PASS", flush=True)

    # 4) Dynamic brain scaling smoke: n_mid in {384, 768, 1152}
    scale_report: dict[int, dict[str, Any]] = {}
    for nm_test in (384, 768, 1152):
        db_s = develop_v10b_batch(g_rand[:2], birth_seeds=[301, 302], n_mid=nm_test, readout="ro4_direct", device=dev)
        r_s = run_v10b_rollout(
            db_s, st_base, k_end=16, plastic=True, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend="cuda" if k10b is not None else "torch",
        )
        assert bool(torch.isfinite(r_s["h"]).all().item()) and bool(torch.isfinite(r_s["W"]).all().item())
        scale_report[nm_test] = {"s_out_min": db_s["s_out_min"], "s_to_m": db_s["s_to_m_shortcuts"]}
    print("  [4] dynamic scaling n_mid={384, 768, 1152}: all finite & structurally valid PASS", flush=True)

    report["readouts"] = parity_report
    report["scale_smoke"] = scale_report
    return report


def train_v10b_arm(
    *,
    arm: str = "a2_5type_ro4",
    world_tag: str = "ep3_a4",
    train_seed: int = 0,
    evo_gens: int = 360,
    n_pop: int = 192,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    era_len: int = 2400,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
    state_out: Path | None = None,
    resume: bool = True,
    log_every: int = 5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train a 425D V10-B arm with clean `meta4i_v3` (zero SA, zero score priors, affine-invariant, whole-block protected)."""
    enforce_pure_fp32()
    arm_key = str(arm).strip().lower()
    cell_mode, readout, port_mode, allowed_types = parse_v10b_arm(arm_key)
    ro_name, _, a_ports = normalize_readout(readout)
    dev = torch.device(device)
    low, high = make_wide_v10b_bounds()

    # If resume=False and an old state file exists, bypass it cleanly without mutating before overwrite
    eff_state_out = state_out
    if (not resume) and state_out is not None and state_out.is_file():
        state_out.unlink()

    # Build/cache V10-B streams keyed by (unit_seeds, split, total_ticks) so `port_mode` ("typed" vs "full_perm")
    # and `mirror_b4` are strictly respected inside unchanged `v9_ga.run_meta4i_v3`.
    v10b_stream_cache: OrderedDict[tuple[tuple[int, ...], str, int], V10BStream] = OrderedDict()
    score_mask_cache: dict[int, torch.Tensor] = {}

    def _get_v10b_stream(stream_dev: Any) -> V10BStream:
        s_key = (tuple(int(s) for s in stream_dev.unit_seeds), str(stream_dev.split), int(stream_dev.total_ticks))
        if s_key in v10b_stream_cache:
            v10b_stream_cache.move_to_end(s_key)
            return v10b_stream_cache[s_key]
        st_b = build_v10b_stream(
            world_tag,
            list(s_key[0]),
            era_len=max(1, s_key[2] // 3),
            port_mode=port_mode,
            a_ports=a_ports,
            input_mode=input_mode,
            split=s_key[1],
            device=dev,
        )
        v10b_stream_cache[s_key] = st_b
        while len(v10b_stream_cache) > 4:
            v10b_stream_cache.popitem(last=False)
        return st_b

    def _eval_batch(cand_x: torch.Tensor, stream_dev: Any, b_seeds: list[int], _gen_idx: int) -> torch.Tensor:
        st_b = _get_v10b_stream(stream_dev)
        tot_t = int(st_b.total_ticks)
        if tot_t not in score_mask_cache:
            score_mask_cache[tot_t] = v9_ga.build_v9_score_mask(world_tag, tot_t, st_b.world_ref, device=dev)
        return eval_v10b_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st_b,
            score_mask=score_mask_cache[tot_t],
            readout=ro_name,
            allowed_types=allowed_types,
            n_mid=n_mid,
            max_d_ticks=max_d_ticks,
            input_mode=input_mode,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
            device=dev,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        dec_pop = decode_v10b_genome(pop_stack)
        unique_d = int(len(set(int(d) for d in dec_pop["d_ticks"].tolist())))
        db = decode_v10b_genome(rep_x)
        dev_rep = develop_v10b_batch(
            rep_x, birth_seeds=[42], n_mid=n_mid, readout=ro_name, allowed_types=allowed_types, device=torch.device("cpu")
        )
        dstats = compute_v10b_dev_stats(dev_rep)
        nf = dstats["node_frac"]
        ef = dstats["edge_frac"]
        fields: dict[str, Any] = {
            "unique_d": unique_d,
            "d_ticks": int(db["d_ticks"].item()),
            "sigma_w0": round(float(db["sigma_w0"].item()), 4),
            "a_act": round(float(db["a_act"].item()), 4),
            "lam_u": round(float(db["lam_u"].item()), 4),
            "eta_w": round(float(db["eta_w"].item()), 5),
            "lam_e_tick": round(float(db["lam_e_tick"].item()), 4),
            "lam_w": round(float(db["lam_w"].item()), 5),
            "lam_r": round(float(db["lam_r"].item()), 4),
            "kappa_delta": round(float(db["kappa_delta"].item()), 4),
            "beta_glob": round(float(db["beta_glob"].item()), 4),
            "gamma_d": round(float(db["gamma_d"].item()), 3),
            "temp_wta": round(float(db["temp_wta"].item()), 4),
            "node_frac": nf,
            "edge_frac": ef,
            "ctx_zone_types": dstats["ctx_zone_types"],
            "obs_zone_types": dstats["obs_zone_types"],
        }
        s = (
            f"uD={unique_d:2d} D={fields['d_ticks']:2d} sw={fields['sigma_w0']:.2g} "
            f"lu={fields['lam_u']:.2f} ew={fields['eta_w']:.2g} bg={fields['beta_glob']:+.2f} "
            f"nf=[{nf[0]:.2f},{nf[1]:.2f},{nf[2]:.2f},{nf[3]:.2f},{nf[4]:.2f}]"
        )
        return fields, s

    # v9_ga.run_meta4i_v3 validates world_tag via build_v9_stream; mirror_b4 maps cleanly via _get_v10b_stream
    ga_world_tag = "mirror_a4" if str(world_tag).strip().lower() == "mirror_b4" else str(world_tag).strip().lower()

    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_key,
        banner_title=f"V10-B {arm_key.upper()} ({cell_mode} | {ro_name} | {port_mode} | N_mid={n_mid} | {world_tag})",
        world_tag=ga_world_tag,
        train_seed=int(train_seed),
        evo_gens=int(evo_gens),
        n_pop=int(n_pop),
        n_dev=int(n_dev),
        n_islands=4,
        migrate_every=10,
        era_len=int(era_len),
        input_mode=str(input_mode),
        init_low=low,
        init_high=high,
        block_slices=V10B_BLOCKS,
        core_block_indices=V10B_CORE_BLOCKS,
        whole_block_indices=V10B_WHOLE_BLOCKS,
        force_mix=True,
        d_idx=0,
        device=dev,
        state_out=eff_state_out,
        log_every=int(log_every),
        val_dev_seeds=VAL_DEV_SEEDS,
        dynamic_dev_seeds_fn=dynamic_dev_seeds,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        canonicalize_fn=canonicalize_nuclei_by_x,
        resume_meta={
            "v10b_arm": arm_key,
            "cell_mode": cell_mode,
            "readout": ro_name,
            "port_mode": port_mode,
            "allowed_types": list(allowed_types),
            "n_mid": int(n_mid),
            "true_world_tag": str(world_tag),
        },
    )
    dec_sel = decode_v10b_genome(selected)
    dev_sel = develop_v10b_batch(
        selected, birth_seeds=[42], n_mid=n_mid, readout=ro_name, allowed_types=allowed_types, device=torch.device("cpu")
    )
    tlog["v10b_arm"] = arm_key
    tlog["cell_mode"] = cell_mode
    tlog["readout"] = ro_name
    tlog["port_mode"] = port_mode
    tlog["allowed_types"] = list(allowed_types)
    tlog["n_mid"] = int(n_mid)
    tlog["true_world_tag"] = str(world_tag)
    tlog["selected_d_ticks"] = int(dec_sel["d_ticks"].item())
    tlog["selected_dev_stats"] = compute_v10b_dev_stats(dev_sel)
    return selected, tlog


def _save_atomic_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(".tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, path)


def _save_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="MAC V10-B 425D 5-Cell-Type Developmental Genome & Meta4i-v3 GA.")
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "smoke", "train", "eval"])
    parser.add_argument("--arm", type=str, default="a2_5type_ro4", choices=list(ALL_V10B_ARMS))
    parser.add_argument("--world", type=str, default="ep3_a4", choices=list(ALL_WORLDS))
    parser.add_argument("--input-mode", type=str, default="pulse", choices=list(ALL_INPUT_MODES))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=["auto", "sm89", "sm120"])
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "torch"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=360)
    parser.add_argument("--n-pop", type=int, default=192)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--n-mid", type=int, default=DEFAULT_N_MID)
    parser.add_argument("--era-len", type=int, default=2400)
    parser.add_argument("--max-d-ticks", type=int, default=MAX_D_TICKS)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--abl-reps", type=int, default=2)
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--eval-after", action="store_true", default=False)
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v10b_runs"))
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.backend != "torch") else "cpu")
    eff_chunk = int(args.chunk_trials) if int(args.chunk_trials) > 0 else None

    if args.mode == "preflight":
        preflight_verify_v10b(
            device=device,
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            check_cuda_parity=(device.type == "cuda" and args.backend != "torch"),
        )
        print("V10-B preflight passed cleanly.", flush=True)
        return

    if args.mode == "smoke":
        smoke_gens = min(int(args.evo_gens), 4) if int(args.evo_gens) == 360 else int(args.evo_gens)
        smoke_pop = min(int(args.n_pop), 32) if int(args.n_pop) == 192 else int(args.n_pop)
        smoke_era = min(int(args.era_len), 180) if int(args.era_len) == 2400 else int(args.era_len)
        g_champ, tlog = train_v10b_arm(
            arm=args.arm,
            world_tag=args.world,
            train_seed=args.train_seed,
            evo_gens=smoke_gens,
            n_pop=smoke_pop,
            n_dev=min(int(args.n_dev), 2),
            n_mid=args.n_mid,
            era_len=smoke_era,
            max_d_ticks=args.max_d_ticks,
            input_mode=args.input_mode,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
            state_out=None,
            resume=False,
            log_every=1,
        )
        ev = evaluate_v10b_full(
            genome=g_champ,
            arm=args.arm,
            world_tag=args.world,
            eval_seeds=list(EVAL_WORLD_SEEDS[:4]),
            eval_reps=2,
            abl_reps=1,
            n_mid=args.n_mid,
            era_short=smoke_era,
            era_long=smoke_era,
            input_mode=args.input_mode,
            seed_tag=args.train_seed,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
        )
        pm = ev["primary_metric"]
        print(
            f"SMOKE [{args.arm}] PASS | {pm}={ev['eval_2400'][pm]['mean']:.4f} | "
            f"omit_sens={ev['ablations_2400']['omit_sens'][pm]:.4f} | "
            f"tax_diff={ev['ablations_2400']['tax_neg005']['max_world_abs_diff']:.1e} | "
            f"node_frac={ev['node_frac']}",
            flush=True,
        )
        return

    runs_dir = Path(args.runs_dir)
    if args.mode == "train":
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = runs_dir / f"{args.arm}_s{args.train_seed}.pt"
        state_p = runs_dir / f"{args.arm}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v10b_arm(
            arm=args.arm,
            world_tag=args.world,
            train_seed=args.train_seed,
            evo_gens=args.evo_gens,
            n_pop=args.n_pop,
            n_dev=args.n_dev,
            n_mid=args.n_mid,
            era_len=args.era_len,
            max_d_ticks=args.max_d_ticks,
            input_mode=args.input_mode,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
            state_out=state_p,
            resume=args.resume,
            log_every=args.log_every,
        )
        cell_mode, readout, port_mode, allowed_types = parse_v10b_arm(args.arm)
        _save_atomic_pt(
            ckpt_p,
            {
                "arm": args.arm,
                "cell_mode": cell_mode,
                "readout": readout,
                "port_mode": port_mode,
                "allowed_types": list(allowed_types),
                "n_mid": int(args.n_mid),
                "world_tag": args.world,
                "input_mode": args.input_mode,
                "train_seed": int(args.train_seed),
                "genome": g_champ,
                "tlog": tlog,
            },
        )
        print(f"Saved V10-B checkpoint to {ckpt_p}", flush=True)
        if args.eval_after:
            ev = evaluate_v10b_full(
                genome=g_champ,
                arm=args.arm,
                world_tag=args.world,
                eval_seeds=EVAL_WORLD_SEEDS,
                eval_reps=args.eval_reps,
                abl_reps=args.abl_reps,
                n_mid=args.n_mid,
                input_mode=args.input_mode,
                seed_tag=args.train_seed,
                chunk_trials=eff_chunk,
                gpu_profile=args.gpu_profile,
                backend=args.backend,
                device=device,
            )
            ev["train_log"] = tlog
            out_j = Path(args.out_json) if args.out_json else (runs_dir / f"{args.arm}_s{args.train_seed}_results.json")
            _save_atomic_json(out_j, ev)
            print(f"Saved V10-B eval results to {out_j}", flush=True)
        return

    if args.mode == "eval":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ev = evaluate_v10b_full(
            genome=g,
            arm=arm_use,
            world_tag=args.world,
            eval_seeds=EVAL_WORLD_SEEDS,
            eval_reps=args.eval_reps,
            abl_reps=args.abl_reps,
            n_mid=args.n_mid,
            input_mode=args.input_mode,
            seed_tag=args.train_seed,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
        )
        ev["train_log"] = ck.get("tlog", {})
        out_j = Path(args.out_json) if args.out_json else (runs_dir / f"{arm_use}_s{args.train_seed}_results.json")
        _save_atomic_json(out_j, ev)
        print(f"Saved V10-B eval results to {out_j} (eval_wall={ev['eval_wall_sec']}s)", flush=True)

# ---------------------------------------------------------------------------
# Unified BrainSpec & BrainEntry Registration
# ---------------------------------------------------------------------------

from experiments.evo.brains.base import (  # noqa: E402
    BrainEntry as _EvoBrainEntry,
    make_cached_pulse_op_eval as _make_pulse_op_eval,
    resolve_device_or_auto as _resolve_dev,
    resolve_pulse_stream_and_mask as _resolve_pulse_stream_mask,
    run_brain_blackbox_op as _run_brain_op,
)
from experiments.evo.io_utils import _call_with_supported_kwargs as _call_supported  # noqa: E402
from experiments.evo.spec import BrainSpec as _EvoBrainSpec  # noqa: E402

BRAIN_SPEC = _EvoBrainSpec(
    brain_id="celltype_v0",
    display_name="Celltype V0 (V10-B 425D Pulse Switch)",
    family="celltype_graph",
    version_tag="v0",
    genome_dim=V10B_DIM,
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=tuple(ALL_WORLDS) + ("mirror_b", "mirror_s", "mirror_s_long"),
    supports_bodies=("discrete",),
    supports_canonicalize=True,
    description="425D V10-B 5-celltype readout/causal-switch brain for discrete pulse worlds.",
)


def _v0_entry_bounds(*, arm: str | None = None, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if arm is not None:
        parse_v10b_arm(arm)
    return make_wide_v10b_bounds()


def _v0_entry_init(*, arm: str | None = None, **_: Any) -> torch.Tensor:
    if arm is not None:
        parse_v10b_arm(arm)
    return init_v10b_genome()


def _v0_entry_zero(base_g: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
    return make_v10b_zero_degenerate_genome(base_g)


def _v0_entry_decode(raw_g: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    return decode_v10b_genome(raw_g)


def _v0_entry_develop(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    n_mid: int = DEFAULT_N_MID,
    readout: str | None = None,
    allowed_types: tuple[int, ...] | list[int] | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    _, ro_arm, _, types_arm = parse_v10b_arm(arm or "a2_5type_ro4")
    return develop_v10b_batch(
        genomes,
        birth_seeds=birth_seeds,
        n_mid=int(n_mid),
        readout=ro_arm if readout is None else readout,
        allowed_types=types_arm if allowed_types is None else allowed_types,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=device,
    )


def _v0_entry_eval(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    score_mask: torch.Tensor | None = None,
    arm: str | None = None,
    readout: str | None = None,
    allowed_types: tuple[int, ...] | None = None,
    n_mid: int = DEFAULT_N_MID,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = _resolve_dev(device)
    _, ro_arm, port_mode, types_arm = parse_v10b_arm(arm or "a2_5type_ro4")
    ro_name, _, a_ports = normalize_readout(ro_arm if readout is None else readout)
    eff_types = tuple(int(t) for t in (types_arm if allowed_types is None else allowed_types))
    st, sm = _resolve_pulse_stream_mask(
        stream_dev=stream_dev,
        world=world,
        score_mask=score_mask,
        build_stream_fn=build_v10b_stream,
        port_mode=port_mode,
        a_ports=a_ports,
        input_mode=input_mode,
        device=dev,
    )
    return eval_v10b_candidates(
        cand_vecs=cand_vecs,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        stream_dev=st,
        score_mask=sm,
        readout=ro_name,
        allowed_types=eff_types,
        n_mid=int(n_mid),
        max_d_ticks=int(max_d_ticks),
        input_mode=str(input_mode),
        chunk_trials=chunk_trials,
        gpu_profile=str(gpu_profile),
        backend=str(backend),
        device=dev,
    )


def _v0_entry_eval_full(*, genome: torch.Tensor, arm: str | None = None, **kwargs: Any) -> dict[str, Any]:
    return _call_supported(evaluate_v10b_full, genome=genome, arm=arm or "a2_5type_ro4", **kwargs)


def _v0_entry_train(
    *,
    arm: str = "a2_5type_ro4",
    world_tag: str = "ep3_a4",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = 360,
    n_pop: int = 192,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    era_len: int = 2400,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    resume: bool = True,
    log_every: int = 5,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    eff_world = str(world_id or world_tag)
    eff_state_out = Path(state_out) if state_out is not None else None
    if op_id is None or str(op_id).strip() in ("", "meta4i_v3"):
        return train_v10b_arm(
            arm=arm,
            world_tag=eff_world,
            train_seed=int(train_seed),
            evo_gens=int(evo_gens),
            n_pop=int(n_pop),
            n_dev=int(n_dev),
            n_mid=int(n_mid),
            era_len=int(era_len),
            max_d_ticks=int(max_d_ticks),
            input_mode=str(input_mode),
            chunk_trials=chunk_trials,
            gpu_profile=str(gpu_profile),
            backend=str(backend),
            device=device,
            state_out=eff_state_out,
            resume=bool(resume),
            log_every=int(log_every),
        )
    enforce_pure_fp32()
    _, readout, port_mode, allowed_types = parse_v10b_arm(arm)
    ro_name, _, a_ports = normalize_readout(readout)
    dev = torch.device(device)
    low, high = make_wide_v10b_bounds()
    eval_op = _make_pulse_op_eval(
        world_tag=eff_world,
        n_dev=int(n_dev),
        era_len=int(era_len),
        build_stream_fn=build_v10b_stream,
        stream_kwargs={"port_mode": port_mode, "a_ports": a_ports, "input_mode": str(input_mode)},
        eval_fn=lambda cand_x, st, sm, b_seeds: eval_v10b_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sm,
            readout=ro_name,
            allowed_types=allowed_types,
            n_mid=int(n_mid),
            max_d_ticks=int(max_d_ticks),
            input_mode=str(input_mode),
            chunk_trials=chunk_trials,
            gpu_profile=str(gpu_profile),
            backend=str(backend),
            device=dev,
        ),
        device=dev,
    )
    return _run_brain_op(
        op_id=str(op_id),
        init_low=low,
        init_high=high,
        eval_batch_fn=eval_op,
        n_pop=int(n_pop),
        evo_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=canonicalize_nuclei_by_x,
        state_out=eff_state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


BRAIN_ENTRY = _EvoBrainEntry(
    spec=BRAIN_SPEC,
    make_bounds=_v0_entry_bounds,
    init_genome=_v0_entry_init,
    decode_genome=_v0_entry_decode,
    develop_batch=_v0_entry_develop,
    eval_candidates=_v0_entry_eval,
    evaluate_full=_v0_entry_eval_full,
    canonicalize_fn=canonicalize_nuclei_by_x,
    train_arm=_v0_entry_train,
    make_zero_degenerate_genome=_v0_entry_zero,
    arm_specs=ARM_SPECS,
    default_arm="a2_5type_ro4",
    extra={"version_code": "v0", "legacy_name": "celltype_v0_model"},
)

BRAIN_ENTRIES: tuple[_EvoBrainEntry, ...] = (BRAIN_ENTRY,)


def get_brain_entries() -> tuple[_EvoBrainEntry, ...]:
    """Return `BrainEntry` descriptors provided by `celltype_v0`."""
    return BRAIN_ENTRIES


if __name__ == "__main__":
    main()
