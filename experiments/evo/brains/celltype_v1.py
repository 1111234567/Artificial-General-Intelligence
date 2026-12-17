"""Celltype Graph V1 (06-celltype-graph): 455D Strict-Dale 5-Cell-Type Developmental Genome, Three-Activation Comparison (`BiTanh` / `PosTanh` / `LIF`), State vs Diff Trace, Pure-FP32 Reference Rollout & Meta4i-v3 GA Driver.

Strict zero-crutch architecture (zero theta/h_target/h_bar/u_bar/RMS patches, zero W_mod_in shortcut, zero S->M shortcut):
  - Genome (`V1_DIM = 455`, 7 modular blocks):
      Block 0 [0:42]    (42D): d_ticks [0], globals [1:6] (lam_r, kappa_delta, beta_glob, gamma_d, lam_pre),
                               type6 [6:36] (5 x 6D per-type base params for Exc/Inhib/Mul/Gate/Mod),
                               mot6 [36:42] (6D independent motor base params).
      Block 1 [42:86]   (44D): 4 x 11D 3D Gaussian nuclei (mu_xyz, log_sigma, log_w_mix, delta_nuc6[6]),
                               canonicalized by ascending mu_x with synchronized W1_cell[:, 1:5] permutation.
      Block 2 [86:187] (101D): g_cell (6->6(tanh)->3(tanh), 63D) + W_node (6x3, 18D) + W_type (5x3, 15D) + b_type (5D).
      Blocks 3..6 [187:455] (4 x 67D = 268D): 4 parallel wiring branches f_wire (10->5(tanh)->2).
  - Strict Dale E/I Separation & Full Local Plastic Mod:
      Exc (0) and Inhib (1) middle-layer outgoing edges are strictly clamped >= 0 (Inhib enters z_drv with minus sign);
      Sens/Mot (5) and Mul (2) / Gate (3) / Mod (4) edges are signed; Mod participates fully in forward dynamics
      (only its outgoing edges skip forward potential and drive settlement credit z_mod) and ALL 12 incoming edges
      remain plastic online.
  - Three Activation Platforms (`BiTanh=0`, `PosTanh=1`, `LIF=2`) x Two Eligibility Traces (`state=0`, `diff=1`)
    with unified `ro4_direct` (`A_PORTS = 4`) readout, 10 standard arms, 12 paired causal ablations, and live
    reachability + dynamics diagnostics.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import inspect
import json
import math
import os
from pathlib import Path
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

from experiments.evo.brains import celltype_v0 as v0  # noqa: E402
from experiments.continual_benchmark import stats as cstats  # noqa: E402
from experiments.genomic_agent import mac_ns_v7_pure as v7  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402

# ---------------------------------------------------------------------------
# Re-exported Shared Stream / Geometry / Split Constants & Utilities from V0
# ---------------------------------------------------------------------------

V10BStream = v0.V10BStream
build_v10b_stream = v0.build_v10b_stream
v10b_sensory_coords = v0.v10b_sensory_coords
v10b_motor_coords = v0.v10b_motor_coords
_adaptive_bg_grid_axis = v0._adaptive_bg_grid_axis
_sample_v10b_pos_mid = v0._sample_v10b_pos_mid
_eval_parallel_wire_fused = v0._eval_parallel_wire_fused
_compute_s_out_counts = v0._compute_s_out_counts
enforce_pure_fp32 = v0.enforce_pure_fp32

EVAL_WORLD_SEEDS: tuple[int, ...] = v0.EVAL_WORLD_SEEDS
VAL_DEV_SEEDS: tuple[int, ...] = v0.VAL_DEV_SEEDS
dynamic_dev_seeds = v0.dynamic_dev_seeds

PHASE_CUE1: int = int(v0.PHASE_CUE1)
PHASE_DIST: int = int(v0.PHASE_DIST)
PHASE_CUE2: int = int(v0.PHASE_CUE2)
PHASE_READY: int = int(v0.PHASE_READY)
PHASE_CTX: int = int(v0.PHASE_CTX)

ALL_PORT_MODES: tuple[str, ...] = v0.ALL_PORT_MODES
ALL_WORLDS: tuple[str, ...] = v0.ALL_WORLDS
ALL_INPUT_MODES: tuple[str, ...] = v0.ALL_INPUT_MODES

# ---------------------------------------------------------------------------
# Frozen V1 Architecture Constants, Cell Types, Modes, Ablations & 10 Arms
# ---------------------------------------------------------------------------

A_PORTS: int = 4
P_DIM: int = int(v0.P_DIM)                  # 16
K_IN: int = int(v0.K_IN)                    # 12
K_CAND: int = int(v0.K_CAND)                # 32
DEFAULT_N_MID: int = int(v0.DEFAULT_N_MID)  # 768
MAX_D_TICKS: int = int(v0.MAX_D_TICKS)      # 48

N_NUCLEI: int = int(v0.N_NUCLEI)            # 4
NUC_DIM: int = int(v0.NUC_DIM)              # 11
N_ZONES: int = int(v0.N_ZONES)              # 5
Z_CELL_DIM: int = int(v0.Z_CELL_DIM)        # 3
CELL_IN_DIM: int = int(v0.CELL_IN_DIM)      # 6
CELL_HID_DIM: int = int(v0.CELL_HID_DIM)    # 6
CELL_MLP_DIM: int = int(v0.CELL_MLP_DIM)    # 63
W_NODE_DIM: int = int(v0.W_NODE_DIM)        # 18
W_TYPE_DIM: int = int(v0.W_TYPE_DIM)        # 20

N_BRANCHES: int = int(v0.N_BRANCHES)        # 4
WIRE_IN_DIM: int = int(v0.WIRE_IN_DIM)      # 10
WIRE_HID_DIM: int = int(v0.WIRE_HID_DIM)    # 5
WIRE_OUT_DIM: int = int(v0.WIRE_OUT_DIM)    # 2
WIRE_BR_DIM: int = int(v0.WIRE_BR_DIM)      # 67

OFF_BASE: int = 0
OFF_NUC: int = 42
OFF_CELL: int = 86
OFF_WNODE: int = 149
OFF_WTYPE: int = 167
OFF_WIRE: int = 187
V1_DIM: int = 455

assert OFF_NUC == OFF_BASE + 42
assert OFF_CELL == OFF_NUC + N_NUCLEI * NUC_DIM
assert OFF_WNODE == OFF_CELL + CELL_MLP_DIM
assert OFF_WTYPE == OFF_WNODE + W_NODE_DIM
assert OFF_WIRE == OFF_WTYPE + W_TYPE_DIM
assert V1_DIM == OFF_WIRE + N_BRANCHES * WIRE_BR_DIM

V1_BLOCKS: tuple[slice, ...] = (
    slice(0, 42),      # Block 0: d_ticks + 5 globals + 5x6D type6 + 6D mot6 (42D)
    slice(42, 86),     # Block 1: 4 x 11D Gaussian nuclei with delta_nuc6 (44D)
    slice(86, 187),    # Block 2: g_cell (63D) + W_node (18D) + W_type/b_type (20D)
    slice(187, 254),   # Block 3: wire branch 0 (67D)
    slice(254, 321),   # Block 4: wire branch 1 (67D)
    slice(321, 388),   # Block 5: wire branch 2 (67D)
    slice(388, 455),   # Block 6: wire branch 3 (67D)
)
V1_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2)
V1_WHOLE_BLOCKS: tuple[int, ...] = (2, 3, 4, 5, 6)

# Cell types & packed edge kinds (`nb_pk = (edge_kind << 12) | src_idx`)
TYPE_EXC: int = 0
TYPE_INHIB: int = 1
TYPE_MUL: int = 2
TYPE_GATE: int = 3
TYPE_MOD: int = 4
N_CELL_TYPES: int = 5
CELL_TYPE_NAMES: tuple[str, ...] = ("exc", "inhib", "mul", "gate", "mod")
EDGE_KIND_SENS_MOT: int = 5  # Signed drive for src_idx < P_DIM or src_idx >= P_DIM + n_mid

# Activation & eligibility trace modes
ACT_BITANH: int = 0
ACT_POSTANH: int = 1
ACT_LIF: int = 2
ACT_MODE_MAP: dict[str, int] = {
    "bitanh": ACT_BITANH,
    "postanh": ACT_POSTANH,
    "lif": ACT_LIF,
}
ACT_MODE_NAMES: tuple[str, ...] = ("bitanh", "postanh", "lif")

TRACE_STATE: int = 0
TRACE_DIFF: int = 1
TRACE_MODE_MAP: dict[str, int] = {
    "state": TRACE_STATE,
    "diff": TRACE_DIFF,
}
TRACE_MODE_NAMES: tuple[str, ...] = ("state", "diff")

# 10-bit ablation & runtime bitmask shared 1:1 with `celltype_v1_kernel.py`
ABL_NO_PLAST: int = 1 << 0
ABL_OMIT_SENSORY: int = 1 << 1
ABL_OMIT_CTX: int = 1 << 2
ABL_OMIT_CUE1: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5
ABL_MUL: int = 1 << 6
ABL_GATE: int = 1 << 7
ABL_MOD: int = 1 << 8
ABL_HOLD_INPUT: int = 1 << 9

# 10 standard V1 arms -> (act_mode_str, trace_mode_str, port_mode_str, allowed_types)
V1_ARM_SPECS: dict[str, tuple[str, str, str, tuple[int, ...]]] = {
    # G1: 2-type strict Dale E/I across 3 activation platforms
    "v1_bitanh_ei": ("bitanh", "state", "typed", (0, 1)),
    "v1_postanh_ei": ("postanh", "state", "typed", (0, 1)),
    "v1_lif_ei": ("lif", "state", "typed", (0, 1)),
    # G2: Full 5-type true separation across 3 activation platforms
    "v1_bitanh_5type": ("bitanh", "state", "typed", (0, 1, 2, 3, 4)),
    "v1_postanh_5type": ("postanh", "state", "typed", (0, 1, 2, 3, 4)),
    "v1_lif_5type": ("lif", "state", "typed", (0, 1, 2, 3, 4)),
    # G3: Differential Hebbian trace & full_perm port-mode controls
    "v1_postanh_ei_diff": ("postanh", "diff", "typed", (0, 1)),
    "v1_postanh_5type_diff": ("postanh", "diff", "typed", (0, 1, 2, 3, 4)),
    "v1_postanh_5type_perm": ("postanh", "state", "full_perm", (0, 1, 2, 3, 4)),
    "v1_lif_5type_perm": ("lif", "state", "full_perm", (0, 1, 2, 3, 4)),
}
ALL_V1_ARMS: tuple[str, ...] = tuple(V1_ARM_SPECS.keys())

_V1_SEED_CACHE: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V1_SEED_CACHE: int = 512
_V1_SEED_GPU_CACHE: OrderedDict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V1_SEED_GPU_CACHE: int = 384


# ---------------------------------------------------------------------------
# Arm, Mode & Ablation Bitmask Normalization Helpers
# ---------------------------------------------------------------------------

def parse_v1_arm(name: str) -> tuple[str, str, str, tuple[int, ...]]:
    """Parse standard V1 arm name into `(act_mode_str, trace_mode_str, port_mode_str, allowed_types)`."""
    key = str(name).strip().lower()
    if key not in V1_ARM_SPECS:
        raise ValueError(f"Unknown V1 arm {name!r}; expected one of {ALL_V1_ARMS}")
    return V1_ARM_SPECS[key]


def normalize_act_mode(act_mode: str | int) -> tuple[str, int]:
    """Normalize activation mode into `(act_mode_name, act_mode_id)` in `{0:bitanh, 1:postanh, 2:lif}`."""
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode not in (ACT_BITANH, ACT_POSTANH, ACT_LIF):
            raise ValueError(f"Unknown act_mode={act_mode}; expected 0, 1, or 2")
        return ACT_MODE_NAMES[act_mode], int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MODE_MAP:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected one of {ACT_MODE_NAMES}")
    aid = ACT_MODE_MAP[key]
    return key, aid


def normalize_trace_mode(trace_mode: str | int) -> tuple[str, int]:
    """Normalize eligibility trace mode into `(trace_mode_name, trace_mode_id)` in `{0:state, 1:diff}`."""
    if isinstance(trace_mode, int) and not isinstance(trace_mode, bool):
        if trace_mode not in (TRACE_STATE, TRACE_DIFF):
            raise ValueError(f"Unknown trace_mode={trace_mode}; expected 0 or 1")
        return TRACE_MODE_NAMES[trace_mode], int(trace_mode)
    key = str(trace_mode).strip().lower()
    if key not in TRACE_MODE_MAP:
        raise ValueError(f"Unknown trace_mode={trace_mode!r}; expected one of {TRACE_MODE_NAMES}")
    tid = TRACE_MODE_MAP[key]
    return key, tid


def pack_v1_ablate_flags(
    ablate_flags: int = 0,
    *,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_mod: bool = False,
    input_mode: str | None = None,
) -> int:
    """Pack boolean rollout/ablation flags into the 10-bit mask shared 1:1 with `celltype_v1_kernel`."""
    flags = int(ablate_flags)
    if plastic is not None:
        if plastic:
            flags &= ~ABL_NO_PLAST
        else:
            flags |= ABL_NO_PLAST
    if omit_sensory:
        flags |= ABL_OMIT_SENSORY
    if omit_ctx:
        flags |= ABL_OMIT_CTX
    if omit_cue1:
        flags |= ABL_OMIT_CUE1
    if freeze_mid_plast:
        flags |= ABL_FREEZE_MID_PLAST
    if ablate_inhib:
        flags |= ABL_INHIB
    if ablate_mul:
        flags |= ABL_MUL
    if ablate_gate:
        flags |= ABL_GATE
    if ablate_mod:
        flags |= ABL_MOD
    if input_mode is not None:
        im = str(input_mode).strip().lower()
        if im in ("hold", "clamped"):
            flags |= ABL_HOLD_INPUT
        elif im == "pulse":
            flags &= ~ABL_HOLD_INPUT
        else:
            raise ValueError(f"Unknown input_mode={input_mode!r}; expected one of {ALL_INPUT_MODES} (or 'hold')")
    return flags


def _logit(p: float) -> float:
    pc = min(0.999999, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


# ---------------------------------------------------------------------------
# 455D Genome Canonicalization, Initialization, Bounds & Decoding
# ---------------------------------------------------------------------------

def canonicalize_nuclei_by_x(raw_g: torch.Tensor) -> torch.Tensor:
    """Sort the 4 Gaussian nuclei `[42:86]` by ascending `mu_x` and permute `W1_cell[:, 1:5]` identically (0.0 drift)."""
    if int(raw_g.shape[-1]) != V1_DIM:
        raise ValueError(f"Expected 455D V1 genome, got shape {tuple(raw_g.shape)}")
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


def init_v1_genome() -> torch.Tensor:
    """Neutral canonical 455D V1 genome with uniform base6 across all 5 cell types + motor and zero delta_nuc6 / wire tail."""
    g = torch.zeros((V1_DIM,), dtype=torch.float32)
    # Block 0 [0..41]
    g[0] = math.log(12.0)         # d_ticks = 12
    g[1] = _logit(0.08)           # lam_r = 0.08
    g[2] = math.log(1.0)          # kappa_delta = 1.0
    g[3] = 1.0                    # beta_glob = 1.0
    g[4] = 0.0                    # gamma_d = 1.0
    g[5] = _logit(0.35)           # lam_pre = 0.35

    base6 = torch.tensor(
        [
            math.log(1.0),        # sigma_w0 = 1.0
            math.log(1.0),        # a_act = 1.0
            0.0,                  # lam_u_logit = 0.0 -> lam_u = 0.5
            math.log(0.05),       # eta_w = 0.05
            _logit(0.25),         # lam_e_tick = 0.25
            _logit(0.01),         # lam_w = 0.01
        ],
        dtype=torch.float32,
    )
    for t in range(N_CELL_TYPES):
        g[6 + t * 6 : 6 + (t + 1) * 6] = base6
    g[36:42] = base6

    # Block 1 [42..85]: 4 ordered Gaussian nuclei spaced along x, delta_nuc6 = 0
    mu_xs = (_logit(0.2), _logit(0.4), _logit(0.6), _logit(0.8))
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        g[off + 0] = mu_xs[k]
        g[off + 1] = 0.0
        g[off + 2] = 0.0
        g[off + 3] = math.log(0.20)
        g[off + 4] = 0.0
        g[off + 5 : off + 11] = 0.0

    # Block 2 [86..186]: g_cell = 0, W_node = 0, W_type = 0, b_type = [0.8, 0, 0, 0, 0]
    g[OFF_WTYPE + N_CELL_TYPES * Z_CELL_DIM] = 0.8
    # Blocks 3..6 [187..454]: f_wire = 0.0
    return canonicalize_nuclei_by_x(g)


def make_v1_zero_degenerate_genome(base_g: torch.Tensor | None = None) -> torch.Tensor:
    """Build exact zero-degenerate 455D genome -> pure Euclidean 12-NN, zero birth mu, 100% Exc middle layer."""
    g = init_v1_genome() if base_g is None else canonicalize_nuclei_by_x(base_g.to(dtype=torch.float32).clone())
    g[4] = 0.0  # gamma_d = 1.0 > 0
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        g[off + 5 : off + 11] = 0.0  # delta_nuc6 = 0
    g[OFF_WNODE:OFF_WTYPE] = 0.0  # W_node = 0
    g[OFF_WTYPE : OFF_WTYPE + N_CELL_TYPES * Z_CELL_DIM] = 0.0  # W_type = 0
    g[OFF_WTYPE + N_CELL_TYPES * Z_CELL_DIM : OFF_WIRE] = torch.tensor(
        [1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32
    )
    # Zero f_wire output layers (W2, b2) across all 4 branches -> exact delta_a == 0, delta_mu == 0
    for m in range(N_BRANCHES):
        bm = OFF_WIRE + m * WIRE_BR_DIM
        g[bm + 55 : bm + 67] = 0.0
    return canonicalize_nuclei_by_x(g)


def make_wide_v1_bounds() -> tuple[torch.Tensor, torch.Tensor]:
    """Wide multi-scale LHS initial scatter bounds for 455D V1 genomes (unconstrained after gen 0)."""
    low = torch.zeros((V1_DIM,), dtype=torch.float32)
    high = torch.zeros((V1_DIM,), dtype=torch.float32)

    # Block 0 [0..41]
    low[0], high[0] = math.log(2.0), math.log(float(MAX_D_TICKS))  # d_ticks in [2, 48]
    low[1], high[1] = -4.5, 1.0        # lam_r
    low[2], high[2] = -2.0, 2.5        # kappa_delta
    low[3], high[3] = -2.0, 3.0        # beta_glob
    low[4], high[4] = -1.0, 1.5        # gamma_d
    low[5], high[5] = -2.5, 2.5        # lam_pre

    p6_lo = torch.tensor([-1.5, -1.5, -3.0, -5.5, -4.0, -7.0], dtype=torch.float32)
    p6_hi = torch.tensor([2.0, 2.5, 3.0, 1.5, 4.0, 1.0], dtype=torch.float32)
    for t in range(N_CELL_TYPES):
        low[6 + t * 6 : 6 + (t + 1) * 6] = p6_lo
        high[6 + t * 6 : 6 + (t + 1) * 6] = p6_hi
    low[36:42] = p6_lo
    high[36:42] = p6_hi

    # Block 1 [42..85]: 4 x 11D Gaussian nuclei (mu_xyz, log_sigma, log_w_mix, delta_nuc6)
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        low[off : off + 3], high[off : off + 3] = -2.5, 2.5
        low[off + 3], high[off + 3] = -2.8, -0.5
        low[off + 4], high[off + 4] = -2.5, 2.0
        low[off + 5 : off + 11], high[off + 5 : off + 11] = -1.0, 1.0

    # Block 2 [86..186]: g_cell (63D) + W_node (18D) + W_type (15D) + b_type (5D)
    p = OFF_CELL
    low[p : p + 36], high[p : p + 36] = -1.5, 1.5
    p += 36
    low[p : p + 6], high[p : p + 6] = -0.75, 0.75
    p += 6
    low[p : p + 18], high[p : p + 18] = -1.5, 1.5
    p += 18
    low[p : p + 3], high[p : p + 3] = -0.75, 0.75
    p += 3
    assert p == OFF_WNODE
    low[OFF_WNODE:OFF_WTYPE], high[OFF_WNODE:OFF_WTYPE] = -0.6, 0.6
    low[OFF_WTYPE : OFF_WTYPE + 15], high[OFF_WTYPE : OFF_WTYPE + 15] = -1.5, 1.5
    bt_off = OFF_WTYPE + 15
    low[bt_off : bt_off + 2], high[bt_off : bt_off + 2] = -0.5, 1.5  # Exc & Inhib balanced center
    low[bt_off + 2 : bt_off + 5], high[bt_off + 2 : bt_off + 5] = -1.0, 1.0  # Mul, Gate, Mod

    # Blocks 3..6 [187..454]: 4 x 67D parallel wiring branches
    for m in range(N_BRANCHES):
        bm = OFF_WIRE + m * WIRE_BR_DIM
        low[bm : bm + 50], high[bm : bm + 50] = -1.2, 1.2
        low[bm + 50 : bm + 55], high[bm + 50 : bm + 55] = -0.6, 0.6
        low[bm + 55 : bm + 60], high[bm + 55 : bm + 60] = -0.6, 0.6
        low[bm + 60 : bm + 65], high[bm + 60 : bm + 65] = -0.3, 0.3
        low[bm + 65 : bm + 67], high[bm + 65 : bm + 67] = -0.15, 0.15
    return low, high


def decode_v1_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode unconstrained 455D V1 genome tensor `(..., 455)` into physical & MLP parameter tensors."""
    if int(raw_g.shape[-1]) != V1_DIM:
        raise ValueError(f"Expected 455D V1 genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    d_clamped = torch.exp(g[:, 0].clamp(-2.0, math.log(float(MAX_D_TICKS))))
    d_ticks = torch.round(d_clamped).clamp(1.0, float(MAX_D_TICKS)).to(torch.int32)
    d_ticks_raw = torch.exp(g[:, 0].clamp(-20.0, 20.0))

    lam_r = torch.sigmoid(g[:, 1])
    kappa_delta = torch.exp(g[:, 2].clamp(-12.0, 12.0))
    beta_glob = g[:, 3]
    gamma_d = torch.exp(g[:, 4].clamp(-12.0, 12.0))
    lam_pre = torch.sigmoid(g[:, 5])

    type_raw6 = g[:, 6:36].reshape(b_size, N_CELL_TYPES, 6)
    mot_raw6 = g[:, 36:42]  # (B, 6)

    type_sigma_w0 = torch.exp(type_raw6[:, :, 0].clamp(-12.0, 12.0))
    type_a_act = torch.exp(type_raw6[:, :, 1].clamp(-12.0, 12.0))
    type_lam_u_logit = type_raw6[:, :, 2].clamp(-15.0, 15.0)
    type_lam_u = torch.sigmoid(type_lam_u_logit)
    type_eta_w = torch.exp(type_raw6[:, :, 3].clamp(-12.0, 12.0))
    type_lam_e_tick = torch.sigmoid(type_raw6[:, :, 4])
    type_lam_w = torch.sigmoid(type_raw6[:, :, 5])

    mot_sigma_w0 = torch.exp(mot_raw6[:, 0].clamp(-12.0, 12.0))
    mot_a_act = torch.exp(mot_raw6[:, 1].clamp(-12.0, 12.0))
    mot_lam_u_logit = mot_raw6[:, 2].clamp(-15.0, 15.0)
    mot_lam_u = torch.sigmoid(mot_lam_u_logit)
    mot_eta_w = torch.exp(mot_raw6[:, 3].clamp(-12.0, 12.0))
    mot_lam_e_tick = torch.sigmoid(mot_raw6[:, 4])
    mot_lam_w = torch.sigmoid(mot_raw6[:, 5])

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, N_NUCLEI, NUC_DIM)
    nuc_mu = torch.sigmoid(nucs[:, :, 0:3])
    nuc_sigma = torch.exp(nucs[:, :, 3].clamp(-12.0, 12.0))
    nuc_w_mix_raw = nucs[:, :, 4]
    nuc_w_mix = torch.exp(nuc_w_mix_raw.clamp(-45.0, 20.0))
    delta_nuc6 = nucs[:, :, 5:11]  # (B, 4, 6)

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
    w_type = g[:, OFF_WTYPE : OFF_WTYPE + N_CELL_TYPES * Z_CELL_DIM].reshape(b_size, N_CELL_TYPES, Z_CELL_DIM)
    b_type = g[:, OFF_WTYPE + N_CELL_TYPES * Z_CELL_DIM : OFF_WIRE]  # (B, 5)

    wire_raw = g[:, OFF_WIRE:V1_DIM].reshape(b_size, N_BRANCHES, WIRE_BR_DIM)
    wire_w1 = wire_raw[:, :, 0:50].reshape(b_size, N_BRANCHES, WIRE_HID_DIM, WIRE_IN_DIM)
    wire_b1 = wire_raw[:, :, 50:55]
    wire_w2 = wire_raw[:, :, 55:65].reshape(b_size, N_BRANCHES, WIRE_OUT_DIM, WIRE_HID_DIM)
    wire_b2 = wire_raw[:, :, 65:67]

    out: dict[str, torch.Tensor] = {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "lam_r": lam_r,
        "kappa_delta": kappa_delta,
        "beta_glob": beta_glob,
        "gamma_d": gamma_d,
        "lam_pre": lam_pre,
        "type_raw6": type_raw6,
        "mot_raw6": mot_raw6,
        "type_sigma_w0": type_sigma_w0,
        "type_a_act": type_a_act,
        "type_lam_u_logit": type_lam_u_logit,
        "type_lam_u": type_lam_u,
        "type_eta_w": type_eta_w,
        "type_lam_e_tick": type_lam_e_tick,
        "type_lam_w": type_lam_w,
        "mot_sigma_w0": mot_sigma_w0,
        "mot_a_act": mot_a_act,
        "mot_lam_u_logit": mot_lam_u_logit,
        "mot_lam_u": mot_lam_u,
        "mot_eta_w": mot_eta_w,
        "mot_lam_e_tick": mot_lam_e_tick,
        "mot_lam_w": mot_lam_w,
        "nuc_mu": nuc_mu,
        "nuc_sigma": nuc_sigma,
        "nuc_w_mix_raw": nuc_w_mix_raw,
        "nuc_w_mix": nuc_w_mix,
        "delta_nuc6": delta_nuc6,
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
# Dynamic-N_mid 3D Birth Development: Strict Dale E/I + Per-Type Base6
# ---------------------------------------------------------------------------

def _get_or_build_v1_seed_tpl(
    sk: int,
    n_mid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(eps_fg [n_fg,3], xi_node [n_src], eps_w [n_tis,12])`."""
    key = (int(sk), int(n_mid))
    if key in _V1_SEED_CACHE:
        _V1_SEED_CACHE.move_to_end(key)
        return _V1_SEED_CACHE[key]
    _, _, n_fg = _adaptive_bg_grid_axis(n_mid)
    n_tis = int(n_mid) + A_PORTS
    n_src = P_DIM + n_tis
    gen = torch.Generator(device="cpu").manual_seed(int(sk))
    eps_fg = torch.randn((n_fg, 3), generator=gen, dtype=torch.float32)
    xi_node = torch.randn((n_src,), generator=gen, dtype=torch.float32)
    eps_w = torch.randn((n_tis, K_IN), generator=gen, dtype=torch.float32)
    val = (eps_fg, xi_node, eps_w)
    _V1_SEED_CACHE[key] = val
    _V1_SEED_CACHE.move_to_end(key)
    while len(_V1_SEED_CACHE) > MAX_V1_SEED_CACHE:
        _V1_SEED_CACHE.popitem(last=False)
    return val


def _get_or_build_v1_seed_tpl_on_device(
    sk: int,
    n_mid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return birth-seed template resident on `device`, caching GPU copies to avoid per-wave H2D copies."""
    if device.type != "cuda":
        return _get_or_build_v1_seed_tpl(sk, n_mid)
    gkey = (int(sk), int(n_mid), str(device))
    if gkey in _V1_SEED_GPU_CACHE:
        _V1_SEED_GPU_CACHE.move_to_end(gkey)
        return _V1_SEED_GPU_CACHE[gkey]
    cpu_val = _get_or_build_v1_seed_tpl(sk, n_mid)
    gpu_val = (
        cpu_val[0].to(device=device, non_blocking=True),
        cpu_val[1].to(device=device, non_blocking=True),
        cpu_val[2].to(device=device, non_blocking=True),
    )
    _V1_SEED_GPU_CACHE[gkey] = gpu_val
    _V1_SEED_GPU_CACHE.move_to_end(gkey)
    while len(_V1_SEED_GPU_CACHE) > MAX_V1_SEED_GPU_CACHE:
        _V1_SEED_GPU_CACHE.popitem(last=False)
    return gpu_val


def _compute_s_out_counts_fast(nb_src_mid: torch.Tensor) -> torch.Tensor:
    """Zero-contention `(B, P_DIM)` outgoing edge count from each sensory port `0..15` into middle neurons."""
    b_size = int(nb_src_mid.shape[0])
    dev = nb_src_mid.device
    if b_size == 0:
        return torch.zeros((0, P_DIM), dtype=torch.int32, device=dev)
    flat = nb_src_mid.reshape(b_size, -1)
    nz = torch.nonzero(flat < P_DIM, as_tuple=False)
    if int(nz.shape[0]) == 0:
        return torch.zeros((b_size, P_DIM), dtype=torch.int32, device=dev)
    b_idx = nz[:, 0]
    s_idx = flat[b_idx, nz[:, 1]].to(torch.long)
    lin = b_idx * P_DIM + s_idx
    return torch.bincount(lin, minlength=b_size * P_DIM).reshape(b_size, P_DIM).to(torch.int32)


def _develop_v1_core(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    n_mid: int,
    allowed_types: tuple[int, ...],
    euclid_topo: bool,
    zero_birth_mu: bool,
    device: torch.device,
    chunk_b: int = 32,
    use_cuda_dev: bool = True,
) -> dict[str, torch.Tensor]:
    """Core batched 3D development pass for a given `(dec, seeds)` slice."""
    b_size = len(seeds)
    n_tis = n_mid + A_PORTS
    n_src = P_DIM + n_tis
    if n_src > 4096:
        raise ValueError(f"N_src={n_src} exceeds 12-bit packing capacity (4096)")

    # Gather deterministic birth-seed templates (GPU-resident cache when on CUDA)
    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    local_idx: list[int] = []
    for sk in seeds:
        isk = int(sk)
        if isk not in uniq_map:
            uniq_map[isk] = len(uniq_seeds)
            uniq_seeds.append(isk)
        local_idx.append(uniq_map[isk])
    tpls = [_get_or_build_v1_seed_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
    eps_fg = torch.stack([t[0] for t in tpls], dim=0).index_select(0, idx_t)
    xi_node = torch.stack([t[1] for t in tpls], dim=0).index_select(0, idx_t)
    eps_w = torch.stack([t[2] for t in tpls], dim=0).index_select(0, idx_t)

    # 1) Positions: S(16) + Mid(n_mid) + M(4)
    pos_s = v10b_sensory_coords(device)[None, :, :].expand(b_size, P_DIM, 3)
    pos_m = v10b_motor_coords(A_PORTS, device)[None, :, :].expand(b_size, A_PORTS, 3)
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

    # 3) Cell types (Mid from W_type @ z_mid + b_type masked to allowed_types; S & M marked EDGE_KIND_SENS_MOT=5)
    z_mid = z_cell[:, P_DIM : P_DIM + n_mid, :]  # (B, n_mid, 3)
    type_logits = torch.bmm(z_mid, dec["w_type"].transpose(1, 2)) + dec["b_type"][:, None, :]  # (B, n_mid, 5)
    allow_mask = torch.zeros((N_CELL_TYPES,), dtype=torch.bool, device=device)
    for t_id in allowed_types:
        allow_mask[int(t_id)] = True
    masked_logits = type_logits.masked_fill(~allow_mask[None, None, :], float("-inf"))
    cell_type_mid = torch.argmax(masked_logits, dim=-1).to(torch.int32).contiguous()  # (B, n_mid) in {0..4}
    kind_s = torch.full((b_size, P_DIM), EDGE_KIND_SENS_MOT, dtype=torch.int32, device=device)
    kind_m = torch.full((b_size, A_PORTS), EDGE_KIND_SENS_MOT, dtype=torch.int32, device=device)
    cell_type_src = torch.cat([kind_s, cell_type_mid, kind_m], dim=1).contiguous()  # (B, N_src) in {0..5}

    # 4) Per-type independent 6D base params + motor 6D base params + delta_nuc6 + W_node @ z_cell
    idx_t6 = cell_type_mid.to(torch.long)[:, :, None].expand(b_size, n_mid, 6)
    base6_mid = torch.gather(dec["type_raw6"], 1, idx_t6)  # (B, n_mid, 6)
    base6_mot = dec["mot_raw6"][:, None, :].expand(b_size, A_PORTS, 6)  # (B, 4, 6)
    base6_tis = torch.cat([base6_mid, base6_mot], dim=1)  # (B, N_tis, 6)

    pi_tis_nuc = pi_n[:, P_DIM:, 1:]  # (B, N_tis, 4)
    z_tis = z_cell[:, P_DIM:, :]      # (B, N_tis, 3)
    raw6_tis = (
        base6_tis
        + torch.einsum("bng,bgk->bnk", pi_tis_nuc, dec["delta_nuc6"])
        + torch.bmm(z_tis, dec["w_node"].transpose(1, 2))
    )

    sigma_w0_tis = torch.exp(raw6_tis[..., 0].clamp(-12.0, 12.0)).contiguous()
    a_act_tis = torch.exp(raw6_tis[..., 1].clamp(-12.0, 12.0)).contiguous()
    lam_u_logit_tis = raw6_tis[..., 2].clamp(-15.0, 15.0).contiguous()
    eta_w_tis = torch.exp(raw6_tis[..., 3].clamp(-12.0, 12.0)).contiguous()
    lam_e_tick_tis = torch.sigmoid(raw6_tis[..., 4]).contiguous()
    lam_w_tis = torch.sigmoid(raw6_tis[..., 5]).contiguous()

    # 5) Receiver K_CAND=32 NN -> 4-branch f_wire -> top K_IN=12 incoming edges (0 self-loops, 0 S->M shortcuts)
    k_v1 = _try_import_v1_kernel() if (use_cuda_dev and device.type == "cuda") else None
    if (
        k_v1 is not None
        and hasattr(k_v1, "run_v1_develop_wire_cuda")
        and n_src <= int(getattr(k_v1, "DEV_WIRE_MAX_N_SRC", 1920))
    ):
        nb_src, mu_syn = k_v1.run_v1_develop_wire_cuda(
            pos_src=pos_src,
            z_cell=z_cell,
            wire_w1=dec["wire_w1"],
            wire_b1=dec["wire_b1"],
            wire_w2=dec["wire_w2"],
            wire_b2=dec["wire_b2"],
            gamma_d=dec["gamma_d"],
            n_mid=n_mid,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
        )
    else:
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

            d_mat = torch.cdist(pos_tis_c, pos_c, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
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
            mu_c = (
                torch.zeros((c_sz, n_tis, K_IN), dtype=torch.float32, device=device)
                if zero_birth_mu
                else torch.gather(delta_mu, 2, sel_local)
            )
            nb_src_chunks.append(nb_src_c)
            mu_chunks.append(mu_c)

        nb_src = torch.cat(nb_src_chunks, dim=0).contiguous()  # (B, N_tis, 12)
        mu_syn = torch.cat(mu_chunks, dim=0).contiguous()      # (B, N_tis, 12)

    # 6) Pack nb_pk = (edge_kind << 12) | src_idx and compute Dale-constrained W0
    nb_kind = torch.gather(
        cell_type_src, 1, nb_src.reshape(b_size, -1).to(torch.long)
    ).reshape(b_size, n_tis, K_IN)  # (B, N_tis, 12) int32 in {0..5}
    nb_pk = ((nb_kind << 12) | nb_src).to(torch.int32).contiguous()

    inv_sqrt_k = 1.0 / math.sqrt(float(K_IN))
    w0 = (mu_syn + sigma_w0_tis[:, :, None] * eps_w) * inv_sqrt_k
    is_dale = (nb_kind == TYPE_EXC) | (nb_kind == TYPE_INHIB)
    w0 = torch.where(is_dale, w0.abs(), w0).contiguous()

    s_out_cnt = _compute_s_out_counts_fast(nb_src[:, :n_mid, :])
    s_out_min_b = s_out_cnt.amin(dim=-1)  # (B,) int32

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "cell_type_mid": cell_type_mid,
        "cell_type_src": cell_type_src,
        "nb_pk": nb_pk,
        "W0": w0,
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
    """Deterministic last-resort fallback after 64 resamples: wire any orphan S port (`edge_kind=5`) to nearest mid node."""
    dev = core["pos_src"].device
    nb_pk_cpu = core["nb_pk"][b_idx, :n_mid].detach().cpu().clone()  # (n_mid, 12)
    w0_cpu = core["W0"][b_idx, :n_mid].detach().cpu().clone()        # (n_mid, 12)
    nb_src_mid = (nb_pk_cpu & 0xFFF).to(torch.long)
    s_counts = _compute_s_out_counts_fast(nb_src_mid[None, :, :])[0]  # (16,)
    s_counts_list = [int(x) for x in s_counts.tolist()]
    missing_s = [s_i for s_i, c_i in enumerate(s_counts_list) if c_i < 1]
    if not missing_s:
        return

    # Copy tiny per-organism slices to CPU once (zero GPU syncs inside repair loop; exact FP32 parity)
    pos_b_cpu = core["pos_src"][b_idx].detach().cpu()
    pos_s = pos_b_cpu[:P_DIM, :]
    pos_mid = pos_b_cpu[P_DIM : P_DIM + n_mid, :]
    z_c = core["z_cell"][b_idx].detach().cpu()
    w1_b = dec["wire_w1"][b_idx : b_idx + 1].detach().cpu()
    b1_b = dec["wire_b1"][b_idx : b_idx + 1].detach().cpu()
    w2_b = dec["wire_w2"][b_idx : b_idx + 1].detach().cpu()
    b2_b = dec["wire_b2"][b_idx : b_idx + 1].detach().cpu()
    sig_cpu: list[float] = core["sigma_w0"][b_idx, :n_mid].detach().cpu().tolist()
    eps_cpu: list[list[float]] = core["eps_w"][b_idx, :n_mid, :].detach().cpu().tolist()
    nb_rows_cpu: list[list[int]] = nb_src_mid.tolist()
    inv_sqrt_k = 1.0 / math.sqrt(float(K_IN))

    used_mid: set[int] = set()
    for s_id in missing_s:
        d_vec_all = pos_mid - pos_s[s_id][None, :]
        d2_all = (d_vec_all * d_vec_all).sum(dim=-1)
        order_j = torch.argsort(d2_all, stable=True).tolist()
        j_pick = None
        for j in order_j:
            if s_id not in nb_rows_cpu[j] and j not in used_mid:
                j_pick = j
                break
        if j_pick is None:
            for j in order_j:
                if s_id not in nb_rows_cpu[j]:
                    j_pick = j
                    break
        assert j_pick is not None
        used_mid.add(j_pick)

        slot = K_IN - 1
        row_j = nb_rows_cpu[j_pick]
        for sl_try in range(K_IN - 1, -1, -1):
            old_src = row_j[sl_try]
            if old_src >= P_DIM or s_counts_list[old_src] > 1:
                slot = sl_try
                if old_src < P_DIM:
                    s_counts_list[old_src] -= 1
                break
        s_counts_list[s_id] += 1
        row_j[slot] = s_id
        # S ports have EDGE_KIND_SENS_MOT = 5 (signed drive, not Dale-clamped)
        nb_pk_cpu[j_pick, slot] = (EDGE_KIND_SENS_MOT << 12) | int(s_id)

        if zero_birth_mu:
            mu_val = 0.0
        else:
            dv = pos_mid[j_pick] - pos_s[s_id]
            d2 = float((dv * dv).sum().item())
            u_ij = dv / math.sqrt(max(d2, 1e-12)) if d2 > 1e-12 else torch.zeros((3,), dtype=torch.float32)
            e_1 = torch.cat(
                [z_c[s_id], z_c[P_DIM + j_pick], u_ij, torch.ones((1,), dtype=torch.float32)],
                dim=-1,
            ).reshape(1, 1, WIRE_IN_DIM)
            out_1 = _eval_parallel_wire_fused(e_1, w1_b, b1_b, w2_b, b2_b)
            mu_val = float(out_1[0, 0, 1].item())
        sig_j = float(sig_cpu[j_pick])
        eps_val = float(eps_cpu[j_pick][slot])
        w0_cpu[j_pick, slot] = (mu_val + sig_j * eps_val) * inv_sqrt_k

    core["nb_pk"][b_idx, :n_mid].copy_(nb_pk_cpu.to(device=dev))
    core["W0"][b_idx, :n_mid].copy_(w0_cpu.to(device=dev))
    core["s_out_min_b"][b_idx] = int(min(s_counts_list))


def develop_v1_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] = (0, 1, 2, 3, 4),
    act_mode: str | int = "postanh",
    trace_mode: str | int = "state",
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Develop a batch of 455D V1 genomes into dynamic-`n_mid` strict-Dale 5-cell-type neural tissue."""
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
    act_name, act_id = normalize_act_mode(act_mode)
    trace_name, trace_id = normalize_trace_mode(trace_mode)
    allow_tup = tuple(sorted(set(int(t) for t in allowed_types)))
    if not allow_tup or any(t < 0 or t >= N_CELL_TYPES for t in allow_tup):
        raise ValueError(f"Invalid allowed_types={allowed_types!r}")

    g_can = canonicalize_nuclei_by_x(g_in.to(device=dev, dtype=torch.float32))
    dec = decode_v1_genome(g_can)
    nm = int(n_mid)
    n_tis = nm + A_PORTS
    n_src = P_DIM + n_tis

    core = _develop_v1_core(
        dec=dec,
        seeds=seeds_l,
        n_mid=nm,
        allowed_types=allow_tup,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=dev,
    )

    # Deterministic <=64 resamples for any organism with s_out_min == 0 (single host sync per wave)
    s_mins_init = core["s_out_min_b"].detach().cpu().tolist()
    bad_idxs = [b for b, m in enumerate(s_mins_init) if int(m) < 1]
    max_attempts = 64
    resample_steps = 0
    _core_copy_keys = (
        "pos_src", "z_cell", "cell_type_mid", "cell_type_src", "nb_pk", "W0",
        "sigma_w0", "a_act", "lam_u_logit", "eta_w", "lam_e_tick",
        "lam_w", "s_out_min_b", "eps_w",
    )
    for attempt in range(1, max_attempts):
        if not bad_idxs:
            break
        resample_steps = attempt
        idx_t = torch.tensor(bad_idxs, dtype=torch.long, device=dev)
        sub_dec = {k: v.index_select(0, idx_t) for k, v in dec.items()}
        sub_seeds = [seeds_l[b] + attempt * 1_000_003 for b in bad_idxs]
        sub_core = _develop_v1_core(
            dec=sub_dec,
            seeds=sub_seeds,
            n_mid=nm,
            allowed_types=allow_tup,
            euclid_topo=bool(euclid_topo),
            zero_birth_mu=bool(zero_birth_mu),
            device=dev,
        )
        sub_mins = sub_core["s_out_min_b"].detach().cpu().tolist()
        acc_src: list[int] = []
        acc_dst: list[int] = []
        still_bad: list[int] = []
        is_last = attempt == max_attempts - 1
        for pos_i, orig_b in enumerate(bad_idxs):
            ok_i = int(sub_mins[pos_i]) >= 1
            if ok_i or is_last:
                acc_src.append(pos_i)
                acc_dst.append(orig_b)
            if not ok_i:
                still_bad.append(orig_b)
        if acc_dst:
            src_t = torch.tensor(acc_src, dtype=torch.long, device=dev)
            dst_t = torch.tensor(acc_dst, dtype=torch.long, device=dev)
            for ck in _core_copy_keys:
                core[ck].index_copy_(0, dst_t, sub_core[ck].index_select(0, src_t))
        bad_idxs = still_bad

    fallback_cnt = 0
    for orig_b in bad_idxs:
        _repair_missing_sensory_edges_single(
            b_idx=orig_b, core=core, dec=dec, n_mid=nm, zero_birth_mu=bool(zero_birth_mu)
        )
        fallback_cnt += 1

    # Hard structural invariants
    nb_src_m = core["nb_pk"][:, nm:, :] & 0xFFF
    s_to_m_shortcuts = int((nb_src_m < P_DIM).sum().item())
    assert s_to_m_shortcuts == 0, f"Forbidden S->M shortcuts detected: {s_to_m_shortcuts}"
    s_out_min = int(core["s_out_min_b"].amin().item())
    assert s_out_min >= 1, f"Failed to guarantee s_out_min >= 1 (got {s_out_min})"

    return {
        "b_size": b_size,
        "port_dim": P_DIM,
        "n_mid": nm,
        "a_ports": A_PORTS,
        "n_tis": n_tis,
        "n_src": n_src,
        "k_in": K_IN,
        "act_mode_name": act_name,
        "act_mode": act_id,
        "trace_mode_name": trace_name,
        "trace_mode": trace_id,
        "allowed_types": allow_tup,
        "pos_src": core["pos_src"],
        "z_cell": core["z_cell"],
        "cell_type_mid": core["cell_type_mid"],
        "cell_type_src": core["cell_type_src"],
        "nb_pk": core["nb_pk"],
        "W0": core["W0"],
        "a_act": core["a_act"],
        "lam_u_logit": core["lam_u_logit"],
        "eta_w": core["eta_w"],
        "lam_e_tick": core["lam_e_tick"],
        "lam_w": core["lam_w"],
        "d_ticks": dec["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous(),
        "lam_r": dec["lam_r"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "kappa_delta": dec["kappa_delta"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "beta_glob": dec["beta_glob"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "lam_pre": dec["lam_pre"].to(device=dev, dtype=torch.float32).reshape(b_size).contiguous(),
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "s_out_min": s_out_min,
        "s_out_min_b": core["s_out_min_b"],
        "s_out_resample_steps": resample_steps,
        "s_out_fallback_cnt": fallback_cnt,
    }


# ---------------------------------------------------------------------------
# Adult Rollout State Allocation & Dual-Permutation Equivariance Helpers
# ---------------------------------------------------------------------------

def init_v1_state(dev_bufs: dict[str, Any], *, r_off: float = 0.0) -> dict[str, torch.Tensor]:
    """Allocate fresh V1 adult rollout state buffers (`W, e, u, h, p_src, r_bar, reward_sum, score_sum, dead_cnt, act_cnt`)."""
    w0 = dev_bufs["W0"]
    dev = w0.device
    b_size = int(dev_bufs["b_size"])
    n_tis = int(dev_bufs["n_tis"])
    n_src = int(dev_bufs["n_src"])
    return {
        "W": w0.clone(),
        "e": torch.zeros((b_size, n_tis, K_IN), dtype=torch.float32, device=dev),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev),
        "p_src": torch.zeros((b_size, n_src), dtype=torch.float32, device=dev),
        "r_bar": torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=dev),
    }


def map_v1_target(tgt: torch.Tensor, action_perm: torch.Tensor) -> torch.Tensor:
    """Map 4-class target actions under motor port permutation `action_perm` for unified `ro4_direct`."""
    ap = action_perm.to(device=tgt.device, dtype=torch.long)
    if int(ap.numel()) != A_PORTS:
        raise ValueError(f"Expected action_perm of length {A_PORTS}, got {ap.numel()}")
    inv_ap = torch.argsort(ap)
    return inv_ap[tgt.to(torch.long)]


def permute_v1_state_and_params(
    dev_bufs: dict[str, Any],
    *,
    state_bufs: dict[str, torch.Tensor] | None = None,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    """Permute sensory ports S and motor ports M identically across `dev_bufs` (and optional `state_bufs`)."""
    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    if int(pp.numel()) != P_DIM or int(ap.numel()) != A_PORTS:
        raise ValueError(f"Expected port_perm({P_DIM}) and action_perm({A_PORTS}), got {pp.numel()}, {ap.numel()}")

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    tis_perm = torch.cat([mid_ar, n_mid + ap], dim=0)
    src_perm = torch.cat([pp, P_DIM + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(torch.long)
    kind_old = nb_old & (~0xFFF)
    src_new = inv_src[src_old]
    nb_new = (kind_old | src_new)[:, tis_perm, :].contiguous()

    dev_p: dict[str, Any] = dict(dev_bufs)
    dev_p["pos_src"] = dev_bufs["pos_src"][:, src_perm, :].contiguous()
    if "z_cell" in dev_bufs:
        dev_p["z_cell"] = dev_bufs["z_cell"][:, src_perm, :].contiguous()
    dev_p["cell_type_src"] = dev_bufs["cell_type_src"][:, src_perm].contiguous()
    dev_p["nb_pk"] = nb_new
    dev_p["W0"] = dev_bufs["W0"][:, tis_perm, :].contiguous()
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
            elif k == "p_src":
                sb_p[k] = v[:, src_perm].contiguous()
            else:
                sb_p[k] = v.clone()
    return dev_p, sb_p


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference Rollout & Unified CUDA/Torch Dispatcher
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_v1_rollout_torch(
    *,
    nb_pk: torch.Tensor,          # (B, N_tis, 12) int32
    W0: torch.Tensor,             # (B, N_tis, 12) float32
    a_act: torch.Tensor,          # (B, N_tis) float32
    lam_u_logit: torch.Tensor,    # (B, N_tis) float32
    eta_w: torch.Tensor,          # (B, N_tis) float32
    lam_e_tick: torch.Tensor,     # (B, N_tis) float32
    lam_w: torch.Tensor,          # (B, N_tis) float32
    d_ticks: torch.Tensor,        # (B,) int32
    lam_r: torch.Tensor,          # (B,) float32
    kappa_delta: torch.Tensor,    # (B,) float32
    beta_glob: torch.Tensor,      # (B,) float32
    lam_pre: torch.Tensor,        # (B,) float32
    obs_unit: torch.Tensor,       # (K, B_unit, 16) float32
    target_unit: torch.Tensor,    # (K, B_unit) int64/int32
    ready_unit: torch.Tensor,     # (K, B_unit) bool/uint8
    phase_unit: torch.Tensor | None = None,        # (K, B_unit) int8
    score_mask: torch.Tensor | None = None,        # (K,) uint8/bool
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    act_mode: int | str = ACT_POSTANH,
    trace_mode: int | str = TRACE_STATE,
    ablate_flags: int = 0,
    shuffled_rewards: torch.Tensor | None = None,  # (K, B) float32
    k_start: int = 0,
    k_end: int | None = None,
    record_traces: bool = False,
    return_state: bool = False,
    state_bufs: dict[str, torch.Tensor] | None = None,
    collect_live_diag: bool = False,
    record_ready_h: bool = False,
) -> dict[str, Any]:
    """Exact pure-FP32 PyTorch reference implementation matching `celltype_v1_kernel.py` equation-for-equation."""
    enforce_pure_fp32()
    dev = nb_pk.device
    b_size, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    assert k_in == K_IN
    n_mid = n_tis - A_PORTS
    assert n_mid > 0
    n_src = P_DIM + n_tis
    b_unit = int(obs_unit.shape[1])
    k_tot = int(obs_unit.shape[0])
    ks = int(k_start)
    ke = k_tot if k_end is None else int(k_end)
    k_len = ke - ks

    _, act_id = normalize_act_mode(act_mode)
    _, trace_id = normalize_trace_mode(trace_mode)

    plastic = (ablate_flags & ABL_NO_PLAST) == 0
    omit_sensory = (ablate_flags & ABL_OMIT_SENSORY) != 0
    omit_ctx = (ablate_flags & ABL_OMIT_CTX) != 0
    omit_cue1 = (ablate_flags & ABL_OMIT_CUE1) != 0
    freeze_mid_plast = (ablate_flags & ABL_FREEZE_MID_PLAST) != 0
    abl_inhib = (ablate_flags & ABL_INHIB) != 0
    abl_mul = (ablate_flags & ABL_MUL) != 0
    abl_gate = (ablate_flags & ABL_GATE) != 0
    abl_mod = (ablate_flags & ABL_MOD) != 0
    hold_input = (ablate_flags & ABL_HOLD_INPUT) != 0

    if state_bufs is None:
        W = W0.clone()
        e = torch.zeros((b_size, n_tis, K_IN), dtype=torch.float32, device=dev)
        u = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        p_src = torch.zeros((b_size, n_src), dtype=torch.float32, device=dev)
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
        p_src = state_bufs["p_src"]
        r_bar = state_bufs["r_bar"]
        reward_sum = state_bufs["reward_sum"]
        score_sum = state_bufs["score_sum"]
        dead_cnt = state_bufs["dead_cnt"]
        act_cnt = state_bufs["act_cnt"]

    rec_rew = torch.zeros((k_len, b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.zeros((k_len, b_size), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.zeros((k_len, b_size), dtype=torch.bool, device=dev) if record_traces else None

    # Pre-unpack neighbor source indices and edge-kind masks once
    nb_src = (nb_pk & 0xFFF).to(torch.long)            # (B, N_tis, 12)
    nb_src_flat = nb_src.reshape(b_size, n_tis * K_IN)
    nb_src_mid_flat = nb_src[:, :n_mid, :].reshape(b_size, n_mid * K_IN)
    nb_kind = (nb_pk >> 12) & 0x7

    is_drv_pos = (nb_kind == EDGE_KIND_SENS_MOT) | (nb_kind == TYPE_EXC)
    is_inh = nb_kind == TYPE_INHIB
    is_mul = nb_kind == TYPE_MUL
    is_gate = nb_kind == TYPE_GATE
    is_mod_mid = nb_kind[:, :n_mid, :] == TYPE_MOD
    is_dale = (nb_kind == TYPE_EXC) | (nb_kind == TYPE_INHIB)

    mot_only_mask: torch.Tensor | None = None
    if freeze_mid_plast:
        mot_only_mask = torch.zeros((1, n_tis, 1), dtype=torch.bool, device=dev)
        mot_only_mask[:, n_mid:, :] = True

    b_idx_ar = torch.arange(b_size, dtype=torch.long, device=dev)
    w_idx_b = b_idx_ar % b_unit
    d_ticks_i = d_ticks.to(device=dev, dtype=torch.int32).clamp_min(1)
    max_d = int(d_ticks_i.max().item()) if b_size > 0 else 0
    inv_d = (1.0 / d_ticks_i.to(torch.float32))[:, None, None]  # (B, 1, 1)
    om_lam_e = (1.0 - lam_e_tick)[:, :, None]                   # (B, N_tis, 1)
    om_lam_pre = (1.0 - lam_pre)[:, None]                       # (B, 1)

    zeros_obs = torch.zeros((b_size, P_DIM), dtype=torch.float32, device=dev)
    zeros_s = torch.zeros((b_size, P_DIM), dtype=torch.float32, device=dev)
    ones_mot = torch.ones((b_size, A_PORTS), dtype=torch.float32, device=dev)
    neg_one_act = torch.full((b_size,), -1, dtype=torch.long, device=dev)

    shuf_full = shuffled_rewards.to(device=dev, dtype=torch.float32) if shuffled_rewards is not None else None
    sc_mask_b = score_mask.to(device=dev, dtype=torch.bool) if score_mask is not None else None
    rdy_u_bool = ready_unit.to(device=dev, dtype=torch.bool)
    tgt_u_long = target_unit.to(device=dev, dtype=torch.long)
    ph_u = phase_unit.to(device=dev, dtype=torch.int8) if phase_unit is not None else None

    # Optional live-dynamics diagnostic accumulators (zero overhead when False)
    ever_active_mid = torch.zeros((b_size, n_mid), dtype=torch.bool, device=dev) if collect_live_diag else None
    fire_sum = 0.0
    sat_sum = 0.0
    active_pair_cnt = 0.0
    neg_neg_pair_cnt = 0.0
    ready_h_list: list[tuple[torch.Tensor, torch.Tensor]] = []  # list of (is_ready_mask [B], h_mid [B, n_mid])

    for k in range(ks, ke):
        k_loc = k - ks
        # 0) Sensory frame for tick k
        ph_k: torch.Tensor | None = None
        if omit_sensory:
            obs_k = zeros_obs
            if ph_u is not None and record_ready_h:
                ph_k = ph_u[k].index_select(0, w_idx_b)
        else:
            obs_k = obs_unit[k].index_select(0, w_idx_b)  # (B, 16)
            if ph_u is not None and (omit_ctx or omit_cue1 or record_ready_h):
                ph_k = ph_u[k].index_select(0, w_idx_b)
                if omit_ctx or omit_cue1:
                    zero_frame = torch.zeros((b_size,), dtype=torch.bool, device=dev)
                    if omit_ctx:
                        zero_frame = zero_frame | (ph_k == PHASE_CTX)
                    if omit_cue1:
                        zero_frame = zero_frame | (ph_k == PHASE_CUE1)
                    if bool(zero_frame.any().item()):
                        obs_k = torch.where(zero_frame[:, None], zeros_obs, obs_k)

        # 1) Microstep loop tau = 0 .. max_d - 1
        for tau in range(max_d):
            active = tau < d_ticks_i  # (B,)
            all_active = (max_d == 1) or bool(active.all().item())
            s_cur = obs_k if (tau == 0 or hold_input) else zeros_obs
            h_src = torch.cat([s_cur, h], dim=1)  # (B, N_src)

            if act_id == ACT_LIF:
                p_s_new = om_lam_pre * p_src[:, :P_DIM] + s_cur
                p_pre = torch.cat([p_s_new, p_src[:, P_DIM:]], dim=1)
            else:
                p_s_new = None
                p_pre = h_src

            h_i = torch.gather(h_src, 1, nb_src_flat).view(b_size, n_tis, K_IN)
            p_i = (
                torch.gather(p_pre, 1, nb_src_flat).view(b_size, n_tis, K_IN)
                if act_id == ACT_LIF
                else h_i
            )

            # Four-pathway accumulation (Mod edges skipped in forward)
            wh = W * h_i
            z_drv_pos = torch.where(is_drv_pos, wh, 0.0).sum(dim=-1)
            if abl_inhib:
                z_drv = z_drv_pos
            else:
                z_drv = z_drv_pos - torch.where(is_inh, wh, 0.0).sum(dim=-1)
            z_mul = torch.zeros_like(z_drv) if abl_mul else torch.where(is_mul, wh, 0.0).sum(dim=-1)
            z_gate = torch.zeros_like(z_drv) if abl_gate else torch.where(is_gate, wh, 0.0).sum(dim=-1)

            z_eff = (1.0 + torch.tanh(z_mul)) * z_drv
            alpha = torch.sigmoid(lam_u_logit + z_gate)
            u_pre = (1.0 - alpha) * u + alpha * z_eff

            # Activation platform (only these lines differ across BiTanh / PosTanh / LIF)
            if act_id == ACT_BITANH:
                u_next = u_pre
                h_next = torch.tanh(a_act * u_next)
                p_tis_next = h_next
            elif act_id == ACT_POSTANH:
                u_next = u_pre
                h_next = torch.tanh(a_act * u_next).clamp_min(0.0)
                p_tis_next = h_next
            else:
                u_pre_mid = u_pre[:, :n_mid]
                spk = (a_act[:, :n_mid] * u_pre_mid > 1.0).to(torch.float32)
                h_mid = spk
                u_mid = torch.where(spk > 0.5, 0.0, u_pre_mid)
                p_mid = om_lam_pre * p_src[:, P_DIM : P_DIM + n_mid] + spk

                u_mot = u_pre[:, n_mid:]
                h_mot = torch.tanh(a_act[:, n_mid:] * u_mot).clamp_min(0.0)
                p_mot = h_mot

                u_next = torch.cat([u_mid, u_mot], dim=1)
                h_next = torch.cat([h_mid, h_mot], dim=1)
                p_tis_next = torch.cat([p_mid, p_mot], dim=1)

            # Eligibility trace e across ALL 12 incoming edges (including Mod!; skipped when plastic=False matching CUDA #if PLASTIC)
            if plastic:
                e_base = e * om_lam_e if tau == 0 else e
                psi_mid = h_next[:, :n_mid] if trace_id == TRACE_STATE else (h_next[:, :n_mid] - h[:, :n_mid])
                psi = torch.cat([psi_mid, ones_mot], dim=1)
                e_next = e_base + (inv_d * psi[:, :, None]) * p_i
            else:
                e_next = e

            # Mask-update u, h, e, and p_src with active
            if all_active:
                u = u_next
                h = h_next
                e = e_next
                if act_id == ACT_LIF:
                    assert p_s_new is not None
                    p_src = torch.cat([p_s_new, p_tis_next], dim=1)
                else:
                    p_src = torch.cat([p_src[:, :P_DIM], p_tis_next], dim=1)
            else:
                a2 = active[:, None]
                a3 = active[:, None, None]
                u = torch.where(a2, u_next, u)
                h = torch.where(a2, h_next, h)
                e = torch.where(a3, e_next, e)
                p_tis_upd = torch.where(a2, p_tis_next, p_src[:, P_DIM:])
                if act_id == ACT_LIF:
                    assert p_s_new is not None
                    p_s_upd = torch.where(a2, p_s_new, p_src[:, :P_DIM])
                    p_src = torch.cat([p_s_upd, p_tis_upd], dim=1)
                else:
                    p_src = torch.cat([p_src[:, :P_DIM], p_tis_upd], dim=1)

        # Optional live-dynamics instrumentation at end of tick k
        if collect_live_diag:
            assert ever_active_mid is not None
            h_mid_cur = h[:, :n_mid]
            h_mid_abs = h_mid_cur.abs()
            ever_active_mid = ever_active_mid | (h_mid_abs > 1e-4)
            fire_sum += float((h_mid_abs > 1e-3).to(torch.float32).mean().item())
            sat_sum += float((h_mid_abs > 0.95).to(torch.float32).mean().item())
            h_src_end = torch.cat([obs_k, h], dim=1)
            h_pre_mid = torch.gather(h_src_end, 1, nb_src_mid_flat).view(b_size, n_mid, K_IN)
            both_act = (h_mid_abs[:, :, None] > 1e-3) & (h_pre_mid.abs() > 1e-3)
            both_neg = (h_mid_cur[:, :, None] < -1e-3) & (h_pre_mid < -1e-3)
            active_pair_cnt += float(both_act.sum().item())
            neg_neg_pair_cnt += float(both_neg.sum().item())

        if record_ready_h:
            rdy_ph = (
                (ph_k == PHASE_READY)
                if ph_k is not None
                else rdy_u_bool[k].index_select(0, w_idx_b)
            )
            if bool(rdy_ph.any().item()):
                ready_h_list.append((rdy_ph.detach().clone(), h[:, :n_mid].detach().clone()))

        # 2) End-of-tick unified ro4_direct readout + zero-dark & strict unique-max hard gate (unconditional M_4 equivariance)
        u_m = u[:, n_mid : n_mid + A_PORTS]  # (B, 4)
        u_max = u_m.amax(dim=-1, keepdim=True)
        tie_cnt = (u_m == u_max).sum(dim=-1)
        valid_act = torch.isfinite(u_m).all(dim=-1) & (u_m.abs().amax(dim=-1) > 0.0) & (tie_cnt == 1)
        act_raw = torch.argmax(u_m, dim=-1)
        act = torch.where(valid_act, act_raw, neg_one_act)
        one_hot = torch.nn.functional.one_hot(act.clamp_min(0), num_classes=A_PORTS).to(torch.float32)
        d_m = torch.where(valid_act[:, None], one_hot - 0.25, 0.0)

        # 3) Environment settlement
        rdy_k = rdy_u_bool[k].index_select(0, w_idx_b)
        tgt_k = tgt_u_long[k].index_select(0, w_idx_b)
        is_hit = rdy_k & valid_act & (act == tgt_k)

        r_true = torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev)
        r_true = torch.where(rdy_k & is_hit, float(r_hit), r_true)
        r_true = torch.where(rdy_k & (~is_hit), float(r_miss), r_true)

        reward_sum = reward_sum + r_true
        if sc_mask_b is not None:
            sc_idx = k if int(sc_mask_b.shape[0]) == k_tot else k_loc
            if bool(sc_mask_b[sc_idx].item()):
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
                if shuf_full is not None:
                    sk_idx = k if int(shuf_full.shape[0]) == k_tot else k_loc
                    if int(shuf_full.shape[1]) == b_size:
                        r_eff = shuf_full[sk_idx]
                    else:
                        r_eff = shuf_full[sk_idx, b_idx_ar % int(shuf_full.shape[1])]
                else:
                    r_eff = r_true

                delta = torch.tanh(kappa_delta * (r_eff - r_bar))
                r_bar = torch.where(do_up, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)

                # Local Mod-cell credit on middle neurons (no W_mod_in shortcut; Mod uses its own local state p_mod_src)
                if abl_mod:
                    z_mod = torch.zeros((b_size, n_mid), dtype=torch.float32, device=dev)
                else:
                    p_mod_src = p_src if act_id == ACT_LIF else torch.cat([zeros_s, h], dim=1)
                    p_mod_i = torch.gather(p_mod_src, 1, nb_src_mid_flat).view(b_size, n_mid, K_IN)
                    z_mod = torch.where(is_mod_mid, W[:, :n_mid, :] * p_mod_i, 0.0).sum(dim=-1)

                l_mid = delta[:, None] * (beta_glob[:, None] + torch.tanh(z_mod))
                l_mot = delta[:, None] * d_m
                l_tis = torch.cat([l_mid, l_mot], dim=1)  # (B, N_tis)

                rho_mid = h[:, :n_mid]
                rho_mot = torch.tanh(a_act[:, n_mid:] * u[:, n_mid:])
                rho_tis = torch.cat([rho_mid, rho_mot], dim=1)  # (B, N_tis)

                w_cand = (
                    (1.0 - lam_w[:, :, None] * (rho_tis * rho_tis)[:, :, None]) * W
                    + eta_w[:, :, None] * torch.tanh(l_tis[:, :, None] * e)
                )
                # Strict Dale non-negative projection for middle Exc and Inhib edges
                w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)

                up_mask = do_up[:, None, None]
                if freeze_mid_plast:
                    assert mot_only_mask is not None
                    up_mask = up_mask & mot_only_mask
                W = torch.where(up_mask, w_cand, W)

    if state_bufs is not None:
        state_bufs["W"].copy_(W)
        state_bufs["e"].copy_(e)
        state_bufs["u"].copy_(u)
        state_bufs["h"].copy_(h)
        state_bufs["p_src"].copy_(p_src)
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
        out["p_src"] = p_src
        out["r_bar"] = r_bar
    if collect_live_diag:
        assert ever_active_mid is not None
        out["live_diag"] = {
            "alive_frac": round(float(ever_active_mid.to(torch.float32).mean().item()), 5),
            "firing_density": round(fire_sum / float(max(1, k_len)), 5),
            "sat_frac": round(sat_sum / float(max(1, k_len)), 5),
            "neg_neg_frac": round(neg_neg_pair_cnt / max(1.0, active_pair_cnt), 5),
            "dw_active_frac": round(float(((W - W0).abs() > 1e-4).to(torch.float32).mean().item()), 5),
        }
    if record_ready_h:
        out["ready_h_list"] = ready_h_list
    return out


def _try_import_v1_kernel() -> Any | None:
    try:
        from experiments.evo.brains import celltype_v1_kernel as k_v1

        return k_v1
    except ImportError:
        return None


def suggest_v1_chunk_trials(
    max_d_ticks: int,
    *,
    gpu_profile: str = "auto",
    total_ticks: int = 7200,
    b_size: int = 64,
    n_mid: int = DEFAULT_N_MID,
) -> int:
    """Resolve WDDM TDR-safe chunk size, delegating cleanly to `celltype_v1_kernel` or `celltype_v0_kernel`."""
    k_v1 = _try_import_v1_kernel()
    if k_v1 is not None and hasattr(k_v1, "suggest_v1_chunk_trials"):
        return int(
            k_v1.suggest_v1_chunk_trials(
                max_d_ticks,
                gpu_profile=gpu_profile,
                total_ticks=total_ticks,
                b_size=b_size,
                n_mid=n_mid,
            )
        )
    try:
        from experiments.evo.brains import celltype_v0_kernel as k_v0

        return int(
            k_v0.suggest_v10b_chunk_trials(
                max_d_ticks,
                gpu_profile=gpu_profile,
                total_ticks=total_ticks,
                b_size=b_size,
                n_mid=n_mid,
            )
        )
    except ImportError:
        return max(1, min(int(total_ticks), 240 if sys.platform == "win32" else int(total_ticks)))


def run_v1_rollout(
    dev_bufs: dict[str, Any],
    stream: Any,
    *,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_mod: bool = False,
    input_mode: str | None = None,
    score_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    k_start: int = 0,
    k_end: int | None = None,
    record_traces: bool = False,
    return_state: bool = False,
    state_bufs: dict[str, torch.Tensor] | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Unified V1 rollout dispatcher: runs NVRTC CUDA kernel on CUDA when available, or pure-FP32 PyTorch reference."""
    eff_act_raw = dev_bufs.get("act_mode", ACT_POSTANH) if act_mode is None else act_mode
    eff_trace_raw = dev_bufs.get("trace_mode", TRACE_STATE) if trace_mode is None else trace_mode
    _, eff_act_id = normalize_act_mode(eff_act_raw)
    _, eff_trace_id = normalize_trace_mode(eff_trace_raw)

    im = str(getattr(stream, "input_mode", "pulse") if input_mode is None else input_mode).strip().lower()
    flags = pack_v1_ablate_flags(
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
        ablate_mul=ablate_mul,
        ablate_gate=ablate_gate,
        ablate_mod=ablate_mod,
        input_mode=im,
    )
    dev = dev_bufs["nb_pk"].device
    b_req = str(backend).strip().lower()
    use_cuda = False
    k_v1 = None
    if b_req in ("cuda", "nvrtc"):
        if dev.type != "cuda":
            raise RuntimeError(f"backend={backend!r} requested, but tensors are on {dev}")
        k_v1 = _try_import_v1_kernel()
        if k_v1 is None:
            raise ImportError("celltype_v1_kernel.py is not available for backend='cuda'")
        use_cuda = True
    elif b_req == "auto":
        if dev.type == "cuda":
            k_v1 = _try_import_v1_kernel()
            use_cuda = k_v1 is not None
    elif b_req not in ("torch", "pytorch", "cpu"):
        raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'cuda', or 'torch'")

    ks = int(k_start)
    tot_t = int(stream.total_ticks)
    ke = tot_t if k_end is None else int(k_end)
    sliced = (ks > 0) or (ke < tot_t)

    if use_cuda and k_v1 is not None:
        obs_u = stream.obs_unit[ks:ke] if sliced else stream.obs_unit
        tgt_u = stream.target_unit[ks:ke] if sliced else stream.target_unit
        rdy_u = stream.ready_unit[ks:ke] if sliced else stream.ready_unit
        ph_u = getattr(stream, "phase_unit", None)
        if ph_u is not None and sliced:
            ph_u = ph_u[ks:ke]
        sm_u = score_mask[ks:ke] if (score_mask is not None and sliced and int(score_mask.shape[0]) == tot_t) else score_mask
        shuf_u = (
            shuffled_rewards[ks:ke]
            if (shuffled_rewards is not None and int(shuffled_rewards.shape[0]) == tot_t and sliced)
            else shuffled_rewards
        )

        eff_chunk = chunk_trials
        if eff_chunk is None and int(obs_u.shape[0]) > 0 and int(dev_bufs["b_size"]) > 0:
            max_d = int(dev_bufs["d_ticks"].max().item())
            eff_chunk = suggest_v1_chunk_trials(
                max_d,
                gpu_profile=gpu_profile,
                total_ticks=int(obs_u.shape[0]),
                b_size=int(dev_bufs["b_size"]),
                n_mid=int(dev_bufs["n_mid"]),
            )

        allowed_t = dev_bufs.get("allowed_types", (0, 1, 2, 3, 4))
        is_two_type = bool(allowed_t) and all(int(t) in (TYPE_EXC, TYPE_INHIB) for t in allowed_t)
        cuda_kwargs: dict[str, Any] = {
            "nb_pk": dev_bufs["nb_pk"],
            "W0": dev_bufs["W0"],
            "a_act": dev_bufs["a_act"],
            "lam_u_logit": dev_bufs["lam_u_logit"],
            "eta_w": dev_bufs["eta_w"],
            "lam_e_tick": dev_bufs["lam_e_tick"],
            "lam_w": dev_bufs["lam_w"],
            "d_ticks": dev_bufs["d_ticks"],
            "lam_r": dev_bufs["lam_r"],
            "kappa_delta": dev_bufs["kappa_delta"],
            "beta_glob": dev_bufs["beta_glob"],
            "lam_pre": dev_bufs["lam_pre"],
            "obs_unit": obs_u.contiguous(),
            "target_unit": tgt_u.contiguous(),
            "ready_unit": rdy_u.contiguous(),
            "phase_unit": ph_u.contiguous() if ph_u is not None else None,
            "score_mask": sm_u.contiguous() if sm_u is not None else None,
            "r_hit": float(stream.r_hit),
            "r_miss": float(stream.r_miss),
            "r_off": float(stream.r_off),
            "act_mode": int(eff_act_id),
            "trace_mode": int(eff_trace_id),
            "ablate_flags": int(flags),
            "two_type": is_two_type,
            "shuffled_rewards": shuf_u.contiguous() if shuf_u is not None else None,
            "input_mode": im,
            "gpu_profile": str(gpu_profile),
            "chunk_trials": eff_chunk,
            "record_traces": bool(record_traces),
            "return_state": bool(return_state),
        }
        sig_params = inspect.signature(k_v1.run_v1_rollout_cuda).parameters
        if state_bufs is not None:
            if "state_bufs" in sig_params:
                cuda_kwargs["state_bufs"] = state_bufs
            else:
                raise TypeError("celltype_v1_kernel.run_v1_rollout_cuda does not accept state_bufs")
        # Filter optional kwargs only if kernel signature omits them
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
            cuda_kwargs = {k: v for k, v in cuda_kwargs.items() if k in sig_params}

        res = k_v1.run_v1_rollout_cuda(**cuda_kwargs)
        res.setdefault("backend", "cuda")
        return res

    return run_v1_rollout_torch(
        nb_pk=dev_bufs["nb_pk"],
        W0=dev_bufs["W0"],
        a_act=dev_bufs["a_act"],
        lam_u_logit=dev_bufs["lam_u_logit"],
        eta_w=dev_bufs["eta_w"],
        lam_e_tick=dev_bufs["lam_e_tick"],
        lam_w=dev_bufs["lam_w"],
        d_ticks=dev_bufs["d_ticks"],
        lam_r=dev_bufs["lam_r"],
        kappa_delta=dev_bufs["kappa_delta"],
        beta_glob=dev_bufs["beta_glob"],
        lam_pre=dev_bufs["lam_pre"],
        obs_unit=stream.obs_unit,
        target_unit=stream.target_unit,
        ready_unit=stream.ready_unit,
        phase_unit=getattr(stream, "phase_unit", None),
        score_mask=score_mask,
        r_hit=float(stream.r_hit),
        r_miss=float(stream.r_miss),
        r_off=float(stream.r_off),
        act_mode=int(eff_act_id),
        trace_mode=int(eff_trace_id),
        ablate_flags=int(flags),
        shuffled_rewards=shuffled_rewards,
        k_start=ks,
        k_end=ke,
        record_traces=bool(record_traces),
        return_state=bool(return_state),
        state_bufs=state_bufs,
    )


# ---------------------------------------------------------------------------
# Built-in Developmental, S->M Reachability & Live Rollout Diagnostics
# ---------------------------------------------------------------------------

def _compute_s2m_active_node_counts(
    *,
    nb_pk: torch.Tensor,          # (B_sub, N_tis, 12) int32 (CPU)
    cell_type_mid: torch.Tensor,  # (B_sub, n_mid) int32 (CPU)
    n_mid: int,
) -> tuple[list[int], int]:
    """Compute per-type active on-duty middle-neuron counts on valid `S -> M` driving+modulatory paths.

    Forward driving reachability (`reach_s`):
      - Starts at sensory ports `0..15`.
      - Propagates along driving edges (`edge_kind in {Sens/Mot(5), Exc(0), Inhib(1)}`).
      - Any middle neuron (including Mul/Gate/Mod) receiving a driving edge from a `reach_s` source becomes `reach_s`.
    Backward motor influence (`reach_m`):
      - Starts at motor ports `P_DIM + n_mid .. N_src - 1`.
      - Propagates backward along any edge into a node that is both `reach_s` and `reach_m` (covering direct
        driving, forward Mul/Gate modulation, and local Mod plasticity credit on active S->M nodes).
    A middle neuron is counted as active on-duty iff `reach_s & reach_m`.
    """
    b_sub = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    n_src = P_DIM + n_tis
    nb_src = (nb_pk & 0xFFF).to(torch.long)   # (B_sub, N_tis, 12)
    nb_kind = (nb_pk >> 12) & 0x7             # (B_sub, N_tis, 12)
    is_drv_edge = (nb_kind == EDGE_KIND_SENS_MOT) | (nb_kind == TYPE_EXC) | (nb_kind == TYPE_INHIB)

    b_ar = torch.arange(b_sub, dtype=torch.long)[:, None, None]
    reach_s = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_s[:, :P_DIM] = True

    # Forward fixed-point propagation along driving edges
    for _ in range(n_tis):
        src_r = reach_s[b_ar, nb_src] & is_drv_edge
        tis_new = reach_s[:, P_DIM:] | src_r.any(dim=-1)
        if bool((tis_new == reach_s[:, P_DIM:]).all().item()):
            break
        reach_s[:, P_DIM:] = tis_new

    # Backward fixed-point propagation from M along edges feeding active (reach_s & reach_m) receivers
    reach_m = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_m[:, P_DIM + n_mid :] = True

    for _ in range(n_tis):
        recv_active = reach_s[:, P_DIM:] & reach_m[:, P_DIM:]  # (B_sub, N_tis)
        edge_active = recv_active[:, :, None].expand(b_sub, n_tis, K_IN)
        src_flat = nb_src.reshape(b_sub, -1)
        act_flat = edge_active.reshape(b_sub, -1).to(torch.int32)
        cnt_m = reach_m.to(torch.int32)
        cnt_m.scatter_add_(1, src_flat, act_flat)
        next_m = cnt_m > 0
        if bool((next_m == reach_m).all().item()):
            break
        reach_m = next_m

    active_mid = reach_s[:, P_DIM : P_DIM + n_mid] & reach_m[:, P_DIM : P_DIM + n_mid]  # (B_sub, n_mid)
    counts_per_type = [
        int(round(float(((cell_type_mid == t) & active_mid).sum().item()) / float(max(1, b_sub))))
        for t in range(N_CELL_TYPES)
    ]
    return counts_per_type, int(sum(counts_per_type))


def _slice_dev_bufs(dev_bufs: dict[str, Any], b_take: int) -> dict[str, Any]:
    """Slice first `b_take` organisms from `dev_bufs` without copying genomes."""
    out: dict[str, Any] = dict(dev_bufs)
    out["b_size"] = int(b_take)
    for k in (
        "pos_src", "z_cell", "cell_type_mid", "cell_type_src", "nb_pk", "W0",
        "a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w",
        "d_ticks", "lam_r", "kappa_delta", "beta_glob", "lam_pre", "s_out_min_b",
    ):
        if k in dev_bufs and isinstance(dev_bufs[k], torch.Tensor):
            out[k] = dev_bufs[k][:b_take].contiguous()
    return out


@torch.no_grad()
def compute_v1_dev_and_live_diagnostics(
    dev_bufs: dict[str, Any],
    *,
    stream: Any | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    input_mode: str | None = None,
    diag_ticks: int = 150,
    diag_b: int = 4,
) -> dict[str, Any]:
    """Compute structural/reachability diagnostics plus optional live rollout dynamics metrics.

    Always returns:
      - `node_frac` (5 floats), `edge_frac` (5 floats), `sens_mot_edge_frac` (float)
      - `ctx_zone_types` (5 floats), `obs_zone_types` (5 floats)
      - `active_s2m_node_counts` (5 ints), `s2m_total_active` (int)
    When `stream is not None`, also computes live rollout metrics over `min(diag_ticks, stream.total_ticks)`:
      - `alive_frac`, `firing_density`, `sat_frac`, `neg_neg_frac`, `dw_active_frac`, `ctx_ready_rel_diff`
    """
    n_mid = int(dev_bufs["n_mid"])
    b_size = int(dev_bufs["b_size"])
    ct_mid = dev_bufs["cell_type_mid"].detach().cpu()        # (B, n_mid)
    nb_pk = dev_bufs["nb_pk"].detach().cpu()                 # (B, N_tis, 12)
    nb_kind = ((nb_pk >> 12) & 0x7).to(torch.long)
    nb_src_mid = (nb_pk[:, :n_mid, :] & 0xFFF).to(torch.long)

    # 1) Middle-layer cell-type fractions
    tot_nodes = max(1, int(ct_mid.numel()))
    node_frac = [round(float((ct_mid == t).sum().item()) / float(tot_nodes), 5) for t in range(N_CELL_TYPES)]

    # 2) Incoming synapse sender-type fractions across all N_tis * 12 synapses
    tot_edges = max(1, int(nb_kind.numel()))
    edge_frac = [round(float((nb_kind == t).sum().item()) / float(tot_edges), 5) for t in range(N_CELL_TYPES)]
    sens_mot_edge_frac = round(float((nb_kind == EDGE_KIND_SENS_MOT).sum().item()) / float(tot_edges), 5)

    # 3) 1-hop cortical target zones: CTX organ zone (S ports 10..15) vs primary OBS organ zone (S ports 0..9)
    in_ctx_zone = ((nb_src_mid >= 10) & (nb_src_mid < P_DIM)).any(dim=-1)
    in_obs_zone = (nb_src_mid < 10).any(dim=-1)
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

    # 4) True on-duty S->M reachability per cell type (averaged across up to 4 birth seeds)
    reach_b = min(b_size, max(1, int(diag_b)))
    active_s2m_counts, s2m_total_active = _compute_s2m_active_node_counts(
        nb_pk=nb_pk[:reach_b],
        cell_type_mid=ct_mid[:reach_b],
        n_mid=n_mid,
    )

    eff_act_raw = dev_bufs.get("act_mode", ACT_POSTANH) if act_mode is None else act_mode
    eff_trace_raw = dev_bufs.get("trace_mode", TRACE_STATE) if trace_mode is None else trace_mode
    act_name, act_id = normalize_act_mode(eff_act_raw)
    trace_name, trace_id = normalize_trace_mode(eff_trace_raw)

    stats: dict[str, Any] = {
        "n_mid": n_mid,
        "a_ports": A_PORTS,
        "act_mode": act_name,
        "trace_mode": trace_name,
        "allowed_types": list(dev_bufs["allowed_types"]),
        "s_to_m_shortcuts": int(dev_bufs["s_to_m_shortcuts"]),
        "s_out_min": int(dev_bufs["s_out_min"]),
        "ctx_zone_nodes_mean": round(float(ctx_cnt) / float(max(1, b_size)), 2),
        "obs_zone_nodes_mean": round(float(obs_cnt) / float(max(1, b_size)), 2),
        "node_frac": node_frac,
        "edge_frac": edge_frac,
        "sens_mot_edge_frac": sens_mot_edge_frac,
        "ctx_zone_types": ctx_zone_types,
        "obs_zone_types": obs_zone_types,
        "active_s2m_node_counts": active_s2m_counts,
        "s2m_total_active": s2m_total_active,
    }

    if stream is not None and int(stream.total_ticks) > 0 and b_size > 0:
        b_take = min(b_size, max(1, int(diag_b)))
        k_diag = min(int(diag_ticks), int(stream.total_ticks))
        sub = _slice_dev_bufs(dev_bufs, b_take)
        im = str(getattr(stream, "input_mode", "pulse") if input_mode is None else input_mode).strip().lower()
        flags_base = pack_v1_ablate_flags(plastic=True, input_mode=im)
        flags_noctx = pack_v1_ablate_flags(plastic=True, omit_ctx=True, input_mode=im)

        r_base = run_v1_rollout_torch(
            nb_pk=sub["nb_pk"],
            W0=sub["W0"],
            a_act=sub["a_act"],
            lam_u_logit=sub["lam_u_logit"],
            eta_w=sub["eta_w"],
            lam_e_tick=sub["lam_e_tick"],
            lam_w=sub["lam_w"],
            d_ticks=sub["d_ticks"],
            lam_r=sub["lam_r"],
            kappa_delta=sub["kappa_delta"],
            beta_glob=sub["beta_glob"],
            lam_pre=sub["lam_pre"],
            obs_unit=stream.obs_unit,
            target_unit=stream.target_unit,
            ready_unit=stream.ready_unit,
            phase_unit=getattr(stream, "phase_unit", None),
            r_hit=float(stream.r_hit),
            r_miss=float(stream.r_miss),
            r_off=float(stream.r_off),
            act_mode=act_id,
            trace_mode=trace_id,
            ablate_flags=flags_base,
            k_start=0,
            k_end=k_diag,
            record_traces=False,
            return_state=True,
            collect_live_diag=True,
            record_ready_h=True,
        )
        r_noctx = run_v1_rollout_torch(
            nb_pk=sub["nb_pk"],
            W0=sub["W0"],
            a_act=sub["a_act"],
            lam_u_logit=sub["lam_u_logit"],
            eta_w=sub["eta_w"],
            lam_e_tick=sub["lam_e_tick"],
            lam_w=sub["lam_w"],
            d_ticks=sub["d_ticks"],
            lam_r=sub["lam_r"],
            kappa_delta=sub["kappa_delta"],
            beta_glob=sub["beta_glob"],
            lam_pre=sub["lam_pre"],
            obs_unit=stream.obs_unit,
            target_unit=stream.target_unit,
            ready_unit=stream.ready_unit,
            phase_unit=getattr(stream, "phase_unit", None),
            r_hit=float(stream.r_hit),
            r_miss=float(stream.r_miss),
            r_off=float(stream.r_off),
            act_mode=act_id,
            trace_mode=trace_id,
            ablate_flags=flags_noctx,
            k_start=0,
            k_end=k_diag,
            record_traces=False,
            return_state=True,
            collect_live_diag=False,
            record_ready_h=True,
        )

        # Compute mean relative L2 state difference at READY ticks between base and omit_ctx
        rel_diffs: list[float] = []
        base_rlist = r_base.get("ready_h_list", [])
        noctx_rlist = r_noctx.get("ready_h_list", [])
        for (m_b, h_b), (_, h_n) in zip(base_rlist, noctx_rlist):
            num = torch.linalg.vector_norm(h_b - h_n, dim=-1)
            den = torch.linalg.vector_norm(h_b, dim=-1).clamp_min(1e-6)
            rel = num / den
            if bool(m_b.any().item()):
                rel_diffs.extend(rel[m_b].detach().cpu().tolist())
        if rel_diffs:
            ctx_ready_rel_diff = round(float(np.mean(rel_diffs)), 5)
        else:
            h_b_end = r_base["h"][:, :n_mid]
            h_n_end = r_noctx["h"][:, :n_mid]
            num = torch.linalg.vector_norm(h_b_end - h_n_end, dim=-1)
            den = torch.linalg.vector_norm(h_b_end, dim=-1).clamp_min(1e-6)
            ctx_ready_rel_diff = round(float((num / den).mean().item()), 5)

        live_d = dict(r_base["live_diag"])
        live_d["ctx_ready_rel_diff"] = ctx_ready_rel_diff
        stats.update(live_d)
        stats["diag_ticks"] = k_diag
        stats["diag_b"] = b_take

    return stats


# ---------------------------------------------------------------------------
# Candidate Evaluation, 12-Probe Blind Eval, Extra Exams & Meta4i-v3 Training
# ---------------------------------------------------------------------------

def eval_v1_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: V10BStream,
    score_mask: torch.Tensor,
    act_mode: str | int = "postanh",
    trace_mode: str | int = "state",
    allowed_types: tuple[int, ...] = (0, 1, 2, 3, 4),
    n_mid: int = DEFAULT_N_MID,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device,
) -> torch.Tensor:
    """Evaluate 455D V1 candidates in LPT-sorted waves by descending `d_ticks`."""
    enforce_pure_fp32()
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    g_can = canonicalize_nuclei_by_x(cand_vecs.to(dtype=torch.float32))
    dec = decode_v1_genome(g_can)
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
    k_v1_cap = _try_import_v1_kernel()
    if device.type == "cuda" and k_v1_cap is not None and hasattr(k_v1_cap, "suggest_v1_max_eval_b"):
        max_eval_b = int(
            k_v1_cap.suggest_v1_max_eval_b(
                gpu_profile=gpu_profile, n_dev=n_dev, n_reps=n_reps, n_mid=n_mid
            )
        )
    else:
        max_eval_b = v0._suggest_max_eval_b(device, n_mid, gpu_profile=gpu_profile)
    max_cands_launch = max(1, max_eval_b // w_per_cand)
    ready_cnt_u = (stream_dev.ready_unit.bool() & score_mask[:, None].bool()).to(torch.float32).sum(dim=0).clamp_min(1.0)

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        ed = min(v_tot, st + max_cands_launch)
        c_sub = cand_sorted[st:ed]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V1_DIM).reshape(b_tot, V1_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]

        dev_b = develop_v1_batch(
            batched_g,
            birth_seeds=b_seeds_flat,
            n_mid=n_mid,
            allowed_types=allowed_types,
            act_mode=act_mode,
            trace_mode=trace_mode,
            device=device,
        )
        res = run_v1_rollout(
            dev_b,
            stream_dev,
            act_mode=act_mode,
            trace_mode=trace_mode,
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


def eval_v1_on_stream(
    *,
    genome: torch.Tensor,
    stream: V10BStream,
    act_mode: str | int = "postanh",
    trace_mode: str | int = "state",
    allowed_types: tuple[int, ...] | list[int] = (0, 1, 2, 3, 4),
    n_mid: int = DEFAULT_N_MID,
    eval_reps: int = 4,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_mod: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    input_mode: str | None = None,
    run_live_diag: bool = False,
    diag_ticks: int = 150,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a single 455D V1 genome on a given world stream with any ablation flag combination."""
    dev = stream.device if device is None else torch.device(device)
    n_w = int(stream.b_unit)
    reps = int(eval_reps)
    b_tot = n_w * reps
    g_can = canonicalize_nuclei_by_x(genome.to(device=dev, dtype=torch.float32))
    g_bat = g_can[None, :].expand(b_tot, V1_DIM).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(reps) for w in range(n_w)]

    dev_b = develop_v1_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=n_mid,
        allowed_types=allowed_types,
        act_mode=act_mode,
        trace_mode=trace_mode,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=dev,
    )
    res = run_v1_rollout(
        dev_b,
        stream,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
        ablate_mul=ablate_mul,
        ablate_gate=ablate_gate,
        ablate_mod=ablate_mod,
        input_mode=input_mode,
        shuffled_rewards=shuffled_rewards,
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
    dev_stats = compute_v1_dev_and_live_diagnostics(
        dev_b,
        stream=(stream if run_live_diag else None),
        act_mode=act_mode,
        trace_mode=trace_mode,
        input_mode=input_mode,
        diag_ticks=diag_ticks,
    )
    return {
        "summary": summary,
        "world_means": world_means,
        "per_rep_world": per_rep_world,
        "rec_rew": rec_rew,
        "dev_stats": dev_stats,
        "dead_motor_frac": round(float(res["dead_cnt"].sum().item() / max(1.0, float(rec_cm.sum().item()))), 5),
        "backend": res.get("backend", backend),
    }


def _resolve_v1_arm_cfg(
    *,
    arm: str | None,
    act_mode: str | int | None,
    trace_mode: str | int | None,
    port_mode: str | None,
    allowed_types: tuple[int, ...] | list[int] | None,
) -> tuple[str, int, str, int, str, tuple[int, ...]]:
    if arm is not None:
        act_a, tr_a, pm_a, allow_a = parse_v1_arm(arm)
        eff_act_raw = act_a if act_mode is None else act_mode
        eff_tr_raw = tr_a if trace_mode is None else trace_mode
        eff_pm = pm_a if port_mode is None else str(port_mode)
        eff_allow = allow_a if allowed_types is None else tuple(int(x) for x in allowed_types)
    else:
        eff_act_raw = "postanh" if act_mode is None else act_mode
        eff_tr_raw = "state" if trace_mode is None else trace_mode
        eff_pm = "typed" if port_mode is None else str(port_mode)
        eff_allow = (0, 1, 2, 3, 4) if allowed_types is None else tuple(int(x) for x in allowed_types)
    act_name, act_id = normalize_act_mode(eff_act_raw)
    trace_name, trace_id = normalize_trace_mode(eff_tr_raw)
    return act_name, act_id, trace_name, trace_id, eff_pm, eff_allow


def evaluate_v1_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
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
    run_live_diag: bool = True,
    diag_ticks: int = 150,
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Full V1 blind evaluation (`1200/2400` dual horizons + 12 strictly paired causal probes + reachability & live diagnostics)."""
    act_name, act_id, trace_name, trace_id, eff_pm, eff_allow = _resolve_v1_arm_cfg(
        arm=arm,
        act_mode=act_mode,
        trace_mode=trace_mode,
        port_mode=port_mode,
        allowed_types=allowed_types,
    )
    dev = torch.device(device)
    primary_m = "mix_exam_acc" if str(world_tag).strip().lower() == "ep3_a4" else "commit_acc"
    t0 = time.perf_counter()

    g = canonicalize_nuclei_by_x(genome.to(dtype=torch.float32).detach().cpu())
    out: dict[str, Any] = {
        "config": {
            "arm": arm,
            "act_mode": act_name,
            "act_mode_id": act_id,
            "trace_mode": trace_name,
            "trace_mode_id": trace_id,
            "readout": "ro4_direct",
            "port_mode": eff_pm,
            "allowed_types": list(eff_allow),
            "n_mid": int(n_mid),
            "a_ports": A_PORTS,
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
            a_ports=A_PORTS, input_mode=input_mode, device=dev,
        )
        e12 = eval_v1_on_stream(
            genome=g, stream=st_12, act_mode=act_name, trace_mode=trace_name,
            allowed_types=eff_allow, n_mid=n_mid, eval_reps=eval_reps,
            input_mode=input_mode, run_live_diag=(run_live_diag and not (run_2400 or run_ablations)),
            diag_ticks=diag_ticks, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
            backend=backend, device=dev,
        )
        out["eval_1200"] = e12["summary"]
        out["dead_motor_frac_1200"] = e12["dead_motor_frac"]
        out["dev_stats"] = e12["dev_stats"]

    if run_2400 or run_ablations:
        st_24 = build_v10b_stream(
            world_tag, eval_seeds, era_len=int(era_long), port_mode=eff_pm,
            a_ports=A_PORTS, input_mode=input_mode, device=dev,
        )
        e24 = eval_v1_on_stream(
            genome=g, stream=st_24, act_mode=act_name, trace_mode=trace_name,
            allowed_types=eff_allow, n_mid=n_mid, eval_reps=eval_reps,
            input_mode=input_mode, run_live_diag=run_live_diag, diag_ticks=diag_ticks,
            chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend, device=dev,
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
                "ablate_inhib": dict(ablate_inhib=True),
                "ablate_mul": dict(ablate_mul=True),
                "ablate_gate": dict(ablate_gate=True),
                "ablate_mod": dict(ablate_mod=True),
            }
            abl_24: dict[str, Any] = {}
            # Strictly pair all 12 probes against the exact same first `eff_ar` birth-seed reps of e24
            base_24_abl = np.mean(np.asarray(e24["per_rep_world"][primary_m][:eff_ar], dtype=np.float64), axis=0)
            for aname, kw in abl_specs.items():
                er = eval_v1_on_stream(
                    genome=g, stream=st_24, act_mode=act_name, trace_mode=trace_name,
                    allowed_types=eff_allow, n_mid=n_mid, eval_reps=eff_ar,
                    input_mode=input_mode, run_live_diag=False, chunk_trials=chunk_trials,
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
                a_ports=A_PORTS, input_mode=input_mode, reward_offset=-0.05, device=dev,
            )
            e_tax = eval_v1_on_stream(
                genome=g, stream=st_tax, act_mode=act_name, trace_mode=trace_name,
                allowed_types=eff_allow, n_mid=n_mid, eval_reps=eff_ar,
                input_mode=input_mode, run_live_diag=False, chunk_trials=chunk_trials,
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
    out["active_s2m_node_counts"] = ds["active_s2m_node_counts"]
    out["s2m_total_active"] = ds["s2m_total_active"]
    live_keys = ("alive_frac", "firing_density", "sat_frac", "neg_neg_frac", "dw_active_frac", "ctx_ready_rel_diff")
    out["live_diagnostics"] = {k: ds[k] for k in live_keys if k in ds}
    out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Top-3 Extra Exams (`mirror_a4`, `mirror_b4` Internal SNR, Brain Scaling)
# ---------------------------------------------------------------------------

def _measure_v1_mirror_b4_internal_snr(
    *,
    genome: torch.Tensor,
    stream: V10BStream,
    act_mode: str | int,
    trace_mode: str | int,
    allowed_types: tuple[int, ...],
    n_mid: int,
    input_mode: str,
    chunk_trials: int | None,
    gpu_profile: str,
    backend: str,
    device: torch.device,
) -> dict[str, Any]:
    """Measure synaptic & functional internal SNR on `mirror_b4` (3 active signal ports vs 13 noise-sea ports)."""
    n_w = int(stream.b_unit)
    g_can = canonicalize_nuclei_by_x(genome.to(device=device, dtype=torch.float32))
    g_bat = g_can[None, :].expand(n_w, V1_DIM).contiguous()
    b_seeds = [90_000 + w for w in range(n_w)]

    dev_b = develop_v1_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=int(n_mid),
        allowed_types=allowed_types,
        act_mode=act_mode,
        trace_mode=trace_mode,
        device=device,
    )
    out_full = run_v1_rollout(
        dev_b,
        stream,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plastic=True,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
    )

    # Identify exact 3 active physical sensory ports per world in final era (era 2)
    w_ref = stream.world_ref
    port_perm = w_ref.port_perm.to(device=device, dtype=torch.long)     # (n_w, 16)
    ports_tbl = w_ref._ports_tbl.to(device=device, dtype=torch.long)    # (n_w, 3, 3)
    inv_perm = torch.argsort(port_perm, dim=1)                          # (n_w, 16)
    active_phys = torch.gather(inv_perm, 1, ports_tbl[:, 2, :])         # (n_w, 3)
    sig_port_mask = torch.zeros((n_w, P_DIM), dtype=torch.bool, device=device)
    sig_port_mask.scatter_(1, active_phys, True)

    # (1) Synaptic / Weight internal SNR on sensory -> middle incoming synapses
    nb_mid = dev_b["nb_pk"][:, :n_mid, :]                               # (n_w, n_mid, 12)
    src_idx = nb_mid & 0xFFF
    is_sens = src_idx < P_DIM
    src_safe = src_idx.clamp(0, P_DIM - 1).reshape(n_w, -1).to(torch.long)
    is_sig_edge = is_sens & sig_port_mask.gather(1, src_safe).reshape(n_w, n_mid, K_IN)
    is_noise_edge = is_sens & (~is_sig_edge)

    w0_mid = dev_b["W0"][:, :n_mid, :]
    wa_mid = out_full["W"][:, :n_mid, :]
    w0_sq = w0_mid * w0_mid
    wa_sq = wa_mid * wa_mid
    dw_sq = (wa_mid - w0_mid) ** 2

    def _edge_ratio(sq_t: torch.Tensor) -> float:
        sig_cnt = int(is_sig_edge.sum().item())
        noi_cnt = int(is_noise_edge.sum().item())
        if sig_cnt == 0 or noi_cnt == 0:
            return float("nan")
        e_sig = float(sq_t[is_sig_edge].mean().item())
        e_noi = float(sq_t[is_noise_edge].mean().item())
        return e_sig / max(1e-12, e_noi)

    w_snr_lin = _edge_ratio(wa_sq)
    dw_snr_lin = _edge_ratio(dw_sq)
    w0_snr_lin = _edge_ratio(w0_sq)

    # (2) Functional internal activity SNR: frozen adult brain probed with signal-only vs noise-only sensory input
    k_probe = min(64, int(stream.total_ticks))
    ks = int(stream.total_ticks) - k_probe
    obs_slice = stream.obs_unit[ks:]
    tgt_slice = stream.target_unit[ks:]
    rdy_slice = stream.ready_unit[ks:]
    ph_slice = stream.phase_unit[ks:]

    sig_f = sig_port_mask.to(dtype=obs_slice.dtype)[None, :, :]
    noi_f = (~sig_port_mask).to(dtype=obs_slice.dtype)[None, :, :]

    st_sig = V10BStream(
        **{
            **stream.__dict__,
            "total_ticks": k_probe,
            "obs_unit": (obs_slice * sig_f).contiguous(),
            "target_unit": tgt_slice.contiguous(),
            "ready_unit": rdy_slice.contiguous(),
            "phase_unit": ph_slice.contiguous(),
        }
    )
    st_noi = V10BStream(
        **{
            **stream.__dict__,
            "total_ticks": k_probe,
            "obs_unit": (obs_slice * noi_f).contiguous(),
            "target_unit": tgt_slice.contiguous(),
            "ready_unit": rdy_slice.contiguous(),
            "phase_unit": ph_slice.contiguous(),
        }
    )
    dev_adult = dict(dev_b)
    dev_adult["W0"] = out_full["W"].detach().contiguous()

    r_sig = run_v1_rollout(
        dev_adult,
        st_sig,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plastic=False,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
    )
    r_noi = run_v1_rollout(
        dev_adult,
        st_noi,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plastic=False,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
    )
    h_sig_e = float((r_sig["h"][:, :n_mid] ** 2).mean().item())
    h_noi_e = float((r_noi["h"][:, :n_mid] ** 2).mean().item())
    u_sig_e = float((r_sig["u"][:, :n_mid] ** 2).mean().item())
    u_noi_e = float((r_noi["u"][:, :n_mid] ** 2).mean().item())

    act_raw_lin = h_sig_e / max(1e-12, h_noi_e)
    act_pp_lin = (h_sig_e / 3.0) / max(1e-12, h_noi_e / 13.0)
    u_pp_lin = (u_sig_e / 3.0) / max(1e-12, u_noi_e / 13.0)

    def _to_db(x: float) -> float:
        return round(10.0 * math.log10(max(1e-12, x)), 4) if math.isfinite(x) else float("nan")

    return {
        "internal_snr": round(act_pp_lin, 5),
        "internal_snr_db": _to_db(act_pp_lin),
        "activity_snr_raw": round(act_raw_lin, 5),
        "activity_snr_raw_db": _to_db(act_raw_lin),
        "u_snr_per_port": round(u_pp_lin, 5),
        "u_snr_per_port_db": _to_db(u_pp_lin),
        "weight_snr_linear": round(w_snr_lin, 5),
        "weight_snr_db": _to_db(w_snr_lin),
        "delta_w_snr_linear": round(dw_snr_lin, 5),
        "delta_w_snr_db": _to_db(dw_snr_lin),
        "birth_w_snr_linear": round(w0_snr_lin, 5),
        "h_sig_energy": round(h_sig_e, 6),
        "h_noise_energy": round(h_noi_e, 6),
    }


def eval_v1_extra_exams(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    port_mode: str | None = None,
    allowed_types: tuple[int, ...] | list[int] | None = None,
    world_tag: str = "ep3_a4",
    eval_seeds: list[int] | tuple[int, ...] = EVAL_WORLD_SEEDS,
    eval_reps: int = 4,
    era_len: int = 2400,
    n_mid: int = DEFAULT_N_MID,
    scale_mids: tuple[int, ...] | list[int] = (384, 768, 1152),
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run V1 extended exams: `mirror_a4`, `mirror_b4` (with internal/u/weight/delta_w SNR), and `N in {384,768,1152}` scaling."""
    act_name, _, trace_name, _, eff_pm, eff_allow = _resolve_v1_arm_cfg(
        arm=arm,
        act_mode=act_mode,
        trace_mode=trace_mode,
        port_mode=port_mode,
        allowed_types=allowed_types,
    )
    dev = torch.device(device)
    g = canonicalize_nuclei_by_x(genome.to(dtype=torch.float32).detach().cpu())
    t0 = time.perf_counter()

    # 1) mirror_a4 (single-episode blind exam)
    st_ma4 = build_v10b_stream(
        "mirror_a4",
        eval_seeds,
        era_len=int(era_len),
        port_mode=eff_pm,
        a_ports=A_PORTS,
        input_mode=input_mode,
        device=dev,
    )
    e_ma4 = eval_v1_on_stream(
        genome=g, stream=st_ma4, act_mode=act_name, trace_mode=trace_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=int(eval_reps),
        input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        backend=backend, device=dev,
    )
    e_ma4_np = eval_v1_on_stream(
        genome=g, stream=st_ma4, act_mode=act_name, trace_mode=trace_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=min(2, int(eval_reps)),
        plastic=False, input_mode=input_mode, chunk_trials=chunk_trials,
        gpu_profile=gpu_profile, backend=backend, device=dev,
    )
    e_ma4_dk = eval_v1_on_stream(
        genome=g, stream=st_ma4, act_mode=act_name, trace_mode=trace_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=1,
        omit_sensory=True, input_mode=input_mode, chunk_trials=chunk_trials,
        gpu_profile=gpu_profile, backend=backend, device=dev,
    )
    ma4_acc = float(e_ma4["summary"]["commit_acc"]["mean"])
    ma4_res = {
        "era_len": int(era_len),
        "acc_2400": round(ma4_acc, 5),
        "summary": e_ma4["summary"],
        "dead_motor_frac": e_ma4["dead_motor_frac"],
        "no_plast_acc": float(e_ma4_np["summary"]["commit_acc"]["mean"]),
        "omit_sens_acc": float(e_ma4_dk["summary"]["commit_acc"]["mean"]),
    }

    # 2) mirror_b4 (13/16 noise-sea blind exam + internal SNR)
    st_mb4 = build_v10b_stream(
        "mirror_b4",
        eval_seeds,
        era_len=int(era_len),
        port_mode=eff_pm,
        a_ports=A_PORTS,
        input_mode=input_mode,
        device=dev,
    )
    e_mb4 = eval_v1_on_stream(
        genome=g, stream=st_mb4, act_mode=act_name, trace_mode=trace_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=int(eval_reps),
        input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        backend=backend, device=dev,
    )
    e_mb4_np = eval_v1_on_stream(
        genome=g, stream=st_mb4, act_mode=act_name, trace_mode=trace_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=min(2, int(eval_reps)),
        plastic=False, input_mode=input_mode, chunk_trials=chunk_trials,
        gpu_profile=gpu_profile, backend=backend, device=dev,
    )
    snr_info = _measure_v1_mirror_b4_internal_snr(
        genome=g,
        stream=st_mb4,
        act_mode=act_name,
        trace_mode=trace_name,
        allowed_types=eff_allow,
        n_mid=int(n_mid),
        input_mode=input_mode,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
    )
    mb4_acc = float(e_mb4["summary"]["commit_acc"]["mean"])
    mb4_res = {
        "era_len": int(era_len),
        "acc_2400": round(mb4_acc, 5),
        "summary": e_mb4["summary"],
        "dead_motor_frac": e_mb4["dead_motor_frac"],
        "no_plast_acc": float(e_mb4_np["summary"]["commit_acc"]["mean"]),
        **snr_info,
    }

    # 3) Zero-shot brain scaling N in scale_mids (default {384, 768, 1152})
    st_scale = build_v10b_stream(
        world_tag,
        eval_seeds,
        era_len=int(era_len),
        port_mode=eff_pm,
        a_ports=A_PORTS,
        input_mode=input_mode,
        device=dev,
    )
    primary_m = "mix_exam_acc" if str(world_tag).strip().lower() == "ep3_a4" else "commit_acc"
    scale_res: dict[str, Any] = {}
    base_768: float | None = None
    for nm in scale_mids:
        e_nm = eval_v1_on_stream(
            genome=g, stream=st_scale, act_mode=act_name, trace_mode=trace_name,
            allowed_types=eff_allow, n_mid=int(nm), eval_reps=int(eval_reps),
            input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
            backend=backend, device=dev,
        )
        m_val = float(e_nm["summary"][primary_m]["mean"])
        sw_blk = e_nm["summary"].get("ep_switch_acc")
        sw_val = float(sw_blk["mean"]) if isinstance(sw_blk, dict) and "mean" in sw_blk else None
        if int(nm) == DEFAULT_N_MID:
            base_768 = m_val
        scale_res[str(int(nm))] = {
            "n_mid": int(nm),
            "mix_2400": round(m_val, 5),
            "ep_switch_2400": round(sw_val, 5) if sw_val is not None else None,
            "dead_motor_frac": e_nm["dead_motor_frac"],
            "node_frac": e_nm["dev_stats"]["node_frac"],
            "edge_frac": e_nm["dev_stats"]["edge_frac"],
            "active_s2m_node_counts": e_nm["dev_stats"]["active_s2m_node_counts"],
            "s2m_total_active": e_nm["dev_stats"]["s2m_total_active"],
            "s_out_min": e_nm["dev_stats"]["s_out_min"],
            "s_to_m_shortcuts": e_nm["dev_stats"]["s_to_m_shortcuts"],
            "summary": e_nm["summary"],
        }
    if base_768 is not None:
        for blk in scale_res.values():
            blk["delta_vs_768"] = round(float(blk["mix_2400"]) - base_768, 5)

    return {
        "arm": arm,
        "world_tag": str(world_tag),
        "act_mode": act_name,
        "trace_mode": trace_name,
        "readout": "ro4_direct",
        "port_mode": eff_pm,
        "allowed_types": list(eff_allow),
        "mirror_a4": ma4_res,
        "mirror_b4": mb4_res,
        "brain_scaling": scale_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Stage-0 Preflight Verification (`run_v1_preflight`)
# ---------------------------------------------------------------------------

def _make_preflight_5type_genomes(
    n: int = 4,
    *,
    act_mode: str = "postanh",
    seed: int = 20261213,
) -> torch.Tensor:
    """Build deterministic rich 5-type 455D genomes tuned to each activation mode's lively non-chaotic operating point."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    lo, hi = make_wide_v1_bounds()
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    g_base = init_v1_genome()
    gs = g_base[None, :].repeat(n, 1)

    act_name, _ = normalize_act_mode(act_mode)
    if act_name == "bitanh":
        sw_exc, aa_exc = 1.05, 1.15
    elif act_name == "postanh":
        sw_exc, aa_exc = 1.60, 1.90
    else:
        sw_exc, aa_exc = 2.10, 3.00

    gs[:, 0] = torch.tensor([math.log(float(6 + 2 * (i % 4))) for i in range(n)], dtype=torch.float32)
    gs[:, 1] = _logit(0.10)        # lam_r
    gs[:, 2] = math.log(1.2)       # kappa_delta
    gs[:, 3] = 0.9                 # beta_glob
    gs[:, 4] = 0.0                 # gamma_d = 1.0
    gs[:, 5] = _logit(0.35)        # lam_pre

    # Distinct per-type 6D base params with Exc-dominated backbone and lively firing across all 5 types
    type_p6 = torch.tensor(
        [
            [math.log(sw_exc), math.log(aa_exc), 0.7, math.log(0.15), _logit(0.25), _logit(0.02)],           # Exc
            [math.log(sw_exc * 0.45), math.log(aa_exc * 0.85), 0.5, math.log(0.12), _logit(0.25), _logit(0.02)],  # Inhib
            [math.log(sw_exc * 0.65), math.log(aa_exc * 0.90), 0.4, math.log(0.10), _logit(0.20), _logit(0.01)],  # Mul
            [math.log(sw_exc * 0.65), math.log(aa_exc * 0.90), 0.3, math.log(0.10), _logit(0.20), _logit(0.01)],  # Gate
            [math.log(sw_exc * 0.95), math.log(aa_exc * 1.00), 0.6, math.log(0.15), _logit(0.25), _logit(0.02)],  # Mod
        ],
        dtype=torch.float32,
    )
    gs[:, 6:36] = type_p6.reshape(1, 30).expand(n, 30) + 0.04 * torch.randn((n, 30), generator=rng)
    gs[:, 36:42] = type_p6[0:1, :].expand(n, 6) + 0.04 * torch.randn((n, 6), generator=rng)

    # Mild spatial nucleus perturbations + active 3D wiring (small positive birth bias so Exc chain propagates cleanly)
    gs[:, OFF_NUC:OFF_CELL] = g_base[OFF_NUC:OFF_CELL] + 0.10 * torch.randn((n, OFF_CELL - OFF_NUC), generator=rng)
    gs[:, OFF_WNODE:OFF_WTYPE] = g_lhs[:, OFF_WNODE:OFF_WTYPE] * 0.20
    gs[:, OFF_WIRE:] = g_lhs[:, OFF_WIRE:] * 0.40

    # Zero-centered z_cell across all octants using xi_node and balanced spatial nuclei contrasts
    cell_w1 = torch.zeros((n, 6, 6), dtype=torch.float32)
    cell_w1[:, 0, 5] = 1.8
    cell_w1[:, 1, 1] = 3.0
    cell_w1[:, 1, 4] = -3.0
    cell_w1[:, 2, 2] = 3.0
    cell_w1[:, 2, 3] = -3.0
    cell_w1[:, 3, 5] = -1.8
    cell_w1[:, 4, 1] = 2.0
    cell_w1[:, 4, 3] = -2.0
    cell_w1[:, 5, 2] = 2.0
    cell_w1[:, 5, 4] = -2.0
    cell_w2 = torch.zeros((n, 3, 6), dtype=torch.float32)
    cell_w2[:, 0, 0] = 1.6
    cell_w2[:, 0, 1] = 0.8
    cell_w2[:, 1, 2] = 1.4
    cell_w2[:, 1, 4] = 1.2
    cell_w2[:, 2, 3] = 1.4
    cell_w2[:, 2, 5] = 1.2
    p = OFF_CELL
    gs[:, p : p + 36] = cell_w1.reshape(n, 36)
    gs[:, p + 36 : p + 42] = 0.0
    gs[:, p + 42 : p + 60] = cell_w2.reshape(n, 18)
    gs[:, p + 60 : p + 63] = 0.0

    # Balanced 5-type readout head: ~55% Exc backbone + ~10-12% each of Inhib, Mul, Gate, Mod
    w_t = torch.tensor(
        [
            [ 0.0,  0.0,  0.0],   # Exc (broad center backbone)
            [ 2.2,  0.0,  0.0],   # Inhib
            [-2.2,  0.0,  0.0],   # Mul
            [ 0.0,  2.8,  0.0],   # Gate
            [ 0.0, -2.8,  0.0],   # Mod
        ],
        dtype=torch.float32,
    )
    b_t = torch.tensor([1.95, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    gs[:, OFF_WTYPE : OFF_WTYPE + 15] = w_t.reshape(1, 15).expand(n, 15)
    gs[:, OFF_WTYPE + 15 : OFF_WIRE] = b_t[None, :].expand(n, 5)
    return canonicalize_nuclei_by_x(gs)


def run_v1_preflight(
    device: torch.device | str = "cuda",
    *,
    world_tag: str = "ep3_a4",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    check_cuda_parity: bool = True,
    n_mid: int = DEFAULT_N_MID,
    scale_mids: tuple[int, ...] = (384, 768, 1152),
) -> dict[str, Any]:
    """Stage-0 hard gate preflight for Celltype Graph V1 (455D strict Dale, 3 activations x 2 traces, zero spill, parity, invariants)."""
    enforce_pure_fp32()
    dev = torch.device(device)
    props_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"\n=== PREFLIGHT CELLTYPE V1 (455D Strict-Dale | world={world_tag} | device={dev} [{props_name}]) ===", flush=True)
    report: dict[str, Any] = {"device": str(dev), "gpu_name": props_name}

    # 1) Zero-degenerate Euclidean pure Exc check
    g_deg = make_v1_zero_degenerate_genome()
    d_full = develop_v1_batch(g_deg, birth_seeds=[42], n_mid=n_mid, device=dev)
    d_euc = develop_v1_batch(g_deg, birth_seeds=[42], n_mid=n_mid, euclid_topo=True, zero_birth_mu=True, device=dev)
    assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
    assert bool((d_full["cell_type_mid"] == TYPE_EXC).all().item())
    assert d_full["s_to_m_shortcuts"] == 0 and d_full["s_out_min"] >= 1
    nb_kind_deg = (d_full["nb_pk"] >> 12) & 0x7
    assert float(d_full["W0"][nb_kind_deg == TYPE_EXC].min().item()) >= 0.0
    print(f"  [1] zero-degeneracy & topology: s_to_m=0, s_out_min={d_full['s_out_min']}, pure_exc=True PASS", flush=True)

    # 2) canonicalize_nuclei_by_x zero-drift check
    g_rand = _make_preflight_5type_genomes(n=4, seed=20261213)
    g0 = g_rand[0]
    perm_n = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    g_shuf = g0.clone()
    g_shuf[OFF_NUC:OFF_CELL] = g_shuf[OFF_NUC:OFF_CELL].view(N_NUCLEI, NUC_DIM)[perm_n].reshape(-1)
    w1c = g_shuf[OFF_CELL : OFF_CELL + 36].view(CELL_HID_DIM, CELL_IN_DIM).clone()
    w1c[:, 1:5] = w1c[:, 1:5][:, perm_n]
    g_shuf[OFF_CELL : OFF_CELL + 36] = w1c.reshape(-1)
    d_c1 = develop_v1_batch(g0, birth_seeds=[77], n_mid=n_mid, device=dev)
    d_c2 = develop_v1_batch(g_shuf, birth_seeds=[77], n_mid=n_mid, device=dev)
    assert int((d_c1["nb_pk"] != d_c2["nb_pk"]).sum().item()) == 0
    assert float((d_c1["W0"] - d_c2["W0"]).abs().max().item()) == 0.0
    print("  [2] canonicalize_nuclei_by_x exact invariance: nb_diff=0, W0_diff=0.0 PASS", flush=True)

    # 3) All 3 activation modes x trace modes: dark=0, Dale>=0, Mod plastic, tax_neg005, dual_perm, chunk parity, CUDA parity
    rng = torch.Generator(device="cpu").manual_seed(20261213)
    k_p = 40
    st_base = build_v10b_stream(world_tag, [5101, 5102, 5103, 5104], era_len=60, port_mode="typed", a_ports=A_PORTS, input_mode=input_mode, device=dev)
    st_tax = build_v10b_stream(world_tag, [5101, 5102, 5103, 5104], era_len=60, port_mode="typed", a_ports=A_PORTS, input_mode=input_mode, reward_offset=-0.05, device=dev)
    k_v1 = _try_import_v1_kernel() if (check_cuda_parity and dev.type == "cuda") else None
    run_backend = "cuda" if k_v1 is not None else "torch"

    mode_pairs = [
        ("bitanh", "state"),
        ("postanh", "state"),
        ("lif", "state"),
        ("postanh", "diff"),
        ("lif", "diff"),
    ]
    modes_report: dict[str, Any] = {}
    pp = torch.randperm(P_DIM, generator=rng).to(dev)
    ap = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=dev)
    st_p = V10BStream(
        **{
            **st_base.__dict__,
            "obs_unit": st_base.obs_unit[:, :, pp].contiguous(),
            "target_unit": map_v1_target(st_base.target_unit, ap).contiguous(),
        }
    )

    for act_name, trace_name in mode_pairs:
        _, act_id = normalize_act_mode(act_name)
        _, trace_id = normalize_trace_mode(trace_name)
        mkey = f"{act_name}_{trace_name}"
        g_mode = _make_preflight_5type_genomes(n=4, act_mode=act_name, seed=20261213)
        db = develop_v1_batch(
            g_mode, birth_seeds=[101, 102, 103, 104], n_mid=n_mid,
            act_mode=act_name, trace_mode=trace_name, device=dev,
        )
        nb_kind = (db["nb_pk"] >> 12) & 0x7
        is_dale = (nb_kind == TYPE_EXC) | (nb_kind == TYPE_INHIB)
        assert float(db["W0"][is_dale].min().item()) >= 0.0

        # 3a) Zero-dark self-ignition
        r_dk = run_v1_rollout(
            db, st_base, k_end=k_p, plastic=True, omit_sensory=True,
            record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
        )
        assert float(r_dk["h"].abs().max().item()) == 0.0
        assert float(r_dk["u"].abs().max().item()) == 0.0
        assert float(r_dk["p_src"].abs().max().item()) == 0.0
        assert int(r_dk["rec_ht"].sum().item()) == 0

        # 3b) Normal rollout: strict Dale non-negativity + non-vacuous activity & plasticity
        r_b0 = run_v1_rollout(
            db, st_base, k_end=k_p, plastic=True,
            record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
        )
        assert float(r_b0["W"][is_dale].min().item()) >= 0.0, f"Dale violation on {mkey}"
        dw_max = float((r_b0["W"] - db["W0"]).abs().max().item())
        assert dw_max > 0.0, f"Vacuous plasticity (dW==0) on {mkey}"

        # 3c) tax_neg005 exact shift invariance
        r_tx = run_v1_rollout(
            db, st_tax, k_end=k_p, plastic=True,
            record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
        )
        tax_hit_diff = int((r_b0["rec_ht"] ^ r_tx["rec_ht"]).sum().item())
        tax_w_diff = float((r_b0["W"] - r_tx["W"]).abs().max().item())
        assert tax_hit_diff == 0 and tax_w_diff < 1e-5, (mkey, tax_hit_diff, tax_w_diff)

        # 3d) Pure-FP32 dual_perm equivariance
        db_p, _ = permute_v1_state_and_params(db, port_perm=pp, action_perm=ap)
        r_dp2 = run_v1_rollout(
            db_p, st_p, k_end=k_p, plastic=True,
            record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
        )
        mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
        tis_p = torch.cat([mid_ar, n_mid + ap], dim=0)
        src_p = torch.cat([pp, P_DIM + tis_p], dim=0)
        dp_hit = int((r_b0["rec_ht"] ^ r_dp2["rec_ht"]).sum().item())
        dp_h = float((r_b0["h"][:, tis_p] - r_dp2["h"]).abs().max().item())
        dp_w = float((r_b0["W"][:, tis_p, :] - r_dp2["W"]).abs().max().item())
        dp_p = float((r_b0["p_src"][:, src_p] - r_dp2["p_src"]).abs().max().item())
        assert dp_hit == 0 and dp_h < 1e-5 and dp_w < 1e-5 and dp_p < 1e-5, (mkey, dp_hit, dp_h, dp_w, dp_p)

        # 3e) Chunk boundary bit-exact parity via state_bufs (including p_src)
        sb = init_v1_state(db, r_off=float(st_base.r_off))
        k_half = k_p // 2
        run_v1_rollout(db, st_base, k_start=0, k_end=k_half, plastic=True, state_bufs=sb, backend="torch")
        run_v1_rollout(db, st_base, k_start=k_half, k_end=k_p, plastic=True, state_bufs=sb, backend="torch")
        r_pt = run_v1_rollout(
            db, st_base, k_end=k_p, plastic=True, record_traces=True, return_state=True, backend="torch"
        )
        chk_w = float((sb["W"] - r_pt["W"]).abs().max().item())
        chk_p = float((sb["p_src"] - r_pt["p_src"]).abs().max().item())
        assert chk_w == 0.0 and chk_p == 0.0, (mkey, chk_w, chk_p)

        # 3f) CUDA vs PyTorch parity + zero register spill when CUDA kernel available
        m_info: dict[str, Any] = {
            "tax_w_diff": tax_w_diff,
            "dp_hit": dp_hit,
            "dp_h": dp_h,
            "dp_w": dp_w,
            "dp_p": dp_p,
            "chunk_w_diff": chk_w,
            "chunk_p_diff": chk_p,
        }
        if k_v1 is not None:
            dhit = int((r_b0["rec_ht"] ^ r_pt["rec_ht"]).sum().item())
            dh = float((r_b0["h"] - r_pt["h"]).abs().max().item())
            dw = float((r_b0["W"] - r_pt["W"]).abs().max().item())
            dp = float((r_b0["p_src"] - r_pt["p_src"]).abs().max().item())
            if hasattr(k_v1, "get_v1_kernel_attrs"):
                attrs = k_v1.get_v1_kernel_attrs(
                    n_mid=n_mid, act_mode=act_id, trace_mode=trace_id, plastic=True, device=dev
                )
                assert int(attrs["local_spill_bytes"]) == 0, (mkey, attrs)
                m_info["kernel_attrs"] = attrs
            assert dhit == 0 and dh < 2e-5 and dw < 2e-5 and dp < 2e-5, (mkey, dhit, dh, dw, dp)
            m_info.update({"cuda_hit_diff": dhit, "cuda_h_diff": dh, "cuda_w_diff": dw, "cuda_p_diff": dp})

        modes_report[mkey] = m_info
        print(
            f"  [3:{mkey}] dark=0, dale>=0, tax_w={tax_w_diff:.1e}, "
            f"dual_perm(hit={dp_hit},h={dp_h:.1e},w={dp_w:.1e},p={dp_p:.1e}), chunk=0.0 PASS",
            flush=True,
        )

    # 4) Dynamic brain scaling smoke: n_mid in scale_mids (default {384, 768, 1152})
    scale_report: dict[int, dict[str, Any]] = {}
    for nm_test in scale_mids:
        db_s = develop_v1_batch(g_rand[:2], birth_seeds=[301, 302], n_mid=int(nm_test), act_mode="postanh", device=dev)
        r_s = run_v1_rollout(
            db_s, st_base, k_end=16, plastic=True, record_traces=True, return_state=True,
            gpu_profile=gpu_profile, backend=run_backend,
        )
        assert bool(torch.isfinite(r_s["h"]).all().item()) and bool(torch.isfinite(r_s["W"]).all().item())
        scale_report[int(nm_test)] = {"s_out_min": db_s["s_out_min"], "s_to_m": db_s["s_to_m_shortcuts"]}
    print(f"  [4] dynamic scaling n_mid={list(scale_mids)}: all finite & structurally valid PASS", flush=True)

    # 5) Live + reachability diagnostics smoke across BiTanh / PosTanh / LIF
    diag_report: dict[str, Any] = {}
    for act_name in ACT_MODE_NAMES:
        g_d = _make_preflight_5type_genomes(n=2, act_mode=act_name, seed=20261213)
        db_d = develop_v1_batch(g_d, birth_seeds=[201, 202], n_mid=min(n_mid, 384), act_mode=act_name, device=dev)
        diag = compute_v1_dev_and_live_diagnostics(db_d, stream=st_base, act_mode=act_name, diag_ticks=30, diag_b=2)
        if act_name in ("postanh", "lif"):
            assert float(diag["neg_neg_frac"]) == 0.0, (act_name, diag["neg_neg_frac"])
        diag_report[act_name] = {
            "s2m_total_active": diag["s2m_total_active"],
            "active_s2m_node_counts": diag["active_s2m_node_counts"],
            "alive_frac": diag["alive_frac"],
            "firing_density": diag["firing_density"],
            "sat_frac": diag["sat_frac"],
            "neg_neg_frac": diag["neg_neg_frac"],
            "dw_active_frac": diag["dw_active_frac"],
            "ctx_ready_rel_diff": diag["ctx_ready_rel_diff"],
        }
    print("  [5] structural + live diagnostics (PosTanh/LIF neg_neg_frac==0.0): PASS", flush=True)

    report["modes"] = modes_report
    report["scale_smoke"] = scale_report
    report["live_diag_smoke"] = diag_report
    return report


preflight_verify_v1 = run_v1_preflight


# ---------------------------------------------------------------------------
# Meta4i-v3 Four-Island GA Training Driver (`train_v1_arm`)
# ---------------------------------------------------------------------------

def train_v1_arm(
    *,
    arm: str = "v1_postanh_5type",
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
    """Train a 455D V1 arm with clean `meta4i_v3` (zero SA, zero score priors, affine-invariant, whole-block protected)."""
    enforce_pure_fp32()
    arm_key = str(arm).strip().lower()
    act_mode, trace_mode, port_mode, allowed_types = parse_v1_arm(arm_key)
    dev = torch.device(device)
    low, high = make_wide_v1_bounds()

    eff_state_out = state_out
    if (not resume) and state_out is not None and state_out.is_file():
        state_out.unlink()

    v1_stream_cache: OrderedDict[tuple[tuple[int, ...], str, int], V10BStream] = OrderedDict()
    score_mask_cache: dict[int, torch.Tensor] = {}

    def _get_v1_stream(stream_dev: Any) -> V10BStream:
        s_key = (tuple(int(s) for s in stream_dev.unit_seeds), str(stream_dev.split), int(stream_dev.total_ticks))
        if s_key in v1_stream_cache:
            v1_stream_cache.move_to_end(s_key)
            return v1_stream_cache[s_key]
        st_b = build_v10b_stream(
            world_tag,
            list(s_key[0]),
            era_len=max(1, s_key[2] // 3),
            port_mode=port_mode,
            a_ports=A_PORTS,
            input_mode=input_mode,
            split=s_key[1],
            device=dev,
        )
        v1_stream_cache[s_key] = st_b
        while len(v1_stream_cache) > 4:
            v1_stream_cache.popitem(last=False)
        return st_b

    def _eval_batch(cand_x: torch.Tensor, stream_dev: Any, b_seeds: list[int], _gen_idx: int) -> torch.Tensor:
        st_b = _get_v1_stream(stream_dev)
        tot_t = int(st_b.total_ticks)
        if tot_t not in score_mask_cache:
            score_mask_cache[tot_t] = v9_ga.build_v9_score_mask(world_tag, tot_t, st_b.world_ref, device=dev)
        return eval_v1_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st_b,
            score_mask=score_mask_cache[tot_t],
            act_mode=act_mode,
            trace_mode=trace_mode,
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
        dec_pop = decode_v1_genome(pop_stack)
        unique_d = int(len(set(int(d) for d in dec_pop["d_ticks"].tolist())))
        db = decode_v1_genome(rep_x)
        dev_rep = develop_v1_batch(
            rep_x, birth_seeds=[42], n_mid=n_mid, allowed_types=allowed_types,
            act_mode=act_mode, trace_mode=trace_mode, device=torch.device("cpu"),
        )
        dstats = compute_v1_dev_and_live_diagnostics(dev_rep, stream=None)
        nf = dstats["node_frac"]
        ef = dstats["edge_frac"]
        s2m = dstats["active_s2m_node_counts"]
        fields: dict[str, Any] = {
            "unique_d": unique_d,
            "d_ticks": int(db["d_ticks"].item()),
            "lam_r": round(float(db["lam_r"].item()), 4),
            "kappa_delta": round(float(db["kappa_delta"].item()), 4),
            "beta_glob": round(float(db["beta_glob"].item()), 4),
            "gamma_d": round(float(db["gamma_d"].item()), 3),
            "lam_pre": round(float(db["lam_pre"].item()), 4),
            "exc_sigma_w0": round(float(db["type_sigma_w0"][TYPE_EXC].item()), 4),
            "exc_a_act": round(float(db["type_a_act"][TYPE_EXC].item()), 4),
            "exc_lam_u": round(float(db["type_lam_u"][TYPE_EXC].item()), 4),
            "exc_eta_w": round(float(db["type_eta_w"][TYPE_EXC].item()), 5),
            "inh_sigma_w0": round(float(db["type_sigma_w0"][TYPE_INHIB].item()), 4),
            "mot_eta_w": round(float(db["mot_eta_w"].item()), 5),
            "node_frac": nf,
            "edge_frac": ef,
            "active_s2m_node_counts": s2m,
            "s2m_total_active": dstats["s2m_total_active"],
            "ctx_zone_types": dstats["ctx_zone_types"],
            "obs_zone_types": dstats["obs_zone_types"],
        }
        s = (
            f"uD={unique_d:2d} D={fields['d_ticks']:2d} swE={fields['exc_sigma_w0']:.2g} "
            f"luE={fields['exc_lam_u']:.2f} ewE={fields['exc_eta_w']:.2g} bg={fields['beta_glob']:+.2f} "
            f"nf=[{nf[0]:.2f},{nf[1]:.2f},{nf[2]:.2f},{nf[3]:.2f},{nf[4]:.2f}] s2m={dstats['s2m_total_active']}"
        )
        return fields, s

    ga_world_tag = "mirror_a4" if str(world_tag).strip().lower() == "mirror_b4" else str(world_tag).strip().lower()

    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_key,
        banner_title=f"V1 {arm_key.upper()} ({act_mode} | {trace_mode} | {port_mode} | N_mid={n_mid} | {world_tag})",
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
        block_slices=V1_BLOCKS,
        core_block_indices=V1_CORE_BLOCKS,
        whole_block_indices=V1_WHOLE_BLOCKS,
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
            "v1_arm": arm_key,
            "act_mode": act_mode,
            "trace_mode": trace_mode,
            "port_mode": port_mode,
            "allowed_types": list(allowed_types),
            "n_mid": int(n_mid),
            "true_world_tag": str(world_tag),
        },
    )
    dec_sel = decode_v1_genome(selected)
    dev_sel = develop_v1_batch(
        selected, birth_seeds=[42], n_mid=n_mid, allowed_types=allowed_types,
        act_mode=act_mode, trace_mode=trace_mode, device=torch.device("cpu"),
    )
    tlog["v1_arm"] = arm_key
    tlog["act_mode"] = act_mode
    tlog["trace_mode"] = trace_mode
    tlog["port_mode"] = port_mode
    tlog["allowed_types"] = list(allowed_types)
    tlog["n_mid"] = int(n_mid)
    tlog["true_world_tag"] = str(world_tag)
    tlog["selected_d_ticks"] = int(dec_sel["d_ticks"].item())
    tlog["selected_dev_stats"] = compute_v1_dev_and_live_diagnostics(dev_sel, stream=None)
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
    parser = argparse.ArgumentParser(description="Celltype Graph V1 455D Strict-Dale 5-Cell-Type Model & Meta4i-v3 GA.")
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "smoke", "train", "eval", "extra"])
    parser.add_argument("--arm", type=str, default="v1_postanh_5type", choices=list(ALL_V1_ARMS))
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
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v1_runs"))
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.backend != "torch") else "cpu")
    eff_chunk = int(args.chunk_trials) if int(args.chunk_trials) > 0 else None

    if args.mode == "preflight":
        run_v1_preflight(
            device=device,
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            check_cuda_parity=(device.type == "cuda" and args.backend != "torch"),
            n_mid=args.n_mid,
        )
        print("Celltype Graph V1 preflight passed cleanly.", flush=True)
        return

    if args.mode == "smoke":
        smoke_gens = min(int(args.evo_gens), 4) if int(args.evo_gens) == 360 else int(args.evo_gens)
        smoke_pop = min(int(args.n_pop), 32) if int(args.n_pop) == 192 else int(args.n_pop)
        smoke_era = min(int(args.era_len), 180) if int(args.era_len) == 2400 else int(args.era_len)
        g_champ, _ = train_v1_arm(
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
        ev = evaluate_v1_full(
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
            f"node_frac={ev['node_frac']} | s2m={ev['active_s2m_node_counts']} | "
            f"live={ev['live_diagnostics']}",
            flush=True,
        )
        return

    runs_dir = Path(args.runs_dir)
    if args.mode == "train":
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = runs_dir / f"{args.arm}_s{args.train_seed}.pt"
        state_p = runs_dir / f"{args.arm}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v1_arm(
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
        act_mode, trace_mode, port_mode, allowed_types = parse_v1_arm(args.arm)
        _save_atomic_pt(
            ckpt_p,
            {
                "arm": args.arm,
                "act_mode": act_mode,
                "trace_mode": trace_mode,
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
        print(f"Saved V1 checkpoint to {ckpt_p}", flush=True)
        if args.eval_after:
            ev = evaluate_v1_full(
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
            print(f"Saved V1 eval results to {out_j}", flush=True)
        return

    if args.mode == "eval":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ev = evaluate_v1_full(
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
        print(f"Saved V1 eval results to {out_j} (eval_wall={ev['eval_wall_sec']}s)", flush=True)
        return

    if args.mode == "extra":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ex = eval_v1_extra_exams(
            genome=g,
            arm=arm_use,
            world_tag=args.world,
            eval_seeds=EVAL_WORLD_SEEDS,
            eval_reps=args.eval_reps,
            era_len=args.era_len,
            n_mid=args.n_mid,
            input_mode=args.input_mode,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
        )
        out_j = Path(args.out_json) if args.out_json else (runs_dir / f"{arm_use}_s{args.train_seed}_extra_exams.json")
        _save_atomic_json(out_j, ex)
        print(f"Saved V1 extra exams to {out_j} (wall={ex['wall_sec']}s)", flush=True)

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
    brain_id="celltype_v1",
    display_name="Celltype V1 (455D Strict-Dale Pulse)",
    family="celltype_graph",
    version_tag="v1",
    genome_dim=V1_DIM,
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=tuple(ALL_WORLDS) + ("mirror_b", "mirror_s", "mirror_s_long"),
    supports_bodies=("discrete",),
    supports_canonicalize=True,
    description="455D strict-Dale multi-celltype/activation brain for discrete pulse worlds.",
)


def _v1_entry_bounds(*, arm: str | None = None, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if arm is not None:
        parse_v1_arm(arm)
    return make_wide_v1_bounds()


def _v1_entry_init(*, arm: str | None = None, **_: Any) -> torch.Tensor:
    if arm is not None:
        parse_v1_arm(arm)
    return init_v1_genome()


def _v1_entry_zero(base_g: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
    return make_v1_zero_degenerate_genome(base_g)


def _v1_entry_decode(raw_g: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    return decode_v1_genome(raw_g)


def _v1_entry_develop(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    act_arm, tr_arm, _, types_arm = parse_v1_arm(arm or "v1_postanh_5type")
    return develop_v1_batch(
        genomes,
        birth_seeds=birth_seeds,
        n_mid=int(n_mid),
        allowed_types=types_arm if allowed_types is None else allowed_types,
        act_mode=act_arm if act_mode is None else act_mode,
        trace_mode=tr_arm if trace_mode is None else trace_mode,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=device,
    )


def _v1_entry_eval(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    score_mask: torch.Tensor | None = None,
    arm: str | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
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
    act_arm, tr_arm, port_mode, types_arm = parse_v1_arm(arm or "v1_postanh_5type")
    st, sm = _resolve_pulse_stream_mask(
        stream_dev=stream_dev,
        world=world,
        score_mask=score_mask,
        build_stream_fn=build_v10b_stream,
        port_mode=port_mode,
        a_ports=4,
        input_mode=input_mode,
        device=dev,
    )
    eff_types = tuple(int(t) for t in (types_arm if allowed_types is None else allowed_types))
    return eval_v1_candidates(
        cand_vecs=cand_vecs,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        stream_dev=st,
        score_mask=sm,
        act_mode=act_arm if act_mode is None else act_mode,
        trace_mode=tr_arm if trace_mode is None else trace_mode,
        allowed_types=eff_types,
        n_mid=int(n_mid),
        max_d_ticks=int(max_d_ticks),
        input_mode=str(input_mode),
        chunk_trials=chunk_trials,
        gpu_profile=str(gpu_profile),
        backend=str(backend),
        device=dev,
    )


def _v1_entry_eval_full(*, genome: torch.Tensor, arm: str | None = None, **kwargs: Any) -> dict[str, Any]:
    return _call_supported(evaluate_v1_full, genome=genome, arm=arm or "v1_postanh_5type", **kwargs)


def _v1_entry_train(
    *,
    arm: str = "v1_postanh_5type",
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
        return train_v1_arm(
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
    act_mode, trace_mode, port_mode, allowed_types = parse_v1_arm(arm)
    dev = torch.device(device)
    low, high = make_wide_v1_bounds()
    eval_op = _make_pulse_op_eval(
        world_tag=eff_world,
        n_dev=int(n_dev),
        era_len=int(era_len),
        build_stream_fn=build_v10b_stream,
        stream_kwargs={"port_mode": port_mode, "a_ports": 4, "input_mode": str(input_mode)},
        eval_fn=lambda cand_x, st, sm, b_seeds: eval_v1_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sm,
            act_mode=act_mode,
            trace_mode=trace_mode,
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
    make_bounds=_v1_entry_bounds,
    init_genome=_v1_entry_init,
    decode_genome=_v1_entry_decode,
    develop_batch=_v1_entry_develop,
    eval_candidates=_v1_entry_eval,
    evaluate_full=_v1_entry_eval_full,
    canonicalize_fn=canonicalize_nuclei_by_x,
    train_arm=_v1_entry_train,
    make_zero_degenerate_genome=_v1_entry_zero,
    arm_specs=V1_ARM_SPECS,
    default_arm="v1_postanh_5type",
    extra={"version_code": "v1", "legacy_name": "celltype_v1_model"},
)

BRAIN_ENTRIES: tuple[_EvoBrainEntry, ...] = (BRAIN_ENTRY,)


def get_brain_entries() -> tuple[_EvoBrainEntry, ...]:
    """Return `BrainEntry` descriptors provided by `celltype_v1`."""
    return BRAIN_ENTRIES


if __name__ == "__main__":
    main()
