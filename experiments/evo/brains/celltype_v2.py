"""Celltype Graph V2 Final (06-celltype-graph): 156D Hand / 216D Type-Specific Free-f_plast Strict-Dale
2-Cell-Type (Exc/Inhib) Developmental Genome, Unified RC Forward (Zero a_act, Zero *lam_u Input Shrinkage),
12-Arm Matrix (`3 Activations x 2 Traces x 2 Plasticity Modes`), Pure-FP32 Reference Rollout & Meta4i-v3 GA Driver.

Final dual-layer subtraction + 3-type independent free local plasticity architecture:
  - Unified RC membrane equation across all 3 activation platforms (zero `a_act` multiplication, zero `* lam_u` shrinkage):
      `z_drv = sum_{kind!=1} W*h - sum_{kind==1} W*h`
      `u_pre = (1 - lam_u) * u + z_drv`
      - `BiTanh (0)`:  `u_new = u_pre; h_new = tanh(u_new); p_new = h_new`
      - `PosTanh (1)`: `u_new = u_pre; h_new = (u_new > 0) ? tanh(u_new) : 0; p_new = h_new`
      - `LIF (2)`:
          Middle `j < n_mid`:  `h_new = (u_pre > 1.0) ? 1.0 : 0.0; u_new = (1 - h_new)*u_pre; p_new = (1 - lam_pre)*p + lam_pre*h_new`
          Motor  `j >= n_mid`: `u_new = u_pre; h_new = (u_new > 0) ? tanh(u_new) : 0; p_new = h_new`
          Sensory `s < 16`:    `p_s_new = (1 - lam_pre)*p_s + lam_pre*s_cur` (updated before gathering `p_src_prev`)
  - Two plasticity modes (`V2_PLAST_HAND = 0`, `V2_PLAST_MLP = 1`):
      - `PLAST_HAND (0)` (`156D`, settlement ticks only when `ready & valid_act & plastic`):
          `W = (1 - lam_w * rho_bar^2) * W + eta_w * tanh(L * e)` + Dale `>= 0` on `Exc/Inhib`.
      - `PLAST_MLP (1)` (`216D`, EVERY outer tick when `plastic`, 3 independent bias-free `4->4(tanh)->1` `20D`
        `f_plast` subnets for `0=Exc`, `1=Inhib`, `2=Motor`, matching `type5[0] / type5[1] / mot5`):
          `x = [L * e, e, |e| * W, rho_bar^2 * W]` (`L = 0` on non-settlement/dead-motor ticks);
          bit-exact zero-drift skip when `e == 0.0 && rho_bar == 0.0`;
          `y = sum_h W2_pl[t, h] * tanh(sum_c W1_pl[t, h, c] * x[c])`, `W = W + eta_w * tanh(y)` + Dale `>= 0`.
  - Exact 156D / 216D modular genomes with whole-block MLP protection:
      - Block 0 [0:19]    (19D): `log_d_ticks [0], logit_lam_r [1], log_gamma_d [2], logit_lam_pre [3]`,
                                 `type5[0] Exc [4:9], type5[1] Inhib [9:14], mot5 [14:19]`
                                 (`[log_sw0, logit_lam_u, log_eta_w, logit_lam_e_tick, logit_lam_w]`).
      - Block 1 [19:89]   (70D): `W1_cell(6,4)=24, b1_cell(6)=6, W2_cell(3,6)=18, b2_cell(3)=3, W_node(5,3)=15, w_type(3)=3, b_type(1)=1`.
      - Block 2 [89:156]  (67D): single `f_wire (10->5(tanh)->2)`: `W1(5,10)=50, b1(5)=5, W2_a(5)=5, W2_mu(5)=5, b2(2)=2`.
      - Block 3 [156:176] (20D, `mlp` only): `f_plast_exc` (`W1(4,4)=16, W2(4)=4`).
      - Block 4 [176:196] (20D, `mlp` only): `f_plast_inhib` (`W1(4,4)=16, W2(4)=4`).
      - Block 5 [196:216] (20D, `mlp` only): `f_plast_mot` (`W1(4,4)=16, W2(4)=4`).
  - Packed 16-byte aligned kernel export:
      `n_p4 (B, N_tis, 4) = [lam_u, eta_w, lam_e_tick, lam_w]`, `node_type (B, N_tis) uint8`,
      `w1_pl (B, 3, 4, 4)`, `w2_pl (B, 3, 4)`,
      `g_d_ticks (B,) i32`, `g_lam_r (B,) f32`, `g_lam_pre (B,) f32`, `nb_pk (B, N_tis, 12) i32`, `W0 (B, N_tis, 12) f32`.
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
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402

# ---------------------------------------------------------------------------
# Re-exported Shared Stream / Geometry / GA Utilities from V0 & V9
# ---------------------------------------------------------------------------

V10BStream = v0.V10BStream
build_v10b_stream = v0.build_v10b_stream
v10b_sensory_coords = v0.v10b_sensory_coords
v10b_motor_coords = v0.v10b_motor_coords
enforce_pure_fp32 = v0.enforce_pure_fp32
run_meta4i_v3 = v9_ga.run_meta4i_v3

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
# Locked V2 Final Architecture Constants, 156D/216D Layout & 12-Arm Matrix
# ---------------------------------------------------------------------------

V2_DIM_HAND: int = 156
V2_DIM_MLP: int = 216
V2_DIM: int = V2_DIM_HAND  # Default base (hand) genome dimension

V2_K_IN: int = 12
V2_K_CAND: int = 32
V2_P_SENS: int = 16
V2_A_PORTS: int = 4
V2_N_TYPES: int = 2
V2_N_PLAST_TYPES: int = 3   # 0=Exc, 1=Inhib, 2=Motor
V2_NODE_PARAM_DIM: int = 5  # [log_sw0, logit_lam_u, log_eta_w, logit_lam_e_tick, logit_lam_w]

V2_TYPE_EXC: int = 0
V2_TYPE_INHIB: int = 1
V2_TYPE_MOT: int = 2
V2_EDGE_SENSMOT: int = 2
V2_TYPE_NAMES: tuple[str, ...] = ("Exc", "Inhib")

V2_ACT_BITANH: int = 0
V2_ACT_POSTANH: int = 1
V2_ACT_LIF: int = 2

V2_TRACE_STATE: int = 0
V2_TRACE_DIFF: int = 1

V2_PLAST_HAND: int = 0
V2_PLAST_MLP: int = 1

V2_HAND_BLOCKS: tuple[slice, ...] = (
    slice(0, 19),     # Block 0 (19D): globals (4D) + type5[Exc, Inhib] (10D) + mot5 (5D) -> BLX-0.30
    slice(19, 89),    # Block 1 (70D): g_cell (51D) + W_node (15D) + w_type (3D) + b_type (1D) -> whole-block
    slice(89, 156),   # Block 2 (67D): single f_wire (10->5->2) -> whole-block
)
V2_HAND_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2)
V2_HAND_WHOLE_BLOCKS: tuple[int, ...] = (1, 2)

V2_MLP_BLOCKS: tuple[slice, ...] = (
    slice(0, 19),     # Block 0 (19D): BLX-0.30
    slice(19, 89),    # Block 1 (70D): g_cell + W_node + w_type/b_type -> whole-block
    slice(89, 156),   # Block 2 (67D): single f_wire -> whole-block
    slice(156, 176),  # Block 3 (20D): f_plast_exc (W1 4x4 + W2 4) -> whole-block
    slice(176, 196),  # Block 4 (20D): f_plast_inhib (W1 4x4 + W2 4) -> whole-block
    slice(196, 216),  # Block 5 (20D): f_plast_mot (W1 4x4 + W2 4) -> whole-block
)
V2_MLP_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
V2_MLP_WHOLE_BLOCKS: tuple[int, ...] = (1, 2, 3, 4, 5)

# Default aliases (hand)
V2_BLOCKS: tuple[slice, ...] = V2_HAND_BLOCKS
V2_CORE_BLOCKS: tuple[int, ...] = V2_HAND_CORE_BLOCKS
V2_WHOLE_BLOCKS: tuple[int, ...] = V2_HAND_WHOLE_BLOCKS

# Convenient aliases matching V1 naming conventions
P_DIM: int = V2_P_SENS
A_PORTS: int = V2_A_PORTS
K_IN: int = V2_K_IN
K_CAND: int = V2_K_CAND
N_CELL_TYPES: int = V2_N_TYPES
DEFAULT_N_MID: int = 768
MAX_D_TICKS: int = 48
V2_DEFAULT_EVO_GENS: int = 420

TYPE_EXC: int = V2_TYPE_EXC
TYPE_INHIB: int = V2_TYPE_INHIB
EDGE_KIND_SENS_MOT: int = V2_EDGE_SENSMOT

ACT_BITANH: int = V2_ACT_BITANH
ACT_POSTANH: int = V2_ACT_POSTANH
ACT_LIF: int = V2_ACT_LIF
ACT_MODE_MAP: dict[str, int] = {
    "bitanh": V2_ACT_BITANH,
    "postanh": V2_ACT_POSTANH,
    "lif": V2_ACT_LIF,
}
ACT_MODE_NAMES: tuple[str, ...] = ("bitanh", "postanh", "lif")

TRACE_STATE: int = V2_TRACE_STATE
TRACE_DIFF: int = V2_TRACE_DIFF
TRACE_MODE_MAP: dict[str, int] = {
    "state": V2_TRACE_STATE,
    "diff": V2_TRACE_DIFF,
}
TRACE_MODE_NAMES: tuple[str, ...] = ("state", "diff")

PLAST_HAND: int = V2_PLAST_HAND
PLAST_MLP: int = V2_PLAST_MLP
PLAST_MODE_MAP: dict[str, int] = {
    "hand": V2_PLAST_HAND,
    "mlp": V2_PLAST_MLP,
}
PLAST_MODE_NAMES: tuple[str, ...] = ("hand", "mlp")

# Subnet dimensions & exact 156D/216D genome offsets
V2_CELL_IN_DIM: int = 4     # [2x-1, 2y-1, 2z-1, xi]
V2_CELL_HID_DIM: int = 6
V2_Z_DIM: int = 3
V2_CELL_MLP_DIM: int = V2_CELL_HID_DIM * V2_CELL_IN_DIM + V2_CELL_HID_DIM + V2_Z_DIM * V2_CELL_HID_DIM + V2_Z_DIM  # 51
V2_W_NODE_DIM: int = V2_NODE_PARAM_DIM * V2_Z_DIM  # 15
V2_W_TYPE_DIM: int = V2_Z_DIM + 1  # 4 (w_type[3] + b_type[1])

V2_WIRE_IN_DIM: int = 2 * V2_Z_DIM + 4  # 10 ([z_i(3), z_j(3), u_{i->j}(3), d_tilde(1)])
V2_WIRE_HID_DIM: int = 5
V2_WIRE_OUT_DIM: int = 2  # (delta_a, delta_mu)
V2_WIRE_DIM: int = V2_WIRE_HID_DIM * V2_WIRE_IN_DIM + V2_WIRE_HID_DIM + V2_WIRE_OUT_DIM * V2_WIRE_HID_DIM + V2_WIRE_OUT_DIM  # 67

V2_PLAST_IN_DIM: int = 4    # [L*e, e, |e|*W, rho_bar^2*W]
V2_PLAST_HID_DIM: int = 4
V2_PLAST_SUB_DIM: int = V2_PLAST_HID_DIM * V2_PLAST_IN_DIM + V2_PLAST_HID_DIM  # 20 per neuron type
V2_PLAST_DIM: int = V2_N_PLAST_TYPES * V2_PLAST_SUB_DIM  # 60 (Exc + Inhib + Motor)

OFF_BASE: int = 0
OFF_CELL: int = 19
OFF_WNODE: int = 70
OFF_WTYPE: int = 85
OFF_BTYPE: int = 88
OFF_WIRE: int = 89
OFF_PLAST: int = 156
OFF_PLAST_EXC: int = 156
OFF_PLAST_INHIB: int = 176
OFF_PLAST_MOT: int = 196

assert OFF_CELL == OFF_BASE + 19
assert OFF_WNODE == OFF_CELL + V2_CELL_MLP_DIM
assert OFF_WTYPE == OFF_WNODE + V2_W_NODE_DIM
assert OFF_BTYPE == OFF_WTYPE + V2_Z_DIM
assert OFF_WIRE == OFF_BTYPE + 1
assert OFF_PLAST == OFF_WIRE + V2_WIRE_DIM
assert OFF_PLAST_EXC == OFF_PLAST
assert OFF_PLAST_INHIB == OFF_PLAST + V2_PLAST_SUB_DIM
assert OFF_PLAST_MOT == OFF_PLAST + 2 * V2_PLAST_SUB_DIM
assert V2_DIM_HAND == OFF_PLAST
assert V2_DIM_MLP == OFF_PLAST + V2_PLAST_DIM

# 7-bit ablation & runtime bitmask shared 1:1 with `celltype_v2_kernel.py`
ABL_NO_PLAST: int = 1 << 0
ABL_OMIT_SENSORY: int = 1 << 1
ABL_OMIT_CTX: int = 1 << 2
ABL_OMIT_CUE1: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5
ABL_HOLD_INPUT: int = 1 << 6

# 9 locked paired causal ablations
V2_ABLATIONS: tuple[str, ...] = (
    "no_plast",
    "shuf_rew",
    "omit_sens",
    "omit_ctx",
    "omit_cue1",
    "euclid_topo",
    "freeze_mid_plast",
    "ablate_inhib",
    "tax_neg005",
)

# Full 12-arm V2 matrix -> (act_mode_str, trace_mode_str, plast_mode_str, port_mode_str, allowed_types)
# All 12 arms use `typed`, `ro4_direct`, `allowed_types=(0, 1)`, `ep3_a4`, `pulse`.
V2_ARM_SPECS: dict[str, tuple[str, str, str, str, tuple[int, ...]]] = {
    # Hand-crafted settlement plasticity (156D)
    "v2_bitanh_diff_hand": ("bitanh", "diff", "hand", "typed", (0, 1)),
    "v2_bitanh_state_hand": ("bitanh", "state", "hand", "typed", (0, 1)),
    "v2_postanh_diff_hand": ("postanh", "diff", "hand", "typed", (0, 1)),
    "v2_postanh_state_hand": ("postanh", "state", "hand", "typed", (0, 1)),
    "v2_lif_diff_hand": ("lif", "diff", "hand", "typed", (0, 1)),
    "v2_lif_state_hand": ("lif", "state", "hand", "typed", (0, 1)),
    # Free per-tick 3 x 20D bias-free 4->4(tanh)->1 f_plast (Exc/Inhib/Motor, 216D)
    "v2_bitanh_diff_mlp": ("bitanh", "diff", "mlp", "typed", (0, 1)),
    "v2_bitanh_state_mlp": ("bitanh", "state", "mlp", "typed", (0, 1)),
    "v2_postanh_diff_mlp": ("postanh", "diff", "mlp", "typed", (0, 1)),
    "v2_postanh_state_mlp": ("postanh", "state", "mlp", "typed", (0, 1)),
    "v2_lif_diff_mlp": ("lif", "diff", "mlp", "typed", (0, 1)),
    "v2_lif_state_mlp": ("lif", "state", "mlp", "typed", (0, 1)),
}
V2_HAND_ARMS: tuple[str, ...] = (
    "v2_bitanh_diff_hand",
    "v2_bitanh_state_hand",
    "v2_postanh_diff_hand",
    "v2_postanh_state_hand",
    "v2_lif_diff_hand",
    "v2_lif_state_hand",
)
V2_MLP_ARMS: tuple[str, ...] = (
    "v2_bitanh_diff_mlp",
    "v2_bitanh_state_mlp",
    "v2_postanh_diff_mlp",
    "v2_postanh_state_mlp",
    "v2_lif_diff_mlp",
    "v2_lif_state_mlp",
)
ALL_V2_ARMS: tuple[str, ...] = tuple(V2_ARM_SPECS.keys())

_V2_SEED_CACHE: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V2_SEED_CACHE: int = 512
_V2_SEED_GPU_CACHE: OrderedDict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V2_SEED_GPU_CACHE: int = 512
_V2_DEV_TPL_CACHE: OrderedDict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V2_DEV_TPL_CACHE: int = 512
_V2_WALL_COORDS_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_V2_ROLLOUT_SIG_CACHE: dict[int, Any] = {}
_V2_CHUNK_SIG_CACHE: dict[int, Any] = {}
_WIRE_DEC_KEYS: tuple[str, ...] = (
    "gamma_d",
    "W1_cell",
    "b1_cell",
    "W2_cell",
    "b2_cell",
    "W1_wire",
    "b1_wire",
    "W2_a",
    "W2_mu",
    "b2_wire",
)


# ---------------------------------------------------------------------------
# Arm, Mode, Dimension & 7-Bit Ablation Bitmask Normalization Helpers
# ---------------------------------------------------------------------------

def parse_v2_arm(name: str) -> tuple[str, str, str, str, tuple[int, ...]]:
    """Parse standard V2 arm name into `(act_mode_str, trace_mode_str, plast_mode_str, port_mode_str, allowed_types)`."""
    key = str(name).strip().lower()
    if key not in V2_ARM_SPECS:
        raise ValueError(f"Unknown V2 arm {name!r}; expected one of {ALL_V2_ARMS}")
    return V2_ARM_SPECS[key]


def normalize_act_mode(act_mode: str | int) -> tuple[str, int]:
    """Normalize activation mode into `(act_mode_name, act_mode_id)` in `{0:bitanh, 1:postanh, 2:lif}`."""
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode not in (V2_ACT_BITANH, V2_ACT_POSTANH, V2_ACT_LIF):
            raise ValueError(f"Unknown act_mode={act_mode}; expected 0, 1, or 2")
        return ACT_MODE_NAMES[act_mode], int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MODE_MAP:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected one of {ACT_MODE_NAMES}")
    return key, ACT_MODE_MAP[key]


def normalize_trace_mode(trace_mode: str | int) -> tuple[str, int]:
    """Normalize eligibility trace mode into `(trace_mode_name, trace_mode_id)` in `{0:state, 1:diff}`."""
    if isinstance(trace_mode, int) and not isinstance(trace_mode, bool):
        if trace_mode not in (V2_TRACE_STATE, V2_TRACE_DIFF):
            raise ValueError(f"Unknown trace_mode={trace_mode}; expected 0 or 1")
        return TRACE_MODE_NAMES[trace_mode], int(trace_mode)
    key = str(trace_mode).strip().lower()
    if key not in TRACE_MODE_MAP:
        raise ValueError(f"Unknown trace_mode={trace_mode!r}; expected one of {TRACE_MODE_NAMES}")
    return key, TRACE_MODE_MAP[key]


def normalize_plast_mode(plast_mode: str | int) -> tuple[str, int]:
    """Normalize plasticity mode into `(plast_mode_name, plast_mode_id)` in `{0:hand, 1:mlp}`."""
    if isinstance(plast_mode, int) and not isinstance(plast_mode, bool):
        if plast_mode not in (V2_PLAST_HAND, V2_PLAST_MLP):
            raise ValueError(f"Unknown plast_mode={plast_mode}; expected 0 or 1")
        return PLAST_MODE_NAMES[plast_mode], int(plast_mode)
    key = str(plast_mode).strip().lower()
    if key not in PLAST_MODE_MAP:
        raise ValueError(f"Unknown plast_mode={plast_mode!r}; expected one of {PLAST_MODE_NAMES}")
    return key, PLAST_MODE_MAP[key]


def get_v2_dim(plast_mode: str | int = "hand") -> int:
    """Return locked V2 genome dimension (`156` for `hand`, `216` for `mlp`)."""
    _, pid = normalize_plast_mode(plast_mode)
    return V2_DIM_MLP if pid == V2_PLAST_MLP else V2_DIM_HAND


def get_v2_blocks(plast_mode: str | int = "hand") -> tuple[tuple[slice, ...], tuple[int, ...], tuple[int, ...]]:
    """Return `(block_slices, core_block_indices, whole_block_indices)` for `hand` (3 blocks) or `mlp` (6 blocks)."""
    _, pid = normalize_plast_mode(plast_mode)
    if pid == V2_PLAST_MLP:
        return V2_MLP_BLOCKS, V2_MLP_CORE_BLOCKS, V2_MLP_WHOLE_BLOCKS
    return V2_HAND_BLOCKS, V2_HAND_CORE_BLOCKS, V2_HAND_WHOLE_BLOCKS


def pack_v2_ablate_flags(
    ablate_flags: int = 0,
    *,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    input_mode: str | None = None,
) -> int:
    """Pack boolean rollout/ablation flags into the 7-bit mask shared 1:1 with `celltype_v2_kernel`."""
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
# 156D / 216D Genome Initialization, Zero-Degeneracy, Bounds & Decoding
# ---------------------------------------------------------------------------

def init_v2_genome(act_mode: str | int = "bitanh", plast_mode: str | int = "hand") -> torch.Tensor:
    """Neutral 156D (`hand`) or 216D (`mlp`) V2 genome with uniform base5 across Exc/Inhib/motor and zero subnet tails."""
    act_name, _ = normalize_act_mode(act_mode)
    dim = get_v2_dim(plast_mode)
    g = torch.zeros((dim,), dtype=torch.float32)

    # Block 0 [0..18]
    g[0] = math.log(12.0)         # d_ticks = 12
    g[1] = _logit(0.08)           # lam_r = 0.08
    g[2] = 0.0                    # gamma_d = 1.0
    g[3] = _logit(0.35)           # lam_pre = 0.35

    sw0_init = 2.5 if act_name == "lif" else 0.75
    lam_u_logit_init = -0.5 if act_name == "lif" else 0.0
    base5 = torch.tensor(
        [
            math.log(sw0_init),   # log_sw0
            lam_u_logit_init,     # logit_lam_u
            math.log(0.05),       # log_eta_w
            _logit(0.25),         # logit_lam_e_tick
            _logit(0.01),         # logit_lam_w
        ],
        dtype=torch.float32,
    )
    g[4:9] = base5                # type5[0] = Exc
    g[9:14] = base5               # type5[1] = Inhib
    g[14:19] = base5              # mot5

    # Block 1 [19..88]: g_cell=0, W_node=0, w_type=0, b_type=-0.8 (pure Exc baseline)
    g[OFF_BTYPE] = -0.8
    # Block 2 [89..155]: single f_wire = 0.0
    # Blocks 3..5 [156..215] (mlp only): 3 x 20D f_plast (Exc / Inhib / Motor) = 0.0
    return g


def make_zero_degen_v2_genome(
    base_g: torch.Tensor | None = None,
    *,
    plast_mode: str | int = "hand",
) -> torch.Tensor:
    """Build exact zero-degenerate 156D/216D genome (`W2_cell=b2_cell=W_node=W2_wire=b2_wire=0` [+ `W2_pl[0..2]=0` for 216D]):
    degenerates bit-for-bit to pure Euclidean 12-NN, zero birth mu, homogeneous Exc middle layer (and `no_plast` on `mlp`).
    """
    if base_g is None:
        g = init_v2_genome(plast_mode=plast_mode)
    else:
        g = base_g.to(dtype=torch.float32).clone()
        dim_in = int(g.numel())
        if dim_in not in (V2_DIM_HAND, V2_DIM_MLP):
            raise ValueError(f"Expected 156D or 216D V2 genome, got shape {tuple(g.shape)}")
        g = g.reshape(dim_in)

    g[2] = 0.0                    # gamma_d = 1.0 > 0
    # Zero W2_cell [49:67], b2_cell [67:70], W_node [70:85], w_type [85:88]; b_type [88] = -1.0 -> 100% Exc
    g[49:67] = 0.0
    g[67:70] = 0.0
    g[OFF_WNODE:OFF_WTYPE] = 0.0
    g[OFF_WTYPE:OFF_BTYPE] = 0.0
    g[OFF_BTYPE] = -1.0
    # Zero W2_a [144:149], W2_mu [149:154], b2_wire [154:156] -> exact delta_a == 0, delta_mu == 0
    g[OFF_WIRE + 55 : OFF_PLAST] = 0.0
    # If 216D mlp genome, zero W2_pl across all 3 neuron types (Exc/Inhib/Motor) -> exact degeneracy to no_plast
    if int(g.numel()) == V2_DIM_MLP:
        for t_i in range(V2_N_PLAST_TYPES):
            off_t = OFF_PLAST + t_i * V2_PLAST_SUB_DIM
            g[off_t + 16 : off_t + V2_PLAST_SUB_DIM] = 0.0
    return g


make_v2_zero_degenerate_genome = make_zero_degen_v2_genome


def make_wide_v2_bounds(
    act_mode: str | int = "bitanh",
    plast_mode: str | int = "hand",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wide multi-scale LHS gen-0 scatter bounds for 156D (`hand`) or 216D (`mlp`) V2 genomes (zero clamping for gen > 0).

    `bitanh`/`postanh`: `log_sw0 in [-2.0, 1.5]`, `logit_lam_u in [-3.0, 3.0]`.
    `lif`: gen-0 calibration `log_sw0 in [0.0, 2.6]`, `logit_lam_u in [-2.5, 1.5]`.
    `mlp`: appends Blocks 3..5 (3 x 20D `f_plast` for Exc/Inhib/Motor) in `[-1.5, 1.5]`.
    """
    act_name, _ = normalize_act_mode(act_mode)
    _, pid = normalize_plast_mode(plast_mode)
    dim = V2_DIM_MLP if pid == V2_PLAST_MLP else V2_DIM_HAND
    low = torch.zeros((dim,), dtype=torch.float32)
    high = torch.zeros((dim,), dtype=torch.float32)

    # Block 0 [0..18]
    low[0], high[0] = math.log(2.0), math.log(float(MAX_D_TICKS))  # d_ticks in [2, 48]
    low[1], high[1] = -4.5, 1.0        # logit_lam_r
    low[2], high[2] = -1.0, 1.5        # log_gamma_d
    low[3], high[3] = -2.5, 2.5        # logit_lam_pre

    # 5D order: [log_sw0, logit_lam_u, log_eta_w, logit_lam_e_tick, logit_lam_w]
    if act_name == "lif":
        p5_lo = torch.tensor([0.0, -2.5, -5.5, -4.0, -7.0], dtype=torch.float32)
        p5_hi = torch.tensor([2.6,  1.5,  1.5,  4.0,  1.0], dtype=torch.float32)
    else:
        p5_lo = torch.tensor([-2.0, -3.0, -5.5, -4.0, -7.0], dtype=torch.float32)
        p5_hi = torch.tensor([ 1.5,  3.0,  1.5,  4.0,  1.0], dtype=torch.float32)

    for grp in range(3):  # type5[0] Exc, type5[1] Inhib, mot5
        off = 4 + grp * V2_NODE_PARAM_DIM
        low[off : off + V2_NODE_PARAM_DIM] = p5_lo
        high[off : off + V2_NODE_PARAM_DIM] = p5_hi

    # Block 1 [19..88]: g_cell (4->6->3) + W_node (5x3) + w_type (3) + b_type (1)
    p = OFF_CELL
    low[p : p + 24], high[p : p + 24] = -1.5, 1.5      # W1_cell (6, 4)
    p += 24
    low[p : p + 6], high[p : p + 6] = -0.75, 0.75      # b1_cell (6,)
    p += 6
    low[p : p + 18], high[p : p + 18] = -1.5, 1.5      # W2_cell (3, 6)
    p += 18
    low[p : p + 3], high[p : p + 3] = -0.75, 0.75      # b2_cell (3,)
    p += 3
    assert p == OFF_WNODE
    low[OFF_WNODE:OFF_WTYPE], high[OFF_WNODE:OFF_WTYPE] = -0.6, 0.6     # W_node (5, 3)
    low[OFF_WTYPE:OFF_BTYPE], high[OFF_WTYPE:OFF_BTYPE] = -1.5, 1.5     # w_type (3,)
    low[OFF_BTYPE], high[OFF_BTYPE] = -1.5, 0.5                         # b_type () Exc-majority center

    # Block 2 [89..155]: single f_wire (10->5(tanh)->2)
    bw = OFF_WIRE
    low[bw : bw + 50], high[bw : bw + 50] = -1.2, 1.2             # W1_wire (5, 10)
    low[bw + 50 : bw + 55], high[bw + 50 : bw + 55] = -0.6, 0.6   # b1_wire (5,)
    low[bw + 55 : bw + 60], high[bw + 55 : bw + 60] = -0.6, 0.6   # W2_a (5,)
    low[bw + 60 : bw + 65], high[bw + 60 : bw + 65] = -0.3, 0.3   # W2_mu (5,)
    low[bw + 65 : bw + 67], high[bw + 65 : bw + 67] = -0.15, 0.15 # b2_wire (2,)

    # Blocks 3..5 [156..215]: 3 x 20D bias-free 4->4(tanh)->1 f_plast (Exc, Inhib, Motor; mlp only)
    if pid == V2_PLAST_MLP:
        low[OFF_PLAST:V2_DIM_MLP] = -1.5
        high[OFF_PLAST:V2_DIM_MLP] = 1.5
    return low, high


def decode_v2_genomes(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode unconstrained 156D (`hand`) or 216D (`mlp`) V2 genome `(..., D)` into physical & subnet tensors."""
    dim = int(raw_g.shape[-1])
    if dim not in (V2_DIM_HAND, V2_DIM_MLP):
        raise ValueError(f"Expected 156D or 216D V2 genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    # Block 0 [0..18]
    d_clamped = torch.exp(g[:, 0].clamp(-2.0, math.log(float(MAX_D_TICKS))))
    d_ticks = torch.round(d_clamped).clamp(1.0, float(MAX_D_TICKS)).to(torch.int32)
    d_ticks_raw = torch.exp(g[:, 0].clamp(-20.0, 20.0))

    lam_r = torch.sigmoid(g[:, 1])
    gamma_d = torch.exp(g[:, 2].clamp(-12.0, 12.0))
    lam_pre = torch.sigmoid(g[:, 3])

    type_raw5 = g[:, 4:14].reshape(b_size, V2_N_TYPES, V2_NODE_PARAM_DIM)
    mot_raw5 = g[:, 14:19]  # (B, 5)

    type_sigma_w0 = torch.exp(type_raw5[:, :, 0].clamp(-12.0, 12.0))
    type_lam_u_logit = type_raw5[:, :, 1].clamp(-15.0, 15.0)
    type_lam_u = torch.sigmoid(type_lam_u_logit)
    type_eta_w = torch.exp(type_raw5[:, :, 2].clamp(-12.0, 12.0))
    type_lam_e_tick = torch.sigmoid(type_raw5[:, :, 3])
    type_lam_w = torch.sigmoid(type_raw5[:, :, 4])

    mot_sigma_w0 = torch.exp(mot_raw5[:, 0].clamp(-12.0, 12.0))
    mot_lam_u_logit = mot_raw5[:, 1].clamp(-15.0, 15.0)
    mot_lam_u = torch.sigmoid(mot_lam_u_logit)
    mot_eta_w = torch.exp(mot_raw5[:, 2].clamp(-12.0, 12.0))
    mot_lam_e_tick = torch.sigmoid(mot_raw5[:, 3])
    mot_lam_w = torch.sigmoid(mot_raw5[:, 4])

    # Block 1 [19..88]
    p = OFF_CELL
    W1_cell = g[:, p : p + 24].reshape(b_size, V2_CELL_HID_DIM, V2_CELL_IN_DIM)
    p += 24
    b1_cell = g[:, p : p + 6]
    p += 6
    W2_cell = g[:, p : p + 18].reshape(b_size, V2_Z_DIM, V2_CELL_HID_DIM)
    p += 18
    b2_cell = g[:, p : p + 3]
    p += 3
    assert p == OFF_WNODE
    W_node = g[:, OFF_WNODE:OFF_WTYPE].reshape(b_size, V2_NODE_PARAM_DIM, V2_Z_DIM)
    w_type = g[:, OFF_WTYPE:OFF_BTYPE]  # (B, 3)
    b_type = g[:, OFF_BTYPE]            # (B,)

    # Block 2 [89..155]: single f_wire (10 -> 5 -> 2)
    bw = OFF_WIRE
    W1_wire = g[:, bw : bw + 50].reshape(b_size, V2_WIRE_HID_DIM, V2_WIRE_IN_DIM)
    b1_wire = g[:, bw + 50 : bw + 55]
    W2_a = g[:, bw + 55 : bw + 60]
    W2_mu = g[:, bw + 60 : bw + 65]
    b2_wire = g[:, bw + 65 : bw + 67]

    out: dict[str, torch.Tensor] = {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "lam_r": lam_r,
        "gamma_d": gamma_d,
        "lam_pre": lam_pre,
        "type_raw5": type_raw5,
        "mot_raw5": mot_raw5,
        "type_sigma_w0": type_sigma_w0,
        "type_lam_u_logit": type_lam_u_logit,
        "type_lam_u": type_lam_u,
        "type_eta_w": type_eta_w,
        "type_lam_e_tick": type_lam_e_tick,
        "type_lam_w": type_lam_w,
        "mot_sigma_w0": mot_sigma_w0,
        "mot_lam_u_logit": mot_lam_u_logit,
        "mot_lam_u": mot_lam_u,
        "mot_eta_w": mot_eta_w,
        "mot_lam_e_tick": mot_lam_e_tick,
        "mot_lam_w": mot_lam_w,
        "W1_cell": W1_cell,
        "b1_cell": b1_cell,
        "W2_cell": W2_cell,
        "b2_cell": b2_cell,
        "W_node": W_node,
        "w_type": w_type,
        "b_type": b_type,
        "W1_wire": W1_wire,
        "b1_wire": b1_wire,
        "W2_a": W2_a,
        "W2_mu": W2_mu,
        "b2_wire": b2_wire,
    }
    # Blocks 3..5 [156..215]: 3 x 20D bias-free 4->4(tanh)->1 f_plast (0=Exc, 1=Inhib, 2=Motor; 216D mlp genomes only)
    if dim == V2_DIM_MLP:
        pl_raw = g[:, OFF_PLAST:V2_DIM_MLP].reshape(b_size, V2_N_PLAST_TYPES, V2_PLAST_SUB_DIM)
        out["W1_pl"] = pl_raw[:, :, 0:16].reshape(b_size, V2_N_PLAST_TYPES, V2_PLAST_HID_DIM, V2_PLAST_IN_DIM)
        out["W2_pl"] = pl_raw[:, :, 16:20]  # (B, 3, 4)

    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


decode_v2_genome = decode_v2_genomes


# ---------------------------------------------------------------------------
# Nuclei-Free Dynamic-N_mid 3D Uniform Development & Strict Dale E/I Wiring
# ---------------------------------------------------------------------------

def _get_or_build_v2_seed_tpl(
    sk: int,
    n_mid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(pos_mid [n_mid,3] ~ U(0.02,0.98)^3, xi_node [n_src] ~ N(0,1), eps_w [n_tis,12] ~ N(0,1))`."""
    nm = int(n_mid)
    if nm < V2_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V2_K_CAND={V2_K_CAND}")
    key = (int(sk), nm)
    if key in _V2_SEED_CACHE:
        _V2_SEED_CACHE.move_to_end(key)
        return _V2_SEED_CACHE[key]
    n_tis = nm + V2_A_PORTS
    n_src = V2_P_SENS + n_tis
    gen = torch.Generator(device="cpu").manual_seed(int(sk))
    pos_mid = (0.02 + 0.96 * torch.rand((nm, 3), generator=gen, dtype=torch.float32)).contiguous()
    xi_node = torch.randn((n_src,), generator=gen, dtype=torch.float32).contiguous()
    eps_w = torch.randn((n_tis, V2_K_IN), generator=gen, dtype=torch.float32).contiguous()
    val = (pos_mid, xi_node, eps_w)
    _V2_SEED_CACHE[key] = val
    _V2_SEED_CACHE.move_to_end(key)
    while len(_V2_SEED_CACHE) > MAX_V2_SEED_CACHE:
        _V2_SEED_CACHE.popitem(last=False)
    return val


def _get_wall_coords(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached `(pos_s [16,3], pos_m [4,3])` static wall coordinates on `device`."""
    dkey = str(device)
    cached = _V2_WALL_COORDS_CACHE.get(dkey)
    if cached is not None:
        return cached
    val = (v10b_sensory_coords(device), v10b_motor_coords(V2_A_PORTS, device))
    _V2_WALL_COORDS_CACHE[dkey] = val
    return val


def _get_or_build_v2_seed_tpl_on_device(
    sk: int,
    n_mid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return birth-seed template `(pos_mid, xi_node, eps_w)` resident on `device`."""
    if device.type != "cuda":
        return _get_or_build_v2_seed_tpl(sk, n_mid)
    gkey = (int(sk), int(n_mid), str(device))
    if gkey in _V2_SEED_GPU_CACHE:
        _V2_SEED_GPU_CACHE.move_to_end(gkey)
        return _V2_SEED_GPU_CACHE[gkey]
    cpu_val = _get_or_build_v2_seed_tpl(sk, n_mid)
    gpu_val = (
        cpu_val[0].to(device=device, non_blocking=True),
        cpu_val[1].to(device=device, non_blocking=True),
        cpu_val[2].to(device=device, non_blocking=True),
    )
    _V2_SEED_GPU_CACHE[gkey] = gpu_val
    _V2_SEED_GPU_CACHE.move_to_end(gkey)
    while len(_V2_SEED_GPU_CACHE) > MAX_V2_SEED_GPU_CACHE:
        _V2_SEED_GPU_CACHE.popitem(last=False)
    return gpu_val


def _get_or_build_v2_dev_tpl_on_device(
    sk: int,
    n_mid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return pre-assembled `(pos_src [N_src,3], c_in [N_src,4], eps_w [N_tis,12])` cached on `device`.

    Pre-assembles wall coordinates and `c_in = [2*pos_src - 1, xi]` once per `(birth_seed, n_mid, device)`
    so batched development skips redundant `cat` and coordinate rescaling every wave (bit-exact IEEE-754 FP32).
    """
    dkey = (int(sk), int(n_mid), str(device))
    if dkey in _V2_DEV_TPL_CACHE:
        _V2_DEV_TPL_CACHE.move_to_end(dkey)
        return _V2_DEV_TPL_CACHE[dkey]

    pos_mid_cpu, xi_cpu, eps_cpu = _get_or_build_v2_seed_tpl(sk, n_mid)
    pos_s_cpu, pos_m_cpu = _get_wall_coords(torch.device("cpu"))
    pos_src_cpu = torch.cat([pos_s_cpu, pos_mid_cpu, pos_m_cpu], dim=0).contiguous()  # (N_src, 3)
    c_in_cpu = torch.cat([2.0 * pos_src_cpu - 1.0, xi_cpu[:, None]], dim=-1).contiguous()  # (N_src, 4)

    if device.type == "cuda":
        val = (
            pos_src_cpu.to(device=device, non_blocking=True),
            c_in_cpu.to(device=device, non_blocking=True),
            eps_cpu.to(device=device, non_blocking=True),
        )
    else:
        val = (pos_src_cpu, c_in_cpu, eps_cpu)

    _V2_DEV_TPL_CACHE[dkey] = val
    _V2_DEV_TPL_CACHE.move_to_end(dkey)
    while len(_V2_DEV_TPL_CACHE) > MAX_V2_DEV_TPL_CACHE:
        _V2_DEV_TPL_CACHE.popitem(last=False)
    return val


def _analyze_seed_pattern(seeds: list[int]) -> tuple[list[int], list[int], bool, bool]:
    """Deduplicate `seeds` into `(uniq_seeds, local_idx, is_identity, is_cyclic)`."""
    b_size = len(seeds)
    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    local_idx: list[int] = []
    for sk in seeds:
        isk = int(sk)
        uid = uniq_map.get(isk)
        if uid is None:
            uid = len(uniq_seeds)
            uniq_map[isk] = uid
            uniq_seeds.append(isk)
        local_idx.append(uid)
    u_len = len(uniq_seeds)
    is_identity = (u_len == b_size) and all(local_idx[i] == i for i in range(b_size))
    is_cyclic = (
        (not is_identity)
        and u_len > 0
        and (b_size % u_len == 0)
        and all(local_idx[i] == (i % u_len) for i in range(b_size))
    )
    return uniq_seeds, local_idx, is_identity, is_cyclic


def _compute_s_out_counts_fast(nb_src_mid: torch.Tensor) -> torch.Tensor:
    """Zero-contention `(B, 16)` outgoing edge count from each sensory port `0..15` into middle neurons."""
    b_size = int(nb_src_mid.shape[0])
    dev = nb_src_mid.device
    if b_size == 0:
        return torch.zeros((0, V2_P_SENS), dtype=torch.int32, device=dev)
    flat = nb_src_mid.reshape(b_size, -1)
    nz = torch.nonzero(flat < V2_P_SENS, as_tuple=False)
    if int(nz.shape[0]) == 0:
        return torch.zeros((b_size, V2_P_SENS), dtype=torch.int32, device=dev)
    b_idx = nz[:, 0]
    s_idx = flat[b_idx, nz[:, 1]].to(torch.long)
    lin = b_idx * V2_P_SENS + s_idx
    return torch.bincount(lin, minlength=b_size * V2_P_SENS).reshape(b_size, V2_P_SENS).to(torch.int32)


def _eval_v2_wire_single(
    e_feat: torch.Tensor,   # (C, E, 10)
    w1: torch.Tensor,       # (C, 5, 10)
    b1: torch.Tensor,       # (C, 5)
    w2_a: torch.Tensor,     # (C, 5)
    w2_mu: torch.Tensor,    # (C, 5)
    b2: torch.Tensor,       # (C, 2)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-branch shallow MLP `f_wire (10->5(tanh)->2)` returning `(delta_a [C, E], delta_mu [C, E])`."""
    h = torch.tanh(torch.bmm(e_feat, w1.transpose(1, 2)) + b1[:, None, :])  # (C, E, 5)
    delta_a = torch.bmm(h, w2_a[:, :, None]).squeeze(-1) + b2[:, 0:1]       # (C, E)
    delta_mu = torch.bmm(h, w2_mu[:, :, None]).squeeze(-1) + b2[:, 1:2]     # (C, E)
    return delta_a, delta_mu


def _try_import_v2_kernel() -> Any | None:
    try:
        from experiments.evo.brains import celltype_v2_kernel as k_v2

        return k_v2
    except ImportError:
        return None


def _probe_v2_wire_only(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    n_mid: int,
    euclid_topo: bool,
    zero_birth_mu: bool,
    device: torch.device,
    chunk_b: int = 32,
    use_cuda_dev: bool = True,
) -> dict[str, torch.Tensor]:
    """Lean wire-only development pass (`pos_src`, `g_cell -> z_cell`, 32-NN + `f_wire` -> Top-12, `s_out_min`).

    Skips cell-type decoding, `n_p4`, `eps_w` materialization, `nb_pk`, and `W0` so speculative resample attempts
    perform only the minimum work required to verify `s_out_min >= 1` (100% bit-identical to full pass).
    """
    b_size = len(seeds)
    n_tis = n_mid + V2_A_PORTS
    n_src = V2_P_SENS + n_tis
    if n_src > 4096:
        raise ValueError(f"N_src={n_src} exceeds 12-bit packing capacity (4096)")

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v2_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    pos_u = torch.stack([t[0] for t in tpls], dim=0)  # (U, N_src, 3)
    cin_u = torch.stack([t[1] for t in tpls], dim=0)  # (U, N_src, 4)

    if is_identity:
        pos_src = pos_u.contiguous()
        c_in = cin_u.contiguous()
    elif is_cyclic:
        k_rep = b_size // len(uniq_seeds)
        pos_src = pos_u.repeat(k_rep, 1, 1).contiguous()
        c_in = cin_u.repeat(k_rep, 1, 1).contiguous()
    else:
        idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
        pos_src = pos_u.index_select(0, idx_t).contiguous()
        c_in = cin_u.index_select(0, idx_t).contiguous()

    # Direct 3D coordinate + xi differentiation: c_n = [2x-1, 2y-1, 2z-1, xi_n] -> g_cell (4->6->3) -> z_cell
    h_cell = torch.tanh(torch.bmm(c_in, dec["W1_cell"].transpose(1, 2)) + dec["b1_cell"][:, None, :])
    z_cell = torch.tanh(torch.bmm(h_cell, dec["W2_cell"].transpose(1, 2)) + dec["b2_cell"][:, None, :])  # (B, N_src, 3)

    # Receiver 32-NN -> single f_wire -> top 12 incoming edges (no self-loops, zero S->M shortcuts)
    k_v2 = _try_import_v2_kernel() if (use_cuda_dev and device.type == "cuda") else None
    if (
        k_v2 is not None
        and hasattr(k_v2, "run_v2_develop_wire_cuda")
        and n_src <= int(getattr(k_v2, "DEV_WIRE_MAX_N_SRC", 1920))
    ):
        nb_src, mu_syn = k_v2.run_v2_develop_wire_cuda(
            pos_src,
            z_cell,
            dec["gamma_d"],
            dec["W1_wire"],
            dec["b1_wire"],
            dec["W2_a"],
            dec["W2_mu"],
            dec["b2_wire"],
            n_mid=n_mid,
            k_cand=V2_K_CAND,
            k_in=V2_K_IN,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
        )
    else:
        nb_src_chunks: list[torch.Tensor] = []
        mu_chunks: list[torch.Tensor] = []
        ti_ar = torch.arange(n_tis, dtype=torch.long, device=device)
        rank_bias = torch.arange(V2_K_CAND, dtype=torch.float32, device=device) * (1e-5 / float(V2_K_CAND))

        for cs in range(0, b_size, chunk_b):
            ce = min(b_size, cs + chunk_b)
            c_sz = ce - cs
            pos_c = pos_src[cs:ce]
            pos_tis_c = pos_c[:, V2_P_SENS:, :]
            c_ar = torch.arange(c_sz, dtype=torch.long, device=device)[:, None, None]

            d_raw = pos_tis_c[:, :, None, :] - pos_c[:, None, :, :]
            d2_mat = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
            d2_mat[:, ti_ar, V2_P_SENS + ti_ar] = float("inf")  # No self-loops
            d2_mat[:, n_mid:, :V2_P_SENS] = float("inf")        # Strictly zero S->M shortcuts
            cand_src = torch.argsort(d2_mat, dim=-1, stable=True)[:, :, :V2_K_CAND]
            cand_d2 = torch.gather(d2_mat, 2, cand_src)
            cand_dist = torch.sqrt(cand_d2)

            if euclid_topo and zero_birth_mu:
                nb_src_chunks.append(cand_src[:, :, :V2_K_IN].to(torch.int32))
                mu_chunks.append(torch.zeros((c_sz, n_tis, V2_K_IN), dtype=torch.float32, device=device))
                continue

            pos_send = pos_c[c_ar, cand_src]
            d_vec = pos_tis_c[:, :, None, :] - pos_send  # u_{i->j}: sender i -> receiver j
            inv_d = torch.where(cand_d2 > 1e-12, torch.rsqrt(cand_d2.clamp_min(1e-12)), 0.0)
            u_cand = d_vec * inv_d[..., None]
            d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            d_tilde = cand_dist / d_bar

            z_c = z_cell[cs:ce]
            z_send = z_c[c_ar, cand_src]
            z_recv = z_c[:, V2_P_SENS:, None, :].expand(c_sz, n_tis, V2_K_CAND, V2_Z_DIM)
            e_cand = torch.cat([z_send, z_recv, u_cand, d_tilde[..., None]], dim=-1).reshape(
                c_sz, n_tis * V2_K_CAND, V2_WIRE_IN_DIM
            )
            delta_a_flat, delta_mu_flat = _eval_v2_wire_single(
                e_cand,
                dec["W1_wire"][cs:ce],
                dec["b1_wire"][cs:ce],
                dec["W2_a"][cs:ce],
                dec["W2_mu"][cs:ce],
                dec["b2_wire"][cs:ce],
            )
            delta_a = delta_a_flat.reshape(c_sz, n_tis, V2_K_CAND)
            delta_mu = delta_mu_flat.reshape(c_sz, n_tis, V2_K_CAND)

            if euclid_topo:
                sel_local = torch.arange(V2_K_IN, dtype=torch.long, device=device)[None, None, :].expand(
                    c_sz, n_tis, V2_K_IN
                )
            else:
                gamma_d_c = dec["gamma_d"][cs:ce, None, None]
                score_a = -gamma_d_c * d_tilde + delta_a - rank_bias[None, None, :]
                sel_local = torch.argsort(score_a, dim=-1, descending=True, stable=True)[:, :, :V2_K_IN]

            nb_src_c = torch.gather(cand_src, 2, sel_local).to(torch.int32)
            mu_c = (
                torch.zeros((c_sz, n_tis, V2_K_IN), dtype=torch.float32, device=device)
                if zero_birth_mu
                else torch.gather(delta_mu, 2, sel_local)
            )
            nb_src_chunks.append(nb_src_c)
            mu_chunks.append(mu_c)

        nb_src = torch.cat(nb_src_chunks, dim=0).contiguous()
        mu_syn = torch.cat(mu_chunks, dim=0).contiguous()

    s_out_cnt = _compute_s_out_counts_fast(nb_src[:, :n_mid, :])
    s_out_min_b = s_out_cnt.amin(dim=-1)  # (B,) int32
    s2m_cnt_t = (nb_src[:, n_mid:, :] < V2_P_SENS).sum().reshape(1).to(torch.int32)

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "nb_src": nb_src,
        "mu_syn": mu_syn,
        "s_out_min_b": s_out_min_b,
        "s2m_cnt_t": s2m_cnt_t,
    }


def _finalize_v2_core_from_wire(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    probe: dict[str, torch.Tensor],
    n_mid: int,
    allowed_types: tuple[int, ...],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Finalize cell types, `n_p4`, `nb_pk`, and strict-Dale `W0` once per organism from resolved wire tensors."""
    b_size = len(seeds)
    n_tis = n_mid + V2_A_PORTS
    n_src = V2_P_SENS + n_tis
    pos_src = probe["pos_src"]
    z_cell = probe["z_cell"]
    nb_src = probe["nb_src"]
    mu_syn = probe["mu_syn"]

    # 3) Middle-layer cell types: Inhib (1) iff w_type . z_n + b_type > 0 (when allowed_types contains 1), else Exc (0)
    z_mid = z_cell[:, V2_P_SENS : V2_P_SENS + n_mid, :]  # (B, n_mid, 3)
    has_exc = V2_TYPE_EXC in allowed_types
    has_inh = V2_TYPE_INHIB in allowed_types
    if has_exc and has_inh:
        type_logit = torch.bmm(z_mid, dec["w_type"][:, :, None]).squeeze(-1) + dec["b_type"][:, None]
        cell_type_mid = (type_logit > 0.0).to(torch.int32).contiguous()
    elif has_inh:
        cell_type_mid = torch.full((b_size, n_mid), V2_TYPE_INHIB, dtype=torch.int32, device=device)
    else:
        cell_type_mid = torch.full((b_size, n_mid), V2_TYPE_EXC, dtype=torch.int32, device=device)

    cell_type_src = torch.full((b_size, n_src), V2_EDGE_SENSMOT, dtype=torch.int32, device=device)
    cell_type_src[:, V2_P_SENS : V2_P_SENS + n_mid] = cell_type_mid
    node_type = torch.full((b_size, n_tis), V2_TYPE_MOT, dtype=torch.uint8, device=device)
    node_type[:, :n_mid] = cell_type_mid.to(torch.uint8)

    # 4) Per-node 5 params: raw5_j = base5_j + W_node @ z_j (zero nuclei, zero a_act)
    base5_all3 = torch.cat([dec["type_raw5"], dec["mot_raw5"][:, None, :]], dim=1)  # (B, 3, 5)
    base5_tis = torch.gather(
        base5_all3, 1, node_type.to(torch.long)[:, :, None].expand(b_size, n_tis, V2_NODE_PARAM_DIM)
    )
    z_tis = z_cell[:, V2_P_SENS:, :]
    raw5_tis = base5_tis + torch.bmm(z_tis, dec["W_node"].transpose(1, 2))

    sigma_w0_tis = torch.exp(raw5_tis[..., 0].clamp(-12.0, 12.0))
    n_p4 = torch.stack(
        [
            torch.sigmoid(raw5_tis[..., 1].clamp(-15.0, 15.0)),  # lam_u
            torch.exp(raw5_tis[..., 2].clamp(-12.0, 12.0)),      # eta_w
            torch.sigmoid(raw5_tis[..., 3]),                     # lam_e_tick
            torch.sigmoid(raw5_tis[..., 4]),                     # lam_w
        ],
        dim=-1,
    ).contiguous()  # (B, N_tis, 4) 16-byte aligned float4

    # 6) Pack nb_pk = (edge_kind << 12) | src_idx and compute strict-Dale W0 (zero-copy broadcast when seeds are cyclic)
    nb_kind = torch.gather(
        cell_type_src, 1, nb_src.reshape(b_size, -1).to(torch.long)
    ).reshape(b_size, n_tis, V2_K_IN)
    nb_pk = nb_kind.bitwise_left_shift(12).bitwise_or_(nb_src).to(torch.int32).contiguous()

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v2_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    eps_u = torch.stack([t[2] for t in tpls], dim=0)  # (U, N_tis, 12)
    inv_sqrt_k = 1.0 / math.sqrt(float(V2_K_IN))
    if is_identity:
        w0 = sigma_w0_tis[:, :, None] * eps_u
    elif is_cyclic:
        u_len = len(uniq_seeds)
        k_rep = b_size // u_len
        w0 = (sigma_w0_tis.reshape(k_rep, u_len, n_tis, 1) * eps_u[None, :, :, :]).reshape(b_size, n_tis, V2_K_IN)
    else:
        idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
        w0 = sigma_w0_tis[:, :, None] * eps_u.index_select(0, idx_t)
    w0.add_(mu_syn)
    w0.mul_(inv_sqrt_k)
    is_dale = nb_kind != V2_EDGE_SENSMOT
    w0 = torch.where(is_dale, w0.abs(), w0).contiguous()

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "cell_type_mid": cell_type_mid,
        "cell_type_src": cell_type_src,
        "node_type": node_type,
        "nb_pk": nb_pk,
        "W0": w0,
        "n_p4": n_p4,
        "sigma_w0": sigma_w0_tis,
        "s_out_min_b": probe["s_out_min_b"],
    }


def _develop_v2_core(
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
    """Core batched nuclei-free 3D development pass for a `(dec, seeds)` slice (zero `a_act`, packed `n_p4`)."""
    probe = _probe_v2_wire_only(
        dec=dec,
        seeds=seeds,
        n_mid=n_mid,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=device,
        chunk_b=chunk_b,
        use_cuda_dev=use_cuda_dev,
    )
    return _finalize_v2_core_from_wire(
        dec=dec,
        seeds=seeds,
        probe=probe,
        n_mid=n_mid,
        allowed_types=allowed_types,
        device=device,
    )


def _repair_missing_sensory_edges_batch(
    *,
    bad_idxs: list[int],
    final_seeds: list[int],
    core: dict[str, torch.Tensor],
    dec: dict[str, torch.Tensor],
    n_mid: int,
    zero_birth_mu: bool,
) -> list[int]:
    """Single-transfer batched deterministic fallback after 64 resamples (bit-identical to per-organism repair)."""
    if not bad_idxs:
        return []
    dev = core["pos_src"].device
    idx_t = torch.tensor(bad_idxs, dtype=torch.long, device=dev)

    nb_pk_all = core["nb_pk"].index_select(0, idx_t)[:, :n_mid].detach().cpu().clone()
    w0_all = core["W0"].index_select(0, idx_t)[:, :n_mid].detach().cpu().clone()
    sig_all = core["sigma_w0"].index_select(0, idx_t)[:, :n_mid].detach().cpu()

    if not zero_birth_mu:
        z_all = core["z_cell"].index_select(0, idx_t).detach().cpu()
        w1_all = dec["W1_wire"].index_select(0, idx_t).detach().cpu()
        b1_all = dec["b1_wire"].index_select(0, idx_t).detach().cpu()
        w2a_all = dec["W2_a"].index_select(0, idx_t).detach().cpu()
        w2m_all = dec["W2_mu"].index_select(0, idx_t).detach().cpu()
        b2_all = dec["b2_wire"].index_select(0, idx_t).detach().cpu()
    else:
        z_all = w1_all = b1_all = w2a_all = w2m_all = b2_all = None

    pos_s_cpu, _ = _get_wall_coords(torch.device("cpu"))
    inv_sqrt_k = 1.0 / math.sqrt(float(V2_K_IN))
    one_t = torch.ones((1,), dtype=torch.float32)
    zero3_t = torch.zeros((3,), dtype=torch.float32)
    order_cache: dict[tuple[int, int], list[int]] = {}
    new_mins: list[int] = []

    pending_m: list[int] = []
    pending_j: list[int] = []
    pending_slot: list[int] = []
    pending_sig: list[float] = []
    pending_eps: list[float] = []
    pending_e: list[torch.Tensor] = []

    for m, orig_b in enumerate(bad_idxs):
        nb_pk_cpu = nb_pk_all[m]
        w0_cpu = w0_all[m]
        nb_src_np = (nb_pk_cpu.numpy() & 0xFFF).astype(np.int32, copy=True)
        s_counts_list = [int(x) for x in np.bincount(nb_src_np[nb_src_np < V2_P_SENS], minlength=V2_P_SENS).tolist()]
        missing_s = [s_i for s_i, c_i in enumerate(s_counts_list) if c_i < 1]
        if not missing_s:
            new_mins.append(int(min(s_counts_list)))
            continue

        sk_b = int(final_seeds[orig_b])
        pos_mid, _, eps_m = _get_or_build_v2_seed_tpl(sk_b, n_mid)
        sig_m = sig_all[m]

        used_mid: set[int] = set()
        for s_id in missing_s:
            okey = (sk_b, s_id)
            order_j = order_cache.get(okey)
            if order_j is None:
                d_vec_all = pos_mid - pos_s_cpu[s_id][None, :]
                d2_all = (
                    d_vec_all[:, 0] * d_vec_all[:, 0] + d_vec_all[:, 1] * d_vec_all[:, 1]
                ) + d_vec_all[:, 2] * d_vec_all[:, 2]
                order_j = torch.argsort(d2_all, stable=True).tolist()
                order_cache[okey] = order_j

            j_pick = None
            for j in order_j:
                if j not in used_mid and s_id not in nb_src_np[j]:
                    j_pick = j
                    break
            if j_pick is None:
                for j in order_j:
                    if s_id not in nb_src_np[j]:
                        j_pick = j
                        break
            assert j_pick is not None
            used_mid.add(j_pick)

            slot = V2_K_IN - 1
            row_j = nb_src_np[j_pick]
            for sl_try in range(V2_K_IN - 1, -1, -1):
                old_src = int(row_j[sl_try])
                if old_src >= V2_P_SENS or s_counts_list[old_src] > 1:
                    slot = sl_try
                    if old_src < V2_P_SENS:
                        s_counts_list[old_src] -= 1
                    break
            s_counts_list[s_id] += 1
            row_j[slot] = s_id
            nb_pk_cpu[j_pick, slot] = (V2_EDGE_SENSMOT << 12) | int(s_id)

            sig_j = float(sig_m[j_pick].item())
            eps_val = float(eps_m[j_pick, slot].item())
            if zero_birth_mu:
                w0_cpu[j_pick, slot] = (sig_j * eps_val) * inv_sqrt_k
            else:
                assert z_all is not None
                dv = pos_mid[j_pick] - pos_s_cpu[s_id]
                d2 = float((dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).item())
                u_ij = dv / math.sqrt(max(d2, 1e-12)) if d2 > 1e-12 else zero3_t
                e_1 = torch.cat(
                    [z_all[m, s_id], z_all[m, V2_P_SENS + j_pick], u_ij, one_t],
                    dim=-1,
                )
                pending_m.append(m)
                pending_j.append(j_pick)
                pending_slot.append(slot)
                pending_sig.append(sig_j)
                pending_eps.append(eps_val)
                pending_e.append(e_1)

        new_mins.append(int(min(s_counts_list)))

    if pending_e:
        assert w1_all is not None and b1_all is not None and w2a_all is not None and w2m_all is not None and b2_all is not None
        m_idx_t = torch.tensor(pending_m, dtype=torch.long)
        e_bat = torch.stack(pending_e, dim=0).unsqueeze(1)  # (R, 1, 10)
        _, dmu_bat = _eval_v2_wire_single(
            e_bat,
            w1_all.index_select(0, m_idx_t),
            b1_all.index_select(0, m_idx_t),
            w2a_all.index_select(0, m_idx_t),
            w2m_all.index_select(0, m_idx_t),
            b2_all.index_select(0, m_idx_t),
        )
        dmu_list = dmu_bat.squeeze(1).tolist()
        for r_i, (m, j_pick, slot, sig_j, eps_val, mu_val) in enumerate(
            zip(pending_m, pending_j, pending_slot, pending_sig, pending_eps, dmu_list)
        ):
            _ = r_i
            w0_all[m, j_pick, slot] = (float(mu_val) + sig_j * eps_val) * inv_sqrt_k

    core["nb_pk"][:, :n_mid].index_copy_(0, idx_t, nb_pk_all.to(device=dev))
    core["W0"][:, :n_mid].index_copy_(0, idx_t, w0_all.to(device=dev))
    core["s_out_min_b"].index_copy_(0, idx_t, torch.tensor(new_mins, dtype=torch.int32, device=dev))
    return new_mins


def _repair_missing_sensory_edges_single(
    *,
    b_idx: int,
    core: dict[str, torch.Tensor],
    dec: dict[str, torch.Tensor],
    n_mid: int,
    zero_birth_mu: bool,
    birth_seed: int | None = None,
) -> int:
    """Single-organism wrapper around deterministic fallback repair."""
    if birth_seed is not None:
        fake_seeds = [0] * (int(b_idx) + 1)
        fake_seeds[int(b_idx)] = int(birth_seed)
        return _repair_missing_sensory_edges_batch(
            bad_idxs=[int(b_idx)],
            final_seeds=fake_seeds,
            core=core,
            dec=dec,
            n_mid=n_mid,
            zero_birth_mu=zero_birth_mu,
        )[0]
    dev = core["pos_src"].device
    nb_pk_cpu = core["nb_pk"][b_idx, :n_mid].detach().cpu().clone()
    w0_cpu = core["W0"][b_idx, :n_mid].detach().cpu().clone()
    nb_src_np = (nb_pk_cpu.numpy() & 0xFFF).astype(np.int32, copy=True)
    s_counts_list = [int(x) for x in np.bincount(nb_src_np[nb_src_np < V2_P_SENS], minlength=V2_P_SENS).tolist()]
    missing_s = [s_i for s_i, c_i in enumerate(s_counts_list) if c_i < 1]
    if not missing_s:
        return int(min(s_counts_list))
    pos_b_cpu = core["pos_src"][b_idx].detach().cpu()
    pos_s = pos_b_cpu[:V2_P_SENS, :]
    pos_mid = pos_b_cpu[V2_P_SENS : V2_P_SENS + n_mid, :]
    z_c = core["z_cell"][b_idx].detach().cpu()
    w1_b = dec["W1_wire"][b_idx : b_idx + 1].detach().cpu()
    b1_b = dec["b1_wire"][b_idx : b_idx + 1].detach().cpu()
    w2a_b = dec["W2_a"][b_idx : b_idx + 1].detach().cpu()
    w2m_b = dec["W2_mu"][b_idx : b_idx + 1].detach().cpu()
    b2_b = dec["b2_wire"][b_idx : b_idx + 1].detach().cpu()
    sig_m = core["sigma_w0"][b_idx, :n_mid].detach().cpu()
    eps_m = core["eps_w"][b_idx, :n_mid, :].detach().cpu()
    inv_sqrt_k = 1.0 / math.sqrt(float(V2_K_IN))
    used_mid: set[int] = set()
    for s_id in missing_s:
        d_vec_all = pos_mid - pos_s[s_id][None, :]
        d2_all = (d_vec_all[:, 0] * d_vec_all[:, 0] + d_vec_all[:, 1] * d_vec_all[:, 1]) + d_vec_all[:, 2] * d_vec_all[:, 2]
        order_j = torch.argsort(d2_all, stable=True).tolist()
        j_pick = None
        for j in order_j:
            if j not in used_mid and s_id not in nb_src_np[j]:
                j_pick = j
                break
        if j_pick is None:
            for j in order_j:
                if s_id not in nb_src_np[j]:
                    j_pick = j
                    break
        assert j_pick is not None
        used_mid.add(j_pick)
        slot = V2_K_IN - 1
        row_j = nb_src_np[j_pick]
        for sl_try in range(V2_K_IN - 1, -1, -1):
            old_src = int(row_j[sl_try])
            if old_src >= V2_P_SENS or s_counts_list[old_src] > 1:
                slot = sl_try
                if old_src < V2_P_SENS:
                    s_counts_list[old_src] -= 1
                break
        s_counts_list[s_id] += 1
        row_j[slot] = s_id
        nb_pk_cpu[j_pick, slot] = (V2_EDGE_SENSMOT << 12) | int(s_id)
        if zero_birth_mu:
            mu_val = 0.0
        else:
            dv = pos_mid[j_pick] - pos_s[s_id]
            d2 = float((dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).item())
            u_ij = dv / math.sqrt(max(d2, 1e-12)) if d2 > 1e-12 else torch.zeros((3,), dtype=torch.float32)
            e_1 = torch.cat(
                [z_c[s_id], z_c[V2_P_SENS + j_pick], u_ij, torch.ones((1,), dtype=torch.float32)],
                dim=-1,
            ).reshape(1, 1, V2_WIRE_IN_DIM)
            _, dmu_1 = _eval_v2_wire_single(e_1, w1_b, b1_b, w2a_b, w2m_b, b2_b)
            mu_val = float(dmu_1[0, 0].item())
        w0_cpu[j_pick, slot] = (mu_val + float(sig_m[j_pick].item()) * float(eps_m[j_pick, slot].item())) * inv_sqrt_k
    new_min = int(min(s_counts_list))
    core["nb_pk"][b_idx, :n_mid].copy_(nb_pk_cpu.to(device=dev))
    core["W0"][b_idx, :n_mid].copy_(w0_cpu.to(device=dev))
    core["s_out_min_b"][b_idx] = new_min
    return new_min


def develop_v2_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] = (0, 1),
    act_mode: str | int = "postanh",
    trace_mode: str | int = "diff",
    plast_mode: str | int | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
) -> dict[str, Any]:
    """Develop a batch of 156D (`hand`) or 216D (`mlp`) V2 genomes into dynamic-`n_mid` strict-Dale E/I tissue.

    Uses lean wire-only speculative batched resampling (`attempts 1..63`, picking strictly the smallest passing
    attempt per organism), single-pass finalization of cell types / `n_p4` / `nb_pk` / `W0`, and single-transfer
    batched fallback repair (100% bit-exact zero drift vs sequential resampling).
    Exports packed 16-byte aligned buffers for `celltype_v2_kernel`:
      - `n_p4 (B, N_tis, 4) = [lam_u, eta_w, lam_e_tick, lam_w]`
      - `node_type (B, N_tis) uint8` (`0=Exc, 1=Inhib, 2=Motor`)
      - `w1_pl (B, 3, 4, 4)` & `w2_pl (B, 3, 4)` (present for 216D `mlp` genomes, else `None`)
      - `g_d_ticks (B,) int32`, `g_lam_r (B,) float32`, `g_lam_pre (B,) float32`
      - `nb_pk (B, N_tis, 12) int32`, `W0 (B, N_tis, 12) float32`
    """
    enforce_pure_fp32()
    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes
    b_size = int(g_in.shape[0])
    dim_in = int(g_in.shape[-1])
    if dim_in not in (V2_DIM_HAND, V2_DIM_MLP):
        raise ValueError(f"Expected 156D or 216D V2 genome, got shape {tuple(g_in.shape)}")

    if plast_mode is None:
        plast_name, plast_id = ("mlp", V2_PLAST_MLP) if dim_in == V2_DIM_MLP else ("hand", V2_PLAST_HAND)
    else:
        plast_name, plast_id = normalize_plast_mode(plast_mode)
        if plast_id == V2_PLAST_MLP and dim_in != V2_DIM_MLP:
            raise ValueError(f"plast_mode='mlp' requires 216D genome, got {dim_in}D")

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
    if not allow_tup or any(t not in (V2_TYPE_EXC, V2_TYPE_INHIB) for t in allow_tup):
        raise ValueError(f"Invalid V2 allowed_types={allowed_types!r}; expected subset of (0, 1)")

    g_dev = g_in.to(device=dev, dtype=torch.float32)
    dec = decode_v2_genomes(g_dev)
    nm = int(n_mid)
    if nm < V2_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V2_K_CAND={V2_K_CAND}")
    n_tis = nm + V2_A_PORTS
    n_src = V2_P_SENS + n_tis

    # Attempt 0: wire-only probe first so failed organisms never pay for unused types / n_p4 / W0
    probe0 = _probe_v2_wire_only(
        dec=dec,
        seeds=seeds_l,
        n_mid=nm,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=dev,
        use_cuda_dev=bool(use_cuda_dev),
    )

    host_check = torch.cat([probe0["s_out_min_b"], probe0["s2m_cnt_t"]], dim=0).detach().cpu().tolist()
    s_mins_cur: list[int] = [int(x) for x in host_check[:-1]]
    s_to_m_shortcuts = int(host_check[-1])
    bad_idxs = [b for b, m in enumerate(s_mins_cur) if m < 1]
    final_seeds = list(seeds_l)

    max_attempts = 64
    resample_steps = 0
    if bad_idxs:
        _probe_copy_keys = ("pos_src", "z_cell", "nb_src", "mu_syn", "s_out_min_b")
        max_spec_b = 768 if dev.type == "cuda" else 64
        sched_steps = (1, 2, 4, 8)
        cur_att = 1
        sched_i = 0
        while bad_idxs and cur_att < max_attempts:
            rem_att = max_attempts - cur_att
            want_step = sched_steps[sched_i] if sched_i < len(sched_steps) else 8
            sched_i += 1
            step = max(1, min(rem_att, want_step, max(1, max_spec_b // len(bad_idxs))))
            a_end = cur_att + step

            idx_rep = torch.tensor(
                [b for b in bad_idxs for _ in range(step)],
                dtype=torch.long,
                device=dev,
            )
            sub_dec = {k: dec[k].index_select(0, idx_rep) for k in _WIRE_DEC_KEYS}
            sub_seeds = [seeds_l[b] + a * 1_000_003 for b in bad_idxs for a in range(cur_att, a_end)]

            sub_probe = _probe_v2_wire_only(
                dec=sub_dec,
                seeds=sub_seeds,
                n_mid=nm,
                euclid_topo=bool(euclid_topo),
                zero_birth_mu=bool(zero_birth_mu),
                device=dev,
                use_cuda_dev=bool(use_cuda_dev),
            )
            sub_host = torch.cat([sub_probe["s_out_min_b"], sub_probe["s2m_cnt_t"]], dim=0).detach().cpu().tolist()
            sub_mins = sub_host[:-1]
            s_to_m_shortcuts += int(sub_host[-1])

            acc_src: list[int] = []
            acc_dst: list[int] = []
            still_bad: list[int] = []
            is_last_batch = a_end == max_attempts

            for pos_i, orig_b in enumerate(bad_idxs):
                base_off = pos_i * step
                win_off: int | None = None
                for a_off in range(step):
                    if int(sub_mins[base_off + a_off]) >= 1:
                        win_off = a_off
                        break
                if win_off is not None:
                    win_att = cur_att + win_off
                    if win_att > resample_steps:
                        resample_steps = win_att
                    acc_src.append(base_off + win_off)
                    acc_dst.append(orig_b)
                    s_mins_cur[orig_b] = int(sub_mins[base_off + win_off])
                    final_seeds[orig_b] = seeds_l[orig_b] + win_att * 1_000_003
                else:
                    still_bad.append(orig_b)
                    if is_last_batch:
                        win_att = max_attempts - 1
                        if win_att > resample_steps:
                            resample_steps = win_att
                        acc_src.append(base_off + (step - 1))
                        acc_dst.append(orig_b)
                        s_mins_cur[orig_b] = int(sub_mins[base_off + (step - 1)])
                        final_seeds[orig_b] = seeds_l[orig_b] + win_att * 1_000_003

            if acc_dst:
                src_t = torch.tensor(acc_src, dtype=torch.long, device=dev)
                dst_t = torch.tensor(acc_dst, dtype=torch.long, device=dev)
                for ck in _probe_copy_keys:
                    probe0[ck].index_copy_(0, dst_t, sub_probe[ck].index_select(0, src_t))
            bad_idxs = still_bad
            cur_att = a_end

    # Single-pass finalization of cell types, n_p4, nb_pk, W0 for all organisms
    core = _finalize_v2_core_from_wire(
        dec=dec,
        seeds=final_seeds,
        probe=probe0,
        n_mid=nm,
        allowed_types=allow_tup,
        device=dev,
    )

    fallback_cnt = len(bad_idxs)
    if bad_idxs:
        repaired_mins = _repair_missing_sensory_edges_batch(
            bad_idxs=bad_idxs,
            final_seeds=final_seeds,
            core=core,
            dec=dec,
            n_mid=nm,
            zero_birth_mu=bool(zero_birth_mu),
        )
        for orig_b, new_min in zip(bad_idxs, repaired_mins):
            s_mins_cur[orig_b] = new_min

    assert s_to_m_shortcuts == 0, f"Forbidden S->M shortcuts detected: {s_to_m_shortcuts}"
    s_out_min = int(min(s_mins_cur)) if s_mins_cur else 0
    assert s_out_min >= 1, f"Failed to guarantee s_out_min >= 1 (got {s_out_min})"

    n_p4 = core["n_p4"]  # (B, N_tis, 4) = [lam_u, eta_w, lam_e_tick, lam_w]
    g_d_ticks = dec["d_ticks"].reshape(b_size).contiguous()
    g_lam_r = dec["lam_r"].reshape(b_size).contiguous()
    g_lam_pre = dec["lam_pre"].reshape(b_size).contiguous()
    w1_pl = dec["W1_pl"].contiguous() if "W1_pl" in dec else None
    w2_pl = dec["W2_pl"].contiguous() if "W2_pl" in dec else None

    return {
        "b_size": b_size,
        "port_dim": V2_P_SENS,
        "n_mid": nm,
        "a_ports": V2_A_PORTS,
        "n_tis": n_tis,
        "n_src": n_src,
        "k_in": V2_K_IN,
        "act_mode_name": act_name,
        "act_mode": act_id,
        "trace_mode_name": trace_name,
        "trace_mode": trace_id,
        "plast_mode_name": plast_name,
        "plast_mode": plast_id,
        "allowed_types": allow_tup,
        "pos_src": core["pos_src"],
        "z_cell": core["z_cell"],
        "cell_type_mid": core["cell_type_mid"],
        "cell_type_src": core["cell_type_src"],
        "node_type": core["node_type"],
        "nb_pk": core["nb_pk"],
        "W0": core["W0"],
        "n_p4": n_p4,
        "w1_pl": w1_pl,
        "w2_pl": w2_pl,
        "g_d_ticks": g_d_ticks,
        "g_lam_r": g_lam_r,
        "g_lam_pre": g_lam_pre,
        # Zero-copy convenience views
        "lam_u": n_p4[..., 0],
        "eta_w": n_p4[..., 1],
        "lam_e_tick": n_p4[..., 2],
        "lam_w": n_p4[..., 3],
        "d_ticks": g_d_ticks,
        "lam_r": g_lam_r,
        "lam_pre": g_lam_pre,
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "s_out_min": s_out_min,
        "s_out_min_b": core["s_out_min_b"],
        "s_out_resample_steps": resample_steps,
        "s_out_fallback_cnt": fallback_cnt,
    }


# ---------------------------------------------------------------------------
# Adult Rollout State Allocation & Dual-Permutation Equivariance Helpers
# ---------------------------------------------------------------------------

def init_v2_state(dev_bufs: dict[str, Any], *, r_off: float = 0.0) -> dict[str, torch.Tensor]:
    """Allocate fresh V2 adult rollout state buffers (`W, e, u, h, p_src, r_bar, reward_sum, score_sum, dead_cnt, act_cnt`)."""
    w0 = dev_bufs["W0"]
    dev = w0.device
    b_size = int(dev_bufs["b_size"])
    n_tis = int(dev_bufs["n_tis"])
    n_src = int(dev_bufs["n_src"])
    return {
        "W": w0.clone(),
        "e": torch.zeros((b_size, n_tis, V2_K_IN), dtype=torch.float32, device=dev),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev),
        "p_src": torch.zeros((b_size, n_src), dtype=torch.float32, device=dev),
        "r_bar": torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=dev),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=dev),
    }


def map_v2_target(tgt: torch.Tensor, action_perm: torch.Tensor) -> torch.Tensor:
    """Map 4-class target actions under motor port permutation `action_perm` for unified `ro4_direct`."""
    ap = action_perm.to(device=tgt.device, dtype=torch.long)
    if int(ap.numel()) != V2_A_PORTS:
        raise ValueError(f"Expected action_perm of length {V2_A_PORTS}, got {ap.numel()}")
    inv_ap = torch.argsort(ap)
    return inv_ap[tgt.to(torch.long)]


def permute_v2_state_and_params(
    dev_bufs: dict[str, Any],
    *,
    state_bufs: dict[str, torch.Tensor] | None = None,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    """Permute sensory ports S and motor ports M identically across V2 `dev_bufs` (and optional `state_bufs`)."""
    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    if int(pp.numel()) != V2_P_SENS or int(ap.numel()) != V2_A_PORTS:
        raise ValueError(f"Expected port_perm({V2_P_SENS}) and action_perm({V2_A_PORTS}), got {pp.numel()}, {ap.numel()}")

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    tis_perm = torch.cat([mid_ar, n_mid + ap], dim=0)
    src_perm = torch.cat([pp, V2_P_SENS + tis_perm], dim=0)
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
    if "node_type" in dev_bufs:
        dev_p["node_type"] = dev_bufs["node_type"][:, tis_perm].contiguous()
    dev_p["nb_pk"] = nb_new
    dev_p["W0"] = dev_bufs["W0"][:, tis_perm, :].contiguous()
    if "n_p4" in dev_bufs:
        n_p4_p = dev_bufs["n_p4"][:, tis_perm, :].contiguous()
        dev_p["n_p4"] = n_p4_p
        dev_p["lam_u"] = n_p4_p[..., 0]
        dev_p["eta_w"] = n_p4_p[..., 1]
        dev_p["lam_e_tick"] = n_p4_p[..., 2]
        dev_p["lam_w"] = n_p4_p[..., 3]
    else:
        for kn in ("lam_u", "eta_w", "lam_e_tick", "lam_w"):
            if kn in dev_bufs:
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

def _resolve_v2_rollout_params(
    *,
    n_p4: torch.Tensor | None,
    g_d_ticks: torch.Tensor | None,
    g_lam_r: torch.Tensor | None,
    g_lam_pre: torch.Tensor | None,
    lam_u: torch.Tensor | None,
    eta_w: torch.Tensor | None,
    lam_e_tick: torch.Tensor | None,
    lam_w: torch.Tensor | None,
    d_ticks: torch.Tensor | None,
    lam_r: torch.Tensor | None,
    lam_pre: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if n_p4 is not None:
        eff_lam_u = n_p4[..., 0]
        eff_eta_w = n_p4[..., 1]
        eff_lam_e = n_p4[..., 2]
        eff_lam_w = n_p4[..., 3]
    else:
        if lam_u is None or eta_w is None or lam_e_tick is None or lam_w is None:
            raise ValueError("Must supply either `n_p4` or all of `(lam_u, eta_w, lam_e_tick, lam_w)`")
        eff_lam_u, eff_eta_w, eff_lam_e, eff_lam_w = lam_u, eta_w, lam_e_tick, lam_w

    eff_d_ticks = g_d_ticks if g_d_ticks is not None else d_ticks
    eff_lam_r = g_lam_r if g_lam_r is not None else lam_r
    eff_lam_pre = g_lam_pre if g_lam_pre is not None else lam_pre
    if eff_d_ticks is None or eff_lam_r is None or eff_lam_pre is None:
        raise ValueError("Must supply `(g_d_ticks/d_ticks, g_lam_r/lam_r, g_lam_pre/lam_pre)`")
    return eff_lam_u, eff_eta_w, eff_lam_e, eff_lam_w, eff_d_ticks, eff_lam_r, eff_lam_pre


@torch.no_grad()
def run_v2_rollout_torch(
    *,
    nb_pk: torch.Tensor,                       # (B, N_tis, 12) int32
    W0: torch.Tensor,                          # (B, N_tis, 12) float32
    n_p4: torch.Tensor | None = None,          # (B, N_tis, 4) = [lam_u, eta_w, lam_e_tick, lam_w]
    g_d_ticks: torch.Tensor | None = None,     # (B,) int32
    g_lam_r: torch.Tensor | None = None,       # (B,) float32
    g_lam_pre: torch.Tensor | None = None,     # (B,) float32
    node_type: torch.Tensor | None = None,     # (B, N_tis) uint8/int8: 0=Exc, 1=Inhib, 2=Motor (required when plast_mode==1)
    w1_pl: torch.Tensor | None = None,         # (B, 3, 4, 4) or (B, 48) float32 (required when plast_mode==1 & plastic)
    w2_pl: torch.Tensor | None = None,         # (B, 3, 4) or (B, 12) float32
    # Optional unpacked aliases
    lam_u: torch.Tensor | None = None,
    eta_w: torch.Tensor | None = None,
    lam_e_tick: torch.Tensor | None = None,
    lam_w: torch.Tensor | None = None,
    d_ticks: torch.Tensor | None = None,
    lam_r: torch.Tensor | None = None,
    lam_pre: torch.Tensor | None = None,
    obs_unit: torch.Tensor,                    # (K, B_unit, 16) float32
    target_unit: torch.Tensor,                 # (K, B_unit) int64/int32
    ready_unit: torch.Tensor,                  # (K, B_unit) bool/uint8
    phase_unit: torch.Tensor | None = None,    # (K, B_unit) int8
    score_mask: torch.Tensor | None = None,    # (K,) uint8/bool
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    act_mode: int | str = V2_ACT_POSTANH,
    trace_mode: int | str = V2_TRACE_DIFF,
    plast_mode: int | str = V2_PLAST_HAND,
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
    """Exact pure-FP32 PyTorch reference rollout matching `celltype_v2_kernel.py` equation-for-equation."""
    enforce_pure_fp32()
    dev = nb_pk.device
    b_size, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    assert k_in == V2_K_IN
    n_mid = n_tis - V2_A_PORTS
    assert n_mid > 0
    n_src = V2_P_SENS + n_tis
    b_unit = int(obs_unit.shape[1])
    k_tot = int(obs_unit.shape[0])
    ks = int(k_start)
    ke = k_tot if k_end is None else int(k_end)
    k_len = ke - ks

    _, act_id = normalize_act_mode(act_mode)
    _, trace_id = normalize_trace_mode(trace_mode)
    _, plast_id = normalize_plast_mode(plast_mode)

    (
        eff_lam_u,
        eff_eta_w,
        eff_lam_e,
        eff_lam_w,
        eff_d_ticks,
        eff_lam_r,
        eff_lam_pre,
    ) = _resolve_v2_rollout_params(
        n_p4=n_p4,
        g_d_ticks=g_d_ticks,
        g_lam_r=g_lam_r,
        g_lam_pre=g_lam_pre,
        lam_u=lam_u,
        eta_w=eta_w,
        lam_e_tick=lam_e_tick,
        lam_w=lam_w,
        d_ticks=d_ticks,
        lam_r=lam_r,
        lam_pre=lam_pre,
    )

    plastic = (ablate_flags & ABL_NO_PLAST) == 0
    omit_sensory = (ablate_flags & ABL_OMIT_SENSORY) != 0
    omit_ctx = (ablate_flags & ABL_OMIT_CTX) != 0
    omit_cue1 = (ablate_flags & ABL_OMIT_CUE1) != 0
    freeze_mid_plast = (ablate_flags & ABL_FREEZE_MID_PLAST) != 0
    abl_inhib = (ablate_flags & ABL_INHIB) != 0
    hold_input = (ablate_flags & ABL_HOLD_INPUT) != 0

    w1_node_pl: torch.Tensor | None = None
    w2_node_pl: torch.Tensor | None = None
    if plast_id == V2_PLAST_MLP and plastic:
        if w1_pl is None or w2_pl is None:
            raise ValueError("plast_mode='mlp' with plastic=True requires `w1_pl` (B,3,4,4) and `w2_pl` (B,3,4)")
        if node_type is None:
            raise ValueError("plast_mode='mlp' with plastic=True requires `node_type` (B,N_tis) uint8/int8 in {0,1,2}")
        w1_pl_c = w1_pl.to(device=dev, dtype=torch.float32).reshape(
            b_size, V2_N_PLAST_TYPES, V2_PLAST_HID_DIM, V2_PLAST_IN_DIM
        ).contiguous()
        w2_pl_c = w2_pl.to(device=dev, dtype=torch.float32).reshape(
            b_size, V2_N_PLAST_TYPES, V2_PLAST_HID_DIM
        ).contiguous()
        nt_long = node_type.to(device=dev, dtype=torch.long)
        if tuple(nt_long.shape) != (b_size, n_tis):
            raise ValueError(f"Expected node_type shape {(b_size, n_tis)}, got {tuple(nt_long.shape)}")
        # Enforce motor slot = 2 matching CUDA `pl_id = (j >= N_MID) ? 2 : node_type[b, j]`
        nt_eff = nt_long.clone()
        nt_eff[:, n_mid:] = V2_TYPE_MOT
        w1_node_pl = torch.gather(
            w1_pl_c, 1, nt_eff[:, :, None, None].expand(b_size, n_tis, V2_PLAST_HID_DIM, V2_PLAST_IN_DIM)
        ).contiguous()  # (B, N_tis, 4, 4)
        w2_node_pl = torch.gather(
            w2_pl_c, 1, nt_eff[:, :, None].expand(b_size, n_tis, V2_PLAST_HID_DIM)
        ).contiguous()  # (B, N_tis, 4)

    if state_bufs is None:
        W = W0.clone()
        e = torch.zeros((b_size, n_tis, V2_K_IN), dtype=torch.float32, device=dev)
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

    # Pre-unpack neighbor source indices and strict-Dale edge masks once
    nb_src = (nb_pk & 0xFFF).to(torch.long)            # (B, N_tis, 12)
    nb_src_flat = nb_src.reshape(b_size, n_tis * V2_K_IN)
    nb_src_mid_flat = nb_src[:, :n_mid, :].reshape(b_size, n_mid * V2_K_IN)
    nb_kind = (nb_pk >> 12) & 0x7

    is_inh = nb_kind == V2_TYPE_INHIB
    is_pos = ~is_inh  # Exc (0) or Sens/Mot (2)
    is_dale = (nb_kind == V2_TYPE_EXC) | is_inh
    sgn_r = torch.where(is_inh, -1.0, 1.0)            # (B, N_tis, 12) float32

    mot_only_mask: torch.Tensor | None = None
    if freeze_mid_plast:
        mot_only_mask = torch.zeros((1, n_tis, 1), dtype=torch.bool, device=dev)
        mot_only_mask[:, n_mid:, :] = True

    b_idx_ar = torch.arange(b_size, dtype=torch.long, device=dev)
    w_idx_b = b_idx_ar % b_unit
    d_ticks_i = eff_d_ticks.to(device=dev, dtype=torch.int32).clamp_min(1)
    max_d = int(d_ticks_i.max().item()) if b_size > 0 else 0
    inv_d_1 = (1.0 / d_ticks_i.to(torch.float32))[:, None]       # (B, 1)
    inv_d_3 = inv_d_1[:, :, None]                                # (B, 1, 1)

    decay_u = 1.0 - eff_lam_u                                    # (B, N_tis)
    decay_e = (1.0 - eff_lam_e)[:, :, None]                      # (B, N_tis, 1)
    lam_pre_col = eff_lam_pre[:, None]                           # (B, 1)
    om_lam_pre = 1.0 - lam_pre_col                               # (B, 1)

    zeros_obs = torch.zeros((b_size, V2_P_SENS), dtype=torch.float32, device=dev)
    ones_mot = torch.ones((b_size, V2_A_PORTS), dtype=torch.float32, device=dev)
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
    always_1_sum = 0.0
    always_1_ticks = 0
    active_pair_cnt = 0.0
    neg_neg_pair_cnt = 0.0
    ready_h_list: list[tuple[torch.Tensor, torch.Tensor]] = []

    need_rho = plastic or collect_live_diag or (record_ready_h and act_id == V2_ACT_LIF)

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

        rho_acc = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev) if need_rho else None
        if collect_live_diag:
            fire_acc_k = torch.zeros((b_size, n_mid), dtype=torch.float32, device=dev)
            sat_acc_k = torch.zeros((b_size, n_mid), dtype=torch.float32, device=dev)
            all_one_k = torch.ones((b_size, n_mid), dtype=torch.bool, device=dev)

        # 1) Microstep loop tau = 0 .. max_d - 1
        for tau in range(max_d):
            active = tau < d_ticks_i  # (B,)
            all_active = (max_d == 1) or bool(active.all().item())
            s_cur = obs_k if (tau == 0 or hold_input) else zeros_obs
            h_src = torch.cat([s_cur, h], dim=1)  # (B, N_src)

            if act_id == V2_ACT_LIF:
                p_s_new = om_lam_pre * p_src[:, :V2_P_SENS] + lam_pre_col * s_cur
                p_pre = torch.cat([p_s_new, p_src[:, V2_P_SENS:]], dim=1)
            else:
                p_s_new = None
                p_pre = h_src

            h_i = torch.gather(h_src, 1, nb_src_flat).view(b_size, n_tis, V2_K_IN)
            p_i = (
                torch.gather(p_pre, 1, nb_src_flat).view(b_size, n_tis, V2_K_IN)
                if act_id == V2_ACT_LIF
                else h_i
            )

            # Pure-subtractive forward drive (Exc/Sens/Mot positive, Inhib subtractive)
            wh = W * h_i
            z_drv_pos = torch.where(is_pos, wh, 0.0).sum(dim=-1)
            if abl_inhib:
                z_drv = z_drv_pos
            else:
                z_drv = z_drv_pos - torch.where(is_inh, wh, 0.0).sum(dim=-1)

            # Unified RC leaky integrator across ALL 3 activation platforms (zero a_act, zero *lam_u shrinkage)
            u_pre = decay_u * u + z_drv

            if act_id == V2_ACT_BITANH:
                u_next = u_pre
                h_next = torch.tanh(u_next)
                p_tis_next = h_next
                rho_step = h_next
            elif act_id == V2_ACT_POSTANH:
                u_next = u_pre
                tanh_u = torch.tanh(u_next)
                h_next = torch.where(u_next > 0.0, tanh_u, 0.0)
                p_tis_next = h_next
                rho_step = torch.cat([h_next[:, :n_mid], tanh_u[:, n_mid:]], dim=1)
            else:  # V2_ACT_LIF (2)
                u_pre_mid = u_pre[:, :n_mid]
                h_mid = (u_pre_mid > 1.0).to(torch.float32)
                u_mid = (1.0 - h_mid) * u_pre_mid
                p_mid = om_lam_pre * p_src[:, V2_P_SENS : V2_P_SENS + n_mid] + lam_pre_col * h_mid

                u_mot = u_pre[:, n_mid:]
                tanh_u_mot = torch.tanh(u_mot)
                h_mot = torch.where(u_mot > 0.0, tanh_u_mot, 0.0)
                p_mot = h_mot

                u_next = torch.cat([u_mid, u_mot], dim=1)
                h_next = torch.cat([h_mid, h_mot], dim=1)
                p_tis_next = torch.cat([p_mid, p_mot], dim=1)
                rho_step = torch.cat([h_mid, tanh_u_mot], dim=1)

            # Eligibility trace with Dale sign alignment `sgn_r` & tick-mean firing accumulator `rho_acc`
            if plastic:
                e_base = e * decay_e if tau == 0 else e
                psi_mid = h_next[:, :n_mid] if trace_id == V2_TRACE_STATE else (h_next[:, :n_mid] - h[:, :n_mid])
                psi = torch.cat([psi_mid, ones_mot], dim=1)
                psi_d = psi[:, :, None] * inv_d_3
                e_next = e_base + psi_d * (sgn_r * p_i)
            else:
                e_next = e

            # Mask-update u, h, e, p_src, rho_acc
            if all_active:
                u = u_next
                h = h_next
                e = e_next
                if need_rho:
                    assert rho_acc is not None
                    rho_acc = rho_step if tau == 0 else (rho_acc + rho_step)
                if act_id == V2_ACT_LIF:
                    assert p_s_new is not None
                    p_src = torch.cat([p_s_new, p_tis_next], dim=1)
                else:
                    p_src = torch.cat([p_src[:, :V2_P_SENS], p_tis_next], dim=1)
            else:
                a2 = active[:, None]
                a3 = active[:, None, None]
                u = torch.where(a2, u_next, u)
                h = torch.where(a2, h_next, h)
                e = torch.where(a3, e_next, e)
                if need_rho:
                    assert rho_acc is not None
                    rho_acc = torch.where(a2, (rho_step if tau == 0 else (rho_acc + rho_step)), rho_acc)
                p_tis_upd = torch.where(a2, p_tis_next, p_src[:, V2_P_SENS:])
                if act_id == V2_ACT_LIF:
                    assert p_s_new is not None
                    p_s_upd = torch.where(a2, p_s_new, p_src[:, :V2_P_SENS])
                    p_src = torch.cat([p_s_upd, p_tis_upd], dim=1)
                else:
                    p_src = torch.cat([p_src[:, :V2_P_SENS], p_tis_upd], dim=1)

            if collect_live_diag:
                assert ever_active_mid is not None
                h_mid_step = h_next[:, :n_mid]
                h_mid_abs_s = h_mid_step.abs()
                if all_active:
                    ever_active_mid = ever_active_mid | (h_mid_abs_s > 1e-4)
                    fire_acc_k = fire_acc_k + (h_mid_abs_s > 1e-3).to(torch.float32)
                    sat_acc_k = sat_acc_k + (h_mid_abs_s > 0.95).to(torch.float32)
                    all_one_k = all_one_k & (h_mid_step > 0.99)
                else:
                    a2_m = active[:, None]
                    ever_active_mid = ever_active_mid | (a2_m & (h_mid_abs_s > 1e-4))
                    fire_acc_k = fire_acc_k + torch.where(a2_m, (h_mid_abs_s > 1e-3).to(torch.float32), 0.0)
                    sat_acc_k = sat_acc_k + torch.where(a2_m, (h_mid_abs_s > 0.95).to(torch.float32), 0.0)
                    all_one_k = all_one_k & ((~a2_m) | (h_mid_step > 0.99))

        # Optional live-dynamics instrumentation at end of tick k
        if collect_live_diag:
            fire_sum += float((fire_acc_k * inv_d_1).mean().item())
            sat_sum += float((sat_acc_k * inv_d_1).mean().item())
            if k_len == 1 or k_loc > 0:
                always_1_sum += float(all_one_k.to(torch.float32).mean().item())
                always_1_ticks += 1
            h_mid_cur = h[:, :n_mid]
            h_mid_abs = h_mid_cur.abs()
            h_src_end = torch.cat([obs_k, h], dim=1)
            h_pre_mid = torch.gather(h_src_end, 1, nb_src_mid_flat).view(b_size, n_mid, V2_K_IN)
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
                if act_id == V2_ACT_LIF:
                    assert rho_acc is not None
                    rep_h = (rho_acc[:, :n_mid] * inv_d_1).detach().clone()
                else:
                    rep_h = h[:, :n_mid].detach().clone()
                ready_h_list.append((rdy_ph.detach().clone(), rep_h))

        # 2) End-of-tick unified ro4_direct readout + strict unique-max hard gate (dark room -> act = -1)
        u_m = u[:, n_mid : n_mid + V2_A_PORTS]  # (B, 4)
        u_max = u_m.amax(dim=-1, keepdim=True)
        tie_cnt = (u_m == u_max).sum(dim=-1)
        valid_act = torch.isfinite(u_m).all(dim=-1) & (u_m.abs().amax(dim=-1) > 0.0) & (tie_cnt == 1)
        act_raw = torch.argmax(u_m, dim=-1)
        act = torch.where(valid_act, act_raw, neg_one_act)
        one_hot = torch.nn.functional.one_hot(act.clamp_min(0), num_classes=V2_A_PORTS).to(torch.float32)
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

        # 4) Plasticity update: PLAST_HAND (settlement ticks only) vs PLAST_MLP (EVERY outer tick)
        if plastic:
            assert rho_acc is not None
            do_settle = rdy_k & valid_act
            has_settle = bool(do_settle.any().item())

            if has_settle:
                if shuf_full is not None:
                    sk_idx = k if int(shuf_full.shape[0]) == k_tot else k_loc
                    if int(shuf_full.shape[1]) == b_size:
                        r_eff = shuf_full[sk_idx]
                    else:
                        r_eff = shuf_full[sk_idx, b_idx_ar % int(shuf_full.shape[1])]
                else:
                    r_eff = r_true
                delta_raw = r_eff - r_bar  # Unbiased linear RPE
                delta = torch.where(do_settle, delta_raw, 0.0)
                r_bar = torch.where(do_settle, r_bar + eff_lam_r * delta_raw, r_bar)
            else:
                delta = None

            if plast_id == V2_PLAST_HAND:
                if has_settle:
                    assert delta is not None
                    l_mid = delta[:, None].expand(b_size, n_mid)
                    l_mot = delta[:, None] * d_m
                    l_tis = torch.cat([l_mid, l_mot], dim=1)  # (B, N_tis)

                    rho_bar = rho_acc * inv_d_1
                    rho_sq = rho_bar * rho_bar
                    decay = 1.0 - eff_lam_w * rho_sq
                    w_cand = (
                        decay[:, :, None] * W
                        + eff_eta_w[:, :, None] * torch.tanh(l_tis[:, :, None] * e)
                    )
                    w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)

                    up_mask = do_settle[:, None, None]
                    if freeze_mid_plast:
                        assert mot_only_mask is not None
                        up_mask = up_mask & mot_only_mask
                    W = torch.where(up_mask, w_cand, W)
            else:  # V2_PLAST_MLP (1): runs EVERY outer tick k when plastic (3 independent f_plast: Exc/Inhib/Motor)!
                assert w1_node_pl is not None and w2_node_pl is not None
                rho_bar = rho_acc * inv_d_1
                rho_sq = rho_bar * rho_bar

                # Zero-drift exact skip when e == 0.0 && rho_bar == 0.0 (and skip middle if freeze_mid_plast)
                active_edge = (e != 0.0) | (rho_bar[:, :, None] != 0.0)
                if freeze_mid_plast:
                    assert mot_only_mask is not None
                    active_edge = active_edge & mot_only_mask

                if bool(active_edge.any().item()):
                    x1 = e
                    x2 = e.abs() * W
                    x3 = rho_sq[:, :, None] * W
                    if has_settle:
                        assert delta is not None
                        l_mid = delta[:, None].expand(b_size, n_mid)
                        l_mot = delta[:, None] * d_m
                        l_tis = torch.cat([l_mid, l_mot], dim=1)
                        x0 = l_tis[:, :, None] * e
                        y_pl = torch.zeros_like(W)
                        for hi in range(V2_PLAST_HID_DIM):
                            pre_h = (
                                (w1_node_pl[:, :, hi, 0][:, :, None] * x0 + w1_node_pl[:, :, hi, 1][:, :, None] * x1)
                                + w1_node_pl[:, :, hi, 2][:, :, None] * x2
                            ) + w1_node_pl[:, :, hi, 3][:, :, None] * x3
                            y_pl = y_pl + w2_node_pl[:, :, hi][:, :, None] * torch.tanh(pre_h)
                    else:
                        # Non-settlement tick (L == 0.0): skip x0 branch identically to CUDA kernel
                        y_pl = torch.zeros_like(W)
                        for hi in range(V2_PLAST_HID_DIM):
                            pre_h = (
                                w1_node_pl[:, :, hi, 1][:, :, None] * x1
                                + w1_node_pl[:, :, hi, 2][:, :, None] * x2
                            ) + w1_node_pl[:, :, hi, 3][:, :, None] * x3
                            y_pl = y_pl + w2_node_pl[:, :, hi][:, :, None] * torch.tanh(pre_h)

                    w_cand = W + eff_eta_w[:, :, None] * torch.tanh(y_pl)
                    w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)
                    W = torch.where(active_edge, w_cand, W)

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
            "always_1_frac": round(always_1_sum / float(max(1, always_1_ticks)), 5),
            "sat_frac": round(sat_sum / float(max(1, k_len)), 5),
            "neg_neg_frac": round(neg_neg_pair_cnt / max(1.0, active_pair_cnt), 5),
            "dw_active_frac": round(float(((W - W0).abs() > 1e-4).to(torch.float32).mean().item()), 5),
        }
    if record_ready_h:
        out["ready_h_list"] = ready_h_list
    return out


def _suggest_v2_max_eval_b_fallback(device: torch.device, n_mid: int, gpu_profile: str = "auto") -> int:
    if device.type != "cuda":
        return 64
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    gp = str(gpu_profile).strip().lower()
    is_sm120 = (gp == "sm120") or (gp == "auto" and (int(props.major) >= 12 or int(props.multi_processor_count) >= 100))
    if is_sm120:
        return 3072 if int(n_mid) <= DEFAULT_N_MID else 1536
    return 768 if int(n_mid) <= DEFAULT_N_MID else 384


def suggest_v2_chunk_trials(
    max_d_ticks: int,
    *,
    gpu_profile: str = "auto",
    total_ticks: int = 7200,
    b_size: int = 64,
    n_mid: int = DEFAULT_N_MID,
    act_mode: int | str = V2_ACT_POSTANH,
    plast_mode: int | str = V2_PLAST_HAND,
) -> int:
    """Resolve WDDM TDR-safe chunk size, delegating cleanly to `celltype_v2_kernel` or fallback heuristic."""
    _, act_id = normalize_act_mode(act_mode)
    _, plast_id = normalize_plast_mode(plast_mode)
    k_v2 = _try_import_v2_kernel()
    if k_v2 is not None and hasattr(k_v2, "suggest_v2_chunk_trials"):
        fn = k_v2.suggest_v2_chunk_trials
        fid = id(fn)
        sig_p = _V2_CHUNK_SIG_CACHE.get(fid)
        if sig_p is None:
            sig_p = inspect.signature(fn).parameters
            _V2_CHUNK_SIG_CACHE[fid] = sig_p
        kw: dict[str, Any] = {
            "gpu_profile": gpu_profile,
            "total_ticks": total_ticks,
            "b_size": b_size,
            "n_mid": n_mid,
        }
        if "act_mode" in sig_p:
            kw["act_mode"] = int(act_id)
        if "plast_mode" in sig_p:
            kw["plast_mode"] = int(plast_id)
        return int(fn(max_d_ticks, **kw))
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


def run_v2_rollout(
    dev_bufs: dict[str, Any],
    stream: Any,
    *,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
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
    """Unified V2 rollout dispatcher: runs NVRTC CUDA kernel on CUDA when available, or pure-FP32 PyTorch reference."""
    eff_act_raw = dev_bufs.get("act_mode", V2_ACT_POSTANH) if act_mode is None else act_mode
    eff_trace_raw = dev_bufs.get("trace_mode", V2_TRACE_DIFF) if trace_mode is None else trace_mode
    eff_plast_raw = dev_bufs.get("plast_mode", V2_PLAST_HAND) if plast_mode is None else plast_mode
    _, eff_act_id = normalize_act_mode(eff_act_raw)
    _, eff_trace_id = normalize_trace_mode(eff_trace_raw)
    _, eff_plast_id = normalize_plast_mode(eff_plast_raw)

    im = str(getattr(stream, "input_mode", "pulse") if input_mode is None else input_mode).strip().lower()
    flags = pack_v2_ablate_flags(
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
        input_mode=im,
    )
    dev = dev_bufs["nb_pk"].device
    b_req = str(backend).strip().lower()
    use_cuda = False
    k_v2 = None
    if b_req in ("cuda", "nvrtc"):
        if dev.type != "cuda":
            raise RuntimeError(f"backend={backend!r} requested, but tensors are on {dev}")
        k_v2 = _try_import_v2_kernel()
        if k_v2 is None:
            raise ImportError("celltype_v2_kernel.py is not available for backend='cuda'")
        use_cuda = True
    elif b_req == "auto":
        if dev.type == "cuda":
            k_v2 = _try_import_v2_kernel()
            use_cuda = k_v2 is not None
    elif b_req not in ("torch", "pytorch", "cpu"):
        raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'cuda', or 'torch'")

    ks = int(k_start)
    tot_t = int(stream.total_ticks)
    ke = tot_t if k_end is None else int(k_end)
    sliced = (ks > 0) or (ke < tot_t)

    # Ensure packed `n_p4` exists even if a custom test constructed minimal unpacked `dev_bufs`
    n_p4 = dev_bufs.get("n_p4")
    if n_p4 is None:
        n_p4 = torch.stack(
            [dev_bufs["lam_u"], dev_bufs["eta_w"], dev_bufs["lam_e_tick"], dev_bufs["lam_w"]],
            dim=-1,
        ).contiguous()
    g_d_ticks = dev_bufs.get("g_d_ticks", dev_bufs.get("d_ticks"))
    g_lam_r = dev_bufs.get("g_lam_r", dev_bufs.get("lam_r"))
    g_lam_pre = dev_bufs.get("g_lam_pre", dev_bufs.get("lam_pre"))
    node_type = dev_bufs.get("node_type")
    if node_type is None and "cell_type_mid" in dev_bufs:
        ct_m = dev_bufs["cell_type_mid"].to(device=dev, dtype=torch.uint8)
        node_type = torch.cat(
            [ct_m, torch.full((int(ct_m.shape[0]), V2_A_PORTS), V2_TYPE_MOT, dtype=torch.uint8, device=dev)],
            dim=1,
        ).contiguous()
    w1_pl = dev_bufs.get("w1_pl")
    w2_pl = dev_bufs.get("w2_pl")

    if use_cuda and k_v2 is not None:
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
            prof_fn = getattr(k_v2, "v2_detect_gpu_profile", None)
            prof_str = prof_fn(gpu_profile) if prof_fn is not None else str(gpu_profile).strip().lower()
            if sys.platform != "win32" or prof_str == "sm120":
                eff_chunk = int(obs_u.shape[0])
            else:
                max_d = int(g_d_ticks.max().item())
                eff_chunk = suggest_v2_chunk_trials(
                    max_d,
                    gpu_profile=gpu_profile,
                    total_ticks=int(obs_u.shape[0]),
                    b_size=int(dev_bufs["b_size"]),
                    n_mid=int(dev_bufs["n_mid"]),
                    act_mode=eff_act_id,
                    plast_mode=eff_plast_id,
                )

        cuda_kwargs: dict[str, Any] = {
            "W0": dev_bufs["W0"],
            "nb_pk": dev_bufs["nb_pk"],
            "n_p4": n_p4,
            "g_d_ticks": g_d_ticks,
            "g_lam_r": g_lam_r,
            "g_lam_pre": g_lam_pre,
            "node_type": node_type,
            "w1_pl": w1_pl,
            "w2_pl": w2_pl,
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
            "plast_mode": int(eff_plast_id),
            "ablate_flags": int(flags),
            "shuffled_rewards": shuf_u.contiguous() if shuf_u is not None else None,
            "chunk_trials": eff_chunk,
            "gpu_profile": str(gpu_profile),
            "record_traces": bool(record_traces),
            "return_state": bool(return_state),
        }
        fn_cuda = k_v2.run_v2_rollout_cuda
        sig_entry = _V2_ROLLOUT_SIG_CACHE.get(id(fn_cuda))
        if sig_entry is None:
            sig_params = inspect.signature(fn_cuda).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            sig_entry = (sig_params, has_varkw)
            _V2_ROLLOUT_SIG_CACHE[id(fn_cuda)] = sig_entry
        else:
            sig_params, has_varkw = sig_entry
        if state_bufs is not None:
            if "state_bufs" in sig_params:
                cuda_kwargs["state_bufs"] = state_bufs
            else:
                raise TypeError("celltype_v2_kernel.run_v2_rollout_cuda does not accept state_bufs")
        if not has_varkw:
            cuda_kwargs = {k: v for k, v in cuda_kwargs.items() if k in sig_params}

        res = fn_cuda(**cuda_kwargs)
        res.setdefault("backend", "cuda")
        return res

    return run_v2_rollout_torch(
        nb_pk=dev_bufs["nb_pk"],
        W0=dev_bufs["W0"],
        n_p4=n_p4,
        g_d_ticks=g_d_ticks,
        g_lam_r=g_lam_r,
        g_lam_pre=g_lam_pre,
        node_type=node_type,
        w1_pl=w1_pl,
        w2_pl=w2_pl,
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
        plast_mode=int(eff_plast_id),
        ablate_flags=int(flags),
        shuffled_rewards=shuffled_rewards,
        k_start=ks,
        k_end=ke,
        record_traces=bool(record_traces),
        return_state=bool(return_state),
        state_bufs=state_bufs,
    )


# ---------------------------------------------------------------------------
# Built-in Structural Reachability, Live Diagnostics & LIF Gen-0 Survival
# ---------------------------------------------------------------------------

def _compute_v2_s2m_active_node_counts(
    *,
    nb_pk: torch.Tensor,          # (B_sub, N_tis, 12) int32 (CPU)
    cell_type_mid: torch.Tensor,  # (B_sub, n_mid) int32 (CPU)
    n_mid: int,
) -> tuple[list[int], int]:
    """Compute per-type active on-duty middle-neuron counts `[Exc, Inhib]` on valid `S -> M` paths."""
    b_sub = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    n_src = V2_P_SENS + n_tis
    nb_src = (nb_pk & 0xFFF).to(torch.long)

    b_ar = torch.arange(b_sub, dtype=torch.long)[:, None, None]
    reach_s = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_s[:, :V2_P_SENS] = True

    for _ in range(n_tis):
        src_r = reach_s[b_ar, nb_src]
        tis_new = reach_s[:, V2_P_SENS:] | src_r.any(dim=-1)
        if bool((tis_new == reach_s[:, V2_P_SENS:]).all().item()):
            break
        reach_s[:, V2_P_SENS:] = tis_new

    reach_m = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_m[:, V2_P_SENS + n_mid :] = True

    for _ in range(n_tis):
        recv_active = reach_s[:, V2_P_SENS:] & reach_m[:, V2_P_SENS:]
        edge_active = recv_active[:, :, None].expand(b_sub, n_tis, V2_K_IN)
        src_flat = nb_src.reshape(b_sub, -1)
        act_flat = edge_active.reshape(b_sub, -1).to(torch.int32)
        cnt_m = reach_m.to(torch.int32)
        cnt_m.scatter_add_(1, src_flat, act_flat)
        next_m = cnt_m > 0
        if bool((next_m == reach_m).all().item()):
            break
        reach_m = next_m

    active_mid = reach_s[:, V2_P_SENS : V2_P_SENS + n_mid] & reach_m[:, V2_P_SENS : V2_P_SENS + n_mid]
    counts_per_type = [
        int(round(float(((cell_type_mid == t) & active_mid).sum().item()) / float(max(1, b_sub))))
        for t in range(V2_N_TYPES)
    ]
    return counts_per_type, int(sum(counts_per_type))


def _slice_v2_dev_bufs(dev_bufs: dict[str, Any], b_take: int) -> dict[str, Any]:
    out: dict[str, Any] = dict(dev_bufs)
    out["b_size"] = int(b_take)
    for k in (
        "pos_src", "z_cell", "cell_type_mid", "cell_type_src", "node_type", "nb_pk", "W0",
        "n_p4", "w1_pl", "w2_pl", "g_d_ticks", "g_lam_r", "g_lam_pre",
        "lam_u", "eta_w", "lam_e_tick", "lam_w",
        "d_ticks", "lam_r", "lam_pre", "s_out_min_b",
    ):
        val = dev_bufs.get(k)
        if isinstance(val, torch.Tensor):
            out[k] = val[:b_take].contiguous()
    return out


@torch.no_grad()
def measure_v2_live_diagnostics(
    dev_bufs: dict[str, Any],
    *,
    stream: Any | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    input_mode: str | None = None,
    diag_ticks: int = 150,
    diag_b: int = 4,
) -> dict[str, Any]:
    """Compute V2 structural/reachability diagnostics plus live rollout dynamics (including `always_1_frac`)."""
    n_mid = int(dev_bufs["n_mid"])
    b_size = int(dev_bufs["b_size"])
    ct_mid = dev_bufs["cell_type_mid"].detach().cpu()
    nb_pk = dev_bufs["nb_pk"].detach().cpu()
    nb_kind = ((nb_pk >> 12) & 0x7).to(torch.long)
    nb_src_mid = (nb_pk[:, :n_mid, :] & 0xFFF).to(torch.long)

    tot_nodes = max(1, int(ct_mid.numel()))
    node_frac = [round(float((ct_mid == t).sum().item()) / float(tot_nodes), 5) for t in range(V2_N_TYPES)]

    tot_edges = max(1, int(nb_kind.numel()))
    edge_frac = [round(float((nb_kind == t).sum().item()) / float(tot_edges), 5) for t in range(V2_N_TYPES)]
    sens_mot_edge_frac = round(float((nb_kind == V2_EDGE_SENSMOT).sum().item()) / float(tot_edges), 5)

    in_ctx_zone = ((nb_src_mid >= 10) & (nb_src_mid < V2_P_SENS)).any(dim=-1)
    in_obs_zone = (nb_src_mid < 10).any(dim=-1)
    ctx_cnt = int(in_ctx_zone.sum().item())
    obs_cnt = int(in_obs_zone.sum().item())
    ctx_zone_types = [
        round(float(((ct_mid == t) & in_ctx_zone).sum().item()) / float(max(1, ctx_cnt)), 5)
        for t in range(V2_N_TYPES)
    ]
    obs_zone_types = [
        round(float(((ct_mid == t) & in_obs_zone).sum().item()) / float(max(1, obs_cnt)), 5)
        for t in range(V2_N_TYPES)
    ]

    reach_b = min(b_size, max(1, int(diag_b)))
    active_s2m_counts, s2m_total_active = _compute_v2_s2m_active_node_counts(
        nb_pk=nb_pk[:reach_b],
        cell_type_mid=ct_mid[:reach_b],
        n_mid=n_mid,
    )

    eff_act_raw = dev_bufs.get("act_mode", V2_ACT_POSTANH) if act_mode is None else act_mode
    eff_trace_raw = dev_bufs.get("trace_mode", V2_TRACE_DIFF) if trace_mode is None else trace_mode
    eff_plast_raw = dev_bufs.get("plast_mode", V2_PLAST_HAND) if plast_mode is None else plast_mode
    act_name, act_id = normalize_act_mode(eff_act_raw)
    trace_name, trace_id = normalize_trace_mode(eff_trace_raw)
    plast_name, plast_id = normalize_plast_mode(eff_plast_raw)

    stats: dict[str, Any] = {
        "n_mid": n_mid,
        "a_ports": V2_A_PORTS,
        "act_mode": act_name,
        "trace_mode": trace_name,
        "plast_mode": plast_name,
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
        sub = _slice_v2_dev_bufs(dev_bufs, b_take)
        im = str(getattr(stream, "input_mode", "pulse") if input_mode is None else input_mode).strip().lower()
        flags_base = pack_v2_ablate_flags(plastic=True, input_mode=im)
        flags_noctx = pack_v2_ablate_flags(plastic=True, omit_ctx=True, input_mode=im)

        r_base = run_v2_rollout_torch(
            nb_pk=sub["nb_pk"],
            W0=sub["W0"],
            n_p4=sub["n_p4"],
            g_d_ticks=sub["g_d_ticks"],
            g_lam_r=sub["g_lam_r"],
            g_lam_pre=sub["g_lam_pre"],
            node_type=sub.get("node_type"),
            w1_pl=sub.get("w1_pl"),
            w2_pl=sub.get("w2_pl"),
            obs_unit=stream.obs_unit,
            target_unit=stream.target_unit,
            ready_unit=stream.ready_unit,
            phase_unit=getattr(stream, "phase_unit", None),
            r_hit=float(stream.r_hit),
            r_miss=float(stream.r_miss),
            r_off=float(stream.r_off),
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            ablate_flags=flags_base,
            k_start=0,
            k_end=k_diag,
            record_traces=False,
            return_state=True,
            collect_live_diag=True,
            record_ready_h=True,
        )
        r_noctx = run_v2_rollout_torch(
            nb_pk=sub["nb_pk"],
            W0=sub["W0"],
            n_p4=sub["n_p4"],
            g_d_ticks=sub["g_d_ticks"],
            g_lam_r=sub["g_lam_r"],
            g_lam_pre=sub["g_lam_pre"],
            node_type=sub.get("node_type"),
            w1_pl=sub.get("w1_pl"),
            w2_pl=sub.get("w2_pl"),
            obs_unit=stream.obs_unit,
            target_unit=stream.target_unit,
            ready_unit=stream.ready_unit,
            phase_unit=getattr(stream, "phase_unit", None),
            r_hit=float(stream.r_hit),
            r_miss=float(stream.r_miss),
            r_off=float(stream.r_off),
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            ablate_flags=flags_noctx,
            k_start=0,
            k_end=k_diag,
            record_traces=False,
            return_state=True,
            collect_live_diag=False,
            record_ready_h=True,
        )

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
            h_b_end = r_base["p_src"][:, V2_P_SENS : V2_P_SENS + n_mid] if act_id == V2_ACT_LIF else r_base["h"][:, :n_mid]
            h_n_end = r_noctx["p_src"][:, V2_P_SENS : V2_P_SENS + n_mid] if act_id == V2_ACT_LIF else r_noctx["h"][:, :n_mid]
            num = torch.linalg.vector_norm(h_b_end - h_n_end, dim=-1)
            den = torch.linalg.vector_norm(h_b_end, dim=-1).clamp_min(1e-6)
            ctx_ready_rel_diff = round(float((num / den).mean().item()), 5)

        live_d = dict(r_base["live_diag"])
        live_d["ctx_ready_rel_diff"] = ctx_ready_rel_diff
        stats.update(live_d)
        stats["diag_ticks"] = k_diag
        stats["diag_b"] = b_take

    return stats


compute_v2_dev_and_live_diagnostics = measure_v2_live_diagnostics


@torch.no_grad()
def measure_v2_gen0_lif_survival(
    *,
    n_pop: int = 192,
    n_mid: int = DEFAULT_N_MID,
    world_tag: str = "ep3_a4",
    eval_ticks: int = 80,
    seed: int = 20261214,
    trace_mode: str | int = "diff",
    plast_mode: str | int = "hand",
    input_mode: str = "pulse",
    device: torch.device | str = "cuda",
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Check gen-0 wide-LHS LIF survival & Goldilocks rate (Stage-0 preflight probe for breaking V1's 88% dead cliff)."""
    enforce_pure_fp32()
    t0 = time.perf_counter()
    dev = torch.device(device)
    plast_name, _ = normalize_plast_mode(plast_mode)
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    lo, hi = make_wide_v2_bounds("lif", plast_mode=plast_name)
    pop = v9_ga.sample_wide_lhs(int(n_pop), lo, hi, rng=rng)

    k_eval = max(20, int(eval_ticks))
    era_len = max(30, (k_eval + 2) // 3)
    st = build_v10b_stream(
        world_tag,
        [5101],
        split="dev",
        era_len=era_len,
        port_mode="typed",
        a_ports=V2_A_PORTS,
        input_mode=input_mode,
        device=dev,
    )
    k_use = min(k_eval, int(st.total_ticks))

    dead_fracs: list[torch.Tensor] = []
    p_means: list[torch.Tensor] = []
    p_high_fracs: list[torch.Tensor] = []
    dw_active_list: list[torch.Tensor] = []

    chunk_b = 64 if dev.type == "cuda" else 16
    for s0 in range(0, int(n_pop), chunk_b):
        e0 = min(int(n_pop), s0 + chunk_b)
        sub_g = pop[s0:e0]
        b_seeds = [70_000 + int(seed) % 1000 + i for i in range(s0, e0)]
        db = develop_v2_batch(
            sub_g,
            birth_seeds=b_seeds,
            n_mid=int(n_mid),
            allowed_types=(0, 1),
            act_mode="lif",
            trace_mode=trace_mode,
            plast_mode=plast_name,
            device=dev,
        )
        res = run_v2_rollout(
            db,
            st,
            act_mode="lif",
            trace_mode=trace_mode,
            plast_mode=plast_name,
            plastic=True,
            input_mode=input_mode,
            k_start=0,
            k_end=k_use,
            record_traces=False,
            return_state=True,
            gpu_profile=gpu_profile,
            backend=backend,
        )
        df_b = (res["dead_cnt"] / res["act_cnt"].clamp_min(1.0)).detach().cpu()
        p_mid = res["p_src"][:, V2_P_SENS : V2_P_SENS + int(n_mid)].detach().cpu()
        dw_b = ((res["W"] - db["W0"]).abs().amax(dim=(1, 2)) > 1e-5).detach().cpu()

        dead_fracs.append(df_b)
        p_means.append(p_mid.mean(dim=-1))
        p_high_fracs.append((p_mid > 0.95).to(torch.float32).mean(dim=-1))
        dw_active_list.append(dw_b)

    dead_frac_all = torch.cat(dead_fracs, dim=0)
    p_mean_all = torch.cat(p_means, dim=0)
    p_high_all = torch.cat(p_high_fracs, dim=0)
    dw_act_all = torch.cat(dw_active_list, dim=0)

    motor_alive = dead_frac_all < 0.50
    any_motor_alive = dead_frac_all < 1.0
    dead_mask = ~motor_alive
    epileptic_mask = (p_high_all > 0.50) | (p_mean_all > 0.85)
    alive_mask = motor_alive
    goldilocks_mask = alive_mask & (~epileptic_mask)

    return {
        "n_pop": int(n_pop),
        "n_mid": int(n_mid),
        "plast_mode": plast_name,
        "eval_ticks": int(k_use),
        "alive_frac": round(float(alive_mask.to(torch.float32).mean().item()), 5),
        "dead_frac": round(float(dead_mask.to(torch.float32).mean().item()), 5),
        "epileptic_frac": round(float(epileptic_mask.to(torch.float32).mean().item()), 5),
        "goldilocks_frac": round(float(goldilocks_mask.to(torch.float32).mean().item()), 5),
        "motor_alive_frac": round(float(motor_alive.to(torch.float32).mean().item()), 5),
        "any_motor_alive_frac": round(float(any_motor_alive.to(torch.float32).mean().item()), 5),
        "plastic_active_frac": round(float(dw_act_all.to(torch.float32).mean().item()), 5),
        "mean_dead_motor_frac": round(float(dead_frac_all.mean().item()), 5),
        "mean_p_mid": round(float(p_mean_all.mean().item()), 5),
        "median_p_mid": round(float(torch.median(p_mean_all).item()), 5),
        "mean_always_1_proxy": round(float(p_high_all.mean().item()), 5),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, 9-Probe Blind Eval, Extra Exams & Meta4i-v3 Training
# ---------------------------------------------------------------------------

def eval_v2_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: V10BStream,
    score_mask: torch.Tensor,
    act_mode: str | int = "postanh",
    trace_mode: str | int = "diff",
    plast_mode: str | int | None = None,
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    sort_lpt: bool = True,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate 156D/216D V2 candidates in LPT-sorted waves by descending `d_ticks` (100% bit-equivalent to unsorted)."""
    enforce_pure_fp32()
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    g_dim = int(cand_vecs.shape[-1])
    if g_dim not in (V2_DIM_HAND, V2_DIM_MLP):
        raise ValueError(f"Expected 156D or 216D V2 genome, got shape {tuple(cand_vecs.shape)}")
    eff_plast = ("mlp" if g_dim == V2_DIM_MLP else "hand") if plast_mode is None else plast_mode
    _, act_id = normalize_act_mode(act_mode)
    _, plast_id = normalize_plast_mode(eff_plast)
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    g_f32 = cand_vecs.to(dtype=torch.float32)
    d_clamped = torch.exp(g_f32[:, 0].clamp(-2.0, math.log(float(MAX_D_TICKS))))
    d_cands = torch.round(d_clamped).clamp(1.0, float(MAX_D_TICKS)).to(torch.int32)
    fin_mask = torch.isfinite(g_f32).all(dim=-1)
    valid_mask = fin_mask & (d_cands <= int(max_d_ticks))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores

    if sort_lpt:
        order_local = torch.argsort(d_cands[valid_idx], descending=True, stable=True)
        sorted_idx = valid_idx[order_local]
    else:
        sorted_idx = valid_idx
    cand_sorted = g_f32[sorted_idx]
    d_sorted = d_cands[sorted_idx]

    w_per_cand = n_reps * n_dev
    k_v2_cap = _try_import_v2_kernel()
    if device.type == "cuda" and k_v2_cap is not None and hasattr(k_v2_cap, "suggest_v2_max_eval_b"):
        max_eval_b = int(
            k_v2_cap.suggest_v2_max_eval_b(
                gpu_profile=gpu_profile, n_dev=n_dev, n_reps=n_reps, n_mid=n_mid
            )
        )
    else:
        max_eval_b = _suggest_v2_max_eval_b_fallback(device, n_mid, gpu_profile=gpu_profile)
    max_cands_launch = max(1, max_eval_b // w_per_cand)
    ready_cnt_u = (stream_dev.ready_unit.bool() & score_mask[:, None].bool()).to(torch.float32).sum(dim=0).clamp_min(1.0)
    tot_ticks = int(stream_dev.total_ticks)

    raw_gpu_waves: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        ed = min(v_tot, st + max_cands_launch)
        c_sub = cand_sorted[st:ed]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, g_dim).reshape(b_tot, g_dim).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]

        wave_chunk = chunk_trials
        if wave_chunk is None and device.type == "cuda" and tot_ticks > 0 and b_tot > 0:
            max_d_wave = int(d_sorted[st].item()) if sort_lpt else int(d_sorted[st:ed].max().item())
            wave_chunk = suggest_v2_chunk_trials(
                max_d_wave,
                gpu_profile=gpu_profile,
                total_ticks=tot_ticks,
                b_size=b_tot,
                n_mid=n_mid,
                act_mode=act_id,
                plast_mode=plast_id,
            )

        dev_b = develop_v2_batch(
            batched_g,
            birth_seeds=b_seeds_flat,
            n_mid=n_mid,
            allowed_types=allowed_types,
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=eff_plast,
            device=device,
        )
        res = run_v2_rollout(
            dev_b,
            stream_dev,
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=eff_plast,
            plastic=True,
            input_mode=input_mode,
            score_mask=score_mask,
            record_traces=False,
            return_state=False,
            chunk_trials=wave_chunk,
            gpu_profile=gpu_profile,
            backend=backend,
        )
        raw_gpu_waves.append(
            (res["score_sum"].reshape(k_c, n_reps, n_dev) / ready_cnt_u[None, None, :])
            .reshape(k_c, w_per_cand)
            .detach()
        )
        del dev_b, res

    raw_all_cpu = torch.cat(raw_gpu_waves, dim=0).cpu().to(torch.float32)
    safe_all = torch.nan_to_num(raw_all_cpu, nan=-1e6, posinf=-1e6, neginf=-1e6)
    scores[sorted_idx] = safe_all.mean(dim=-1)
    return scores


def eval_v2_on_stream(
    *,
    genome: torch.Tensor,
    stream: V10BStream,
    act_mode: str | int = "postanh",
    trace_mode: str | int = "diff",
    plast_mode: str | int | None = None,
    allowed_types: tuple[int, ...] | list[int] = (0, 1),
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
    shuffled_rewards: torch.Tensor | None = None,
    input_mode: str | None = None,
    run_live_diag: bool = False,
    diag_ticks: int = 150,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a single 156D/216D V2 genome on a given world stream with any ablation flag combination."""
    dev = stream.device if device is None else torch.device(device)
    n_w = int(stream.b_unit)
    reps = int(eval_reps)
    b_tot = n_w * reps
    g_dim = int(genome.numel())
    eff_plast = ("mlp" if g_dim == V2_DIM_MLP else "hand") if plast_mode is None else plast_mode
    g_f32 = genome.to(device=dev, dtype=torch.float32).reshape(g_dim)
    g_bat = g_f32[None, :].expand(b_tot, g_dim).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(reps) for w in range(n_w)]

    dev_b = develop_v2_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=n_mid,
        allowed_types=allowed_types,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=eff_plast,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=dev,
    )
    res = run_v2_rollout(
        dev_b,
        stream,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=eff_plast,
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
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
    dev_stats = measure_v2_live_diagnostics(
        dev_b,
        stream=(stream if run_live_diag else None),
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=eff_plast,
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


def _resolve_v2_arm_cfg(
    *,
    arm: str | None,
    act_mode: str | int | None,
    trace_mode: str | int | None,
    plast_mode: str | int | None,
    port_mode: str | None,
    allowed_types: tuple[int, ...] | list[int] | None,
    genome_dim: int | None = None,
) -> tuple[str, int, str, int, str, int, str, tuple[int, ...]]:
    if arm is not None:
        act_a, tr_a, pl_a, pm_a, allow_a = parse_v2_arm(arm)
        eff_act_raw = act_a if act_mode is None else act_mode
        eff_tr_raw = tr_a if trace_mode is None else trace_mode
        eff_pl_raw = pl_a if plast_mode is None else plast_mode
        eff_pm = pm_a if port_mode is None else str(port_mode)
        eff_allow = allow_a if allowed_types is None else tuple(int(x) for x in allowed_types)
    else:
        eff_act_raw = "postanh" if act_mode is None else act_mode
        eff_tr_raw = "diff" if trace_mode is None else trace_mode
        if plast_mode is None:
            eff_pl_raw = "mlp" if genome_dim == V2_DIM_MLP else "hand"
        else:
            eff_pl_raw = plast_mode
        eff_pm = "typed" if port_mode is None else str(port_mode)
        eff_allow = (0, 1) if allowed_types is None else tuple(int(x) for x in allowed_types)
    act_name, act_id = normalize_act_mode(eff_act_raw)
    trace_name, trace_id = normalize_trace_mode(eff_tr_raw)
    plast_name, plast_id = normalize_plast_mode(eff_pl_raw)
    return act_name, act_id, trace_name, trace_id, plast_name, plast_id, eff_pm, eff_allow


def evaluate_v2_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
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
    """Full V2 blind evaluation (`1200/2400` dual horizons + 9 strictly paired causal ablations + live diagnostics)."""
    g_dim = int(genome.numel())
    act_name, act_id, trace_name, trace_id, plast_name, plast_id, eff_pm, eff_allow = _resolve_v2_arm_cfg(
        arm=arm,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        port_mode=port_mode,
        allowed_types=allowed_types,
        genome_dim=g_dim,
    )
    dev = torch.device(device)
    primary_m = "mix_exam_acc" if str(world_tag).strip().lower() == "ep3_a4" else "commit_acc"
    t0 = time.perf_counter()

    g = genome.to(dtype=torch.float32).detach().cpu().reshape(g_dim)
    out: dict[str, Any] = {
        "config": {
            "arm": arm,
            "act_mode": act_name,
            "act_mode_id": act_id,
            "trace_mode": trace_name,
            "trace_mode_id": trace_id,
            "plast_mode": plast_name,
            "plast_mode_id": plast_id,
            "genome_dim": g_dim,
            "readout": "ro4_direct",
            "port_mode": eff_pm,
            "allowed_types": list(eff_allow),
            "n_mid": int(n_mid),
            "a_ports": V2_A_PORTS,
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
            a_ports=V2_A_PORTS, input_mode=input_mode, device=dev,
        )
        e12 = eval_v2_on_stream(
            genome=g, stream=st_12, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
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
            a_ports=V2_A_PORTS, input_mode=input_mode, device=dev,
        )
        e24 = eval_v2_on_stream(
            genome=g, stream=st_24, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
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
            }
            abl_24: dict[str, Any] = {}
            base_24_abl = np.mean(np.asarray(e24["per_rep_world"][primary_m][:eff_ar], dtype=np.float64), axis=0)
            for aname, kw in abl_specs.items():
                er = eval_v2_on_stream(
                    genome=g, stream=st_24, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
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

            # 9th probe: tax_neg005 exact reward-shift invariance
            st_tax = build_v10b_stream(
                world_tag, eval_seeds, era_len=int(era_long), port_mode=eff_pm,
                a_ports=V2_A_PORTS, input_mode=input_mode, reward_offset=-0.05, device=dev,
            )
            e_tax = eval_v2_on_stream(
                genome=g, stream=st_tax, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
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
    live_keys = (
        "alive_frac", "firing_density", "always_1_frac", "sat_frac",
        "neg_neg_frac", "dw_active_frac", "ctx_ready_rel_diff",
    )
    out["live_diagnostics"] = {k: ds[k] for k in live_keys if k in ds}
    out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Top-3 Extra Exams (`mirror_a4`, `mirror_b4` Internal SNR, Brain Scaling)
# ---------------------------------------------------------------------------

def _measure_v2_mirror_b4_internal_snr(
    *,
    genome: torch.Tensor,
    stream: V10BStream,
    act_mode: str | int,
    trace_mode: str | int,
    plast_mode: str | int,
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
    g_dim = int(genome.numel())
    g_f32 = genome.to(device=device, dtype=torch.float32).reshape(g_dim)
    g_bat = g_f32[None, :].expand(n_w, g_dim).contiguous()
    b_seeds = [90_000 + w for w in range(n_w)]

    dev_b = develop_v2_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=int(n_mid),
        allowed_types=allowed_types,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        device=device,
    )
    out_full = run_v2_rollout(
        dev_b,
        stream,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        plastic=True,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
    )

    w_ref = stream.world_ref
    port_perm = w_ref.port_perm.to(device=device, dtype=torch.long)
    ports_tbl = w_ref._ports_tbl.to(device=device, dtype=torch.long)
    inv_perm = torch.argsort(port_perm, dim=1)
    active_phys = torch.gather(inv_perm, 1, ports_tbl[:, 2, :])
    sig_port_mask = torch.zeros((n_w, V2_P_SENS), dtype=torch.bool, device=device)
    sig_port_mask.scatter_(1, active_phys, True)

    nb_mid = dev_b["nb_pk"][:, :n_mid, :]
    src_idx = nb_mid & 0xFFF
    is_sens = src_idx < V2_P_SENS
    src_safe = src_idx.clamp(0, V2_P_SENS - 1).reshape(n_w, -1).to(torch.long)
    is_sig_edge = is_sens & sig_port_mask.gather(1, src_safe).reshape(n_w, n_mid, V2_K_IN)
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

    r_sig = run_v2_rollout(
        dev_adult, st_sig, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
        plastic=False, input_mode=input_mode, record_traces=False, return_state=True,
        chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend,
    )
    r_noi = run_v2_rollout(
        dev_adult, st_noi, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
        plastic=False, input_mode=input_mode, record_traces=False, return_state=True,
        chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend,
    )
    _, act_id = normalize_act_mode(act_mode)
    if act_id == V2_ACT_LIF:
        h_sig_e = float((r_sig["p_src"][:, V2_P_SENS : V2_P_SENS + n_mid] ** 2).mean().item())
        h_noi_e = float((r_noi["p_src"][:, V2_P_SENS : V2_P_SENS + n_mid] ** 2).mean().item())
    else:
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


def run_v2_extra_exams(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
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
    """Run V2 extended exams: `mirror_a4`, `mirror_b4` (with internal/u/weight/delta_w SNR), and `N in {384,768,1152}` scaling."""
    g_dim = int(genome.numel())
    act_name, _, trace_name, _, plast_name, _, eff_pm, eff_allow = _resolve_v2_arm_cfg(
        arm=arm,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        port_mode=port_mode,
        allowed_types=allowed_types,
        genome_dim=g_dim,
    )
    dev = torch.device(device)
    g = genome.to(dtype=torch.float32).detach().cpu().reshape(g_dim)
    t0 = time.perf_counter()

    # 1) mirror_a4 (single-episode blind exam)
    st_ma4 = build_v10b_stream(
        "mirror_a4", eval_seeds, era_len=int(era_len), port_mode=eff_pm,
        a_ports=V2_A_PORTS, input_mode=input_mode, device=dev,
    )
    e_ma4 = eval_v2_on_stream(
        genome=g, stream=st_ma4, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=int(eval_reps),
        input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        backend=backend, device=dev,
    )
    e_ma4_np = eval_v2_on_stream(
        genome=g, stream=st_ma4, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=min(2, int(eval_reps)),
        plastic=False, input_mode=input_mode, chunk_trials=chunk_trials,
        gpu_profile=gpu_profile, backend=backend, device=dev,
    )
    e_ma4_dk = eval_v2_on_stream(
        genome=g, stream=st_ma4, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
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
        "mirror_b4", eval_seeds, era_len=int(era_len), port_mode=eff_pm,
        a_ports=V2_A_PORTS, input_mode=input_mode, device=dev,
    )
    e_mb4 = eval_v2_on_stream(
        genome=g, stream=st_mb4, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=int(eval_reps),
        input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        backend=backend, device=dev,
    )
    e_mb4_np = eval_v2_on_stream(
        genome=g, stream=st_mb4, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
        allowed_types=eff_allow, n_mid=int(n_mid), eval_reps=min(2, int(eval_reps)),
        plastic=False, input_mode=input_mode, chunk_trials=chunk_trials,
        gpu_profile=gpu_profile, backend=backend, device=dev,
    )
    snr_info = _measure_v2_mirror_b4_internal_snr(
        genome=g, stream=st_mb4, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
        allowed_types=eff_allow, n_mid=int(n_mid), input_mode=input_mode,
        chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend, device=dev,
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
        world_tag, eval_seeds, era_len=int(era_len), port_mode=eff_pm,
        a_ports=V2_A_PORTS, input_mode=input_mode, device=dev,
    )
    primary_m = "mix_exam_acc" if str(world_tag).strip().lower() == "ep3_a4" else "commit_acc"
    scale_res: dict[str, Any] = {}
    base_768: float | None = None
    for nm in scale_mids:
        e_nm = eval_v2_on_stream(
            genome=g, stream=st_scale, act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name,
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
        "plast_mode": plast_name,
        "readout": "ro4_direct",
        "port_mode": eff_pm,
        "allowed_types": list(eff_allow),
        "mirror_a4": ma4_res,
        "mirror_b4": mb4_res,
        "brain_scaling": scale_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


eval_v2_extra_exams = run_v2_extra_exams


# ---------------------------------------------------------------------------
# Stage-0 Preflight Verification (`preflight_verify_v2`)
# ---------------------------------------------------------------------------

def _make_preflight_v2_genomes(
    n: int = 4,
    *,
    act_mode: str = "postanh",
    plast_mode: str = "hand",
    seed: int = 20261214,
) -> torch.Tensor:
    """Build deterministic healthy Exc/Inhib 156D/216D V2 genomes tuned to each mode's lively non-chaotic operating point."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    act_name, _ = normalize_act_mode(act_mode)
    plast_name, pid = normalize_plast_mode(plast_mode)
    lo, hi = make_wide_v2_bounds(act_name, plast_name)
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    g_base = init_v2_genome(act_name, plast_name)
    gs = g_base[None, :].repeat(n, 1)

    # Calibrated for unified RC forward `u_pre = (1 - lam_u)*u + z_drv` (zero `a_act`, zero `*lam_u` shrinkage)
    if act_name == "bitanh":
        sw_exc, lu_exc = 0.55, 0.5
    elif act_name == "postanh":
        sw_exc, lu_exc = 1.05, 0.5
    else:  # lif
        sw_exc, lu_exc = 3.20, -0.6

    gs[:, 0] = torch.tensor([math.log(float(6 + 2 * (i % 4))) for i in range(n)], dtype=torch.float32)
    gs[:, 1] = _logit(0.10)        # lam_r
    gs[:, 2] = 0.0                 # gamma_d = 1.0
    gs[:, 3] = _logit(0.35)        # lam_pre

    eta_base = 0.03 if pid == V2_PLAST_MLP else 0.14
    p5_exc = torch.tensor([math.log(sw_exc), lu_exc, math.log(eta_base), _logit(0.25), _logit(0.02)], dtype=torch.float32)
    p5_inh = torch.tensor([math.log(sw_exc * 0.45), lu_exc - 0.1, math.log(eta_base * 0.8), _logit(0.25), _logit(0.02)], dtype=torch.float32)
    p5_mot = torch.tensor([math.log(sw_exc * 0.85), 0.4, math.log(eta_base * 1.1), _logit(0.25), _logit(0.02)], dtype=torch.float32)

    gs[:, 4:9] = p5_exc[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)
    gs[:, 9:14] = p5_inh[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)
    gs[:, 14:19] = p5_mot[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)

    # Block 1: g_cell (4->6->3) covering spatial axes + xi, ~72% Exc / ~28% Inhib
    w1_c = torch.zeros((n, 6, 4), dtype=torch.float32)
    w1_c[:, 0, 0] = 1.8
    w1_c[:, 1, 1] = 1.8
    w1_c[:, 2, 2] = 1.8
    w1_c[:, 3, 3] = 1.6
    w1_c[:, 4, 0] = 1.2
    w1_c[:, 4, 3] = -1.2
    w1_c[:, 5, 1] = -1.2
    w1_c[:, 5, 2] = 1.2
    w2_c = torch.zeros((n, 3, 6), dtype=torch.float32)
    w2_c[:, 0, 0] = 1.3
    w2_c[:, 0, 3] = 1.1
    w2_c[:, 1, 1] = 1.3
    w2_c[:, 1, 4] = 1.0
    w2_c[:, 2, 2] = 1.3
    w2_c[:, 2, 5] = 1.0

    p = OFF_CELL
    gs[:, p : p + 24] = w1_c.reshape(n, 24)
    gs[:, p + 24 : p + 30] = 0.0
    gs[:, p + 30 : p + 48] = w2_c.reshape(n, 18)
    gs[:, p + 48 : p + 51] = 0.0
    gs[:, OFF_WNODE:OFF_WTYPE] = g_lhs[:, OFF_WNODE:OFF_WTYPE] * 0.15
    gs[:, OFF_WTYPE:OFF_BTYPE] = torch.tensor([1.5, 0.4, -0.3], dtype=torch.float32)[None, :].expand(n, 3)
    gs[:, OFF_BTYPE] = -0.65

    # Block 2: moderate single f_wire
    gs[:, OFF_WIRE:OFF_PLAST] = g_lhs[:, OFF_WIRE:OFF_PLAST] * 0.35

    # Blocks 3..5 (mlp only): 3 independent non-explosive f_plast subnets (Exc, Inhib, Motor)
    if pid == V2_PLAST_MLP:
        w1_base = torch.tensor(
            [
                [0.75,  0.15,  0.00,  0.00],
                [0.10,  0.55, -0.25,  0.00],
                [0.00,  0.00,  0.60, -0.45],
                [0.20, -0.15,  0.15,  0.65],
            ],
            dtype=torch.float32,
        )
        w2_base = torch.tensor([0.55, 0.25, -0.20, -0.30], dtype=torch.float32)
        for t_i in range(V2_N_PLAST_TYPES):
            off_t = OFF_PLAST + t_i * V2_PLAST_SUB_DIM
            gs[:, off_t : off_t + 16] = (
                w1_base.reshape(1, 16).expand(n, 16) + 0.12 * torch.randn((n, 16), generator=rng)
            )
            gs[:, off_t + 16 : off_t + V2_PLAST_SUB_DIM] = (
                w2_base[None, :].expand(n, 4) + 0.08 * torch.randn((n, 4), generator=rng)
            )
    return gs


def preflight_verify_v2(
    device: torch.device | str = "cuda",
    *,
    world_tag: str = "ep3_a4",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    check_cuda_parity: bool = True,
    n_mid: int = DEFAULT_N_MID,
    scale_mids: tuple[int, ...] = (384, 768, 1152),
    check_lif_gen0_survival: bool = True,
    lif_survival_pop: int = 192,
) -> dict[str, Any]:
    """Stage-0 hard gate preflight for Celltype Graph V2 Final (156D hand / 216D 3-type mlp, 12-arm matrix,
    unified RC forward, PLAST_MLP invariants, Dale Inhib negative-trace check, scaling, and gen=0 LIF survival).
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    props_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"\n=== PREFLIGHT CELLTYPE V2 FINAL (156D hand / 216D 3-type mlp | 12 arms | world={world_tag} | device={dev} [{props_name}]) ===", flush=True)
    report: dict[str, Any] = {"device": str(dev), "gpu_name": props_name}

    # 1) 156D hand & 216D mlp zero-degeneracy checks
    for pm_name in PLAST_MODE_NAMES:
        g_deg = make_zero_degen_v2_genome(plast_mode=pm_name)
        assert int(g_deg.numel()) == get_v2_dim(pm_name)
        d_full = develop_v2_batch(g_deg, birth_seeds=[42], n_mid=n_mid, plast_mode=pm_name, device=dev)
        d_euc = develop_v2_batch(g_deg, birth_seeds=[42], n_mid=n_mid, plast_mode=pm_name, euclid_topo=True, zero_birth_mu=True, device=dev)
        assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
        assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
        assert bool((d_full["cell_type_mid"] == V2_TYPE_EXC).all().item())
        assert d_full["s_to_m_shortcuts"] == 0 and d_full["s_out_min"] >= 1
        nb_kind_deg = (d_full["nb_pk"] >> 12) & 0x7
        assert float(d_full["W0"][nb_kind_deg == V2_TYPE_EXC].min().item()) >= 0.0
    print(f"  [1] 156D/216D zero-degeneracy & topology: s_to_m=0, s_out_min={d_full['s_out_min']}, pure_exc=True PASS", flush=True)

    # 2) All 12 (act x trace x plast) combinations: dark=0, Dale>=0, tax_neg005, dual_perm, chunk, CUDA parity & 0B spill
    rng = torch.Generator(device="cpu").manual_seed(20261214)
    k_p = 40
    st_base = build_v10b_stream(world_tag, [5101, 5102, 5103, 5104], era_len=60, port_mode="typed", a_ports=V2_A_PORTS, input_mode=input_mode, device=dev)
    st_tax = build_v10b_stream(world_tag, [5101, 5102, 5103, 5104], era_len=60, port_mode="typed", a_ports=V2_A_PORTS, input_mode=input_mode, reward_offset=-0.05, device=dev)
    k_v2 = _try_import_v2_kernel() if (check_cuda_parity and dev.type == "cuda") else None
    run_backend = "cuda" if k_v2 is not None else "torch"

    modes_report: dict[str, Any] = {}
    pp = torch.randperm(V2_P_SENS, generator=rng).to(dev)
    ap = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=dev)
    st_p = V10BStream(
        **{
            **st_base.__dict__,
            "obs_unit": st_base.obs_unit[:, :, pp].contiguous(),
            "target_unit": map_v2_target(st_base.target_unit, ap).contiguous(),
        }
    )

    for act_name in ACT_MODE_NAMES:
        _, act_id = normalize_act_mode(act_name)
        for trace_name in ("diff", "state"):
            _, trace_id = normalize_trace_mode(trace_name)
            for plast_name in PLAST_MODE_NAMES:
                _, plast_id = normalize_plast_mode(plast_name)
                mkey = f"{act_name}_{trace_name}_{plast_name}"
                g_mode = _make_preflight_v2_genomes(n=4, act_mode=act_name, plast_mode=plast_name, seed=20261214)
                db = develop_v2_batch(
                    g_mode, birth_seeds=[101, 102, 103, 104], n_mid=n_mid,
                    act_mode=act_name, trace_mode=trace_name, plast_mode=plast_name, device=dev,
                )
                nb_kind = (db["nb_pk"] >> 12) & 0x7
                is_dale = (nb_kind == V2_TYPE_EXC) | (nb_kind == V2_TYPE_INHIB)
                assert float(db["W0"][is_dale].min().item()) >= 0.0

                # 2a) Zero-dark self-ignition (strictly 0.0 including PLAST_MLP!)
                r_dk = run_v2_rollout(
                    db, st_base, k_end=k_p, plastic=True, omit_sensory=True,
                    record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
                )
                assert float(r_dk["h"].abs().max().item()) == 0.0
                assert float(r_dk["u"].abs().max().item()) == 0.0
                assert float(r_dk["p_src"].abs().max().item()) == 0.0
                assert float((r_dk["W"] - db["W0"]).abs().max().item()) == 0.0
                assert int(r_dk["rec_ht"].sum().item()) == 0

                # 2b) Normal rollout: strict Dale non-negativity + non-vacuous plasticity
                r_b0 = run_v2_rollout(
                    db, st_base, k_end=k_p, plastic=True,
                    record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
                )
                assert float(r_b0["W"][is_dale].min().item()) >= 0.0, f"Dale violation on {mkey}"
                dw_max = float((r_b0["W"] - db["W0"]).abs().max().item())
                assert dw_max > 0.0, f"Vacuous plasticity (dW==0) on {mkey}"

                # 2c) tax_neg005 exact shift invariance
                r_tx = run_v2_rollout(
                    db, st_tax, k_end=k_p, plastic=True,
                    record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
                )
                tax_hit_diff = int((r_b0["rec_ht"] ^ r_tx["rec_ht"]).sum().item())
                tax_w_diff = float((r_b0["W"] - r_tx["W"]).abs().max().item())
                assert tax_hit_diff == 0 and tax_w_diff < 1e-5, (mkey, tax_hit_diff, tax_w_diff)

                # 2d) Pure-FP32 dual_perm equivariance
                db_p, _ = permute_v2_state_and_params(db, port_perm=pp, action_perm=ap)
                r_dp2 = run_v2_rollout(
                    db_p, st_p, k_end=k_p, plastic=True,
                    record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend,
                )
                mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
                tis_p = torch.cat([mid_ar, n_mid + ap], dim=0)
                src_p = torch.cat([pp, V2_P_SENS + tis_p], dim=0)
                dp_hit = int((r_b0["rec_ht"] ^ r_dp2["rec_ht"]).sum().item())
                dp_h = float((r_b0["h"][:, tis_p] - r_dp2["h"]).abs().max().item())
                dp_w = float((r_b0["W"][:, tis_p, :] - r_dp2["W"]).abs().max().item())
                dp_p = float((r_b0["p_src"][:, src_p] - r_dp2["p_src"]).abs().max().item())
                assert dp_hit == 0 and dp_h < 1e-5 and dp_w < 1e-5 and dp_p < 1e-5, (mkey, dp_hit, dp_h, dp_w, dp_p)

                # 2e) Chunk boundary bit-exact parity via state_bufs
                sb = init_v2_state(db, r_off=float(st_base.r_off))
                k_half = k_p // 2
                run_v2_rollout(db, st_base, k_start=0, k_end=k_half, plastic=True, state_bufs=sb, backend="torch")
                run_v2_rollout(db, st_base, k_start=k_half, k_end=k_p, plastic=True, state_bufs=sb, backend="torch")
                r_pt = run_v2_rollout(
                    db, st_base, k_end=k_p, plastic=True, record_traces=True, return_state=True, backend="torch"
                )
                chk_w = float((sb["W"] - r_pt["W"]).abs().max().item())
                chk_p = float((sb["p_src"] - r_pt["p_src"]).abs().max().item())
                assert chk_w == 0.0 and chk_p == 0.0, (mkey, chk_w, chk_p)

                m_info: dict[str, Any] = {
                    "tax_w_diff": tax_w_diff,
                    "dp_hit": dp_hit,
                    "dp_h": dp_h,
                    "dp_w": dp_w,
                    "dp_p": dp_p,
                    "chunk_w_diff": chk_w,
                    "chunk_p_diff": chk_p,
                }
                if k_v2 is not None:
                    dhit = int((r_b0["rec_ht"] ^ r_pt["rec_ht"]).sum().item())
                    dh = float((r_b0["h"] - r_pt["h"]).abs().max().item())
                    dw = float((r_b0["W"] - r_pt["W"]).abs().max().item())
                    dp = float((r_b0["p_src"] - r_pt["p_src"]).abs().max().item())
                    probe_fn = getattr(k_v2, "probe_v2_kernel_attrs", None) or getattr(k_v2, "get_v2_kernel_attrs", None)
                    if probe_fn is not None:
                        p_sig = inspect.signature(probe_fn).parameters
                        p_kw: dict[str, Any] = dict(
                            n_mid=n_mid, act_mode=act_id, trace_mode=trace_id, plastic=True, device=dev
                        )
                        if "plast_mode" in p_sig:
                            p_kw["plast_mode"] = plast_id
                        attrs = probe_fn(**p_kw)
                        assert int(attrs["local_spill_bytes"]) == 0, (mkey, attrs)
                        m_info["kernel_attrs"] = attrs
                    assert dhit == 0 and dh < 2e-5 and dw < 2e-5 and dp < 2e-5, (mkey, dhit, dh, dw, dp)
                    m_info.update({"cuda_hit_diff": dhit, "cuda_h_diff": dh, "cuda_w_diff": dw, "cuda_p_diff": dp})

                modes_report[mkey] = m_info
                print(
                    f"  [2:{mkey}] dark=0, dale>=0, tax_w={tax_w_diff:.1e}, "
                    f"dual_perm(hit={dp_hit},h={dp_h:.1e},w={dp_w:.1e},p={dp_p:.1e}), chunk=0.0 PASS",
                    flush=True,
                )

    # 3) Explicit PLAST_MLP invariants: (a) non-reward tick update, (b) silent edge exact 0.0, (c) W2_pl==0 == no_plast
    g_mlp = _make_preflight_v2_genomes(n=1, act_mode="postanh", plast_mode="mlp", seed=20261214)
    db_mlp = develop_v2_batch(g_mlp, birth_seeds=[606], n_mid=min(n_mid, 192), act_mode="postanh", trace_mode="diff", plast_mode="mlp", device=dev)
    # 3a) Non-reward tick update (tick 0 of ep3_a4 is PHASE_CTX, ready_unit[0]==False -> L==0.0)
    assert not bool(st_base.ready_unit[0, 0].item())
    r_nonrew = run_v2_rollout(
        db_mlp, st_base, k_start=0, k_end=1, plastic=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend
    )
    nonrew_dw = float((r_nonrew["W"] - db_mlp["W0"]).abs().max().item())
    assert nonrew_dw > 0.0, "PLAST_MLP failed to update weights on non-reward tick!"
    assert float((r_nonrew["r_bar"] - float(st_base.r_off)).abs().max().item()) == 0.0, "r_bar changed on non-reward tick!"
    # 3b) Silent edge exact 0.0 (force node 0 incoming weights to 0 so u_0=0, h_0=0, rho_bar_0=0, e_{0,*}=0)
    db_sil = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in db_mlp.items()}
    db_sil["W0"] = db_mlp["W0"].clone()
    db_sil["W0"][:, 0, :] = 0.0
    # Point all 12 incoming edges of node 0 to node 0's own silent peers (or sensory port zeroed out):
    # Simply set obs on port 0..15 nonzero on tick 0, and rewire node 0's 12 inputs to node 0's dead copy (node 1 with W=0)
    db_sil["W0"][:, 1, :] = 0.0
    nb_sil = db_mlp["nb_pk"].clone()
    # Node 0 receives strictly from node 1 (Exc, src=16+1=17), node 1 receives strictly from node 0 (Exc, src=16+0=16) -> 2-node silent island!
    nb_sil[:, 0, :] = (V2_TYPE_EXC << 12) | (V2_P_SENS + 1)
    nb_sil[:, 1, :] = (V2_TYPE_EXC << 12) | (V2_P_SENS + 0)
    db_sil["nb_pk"] = nb_sil.contiguous()
    db_sil["W0"][:, 0, :] = 0.5  # Nonzero initial weight on silent edges!
    db_sil["W0"][:, 1, :] = 0.5
    r_sil = run_v2_rollout(
        db_sil, st_base, k_end=12, plastic=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend
    )
    silent_dw = float((r_sil["W"][:, :2, :] - db_sil["W0"][:, :2, :]).abs().max().item())
    active_dw = float((r_sil["W"][:, 2:, :] - db_sil["W0"][:, 2:, :]).abs().max().item())
    assert silent_dw == 0.0, f"PLAST_MLP drifted on silent edge (e==0 && rho_bar==0): {silent_dw}"
    assert active_dw > 0.0, "PLAST_MLP inactive on active edges in silent-island check!"
    # 3c) W2_pl == 0 across all 3 types -> exact degeneracy to no_plast
    g_w2z = g_mlp.clone()
    for t_i in range(V2_N_PLAST_TYPES):
        off_t = OFF_PLAST + t_i * V2_PLAST_SUB_DIM
        g_w2z[:, off_t + 16 : off_t + V2_PLAST_SUB_DIM] = 0.0
    db_w2z = develop_v2_batch(g_w2z, birth_seeds=[606], n_mid=min(n_mid, 192), act_mode="postanh", trace_mode="diff", plast_mode="mlp", device=dev)
    r_z_pl = run_v2_rollout(db_w2z, st_base, k_end=24, plastic=True, record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend)
    r_z_np = run_v2_rollout(db_w2z, st_base, k_end=24, plastic=False, record_traces=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend)
    w2z_dw = float((r_z_pl["W"] - r_z_np["W"]).abs().max().item())
    w2z_dh = float((r_z_pl["h"] - r_z_np["h"]).abs().max().item())
    w2z_hit = int((r_z_pl["rec_ht"] ^ r_z_np["rec_ht"]).sum().item())
    assert w2z_dw == 0.0 and w2z_dh == 0.0 and w2z_hit == 0, (w2z_dw, w2z_dh, w2z_hit)
    # 3d) 3-type f_plast strict independence (Exc / Inhib / Motor zero crosstalk on single tick)
    nt_mlp = db_mlp["node_type"][0]
    r_base_1 = run_v2_rollout(db_mlp, st_base, k_start=0, k_end=1, plastic=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend)
    for t_i in range(V2_N_PLAST_TYPES):
        g_pt = g_mlp.clone()
        off_t = OFF_PLAST + t_i * V2_PLAST_SUB_DIM
        g_pt[:, off_t + 16 : off_t + V2_PLAST_SUB_DIM] = -g_pt[:, off_t + 16 : off_t + V2_PLAST_SUB_DIM] - 0.5
        db_pt = develop_v2_batch(g_pt, birth_seeds=[606], n_mid=min(n_mid, 192), act_mode="postanh", trace_mode="diff", plast_mode="mlp", device=dev)
        r_pt_1 = run_v2_rollout(db_pt, st_base, k_start=0, k_end=1, plastic=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend)
        dw_t = (r_pt_1["W"][0] - r_base_1["W"][0]).abs()
        assert float(dw_t[nt_mlp == t_i].max().item()) > 0.0, f"Type {t_i} f_plast perturbation had zero effect"
        assert float(dw_t[nt_mlp != t_i].max().item()) == 0.0, f"Type {t_i} f_plast leaked into other neuron types!"
    print(f"  [3] PLAST_MLP invariants: nonrew_dW={nonrew_dw:.4f}, silent_dW=0.0, W2_pl==0 -> no_plast=0.0, 3-type_indep=0.0 PASS", flush=True)

    # 4) Explicit Dale Inhib negative eligibility trace sign verification
    g_sgn = _make_preflight_v2_genomes(n=1, act_mode="postanh", plast_mode="hand", seed=20261214)
    db_sgn = develop_v2_batch(g_sgn, birth_seeds=[505], n_mid=min(n_mid, 192), act_mode="postanh", trace_mode="state", plast_mode="hand", device=dev)
    r_sgn = run_v2_rollout(
        db_sgn, st_base, k_end=10, plastic=True, return_state=True, gpu_profile=gpu_profile, backend=run_backend
    )
    k_sgn = (db_sgn["nb_pk"] >> 12) & 0x7
    e_exc = r_sgn["e"][k_sgn == V2_TYPE_EXC]
    e_inh = r_sgn["e"][k_sgn == V2_TYPE_INHIB]
    assert float(e_exc.min().item()) >= -1e-7 and float(e_exc.max().item()) > 0.0
    assert float(e_inh.max().item()) <= 1e-7 and float(e_inh.min().item()) < 0.0
    print(f"  [4] Dale Inhib negative eligibility sign: e_exc_max={float(e_exc.max().item()):+.4f}, e_inh_min={float(e_inh.min().item()):+.4f} PASS", flush=True)

    # 5) Dynamic brain scaling smoke: n_mid in scale_mids (both hand and mlp)
    scale_report: dict[int, dict[str, Any]] = {}
    for nm_test in scale_mids:
        for pm_s in PLAST_MODE_NAMES:
            g_sc = _make_preflight_v2_genomes(n=2, act_mode="postanh", plast_mode=pm_s, seed=20261214)
            db_s = develop_v2_batch(g_sc, birth_seeds=[301, 302], n_mid=int(nm_test), act_mode="postanh", trace_mode="diff", plast_mode=pm_s, device=dev)
            r_s = run_v2_rollout(
                db_s, st_base, k_end=16, plastic=True, record_traces=True, return_state=True,
                gpu_profile=gpu_profile, backend=run_backend,
            )
            assert bool(torch.isfinite(r_s["h"]).all().item()) and bool(torch.isfinite(r_s["W"]).all().item())
        scale_report[int(nm_test)] = {"s_out_min": db_s["s_out_min"], "s_to_m": db_s["s_to_m_shortcuts"]}
    print(f"  [5] dynamic scaling n_mid={list(scale_mids)} (hand & mlp): all finite & structurally valid PASS", flush=True)

    # 6) Live + reachability diagnostics smoke across BiTanh / PosTanh / LIF (including always_1_frac)
    diag_report: dict[str, Any] = {}
    for act_name in ACT_MODE_NAMES:
        g_d = _make_preflight_v2_genomes(n=2, act_mode=act_name, plast_mode="mlp", seed=20261214)
        db_d = develop_v2_batch(g_d, birth_seeds=[201, 202], n_mid=min(n_mid, 384), act_mode=act_name, trace_mode="diff", plast_mode="mlp", device=dev)
        diag = measure_v2_live_diagnostics(db_d, stream=st_base, act_mode=act_name, trace_mode="diff", plast_mode="mlp", diag_ticks=30, diag_b=2)
        assert len(diag["active_s2m_node_counts"]) == V2_N_TYPES
        assert 0.0 <= float(diag["always_1_frac"]) <= 1.0
        if act_name in ("postanh", "lif"):
            assert float(diag["neg_neg_frac"]) == 0.0, (act_name, diag["neg_neg_frac"])
        diag_report[act_name] = {
            "s2m_total_active": diag["s2m_total_active"],
            "active_s2m_node_counts": diag["active_s2m_node_counts"],
            "alive_frac": diag["alive_frac"],
            "firing_density": diag["firing_density"],
            "always_1_frac": diag["always_1_frac"],
            "sat_frac": diag["sat_frac"],
            "neg_neg_frac": diag["neg_neg_frac"],
            "dw_active_frac": diag["dw_active_frac"],
            "ctx_ready_rel_diff": diag["ctx_ready_rel_diff"],
        }
    print("  [6] structural + live diagnostics (PosTanh/LIF neg_neg_frac==0.0, always_1_frac ready): PASS", flush=True)

    # 7) Gen-0 LIF survival & Goldilocks preflight check (confirm breaking V1's 88% birth-dead cliff)
    lif_surv: dict[str, Any] | None = None
    if check_lif_gen0_survival:
        lif_surv = measure_v2_gen0_lif_survival(
            n_pop=int(lif_survival_pop),
            n_mid=int(n_mid),
            world_tag=world_tag,
            eval_ticks=80,
            plast_mode="hand",
            input_mode=input_mode,
            device=dev,
            backend=run_backend,
            gpu_profile=gpu_profile,
        )
        print(
            f"  [7] gen=0 LIF survival (n={lif_surv['n_pop']}, N={lif_surv['n_mid']}): "
            f"alive={lif_surv['alive_frac']:.3f} goldilocks={lif_surv['goldilocks_frac']:.3f} "
            f"dead={lif_surv['dead_frac']:.3f} epileptic={lif_surv['epileptic_frac']:.3f} "
            f"plastic_act={lif_surv['plastic_active_frac']:.3f} ({lif_surv['wall_sec']:.2f}s) PASS",
            flush=True,
        )

    report["modes"] = modes_report
    report["plast_mlp_checks"] = {
        "non_reward_tick_dw": round(nonrew_dw, 6),
        "silent_edge_dw": silent_dw,
        "w2_zero_degen_dw": w2z_dw,
    }
    report["scale_smoke"] = scale_report
    report["live_diag_smoke"] = diag_report
    if lif_surv is not None:
        report["gen0_lif_survival"] = lif_surv
    return report


run_v2_preflight = preflight_verify_v2


# ---------------------------------------------------------------------------
# Meta4i-v3 Four-Island GA Training Driver (`evolve_v2_arm`)
# ---------------------------------------------------------------------------

def _adapt_v9_stream_to_v2(
    stream_dev: Any,
    *,
    world_tag: str,
    port_mode: str,
    input_mode: str,
    device: torch.device,
) -> V10BStream | None:
    """Bit-exact zero-rebuild adapter from `v9_ga.build_v9_stream` to `V10BStream` (avoids rebuilding `ThreeEpisodePulseJoint4World`)."""
    wtag = str(world_tag).strip().lower()
    if wtag not in ("ep3_a4", "mirror_a4"):
        return None
    if str(getattr(stream_dev, "world_tag", "")).strip().lower() != wtag:
        return None
    if float(getattr(stream_dev, "reward_offset", 0.0)) != 0.0:
        return None
    w_ref = getattr(stream_dev, "world_ref", None)
    if w_ref is None or not hasattr(w_ref, "port_perm") or not hasattr(w_ref, "_noise_stream"):
        return None

    pmode = str(port_mode).strip().lower()
    imode = str(input_mode).strip().lower()
    if imode == "hold":
        imode = "clamped"
    seeds_l = [int(s) for s in stream_dev.unit_seeds]
    tot_t = int(stream_dev.total_ticks)
    b_unit = len(seeds_l)

    if pmode == "full_perm":
        obs_dev = stream_dev.obs_unit.to(device).contiguous()
    elif wtag == "ep3_a4":
        inv_pp4 = torch.argsort(w_ref.port_perm.cpu(), dim=1)[:, :4]
        noise_cpu = w_ref._noise_stream
        unperm4 = (
            torch.gather(w_ref._obs_stream, 2, inv_pp4[None, :, :].expand(tot_t, b_unit, 4))
            - noise_cpu[:, :tot_t, :4].permute(1, 0, 2)
        )
        cue_t = 0.5 * (unperm4[:, :, 0] - unperm4[:, :, 1])
        dist_t = 0.5 * (unperm4[:, :, 2] - unperm4[:, :, 3])
        rdy_t = (w_ref._phase_stream == PHASE_READY).to(torch.float32)
        obs_cpu = v0._encode_typed_organ_zones(
            seeds=seeds_l,
            noise_s=noise_cpu,
            cue_t=cue_t,
            dist_t=dist_t,
            rdy_t=rdy_t,
            ctx_t=w_ref._ctx_sig_stream,
        )
        obs_dev = obs_cpu.to(device, non_blocking=(device.type == "cuda")).contiguous()
    else:  # mirror_a4 typed
        inv_pp4 = torch.argsort(w_ref.port_perm.cpu(), dim=1)[:, :4]
        noise_cpu = w_ref._noise_stream.cpu()
        unperm4 = (
            torch.gather(stream_dev.obs_unit.detach().cpu(), 2, inv_pp4[None, :, :].expand(tot_t, b_unit, 4))
            - noise_cpu[:, :tot_t, :4].permute(1, 0, 2)
        )
        cue_t = 0.5 * (unperm4[:, :, 0] - unperm4[:, :, 1])
        dist_t = 0.5 * (unperm4[:, :, 2] - unperm4[:, :, 3])
        rdy_t = stream_dev.ready_unit.detach().cpu().to(torch.float32)
        obs_cpu = v0._encode_typed_organ_zones(
            seeds=seeds_l,
            noise_s=noise_cpu,
            cue_t=cue_t,
            dist_t=dist_t,
            rdy_t=rdy_t,
            ctx_t=None,
        )
        obs_dev = obs_cpu.to(device, non_blocking=(device.type == "cuda")).contiguous()

    return V10BStream(
        world_tag=wtag,
        split=str(stream_dev.split),
        port_mode=pmode,
        a_ports=V2_A_PORTS,
        input_mode=imode,
        reward_offset=0.0,
        device=device,
        unit_seeds=seeds_l,
        b_unit=b_unit,
        world_ref=w_ref,
        cfg=stream_dev.cfg,
        port_dim=V2_P_SENS,
        action_dim=4,
        total_ticks=tot_t,
        r_hit=float(stream_dev.r_hit),
        r_miss=float(stream_dev.r_miss),
        r_off=float(stream_dev.r_off),
        obs_unit=obs_dev,
        target_unit=stream_dev.target_unit.to(device).contiguous(),
        ready_unit=stream_dev.ready_unit.to(device).contiguous(),
        phase_unit=stream_dev.phase_unit.to(device=device, dtype=torch.int8).contiguous(),
    )


def evolve_v2_arm(
    *,
    arm: str = "v2_lif_diff_hand",
    world_tag: str = "ep3_a4",
    train_seed: int = 0,
    evo_gens: int = V2_DEFAULT_EVO_GENS,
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
    """Evolve any of the 12 V2 arms (`156D hand` / `216D mlp`) with clean `meta4i_v3`
    (BLX-0.30 on Block 0, strict whole-block swap on Blocks 1 & 2 [+ Blocks 3..5 `f_plast` for `mlp`]).
    """
    enforce_pure_fp32()
    arm_key = str(arm).strip().lower()
    act_mode, trace_mode, plast_mode, port_mode, allowed_types = parse_v2_arm(arm_key)
    dev = torch.device(device)
    low, high = make_wide_v2_bounds(act_mode=act_mode, plast_mode=plast_mode)
    block_slices, core_blocks, whole_blocks = get_v2_blocks(plast_mode)

    eff_state_out = state_out
    if (not resume) and state_out is not None and state_out.is_file():
        state_out.unlink()

    v2_stream_cache: OrderedDict[tuple[tuple[int, ...], str, int], V10BStream] = OrderedDict()
    score_mask_cache: dict[int, torch.Tensor] = {}

    def _get_v2_stream(stream_dev: Any) -> V10BStream:
        s_key = (tuple(int(s) for s in stream_dev.unit_seeds), str(stream_dev.split), int(stream_dev.total_ticks))
        if s_key in v2_stream_cache:
            v2_stream_cache.move_to_end(s_key)
            return v2_stream_cache[s_key]
        st_b = _adapt_v9_stream_to_v2(
            stream_dev,
            world_tag=world_tag,
            port_mode=port_mode,
            input_mode=input_mode,
            device=dev,
        )
        if st_b is None:
            st_b = build_v10b_stream(
                world_tag,
                list(s_key[0]),
                era_len=max(1, s_key[2] // 3),
                port_mode=port_mode,
                a_ports=V2_A_PORTS,
                input_mode=input_mode,
                split=s_key[1],
                device=dev,
            )
        v2_stream_cache[s_key] = st_b
        while len(v2_stream_cache) > 4:
            v2_stream_cache.popitem(last=False)
        return st_b

    def _eval_batch(cand_x: torch.Tensor, stream_dev: Any, b_seeds: list[int], _gen_idx: int) -> torch.Tensor:
        st_b = _get_v2_stream(stream_dev)
        tot_t = int(st_b.total_ticks)
        if tot_t not in score_mask_cache:
            score_mask_cache[tot_t] = v9_ga.build_v9_score_mask(world_tag, tot_t, st_b.world_ref, device=dev)
        return eval_v2_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st_b,
            score_mask=score_mask_cache[tot_t],
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=plast_mode,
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
        dec_pop = decode_v2_genomes(pop_stack)
        unique_d = int(len(set(int(d) for d in dec_pop["d_ticks"].tolist())))
        db = decode_v2_genomes(rep_x)
        dev_rep = develop_v2_batch(
            rep_x, birth_seeds=[42], n_mid=n_mid, allowed_types=allowed_types,
            act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode, device=torch.device("cpu"),
        )
        dstats = measure_v2_live_diagnostics(dev_rep, stream=None)
        nf = dstats["node_frac"]
        ef = dstats["edge_frac"]
        s2m = dstats["active_s2m_node_counts"]
        fields: dict[str, Any] = {
            "unique_d": unique_d,
            "d_ticks": int(db["d_ticks"].item()),
            "lam_r": round(float(db["lam_r"].item()), 4),
            "gamma_d": round(float(db["gamma_d"].item()), 3),
            "lam_pre": round(float(db["lam_pre"].item()), 4),
            "exc_sigma_w0": round(float(db["type_sigma_w0"][V2_TYPE_EXC].item()), 4),
            "exc_lam_u": round(float(db["type_lam_u"][V2_TYPE_EXC].item()), 4),
            "exc_eta_w": round(float(db["type_eta_w"][V2_TYPE_EXC].item()), 5),
            "inh_sigma_w0": round(float(db["type_sigma_w0"][V2_TYPE_INHIB].item()), 4),
            "mot_eta_w": round(float(db["mot_eta_w"].item()), 5),
            "node_frac": nf,
            "edge_frac": ef,
            "active_s2m_node_counts": s2m,
            "s2m_total_active": dstats["s2m_total_active"],
            "ctx_zone_types": dstats["ctx_zone_types"],
            "obs_zone_types": dstats["obs_zone_types"],
        }
        pl_extra = ""
        if "W2_pl" in db:
            w2n = [round(float(torch.linalg.vector_norm(db["W2_pl"][ti]).item()), 2) for ti in range(V2_N_PLAST_TYPES)]
            fields["w2_pl_norms"] = w2n
            pl_extra = f" plN=[{w2n[0]:.2f},{w2n[1]:.2f},{w2n[2]:.2f}]"
        s = (
            f"uD={unique_d:2d} D={fields['d_ticks']:2d} swE={fields['exc_sigma_w0']:.2g} "
            f"luE={fields['exc_lam_u']:.2f} ewE={fields['exc_eta_w']:.2g} lp={fields['lam_pre']:.2f} "
            f"nf=[{nf[0]:.2f},{nf[1]:.2f}] s2m={s2m[0]}/{s2m[1]}{pl_extra}"
        )
        return fields, s

    ga_world_tag = "mirror_a4" if str(world_tag).strip().lower() == "mirror_b4" else str(world_tag).strip().lower()

    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_key,
        banner_title=f"V2 {arm_key.upper()} ({act_mode} | {trace_mode} | {plast_mode} | {port_mode} | N_mid={n_mid} | {world_tag})",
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
        block_slices=block_slices,
        core_block_indices=core_blocks,
        whole_block_indices=whole_blocks,
        force_mix=True,
        d_idx=0,
        device=dev,
        state_out=eff_state_out,
        log_every=int(log_every),
        val_dev_seeds=VAL_DEV_SEEDS,
        dynamic_dev_seeds_fn=dynamic_dev_seeds,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        canonicalize_fn=None,
        resume_meta={
            "v2_arm": arm_key,
            "act_mode": act_mode,
            "trace_mode": trace_mode,
            "plast_mode": plast_mode,
            "genome_dim": get_v2_dim(plast_mode),
            "port_mode": port_mode,
            "allowed_types": list(allowed_types),
            "n_mid": int(n_mid),
            "true_world_tag": str(world_tag),
        },
    )
    dec_sel = decode_v2_genomes(selected)
    dev_sel = develop_v2_batch(
        selected, birth_seeds=[42], n_mid=n_mid, allowed_types=allowed_types,
        act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode, device=torch.device("cpu"),
    )
    tlog["v2_arm"] = arm_key
    tlog["act_mode"] = act_mode
    tlog["trace_mode"] = trace_mode
    tlog["plast_mode"] = plast_mode
    tlog["genome_dim"] = get_v2_dim(plast_mode)
    tlog["port_mode"] = port_mode
    tlog["allowed_types"] = list(allowed_types)
    tlog["n_mid"] = int(n_mid)
    tlog["true_world_tag"] = str(world_tag)
    tlog["selected_d_ticks"] = int(dec_sel["d_ticks"].item())
    tlog["selected_dev_stats"] = measure_v2_live_diagnostics(dev_sel, stream=None)
    return selected, tlog


train_v2_arm = evolve_v2_arm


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
    parser = argparse.ArgumentParser(description="Celltype Graph V2 Final 156D/216D 12-Arm Strict-Dale Exc/Inhib Model & Meta4i-v3 GA.")
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "smoke", "train", "eval", "extra"])
    parser.add_argument("--arm", type=str, default="v2_lif_diff_hand", choices=list(ALL_V2_ARMS))
    parser.add_argument("--world", type=str, default="ep3_a4", choices=list(ALL_WORLDS))
    parser.add_argument("--input-mode", type=str, default="pulse", choices=list(ALL_INPUT_MODES))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=["auto", "sm89", "sm120"])
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "torch"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=V2_DEFAULT_EVO_GENS)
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
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v2_runs"))
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.backend != "torch") else "cpu")
    eff_chunk = int(args.chunk_trials) if int(args.chunk_trials) > 0 else None

    if args.mode == "preflight":
        preflight_verify_v2(
            device=device,
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            check_cuda_parity=(device.type == "cuda" and args.backend != "torch"),
            n_mid=args.n_mid,
        )
        print("Celltype Graph V2 preflight passed cleanly.", flush=True)
        return

    if args.mode == "smoke":
        smoke_gens = min(int(args.evo_gens), 4) if int(args.evo_gens) == V2_DEFAULT_EVO_GENS else int(args.evo_gens)
        smoke_pop = min(int(args.n_pop), 32) if int(args.n_pop) == 192 else int(args.n_pop)
        smoke_era = min(int(args.era_len), 180) if int(args.era_len) == 2400 else int(args.era_len)
        g_champ, _ = evolve_v2_arm(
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
        ev = evaluate_v2_full(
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
        g_champ, tlog = evolve_v2_arm(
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
        act_mode, trace_mode, plast_mode, port_mode, allowed_types = parse_v2_arm(args.arm)
        _save_atomic_pt(
            ckpt_p,
            {
                "arm": args.arm,
                "act_mode": act_mode,
                "trace_mode": trace_mode,
                "plast_mode": plast_mode,
                "genome_dim": get_v2_dim(plast_mode),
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
        print(f"Saved V2 checkpoint to {ckpt_p}", flush=True)
        if args.eval_after:
            ev = evaluate_v2_full(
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
            print(f"Saved V2 eval results to {out_j}", flush=True)
        return

    if args.mode == "eval":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ev = evaluate_v2_full(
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
        print(f"Saved V2 eval results to {out_j} (eval_wall={ev['eval_wall_sec']}s)", flush=True)
        return

    if args.mode == "extra":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ex = run_v2_extra_exams(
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
        print(f"Saved V2 extra exams to {out_j} (wall={ex['wall_sec']}s)", flush=True)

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
    brain_id="celltype_v2",
    display_name="Celltype V2 (156D/216D Dual-Type Plasticity Pulse)",
    family="celltype_graph",
    version_tag="v2",
    genome_dim=V2_DIM,
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=tuple(ALL_WORLDS) + ("mirror_b", "mirror_s", "mirror_s_long"),
    supports_bodies=("discrete",),
    supports_canonicalize=False,
    description="2-type E/I compact developmental brain (156D hand / 216D f_plast MLP) for pulse worlds.",
)


def _v2_entry_bounds(
    *, arm: str | None = None, act_mode: str | int | None = None, plast_mode: str | int | None = None, **_: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    act_arm, _, pl_arm, _, _ = parse_v2_arm(arm or "v2_lif_diff_hand")
    return make_wide_v2_bounds(
        act_mode=act_arm if act_mode is None else act_mode,
        plast_mode=pl_arm if plast_mode is None else plast_mode,
    )


def _v2_entry_init(
    *, arm: str | None = None, act_mode: str | int | None = None, plast_mode: str | int | None = None, **_: Any
) -> torch.Tensor:
    act_arm, _, pl_arm, _, _ = parse_v2_arm(arm or "v2_lif_diff_hand")
    return init_v2_genome(
        act_mode=act_arm if act_mode is None else act_mode,
        plast_mode=pl_arm if plast_mode is None else plast_mode,
    )


def _v2_entry_zero(
    base_g: torch.Tensor | None = None, *, arm: str | None = None, plast_mode: str | int | None = None, **_: Any
) -> torch.Tensor:
    _, _, pl_arm, _, _ = parse_v2_arm(arm or "v2_lif_diff_hand")
    return make_v2_zero_degenerate_genome(base_g, plast_mode=pl_arm if plast_mode is None else plast_mode)


def _v2_entry_decode(raw_g: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    return decode_v2_genome(raw_g)


def _v2_entry_develop(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
    **_: Any,
) -> dict[str, Any]:
    act_arm, tr_arm, pl_arm, _, types_arm = parse_v2_arm(arm or "v2_lif_diff_hand")
    return develop_v2_batch(
        genomes,
        birth_seeds=birth_seeds,
        n_mid=int(n_mid),
        allowed_types=types_arm if allowed_types is None else allowed_types,
        act_mode=act_arm if act_mode is None else act_mode,
        trace_mode=tr_arm if trace_mode is None else trace_mode,
        plast_mode=pl_arm if plast_mode is None else plast_mode,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=device,
        use_cuda_dev=bool(use_cuda_dev),
    )


def _v2_entry_eval(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    score_mask: torch.Tensor | None = None,
    arm: str | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    allowed_types: tuple[int, ...] | None = None,
    n_mid: int = DEFAULT_N_MID,
    max_d_ticks: int = MAX_D_TICKS,
    input_mode: str = "pulse",
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    sort_lpt: bool = True,
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = _resolve_dev(device)
    act_arm, tr_arm, pl_arm, port_mode, types_arm = parse_v2_arm(arm or "v2_lif_diff_hand")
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
    return eval_v2_candidates(
        cand_vecs=cand_vecs,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        stream_dev=st,
        score_mask=sm,
        act_mode=act_arm if act_mode is None else act_mode,
        trace_mode=tr_arm if trace_mode is None else trace_mode,
        plast_mode=pl_arm if plast_mode is None else plast_mode,
        allowed_types=eff_types,
        n_mid=int(n_mid),
        max_d_ticks=int(max_d_ticks),
        input_mode=str(input_mode),
        chunk_trials=chunk_trials,
        gpu_profile=str(gpu_profile),
        backend=str(backend),
        sort_lpt=bool(sort_lpt),
        device=dev,
    )


def _v2_entry_eval_full(*, genome: torch.Tensor, arm: str | None = None, **kwargs: Any) -> dict[str, Any]:
    return _call_supported(evaluate_v2_full, genome=genome, arm=arm or "v2_lif_diff_hand", **kwargs)


def _v2_entry_train(
    *,
    arm: str = "v2_lif_diff_hand",
    world_tag: str = "ep3_a4",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = V2_DEFAULT_EVO_GENS,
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
        return evolve_v2_arm(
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
    act_mode, trace_mode, plast_mode, port_mode, allowed_types = parse_v2_arm(arm)
    dev = torch.device(device)
    low, high = make_wide_v2_bounds(act_mode=act_mode, plast_mode=plast_mode)
    eval_op = _make_pulse_op_eval(
        world_tag=eff_world,
        n_dev=int(n_dev),
        era_len=int(era_len),
        build_stream_fn=build_v10b_stream,
        stream_kwargs={"port_mode": port_mode, "a_ports": 4, "input_mode": str(input_mode)},
        eval_fn=lambda cand_x, st, sm, b_seeds: eval_v2_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sm,
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=plast_mode,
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
        canonicalize_fn=None,
        state_out=eff_state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


BRAIN_ENTRY = _EvoBrainEntry(
    spec=BRAIN_SPEC,
    make_bounds=_v2_entry_bounds,
    init_genome=_v2_entry_init,
    decode_genome=_v2_entry_decode,
    develop_batch=_v2_entry_develop,
    eval_candidates=_v2_entry_eval,
    evaluate_full=_v2_entry_eval_full,
    canonicalize_fn=None,
    train_arm=_v2_entry_train,
    make_zero_degenerate_genome=_v2_entry_zero,
    arm_specs=V2_ARM_SPECS,
    default_arm="v2_lif_diff_hand",
    extra={
        "version_code": "v2",
        "legacy_name": "celltype_v2_model",
        "genome_dim_by_plast": {"hand": V2_DIM, "mlp": V2_DIM_MLP},
    },
)

BRAIN_ENTRIES: tuple[_EvoBrainEntry, ...] = (BRAIN_ENTRY,)


def get_brain_entries() -> tuple[_EvoBrainEntry, ...]:
    """Return `BrainEntry` descriptors provided by `celltype_v2`."""
    return BRAIN_ENTRIES


if __name__ == "__main__":
    main()
