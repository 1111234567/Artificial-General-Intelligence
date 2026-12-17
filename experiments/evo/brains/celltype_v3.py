"""Celltype Graph V3 (06-celltype-graph): True-Tick (`D_b == 1`) Continuous PondWorld,
150D Hand / 210D Shared-Base + 2-Type Residual Free-`f_plast` Strict-Dale Developmental Genome,
100% Privilege-Free Unified Tissue (`N_tis = N_mid + 4`, zero `mot5`, zero `p_j = 2`),
24-Arm Matrix (`2 Bodies x 3 Activations x 2 Traces x 2 Plasticity`), Pure-FP32 Reference Engine,
10 Paired Causal Ablations, Live/Ecological/Convergence Diagnostics & Meta4i-v3 Driver.

Architecture Summary (locked against `docs/experiments/06-celltype-graph/celltype-graph-v3.md`):
  - Unified pure-subtractive RC forward across ALL `N_tis = N_mid + 4` neurons (zero `j >= N_mid` branch):
      `z_drv = sum_{kind in {0, 2}} W*h - sum_{kind == 1} W*h`
      `u_pre = (1 - lam_u) * u + z_drv`
      - `BiTanh (0)`:  `u = u_pre; h = tanh(u); p = h`                           -> muscle `m_k in (-1, 1)`
      - `PosTanh (1)`: `u = u_pre; h = (u > 0) ? tanh(u) : 0; p = h`             -> muscle `m_k in [0, 1)`
      - `LIF (2)`:     `h = (u_pre > 1.0) ? 1.0 : 0.0; u = (1 - h)*u_pre;`
                       `p = (1 - lam_pre)*p_prev + lam_pre*h`                     -> spike twitch `m_k in {0, 1}`
  - 100% privilege-free right-wall motor neurons:
      All `N_tis` nodes share `g_cell -> z_j -> c_j in {0:Exc, 1:Inhib}`, `type5[c_j] + W_node z_j`,
      the same `act_mode`, the same eligibility trace `e(t) = (1 - lam_e)*e(t-1) + psi * (sgn * p_in)`,
      the same scalar RPE `L_j(t) == delta(t)` (with `r_bar(0) = r_plast(0)` for exact `tax_neg005` invariance),
      and the same 2-type `f_plast` (`p_j = c_j in {0, 1}`). All `M->I / M->M` edges obey source Dale `>= 0`;
      only sensory ports `0..15` carry signed `edge_kind = 2 (Sens)`.
  - Exact 150D / 210D modular genomes (zero clamping for `gen > 0`, `meta4i_v3(d_idx=None)`):
      - Block 0 [0:13]    (13D, BLX-0.30): `logit_lam_r [0], log_gamma_d [1], logit_lam_pre [2]`,
                                           `type5[0] Exc [3:8], type5[1] Inhib [8:13]`
                                           (`[log_sw0, logit_lam_u, log_eta_w, logit_lam_e, logit_lam_w]`).
      - Block 1 [13:83]   (70D, whole-block): `g_cell (4->6->3, 51D) + W_node (5x3, 15D) + w_type (3D) + b_type (1D)`.
      - Block 2 [83:150]  (67D, whole-block): single `f_wire (10->5->2)`.
      - Block 3 [150:210] (60D, whole-block, `mlp` only):
          `f_plast_base (20D, [-1.5, 1.5]) + d_f_plast_exc (20D, [-0.15, 0.15]) + d_f_plast_inhib (20D, [-0.15, 0.15])`,
          combined pre-rollout into `w1_pl [B, 2, 4, 4]` and `w2_pl [B, 2, 4]`.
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
from typing import Any, NamedTuple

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

from experiments.evo.worlds import pond_v3 as v3_pond  # noqa: E402
from experiments.continual_benchmark import stats as cstats  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402

# ---------------------------------------------------------------------------
# Re-exported Seed Splits, Pure-FP32 Enforcement & PondWorld Types
# ---------------------------------------------------------------------------

PondBatch = v3_pond.PondBatch
PondWorld = v3_pond.PondWorld
run_meta4i_v3 = v9_ga.run_meta4i_v3

EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(5201, 5221))
VAL_DEV_SEEDS: tuple[int, ...] = tuple(range(10000, 10020))
dynamic_dev_seeds = v9_ga.v7.dynamic_dev_seeds


def enforce_pure_fp32() -> None:
    """Disable TF32 globally across PyTorch CUDA matmul & cuDNN for strict IEEE-754 FP32 parity."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


# ---------------------------------------------------------------------------
# Locked V3 Architecture Constants, 150D / 210D Layout & 24-Arm Matrix
# ---------------------------------------------------------------------------

V3_DIM_HAND: int = 150
V3_DIM_MLP: int = 210
V3_DIM: int = V3_DIM_HAND

V3_K_IN: int = 12
V3_K_CAND: int = 32
V3_P_SENS: int = 16
V3_A_PORTS: int = 4
V3_N_TYPES: int = 2
V3_N_PLAST_TYPES: int = 2        # 0=Exc, 1=Inhib ONLY (zero Motor third branch)
V3_NODE_PARAM_DIM: int = 5       # [log_sw0, logit_lam_u, log_eta_w, logit_lam_e, logit_lam_w]

V3_TYPE_EXC: int = 0
V3_TYPE_INHIB: int = 1
V3_EDGE_SENS: int = 2            # Signed real edges ONLY for external sensory ports 0..15
V3_TYPE_NAMES: tuple[str, ...] = ("Exc", "Inhib")

V3_BODY_JELLY: int = int(getattr(v3_pond, "V3_BODY_JELLY", 0))
V3_BODY_FISH: int = int(getattr(v3_pond, "V3_BODY_FISH", 1))
BODY_JELLY: int = V3_BODY_JELLY
BODY_FISH: int = V3_BODY_FISH
BODY_MODE_NAMES: tuple[str, ...] = ("jelly", "fish")
BODY_MODE_MAP: dict[str, int] = {"jelly": V3_BODY_JELLY, "fish": V3_BODY_FISH}

V3_ACT_BITANH: int = 0
V3_ACT_POSTANH: int = 1
V3_ACT_LIF: int = 2
ACT_BITANH: int = V3_ACT_BITANH
ACT_POSTANH: int = V3_ACT_POSTANH
ACT_LIF: int = V3_ACT_LIF
ACT_MODE_NAMES: tuple[str, ...] = ("bitanh", "postanh", "lif")
ACT_MODE_MAP: dict[str, int] = {
    "bitanh": V3_ACT_BITANH,
    "postanh": V3_ACT_POSTANH,
    "lif": V3_ACT_LIF,
}

V3_TRACE_STATE: int = 0
V3_TRACE_DIFF: int = 1
TRACE_STATE: int = V3_TRACE_STATE
TRACE_DIFF: int = V3_TRACE_DIFF
TRACE_MODE_NAMES: tuple[str, ...] = ("state", "diff")
TRACE_MODE_MAP: dict[str, int] = {"state": V3_TRACE_STATE, "diff": V3_TRACE_DIFF}

V3_PLAST_HAND: int = 0
V3_PLAST_MLP: int = 1
PLAST_HAND: int = V3_PLAST_HAND
PLAST_MLP: int = V3_PLAST_MLP
PLAST_MODE_NAMES: tuple[str, ...] = ("hand", "mlp")
PLAST_MODE_MAP: dict[str, int] = {"hand": V3_PLAST_HAND, "mlp": V3_PLAST_MLP}

# Locked modular genome block definitions (150D hand: 3 blocks; 210D mlp: 4 blocks)
V3_HAND_BLOCKS: tuple[slice, ...] = (
    slice(0, 13),     # Block 0 (13D): globals (3D) + type5[Exc, Inhib] (10D) -> BLX-0.30
    slice(13, 83),    # Block 1 (70D): g_cell (51D) + W_node (15D) + w_type (3D) + b_type (1D) -> whole-block
    slice(83, 150),   # Block 2 (67D): single f_wire (10->5->2) -> whole-block
)
V3_HAND_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2)
V3_HAND_WHOLE_BLOCKS: tuple[int, ...] = (1, 2)

V3_MLP_BLOCKS: tuple[slice, ...] = (
    slice(0, 13),     # Block 0 (13D): BLX-0.30
    slice(13, 83),    # Block 1 (70D): g_cell + W_node + w_type/b_type -> whole-block
    slice(83, 150),   # Block 2 (67D): single f_wire -> whole-block
    slice(150, 210),  # Block 3 (60D): f_plast_base (20D) + d_exc (20D) + d_inhib (20D) -> single whole-block
)
V3_MLP_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2, 3)
V3_MLP_WHOLE_BLOCKS: tuple[int, ...] = (1, 2, 3)

# Default aliases
V3_BLOCKS: tuple[slice, ...] = V3_HAND_BLOCKS
V3_CORE_BLOCKS: tuple[int, ...] = V3_HAND_CORE_BLOCKS
V3_WHOLE_BLOCKS: tuple[int, ...] = V3_HAND_WHOLE_BLOCKS

P_DIM: int = V3_P_SENS
A_PORTS: int = V3_A_PORTS
K_IN: int = V3_K_IN
K_CAND: int = V3_K_CAND
N_CELL_TYPES: int = V3_N_TYPES
DEFAULT_N_MID: int = 768
V3_DEFAULT_EVO_GENS: int = 1280
V3_T_TOTAL: int = int(getattr(v3_pond, "V3_T_TOTAL", 7200))
V3_SEASON_LEN: int = int(getattr(v3_pond, "V3_SEASON_LEN", 2400))
V3_FOG_PERIOD: int = int(getattr(v3_pond, "V3_FOG_PERIOD", 120))

TYPE_EXC: int = V3_TYPE_EXC
TYPE_INHIB: int = V3_TYPE_INHIB
EDGE_KIND_SENS: int = V3_EDGE_SENS

# Subnet dimensions & exact 150D / 210D genome offsets
V3_CELL_IN_DIM: int = 4     # [2x-1, 2y-1, 2z-1, xi]
V3_CELL_HID_DIM: int = 6
V3_Z_DIM: int = 3
V3_CELL_MLP_DIM: int = V3_CELL_HID_DIM * V3_CELL_IN_DIM + V3_CELL_HID_DIM + V3_Z_DIM * V3_CELL_HID_DIM + V3_Z_DIM  # 51
V3_W_NODE_DIM: int = V3_NODE_PARAM_DIM * V3_Z_DIM  # 15
V3_W_TYPE_DIM: int = V3_Z_DIM + 1  # 4 (w_type[3] + b_type[1])

V3_WIRE_IN_DIM: int = 2 * V3_Z_DIM + 4  # 10 ([z_i(3), z_j(3), u_{i->j}(3), d_tilde(1)])
V3_WIRE_HID_DIM: int = 5
V3_WIRE_OUT_DIM: int = 2  # (delta_a, delta_mu)
V3_WIRE_DIM: int = V3_WIRE_HID_DIM * V3_WIRE_IN_DIM + V3_WIRE_HID_DIM + V3_WIRE_OUT_DIM * V3_WIRE_HID_DIM + V3_WIRE_OUT_DIM  # 67

V3_PLAST_IN_DIM: int = 4    # [delta*e, e, |e|*W, rho^2*W]
V3_PLAST_HID_DIM: int = 4
V3_PLAST_SUB_DIM: int = V3_PLAST_HID_DIM * V3_PLAST_IN_DIM + V3_PLAST_HID_DIM  # 20
V3_PLAST_DIM: int = 3 * V3_PLAST_SUB_DIM  # 60 (base + d_exc + d_inhib)

OFF_BASE: int = 0
OFF_CELL: int = 13
OFF_WNODE: int = 64
OFF_WTYPE: int = 79
OFF_BTYPE: int = 82
OFF_WIRE: int = 83
OFF_PLAST: int = 150
OFF_PLAST_BASE: int = 150
OFF_PLAST_DEXC: int = 170
OFF_PLAST_DINHIB: int = 190

assert OFF_CELL == OFF_BASE + 13
assert OFF_WNODE == OFF_CELL + V3_CELL_MLP_DIM
assert OFF_WTYPE == OFF_WNODE + V3_W_NODE_DIM
assert OFF_BTYPE == OFF_WTYPE + V3_Z_DIM
assert OFF_WIRE == OFF_BTYPE + 1
assert OFF_PLAST == OFF_WIRE + V3_WIRE_DIM
assert OFF_PLAST_BASE == OFF_PLAST
assert OFF_PLAST_DEXC == OFF_PLAST + V3_PLAST_SUB_DIM
assert OFF_PLAST_DINHIB == OFF_PLAST + 2 * V3_PLAST_SUB_DIM
assert V3_DIM_HAND == OFF_PLAST
assert V3_DIM_MLP == OFF_PLAST + V3_PLAST_DIM

# 10 locked strictly paired causal ablations
V3_ABLATIONS: tuple[str, ...] = (
    "no_plast",
    "shuf_rew",
    "omit_sens",
    "omit_ctx",
    "no_fog",
    "zero_h_fog",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
    "tax_neg005",
)


class V3ArmSpec(NamedTuple):
    """Canonical specification for a Celltype Graph V3 arm."""

    body_mode: str
    act_mode: str
    trace_mode: str
    plast_mode: str


# Full 24-arm symmetric matrix (2 bodies x 3 activations x 2 traces x 2 plasticity modes)
# Order strictly follows `celltype-graph-v3.md` Section 5.1 (#1..#24).
V3_ARM_SPECS: dict[str, V3ArmSpec] = {
    # Jelly Hand (1..6, 150D)
    "v3_jelly_bitanh_diff_hand": V3ArmSpec("jelly", "bitanh", "diff", "hand"),
    "v3_jelly_bitanh_state_hand": V3ArmSpec("jelly", "bitanh", "state", "hand"),
    "v3_jelly_postanh_diff_hand": V3ArmSpec("jelly", "postanh", "diff", "hand"),
    "v3_jelly_postanh_state_hand": V3ArmSpec("jelly", "postanh", "state", "hand"),
    "v3_jelly_lif_diff_hand": V3ArmSpec("jelly", "lif", "diff", "hand"),
    "v3_jelly_lif_state_hand": V3ArmSpec("jelly", "lif", "state", "hand"),
    # Jelly MLP (7..12, 210D)
    "v3_jelly_bitanh_diff_mlp": V3ArmSpec("jelly", "bitanh", "diff", "mlp"),
    "v3_jelly_bitanh_state_mlp": V3ArmSpec("jelly", "bitanh", "state", "mlp"),
    "v3_jelly_postanh_diff_mlp": V3ArmSpec("jelly", "postanh", "diff", "mlp"),
    "v3_jelly_postanh_state_mlp": V3ArmSpec("jelly", "postanh", "state", "mlp"),
    "v3_jelly_lif_diff_mlp": V3ArmSpec("jelly", "lif", "diff", "mlp"),
    "v3_jelly_lif_state_mlp": V3ArmSpec("jelly", "lif", "state", "mlp"),
    # Fish Hand (13..18, 150D)
    "v3_fish_bitanh_diff_hand": V3ArmSpec("fish", "bitanh", "diff", "hand"),
    "v3_fish_bitanh_state_hand": V3ArmSpec("fish", "bitanh", "state", "hand"),
    "v3_fish_postanh_diff_hand": V3ArmSpec("fish", "postanh", "diff", "hand"),
    "v3_fish_postanh_state_hand": V3ArmSpec("fish", "postanh", "state", "hand"),
    "v3_fish_lif_diff_hand": V3ArmSpec("fish", "lif", "diff", "hand"),
    "v3_fish_lif_state_hand": V3ArmSpec("fish", "lif", "state", "hand"),
    # Fish MLP (19..24, 210D)
    "v3_fish_bitanh_diff_mlp": V3ArmSpec("fish", "bitanh", "diff", "mlp"),
    "v3_fish_bitanh_state_mlp": V3ArmSpec("fish", "bitanh", "state", "mlp"),
    "v3_fish_postanh_diff_mlp": V3ArmSpec("fish", "postanh", "diff", "mlp"),
    "v3_fish_postanh_state_mlp": V3ArmSpec("fish", "postanh", "state", "mlp"),
    "v3_fish_lif_diff_mlp": V3ArmSpec("fish", "lif", "diff", "mlp"),
    "v3_fish_lif_state_mlp": V3ArmSpec("fish", "lif", "state", "mlp"),
}

ALL_V3_ARMS: tuple[str, ...] = tuple(V3_ARM_SPECS.keys())
V3_JELLY_ARMS: tuple[str, ...] = tuple(a for a, sp in V3_ARM_SPECS.items() if sp.body_mode == "jelly")
V3_FISH_ARMS: tuple[str, ...] = tuple(a for a, sp in V3_ARM_SPECS.items() if sp.body_mode == "fish")
V3_HAND_ARMS: tuple[str, ...] = tuple(a for a, sp in V3_ARM_SPECS.items() if sp.plast_mode == "hand")
V3_MLP_ARMS: tuple[str, ...] = tuple(a for a, sp in V3_ARM_SPECS.items() if sp.plast_mode == "mlp")
assert len(ALL_V3_ARMS) == 24

_V3_SEED_CACHE: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V3_SEED_CACHE: int = 512
_V3_DEV_TPL_CACHE: OrderedDict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V3_DEV_TPL_CACHE: int = 512
_V3_WALL_COORDS_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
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
# Arm, Mode & Dimension Normalization Helpers
# ---------------------------------------------------------------------------

def parse_v3_arm(name: str) -> V3ArmSpec:
    """Parse standard 24-arm V3 name into `V3ArmSpec(body_mode, act_mode, trace_mode, plast_mode)`."""
    key = str(name).strip().lower()
    if key not in V3_ARM_SPECS:
        raise ValueError(f"Unknown V3 arm {name!r}; expected one of {ALL_V3_ARMS}")
    return V3_ARM_SPECS[key]


def normalize_body_mode(body_mode: str | int) -> tuple[str, int]:
    """Normalize body mode into `(body_name, body_id)` in `{0:jelly, 1:fish}`."""
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode not in (V3_BODY_JELLY, V3_BODY_FISH):
            raise ValueError(f"Unknown body_mode={body_mode}; expected 0 (jelly) or 1 (fish)")
        return BODY_MODE_NAMES[body_mode], int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in BODY_MODE_MAP:
        raise ValueError(f"Unknown body_mode={body_mode!r}; expected one of {BODY_MODE_NAMES}")
    return key, BODY_MODE_MAP[key]


def normalize_act_mode(act_mode: str | int) -> tuple[str, int]:
    """Normalize activation mode into `(act_mode_name, act_mode_id)` in `{0:bitanh, 1:postanh, 2:lif}`."""
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode not in (V3_ACT_BITANH, V3_ACT_POSTANH, V3_ACT_LIF):
            raise ValueError(f"Unknown act_mode={act_mode}; expected 0, 1, or 2")
        return ACT_MODE_NAMES[act_mode], int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MODE_MAP:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected one of {ACT_MODE_NAMES}")
    return key, ACT_MODE_MAP[key]


def normalize_trace_mode(trace_mode: str | int) -> tuple[str, int]:
    """Normalize eligibility trace mode into `(trace_mode_name, trace_mode_id)` in `{0:state, 1:diff}`."""
    if isinstance(trace_mode, int) and not isinstance(trace_mode, bool):
        if trace_mode not in (V3_TRACE_STATE, V3_TRACE_DIFF):
            raise ValueError(f"Unknown trace_mode={trace_mode}; expected 0 or 1")
        return TRACE_MODE_NAMES[trace_mode], int(trace_mode)
    key = str(trace_mode).strip().lower()
    if key not in TRACE_MODE_MAP:
        raise ValueError(f"Unknown trace_mode={trace_mode!r}; expected one of {TRACE_MODE_NAMES}")
    return key, TRACE_MODE_MAP[key]


def normalize_plast_mode(plast_mode: str | int) -> tuple[str, int]:
    """Normalize plasticity mode into `(plast_mode_name, plast_mode_id)` in `{0:hand, 1:mlp}`."""
    if isinstance(plast_mode, int) and not isinstance(plast_mode, bool):
        if plast_mode not in (V3_PLAST_HAND, V3_PLAST_MLP):
            raise ValueError(f"Unknown plast_mode={plast_mode}; expected 0 or 1")
        return PLAST_MODE_NAMES[plast_mode], int(plast_mode)
    key = str(plast_mode).strip().lower()
    if key not in PLAST_MODE_MAP:
        raise ValueError(f"Unknown plast_mode={plast_mode!r}; expected one of {PLAST_MODE_NAMES}")
    return key, PLAST_MODE_MAP[key]


def get_v3_dim(plast_mode: str | int = "hand") -> int:
    """Return locked V3 genome dimension (`150` for `hand`, `210` for `mlp`)."""
    _, pid = normalize_plast_mode(plast_mode)
    return V3_DIM_MLP if pid == V3_PLAST_MLP else V3_DIM_HAND


def get_v3_blocks(plast_mode: str | int = "hand") -> tuple[tuple[slice, ...], tuple[int, ...], tuple[int, ...]]:
    """Return `(block_slices, core_block_indices, whole_block_indices)` for `hand` (3 blocks) or `mlp` (4 blocks)."""
    _, pid = normalize_plast_mode(plast_mode)
    if pid == V3_PLAST_MLP:
        return V3_MLP_BLOCKS, V3_MLP_CORE_BLOCKS, V3_MLP_WHOLE_BLOCKS
    return V3_HAND_BLOCKS, V3_HAND_CORE_BLOCKS, V3_HAND_WHOLE_BLOCKS


def _logit(p: float) -> float:
    pc = min(0.999999, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


# ---------------------------------------------------------------------------
# 150D / 210D Genome Initialization, Bounds, Zero-Degeneracy & Decoding
# ---------------------------------------------------------------------------

def init_v3_genome(act_mode: str | int = "bitanh", plast_mode: str | int = "hand") -> torch.Tensor:
    """Neutral 150D (`hand`) or 210D (`mlp`) V3 genome with uniform 2-type `type5` and zero subnet tails."""
    act_name, _ = normalize_act_mode(act_mode)
    dim = get_v3_dim(plast_mode)
    g = torch.zeros((dim,), dtype=torch.float32)

    # Block 0 [0:13]: logit_lam_r [0], log_gamma_d [1], logit_lam_pre [2], type5[Exc, Inhib] [3:13]
    g[0] = _logit(0.05)           # lam_r = 0.05
    g[1] = 0.0                    # gamma_d = 1.0
    g[2] = _logit(0.35)           # lam_pre = 0.35

    sw0_init = 2.2 if act_name == "lif" else 0.75
    lam_u_logit_init = -0.5 if act_name == "lif" else 0.0
    base5 = torch.tensor(
        [
            math.log(sw0_init),   # log_sw0
            lam_u_logit_init,     # logit_lam_u
            math.log(0.02),       # log_eta_w
            _logit(0.15),         # logit_lam_e
            _logit(0.005),        # logit_lam_w
        ],
        dtype=torch.float32,
    )
    g[3:8] = base5                # type5[0] = Exc
    g[8:13] = base5               # type5[1] = Inhib

    # Block 1 [13:83]: g_cell=0, W_node=0, w_type=0, b_type=-0.8 (pure Exc baseline across all N_tis)
    g[OFF_BTYPE] = -0.8
    # Block 2 [83:150]: single f_wire = 0.0
    # Block 3 [150:210] (`mlp` only): f_plast_base + d_exc + d_inhib = 0.0
    return g


def make_zero_degen_v3_genome(
    base_g: torch.Tensor | None = None,
    *,
    plast_mode: str | int = "hand",
) -> torch.Tensor:
    """Build exact zero-degenerate 150D/210D genome:
    - Topology: `W2_cell = b2_cell = W_node = w_type = W2_a = W2_mu = b2_wire = 0`, `b_type = -1.0` ->
      degenerates bit-for-bit to pure Euclidean 12-NN, zero birth mu, homogeneous Exc across ALL `N_tis`.
    - Plasticity (`210D mlp`): `W2_base = dW2_exc = dW2_inhib = 0` -> exact `W2_pl == 0` -> bit-exact `no_plast`.
    """
    if base_g is None:
        g = init_v3_genome(plast_mode=plast_mode)
    else:
        g = base_g.to(dtype=torch.float32).clone()
        dim_in = int(g.numel())
        if dim_in not in (V3_DIM_HAND, V3_DIM_MLP):
            raise ValueError(f"Expected 150D or 210D V3 genome, got shape {tuple(g.shape)}")
        g = g.reshape(dim_in)

    g[1] = 0.0                                      # gamma_d = 1.0 > 0
    g[OFF_CELL + 30 : OFF_WNODE] = 0.0              # W2_cell [43:61] + b2_cell [61:64]
    g[OFF_WNODE:OFF_WTYPE] = 0.0                    # W_node [64:79]
    g[OFF_WTYPE:OFF_BTYPE] = 0.0                    # w_type [79:82]
    g[OFF_BTYPE] = -1.0                             # b_type [82] -> 100% Exc across all N_tis
    g[OFF_WIRE + 55 : OFF_PLAST] = 0.0              # W2_a [138:143], W2_mu [143:148], b2_wire [148:150]
    if int(g.numel()) == V3_DIM_MLP:
        g[OFF_PLAST_BASE + 16 : OFF_PLAST_BASE + 20] = 0.0
        g[OFF_PLAST_DEXC + 16 : OFF_PLAST_DEXC + 20] = 0.0
        g[OFF_PLAST_DINHIB + 16 : OFF_PLAST_DINHIB + 20] = 0.0
    return g


make_v3_zero_degenerate_genome = make_zero_degen_v3_genome


def make_shared_only_v3_genome(g_210: torch.Tensor) -> torch.Tensor:
    """Zero the 2-type residuals (`[170:210]`) of a 210D genome so `Exc` and `Inhib` share identical `f_plast_base`."""
    g = g_210.to(dtype=torch.float32).clone()
    if int(g.shape[-1]) != V3_DIM_MLP:
        raise ValueError(f"Expected 210D mlp genome, got shape {tuple(g.shape)}")
    g[..., OFF_PLAST_DEXC:V3_DIM_MLP] = 0.0
    return g


def make_wide_v3_bounds(
    act_mode: str | int = "bitanh",
    plast_mode: str | int = "hand",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wide multi-scale `gen = 0` LHS scatter bounds for 150D (`hand`) or 210D (`mlp`) V3 genomes
    (strictly zero clamping for `gen > 0` with `meta4i_v3(..., d_idx=None)`).

    Matches `celltype-graph-v3.md` Section 4.1 verbatim:
      - `BiTanh / PosTanh`: `log_sw0 in [-2.0, 1.5]`, `logit_lam_u in [-3.0, 3.0]`.
      - `LIF` (unified across all `N_tis`, zero motor override): `log_sw0 in [-0.5, 2.2]`, `logit_lam_u in [-2.5, 1.5]`.
      - `mlp` Block 3 `[150:210]`: `f_plast_base in [-1.5, 1.5]`, `d_f_plast_{exc,inhib} in [-0.15, 0.15]`.
    """
    act_name, _ = normalize_act_mode(act_mode)
    _, pid = normalize_plast_mode(plast_mode)
    dim = V3_DIM_MLP if pid == V3_PLAST_MLP else V3_DIM_HAND
    low = torch.zeros((dim,), dtype=torch.float32)
    high = torch.zeros((dim,), dtype=torch.float32)

    # Block 0 [0:13]
    low[0], high[0] = -6.0, 0.0        # logit_lam_r (tau_r in [2, 400] true ticks; d_idx=None)
    low[1], high[1] = -1.0, 1.5        # log_gamma_d
    low[2], high[2] = -2.5, 2.5        # logit_lam_pre

    # 5D order: [log_sw0, logit_lam_u, log_eta_w, logit_lam_e, logit_lam_w]
    if act_name == "lif":
        p5_lo = torch.tensor([-0.5, -2.5, -7.0, -5.0, -9.0], dtype=torch.float32)
        p5_hi = torch.tensor([ 2.2,  1.5,  0.5,  2.0,  0.0], dtype=torch.float32)
    else:
        p5_lo = torch.tensor([-2.0, -3.0, -7.0, -5.0, -9.0], dtype=torch.float32)
        p5_hi = torch.tensor([ 1.5,  3.0,  0.5,  2.0,  0.0], dtype=torch.float32)

    low[3:8], high[3:8] = p5_lo, p5_hi      # type5[0] Exc
    low[8:13], high[8:13] = p5_lo, p5_hi    # type5[1] Inhib (100% identical bounds)

    # Block 1 [13:83]: g_cell (4->6->3) + W_node (5x3) + w_type (3) + b_type (1)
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
    low[OFF_BTYPE], high[OFF_BTYPE] = -1.5, 0.5                         # b_type ()

    # Block 2 [83:150]: single f_wire (10->5(tanh)->2)
    bw = OFF_WIRE
    low[bw : bw + 50], high[bw : bw + 50] = -1.2, 1.2             # W1_wire (5, 10)
    low[bw + 50 : bw + 55], high[bw + 50 : bw + 55] = -0.6, 0.6   # b1_wire (5,)
    low[bw + 55 : bw + 60], high[bw + 55 : bw + 60] = -0.6, 0.6   # W2_a (5,)
    low[bw + 60 : bw + 65], high[bw + 60 : bw + 65] = -0.3, 0.3   # W2_mu (5,)
    low[bw + 65 : bw + 67], high[bw + 65 : bw + 67] = -0.15, 0.15 # b2_wire (2,)

    # Block 3 [150:210]: shared f_plast_base (20D) + 2 zero-centered small type residuals (2x20D)
    if pid == V3_PLAST_MLP:
        low[OFF_PLAST_BASE:OFF_PLAST_DEXC] = -1.5
        high[OFF_PLAST_BASE:OFF_PLAST_DEXC] = 1.5
        low[OFF_PLAST_DEXC:V3_DIM_MLP] = -0.15
        high[OFF_PLAST_DEXC:V3_DIM_MLP] = 0.15
    return low, high


def decode_v3_genomes(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode unconstrained 150D (`hand`) or 210D (`mlp`) V3 genome `(..., D)` into physical & subnet tensors.

    For 210D `mlp` genomes, combines shared base + Exc/Inhib residuals into:
      `W1_pl: [B, 2, 4, 4]`, `W2_pl: [B, 2, 4]` (0=Exc, 1=Inhib),
    and also exposes raw `W1_pl_base`, `W2_pl_base`, `dW1_pl`, `dW2_pl` for residual/Jacobian audits.
    """
    dim = int(raw_g.shape[-1])
    if dim not in (V3_DIM_HAND, V3_DIM_MLP):
        raise ValueError(f"Expected 150D or 210D V3 genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    # Block 0 [0:13]
    lam_r = torch.sigmoid(g[:, 0])
    gamma_d = torch.exp(g[:, 1].clamp(-12.0, 12.0))
    lam_pre = torch.sigmoid(g[:, 2])

    type_raw5 = g[:, 3:13].reshape(b_size, V3_N_TYPES, V3_NODE_PARAM_DIM)
    type_sigma_w0 = torch.exp(type_raw5[:, :, 0].clamp(-12.0, 12.0))
    type_lam_u_logit = type_raw5[:, :, 1].clamp(-15.0, 15.0)
    type_lam_u = torch.sigmoid(type_lam_u_logit)
    type_eta_w = torch.exp(type_raw5[:, :, 2].clamp(-12.0, 12.0))
    type_lam_e = torch.sigmoid(type_raw5[:, :, 3])
    type_lam_w = torch.sigmoid(type_raw5[:, :, 4])

    # Block 1 [13:83]
    p = OFF_CELL
    W1_cell = g[:, p : p + 24].reshape(b_size, V3_CELL_HID_DIM, V3_CELL_IN_DIM)
    p += 24
    b1_cell = g[:, p : p + 6]
    p += 6
    W2_cell = g[:, p : p + 18].reshape(b_size, V3_Z_DIM, V3_CELL_HID_DIM)
    p += 18
    b2_cell = g[:, p : p + 3]
    p += 3
    assert p == OFF_WNODE
    W_node = g[:, OFF_WNODE:OFF_WTYPE].reshape(b_size, V3_NODE_PARAM_DIM, V3_Z_DIM)
    w_type = g[:, OFF_WTYPE:OFF_BTYPE]  # (B, 3)
    b_type = g[:, OFF_BTYPE]            # (B,)

    # Block 2 [83:150]: single f_wire (10 -> 5 -> 2)
    bw = OFF_WIRE
    W1_wire = g[:, bw : bw + 50].reshape(b_size, V3_WIRE_HID_DIM, V3_WIRE_IN_DIM)
    b1_wire = g[:, bw + 50 : bw + 55]
    W2_a = g[:, bw + 55 : bw + 60]
    W2_mu = g[:, bw + 60 : bw + 65]
    b2_wire = g[:, bw + 65 : bw + 67]

    out: dict[str, torch.Tensor] = {
        "lam_r": lam_r,
        "gamma_d": gamma_d,
        "lam_pre": lam_pre,
        "type_raw5": type_raw5,
        "type_sigma_w0": type_sigma_w0,
        "type_lam_u_logit": type_lam_u_logit,
        "type_lam_u": type_lam_u,
        "type_eta_w": type_eta_w,
        "type_lam_e": type_lam_e,
        "type_lam_w": type_lam_w,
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

    # Block 3 [150:210]: shared f_plast_base + Exc/Inhib residuals -> effective (B, 2, 4, 4) & (B, 2, 4)
    if dim == V3_DIM_MLP:
        base_raw = g[:, OFF_PLAST_BASE:OFF_PLAST_DEXC]  # (B, 20)
        d_raw = g[:, OFF_PLAST_DEXC:V3_DIM_MLP].reshape(b_size, V3_N_PLAST_TYPES, V3_PLAST_SUB_DIM)  # (B, 2, 20)
        w1_base = base_raw[:, 0:16].reshape(b_size, V3_PLAST_HID_DIM, V3_PLAST_IN_DIM)
        w2_base = base_raw[:, 16:20]
        dw1_pl = d_raw[:, :, 0:16].reshape(b_size, V3_N_PLAST_TYPES, V3_PLAST_HID_DIM, V3_PLAST_IN_DIM)
        dw2_pl = d_raw[:, :, 16:20]
        out["W1_pl_base"] = w1_base
        out["W2_pl_base"] = w2_base
        out["dW1_pl"] = dw1_pl
        out["dW2_pl"] = dw2_pl
        out["W1_pl"] = (w1_base[:, None, :, :] + dw1_pl).contiguous()   # (B, 2, 4, 4)
        out["W2_pl"] = (w2_base[:, None, :] + dw2_pl).contiguous()      # (B, 2, 4)

    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


decode_v3_genome = decode_v3_genomes


def compute_fplast_audit(genome: torch.Tensor) -> dict[str, Any]:
    """Audit `f_plast` origin Jacobian `grad_x f_plast^(p)(0)` and residual differentiation `||Delta_p|| / ||base||`."""
    g = genome.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if int(g.numel()) != V3_DIM_MLP:
        return {"plast_mode": "hand", "has_fplast": False}
    dec = decode_v3_genomes(g)
    w1_base = dec["W1_pl_base"]     # (4, 4)
    w2_base = dec["W2_pl_base"]     # (4,)
    dw1 = dec["dW1_pl"]             # (2, 4, 4)
    dw2 = dec["dW2_pl"]             # (2, 4)
    w1_eff = dec["W1_pl"]           # (2, 4, 4)
    w2_eff = dec["W2_pl"]           # (2, 4)

    base_norm = float(torch.sqrt((w1_base * w1_base).sum() + (w2_base * w2_base).sum()).item())
    d_norms: list[float] = []
    ratios: list[float] = []
    w2_norms: list[float] = []
    jacs: dict[str, list[float]] = {}
    for p_idx, pname in enumerate(("exc", "inhib")):
        dn = float(torch.sqrt((dw1[p_idx] * dw1[p_idx]).sum() + (dw2[p_idx] * dw2[p_idx]).sum()).item())
        d_norms.append(round(dn, 5))
        ratios.append(round(dn / max(1e-8, base_norm), 5))
        w2_norms.append(round(float(torch.linalg.vector_norm(w2_eff[p_idx]).item()), 5))
        # Since y(0)=0 and tanh'(0)=1, grad_x tanh(y_p(0)) == W2_p @ W1_p over [delta*e, e, |e|*W, rho^2*W]
        j_vec = torch.mv(w1_eff[p_idx].T, w2_eff[p_idx])
        jacs[pname] = [round(float(v), 5) for v in j_vec.tolist()]

    j_base = torch.mv(w1_base.T, w2_base)
    eff_diff = float(
        torch.sqrt(((w1_eff[0] - w1_eff[1]) ** 2).sum() + ((w2_eff[0] - w2_eff[1]) ** 2).sum()).item()
    )
    eff_mean_norm = 0.5 * (
        float(torch.sqrt((w1_eff[0] ** 2).sum() + (w2_eff[0] ** 2).sum()).item())
        + float(torch.sqrt((w1_eff[1] ** 2).sum() + (w2_eff[1] ** 2).sum()).item())
    )
    return {
        "plast_mode": "mlp",
        "has_fplast": True,
        "input_names": ["delta*e", "e", "|e|*W", "rho^2*W"],
        "base_norm": round(base_norm, 5),
        "delta_norms": {"exc": d_norms[0], "inhib": d_norms[1]},
        "residual_diff_ratio": {"exc": ratios[0], "inhib": ratios[1]},
        "eff_type_diff_ratio": round(eff_diff / max(1e-8, eff_mean_norm), 5),
        "w2_pl_norms": {"exc": w2_norms[0], "inhib": w2_norms[1]},
        "origin_jacobian_base": [round(float(v), 5) for v in j_base.tolist()],
        "origin_jacobian": jacs,
    }


# ---------------------------------------------------------------------------
# 3D Wall Geometry & 100% Unified Privilege-Free Full-Tissue Development
# ---------------------------------------------------------------------------

def v3_sensory_coords(device: torch.device | str = "cpu") -> torch.Tensor:
    """Left-wall S (x=0), 4x4 grid matching V0-V2: iz = idx // 4, iy = idx % 4."""
    idx = torch.arange(V3_P_SENS, dtype=torch.float32, device=device)
    iy = (idx % 4.0 + 0.5) / 4.0
    iz = (torch.floor(idx / 4.0) + 0.5) / 4.0
    ix = torch.zeros_like(iy)
    return torch.stack([ix, iy, iz], dim=-1).contiguous()  # (16, 3)


def v3_motor_coords(device: torch.device | str = "cpu") -> torch.Tensor:
    """Right-wall M (x=1), 2x2 grid matching V0-V2."""
    pts = [
        [1.0, 0.25, 0.25],
        [1.0, 0.75, 0.25],
        [1.0, 0.25, 0.75],
        [1.0, 0.75, 0.75],
    ]
    return torch.tensor(pts, dtype=torch.float32, device=device).contiguous()  # (4, 3)


def _get_wall_coords(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dkey = str(device)
    cached = _V3_WALL_COORDS_CACHE.get(dkey)
    if cached is not None:
        return cached
    val = (v3_sensory_coords(device), v3_motor_coords(device))
    _V3_WALL_COORDS_CACHE[dkey] = val
    return val


def _get_or_build_v3_seed_tpl(
    sk: int,
    n_mid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(pos_mid [n_mid,3] ~ U(0.02,0.98)^3, xi_node [n_src] ~ N(0,1), eps_w [n_tis,12] ~ N(0,1))`."""
    nm = int(n_mid)
    if nm < V3_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V3_K_CAND={V3_K_CAND}")
    key = (int(sk), nm)
    if key in _V3_SEED_CACHE:
        _V3_SEED_CACHE.move_to_end(key)
        return _V3_SEED_CACHE[key]
    n_tis = nm + V3_A_PORTS
    n_src = V3_P_SENS + n_tis
    gen = torch.Generator(device="cpu").manual_seed(int(sk))
    pos_mid = (0.02 + 0.96 * torch.rand((nm, 3), generator=gen, dtype=torch.float32)).contiguous()
    xi_node = torch.randn((n_src,), generator=gen, dtype=torch.float32).contiguous()
    eps_w = torch.randn((n_tis, V3_K_IN), generator=gen, dtype=torch.float32).contiguous()
    val = (pos_mid, xi_node, eps_w)
    _V3_SEED_CACHE[key] = val
    _V3_SEED_CACHE.move_to_end(key)
    while len(_V3_SEED_CACHE) > MAX_V3_SEED_CACHE:
        _V3_SEED_CACHE.popitem(last=False)
    return val


def _get_or_build_v3_dev_tpl_on_device(
    sk: int,
    n_mid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(pos_src [N_src,3], c_in [N_src,4], eps_w [N_tis,12])` on `device`."""
    dkey = (int(sk), int(n_mid), str(device))
    if dkey in _V3_DEV_TPL_CACHE:
        _V3_DEV_TPL_CACHE.move_to_end(dkey)
        return _V3_DEV_TPL_CACHE[dkey]
    pos_mid_cpu, xi_cpu, eps_cpu = _get_or_build_v3_seed_tpl(sk, n_mid)
    pos_s_cpu, pos_m_cpu = _get_wall_coords(torch.device("cpu"))
    pos_src_cpu = torch.cat([pos_s_cpu, pos_mid_cpu, pos_m_cpu], dim=0).contiguous()
    c_in_cpu = torch.cat([2.0 * pos_src_cpu - 1.0, xi_cpu[:, None]], dim=-1).contiguous()
    if device.type == "cuda":
        val = (
            pos_src_cpu.to(device=device, non_blocking=True),
            c_in_cpu.to(device=device, non_blocking=True),
            eps_cpu.to(device=device, non_blocking=True),
        )
    else:
        val = (pos_src_cpu, c_in_cpu, eps_cpu)
    _V3_DEV_TPL_CACHE[dkey] = val
    _V3_DEV_TPL_CACHE.move_to_end(dkey)
    while len(_V3_DEV_TPL_CACHE) > MAX_V3_DEV_TPL_CACHE:
        _V3_DEV_TPL_CACHE.popitem(last=False)
    return val


def _analyze_seed_pattern(seeds: list[int]) -> tuple[list[int], list[int], bool, bool]:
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
    b_size = int(nb_src_mid.shape[0])
    dev = nb_src_mid.device
    if b_size == 0:
        return torch.zeros((0, V3_P_SENS), dtype=torch.int32, device=dev)
    flat = nb_src_mid.reshape(b_size, -1)
    nz = torch.nonzero(flat < V3_P_SENS, as_tuple=False)
    if int(nz.shape[0]) == 0:
        return torch.zeros((b_size, V3_P_SENS), dtype=torch.int32, device=dev)
    b_idx = nz[:, 0]
    s_idx = flat[b_idx, nz[:, 1]].to(torch.long)
    lin = b_idx * V3_P_SENS + s_idx
    return torch.bincount(lin, minlength=b_size * V3_P_SENS).reshape(b_size, V3_P_SENS).to(torch.int32)


def _eval_v3_wire_single(
    e_feat: torch.Tensor,   # (C, E, 10)
    w1: torch.Tensor,       # (C, 5, 10)
    b1: torch.Tensor,       # (C, 5)
    w2_a: torch.Tensor,     # (C, 5)
    w2_mu: torch.Tensor,    # (C, 5)
    b2: torch.Tensor,       # (C, 2)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-branch shallow MLP `f_wire (10->5(tanh)->2)` returning `(delta_a [C, E], delta_mu [C, E])`."""
    h = torch.tanh(torch.bmm(e_feat, w1.transpose(1, 2)) + b1[:, None, :])
    delta_a = torch.bmm(h, w2_a[:, :, None]).squeeze(-1) + b2[:, 0:1]
    delta_mu = torch.bmm(h, w2_mu[:, :, None]).squeeze(-1) + b2[:, 1:2]
    return delta_a, delta_mu


def _try_import_v2_kernel() -> Any | None:
    try:
        from experiments.evo.brains import celltype_v2_kernel as k_v2

        return k_v2
    except ImportError:
        return None


def _try_import_v3_kernel() -> Any | None:
    try:
        from experiments.evo.brains import celltype_v3_kernel as k_v3

        return k_v3
    except ImportError:
        return None


def _probe_v3_wire_only(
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
    """Wire-only development pass (`pos_src`, `g_cell -> z_cell`, local 32-NN + `f_wire` -> Top-12, `s_out_min`).

    Reuses `celltype_v2_kernel.run_v2_develop_wire_cuda` on CUDA when `n_mid <= 1900` (`n_src <= 1920`),
    otherwise runs bit-equivalent vectorized PyTorch. Strictly enforces `s_to_m_shortcuts == 0`.
    """
    b_size = len(seeds)
    n_tis = n_mid + V3_A_PORTS
    n_src = V3_P_SENS + n_tis
    if n_src > 4096:
        raise ValueError(f"N_src={n_src} exceeds 12-bit packing capacity (4096)")

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v3_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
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

    # Unified 3D coordinate + xi differentiation across ALL N_src nodes
    h_cell = torch.tanh(torch.bmm(c_in, dec["W1_cell"].transpose(1, 2)) + dec["b1_cell"][:, None, :])
    z_cell = torch.tanh(torch.bmm(h_cell, dec["W2_cell"].transpose(1, 2)) + dec["b2_cell"][:, None, :])  # (B, N_src, 3)

    k_v2 = _try_import_v2_kernel() if (use_cuda_dev and device.type == "cuda") else None
    if (
        k_v2 is not None
        and hasattr(k_v2, "run_v2_develop_wire_cuda")
        and n_mid <= 1900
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
            k_cand=V3_K_CAND,
            k_in=V3_K_IN,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
        )
    else:
        nb_src_chunks: list[torch.Tensor] = []
        mu_chunks: list[torch.Tensor] = []
        ti_ar = torch.arange(n_tis, dtype=torch.long, device=device)
        rank_bias = torch.arange(V3_K_CAND, dtype=torch.float32, device=device) * (1e-5 / float(V3_K_CAND))

        for cs in range(0, b_size, chunk_b):
            ce = min(b_size, cs + chunk_b)
            c_sz = ce - cs
            pos_c = pos_src[cs:ce]
            pos_tis_c = pos_c[:, V3_P_SENS:, :]
            c_ar = torch.arange(c_sz, dtype=torch.long, device=device)[:, None, None]

            d_raw = pos_tis_c[:, :, None, :] - pos_c[:, None, :, :]
            d2_mat = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
            d2_mat[:, ti_ar, V3_P_SENS + ti_ar] = float("inf")  # Zero self-loops
            d2_mat[:, n_mid:, :V3_P_SENS] = float("inf")        # Strictly zero S->M shortcuts
            cand_src = torch.argsort(d2_mat, dim=-1, stable=True)[:, :, :V3_K_CAND]
            cand_d2 = torch.gather(d2_mat, 2, cand_src)
            cand_dist = torch.sqrt(cand_d2)

            if euclid_topo and zero_birth_mu:
                nb_src_chunks.append(cand_src[:, :, :V3_K_IN].to(torch.int32))
                mu_chunks.append(torch.zeros((c_sz, n_tis, V3_K_IN), dtype=torch.float32, device=device))
                continue

            pos_send = pos_c[c_ar, cand_src]
            d_vec = pos_tis_c[:, :, None, :] - pos_send
            inv_d = torch.where(cand_d2 > 1e-12, torch.rsqrt(cand_d2.clamp_min(1e-12)), 0.0)
            u_cand = d_vec * inv_d[..., None]
            d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            d_tilde = cand_dist / d_bar

            z_c = z_cell[cs:ce]
            z_send = z_c[c_ar, cand_src]
            z_recv = z_c[:, V3_P_SENS:, None, :].expand(c_sz, n_tis, V3_K_CAND, V3_Z_DIM)
            e_cand = torch.cat([z_send, z_recv, u_cand, d_tilde[..., None]], dim=-1).reshape(
                c_sz, n_tis * V3_K_CAND, V3_WIRE_IN_DIM
            )
            delta_a_flat, delta_mu_flat = _eval_v3_wire_single(
                e_cand,
                dec["W1_wire"][cs:ce],
                dec["b1_wire"][cs:ce],
                dec["W2_a"][cs:ce],
                dec["W2_mu"][cs:ce],
                dec["b2_wire"][cs:ce],
            )
            delta_a = delta_a_flat.reshape(c_sz, n_tis, V3_K_CAND)
            delta_mu = delta_mu_flat.reshape(c_sz, n_tis, V3_K_CAND)

            if euclid_topo:
                sel_local = torch.arange(V3_K_IN, dtype=torch.long, device=device)[None, None, :].expand(
                    c_sz, n_tis, V3_K_IN
                )
            else:
                gamma_d_c = dec["gamma_d"][cs:ce, None, None]
                score_a = -gamma_d_c * d_tilde + delta_a - rank_bias[None, None, :]
                sel_local = torch.argsort(score_a, dim=-1, descending=True, stable=True)[:, :, :V3_K_IN]

            nb_src_c = torch.gather(cand_src, 2, sel_local).to(torch.int32)
            mu_c = (
                torch.zeros((c_sz, n_tis, V3_K_IN), dtype=torch.float32, device=device)
                if zero_birth_mu
                else torch.gather(delta_mu, 2, sel_local)
            )
            nb_src_chunks.append(nb_src_c)
            mu_chunks.append(mu_c)

        nb_src = torch.cat(nb_src_chunks, dim=0).contiguous()
        mu_syn = torch.cat(mu_chunks, dim=0).contiguous()

    s_out_cnt = _compute_s_out_counts_fast(nb_src[:, :n_mid, :])
    s_out_min_b = s_out_cnt.amin(dim=-1)
    s2m_cnt_t = (nb_src[:, n_mid:, :] < V3_P_SENS).sum().reshape(1).to(torch.int32)

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "nb_src": nb_src,
        "mu_syn": mu_syn,
        "s_out_min_b": s_out_min_b,
        "s2m_cnt_t": s2m_cnt_t,
    }


def _finalize_v3_core_from_wire(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    probe: dict[str, torch.Tensor],
    n_mid: int,
    allowed_types: tuple[int, ...],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Finalize 100% unified cell types, `n_p4`, `nb_pk`, and strict-Dale `W0` across ALL `N_tis = N_mid + 4` nodes.

    Zero motor privilege:
      - ALL `N_tis` tissue neurons (including right-wall motors `j = N_mid..N_mid+3`) differentiate via `w_type . z_j + b_type > 0`
        into `node_type in {0:Exc, 1:Inhib}` (exported as `int32[B, N_tis]`).
      - ALL `N_tis` nodes share `raw5_j = type5[node_type_j] + W_node @ z_j` (zero `mot5`).
      - ONLY sensory ports `0..15` carry `edge_kind = 2 (Sens)`; ALL tissue-to-tissue edges (`I->I, I->M, M->I, M->M`)
        carry `edge_kind = node_type[src - 16] in {0, 1}` with strict Dale non-negative projection `|W0|`.
    """
    b_size = len(seeds)
    n_tis = n_mid + V3_A_PORTS
    n_src = V3_P_SENS + n_tis
    pos_src = probe["pos_src"]
    z_cell = probe["z_cell"]
    nb_src = probe["nb_src"]
    mu_syn = probe["mu_syn"]

    # 1) Unified 2-type differentiation across ALL N_tis neurons (middle + right-wall motors)
    z_tis = z_cell[:, V3_P_SENS:, :]  # (B, N_tis, 3)
    has_exc = V3_TYPE_EXC in allowed_types
    has_inh = V3_TYPE_INHIB in allowed_types
    if has_exc and has_inh:
        type_logit = torch.bmm(z_tis, dec["w_type"][:, :, None]).squeeze(-1) + dec["b_type"][:, None]
        node_type = (type_logit > 0.0).to(torch.int32).contiguous()  # (B, N_tis) in {0, 1}
    elif has_inh:
        node_type = torch.full((b_size, n_tis), V3_TYPE_INHIB, dtype=torch.int32, device=device)
    else:
        node_type = torch.full((b_size, n_tis), V3_TYPE_EXC, dtype=torch.int32, device=device)

    cell_type_mid = node_type[:, :n_mid].contiguous()
    cell_type_mot = node_type[:, n_mid:].contiguous()

    # Source kind table: sensory 0..15 -> 2 (Sens), ALL tissue 16..N_src-1 -> node_type in {0, 1}
    cell_type_src = torch.full((b_size, n_src), V3_EDGE_SENS, dtype=torch.int32, device=device)
    cell_type_src[:, V3_P_SENS:] = node_type

    # 2) Unified per-node 5 params: raw5_j = type5[c_j] + W_node @ z_j (zero mot5)
    base5_tis = torch.gather(
        dec["type_raw5"],  # (B, 2, 5)
        1,
        node_type.to(torch.long)[:, :, None].expand(b_size, n_tis, V3_NODE_PARAM_DIM),
    )
    raw5_tis = base5_tis + torch.bmm(z_tis, dec["W_node"].transpose(1, 2))

    sigma_w0_tis = torch.exp(raw5_tis[..., 0].clamp(-12.0, 12.0))
    n_p4 = torch.stack(
        [
            torch.sigmoid(raw5_tis[..., 1].clamp(-15.0, 15.0)),  # lam_u
            torch.exp(raw5_tis[..., 2].clamp(-12.0, 12.0)),      # eta_w
            torch.sigmoid(raw5_tis[..., 3]),                     # lam_e
            torch.sigmoid(raw5_tis[..., 4]),                     # lam_w
        ],
        dim=-1,
    ).contiguous()  # (B, N_tis, 4) float32

    # 3) Pack nb_pk = (edge_kind << 12) | src_idx & strict Dale W0 on all non-Sens edges (including M->I / M->M)
    nb_kind = torch.gather(
        cell_type_src, 1, nb_src.reshape(b_size, -1).to(torch.long)
    ).reshape(b_size, n_tis, V3_K_IN)
    nb_pk = nb_kind.bitwise_left_shift(12).bitwise_or_(nb_src).to(torch.int32).contiguous()

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v3_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    eps_u = torch.stack([t[2] for t in tpls], dim=0)  # (U, N_tis, 12)
    inv_sqrt_k = 1.0 / math.sqrt(float(V3_K_IN))
    if is_identity:
        w0 = sigma_w0_tis[:, :, None] * eps_u
    elif is_cyclic:
        u_len = len(uniq_seeds)
        k_rep = b_size // u_len
        w0 = (sigma_w0_tis.reshape(k_rep, u_len, n_tis, 1) * eps_u[None, :, :, :]).reshape(b_size, n_tis, V3_K_IN)
    else:
        idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
        w0 = sigma_w0_tis[:, :, None] * eps_u.index_select(0, idx_t)
    w0.add_(mu_syn)
    w0.mul_(inv_sqrt_k)
    is_dale = nb_kind != V3_EDGE_SENS
    w0 = torch.where(is_dale, w0.abs(), w0).contiguous()

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "cell_type_mid": cell_type_mid,
        "cell_type_mot": cell_type_mot,
        "cell_type_src": cell_type_src,
        "node_type": node_type,
        "nb_pk": nb_pk,
        "W0": w0,
        "n_p4": n_p4,
        "sigma_w0": sigma_w0_tis,
        "s_out_min_b": probe["s_out_min_b"],
    }


def _repair_missing_sensory_edges_batch(
    *,
    bad_idxs: list[int],
    final_seeds: list[int],
    core: dict[str, torch.Tensor],
    dec: dict[str, torch.Tensor],
    n_mid: int,
    zero_birth_mu: bool,
) -> list[int]:
    """Deterministic fallback repair after 64 resamples guaranteeing `s_out_min >= 1`."""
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
    inv_sqrt_k = 1.0 / math.sqrt(float(V3_K_IN))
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
        s_counts_list = [int(x) for x in np.bincount(nb_src_np[nb_src_np < V3_P_SENS], minlength=V3_P_SENS).tolist()]
        missing_s = [s_i for s_i, c_i in enumerate(s_counts_list) if c_i < 1]
        if not missing_s:
            new_mins.append(int(min(s_counts_list)))
            continue

        sk_b = int(final_seeds[orig_b])
        pos_mid, _, eps_m = _get_or_build_v3_seed_tpl(sk_b, n_mid)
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

            slot = V3_K_IN - 1
            row_j = nb_src_np[j_pick]
            for sl_try in range(V3_K_IN - 1, -1, -1):
                old_src = int(row_j[sl_try])
                if old_src >= V3_P_SENS or s_counts_list[old_src] > 1:
                    slot = sl_try
                    if old_src < V3_P_SENS:
                        s_counts_list[old_src] -= 1
                    break
            s_counts_list[s_id] += 1
            row_j[slot] = s_id
            nb_pk_cpu[j_pick, slot] = (V3_EDGE_SENS << 12) | int(s_id)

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
                    [z_all[m, s_id], z_all[m, V3_P_SENS + j_pick], u_ij, one_t],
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
        e_bat = torch.stack(pending_e, dim=0).unsqueeze(1)
        _, dmu_bat = _eval_v3_wire_single(
            e_bat,
            w1_all.index_select(0, m_idx_t),
            b1_all.index_select(0, m_idx_t),
            w2a_all.index_select(0, m_idx_t),
            w2m_all.index_select(0, m_idx_t),
            b2_all.index_select(0, m_idx_t),
        )
        dmu_list = dmu_bat.squeeze(1).tolist()
        for m, j_pick, slot, sig_j, eps_val, mu_val in zip(
            pending_m, pending_j, pending_slot, pending_sig, pending_eps, dmu_list
        ):
            w0_all[m, j_pick, slot] = (float(mu_val) + sig_j * eps_val) * inv_sqrt_k

    core["nb_pk"][:, :n_mid].index_copy_(0, idx_t, nb_pk_all.to(device=dev))
    core["W0"][:, :n_mid].index_copy_(0, idx_t, w0_all.to(device=dev))
    core["s_out_min_b"].index_copy_(0, idx_t, torch.tensor(new_mins, dtype=torch.int32, device=dev))
    return new_mins


def develop_v3_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] = (0, 1),
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    trace_mode: str | int = "diff",
    plast_mode: str | int | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
) -> dict[str, Any]:
    """Develop a batch of 150D (`hand`) or 210D (`mlp`) V3 genomes into 100% privilege-free strict-Dale tissue.

    Exports buffers directly matching `celltype_v3_kernel.run_v3_rollout_cuda`:
      - `nb_pk: int32[B, N_tis, 12]`
      - `node_type: int32[B, N_tis]` in `{0:Exc, 1:Inhib}` (covers ALL `N_tis = N_mid + 4` neurons)
      - `W0: float32[B, N_tis, 12]` (strictly `>= 0` on all `Exc/Inhib` edges including `M->I / M->M`)
      - `n_p4: float32[B, N_tis, 4] = [lam_u, eta_w, lam_e, lam_w]`
      - `g_lam_r: float32[B]`, `g_lam_pre: float32[B]`
      - `w1_pl: float32[B, 2, 4, 4] | None`, `w2_pl: float32[B, 2, 4] | None` (pre-summed base + residual)
    """
    enforce_pure_fp32()
    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes
    b_size = int(g_in.shape[0])
    dim_in = int(g_in.shape[-1])
    if dim_in not in (V3_DIM_HAND, V3_DIM_MLP):
        raise ValueError(f"Expected 150D or 210D V3 genome, got shape {tuple(g_in.shape)}")

    if plast_mode is None:
        plast_name, plast_id = ("mlp", V3_PLAST_MLP) if dim_in == V3_DIM_MLP else ("hand", V3_PLAST_HAND)
    else:
        plast_name, plast_id = normalize_plast_mode(plast_mode)
        if plast_id == V3_PLAST_MLP and dim_in != V3_DIM_MLP:
            raise ValueError(f"plast_mode='mlp' requires 210D genome, got {dim_in}D")

    if isinstance(birth_seeds, int):
        seeds_l = [int(birth_seeds)] * b_size if b_size == 1 else []
    else:
        seeds_l = [int(s) for s in birth_seeds]
    if len(seeds_l) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(seeds_l)}")

    dev = torch.device(g_in.device if device is None else device)
    body_name, body_id = normalize_body_mode(body_mode)
    act_name, act_id = normalize_act_mode(act_mode)
    trace_name, trace_id = normalize_trace_mode(trace_mode)
    allow_tup = tuple(sorted(set(int(t) for t in allowed_types)))
    if not allow_tup or any(t not in (V3_TYPE_EXC, V3_TYPE_INHIB) for t in allow_tup):
        raise ValueError(f"Invalid V3 allowed_types={allowed_types!r}; expected subset of (0, 1)")

    g_dev = g_in.to(device=dev, dtype=torch.float32)
    dec = decode_v3_genomes(g_dev)
    nm = int(n_mid)
    if nm < V3_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V3_K_CAND={V3_K_CAND}")
    n_tis = nm + V3_A_PORTS
    n_src = V3_P_SENS + n_tis

    probe0 = _probe_v3_wire_only(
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

            idx_rep = torch.tensor([b for b in bad_idxs for _ in range(step)], dtype=torch.long, device=dev)
            sub_dec = {k: dec[k].index_select(0, idx_rep) for k in _WIRE_DEC_KEYS}
            sub_seeds = [seeds_l[b] + a * 1_000_003 for b in bad_idxs for a in range(cur_att, a_end)]

            sub_probe = _probe_v3_wire_only(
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

    core = _finalize_v3_core_from_wire(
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

    n_p4 = core["n_p4"]
    g_lam_r = dec["lam_r"].reshape(b_size).contiguous()
    g_lam_pre = dec["lam_pre"].reshape(b_size).contiguous()
    w1_pl = dec["W1_pl"].contiguous() if "W1_pl" in dec else None
    w2_pl = dec["W2_pl"].contiguous() if "W2_pl" in dec else None

    return {
        "b_size": b_size,
        "port_dim": V3_P_SENS,
        "n_mid": nm,
        "a_ports": V3_A_PORTS,
        "n_tis": n_tis,
        "n_src": n_src,
        "k_in": V3_K_IN,
        "body_mode_name": body_name,
        "body_mode": body_id,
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
        "cell_type_mot": core["cell_type_mot"],
        "cell_type_src": core["cell_type_src"],
        "node_type": core["node_type"],      # int32[B, N_tis] in {0, 1}
        "nb_pk": core["nb_pk"],              # int32[B, N_tis, 12]
        "W0": core["W0"],                    # float32[B, N_tis, 12]
        "n_p4": n_p4,                        # float32[B, N_tis, 4]
        "w1_pl": w1_pl,                      # float32[B, 2, 4, 4] or None
        "w2_pl": w2_pl,                      # float32[B, 2, 4] or None
        "g_lam_r": g_lam_r,                  # float32[B]
        "g_lam_pre": g_lam_pre,              # float32[B]
        "lam_u": n_p4[..., 0],
        "eta_w": n_p4[..., 1],
        "lam_e": n_p4[..., 2],
        "lam_w": n_p4[..., 3],
        "lam_r": g_lam_r,
        "lam_pre": g_lam_pre,
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "s_out_min": s_out_min,
        "s_out_min_b": core["s_out_min_b"],
        "s_out_resample_steps": resample_steps,
        "s_out_fallback_cnt": fallback_cnt,
    }


def permute_v3_dev_bufs(
    dev_bufs: dict[str, Any],
    *,
    tau_s: torch.Tensor,
    tau_m: torch.Tensor,
) -> dict[str, Any]:
    """Permute brain sensory ports (`s_old -> tau_s[s_old]`) and motor ports (`k_old -> tau_m[k_old]`)
    matching `celltype_v3_pond.permute_pond_batch_ports(batch, tau_s, tau_m)` for bit-exact `dual_perm == 0.0`.

    Preserves exact incoming-edge slot order `r = 0..11` and original source Dale polarity (`edge_kind`)
    across all `S->I`, `I->I`, `I->M`, `M->I`, and `M->M` synapses.
    """
    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    ts = tau_s.to(device=dev, dtype=torch.long).reshape(-1)
    tm = tau_m.to(device=dev, dtype=torch.long).reshape(-1)
    if int(ts.numel()) != V3_P_SENS or int(tm.numel()) != V3_A_PORTS:
        raise ValueError(f"Expected tau_s({V3_P_SENS}) and tau_m({V3_A_PORTS}), got {ts.numel()}, {tm.numel()}")

    inv_ts = torch.argsort(ts)
    inv_tm = torch.argsort(tm)

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    # Row gather index: new row j_new takes old row tis_gather[j_new]
    tis_gather = torch.cat([mid_ar, n_mid + inv_tm], dim=0)
    src_gather = torch.cat([inv_ts, V3_P_SENS + tis_gather], dim=0)
    # Forward source-index map: old source idx -> new source idx
    src_map = torch.cat([ts, V3_P_SENS + mid_ar, V3_P_SENS + n_mid + tm], dim=0).to(torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(torch.long)
    kind_old = nb_old & (~0xFFF)
    src_new = src_map[src_old]
    nb_new = (kind_old | src_new)[:, tis_gather, :].contiguous()

    out: dict[str, Any] = dict(dev_bufs)
    out["pos_src"] = dev_bufs["pos_src"][:, src_gather, :].contiguous()
    if "z_cell" in dev_bufs:
        out["z_cell"] = dev_bufs["z_cell"][:, src_gather, :].contiguous()
    out["cell_type_src"] = dev_bufs["cell_type_src"][:, src_gather].contiguous()
    out["node_type"] = dev_bufs["node_type"][:, tis_gather].contiguous()
    out["cell_type_mid"] = out["node_type"][:, :n_mid].contiguous()
    out["cell_type_mot"] = out["node_type"][:, n_mid:].contiguous()
    out["nb_pk"] = nb_new
    out["W0"] = dev_bufs["W0"][:, tis_gather, :].contiguous()
    n_p4_p = dev_bufs["n_p4"][:, tis_gather, :].contiguous()
    out["n_p4"] = n_p4_p
    out["lam_u"] = n_p4_p[..., 0]
    out["eta_w"] = n_p4_p[..., 1]
    out["lam_e"] = n_p4_p[..., 2]
    out["lam_w"] = n_p4_p[..., 3]
    return out


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference Rollout (`rollout_v3_pytorch`) & Dispatcher
# ---------------------------------------------------------------------------

def _clone_pond_state(ps: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in ps.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device).clone()
        elif isinstance(v, dict):
            out[k] = {
                kk: (vv.to(device=device).clone() if isinstance(vv, torch.Tensor) else vv)
                for kk, vv in v.items()
            }
        else:
            out[k] = v
    return out


def _slice_v3_dev_bufs(dev_bufs: dict[str, Any], b_take: int) -> dict[str, Any]:
    out: dict[str, Any] = dict(dev_bufs)
    out["b_size"] = int(b_take)
    for k in (
        "pos_src", "z_cell", "cell_type_mid", "cell_type_mot", "cell_type_src",
        "node_type", "nb_pk", "W0", "n_p4", "w1_pl", "w2_pl", "g_lam_r", "g_lam_pre",
        "lam_u", "eta_w", "lam_e", "lam_w", "lam_r", "lam_pre", "s_out_min_b",
    ):
        val = dev_bufs.get(k)
        if isinstance(val, torch.Tensor):
            out[k] = val[:b_take].contiguous()
    return out


@torch.no_grad()
def rollout_v3_pytorch(
    pond_batch: PondBatch,
    *,
    nb_pk: torch.Tensor,                       # int32[B, N_tis, 12]
    node_type: torch.Tensor,                   # int32[B, N_tis] in {0, 1}
    W_init: torch.Tensor,                      # float32[B, N_tis, 12]
    n_p4: torch.Tensor,                        # float32[B, N_tis, 4] = [lam_u, eta_w, lam_e, lam_w]
    g_lam_r: torch.Tensor,                     # float32[B]
    g_lam_pre: torch.Tensor,                   # float32[B]
    w1_pl: torch.Tensor | None = None,         # float32[B, 2, 4, 4] or None
    w2_pl: torch.Tensor | None = None,         # float32[B, 2, 4] or None
    n_mid: int | None = None,
    body_mode: int | str | None = None,        # 0=jelly, 1=fish
    act_mode: int | str = V3_ACT_BITANH,       # 0=bitanh, 1=postanh, 2=lif
    trace_mode: int | str = V3_TRACE_DIFF,     # 0=state, 1=diff
    plast_mode: int | str = V3_PLAST_HAND,     # 0=hand, 1=mlp
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    tax_offset: float = 0.0,
    r_shuf_ext: torch.Tensor | None = None,    # float32[B, T] when used
    lesion_mask: torch.Tensor | None = None,   # uint8/bool[B, N_mid] (1=lesioned/clamped to 0) or None
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-FP32 PyTorch reference rollout for Celltype Graph V3.

    100% signature- and output-identical to `celltype_v3_kernel.run_v3_rollout_cuda`:
      - Steps `celltype_v3_pond.PondWorld` synchronously 1 true tick at a time (`D_b == 1`).
      - Zero `j >= N_mid` privilege branches in forward, activation, eligibility trace, or plasticity.
      - Supports chunked continuation (`init_state` / `return_final_state`), `return_rew_trace`,
        `return_traj_stride`, `return_live_stats`, `lesion_mask`, and all 10 ablation switches.
    """
    _ = chunk_trials
    enforce_pure_fp32()

    dev = nb_pk.device
    b_size, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    assert k_in == V3_K_IN, f"Expected k_in={V3_K_IN}, got {k_in}"
    nm = n_tis - V3_A_PORTS if n_mid is None else int(n_mid)
    assert nm + V3_A_PORTS == n_tis and nm > 0, f"Mismatched n_mid={nm} vs n_tis={n_tis}"
    n_src = V3_P_SENS + n_tis

    eff_body_raw = pond_batch.body_mode if body_mode is None else body_mode
    _, body_id = normalize_body_mode(eff_body_raw)
    if int(pond_batch.body_mode) != body_id:
        raise ValueError(f"pond_batch.body_mode={pond_batch.body_mode} != requested body_mode={body_id}")
    _, act_id = normalize_act_mode(act_mode)
    _, trace_id = normalize_trace_mode(trace_mode)
    _, plast_id = normalize_plast_mode(plast_mode)

    # Ensure pond_batch tensors reside on `dev` and match `b_size` (tile if B % B_pond == 0)
    if pond_batch.device != dev:
        pond_batch = pond_batch.to(dev)
    b_pond = int(pond_batch.batch_size)
    if b_size > 0 and b_size != b_pond:
        if b_pond > 0 and (b_size % b_pond) == 0:
            pond_batch = v3_pond.repeat_pond_batch(pond_batch, b_size // b_pond)
        else:
            raise ValueError(f"Incompatible PondBatch size B_pond={b_pond} for organism batch B={b_size}")

    # Initialize or restore PondWorld & neural state
    if init_state is not None:
        ps_in = _clone_pond_state(init_state["pond_state"], dev)
        t_done0 = int(ps_in.get("t_done", 0))
        pond = PondWorld(pond_batch, init_state=ps_in)
        W = init_state["W"].to(device=dev, dtype=torch.float32).clone()
        e = init_state["e"].to(device=dev, dtype=torch.float32).clone()
        u = init_state["u"].to(device=dev, dtype=torch.float32).clone()
        h = init_state["h"].to(device=dev, dtype=torch.float32).clone()
        p_src = init_state["p"].to(device=dev, dtype=torch.float32).clone()
        r_bar = init_state["r_bar"].to(device=dev, dtype=torch.float32).clone()
    else:
        t_done0 = 0
        pond = PondWorld(pond_batch)
        W = W_init.to(device=dev, dtype=torch.float32).clone()
        e = torch.zeros((b_size, n_tis, V3_K_IN), dtype=torch.float32, device=dev)
        u = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        p_src = torch.zeros((b_size, n_src), dtype=torch.float32, device=dev)
        r_bar = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    run_ticks = (
        int(total_ticks)
        if total_ticks is not None
        else max(0, int(pond_batch.total_ticks) - t_done0)
    )

    # Lesion mask (strictly middle layer j < N_mid: clamps u=h=p=0, keeps e=0, freezes W)
    les_tis: torch.Tensor | None = None
    if lesion_mask is not None:
        lm_b = lesion_mask.to(device=dev, dtype=torch.bool)
        if tuple(lm_b.shape) != (b_size, nm):
            raise ValueError(f"Expected lesion_mask shape {(b_size, nm)}, got {tuple(lm_b.shape)}")
        les_tis = torch.cat(
            [lm_b, torch.zeros((b_size, V3_A_PORTS), dtype=torch.bool, device=dev)],
            dim=1,
        )
        u = torch.where(les_tis, 0.0, u)
        h = torch.where(les_tis, 0.0, h)
        p_src[:, V3_P_SENS:] = torch.where(les_tis, 0.0, p_src[:, V3_P_SENS:])
        e = torch.where(les_tis[:, :, None], 0.0, e)

    # Per-node parameters & plastic update masks
    n_p4_f = n_p4.to(device=dev, dtype=torch.float32)
    eff_lam_u = n_p4_f[..., 0]
    eff_eta_w = n_p4_f[..., 1]
    eff_lam_e = n_p4_f[..., 2]
    eff_lam_w = n_p4_f[..., 3]
    decay_u = 1.0 - eff_lam_u
    decay_e = (1.0 - eff_lam_e)[:, :, None]

    lam_r_f = g_lam_r.to(device=dev, dtype=torch.float32).reshape(b_size)
    lam_pre_col = g_lam_pre.to(device=dev, dtype=torch.float32).reshape(b_size, 1)
    om_lam_pre = 1.0 - lam_pre_col

    nb_src = (nb_pk & 0xFFF).to(torch.long)
    nb_src_flat = nb_src.reshape(b_size, n_tis * V3_K_IN)
    nb_kind = (nb_pk >> 12) & 0x7
    is_inh = nb_kind == V3_TYPE_INHIB
    is_pos = ~is_inh
    is_dale = (nb_kind == V3_TYPE_EXC) | is_inh
    sgn_r = torch.where(is_inh, -1.0, 1.0)

    upd_node_mask: torch.Tensor | None = None
    if freeze_mid_plast:
        upd_node_mask = torch.zeros((b_size, n_tis), dtype=torch.bool, device=dev)
        upd_node_mask[:, nm:] = True
    if les_tis is not None:
        if upd_node_mask is None:
            upd_node_mask = ~les_tis
        else:
            upd_node_mask = upd_node_mask & (~les_tis)

    w1_node_pl: torch.Tensor | None = None
    w2_node_pl: torch.Tensor | None = None
    if plast_id == V3_PLAST_MLP and plastic:
        if w1_pl is None or w2_pl is None:
            raise ValueError("plast_mode='mlp' with plastic=True requires w1_pl [B,2,4,4] and w2_pl [B,2,4]")
        nt_long = node_type.to(device=dev, dtype=torch.long)
        if tuple(nt_long.shape) != (b_size, n_tis):
            raise ValueError(f"Expected node_type shape {(b_size, n_tis)}, got {tuple(nt_long.shape)}")
        w1_c = w1_pl.to(device=dev, dtype=torch.float32).reshape(b_size, V3_N_PLAST_TYPES, 4, 4)
        w2_c = w2_pl.to(device=dev, dtype=torch.float32).reshape(b_size, V3_N_PLAST_TYPES, 4)
        w1_node_pl = torch.gather(w1_c, 1, nt_long[:, :, None, None].expand(b_size, n_tis, 4, 4)).contiguous()
        w2_node_pl = torch.gather(w2_c, 1, nt_long[:, :, None].expand(b_size, n_tis, 4)).contiguous()

    shuf_t = r_shuf_ext.to(device=dev, dtype=torch.float32) if r_shuf_ext is not None else None
    shuf_use_global = shuf_t is not None and int(shuf_t.shape[1]) >= (t_done0 + run_ticks)
    tax_f = float(tax_offset)

    # Optional trace & trajectory buffers
    rew_trace = torch.empty((b_size, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    stride = int(return_traj_stride)
    traj_lists: dict[str, list[torch.Tensor]] | None = None
    if stride > 0:
        traj_lists = {
            k: []
            for k in ("x", "y", "th", "cx", "cy", "E", "v_fog", "u_season", "m_log", "r")
        }

    # Optional live stats accumulators (all float32[B] at end)
    if return_live_stats:
        w_ref_init = W_init.to(device=dev, dtype=torch.float32)
        ever_active_mid = torch.zeros((b_size, nm), dtype=torch.bool, device=dev)
        fire_cnt_mid = torch.zeros((b_size, nm), dtype=torch.float32, device=dev)
        sat_cnt_mid = torch.zeros((b_size, nm), dtype=torch.float32, device=dev)
        hi99_cnt_mid = torch.zeros((b_size, nm), dtype=torch.float32, device=dev)
        hi99_ticks = 0
        act_pair_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        neg_neg_pair_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        mot_max_abs = torch.zeros((b_size, V3_A_PORTS), dtype=torch.float32, device=dev)

    phi_fog_b = pond_batch.phi_fog.to(device=dev, dtype=torch.int32)

    for step_i in range(run_ticks):
        t = t_done0 + step_i

        # Step 1: Pond sensory readout x_t (pre-step pose & patches)
        x_t = pond.obs(omit_sens=omit_sens, omit_ctx=omit_ctx, no_fog=no_fog)

        # Step 2: Unified N_tis forward pass + eligibility trace (ZERO j >= N_mid branch)
        h_in = torch.cat([x_t, h], dim=1)  # (B, N_src)
        if act_id == V3_ACT_LIF:
            p_s_new = om_lam_pre * p_src[:, :V3_P_SENS] + lam_pre_col * x_t
            p_in = torch.cat([p_s_new, p_src[:, V3_P_SENS:]], dim=1)
        else:
            p_s_new = None
            p_in = h_in

        h_i = torch.gather(h_in, 1, nb_src_flat).view(b_size, n_tis, V3_K_IN)
        p_i = torch.gather(p_in, 1, nb_src_flat).view(b_size, n_tis, V3_K_IN) if act_id == V3_ACT_LIF else h_i

        wh = W * h_i
        # Exact sequential r = 0..11 summation matching CUDA `z_pos / z_inh` FP32 accumulation order
        z_drv_pos = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        if ablate_inhib:
            for r_i in range(V3_K_IN):
                z_drv_pos = z_drv_pos + torch.where(is_pos[:, :, r_i], wh[:, :, r_i], 0.0)
            z_drv = z_drv_pos
        else:
            z_drv_inh = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
            for r_i in range(V3_K_IN):
                wh_r = wh[:, :, r_i]
                z_drv_pos = z_drv_pos + torch.where(is_pos[:, :, r_i], wh_r, 0.0)
                z_drv_inh = z_drv_inh + torch.where(is_inh[:, :, r_i], wh_r, 0.0)
            z_drv = z_drv_pos - z_drv_inh
        u_pre = decay_u * u + z_drv

        if act_id == V3_ACT_BITANH:
            u_next = u_pre
            h_next = torch.tanh(u_next)
            p_tis_next = h_next
        elif act_id == V3_ACT_POSTANH:
            u_next = u_pre
            h_next = torch.where(u_next > 0.0, torch.tanh(u_next), 0.0)
            p_tis_next = h_next
        else:  # V3_ACT_LIF (2)
            h_next = (u_pre > 1.0).to(torch.float32)
            u_next = (1.0 - h_next) * u_pre
            p_tis_next = om_lam_pre * p_src[:, V3_P_SENS:] + lam_pre_col * h_next

        if les_tis is not None:
            u_next = torch.where(les_tis, 0.0, u_next)
            h_next = torch.where(les_tis, 0.0, h_next)
            p_tis_next = torch.where(les_tis, 0.0, p_tis_next)

        if plastic:
            psi = h_next if trace_id == V3_TRACE_STATE else (h_next - h)
            term_e = psi[:, :, None] * p_i
            e = e * decay_e + torch.where(is_inh, -term_e, term_e)
            if les_tis is not None:
                e = torch.where(les_tis[:, :, None], 0.0, e)

        rho = h_next
        u = u_next
        h = h_next
        if act_id == V3_ACT_LIF:
            assert p_s_new is not None
            p_src = torch.cat([p_s_new, p_tis_next], dim=1)
        else:
            p_src = torch.cat([x_t, p_tis_next], dim=1)

        m_phys = h[:, nm : nm + V3_A_PORTS]

        if return_live_stats:
            h_mid_cur = h[:, :nm]
            h_mid_abs = h_mid_cur.abs()
            ever_active_mid = ever_active_mid | (h_mid_abs > 1e-4)
            fire_cnt_mid = fire_cnt_mid + (h_mid_abs > 1e-3).to(torch.float32)
            sat_cnt_mid = sat_cnt_mid + (h_mid_abs > 0.95).to(torch.float32)
            if t >= 1 or (t_done0 == 0 and run_ticks == 1):
                hi99_cnt_mid = hi99_cnt_mid + (h_mid_cur > 0.99).to(torch.float32)
                hi99_ticks += 1
            h_pre_mid = h_i[:, :nm, :]
            both_act = (h_mid_abs[:, :, None] > 1e-3) & (h_pre_mid.abs() > 1e-3)
            both_neg = (h_mid_cur[:, :, None] < -1e-3) & (h_pre_mid < -1e-3)
            act_pair_cnt = act_pair_cnt + both_act.to(torch.float32).sum(dim=(1, 2))
            neg_neg_pair_cnt = neg_neg_pair_cnt + both_neg.to(torch.float32).sum(dim=(1, 2))
            mot_max_abs = torch.maximum(mot_max_abs, m_phys.abs())

        # Step 3: Step PondWorld physics 1 true tick
        r_true, step_info = pond.step(m_phys, no_fog=no_fog)

        if rew_trace is not None:
            rew_trace[:, step_i] = r_true
        if traj_lists is not None and (t % stride == 0):
            traj_lists["x"].append(pond.x.clone())
            traj_lists["y"].append(pond.y.clone())
            traj_lists["th"].append(pond.th.clone())
            traj_lists["cx"].append(pond.cx.clone())
            traj_lists["cy"].append(pond.cy.clone())
            traj_lists["E"].append(pond.E.clone())
            traj_lists["v_fog"].append(step_info["v_fog"].clone())
            traj_lists["u_season"].append(step_info["u_season"].clone())
            traj_lists["m_log"].append(step_info["m_log"].clone())
            traj_lists["r"].append(r_true.clone())

        # Step 4: First-tick-initialized linear RPE (`r_bar(0) = r_plast(0)`)
        if shuf_t is not None:
            r_plast = shuf_t[:, t if shuf_use_global else step_i]
            if tax_f != 0.0:
                r_plast = r_plast + tax_f
        else:
            r_plast = (r_true + tax_f) if tax_f != 0.0 else r_true

        if t == 0:
            r_bar = r_plast.clone()
        delta = r_plast - r_bar
        if plastic:
            r_bar = r_bar + lam_r_f * delta

        # Step 5: Unified local plasticity update across ALL N_tis neurons
        if plastic:
            rho_sq = rho * rho
            if plast_id == V3_PLAST_HAND:
                w_cand = (
                    (1.0 - eff_lam_w * rho_sq)[:, :, None] * W
                    + eff_eta_w[:, :, None] * torch.tanh(delta[:, None, None] * e)
                )
                w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)
                if upd_node_mask is not None:
                    W = torch.where(upd_node_mask[:, :, None], w_cand, W)
                else:
                    W = w_cand
            else:  # V3_PLAST_MLP (1)
                assert w1_node_pl is not None and w2_node_pl is not None
                active_edge = (e != 0.0) | ((rho[:, :, None] != 0.0) & (W != 0.0))
                if upd_node_mask is not None:
                    active_edge = active_edge & upd_node_mask[:, :, None]
                if bool(active_edge.any().item()):
                    x0 = delta[:, None, None] * e
                    x1 = e
                    x2 = e.abs() * W
                    x3 = rho_sq[:, :, None] * W
                    y_pl = torch.zeros_like(W)
                    for hi in range(V3_PLAST_HID_DIM):
                        pre_h = (
                            (w1_node_pl[:, :, hi, 0:1] * x0 + w1_node_pl[:, :, hi, 1:2] * x1)
                            + w1_node_pl[:, :, hi, 2:3] * x2
                        ) + w1_node_pl[:, :, hi, 3:4] * x3
                        y_pl = y_pl + w2_node_pl[:, :, hi : hi + 1] * torch.tanh(pre_h)
                    w_cand = W + eff_eta_w[:, :, None] * torch.tanh(y_pl)
                    w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)
                    W = torch.where(active_edge, w_cand, W)

        # End-of-tick zero_h_fog boundary (matches CUDA Sync #2 zero-race clearing for next tick t+1)
        if zero_h_fog and (not no_fog):
            hit_fog_next = ((t + 1 + phi_fog_b) % V3_FOG_PERIOD) == 80
            if bool(hit_fog_next.any().item()):
                m2 = hit_fog_next[:, None]
                u[:, :nm] = torch.where(m2, 0.0, u[:, :nm])
                h[:, :nm] = torch.where(m2, 0.0, h[:, :nm])
                p_src[:, V3_P_SENS : V3_P_SENS + nm] = torch.where(
                    m2, 0.0, p_src[:, V3_P_SENS : V3_P_SENS + nm]
                )

    out: dict[str, Any] = pond.summary()
    out["backend"] = "torch"

    if rew_trace is not None:
        out["rew_trace"] = rew_trace

    if traj_lists is not None:
        empty_shapes = {
            "x": (b_size, 0),
            "y": (b_size, 0),
            "th": (b_size, 0),
            "cx": (b_size, 0, v3_pond.V3_N_BLOBS),
            "cy": (b_size, 0, v3_pond.V3_N_BLOBS),
            "E": (b_size, 0, v3_pond.V3_N_BLOBS),
            "v_fog": (b_size, 0),
            "u_season": (b_size, 0),
            "m_log": (b_size, 0, V3_A_PORTS),
            "r": (b_size, 0),
        }
        out["traj"] = {
            k: (torch.stack(v, dim=1).contiguous() if v else torch.empty(empty_shapes[k], dtype=torch.float32, device=dev))
            for k, v in traj_lists.items()
        }

    if return_final_state:
        out["final_state"] = {
            "u": u.contiguous(),
            "h": h.contiguous(),
            "p": p_src.contiguous(),
            "e": e.contiguous(),
            "W": W.contiguous(),
            "r_bar": r_bar.contiguous(),
            "pond_state": pond.get_state(),
        }

    if return_live_stats:
        denom_t = float(max(1, run_ticks))
        denom_h99 = float(max(1, hi99_ticks))
        out["live_stats"] = {
            "alive_frac": ever_active_mid.to(torch.float32).mean(dim=-1),
            "firing_density": (fire_cnt_mid / denom_t).mean(dim=-1),
            "always_1_frac": ((hi99_cnt_mid / denom_h99) > 0.95).to(torch.float32).mean(dim=-1),
            "sat_frac": (sat_cnt_mid / denom_t).mean(dim=-1),
            "neg_neg_frac": neg_neg_pair_cnt / act_pair_cnt.clamp_min(1.0),
            "dw_active_frac": ((W - w_ref_init).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2)),
            "mot_dead_port_frac": (mot_max_abs <= 1e-4).to(torch.float32).mean(dim=-1),
            "mot_alive_frac": (mot_max_abs.amax(dim=-1) > 1e-4).to(torch.float32),
        }

    return out


def _suggest_v3_max_eval_b_fallback(device: torch.device, n_mid: int, gpu_profile: str = "auto") -> int:
    if device.type != "cuda":
        return 64
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    gp = str(gpu_profile).strip().lower()
    is_sm120 = (gp == "sm120") or (gp == "auto" and (int(props.major) >= 12 or int(props.multi_processor_count) >= 100))
    if is_sm120:
        return 3072 if int(n_mid) <= DEFAULT_N_MID else 1536
    return 768 if int(n_mid) <= DEFAULT_N_MID else 384


def run_v3_rollout(
    dev_bufs: dict[str, Any],
    pond_batch: PondBatch,
    *,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    tax_offset: float = 0.0,
    r_shuf_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Unified V3 rollout dispatcher: routes to NVRTC CUDA kernel on CUDA when available, or pure-FP32 PyTorch."""
    _ = gpu_profile
    eff_body = pond_batch.body_mode if body_mode is None else body_mode
    eff_act = dev_bufs.get("act_mode", V3_ACT_BITANH) if act_mode is None else act_mode
    eff_trace = dev_bufs.get("trace_mode", V3_TRACE_DIFF) if trace_mode is None else trace_mode
    eff_plast = dev_bufs.get("plast_mode", V3_PLAST_HAND) if plast_mode is None else plast_mode
    _, body_id = normalize_body_mode(eff_body)
    _, act_id = normalize_act_mode(eff_act)
    _, trace_id = normalize_trace_mode(eff_trace)
    _, plast_id = normalize_plast_mode(eff_plast)

    dev = dev_bufs["nb_pk"].device
    b_req = str(backend).strip().lower()
    k_v3 = None
    use_cuda = False
    if b_req in ("cuda", "nvrtc"):
        if dev.type != "cuda":
            raise RuntimeError(f"backend={backend!r} requested, but tensors are on {dev}")
        k_v3 = _try_import_v3_kernel()
        if k_v3 is None:
            raise ImportError("celltype_v3_kernel.py is not available for backend='cuda'")
        use_cuda = True
    elif b_req == "auto":
        if dev.type == "cuda":
            k_v3 = _try_import_v3_kernel()
            use_cuda = k_v3 is not None
    elif b_req not in ("torch", "pytorch", "cpu"):
        raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'cuda', or 'torch'")

    common_kwargs: dict[str, Any] = {
        "nb_pk": dev_bufs["nb_pk"],
        "node_type": dev_bufs["node_type"].to(torch.int32).contiguous(),
        "W_init": dev_bufs["W0"],
        "n_p4": dev_bufs["n_p4"],
        "g_lam_r": dev_bufs["g_lam_r"],
        "g_lam_pre": dev_bufs["g_lam_pre"],
        "w1_pl": dev_bufs.get("w1_pl"),
        "w2_pl": dev_bufs.get("w2_pl"),
        "n_mid": int(dev_bufs["n_mid"]),
        "body_mode": int(body_id),
        "act_mode": int(act_id),
        "trace_mode": int(trace_id),
        "plast_mode": int(plast_id),
        "plastic": bool(plastic),
        "omit_sens": bool(omit_sens),
        "omit_ctx": bool(omit_ctx),
        "no_fog": bool(no_fog),
        "zero_h_fog": bool(zero_h_fog),
        "freeze_mid_plast": bool(freeze_mid_plast),
        "ablate_inhib": bool(ablate_inhib),
        "tax_offset": float(tax_offset),
        "r_shuf_ext": r_shuf_ext,
        "lesion_mask": lesion_mask,
        "total_ticks": total_ticks,
        "chunk_trials": chunk_trials,
        "return_rew_trace": bool(return_rew_trace),
        "return_traj_stride": int(return_traj_stride),
        "return_final_state": bool(return_final_state),
        "return_live_stats": bool(return_live_stats),
        "init_state": init_state,
    }

    if use_cuda and k_v3 is not None:
        res = k_v3.run_v3_rollout_cuda(pond_batch, gpu_profile=gpu_profile, **common_kwargs)
        res.setdefault("backend", "cuda")
        return res
    return rollout_v3_pytorch(pond_batch, **common_kwargs)


# ---------------------------------------------------------------------------
# Structural Reachability, Live/Ecological Diagnostics & Gen-0 LIF Survival
# ---------------------------------------------------------------------------

def _compute_v3_s2m_active_node_counts(
    *,
    nb_pk: torch.Tensor,          # (B_sub, N_tis, 12) int32 CPU
    cell_type_mid: torch.Tensor,  # (B_sub, n_mid) int32 CPU
    n_mid: int,
) -> tuple[list[int], int]:
    """Compute per-type active on-duty middle-neuron counts `[Exc, Inhib]` on valid `S -> M` paths."""
    b_sub = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    n_src = V3_P_SENS + n_tis
    nb_src = (nb_pk & 0xFFF).to(torch.long)

    b_ar = torch.arange(b_sub, dtype=torch.long)[:, None, None]
    reach_s = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_s[:, :V3_P_SENS] = True
    for _ in range(n_tis):
        src_r = reach_s[b_ar, nb_src]
        tis_new = reach_s[:, V3_P_SENS:] | src_r.any(dim=-1)
        if bool((tis_new == reach_s[:, V3_P_SENS:]).all().item()):
            break
        reach_s[:, V3_P_SENS:] = tis_new

    reach_m = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_m[:, V3_P_SENS + n_mid :] = True
    for _ in range(n_tis):
        recv_active = reach_s[:, V3_P_SENS:] & reach_m[:, V3_P_SENS:]
        edge_active = recv_active[:, :, None].expand(b_sub, n_tis, V3_K_IN)
        src_flat = nb_src.reshape(b_sub, -1)
        act_flat = edge_active.reshape(b_sub, -1).to(torch.int32)
        cnt_m = reach_m.to(torch.int32)
        cnt_m.scatter_add_(1, src_flat, act_flat)
        next_m = cnt_m > 0
        if bool((next_m == reach_m).all().item()):
            break
        reach_m = next_m

    active_mid = reach_s[:, V3_P_SENS : V3_P_SENS + n_mid] & reach_m[:, V3_P_SENS : V3_P_SENS + n_mid]
    counts_per_type = [
        int(round(float(((cell_type_mid == t) & active_mid).sum().item()) / float(max(1, b_sub))))
        for t in range(V3_N_TYPES)
    ]
    return counts_per_type, int(sum(counts_per_type))


@torch.no_grad()
def measure_v3_live_diagnostics(
    dev_bufs: dict[str, Any],
    *,
    pond_batch: PondBatch | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    diag_ticks: int = 240,
    diag_b: int = 4,
    backend: str = "auto",
) -> dict[str, Any]:
    """Compute structural/reachability diagnostics (`mot_types`, `active_s2m_node_counts`) plus live rollout dynamics."""
    n_mid = int(dev_bufs["n_mid"])
    b_size = int(dev_bufs["b_size"])
    nt_all = dev_bufs["node_type"].detach().cpu()
    ct_mid = nt_all[:, :n_mid]
    ct_mot = nt_all[:, n_mid:]
    nb_pk = dev_bufs["nb_pk"].detach().cpu()
    nb_kind = ((nb_pk >> 12) & 0x7).to(torch.long)
    nb_src = (nb_pk & 0xFFF).to(torch.long)
    nb_src_mid = nb_src[:, :n_mid, :]

    tot_mid = max(1, int(ct_mid.numel()))
    node_frac = [round(float((ct_mid == t).sum().item()) / float(tot_mid), 5) for t in range(V3_N_TYPES)]
    tot_tis = max(1, int(nt_all.numel()))
    all_node_frac = [round(float((nt_all == t).sum().item()) / float(tot_tis), 5) for t in range(V3_N_TYPES)]

    tot_edges = max(1, int(nb_kind.numel()))
    edge_frac = [round(float((nb_kind == t).sum().item()) / float(tot_edges), 5) for t in range(V3_N_TYPES)]
    sens_edge_frac = round(float((nb_kind == V3_EDGE_SENS).sum().item()) / float(tot_edges), 5)
    m2_any_cnt = round(float((nb_src >= (V3_P_SENS + n_mid)).sum().item()) / float(max(1, b_size)), 2)

    # 4 sensory organ zones (0..3 A odor, 4..7 B odor, 8..11 wall, 12..15 seasonal ctx)
    zone_types: dict[str, list[float]] = {}
    for z_idx, zname in enumerate(("zone0_A", "zone1_B", "zone2_wall", "zone3_ctx")):
        lo_s, hi_s = 4 * z_idx, 4 * (z_idx + 1)
        in_z = ((nb_src_mid >= lo_s) & (nb_src_mid < hi_s)).any(dim=-1)
        cnt_z = int(in_z.sum().item())
        zone_types[zname] = [
            round(float(((ct_mid == t) & in_z).sum().item()) / float(max(1, cnt_z)), 5)
            for t in range(V3_N_TYPES)
        ]

    reach_b = min(b_size, max(1, int(diag_b)))
    active_s2m_counts, s2m_total_active = _compute_v3_s2m_active_node_counts(
        nb_pk=nb_pk[:reach_b],
        cell_type_mid=ct_mid[:reach_b],
        n_mid=n_mid,
    )

    body_name, body_id = normalize_body_mode(dev_bufs.get("body_mode", 0) if body_mode is None else body_mode)
    act_name, act_id = normalize_act_mode(dev_bufs.get("act_mode", 0) if act_mode is None else act_mode)
    trace_name, trace_id = normalize_trace_mode(dev_bufs.get("trace_mode", 1) if trace_mode is None else trace_mode)
    plast_name, plast_id = normalize_plast_mode(dev_bufs.get("plast_mode", 0) if plast_mode is None else plast_mode)

    stats: dict[str, Any] = {
        "n_mid": n_mid,
        "a_ports": V3_A_PORTS,
        "body_mode": body_name,
        "act_mode": act_name,
        "trace_mode": trace_name,
        "plast_mode": plast_name,
        "allowed_types": list(dev_bufs.get("allowed_types", (0, 1))),
        "s_to_m_shortcuts": int(dev_bufs["s_to_m_shortcuts"]),
        "s_out_min": int(dev_bufs["s_out_min"]),
        "node_frac": node_frac,
        "all_node_frac": all_node_frac,
        "mot_types": [int(x) for x in ct_mot[0].tolist()] if b_size > 0 else [],
        "mot_inhib_frac": round(float((ct_mot == V3_TYPE_INHIB).to(torch.float32).mean().item()), 5) if b_size > 0 else 0.0,
        "edge_frac": edge_frac,
        "sens_edge_frac": sens_edge_frac,
        "m_out_feedback_edges_mean": m2_any_cnt,
        "zone_types": zone_types,
        "active_s2m_node_counts": active_s2m_counts,
        "s2m_total_active": s2m_total_active,
    }

    if pond_batch is not None and b_size > 0 and int(diag_ticks) > 0:
        b_take = min(b_size, max(1, int(diag_b)), int(pond_batch.s0_val.shape[0]))
        k_diag = min(int(diag_ticks), int(pond_batch.total_ticks))
        sub_dev = _slice_v3_dev_bufs(dev_bufs, b_take)
        idx_sub = torch.arange(b_take, dtype=torch.long, device=pond_batch.s0_val.device)
        sub_pond = v3_pond.index_select_pond_batch(pond_batch, idx_sub)

        r_base = run_v3_rollout(
            sub_dev,
            sub_pond,
            body_mode=body_id,
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            plastic=True,
            total_ticks=k_diag,
            return_final_state=True,
            return_live_stats=True,
            backend=backend,
        )
        r_noctx = run_v3_rollout(
            sub_dev,
            sub_pond,
            body_mode=body_id,
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            plastic=True,
            omit_ctx=True,
            total_ticks=k_diag,
            return_final_state=True,
            return_live_stats=False,
            backend=backend,
        )
        if act_id == V3_ACT_LIF:
            h_b = r_base["final_state"]["p"][:, V3_P_SENS : V3_P_SENS + n_mid]
            h_n = r_noctx["final_state"]["p"][:, V3_P_SENS : V3_P_SENS + n_mid]
        else:
            h_b = r_base["final_state"]["h"][:, :n_mid]
            h_n = r_noctx["final_state"]["h"][:, :n_mid]
        num = torch.linalg.vector_norm(h_b - h_n, dim=-1)
        den = torch.linalg.vector_norm(h_b, dim=-1).clamp_min(1e-6)
        ctx_sens_diff = round(float((num / den).mean().item()), 5)

        ls = r_base["live_stats"]
        for lk, lv in ls.items():
            stats[lk] = round(float(lv.float().mean().item()), 5)
        stats["ctx_sens_diff"] = ctx_sens_diff
        stats["diag_ticks"] = k_diag
        stats["diag_b"] = b_take

    return stats


@torch.no_grad()
def measure_v3_gen0_lif_survival(
    *,
    n_pop: int = 192,
    n_mid: int = DEFAULT_N_MID,
    body_mode: str | int = "jelly",
    eval_ticks: int = 160,
    seed: int = 20261214,
    trace_mode: str | int = "diff",
    plast_mode: str | int = "hand",
    device: torch.device | str = "cuda",
    backend: str = "auto",
    gpu_profile: str = "auto",
    assert_gate: bool = False,
) -> dict[str, Any]:
    """Measure gen=0 unified (privilege-free) LIF survival, Goldilocks & healthy-mobility rates on PondWorld.

    Aligned with V2's epileptic criterion `epileptic = (a1 > 0.50) | (rate > 0.85)` where:
      `a1 = (p_mid > 0.95).mean(-1)` and `rate = p_mid.mean(-1)`.
    Stage-0 hard gate thresholds:
      `mid_alive >= 0.40`, `mid_gold >= 0.15`, `mot_alive >= 0.30`, `gold_mob >= 0.08`.
    """
    enforce_pure_fp32()
    t0 = time.perf_counter()
    dev = torch.device(device)
    body_name, body_id = normalize_body_mode(body_mode)
    plast_name, _ = normalize_plast_mode(plast_mode)
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    lo, hi = make_wide_v3_bounds("lif", plast_mode=plast_name)
    pop = v9_ga.sample_wide_lhs(int(n_pop), lo, hi, rng=rng)

    k_eval = max(40, int(eval_ticks))
    pb_single = v3_pond.build_v3_pond_batch(
        [5101],
        body_mode=body_id,
        total_ticks=k_eval,
        polarities=[1.0],
        device=dev,
    )

    mid_alive_all: list[torch.Tensor] = []
    mid_rate_all: list[torch.Tensor] = []
    mid_a1_all: list[torch.Tensor] = []
    mot_alive_all: list[torch.Tensor] = []
    mot_rate_all: list[torch.Tensor] = []
    mot_a1_all: list[torch.Tensor] = []
    mot_dead_port_all: list[torch.Tensor] = []
    mean_speed_all: list[torch.Tensor] = []
    max_abs_p_all: list[torch.Tensor] = []
    eff_mean_all: list[torch.Tensor] = []
    dw_active_all: list[torch.Tensor] = []

    chunk_b = 64 if dev.type == "cuda" else 16
    for s0 in range(0, int(n_pop), chunk_b):
        e0 = min(int(n_pop), s0 + chunk_b)
        c_sz = e0 - s0
        sub_g = pop[s0:e0]
        b_seeds = [70_000 + int(seed) % 1000 + i for i in range(s0, e0)]
        db = develop_v3_batch(
            sub_g,
            birth_seeds=b_seeds,
            n_mid=int(n_mid),
            body_mode=body_id,
            act_mode="lif",
            trace_mode=trace_mode,
            plast_mode=plast_name,
            device=dev,
        )
        pb_c = v3_pond.repeat_pond_batch(pb_single, c_sz)
        res = run_v3_rollout(
            db,
            pb_c,
            body_mode=body_id,
            act_mode="lif",
            trace_mode=trace_mode,
            plast_mode=plast_name,
            plastic=True,
            total_ticks=k_eval,
            return_final_state=True,
            return_live_stats=True,
            gpu_profile=gpu_profile,
            backend=backend,
        )
        p_all = res["final_state"]["p"].detach().cpu()
        p_mid = p_all[:, V3_P_SENS : V3_P_SENS + int(n_mid)]
        p_mot = p_all[:, V3_P_SENS + int(n_mid) :]
        ls = res["live_stats"]

        mid_alive_all.append((ls["alive_frac"].detach().cpu() > 0.01))
        mid_rate_all.append(p_mid.mean(dim=-1))
        mid_a1_all.append((p_mid > 0.95).to(torch.float32).mean(dim=-1))

        mot_alive_all.append((ls["mot_alive_frac"].detach().cpu() > 0.5))
        mot_rate_all.append(p_mot.mean(dim=-1))
        mot_a1_all.append((p_mot > 0.95).to(torch.float32).mean(dim=-1))
        mot_dead_port_all.append(ls["mot_dead_port_frac"].detach().cpu())

        mean_speed_all.append(res["mean_speed"].detach().cpu())
        max_abs_p_all.append(res["max_abs_p"].detach().cpu())
        eff_mean_all.append(res["eff_mean"].detach().cpu())
        dw_active_all.append(((res["final_state"]["W"].detach().cpu() - db["W0"].detach().cpu()).abs().amax(dim=(1, 2)) > 1e-5))

    mid_alive_m = torch.cat(mid_alive_all, dim=0)
    mid_rate_v = torch.cat(mid_rate_all, dim=0)
    mid_a1_v = torch.cat(mid_a1_all, dim=0)
    mot_alive_m = torch.cat(mot_alive_all, dim=0)
    mot_rate_v = torch.cat(mot_rate_all, dim=0)
    mot_a1_v = torch.cat(mot_a1_all, dim=0)
    mot_dead_port_v = torch.cat(mot_dead_port_all, dim=0)
    mean_speed_v = torch.cat(mean_speed_all, dim=0)
    max_abs_p_v = torch.cat(max_abs_p_all, dim=0)
    eff_mean_v = torch.cat(eff_mean_all, dim=0)
    dw_act_m = torch.cat(dw_active_all, dim=0)

    # V2-aligned epileptic criterion: epileptic = (a1 > 0.50) | (rate > 0.85)
    mid_epil_m = (mid_a1_v > 0.50) | (mid_rate_v > 0.85)
    mid_gold_m = mid_alive_m & (~mid_epil_m)

    mot_epil_m = (mot_a1_v > 0.50) | (mot_rate_v > 0.85)
    # Non-cancelling healthy mobility: actual net thrust produces speed > 0.002 & displacement > 0.02
    mobile_m = (mean_speed_v > 0.002) & (max_abs_p_v > 0.02)
    gold_mob_m = mid_gold_m & mot_alive_m & (~mot_epil_m) & mobile_m

    mid_alive = round(float(mid_alive_m.to(torch.float32).mean().item()), 5)
    mid_epil = round(float(mid_epil_m.to(torch.float32).mean().item()), 5)
    mid_gold = round(float(mid_gold_m.to(torch.float32).mean().item()), 5)
    mot_alive = round(float(mot_alive_m.to(torch.float32).mean().item()), 5)
    mot_epil = round(float(mot_epil_m.to(torch.float32).mean().item()), 5)
    mobile_frac = round(float(mobile_m.to(torch.float32).mean().item()), 5)
    gold_mob = round(float(gold_mob_m.to(torch.float32).mean().item()), 5)

    passed = (
        mid_alive >= 0.40
        and mid_gold >= 0.15
        and mot_alive >= 0.30
        and gold_mob >= 0.08
    )
    if assert_gate:
        assert mid_alive >= 0.40, f"gen=0 LIF mid_alive={mid_alive:.3f} < 0.40"
        assert mid_gold >= 0.15, f"gen=0 LIF mid_gold={mid_gold:.3f} < 0.15"
        assert mot_alive >= 0.30, f"gen=0 LIF mot_alive={mot_alive:.3f} < 0.30"
        assert gold_mob >= 0.08, f"gen=0 LIF gold_mob={gold_mob:.3f} < 0.08"

    return {
        "passed": passed,
        "n_pop": int(n_pop),
        "n_mid": int(n_mid),
        "body_mode": body_name,
        "plast_mode": plast_name,
        "eval_ticks": int(k_eval),
        "mid_alive": mid_alive,
        "mid_epil": mid_epil,
        "mid_gold": mid_gold,
        "mot_alive": mot_alive,
        "mot_epil": mot_epil,
        "mobile_frac": mobile_frac,
        "gold_mob": gold_mob,
        "gold_mob_count": int(gold_mob_m.sum().item()),
        "mean_mot_dead_port_frac": round(float(mot_dead_port_v.mean().item()), 5),
        "mean_eff_cost": round(float(eff_mean_v.mean().item()), 5),
        "plastic_active_frac": round(float(dw_act_m.to(torch.float32).mean().item()), 5),
        "mean_p_mid": round(float(mid_rate_v.mean().item()), 5),
        "mean_a1_mid": round(float(mid_a1_v.mean().item()), 5),
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, Blind Eval, 10 Paired Causal Ablations & Extra Exams
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_v3_candidates(
    *,
    cand_vecs: torch.Tensor,            # (C, 150) or (C, 210)
    birth_seeds_reps: list[int],
    pond_batch_dev: PondBatch,          # W worlds on `device`
    body_mode: str | int | None = None,
    act_mode: str | int = "bitanh",
    trace_mode: str | int = "diff",
    plast_mode: str | int | None = None,
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Evaluate 150D / 210D V3 candidates on `PondBatch` by pure unshaped lifetime net reward `j_life`."""
    enforce_pure_fp32()
    dev = pond_batch_dev.s0_val.device if device is None else torch.device(device)
    n_dev = int(pond_batch_dev.s0_val.shape[0])
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    g_dim = int(cand_vecs.shape[-1])
    if g_dim not in (V3_DIM_HAND, V3_DIM_MLP):
        raise ValueError(f"Expected 150D or 210D V3 genome, got shape {tuple(cand_vecs.shape)}")

    eff_body = pond_batch_dev.body_mode if body_mode is None else body_mode
    eff_plast = ("mlp" if g_dim == V3_DIM_MLP else "hand") if plast_mode is None else plast_mode
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    g_f32 = cand_vecs.to(dtype=torch.float32)
    valid_mask = torch.isfinite(g_f32).all(dim=-1)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores
    cand_valid = g_f32[valid_idx]

    w_per_cand = n_reps * n_dev
    k_v3 = _try_import_v3_kernel() if dev.type == "cuda" else None
    if dev.type == "cuda" and k_v3 is not None and hasattr(k_v3, "suggest_v3_max_eval_b"):
        max_eval_b = int(
            k_v3.suggest_v3_max_eval_b(
                gpu_profile=gpu_profile, n_dev=n_dev, n_reps=n_reps, n_mid=n_mid
            )
        )
    else:
        max_eval_b = _suggest_v3_max_eval_b_fallback(dev, n_mid, gpu_profile=gpu_profile)
    max_cands_launch = max(1, max_eval_b // w_per_cand)

    eff_ticks = int(pond_batch_dev.total_ticks) if total_ticks is None else int(total_ticks)
    raw_waves: list[torch.Tensor] = []
    v_tot = int(valid_idx.numel())

    for st in range(0, v_tot, max_cands_launch):
        ed = min(v_tot, st + max_cands_launch)
        c_sub = cand_valid[st:ed]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, g_dim).reshape(b_tot, g_dim).contiguous()
        b_seeds_flat = [
            int(bs) * 31 + w_idx
            for _ in range(k_c)
            for bs in birth_seeds_reps
            for w_idx in range(n_dev)
        ]

        pb_wave = v3_pond.repeat_pond_batch(pond_batch_dev, k_c * n_reps)
        dev_b = develop_v3_batch(
            batched_g,
            birth_seeds=b_seeds_flat,
            n_mid=n_mid,
            allowed_types=allowed_types,
            body_mode=eff_body,
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=eff_plast,
            device=dev,
        )
        res = run_v3_rollout(
            dev_b,
            pb_wave,
            body_mode=eff_body,
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=eff_plast,
            plastic=True,
            total_ticks=eff_ticks,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
        )
        raw_waves.append(res["j_life"].reshape(k_c, w_per_cand).detach())
        del dev_b, res, pb_wave

    raw_all_cpu = torch.cat(raw_waves, dim=0).cpu().to(torch.float32)
    safe_all = torch.nan_to_num(raw_all_cpu, nan=-1e6, posinf=-1e6, neginf=-1e6)
    scores[valid_idx] = safe_all.mean(dim=-1)
    return scores


_ECO_SCALAR_KEYS: tuple[str, ...] = (
    "j_life",
    "s0_score",
    "s1_score",
    "s2_score",
    "min_season",
    "revisit_240",
    "clear_score",
    "fog_score",
    "fog_retain_ratio",
    "selectivity",
    "patches_depleted",
    "mean_speed",
    "wall_frac",
    "eff_mean",
    "max_abs_p",
    "mot_sat_frac",
)


@torch.no_grad()
def eval_v3_on_pond(
    *,
    genome: torch.Tensor,
    pond_batch: PondBatch,
    body_mode: str | int | None = None,
    act_mode: str | int = "bitanh",
    trace_mode: str | int = "diff",
    plast_mode: str | int | None = None,
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    eval_reps: int = 4,
    total_ticks: int | None = None,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    ablate_inhib: bool = False,
    tax_offset: float = 0.0,
    r_shuf_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    return_rew_trace: bool = False,
    return_traj_stride: int = 0,
    return_live_stats: bool = False,
    run_live_diag: bool = False,
    diag_ticks: int = 240,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a single 150D / 210D V3 genome across `pond_batch` x `eval_reps` with any ablation flags."""
    enforce_pure_fp32()
    dev = pond_batch.s0_val.device if device is None else torch.device(device)
    n_w = int(pond_batch.s0_val.shape[0])
    reps = int(eval_reps)
    b_tot = n_w * reps
    g_dim = int(genome.numel())
    eff_body = pond_batch.body_mode if body_mode is None else body_mode
    eff_plast = ("mlp" if g_dim == V3_DIM_MLP else "hand") if plast_mode is None else plast_mode

    g_f32 = genome.to(device=dev, dtype=torch.float32).reshape(g_dim)
    g_bat = g_f32[None, :].expand(b_tot, g_dim).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(reps) for w in range(n_w)]
    pb_rep = v3_pond.repeat_pond_batch(pond_batch, reps)

    dev_b = develop_v3_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=n_mid,
        allowed_types=allowed_types,
        body_mode=eff_body,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=eff_plast,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=dev,
    )
    res = run_v3_rollout(
        dev_b,
        pb_rep,
        body_mode=eff_body,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=eff_plast,
        plastic=plastic,
        omit_sens=omit_sens,
        omit_ctx=omit_ctx,
        no_fog=no_fog,
        zero_h_fog=zero_h_fog,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
        tax_offset=tax_offset,
        r_shuf_ext=r_shuf_ext,
        lesion_mask=lesion_mask,
        total_ticks=total_ticks,
        chunk_trials=chunk_trials,
        return_rew_trace=return_rew_trace,
        return_traj_stride=return_traj_stride,
        return_live_stats=return_live_stats,
        gpu_profile=gpu_profile,
        backend=backend,
    )

    # Derived ecological metrics per organism (b_tot,)
    s0 = res["s0_score"].detach().cpu().to(torch.float64)
    s1 = res["s1_score"].detach().cpu().to(torch.float64)
    s2 = res["s2_score"].detach().cpu().to(torch.float64)
    min_s = torch.minimum(torch.minimum(s0, s1), s2)
    clr = res["clear_score"].detach().cpu().to(torch.float64)
    fog = res["fog_score"].detach().cpu().to(torch.float64)
    fog_ret = torch.where(clr > 1e-6, fog / clr.clamp_min(1e-6), torch.zeros_like(fog))
    food = res["food_sum"].detach().cpu().to(torch.float64)
    pois = res["pois_sum"].detach().cpu().to(torch.float64)
    sel = (food - pois) / (food + pois + 1e-6)

    per_org: dict[str, np.ndarray] = {
        "j_life": res["j_life"].detach().cpu().to(torch.float64).numpy(),
        "s0_score": s0.numpy(),
        "s1_score": s1.numpy(),
        "s2_score": s2.numpy(),
        "min_season": min_s.numpy(),
        "revisit_240": res["revisit_240"].detach().cpu().to(torch.float64).numpy(),
        "clear_score": clr.numpy(),
        "fog_score": fog.numpy(),
        "fog_retain_ratio": fog_ret.numpy(),
        "selectivity": sel.numpy(),
        "patches_depleted": res["patches_depleted"].detach().cpu().to(torch.float64).numpy(),
        "mean_speed": res["mean_speed"].detach().cpu().to(torch.float64).numpy(),
        "wall_frac": res["wall_frac"].detach().cpu().to(torch.float64).numpy(),
        "eff_mean": res["eff_mean"].detach().cpu().to(torch.float64).numpy(),
        "max_abs_p": res["max_abs_p"].detach().cpu().to(torch.float64).numpy(),
        "mot_sat_frac": res["mot_sat_frac"].detach().cpu().to(torch.float64).numpy(),
    }

    per_rep_world: dict[str, list[list[float]]] = {}
    world_means: dict[str, list[float]] = {}
    summary: dict[str, dict[str, float]] = {}
    ddof = 1 if n_w > 1 else 0
    for k in _ECO_SCALAR_KEYS:
        arr2 = per_org[k].reshape(reps, n_w)
        per_rep_world[k] = [[float(arr2[r, w]) for w in range(n_w)] for r in range(reps)]
        wm = arr2.mean(axis=0)
        world_means[k] = [float(x) for x in wm.tolist()]
        summary[k] = {
            "mean": round(float(wm.mean()), 5),
            "std": round(float(np.std(wm, ddof=ddof)), 5),
        }

    live_summary: dict[str, float] = {}
    if return_live_stats and isinstance(res.get("live_stats"), dict):
        live_summary = {
            lk: round(float(lv.detach().cpu().float().mean().item()), 5)
            for lk, lv in res["live_stats"].items()
        }

    dev_stats = measure_v3_live_diagnostics(
        dev_b,
        pond_batch=(pond_batch if run_live_diag else None),
        body_mode=eff_body,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=eff_plast,
        diag_ticks=diag_ticks,
        backend=backend,
    )
    if live_summary:
        for lk, lv in live_summary.items():
            dev_stats[lk] = lv

    out: dict[str, Any] = {
        "summary": summary,
        "world_means": world_means,
        "per_rep_world": per_rep_world,
        "live_stats": live_summary,
        "dev_stats": dev_stats,
        "backend": res.get("backend", backend),
    }
    if return_rew_trace and "rew_trace" in res:
        out["rew_trace"] = res["rew_trace"]
    if return_traj_stride > 0 and "traj" in res:
        out["traj"] = res["traj"]
    return out


@torch.no_grad()
def compute_adult_convergence_profile(
    *,
    genome: torch.Tensor,
    pond_batch: PondBatch,
    body_mode: str | int,
    act_mode: str | int,
    trace_mode: str | int,
    plast_mode: str | int,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V3_T_TOTAL,
    n_segments: int = 12,
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Split a single adult lifetime (default 7,200 ticks -> 12 x 600-tick segments) via `init_state / return_final_state`
    to audit `|W_mid|`, `|W_mot|`, `|dW_seg|`, and per-segment reward convergence.
    """
    dev = pond_batch.s0_val.device if device is None else torch.device(device)
    n_w = min(2, int(pond_batch.s0_val.shape[0]))
    idx_sub = torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device)
    pb_sub = v3_pond.index_select_pond_batch(pond_batch, idx_sub)
    g_dim = int(genome.numel())
    g_bat = genome.to(device=dev, dtype=torch.float32).reshape(1, g_dim).expand(n_w, g_dim).contiguous()
    dev_b = develop_v3_batch(
        g_bat,
        birth_seeds=[88_000 + i for i in range(n_w)],
        n_mid=n_mid,
        body_mode=body_mode,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        device=dev,
    )

    n_seg = max(1, min(int(n_segments), int(total_ticks)))
    base_len = int(total_ticks) // n_seg
    rem_t = int(total_ticks) - base_len * n_seg
    state: dict[str, Any] | None = None
    w_prev = dev_b["W0"].detach().clone()
    t_cur = 0
    rows: list[dict[str, Any]] = []

    for si in range(n_seg):
        seg_t = base_len + (1 if si < rem_t else 0)
        res = run_v3_rollout(
            dev_b,
            pb_sub,
            body_mode=body_mode,
            act_mode=act_mode,
            trace_mode=trace_mode,
            plast_mode=plast_mode,
            plastic=True,
            total_ticks=seg_t,
            return_rew_trace=True,
            return_final_state=True,
            init_state=state,
            backend=backend,
        )
        state = res["final_state"]
        w_cur = state["W"].detach()
        dw = (w_cur - w_prev).abs()
        w_mid = w_cur[:, :n_mid, :].abs()
        w_mot = w_cur[:, n_mid:, :].abs()
        seg_r = float(res["rew_trace"].float().mean().item())
        rows.append(
            {
                "seg": si,
                "t_start": t_cur,
                "t_end": t_cur + seg_t,
                "seg_score": round(seg_r, 5),
                "w_mid_mean_abs": round(float(w_mid.mean().item()), 5),
                "w_mid_max_abs": round(float(w_mid.max().item()), 5),
                "w_mot_mean_abs": round(float(w_mot.mean().item()), 5),
                "w_mot_max_abs": round(float(w_mot.max().item()), 5),
                "dw_seg_mean_abs": round(float(dw.mean().item()), 6),
                "dw_seg_max_abs": round(float(dw.max().item()), 6),
            }
        )
        w_prev = w_cur.clone()
        t_cur += seg_t
    return rows


def _resolve_v3_arm_cfg(
    *,
    arm: str | None,
    body_mode: str | int | None,
    act_mode: str | int | None,
    trace_mode: str | int | None,
    plast_mode: str | int | None,
    genome_dim: int | None = None,
) -> tuple[str, int, str, int, str, int, str, int]:
    if arm is not None:
        sp = parse_v3_arm(arm)
        b_raw = sp.body_mode if body_mode is None else body_mode
        a_raw = sp.act_mode if act_mode is None else act_mode
        t_raw = sp.trace_mode if trace_mode is None else trace_mode
        p_raw = sp.plast_mode if plast_mode is None else plast_mode
    else:
        b_raw = "jelly" if body_mode is None else body_mode
        a_raw = "bitanh" if act_mode is None else act_mode
        t_raw = "diff" if trace_mode is None else trace_mode
        if plast_mode is None:
            p_raw = "mlp" if genome_dim == V3_DIM_MLP else "hand"
        else:
            p_raw = plast_mode
    b_name, b_id = normalize_body_mode(b_raw)
    a_name, a_id = normalize_act_mode(a_raw)
    t_name, t_id = normalize_trace_mode(t_raw)
    p_name, p_id = normalize_plast_mode(p_raw)
    return b_name, b_id, a_name, a_id, t_name, t_id, p_name, p_id


def _compact_traj_dict(
    raw_traj: dict[str, torch.Tensor],
    *,
    world_seeds: list[int],
    polarities: list[float],
    stride: int,
    total_ticks: int,
    max_worlds: int = 2,
) -> dict[str, Any]:
    n_w = min(max_worlds, len(world_seeds))
    out: dict[str, Any] = {
        "schema": "celltype_v3_traj_snapshot_v1",
        "world_seeds": [int(s) for s in world_seeds[:n_w]],
        "polarities": [float(p) for p in polarities[:n_w]],
        "stride": int(stride),
        "total_ticks": int(total_ticks),
        "data": {},
    }
    for k, v in raw_traj.items():
        if isinstance(v, torch.Tensor):
            arr = v[:n_w].detach().cpu().to(torch.float32).numpy()
            out["data"][k] = np.round(arr, 4).tolist()
    return out


@torch.no_grad()
def evaluate_v3_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    eval_seeds: list[int] | tuple[int, ...] = EVAL_WORLD_SEEDS,
    eval_reps: int = 4,
    abl_reps: int = 2,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V3_T_TOTAL,
    run_ablations: bool = True,
    run_live_diag: bool = True,
    run_adult_conv: bool = True,
    diag_ticks: int = 240,
    traj_stride: int = 12,
    traj_worlds: int = 2,
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Full V3 blind evaluation on 20 balanced held-out PondWorlds + 10 strictly paired causal ablations
    (2^20 exact sign-permutation + Holm-Bonferroni) + live/ecological/f_plast/adult-convergence diagnostics.
    """
    enforce_pure_fp32()
    t0 = time.perf_counter()
    g_dim = int(genome.numel())
    b_name, b_id, a_name, a_id, t_name, t_id, p_name, p_id = _resolve_v3_arm_cfg(
        arm=arm,
        body_mode=body_mode,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        genome_dim=g_dim,
    )
    dev = torch.device(device)
    g = genome.to(dtype=torch.float32).detach().cpu().reshape(g_dim)

    seeds_l = [int(s) for s in eval_seeds]
    pols = v3_pond.balanced_polarities(len(seeds_l))
    pb_eval = v3_pond.build_v3_pond_batch(
        seeds_l,
        body_mode=b_id,
        total_ticks=int(total_ticks),
        polarities=pols,
        device=dev,
    )

    e_base = eval_v3_on_pond(
        genome=g,
        pond_batch=pb_eval,
        body_mode=b_id,
        act_mode=a_id,
        trace_mode=t_id,
        plast_mode=p_id,
        n_mid=n_mid,
        eval_reps=eval_reps,
        total_ticks=int(total_ticks),
        plastic=True,
        return_rew_trace=run_ablations,
        return_traj_stride=0,
        return_live_stats=run_live_diag,
        run_live_diag=run_live_diag,
        diag_ticks=diag_ticks,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
    )

    out: dict[str, Any] = {
        "config": {
            "arm": arm,
            "body_mode": b_name,
            "body_mode_id": b_id,
            "act_mode": a_name,
            "act_mode_id": a_id,
            "trace_mode": t_name,
            "trace_mode_id": t_id,
            "plast_mode": p_name,
            "plast_mode_id": p_id,
            "genome_dim": g_dim,
            "n_mid": int(n_mid),
            "a_ports": V3_A_PORTS,
            "total_ticks": int(total_ticks),
            "eval_seeds": seeds_l,
            "polarities": pols,
            "eval_reps": int(eval_reps),
            "abl_reps": int(abl_reps),
        },
        "primary_metric": "j_life",
        "j_life": e_base["summary"]["j_life"]["mean"],
        "eval_7200": e_base["summary"],
        "summary": e_base["summary"],
        "world_means": {k: [round(v, 5) for v in vs] for k, vs in e_base["world_means"].items()},
        "dev_stats": e_base["dev_stats"],
        "live_stats": e_base["live_stats"],
        "f_plast_audit": compute_fplast_audit(g),
        "raw_genome": [round(float(x), 6) for x in g.tolist()],
    }

    # Promote key diagnostic fields to top level for convenient summary/leaderboard extraction
    ds = e_base["dev_stats"]
    for dk in (
        "node_frac",
        "all_node_frac",
        "mot_types",
        "mot_inhib_frac",
        "edge_frac",
        "sens_edge_frac",
        "active_s2m_node_counts",
        "s2m_total_active",
        "alive_frac",
        "firing_density",
        "always_1_frac",
        "sat_frac",
        "neg_neg_frac",
        "dw_active_frac",
        "mot_dead_port_frac",
        "mot_alive_frac",
        "ctx_sens_diff",
    ):
        if dk in ds:
            out[dk] = ds[dk]

    # 10 strictly paired causal ablations (exact 2^n sign-permutation + Holm-Bonferroni)
    if run_ablations:
        n_w = len(seeds_l)
        eff_ar = min(int(abl_reps), int(eval_reps))
        base_jl_abl = np.mean(np.asarray(e_base["per_rep_world"]["j_life"][:eff_ar], dtype=np.float64), axis=0)
        base_fog_abl = np.mean(np.asarray(e_base["per_rep_world"]["fog_score"][:eff_ar], dtype=np.float64), axis=0)
        base_rev_abl = np.mean(np.asarray(e_base["per_rep_world"]["revisit_240"][:eff_ar], dtype=np.float64), axis=0)

        # Build deterministic time-permuted reward streams for `shuf_rew`
        rew_base = e_base["rew_trace"][: eff_ar * n_w].detach().clone()  # (eff_ar * n_w, T)
        shuf_r = torch.empty_like(rew_base)
        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(seed_tag))
        t_len = int(rew_base.shape[1])
        for row_i in range(eff_ar * n_w):
            p_t = torch.randperm(t_len, generator=perm_gen).to(device=rew_base.device)
            shuf_r[row_i] = rew_base[row_i, p_t]

        abl_specs: dict[str, dict[str, Any]] = {
            "no_plast": dict(plastic=False),
            "shuf_rew": dict(r_shuf_ext=shuf_r),
            "omit_sens": dict(omit_sens=True),
            "omit_ctx": dict(omit_ctx=True),
            "no_fog": dict(no_fog=True),
            "zero_h_fog": dict(zero_h_fog=True),
            "freeze_mid_plast": dict(freeze_mid_plast=True),
            "euclid_topo": dict(euclid_topo=True, zero_birth_mu=True),
            "ablate_inhib": dict(ablate_inhib=True),
            "tax_neg005": dict(tax_offset=-0.05),
        }
        assert tuple(abl_specs.keys()) == V3_ABLATIONS

        abl_out: dict[str, Any] = {}
        raw_pvals: dict[str, float] = {}
        for aname, kw in abl_specs.items():
            er = eval_v3_on_pond(
                genome=g,
                pond_batch=pb_eval,
                body_mode=b_id,
                act_mode=a_id,
                trace_mode=t_id,
                plast_mode=p_id,
                n_mid=n_mid,
                eval_reps=eff_ar,
                total_ticks=int(total_ticks),
                run_live_diag=False,
                return_live_stats=False,
                chunk_trials=chunk_trials,
                gpu_profile=gpu_profile,
                backend=backend,
                device=dev,
                **kw,
            )
            arr_jl = np.asarray(er["world_means"]["j_life"], dtype=np.float64)
            diff_jl = arr_jl - base_jl_abl
            p_ex = float(cstats.exact_paired_sign_perm_pvalue(diff_jl))
            raw_pvals[aname] = p_ex

            entry: dict[str, Any] = {
                "j_life": er["summary"]["j_life"]["mean"],
                "delta": round(float(diff_jl.mean()), 5),
                "p_exact": round(p_ex, 6),
                "fog_score": er["summary"]["fog_score"]["mean"],
                "delta_fog": round(float((np.asarray(er["world_means"]["fog_score"], dtype=np.float64) - base_fog_abl).mean()), 5),
                "revisit_240": er["summary"]["revisit_240"]["mean"],
                "delta_revisit_240": round(float((np.asarray(er["world_means"]["revisit_240"], dtype=np.float64) - base_rev_abl).mean()), 5),
                "s2_score": er["summary"]["s2_score"]["mean"],
                "max_abs_p": er["summary"]["max_abs_p"]["mean"],
            }
            if aname == "tax_neg005":
                entry["max_world_abs_diff"] = round(float(np.max(np.abs(diff_jl))), 6)
            abl_out[aname] = entry

        holm_p = cstats.holm_bonferroni_adjust(raw_pvals)
        for aname, ph in holm_p.items():
            abl_out[aname]["p_holm"] = round(float(ph), 6)
        out["ablations"] = abl_out
        out["ablations_7200"] = abl_out

    # Compact representative holdout trajectory snapshot (1 s0=+1 + 1 s0=-1 world, downsampled)
    if int(traj_stride) > 0 and int(traj_worlds) > 0:
        n_tw = min(int(traj_worlds), len(seeds_l))
        idx_tw = torch.arange(n_tw, dtype=torch.long, device=dev)
        pb_tw = v3_pond.index_select_pond_batch(pb_eval, idx_tw)
        e_traj = eval_v3_on_pond(
            genome=g,
            pond_batch=pb_tw,
            body_mode=b_id,
            act_mode=a_id,
            trace_mode=t_id,
            plast_mode=p_id,
            n_mid=n_mid,
            eval_reps=1,
            total_ticks=int(total_ticks),
            return_traj_stride=int(traj_stride),
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
            device=dev,
        )
        if "traj" in e_traj:
            out["traj_snapshot"] = _compact_traj_dict(
                e_traj["traj"],
                world_seeds=seeds_l[:n_tw],
                polarities=pols[:n_tw],
                stride=int(traj_stride),
                total_ticks=int(total_ticks),
                max_worlds=n_tw,
            )

    # 12-segment adult convergence profile
    if run_adult_conv:
        out["adult_convergence"] = compute_adult_convergence_profile(
            genome=g,
            pond_batch=pb_eval,
            body_mode=b_id,
            act_mode=a_id,
            trace_mode=t_id,
            plast_mode=p_id,
            n_mid=n_mid,
            total_ticks=int(total_ticks),
            n_segments=12,
            backend=backend,
            device=dev,
        )

    out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


@torch.no_grad()
def run_v3_extra_exams(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    eval_seeds: list[int] | tuple[int, ...] = EVAL_WORLD_SEEDS,
    eval_reps: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V3_T_TOTAL,
    long_ticks: int = 14400,
    lesion_frac: float = 0.25,
    scale_mids: tuple[int, ...] | list[int] = (384, 768, 1152),
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run Top-4 extended V3 exams:
      1. Zero-shot brain scaling `N_mid in {384, 768, 1152}`;
      2. Zero-shot cross-body transfer (`jelly <-> fish`);
      3. `2x` extended lifetime (`T = 14,400`, anti-saturation check);
      4. `25%` random middle-layer lesion robustness (paired vs intact baseline).
    """
    enforce_pure_fp32()
    t0 = time.perf_counter()
    g_dim = int(genome.numel())
    b_name, b_id, a_name, a_id, t_name, t_id, p_name, p_id = _resolve_v3_arm_cfg(
        arm=arm,
        body_mode=body_mode,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        genome_dim=g_dim,
    )
    dev = torch.device(device)
    g = genome.to(dtype=torch.float32).detach().cpu().reshape(g_dim)
    seeds_l = [int(s) for s in eval_seeds]
    pols = v3_pond.balanced_polarities(len(seeds_l))

    pb_native = v3_pond.build_v3_pond_batch(
        seeds_l, body_mode=b_id, total_ticks=int(total_ticks), polarities=pols, device=dev
    )

    # 1) Zero-shot brain scaling N in {384, 768, 1152}
    scale_res: dict[str, Any] = {}
    base_768_jl: float | None = None
    base_native_wm: np.ndarray | None = None
    for nm in scale_mids:
        e_nm = eval_v3_on_pond(
            genome=g,
            pond_batch=pb_native,
            body_mode=b_id,
            act_mode=a_id,
            trace_mode=t_id,
            plast_mode=p_id,
            n_mid=int(nm),
            eval_reps=int(eval_reps),
            total_ticks=int(total_ticks),
            return_live_stats=True,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
            device=dev,
        )
        jl_val = float(e_nm["summary"]["j_life"]["mean"])
        if int(nm) == DEFAULT_N_MID:
            base_768_jl = jl_val
        if int(nm) == int(n_mid):
            base_native_wm = np.asarray(e_nm["world_means"]["j_life"], dtype=np.float64)
        scale_res[str(int(nm))] = {
            "n_mid": int(nm),
            "j_life": jl_val,
            "s0_score": e_nm["summary"]["s0_score"]["mean"],
            "s1_score": e_nm["summary"]["s1_score"]["mean"],
            "s2_score": e_nm["summary"]["s2_score"]["mean"],
            "revisit_240": e_nm["summary"]["revisit_240"]["mean"],
            "fog_score": e_nm["summary"]["fog_score"]["mean"],
            "clear_score": e_nm["summary"]["clear_score"]["mean"],
            "node_frac": e_nm["dev_stats"]["node_frac"],
            "mot_types": e_nm["dev_stats"]["mot_types"],
            "active_s2m_node_counts": e_nm["dev_stats"]["active_s2m_node_counts"],
            "s_out_min": e_nm["dev_stats"]["s_out_min"],
            "s_to_m_shortcuts": e_nm["dev_stats"]["s_to_m_shortcuts"],
            "live_stats": e_nm["live_stats"],
            "summary": e_nm["summary"],
        }
    if base_768_jl is not None:
        for blk in scale_res.values():
            blk["delta_vs_768"] = round(float(blk["j_life"]) - base_768_jl, 5)

    # 2) Zero-shot cross-body transfer jelly <-> fish
    other_body_id = 1 - b_id
    other_body_name = BODY_MODE_NAMES[other_body_id]
    pb_cross = v3_pond.build_v3_pond_batch(
        seeds_l, body_mode=other_body_id, total_ticks=int(total_ticks), polarities=pols, device=dev
    )
    e_cross = eval_v3_on_pond(
        genome=g,
        pond_batch=pb_cross,
        body_mode=other_body_id,
        act_mode=a_id,
        trace_mode=t_id,
        plast_mode=p_id,
        n_mid=int(n_mid),
        eval_reps=int(eval_reps),
        total_ticks=int(total_ticks),
        return_live_stats=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
    )
    cross_res = {
        "source_body": b_name,
        "target_body": other_body_name,
        "j_life": e_cross["summary"]["j_life"]["mean"],
        "s0_score": e_cross["summary"]["s0_score"]["mean"],
        "s1_score": e_cross["summary"]["s1_score"]["mean"],
        "s2_score": e_cross["summary"]["s2_score"]["mean"],
        "revisit_240": e_cross["summary"]["revisit_240"]["mean"],
        "fog_score": e_cross["summary"]["fog_score"]["mean"],
        "clear_score": e_cross["summary"]["clear_score"]["mean"],
        "live_stats": e_cross["live_stats"],
        "summary": e_cross["summary"],
    }

    # 3) 2x extended lifetime (T = 14,400)
    pb_long = v3_pond.build_v3_pond_batch(
        seeds_l, body_mode=b_id, total_ticks=int(long_ticks), polarities=pols, device=dev
    )
    long_reps = min(2, int(eval_reps))
    e_long = eval_v3_on_pond(
        genome=g,
        pond_batch=pb_long,
        body_mode=b_id,
        act_mode=a_id,
        trace_mode=t_id,
        plast_mode=p_id,
        n_mid=int(n_mid),
        eval_reps=long_reps,
        total_ticks=int(long_ticks),
        return_rew_trace=True,
        return_live_stats=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
    )
    half_t = int(long_ticks) // 2
    rt_long = e_long["rew_trace"]
    first_half = round(float(rt_long[:, :half_t].float().mean().item()), 5) if half_t > 0 else 0.0
    second_half = round(float(rt_long[:, half_t:].float().mean().item()), 5) if half_t < int(long_ticks) else 0.0
    long_res = {
        "total_ticks": int(long_ticks),
        "j_life": e_long["summary"]["j_life"]["mean"],
        "first_half_score": first_half,
        "second_half_score": second_half,
        "second_minus_first": round(second_half - first_half, 5),
        "s0_score": e_long["summary"]["s0_score"]["mean"],
        "s1_score": e_long["summary"]["s1_score"]["mean"],
        "s2_score": e_long["summary"]["s2_score"]["mean"],
        "revisit_240": e_long["summary"]["revisit_240"]["mean"],
        "fog_score": e_long["summary"]["fog_score"]["mean"],
        "patches_depleted": e_long["summary"]["patches_depleted"]["mean"],
        "live_stats": e_long["live_stats"],
        "summary": e_long["summary"],
    }

    # 4) 25% random middle-layer lesion robustness
    b_les = len(seeds_l) * int(eval_reps)
    n_les = max(1, int(round(float(lesion_frac) * int(n_mid))))
    l_gen = torch.Generator(device="cpu").manual_seed(777_000 + int(seed_tag) * 97 + int(n_mid))
    l_mask = torch.zeros((b_les, int(n_mid)), dtype=torch.bool)
    for bi in range(b_les):
        l_mask[bi, torch.randperm(int(n_mid), generator=l_gen)[:n_les]] = True
    l_mask = l_mask.to(device=dev)

    e_les = eval_v3_on_pond(
        genome=g,
        pond_batch=pb_native,
        body_mode=b_id,
        act_mode=a_id,
        trace_mode=t_id,
        plast_mode=p_id,
        n_mid=int(n_mid),
        eval_reps=int(eval_reps),
        total_ticks=int(total_ticks),
        lesion_mask=l_mask,
        return_live_stats=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
    )
    les_wm = np.asarray(e_les["world_means"]["j_life"], dtype=np.float64)
    les_res: dict[str, Any] = {
        "lesion_frac": float(lesion_frac),
        "n_lesioned": int(n_les),
        "j_life": e_les["summary"]["j_life"]["mean"],
        "s0_score": e_les["summary"]["s0_score"]["mean"],
        "s1_score": e_les["summary"]["s1_score"]["mean"],
        "s2_score": e_les["summary"]["s2_score"]["mean"],
        "fog_score": e_les["summary"]["fog_score"]["mean"],
        "live_stats": e_les["live_stats"],
        "summary": e_les["summary"],
    }
    if base_native_wm is not None:
        diff_les = les_wm - base_native_wm
        les_res["delta_vs_intact"] = round(float(diff_les.mean()), 5)
        les_res["p_exact_vs_intact"] = round(float(cstats.exact_paired_sign_perm_pvalue(diff_les)), 6)
        base_m = float(base_native_wm.mean())
        les_res["retention_ratio"] = round(float(les_wm.mean()) / base_m, 5) if base_m > 1e-6 else None

    return {
        "arm": arm,
        "body": b_name,
        "act": a_name,
        "trace": t_name,
        "plast": p_name,
        "n_mid": int(n_mid),
        "brain_scaling": scale_res,
        "cross_body": cross_res,
        "extended_life": long_res,
        "lesion_25": les_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


eval_v3_extra_exams = run_v3_extra_exams


# ---------------------------------------------------------------------------
# Stage-0 Parity (`verify_v3_cuda_parity`) & Full Preflight (`preflight_verify_v3`)
# ---------------------------------------------------------------------------

def _make_preflight_v3_genomes(
    n: int = 4,
    *,
    act_mode: str = "bitanh",
    plast_mode: str = "hand",
    seed: int = 20261214,
) -> torch.Tensor:
    """Deterministic healthy Exc/Inhib 150D/210D V3 genomes for parity and Stage-0 invariant testing."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    act_name, _ = normalize_act_mode(act_mode)
    plast_name, pid = normalize_plast_mode(plast_mode)
    lo, hi = make_wide_v3_bounds(act_name, plast_name)
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    gs = init_v3_genome(act_name, plast_name)[None, :].repeat(n, 1)

    if act_name == "bitanh":
        sw_exc, lu_exc = 0.50, 0.5
    elif act_name == "postanh":
        sw_exc, lu_exc = 1.05, 0.5
    else:  # lif
        sw_exc, lu_exc = 2.80, -0.5

    gs[:, 0] = _logit(0.08)   # lam_r
    gs[:, 1] = 0.0            # gamma_d = 1.0
    gs[:, 2] = _logit(0.35)   # lam_pre

    eta_base = 0.025
    p5_exc = torch.tensor([math.log(sw_exc), lu_exc, math.log(eta_base), _logit(0.20), _logit(0.01)], dtype=torch.float32)
    p5_inh = torch.tensor([math.log(sw_exc * 0.50), lu_exc - 0.1, math.log(eta_base * 0.8), _logit(0.20), _logit(0.01)], dtype=torch.float32)
    gs[:, 3:8] = p5_exc[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)
    gs[:, 8:13] = p5_inh[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)

    # Block 1: g_cell producing mixed Exc (~70%) and Inhib (~30%) across both middle AND right-wall motors
    w1_c = torch.zeros((n, 6, 4), dtype=torch.float32)
    w1_c[:, 0, 0] = 1.6
    w1_c[:, 1, 1] = 1.8
    w1_c[:, 2, 2] = 1.8
    w1_c[:, 3, 3] = 1.6
    w1_c[:, 4, 0] = 1.2
    w1_c[:, 4, 3] = -1.2
    w1_c[:, 5, 1] = -1.2
    w1_c[:, 5, 2] = 1.2
    w2_c = torch.zeros((n, 3, 6), dtype=torch.float32)
    w2_c[:, 0, 0] = 1.2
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
    gs[:, OFF_WNODE:OFF_WTYPE] = g_lhs[:, OFF_WNODE:OFF_WTYPE] * 0.20
    # Use y/z axes so right-wall 2x2 motors naturally differentiate into BOTH Exc and Inhib!
    gs[:, OFF_WTYPE:OFF_BTYPE] = torch.tensor([0.6, 1.4, -0.5], dtype=torch.float32)[None, :].expand(n, 3)
    gs[:, OFF_BTYPE] = -0.55

    # Block 2: moderate f_wire
    gs[:, OFF_WIRE:OFF_PLAST] = g_lhs[:, OFF_WIRE:OFF_PLAST] * 0.35

    # Block 3 (`mlp` only): non-explosive shared base + small Exc/Inhib residuals
    if pid == V3_PLAST_MLP:
        w1_b = torch.tensor(
            [
                [0.75,  0.15,  0.00,  0.00],
                [0.10,  0.55, -0.25,  0.00],
                [0.00,  0.00,  0.60, -0.45],
                [0.20, -0.15,  0.15,  0.65],
            ],
            dtype=torch.float32,
        )
        w2_b = torch.tensor([0.55, 0.25, -0.20, -0.30], dtype=torch.float32)
        gs[:, OFF_PLAST_BASE : OFF_PLAST_BASE + 16] = w1_b.reshape(1, 16).expand(n, 16) + 0.06 * torch.randn((n, 16), generator=rng)
        gs[:, OFF_PLAST_BASE + 16 : OFF_PLAST_DEXC] = w2_b[None, :].expand(n, 4) + 0.04 * torch.randn((n, 4), generator=rng)
        gs[:, OFF_PLAST_DEXC:V3_DIM_MLP] = 0.08 * torch.randn((n, 40), generator=rng)
    return gs


@torch.no_grad()
def verify_v3_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Exhaustive 24-arm PyTorch vs On-Chip CUDA bit/FP32 parity gate:
      - Covers ALL 24 arms (`2 bodies x 3 act x 2 trace x 2 plast`)
      - Forces SplitMix32 patch depletion & respawn on both backends to prove bit-exact respawn coordinates
      - Checks chunk state continuation (`chunk_state_diff == 0.0`)
      - Checks all key ablation flags (`no_plast, shuf_rew, omit_sens, omit_ctx, no_fog, zero_h_fog,
        freeze_mid_plast, ablate_inhib, tax_neg005, lesion_mask`) & live stats / traj parity.
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    assert dev.type == "cuda" and torch.cuda.is_available(), "verify_v3_cuda_parity requires CUDA"
    k_v3 = _try_import_v3_kernel()
    assert k_v3 is not None, "celltype_v3_kernel.py not found"

    t0 = time.perf_counter()
    max_pos_diff = 0.0
    max_rew_diff = 0.0
    max_w_diff = 0.0
    max_chunk_diff = 0.0
    max_respawn_diff = 0.0
    arm_reports: dict[str, dict[str, float]] = {}

    seeds4 = [5101, 5102, 5103, 5104]
    pols4 = v3_pond.balanced_polarities(4)

    for arm in ALL_V3_ARMS:
        sp = parse_v3_arm(arm)
        _, b_id = normalize_body_mode(sp.body_mode)
        _, a_id = normalize_act_mode(sp.act_mode)
        _, t_id = normalize_trace_mode(sp.trace_mode)
        _, p_id = normalize_plast_mode(sp.plast_mode)

        pb = v3_pond.build_v3_pond_batch(seeds4, body_mode=b_id, total_ticks=int(n_ticks), polarities=pols4, device=dev)
        # Place blob 0 at origin with E=0.152 on world 0 so SplitMix32 respawn & 17-tick regrowth always trigger!
        pb_resp = pb.clone()
        pb_resp.init_cx[0, 0] = 0.0
        pb_resp.init_cy[0, 0] = 0.0
        pb_resp.init_E[0, 0] = 0.152

        g4 = _make_preflight_v3_genomes(n=4, act_mode=sp.act_mode, plast_mode=sp.plast_mode, seed=20261214)
        db = develop_v3_batch(
            g4,
            birth_seeds=[101, 102, 103, 104],
            n_mid=int(n_mid),
            body_mode=b_id,
            act_mode=a_id,
            trace_mode=t_id,
            plast_mode=p_id,
            device=dev,
        )

        r_pt = run_v3_rollout(
            db, pb_resp, total_ticks=int(n_ticks), plastic=True,
            return_rew_trace=True, return_traj_stride=12, return_final_state=True, return_live_stats=True,
            backend="torch",
        )
        r_cu = run_v3_rollout(
            db, pb_resp, total_ticks=int(n_ticks), plastic=True,
            return_rew_trace=True, return_traj_stride=12, return_final_state=True, return_live_stats=True,
            gpu_profile=gpu_profile, backend="cuda",
        )

        # Compare positions, rewards, final W, respawned patch coords
        fs_pt = r_pt["final_state"]
        fs_cu = r_cu["final_state"]
        ps_pt = fs_pt["pond_state"]
        ps_cu = fs_cu["pond_state"]
        d_pos = max(
            float((ps_pt["x"] - ps_cu["x"]).abs().max().item()),
            float((ps_pt["y"] - ps_cu["y"]).abs().max().item()),
        )
        d_rew = float((r_pt["rew_trace"] - r_cu["rew_trace"]).abs().max().item())
        d_w = float((fs_pt["W"] - fs_cu["W"]).abs().max().item())
        d_resp = max(
            float((ps_pt["cx"] - ps_cu["cx"]).abs().max().item()),
            float((ps_pt["cy"] - ps_cu["cy"]).abs().max().item()),
        )
        d_live = max(
            float((r_pt["live_stats"][lk] - r_cu["live_stats"][lk]).abs().max().item())
            for lk in r_pt["live_stats"]
        )

        # Chunk continuation check on CUDA (split into 2 chunks vs single shot)
        k_half = int(n_ticks) // 2
        c1 = run_v3_rollout(
            db, pb_resp, total_ticks=k_half, plastic=True, return_final_state=True,
            gpu_profile=gpu_profile, backend="cuda",
        )
        c2 = run_v3_rollout(
            db, pb_resp, total_ticks=int(n_ticks) - k_half, plastic=True,
            init_state=c1["final_state"], return_final_state=True,
            gpu_profile=gpu_profile, backend="cuda",
        )
        d_chk = max(
            float((c2["j_life"] - r_cu["j_life"]).abs().max().item()),
            float((c2["final_state"]["W"] - fs_cu["W"]).abs().max().item()),
            float((c2["final_state"]["pond_state"]["x"] - ps_cu["x"]).abs().max().item()),
            float((c2["final_state"]["pond_state"]["cx"] - ps_cu["cx"]).abs().max().item()),
        )

        assert float(r_pt["patches_depleted"][0].item()) >= 1.0, f"Expected SplitMix32 respawn on world 0 ({arm})"
        assert float(r_cu["patches_depleted"][0].item()) == float(r_pt["patches_depleted"][0].item())
        assert d_pos < 1e-5, f"CUDA parity FAIL ({arm}): pos_diff={d_pos}"
        assert d_rew < 1e-5, f"CUDA parity FAIL ({arm}): rew_diff={d_rew}"
        assert d_w < 1e-5, f"CUDA parity FAIL ({arm}): W_diff={d_w}"
        assert d_resp < 1e-5, f"CUDA parity FAIL ({arm}): respawn_diff={d_resp}"
        assert d_live < 1e-5, f"CUDA parity FAIL ({arm}): live_diff={d_live}"
        assert d_chk == 0.0, f"CUDA chunk parity FAIL ({arm}): chunk_diff={d_chk}"

        max_pos_diff = max(max_pos_diff, d_pos)
        max_rew_diff = max(max_rew_diff, d_rew)
        max_w_diff = max(max_w_diff, d_w)
        max_respawn_diff = max(max_respawn_diff, d_resp)
        max_chunk_diff = max(max_chunk_diff, d_chk)
        arm_reports[arm] = {
            "pos_diff": d_pos,
            "rew_diff": d_rew,
            "w_diff": d_w,
            "respawn_diff": d_resp,
            "live_diff": d_live,
            "chunk_diff": d_chk,
        }
        if verbose:
            print(
                f"  [PARITY {arm:29s}] pos={d_pos:.1e} rew={d_rew:.1e} W={d_w:.1e} "
                f"resp={d_resp:.1e} live={d_live:.1e} chunk={d_chk:.1e} PASS",
                flush=True,
            )

    # Extra ablation-switch parity sweep (on jelly/fish x mlp/hand with all switches + lesion_mask)
    abl_max_diff = 0.0
    rng_ab = torch.Generator(device="cpu").manual_seed(20261215)
    for arm_ab in ("v3_jelly_bitanh_diff_mlp", "v3_fish_lif_state_mlp", "v3_fish_postanh_diff_hand"):
        sp = parse_v3_arm(arm_ab)
        _, b_id = normalize_body_mode(sp.body_mode)
        _, a_id = normalize_act_mode(sp.act_mode)
        _, t_id = normalize_trace_mode(sp.trace_mode)
        _, p_id = normalize_plast_mode(sp.plast_mode)
        pb_ab = v3_pond.build_v3_pond_batch(seeds4, body_mode=b_id, total_ticks=int(n_ticks), polarities=pols4, device=dev)
        g4 = _make_preflight_v3_genomes(n=4, act_mode=sp.act_mode, plast_mode=sp.plast_mode, seed=20261214)
        db = develop_v3_batch(g4, birth_seeds=[201, 202, 203, 204], n_mid=int(n_mid), body_mode=b_id, act_mode=a_id, trace_mode=t_id, plast_mode=p_id, device=dev)
        shuf_ext = torch.randn((4, int(n_ticks)), generator=rng_ab, dtype=torch.float32).to(dev) * 0.2
        les_m = (torch.rand((4, int(n_mid)), generator=rng_ab) < 0.25).to(dev)
        switch_cases = (
            dict(plastic=False),
            dict(omit_sens=True),
            dict(omit_ctx=True),
            dict(no_fog=True),
            dict(zero_h_fog=True),
            dict(freeze_mid_plast=True),
            dict(ablate_inhib=True),
            dict(tax_offset=-0.05),
            dict(r_shuf_ext=shuf_ext),
            dict(lesion_mask=les_m),
        )
        for sw_kw in switch_cases:
            rp = run_v3_rollout(db, pb_ab, total_ticks=int(n_ticks), return_rew_trace=True, return_final_state=True, backend="torch", **sw_kw)
            rc = run_v3_rollout(db, pb_ab, total_ticks=int(n_ticks), return_rew_trace=True, return_final_state=True, gpu_profile=gpu_profile, backend="cuda", **sw_kw)
            d_ab = max(
                float((rp["rew_trace"] - rc["rew_trace"]).abs().max().item()),
                float((rp["final_state"]["W"] - rc["final_state"]["W"]).abs().max().item()),
                float((rp["final_state"]["pond_state"]["x"] - rc["final_state"]["pond_state"]["x"]).abs().max().item()),
            )
            assert d_ab < 1e-5, f"CUDA ablation parity FAIL ({arm_ab}, {list(sw_kw.keys())}): diff={d_ab}"
            abl_max_diff = max(abl_max_diff, d_ab)

    return {
        "passed": True,
        "n_arms": len(ALL_V3_ARMS),
        "max_pos_diff": max_pos_diff,
        "max_rew_diff": max_rew_diff,
        "max_W_diff": max_w_diff,
        "max_respawn_diff": max_respawn_diff,
        "max_ablation_diff": abl_max_diff,
        "chunk_state_diff": max_chunk_diff,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "arms": arm_reports,
    }


@torch.no_grad()
def preflight_verify_v3(
    device: torch.device | str = "cuda",
    *,
    gpu_profile: str = "auto",
    n_mid: int = 192,
    scale_mids: tuple[int, ...] = (384, 768, 1152),
    check_cuda_parity: bool = True,
    check_pond_baselines: bool = True,
    check_lif_gen0_survival: bool = True,
    lif_survival_pop: int = 192,
) -> dict[str, Any]:
    """Stage-0 hard gate preflight for Celltype Graph V3 (all invariants in `celltype-graph-v3.md` Section 5.3)."""
    enforce_pure_fp32()
    t0 = time.perf_counter()
    dev = torch.device(device)
    props_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    k_v3 = _try_import_v3_kernel() if dev.type == "cuda" else None
    run_backend = "cuda" if k_v3 is not None else "torch"

    print(
        f"\n=== PREFLIGHT CELLTYPE V3 (150D hand / 210D shared+2res mlp | 24 arms | device={dev} [{props_name}] | backend={run_backend}) ===",
        flush=True,
    )
    report: dict[str, Any] = {"passed": False, "device": str(dev), "gpu_name": props_name, "backend": run_backend}

    # 1) 150D/210D topology zero-degeneracy + 210D double plasticity zero-degeneracy
    for pm_name in PLAST_MODE_NAMES:
        g_deg = make_zero_degen_v3_genome(plast_mode=pm_name)
        assert int(g_deg.numel()) == get_v3_dim(pm_name)
        d_full = develop_v3_batch(g_deg, birth_seeds=[42], n_mid=n_mid, plast_mode=pm_name, device=dev)
        d_euc = develop_v3_batch(g_deg, birth_seeds=[42], n_mid=n_mid, plast_mode=pm_name, euclid_topo=True, zero_birth_mu=True, device=dev)
        assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
        assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
        assert bool((d_full["node_type"] == V3_TYPE_EXC).all().item())  # ALL N_tis including right-wall motors!
        assert d_full["s_to_m_shortcuts"] == 0 and d_full["s_out_min"] >= 1
        nb_k = (d_full["nb_pk"] >> 12) & 0x7
        assert float(d_full["W0"][nb_k != V3_EDGE_SENS].min().item()) >= 0.0

    # 210D double degeneracy: (a) Delta=0 -> pure shared; (b) W2_base=dW2=0 -> no_plast
    g_210 = _make_preflight_v3_genomes(n=1, act_mode="bitanh", plast_mode="mlp", seed=20261214)[0]
    g_sh = make_shared_only_v3_genome(g_210)
    dec_sh = decode_v3_genomes(g_sh)
    assert float((dec_sh["W1_pl"][0] - dec_sh["W1_pl"][1]).abs().max().item()) == 0.0
    assert float((dec_sh["W2_pl"][0] - dec_sh["W2_pl"][1]).abs().max().item()) == 0.0
    assert float((dec_sh["W1_pl"][0] - dec_sh["W1_pl_base"]).abs().max().item()) == 0.0

    g_w2z = g_210.clone()
    g_w2z[OFF_PLAST_BASE + 16 : OFF_PLAST_BASE + 20] = 0.0
    g_w2z[OFF_PLAST_DEXC + 16 : OFF_PLAST_DEXC + 20] = 0.0
    g_w2z[OFF_PLAST_DINHIB + 16 : OFF_PLAST_DINHIB + 20] = 0.0
    pb_1 = v3_pond.build_v3_pond_batch([5101], body_mode=V3_BODY_JELLY, total_ticks=40, polarities=[1.0], device=dev)
    db_w2z = develop_v3_batch(g_w2z, birth_seeds=[606], n_mid=n_mid, body_mode="jelly", act_mode="bitanh", trace_mode="diff", plast_mode="mlp", device=dev)
    r_z_pl = run_v3_rollout(db_w2z, pb_1, total_ticks=40, plastic=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
    r_z_np = run_v3_rollout(db_w2z, pb_1, total_ticks=40, plastic=False, return_rew_trace=True, return_final_state=True, backend=run_backend)
    assert float((r_z_pl["final_state"]["W"] - r_z_np["final_state"]["W"]).abs().max().item()) == 0.0
    assert float((r_z_pl["rew_trace"] - r_z_np["rew_trace"]).abs().max().item()) == 0.0
    print("  [1] 150D/210D topology + double plasticity zero-degeneracy (Delta=0 shared & W2==0 -> no_plast): PASS", flush=True)

    # 2) Privilege-free unified motor neuron verification (M->I / M->M Dale & 2-type f_plast isolation)
    db_u = develop_v3_batch(g_210, birth_seeds=[707], n_mid=n_mid, body_mode="jelly", act_mode="postanh", trace_mode="diff", plast_mode="mlp", device=dev)
    nt_u = db_u["node_type"][0]
    assert set(int(x) for x in nt_u.unique().tolist()).issubset({V3_TYPE_EXC, V3_TYPE_INHIB})
    assert bool((db_u["cell_type_src"][0, V3_P_SENS:] == nt_u).all().item())
    assert bool((db_u["cell_type_src"][0, :V3_P_SENS] == V3_EDGE_SENS).all().item())
    nb_src_u = (db_u["nb_pk"][0] & 0xFFF).to(torch.long)
    nb_kind_u = ((db_u["nb_pk"][0] >> 12) & 0x7).to(torch.long)
    m_fb_mask = nb_src_u >= (V3_P_SENS + n_mid)
    if bool(m_fb_mask.any().item()):
        m_src_types = nt_u[nb_src_u[m_fb_mask] - V3_P_SENS].to(torch.long)
        assert bool((nb_kind_u[m_fb_mask] == m_src_types).all().item()), "M->I/M->M edge_kind must equal source node_type!"
        assert float(db_u["W0"][0][m_fb_mask].min().item()) >= 0.0, "M->I/M->M edge violated Dale >= 0!"
    print("  [2] Privilege-free unified motor neurons (g_cell 2-type, M->I/M->M Dale >= 0, zero mot5): PASS", flush=True)

    # 3) All 24 arms: dark room omit_sens == 0, Dale >= 0, tax_neg005, dual_perm == 0.0, chunk == 0.0
    rng = torch.Generator(device="cpu").manual_seed(20261214)
    tau_s = torch.randperm(V3_P_SENS, generator=rng).to(dev)
    tau_m = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=dev)
    k_p = 48
    seeds4 = [5101, 5102, 5103, 5104]
    pols4 = v3_pond.balanced_polarities(4)
    pb_by_body = {
        bm: v3_pond.build_v3_pond_batch(seeds4, body_mode=bm, total_ticks=k_p, polarities=pols4, device=dev)
        for bm in (V3_BODY_JELLY, V3_BODY_FISH)
    }
    pb_perm_by_body = {
        bm: v3_pond.permute_pond_batch_ports(pb_by_body[bm], tau_s, tau_m)
        for bm in (V3_BODY_JELLY, V3_BODY_FISH)
    }
    inv_tm = torch.argsort(tau_m)
    tis_gather = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + inv_tm], dim=0)

    arm_checks: dict[str, dict[str, float]] = {}
    for arm in ALL_V3_ARMS:
        sp = parse_v3_arm(arm)
        _, b_id = normalize_body_mode(sp.body_mode)
        _, a_id = normalize_act_mode(sp.act_mode)
        _, t_id = normalize_trace_mode(sp.trace_mode)
        _, p_id = normalize_plast_mode(sp.plast_mode)

        pb = pb_by_body[b_id]
        pb_p = pb_perm_by_body[b_id]
        g4 = _make_preflight_v3_genomes(n=4, act_mode=sp.act_mode, plast_mode=sp.plast_mode, seed=20261214)
        db = develop_v3_batch(
            g4, birth_seeds=[101, 102, 103, 104], n_mid=n_mid,
            body_mode=b_id, act_mode=a_id, trace_mode=t_id, plast_mode=p_id, device=dev,
        )
        nb_k = (db["nb_pk"] >> 12) & 0x7
        is_dale = nb_k != V3_EDGE_SENS
        assert float(db["W0"][is_dale].min().item()) >= 0.0

        # 3a) Dark room omit_sens: m==0, pos==(0,0), r==0, dW==0
        r_dk = run_v3_rollout(db, pb, total_ticks=k_p, plastic=True, omit_sens=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
        assert float(r_dk["final_state"]["h"].abs().max().item()) == 0.0
        assert float(r_dk["max_abs_p"].abs().max().item()) == 0.0
        assert float(r_dk["rew_trace"].abs().max().item()) == 0.0
        assert float((r_dk["final_state"]["W"] - db["W0"]).abs().max().item()) == 0.0

        # 3b) Normal rollout: strict Dale >= 0 & non-vacuous plasticity
        r_b0 = run_v3_rollout(db, pb, total_ticks=k_p, plastic=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
        assert float(r_b0["final_state"]["W"][is_dale].min().item()) >= 0.0
        assert float((r_b0["final_state"]["W"] - db["W0"]).abs().max().item()) > 0.0

        # 3c) tax_neg005 exact shift invariance
        r_tx = run_v3_rollout(db, pb, total_ticks=k_p, plastic=True, tax_offset=-0.05, return_rew_trace=True, return_final_state=True, backend=run_backend)
        tax_w_diff = float((r_b0["final_state"]["W"] - r_tx["final_state"]["W"]).abs().max().item())
        tax_pos_diff = max(
            float((r_b0["final_state"]["pond_state"]["x"] - r_tx["final_state"]["pond_state"]["x"]).abs().max().item()),
            float((r_b0["final_state"]["pond_state"]["y"] - r_tx["final_state"]["pond_state"]["y"]).abs().max().item()),
        )
        assert tax_w_diff < 1e-5 and tax_pos_diff < 1e-5, (arm, tax_w_diff, tax_pos_diff)

        # 3d) Bit-exact dual_perm == 0.0 (both jelly and fish, arbitrary S_16 x S_4!)
        db_p = permute_v3_dev_bufs(db, tau_s=tau_s, tau_m=tau_m)
        r_dp = run_v3_rollout(db_p, pb_p, total_ticks=k_p, plastic=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
        dp_pos = max(
            float((r_b0["final_state"]["pond_state"]["x"] - r_dp["final_state"]["pond_state"]["x"]).abs().max().item()),
            float((r_b0["final_state"]["pond_state"]["y"] - r_dp["final_state"]["pond_state"]["y"]).abs().max().item()),
        )
        dp_rew = float((r_b0["rew_trace"] - r_dp["rew_trace"]).abs().max().item())
        dp_h = float((r_b0["final_state"]["h"][:, tis_gather] - r_dp["final_state"]["h"]).abs().max().item())
        dp_w = float((r_b0["final_state"]["W"][:, tis_gather, :] - r_dp["final_state"]["W"]).abs().max().item())
        assert dp_pos == 0.0 and dp_rew == 0.0 and dp_h == 0.0 and dp_w == 0.0, (arm, dp_pos, dp_rew, dp_h, dp_w)

        # 3e) Chunk boundary parity == 0.0
        c1 = run_v3_rollout(db, pb, total_ticks=k_p // 2, plastic=True, return_final_state=True, backend=run_backend)
        c2 = run_v3_rollout(db, pb, total_ticks=k_p - k_p // 2, plastic=True, init_state=c1["final_state"], return_final_state=True, backend=run_backend)
        chk_diff = max(
            float((c2["j_life"] - r_b0["j_life"]).abs().max().item()),
            float((c2["final_state"]["W"] - r_b0["final_state"]["W"]).abs().max().item()),
        )
        assert chk_diff == 0.0, (arm, chk_diff)

        arm_checks[arm] = {
            "tax_w_diff": tax_w_diff,
            "dp_pos": dp_pos,
            "dp_rew": dp_rew,
            "dp_h": dp_h,
            "dp_w": dp_w,
            "chunk_diff": chk_diff,
        }
    print(f"  [3] All 24 arms: dark=0.0, Dale>=0, tax_neg005<1e-5, dual_perm==0.0, chunk==0.0 PASS", flush=True)

    # 4) Inversion-twin symmetry theorem (no_plast): exact zero expected field reward, total <= 0
    for bm in (V3_BODY_JELLY, V3_BODY_FISH):
        pb_w = pb_by_body[bm]
        pb_w_flip = v3_pond.flip_pond_batch_polarity(pb_w)
        for act_n in ACT_MODE_NAMES:
            g4 = _make_preflight_v3_genomes(n=4, act_mode=act_n, plast_mode="hand", seed=20261214)
            db = develop_v3_batch(g4, birth_seeds=[301, 302, 303, 304], n_mid=n_mid, body_mode=bm, act_mode=act_n, device=dev)
            r1 = run_v3_rollout(db, pb_w, total_ticks=k_p, plastic=False, return_rew_trace=True, backend=run_backend)
            r2 = run_v3_rollout(db, pb_w_flip, total_ticks=k_p, plastic=False, return_rew_trace=True, backend=run_backend)
            # r_field cancels bit-exact -> 0.5*(r1 + r2) == -eff_cost <= 0
            mean_pair_r = 0.5 * (r1["rew_trace"] + r2["rew_trace"])
            assert float(mean_pair_r.max().item()) <= 1e-7
            field_cancel = (r1["food_sum"] - r1["pois_sum"]) + (r2["food_sum"] - r2["pois_sum"])
            assert float(field_cancel.abs().max().item()) < 1e-5
            assert float((0.5 * (r1["j_life"] + r2["j_life"])).max().item()) <= 1e-7
    print("  [4] Dual-body inversion-twin zero-free-lunch theorem (jelly/fish x 3 act, no_plast <= 0): PASS", flush=True)

    # 5) Explicit Dale Inhib negative eligibility sign + PLAST_MLP silent-edge zero-drift & 2-type isolation
    g_sgn = _make_preflight_v3_genomes(n=1, act_mode="postanh", plast_mode="hand", seed=20261214)
    db_sgn = develop_v3_batch(g_sgn, birth_seeds=[505], n_mid=n_mid, body_mode="jelly", act_mode="postanh", trace_mode="state", plast_mode="hand", device=dev)
    r_sgn = run_v3_rollout(db_sgn, pb_1, total_ticks=12, plastic=True, return_final_state=True, backend=run_backend)
    k_sgn = (db_sgn["nb_pk"] >> 12) & 0x7
    e_exc = r_sgn["final_state"]["e"][k_sgn == V3_TYPE_EXC]
    e_inh = r_sgn["final_state"]["e"][k_sgn == V3_TYPE_INHIB]
    assert float(e_exc.min().item()) >= -1e-7 and float(e_exc.max().item()) > 0.0
    assert float(e_inh.max().item()) <= 1e-7 and float(e_inh.min().item()) < 0.0

    # Silent-edge zero-drift check on PLAST_MLP
    db_sil = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in db_u.items()}
    nb_sil = db_u["nb_pk"].clone()
    nb_sil[:, 0, :] = (V3_TYPE_EXC << 12) | (V3_P_SENS + 1)
    nb_sil[:, 1, :] = (V3_TYPE_EXC << 12) | (V3_P_SENS + 0)
    db_sil["nb_pk"] = nb_sil.contiguous()
    db_sil["W0"] = db_u["W0"].clone()
    db_sil["W0"][:, 0, :] = 0.5
    db_sil["W0"][:, 1, :] = 0.5
    r_sil = run_v3_rollout(db_sil, pb_1, total_ticks=16, plastic=True, return_final_state=True, backend=run_backend)
    assert float((r_sil["final_state"]["W"][:, :2, :] - db_sil["W0"][:, :2, :]).abs().max().item()) == 0.0
    assert float((r_sil["final_state"]["W"][:, 2:, :] - db_sil["W0"][:, 2:, :]).abs().max().item()) > 0.0
    print("  [5] Dale Inhib negative eligibility sign & PLAST_MLP silent-edge zero-drift: PASS", flush=True)

    # 6) Dynamic scaling smoke across scale_mids (both hand and mlp)
    scale_report: dict[int, dict[str, int]] = {}
    for nm_test in scale_mids:
        for pm_s in PLAST_MODE_NAMES:
            g_sc = _make_preflight_v3_genomes(n=2, act_mode="bitanh", plast_mode=pm_s, seed=20261214)
            pb_2 = v3_pond.build_v3_pond_batch([5101, 5102], body_mode=V3_BODY_FISH, total_ticks=24, polarities=[1.0, -1.0], device=dev)
            db_s = develop_v3_batch(g_sc, birth_seeds=[401, 402], n_mid=int(nm_test), body_mode="fish", act_mode="bitanh", trace_mode="diff", plast_mode=pm_s, device=dev)
            r_s = run_v3_rollout(db_s, pb_2, total_ticks=24, plastic=True, return_final_state=True, backend=run_backend)
            assert bool(torch.isfinite(r_s["j_life"]).all().item())
            assert bool(torch.isfinite(r_s["final_state"]["W"]).all().item())
        scale_report[int(nm_test)] = {"s_out_min": int(db_s["s_out_min"]), "s_to_m": int(db_s["s_to_m_shortcuts"])}
    print(f"  [6] Dynamic brain scaling n_mid={list(scale_mids)} (hand & mlp): PASS", flush=True)

    # 7) Optional CUDA parity, PondWorld baselines, and gen=0 LIF survival checks
    if check_cuda_parity and dev.type == "cuda" and k_v3 is not None:
        report["cuda_parity"] = verify_v3_cuda_parity(device=dev, n_mid=n_mid, gpu_profile=gpu_profile, verbose=False)
        print(
            f"  [7] 24-arm PyTorch vs CUDA parity: max_pos={report['cuda_parity']['max_pos_diff']:.1e} "
            f"max_rew={report['cuda_parity']['max_rew_diff']:.1e} max_W={report['cuda_parity']['max_W_diff']:.1e} "
            f"chunk={report['cuda_parity']['chunk_state_diff']:.1e} PASS",
            flush=True,
        )

    if check_pond_baselines:
        report["pond_baselines"] = v3_pond.verify_v3_pond_baselines(device="cpu")
        print("  [8] PondWorld 3-actuator baselines & anti-cheat: PASS", flush=True)

    if check_lif_gen0_survival:
        lif_res = measure_v3_gen0_lif_survival(
            n_pop=int(lif_survival_pop),
            n_mid=DEFAULT_N_MID,
            body_mode="jelly",
            eval_ticks=160,
            plast_mode="hand",
            device=dev,
            backend=run_backend,
            gpu_profile=gpu_profile,
            assert_gate=True,
        )
        report["gen0_lif_survival"] = lif_res
        print(
            f"  [9] gen=0 unified LIF survival: mid_alive={lif_res['mid_alive']:.3f} mid_gold={lif_res['mid_gold']:.3f} "
            f"mot_alive={lif_res['mot_alive']:.3f} gold_mob={lif_res['gold_mob']:.3f} PASS",
            flush=True,
        )

    report["passed"] = True
    report["arms"] = arm_checks
    report["scale_smoke"] = scale_report
    report["wall_sec"] = round(time.perf_counter() - t0, 2)
    return report


run_v3_preflight = preflight_verify_v3


# ---------------------------------------------------------------------------
# Meta4i-v3 Four-Island GA Training Driver (`train_v3_arm` / `evolve_v3_arm`)
# ---------------------------------------------------------------------------

def train_v3_arm(
    *,
    arm: str = "v3_jelly_bitanh_diff_hand",
    train_seed: int = 0,
    evo_gens: int = V3_DEFAULT_EVO_GENS,
    n_pop: int = 192,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V3_T_TOTAL,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
    state_out: Path | None = None,
    resume: bool = True,
    log_every: int = 5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Evolve any of the 24 V3 arms (`150D hand` / `210D mlp`) via `meta4i_v3`:
      - Explicitly passes `d_idx=None` (100% unconstrained `gen > 0`, zero index-0 clamping).
      - Uses `build_stream_fn` to construct balanced-polarity `PondBatch` natively
        (`DEV 2+2`, `VAL_DEV 10+10` on `10000..10019`, `EVAL 10+10` on `5201..5220`).
      - Pure unshaped lifetime net reward `j_life` fitness.
    """
    enforce_pure_fp32()
    arm_key = str(arm).strip().lower()
    sp = parse_v3_arm(arm_key)
    body_name, body_id = normalize_body_mode(sp.body_mode)
    act_name, act_id = normalize_act_mode(sp.act_mode)
    trace_name, trace_id = normalize_trace_mode(sp.trace_mode)
    plast_name, plast_id = normalize_plast_mode(sp.plast_mode)

    dev = torch.device(device)
    low, high = make_wide_v3_bounds(act_mode=act_name, plast_mode=plast_name)
    block_slices, core_blocks, whole_blocks = get_v3_blocks(plast_name)

    eff_state_out = state_out
    if (not resume) and state_out is not None and state_out.is_file():
        state_out.unlink()

    eff_total_ticks = int(total_ticks)
    era_len_equiv = max(1, eff_total_ticks // 3)
    pond_cache: OrderedDict[tuple[tuple[int, ...], int], PondBatch] = OrderedDict()

    def _build_pond_stream(
        _gen_i: int,
        seeds: list[int],
        _split: str,
        _era_len: int,
        s_dev: torch.device,
    ) -> PondBatch:
        seeds_tup = tuple(int(s) for s in seeds)
        ckey = (seeds_tup, eff_total_ticks)
        if ckey in pond_cache:
            pond_cache.move_to_end(ckey)
            return pond_cache[ckey]
        pols = v3_pond.balanced_polarities(len(seeds_tup))
        pb = v3_pond.build_v3_pond_batch(
            list(seeds_tup),
            body_mode=body_id,
            total_ticks=eff_total_ticks,
            polarities=pols,
            device=s_dev,
        )
        pond_cache[ckey] = pb
        while len(pond_cache) > 4:
            pond_cache.popitem(last=False)
        return pb

    def _eval_batch(cand_x: torch.Tensor, pond_dev: PondBatch, b_seeds: list[int], _gen_idx: int) -> torch.Tensor:
        return eval_v3_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            pond_batch_dev=pond_dev,
            body_mode=body_id,
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            n_mid=n_mid,
            total_ticks=eff_total_ticks,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
            device=dev,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        db = decode_v3_genomes(rep_x)
        dev_rep = develop_v3_batch(
            rep_x,
            birth_seeds=[42],
            n_mid=n_mid,
            body_mode=body_id,
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            device=torch.device("cpu"),
        )
        dstats = measure_v3_live_diagnostics(dev_rep, pond_batch=None)
        nf = dstats["node_frac"]
        ef = dstats["edge_frac"]
        s2m = dstats["active_s2m_node_counts"]
        mt = dstats["mot_types"]
        b_stds = [round(float(pop_stack[:, sl].std(dim=0).mean().item()), 4) for sl in block_slices]

        fields: dict[str, Any] = {
            "lam_r": round(float(db["lam_r"].item()), 4),
            "gamma_d": round(float(db["gamma_d"].item()), 3),
            "lam_pre": round(float(db["lam_pre"].item()), 4),
            "exc_sigma_w0": round(float(db["type_sigma_w0"][V3_TYPE_EXC].item()), 4),
            "exc_lam_u": round(float(db["type_lam_u"][V3_TYPE_EXC].item()), 4),
            "exc_eta_w": round(float(db["type_eta_w"][V3_TYPE_EXC].item()), 5),
            "exc_lam_e": round(float(db["type_lam_e"][V3_TYPE_EXC].item()), 4),
            "exc_lam_w": round(float(db["type_lam_w"][V3_TYPE_EXC].item()), 5),
            "inh_sigma_w0": round(float(db["type_sigma_w0"][V3_TYPE_INHIB].item()), 4),
            "inh_eta_w": round(float(db["type_eta_w"][V3_TYPE_INHIB].item()), 5),
            "block_stds": b_stds,
            "node_frac": nf,
            "edge_frac": ef,
            "mot_types": mt,
            "active_s2m_node_counts": s2m,
            "s2m_total_active": dstats["s2m_total_active"],
        }
        pl_extra = ""
        if plast_id == V3_PLAST_MLP:
            fa = compute_fplast_audit(rep_x)
            fields["f_plast_audit"] = fa
            dr = fa["residual_diff_ratio"]
            w2n = fa["w2_pl_norms"]
            pl_extra = f" plN=[{w2n['exc']:.2f},{w2n['inhib']:.2f}] dR=[{dr['exc']:.2f},{dr['inhib']:.2f}]"

        s = (
            f"lr={fields['lam_r']:.3f} swE={fields['exc_sigma_w0']:.2g} "
            f"luE={fields['exc_lam_u']:.2f} ewE={fields['exc_eta_w']:.2g} "
            f"nf=[{nf[0]:.2f},{nf[1]:.2f}] mt={mt} s2m={s2m[0]}/{s2m[1]}{pl_extra}"
        )
        return fields, s

    world_tag_str = f"pond_{body_name}_T{eff_total_ticks}"
    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_key,
        banner_title=f"V3 {arm_key.upper()} ({body_name} | {act_name} | {trace_name} | {plast_name} | N_mid={n_mid} | T={eff_total_ticks})",
        world_tag=world_tag_str,
        train_seed=int(train_seed),
        evo_gens=int(evo_gens),
        n_pop=int(n_pop),
        n_dev=int(n_dev),
        n_islands=4,
        migrate_every=10,
        era_len=era_len_equiv,
        input_mode="true_tick",
        init_low=low,
        init_high=high,
        block_slices=block_slices,
        core_block_indices=core_blocks,
        whole_block_indices=whole_blocks,
        force_mix=True,
        d_idx=None,
        device=dev,
        state_out=eff_state_out,
        log_every=int(log_every),
        val_dev_seeds=VAL_DEV_SEEDS,
        dynamic_dev_seeds_fn=dynamic_dev_seeds,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        canonicalize_fn=None,
        build_stream_fn=_build_pond_stream,
        resume_meta={
            "v3_arm": arm_key,
            "body_mode": body_name,
            "act_mode": act_name,
            "trace_mode": trace_name,
            "plast_mode": plast_name,
            "genome_dim": get_v3_dim(plast_name),
            "n_mid": int(n_mid),
            "total_ticks": eff_total_ticks,
        },
    )

    dev_sel = develop_v3_batch(
        selected,
        birth_seeds=[42],
        n_mid=n_mid,
        body_mode=body_id,
        act_mode=act_id,
        trace_mode=trace_id,
        plast_mode=plast_id,
        device=torch.device("cpu"),
    )
    # Tail slope convergence audit over last 25% of logged elite EMA points
    gl = tlog.get("gen_log", [])
    tail_slope = 0.0
    if len(gl) >= 4:
        tail = gl[-(max(3, len(gl) // 4)) :]
        xs_g = np.asarray([float(e["gen"]) for e in tail], dtype=np.float64)
        ys_e = np.asarray([float(e["elite_ema"]) for e in tail], dtype=np.float64)
        dx = xs_g - xs_g.mean()
        denom_x = float((dx * dx).sum())
        if denom_x > 1e-12:
            tail_slope = float((dx * (ys_e - ys_e.mean())).sum() / denom_x)

    tlog["v3_arm"] = arm_key
    tlog["body_mode"] = body_name
    tlog["act_mode"] = act_name
    tlog["trace_mode"] = trace_name
    tlog["plast_mode"] = plast_name
    tlog["genome_dim"] = get_v3_dim(plast_name)
    tlog["n_mid"] = int(n_mid)
    tlog["total_ticks"] = eff_total_ticks
    tlog["selected_dev_stats"] = measure_v3_live_diagnostics(dev_sel, pond_batch=None)
    tlog["f_plast_audit"] = compute_fplast_audit(selected)
    tlog["convergence_audit"] = {
        "final_pop_pmax": gl[-1]["pop_abs_max"] if gl else None,
        "final_block_stds": gl[-1].get("block_stds") if gl else None,
        "tail_elite_slope_per_gen": round(tail_slope, 6),
    }
    return selected, tlog


evolve_v3_arm = train_v3_arm


# ---------------------------------------------------------------------------
# Atomic Persistence & CLI Entrypoint
# ---------------------------------------------------------------------------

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
    parser = argparse.ArgumentParser(
        description="Celltype Graph V3 150D/210D 24-Arm Privilege-Free Strict-Dale PondWorld Model & Meta4i-v3 Driver."
    )
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "smoke", "train", "eval", "extra"])
    parser.add_argument("--arm", type=str, default="v3_jelly_bitanh_diff_hand", choices=list(ALL_V3_ARMS))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=["auto", "sm89", "sm120"])
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "torch"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=V3_DEFAULT_EVO_GENS)
    parser.add_argument("--n-pop", type=int, default=192)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--n-mid", type=int, default=DEFAULT_N_MID)
    parser.add_argument("--total-ticks", type=int, default=V3_T_TOTAL)
    parser.add_argument("--long-ticks", type=int, default=14400)
    parser.add_argument("--lesion-frac", type=float, default=0.25)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--abl-reps", type=int, default=2)
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--eval-after", action="store_true", default=False)
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v3_runs"))
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.backend != "torch") else "cpu")
    eff_chunk = int(args.chunk_trials) if int(args.chunk_trials) > 0 else None

    if args.mode == "preflight":
        preflight_verify_v3(
            device=device,
            gpu_profile=args.gpu_profile,
            check_cuda_parity=(device.type == "cuda" and args.backend != "torch"),
            n_mid=min(int(args.n_mid), 192),
        )
        print("Celltype Graph V3 preflight passed cleanly.", flush=True)
        return

    if args.mode == "smoke":
        smoke_gens = min(int(args.evo_gens), 2) if int(args.evo_gens) == V3_DEFAULT_EVO_GENS else int(args.evo_gens)
        smoke_pop = min(int(args.n_pop), 16) if int(args.n_pop) == 192 else int(args.n_pop)
        smoke_ticks = min(int(args.total_ticks), 120) if int(args.total_ticks) == V3_T_TOTAL else int(args.total_ticks)
        g_champ, _ = train_v3_arm(
            arm=args.arm,
            train_seed=args.train_seed,
            evo_gens=smoke_gens,
            n_pop=smoke_pop,
            n_dev=int(args.n_dev),
            n_mid=int(args.n_mid),
            total_ticks=smoke_ticks,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
            state_out=None,
            resume=False,
            log_every=1,
        )
        ev = evaluate_v3_full(
            genome=g_champ,
            arm=args.arm,
            eval_seeds=list(EVAL_WORLD_SEEDS[:4]),
            eval_reps=2,
            abl_reps=1,
            n_mid=int(args.n_mid),
            total_ticks=smoke_ticks,
            run_adult_conv=False,
            seed_tag=args.train_seed,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
        )
        print(
            f"SMOKE [{args.arm}] PASS | j_life={ev['j_life']:+.4f} | "
            f"omit_sens={ev['ablations']['omit_sens']['j_life']:+.4f} | "
            f"tax_diff={ev['ablations']['tax_neg005']['max_world_abs_diff']:.1e} | "
            f"node_frac={ev['node_frac']} | mot_types={ev['mot_types']}",
            flush=True,
        )
        return

    runs_dir = Path(args.runs_dir)
    if args.mode == "train":
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = runs_dir / f"{args.arm}_s{args.train_seed}.pt"
        state_p = runs_dir / f"{args.arm}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v3_arm(
            arm=args.arm,
            train_seed=args.train_seed,
            evo_gens=args.evo_gens,
            n_pop=args.n_pop,
            n_dev=args.n_dev,
            n_mid=args.n_mid,
            total_ticks=args.total_ticks,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
            state_out=state_p,
            resume=args.resume,
            log_every=args.log_every,
        )
        sp = parse_v3_arm(args.arm)
        _save_atomic_pt(
            ckpt_p,
            {
                "arm": args.arm,
                "body": sp.body_mode,
                "act": sp.act_mode,
                "trace": sp.trace_mode,
                "plast": sp.plast_mode,
                "genome_dim": get_v3_dim(sp.plast_mode),
                "n_mid": int(args.n_mid),
                "total_ticks": int(args.total_ticks),
                "train_seed": int(args.train_seed),
                "genome": g_champ,
                "tlog": tlog,
            },
        )
        print(f"Saved V3 checkpoint to {ckpt_p}", flush=True)
        if args.eval_after:
            ev = evaluate_v3_full(
                genome=g_champ,
                arm=args.arm,
                eval_seeds=EVAL_WORLD_SEEDS,
                eval_reps=args.eval_reps,
                abl_reps=args.abl_reps,
                n_mid=args.n_mid,
                total_ticks=args.total_ticks,
                seed_tag=args.train_seed,
                chunk_trials=eff_chunk,
                gpu_profile=args.gpu_profile,
                backend=args.backend,
                device=device,
            )
            ev["train_log"] = tlog
            out_j = Path(args.out_json) if args.out_json else (runs_dir / f"{args.arm}_s{args.train_seed}_results.json")
            _save_atomic_json(out_j, ev)
            print(f"Saved V3 eval results to {out_j}", flush=True)
        return

    if args.mode == "eval":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ev = evaluate_v3_full(
            genome=g,
            arm=arm_use,
            eval_seeds=EVAL_WORLD_SEEDS,
            eval_reps=args.eval_reps,
            abl_reps=args.abl_reps,
            n_mid=args.n_mid,
            total_ticks=args.total_ticks,
            seed_tag=args.train_seed,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
        )
        ev["train_log"] = ck.get("tlog", {})
        out_j = Path(args.out_json) if args.out_json else (runs_dir / f"{arm_use}_s{args.train_seed}_results.json")
        _save_atomic_json(out_j, ev)
        print(f"Saved V3 eval results to {out_j} (eval_wall={ev['eval_wall_sec']}s)", flush=True)
        return

    if args.mode == "extra":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ex = run_v3_extra_exams(
            genome=g,
            arm=arm_use,
            eval_seeds=EVAL_WORLD_SEEDS,
            eval_reps=args.eval_reps,
            n_mid=args.n_mid,
            total_ticks=args.total_ticks,
            long_ticks=args.long_ticks,
            lesion_frac=args.lesion_frac,
            seed_tag=args.train_seed,
            chunk_trials=eff_chunk,
            gpu_profile=args.gpu_profile,
            backend=args.backend,
            device=device,
        )
        out_j = Path(args.out_json) if args.out_json else (runs_dir / f"{arm_use}_s{args.train_seed}_extra_exams.json")
        _save_atomic_json(out_j, ex)
        print(f"Saved V3 extra exams to {out_j} (wall={ex['wall_sec']}s)", flush=True)

# ---------------------------------------------------------------------------
# Unified BrainSpec & BrainEntry Registration
# ---------------------------------------------------------------------------

from experiments.evo.brains.base import (  # noqa: E402
    BrainEntry as _EvoBrainEntry,
    resolve_device_or_auto as _resolve_dev,
    resolve_pond_batch as _resolve_pond,
    run_brain_blackbox_op as _run_brain_op,
)
from experiments.evo.io_utils import _call_with_supported_kwargs as _call_supported  # noqa: E402
from experiments.evo.spec import BrainSpec as _EvoBrainSpec  # noqa: E402

BRAIN_SPEC = _EvoBrainSpec(
    brain_id="celltype_v3",
    display_name="Celltype V3 (150D/210D Embodied Pond)",
    family="celltype_graph",
    version_tag="v3",
    genome_dim=V3_DIM,
    world_kind="pond",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=("pond_v3",),
    supports_bodies=("fish", "jelly"),
    supports_canonicalize=False,
    description="2-type E/I embodied 2D pond brain (150D hand / 210D f_plast MLP) with fish/jelly bodies.",
)


def _v3_entry_bounds(
    *, arm: str | None = None, act_mode: str | int | None = None, plast_mode: str | int | None = None, **_: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    sp = parse_v3_arm(arm or "v3_jelly_bitanh_diff_hand")
    return make_wide_v3_bounds(
        act_mode=sp.act_mode if act_mode is None else act_mode,
        plast_mode=sp.plast_mode if plast_mode is None else plast_mode,
    )


def _v3_entry_init(
    *, arm: str | None = None, act_mode: str | int | None = None, plast_mode: str | int | None = None, **_: Any
) -> torch.Tensor:
    sp = parse_v3_arm(arm or "v3_jelly_bitanh_diff_hand")
    return init_v3_genome(
        act_mode=sp.act_mode if act_mode is None else act_mode,
        plast_mode=sp.plast_mode if plast_mode is None else plast_mode,
    )


def _v3_entry_zero(
    base_g: torch.Tensor | None = None, *, arm: str | None = None, plast_mode: str | int | None = None, **_: Any
) -> torch.Tensor:
    sp = parse_v3_arm(arm or "v3_jelly_bitanh_diff_hand")
    return make_v3_zero_degenerate_genome(base_g, plast_mode=sp.plast_mode if plast_mode is None else plast_mode)


def _v3_entry_decode(raw_g: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    return decode_v3_genome(raw_g)


def _v3_entry_develop(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] = (0, 1),
    body: str | int | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
    **_: Any,
) -> dict[str, Any]:
    sp = parse_v3_arm(arm or "v3_jelly_bitanh_diff_hand")
    eff_body = body_mode if body_mode is not None else (body if body is not None else sp.body_mode)
    return develop_v3_batch(
        genomes,
        birth_seeds=birth_seeds,
        n_mid=int(n_mid),
        allowed_types=allowed_types,
        body_mode=eff_body,
        act_mode=sp.act_mode if act_mode is None else act_mode,
        trace_mode=sp.trace_mode if trace_mode is None else trace_mode,
        plast_mode=sp.plast_mode if plast_mode is None else plast_mode,
        euclid_topo=bool(euclid_topo),
        zero_birth_mu=bool(zero_birth_mu),
        device=device,
        use_cuda_dev=bool(use_cuda_dev),
    )


def _v3_entry_eval(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    pond_batch_dev: Any = None,
    world: Any = None,
    arm: str | None = None,
    body: str | int | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    trace_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = _resolve_dev(device)
    sp = parse_v3_arm(arm or "v3_jelly_bitanh_diff_hand")
    eff_body = body_mode if body_mode is not None else (body if body is not None else sp.body_mode)
    eff_ticks = int(V3_T_TOTAL if total_ticks is None else total_ticks)
    pb = _resolve_pond(
        pond_batch_dev=pond_batch_dev,
        world=world,
        build_batch_fn=v3_pond.build_v3_pond_batch,
        body_mode=str(eff_body),
        total_ticks=eff_ticks,
        device=dev,
    )
    return eval_v3_candidates(
        cand_vecs=cand_vecs,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        pond_batch_dev=pb,
        body_mode=eff_body,
        act_mode=sp.act_mode if act_mode is None else act_mode,
        trace_mode=sp.trace_mode if trace_mode is None else trace_mode,
        plast_mode=sp.plast_mode if plast_mode is None else plast_mode,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        total_ticks=eff_ticks,
        chunk_trials=chunk_trials,
        gpu_profile=str(gpu_profile),
        backend=str(backend),
        device=dev,
    )


def _v3_entry_eval_full(*, genome: torch.Tensor, arm: str | None = None, **kwargs: Any) -> dict[str, Any]:
    return _call_supported(evaluate_v3_full, genome=genome, arm=arm or "v3_jelly_bitanh_diff_hand", **kwargs)


def _v3_entry_train(
    *,
    arm: str = "v3_jelly_bitanh_diff_hand",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = V3_DEFAULT_EVO_GENS,
    n_pop: int = 192,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V3_T_TOTAL,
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
    if world_id is not None and str(world_id).strip() not in ("", "pond_v3"):
        raise ValueError(f"celltype_v3 only supports world_id='pond_v3', got {world_id!r}")
    eff_state_out = Path(state_out) if state_out is not None else None
    if op_id is None or str(op_id).strip() in ("", "meta4i_v3"):
        return train_v3_arm(
            arm=arm,
            train_seed=int(train_seed),
            evo_gens=int(evo_gens),
            n_pop=int(n_pop),
            n_dev=int(n_dev),
            n_mid=int(n_mid),
            total_ticks=int(total_ticks),
            chunk_trials=chunk_trials,
            gpu_profile=str(gpu_profile),
            backend=str(backend),
            device=device,
            state_out=eff_state_out,
            resume=bool(resume),
            log_every=int(log_every),
        )
    enforce_pure_fp32()
    sp = parse_v3_arm(arm)
    body_name, body_id = normalize_body_mode(sp.body_mode)
    act_name, act_id = normalize_act_mode(sp.act_mode)
    _, trace_id = normalize_trace_mode(sp.trace_mode)
    plast_name, plast_id = normalize_plast_mode(sp.plast_mode)
    dev = torch.device(device)
    low, high = make_wide_v3_bounds(act_mode=act_name, plast_mode=plast_name)
    eff_ticks = int(total_ticks)

    def _eval_op(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        g = int(gen_idx)
        w_seeds = [int(1000 + g * 17 + i) for i in range(int(n_dev))]
        pb = v3_pond.build_v3_pond_batch(w_seeds, body_mode=body_name, total_ticks=eff_ticks, device=dev)
        b_seeds = [int(2000 + g * 13 + r) for r in range(2)]
        return eval_v3_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            pond_batch_dev=pb,
            body_mode=body_id,
            act_mode=act_id,
            trace_mode=trace_id,
            plast_mode=plast_id,
            n_mid=int(n_mid),
            total_ticks=eff_ticks,
            chunk_trials=chunk_trials,
            gpu_profile=str(gpu_profile),
            backend=str(backend),
            device=dev,
        )

    return _run_brain_op(
        op_id=str(op_id),
        init_low=low,
        init_high=high,
        eval_batch_fn=_eval_op,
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
    make_bounds=_v3_entry_bounds,
    init_genome=_v3_entry_init,
    decode_genome=_v3_entry_decode,
    develop_batch=_v3_entry_develop,
    eval_candidates=_v3_entry_eval,
    evaluate_full=_v3_entry_eval_full,
    canonicalize_fn=None,
    train_arm=_v3_entry_train,
    make_zero_degenerate_genome=_v3_entry_zero,
    arm_specs=V3_ARM_SPECS,
    default_arm="v3_jelly_bitanh_diff_hand",
    extra={
        "version_code": "v3",
        "legacy_name": "celltype_v3_model",
        "genome_dim_by_plast": {"hand": V3_DIM, "mlp": V3_DIM_MLP},
    },
)

BRAIN_ENTRIES: tuple[_EvoBrainEntry, ...] = (BRAIN_ENTRY,)


def get_brain_entries() -> tuple[_EvoBrainEntry, ...]:
    """Return `BrainEntry` descriptors provided by `celltype_v3`."""
    return BRAIN_ENTRIES


if __name__ == "__main__":
    main()
