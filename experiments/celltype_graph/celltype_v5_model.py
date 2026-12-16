"""Celltype Graph V5 (06-celltype-graph): 412D Plan-A Unified Developmental Brain,
Fixed Embodied Anatomy + Mouth-Forward Feeding (`r_mouth = 0.14`) + Raw Zone-4 Interoception,
Lightweight G=4 3D Gaussian Nuclei + Right-Wall 2x4 Ordinary Outputs (4 Motors + 2 Global Groups),
Pure Non-Negative Synaptic Weights (`w in [0, 1]`, Soma `s_W`), Type-Split `4-GLU + u_rew` Ring Rewiring,
12-Arm Matrix (`2 Bodies x 3 Activations x {static, rewire}`), Pure-FP32 Reference Engine,
13 Paired Causal Ablations, Broadcast/Dual-Gate/Rewire Audits & Meta4i-v3 Driver.

Architecture Summary (412D Plan-A):
  - Fixed 20-port sensory left wall (`5x4`, Zone 4 = `[G_food(t-1), G_food(t-1), G_poison(t-1), G_poison(t-1)]`,
    `t=0 -> 0.0`; external `r_env = (g_food - g_poison) - e_eff` NEVER enters the brain) and fixed 8-port
    ordinary right-wall outputs (`2x4`: row 0 `z=0.25` = 4 muscles `[fwd, back, left, right]`, row 1 `z=0.75` =
    4 global broadcast neurons grouped into `g_0 = 0.5*(p[N_mid+4]+p[N_mid+5])`,
    `g_1 = 0.5*(p[N_mid+6]+p[N_mid+7])`; all `j >= N_mid` exclude `i < 20` in `cand32_pk`).
  - G=4 reflected 3D Gaussian nuclei + cubic background lattice (`N_bg = round((0.28*N_mid)^(1/3))^3`);
    8D cell differentiation `g_cell (8->6->3)` -> `node_type in {0:Exc, 1:Inhib}` + `W_node (4x3)` +
    `W_film (4x3)`; semi-local cluster means `p_nuc[k]` aggregated deterministically over `j < N_mid`.
  - Unified pure-subtractive forward across ALL `N_tis = N_mid + 8` neurons (`w in [0, 1]`, `edge_kind in {0, 1}`):
      `z_drv = s_W * (sum_{kind==0} w*h_in - sum_{kind==1} w*h_in)`
      `u_pre = (1 - lam_u) * u + z_drv`
      - `BiTanh (0)`:  `u = u_pre; h = tanh(u); p = h`
      - `PosTanh (1)`: `u = u_pre; h = (u > 0) ? tanh(u) : 0; p = h`
      - `LIF (2)`:     `h = (u_pre > 1.0) ? 1.0 : 0.0; u = (1 - h)*u_pre; p = (1 - lam_pre)*p_prev + lam_pre*h`
  - Type-specific `4-GLU + u_rew` (`2 x 105D` for Exc / Inhib) with lifted node-invariant precomputation:
      `v = [sgn*p_in, h_t, dh_t, m_semi, g_0, g_1, e, w]` (`dh_t = h_t - h_{t-1}`)
      `a = tanh(pre_inv_a + pre_edge_a)`, `b = tanh(pre_inv_b + pre_edge_b)`, `q = a * b`
      `f, i, s_tilde, u_rew` -> if `rewire_mode and not no_rewire and u_rew > 0`: ring-advance in `cand32_pk`
      to first unoccupied slot & reset `(e=0, w=0)`; else `e = clip(f0*e + i0*s0, -1, 1)`, `w = clip(f1*w + i1*s1, 0, 1)`.
  - Exact 412D 6-block unified genome (`d_idx=None`, Mode-1 continuous DE + 3-way crossover):
      - Block 0 `[0:12]`   (12D): `log_gamma_d [0], logit_lam_pre [1], type5[Exc] [2:7], type5[Inhib] [7:12]`
      - Block 1 `[12:32]`  (20D): 4 Gaussian nuclei (`4 x 5D`: `mu_x, mu_y, mu_z, log_sigma, g_mix`)
      - Block 2 `[32:135]` (103D): `W1_cell(48) + b1_cell(6) + W2_cell(18) + b2_cell(3) + W_node(12) + W_film(12) + w_type(3) + b_type(1)`
      - Block 3 `[135:202]`(67D): `f_wire (10->5->2)`
      - Block 4 `[202:307]`(105D): `Exc` `4-GLU + u_rew` (`W_a(32),b_a(4),W_b(32),b_b(4),W_f(8),W_i(8),b_i(2),W_h(8),b_h(2),w_rew(4),b_rew(1)`)
      - Block 5 `[307:412]`(105D): `Inhib` `4-GLU + u_rew` (identical 105D layout)
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

REPO_ROOT: Path = (
    Path(os.environ.get("AGI_REPO_ROOT", "")).resolve()
    if os.environ.get("AGI_REPO_ROOT", "").strip()
    else Path(__file__).resolve().parents[2]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR: Path = REPO_ROOT / "data" / "celltype-graph"

from experiments.celltype_graph import celltype_v3_model as v3_model  # noqa: E402
from experiments.celltype_graph import celltype_v5_pond as v5_pond  # noqa: E402
from experiments.continual_benchmark import stats as cstats  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402

# ---------------------------------------------------------------------------
# Reused PondWorld-V5 / Seed / FP32 Helpers
# ---------------------------------------------------------------------------

PondV5Batch = v5_pond.PondV5Batch
PondBatch = v5_pond.PondV5Batch
PondWorldV5 = v5_pond.PondWorldV5
PondWorld = v5_pond.PondWorldV5
run_meta4i_v3 = v9_ga.run_meta4i_v3

EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(getattr(v5_pond, "V5_EVAL_WORLD_SEEDS", v3_model.EVAL_WORLD_SEEDS))
VAL_DEV_SEEDS: tuple[int, ...] = tuple(getattr(v5_pond, "V5_VAL_DEV_SEEDS", v3_model.VAL_DEV_SEEDS))
dynamic_dev_seeds = v3_model.dynamic_dev_seeds
enforce_pure_fp32 = v3_model.enforce_pure_fp32

_analyze_seed_pattern = v3_model._analyze_seed_pattern
_eval_v3_wire_single = v3_model._eval_v3_wire_single
_clone_pond_state = v3_model._clone_pond_state
_compact_traj_dict = v3_model._compact_traj_dict
_save_atomic_pt = v3_model._save_atomic_pt
_ECO_SCALAR_KEYS = v3_model._ECO_SCALAR_KEYS


def _json_sanitize_fallback(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "detach"):
        return _json_sanitize_fallback(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize_fallback(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize_fallback(x) for x in obj]
    if hasattr(obj, "tolist"):
        return _json_sanitize_fallback(obj.tolist())
    if hasattr(obj, "item"):
        return _json_sanitize_fallback(obj.item())
    return obj


def _save_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Persist JSON atomically with recursive Tensor/NumPy serialization."""
    try:
        from experiments.celltype_graph.celltype_v5_g4 import _atomic_write_json

        _atomic_write_json(path, payload)
        return
    except ImportError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_p.write_text(json.dumps(_json_sanitize_fallback(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, path)


def _try_import_v5_kernel() -> Any | None:
    try:
        from experiments.celltype_graph import celltype_v5_kernel as k_v5

        return k_v5
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Locked V5 Architecture Constants, 412D 6-Block Layout & 12-Arm Matrix
# ---------------------------------------------------------------------------

V5_DIM: int = 412
V5_K_IN: int = 12
V5_K_CAND: int = 32
V5_P_SENS: int = 20
V5_A_PORTS: int = 4
V5_G_GLOB: int = 4
V5_N_OUT: int = 8                 # 4 right-wall motors + 4 right-wall global broadcast neurons (2 groups g0, g1)
V5_N_NUCLEI: int = 4
V5_NUC_DIM: int = 5               # [mu_x, mu_y, mu_z, log_sigma, g_mix]
V5_N_TYPES: int = 2               # 0=Exc, 1=Inhib
V5_NODE_PARAM_DIM: int = 5        # [log_sw0, logit_lam_u, log_sW, b_fe, b_fW]
V5_NODE_DYN_DIM: int = 4          # [logit_lam_u, log_sW, b_fe, b_fW] modulated by W_node (4x3)
V5_CELL_IN_DIM: int = 8           # [2x-1, 2y-1, 2z-1, pi_1, pi_2, pi_3, pi_4, xi]
V5_CELL_HID_DIM: int = 6
V5_Z_DIM: int = 3
V5_GLU_IN_DIM: int = 8            # [sgn*p_in, h_t, dh_t, m_semi, g0, g1, e, w]
V5_GLU_HID: int = 4
V5_GLU_DIM: int = 105             # W_a(32)+b_a(4)+W_b(32)+b_b(4)+W_f(8)+W_i(8)+b_i(2)+W_h(8)+b_h(2)+w_rew(4)+b_rew(1)

DEFAULT_N_MID: int = 768
V5_DEFAULT_EVO_GENS: int = 2560
V5_T_TOTAL: int = int(getattr(v5_pond, "V5_T_TOTAL", 7200))
V5_SEASON_LEN: int = int(getattr(v5_pond, "V5_SEASON_LEN", 2400))
V5_FOG_PERIOD: int = int(getattr(v5_pond, "V5_FOG_PERIOD", 120))
V5_MILESTONE_GENS: tuple[int, ...] = (640, 1280, 1920, 2560)
V5_REWIRE_SURVIVAL_WINDOW: int = 200

V5_TYPE_EXC: int = 0
V5_TYPE_INHIB: int = 1
V5_TYPE_NAMES: tuple[str, ...] = ("Exc", "Inhib")

V5_BODY_JELLY: int = int(getattr(v5_pond, "V5_BODY_JELLY", 0))
V5_BODY_FISH: int = int(getattr(v5_pond, "V5_BODY_FISH", 1))
BODY_JELLY: int = V5_BODY_JELLY
BODY_FISH: int = V5_BODY_FISH
BODY_MODE_NAMES: tuple[str, ...] = ("jelly", "fish")
BODY_MODE_MAP: dict[str, int] = {"jelly": V5_BODY_JELLY, "fish": V5_BODY_FISH}

V5_ACT_BITANH: int = 0
V5_ACT_POSTANH: int = 1
V5_ACT_LIF: int = 2
ACT_BITANH: int = V5_ACT_BITANH
ACT_POSTANH: int = V5_ACT_POSTANH
ACT_LIF: int = V5_ACT_LIF
ACT_MODE_NAMES: tuple[str, ...] = ("bitanh", "postanh", "lif")
ACT_MODE_MAP: dict[str, int] = {
    "bitanh": V5_ACT_BITANH,
    "postanh": V5_ACT_POSTANH,
    "lif": V5_ACT_LIF,
}

V5_WIRE_STATIC: int = 0
V5_WIRE_REWIRE: int = 1
WIRE_STATIC: int = V5_WIRE_STATIC
WIRE_REWIRE: int = V5_WIRE_REWIRE
WIRE_MODE_NAMES: tuple[str, ...] = ("static", "rewire")
WIRE_MODE_MAP: dict[str, int] = {"static": V5_WIRE_STATIC, "rewire": V5_WIRE_REWIRE}

V5_PLAST_GLU4: int = 0
PLAST_GLU4: int = V5_PLAST_GLU4
PLAST_MODE_NAMES: tuple[str, ...] = ("glu4",)
PLAST_MODE_MAP: dict[str, int] = {"glu4": V5_PLAST_GLU4}

P_DIM: int = V5_P_SENS
A_PORTS: int = V5_A_PORTS
G_GLOB: int = V5_G_GLOB
N_OUT: int = V5_N_OUT
K_IN: int = V5_K_IN
K_CAND: int = V5_K_CAND
N_NUCLEI: int = V5_N_NUCLEI
N_CELL_TYPES: int = V5_N_TYPES
TYPE_EXC: int = V5_TYPE_EXC
TYPE_INHIB: int = V5_TYPE_INHIB

# Subnet dimensions & exact 412D genome offsets
V5_CELL_MLP_DIM: int = V5_CELL_HID_DIM * V5_CELL_IN_DIM + V5_CELL_HID_DIM + V5_Z_DIM * V5_CELL_HID_DIM + V5_Z_DIM  # 75
V5_W_NODE_DIM: int = V5_NODE_DYN_DIM * V5_Z_DIM   # 12
V5_W_FILM_DIM: int = V5_GLU_HID * V5_Z_DIM        # 12
V5_W_TYPE_DIM: int = V5_Z_DIM + 1                 # 4

V5_WIRE_IN_DIM: int = 2 * V5_Z_DIM + 4            # 10
V5_WIRE_HID_DIM: int = 5
V5_WIRE_OUT_DIM: int = 2
V5_WIRE_DIM: int = V5_WIRE_HID_DIM * V5_WIRE_IN_DIM + V5_WIRE_HID_DIM + V5_WIRE_OUT_DIM * V5_WIRE_HID_DIM + V5_WIRE_OUT_DIM  # 67

OFF_BASE: int = 0
OFF_NUC: int = 12
OFF_CELL: int = 32
OFF_WNODE: int = 107
OFF_WFILM: int = 119
OFF_WTYPE: int = 131
OFF_BTYPE: int = 134
OFF_WIRE: int = 135
OFF_GLU_EXC: int = 202
OFF_GLU_INHIB: int = 307

# Relative offsets inside each 105D GLU block
GLU_OFF_WA: int = 0
GLU_OFF_BA: int = 32
GLU_OFF_WB: int = 36
GLU_OFF_BB: int = 68
GLU_OFF_WF: int = 72
GLU_OFF_WI: int = 80
GLU_OFF_BI: int = 88
GLU_OFF_WH: int = 90
GLU_OFF_BH: int = 98
GLU_OFF_WREW: int = 100
GLU_OFF_BREW: int = 104

assert OFF_NUC == OFF_BASE + 12
assert OFF_CELL == OFF_NUC + V5_N_NUCLEI * V5_NUC_DIM
assert OFF_WNODE == OFF_CELL + V5_CELL_MLP_DIM
assert OFF_WFILM == OFF_WNODE + V5_W_NODE_DIM
assert OFF_WTYPE == OFF_WFILM + V5_W_FILM_DIM
assert OFF_BTYPE == OFF_WTYPE + V5_Z_DIM
assert OFF_WIRE == OFF_BTYPE + 1
assert OFF_GLU_EXC == OFF_WIRE + V5_WIRE_DIM
assert OFF_GLU_INHIB == OFF_GLU_EXC + V5_GLU_DIM
assert OFF_GLU_INHIB + V5_GLU_DIM == V5_DIM == 412

# Mode-1 full-412D DE unlocked + 3-way fine-grained crossover
V5_BLOCKS: tuple[slice, ...] = (
    slice(0, 12),     # Block 0 (12D): log_gamma_d, logit_lam_pre, type5[Exc, Inhib]
    slice(12, 32),    # Block 1 (20D): 4 x 5D reflected 3D Gaussian nuclei
    slice(32, 135),   # Block 2 (103D): g_cell(75) + W_node(12) + W_film(12) + w_type(3) + b_type(1)
    slice(135, 202),  # Block 3 (67D): f_wire (10->5->2)
    slice(202, 307),  # Block 4 (105D): Exc 4-GLU + u_rew
    slice(307, 412),  # Block 5 (105D): Inhib 4-GLU + u_rew
)
V5_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
V5_WHOLE_BLOCKS: tuple[int, ...] = ()
V5_GENE_UNIFORM_PROB: float = 0.40
V5_WHOLE_SWAP_PROB: float = 0.20

V5_ABLATIONS: tuple[str, ...] = (
    "omit_intero",
    "shuf_intero",
    "zero_glob",
    "zero_semi",
    "no_rewire",
    "no_plast",
    "omit_sens",
    "omit_ctx",
    "no_fog",
    "zero_h_fog",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
)
assert len(V5_ABLATIONS) == 13


class V5ArmSpec(NamedTuple):
    """Canonical specification for a Celltype Graph V5 arm."""

    body_mode: str
    act_mode: str
    wire_mode: str
    plast_mode: str = "glu4"

    @property
    def rewire_mode(self) -> bool:
        return self.wire_mode == "rewire"


V5_ARM_SPECS: dict[str, V5ArmSpec] = {
    "v5_jelly_bitanh_static": V5ArmSpec("jelly", "bitanh", "static", "glu4"),
    "v5_jelly_bitanh_rewire": V5ArmSpec("jelly", "bitanh", "rewire", "glu4"),
    "v5_jelly_postanh_static": V5ArmSpec("jelly", "postanh", "static", "glu4"),
    "v5_jelly_postanh_rewire": V5ArmSpec("jelly", "postanh", "rewire", "glu4"),
    "v5_jelly_lif_static": V5ArmSpec("jelly", "lif", "static", "glu4"),
    "v5_jelly_lif_rewire": V5ArmSpec("jelly", "lif", "rewire", "glu4"),
    "v5_fish_bitanh_static": V5ArmSpec("fish", "bitanh", "static", "glu4"),
    "v5_fish_bitanh_rewire": V5ArmSpec("fish", "bitanh", "rewire", "glu4"),
    "v5_fish_postanh_static": V5ArmSpec("fish", "postanh", "static", "glu4"),
    "v5_fish_postanh_rewire": V5ArmSpec("fish", "postanh", "rewire", "glu4"),
    "v5_fish_lif_static": V5ArmSpec("fish", "lif", "static", "glu4"),
    "v5_fish_lif_rewire": V5ArmSpec("fish", "lif", "rewire", "glu4"),
}

ALL_V5_ARMS: tuple[str, ...] = tuple(V5_ARM_SPECS.keys())
V5_JELLY_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.body_mode == "jelly")
V5_FISH_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.body_mode == "fish")
V5_STATIC_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.wire_mode == "static")
V5_REWIRE_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.wire_mode == "rewire")
assert len(ALL_V5_ARMS) == 12

_V5_SEED_CACHE: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V5_SEED_CACHE: int = 512
_V5_DEV_TPL_CACHE: OrderedDict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V5_DEV_TPL_CACHE: int = 512
_V5_WALL_COORDS_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_V5_BG_LATTICE_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_V5_WIRE_RESAMPLE_KEYS: tuple[str, ...] = (
    "gamma_d",
    "nuc_mu",
    "nuc_sigma",
    "nuc_w_mix_raw",
    "nuc_w_mix",
    "W1_cell",
    "b1_cell",
    "W2_cell",
    "b2_cell",
    "w_type",
    "b_type",
    "W1_wire",
    "b1_wire",
    "W2_a",
    "W2_mu",
    "b2_wire",
)


# ---------------------------------------------------------------------------
# Arm & Mode Normalization Helpers
# ---------------------------------------------------------------------------

def parse_v5_arm(name: str) -> V5ArmSpec:
    """Parse canonical 12-arm V5 name into `V5ArmSpec(body_mode, act_mode, wire_mode, plast_mode)`."""
    key = str(name).strip().lower()
    if key not in V5_ARM_SPECS:
        raise ValueError(f"Unknown V5 arm {name!r}; expected one of {ALL_V5_ARMS}")
    return V5_ARM_SPECS[key]


def normalize_body_mode(body_mode: str | int) -> tuple[str, int]:
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode not in (V5_BODY_JELLY, V5_BODY_FISH):
            raise ValueError(f"Unknown body_mode={body_mode}; expected 0 (jelly) or 1 (fish)")
        return BODY_MODE_NAMES[body_mode], int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in BODY_MODE_MAP:
        raise ValueError(f"Unknown body_mode={body_mode!r}; expected one of {BODY_MODE_NAMES}")
    return key, BODY_MODE_MAP[key]


def normalize_act_mode(act_mode: str | int) -> tuple[str, int]:
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode not in (V5_ACT_BITANH, V5_ACT_POSTANH, V5_ACT_LIF):
            raise ValueError(f"Unknown act_mode={act_mode}; expected 0, 1, or 2")
        return ACT_MODE_NAMES[act_mode], int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MODE_MAP:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected one of {ACT_MODE_NAMES}")
    return key, ACT_MODE_MAP[key]


def normalize_wire_mode(wire_mode: str | int | bool) -> tuple[str, int]:
    if isinstance(wire_mode, bool):
        wid = V5_WIRE_REWIRE if wire_mode else V5_WIRE_STATIC
        return WIRE_MODE_NAMES[wid], wid
    if isinstance(wire_mode, int):
        if wire_mode not in (V5_WIRE_STATIC, V5_WIRE_REWIRE):
            raise ValueError(f"Unknown wire_mode={wire_mode}; expected 0 (static) or 1 (rewire)")
        return WIRE_MODE_NAMES[wire_mode], int(wire_mode)
    key = str(wire_mode).strip().lower()
    if key not in WIRE_MODE_MAP:
        raise ValueError(f"Unknown wire_mode={wire_mode!r}; expected one of {WIRE_MODE_NAMES}")
    return key, WIRE_MODE_MAP[key]


def normalize_plast_mode(plast_mode: str | int = "glu4") -> tuple[str, int]:
    if isinstance(plast_mode, int) and not isinstance(plast_mode, bool):
        if plast_mode != V5_PLAST_GLU4:
            raise ValueError(f"Unknown plast_mode={plast_mode}; expected 0 ('glu4')")
        return PLAST_MODE_NAMES[0], V5_PLAST_GLU4
    key = str(plast_mode).strip().lower()
    if key not in PLAST_MODE_MAP:
        raise ValueError(f"Unknown plast_mode={plast_mode!r}; expected one of {PLAST_MODE_NAMES}")
    return key, PLAST_MODE_MAP[key]


def get_v5_dim(plast_mode: str | int = "glu4") -> int:
    normalize_plast_mode(plast_mode)
    return V5_DIM


def get_v5_blocks(plast_mode: str | int = "glu4") -> tuple[tuple[slice, ...], tuple[int, ...], tuple[int, ...]]:
    normalize_plast_mode(plast_mode)
    return V5_BLOCKS, V5_CORE_BLOCKS, V5_WHOLE_BLOCKS


def _logit(p: float) -> float:
    pc = min(0.999999, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


# ---------------------------------------------------------------------------
# 412D Canonicalization, Init, Zero-Degeneracy, Wide LHS Bounds & Decoding
# ---------------------------------------------------------------------------

def canonicalize_v5_genome(raw_g: torch.Tensor) -> torch.Tensor:
    """Sort the 4 Gaussian nuclei in Block 1 `[12:32]` by ascending `g_nuc[:, 0]` (`mu_x`)
    and apply the identical permutation to `W1_cell[:, 3:7]`.

    Supports `(412,)`, `(B, 412)`, or `(*, 412)`. Leaves all other blocks untouched.
    Idempotent and zero-drift with respect to simultaneous nucleus + `W1_cell[:, 3:7]` permutation.
    """
    if int(raw_g.shape[-1]) != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(raw_g.shape)}")
    orig_shape = raw_g.shape
    g = raw_g.reshape(-1, V5_DIM).clone()
    b_size = int(g.shape[0])

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, V5_N_NUCLEI, V5_NUC_DIM)
    order = torch.argsort(nucs[:, :, 0], dim=1, stable=True)  # (B, 4)
    idx_nuc = order[:, :, None].expand(b_size, V5_N_NUCLEI, V5_NUC_DIM)
    g[:, OFF_NUC:OFF_CELL] = torch.gather(nucs, 1, idx_nuc).reshape(b_size, V5_N_NUCLEI * V5_NUC_DIM)

    w1_end = OFF_CELL + V5_CELL_HID_DIM * V5_CELL_IN_DIM
    w1 = g[:, OFF_CELL:w1_end].reshape(b_size, V5_CELL_HID_DIM, V5_CELL_IN_DIM)
    idx_col = order[:, None, :].expand(b_size, V5_CELL_HID_DIM, V5_N_NUCLEI)
    w1_sorted = w1.clone()
    w1_sorted[:, :, 3 : 3 + V5_N_NUCLEI] = torch.gather(w1[:, :, 3 : 3 + V5_N_NUCLEI], 2, idx_col)
    g[:, OFF_CELL:w1_end] = w1_sorted.reshape(b_size, V5_CELL_HID_DIM * V5_CELL_IN_DIM)
    return g.reshape(orig_shape)


def init_v5_genome(act_mode: str | int = "bitanh") -> torch.Tensor:
    """Neutral canonical 412D V5 genome with symmetric `type5[Exc/Inhib]` and 4 spaced nuclei."""
    act_name, _ = normalize_act_mode(act_mode)
    g = torch.zeros((V5_DIM,), dtype=torch.float32)

    # Block 0 [0:12]
    g[0] = 0.0                    # gamma_d = 1.0
    g[1] = _logit(0.35)           # lam_pre = 0.35

    sw0_init = 1.2 if act_name == "lif" else 0.45
    lam_u_logit_init = -0.5 if act_name == "lif" else 0.0
    base5 = torch.tensor(
        [
            math.log(sw0_init),   # log_sw0
            lam_u_logit_init,     # logit_lam_u
            0.0,                  # log_sW -> s_W = 1.0
            2.0,                  # b_fe (high retention default)
            3.5,                  # b_fW (high retention default)
        ],
        dtype=torch.float32,
    )
    g[2:7] = base5
    g[7:12] = base5

    # Block 1 [12:32]: 4 ordered Gaussian nuclei spaced along x
    for k, x_frac in enumerate((0.15, 0.38, 0.62, 0.85)):
        off = OFF_NUC + k * V5_NUC_DIM
        g[off + 0] = _logit(x_frac)
        g[off + 1] = 0.0
        g[off + 2] = 0.0
        g[off + 3] = math.log(0.20)
        g[off + 4] = 0.0

    # Block 2 [32:135]: b_type = -0.8 (pure Exc baseline)
    g[OFF_BTYPE] = -0.8

    # Blocks 4 & 5 [202:307], [307:412]: conservative write & rewire biases
    for glu_off in (OFF_GLU_EXC, OFF_GLU_INHIB):
        g[glu_off + GLU_OFF_BI + 0] = -1.5
        g[glu_off + GLU_OFF_BI + 1] = -3.5
        g[glu_off + GLU_OFF_BREW] = -3.0

    return canonicalize_v5_genome(g)


def make_v5_zero_degenerate_genome(base_g: torch.Tensor | None = None) -> torch.Tensor:
    """Build exact zero-degenerate 412D V5 genome:
    - Topology: `W2_cell = b2_cell = W_node = W_film = w_type = W2_a = W2_mu = b2_wire = 0`,
      `b_type = -1.0`, `g[0] = 0.0 (gamma_d = 1.0)` -> pure Euclidean 12-NN, zero birth mu,
      100% homogeneous Exc across all `N_tis`.
    - Plasticity quiet point: `type5.b_fe = b_fW = +15.0`, `b_i = [-15, -15]`, `b_rew = -15.0`,
      `W_f = W_i = W_h = b_h = w_rew = 0` on both `Exc` (Block 4) and `Inhib` (Block 5) ->
      `e === 0.0`, zero rewiring (`u_rew == -15.0 <= 0`), and `W(t)` quiet near `W0`.
    """
    if base_g is None:
        g = init_v5_genome()
    else:
        g = base_g.to(dtype=torch.float32).clone()
        if int(g.numel()) != V5_DIM:
            raise ValueError(f"Expected 412D V5 genome, got shape {tuple(g.shape)}")
        g = g.reshape(V5_DIM)

    g[0] = 0.0                     # gamma_d = 1.0 > 0
    g[5] = 15.0                    # type5[Exc].b_fe
    g[6] = 15.0                    # type5[Exc].b_fW
    g[10] = 15.0                   # type5[Inhib].b_fe
    g[11] = 15.0                   # type5[Inhib].b_fW

    # Block 2: W2_cell [86:104], b2_cell [104:107], W_node [107:119], W_film [119:131], w_type [131:134], b_type [134]
    w2_start = OFF_CELL + V5_CELL_HID_DIM * V5_CELL_IN_DIM + V5_CELL_HID_DIM  # 32 + 54 = 86
    g[w2_start:OFF_BTYPE] = 0.0
    g[OFF_BTYPE] = -1.0

    # Block 3: W2_a, W2_mu, b2_wire = 0
    g[OFF_WIRE + 55 : OFF_GLU_EXC] = 0.0

    # Blocks 4 & 5: W_f=W_i=W_h=b_h=w_rew=0, b_i=[-15,-15], b_rew=-15
    for glu_off in (OFF_GLU_EXC, OFF_GLU_INHIB):
        g[glu_off + GLU_OFF_WF : glu_off + GLU_OFF_BI] = 0.0
        g[glu_off + GLU_OFF_BI : glu_off + GLU_OFF_WH] = -15.0
        g[glu_off + GLU_OFF_WH : glu_off + GLU_OFF_BREW] = 0.0
        g[glu_off + GLU_OFF_BREW] = -15.0

    return g


make_zero_degen_v5_genome = make_v5_zero_degenerate_genome


def make_wide_v5_bounds(act_mode: str | int = "bitanh") -> tuple[torch.Tensor, torch.Tensor]:
    """Wide multi-scale `gen = 0` LHS scatter bounds for unified 412D V5 genomes
    (strictly zero clamping for `gen > 0` with `meta4i_v3(..., d_idx=None)`).
    """
    act_name, _ = normalize_act_mode(act_mode)
    low = torch.zeros((V5_DIM,), dtype=torch.float32)
    high = torch.zeros((V5_DIM,), dtype=torch.float32)

    # Block 0 [0:12]
    low[0], high[0] = -1.0, 1.5
    low[1], high[1] = -2.5, 2.5
    if act_name == "lif":
        p5_lo = torch.tensor([-1.2, -2.5, -1.0, -2.0, 0.0], dtype=torch.float32)
        p5_hi = torch.tensor([ 0.8,  1.5,  2.0,  5.0, 7.0], dtype=torch.float32)
    else:
        p5_lo = torch.tensor([-2.2, -3.0, -2.0, -2.0, 0.0], dtype=torch.float32)
        p5_hi = torch.tensor([ 0.2,  3.0,  1.5,  5.0, 7.0], dtype=torch.float32)
    low[2:7], high[2:7] = p5_lo, p5_hi
    low[7:12], high[7:12] = p5_lo, p5_hi

    # Block 1 [12:32]: 4 Gaussian nuclei (4x5D)
    for k, x_center in enumerate((0.15, 0.38, 0.62, 0.85)):
        off = OFF_NUC + k * V5_NUC_DIM
        cx_logit = _logit(x_center)
        low[off + 0], high[off + 0] = cx_logit - 0.6, cx_logit + 0.6
        low[off + 1], high[off + 1] = -1.5, 1.5
        low[off + 2], high[off + 2] = -1.5, 1.5
        low[off + 3], high[off + 3] = -2.4, -0.6
        low[off + 4], high[off + 4] = -2.0, 1.5

    # Block 2 [32:135]: g_cell(8->6->3) + W_node(4x3) + W_film(4x3) + w_type(3) + b_type(1)
    p = OFF_CELL
    low[p : p + 48], high[p : p + 48] = -1.2, 1.2
    p += 48
    low[p : p + 6], high[p : p + 6] = -0.75, 0.75
    p += 6
    low[p : p + 18], high[p : p + 18] = -1.5, 1.5
    p += 18
    low[p : p + 3], high[p : p + 3] = -0.75, 0.75
    p += 3
    assert p == OFF_WNODE
    low[OFF_WNODE:OFF_WFILM], high[OFF_WNODE:OFF_WFILM] = -0.6, 0.6
    low[OFF_WFILM:OFF_WTYPE], high[OFF_WFILM:OFF_WTYPE] = -0.6, 0.6
    low[OFF_WTYPE:OFF_BTYPE], high[OFF_WTYPE:OFF_BTYPE] = -1.5, 1.5
    low[OFF_BTYPE], high[OFF_BTYPE] = -1.5, 0.5

    # Block 3 [135:202]: f_wire (10->5->2)
    bw = OFF_WIRE
    low[bw : bw + 50], high[bw : bw + 50] = -1.2, 1.2
    low[bw + 50 : bw + 55], high[bw + 50 : bw + 55] = -0.6, 0.6
    low[bw + 55 : bw + 60], high[bw + 55 : bw + 60] = -0.6, 0.6
    low[bw + 60 : bw + 65], high[bw + 60 : bw + 65] = -0.3, 0.3
    low[bw + 65 : bw + 67], high[bw + 65 : bw + 67] = -0.15, 0.15

    # Blocks 4 & 5 [202:307], [307:412]: Exc & Inhib 4-GLU + u_rew (identical bounds)
    for glu_off in (OFF_GLU_EXC, OFF_GLU_INHIB):
        low[glu_off : glu_off + V5_GLU_DIM] = -1.2
        high[glu_off : glu_off + V5_GLU_DIM] = 1.2
        low[glu_off + GLU_OFF_BA : glu_off + GLU_OFF_BA + 4] = -1.0
        high[glu_off + GLU_OFF_BA : glu_off + GLU_OFF_BA + 4] = 1.0
        low[glu_off + GLU_OFF_BB : glu_off + GLU_OFF_BB + 4] = -1.0
        high[glu_off + GLU_OFF_BB : glu_off + GLU_OFF_BB + 4] = 1.0
        low[glu_off + GLU_OFF_BI + 0], high[glu_off + GLU_OFF_BI + 0] = -5.0, 2.0
        low[glu_off + GLU_OFF_BI + 1], high[glu_off + GLU_OFF_BI + 1] = -7.0, 0.0
        low[glu_off + GLU_OFF_BH : glu_off + GLU_OFF_BH + 2] = -1.0
        high[glu_off + GLU_OFF_BH : glu_off + GLU_OFF_BH + 2] = 1.0
        low[glu_off + GLU_OFF_BREW], high[glu_off + GLU_OFF_BREW] = -5.0, -1.0

    return low, high


def decode_v5_genomes(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode unconstrained 412D V5 genome `(..., 412)` into physical, developmental, nuclei & 4-GLU tensors."""
    if int(raw_g.shape[-1]) != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    # Block 0 [0:12]
    gamma_d = torch.exp(g[:, 0].clamp(-12.0, 12.0))
    lam_pre = torch.sigmoid(g[:, 1])

    type_raw5 = g[:, 2:12].reshape(b_size, V5_N_TYPES, V5_NODE_PARAM_DIM)
    type_sigma_w0 = torch.exp(type_raw5[:, :, 0].clamp(-12.0, 12.0))
    type_lam_u_logit = type_raw5[:, :, 1].clamp(-15.0, 15.0)
    type_lam_u = torch.sigmoid(type_lam_u_logit)
    type_s_W = torch.exp(type_raw5[:, :, 2].clamp(-12.0, 12.0))
    type_b_fe = type_raw5[:, :, 3].clamp(-15.0, 15.0)
    type_b_fW = type_raw5[:, :, 4].clamp(-15.0, 15.0)

    # Block 1 [12:32]: 4 Gaussian nuclei (4x5D)
    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, V5_N_NUCLEI, V5_NUC_DIM)
    nuc_mu = 0.02 + 0.96 * torch.sigmoid(nucs[:, :, 0:3])
    nuc_sigma = torch.exp(nucs[:, :, 3].clamp(-12.0, 12.0))
    nuc_w_mix_raw = nucs[:, :, 4]
    nuc_w_mix = torch.exp(nuc_w_mix_raw.clamp(-12.0, 12.0))

    # Block 2 [32:135]: g_cell (8->6->3) + W_node (4x3) + W_film (4x3) + w_type(3) + b_type(1)
    p = OFF_CELL
    W1_cell = g[:, p : p + 48].reshape(b_size, V5_CELL_HID_DIM, V5_CELL_IN_DIM)
    p += 48
    b1_cell = g[:, p : p + 6]
    p += 6
    W2_cell = g[:, p : p + 18].reshape(b_size, V5_Z_DIM, V5_CELL_HID_DIM)
    p += 18
    b2_cell = g[:, p : p + 3]
    p += 3
    assert p == OFF_WNODE
    W_node = g[:, OFF_WNODE:OFF_WFILM].reshape(b_size, V5_NODE_DYN_DIM, V5_Z_DIM)
    W_film = g[:, OFF_WFILM:OFF_WTYPE].reshape(b_size, V5_GLU_HID, V5_Z_DIM)
    w_type = g[:, OFF_WTYPE:OFF_BTYPE]  # (B, 3)
    b_type = g[:, OFF_BTYPE]            # (B,)

    # Block 3 [135:202]: single f_wire (10->5->2)
    bw = OFF_WIRE
    W1_wire = g[:, bw : bw + 50].reshape(b_size, V5_WIRE_HID_DIM, V5_WIRE_IN_DIM)
    b1_wire = g[:, bw + 50 : bw + 55]
    W2_a = g[:, bw + 55 : bw + 60]
    W2_mu = g[:, bw + 60 : bw + 65]
    b2_wire = g[:, bw + 65 : bw + 67]

    # Blocks 4 & 5 [202:412]: Exc & Inhib 4-GLU + u_rew (2 x 105D)
    plast_w = g[:, OFF_GLU_EXC:V5_DIM].reshape(b_size, V5_N_TYPES, V5_GLU_DIM).contiguous()
    W_a = plast_w[:, :, GLU_OFF_WA:GLU_OFF_BA].reshape(b_size, V5_N_TYPES, V5_GLU_HID, V5_GLU_IN_DIM)
    b_a = plast_w[:, :, GLU_OFF_BA:GLU_OFF_WB]
    W_b = plast_w[:, :, GLU_OFF_WB:GLU_OFF_BB].reshape(b_size, V5_N_TYPES, V5_GLU_HID, V5_GLU_IN_DIM)
    b_b = plast_w[:, :, GLU_OFF_BB:GLU_OFF_WF]
    W_f = plast_w[:, :, GLU_OFF_WF:GLU_OFF_WI].reshape(b_size, V5_N_TYPES, 2, V5_GLU_HID)
    W_i = plast_w[:, :, GLU_OFF_WI:GLU_OFF_BI].reshape(b_size, V5_N_TYPES, 2, V5_GLU_HID)
    b_i = plast_w[:, :, GLU_OFF_BI:GLU_OFF_WH]
    W_h = plast_w[:, :, GLU_OFF_WH:GLU_OFF_BH].reshape(b_size, V5_N_TYPES, 2, V5_GLU_HID)
    b_h = plast_w[:, :, GLU_OFF_BH:GLU_OFF_WREW]
    w_rew = plast_w[:, :, GLU_OFF_WREW:GLU_OFF_BREW]
    b_rew = plast_w[:, :, GLU_OFF_BREW]

    out: dict[str, torch.Tensor] = {
        "gamma_d": gamma_d,
        "lam_pre": lam_pre,
        "type_raw5": type_raw5,
        "type_sigma_w0": type_sigma_w0,
        "type_lam_u_logit": type_lam_u_logit,
        "type_lam_u": type_lam_u,
        "type_s_W": type_s_W,
        "type_b_fe": type_b_fe,
        "type_b_fW": type_b_fW,
        "nuc_raw": nucs,
        "nuc_mu": nuc_mu,
        "nuc_sigma": nuc_sigma,
        "nuc_w_mix_raw": nuc_w_mix_raw,
        "nuc_w_mix": nuc_w_mix,
        "W1_cell": W1_cell,
        "b1_cell": b1_cell,
        "W2_cell": W2_cell,
        "b2_cell": b2_cell,
        "W_node": W_node,
        "W_film": W_film,
        "w_type": w_type,
        "b_type": b_type,
        "W1_wire": W1_wire,
        "b1_wire": b1_wire,
        "W2_a": W2_a,
        "W2_mu": W2_mu,
        "b2_wire": b2_wire,
        "plast_w": plast_w,
        "W_a": W_a,
        "b_a": b_a,
        "W_b": W_b,
        "b_b": b_b,
        "W_f": W_f,
        "W_i": W_i,
        "b_i": b_i,
        "W_h": W_h,
        "b_h": b_h,
        "w_rew": w_rew,
        "b_rew": b_rew,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


decode_v5_genome = decode_v5_genomes


# ---------------------------------------------------------------------------
# Spatial Geometry, Gaussian Nuclei, Deterministic Warp-32 Reduction & Development
# ---------------------------------------------------------------------------

def _det_mid_warp_tree_sum(x: torch.Tensor) -> torch.Tensor:
    """Two-level deterministic warp-32 tree reduction over `j < N_mid` matching CUDA `__shfl_down_sync` bit-for-bit.

    Args:
        x: `float32[B, N_mid, C]`
    Returns:
        `float32[B, C]`
    """
    b_size, n_mid, c_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    num_w = (n_mid + 31) // 32
    pad_n = num_w * 32 - n_mid
    if pad_n > 0:
        x_p = torch.cat([x, torch.zeros((b_size, pad_n, c_dim), dtype=x.dtype, device=x.device)], dim=1)
    else:
        x_p = x
    w = x_p.reshape(b_size, num_w, 32, c_dim)
    for off in (16, 8, 4, 2, 1):
        w = w[:, :, :off, :] + w[:, :, off:, :]
    w = w[:, :, 0, :]  # (B, num_w, C)

    if num_w > 32:
        rem = num_w - 32
        w_fold = w[:, :32, :].clone()
        w_fold[:, :rem, :] = w[:, :rem, :] + w[:, 32:, :]
        w32 = w_fold
    elif num_w < 32:
        w32 = torch.cat([w, torch.zeros((b_size, 32 - num_w, c_dim), dtype=x.dtype, device=x.device)], dim=1)
    else:
        w32 = w

    for off in (16, 8, 4, 2, 1):
        w32 = w32[:, :off, :] + w32[:, off:, :]
    return w32[:, 0, :]


def v5_sensory_coords(device: torch.device | str = "cpu") -> torch.Tensor:
    """Left-wall S (x=0), 5x4 grid (`s=0..19`): `iy = ((s%4)+0.5)/4`, `iz = ((s//4)+0.5)/5`."""
    idx = torch.arange(V5_P_SENS, dtype=torch.float32, device=device)
    iy = (idx % 4.0 + 0.5) / 4.0
    iz = (torch.floor(idx / 4.0) + 0.5) / 5.0
    ix = torch.zeros_like(iy)
    return torch.stack([ix, iy, iz], dim=-1).contiguous()


def v5_output_coords(device: torch.device | str = "cpu") -> torch.Tensor:
    """Right-wall ordinary outputs (`x=1`, `2x4` grid):
      - `0..3`: 4 muscles at `z=0.25`, `y in {0.125, 0.375, 0.625, 0.875}`
      - `4..7`: 4 global broadcast neurons at `z=0.75`, `y in {0.125, 0.375, 0.625, 0.875}`
    """
    idx = torch.arange(V5_N_OUT, dtype=torch.float32, device=device)
    iy = (idx % 4.0 + 0.5) / 4.0
    iz = (torch.floor(idx / 4.0) + 0.5) / 2.0
    ix = torch.ones_like(iy)
    return torch.stack([ix, iy, iz], dim=-1).contiguous()


def _get_wall_coords(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dkey = str(device)
    cached = _V5_WALL_COORDS_CACHE.get(dkey)
    if cached is not None:
        return cached
    val = (v5_sensory_coords(device), v5_output_coords(device))
    _V5_WALL_COORDS_CACHE[dkey] = val
    return val


def _adaptive_bg_grid_axis(n_mid: int) -> tuple[int, int, int]:
    """Return `(ax_n, n_bg, n_fg)` with `n_bg = ax_n^3 ~= round(0.28 * n_mid)` (`n_mid=768 -> 6^3=216, 552`)."""
    nm = int(n_mid)
    if nm < V5_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V5_K_CAND={V5_K_CAND}")
    target_bg = max(1, int(round(nm * 0.28)))
    ax_n = max(1, int(round(target_bg ** (1.0 / 3.0))))
    while ax_n > 1 and (ax_n ** 3) > nm:
        ax_n -= 1
    n_bg = ax_n ** 3
    n_fg = nm - n_bg
    return ax_n, n_bg, n_fg


def _v5_bg_lattice_coords(ax_n: int, device: torch.device) -> torch.Tensor:
    key = (int(ax_n), str(device))
    cached = _V5_BG_LATTICE_CACHE.get(key)
    if cached is not None:
        return cached
    ax = 0.02 + 0.96 * ((torch.arange(ax_n, dtype=torch.float32, device=device) + 0.5) / float(ax_n))
    gx, gy, gz = torch.meshgrid(ax, ax, ax, indexing="ij")
    val = torch.stack([gx, gy, gz], dim=-1).reshape(ax_n ** 3, 3).contiguous()
    _V5_BG_LATTICE_CACHE[key] = val
    return val


def _reflect_closed_box_0298(p_raw: torch.Tensor) -> torch.Tensor:
    """Mirror-reflect coordinates into `(0.02, 0.98)^3`."""
    u = (p_raw - 0.02) / 0.96
    u_ref = 1.0 - torch.abs(torch.remainder(u, 2.0) - 1.0)
    return (0.02 + 0.96 * u_ref).clamp(0.02, 0.98)


def _get_or_build_v5_seed_tpl(
    sk: int,
    n_mid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(eps_fg [n_fg,3], xi_node [n_src], eps_w [n_tis,12])` on CPU."""
    nm = int(n_mid)
    _, _, n_fg = _adaptive_bg_grid_axis(nm)
    key = (int(sk), nm)
    if key in _V5_SEED_CACHE:
        _V5_SEED_CACHE.move_to_end(key)
        return _V5_SEED_CACHE[key]
    n_tis = nm + V5_N_OUT
    n_src = V5_P_SENS + n_tis
    gen = torch.Generator(device="cpu").manual_seed(int(sk))
    eps_fg = torch.randn((n_fg, 3), generator=gen, dtype=torch.float32).contiguous()
    xi_node = torch.randn((n_src,), generator=gen, dtype=torch.float32).contiguous()
    eps_w = torch.randn((n_tis, V5_K_IN), generator=gen, dtype=torch.float32).contiguous()
    val = (eps_fg, xi_node, eps_w)
    _V5_SEED_CACHE[key] = val
    _V5_SEED_CACHE.move_to_end(key)
    while len(_V5_SEED_CACHE) > MAX_V5_SEED_CACHE:
        _V5_SEED_CACHE.popitem(last=False)
    return val


def _get_or_build_v5_dev_tpl_on_device(
    sk: int,
    n_mid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dkey = (int(sk), int(n_mid), str(device))
    if dkey in _V5_DEV_TPL_CACHE:
        _V5_DEV_TPL_CACHE.move_to_end(dkey)
        return _V5_DEV_TPL_CACHE[dkey]
    eps_fg, xi_node, eps_w = _get_or_build_v5_seed_tpl(sk, n_mid)
    if device.type == "cuda":
        val = (
            eps_fg.to(device=device, non_blocking=True),
            xi_node.to(device=device, non_blocking=True),
            eps_w.to(device=device, non_blocking=True),
        )
    else:
        val = (eps_fg, xi_node, eps_w)
    _V5_DEV_TPL_CACHE[dkey] = val
    _V5_DEV_TPL_CACHE.move_to_end(dkey)
    while len(_V5_DEV_TPL_CACHE) > MAX_V5_DEV_TPL_CACHE:
        _V5_DEV_TPL_CACHE.popitem(last=False)
    return val


def _sample_v5_pos_mid_and_quotas(
    *,
    nuc_mu: torch.Tensor,         # (B, 4, 3)
    nuc_sigma: torch.Tensor,      # (B, 4)
    nuc_w_mix_raw: torch.Tensor,  # (B, 4)
    eps_fg: torch.Tensor,         # (B, n_fg, 3)
    n_mid: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_size = int(nuc_mu.shape[0])
    dev = nuc_mu.device
    ax_n, n_bg, n_fg = _adaptive_bg_grid_axis(n_mid)
    bg_pos = _v5_bg_lattice_coords(ax_n, dev)[None, :, :].expand(b_size, n_bg, 3)
    if n_fg == 0:
        return bg_pos.contiguous(), torch.zeros((b_size, V5_N_NUCLEI), dtype=torch.long, device=dev)

    probs = torch.softmax(nuc_w_mix_raw, dim=-1)
    exact = probs * float(n_fg)
    quotas = torch.floor(exact).to(torch.long)
    rem = exact - quotas.to(torch.float32)
    deficit = n_fg - quotas.sum(dim=-1)
    order_rem = torch.argsort(rem, dim=-1, descending=True, stable=True)
    rank_rem = torch.argsort(order_rem, dim=-1)
    quotas = quotas + (rank_rem < deficit[:, None]).to(torch.long)

    ends = torch.cumsum(quotas, dim=-1)
    slots = torch.arange(n_fg, dtype=torch.long, device=dev)[None, :, None]
    g_of_m = (slots >= ends[:, None, :-1]).sum(dim=-1)
    mu_m = torch.gather(nuc_mu, 1, g_of_m[..., None].expand(b_size, n_fg, 3))
    sig_m = torch.gather(nuc_sigma, 1, g_of_m)[..., None]
    fg_pos = _reflect_closed_box_0298(mu_m + sig_m * eps_fg)
    return torch.cat([bg_pos, fg_pos], dim=1).contiguous(), quotas


def _compute_s_out_counts_fast(nb_src_mid: torch.Tensor) -> torch.Tensor:
    b_size = int(nb_src_mid.shape[0])
    dev = nb_src_mid.device
    if b_size == 0:
        return torch.zeros((0, V5_P_SENS), dtype=torch.int32, device=dev)
    flat = nb_src_mid.reshape(b_size, -1)
    nz = torch.nonzero(flat < V5_P_SENS, as_tuple=False)
    if int(nz.shape[0]) == 0:
        return torch.zeros((b_size, V5_P_SENS), dtype=torch.int32, device=dev)
    b_idx = nz[:, 0]
    s_idx = flat[b_idx, nz[:, 1]].to(torch.long)
    lin = b_idx * V5_P_SENS + s_idx
    return torch.bincount(lin, minlength=b_size * V5_P_SENS).reshape(b_size, V5_P_SENS).to(torch.int32)


def _probe_v5_wire_only(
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
    """Vectorized GPU/CPU V5 tissue placement + 4-nuclei RBF `pi_nuc` + `g_cell` + `node_type` +
    fused 32-NN / `f_wire` Top-12 producing `nb_pk`, `cand32_pk`, `mu_syn`, `s_out_min_b`.
    """
    b_size = len(seeds)
    n_tis = n_mid + V5_N_OUT
    n_src = V5_P_SENS + n_tis
    if n_src > 4096:
        raise ValueError(f"N_src={n_src} exceeds 12-bit packing capacity (4096)")

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v5_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    eps_fg_u = torch.stack([t[0] for t in tpls], dim=0)
    xi_u = torch.stack([t[1] for t in tpls], dim=0)

    if is_identity:
        eps_fg = eps_fg_u.contiguous()
        xi_node = xi_u.contiguous()
    elif is_cyclic:
        k_rep = b_size // len(uniq_seeds)
        eps_fg = eps_fg_u.repeat(k_rep, 1, 1).contiguous()
        xi_node = xi_u.repeat(k_rep, 1).contiguous()
    else:
        idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
        eps_fg = eps_fg_u.index_select(0, idx_t).contiguous()
        xi_node = xi_u.index_select(0, idx_t).contiguous()

    pos_s_1, pos_out_1 = _get_wall_coords(device)
    pos_s = pos_s_1[None, :, :].expand(b_size, V5_P_SENS, 3)
    pos_out = pos_out_1[None, :, :].expand(b_size, V5_N_OUT, 3)
    pos_mid, fg_quotas = _sample_v5_pos_mid_and_quotas(
        nuc_mu=dec["nuc_mu"],
        nuc_sigma=dec["nuc_sigma"],
        nuc_w_mix_raw=dec["nuc_w_mix_raw"],
        eps_fg=eps_fg,
        n_mid=n_mid,
    )
    pos_src = torch.cat([pos_s, pos_mid, pos_out], dim=1).contiguous()  # (B, N_src, 3)

    # 4-Gaussian nuclear RBF memberships across all N_src nodes
    d_ng = pos_src[:, :, None, :] - dec["nuc_mu"][:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (dec["nuc_sigma"] * dec["nuc_sigma"]).clamp_min(1e-24)[:, None, :]
    w_tilde = dec["nuc_w_mix"][:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    pi_nuc_all = (w_tilde / (1.0 + w_tilde.sum(dim=-1, keepdim=True))).contiguous()  # (B, N_src, 4)

    pi_nuc4 = pi_nuc_all[:, V5_P_SENS:, :].contiguous()  # (B, N_tis, 4)
    inv_pi_sum = _det_mid_warp_tree_sum(pi_nuc4[:, :n_mid, :]).clamp_min(1e-6).reciprocal().contiguous()

    # 8D g_cell differentiation across ALL N_src nodes
    c_in = torch.cat([2.0 * pos_src - 1.0, pi_nuc_all, xi_node[:, :, None]], dim=-1).contiguous()
    h_cell = torch.tanh(torch.bmm(c_in, dec["W1_cell"].transpose(1, 2)) + dec["b1_cell"][:, None, :])
    z_cell = torch.tanh(torch.bmm(h_cell, dec["W2_cell"].transpose(1, 2)) + dec["b2_cell"][:, None, :]).contiguous()

    # Cell types across ALL N_tis tissue nodes (`Sens` i<20 carries edge_kind=0)
    z_tis = z_cell[:, V5_P_SENS:, :]
    has_exc = V5_TYPE_EXC in allowed_types
    has_inh = V5_TYPE_INHIB in allowed_types
    if has_exc and has_inh:
        type_logit = torch.bmm(z_tis, dec["w_type"][:, :, None]).squeeze(-1) + dec["b_type"][:, None]
        node_type = (type_logit > 0.0).to(torch.int32).contiguous()
    elif has_inh:
        node_type = torch.full((b_size, n_tis), V5_TYPE_INHIB, dtype=torch.int32, device=device)
    else:
        node_type = torch.full((b_size, n_tis), V5_TYPE_EXC, dtype=torch.int32, device=device)

    edge_kind_src = torch.zeros((b_size, n_src), dtype=torch.int32, device=device)
    edge_kind_src[:, V5_P_SENS:] = node_type

    k_v5 = _try_import_v5_kernel() if (use_cuda_dev and device.type == "cuda") else None
    if (
        k_v5 is not None
        and hasattr(k_v5, "run_v5_develop_wire_cuda")
        and n_src <= int(getattr(k_v5, "DEV_WIRE_MAX_N_SRC", 1920))
    ):
        nb_pk, cand32_pk, mu_syn = k_v5.run_v5_develop_wire_cuda(
            pos_src,
            z_cell,
            dec["gamma_d"],
            dec["W1_wire"],
            dec["b1_wire"],
            dec["W2_a"],
            dec["W2_mu"],
            dec["b2_wire"],
            edge_kind_src=edge_kind_src,
            n_mid=n_mid,
            k_cand=V5_K_CAND,
            k_in=V5_K_IN,
            euclid_topo=euclid_topo,
            zero_birth_mu=zero_birth_mu,
        )
        nb_src = (nb_pk & 0xFFF).to(torch.int32)
    else:
        nb_pk_chunks: list[torch.Tensor] = []
        cand_pk_chunks: list[torch.Tensor] = []
        mu_chunks: list[torch.Tensor] = []
        ti_ar = torch.arange(n_tis, dtype=torch.long, device=device)
        rank_bias = torch.arange(V5_K_CAND, dtype=torch.float32, device=device) * (1e-5 / float(V5_K_CAND))
        cand_slots_ar = torch.arange(V5_K_CAND, dtype=torch.int32, device=device)[None, None, :]

        for cs in range(0, b_size, chunk_b):
            ce = min(b_size, cs + chunk_b)
            c_sz = ce - cs
            pos_c = pos_src[cs:ce]
            pos_tis_c = pos_c[:, V5_P_SENS:, :]
            c_ar = torch.arange(c_sz, dtype=torch.long, device=device)[:, None, None]

            d_raw = pos_tis_c[:, :, None, :] - pos_c[:, None, :, :]
            d2_mat = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
            d2_mat[:, ti_ar, V5_P_SENS + ti_ar] = float("inf")  # Zero self-loops
            d2_mat[:, n_mid:, :V5_P_SENS] = float("inf")        # Strictly zero S->Out shortcuts (all j >= n_mid)
            cand_src = torch.argsort(d2_mat, dim=-1, stable=True)[:, :, :V5_K_CAND]
            cand_d2 = torch.gather(d2_mat, 2, cand_src)
            cand_dist = torch.sqrt(cand_d2)

            ek_c = edge_kind_src[cs:ce]
            cand_kind = torch.gather(ek_c, 1, cand_src.reshape(c_sz, -1)).reshape(c_sz, n_tis, V5_K_CAND)
            cand32_pk_c = (cand_kind.bitwise_left_shift(12) | cand_src.to(torch.int32)).to(torch.int32)

            if euclid_topo and zero_birth_mu:
                sel_local = torch.arange(V5_K_IN, dtype=torch.long, device=device)[None, None, :].expand(
                    c_sz, n_tis, V5_K_IN
                )
                nb_src_c = cand_src[:, :, :V5_K_IN].to(torch.int32)
                nb_kind_c = cand_kind[:, :, :V5_K_IN].to(torch.int32)
                nb_pk_c = (
                    nb_kind_c.bitwise_left_shift(18)
                    | sel_local.to(torch.int32).bitwise_left_shift(12)
                    | nb_src_c
                ).to(torch.int32)
                nb_pk_chunks.append(nb_pk_c)
                cand_pk_chunks.append(cand32_pk_c)
                mu_chunks.append(torch.zeros((c_sz, n_tis, V5_K_IN), dtype=torch.float32, device=device))
                continue

            pos_send = pos_c[c_ar, cand_src]
            d_vec = pos_tis_c[:, :, None, :] - pos_send
            inv_d = torch.where(cand_d2 > 1e-12, torch.rsqrt(cand_d2.clamp_min(1e-12)), 0.0)
            u_cand = d_vec * inv_d[..., None]
            d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            d_tilde = cand_dist / d_bar

            z_c = z_cell[cs:ce]
            z_send = z_c[c_ar, cand_src]
            z_recv = z_c[:, V5_P_SENS:, None, :].expand(c_sz, n_tis, V5_K_CAND, V5_Z_DIM)
            e_cand = torch.cat([z_send, z_recv, u_cand, d_tilde[..., None]], dim=-1).reshape(
                c_sz, n_tis * V5_K_CAND, V5_WIRE_IN_DIM
            )
            delta_a_flat, delta_mu_flat = _eval_v3_wire_single(
                e_cand,
                dec["W1_wire"][cs:ce],
                dec["b1_wire"][cs:ce],
                dec["W2_a"][cs:ce],
                dec["W2_mu"][cs:ce],
                dec["b2_wire"][cs:ce],
            )
            delta_a = delta_a_flat.reshape(c_sz, n_tis, V5_K_CAND)
            delta_mu = delta_mu_flat.reshape(c_sz, n_tis, V5_K_CAND)

            if euclid_topo:
                sel_local = torch.arange(V5_K_IN, dtype=torch.long, device=device)[None, None, :].expand(
                    c_sz, n_tis, V5_K_IN
                )
            else:
                gamma_d_c = dec["gamma_d"][cs:ce, None, None]
                score_a = -gamma_d_c * d_tilde + delta_a - rank_bias[None, None, :]
                sel_local = torch.argsort(score_a, dim=-1, descending=True, stable=True)[:, :, :V5_K_IN]

            nb_src_c = torch.gather(cand_src, 2, sel_local).to(torch.int32)
            nb_kind_c = torch.gather(cand_kind, 2, sel_local).to(torch.int32)
            nb_pk_c = (
                nb_kind_c.bitwise_left_shift(18)
                | sel_local.to(torch.int32).bitwise_left_shift(12)
                | nb_src_c
            ).to(torch.int32)
            mu_c = (
                torch.zeros((c_sz, n_tis, V5_K_IN), dtype=torch.float32, device=device)
                if zero_birth_mu
                else torch.gather(delta_mu, 2, sel_local)
            )
            nb_pk_chunks.append(nb_pk_c)
            cand_pk_chunks.append(cand32_pk_c)
            mu_chunks.append(mu_c)

        nb_pk = torch.cat(nb_pk_chunks, dim=0).contiguous()
        cand32_pk = torch.cat(cand_pk_chunks, dim=0).contiguous()
        mu_syn = torch.cat(mu_chunks, dim=0).contiguous()
        nb_src = (nb_pk & 0xFFF).to(torch.int32)
        _ = cand_slots_ar

    s_out_cnt = _compute_s_out_counts_fast(nb_src[:, :n_mid, :])
    s_out_min_b = s_out_cnt.amin(dim=-1)
    s2m_cnt_t = (nb_src[:, n_mid:, :] < V5_P_SENS).sum().reshape(1).to(torch.int32)

    return {
        "pos_src": pos_src,
        "z_cell": z_cell,
        "pi_nuc_all": pi_nuc_all,
        "pi_nuc4": pi_nuc4,
        "inv_pi_sum": inv_pi_sum,
        "fg_quotas": fg_quotas,
        "node_type": node_type,
        "edge_kind_src": edge_kind_src,
        "nb_pk": nb_pk,
        "cand32_pk": cand32_pk,
        "mu_syn": mu_syn,
        "s_out_min_b": s_out_min_b,
        "s2m_cnt_t": s2m_cnt_t,
    }


def _finalize_v5_core_from_wire(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    probe: dict[str, torch.Tensor],
    n_mid: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Finalize V5 node dynamics `n_dyn4`, `n_film4`, `sigma_w0`, and `W0 = tanh(|dmu + sigma_w0_{c_j} * eps|)`."""
    b_size = len(seeds)
    n_tis = n_mid + V5_N_OUT
    z_cell = probe["z_cell"]
    z_tis = z_cell[:, V5_P_SENS:, :]
    node_type = probe["node_type"]
    edge_kind_src = probe["edge_kind_src"]
    mu_syn = probe["mu_syn"]

    cell_type_mid = node_type[:, :n_mid].contiguous()
    cell_type_mot = node_type[:, n_mid : n_mid + V5_A_PORTS].contiguous()
    cell_type_glob = node_type[:, n_mid + V5_A_PORTS : n_tis].contiguous()

    nt_long = node_type.to(torch.long)
    sigma_w0_tis = torch.gather(dec["type_sigma_w0"], 1, nt_long).contiguous()  # (B, N_tis)

    base4_tis = torch.gather(
        dec["type_raw5"][:, :, 1:5],
        1,
        nt_long[:, :, None].expand(b_size, n_tis, V5_NODE_DYN_DIM),
    )
    raw4_tis = base4_tis + torch.bmm(z_tis, dec["W_node"].transpose(1, 2))

    n_dyn4 = torch.stack(
        [
            torch.sigmoid(raw4_tis[..., 0].clamp(-15.0, 15.0)),  # lam_u
            torch.exp(raw4_tis[..., 1].clamp(-12.0, 12.0)),      # s_W
            raw4_tis[..., 2].clamp(-15.0, 15.0),                 # b_fe
            raw4_tis[..., 3].clamp(-15.0, 15.0),                 # b_fW
        ],
        dim=-1,
    ).contiguous()  # (B, N_tis, 4)

    n_film4 = torch.bmm(z_tis, dec["W_film"].transpose(1, 2)).contiguous()  # (B, N_tis, 4)

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v5_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    eps_u = torch.stack([t[2] for t in tpls], dim=0)  # (U, N_tis, 12)
    if is_identity:
        w_pre = sigma_w0_tis[:, :, None] * eps_u
    elif is_cyclic:
        u_len = len(uniq_seeds)
        k_rep = b_size // u_len
        w_pre = (sigma_w0_tis.reshape(k_rep, u_len, n_tis, 1) * eps_u[None, :, :, :]).reshape(b_size, n_tis, V5_K_IN)
    else:
        idx_t = torch.tensor(local_idx, dtype=torch.long, device=device)
        w_pre = sigma_w0_tis[:, :, None] * eps_u.index_select(0, idx_t)
    w_pre.add_(mu_syn)
    w0 = torch.tanh(w_pre.abs()).contiguous()  # Strictly in [0, 1] across ALL edges including Sens (i<20)

    return {
        "pos_src": probe["pos_src"],
        "z_cell": z_cell,
        "pi_nuc_all": probe["pi_nuc_all"],
        "pi_nuc4": probe["pi_nuc4"],
        "inv_pi_sum": probe["inv_pi_sum"],
        "fg_quotas": probe["fg_quotas"],
        "cell_type_mid": cell_type_mid,
        "cell_type_mot": cell_type_mot,
        "cell_type_glob": cell_type_glob,
        "cell_type_src": edge_kind_src,
        "node_type": node_type,
        "nb_pk": probe["nb_pk"],
        "cand32_pk": probe["cand32_pk"],
        "W0": w0,
        "n_dyn4": n_dyn4,
        "n_film4": n_film4,
        "sigma_w0": sigma_w0_tis,
        "s_out_min_b": probe["s_out_min_b"],
    }


def _repair_missing_sensory_edges_v5_batch(
    *,
    bad_idxs: list[int],
    final_seeds: list[int],
    core: dict[str, torch.Tensor],
    dec: dict[str, torch.Tensor],
    n_mid: int,
    zero_birth_mu: bool,
) -> list[int]:
    """Deterministic fallback repair after 64 resamples guaranteeing `s_out_min >= 1` while
    keeping `cand32_pk` and `nb_pk` (`edge_kind`, `cand_slot`, `src_idx`) strictly synchronized.
    """
    if not bad_idxs:
        return []
    dev = core["pos_src"].device
    idx_t = torch.tensor(bad_idxs, dtype=torch.long, device=dev)

    nb_pk_all = core["nb_pk"].index_select(0, idx_t)[:, :n_mid].detach().cpu().clone()
    cand_all = core["cand32_pk"].index_select(0, idx_t)[:, :n_mid].detach().cpu().clone()
    w0_all = core["W0"].index_select(0, idx_t)[:, :n_mid].detach().cpu().clone()
    sig_all = core["sigma_w0"].index_select(0, idx_t)[:, :n_mid].detach().cpu()
    pos_mid_all = core["pos_src"].index_select(0, idx_t)[:, V5_P_SENS : V5_P_SENS + n_mid].detach().cpu()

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
    one_t = torch.ones((1,), dtype=torch.float32)
    zero3_t = torch.zeros((3,), dtype=torch.float32)
    new_mins: list[int] = []

    pending_m: list[int] = []
    pending_j: list[int] = []
    pending_slot: list[int] = []
    pending_sig: list[float] = []
    pending_eps: list[float] = []
    pending_e: list[torch.Tensor] = []

    for m, orig_b in enumerate(bad_idxs):
        nb_pk_cpu = nb_pk_all[m]
        cand_cpu = cand_all[m]
        w0_cpu = w0_all[m]
        nb_src_np = (nb_pk_cpu.numpy() & 0xFFF).astype(np.int32, copy=True)
        cand_src_np = (cand_cpu.numpy() & 0xFFF).astype(np.int32, copy=True)
        s_counts_list = [int(x) for x in np.bincount(nb_src_np[nb_src_np < V5_P_SENS], minlength=V5_P_SENS).tolist()]
        missing_s = [s_i for s_i, c_i in enumerate(s_counts_list) if c_i < 1]
        if not missing_s:
            new_mins.append(int(min(s_counts_list)))
            continue

        sk_b = int(final_seeds[orig_b])
        _, _, eps_m = _get_or_build_v5_seed_tpl(sk_b, n_mid)
        pos_mid = pos_mid_all[m]
        sig_m = sig_all[m]

        used_mid: set[int] = set()
        for s_id in missing_s:
            d_vec_all = pos_mid - pos_s_cpu[s_id][None, :]
            d2_all = (
                d_vec_all[:, 0] * d_vec_all[:, 0] + d_vec_all[:, 1] * d_vec_all[:, 1]
            ) + d_vec_all[:, 2] * d_vec_all[:, 2]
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

            slot = V5_K_IN - 1
            row_j = nb_src_np[j_pick]
            for sl_try in range(V5_K_IN - 1, -1, -1):
                old_src = int(row_j[sl_try])
                if old_src >= V5_P_SENS or s_counts_list[old_src] > 1:
                    slot = sl_try
                    if old_src < V5_P_SENS:
                        s_counts_list[old_src] -= 1
                    break
            s_counts_list[s_id] += 1
            row_j[slot] = s_id

            # Synchronize `cand32_pk` and `nb_pk` (`edge_kind=0` for sensory `s_id < 20`)
            matches = np.where(cand_src_np[j_pick] == s_id)[0]
            if len(matches) > 0:
                c_slot = int(matches[0])
            else:
                c_slot = int((int(nb_pk_cpu[j_pick, slot].item()) >> 12) & 0x1F)
                cand_src_np[j_pick, c_slot] = s_id
                cand_cpu[j_pick, c_slot] = int(s_id)  # (0 << 12) | s_id
            nb_pk_cpu[j_pick, slot] = (c_slot << 12) | int(s_id)  # (0 << 18) | (c_slot << 12) | s_id

            sig_j = float(sig_m[j_pick].item())
            eps_val = float(eps_m[j_pick, slot].item())
            if zero_birth_mu:
                w0_cpu[j_pick, slot] = math.tanh(abs(sig_j * eps_val))
            else:
                assert z_all is not None
                dv = pos_mid[j_pick] - pos_s_cpu[s_id]
                d2 = float((dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).item())
                u_ij = dv / math.sqrt(max(d2, 1e-12)) if d2 > 1e-12 else zero3_t
                e_1 = torch.cat(
                    [z_all[m, s_id], z_all[m, V5_P_SENS + j_pick], u_ij, one_t],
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
            w0_all[m, j_pick, slot] = math.tanh(abs(float(mu_val) + sig_j * eps_val))

    core["nb_pk"][:, :n_mid].index_copy_(0, idx_t, nb_pk_all.to(device=dev))
    core["cand32_pk"][:, :n_mid].index_copy_(0, idx_t, cand_all.to(device=dev))
    core["W0"][:, :n_mid].index_copy_(0, idx_t, w0_all.to(device=dev))
    core["s_out_min_b"].index_copy_(0, idx_t, torch.tensor(new_mins, dtype=torch.int32, device=dev))
    return new_mins


def develop_v5_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    n_mid: int = DEFAULT_N_MID,
    allowed_types: tuple[int, ...] | list[int] = (0, 1),
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    plast_mode: str | int = "glu4",
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
) -> dict[str, Any]:
    """Develop a batch of unified 412D V5 genomes on `device` into privilege-free strict-Dale tissue.

    Exports buffers matching `celltype_v5_kernel.run_v5_rollout_cuda`:
      - `nb_pk: int32[B, N_tis, 12]` (`(edge_kind << 18) | (cand_slot << 12) | src_idx`)
      - `cand32_pk: int32[B, N_tis, 32]` (`(edge_kind << 12) | src_idx`)
      - `node_type: int32[B, N_tis]` in `{0:Exc, 1:Inhib}`
      - `W0: float32[B, N_tis, 12]` in `[0, 1]`
      - `n_dyn4: float32[B, N_tis, 4] = [lam_u, s_W, b_fe, b_fW]`
      - `n_film4: float32[B, N_tis, 4]`
      - `pi_nuc4: float32[B, N_tis, 4]`, `inv_pi_sum: float32[B, 4]`
      - `plast_w: float32[B, 2, 105]`, `g_lam_pre: float32[B]`
    """
    enforce_pure_fp32()
    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes
    b_size = int(g_in.shape[0])
    dim_in = int(g_in.shape[-1])
    if dim_in != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(g_in.shape)}")

    if isinstance(birth_seeds, int):
        seeds_l = [int(birth_seeds)] * b_size if b_size == 1 else []
    else:
        seeds_l = [int(s) for s in birth_seeds]
    if len(seeds_l) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(seeds_l)}")

    dev = torch.device(g_in.device if device is None else device)
    body_name, body_id = normalize_body_mode(body_mode)
    act_name, act_id = normalize_act_mode(act_mode)
    wire_name, wire_id = normalize_wire_mode(wire_mode)
    plast_name, plast_id = normalize_plast_mode(plast_mode)
    allow_tup = tuple(sorted(set(int(t) for t in allowed_types)))
    if not allow_tup or any(t not in (V5_TYPE_EXC, V5_TYPE_INHIB) for t in allow_tup):
        raise ValueError(f"Invalid V5 allowed_types={allowed_types!r}; expected subset of (0, 1)")

    g_can = canonicalize_v5_genome(g_in.to(device=dev, dtype=torch.float32))
    dec = decode_v5_genomes(g_can)
    nm = int(n_mid)
    if nm < V5_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V5_K_CAND={V5_K_CAND}")
    n_tis = nm + V5_N_OUT
    n_src = V5_P_SENS + n_tis

    probe0 = _probe_v5_wire_only(
        dec=dec,
        seeds=seeds_l,
        n_mid=nm,
        allowed_types=allow_tup,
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
        _probe_copy_keys = (
            "pos_src",
            "z_cell",
            "pi_nuc_all",
            "pi_nuc4",
            "inv_pi_sum",
            "fg_quotas",
            "node_type",
            "edge_kind_src",
            "nb_pk",
            "cand32_pk",
            "mu_syn",
            "s_out_min_b",
        )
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
            sub_dec = {k: dec[k].index_select(0, idx_rep) for k in _V5_WIRE_RESAMPLE_KEYS}
            sub_seeds = [seeds_l[b] + a * 1_000_003 for b in bad_idxs for a in range(cur_att, a_end)]

            sub_probe = _probe_v5_wire_only(
                dec=sub_dec,
                seeds=sub_seeds,
                n_mid=nm,
                allowed_types=allow_tup,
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

    core = _finalize_v5_core_from_wire(
        dec=dec,
        seeds=final_seeds,
        probe=probe0,
        n_mid=nm,
        device=dev,
    )

    fallback_cnt = len(bad_idxs)
    if bad_idxs:
        repaired_mins = _repair_missing_sensory_edges_v5_batch(
            bad_idxs=bad_idxs,
            final_seeds=final_seeds,
            core=core,
            dec=dec,
            n_mid=nm,
            zero_birth_mu=bool(zero_birth_mu),
        )
        for orig_b, new_min in zip(bad_idxs, repaired_mins):
            s_mins_cur[orig_b] = new_min

    assert s_to_m_shortcuts == 0, f"Forbidden S->Out shortcuts detected: {s_to_m_shortcuts}"
    s_out_min = int(min(s_mins_cur)) if s_mins_cur else 0
    assert s_out_min >= 1, f"Failed to guarantee s_out_min >= 1 (got {s_out_min})"

    n_dyn4 = core["n_dyn4"]
    n_film4 = core["n_film4"]
    plast_w = dec["plast_w"].reshape(b_size, V5_N_TYPES, V5_GLU_DIM).contiguous()
    g_lam_pre = dec["lam_pre"].reshape(b_size).contiguous()

    return {
        "b_size": b_size,
        "port_dim": V5_P_SENS,
        "n_mid": nm,
        "a_ports": V5_A_PORTS,
        "g_glob": V5_G_GLOB,
        "n_out": V5_N_OUT,
        "n_tis": n_tis,
        "n_src": n_src,
        "k_in": V5_K_IN,
        "k_cand": V5_K_CAND,
        "body_mode_name": body_name,
        "body_mode": body_id,
        "act_mode_name": act_name,
        "act_mode": act_id,
        "wire_mode_name": wire_name,
        "wire_mode": wire_id,
        "rewire_mode": (wire_id == V5_WIRE_REWIRE),
        "plast_mode_name": plast_name,
        "plast_mode": plast_id,
        "allowed_types": allow_tup,
        "pos_src": core["pos_src"],
        "z_cell": core["z_cell"],
        "pi_nuc_all": core["pi_nuc_all"],
        "pi_nuc4": core["pi_nuc4"],        # float32[B, N_tis, 4]
        "inv_pi_sum": core["inv_pi_sum"],  # float32[B, 4]
        "fg_quotas": core["fg_quotas"],    # int64[B, 4]
        "nuc_mu": dec["nuc_mu"],           # float32[B, 4, 3]
        "nuc_sigma": dec["nuc_sigma"],     # float32[B, 4]
        "cell_type_mid": core["cell_type_mid"],
        "cell_type_mot": core["cell_type_mot"],
        "cell_type_glob": core["cell_type_glob"],
        "cell_type_src": core["cell_type_src"],
        "node_type": core["node_type"],    # int32[B, N_tis] in {0, 1}
        "nb_pk": core["nb_pk"],            # int32[B, N_tis, 12]
        "cand32_pk": core["cand32_pk"],    # int32[B, N_tis, 32]
        "W0": core["W0"],                  # float32[B, N_tis, 12] in [0, 1]
        "n_dyn4": n_dyn4,                  # float32[B, N_tis, 4] = [lam_u, s_W, b_fe, b_fW]
        "n_film4": n_film4,                # float32[B, N_tis, 4]
        "plast_w": plast_w,                # float32[B, 2, 105]
        "g_lam_pre": g_lam_pre,            # float32[B]
        "sigma_w0": core["sigma_w0"],      # float32[B, N_tis]
        "lam_u": n_dyn4[..., 0],
        "s_W": n_dyn4[..., 1],
        "b_fe": n_dyn4[..., 2],
        "b_fW": n_dyn4[..., 3],
        "lam_pre": g_lam_pre,
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "s_out_min": s_out_min,
        "s_out_min_b": core["s_out_min_b"],
        "s_out_resample_steps": resample_steps,
        "s_out_fallback_cnt": fallback_cnt,
    }


def permute_v5_dev_bufs(
    dev_bufs: dict[str, Any],
    tau_s: torch.Tensor | Sequence[int] | list[int] | tuple[int, ...],
    tau_m: torch.Tensor | Sequence[int] | list[int] | tuple[int, ...],
) -> dict[str, Any]:
    """Permute brain sensory ports (`s_old -> tau_s[s_old]`, S_20) and motor ports
    (`k_old -> tau_m[k_old]`, S_4), leaving middle neurons (`0..n_mid-1`) and right-wall
    global broadcast neurons (`n_mid+4..n_mid+7`) in place, matching
    `celltype_v5_pond.permute_pond_v5_batch_ports(batch, tau_s, tau_m)` for bit-exact `dual_perm == 0.0`.
    """
    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    ts = torch.as_tensor(tau_s, dtype=torch.long, device=dev).reshape(-1)
    tm = torch.as_tensor(tau_m, dtype=torch.long, device=dev).reshape(-1)
    if int(ts.numel()) != V5_P_SENS or int(tm.numel()) != V5_A_PORTS:
        raise ValueError(f"Expected tau_s({V5_P_SENS}) and tau_m({V5_A_PORTS}), got {ts.numel()}, {tm.numel()}")

    inv_ts = torch.argsort(ts)
    inv_tm = torch.argsort(tm)

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    glob_ar = torch.arange(n_mid + V5_A_PORTS, n_mid + V5_N_OUT, dtype=torch.long, device=dev)
    tis_gather = torch.cat([mid_ar, n_mid + inv_tm, glob_ar], dim=0)
    src_gather = torch.cat([inv_ts, V5_P_SENS + tis_gather], dim=0)
    src_map = torch.cat([ts, V5_P_SENS + mid_ar, V5_P_SENS + n_mid + tm, V5_P_SENS + glob_ar], dim=0).to(torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(torch.long)
    hi_old = nb_old & (~0xFFF)
    nb_new = (hi_old | src_map[src_old])[:, tis_gather, :].contiguous()

    out: dict[str, Any] = dict(dev_bufs)
    if "cand32_pk" in dev_bufs and isinstance(dev_bufs["cand32_pk"], torch.Tensor):
        c_old = dev_bufs["cand32_pk"]
        c_src_old = (c_old & 0xFFF).to(torch.long)
        c_hi_old = c_old & (~0xFFF)
        out["cand32_pk"] = (c_hi_old | src_map[c_src_old])[:, tis_gather, :].contiguous()

    out["pos_src"] = dev_bufs["pos_src"][:, src_gather, :].contiguous()
    if "z_cell" in dev_bufs and isinstance(dev_bufs["z_cell"], torch.Tensor):
        out["z_cell"] = dev_bufs["z_cell"][:, src_gather, :].contiguous()
    if "pi_nuc_all" in dev_bufs and isinstance(dev_bufs["pi_nuc_all"], torch.Tensor):
        out["pi_nuc_all"] = dev_bufs["pi_nuc_all"][:, src_gather, :].contiguous()
    out["pi_nuc4"] = dev_bufs["pi_nuc4"][:, tis_gather, :].contiguous()
    out["cell_type_src"] = dev_bufs["cell_type_src"][:, src_gather].contiguous()
    out["node_type"] = dev_bufs["node_type"][:, tis_gather].contiguous()
    out["cell_type_mid"] = out["node_type"][:, :n_mid].contiguous()
    out["cell_type_mot"] = out["node_type"][:, n_mid : n_mid + V5_A_PORTS].contiguous()
    out["cell_type_glob"] = out["node_type"][:, n_mid + V5_A_PORTS :].contiguous()
    out["nb_pk"] = nb_new
    out["W0"] = dev_bufs["W0"][:, tis_gather, :].contiguous()
    n_dyn_p = dev_bufs["n_dyn4"][:, tis_gather, :].contiguous()
    out["n_dyn4"] = n_dyn_p
    out["n_film4"] = dev_bufs["n_film4"][:, tis_gather, :].contiguous()
    if "sigma_w0" in dev_bufs and isinstance(dev_bufs["sigma_w0"], torch.Tensor):
        out["sigma_w0"] = dev_bufs["sigma_w0"][:, tis_gather].contiguous()
    out["lam_u"] = n_dyn_p[..., 0]
    out["s_W"] = n_dyn_p[..., 1]
    out["b_fe"] = n_dyn_p[..., 2]
    out["b_fW"] = n_dyn_p[..., 3]
    return out


# ---------------------------------------------------------------------------
# Pure-FP32 Lifted-Tree `4-GLU + u_rew` Reference Rollout (`rollout_v5_pytorch`)
# ---------------------------------------------------------------------------

def _slice_v5_dev_bufs(dev_bufs: dict[str, Any], b_take: int) -> dict[str, Any]:
    out: dict[str, Any] = dict(dev_bufs)
    out["b_size"] = int(b_take)
    for k in (
        "pos_src", "z_cell", "pi_nuc_all", "pi_nuc4", "inv_pi_sum", "fg_quotas",
        "nuc_mu", "nuc_sigma", "cell_type_mid", "cell_type_mot", "cell_type_glob",
        "cell_type_src", "node_type", "nb_pk", "cand32_pk", "W0", "n_dyn4", "n_film4",
        "plast_w", "g_lam_pre", "sigma_w0", "lam_u", "s_W", "b_fe", "b_fW", "lam_pre",
        "s_out_min_b",
    ):
        val = dev_bufs.get(k)
        if isinstance(val, torch.Tensor):
            out[k] = val[:b_take].contiguous()
    return out


def _unpack_glu4_params(pw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Unpack `pw` of shape `(..., 105)` into `W_a, b_a, W_b, b_b, W_f, W_i, b_i, W_h, b_h, w_rew, b_rew`."""
    lead = pw.shape[:-1]
    return {
        "W_a": pw[..., GLU_OFF_WA:GLU_OFF_BA].reshape(*lead, V5_GLU_HID, V5_GLU_IN_DIM),
        "b_a": pw[..., GLU_OFF_BA:GLU_OFF_WB],
        "W_b": pw[..., GLU_OFF_WB:GLU_OFF_BB].reshape(*lead, V5_GLU_HID, V5_GLU_IN_DIM),
        "b_b": pw[..., GLU_OFF_BB:GLU_OFF_WF],
        "W_f": pw[..., GLU_OFF_WF:GLU_OFF_WI].reshape(*lead, 2, V5_GLU_HID),
        "W_i": pw[..., GLU_OFF_WI:GLU_OFF_BI].reshape(*lead, 2, V5_GLU_HID),
        "b_i": pw[..., GLU_OFF_BI:GLU_OFF_WH],
        "W_h": pw[..., GLU_OFF_WH:GLU_OFF_BH].reshape(*lead, 2, V5_GLU_HID),
        "b_h": pw[..., GLU_OFF_BH:GLU_OFF_WREW],
        "w_rew": pw[..., GLU_OFF_WREW:GLU_OFF_BREW],
        "b_rew": pw[..., GLU_OFF_BREW],
    }


def _glu4_pre_inv_branch(
    *,
    W_br: torch.Tensor,     # (..., 4, 8)
    b_br: torch.Tensor,     # (..., 4)
    h_t: torch.Tensor,      # (..., 1)
    dh_t: torch.Tensor,     # (..., 1)
    m_semi: torch.Tensor,   # (..., 1)
    g0: torch.Tensor,       # (..., 1)
    g1: torch.Tensor,       # (..., 1)
    beta_node: torch.Tensor | None = None,  # (..., 4) or None
) -> torch.Tensor:
    """Exact lifted node-invariant preactivation matching CUDA `--fmad=false`."""
    t12 = W_br[..., 1] * h_t + W_br[..., 2] * dh_t
    t45 = W_br[..., 4] * g0 + W_br[..., 5] * g1
    t345 = W_br[..., 3] * m_semi + t45
    bias = (b_br + beta_node) if beta_node is not None else b_br
    return (t12 + t345) + bias


def _glu4_step_from_pre_inv(
    *,
    pre_inv_a: torch.Tensor,  # (..., 4) (broadcastable to edges)
    pre_inv_b: torch.Tensor,  # (..., 4)
    v0: torch.Tensor,         # (...,) = sgn * p_in
    e: torch.Tensor,          # (...,)
    w: torch.Tensor,          # (...,)
    b_fe: torch.Tensor,       # (...,)
    b_fW: torch.Tensor,       # (...,)
    p: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact edge-level 4-GLU + u_rew evaluation using lifted tree & 4D balanced binary readout."""
    W_a = p["W_a"]
    W_b = p["W_b"]
    v0_u = v0[..., None]
    e_u = e[..., None]
    w_u = w[..., None]

    pre_edge_a = (W_a[..., 0] * v0_u + W_a[..., 6] * e_u) + W_a[..., 7] * w_u
    pre_edge_b = (W_b[..., 0] * v0_u + W_b[..., 6] * e_u) + W_b[..., 7] * w_u

    a = torch.tanh(pre_inv_a + pre_edge_a)
    b = torch.tanh(pre_inv_b + pre_edge_b)
    q = a * b  # (..., 4)

    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    W_f = p["W_f"]
    pre_fe = ((W_f[..., 0, 0] * q0 + W_f[..., 0, 1] * q1) + (W_f[..., 0, 2] * q2 + W_f[..., 0, 3] * q3)) + b_fe
    pre_fW = ((W_f[..., 1, 0] * q0 + W_f[..., 1, 1] * q1) + (W_f[..., 1, 2] * q2 + W_f[..., 1, 3] * q3)) + b_fW
    f_e = torch.sigmoid(pre_fe)
    f_W = torch.sigmoid(pre_fW)

    W_i = p["W_i"]
    b_i = p["b_i"]
    pre_ie = ((W_i[..., 0, 0] * q0 + W_i[..., 0, 1] * q1) + (W_i[..., 0, 2] * q2 + W_i[..., 0, 3] * q3)) + b_i[..., 0]
    pre_iW = ((W_i[..., 1, 0] * q0 + W_i[..., 1, 1] * q1) + (W_i[..., 1, 2] * q2 + W_i[..., 1, 3] * q3)) + b_i[..., 1]
    i_e = torch.sigmoid(pre_ie)
    i_W = torch.sigmoid(pre_iW)

    W_h = p["W_h"]
    b_h = p["b_h"]
    pre_he = ((W_h[..., 0, 0] * q0 + W_h[..., 0, 1] * q1) + (W_h[..., 0, 2] * q2 + W_h[..., 0, 3] * q3)) + b_h[..., 0]
    pre_hW = ((W_h[..., 1, 0] * q0 + W_h[..., 1, 1] * q1) + (W_h[..., 1, 2] * q2 + W_h[..., 1, 3] * q3)) + b_h[..., 1]
    s_e = torch.tanh(pre_he)
    s_W_tilde = torch.tanh(pre_hW)

    w_rew = p["w_rew"]
    u_rew = (
        (w_rew[..., 0] * q0 + w_rew[..., 1] * q1)
        + (w_rew[..., 2] * q2 + w_rew[..., 3] * q3)
    ) + p["b_rew"]

    e_new = (f_e * e + i_e * s_e).clamp(-1.0, 1.0)
    w_new = (f_W * w + i_W * s_W_tilde).clamp(0.0, 1.0)
    return e_new, w_new, f_e, f_W, i_e, i_W, u_rew


def _summarize_v5_gate_samples(
    samples: dict[str, list[torch.Tensor]],
    mask_bn: torch.Tensor | None,
) -> dict[str, dict[str, float | int | None]]:
    gate_names = ("f_e", "f_W", "i_e", "i_W", "u_rew")
    if not samples["f_e"] or (mask_bn is not None and not bool(mask_bn.any().item())):
        return {
            gn: {"p10": None, "med": None, "p90": None, "mean": None, "n_samples": 0}
            for gn in gate_names
        }
    q_probs = torch.tensor([0.10, 0.50, 0.90], dtype=torch.float32)
    mask_cpu = mask_bn.detach().cpu() if mask_bn is not None else None
    out: dict[str, dict[str, float | int | None]] = {}
    for gn in gate_names:
        stacked = torch.stack(samples[gn], dim=0)
        flat = (stacked[:, mask_cpu, :] if mask_cpu is not None else stacked).reshape(-1).to(torch.float32)
        n_samp = int(flat.numel())
        if n_samp == 0:
            out[gn] = {"p10": None, "med": None, "p90": None, "mean": None, "n_samples": 0}
            continue
        mean_v = float(flat.mean().item())
        if n_samp > 1_000_000:
            step_q = (n_samp + 999_999) // 1_000_000
            q_vec = torch.quantile(flat[::step_q], q_probs)
        else:
            q_vec = torch.quantile(flat, q_probs)
        out[gn] = {
            "p10": round(float(q_vec[0].item()), 5),
            "med": round(float(q_vec[1].item()), 5),
            "p90": round(float(q_vec[2].item()), 5),
            "mean": round(mean_v, 5),
            "n_samples": n_samp,
        }
    return out


@torch.no_grad()
def rollout_v5_pytorch(
    pond_batch: PondV5Batch,
    *,
    nb_pk: torch.Tensor,                       # int32[B, N_tis, 12]
    cand32_pk: torch.Tensor | None = None,     # int32[B, N_tis, 32]
    node_type: torch.Tensor,                   # int32[B, N_tis] in {0, 1}
    W_init: torch.Tensor,                      # float32[B, N_tis, 12] in [0, 1]
    n_dyn4: torch.Tensor,                      # float32[B, N_tis, 4] = [lam_u, s_W, b_fe, b_fW]
    n_film4: torch.Tensor,                     # float32[B, N_tis, 4]
    pi_nuc4: torch.Tensor,                     # float32[B, N_tis, 4]
    inv_pi_sum: torch.Tensor,                  # float32[B, 4]
    plast_w: torch.Tensor | None = None,       # float32[B, 2, 105]
    g_lam_pre: torch.Tensor,                   # float32[B]
    n_mid: int | None = None,
    body_mode: int | str | None = None,
    act_mode: int | str = V5_ACT_BITANH,
    wire_mode: int | str | None = None,
    rewire_mode: bool | None = None,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,  # float32[B or B_pond, T, 4]
    lesion_mask: torch.Tensor | None = None,      # bool/uint8[B, N_mid]
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    return_gate_stats: bool = False,
    gate_sample_stride: int | None = None,
    init_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-FP32 PyTorch reference rollout for Celltype Graph V5 (412D Plan-A),
    bit-aligned with `celltype_v5_kernel.run_v5_rollout_cuda`.
    """
    _ = chunk_trials
    enforce_pure_fp32()

    dev = nb_pk.device
    b_size, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    assert k_in == V5_K_IN, f"Expected k_in={V5_K_IN}, got {k_in}"
    nm = n_tis - V5_N_OUT if n_mid is None else int(n_mid)
    assert nm + V5_N_OUT == n_tis and nm > 0, f"Mismatched n_mid={nm} vs n_tis={n_tis}"
    n_src = V5_P_SENS + n_tis

    eff_body_raw = pond_batch.body_mode if body_mode is None else body_mode
    _, body_id = normalize_body_mode(eff_body_raw)
    if int(pond_batch.body_mode) != body_id:
        raise ValueError(f"pond_batch.body_mode={pond_batch.body_mode} != requested body_mode={body_id}")
    _, act_id = normalize_act_mode(act_mode)

    if rewire_mode is not None:
        rewire_flag = bool(rewire_mode)
    elif wire_mode is not None:
        _, wid = normalize_wire_mode(wire_mode)
        rewire_flag = wid == V5_WIRE_REWIRE
    else:
        rewire_flag = False
    eff_rewire = rewire_flag and (not no_rewire) and bool(plastic)

    if pond_batch.device != dev:
        pond_batch = pond_batch.to(dev)
    b_pond = int(pond_batch.batch_size)
    if b_size > 0 and b_size != b_pond:
        if b_pond > 0 and (b_size % b_pond) == 0:
            pond_batch = v5_pond.repeat_pond_v5_batch(pond_batch, b_size // b_pond)
        else:
            raise ValueError(f"Incompatible PondV5Batch size B_pond={b_pond} for organism batch B={b_size}")

    if init_state is not None:
        ps_in = _clone_pond_state(init_state["pond_state"], dev)
        t_done0 = int(ps_in.get("t_done", 0))
        pond = PondWorldV5(pond_batch, init_state=ps_in)
        W = init_state["W"].to(device=dev, dtype=torch.float32).clone()
        e = init_state["e"].to(device=dev, dtype=torch.float32).clone()
        u = init_state["u"].to(device=dev, dtype=torch.float32).clone()
        h = init_state["h"].to(device=dev, dtype=torch.float32).clone()
        p_src = init_state["p"].to(device=dev, dtype=torch.float32).clone()
        nb_cur = (init_state["nb_pk"] if "nb_pk" in init_state else nb_pk).to(device=dev, dtype=torch.int32).clone()
    else:
        t_done0 = 0
        pond = PondWorldV5(pond_batch)
        W = W_init.to(device=dev, dtype=torch.float32).clone()
        e = torch.zeros((b_size, n_tis, V5_K_IN), dtype=torch.float32, device=dev)
        u = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        p_src = torch.zeros((b_size, n_src), dtype=torch.float32, device=dev)
        nb_cur = nb_pk.to(device=dev, dtype=torch.int32).clone()

    run_ticks = (
        int(total_ticks)
        if total_ticks is not None
        else max(0, int(pond_batch.total_ticks) - t_done0)
    )

    phi_fog_b = pond_batch.phi_fog.to(device=dev, dtype=torch.int32)
    if zero_h_fog and (not no_fog) and t_done0 == 0:
        hit_fog_0 = (phi_fog_b % V5_FOG_PERIOD) == 80
        if bool(hit_fog_0.any().item()):
            m2 = hit_fog_0[:, None]
            u[:, :nm] = torch.where(m2, 0.0, u[:, :nm])
            h[:, :nm] = torch.where(m2, 0.0, h[:, :nm])
            p_src[:, V5_P_SENS : V5_P_SENS + nm] = torch.where(m2, 0.0, p_src[:, V5_P_SENS : V5_P_SENS + nm])
            u[:, nm + V5_A_PORTS :] = torch.where(m2, 0.0, u[:, nm + V5_A_PORTS :])
            h[:, nm + V5_A_PORTS :] = torch.where(m2, 0.0, h[:, nm + V5_A_PORTS :])
            p_src[:, V5_P_SENS + nm + V5_A_PORTS :] = torch.where(
                m2, 0.0, p_src[:, V5_P_SENS + nm + V5_A_PORTS :]
            )

    les_tis: torch.Tensor | None = None
    if lesion_mask is not None:
        lm_b = lesion_mask.to(device=dev, dtype=torch.bool)
        if tuple(lm_b.shape) != (b_size, nm):
            raise ValueError(f"Expected lesion_mask shape {(b_size, nm)}, got {tuple(lm_b.shape)}")
        les_tis = torch.cat(
            [lm_b, torch.zeros((b_size, V5_N_OUT), dtype=torch.bool, device=dev)],
            dim=1,
        )
        u = torch.where(les_tis, 0.0, u)
        h = torch.where(les_tis, 0.0, h)
        p_src[:, V5_P_SENS:] = torch.where(les_tis, 0.0, p_src[:, V5_P_SENS:])
        e = torch.where(les_tis[:, :, None], 0.0, e)

    n_dyn_f = n_dyn4.to(device=dev, dtype=torch.float32)
    eff_lam_u = n_dyn_f[..., 0]
    eff_s_W = n_dyn_f[..., 1]
    eff_b_fe = n_dyn_f[..., 2][:, :, None]
    eff_b_fW = n_dyn_f[..., 3][:, :, None]
    decay_u = 1.0 - eff_lam_u

    n_film_f = n_film4.to(device=dev, dtype=torch.float32)
    pi_nuc_f = pi_nuc4.to(device=dev, dtype=torch.float32)
    pi_mid_f = pi_nuc_f[:, :nm, :]
    inv_pi_f = inv_pi_sum.to(device=dev, dtype=torch.float32)

    if isinstance(g_lam_pre, (int, float)):
        lam_pre_col = torch.full((b_size, 1), float(g_lam_pre), dtype=torch.float32, device=dev)
    else:
        lp_t = g_lam_pre.to(device=dev, dtype=torch.float32)
        lam_pre_col = lp_t.reshape(1, 1).expand(b_size, 1) if lp_t.ndim == 0 else lp_t.reshape(b_size, 1)
    om_lam_pre = 1.0 - lam_pre_col

    upd_node_mask: torch.Tensor | None = None
    if freeze_mid_plast:
        # Freeze both middle layer (j < N_mid) and right-wall global broadcast neurons (j >= N_mid + 4);
        # keep ONLY the 4 muscle neurons (N_mid <= j < N_mid + 4) plastic.
        upd_node_mask = torch.zeros((b_size, n_tis), dtype=torch.bool, device=dev)
        upd_node_mask[:, nm : nm + V5_A_PORTS] = True
    if les_tis is not None:
        upd_node_mask = (~les_tis) if upd_node_mask is None else (upd_node_mask & (~les_tis))

    cand_pk_t: torch.Tensor | None = None
    occ_mask: torch.Tensor | None = None
    if eff_rewire:
        if cand32_pk is None:
            raise ValueError("rollout_v5_pytorch with rewire_mode=True requires cand32_pk [B, N_tis, 32]")
        cand_pk_t = cand32_pk.to(device=dev, dtype=torch.int32)
        occ_mask = torch.zeros((b_size, n_tis), dtype=torch.int32, device=dev)
        c_slots = (nb_cur >> 12) & 0x1F
        for r_i in range(V5_K_IN):
            occ_mask = occ_mask | (1 << c_slots[:, :, r_i])

    pw_node_params: dict[str, torch.Tensor] | None = None
    if plastic:
        if plast_w is None:
            raise ValueError("rollout_v5_pytorch with plastic=True requires plast_w [B, 2, 105]")
        pw_t = plast_w.to(device=dev, dtype=torch.float32)
        if tuple(pw_t.shape) != (b_size, V5_N_TYPES, V5_GLU_DIM):
            raise ValueError(f"Expected plast_w shape {(b_size, V5_N_TYPES, V5_GLU_DIM)}, got {tuple(pw_t.shape)}")
        nt_long = node_type.to(device=dev, dtype=torch.long)
        pw_node = torch.gather(pw_t, 1, nt_long[:, :, None].expand(b_size, n_tis, V5_GLU_DIM))
        pw_node_params = _unpack_glu4_params(pw_node)

    shuf_t: torch.Tensor | None = None
    if shuf_intero_ext is not None:
        shuf_raw = shuf_intero_ext.to(device=dev, dtype=torch.float32)
        b_sh = int(shuf_raw.shape[0])
        if b_sh != b_size:
            if b_sh > 0 and (b_size % b_sh) == 0:
                shuf_t = shuf_raw.repeat(b_size // b_sh, 1, 1)
            else:
                raise ValueError(f"Incompatible shuf_intero_ext batch size {b_sh} for B={b_size}")
        else:
            shuf_t = shuf_raw
        shuf_use_global = int(shuf_t.shape[1]) >= (t_done0 + run_ticks)
    else:
        shuf_use_global = False

    rew_trace = torch.empty((b_size, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    intero_trace = (
        torch.empty((b_size, run_ticks, V5_A_PORTS), dtype=torch.float32, device=dev)
        if return_intero_trace
        else None
    )
    g0_trace = torch.empty((b_size, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    g1_trace = torch.empty((b_size, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    pnuc_trace = (
        torch.empty((b_size, run_ticks, V5_N_NUCLEI), dtype=torch.float32, device=dev)
        if return_mod_trace
        else None
    )

    stride = int(return_traj_stride)
    traj_lists: dict[str, list[torch.Tensor]] | None = None
    if stride > 0:
        traj_lists = {
            k: []
            for k in ("x", "y", "th", "cx", "cy", "E", "v_fog", "u_season", "m_log", "r")
        }

    rew_last_tick: torch.Tensor | None = None
    if return_live_stats:
        w_ref_init = W_init.to(device=dev, dtype=torch.float32)
        ever_active_mid = torch.zeros((b_size, nm), dtype=torch.bool, device=dev)
        fire_cnt_mid = torch.zeros((b_size, nm), dtype=torch.float32, device=dev)
        sat_cnt_mid = torch.zeros((b_size, nm), dtype=torch.float32, device=dev)
        hi99_cnt_mid = torch.zeros((b_size, nm), dtype=torch.float32, device=dev)
        hi99_ticks = 0
        act_pair_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        neg_neg_pair_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        mot_max_abs = torch.zeros((b_size, V5_A_PORTS), dtype=torch.float32, device=dev)
        rewire_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        rewire_to_active = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        active_pos_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        silent_zero_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        if eff_rewire:
            rew_last_tick = (
                init_state["rew_last_tick"].to(device=dev, dtype=torch.int32).clone()
                if (init_state is not None and "rew_last_tick" in init_state)
                else torch.full((b_size, n_tis, V5_K_IN), -1, dtype=torch.int32, device=dev)
            )

    g_stride = (
        max(1, run_ticks // 24)
        if gate_sample_stride is None
        else max(1, int(gate_sample_stride))
    )
    gate_samples: dict[str, list[torch.Tensor]] | None = (
        {"f_e": [], "f_W": [], "i_e": [], "i_W": [], "u_rew": []} if return_gate_stats else None
    )

    _ = bool(return_mod_trace)

    for step_i in range(run_ticks):
        t = t_done0 + step_i

        # Step 1: Pond sensory readout x_t (with optional Zone-4 omit_intero / shuf_intero_ext)
        shuf_val = (
            shuf_t[:, t if shuf_use_global else step_i, :]
            if (shuf_t is not None and (not omit_intero))
            else None
        )
        if intero_trace is not None:
            if omit_intero:
                intero_trace[:, step_i, :] = 0.0
            elif shuf_val is not None:
                intero_trace[:, step_i, :] = shuf_val
            elif t == 0:
                intero_trace[:, step_i, :] = 0.0
            else:
                intero_trace[:, step_i, :] = torch.stack(
                    [pond.last_food, pond.last_food, pond.last_poison, pond.last_poison], dim=1
                )

        x_t = pond.obs(
            omit_sens=omit_sens,
            omit_ctx=omit_ctx,
            omit_intero=omit_intero,
            shuf_intero_val=shuf_val,
            no_fog=no_fog,
        )

        # Step 2: Unified N_tis forward pass (`w in [0, 1]`, soma-scaled `s_W`)
        nb_src = (nb_cur & 0xFFF).to(torch.long)
        nb_src_flat = nb_src.reshape(b_size, n_tis * V5_K_IN)
        nb_kind = (nb_cur >> 18) & 0x3
        is_inh = nb_kind == V5_TYPE_INHIB
        is_pos = ~is_inh

        h_in = torch.cat([x_t, h], dim=1)  # (B, N_src)
        if act_id == V5_ACT_LIF:
            p_s_new = om_lam_pre * p_src[:, :V5_P_SENS] + lam_pre_col * x_t
            p_in = torch.cat([p_s_new, p_src[:, V5_P_SENS:]], dim=1)
        else:
            p_s_new = None
            p_in = h_in

        h_i = torch.gather(h_in, 1, nb_src_flat).view(b_size, n_tis, V5_K_IN)
        p_i = torch.gather(p_in, 1, nb_src_flat).view(b_size, n_tis, V5_K_IN) if act_id == V5_ACT_LIF else h_i

        wh = W * h_i
        z_pos = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        if ablate_inhib:
            for r_i in range(V5_K_IN):
                z_pos = z_pos + torch.where(is_pos[:, :, r_i], wh[:, :, r_i], 0.0)
            z_drv = eff_s_W * z_pos
        else:
            z_inh = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
            for r_i in range(V5_K_IN):
                wh_r = wh[:, :, r_i]
                z_pos = z_pos + torch.where(is_pos[:, :, r_i], wh_r, 0.0)
                z_inh = z_inh + torch.where(is_inh[:, :, r_i], wh_r, 0.0)
            z_drv = eff_s_W * (z_pos - z_inh)
        u_pre = decay_u * u + z_drv

        if act_id == V5_ACT_BITANH:
            u_next = u_pre
            h_next = torch.tanh(u_next)
            p_tis_next = h_next
        elif act_id == V5_ACT_POSTANH:
            u_next = u_pre
            h_next = torch.where(u_next > 0.0, torch.tanh(u_next), 0.0)
            p_tis_next = h_next
        else:  # V5_ACT_LIF (2)
            h_next = (u_pre > 1.0).to(torch.float32)
            u_next = (1.0 - h_next) * u_pre
            p_tis_next = om_lam_pre * p_src[:, V5_P_SENS:] + lam_pre_col * h_next

        if les_tis is not None:
            u_next = torch.where(les_tis, 0.0, u_next)
            h_next = torch.where(les_tis, 0.0, h_next)
            p_tis_next = torch.where(les_tis, 0.0, p_tis_next)

        # Compute dh = h_t - h_{t-1} BEFORE updating h and BEFORE zero_h_fog clearing
        dh_cur = h_next - h

        u = u_next
        h = h_next
        if act_id == V5_ACT_LIF:
            assert p_s_new is not None
            p_src = torch.cat([p_s_new, p_tis_next], dim=1)
        else:
            p_src = torch.cat([x_t, p_tis_next], dim=1)

        m_phys = h[:, nm : nm + V5_A_PORTS]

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

        # Step 3: Step PondWorld-V5 physics 1 true tick (external r_env stays OUTSIDE the brain!)
        r_env, step_info = pond.step(m_phys, no_fog=no_fog)

        if rew_trace is not None:
            rew_trace[:, step_i] = r_env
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
            traj_lists["r"].append(r_env.clone())

        # Step 4: Brain-intrinsic semi-local & global modulators + 4-GLU + optional rewiring
        if plastic:
            assert pw_node_params is not None
            p_nuc = _det_mid_warp_tree_sum(pi_mid_f * p_tis_next[:, :nm, None]) * inv_pi_f  # (B, 4)
            if zero_semi:
                p_nuc = torch.zeros_like(p_nuc)
                m_semi = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
            else:
                m_semi = (
                    pi_nuc_f[..., 0] * p_nuc[:, None, 0] + pi_nuc_f[..., 1] * p_nuc[:, None, 1]
                ) + (
                    pi_nuc_f[..., 2] * p_nuc[:, None, 2] + pi_nuc_f[..., 3] * p_nuc[:, None, 3]
                )

            if zero_glob:
                g0_val = torch.zeros((b_size,), dtype=torch.float32, device=dev)
                g1_val = torch.zeros((b_size,), dtype=torch.float32, device=dev)
            else:
                g0_val = 0.5 * (p_tis_next[:, nm + 4] + p_tis_next[:, nm + 5])
                g1_val = 0.5 * (p_tis_next[:, nm + 6] + p_tis_next[:, nm + 7])

            if return_mod_trace:
                assert g0_trace is not None and g1_trace is not None and pnuc_trace is not None
                g0_trace[:, step_i] = g0_val
                g1_trace[:, step_i] = g1_val
                pnuc_trace[:, step_i, :] = p_nuc

            g0_col = g0_val[:, None, None]
            g1_col = g1_val[:, None, None]
            h_u = h_next[:, :, None]
            dh_u = dh_cur[:, :, None]
            m_u = m_semi[:, :, None]

            pre_inv_a = _glu4_pre_inv_branch(
                W_br=pw_node_params["W_a"],
                b_br=pw_node_params["b_a"],
                h_t=h_u,
                dh_t=dh_u,
                m_semi=m_u,
                g0=g0_col,
                g1=g1_col,
                beta_node=n_film_f,
            )
            pre_inv_b = _glu4_pre_inv_branch(
                W_br=pw_node_params["W_b"],
                b_br=pw_node_params["b_b"],
                h_t=h_u,
                dh_t=dh_u,
                m_semi=m_u,
                g0=g0_col,
                g1=g1_col,
                beta_node=None,
            )

            v0 = torch.where(is_inh, -p_i, p_i)
            pw_edge_p = {
                k: v[:, :, None, :] if k in ("W_a", "W_b", "W_f", "W_i", "b_i", "W_h", "b_h", "w_rew") else v[:, :, None]
                for k, v in pw_node_params.items()
                if k not in ("b_a", "b_b")
            }
            e_cand, w_cand, f_e, f_W, i_e, i_W, u_rew = _glu4_step_from_pre_inv(
                pre_inv_a=pre_inv_a[:, :, None, :],
                pre_inv_b=pre_inv_b[:, :, None, :],
                v0=v0,
                e=e,
                w=W,
                b_fe=eff_b_fe,
                b_fW=eff_b_fW,
                p=pw_edge_p,
            )

            if gate_samples is not None and ((step_i % g_stride == 0) or (step_i == run_ticks - 1)):
                gate_samples["f_e"].append(f_e.detach().cpu())
                gate_samples["f_W"].append(f_W.detach().cpu())
                gate_samples["i_e"].append(i_e.detach().cpu())
                gate_samples["i_W"].append(i_W.detach().cpu())
                gate_samples["u_rew"].append(u_rew.detach().cpu())

            if eff_rewire:
                assert cand_pk_t is not None and occ_mask is not None
                rew_trig = u_rew > 0.0
                if upd_node_mask is not None:
                    rew_trig = rew_trig & upd_node_mask[:, :, None]

                if upd_node_mask is not None:
                    m_keep = upd_node_mask[:, :, None] & (~rew_trig)
                    e = torch.where(m_keep, e_cand, e)
                    W = torch.where(m_keep, w_cand, W)
                else:
                    e = torch.where(~rew_trig, e_cand, e)
                    W = torch.where(~rew_trig, w_cand, W)

                if bool(rew_trig.any().item()):
                    for r_i in range(V5_K_IN):
                        rmask = rew_trig[:, :, r_i]
                        if not bool(rmask.any().item()):
                            continue
                        b_idx, j_idx = torch.nonzero(rmask, as_tuple=True)
                        c_old = (nb_cur[b_idx, j_idx, r_i] >> 12) & 0x1F
                        occ_sel = occ_mask[b_idx, j_idx]
                        rot = (c_old + 1) & 31
                        c_new = rot.clone()
                        found_free = torch.zeros_like(b_idx, dtype=torch.bool)
                        for k_off in range(V5_K_CAND):
                            cand_c = (rot + k_off) & 31
                            is_free = ((occ_sel >> cand_c) & 1) == 0
                            take = is_free & (~found_free)
                            c_new = torch.where(take, cand_c, c_new)
                            found_free = found_free | take
                            if bool(found_free.all().item()):
                                break

                        occ_mask[b_idx, j_idx] = (occ_sel & (~(1 << c_old))) | (1 << c_new)
                        c_pk = cand_pk_t[b_idx, j_idx, c_new.to(torch.long)]
                        k_new = (c_pk >> 12) & 0x1
                        s_new = c_pk & 0xFFF
                        nb_cur[b_idx, j_idx, r_i] = (k_new << 18) | (c_new << 12) | s_new
                        e[b_idx, j_idx, r_i] = 0.0
                        W[b_idx, j_idx, r_i] = 0.0
                        if return_live_stats:
                            assert rew_last_tick is not None
                            rew_last_tick[b_idx, j_idx, r_i] = t

                if return_live_stats:
                    assert rew_last_tick is not None
                    is_now = rew_last_tick == t
                    rewire_cnt = rewire_cnt + is_now.to(torch.float32).sum(dim=(1, 2))
                    in_win = (rew_last_tick >= 0) & (~is_now) & ((t - rew_last_tick) <= V5_REWIRE_SURVIVAL_WINDOW)
                    turned = in_win & (W > 0.0)
                    rewire_to_active = rewire_to_active + turned.to(torch.float32).sum(dim=(1, 2))
                    rew_last_tick = torch.where(
                        turned | ((rew_last_tick >= 0) & (~is_now) & ((t - rew_last_tick) > V5_REWIRE_SURVIVAL_WINDOW)),
                        -1,
                        rew_last_tick,
                    )
            else:
                if upd_node_mask is not None:
                    m3 = upd_node_mask[:, :, None]
                    e = torch.where(m3, e_cand, e)
                    W = torch.where(m3, w_cand, W)
                else:
                    e = e_cand
                    W = w_cand
        elif return_mod_trace:
            assert g0_trace is not None and g1_trace is not None and pnuc_trace is not None
            g0_trace[:, step_i] = 0.0
            g1_trace[:, step_i] = 0.0
            pnuc_trace[:, step_i, :] = 0.0

        if return_live_stats:
            active_pos_sum = active_pos_sum + (W > 0.0).to(torch.float32).sum(dim=(1, 2))
            silent_zero_sum = silent_zero_sum + (W == 0.0).to(torch.float32).sum(dim=(1, 2))

        # End-of-tick zero_h_fog: clear j < N_mid AND j >= N_mid + 4 (ONLY 4 muscles exempted)
        if zero_h_fog and (not no_fog):
            hit_fog_next = ((t + 1 + phi_fog_b) % V5_FOG_PERIOD) == 80
            if bool(hit_fog_next.any().item()):
                m2 = hit_fog_next[:, None]
                u[:, :nm] = torch.where(m2, 0.0, u[:, :nm])
                h[:, :nm] = torch.where(m2, 0.0, h[:, :nm])
                p_src[:, V5_P_SENS : V5_P_SENS + nm] = torch.where(
                    m2, 0.0, p_src[:, V5_P_SENS : V5_P_SENS + nm]
                )
                u[:, nm + V5_A_PORTS :] = torch.where(m2, 0.0, u[:, nm + V5_A_PORTS :])
                h[:, nm + V5_A_PORTS :] = torch.where(m2, 0.0, h[:, nm + V5_A_PORTS :])
                p_src[:, V5_P_SENS + nm + V5_A_PORTS :] = torch.where(
                    m2, 0.0, p_src[:, V5_P_SENS + nm + V5_A_PORTS :]
                )

    out: dict[str, Any] = pond.summary()
    out["backend"] = "torch"

    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    if intero_trace is not None:
        out["intero_trace"] = intero_trace
    if return_mod_trace:
        assert g0_trace is not None and g1_trace is not None and pnuc_trace is not None
        out["g0_trace"] = g0_trace
        out["g1_trace"] = g1_trace
        out["p_nuc_trace"] = pnuc_trace

    if traj_lists is not None:
        empty_shapes = {
            "x": (b_size, 0),
            "y": (b_size, 0),
            "th": (b_size, 0),
            "cx": (b_size, 0, v5_pond.V5_N_BLOBS),
            "cy": (b_size, 0, v5_pond.V5_N_BLOBS),
            "E": (b_size, 0, v5_pond.V5_N_BLOBS),
            "v_fog": (b_size, 0),
            "u_season": (b_size, 0),
            "m_log": (b_size, 0, V5_A_PORTS),
            "r": (b_size, 0),
        }
        out["traj"] = {
            k: (torch.stack(v, dim=1).contiguous() if v else torch.empty(empty_shapes[k], dtype=torch.float32, device=dev))
            for k, v in traj_lists.items()
        }

    if return_final_state:
        fs_dict: dict[str, Any] = {
            "u": u.contiguous(),
            "h": h.contiguous(),
            "p": p_src.contiguous(),
            "e": e.contiguous(),
            "W": W.contiguous(),
            "nb_pk": nb_cur.contiguous(),
            "pond_state": pond.get_state(),
        }
        if return_live_stats and eff_rewire and rew_last_tick is not None:
            fs_dict["rew_last_tick"] = rew_last_tick.contiguous()
        out["final_state"] = fs_dict

    if return_live_stats:
        denom_t = float(max(1, run_ticks))
        denom_h99 = float(max(1, hi99_ticks))
        denom_edges = float(max(1, run_ticks) * n_tis * V5_K_IN)
        out["live_stats"] = {
            "alive_frac": ever_active_mid.to(torch.float32).mean(dim=-1),
            "firing_density": (fire_cnt_mid / denom_t).mean(dim=-1),
            "always_1_frac": ((hi99_cnt_mid / denom_h99) > 0.95).to(torch.float32).mean(dim=-1),
            "sat_frac": (sat_cnt_mid / denom_t).mean(dim=-1),
            "neg_neg_frac": neg_neg_pair_cnt / act_pair_cnt.clamp_min(1.0),
            "dw_active_frac": ((W - w_ref_init).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2)),
            "mot_dead_port_frac": (mot_max_abs <= 1e-4).to(torch.float32).mean(dim=-1),
            "mot_alive_frac": (mot_max_abs.amax(dim=-1) > 1e-4).to(torch.float32),
            "rewire_cnt": rewire_cnt,
            "rewire_to_active": rewire_to_active,
            "rewire_to_active_rate": torch.where(
                rewire_cnt > 0.0, rewire_to_active / rewire_cnt.clamp_min(1.0), torch.zeros_like(rewire_cnt)
            ),
            "active_pos": active_pos_sum / denom_edges,
            "silent_zero": silent_zero_sum / denom_edges,
            "final_active_pos": (W > 0.0).to(torch.float32).mean(dim=(1, 2)),
            "final_silent_zero": (W == 0.0).to(torch.float32).mean(dim=(1, 2)),
        }

    if gate_samples is not None:
        n_samp_ticks = len(gate_samples["f_e"])
        if not plastic or n_samp_ticks == 0:
            out["gate_stats"] = {"n_sampled_ticks": 0, "overall": {}, "exc": {}, "inhib": {}}
        else:
            overall_s = _summarize_v5_gate_samples(gate_samples, upd_node_mask)
            nt_t = node_type.to(device=dev, dtype=torch.int32)
            exc_m = (nt_t == V5_TYPE_EXC) if upd_node_mask is None else (upd_node_mask & (nt_t == V5_TYPE_EXC))
            inh_m = (nt_t == V5_TYPE_INHIB) if upd_node_mask is None else (upd_node_mask & (nt_t == V5_TYPE_INHIB))
            out["gate_stats"] = {
                "n_sampled_ticks": int(n_samp_ticks),
                "gate_sample_stride": int(g_stride),
                "overall": overall_s,
                "exc": _summarize_v5_gate_samples(gate_samples, exc_m),
                "inhib": _summarize_v5_gate_samples(gate_samples, inh_m),
            }

    return out


def _suggest_v5_max_eval_b_fallback(device: torch.device, n_mid: int, gpu_profile: str = "auto") -> int:
    if device.type != "cuda":
        return 64
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    gp = str(gpu_profile).strip().lower()
    is_sm120 = gp in ("sm120", "g4", "4090") or (
        gp == "auto" and (int(props.major) >= 12 or int(props.multi_processor_count) >= 100)
    )
    if is_sm120:
        return 3072 if int(n_mid) <= DEFAULT_N_MID else 1536
    return 768 if int(n_mid) <= DEFAULT_N_MID else 384


def run_v5_rollout(
    dev_bufs: dict[str, Any],
    pond_batch: PondV5Batch,
    *,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    rewire_mode: bool | None = None,
    plast_mode: str | int | None = None,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    return_gate_stats: bool = False,
    gate_sample_stride: int | None = None,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Unified V5 rollout dispatcher: routes to NVRTC CUDA kernel on CUDA when available & `not return_gate_stats`,
    otherwise runs pure-FP32 PyTorch reference rollout.
    """
    eff_body = pond_batch.body_mode if body_mode is None else body_mode
    eff_act = dev_bufs.get("act_mode", V5_ACT_BITANH) if act_mode is None else act_mode
    if rewire_mode is not None:
        eff_rewire_bool = bool(rewire_mode)
    elif wire_mode is not None:
        _, wid = normalize_wire_mode(wire_mode)
        eff_rewire_bool = wid == V5_WIRE_REWIRE
    else:
        eff_rewire_bool = bool(dev_bufs.get("rewire_mode", False))
    eff_plast = dev_bufs.get("plast_mode", V5_PLAST_GLU4) if plast_mode is None else plast_mode

    _, body_id = normalize_body_mode(eff_body)
    _, act_id = normalize_act_mode(eff_act)
    normalize_plast_mode(eff_plast)

    dev = dev_bufs["nb_pk"].device
    b_req = str(backend).strip().lower()
    k_v5 = None
    use_cuda = False
    if b_req in ("cuda", "nvrtc"):
        if return_gate_stats:
            raise ValueError("return_gate_stats=True is not supported with backend='cuda'; use backend='torch' or 'auto'")
        if dev.type != "cuda":
            raise RuntimeError(f"backend={backend!r} requested, but tensors are on {dev}")
        k_v5 = _try_import_v5_kernel()
        if k_v5 is None:
            raise ImportError("celltype_v5_kernel.py is not available for backend='cuda'")
        use_cuda = True
    elif b_req == "auto":
        if dev.type == "cuda" and (not return_gate_stats):
            k_v5 = _try_import_v5_kernel()
            use_cuda = k_v5 is not None
    elif b_req not in ("torch", "pytorch", "cpu"):
        raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'cuda', or 'torch'")

    common_kwargs: dict[str, Any] = {
        "nb_pk": dev_bufs["nb_pk"],
        "cand32_pk": dev_bufs.get("cand32_pk"),
        "node_type": dev_bufs["node_type"].to(torch.int32).contiguous(),
        "W_init": dev_bufs["W0"],
        "n_dyn4": dev_bufs["n_dyn4"],
        "n_film4": dev_bufs["n_film4"],
        "pi_nuc4": dev_bufs["pi_nuc4"],
        "inv_pi_sum": dev_bufs["inv_pi_sum"],
        "plast_w": dev_bufs.get("plast_w"),
        "g_lam_pre": dev_bufs["g_lam_pre"],
        "n_mid": int(dev_bufs["n_mid"]),
        "body_mode": int(body_id),
        "act_mode": int(act_id),
        "rewire_mode": bool(eff_rewire_bool),
        "plastic": bool(plastic),
        "omit_sens": bool(omit_sens),
        "omit_ctx": bool(omit_ctx),
        "omit_intero": bool(omit_intero),
        "no_fog": bool(no_fog),
        "zero_h_fog": bool(zero_h_fog),
        "freeze_mid_plast": bool(freeze_mid_plast),
        "ablate_inhib": bool(ablate_inhib),
        "zero_glob": bool(zero_glob),
        "zero_semi": bool(zero_semi),
        "no_rewire": bool(no_rewire),
        "shuf_intero_ext": shuf_intero_ext,
        "lesion_mask": lesion_mask,
        "total_ticks": total_ticks,
        "chunk_trials": chunk_trials,
        "return_rew_trace": bool(return_rew_trace),
        "return_intero_trace": bool(return_intero_trace),
        "return_mod_trace": bool(return_mod_trace),
        "return_traj_stride": int(return_traj_stride),
        "return_final_state": bool(return_final_state),
        "return_live_stats": bool(return_live_stats),
        "init_state": init_state,
    }

    if use_cuda and k_v5 is not None:
        res = k_v5.run_v5_rollout_cuda(pond_batch, gpu_profile=gpu_profile, **common_kwargs)
        res.setdefault("backend", "cuda")
        return res
    return rollout_v5_pytorch(
        pond_batch,
        return_gate_stats=bool(return_gate_stats),
        gate_sample_stride=gate_sample_stride,
        **common_kwargs,
    )


# ---------------------------------------------------------------------------
# Structural Reachability, Live Diagnostics, Broadcast / Nuclei / 4-GLU Audits
# ---------------------------------------------------------------------------

def _compute_v5_s2m_active_node_counts(
    *,
    nb_pk: torch.Tensor,
    cell_type_mid: torch.Tensor,
    n_mid: int,
) -> tuple[list[int], int]:
    """Compute per-type active on-duty middle-neuron counts `[Exc, Inhib]` on valid `S -> M` paths."""
    b_sub = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    n_src = V5_P_SENS + n_tis
    nb_src = (nb_pk & 0xFFF).to(torch.long)

    b_ar = torch.arange(b_sub, dtype=torch.long)[:, None, None]
    reach_s = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_s[:, :V5_P_SENS] = True
    for _ in range(n_tis):
        src_r = reach_s[b_ar, nb_src]
        tis_new = reach_s[:, V5_P_SENS:] | src_r.any(dim=-1)
        if bool((tis_new == reach_s[:, V5_P_SENS:]).all().item()):
            break
        reach_s[:, V5_P_SENS:] = tis_new

    # Target only the 4 physical muscles (`N_mid .. N_mid+3`), NOT global broadcast neurons (`N_mid+4 .. N_mid+7`)
    reach_m = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_m[:, V5_P_SENS + n_mid : V5_P_SENS + n_mid + V5_A_PORTS] = True
    for _ in range(n_tis):
        recv_active = reach_s[:, V5_P_SENS:] & reach_m[:, V5_P_SENS:]
        edge_active = recv_active[:, :, None].expand(b_sub, n_tis, V5_K_IN)
        src_flat = nb_src.reshape(b_sub, -1)
        act_flat = edge_active.reshape(b_sub, -1).to(torch.int32)
        cnt_m = reach_m.to(torch.int32)
        cnt_m.scatter_add_(1, src_flat, act_flat)
        next_m = cnt_m > 0
        if bool((next_m == reach_m).all().item()):
            break
        reach_m = next_m

    active_mid = reach_s[:, V5_P_SENS : V5_P_SENS + n_mid] & reach_m[:, V5_P_SENS : V5_P_SENS + n_mid]
    counts_per_type = [
        int(round(float(((cell_type_mid == t) & active_mid).sum().item()) / float(max(1, b_sub))))
        for t in range(V5_N_TYPES)
    ]
    return counts_per_type, int(sum(counts_per_type))


@torch.no_grad()
def measure_v5_live_diagnostics(
    dev_bufs: dict[str, Any],
    *,
    pond_batch: PondV5Batch | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    diag_ticks: int = 240,
    diag_b: int = 4,
    backend: str = "auto",
) -> dict[str, Any]:
    """Compute structural/reachability diagnostics (`mot_types`, `glob_types`, `active_s2m_node_counts`)
    plus live rollout dynamics.
    """
    n_mid = int(dev_bufs["n_mid"])
    b_size = int(dev_bufs["b_size"])
    nt_all = dev_bufs["node_type"].detach().cpu()
    ct_mid = nt_all[:, :n_mid]
    ct_mot = nt_all[:, n_mid : n_mid + V5_A_PORTS]
    ct_glob = nt_all[:, n_mid + V5_A_PORTS : n_mid + V5_N_OUT]

    nb_pk = dev_bufs["nb_pk"].detach().cpu()
    nb_kind = ((nb_pk >> 18) & 0x3).to(torch.long)
    nb_src = (nb_pk & 0xFFF).to(torch.long)
    nb_src_mid = nb_src[:, :n_mid, :]

    tot_mid = max(1, int(ct_mid.numel()))
    node_frac = [round(float((ct_mid == t).sum().item()) / float(tot_mid), 5) for t in range(V5_N_TYPES)]
    tot_tis = max(1, int(nt_all.numel()))
    all_node_frac = [round(float((nt_all == t).sum().item()) / float(tot_tis), 5) for t in range(V5_N_TYPES)]

    tot_edges = max(1, int(nb_kind.numel()))
    edge_frac = [round(float((nb_kind == t).sum().item()) / float(tot_edges), 5) for t in range(V5_N_TYPES)]
    sens_edge_frac = round(float((nb_src < V5_P_SENS).sum().item()) / float(tot_edges), 5)
    m2_any_cnt = round(float((nb_src >= (V5_P_SENS + n_mid)).sum().item()) / float(max(1, b_size)), 2)

    zone_types: dict[str, list[float]] = {}
    for z_idx, zname in enumerate(("zone0_A", "zone1_B", "zone2_wall", "zone3_ctx", "zone4_intero")):
        lo_s, hi_s = 4 * z_idx, 4 * (z_idx + 1)
        in_z = ((nb_src_mid >= lo_s) & (nb_src_mid < hi_s)).any(dim=-1)
        cnt_z = int(in_z.sum().item())
        zone_types[zname] = [
            round(float(((ct_mid == t) & in_z).sum().item()) / float(max(1, cnt_z)), 5)
            for t in range(V5_N_TYPES)
        ]

    reach_b = min(b_size, max(1, int(diag_b)))
    active_s2m_counts, s2m_total_active = _compute_v5_s2m_active_node_counts(
        nb_pk=nb_pk[:reach_b],
        cell_type_mid=ct_mid[:reach_b],
        n_mid=n_mid,
    )

    body_name, body_id = normalize_body_mode(dev_bufs.get("body_mode", 0) if body_mode is None else body_mode)
    act_name, act_id = normalize_act_mode(dev_bufs.get("act_mode", 0) if act_mode is None else act_mode)
    w_raw = dev_bufs.get("wire_mode", 0) if wire_mode is None else wire_mode
    wire_name, wire_id = normalize_wire_mode(w_raw)

    stats: dict[str, Any] = {
        "n_mid": n_mid,
        "a_ports": V5_A_PORTS,
        "g_glob": V5_G_GLOB,
        "n_out": V5_N_OUT,
        "body_mode": body_name,
        "act_mode": act_name,
        "wire_mode": wire_name,
        "plast_mode": "glu4",
        "allowed_types": list(dev_bufs.get("allowed_types", (0, 1))),
        "s_to_m_shortcuts": int(dev_bufs["s_to_m_shortcuts"]),
        "s_out_min": int(dev_bufs["s_out_min"]),
        "node_frac": node_frac,
        "all_node_frac": all_node_frac,
        "mot_types": [int(x) for x in ct_mot[0].tolist()] if b_size > 0 else [],
        "glob_types": [int(x) for x in ct_glob[0].tolist()] if b_size > 0 else [],
        "mot_inhib_frac": round(float((ct_mot == V5_TYPE_INHIB).to(torch.float32).mean().item()), 5) if b_size > 0 else 0.0,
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
        sub_dev = _slice_v5_dev_bufs(dev_bufs, b_take)
        idx_sub = torch.arange(b_take, dtype=torch.long, device=pond_batch.s0_val.device)
        sub_pond = v5_pond.index_select_pond_v5_batch(pond_batch, idx_sub)

        r_base = run_v5_rollout(
            sub_dev,
            sub_pond,
            body_mode=body_id,
            act_mode=act_id,
            wire_mode=wire_id,
            plastic=True,
            total_ticks=k_diag,
            return_final_state=True,
            return_live_stats=True,
            backend=backend,
        )
        r_noctx = run_v5_rollout(
            sub_dev,
            sub_pond,
            body_mode=body_id,
            act_mode=act_id,
            wire_mode=wire_id,
            plastic=True,
            omit_ctx=True,
            total_ticks=k_diag,
            return_final_state=True,
            return_live_stats=False,
            backend=backend,
        )
        if act_id == V5_ACT_LIF:
            h_b = r_base["final_state"]["p"][:, V5_P_SENS : V5_P_SENS + n_mid]
            h_n = r_noctx["final_state"]["p"][:, V5_P_SENS : V5_P_SENS + n_mid]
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


def _pearson_corr_arr(ax: np.ndarray, ay: np.ndarray) -> float:
    if ax.size < 2 or ay.size < 2:
        return 0.0
    dx = ax - ax.mean()
    dy = ay - ay.mean()
    denom = float(np.sqrt((dx * dx).sum() * (dy * dy).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((dx * dy).sum() / denom)


def _lagged_xcorr(x_sig: np.ndarray, y_sig: np.ndarray, lags: tuple[int, ...]) -> dict[str, Any]:
    """Compute lagged Pearson cross-correlations `corr(x[t], y[t + lag])` across `(B, T)` arrays."""
    t_len = int(x_sig.shape[1])
    per_lag: dict[str, float] = {}
    best_lag = 0
    best_abs = -1.0
    best_corr = 0.0
    for lg in lags:
        if abs(lg) >= t_len - 1:
            c_val = 0.0
        elif lg >= 0:
            c_val = _pearson_corr_arr(x_sig[:, : t_len - lg].reshape(-1), y_sig[:, lg:].reshape(-1))
        else:
            al = -lg
            c_val = _pearson_corr_arr(x_sig[:, al:].reshape(-1), y_sig[:, : t_len - al].reshape(-1))
        per_lag[str(lg)] = round(c_val, 5)
        if abs(c_val) > best_abs:
            best_abs = abs(c_val)
            best_lag = int(lg)
            best_corr = c_val
    return {
        "lag0": per_lag.get("0", 0.0),
        "best_lag": best_lag,
        "best_corr": round(best_corr, 5),
        "lags": per_lag,
    }


@torch.no_grad()
def compute_v5_glu4_audit(
    genome: torch.Tensor,
    *,
    pond_batch: PondV5Batch | None = None,
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    n_mid: int = DEFAULT_N_MID,
    gate_ticks: int = 240,
    dominant_type: str | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit evolved 2x105D type-specific `4-GLU + u_rew` plasticity & dual `(f, i)` gates."""
    enforce_pure_fp32()
    g_cpu = genome.detach().to(device="cpu", dtype=torch.float32).reshape(V5_DIM)
    dec = decode_v5_genomes(g_cpu)
    pw_all = dec["plast_w"]  # (2, 105)

    param_norms: dict[str, dict[str, float]] = {}
    type5_params: dict[str, dict[str, float]] = {}
    for t_idx, t_name in enumerate(("exc", "inhib")):
        type5_params[t_name] = {
            "sigma_w0": round(float(dec["type_sigma_w0"][t_idx].item()), 5),
            "lam_u": round(float(dec["type_lam_u"][t_idx].item()), 5),
            "s_W": round(float(dec["type_s_W"][t_idx].item()), 5),
            "b_fe": round(float(dec["type_b_fe"][t_idx].item()), 5),
            "b_fW": round(float(dec["type_b_fW"][t_idx].item()), 5),
        }
        param_norms[t_name] = {
            k: round(float(torch.linalg.vector_norm(dec[k][t_idx]).item()), 5)
            for k in ("W_a", "b_a", "W_b", "b_b", "W_f", "W_i", "b_i", "W_h", "b_h", "w_rew", "b_rew")
        }
    glu4_exc_norm = round(float(torch.linalg.vector_norm(pw_all[0]).item()), 5)
    glu4_inhib_norm = round(float(torch.linalg.vector_norm(pw_all[1]).item()), 5)
    glu4_norm = round(float(torch.linalg.vector_norm(pw_all).item()), 5)
    film_norm = round(float(torch.linalg.vector_norm(dec["W_film"]).item()), 5)

    op_points = ((-0.5, 0.25), (0.0, 0.0), (0.5, 0.25), (0.5, 0.8))
    sign_combos = [
        (float(p_in), float(h_v), float(mod_v))
        for p_in in (-1.0, 1.0)
        for h_v in (-1.0, 1.0)
        for mod_v in (-0.5, 0.5)
    ]

    def _run_analytical_for_type(t_idx: int) -> dict[str, Any]:
        p_t = _unpack_glu4_params(pw_all[t_idx])
        b_fe_t = dec["type_b_fe"][t_idx].reshape(())
        b_fW_t = dec["type_b_fW"][t_idx].reshape(())
        zero_t = torch.tensor(0.0, dtype=torch.float32)

        def _eval_point(
            e_val: float, w_val: float, p_in_v: float, h_v: float, dh_v: float, m_semi_v: float, g0_v: float, g1_v: float
        ) -> tuple[float, float, float, float, float, float, float]:
            h_t = torch.tensor(h_v, dtype=torch.float32)
            dh_t = torch.tensor(dh_v, dtype=torch.float32)
            ms_t = torch.tensor(m_semi_v, dtype=torch.float32)
            g0_t = torch.tensor(g0_v, dtype=torch.float32)
            g1_t = torch.tensor(g1_v, dtype=torch.float32)
            pre_ia = _glu4_pre_inv_branch(
                W_br=p_t["W_a"], b_br=p_t["b_a"], h_t=h_t, dh_t=dh_t, m_semi=ms_t, g0=g0_t, g1=g1_t
            )
            pre_ib = _glu4_pre_inv_branch(
                W_br=p_t["W_b"], b_br=p_t["b_b"], h_t=h_t, dh_t=dh_t, m_semi=ms_t, g0=g0_t, g1=g1_t
            )
            en, wn, fe, fW, ie, iW, urew = _glu4_step_from_pre_inv(
                pre_inv_a=pre_ia,
                pre_inv_b=pre_ib,
                v0=torch.tensor(p_in_v, dtype=torch.float32),
                e=torch.tensor(e_val, dtype=torch.float32),
                w=torch.tensor(w_val, dtype=torch.float32),
                b_fe=b_fe_t,
                b_fW=b_fW_t,
                p=p_t,
            )
            return (
                float(en.item()),
                float(wn.item()),
                float(fe.item()),
                float(fW.item()),
                float(ie.item()),
                float(iW.item()),
                float(urew.item()),
            )

        op_reports: list[dict[str, Any]] = []
        op_corrs: list[float] = []
        for e0, w0 in op_points:
            rows: list[dict[str, float]] = []
            dws: list[float] = []
            prods: list[float] = []
            for p_in, h_v, mod_v in sign_combos:
                e_n, w_n, fe, fW, ie, iW, ur = _eval_point(e0, w0, p_in, h_v, 0.0, 0.0, mod_v, mod_v)
                dw = w_n - w0
                prod = p_in * h_v * mod_v
                dws.append(dw)
                prods.append(prod)
                rows.append(
                    {
                        "p_in": p_in,
                        "h": h_v,
                        "g_mod": mod_v,
                        "triple_prod": round(prod, 4),
                        "f_e": round(fe, 5),
                        "f_W": round(fW, 5),
                        "i_e": round(ie, 5),
                        "i_W": round(iW, 5),
                        "u_rew": round(ur, 5),
                        "de": round(e_n - e0, 5),
                        "dW": round(dw, 5),
                    }
                )
            corr = _pearson_corr_arr(np.asarray(dws, dtype=np.float64), np.asarray(prods, dtype=np.float64))
            op_corrs.append(corr)
            op_reports.append(
                {
                    "e": e0,
                    "w": w0,
                    "quadrant_three_factor_corr": round(corr, 5),
                    "truth_table": rows,
                }
            )

        # Canonical (e=0, w=0.5) 3-factor score & (e=0, w=0) Hebbian trace score
        dws_05 = []
        prods_05 = []
        des_00 = []
        hebb_00 = []
        for p_in, h_v, mod_v in sign_combos:
            _, w_n, *_ = _eval_point(0.0, 0.5, p_in, h_v, 0.0, 0.0, mod_v, mod_v)
            dws_05.append(w_n - 0.5)
            prods_05.append(p_in * h_v * mod_v)
            e_n, *_ = _eval_point(0.0, 0.0, p_in, h_v, 0.0, 0.0, mod_v, mod_v)
            des_00.append(e_n)
            hebb_00.append(p_in * h_v)

        q3f_05 = _pearson_corr_arr(np.asarray(dws_05, dtype=np.float64), np.asarray(prods_05, dtype=np.float64))
        e_hebb = _pearson_corr_arr(np.asarray(des_00, dtype=np.float64), np.asarray(hebb_00, dtype=np.float64))

        # Modulator-reset-trace probe at idle (p_in=0, h=0, dh=0)
        fe_idle_vals, fe_mod_vals, er_0_vals, er_m_vals = [], [], [], []
        for e_s in (-0.5, 0.5):
            en0, _, fe0, *_ = _eval_point(e_s, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            enp, _, fep, *_ = _eval_point(e_s, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5)
            enn, _, fen, *_ = _eval_point(e_s, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5)
            fe_idle_vals.append(fe0)
            fe_mod_vals.append(0.5 * (fep + fen))
            er_0_vals.append(abs(en0) / abs(e_s))
            er_m_vals.append(0.5 * (abs(enp) + abs(enn)) / abs(e_s))
        _ = zero_t
        return {
            "quadrant_three_factor_score": round(q3f_05, 5),
            "quadrant_three_factor_score_op_mean": round(float(np.mean(op_corrs)), 5),
            "e_channel_hebb_corr": round(e_hebb, 5),
            "reset_at_modulator": {
                "f_e_idle": round(float(np.mean(fe_idle_vals)), 5),
                "f_e_mod_abs05": round(float(np.mean(fe_mod_vals)), 5),
                "e_retain_idle": round(float(np.mean(er_0_vals)), 5),
                "e_retain_mod_abs05": round(float(np.mean(er_m_vals)), 5),
                "clear_trace_on_mod": round(float(np.mean(er_0_vals) - np.mean(er_m_vals)), 5),
            },
            "operating_points": op_reports,
        }

    per_type_analytical = {
        "exc": _run_analytical_for_type(V5_TYPE_EXC),
        "inhib": _run_analytical_for_type(V5_TYPE_INHIB),
    }

    rollout_gate_quantiles: dict[str, Any] | None = None
    developed_type5_means: dict[str, Any] | None = None
    rewire_live_summary: dict[str, float] | None = None
    if pond_batch is not None and int(gate_ticks) > 0:
        dev = torch.device(device)
        n_w = min(2, int(pond_batch.s0_val.shape[0]))
        idx_sub = torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device)
        pb_sub = v5_pond.index_select_pond_v5_batch(pond_batch, idx_sub).to(dev)
        g_bat = g_cpu[None, :].expand(n_w, V5_DIM).contiguous().to(dev)
        dev_b = develop_v5_batch(
            g_bat,
            birth_seeds=[89_000 + i for i in range(n_w)],
            n_mid=int(n_mid),
            body_mode=body_mode,
            act_mode=act_mode,
            wire_mode=wire_mode,
            device=dev,
        )
        k_run = min(int(gate_ticks), int(pb_sub.total_ticks))
        r_g = rollout_v5_pytorch(
            pb_sub,
            nb_pk=dev_b["nb_pk"],
            cand32_pk=dev_b["cand32_pk"],
            node_type=dev_b["node_type"],
            W_init=dev_b["W0"],
            n_dyn4=dev_b["n_dyn4"],
            n_film4=dev_b["n_film4"],
            pi_nuc4=dev_b["pi_nuc4"],
            inv_pi_sum=dev_b["inv_pi_sum"],
            plast_w=dev_b["plast_w"],
            g_lam_pre=dev_b["g_lam_pre"],
            n_mid=int(n_mid),
            body_mode=body_mode,
            act_mode=act_mode,
            wire_mode=wire_mode,
            plastic=True,
            total_ticks=k_run,
            return_live_stats=True,
            return_gate_stats=True,
        )
        rollout_gate_quantiles = r_g.get("gate_stats")
        if isinstance(r_g.get("live_stats"), dict):
            ls = r_g["live_stats"]
            rewire_live_summary = {
                lk: round(float(ls[lk].detach().cpu().float().mean().item()), 5)
                for lk in (
                    "rewire_cnt",
                    "rewire_to_active",
                    "rewire_to_active_rate",
                    "active_pos",
                    "silent_zero",
                    "final_active_pos",
                    "final_silent_zero",
                )
                if lk in ls
            }

        nt_dev = dev_b["node_type"].detach().cpu()
        nd4_dev = dev_b["n_dyn4"].detach().cpu()
        sw0_dev = dev_b["sigma_w0"].detach().cpu()
        developed_type5_means = {}
        for t_idx, t_name in enumerate(("exc", "inhib")):
            m_t = nt_dev == t_idx
            if bool(m_t.any().item()):
                developed_type5_means[t_name] = {
                    "count_mean": round(float(m_t.to(torch.float32).sum(dim=-1).mean().item()), 2),
                    "sigma_w0": round(float(sw0_dev[m_t].mean().item()), 5),
                    "lam_u": round(float(nd4_dev[..., 0][m_t].mean().item()), 5),
                    "s_W": round(float(nd4_dev[..., 1][m_t].mean().item()), 5),
                    "b_fe": round(float(nd4_dev[..., 2][m_t].mean().item()), 5),
                    "b_fW": round(float(nd4_dev[..., 3][m_t].mean().item()), 5),
                }
            else:
                developed_type5_means[t_name] = {"count_mean": 0.0}

    if developed_type5_means is not None:
        inh_cnt = float(developed_type5_means.get("inhib", {}).get("count_mean", 0.0))
        exc_cnt = float(developed_type5_means.get("exc", {}).get("count_mean", 0.0))
        resolved_dom = "inhib" if inh_cnt > exc_cnt else "exc"
    elif dominant_type is not None and str(dominant_type).strip().lower() in ("exc", "inhib"):
        resolved_dom = str(dominant_type).strip().lower()
    else:
        resolved_dom = "inhib" if float(dec["b_type"].item()) > 0.0 else "exc"

    dom_ana = per_type_analytical[resolved_dom]

    return {
        "plast_mode": "glu4",
        "glu_dim": V5_GLU_DIM,
        "input_names": ["sgn*p_in", "h_t", "dh_t", "m_semi", "g0", "g1", "e", "w"],
        "state_names": ["e", "w"],
        "glu4_norm": glu4_norm,
        "glu4_exc_norm": glu4_exc_norm,
        "glu4_inhib_norm": glu4_inhib_norm,
        "film_norm": film_norm,
        "param_norms": param_norms,
        "type5_params": type5_params,
        "developed_type5_means": developed_type5_means,
        "dominant_type": resolved_dom,
        "per_type_analytical": per_type_analytical,
        "quadrant_three_factor_score": dom_ana["quadrant_three_factor_score"],
        "quadrant_three_factor_score_op_mean": dom_ana["quadrant_three_factor_score_op_mean"],
        "e_channel_hebb_corr": dom_ana["e_channel_hebb_corr"],
        "reset_at_modulator": dom_ana["reset_at_modulator"],
        "operating_points": dom_ana["operating_points"],
        "rollout_gate_quantiles": rollout_gate_quantiles,
        "rewire_live_summary": rewire_live_summary,
    }


@torch.no_grad()
def compute_v5_broadcast_audit(
    genome: torch.Tensor,
    *,
    pond_batch: PondV5Batch | None = None,
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    n_mid: int = DEFAULT_N_MID,
    audit_ticks: int = 480,
    backend: str = "auto",
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit V5 nuclei spatial differentiation (`W_film` inter-nucleus variance, node/type split)
    and endogenous broadcast cross-correlation (`g0, g1, p_nuc` vs `r_env, G_food, G_poison, u_season`).
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    g_can = canonicalize_v5_genome(genome.detach().to(device="cpu", dtype=torch.float32).reshape(V5_DIM))
    dec = decode_v5_genomes(g_can)

    g_dev = g_can[None, :].to(dev)
    dev_b = develop_v5_batch(
        g_dev,
        birth_seeds=[85_000],
        n_mid=int(n_mid),
        body_mode=body_mode,
        act_mode=act_mode,
        wire_mode=wire_mode,
        device=dev,
    )

    pi_mid = dev_b["pi_nuc4"][0, :n_mid, :].detach().cpu()      # (n_mid, 4)
    nt_mid = dev_b["node_type"][0, :n_mid].detach().cpu()       # (n_mid,)
    nd4_mid = dev_b["n_dyn4"][0, :n_mid, :].detach().cpu()      # (n_mid, 4)
    film_mid = dev_b["n_film4"][0, :n_mid, :].detach().cpu()    # (n_mid, 4)

    dom_nuc = torch.argmax(pi_mid, dim=-1)
    pi_bg = (1.0 - pi_mid.sum(dim=-1)).clamp_min(0.0)
    is_fg = pi_mid.max(dim=-1).values > pi_bg

    per_nucleus: list[dict[str, Any]] = []
    film_means = []
    for k in range(V5_N_NUCLEI):
        m_k = is_fg & (dom_nuc == k)
        cnt_k = int(m_k.sum().item())
        if cnt_k > 0:
            inh_frac = float((nt_mid[m_k] == V5_TYPE_INHIB).to(torch.float32).mean().item())
            fm_k = film_mid[m_k].mean(dim=0)
            film_means.append(fm_k)
            per_nucleus.append(
                {
                    "nuc": k,
                    "mu": [round(float(x), 4) for x in dec["nuc_mu"][k].tolist()],
                    "sigma": round(float(dec["nuc_sigma"][k].item()), 4),
                    "quota": int(dev_b["fg_quotas"][0, k].item()),
                    "dom_count": cnt_k,
                    "pi_mass": round(float(pi_mid[:, k].sum().item()), 3),
                    "inhib_frac": round(inh_frac, 4),
                    "lam_u_mean": round(float(nd4_mid[m_k, 0].mean().item()), 4),
                    "s_W_mean": round(float(nd4_mid[m_k, 1].mean().item()), 4),
                    "film_mean": [round(float(x), 4) for x in fm_k.tolist()],
                }
            )
        else:
            per_nucleus.append(
                {
                    "nuc": k,
                    "mu": [round(float(x), 4) for x in dec["nuc_mu"][k].tolist()],
                    "sigma": round(float(dec["nuc_sigma"][k].item()), 4),
                    "quota": int(dev_b["fg_quotas"][0, k].item()),
                    "dom_count": 0,
                    "pi_mass": round(float(pi_mid[:, k].sum().item()), 3),
                    "inhib_frac": 0.0,
                    "lam_u_mean": 0.0,
                    "s_W_mean": 0.0,
                    "film_mean": [0.0, 0.0, 0.0, 0.0],
                }
            )

    film_inter_nuc_std = (
        round(float(torch.stack(film_means, dim=0).std(dim=0, unbiased=False).mean().item()), 5)
        if len(film_means) >= 2
        else 0.0
    )

    nuclei_audit: dict[str, Any] = {
        "n_nuclei": V5_N_NUCLEI,
        "film_norm": round(float(torch.linalg.vector_norm(dec["W_film"]).item()), 5),
        "film_intra_std": round(float(film_mid.std(dim=0, unbiased=False).mean().item()), 5),
        "film_inter_nuc_std": film_inter_nuc_std,
        "per_nucleus": per_nucleus,
    }

    xcorr_audit: dict[str, Any] | None = None
    if pond_batch is not None and int(audit_ticks) > 0:
        n_w = min(4, int(pond_batch.s0_val.shape[0]))
        idx_sub = torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device)
        pb_sub = v5_pond.index_select_pond_v5_batch(pond_batch, idx_sub).to(dev)
        k_run = min(int(audit_ticks), int(pb_sub.total_ticks))
        g_bat = g_dev.expand(n_w, V5_DIM).contiguous()
        db_w = develop_v5_batch(
            g_bat,
            birth_seeds=[86_000 + i for i in range(n_w)],
            n_mid=int(n_mid),
            body_mode=body_mode,
            act_mode=act_mode,
            wire_mode=wire_mode,
            device=dev,
        )
        res = run_v5_rollout(
            db_w,
            pb_sub,
            body_mode=body_mode,
            act_mode=act_mode,
            wire_mode=wire_mode,
            plastic=True,
            total_ticks=k_run,
            return_rew_trace=True,
            return_intero_trace=True,
            return_mod_trace=True,
            return_traj_stride=1,
            backend=backend,
        )
        g0_np = res["g0_trace"].detach().cpu().numpy()
        g1_np = res["g1_trace"].detach().cpu().numpy()
        pn_np = res["p_nuc_trace"].detach().cpu().numpy()
        r_np = res["rew_trace"].detach().cpu().numpy()
        intero_np = res["intero_trace"].detach().cpu().numpy()  # Zone 4 at t >= 1 carries food(t-1), poison(t-1)
        food_prev = intero_np[:, :, 0]
        pois_prev = intero_np[:, :, 2]
        us_np = res["traj"]["u_season"].detach().cpu().numpy()

        lags = (-10, -5, -2, -1, 0, 1, 2, 5, 10)
        xcorr_audit = {
            "n_worlds": n_w,
            "audit_ticks": k_run,
            "g0_mean": round(float(g0_np.mean()), 5),
            "g0_std": round(float(g0_np.std()), 5),
            "g1_mean": round(float(g1_np.mean()), 5),
            "g1_std": round(float(g1_np.std()), 5),
            "p_nuc_means": [round(float(pn_np[:, :, k].mean()), 5) for k in range(V5_N_NUCLEI)],
            "p_nuc_stds": [round(float(pn_np[:, :, k].std()), 5) for k in range(V5_N_NUCLEI)],
            "g0_vs_r_env": _lagged_xcorr(g0_np, r_np, lags),
            "g1_vs_r_env": _lagged_xcorr(g1_np, r_np, lags),
            "g0_vs_food_prev": _lagged_xcorr(g0_np, food_prev, lags),
            "g1_vs_food_prev": _lagged_xcorr(g1_np, food_prev, lags),
            "g0_vs_poison_prev": _lagged_xcorr(g0_np, pois_prev, lags),
            "g1_vs_poison_prev": _lagged_xcorr(g1_np, pois_prev, lags),
            "g0_vs_u_season": _lagged_xcorr(g0_np, us_np, (0,)),
            "g1_vs_u_season": _lagged_xcorr(g1_np, us_np, (0,)),
        }

    return {
        "nuclei_audit": nuclei_audit,
        "xcorr_audit": xcorr_audit,
    }


@torch.no_grad()
def compute_v5_adult_convergence_profile(
    *,
    genome: torch.Tensor,
    pond_batch: PondV5Batch,
    body_mode: str | int,
    act_mode: str | int,
    wire_mode: str | int = "static",
    plast_mode: str | int = "glu4",
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    n_segments: int = 12,
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Split an adult lifetime (default 7,200 ticks -> 12 x 600-tick segments) via `init_state / return_final_state`
    to audit `w`, `e`, `active_pos`, `silent_zero`, `rewire_cnt`, `rewire_to_active`, `g0`, `g1`, and `seg_score`.
    """
    dev = pond_batch.s0_val.device if device is None else torch.device(device)
    n_w = min(2, int(pond_batch.s0_val.shape[0]))
    idx_sub = torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device)
    pb_sub = v5_pond.index_select_pond_v5_batch(pond_batch, idx_sub)
    g_bat = genome.to(device=dev, dtype=torch.float32).reshape(1, V5_DIM).expand(n_w, V5_DIM).contiguous()
    dev_b = develop_v5_batch(
        g_bat,
        birth_seeds=[88_000 + i for i in range(n_w)],
        n_mid=n_mid,
        body_mode=body_mode,
        act_mode=act_mode,
        wire_mode=wire_mode,
        plast_mode=plast_mode,
        device=dev,
    )

    n_seg = max(1, min(int(n_segments), int(total_ticks)))
    base_len = int(total_ticks) // n_seg
    rem_t = int(total_ticks) - base_len * n_seg
    state: dict[str, Any] | None = None
    w_prev = dev_b["W0"].detach().clone()
    e_prev = torch.zeros_like(w_prev)
    t_cur = 0
    rows: list[dict[str, Any]] = []

    for si in range(n_seg):
        seg_t = base_len + (1 if si < rem_t else 0)
        res = run_v5_rollout(
            dev_b,
            pb_sub,
            body_mode=body_mode,
            act_mode=act_mode,
            wire_mode=wire_mode,
            plast_mode=plast_mode,
            plastic=True,
            total_ticks=seg_t,
            return_rew_trace=True,
            return_mod_trace=True,
            return_final_state=True,
            return_live_stats=True,
            init_state=state,
            backend=backend,
        )
        state = res["final_state"]
        w_cur = state["W"].detach()
        e_cur = state["e"].detach()
        dw = (w_cur - w_prev).abs()
        de = (e_cur - e_prev).abs()
        w_mid = w_cur[:, :n_mid, :].abs()
        w_mot = w_cur[:, n_mid : n_mid + V5_A_PORTS, :].abs()
        w_glob = w_cur[:, n_mid + V5_A_PORTS :, :].abs()
        e_mid = e_cur[:, :n_mid, :].abs()
        e_mot = e_cur[:, n_mid : n_mid + V5_A_PORTS, :].abs()
        e_glob = e_cur[:, n_mid + V5_A_PORTS :, :].abs()
        seg_r = float(res["rew_trace"].float().mean().item())
        ls = res.get("live_stats", {})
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
                "w_glob_mean_abs": round(float(w_glob.mean().item()), 5),
                "dw_seg_mean_abs": round(float(dw.mean().item()), 6),
                "dw_seg_max_abs": round(float(dw.max().item()), 6),
                "e_mid_mean_abs": round(float(e_mid.mean().item()), 5),
                "e_mid_max_abs": round(float(e_mid.max().item()), 5),
                "e_mot_mean_abs": round(float(e_mot.mean().item()), 5),
                "e_mot_max_abs": round(float(e_mot.max().item()), 5),
                "e_glob_mean_abs": round(float(e_glob.mean().item()), 5),
                "de_seg_mean_abs": round(float(de.mean().item()), 6),
                "de_seg_max_abs": round(float(de.max().item()), 6),
                "active_pos_frac": round(float(ls["active_pos"].mean().item()), 5) if "active_pos" in ls else None,
                "silent_zero_frac": round(float(ls["silent_zero"].mean().item()), 5) if "silent_zero" in ls else None,
                "rewire_cnt": round(float(ls["rewire_cnt"].mean().item()), 2) if "rewire_cnt" in ls else 0.0,
                "rewire_to_active": round(float(ls["rewire_to_active"].mean().item()), 2) if "rewire_to_active" in ls else 0.0,
                "g0_mean": round(float(res["g0_trace"].float().mean().item()), 5),
                "g1_mean": round(float(res["g1_trace"].float().mean().item()), 5),
            }
        )
        w_prev = w_cur.clone()
        e_prev = e_cur.clone()
        t_cur += seg_t
    return rows


# ---------------------------------------------------------------------------
# Candidate Evaluation, Blind Eval, 13 Paired Causal Ablations & Extra Exams
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_v5_candidates(
    *,
    cand_vecs: torch.Tensor,            # (C, 412)
    birth_seeds_reps: list[int],
    pond_batch_dev: PondV5Batch,
    body_mode: str | int | None = None,
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    plast_mode: str | int = "glu4",
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Evaluate 412D V5 candidates on `PondV5Batch` by pure unshaped lifetime net reward `j_life`."""
    enforce_pure_fp32()
    dev = pond_batch_dev.s0_val.device if device is None else torch.device(device)
    n_dev = int(pond_batch_dev.s0_val.shape[0])
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    g_dim = int(cand_vecs.shape[-1])
    if g_dim != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(cand_vecs.shape)}")

    eff_body = pond_batch_dev.body_mode if body_mode is None else body_mode
    normalize_plast_mode(plast_mode)
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    g_f32 = cand_vecs.to(dtype=torch.float32)
    valid_mask = torch.isfinite(g_f32).all(dim=-1)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores
    cand_valid = g_f32[valid_idx]

    w_per_cand = n_reps * n_dev
    k_v5 = _try_import_v5_kernel() if dev.type == "cuda" else None
    if dev.type == "cuda" and k_v5 is not None and hasattr(k_v5, "suggest_v5_max_eval_b"):
        max_eval_b = int(
            k_v5.suggest_v5_max_eval_b(
                gpu_profile=gpu_profile, n_dev=n_dev, n_reps=n_reps, n_mid=n_mid
            )
        )
    else:
        max_eval_b = _suggest_v5_max_eval_b_fallback(dev, n_mid, gpu_profile=gpu_profile)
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

        pb_wave = v5_pond.repeat_pond_v5_batch(pond_batch_dev, k_c * n_reps)
        dev_b = develop_v5_batch(
            batched_g,
            birth_seeds=b_seeds_flat,
            n_mid=n_mid,
            allowed_types=allowed_types,
            body_mode=eff_body,
            act_mode=act_mode,
            wire_mode=wire_mode,
            plast_mode=plast_mode,
            device=dev,
        )
        # Training hot path: all ablation & trace flags stay False -> CUDA NO_ABL=1 fast path
        res = run_v5_rollout(
            dev_b,
            pb_wave,
            body_mode=eff_body,
            act_mode=act_mode,
            wire_mode=wire_mode,
            plast_mode=plast_mode,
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


@torch.no_grad()
def eval_v5_on_pond(
    *,
    genome: torch.Tensor,
    pond_batch: PondV5Batch,
    body_mode: str | int | None = None,
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    plast_mode: str | int = "glu4",
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    eval_reps: int = 4,
    total_ticks: int | None = None,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_traj_stride: int = 0,
    return_live_stats: bool = False,
    run_live_diag: bool = False,
    diag_ticks: int = 240,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a single 412D V5 genome across `pond_batch` x `eval_reps` with any ablation flags."""
    enforce_pure_fp32()
    dev = pond_batch.s0_val.device if device is None else torch.device(device)
    n_w = int(pond_batch.s0_val.shape[0])
    reps = int(eval_reps)
    b_tot = n_w * reps
    g_dim = int(genome.numel())
    if g_dim != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got {g_dim}")
    eff_body = pond_batch.body_mode if body_mode is None else body_mode
    normalize_plast_mode(plast_mode)

    g_f32 = canonicalize_v5_genome(genome.to(device=dev, dtype=torch.float32).reshape(V5_DIM))
    g_bat = g_f32[None, :].expand(b_tot, V5_DIM).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(reps) for w in range(n_w)]
    pb_rep = v5_pond.repeat_pond_v5_batch(pond_batch, reps)

    dev_b = develop_v5_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=n_mid,
        allowed_types=allowed_types,
        body_mode=eff_body,
        act_mode=act_mode,
        wire_mode=wire_mode,
        plast_mode=plast_mode,
        euclid_topo=euclid_topo,
        zero_birth_mu=zero_birth_mu,
        device=dev,
    )
    res = run_v5_rollout(
        dev_b,
        pb_rep,
        body_mode=eff_body,
        act_mode=act_mode,
        wire_mode=wire_mode,
        plast_mode=plast_mode,
        plastic=plastic,
        omit_sens=omit_sens,
        omit_ctx=omit_ctx,
        omit_intero=omit_intero,
        no_fog=no_fog,
        zero_h_fog=zero_h_fog,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
        zero_glob=zero_glob,
        zero_semi=zero_semi,
        no_rewire=no_rewire,
        shuf_intero_ext=shuf_intero_ext,
        lesion_mask=lesion_mask,
        total_ticks=total_ticks,
        chunk_trials=chunk_trials,
        return_rew_trace=return_rew_trace,
        return_intero_trace=return_intero_trace,
        return_mod_trace=return_mod_trace,
        return_traj_stride=return_traj_stride,
        return_live_stats=return_live_stats,
        gpu_profile=gpu_profile,
        backend=backend,
    )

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

    dev_stats = measure_v5_live_diagnostics(
        dev_b,
        pond_batch=(pond_batch if run_live_diag else None),
        body_mode=eff_body,
        act_mode=act_mode,
        wire_mode=wire_mode,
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
    if return_intero_trace and "intero_trace" in res:
        out["intero_trace"] = res["intero_trace"]
    if return_mod_trace:
        for mk in ("g0_trace", "g1_trace", "p_nuc_trace"):
            if mk in res:
                out[mk] = res[mk]
    if return_traj_stride > 0 and "traj" in res:
        out["traj"] = res["traj"]
    return out


def _resolve_v5_arm_cfg(
    *,
    arm: str | None,
    body_mode: str | int | None,
    act_mode: str | int | None,
    wire_mode: str | int | None,
    plast_mode: str | int | None,
) -> tuple[str, int, str, int, str, int, str, int]:
    if arm is not None:
        sp = parse_v5_arm(arm)
        b_raw = sp.body_mode if body_mode is None else body_mode
        a_raw = sp.act_mode if act_mode is None else act_mode
        w_raw = sp.wire_mode if wire_mode is None else wire_mode
        p_raw = sp.plast_mode if plast_mode is None else plast_mode
    else:
        b_raw = "jelly" if body_mode is None else body_mode
        a_raw = "bitanh" if act_mode is None else act_mode
        w_raw = "static" if wire_mode is None else wire_mode
        p_raw = "glu4" if plast_mode is None else plast_mode
    b_name, b_id = normalize_body_mode(b_raw)
    a_name, a_id = normalize_act_mode(a_raw)
    w_name, w_id = normalize_wire_mode(w_raw)
    p_name, p_id = normalize_plast_mode(p_raw)
    return b_name, b_id, a_name, a_id, w_name, w_id, p_name, p_id


@torch.no_grad()
def evaluate_v5_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    eval_seeds: list[int] | tuple[int, ...] = EVAL_WORLD_SEEDS,
    eval_reps: int = 4,
    abl_reps: int = 2,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    run_ablations: bool = True,
    run_live_diag: bool = True,
    run_adult_conv: bool = True,
    run_glu4_audit: bool = True,
    run_broadcast_audit: bool = True,
    diag_ticks: int = 240,
    traj_stride: int = 12,
    traj_worlds: int = 2,
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Full V5 blind evaluation on 20 balanced held-out PondWorlds + 13 strictly paired causal ablations
    (2^20 exact sign-permutation + Holm-Bonferroni) + 4-GLU dual-gate/rewire audit +
    endogenous broadcast/nuclei/FiLM audit + 12-seg `(e, w, rewire)` lifecycle.
    """
    enforce_pure_fp32()
    t0 = time.perf_counter()
    g_dim = int(genome.numel())
    if g_dim != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got {g_dim}")
    b_name, b_id, a_name, a_id, w_name, w_id, p_name, p_id = _resolve_v5_arm_cfg(
        arm=arm,
        body_mode=body_mode,
        act_mode=act_mode,
        wire_mode=wire_mode,
        plast_mode=plast_mode,
    )
    dev = torch.device(device)
    g = canonicalize_v5_genome(genome.to(dtype=torch.float32).detach().cpu().reshape(V5_DIM))

    seeds_l = [int(s) for s in eval_seeds]
    pols = v5_pond.balanced_polarities(len(seeds_l))
    pb_eval = v5_pond.build_v5_pond_batch(
        seeds_l,
        body_mode=b_id,
        total_ticks=int(total_ticks),
        polarities=pols,
        device=dev,
    )

    e_base = eval_v5_on_pond(
        genome=g,
        pond_batch=pb_eval,
        body_mode=b_id,
        act_mode=a_id,
        wire_mode=w_id,
        plast_mode=p_id,
        n_mid=n_mid,
        eval_reps=eval_reps,
        total_ticks=int(total_ticks),
        plastic=True,
        return_intero_trace=run_ablations,
        return_traj_stride=0,
        return_live_stats=run_live_diag,
        run_live_diag=run_live_diag,
        diag_ticks=diag_ticks,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend=backend,
        device=dev,
    )

    glu4_audit = (
        compute_v5_glu4_audit(
            g,
            pond_batch=pb_eval,
            body_mode=b_id,
            act_mode=a_id,
            wire_mode=w_id,
            n_mid=n_mid,
            gate_ticks=min(int(diag_ticks), int(total_ticks)),
            device=dev,
        )
        if run_glu4_audit
        else compute_v5_glu4_audit(g, pond_batch=None, body_mode=b_id, act_mode=a_id, wire_mode=w_id, n_mid=n_mid, device="cpu")
    )

    broadcast_audit = compute_v5_broadcast_audit(
        g,
        pond_batch=(pb_eval if run_broadcast_audit else None),
        body_mode=b_id,
        act_mode=a_id,
        wire_mode=w_id,
        n_mid=n_mid,
        audit_ticks=min(max(int(diag_ticks), 480), int(total_ticks)),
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
            "wire_mode": w_name,
            "wire_mode_id": w_id,
            "rewire_mode": (w_id == V5_WIRE_REWIRE),
            "plast_mode": p_name,
            "plast_mode_id": p_id,
            "genome_dim": V5_DIM,
            "n_mid": int(n_mid),
            "a_ports": V5_A_PORTS,
            "g_glob": V5_G_GLOB,
            "n_out": V5_N_OUT,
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
        "glu4_audit": glu4_audit,
        "broadcast_audit": broadcast_audit,
        "nuclei_audit": broadcast_audit["nuclei_audit"],
        "raw_genome": [round(float(x), 6) for x in g.tolist()],
    }

    ds = e_base["dev_stats"]
    for dk in (
        "node_frac",
        "all_node_frac",
        "mot_types",
        "glob_types",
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
        "rewire_cnt",
        "rewire_to_active",
        "rewire_to_active_rate",
        "active_pos",
        "silent_zero",
        "final_active_pos",
        "final_silent_zero",
    ):
        if dk in ds:
            out[dk] = ds[dk]

    if run_ablations:
        n_w = len(seeds_l)
        eff_ar = min(int(abl_reps), int(eval_reps))
        base_jl_abl = np.mean(np.asarray(e_base["per_rep_world"]["j_life"][:eff_ar], dtype=np.float64), axis=0)
        base_fog_abl = np.mean(np.asarray(e_base["per_rep_world"]["fog_score"][:eff_ar], dtype=np.float64), axis=0)
        base_rev_abl = np.mean(np.asarray(e_base["per_rep_world"]["revisit_240"][:eff_ar], dtype=np.float64), axis=0)

        intero_base = e_base["intero_trace"][: eff_ar * n_w].detach().clone()
        shuf_intero = torch.empty_like(intero_base)
        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(seed_tag))
        t_len = int(intero_base.shape[1])
        for row_i in range(eff_ar * n_w):
            p_t = torch.randperm(t_len, generator=perm_gen).to(device=intero_base.device)
            shuf_intero[row_i] = intero_base[row_i, p_t, :]

        abl_specs: dict[str, dict[str, Any]] = {
            "omit_intero": dict(omit_intero=True),
            "shuf_intero": dict(shuf_intero_ext=shuf_intero),
            "zero_glob": dict(zero_glob=True),
            "zero_semi": dict(zero_semi=True),
            "no_rewire": dict(no_rewire=True),
            "no_plast": dict(plastic=False),
            "omit_sens": dict(omit_sens=True),
            "omit_ctx": dict(omit_ctx=True),
            "no_fog": dict(no_fog=True),
            "zero_h_fog": dict(zero_h_fog=True),
            "freeze_mid_plast": dict(freeze_mid_plast=True),
            "euclid_topo": dict(euclid_topo=True, zero_birth_mu=True),
            "ablate_inhib": dict(ablate_inhib=True),
        }
        assert tuple(abl_specs.keys()) == V5_ABLATIONS

        abl_out: dict[str, Any] = {}
        raw_pvals: dict[str, float] = {}
        for aname, kw in abl_specs.items():
            er = eval_v5_on_pond(
                genome=g,
                pond_batch=pb_eval,
                body_mode=b_id,
                act_mode=a_id,
                wire_mode=w_id,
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

            abl_out[aname] = {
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

        holm_p = cstats.holm_bonferroni_adjust(raw_pvals)
        for aname, ph in holm_p.items():
            abl_out[aname]["p_holm"] = round(float(ph), 6)
        out["ablations"] = abl_out
        out["ablations_7200"] = abl_out

    if int(traj_stride) > 0 and int(traj_worlds) > 0:
        n_tw = min(int(traj_worlds), len(seeds_l))
        idx_tw = torch.arange(n_tw, dtype=torch.long, device=dev)
        pb_tw = v5_pond.index_select_pond_v5_batch(pb_eval, idx_tw)
        e_traj = eval_v5_on_pond(
            genome=g,
            pond_batch=pb_tw,
            body_mode=b_id,
            act_mode=a_id,
            wire_mode=w_id,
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
            snap = _compact_traj_dict(
                e_traj["traj"],
                world_seeds=seeds_l[:n_tw],
                polarities=pols[:n_tw],
                stride=int(traj_stride),
                total_ticks=int(total_ticks),
                max_worlds=n_tw,
            )
            snap["schema"] = "celltype_v5_traj_snapshot_v1"
            out["traj_snapshot"] = snap

    if run_adult_conv:
        out["adult_convergence"] = compute_v5_adult_convergence_profile(
            genome=g,
            pond_batch=pb_eval,
            body_mode=b_id,
            act_mode=a_id,
            wire_mode=w_id,
            plast_mode=p_id,
            n_mid=n_mid,
            total_ticks=int(total_ticks),
            n_segments=12,
            backend=backend,
            device=dev,
        )

    out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


eval_v5_arm = evaluate_v5_full


@torch.no_grad()
def run_v5_extra_exams(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    eval_seeds: list[int] | tuple[int, ...] = EVAL_WORLD_SEEDS,
    eval_reps: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    long_ticks: int = 14400,
    lesion_frac: float = 0.25,
    scale_mids: tuple[int, ...] | list[int] = (384, 768, 1152),
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run Top-4 extended V5 exams:
      1. Zero-shot brain scaling `N_mid in {384, 768, 1152}`;
      2. Zero-shot cross-body transfer (`jelly <-> fish`);
      3. `2x` extended lifetime (`T = 14,400`, anti-saturation & rewire stability);
      4. `25%` random middle-layer lesion robustness (paired vs intact baseline).
    """
    enforce_pure_fp32()
    t0 = time.perf_counter()
    g_dim = int(genome.numel())
    if g_dim != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got {g_dim}")
    b_name, b_id, a_name, a_id, w_name, w_id, p_name, p_id = _resolve_v5_arm_cfg(
        arm=arm,
        body_mode=body_mode,
        act_mode=act_mode,
        wire_mode=wire_mode,
        plast_mode=plast_mode,
    )
    dev = torch.device(device)
    g = canonicalize_v5_genome(genome.to(dtype=torch.float32).detach().cpu().reshape(V5_DIM))
    seeds_l = [int(s) for s in eval_seeds]
    pols = v5_pond.balanced_polarities(len(seeds_l))

    pb_native = v5_pond.build_v5_pond_batch(
        seeds_l, body_mode=b_id, total_ticks=int(total_ticks), polarities=pols, device=dev
    )

    scale_res: dict[str, Any] = {}
    base_768_jl: float | None = None
    base_native_wm: np.ndarray | None = None
    for nm in scale_mids:
        e_nm = eval_v5_on_pond(
            genome=g,
            pond_batch=pb_native,
            body_mode=b_id,
            act_mode=a_id,
            wire_mode=w_id,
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
            "glob_types": e_nm["dev_stats"]["glob_types"],
            "active_s2m_node_counts": e_nm["dev_stats"]["active_s2m_node_counts"],
            "s_out_min": e_nm["dev_stats"]["s_out_min"],
            "s_to_m_shortcuts": e_nm["dev_stats"]["s_to_m_shortcuts"],
            "live_stats": e_nm["live_stats"],
            "summary": e_nm["summary"],
        }
    if base_768_jl is not None:
        for blk in scale_res.values():
            blk["delta_vs_768"] = round(float(blk["j_life"]) - base_768_jl, 5)

    other_body_id = 1 - b_id
    other_body_name = BODY_MODE_NAMES[other_body_id]
    pb_cross = v5_pond.build_v5_pond_batch(
        seeds_l, body_mode=other_body_id, total_ticks=int(total_ticks), polarities=pols, device=dev
    )
    e_cross = eval_v5_on_pond(
        genome=g,
        pond_batch=pb_cross,
        body_mode=other_body_id,
        act_mode=a_id,
        wire_mode=w_id,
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

    pb_long = v5_pond.build_v5_pond_batch(
        seeds_l, body_mode=b_id, total_ticks=int(long_ticks), polarities=pols, device=dev
    )
    long_reps = min(2, int(eval_reps))
    e_long = eval_v5_on_pond(
        genome=g,
        pond_batch=pb_long,
        body_mode=b_id,
        act_mode=a_id,
        wire_mode=w_id,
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

    b_les = len(seeds_l) * int(eval_reps)
    n_les = max(1, int(round(float(lesion_frac) * int(n_mid))))
    l_gen = torch.Generator(device="cpu").manual_seed(777_000 + int(seed_tag) * 97 + int(n_mid))
    l_mask = torch.zeros((b_les, int(n_mid)), dtype=torch.bool)
    for bi in range(b_les):
        l_mask[bi, torch.randperm(int(n_mid), generator=l_gen)[:n_les]] = True
    l_mask = l_mask.to(device=dev)

    e_les = eval_v5_on_pond(
        genome=g,
        pond_batch=pb_native,
        body_mode=b_id,
        act_mode=a_id,
        wire_mode=w_id,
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
        "wire": w_name,
        "plast": p_name,
        "n_mid": int(n_mid),
        "brain_scaling": scale_res,
        "cross_body": cross_res,
        "extended_life": long_res,
        "lesion_25": les_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


eval_v5_extra_exams = run_v5_extra_exams


# ---------------------------------------------------------------------------
# Stage-0 Parity (`verify_v5_cuda_parity`), Gen-0 LIF Survival & Full Preflight
# ---------------------------------------------------------------------------

def _make_preflight_v5_genomes(
    n: int = 4,
    *,
    act_mode: str = "bitanh",
    seed: int = 20261216,
    b_rew_bias: float = -1.2,
) -> torch.Tensor:
    """Deterministic healthy Exc/Inhib 412D V5 genomes for parity and Stage-0 invariant testing."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    act_name, _ = normalize_act_mode(act_mode)
    lo, hi = make_wide_v5_bounds(act_name)
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    gs = init_v5_genome(act_name)[None, :].repeat(n, 1)

    if act_name == "bitanh":
        sw_exc, lu_exc, sw_cap = 0.45, 0.5, 0.25
    elif act_name == "postanh":
        sw_exc, lu_exc, sw_cap = 0.85, 0.5, 1.50
    else:
        sw_exc, lu_exc, sw_cap = 1.40, -0.5, 2.20

    gs[:, 0] = 0.0
    gs[:, 1] = _logit(0.35)
    p5_exc = torch.tensor([math.log(sw_exc), lu_exc, math.log(sw_cap), 1.5, 2.2], dtype=torch.float32)
    p5_inh = torch.tensor([math.log(sw_exc * 0.70), lu_exc - 0.1, math.log(sw_cap * 0.85), 1.5, 2.2], dtype=torch.float32)
    gs[:, 2:7] = p5_exc[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)
    gs[:, 7:12] = p5_inh[None, :].expand(n, 5) + 0.04 * torch.randn((n, 5), generator=rng)

    # Block 1: keep 4 ordered nuclei across x
    gs[:, OFF_NUC:OFF_CELL] = g_lhs[:, OFF_NUC:OFF_CELL]

    # Block 2: g_cell (8 -> 6 -> 3) with mixed Exc (~70%) and Inhib (~30%) across mid + motors + globals
    w1_c = torch.zeros((n, 6, 8), dtype=torch.float32)
    w1_c[:, 0, 0] = 1.4
    w1_c[:, 1, 1] = 1.8
    w1_c[:, 2, 2] = 1.6
    w1_c[:, 3, 7] = 1.4
    w1_c[:, 4, 3] = 1.1
    w1_c[:, 4, 4] = -1.1
    w1_c[:, 5, 5] = 1.1
    w1_c[:, 5, 6] = -1.1
    w2_c = torch.zeros((n, 3, 6), dtype=torch.float32)
    w2_c[:, 0, 0] = 1.2
    w2_c[:, 0, 4] = 0.8
    w2_c[:, 1, 1] = 1.3
    w2_c[:, 1, 3] = 0.9
    w2_c[:, 2, 2] = 1.2
    w2_c[:, 2, 5] = 0.8

    p = OFF_CELL
    gs[:, p : p + 48] = w1_c.reshape(n, 48)
    gs[:, p + 48 : p + 54] = 0.0
    gs[:, p + 54 : p + 72] = w2_c.reshape(n, 18)
    gs[:, p + 72 : p + 75] = 0.0
    gs[:, OFF_WNODE:OFF_WFILM] = g_lhs[:, OFF_WNODE:OFF_WFILM] * 0.25
    gs[:, OFF_WFILM:OFF_WTYPE] = g_lhs[:, OFF_WFILM:OFF_WTYPE] * 0.45
    gs[:, OFF_WTYPE:OFF_BTYPE] = torch.tensor([0.5, 1.5, -0.4], dtype=torch.float32)[None, :].expand(n, 3)
    gs[:, OFF_BTYPE] = -0.35

    # Block 3: moderate f_wire
    gs[:, OFF_WIRE:OFF_GLU_EXC] = g_lhs[:, OFF_WIRE:OFF_GLU_EXC] * 0.35

    # Blocks 4 & 5: active Exc & Inhib 4-GLU + u_rew
    for glu_off, sign_flip in ((OFF_GLU_EXC, 1.0), (OFF_GLU_INHIB, -0.8)):
        blk = torch.randn((n, V5_GLU_DIM), generator=rng, dtype=torch.float32) * 0.35 * sign_flip
        blk[:, GLU_OFF_BA:GLU_OFF_WB] = 0.15 * torch.randn((n, 4), generator=rng)
        blk[:, GLU_OFF_BB:GLU_OFF_WF] = 0.15 * torch.randn((n, 4), generator=rng)
        blk[:, GLU_OFF_BI + 0] = -1.1
        blk[:, GLU_OFF_BI + 1] = -1.5
        blk[:, GLU_OFF_BH:GLU_OFF_WREW] = torch.tensor([0.08, 0.12], dtype=torch.float32)[None, :]
        blk[:, GLU_OFF_WREW:GLU_OFF_BREW] = 0.45 * torch.randn((n, 4), generator=rng)
        blk[:, GLU_OFF_BREW] = float(b_rew_bias)
        gs[:, glu_off : glu_off + V5_GLU_DIM] = blk

    return canonicalize_v5_genome(gs)


@torch.no_grad()
def verify_v5_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Exhaustive 12-arm PyTorch vs On-Chip CUDA FP32 parity gate:
      - Covers ALL 12 arms (`2 bodies x 3 act x {static, rewire}`)
      - Forces SplitMix32 patch depletion & respawn + active runtime rewiring
      - Checks `pos_diff, rew_diff, w_diff, e_diff, resp_diff, live_diff, mod_diff, intero_diff < 1e-5`
      - Checks exact `nb_pk` parity (`nb_diff == 0`) on `rewire` arms
      - Checks chunk state continuation (`chunk_diff == 0.0`)
      - Sweeps ALL ablation switches across BiTanh/PosTanh/LIF x static/rewire + `lesion_mask`.
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    assert dev.type == "cuda" and torch.cuda.is_available(), "verify_v5_cuda_parity requires CUDA"
    k_v5 = _try_import_v5_kernel()
    assert k_v5 is not None, "celltype_v5_kernel.py not found"

    t0 = time.perf_counter()
    max_pos_diff = 0.0
    max_rew_diff = 0.0
    max_w_diff = 0.0
    max_e_diff = 0.0
    max_nb_diff = 0
    max_chunk_diff = 0.0
    max_respawn_diff = 0.0
    max_live_diff = 0.0
    max_mod_diff = 0.0
    max_intero_diff = 0.0
    arm_reports: dict[str, dict[str, float | int]] = {}

    seeds4 = [5101, 5102, 5103, 5104]
    pols4 = v5_pond.balanced_polarities(4)

    for arm in ALL_V5_ARMS:
        sp = parse_v5_arm(arm)
        _, b_id = normalize_body_mode(sp.body_mode)
        _, a_id = normalize_act_mode(sp.act_mode)
        _, w_id = normalize_wire_mode(sp.wire_mode)

        pb = v5_pond.build_v5_pond_batch(seeds4, body_mode=b_id, total_ticks=int(n_ticks), polarities=pols4, device=dev)
        pb_resp = pb.clone()
        pb_resp.init_cx[0, 0] = 0.0
        pb_resp.init_cy[0, 0] = 0.0
        pb_resp.init_E[0, 0] = 0.152

        g4 = _make_preflight_v5_genomes(
            n=4, act_mode=sp.act_mode, seed=20261216, b_rew_bias=(-0.18 if sp.rewire_mode else -1.5)
        )
        db = develop_v5_batch(
            g4,
            birth_seeds=[101, 102, 103, 104],
            n_mid=int(n_mid),
            body_mode=b_id,
            act_mode=a_id,
            wire_mode=w_id,
            device=dev,
        )

        r_pt = run_v5_rollout(
            db, pb_resp, total_ticks=int(n_ticks), plastic=True,
            return_rew_trace=True, return_intero_trace=True, return_mod_trace=True,
            return_traj_stride=12, return_final_state=True, return_live_stats=True,
            backend="torch",
        )
        r_cu = run_v5_rollout(
            db, pb_resp, total_ticks=int(n_ticks), plastic=True,
            return_rew_trace=True, return_intero_trace=True, return_mod_trace=True,
            return_traj_stride=12, return_final_state=True, return_live_stats=True,
            gpu_profile=gpu_profile, backend="cuda",
        )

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
        d_e = float((fs_pt["e"] - fs_cu["e"]).abs().max().item())
        d_nb = int((fs_pt["nb_pk"] != fs_cu["nb_pk"]).sum().item())
        d_resp = max(
            float((ps_pt["cx"] - ps_cu["cx"]).abs().max().item()),
            float((ps_pt["cy"] - ps_cu["cy"]).abs().max().item()),
        )
        d_live = max(
            float((r_pt["live_stats"][lk] - r_cu["live_stats"][lk]).abs().max().item())
            for lk in r_pt["live_stats"]
        )
        d_mod = max(
            float((r_pt["g0_trace"] - r_cu["g0_trace"]).abs().max().item()),
            float((r_pt["g1_trace"] - r_cu["g1_trace"]).abs().max().item()),
            float((r_pt["p_nuc_trace"] - r_cu["p_nuc_trace"]).abs().max().item()),
        )
        d_int = float((r_pt["intero_trace"] - r_cu["intero_trace"]).abs().max().item())

        k_half = int(n_ticks) // 2
        c1 = run_v5_rollout(
            db, pb_resp, total_ticks=k_half, plastic=True, return_final_state=True,
            gpu_profile=gpu_profile, backend="cuda",
        )
        c2 = run_v5_rollout(
            db, pb_resp, total_ticks=int(n_ticks) - k_half, plastic=True,
            init_state=c1["final_state"], return_final_state=True,
            gpu_profile=gpu_profile, backend="cuda",
        )
        d_chk = max(
            float((c2["j_life"] - r_cu["j_life"]).abs().max().item()),
            float((c2["final_state"]["W"] - fs_cu["W"]).abs().max().item()),
            float((c2["final_state"]["e"] - fs_cu["e"]).abs().max().item()),
            float((c2["final_state"]["nb_pk"] != fs_cu["nb_pk"]).sum().item()),
            float((c2["final_state"]["pond_state"]["x"] - ps_cu["x"]).abs().max().item()),
            float((c2["final_state"]["pond_state"]["cx"] - ps_cu["cx"]).abs().max().item()),
        )

        assert float(r_pt["patches_depleted"][0].item()) >= 1.0, f"Expected SplitMix32 respawn on world 0 ({arm})"
        assert float(r_cu["patches_depleted"][0].item()) == float(r_pt["patches_depleted"][0].item())
        if sp.rewire_mode:
            assert float(r_pt["live_stats"]["rewire_cnt"].sum().item()) > 0.0, f"Expected rewire activity on {arm}"
        assert d_nb == 0, f"CUDA nb_pk parity FAIL ({arm}): nb_diff={d_nb}"
        assert d_pos < 1e-5, f"CUDA parity FAIL ({arm}): pos_diff={d_pos}"
        assert d_rew < 1e-5, f"CUDA parity FAIL ({arm}): rew_diff={d_rew}"
        assert d_w < 1e-5, f"CUDA parity FAIL ({arm}): W_diff={d_w}"
        assert d_e < 1e-5, f"CUDA parity FAIL ({arm}): e_diff={d_e}"
        assert d_resp < 1e-5, f"CUDA parity FAIL ({arm}): respawn_diff={d_resp}"
        assert d_live < 1e-5, f"CUDA parity FAIL ({arm}): live_diff={d_live}"
        assert d_mod < 1e-5, f"CUDA parity FAIL ({arm}): mod_diff={d_mod}"
        assert d_int < 1e-5, f"CUDA parity FAIL ({arm}): intero_diff={d_int}"
        assert d_chk == 0.0, f"CUDA chunk parity FAIL ({arm}): chunk_diff={d_chk}"

        max_pos_diff = max(max_pos_diff, d_pos)
        max_rew_diff = max(max_rew_diff, d_rew)
        max_w_diff = max(max_w_diff, d_w)
        max_e_diff = max(max_e_diff, d_e)
        max_nb_diff = max(max_nb_diff, d_nb)
        max_respawn_diff = max(max_respawn_diff, d_resp)
        max_live_diff = max(max_live_diff, d_live)
        max_mod_diff = max(max_mod_diff, d_mod)
        max_intero_diff = max(max_intero_diff, d_int)
        max_chunk_diff = max(max_chunk_diff, d_chk)
        arm_reports[arm] = {
            "pos_diff": d_pos,
            "rew_diff": d_rew,
            "w_diff": d_w,
            "e_diff": d_e,
            "nb_diff": d_nb,
            "respawn_diff": d_resp,
            "live_diff": d_live,
            "mod_diff": d_mod,
            "intero_diff": d_int,
            "chunk_diff": d_chk,
        }
        if verbose:
            print(
                f"  [PARITY {arm:24s}] pos={d_pos:.1e} rew={d_rew:.1e} W={d_w:.1e} e={d_e:.1e} "
                f"nb={d_nb} live={d_live:.1e} mod={d_mod:.1e} chunk={d_chk:.1e} PASS",
                flush=True,
            )

    # Extra ablation-switch parity sweep across BiTanh + PosTanh + LIF x static/rewire + all switches + lesion_mask
    abl_max_diff = 0.0
    rng_ab = torch.Generator(device="cpu").manual_seed(20261216)
    for arm_ab in (
        "v5_jelly_bitanh_static",
        "v5_fish_postanh_rewire",
        "v5_fish_lif_rewire",
        "v5_jelly_lif_static",
    ):
        sp = parse_v5_arm(arm_ab)
        _, b_id = normalize_body_mode(sp.body_mode)
        _, a_id = normalize_act_mode(sp.act_mode)
        _, w_id = normalize_wire_mode(sp.wire_mode)
        pb_ab = v5_pond.build_v5_pond_batch(seeds4, body_mode=b_id, total_ticks=int(n_ticks), polarities=pols4, device=dev)
        g4 = _make_preflight_v5_genomes(n=4, act_mode=sp.act_mode, seed=20261216, b_rew_bias=(-0.18 if sp.rewire_mode else -1.5))
        db = develop_v5_batch(
            g4, birth_seeds=[201, 202, 203, 204], n_mid=int(n_mid),
            body_mode=b_id, act_mode=a_id, wire_mode=w_id, device=dev,
        )
        shuf_ext = torch.rand((4, int(n_ticks), V5_A_PORTS), generator=rng_ab, dtype=torch.float32).to(dev) * 0.4
        les_m = (torch.rand((4, int(n_mid)), generator=rng_ab) < 0.25).to(dev)
        switch_cases = (
            dict(plastic=False),
            dict(omit_sens=True),
            dict(omit_ctx=True),
            dict(omit_intero=True),
            dict(no_fog=True),
            dict(zero_h_fog=True),
            dict(freeze_mid_plast=True),
            dict(ablate_inhib=True),
            dict(zero_glob=True),
            dict(zero_semi=True),
            dict(no_rewire=True),
            dict(shuf_intero_ext=shuf_ext),
            dict(lesion_mask=les_m),
        )
        for sw_kw in switch_cases:
            rp = run_v5_rollout(db, pb_ab, total_ticks=int(n_ticks), return_rew_trace=True, return_final_state=True, backend="torch", **sw_kw)
            rc = run_v5_rollout(db, pb_ab, total_ticks=int(n_ticks), return_rew_trace=True, return_final_state=True, gpu_profile=gpu_profile, backend="cuda", **sw_kw)
            d_ab = max(
                float((rp["rew_trace"] - rc["rew_trace"]).abs().max().item()),
                float((rp["final_state"]["W"] - rc["final_state"]["W"]).abs().max().item()),
                float((rp["final_state"]["e"] - rc["final_state"]["e"]).abs().max().item()),
                float((rp["final_state"]["nb_pk"] != rc["final_state"]["nb_pk"]).sum().item()),
                float((rp["final_state"]["pond_state"]["x"] - rc["final_state"]["pond_state"]["x"]).abs().max().item()),
            )
            assert d_ab < 1e-5, f"CUDA ablation parity FAIL ({arm_ab}, {list(sw_kw.keys())}): diff={d_ab}"
            abl_max_diff = max(abl_max_diff, d_ab)

    return {
        "passed": True,
        "n_arms": len(ALL_V5_ARMS),
        "max_pos_diff": max_pos_diff,
        "max_rew_diff": max_rew_diff,
        "max_W_diff": max_w_diff,
        "max_e_diff": max_e_diff,
        "max_nb_diff": max_nb_diff,
        "max_respawn_diff": max_respawn_diff,
        "max_live_diff": max_live_diff,
        "max_mod_diff": max_mod_diff,
        "max_intero_diff": max_intero_diff,
        "max_ablation_diff": abl_max_diff,
        "chunk_state_diff": max_chunk_diff,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "arms": arm_reports,
    }


@torch.no_grad()
def measure_v5_gen0_lif_survival(
    *,
    n_pop: int = 192,
    n_mid: int = DEFAULT_N_MID,
    body_mode: str | int = "jelly",
    wire_mode: str | int = "static",
    eval_ticks: int = 160,
    seed: int = 20261216,
    device: torch.device | str = "cuda",
    backend: str = "auto",
    gpu_profile: str = "auto",
    assert_gate: bool = False,
) -> dict[str, Any]:
    """Measure gen=0 unified (privilege-free) LIF survival, Goldilocks & healthy-mobility rates on PondWorld-V5.

    Stage-0 hard gate thresholds:
      `mid_alive >= 0.40`, `mid_gold >= 0.15`, `mot_alive >= 0.30`, `gold_mob >= 0.08`.
    """
    enforce_pure_fp32()
    t0 = time.perf_counter()
    dev = torch.device(device)
    body_name, body_id = normalize_body_mode(body_mode)
    wire_name, wire_id = normalize_wire_mode(wire_mode)
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    lo, hi = make_wide_v5_bounds("lif")
    pop = canonicalize_v5_genome(v9_ga.sample_wide_lhs(int(n_pop), lo, hi, rng=rng))

    k_eval = max(40, int(eval_ticks))
    pb_single = v5_pond.build_v5_pond_batch(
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
        db = develop_v5_batch(
            sub_g,
            birth_seeds=b_seeds,
            n_mid=int(n_mid),
            body_mode=body_id,
            act_mode="lif",
            wire_mode=wire_id,
            device=dev,
        )
        pb_c = v5_pond.repeat_pond_v5_batch(pb_single, c_sz)
        res = run_v5_rollout(
            db,
            pb_c,
            body_mode=body_id,
            act_mode="lif",
            wire_mode=wire_id,
            plast_mode="glu4",
            plastic=True,
            total_ticks=k_eval,
            return_final_state=True,
            return_live_stats=True,
            gpu_profile=gpu_profile,
            backend=backend,
        )
        p_all = res["final_state"]["p"].detach().cpu()
        p_mid = p_all[:, V5_P_SENS : V5_P_SENS + int(n_mid)]
        p_mot = p_all[:, V5_P_SENS + int(n_mid) : V5_P_SENS + int(n_mid) + V5_A_PORTS]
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

    mid_epil_m = (mid_a1_v > 0.50) | (mid_rate_v > 0.85)
    mid_gold_m = mid_alive_m & (~mid_epil_m)

    mot_epil_m = (mot_a1_v > 0.50) | (mot_rate_v > 0.85)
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
        "wire_mode": wire_name,
        "plast_mode": "glu4",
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


@torch.no_grad()
def preflight_verify_v5(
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
    """Stage-0 hard gate preflight for Celltype Graph V5 (412D Plan-A, 12 arms, 13 ablations)."""
    enforce_pure_fp32()
    t0 = time.perf_counter()
    dev = torch.device(device)
    props_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    k_v5 = _try_import_v5_kernel() if dev.type == "cuda" else None
    run_backend = "cuda" if k_v5 is not None else "torch"

    print(
        f"\n=== PREFLIGHT CELLTYPE V5 (412D Plan-A | 4-GLU+rewire | 12 arms | device={dev} [{props_name}] | backend={run_backend}) ===",
        flush=True,
    )
    report: dict[str, Any] = {"passed": False, "device": str(dev), "gpu_name": props_name, "backend": run_backend}

    # 1) 412D zero-degeneracy + 4-GLU quiet point + canonicalize idempotence/zero-drift
    g_base = _make_preflight_v5_genomes(n=1, act_mode="bitanh", seed=20261216)[0]
    g_can1 = canonicalize_v5_genome(g_base)
    g_can2 = canonicalize_v5_genome(g_can1)
    assert float((g_can1 - g_can2).abs().max().item()) == 0.0

    # Permute 4 nuclei + W1_cell[:, 3:7] and verify 0.0 drift
    perm_n = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    g_perm = g_can1.clone()
    g_perm[OFF_NUC:OFF_CELL] = g_perm[OFF_NUC:OFF_CELL].view(V5_N_NUCLEI, V5_NUC_DIM)[perm_n].reshape(-1)
    w1_p = g_perm[OFF_CELL : OFF_CELL + 48].view(6, 8).clone()
    w1_p[:, 3:7] = w1_p[:, 3:7][:, perm_n]
    g_perm[OFF_CELL : OFF_CELL + 48] = w1_p.reshape(-1)
    d_c1 = develop_v5_batch(g_can1[None, :], birth_seeds=[55], n_mid=n_mid, device=dev)
    d_c2 = develop_v5_batch(g_perm[None, :], birth_seeds=[55], n_mid=n_mid, device=dev)
    assert int((d_c1["nb_pk"] != d_c2["nb_pk"]).sum().item()) == 0
    assert int((d_c1["cand32_pk"] != d_c2["cand32_pk"]).sum().item()) == 0
    assert float((d_c1["W0"] - d_c2["W0"]).abs().max().item()) == 0.0

    g_deg = make_v5_zero_degenerate_genome(g_base)
    assert int(g_deg.numel()) == V5_DIM
    d_full = develop_v5_batch(g_deg, birth_seeds=[42], n_mid=n_mid, device=dev)
    d_euc = develop_v5_batch(g_deg, birth_seeds=[42], n_mid=n_mid, euclid_topo=True, zero_birth_mu=True, device=dev)
    assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
    assert bool((d_full["node_type"] == V5_TYPE_EXC).all().item())
    assert d_full["s_to_m_shortcuts"] == 0 and d_full["s_out_min"] >= 1
    assert float(d_full["W0"].min().item()) >= 0.0 and float(d_full["W0"].max().item()) <= 1.0

    pb_1 = v5_pond.build_v5_pond_batch([5101], body_mode=V5_BODY_JELLY, total_ticks=40, polarities=[1.0], device=dev)
    r_q_pl = run_v5_rollout(d_full, pb_1, wire_mode="rewire", total_ticks=40, plastic=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
    r_q_np = run_v5_rollout(d_full, pb_1, wire_mode="rewire", total_ticks=40, plastic=False, return_rew_trace=True, return_final_state=True, backend=run_backend)
    assert float((r_q_np["final_state"]["W"] - d_full["W0"]).abs().max().item()) == 0.0
    assert float(r_q_pl["final_state"]["e"].abs().max().item()) == 0.0
    assert int((r_q_pl["final_state"]["nb_pk"] != d_full["nb_pk"]).sum().item()) == 0
    w_scale = max(1.0, float(d_full["W0"].abs().max().item()))
    assert float((r_q_pl["final_state"]["W"] - d_full["W0"]).abs().max().item()) <= 5e-5 * w_scale
    print("  [1] 412D canonicalize zero-drift, zero-degeneracy, 4-GLU quiet point & exact no_plast: PASS", flush=True)

    # 2) Unified right-wall 2x4 ordinary output neurons (4 motor + 4 global), Sens edge_kind==0, w in [0,1]
    db_u = develop_v5_batch(g_base, birth_seeds=[707], n_mid=n_mid, body_mode="jelly", act_mode="postanh", wire_mode="rewire", device=dev)
    nt_u = db_u["node_type"][0]
    assert nt_u.shape == (n_mid + V5_N_OUT,)
    assert set(int(x) for x in nt_u.unique().tolist()).issubset({V5_TYPE_EXC, V5_TYPE_INHIB})
    assert bool((db_u["cell_type_src"][0, :V5_P_SENS] == 0).all().item())
    assert bool((db_u["cell_type_src"][0, V5_P_SENS:] == nt_u).all().item())
    nb_src_u = (db_u["nb_pk"][0] & 0xFFF).to(torch.long)
    nb_kind_u = ((db_u["nb_pk"][0] >> 18) & 0x3).to(torch.long)
    assert int((nb_src_u[n_mid:] < V5_P_SENS).sum().item()) == 0, "S->Out shortcut forbidden for all 8 right-wall outputs!"
    assert bool((nb_kind_u[nb_src_u < V5_P_SENS] == 0).all().item())
    tis_mask_u = nb_src_u >= V5_P_SENS
    assert bool((nb_kind_u[tis_mask_u] == nt_u[nb_src_u[tis_mask_u] - V5_P_SENS].to(torch.long)).all().item())
    assert float(db_u["W0"][0].min().item()) >= 0.0 and float(db_u["W0"][0].max().item()) <= 1.0
    print("  [2] Right-wall 2x4 ordinary outputs, Sens edge_kind=0, strict w in [0,1], zero S->Out: PASS", flush=True)

    # 3) All 12 arms: w in [0,1], |e| <= 1, omit_sens == 0.0, dual_perm == 0.0, chunk == 0.0
    rng = torch.Generator(device="cpu").manual_seed(20261216)
    tau_s = torch.randperm(V5_P_SENS, generator=rng).to(dev)
    tau_m = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=dev)
    k_p = 48
    seeds4 = [5101, 5102, 5103, 5104]
    pols4 = v5_pond.balanced_polarities(4)
    pb_by_body = {
        bm: v5_pond.build_v5_pond_batch(seeds4, body_mode=bm, total_ticks=k_p, polarities=pols4, device=dev)
        for bm in (V5_BODY_JELLY, V5_BODY_FISH)
    }
    pb_perm_by_body = {
        bm: v5_pond.permute_pond_v5_batch_ports(pb_by_body[bm], tau_s, tau_m)
        for bm in (V5_BODY_JELLY, V5_BODY_FISH)
    }
    inv_tm = torch.argsort(tau_m)
    tis_gather = torch.cat(
        [
            torch.arange(n_mid, dtype=torch.long, device=dev),
            n_mid + inv_tm,
            torch.arange(n_mid + V5_A_PORTS, n_mid + V5_N_OUT, dtype=torch.long, device=dev),
        ],
        dim=0,
    )

    arm_checks: dict[str, dict[str, float]] = {}
    for arm in ALL_V5_ARMS:
        sp = parse_v5_arm(arm)
        _, b_id = normalize_body_mode(sp.body_mode)
        _, a_id = normalize_act_mode(sp.act_mode)
        _, w_id = normalize_wire_mode(sp.wire_mode)

        pb = pb_by_body[b_id]
        pb_p = pb_perm_by_body[b_id]
        g4 = _make_preflight_v5_genomes(n=4, act_mode=sp.act_mode, seed=20261216, b_rew_bias=(-0.18 if sp.rewire_mode else -1.5))
        db = develop_v5_batch(
            g4, birth_seeds=[101, 102, 103, 104], n_mid=n_mid,
            body_mode=b_id, act_mode=a_id, wire_mode=w_id, device=dev,
        )

        # 3a) Dark room omit_sens == 0.0
        r_dk = run_v5_rollout(db, pb, total_ticks=k_p, plastic=True, omit_sens=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
        assert float(r_dk["final_state"]["u"].abs().max().item()) == 0.0
        assert float(r_dk["final_state"]["h"].abs().max().item()) == 0.0
        assert float(r_dk["max_abs_p"].abs().max().item()) == 0.0
        assert float(r_dk["mean_speed"].abs().max().item()) == 0.0
        assert float(r_dk["rew_trace"].abs().max().item()) == 0.0
        assert float(r_dk["final_state"]["W"].min().item()) >= 0.0 and float(r_dk["final_state"]["W"].max().item()) <= 1.0

        # 3b) Normal rollout: boundedness & non-vacuous plasticity / rewiring
        r_b0 = run_v5_rollout(db, pb, total_ticks=k_p, plastic=True, return_rew_trace=True, return_final_state=True, return_live_stats=True, backend=run_backend)
        assert float(r_b0["final_state"]["W"].min().item()) >= 0.0 and float(r_b0["final_state"]["W"].max().item()) <= 1.0
        assert float(r_b0["final_state"]["e"].abs().max().item()) <= 1.0
        assert float((r_b0["final_state"]["W"] - db["W0"]).abs().max().item()) > 0.0
        if sp.rewire_mode:
            assert float(r_b0["live_stats"]["rewire_cnt"].sum().item()) > 0.0

        # 3c) Bit-exact dual_perm == 0.0 (even with rewiring active!)
        db_p = permute_v5_dev_bufs(db, tau_s=tau_s, tau_m=tau_m)
        r_dp = run_v5_rollout(db_p, pb_p, total_ticks=k_p, plastic=True, return_rew_trace=True, return_final_state=True, backend=run_backend)
        dp_pos = max(
            float((r_b0["final_state"]["pond_state"]["x"] - r_dp["final_state"]["pond_state"]["x"]).abs().max().item()),
            float((r_b0["final_state"]["pond_state"]["y"] - r_dp["final_state"]["pond_state"]["y"]).abs().max().item()),
        )
        dp_rew = float((r_b0["rew_trace"] - r_dp["rew_trace"]).abs().max().item())
        dp_h = float((r_b0["final_state"]["h"][:, tis_gather] - r_dp["final_state"]["h"]).abs().max().item())
        dp_e = float((r_b0["final_state"]["e"][:, tis_gather, :] - r_dp["final_state"]["e"]).abs().max().item())
        dp_w = float((r_b0["final_state"]["W"][:, tis_gather, :] - r_dp["final_state"]["W"]).abs().max().item())
        assert dp_pos == 0.0 and dp_rew == 0.0 and dp_h == 0.0 and dp_e == 0.0 and dp_w == 0.0, (
            arm, dp_pos, dp_rew, dp_h, dp_e, dp_w
        )

        # 3d) Chunk boundary parity == 0.0
        c1 = run_v5_rollout(db, pb, total_ticks=k_p // 2, plastic=True, return_final_state=True, backend=run_backend)
        c2 = run_v5_rollout(db, pb, total_ticks=k_p - k_p // 2, plastic=True, init_state=c1["final_state"], return_final_state=True, backend=run_backend)
        chk_diff = max(
            float((c2["j_life"] - r_b0["j_life"]).abs().max().item()),
            float((c2["final_state"]["W"] - r_b0["final_state"]["W"]).abs().max().item()),
            float((c2["final_state"]["e"] - r_b0["final_state"]["e"]).abs().max().item()),
            float((c2["final_state"]["nb_pk"] != r_b0["final_state"]["nb_pk"]).sum().item()),
        )
        assert chk_diff == 0.0, (arm, chk_diff)

        arm_checks[arm] = {
            "dp_pos": dp_pos,
            "dp_rew": dp_rew,
            "dp_h": dp_h,
            "dp_e": dp_e,
            "dp_w": dp_w,
            "chunk_diff": chk_diff,
        }
    print("  [3] All 12 arms: w in [0,1], |e|<=1, dark=0.0, dual_perm==0.0, chunk==0.0 PASS", flush=True)

    # 4) Inversion-twin zero-free-lunch theorem under `omit_intero=True` (with full plasticity & rewiring ON!)
    for bm in (V5_BODY_JELLY, V5_BODY_FISH):
        pb_w = pb_by_body[bm]
        pb_w_flip = v5_pond.flip_pond_v5_batch_polarity(pb_w)
        for act_n in ACT_MODE_NAMES:
            for w_n in WIRE_MODE_NAMES:
                g4 = _make_preflight_v5_genomes(n=4, act_mode=act_n, seed=20261216, b_rew_bias=-0.4)
                db = develop_v5_batch(g4, birth_seeds=[301, 302, 303, 304], n_mid=n_mid, body_mode=bm, act_mode=act_n, wire_mode=w_n, device=dev)
                r1 = run_v5_rollout(db, pb_w, total_ticks=k_p, plastic=True, omit_intero=True, return_rew_trace=True, backend=run_backend)
                r2 = run_v5_rollout(db, pb_w_flip, total_ticks=k_p, plastic=True, omit_intero=True, return_rew_trace=True, backend=run_backend)
                mean_pair_r = 0.5 * (r1["rew_trace"] + r2["rew_trace"])
                assert float(mean_pair_r.max().item()) <= 1e-7
                field_cancel = (r1["food_sum"] - r1["pois_sum"]) + (r2["food_sum"] - r2["pois_sum"])
                assert float(field_cancel.abs().max().item()) < 1e-5
                assert float((0.5 * (r1["j_life"] + r2["j_life"])).max().item()) <= 1e-7
    print("  [4] Dual-body inversion-twin zero-free-lunch theorem (`omit_intero <= 0`, plastic+rewire ON): PASS", flush=True)

    # 5) Explicit 4-GLU & broadcast audit check
    g_aud = compute_v5_glu4_audit(g_base, pond_batch=pb_1, body_mode="jelly", act_mode="bitanh", wire_mode="rewire", n_mid=n_mid, gate_ticks=24, device=dev)
    qg = g_aud["rollout_gate_quantiles"]
    assert qg is not None and qg["n_sampled_ticks"] >= 1
    for gn in ("f_e", "f_W", "i_e", "i_W"):
        st_g = qg["overall"][gn]
        assert 0.0 <= st_g["p10"] <= st_g["med"] <= st_g["p90"] <= 1.0
    b_aud = compute_v5_broadcast_audit(g_base, pond_batch=pb_1, body_mode="jelly", act_mode="bitanh", wire_mode="rewire", n_mid=n_mid, audit_ticks=24, backend=run_backend, device=dev)
    assert len(b_aud["nuclei_audit"]["per_nucleus"]) == 4 and b_aud["xcorr_audit"] is not None
    print("  [5] 4-GLU dual-gate + broadcast/nuclei/FiLM audit: PASS", flush=True)

    # 6) Dynamic scaling smoke across scale_mids
    scale_report: dict[int, dict[str, int]] = {}
    for nm_test in scale_mids:
        g_sc = _make_preflight_v5_genomes(n=2, act_mode="bitanh", seed=20261216)
        pb_2 = v5_pond.build_v5_pond_batch([5101, 5102], body_mode=V5_BODY_FISH, total_ticks=24, polarities=[1.0, -1.0], device=dev)
        db_s = develop_v5_batch(g_sc, birth_seeds=[401, 402], n_mid=int(nm_test), body_mode="fish", act_mode="bitanh", wire_mode="rewire", device=dev)
        r_s = run_v5_rollout(db_s, pb_2, total_ticks=24, plastic=True, return_final_state=True, backend=run_backend)
        assert bool(torch.isfinite(r_s["j_life"]).all().item())
        assert bool(torch.isfinite(r_s["final_state"]["W"]).all().item())
        assert bool(torch.isfinite(r_s["final_state"]["e"]).all().item())
        scale_report[int(nm_test)] = {"s_out_min": int(db_s["s_out_min"]), "s_to_m": int(db_s["s_to_m_shortcuts"])}
    print(f"  [6] Dynamic brain scaling n_mid={list(scale_mids)}: PASS", flush=True)

    # 7) Optional CUDA parity, PondWorld-V5 baselines, and gen=0 LIF survival checks
    if check_cuda_parity and dev.type == "cuda" and k_v5 is not None:
        report["cuda_parity"] = verify_v5_cuda_parity(device=dev, n_mid=n_mid, gpu_profile=gpu_profile, verbose=False)
        print(
            f"  [7] 12-arm PyTorch vs CUDA parity: max_pos={report['cuda_parity']['max_pos_diff']:.1e} "
            f"max_rew={report['cuda_parity']['max_rew_diff']:.1e} max_W={report['cuda_parity']['max_W_diff']:.1e} "
            f"max_e={report['cuda_parity']['max_e_diff']:.1e} nb={report['cuda_parity']['max_nb_diff']} "
            f"chunk={report['cuda_parity']['chunk_state_diff']:.1e} PASS",
            flush=True,
        )

    if check_pond_baselines:
        report["pond_baselines"] = v5_pond.verify_v5_pond_baselines(device="cpu")
        print("  [8] PondWorld-V5 3-actuator baselines & anti-cheat: PASS", flush=True)

    if check_lif_gen0_survival:
        lif_res = measure_v5_gen0_lif_survival(
            n_pop=int(lif_survival_pop),
            n_mid=DEFAULT_N_MID,
            body_mode="jelly",
            wire_mode="static",
            eval_ticks=160,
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


run_v5_preflight = preflight_verify_v5


# ---------------------------------------------------------------------------
# Meta4i-v3 Four-Island GA Training Driver (`train_v5_arm` / `evolve_v5_arm`)
# ---------------------------------------------------------------------------

def train_v5_arm(
    *,
    arm: str = "v5_jelly_bitanh_static",
    train_seed: int = 0,
    evo_gens: int = V5_DEFAULT_EVO_GENS,
    n_pop: int = 192,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
    state_out: Path | None = None,
    resume: bool = True,
    log_every: int = 5,
    milestone_gens: tuple[int, ...] = V5_MILESTONE_GENS,
    milestone_dir: Path | str | None = None,
    milestone_cb: Any | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Evolve any of the 12 V5 arms (`412D`, `4-GLU + u_rew`, `G=4` nuclei) via `meta4i_v3`."""
    enforce_pure_fp32()
    arm_key = str(arm).strip().lower()
    sp = parse_v5_arm(arm_key)
    body_name, body_id = normalize_body_mode(sp.body_mode)
    act_name, act_id = normalize_act_mode(sp.act_mode)
    wire_name, wire_id = normalize_wire_mode(sp.wire_mode)
    plast_name, plast_id = normalize_plast_mode(sp.plast_mode)

    dev = torch.device(device)
    low, high = make_wide_v5_bounds(act_mode=act_name)
    block_slices, core_blocks, whole_blocks = get_v5_blocks(plast_name)

    eff_state_out = Path(state_out) if state_out is not None else None
    if (not resume) and eff_state_out is not None and eff_state_out.is_file():
        eff_state_out.unlink()

    eff_ms_dir: Path | None = (
        Path(milestone_dir)
        if milestone_dir is not None
        else (eff_state_out.parent if eff_state_out is not None else None)
    )
    eff_ms_gens = tuple(int(g) for g in milestone_gens if int(g) > 0)
    saved_milestones: dict[int, dict[str, Any]] = {}

    eff_total_ticks = int(total_ticks)
    era_len_equiv = max(1, eff_total_ticks // 3)
    pond_cache: OrderedDict[tuple[tuple[int, ...], int], PondV5Batch] = OrderedDict()

    def _build_pond_stream(
        _gen_i: int,
        seeds: list[int],
        _split: str,
        _era_len: int,
        s_dev: torch.device,
    ) -> PondV5Batch:
        seeds_tup = tuple(int(s) for s in seeds)
        ckey = (seeds_tup, eff_total_ticks)
        if ckey in pond_cache:
            pond_cache.move_to_end(ckey)
            return pond_cache[ckey]
        pols = v5_pond.balanced_polarities(len(seeds_tup))
        pb = v5_pond.build_v5_pond_batch(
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

    def _eval_batch(cand_x: torch.Tensor, pond_dev: PondV5Batch, b_seeds: list[int], _gen_idx: int) -> torch.Tensor:
        return eval_v5_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            pond_batch_dev=pond_dev,
            body_mode=body_id,
            act_mode=act_id,
            wire_mode=wire_id,
            plast_mode=plast_id,
            n_mid=n_mid,
            total_ticks=eff_total_ticks,
            chunk_trials=chunk_trials,
            gpu_profile=gpu_profile,
            backend=backend,
            device=dev,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        rep_c = canonicalize_v5_genome(rep_x)
        db = decode_v5_genomes(rep_c)
        dev_rep = develop_v5_batch(
            rep_c,
            birth_seeds=[42],
            n_mid=n_mid,
            body_mode=body_id,
            act_mode=act_id,
            wire_mode=wire_id,
            plast_mode=plast_id,
            device=torch.device("cpu"),
        )
        dstats = measure_v5_live_diagnostics(dev_rep, pond_batch=None)
        nf = dstats["node_frac"]
        ef = dstats["edge_frac"]
        s2m = dstats["active_s2m_node_counts"]
        mt = dstats["mot_types"]
        gt = dstats["glob_types"]
        b_stds = [round(float(pop_stack[:, sl].std(dim=0).mean().item()), 4) for sl in block_slices]
        glu4_exc_n = round(float(torch.linalg.vector_norm(db["plast_w"][0]).item()), 4)
        glu4_inh_n = round(float(torch.linalg.vector_norm(db["plast_w"][1]).item()), 4)
        glu4_n = round(float(torch.linalg.vector_norm(db["plast_w"]).item()), 4)
        film_n = round(float(torch.linalg.vector_norm(db["W_film"]).item()), 4)
        nuc_mux = [round(float(x), 3) for x in db["nuc_mu"][:, 0].tolist()]
        nuc_qs = [int(x) for x in dev_rep["fg_quotas"][0].tolist()]

        fields: dict[str, Any] = {
            "gamma_d": round(float(db["gamma_d"].item()), 3),
            "lam_pre": round(float(db["lam_pre"].item()), 4),
            "exc_sigma_w0": round(float(db["type_sigma_w0"][V5_TYPE_EXC].item()), 4),
            "exc_lam_u": round(float(db["type_lam_u"][V5_TYPE_EXC].item()), 4),
            "exc_s_W": round(float(db["type_s_W"][V5_TYPE_EXC].item()), 4),
            "exc_b_fe": round(float(db["type_b_fe"][V5_TYPE_EXC].item()), 4),
            "exc_b_fW": round(float(db["type_b_fW"][V5_TYPE_EXC].item()), 4),
            "inh_sigma_w0": round(float(db["type_sigma_w0"][V5_TYPE_INHIB].item()), 4),
            "inh_lam_u": round(float(db["type_lam_u"][V5_TYPE_INHIB].item()), 4),
            "inh_s_W": round(float(db["type_s_W"][V5_TYPE_INHIB].item()), 4),
            "inh_b_fe": round(float(db["type_b_fe"][V5_TYPE_INHIB].item()), 4),
            "inh_b_fW": round(float(db["type_b_fW"][V5_TYPE_INHIB].item()), 4),
            "glu4_norm": glu4_n,
            "glu4_exc_norm": glu4_exc_n,
            "glu4_inhib_norm": glu4_inh_n,
            "film_norm": film_n,
            "block_stds": b_stds,
            "node_frac": nf,
            "edge_frac": ef,
            "mot_types": mt,
            "glob_types": gt,
            "active_s2m_node_counts": s2m,
            "s2m_total_active": dstats["s2m_total_active"],
            "nuc_mu_x": nuc_mux,
            "nuc_quotas": nuc_qs,
        }
        s = (
            f"swE={fields['exc_sigma_w0']:.2g} luE={fields['exc_lam_u']:.2f} "
            f"sWE={fields['exc_s_W']:.2g} bfe={fields['exc_b_fe']:+.1f} bfW={fields['exc_b_fW']:+.1f} "
            f"gN={glu4_n:.2f} fN={film_n:.2f} nf=[{nf[0]:.2f},{nf[1]:.2f}] mt={mt} gt={gt} s2m={s2m[0]}/{s2m[1]}"
        )
        return fields, s

    def _on_milestone(gen_i: int, rep_genome: torch.Tensor, ms_meta: dict[str, Any]) -> None:
        ms_rec: dict[str, Any] = dict(ms_meta)
        rep_can = canonicalize_v5_genome(rep_genome.detach().cpu().clone())
        if eff_ms_dir is not None:
            ms_path = eff_ms_dir / f"{arm_key}_s{int(train_seed)}_m{int(gen_i)}.pt"
            _save_atomic_pt(
                ms_path,
                {
                    "arm": arm_key,
                    "body": body_name,
                    "act": act_name,
                    "wire": wire_name,
                    "plast": plast_name,
                    "genome_dim": V5_DIM,
                    "n_mid": int(n_mid),
                    "total_ticks": eff_total_ticks,
                    "train_seed": int(train_seed),
                    "gen": int(gen_i),
                    "milestone_gen": int(gen_i),
                    "genome": rep_can,
                    "meta": ms_meta,
                },
            )
            ms_rec["ckpt_path"] = str(ms_path)
        saved_milestones[int(gen_i)] = ms_rec
        if milestone_cb is not None:
            milestone_cb(int(gen_i), rep_can, ms_meta)

    world_tag_str = f"pond_v5_{body_name}_T{eff_total_ticks}"
    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_key,
        banner_title=f"V5 {arm_key.upper()} ({body_name} | {act_name} | {wire_name} | {plast_name} | 412D | N_mid={n_mid} | T={eff_total_ticks})",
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
        gene_uniform_prob=V5_GENE_UNIFORM_PROB,
        whole_swap_prob=V5_WHOLE_SWAP_PROB,
        d_idx=None,
        device=dev,
        state_out=eff_state_out,
        log_every=int(log_every),
        milestone_gens=eff_ms_gens,
        milestone_cb=_on_milestone,
        val_dev_seeds=VAL_DEV_SEEDS,
        dynamic_dev_seeds_fn=dynamic_dev_seeds,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        canonicalize_fn=canonicalize_v5_genome,
        build_stream_fn=_build_pond_stream,
        resume_meta={
            "v5_arm": arm_key,
            "body_mode": body_name,
            "act_mode": act_name,
            "wire_mode": wire_name,
            "plast_mode": plast_name,
            "genome_dim": V5_DIM,
            "n_mid": int(n_mid),
            "total_ticks": eff_total_ticks,
        },
    )
    selected = canonicalize_v5_genome(selected)

    dev_sel = develop_v5_batch(
        selected,
        birth_seeds=[42],
        n_mid=n_mid,
        body_mode=body_id,
        act_mode=act_id,
        wire_mode=wire_id,
        plast_mode=plast_id,
        device=torch.device("cpu"),
    )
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

    tlog["v5_arm"] = arm_key
    tlog["body_mode"] = body_name
    tlog["act_mode"] = act_name
    tlog["wire_mode"] = wire_name
    tlog["plast_mode"] = plast_name
    tlog["genome_dim"] = V5_DIM
    tlog["n_mid"] = int(n_mid)
    tlog["total_ticks"] = eff_total_ticks
    tlog["milestone_gens"] = list(eff_ms_gens)
    tlog["milestones"] = saved_milestones
    tlog["selected_dev_stats"] = measure_v5_live_diagnostics(dev_sel, pond_batch=None)
    tlog["glu4_audit"] = compute_v5_glu4_audit(
        selected,
        pond_batch=None,
        body_mode=body_id,
        act_mode=act_id,
        wire_mode=wire_id,
        n_mid=n_mid,
        device="cpu",
    )
    b_aud_cpu = compute_v5_broadcast_audit(
        selected,
        pond_batch=None,
        body_mode=body_id,
        act_mode=act_id,
        wire_mode=wire_id,
        n_mid=n_mid,
        device="cpu",
    )
    tlog["broadcast_audit"] = b_aud_cpu
    tlog["nuclei_audit"] = b_aud_cpu["nuclei_audit"]
    tlog["convergence_audit"] = {
        "final_pop_pmax": gl[-1]["pop_abs_max"] if gl else None,
        "final_block_stds": gl[-1].get("block_stds") if gl else None,
        "tail_elite_slope_per_gen": round(tail_slope, 6),
    }
    return selected, tlog


evolve_v5_arm = train_v5_arm


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Celltype Graph V5 412D Plan-A 12-Arm 4-GLU+Rewire PondWorld-V5 Model & Meta4i-v3 Driver."
    )
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "smoke", "train", "eval", "extra"])
    parser.add_argument("--arm", type=str, default="v5_jelly_bitanh_static", choices=list(ALL_V5_ARMS))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=["auto", "sm89", "4060ti", "4090", "l4", "sm120", "generic"])
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "torch"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=V5_DEFAULT_EVO_GENS)
    parser.add_argument("--n-pop", type=int, default=192)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--n-mid", type=int, default=DEFAULT_N_MID)
    parser.add_argument("--total-ticks", type=int, default=V5_T_TOTAL)
    parser.add_argument("--long-ticks", type=int, default=14400)
    parser.add_argument("--lesion-frac", type=float, default=0.25)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--abl-reps", type=int, default=2)
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--milestone-gens", type=str, default=",".join(str(g) for g in V5_MILESTONE_GENS))
    parser.add_argument("--milestone-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--eval-after", action="store_true", default=False)
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v5_runs"))
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.backend != "torch") else "cpu")
    eff_chunk = int(args.chunk_trials) if int(args.chunk_trials) > 0 else None
    ms_gens = tuple(int(tok.strip()) for tok in str(args.milestone_gens).split(",") if tok.strip())

    if args.mode == "preflight":
        preflight_verify_v5(
            device=device,
            gpu_profile=args.gpu_profile,
            check_cuda_parity=(device.type == "cuda" and args.backend != "torch"),
            n_mid=min(int(args.n_mid), 192),
        )
        print("Celltype Graph V5 preflight passed cleanly.", flush=True)
        return

    if args.mode == "smoke":
        smoke_gens = min(int(args.evo_gens), 2) if int(args.evo_gens) == V5_DEFAULT_EVO_GENS else int(args.evo_gens)
        smoke_pop = min(int(args.n_pop), 16) if int(args.n_pop) == 192 else int(args.n_pop)
        smoke_ticks = min(int(args.total_ticks), 120) if int(args.total_ticks) == V5_T_TOTAL else int(args.total_ticks)
        g_champ, _ = train_v5_arm(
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
            milestone_gens=(),
        )
        ev = evaluate_v5_full(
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
            f"omit_intero={ev['ablations']['omit_intero']['j_life']:+.4f} | "
            f"omit_sens={ev['ablations']['omit_sens']['j_life']:+.4f} | "
            f"node_frac={ev['node_frac']} | mot_types={ev['mot_types']}",
            flush=True,
        )
        return

    runs_dir = Path(args.runs_dir)
    if args.mode == "train":
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = runs_dir / f"{args.arm}_s{args.train_seed}.pt"
        state_p = runs_dir / f"{args.arm}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        ms_dir_p = Path(args.milestone_dir) if args.milestone_dir else runs_dir
        g_champ, tlog = train_v5_arm(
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
            milestone_gens=ms_gens,
            milestone_dir=ms_dir_p,
        )
        sp = parse_v5_arm(args.arm)
        _save_atomic_pt(
            ckpt_p,
            {
                "arm": args.arm,
                "body": sp.body_mode,
                "act": sp.act_mode,
                "wire": sp.wire_mode,
                "plast": sp.plast_mode,
                "genome_dim": V5_DIM,
                "n_mid": int(args.n_mid),
                "total_ticks": int(args.total_ticks),
                "train_seed": int(args.train_seed),
                "genome": g_champ,
                "tlog": tlog,
            },
        )
        print(f"Saved V5 checkpoint to {ckpt_p}", flush=True)
        if args.eval_after:
            ev = evaluate_v5_full(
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
            print(f"Saved V5 eval results to {out_j}", flush=True)
        return

    if args.mode == "eval":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ev = evaluate_v5_full(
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
        print(f"Saved V5 eval results to {out_j} (eval_wall={ev['eval_wall_sec']}s)", flush=True)
        return

    if args.mode == "extra":
        ckpt_p = Path(args.ckpt) if args.ckpt else (runs_dir / f"{args.arm}_s{args.train_seed}.pt")
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)
        arm_use = str(ck.get("arm", args.arm))
        ex = run_v5_extra_exams(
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
        print(f"Saved V5 extra exams to {out_j} (wall={ex['wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
