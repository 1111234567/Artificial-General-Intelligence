"""Unified Celltype Graph V5 + V5.1 + V5.2 (412D Dual-Broadcast 4-GLU + Ring-Rewire) Brain.

Merges the V5 (``pond_v5`` 12-arm jelly/fish), V5.1 (``pond_homeostat``
fish dual-nutrient homeostatic), and V5.2 (``pond_satiety`` fish unimodal satiety)
412D developmental brains into a single orthogonal module parameterized by ``world_id`` and ``op_id``:
- Single 412D genome encoder/decoder (Blocks 0..5), ``canonicalize_v5_genome``,
  4-Gaussian reflected nuclear placement, ``g_cell (8->6->3)``, ``f_wire (10->5->2)``
  and fused CUDA/PyTorch Top-12 wiring + sensory reachability guarantees;
- World-parameterized candidate evaluation (pure scalar ``float32 [B]`` scores)
  and full benchmark + paired causal ablation suites (14 conditions on ``pond_v5``;
  14 conditions + 8 controller baselines on ``pond_homeostat``;
  14 conditions + 9 controller baselines on ``pond_satiety``);
- Operator-parameterized evolution via ``experiments.evo.spec.validate_compatibility``
  and ``experiments.evo.ops.run_op`` (supporting ``meta4i_v3``, ``ga_natural``,
  ``ga_spatial``, ``textbook_ga``, ``shade_speciated``, ``es_nes``).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import importlib
import math
from pathlib import Path
import time
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from experiments.continual_benchmark import stats as cstats
from experiments.evo.brains.base import (
    BrainEntry as _EvoBrainEntry,
    resolve_device_or_auto,
    resolve_pond_batch,
)
from experiments.evo.brains import celltype_v3 as v3_model
from experiments.evo.brains import celltype_v5_kernel as k_v5
from experiments.evo.io_utils import (
    _atomic_write_json,
    _call_with_supported_kwargs,
    _json_sanitize,
    _resolve_repo_root,
)
from experiments.evo.ops import run_op
from experiments.evo.spec import BrainSpec, validate_compatibility
from experiments.evo.worlds import get_world
from experiments.evo.worlds import pond_base as _pond_base


def _try_import_world(mod_name: str) -> Any | None:
    """Import sibling world module, returning `None` if omitted from a trimmed bundle."""
    full_mod = f"experiments.evo.worlds.{mod_name}"
    try:
        return importlib.import_module(full_mod)
    except ModuleNotFoundError as exc:
        if exc.name in (full_mod, mod_name):
            return None
        raise


pond_v5 = _try_import_world("pond_v5")
pond_homeostat = _try_import_world("pond_homeostat")
pond_satiety = _try_import_world("pond_satiety")

REPO_ROOT: Path = _resolve_repo_root()
DATA_DIR: Path = REPO_ROOT / "data" / "evo"

PondV5Batch = getattr(pond_v5, "PondV5Batch", None)
PondV51Batch = getattr(pond_homeostat, "PondV51Batch", None)
PondV52Batch = getattr(pond_satiety, "PondV52Batch", None)
PondBatch = PondV5Batch if PondV5Batch is not None else (PondV51Batch if PondV51Batch is not None else PondV52Batch)
PondWorldV5 = getattr(pond_v5, "PondWorldV5", None)
PondWorldV51 = getattr(pond_homeostat, "PondWorldV51", None)
PondWorldV52 = getattr(pond_satiety, "PondWorldV52", None)
PondWorld = PondWorldV5 if PondWorldV5 is not None else (PondWorldV51 if PondWorldV51 is not None else PondWorldV52)

EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(getattr(pond_v5, "V5_EVAL_WORLD_SEEDS", _pond_base.POND_EVAL_WORLD_SEEDS))
VAL_DEV_SEEDS: tuple[int, ...] = tuple(getattr(pond_v5, "V5_VAL_DEV_SEEDS", _pond_base.POND_VAL_DEV_SEEDS))
V51_EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(getattr(pond_homeostat, "V51_EVAL_WORLD_SEEDS", _pond_base.POND_EVAL_WORLD_SEEDS))
V51_VAL_DEV_SEEDS: tuple[int, ...] = tuple(getattr(pond_homeostat, "V51_VAL_DEV_SEEDS", _pond_base.POND_VAL_DEV_SEEDS))
V52_EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(
    getattr(pond_satiety, "V52_EVAL_WORLD_SEEDS", getattr(pond_satiety, "EVAL_WORLD_SEEDS", _pond_base.POND_EVAL_WORLD_SEEDS))
)
V52_VAL_DEV_SEEDS: tuple[int, ...] = tuple(
    getattr(pond_satiety, "V52_VAL_DEV_SEEDS", getattr(pond_satiety, "VAL_DEV_SEEDS", _pond_base.POND_VAL_DEV_SEEDS))
)


def _balanced_polarities(wid: str, n: int) -> list[int]:
    mod = {"pond_v5": pond_v5, "pond_homeostat": pond_homeostat, "pond_satiety": pond_satiety}.get(wid)
    if mod is not None and hasattr(mod, "balanced_polarities"):
        return list(mod.balanced_polarities(n))
    return list(_pond_base.balanced_polarities(n))
dynamic_dev_seeds = v3_model.dynamic_dev_seeds
enforce_pure_fp32 = k_v5.enforce_pure_fp32

_analyze_seed_pattern = v3_model._analyze_seed_pattern
_eval_v3_wire_single = v3_model._eval_v3_wire_single
_compact_traj_dict = v3_model._compact_traj_dict
_save_atomic_pt = v3_model._save_atomic_pt
_ECO_SCALAR_KEYS = v3_model._ECO_SCALAR_KEYS

# ---------------------------------------------------------------------------
# Locked 412D V5/V5.1 Architecture Constants & Arm Specifications
# ---------------------------------------------------------------------------

V5_DIM: int = 412
V5_K_IN: int = 12
V5_K_CAND: int = 32
V5_P_SENS: int = 20
V5_A_PORTS: int = 4
V5_G_GLOB: int = 4
V5_N_OUT: int = 8
V5_N_NUCLEI: int = 4
V5_NUC_DIM: int = 5
V5_N_TYPES: int = 2
V5_NODE_PARAM_DIM: int = 5
V5_NODE_DYN_DIM: int = 4
V5_CELL_IN_DIM: int = 8
V5_CELL_HID_DIM: int = 6
V5_Z_DIM: int = 3
V5_GLU_IN_DIM: int = 8
V5_GLU_HID: int = 4
V5_GLU_DIM: int = 105

DEFAULT_N_MID: int = 768
V5_DEFAULT_EVO_GENS: int = 2560
V51_DEFAULT_EVO_GENS: int = 5120
V52_DEFAULT_EVO_GENS: int = 5120
V5_T_TOTAL: int = int(getattr(pond_v5, "V5_T_TOTAL", _pond_base.POND_T_TOTAL))
V51_T_TOTAL: int = int(getattr(pond_homeostat, "V51_T_TOTAL", _pond_base.POND_T_TOTAL))
V52_T_TOTAL: int = int(getattr(pond_satiety, "V52_T_TOTAL", _pond_base.POND_T_TOTAL))
V5_SEASON_LEN: int = int(getattr(pond_v5, "V5_SEASON_LEN", _pond_base.POND_SEASON_LEN))
V5_FOG_PERIOD: int = int(getattr(pond_v5, "V5_FOG_PERIOD", _pond_base.POND_FOG_PERIOD))
V5_MILESTONE_GENS: tuple[int, ...] = (640, 1280, 1920, 2560)
V51_MILESTONE_GENS: tuple[int, ...] = (640, 1280, 2560, 3840, 5120)
V52_MILESTONE_GENS: tuple[int, ...] = (640, 1280, 2560, 3840, 5120)
V5_REWIRE_SURVIVAL_WINDOW: int = 200

V5_TYPE_EXC: int = 0
V5_TYPE_INHIB: int = 1
V5_TYPE_NAMES: tuple[str, ...] = ("Exc", "Inhib")

V5_BODY_JELLY: int = int(getattr(pond_v5, "V5_BODY_JELLY", _pond_base.POND_BODY_JELLY))
V5_BODY_FISH: int = int(getattr(pond_v5, "V5_BODY_FISH", _pond_base.POND_BODY_FISH))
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

V5_CELL_MLP_DIM: int = V5_CELL_HID_DIM * V5_CELL_IN_DIM + V5_CELL_HID_DIM + V5_Z_DIM * V5_CELL_HID_DIM + V5_Z_DIM
V5_W_NODE_DIM: int = V5_NODE_DYN_DIM * V5_Z_DIM
V5_W_FILM_DIM: int = V5_GLU_HID * V5_Z_DIM
V5_W_TYPE_DIM: int = V5_Z_DIM + 1

V5_WIRE_IN_DIM: int = 2 * V5_Z_DIM + 4
V5_WIRE_HID_DIM: int = 5
V5_WIRE_OUT_DIM: int = 2
V5_WIRE_DIM: int = V5_WIRE_HID_DIM * V5_WIRE_IN_DIM + V5_WIRE_HID_DIM + V5_WIRE_OUT_DIM * V5_WIRE_HID_DIM + V5_WIRE_OUT_DIM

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

assert OFF_GLU_INHIB + V5_GLU_DIM == V5_DIM == 412

V5_BLOCKS: tuple[slice, ...] = (
    slice(0, 12),
    slice(12, 32),
    slice(32, 135),
    slice(135, 202),
    slice(202, 307),
    slice(307, 412),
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
V51_ABLATIONS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "shuf_intero",
    "omit_intero",
    "omit_ctx",
    "omit_body",
    "zero_glob",
    "zero_semi",
    "no_rewire",
    "ablate_inhib",
    "omit_sens",
    "euclid_topo",
    "zero_h_mid",
)
V52_ABLATIONS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "shuf_intero",
    "omit_intero",
    "omit_satiety",
    "omit_body",
    "zero_glob",
    "zero_semi",
    "no_rewire",
    "ablate_inhib",
    "omit_sens",
    "euclid_topo",
    "zero_h_mid",
)


class V5ArmSpec(NamedTuple):
    """Canonical specification for a V5 (`pond_v5`), V5.1 (`pond_homeostat`), or V5.2 (`pond_satiety`) arm."""

    body_mode: str
    act_mode: str
    wire_mode: str
    plast_mode: str = "glu4"
    world_id: str = "pond_v5"
    op_id: str = "meta4i_v3"
    arm: str = ""

    @property
    def rewire_mode(self) -> bool:
        return self.wire_mode == "rewire"

    @property
    def body_name(self) -> str:
        return self.body_mode

    @property
    def act_name(self) -> str:
        return self.act_mode

    @property
    def wire_name(self) -> str:
        return self.wire_mode

    @property
    def plast_name(self) -> str:
        return self.plast_mode

    @property
    def act_id(self) -> int:
        return ACT_MODE_MAP[self.act_mode]

    @property
    def body_id(self) -> int:
        return BODY_MODE_MAP[self.body_mode]

    @property
    def wire_id(self) -> int:
        return WIRE_MODE_MAP[self.wire_mode]

    @property
    def plastic(self) -> bool:
        return True


V51ArmSpec = V5ArmSpec
V52ArmSpec = V5ArmSpec

V5_ARM_SPECS: dict[str, V5ArmSpec] = {
    f"v5_{bm}_{am}_{wm}": V5ArmSpec(bm, am, wm, "glu4", "pond_v5", "meta4i_v3", f"v5_{bm}_{am}_{wm}")
    for bm in BODY_MODE_NAMES
    for am in ACT_MODE_NAMES
    for wm in WIRE_MODE_NAMES
}
V51_ARM_SPECS: dict[str, V5ArmSpec] = {
    "v51_fish_postanh_rewire": V5ArmSpec("fish", "postanh", "rewire", "glu4", "pond_homeostat", "ga_natural", "v51_fish_postanh_rewire"),
    "v51_fish_lif_rewire": V5ArmSpec("fish", "lif", "rewire", "glu4", "pond_homeostat", "ga_natural", "v51_fish_lif_rewire"),
}
V52_ARM_SPECS: dict[str, V5ArmSpec] = {
    "v52_fish_postanh_rewire": V5ArmSpec("fish", "postanh", "rewire", "glu4", "pond_satiety", "ga_spatial", "v52_fish_postanh_rewire"),
    "v52_fish_lif_rewire": V5ArmSpec("fish", "lif", "rewire", "glu4", "pond_satiety", "ga_spatial", "v52_fish_lif_rewire"),
}
COMBINED_ARM_SPECS: dict[str, V5ArmSpec] = {**V5_ARM_SPECS, **V51_ARM_SPECS, **V52_ARM_SPECS}

ALL_V5_ARMS: tuple[str, ...] = tuple(V5_ARM_SPECS.keys())
ALL_V51_ARMS: tuple[str, ...] = tuple(V51_ARM_SPECS.keys())
ALL_V52_ARMS: tuple[str, ...] = tuple(V52_ARM_SPECS.keys())
V5_JELLY_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.body_mode == "jelly")
V5_FISH_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.body_mode == "fish")
V5_STATIC_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.wire_mode == "static")
V5_REWIRE_ARMS: tuple[str, ...] = tuple(a for a, sp in V5_ARM_SPECS.items() if sp.wire_mode == "rewire")

_V5_SEED_CACHE: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V5_SEED_CACHE: int = 512
_V5_DEV_TPL_CACHE: OrderedDict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V5_DEV_TPL_CACHE: int = 512
_V5_WALL_COORDS_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_V5_BG_LATTICE_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_V5_WIRE_RESAMPLE_KEYS: tuple[str, ...] = (
    "gamma_d", "nuc_mu", "nuc_sigma", "nuc_w_mix_raw", "nuc_w_mix",
    "W1_cell", "b1_cell", "W2_cell", "b2_cell", "w_type", "b_type",
    "W1_wire", "b1_wire", "W2_a", "W2_mu", "b2_wire",
)

# ---------------------------------------------------------------------------
# Arm, World & Mode Normalization Helpers
# ---------------------------------------------------------------------------


def parse_v5_arm(name: str) -> V5ArmSpec:
    """Parse canonical V5 (`v5_*`), V5.1 (`v51_*`), or V5.2 (`v52_*`) arm name into `V5ArmSpec`."""
    key = str(name).strip().lower()
    if key not in COMBINED_ARM_SPECS:
        raise ValueError(f"Unknown V5/V5.1/V5.2 arm {name!r}; expected one of {tuple(COMBINED_ARM_SPECS.keys())}")
    return COMBINED_ARM_SPECS[key]


def parse_v51_arm(name: str) -> V5ArmSpec:
    """Parse V5.1 arm (accepts canonical `v51_fish_{postanh,lif}_rewire` or any V5 arm)."""
    key = str(name).strip().lower()
    if key in V51_ARM_SPECS:
        return V51_ARM_SPECS[key]
    if key in V5_ARM_SPECS:
        sp = V5_ARM_SPECS[key]
        return V5ArmSpec(sp.body_mode, sp.act_mode, sp.wire_mode, sp.plast_mode, "pond_homeostat", "ga_natural", key)
    raise ValueError(f"Unknown V5.1 arm {name!r}; expected one of {ALL_V51_ARMS}")


def parse_v52_arm(name: str) -> V5ArmSpec:
    """Parse V5.2 arm (accepts canonical `v52_fish_{postanh,lif}_rewire` or any V5 arm)."""
    key = str(name).strip().lower()
    if key in V52_ARM_SPECS:
        return V52_ARM_SPECS[key]
    if key in V5_ARM_SPECS:
        sp = V5_ARM_SPECS[key]
        return V5ArmSpec(sp.body_mode, sp.act_mode, sp.wire_mode, sp.plast_mode, "pond_satiety", "ga_spatial", key)
    raise ValueError(f"Unknown V5.2 arm {name!r}; expected one of {ALL_V52_ARMS}")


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


def infer_v5_world_id(pond_batch: Any = None, world_id: str | None = None, *, world: Any = None) -> str:
    """Resolve canonical world ID (`'pond_v5'`, `'pond_homeostat'`, or `'pond_satiety'`) from inputs."""
    if world_id is not None and str(world_id).strip():
        return str(world_id).strip()
    if world is not None:
        w_wid = getattr(world, "world_id", None)
        if w_wid is not None and str(w_wid).strip():
            return str(w_wid).strip()
        if hasattr(world, "s") and not hasattr(world, "s1"):
            return "pond_satiety"
        if hasattr(world, "init_cx") and not hasattr(world, "phi_fog"):
            return "pond_homeostat"
        if hasattr(world, "phi_fog"):
            return "pond_v5"
    if pond_batch is not None:
        b_wid = getattr(pond_batch, "world_id", None)
        if b_wid is not None and str(b_wid).strip():
            return str(b_wid).strip()
        if PondV52Batch is not None and isinstance(pond_batch, PondV52Batch):
            return "pond_satiety"
        if (PondV51Batch is not None and isinstance(pond_batch, PondV51Batch)) or not hasattr(pond_batch, "phi_fog"):
            return "pond_homeostat"
        return "pond_v5"
    return "pond_v5"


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
    """Sort 4 Gaussian nuclei in Block 1 `[12:32]` by `mu_x` and apply matching perm to `W1_cell[:, 3:7]`."""
    if int(raw_g.shape[-1]) != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(raw_g.shape)}")
    orig_shape = raw_g.shape
    g = raw_g.reshape(-1, V5_DIM).clone()
    b_size = int(g.shape[0])

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, V5_N_NUCLEI, V5_NUC_DIM)
    order = torch.argsort(nucs[:, :, 0], dim=1, stable=True)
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
    """Neutral canonical 412D genome with symmetric `type5[Exc/Inhib]` and 4 spaced nuclei."""
    act_name, _ = normalize_act_mode(act_mode)
    g = torch.zeros((V5_DIM,), dtype=torch.float32)

    g[0] = 0.0
    g[1] = _logit(0.35)

    sw0_init = 1.2 if act_name == "lif" else 0.45
    lam_u_logit_init = -0.5 if act_name == "lif" else 0.0
    base5 = torch.tensor(
        [math.log(sw0_init), lam_u_logit_init, 0.0, 2.0, 3.5],
        dtype=torch.float32,
    )
    g[2:7] = base5
    g[7:12] = base5

    for k, x_frac in enumerate((0.15, 0.38, 0.62, 0.85)):
        off = OFF_NUC + k * V5_NUC_DIM
        g[off + 0] = _logit(x_frac)
        g[off + 1] = 0.0
        g[off + 2] = 0.0
        g[off + 3] = math.log(0.20)
        g[off + 4] = 0.0

    g[OFF_BTYPE] = -0.8

    for glu_off in (OFF_GLU_EXC, OFF_GLU_INHIB):
        g[glu_off + GLU_OFF_BI + 0] = -1.5
        g[glu_off + GLU_OFF_BI + 1] = -3.5
        g[glu_off + GLU_OFF_BREW] = -3.0

    return canonicalize_v5_genome(g)


def make_v5_zero_degenerate_genome(base_g: torch.Tensor | None = None) -> torch.Tensor:
    """Build exact zero-degenerate 412D genome (Euclidean 12-NN, `e===0`, zero rewiring, quiet `W`)."""
    if base_g is None:
        g = init_v5_genome()
    else:
        g = base_g.to(dtype=torch.float32).clone()
        if int(g.numel()) != V5_DIM:
            raise ValueError(f"Expected 412D V5 genome, got shape {tuple(g.shape)}")
        g = g.reshape(V5_DIM)

    g[0] = 0.0
    g[5] = 15.0
    g[6] = 15.0
    g[10] = 15.0
    g[11] = 15.0

    w2_start = OFF_CELL + V5_CELL_HID_DIM * V5_CELL_IN_DIM + V5_CELL_HID_DIM
    g[w2_start:OFF_BTYPE] = 0.0
    g[OFF_BTYPE] = -1.0
    g[OFF_WIRE + 55 : OFF_GLU_EXC] = 0.0

    for glu_off in (OFF_GLU_EXC, OFF_GLU_INHIB):
        g[glu_off + GLU_OFF_WF : glu_off + GLU_OFF_BI] = 0.0
        g[glu_off + GLU_OFF_BI : glu_off + GLU_OFF_WH] = -15.0
        g[glu_off + GLU_OFF_WH : glu_off + GLU_OFF_BREW] = 0.0
        g[glu_off + GLU_OFF_BREW] = -15.0

    return g


make_zero_degen_v5_genome = make_v5_zero_degenerate_genome


def make_wide_v5_bounds(act_mode: str | int = "bitanh") -> tuple[torch.Tensor, torch.Tensor]:
    """Wide multi-scale `gen = 0` LHS scatter bounds for unified 412D genomes."""
    act_name, _ = normalize_act_mode(act_mode)
    low = torch.zeros((V5_DIM,), dtype=torch.float32)
    high = torch.zeros((V5_DIM,), dtype=torch.float32)

    low[0], high[0] = -1.0, 1.5
    low[1], high[1] = -2.5, 2.5
    if act_name == "lif":
        p5_lo = torch.tensor([-1.2, -2.5, -1.0, -2.0, 0.0], dtype=torch.float32)
        p5_hi = torch.tensor([0.8, 1.5, 2.0, 5.0, 7.0], dtype=torch.float32)
    else:
        p5_lo = torch.tensor([-2.2, -3.0, -2.0, -2.0, 0.0], dtype=torch.float32)
        p5_hi = torch.tensor([0.2, 3.0, 1.5, 5.0, 7.0], dtype=torch.float32)
    low[2:7], high[2:7] = p5_lo, p5_hi
    low[7:12], high[7:12] = p5_lo, p5_hi

    for k, x_center in enumerate((0.15, 0.38, 0.62, 0.85)):
        off = OFF_NUC + k * V5_NUC_DIM
        cx_logit = _logit(x_center)
        low[off + 0], high[off + 0] = cx_logit - 0.6, cx_logit + 0.6
        low[off + 1], high[off + 1] = -1.5, 1.5
        low[off + 2], high[off + 2] = -1.5, 1.5
        low[off + 3], high[off + 3] = -2.4, -0.6
        low[off + 4], high[off + 4] = -2.0, 1.5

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

    bw = OFF_WIRE
    low[bw : bw + 50], high[bw : bw + 50] = -1.2, 1.2
    low[bw + 50 : bw + 55], high[bw + 50 : bw + 55] = -0.6, 0.6
    low[bw + 55 : bw + 60], high[bw + 55 : bw + 60] = -0.6, 0.6
    low[bw + 60 : bw + 65], high[bw + 60 : bw + 65] = -0.3, 0.3
    low[bw + 65 : bw + 67], high[bw + 65 : bw + 67] = -0.15, 0.15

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
    """Decode unconstrained 412D genome `(..., 412)` into physical, developmental, nuclei & 4-GLU tensors."""
    if int(raw_g.shape[-1]) != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    gamma_d = torch.exp(g[:, 0].clamp(-12.0, 12.0))
    lam_pre = torch.sigmoid(g[:, 1])

    type_raw5 = g[:, 2:12].reshape(b_size, V5_N_TYPES, V5_NODE_PARAM_DIM)
    type_sigma_w0 = torch.exp(type_raw5[:, :, 0].clamp(-12.0, 12.0))
    type_lam_u_logit = type_raw5[:, :, 1].clamp(-15.0, 15.0)
    type_lam_u = torch.sigmoid(type_lam_u_logit)
    type_s_W = torch.exp(type_raw5[:, :, 2].clamp(-12.0, 12.0))
    type_b_fe = type_raw5[:, :, 3].clamp(-15.0, 15.0)
    type_b_fW = type_raw5[:, :, 4].clamp(-15.0, 15.0)

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, V5_N_NUCLEI, V5_NUC_DIM)
    nuc_mu = 0.02 + 0.96 * torch.sigmoid(nucs[:, :, 0:3])
    nuc_sigma = torch.exp(nucs[:, :, 3].clamp(-12.0, 12.0))
    nuc_w_mix_raw = nucs[:, :, 4]
    nuc_w_mix = torch.exp(nuc_w_mix_raw.clamp(-12.0, 12.0))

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
    w_type = g[:, OFF_WTYPE:OFF_BTYPE]
    b_type = g[:, OFF_BTYPE]

    bw = OFF_WIRE
    W1_wire = g[:, bw : bw + 50].reshape(b_size, V5_WIRE_HID_DIM, V5_WIRE_IN_DIM)
    b1_wire = g[:, bw + 50 : bw + 55]
    W2_a = g[:, bw + 55 : bw + 60]
    W2_mu = g[:, bw + 60 : bw + 65]
    b2_wire = g[:, bw + 65 : bw + 67]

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
        "gamma_d": gamma_d, "lam_pre": lam_pre, "type_raw5": type_raw5,
        "type_sigma_w0": type_sigma_w0, "type_lam_u_logit": type_lam_u_logit,
        "type_lam_u": type_lam_u, "type_s_W": type_s_W, "type_b_fe": type_b_fe, "type_b_fW": type_b_fW,
        "nuc_raw": nucs, "nuc_mu": nuc_mu, "nuc_sigma": nuc_sigma, "nuc_w_mix_raw": nuc_w_mix_raw, "nuc_w_mix": nuc_w_mix,
        "W1_cell": W1_cell, "b1_cell": b1_cell, "W2_cell": W2_cell, "b2_cell": b2_cell,
        "W_node": W_node, "W_film": W_film, "w_type": w_type, "b_type": b_type,
        "W1_wire": W1_wire, "b1_wire": b1_wire, "W2_a": W2_a, "W2_mu": W2_mu, "b2_wire": b2_wire,
        "plast_w": plast_w, "W_a": W_a, "b_a": b_a, "W_b": W_b, "b_b": b_b,
        "W_f": W_f, "W_i": W_i, "b_i": b_i, "W_h": W_h, "b_h": b_h, "w_rew": w_rew, "b_rew": b_rew,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


decode_v5_genome = decode_v5_genomes


# ---------------------------------------------------------------------------
# Spatial Geometry, Gaussian Nuclei, Deterministic Warp-32 Reduction & Development
# ---------------------------------------------------------------------------


def _det_mid_warp_tree_sum(x: torch.Tensor) -> torch.Tensor:
    """Two-level deterministic warp-32 tree reduction over `j < N_mid` matching CUDA bit-for-bit."""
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
    w = w[:, :, 0, :]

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
    idx = torch.arange(V5_P_SENS, dtype=torch.float32, device=device)
    iy = (idx % 4.0 + 0.5) / 4.0
    iz = (torch.floor(idx / 4.0) + 0.5) / 5.0
    ix = torch.zeros_like(iy)
    return torch.stack([ix, iy, iz], dim=-1).contiguous()


def v5_output_coords(device: torch.device | str = "cpu") -> torch.Tensor:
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
    nm = int(n_mid)
    if nm < V5_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V5_K_CAND={V5_K_CAND}")
    target_bg = max(1, int(round(nm * 0.28)))
    ax_n = max(1, int(round(target_bg ** (1.0 / 3.0))))
    while ax_n > 1 and (ax_n ** 3) > nm:
        ax_n -= 1
    n_bg = ax_n ** 3
    return ax_n, n_bg, nm - n_bg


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
    u = (p_raw - 0.02) / 0.96
    u_ref = 1.0 - torch.abs(torch.remainder(u, 2.0) - 1.0)
    return (0.02 + 0.96 * u_ref).clamp(0.02, 0.98)


def _get_or_build_v5_seed_tpl(sk: int, n_mid: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    sk: int, n_mid: int, device: torch.device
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
    nuc_mu: torch.Tensor,
    nuc_sigma: torch.Tensor,
    nuc_w_mix_raw: torch.Tensor,
    eps_fg: torch.Tensor,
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
    pos_src = torch.cat([pos_s, pos_mid, pos_out], dim=1).contiguous()

    d_ng = pos_src[:, :, None, :] - dec["nuc_mu"][:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (dec["nuc_sigma"] * dec["nuc_sigma"]).clamp_min(1e-24)[:, None, :]
    w_tilde = dec["nuc_w_mix"][:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    pi_nuc_all = (w_tilde / (1.0 + w_tilde.sum(dim=-1, keepdim=True))).contiguous()

    pi_nuc4 = pi_nuc_all[:, V5_P_SENS:, :].contiguous()
    inv_pi_sum = _det_mid_warp_tree_sum(pi_nuc4[:, :n_mid, :]).clamp_min(1e-6).reciprocal().contiguous()

    c_in = torch.cat([2.0 * pos_src - 1.0, pi_nuc_all, xi_node[:, :, None]], dim=-1).contiguous()
    h_cell = torch.tanh(torch.bmm(c_in, dec["W1_cell"].transpose(1, 2)) + dec["b1_cell"][:, None, :])
    z_cell = torch.tanh(torch.bmm(h_cell, dec["W2_cell"].transpose(1, 2)) + dec["b2_cell"][:, None, :]).contiguous()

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

    if use_cuda_dev and device.type == "cuda" and n_src <= int(k_v5.DEV_WIRE_MAX_N_SRC):
        nb_pk, cand32_pk, mu_syn = k_v5.run_v5_develop_wire_cuda(
            pos_src, z_cell, dec["gamma_d"],
            dec["W1_wire"], dec["b1_wire"], dec["W2_a"], dec["W2_mu"], dec["b2_wire"],
            edge_kind_src=edge_kind_src, n_mid=n_mid, k_cand=V5_K_CAND, k_in=V5_K_IN,
            euclid_topo=euclid_topo, zero_birth_mu=zero_birth_mu,
        )
        nb_src = (nb_pk & 0xFFF).to(torch.int32)
    else:
        nb_pk_chunks: list[torch.Tensor] = []
        cand_pk_chunks: list[torch.Tensor] = []
        mu_chunks: list[torch.Tensor] = []
        ti_ar = torch.arange(n_tis, dtype=torch.long, device=device)
        rank_bias = torch.arange(V5_K_CAND, dtype=torch.float32, device=device) * (1e-5 / float(V5_K_CAND))

        for cs in range(0, b_size, chunk_b):
            ce = min(b_size, cs + chunk_b)
            c_sz = ce - cs
            pos_c = pos_src[cs:ce]
            pos_tis_c = pos_c[:, V5_P_SENS:, :]
            c_ar = torch.arange(c_sz, dtype=torch.long, device=device)[:, None, None]

            d_raw = pos_tis_c[:, :, None, :] - pos_c[:, None, :, :]
            d2_mat = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
            d2_mat[:, ti_ar, V5_P_SENS + ti_ar] = float("inf")
            d2_mat[:, n_mid:, :V5_P_SENS] = float("inf")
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
                nb_pk_c = (nb_kind_c.bitwise_left_shift(18) | sel_local.to(torch.int32).bitwise_left_shift(12) | nb_src_c).to(torch.int32)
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
                dec["W1_wire"][cs:ce], dec["b1_wire"][cs:ce],
                dec["W2_a"][cs:ce], dec["W2_mu"][cs:ce], dec["b2_wire"][cs:ce],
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
            nb_pk_c = (nb_kind_c.bitwise_left_shift(18) | sel_local.to(torch.int32).bitwise_left_shift(12) | nb_src_c).to(torch.int32)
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

    s_out_cnt = _compute_s_out_counts_fast(nb_src[:, :n_mid, :])
    s_out_min_b = s_out_cnt.amin(dim=-1)
    s2m_cnt_t = (nb_src[:, n_mid:, :] < V5_P_SENS).sum().reshape(1).to(torch.int32)

    return {
        "pos_src": pos_src, "z_cell": z_cell, "pi_nuc_all": pi_nuc_all, "pi_nuc4": pi_nuc4,
        "inv_pi_sum": inv_pi_sum, "fg_quotas": fg_quotas, "node_type": node_type,
        "edge_kind_src": edge_kind_src, "nb_pk": nb_pk, "cand32_pk": cand32_pk,
        "mu_syn": mu_syn, "s_out_min_b": s_out_min_b, "s2m_cnt_t": s2m_cnt_t,
    }


def _finalize_v5_core_from_wire(
    *,
    dec: dict[str, torch.Tensor],
    seeds: list[int],
    probe: dict[str, torch.Tensor],
    n_mid: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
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
    sigma_w0_tis = torch.gather(dec["type_sigma_w0"], 1, nt_long).contiguous()

    base4_tis = torch.gather(
        dec["type_raw5"][:, :, 1:5],
        1,
        nt_long[:, :, None].expand(b_size, n_tis, V5_NODE_DYN_DIM),
    )
    raw4_tis = base4_tis + torch.bmm(z_tis, dec["W_node"].transpose(1, 2))

    n_dyn4 = torch.stack(
        [
            torch.sigmoid(raw4_tis[..., 0].clamp(-15.0, 15.0)),
            torch.exp(raw4_tis[..., 1].clamp(-12.0, 12.0)),
            raw4_tis[..., 2].clamp(-15.0, 15.0),
            raw4_tis[..., 3].clamp(-15.0, 15.0),
        ],
        dim=-1,
    ).contiguous()

    n_film4 = torch.bmm(z_tis, dec["W_film"].transpose(1, 2)).contiguous()

    uniq_seeds, local_idx, is_identity, is_cyclic = _analyze_seed_pattern(seeds)
    tpls = [_get_or_build_v5_dev_tpl_on_device(sk, n_mid, device) for sk in uniq_seeds]
    eps_u = torch.stack([t[2] for t in tpls], dim=0)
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
    w0 = torch.tanh(w_pre.abs()).contiguous()

    return {
        "pos_src": probe["pos_src"], "z_cell": z_cell, "pi_nuc_all": probe["pi_nuc_all"],
        "pi_nuc4": probe["pi_nuc4"], "inv_pi_sum": probe["inv_pi_sum"], "fg_quotas": probe["fg_quotas"],
        "cell_type_mid": cell_type_mid, "cell_type_mot": cell_type_mot, "cell_type_glob": cell_type_glob,
        "cell_type_src": edge_kind_src, "node_type": node_type, "nb_pk": probe["nb_pk"],
        "cand32_pk": probe["cand32_pk"], "W0": w0, "n_dyn4": n_dyn4, "n_film4": n_film4,
        "sigma_w0": sigma_w0_tis, "s_out_min_b": probe["s_out_min_b"],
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
    zero3_t = torch.zeros((3,), dtype=torch.float32)
    one_t = torch.ones((1,), dtype=torch.float32)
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
            d2_all = (d_vec_all[:, 0] ** 2 + d_vec_all[:, 1] ** 2) + d_vec_all[:, 2] ** 2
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

            matches = np.where(cand_src_np[j_pick] == s_id)[0]
            if len(matches) > 0:
                c_slot = int(matches[0])
            else:
                c_slot = int((int(nb_pk_cpu[j_pick, slot].item()) >> 12) & 0x1F)
                cand_src_np[j_pick, c_slot] = s_id
                cand_cpu[j_pick, c_slot] = int(s_id)
            nb_pk_cpu[j_pick, slot] = (c_slot << 12) | int(s_id)

            sig_j = float(sig_m[j_pick].item())
            eps_val = float(eps_m[j_pick, slot].item())
            if zero_birth_mu:
                w0_cpu[j_pick, slot] = math.tanh(abs(sig_j * eps_val))
            else:
                assert z_all is not None
                dv = pos_mid[j_pick] - pos_s_cpu[s_id]
                d2 = float((dv[0] ** 2 + dv[1] ** 2 + dv[2] ** 2).item())
                u_ij = dv / math.sqrt(max(d2, 1e-12)) if d2 > 1e-12 else zero3_t
                e_1 = torch.cat([z_all[m, s_id], z_all[m, V5_P_SENS + j_pick], u_ij, one_t], dim=-1)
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
            w1_all.index_select(0, m_idx_t), b1_all.index_select(0, m_idx_t),
            w2a_all.index_select(0, m_idx_t), w2m_all.index_select(0, m_idx_t), b2_all.index_select(0, m_idx_t),
        )
        for m, j_pick, slot, sig_j, eps_val, mu_val in zip(
            pending_m, pending_j, pending_slot, pending_sig, pending_eps, dmu_bat.squeeze(1).tolist()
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
    """Develop a batch of unified 412D genomes into strict-Dale tissue buffers."""
    enforce_pure_fp32()
    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes
    b_size = int(g_in.shape[0])
    if int(g_in.shape[-1]) != V5_DIM:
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
        raise ValueError(f"Invalid V5 allowed_types={allowed_types!r}")

    g_can = canonicalize_v5_genome(g_in.to(device=dev, dtype=torch.float32))
    dec = decode_v5_genomes(g_can)
    nm = int(n_mid)
    if nm < V5_K_CAND:
        raise ValueError(f"n_mid={nm} must be >= V5_K_CAND={V5_K_CAND}")
    n_tis = nm + V5_N_OUT
    n_src = V5_P_SENS + n_tis

    probe0 = _probe_v5_wire_only(
        dec=dec, seeds=seeds_l, n_mid=nm, allowed_types=allow_tup,
        euclid_topo=bool(euclid_topo), zero_birth_mu=bool(zero_birth_mu),
        device=dev, use_cuda_dev=bool(use_cuda_dev),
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
            "pos_src", "z_cell", "pi_nuc_all", "pi_nuc4", "inv_pi_sum", "fg_quotas",
            "node_type", "edge_kind_src", "nb_pk", "cand32_pk", "mu_syn", "s_out_min_b",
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
                dec=sub_dec, seeds=sub_seeds, n_mid=nm, allowed_types=allow_tup,
                euclid_topo=bool(euclid_topo), zero_birth_mu=bool(zero_birth_mu),
                device=dev, use_cuda_dev=bool(use_cuda_dev),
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
                    resample_steps = max(resample_steps, win_att)
                    acc_src.append(base_off + win_off)
                    acc_dst.append(orig_b)
                    s_mins_cur[orig_b] = int(sub_mins[base_off + win_off])
                    final_seeds[orig_b] = seeds_l[orig_b] + win_att * 1_000_003
                else:
                    still_bad.append(orig_b)
                    if is_last_batch:
                        win_att = max_attempts - 1
                        resample_steps = max(resample_steps, win_att)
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

    core = _finalize_v5_core_from_wire(dec=dec, seeds=final_seeds, probe=probe0, n_mid=nm, device=dev)

    fallback_cnt = len(bad_idxs)
    if bad_idxs:
        repaired_mins = _repair_missing_sensory_edges_v5_batch(
            bad_idxs=bad_idxs, final_seeds=final_seeds, core=core, dec=dec,
            n_mid=nm, zero_birth_mu=bool(zero_birth_mu),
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
        "b_size": b_size, "port_dim": V5_P_SENS, "n_mid": nm,
        "a_ports": V5_A_PORTS, "g_glob": V5_G_GLOB, "n_out": V5_N_OUT,
        "n_tis": n_tis, "n_src": n_src, "k_in": V5_K_IN, "k_cand": V5_K_CAND,
        "body_mode_name": body_name, "body_mode": body_id,
        "act_mode_name": act_name, "act_mode": act_id,
        "wire_mode_name": wire_name, "wire_mode": wire_id,
        "rewire_mode": (wire_id == V5_WIRE_REWIRE),
        "plast_mode_name": plast_name, "plast_mode": plast_id,
        "allowed_types": allow_tup,
        "pos_src": core["pos_src"], "z_cell": core["z_cell"],
        "pi_nuc_all": core["pi_nuc_all"], "pi_nuc4": core["pi_nuc4"],
        "inv_pi_sum": core["inv_pi_sum"], "fg_quotas": core["fg_quotas"],
        "nuc_mu": dec["nuc_mu"], "nuc_sigma": dec["nuc_sigma"],
        "cell_type_mid": core["cell_type_mid"], "cell_type_mot": core["cell_type_mot"],
        "cell_type_glob": core["cell_type_glob"], "cell_type_src": core["cell_type_src"],
        "node_type": core["node_type"], "nb_pk": core["nb_pk"], "cand32_pk": core["cand32_pk"],
        "W0": core["W0"], "n_dyn4": n_dyn4, "n_film4": n_film4,
        "plast_w": plast_w, "g_lam_pre": g_lam_pre, "sigma_w0": core["sigma_w0"],
        "lam_u": n_dyn4[..., 0], "s_W": n_dyn4[..., 1],
        "b_fe": n_dyn4[..., 2], "b_fW": n_dyn4[..., 3], "lam_pre": g_lam_pre,
        "s_to_m_shortcuts": s_to_m_shortcuts, "s_out_min": s_out_min,
        "s_out_min_b": core["s_out_min_b"],
        "s_out_resample_steps": resample_steps, "s_out_fallback_cnt": fallback_cnt,
    }


def permute_v5_dev_bufs(
    dev_bufs: dict[str, Any],
    tau_s: torch.Tensor | Sequence[int],
    tau_m: torch.Tensor | Sequence[int],
) -> dict[str, Any]:
    """Permute brain sensory ports (`tau_s`) and motor ports (`tau_m`) leaving middle + global neurons fixed."""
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
        out["cand32_pk"] = ((c_old & (~0xFFF)) | src_map[(c_old & 0xFFF).to(torch.long)])[:, tis_gather, :].contiguous()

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


# ---------------------------------------------------------------------------
# 4-GLU Analytic / Gate Helpers & Unified World-Parameterized Rollout Dispatcher
# ---------------------------------------------------------------------------


def _unpack_glu4_params(pw: torch.Tensor) -> dict[str, torch.Tensor]:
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
    W_br: torch.Tensor,
    b_br: torch.Tensor,
    h_t: torch.Tensor,
    dh_t: torch.Tensor,
    m_semi: torch.Tensor,
    g0: torch.Tensor,
    g1: torch.Tensor,
    beta_node: torch.Tensor | None = None,
) -> torch.Tensor:
    t12 = W_br[..., 1] * h_t + W_br[..., 2] * dh_t
    t45 = W_br[..., 4] * g0 + W_br[..., 5] * g1
    t345 = W_br[..., 3] * m_semi + t45
    bias = (b_br + beta_node) if beta_node is not None else b_br
    return (t12 + t345) + bias


def _glu4_step_from_pre_inv(
    *,
    pre_inv_a: torch.Tensor,
    pre_inv_b: torch.Tensor,
    v0: torch.Tensor,
    e: torch.Tensor,
    w: torch.Tensor,
    b_fe: torch.Tensor,
    b_fW: torch.Tensor,
    p: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    W_a, W_b = p["W_a"], p["W_b"]
    v0_u, e_u, w_u = v0[..., None], e[..., None], w[..., None]
    a = torch.tanh(pre_inv_a + (W_a[..., 0] * v0_u + W_a[..., 6] * e_u) + W_a[..., 7] * w_u)
    b = torch.tanh(pre_inv_b + (W_b[..., 0] * v0_u + W_b[..., 6] * e_u) + W_b[..., 7] * w_u)
    q = a * b
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    W_f, W_i, b_i, W_h, b_h = p["W_f"], p["W_i"], p["b_i"], p["W_h"], p["b_h"]
    f_e = torch.sigmoid(((W_f[..., 0, 0] * q0 + W_f[..., 0, 1] * q1) + (W_f[..., 0, 2] * q2 + W_f[..., 0, 3] * q3)) + b_fe)
    f_W = torch.sigmoid(((W_f[..., 1, 0] * q0 + W_f[..., 1, 1] * q1) + (W_f[..., 1, 2] * q2 + W_f[..., 1, 3] * q3)) + b_fW)
    i_e = torch.sigmoid(((W_i[..., 0, 0] * q0 + W_i[..., 0, 1] * q1) + (W_i[..., 0, 2] * q2 + W_i[..., 0, 3] * q3)) + b_i[..., 0])
    i_W = torch.sigmoid(((W_i[..., 1, 0] * q0 + W_i[..., 1, 1] * q1) + (W_i[..., 1, 2] * q2 + W_i[..., 1, 3] * q3)) + b_i[..., 1])
    s_e = torch.tanh(((W_h[..., 0, 0] * q0 + W_h[..., 0, 1] * q1) + (W_h[..., 0, 2] * q2 + W_h[..., 0, 3] * q3)) + b_h[..., 0])
    s_W_tilde = torch.tanh(((W_h[..., 1, 0] * q0 + W_h[..., 1, 1] * q1) + (W_h[..., 1, 2] * q2 + W_h[..., 1, 3] * q3)) + b_h[..., 1])
    w_rew = p["w_rew"]
    u_rew = ((w_rew[..., 0] * q0 + w_rew[..., 1] * q1) + (w_rew[..., 2] * q2 + w_rew[..., 3] * q3)) + p["b_rew"]
    e_new = (f_e * e + i_e * s_e).clamp(-1.0, 1.0)
    w_new = (f_W * w + i_W * s_W_tilde).clamp(0.0, 1.0)
    return e_new, w_new, f_e, f_W, i_e, i_W, u_rew


def _summarize_v5_gate_samples(
    samples: dict[str, list[torch.Tensor]],
    mask_bn: torch.Tensor | None,
) -> dict[str, dict[str, float | int | None]]:
    gate_names = ("f_e", "f_W", "i_e", "i_W", "u_rew")
    if not samples["f_e"] or (mask_bn is not None and not bool(mask_bn.any().item())):
        return {gn: {"p10": None, "med": None, "p90": None, "mean": None, "std": None, "n_samples": 0} for gn in gate_names}
    q_probs = torch.tensor([0.10, 0.50, 0.90], dtype=torch.float32)
    mask_cpu = mask_bn.detach().cpu() if mask_bn is not None else None
    out: dict[str, dict[str, float | int | None]] = {}
    for gn in gate_names:
        stacked = torch.stack(samples[gn], dim=0).detach().cpu()
        flat = (stacked[:, mask_cpu, :] if mask_cpu is not None else stacked).reshape(-1).to(torch.float32)
        n_samp = int(flat.numel())
        if n_samp == 0:
            out[gn] = {"p10": None, "med": None, "p90": None, "mean": None, "std": None, "n_samples": 0}
            continue
        mean_v = float(flat.mean().item())
        std_v = float(flat.std(unbiased=False).item())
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
            "std": round(std_v, 5),
            "n_samples": n_samp,
        }
    return out


@torch.no_grad()
def _collect_v5_gate_quantiles_from_dev(
    *,
    dev_bufs: dict[str, Any],
    pond_batch: Any,
    world_id: str,
    body_mode: int,
    act_mode: int,
    rewire_mode: bool,
    gate_ticks: int,
    gate_sample_stride: int = 8,
) -> dict[str, Any]:
    """Replay lightweight PyTorch gate trace to extract Exc/Inhib/Overall `f, i, u_rew` quantiles."""
    enforce_pure_fp32()
    res = k_v5.run_v5_rollout_torch(
        pond_batch,
        nb_pk=dev_bufs["nb_pk"],
        cand32_pk=dev_bufs.get("cand32_pk"),
        node_type=dev_bufs["node_type"],
        W_init=dev_bufs["W0"],
        n_dyn4=dev_bufs["n_dyn4"],
        n_film4=dev_bufs["n_film4"],
        pi_nuc4=dev_bufs["pi_nuc4"],
        inv_pi_sum=dev_bufs["inv_pi_sum"],
        plast_w=dev_bufs["plast_w"],
        g_lam_pre=dev_bufs["g_lam_pre"],
        n_mid=int(dev_bufs["n_mid"]),
        body_mode=body_mode,
        act_mode=act_mode,
        rewire_mode=rewire_mode,
        plastic=True,
        world_id=world_id,
        total_ticks=gate_ticks,
        return_live_stats=True,
        return_gate_stats=True,
        gate_sample_stride=gate_sample_stride,
    )
    gs = dict(res.get("gate_stats") or {})
    return {
        "n_sampled_ticks": int(gs.get("n_sampled_ticks", 0)),
        "gate_sample_stride": int(gs.get("gate_sample_stride", max(1, int(gate_sample_stride)))),
        "overall": gs.get("overall", {}),
        "exc": gs.get("exc", {}),
        "inhib": gs.get("inhib", {}),
        "res": res,
    }


def rollout_v5_pytorch(
    pond_batch: Any,
    *,
    nb_pk: torch.Tensor,
    cand32_pk: torch.Tensor | None = None,
    node_type: torch.Tensor,
    W_init: torch.Tensor,
    n_dyn4: torch.Tensor,
    n_film4: torch.Tensor,
    pi_nuc4: torch.Tensor,
    inv_pi_sum: torch.Tensor,
    plast_w: torch.Tensor | None = None,
    g_lam_pre: torch.Tensor | float,
    n_mid: int,
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    rewire_mode: bool | None = None,
    world_id: str | None = None,
    return_gate_stats: bool = False,
    gate_sample_stride: int | None = 8,
    **kwargs: Any,
) -> dict[str, Any]:
    """Pure-FP32 PyTorch reference rollout delegating to `celltype_v5_kernel.run_v5_rollout_torch`."""
    wid = infer_v5_world_id(pond_batch, world_id)
    eff_rw = normalize_wire_mode(wire_mode)[1] == V5_WIRE_REWIRE if rewire_mode is None else bool(rewire_mode)
    kwargs.pop("plast_mode", None)
    return k_v5.run_v5_rollout_torch(
        pond_batch,
        nb_pk=nb_pk, cand32_pk=cand32_pk, node_type=node_type, W_init=W_init,
        n_dyn4=n_dyn4, n_film4=n_film4, pi_nuc4=pi_nuc4, inv_pi_sum=inv_pi_sum,
        plast_w=plast_w, g_lam_pre=g_lam_pre, n_mid=int(n_mid),
        body_mode=body_mode, act_mode=act_mode, rewire_mode=eff_rw,
        world_id=wid, return_gate_stats=bool(return_gate_stats),
        gate_sample_stride=gate_sample_stride, **kwargs,
    )


def run_v5_rollout(
    dev_bufs: dict[str, Any],
    pond_batch: Any,
    *,
    world_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    rewire_mode: bool | None = None,
    plast_mode: str | int = "glu4",
    plastic: bool = True,
    no_plast: bool = False,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_satiety: bool = False,
    omit_intero: bool = False,
    omit_body: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    zero_h_mid: bool = False,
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
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Dispatch stitched CUDA or PyTorch FP32 brain rollout across `pond_v5`, `pond_homeostat`, and `pond_satiety`."""
    enforce_pure_fp32()
    wid = infer_v5_world_id(pond_batch, world_id)
    normalize_plast_mode(plast_mode)

    _, body_id = normalize_body_mode(dev_bufs.get("body_mode", V5_BODY_FISH) if body_mode is None else body_mode)
    _, act_id = normalize_act_mode(dev_bufs.get("act_mode", V5_ACT_POSTANH) if act_mode is None else act_mode)
    if rewire_mode is None:
        raw_w = dev_bufs.get("wire_mode", dev_bufs.get("rewire_mode", True))
        _, wire_id = normalize_wire_mode(raw_w)
        eff_rewire = wire_id == V5_WIRE_REWIRE
    else:
        eff_rewire = bool(rewire_mode)

    eff_plastic = bool(plastic) and (not bool(no_plast))
    bk = str(backend).strip().lower()
    if bk not in ("auto", "cuda", "torch"):
        raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'cuda', or 'torch'")
    use_cuda = (bk == "cuda") or (bk == "auto" and dev_bufs["W0"].is_cuda)

    common_kwargs: dict[str, Any] = {
        "nb_pk": dev_bufs["nb_pk"],
        "cand32_pk": dev_bufs.get("cand32_pk"),
        "node_type": dev_bufs["node_type"],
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
        "rewire_mode": bool(eff_rewire),
        "plastic": bool(eff_plastic),
        "world_id": wid,
        "omit_sens": bool(omit_sens),
        "omit_ctx": bool(omit_ctx),
        "omit_satiety": bool(omit_satiety),
        "omit_intero": bool(omit_intero),
        "omit_body": bool(omit_body),
        "no_fog": bool(no_fog),
        "zero_h_fog": bool(zero_h_fog),
        "zero_h_mid": bool(zero_h_mid),
        "freeze_mid_plast": bool(freeze_mid_plast),
        "ablate_inhib": bool(ablate_inhib),
        "zero_glob": bool(zero_glob),
        "zero_semi": bool(zero_semi),
        "no_rewire": bool(no_rewire),
        "shuf_intero_ext": shuf_intero_ext,
        "lesion_mask": lesion_mask,
        "total_ticks": total_ticks,
        "return_rew_trace": bool(return_rew_trace),
        "return_intero_trace": bool(return_intero_trace),
        "return_mod_trace": bool(return_mod_trace),
        "return_traj_stride": int(return_traj_stride),
        "return_final_state": bool(return_final_state),
        "return_live_stats": bool(return_live_stats),
        "init_state": init_state,
    }
    if use_cuda:
        res = k_v5.run_v5_rollout_cuda(pond_batch, gpu_profile=gpu_profile, chunk_trials=chunk_trials, **common_kwargs)
        res.setdefault("backend", "cuda")
        return res
    return k_v5.run_v5_rollout_torch(pond_batch, **common_kwargs)


def run_v51_rollout(dev_bufs: dict[str, Any], pond_batch: Any, **kwargs: Any) -> dict[str, Any]:
    """Backward-compatible alias running `run_v5_rollout` on `pond_homeostat`."""
    kwargs.setdefault("world_id", "pond_homeostat")
    kwargs.setdefault("body_mode", V5_BODY_FISH)
    return run_v5_rollout(dev_bufs, pond_batch, **kwargs)


def run_v52_rollout(dev_bufs: dict[str, Any], pond_batch: Any, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper running `run_v5_rollout` on `pond_satiety`."""
    kwargs.setdefault("world_id", "pond_satiety")
    kwargs.setdefault("body_mode", V5_BODY_FISH)
    return run_v5_rollout(dev_bufs, pond_batch, **kwargs)


# ---------------------------------------------------------------------------
# Diagnostics & Unified Audits (Nuclei, Broadcast XCorr, 4-GLU, Adult Conv)
# ---------------------------------------------------------------------------


def _compute_v5_s2m_active_node_counts(
    *, nb_pk: torch.Tensor, cell_type_mid: torch.Tensor, n_mid: int
) -> tuple[list[int], int]:
    b_sub, n_tis = int(nb_pk.shape[0]), int(nb_pk.shape[1])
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

    reach_m = torch.zeros((b_sub, n_src), dtype=torch.bool)
    reach_m[:, V5_P_SENS + n_mid : V5_P_SENS + n_mid + V5_A_PORTS] = True
    for _ in range(n_tis):
        recv_active = reach_s[:, V5_P_SENS:] & reach_m[:, V5_P_SENS:]
        edge_active = recv_active[:, :, None].expand(b_sub, n_tis, V5_K_IN)
        cnt_m = reach_m.to(torch.int32)
        cnt_m.scatter_add_(1, nb_src.reshape(b_sub, -1), edge_active.reshape(b_sub, -1).to(torch.int32))
        next_m = cnt_m > 0
        if bool((next_m == reach_m).all().item()):
            break
        reach_m = next_m

    active_mid = reach_s[:, V5_P_SENS : V5_P_SENS + n_mid] & reach_m[:, V5_P_SENS : V5_P_SENS + n_mid]
    counts = [int(round(float(((cell_type_mid == t) & active_mid).sum().item()) / float(max(1, b_sub)))) for t in range(V5_N_TYPES)]
    return counts, int(sum(counts))


def _compute_nuc_ent(fg_quotas: torch.Tensor) -> float:
    q = fg_quotas.detach().cpu().to(dtype=torch.float32).reshape(-1)
    p = q / q.sum().clamp_min(1.0)
    ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item()) / math.log(float(max(2, int(q.numel()))))
    return float(max(0.0, min(1.0, ent)))


def measure_v5_live_diagnostics(
    dev_bufs: dict[str, Any],
    *,
    pond_batch: Any = None,
    world_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    diag_ticks: int = 240,
    diag_b: int = 4,
    backend: str = "auto",
    gpu_profile: str = "auto",
    chunk_trials: int | None = None,
) -> dict[str, Any]:
    """Compute structural reachability + optional live rollout firing & rewiring stats."""
    wid = infer_v5_world_id(pond_batch, world_id)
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
            round(float(((ct_mid == t) & in_z).sum().item()) / float(max(1, cnt_z)), 5) for t in range(V5_N_TYPES)
        ]

    reach_b = min(b_size, max(1, int(diag_b)))
    active_s2m_counts, s2m_total_active = _compute_v5_s2m_active_node_counts(
        nb_pk=nb_pk[:reach_b], cell_type_mid=ct_mid[:reach_b], n_mid=n_mid
    )

    body_name, body_id = normalize_body_mode(dev_bufs.get("body_mode", V5_BODY_FISH) if body_mode is None else body_mode)
    act_name, act_id = normalize_act_mode(dev_bufs.get("act_mode", V5_ACT_POSTANH) if act_mode is None else act_mode)
    w_raw = dev_bufs.get("wire_mode", 0) if wire_mode is None else wire_mode
    wire_name, wire_id = normalize_wire_mode(w_raw)

    stats: dict[str, Any] = {
        "world_id": wid, "n_mid": n_mid, "a_ports": V5_A_PORTS, "g_glob": V5_G_GLOB, "n_out": V5_N_OUT,
        "body_mode": body_name, "act_mode": act_name, "wire_mode": wire_name, "plast_mode": "glu4",
        "allowed_types": list(dev_bufs.get("allowed_types", (0, 1))),
        "s_to_m_shortcuts": int(dev_bufs["s_to_m_shortcuts"]), "s_out_min": int(dev_bufs["s_out_min"]),
        "node_frac": node_frac, "all_node_frac": all_node_frac,
        "mot_types": [int(x) for x in ct_mot[0].tolist()] if b_size > 0 else [],
        "glob_types": [int(x) for x in ct_glob[0].tolist()] if b_size > 0 else [],
        "mot_inhib_frac": round(float((ct_mot == V5_TYPE_INHIB).to(torch.float32).mean().item()), 5) if b_size > 0 else 0.0,
        "edge_frac": edge_frac, "sens_edge_frac": sens_edge_frac, "m_out_feedback_edges_mean": m2_any_cnt,
        "zone_types": zone_types, "active_s2m_node_counts": active_s2m_counts, "s2m_total_active": s2m_total_active,
    }

    if pond_batch is not None and b_size > 0 and int(diag_ticks) > 0:
        w_entry = get_world(wid)
        b_take = min(b_size, max(1, int(diag_b)), int(pond_batch.s0_val.shape[0]))
        k_diag = min(int(diag_ticks), int(pond_batch.total_ticks))
        sub_dev = _slice_v5_dev_bufs(dev_bufs, b_take)
        idx_sub = torch.arange(b_take, dtype=torch.long, device=pond_batch.s0_val.device)
        sub_pond = w_entry.index_select_batch(pond_batch, idx_sub)

        r_base = run_v5_rollout(
            sub_dev, sub_pond, world_id=wid, body_mode=body_id, act_mode=act_id, wire_mode=wire_id,
            plastic=True, total_ticks=k_diag, return_final_state=True, return_live_stats=True,
            chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend,
        )
        r_noctx = run_v5_rollout(
            sub_dev, sub_pond, world_id=wid, body_mode=body_id, act_mode=act_id, wire_mode=wire_id,
            plastic=True, omit_ctx=True, total_ticks=k_diag, return_final_state=True, return_live_stats=False,
            chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend,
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

        for lk, lv in r_base["live_stats"].items():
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
    return 0.0 if denom <= 1e-12 else float((dx * dy).sum() / denom)


def _lagged_xcorr(x_sig: np.ndarray, y_sig: np.ndarray, lags: tuple[int, ...]) -> dict[str, Any]:
    t_len = int(x_sig.shape[1])
    per_lag: dict[str, float] = {}
    best_lag, best_abs, best_corr = 0, -1.0, 0.0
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
            best_abs, best_lag, best_corr = abs(c_val), int(lg), c_val
    return {"lag0": per_lag.get("0", 0.0), "best_lag": best_lag, "best_corr": round(best_corr, 5), "lags": per_lag}


@torch.no_grad()
def compute_v5_glu4_audit(
    genome: torch.Tensor,
    *,
    pond_batch: Any = None,
    world_id: str | None = None,
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    n_mid: int = DEFAULT_N_MID,
    gate_ticks: int = 240,
    gate_sample_stride: int = 8,
    dominant_type: str | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit evolved 2x105D type-specific `4-GLU + u_rew` plasticity & dual `(f, i)` gates."""
    enforce_pure_fp32()
    wid = infer_v5_world_id(pond_batch, world_id)
    g_cpu = genome.detach().to(device="cpu", dtype=torch.float32).reshape(V5_DIM)
    dec = decode_v5_genomes(g_cpu)
    pw_all = dec["plast_w"]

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

    op_points = ((-0.5, 0.25), (0.0, 0.0), (0.5, 0.25), (0.5, 0.8))
    sign_combos = [(float(p), float(h), float(m)) for p in (-1.0, 1.0) for h in (-1.0, 1.0) for m in (-0.5, 0.5)]

    def _run_analytical_for_type(t_idx: int) -> dict[str, Any]:
        p_t = _unpack_glu4_params(pw_all[t_idx])
        b_fe_t = dec["type_b_fe"][t_idx].reshape(())
        b_fW_t = dec["type_b_fW"][t_idx].reshape(())

        def _eval_point(ev: float, wv: float, piv: float, hv: float, dhv: float, msv: float, g0v: float, g1v: float):
            ht = torch.tensor(hv, dtype=torch.float32)
            dht = torch.tensor(dhv, dtype=torch.float32)
            mst = torch.tensor(msv, dtype=torch.float32)
            g0t = torch.tensor(g0v, dtype=torch.float32)
            g1t = torch.tensor(g1v, dtype=torch.float32)
            pa = _glu4_pre_inv_branch(W_br=p_t["W_a"], b_br=p_t["b_a"], h_t=ht, dh_t=dht, m_semi=mst, g0=g0t, g1=g1t)
            pb = _glu4_pre_inv_branch(W_br=p_t["W_b"], b_br=p_t["b_b"], h_t=ht, dh_t=dht, m_semi=mst, g0=g0t, g1=g1t)
            en, wn, fe, fW, ie, iW, ur = _glu4_step_from_pre_inv(
                pre_inv_a=pa, pre_inv_b=pb, v0=torch.tensor(piv, dtype=torch.float32),
                e=torch.tensor(ev, dtype=torch.float32), w=torch.tensor(wv, dtype=torch.float32),
                b_fe=b_fe_t, b_fW=b_fW_t, p=p_t,
            )
            return float(en.item()), float(wn.item()), float(fe.item()), float(fW.item()), float(ie.item()), float(iW.item()), float(ur.item())

        op_reports, op_corrs = [], []
        for e0, w0 in op_points:
            rows, dws, prods = [], [], []
            for p_in, h_v, mod_v in sign_combos:
                e_n, w_n, fe, fW, ie, iW, ur = _eval_point(e0, w0, p_in, h_v, 0.0, 0.0, mod_v, mod_v)
                dw = w_n - w0
                prod = p_in * h_v * mod_v
                dws.append(dw)
                prods.append(prod)
                rows.append({
                    "p_in": p_in, "h": h_v, "g_mod": mod_v, "triple_prod": round(prod, 4),
                    "f_e": round(fe, 5), "f_W": round(fW, 5), "i_e": round(ie, 5), "i_W": round(iW, 5),
                    "u_rew": round(ur, 5), "de": round(e_n - e0, 5), "dW": round(dw, 5),
                })
            corr = _pearson_corr_arr(np.asarray(dws, dtype=np.float64), np.asarray(prods, dtype=np.float64))
            op_corrs.append(corr)
            op_reports.append({"e": e0, "w": w0, "quadrant_three_factor_corr": round(corr, 5), "truth_table": rows})

        dws_05, prods_05, des_00, hebb_00 = [], [], [], []
        for p_in, h_v, mod_v in sign_combos:
            _, w_n, *_ = _eval_point(0.0, 0.5, p_in, h_v, 0.0, 0.0, mod_v, mod_v)
            dws_05.append(w_n - 0.5)
            prods_05.append(p_in * h_v * mod_v)
            e_n, *_ = _eval_point(0.0, 0.0, p_in, h_v, 0.0, 0.0, mod_v, mod_v)
            des_00.append(e_n)
            hebb_00.append(p_in * h_v)

        q3f_05 = _pearson_corr_arr(np.asarray(dws_05, dtype=np.float64), np.asarray(prods_05, dtype=np.float64))
        e_hebb = _pearson_corr_arr(np.asarray(des_00, dtype=np.float64), np.asarray(hebb_00, dtype=np.float64))

        fe_i, fe_m, er_0, er_m = [], [], [], []
        for e_s in (-0.5, 0.5):
            en0, _, fe0, *_ = _eval_point(e_s, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            enp, _, fep, *_ = _eval_point(e_s, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5)
            enn, _, fen, *_ = _eval_point(e_s, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5)
            fe_i.append(fe0)
            fe_m.append(0.5 * (fep + fen))
            er_0.append(abs(en0) / abs(e_s))
            er_m.append(0.5 * (abs(enp) + abs(enn)) / abs(e_s))
        return {
            "quadrant_three_factor_score": round(q3f_05, 5),
            "quadrant_three_factor_score_op_mean": round(float(np.mean(op_corrs)), 5),
            "e_channel_hebb_corr": round(e_hebb, 5),
            "reset_at_modulator": {
                "f_e_idle": round(float(np.mean(fe_i)), 5),
                "f_e_mod_abs05": round(float(np.mean(fe_m)), 5),
                "e_retain_idle": round(float(np.mean(er_0)), 5),
                "e_retain_mod_abs05": round(float(np.mean(er_m)), 5),
                "clear_trace_on_mod": round(float(np.mean(er_0) - np.mean(er_m)), 5),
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
        w_entry = get_world(wid)
        dev = torch.device(device)
        n_w = min(2, int(pond_batch.s0_val.shape[0]))
        pb_sub = w_entry.index_select_batch(pond_batch, torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device))
        pb_sub = k_v5._move_pond_batch_to_device(pb_sub, dev)
        g_bat = g_cpu[None, :].expand(n_w, V5_DIM).contiguous().to(dev)
        dev_b = develop_v5_batch(
            g_bat, birth_seeds=[89_000 + i for i in range(n_w)],
            n_mid=int(n_mid), body_mode=body_mode, act_mode=act_mode, wire_mode=wire_mode, device=dev,
        )
        _, bm_id = normalize_body_mode(body_mode)
        _, am_id = normalize_act_mode(act_mode)
        _, wm_id = normalize_wire_mode(wire_mode)
        g_rep = _collect_v5_gate_quantiles_from_dev(
            dev_bufs=dev_b, pond_batch=pb_sub, world_id=wid,
            body_mode=bm_id, act_mode=am_id, rewire_mode=(wm_id == V5_WIRE_REWIRE),
            gate_ticks=min(int(gate_ticks), int(pb_sub.total_ticks)),
            gate_sample_stride=gate_sample_stride,
        )
        rollout_gate_quantiles = {
            "n_sampled_ticks": g_rep["n_sampled_ticks"],
            "gate_sample_stride": g_rep["gate_sample_stride"],
            "overall": g_rep["overall"],
            "exc": g_rep["exc"],
            "inhib": g_rep["inhib"],
        }
        ls = g_rep["res"].get("live_stats", {})
        rewire_live_summary = {
            lk: round(float(ls[lk].detach().cpu().float().mean().item()), 5)
            for lk in (
                "rewire_cnt", "rewire_to_active", "rewire_to_active_rate",
                "active_pos", "silent_zero", "final_active_pos", "final_silent_zero",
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
        "plast_mode": "glu4", "glu_dim": V5_GLU_DIM,
        "input_names": ["sgn*p_in", "h_t", "dh_t", "m_semi", "g0", "g1", "e", "w"],
        "state_names": ["e", "w"],
        "glu4_norm": round(float(torch.linalg.vector_norm(pw_all).item()), 5),
        "glu4_exc_norm": round(float(torch.linalg.vector_norm(pw_all[0]).item()), 5),
        "glu4_inhib_norm": round(float(torch.linalg.vector_norm(pw_all[1]).item()), 5),
        "film_norm": round(float(torch.linalg.vector_norm(dec["W_film"]).item()), 5),
        "param_norms": param_norms, "type5_params": type5_params,
        "developed_type5_means": developed_type5_means, "dominant_type": resolved_dom,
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
    pond_batch: Any = None,
    world_id: str | None = None,
    body_mode: str | int = "jelly",
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    n_mid: int = DEFAULT_N_MID,
    audit_ticks: int = 480,
    backend: str = "auto",
    gpu_profile: str = "auto",
    chunk_trials: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit nuclei spatial differentiation and broadcast `g0, g1, p_nuc` cross-correlations."""
    enforce_pure_fp32()
    wid = infer_v5_world_id(pond_batch, world_id)
    dev = torch.device(device)
    g_can = canonicalize_v5_genome(genome.detach().to(device="cpu", dtype=torch.float32).reshape(V5_DIM))
    dec = decode_v5_genomes(g_can)

    dev_b = develop_v5_batch(
        g_can[None, :].to(dev), birth_seeds=[85_000], n_mid=int(n_mid),
        body_mode=body_mode, act_mode=act_mode, wire_mode=wire_mode, device=dev,
    )
    pi_mid = dev_b["pi_nuc4"][0, :n_mid, :].detach().cpu()
    nt_mid = dev_b["node_type"][0, :n_mid].detach().cpu()
    nd4_mid = dev_b["n_dyn4"][0, :n_mid, :].detach().cpu()
    film_mid = dev_b["n_film4"][0, :n_mid, :].detach().cpu()

    dom_nuc = torch.argmax(pi_mid, dim=-1)
    pi_bg = (1.0 - pi_mid.sum(dim=-1)).clamp_min(0.0)
    is_fg = pi_mid.max(dim=-1).values > pi_bg

    per_nucleus: list[dict[str, Any]] = []
    film_means = []
    for k in range(V5_N_NUCLEI):
        m_k = is_fg & (dom_nuc == k)
        cnt_k = int(m_k.sum().item())
        fm_k = film_mid[m_k].mean(dim=0) if cnt_k > 0 else torch.zeros((4,), dtype=torch.float32)
        if cnt_k > 0:
            film_means.append(fm_k)
        per_nucleus.append({
            "nuc": k,
            "mu": [round(float(x), 4) for x in dec["nuc_mu"][k].tolist()],
            "sigma": round(float(dec["nuc_sigma"][k].item()), 4),
            "quota": int(dev_b["fg_quotas"][0, k].item()),
            "dom_count": cnt_k,
            "pi_mass": round(float(pi_mid[:, k].sum().item()), 3),
            "inhib_frac": round(float((nt_mid[m_k] == V5_TYPE_INHIB).to(torch.float32).mean().item()), 4) if cnt_k > 0 else 0.0,
            "lam_u_mean": round(float(nd4_mid[m_k, 0].mean().item()), 4) if cnt_k > 0 else 0.0,
            "s_W_mean": round(float(nd4_mid[m_k, 1].mean().item()), 4) if cnt_k > 0 else 0.0,
            "film_mean": [round(float(x), 4) for x in fm_k.tolist()],
        })

    film_inter_nuc_std = (
        round(float(torch.stack(film_means, dim=0).std(dim=0, unbiased=False).mean().item()), 5)
        if len(film_means) >= 2 else 0.0
    )
    nuclei_audit: dict[str, Any] = {
        "n_nuclei": V5_N_NUCLEI,
        "nuc_ent": round(_compute_nuc_ent(dev_b["fg_quotas"][0]), 5),
        "film_norm": round(float(torch.linalg.vector_norm(dec["W_film"]).item()), 5),
        "film_intra_std": round(float(film_mid.std(dim=0, unbiased=False).mean().item()), 5),
        "film_inter_nuc_std": film_inter_nuc_std,
        "per_nucleus": per_nucleus,
    }

    xcorr_audit: dict[str, Any] | None = None
    if pond_batch is not None and int(audit_ticks) > 0:
        w_entry = get_world(wid)
        n_w = min(4, int(pond_batch.s0_val.shape[0]))
        pb_sub = w_entry.index_select_batch(pond_batch, torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device))
        pb_sub = k_v5._move_pond_batch_to_device(pb_sub, dev)
        k_run = min(int(audit_ticks), int(pb_sub.total_ticks))
        db_w = develop_v5_batch(
            g_can[None, :].to(dev).expand(n_w, V5_DIM).contiguous(),
            birth_seeds=[86_000 + i for i in range(n_w)], n_mid=int(n_mid),
            body_mode=body_mode, act_mode=act_mode, wire_mode=wire_mode, device=dev,
        )
        res = run_v5_rollout(
            db_w, pb_sub, world_id=wid, body_mode=body_mode, act_mode=act_mode, wire_mode=wire_mode,
            plastic=True, total_ticks=k_run, return_rew_trace=True, return_intero_trace=True,
            return_mod_trace=True, return_traj_stride=1, backend=backend, gpu_profile=gpu_profile,
            chunk_trials=chunk_trials,
        )
        g0_np = res["g0_trace"].detach().cpu().numpy()
        g1_np = res["g1_trace"].detach().cpu().numpy()
        pn_np = res["p_nuc_trace"].detach().cpu().numpy()
        r_np = res["rew_trace"].detach().cpu().numpy()
        intero_np = res["intero_trace"].detach().cpu().numpy()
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
            "g0_vs_food_prev": _lagged_xcorr(g0_np, intero_np[:, :, 0], lags),
            "g1_vs_food_prev": _lagged_xcorr(g1_np, intero_np[:, :, 0], lags),
            "g0_vs_poison_prev": _lagged_xcorr(g0_np, intero_np[:, :, 2], lags),
            "g1_vs_poison_prev": _lagged_xcorr(g1_np, intero_np[:, :, 2], lags),
            "g0_vs_u_season": _lagged_xcorr(g0_np, us_np, (0,)),
            "g1_vs_u_season": _lagged_xcorr(g1_np, us_np, (0,)),
        }
        if wid == "pond_homeostat" and "s1" in res["traj"]:
            sl_p = slice(0, k_run - 1) if k_run >= 2 else slice(0, k_run)
            sl_n = slice(1, k_run) if k_run >= 2 else slice(0, k_run)
            d1_np = (1.0 - res["traj"]["s1"][:, sl_p]).detach().cpu().numpy()
            d2_np = (1.0 - res["traj"]["s2"][:, sl_p]).detach().cpu().numpy()
            targets_h = {
                "r_env": r_np[:, sl_p], "d_1": d1_np, "d_2": d2_np,
                "g_relief": intero_np[:, sl_n, 0], "g_distress": intero_np[:, sl_n, 2],
                "need_diff": d1_np - d2_np, "u_season": us_np[:, sl_p],
            }
            for g_tag, gm in (("g0", g0_np[:, sl_p]), ("g1", g1_np[:, sl_p])):
                xcorr_audit[g_tag] = {tn: _lagged_xcorr(gm, tm, tuple(range(-10, 11))) for tn, tm in targets_h.items()}
        elif wid == "pond_satiety" and ("s" in res["traj"] or "s1" in res["traj"]):
            s_ten = res["traj"]["s"] if "s" in res["traj"] else res["traj"]["s1"]
            sl_p = slice(0, k_run - 1) if k_run >= 2 else slice(0, k_run)
            sl_n = slice(1, k_run) if k_run >= 2 else slice(0, k_run)
            s_np = s_ten[:, sl_p].detach().cpu().numpy()
            targets_s = {
                "r_env": r_np[:, sl_p],
                "s": s_np,
                "1-s": 1.0 - s_np,
                "g_good": intero_np[:, sl_n, 0],
                "g_bad": intero_np[:, sl_n, 2],
                "u_season": us_np[:, sl_p],
            }
            for g_tag, gm in (("g0", g0_np[:, sl_p]), ("g1", g1_np[:, sl_p])):
                xcorr_audit[g_tag] = {tn: _lagged_xcorr(gm, tm, tuple(range(-10, 11))) for tn, tm in targets_s.items()}

    return {"nuclei_audit": nuclei_audit, "xcorr_audit": xcorr_audit}


@torch.no_grad()
def compute_v5_adult_convergence_profile(
    *,
    genome: torch.Tensor,
    pond_batch: Any,
    world_id: str | None = None,
    body_mode: str | int = "fish",
    act_mode: str | int = "postanh",
    wire_mode: str | int = "rewire",
    plast_mode: str | int = "glu4",
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    n_segments: int = 12,
    backend: str = "auto",
    gpu_profile: str = "auto",
    chunk_trials: int | None = None,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Split adult lifetime into 12 equal segments via `init_state / final_state` and audit convergence."""
    wid = infer_v5_world_id(pond_batch, world_id)
    w_entry = get_world(wid)
    dev = pond_batch.s0_val.device if device is None else torch.device(device)
    n_w = min(2, int(pond_batch.s0_val.shape[0]))
    pb_sub = w_entry.index_select_batch(pond_batch, torch.arange(n_w, dtype=torch.long, device=pond_batch.s0_val.device))
    pb_sub = k_v5._move_pond_batch_to_device(pb_sub, dev)
    g_bat = genome.to(device=dev, dtype=torch.float32).reshape(1, V5_DIM).expand(n_w, V5_DIM).contiguous()
    dev_b = develop_v5_batch(
        g_bat, birth_seeds=[88_000 + i for i in range(n_w)],
        n_mid=n_mid, body_mode=body_mode, act_mode=act_mode, wire_mode=wire_mode, plast_mode=plast_mode, device=dev,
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
            dev_b, pb_sub, world_id=wid, body_mode=body_mode, act_mode=act_mode, wire_mode=wire_mode,
            plast_mode=plast_mode, plastic=True, total_ticks=seg_t,
            return_rew_trace=True, return_mod_trace=True, return_final_state=True, return_live_stats=True,
            init_state=state, backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials,
        )
        state = res["final_state"]
        w_cur = state["W"].detach()
        e_cur = state["e"].detach()
        dw = (w_cur - w_prev).abs()
        de = (e_cur - e_prev).abs()
        ls = res.get("live_stats", {})
        rows.append({
            "seg": si, "t_start": t_cur, "t_end": t_cur + seg_t,
            "seg_score": round(float(res["rew_trace"].float().mean().item()), 5),
            "w_mid_mean_abs": round(float(w_cur[:, :n_mid].abs().mean().item()), 5),
            "w_mid_max_abs": round(float(w_cur[:, :n_mid].abs().max().item()), 5),
            "w_mot_mean_abs": round(float(w_cur[:, n_mid : n_mid + V5_A_PORTS].abs().mean().item()), 5),
            "w_mot_max_abs": round(float(w_cur[:, n_mid : n_mid + V5_A_PORTS].abs().max().item()), 5),
            "w_glob_mean_abs": round(float(w_cur[:, n_mid + V5_A_PORTS :].abs().mean().item()), 5),
            "dw_seg_mean_abs": round(float(dw.mean().item()), 6),
            "dw_seg_max_abs": round(float(dw.max().item()), 6),
            "e_mid_mean_abs": round(float(e_cur[:, :n_mid].abs().mean().item()), 5),
            "e_mid_max_abs": round(float(e_cur[:, :n_mid].abs().max().item()), 5),
            "e_mot_mean_abs": round(float(e_cur[:, n_mid : n_mid + V5_A_PORTS].abs().mean().item()), 5),
            "e_mot_max_abs": round(float(e_cur[:, n_mid : n_mid + V5_A_PORTS].abs().max().item()), 5),
            "e_glob_mean_abs": round(float(e_cur[:, n_mid + V5_A_PORTS :].abs().mean().item()), 5),
            "de_seg_mean_abs": round(float(de.mean().item()), 6),
            "de_seg_max_abs": round(float(de.max().item()), 6),
            "active_pos_frac": round(float(ls["active_pos"].mean().item()), 5) if "active_pos" in ls else None,
            "silent_zero_frac": round(float(ls["silent_zero"].mean().item()), 5) if "silent_zero" in ls else None,
            "rewire_cnt": round(float(ls["rewire_cnt"].mean().item()), 2) if "rewire_cnt" in ls else 0.0,
            "rewire_to_active": round(float(ls["rewire_to_active"].mean().item()), 2) if "rewire_to_active" in ls else 0.0,
            "g0_mean": round(float(res["g0_trace"].float().mean().item()), 5),
            "g1_mean": round(float(res["g1_trace"].float().mean().item()), 5),
        })
        w_prev, e_prev = w_cur.clone(), e_cur.clone()
        t_cur += seg_t
    return rows


# ---------------------------------------------------------------------------
# World-Parameterized Evaluation (`eval_v5_candidates`, `eval_v5_on_pond`, `evaluate_v5_full`)
# ---------------------------------------------------------------------------


def _suggest_max_eval_b_fallback(dev: torch.device, n_mid: int, gpu_profile: str = "auto") -> int:
    if dev.type == "cuda":
        return k_v5.suggest_v5_max_eval_b(gpu_profile=gpu_profile, n_dev=4, n_reps=1, n_mid=int(n_mid))
    return 16 if int(n_mid) <= DEFAULT_N_MID else 8


@torch.no_grad()
def eval_v5_candidates(
    cand_vecs: torch.Tensor,
    pond_batch_dev: Any = None,
    birth_seeds_reps: Sequence[int] | None = None,
    *,
    dev_seeds: Sequence[int] | None = None,
    world_id: str | None = None,
    world: Any = None,
    arm: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int = "glu4",
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int | None = None,
    total_ticks_override: int | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Evaluate `[C, 412]` candidates on `pond_v5`, `pond_homeostat`, or `pond_satiety`, returning pure `float32 [C]` scores."""
    enforce_pure_fp32()
    if arm is not None:
        sp = parse_v5_arm(arm)
        eff_body = sp.body_mode if body_mode is None else body_mode
        eff_act: str | int = sp.act_mode if act_mode is None else act_mode
        eff_wire: str | int = sp.wire_mode if wire_mode is None else wire_mode
        wid = infer_v5_world_id(pond_batch_dev, world_id or sp.world_id, world=world)
    else:
        wid = infer_v5_world_id(pond_batch_dev, world_id, world=world)
        eff_act = ("postanh" if wid in ("pond_homeostat", "pond_satiety") else "bitanh") if act_mode is None else act_mode
        eff_wire = ("rewire" if wid in ("pond_homeostat", "pond_satiety") else "static") if wire_mode is None else wire_mode
        eff_body = getattr(pond_batch_dev, "body_mode", None) if body_mode is None else body_mode
        if eff_body is None:
            eff_body = "fish"
    normalize_plast_mode(plast_mode)
    body_name, _ = normalize_body_mode(eff_body)

    w_entry = get_world(wid)
    validate_compatibility(BRAIN_SPEC, w_entry.spec, body=body_name)

    dev = resolve_device_or_auto(device if device is not None else (getattr(pond_batch_dev, "s0_val", None).device if hasattr(pond_batch_dev, "s0_val") else None))
    req_ticks_init = total_ticks_override if total_ticks_override is not None else total_ticks
    pb_dev = resolve_pond_batch(
        pond_batch_dev=pond_batch_dev, world=world, build_batch_fn=w_entry.build_batch,
        body_mode=body_name, total_ticks=int(req_ticks_init if req_ticks_init is not None else w_entry.spec.horizon_ticks), device=dev,
    )
    pb_dev = k_v5._move_pond_batch_to_device(pb_dev, dev)

    eff_b_seeds = list(birth_seeds_reps if birth_seeds_reps is not None else (dev_seeds if dev_seeds is not None else (42,)))
    if not eff_b_seeds:
        eff_b_seeds = [42]

    c_tot = int(cand_vecs.shape[0])
    if int(cand_vecs.shape[-1]) != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got shape {tuple(cand_vecs.shape)}")

    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)
    g_f32 = cand_vecs.to(dtype=torch.float32)
    valid_idx = torch.nonzero(torch.isfinite(g_f32).all(dim=-1), as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores
    cand_valid = g_f32[valid_idx]

    n_dev = int(pb_dev.s0_val.shape[0])
    n_reps = len(eff_b_seeds)
    w_per_cand = n_reps * n_dev
    if dev.type == "cuda":
        max_eval_b = int(k_v5.suggest_v5_max_eval_b(gpu_profile=gpu_profile, n_dev=n_dev, n_reps=n_reps, n_mid=int(n_mid)))
    else:
        max_eval_b = _suggest_max_eval_b_fallback(dev, int(n_mid), gpu_profile=gpu_profile)
    max_cands_launch = max(1, max_eval_b // max(1, w_per_cand))

    if total_ticks_override is not None:
        eff_ticks = int(total_ticks_override)
    elif total_ticks is not None:
        eff_ticks = int(total_ticks)
    else:
        eff_ticks = int(pb_dev.total_ticks)

    raw_waves: list[torch.Tensor] = []
    v_tot = int(valid_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        ed = min(v_tot, st + max_cands_launch)
        c_sub = cand_valid[st:ed]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V5_DIM).reshape(b_tot, V5_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in eff_b_seeds for w_idx in range(n_dev)]

        pb_wave = w_entry.repeat_batch(pb_dev, k_c * n_reps)
        dev_b = develop_v5_batch(
            batched_g, birth_seeds=b_seeds_flat, n_mid=int(n_mid), allowed_types=allowed_types,
            body_mode=eff_body, act_mode=eff_act, wire_mode=eff_wire, plast_mode=plast_mode, device=dev,
        )
        res = run_v5_rollout(
            dev_b, pb_wave, world_id=wid, body_mode=eff_body, act_mode=eff_act, wire_mode=eff_wire,
            plast_mode=plast_mode, plastic=True, total_ticks=eff_ticks,
            chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend,
        )
        raw_waves.append(res["j_life"].reshape(k_c, w_per_cand).detach())
        del dev_b, res, pb_wave

    safe_all = torch.nan_to_num(torch.cat(raw_waves, dim=0).cpu().to(torch.float32), nan=-1e6, posinf=-1e6, neginf=-1e6)
    scores[valid_idx] = safe_all.mean(dim=-1)
    return scores


@torch.no_grad()
def eval_v51_candidates(cand_vecs: torch.Tensor, pond_batch_dev: Any = None, birth_seeds_reps: Sequence[int] | None = None, **kwargs: Any) -> torch.Tensor:
    """Backward-compatible candidate evaluator alias targeting `pond_homeostat`."""
    kwargs.setdefault("world_id", "pond_homeostat")
    kwargs.setdefault("body_mode", "fish")
    kwargs.setdefault("wire_mode", "rewire")
    return eval_v5_candidates(cand_vecs, pond_batch_dev, birth_seeds_reps, **kwargs)


@torch.no_grad()
def eval_v52_candidates(cand_vecs: torch.Tensor, pond_batch_dev: Any = None, birth_seeds_reps: Sequence[int] | None = None, **kwargs: Any) -> torch.Tensor:
    """Candidate evaluator wrapper targeting `pond_satiety`."""
    kwargs.setdefault("world_id", "pond_satiety")
    kwargs.setdefault("body_mode", "fish")
    kwargs.setdefault("act_mode", "postanh")
    kwargs.setdefault("wire_mode", "rewire")
    return eval_v5_candidates(cand_vecs, pond_batch_dev, birth_seeds_reps, **kwargs)


def _summarize_homeostat_res(res: dict[str, Any]) -> dict[str, float]:
    keys = (
        "J_life", "s0_score", "s1_score", "rev240_score", "min_season_score",
        "mean_min_reserve", "mean_reserve_balance", "bloat_total", "need_switches",
        "need_match_selectivity", "patches_depleted", "mean_speed", "wall_frac",
        "effort_mean", "mot_sat_frac", "food_sum", "pois_sum", "max_abs_p",
    )
    out: dict[str, float] = {}
    for k in keys:
        if k in res and isinstance(res[k], torch.Tensor):
            out[k] = round(float(res[k].mean().item()), 6)
    if isinstance(res.get("live_stats"), dict):
        for k, v in res["live_stats"].items():
            if isinstance(v, torch.Tensor):
                out[k] = round(float(v.mean().item()), 6)
    return out


def _summarize_satiety_res(res: dict[str, Any]) -> dict[str, float]:
    keys = (
        "J_life", "j_life", "s0_score", "s1_score", "s2_score", "s3_score",
        "min_epoch_score", "min_season_score", "flip_240", "revisit_240",
        "mean_s", "in_band_frac", "bloat_frac", "starve_frac",
        "food_eat_sum", "poison_eat_sum", "satiety_selectivity",
        "patches_depleted", "mean_speed", "wall_frac", "eff_mean", "effort_mean",
        "max_abs_p", "mot_sat_frac",
    )
    out: dict[str, float] = {}
    for k in keys:
        if k in res and isinstance(res[k], torch.Tensor):
            out[k] = round(float(res[k].mean().item()), 6)
    if "J_life" not in out and "j_life" in out:
        out["J_life"] = out["j_life"]
    if "j_life" not in out and "J_life" in out:
        out["j_life"] = out["J_life"]
    if isinstance(res.get("live_stats"), dict):
        for k, v in res["live_stats"].items():
            if isinstance(v, torch.Tensor):
                out[k] = round(float(v.mean().item()), 6)
    return out


@torch.no_grad()
def eval_v5_on_pond(
    *,
    genome: torch.Tensor,
    pond_batch: Any,
    world_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int = "bitanh",
    wire_mode: str | int = "static",
    plast_mode: str | int = "glu4",
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    eval_reps: int = 4,
    total_ticks: int | None = None,
    plastic: bool = True,
    no_plast: bool = False,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_satiety: bool = False,
    omit_intero: bool = False,
    omit_body: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    zero_h_mid: bool = False,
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
    """Evaluate a single 412D genome across `pond_batch x eval_reps` with any ablation switches."""
    enforce_pure_fp32()
    wid = infer_v5_world_id(pond_batch, world_id)
    w_entry = get_world(wid)
    dev = pond_batch.s0_val.device if device is None else torch.device(device)
    pb_dev = k_v5._move_pond_batch_to_device(pond_batch, dev)
    n_w = int(pb_dev.s0_val.shape[0])
    reps = int(eval_reps)
    b_tot = n_w * reps
    if int(genome.numel()) != V5_DIM:
        raise ValueError(f"Expected 412D V5 genome, got {int(genome.numel())}")
    eff_body = getattr(pb_dev, "body_mode", "fish") if body_mode is None else body_mode
    normalize_plast_mode(plast_mode)

    g_f32 = canonicalize_v5_genome(genome.to(device=dev, dtype=torch.float32).reshape(V5_DIM))
    g_bat = g_f32[None, :].expand(b_tot, V5_DIM).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(reps) for w in range(n_w)]
    pb_rep = w_entry.repeat_batch(pb_dev, reps)

    dev_b = develop_v5_batch(
        g_bat, birth_seeds=b_seeds, n_mid=n_mid, allowed_types=allowed_types,
        body_mode=eff_body, act_mode=act_mode, wire_mode=wire_mode, plast_mode=plast_mode,
        euclid_topo=euclid_topo, zero_birth_mu=zero_birth_mu, device=dev,
    )
    res = run_v5_rollout(
        dev_b, pb_rep, world_id=wid, body_mode=eff_body, act_mode=act_mode, wire_mode=wire_mode,
        plast_mode=plast_mode, plastic=bool(plastic) and (not bool(no_plast)),
        omit_sens=omit_sens, omit_ctx=omit_ctx, omit_satiety=omit_satiety, omit_intero=omit_intero, omit_body=omit_body,
        no_fog=no_fog, zero_h_fog=zero_h_fog, zero_h_mid=zero_h_mid,
        freeze_mid_plast=freeze_mid_plast, ablate_inhib=ablate_inhib,
        zero_glob=zero_glob, zero_semi=zero_semi, no_rewire=no_rewire,
        shuf_intero_ext=shuf_intero_ext, lesion_mask=lesion_mask,
        total_ticks=total_ticks, chunk_trials=chunk_trials,
        return_rew_trace=return_rew_trace, return_intero_trace=return_intero_trace,
        return_mod_trace=return_mod_trace, return_traj_stride=return_traj_stride,
        return_live_stats=return_live_stats, gpu_profile=gpu_profile, backend=backend,
    )

    s0 = res["s0_score"].detach().cpu().to(torch.float64)
    s1 = res["s1_score"].detach().cpu().to(torch.float64)
    food_t = res["food_sum"] if "food_sum" in res else res["food_eat_sum"]
    pois_t = res["pois_sum"] if "pois_sum" in res else res["poison_eat_sum"]
    food = food_t.detach().cpu().to(torch.float64)
    pois = pois_t.detach().cpu().to(torch.float64)
    sel = (food - pois) / (food + pois + 1e-6)

    per_org: dict[str, np.ndarray] = {
        "j_life": res["j_life"].detach().cpu().to(torch.float64).numpy(),
        "s0_score": s0.numpy(),
        "s1_score": s1.numpy(),
        "revisit_240": res["revisit_240"].detach().cpu().to(torch.float64).numpy(),
        "selectivity": sel.numpy(),
        "patches_depleted": res["patches_depleted"].detach().cpu().to(torch.float64).numpy(),
        "mean_speed": res["mean_speed"].detach().cpu().to(torch.float64).numpy(),
        "wall_frac": res["wall_frac"].detach().cpu().to(torch.float64).numpy(),
        "eff_mean": res["eff_mean"].detach().cpu().to(torch.float64).numpy(),
        "max_abs_p": res["max_abs_p"].detach().cpu().to(torch.float64).numpy(),
        "mot_sat_frac": res["mot_sat_frac"].detach().cpu().to(torch.float64).numpy(),
    }
    if wid == "pond_v5":
        s2 = res["s2_score"].detach().cpu().to(torch.float64)
        clr = res["clear_score"].detach().cpu().to(torch.float64)
        fog = res["fog_score"].detach().cpu().to(torch.float64)
        fog_ret = torch.where(clr > 1e-6, fog / clr.clamp_min(1e-6), torch.zeros_like(fog))
        per_org.update({
            "s2_score": s2.numpy(),
            "min_season": torch.minimum(torch.minimum(s0, s1), s2).numpy(),
            "clear_score": clr.numpy(),
            "fog_score": fog.numpy(),
            "fog_retain_ratio": fog_ret.numpy(),
        })
        scalar_keys = _ECO_SCALAR_KEYS
    elif wid == "pond_satiety":
        s2 = res["s2_score"].detach().cpu().to(torch.float64)
        s3 = res["s3_score"].detach().cpu().to(torch.float64)
        min_ep = res.get("min_epoch_score", res.get("min_season_score", torch.minimum(torch.minimum(s0, s1), torch.minimum(s2, s3))))
        min_ss = res.get("min_season_score", min_ep)
        flp = res.get("flip_240", res["revisit_240"])
        f_eat = res.get("food_eat_sum", food_t)
        p_eat = res.get("poison_eat_sum", pois_t)
        sat_sel = res.get("satiety_selectivity", sel)
        per_org.update({
            "s2_score": s2.numpy(),
            "s3_score": s3.numpy(),
            "min_epoch_score": min_ep.detach().cpu().to(torch.float64).numpy(),
            "min_season_score": min_ss.detach().cpu().to(torch.float64).numpy(),
            "flip_240": flp.detach().cpu().to(torch.float64).numpy(),
            "mean_s": res["mean_s"].detach().cpu().to(torch.float64).numpy(),
            "in_band_frac": res["in_band_frac"].detach().cpu().to(torch.float64).numpy(),
            "bloat_frac": res["bloat_frac"].detach().cpu().to(torch.float64).numpy(),
            "starve_frac": res["starve_frac"].detach().cpu().to(torch.float64).numpy(),
            "food_eat_sum": f_eat.detach().cpu().to(torch.float64).numpy(),
            "poison_eat_sum": p_eat.detach().cpu().to(torch.float64).numpy(),
            "satiety_selectivity": sat_sel.detach().cpu().to(torch.float64).numpy(),
        })
        scalar_keys = (
            "j_life", "s0_score", "s1_score", "s2_score", "s3_score",
            "min_epoch_score", "min_season_score", "flip_240", "revisit_240",
            "mean_s", "in_band_frac", "bloat_frac", "starve_frac",
            "food_eat_sum", "poison_eat_sum", "satiety_selectivity",
            "patches_depleted", "mean_speed", "wall_frac", "eff_mean",
            "max_abs_p", "mot_sat_frac",
        )
    else:
        per_org.update({
            "min_season": res["min_season_score"].detach().cpu().to(torch.float64).numpy(),
            "mean_min_reserve": res["mean_min_reserve"].detach().cpu().to(torch.float64).numpy(),
            "mean_reserve_balance": res["mean_reserve_balance"].detach().cpu().to(torch.float64).numpy(),
            "bloat_total": res["bloat_total"].detach().cpu().to(torch.float64).numpy(),
            "need_switches": res["need_switches"].detach().cpu().to(torch.float64).numpy(),
            "need_match_selectivity": res["need_match_selectivity"].detach().cpu().to(torch.float64).numpy(),
        })
        scalar_keys = tuple(per_org.keys())

    per_rep_world, world_means, summary = {}, {}, {}
    ddof = 1 if n_w > 1 else 0
    for k in scalar_keys:
        if k not in per_org:
            continue
        arr2 = per_org[k].reshape(reps, n_w)
        per_rep_world[k] = [[float(arr2[r, w]) for w in range(n_w)] for r in range(reps)]
        wm = arr2.mean(axis=0)
        world_means[k] = [float(x) for x in wm.tolist()]
        summary[k] = {"mean": round(float(wm.mean()), 5), "std": round(float(np.std(wm, ddof=ddof)), 5)}

    eff_ticks = int(total_ticks) if total_ticks is not None else int(pb_dev.total_ticks)
    live_summary: dict[str, Any] = {}
    if return_live_stats and isinstance(res.get("live_stats"), dict):
        live_summary = {lk: round(float(lv.detach().cpu().float().mean().item()), 5) for lk, lv in res["live_stats"].items()}
        live_summary["live_ticks"] = int(eff_ticks)

    dev_stats = measure_v5_live_diagnostics(
        dev_b, pond_batch=(pb_dev if run_live_diag else None), world_id=wid,
        body_mode=eff_body, act_mode=act_mode, wire_mode=wire_mode,
        diag_ticks=diag_ticks, backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials,
    )
    for lk, lv in live_summary.items():
        dev_stats[lk] = lv

    out: dict[str, Any] = dict(res)
    out.update({
        "summary": summary, "world_means": world_means, "per_rep_world": per_rep_world,
        "live_stats": res.get("live_stats", live_summary), "live_summary": live_summary,
        "live_ticks": int(eff_ticks),
        "dev_stats": dev_stats, "backend": res.get("backend", backend),
    })
    return out


def _resolve_arm_full(
    *,
    arm: str | None = None,
    world_id: str | None = None,
    op_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int | None = None,
) -> dict[str, Any]:
    has_arm = arm is not None and bool(str(arm).strip())
    if has_arm:
        sp = parse_v5_arm(arm)
        wid = sp.world_id if world_id is None else str(world_id).strip()
        oid = sp.op_id if op_id is None else str(op_id).strip()
        b_in = sp.body_mode if body_mode is None else body_mode
        a_in = sp.act_mode if act_mode is None else act_mode
        w_in = sp.wire_mode if wire_mode is None else wire_mode
        p_in = sp.plast_mode if plast_mode is None else plast_mode
    else:
        wid = "pond_v5" if world_id is None else str(world_id).strip()
        if op_id is None:
            oid = "ga_spatial" if wid == "pond_satiety" else ("ga_natural" if wid == "pond_homeostat" else "meta4i_v3")
        else:
            oid = str(op_id).strip()
        is_fish_only = wid in ("pond_homeostat", "pond_satiety")
        b_in = ("fish" if is_fish_only else "jelly") if body_mode is None else body_mode
        a_in = ("postanh" if is_fish_only else "bitanh") if act_mode is None else act_mode
        w_in = ("rewire" if is_fish_only else "static") if wire_mode is None else wire_mode
        p_in = "glu4" if plast_mode is None else plast_mode

    b_name, b_id = normalize_body_mode(b_in)
    a_name, a_id = normalize_act_mode(a_in)
    w_name, w_id = normalize_wire_mode(w_in)
    p_name, p_id = normalize_plast_mode(p_in)
    if wid == "pond_satiety":
        derived_tag = f"v52_{b_name}_{a_name}_{w_name}"
    elif wid == "pond_homeostat":
        derived_tag = f"v51_{b_name}_{a_name}_{w_name}"
    else:
        derived_tag = f"v5_{b_name}_{a_name}_{w_name}"
    if has_arm and (b_name == sp.body_mode and a_name == sp.act_mode and w_name == sp.wire_mode and wid == sp.world_id):
        arm_tag = str(arm).strip().lower()
    else:
        arm_tag = derived_tag
    validate_compatibility(BRAIN_SPEC, get_world(wid).spec, body=b_name)
    return {
        "arm": arm_tag, "world_id": wid, "op_id": oid,
        "body_name": b_name, "body_id": b_id,
        "act_name": a_name, "act_id": a_id,
        "wire_name": w_name, "wire_id": w_id,
        "plast_name": p_name, "plast_id": p_id,
    }


@torch.no_grad()
def evaluate_v5_full(
    genome: torch.Tensor,
    *,
    arm: str | None = None,
    world_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    eval_seeds: Sequence[int] | None = None,
    world_seeds: Sequence[int] | None = None,
    eval_reps: int = 4,
    abl_reps: int = 2,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    diag_ticks: int = 240,
    run_ablations: bool = True,
    run_audits: bool = True,
    run_glu4_audit: bool = True,
    run_broadcast_audit: bool = True,
    run_adult_conv: bool = True,
    run_live_diag: bool = True,
    verify_world_baselines: bool = False,
    traj_stride: int = 10,
    traj_worlds: int = 4,
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Full held-out benchmark evaluation + complete paired causal ablations + audits for `pond_v5`, `pond_homeostat`, or `pond_satiety`."""
    enforce_pure_fp32()
    t0 = time.perf_counter()
    cfg = _resolve_arm_full(
        arm=arm, world_id=world_id, body_mode=body_mode, act_mode=act_mode,
        wire_mode=wire_mode, plast_mode=plast_mode,
    )
    wid = cfg["world_id"]
    w_entry = get_world(wid)
    b_name, b_id = cfg["body_name"], cfg["body_id"]
    a_name, a_id = cfg["act_name"], cfg["act_id"]
    w_name, w_id = cfg["wire_name"], cfg["wire_id"]
    p_name, p_id = cfg["plast_name"], cfg["plast_id"]

    dev = resolve_device_or_auto(device)
    g = canonicalize_v5_genome(genome.to(dtype=torch.float32).detach().cpu().reshape(V5_DIM))
    default_seeds = (
        V52_EVAL_WORLD_SEEDS if wid == "pond_satiety"
        else (V51_EVAL_WORLD_SEEDS if wid == "pond_homeostat" else EVAL_WORLD_SEEDS)
    )
    seeds_l = [int(s) for s in (world_seeds if world_seeds is not None else (eval_seeds if eval_seeds is not None else default_seeds))]
    eff_t = int(total_ticks)

    pols = _balanced_polarities(wid, len(seeds_l))
    pb_eval = w_entry.build_batch(seeds_l, body_mode=b_name, total_ticks=eff_t, polarities=pols, device=dev)

    e_base = eval_v5_on_pond(
        genome=g, pond_batch=pb_eval, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
        plast_mode=p_id, n_mid=int(n_mid), eval_reps=int(eval_reps), total_ticks=eff_t,
        return_intero_trace=bool(run_ablations), return_traj_stride=0,
        return_live_stats=bool(run_live_diag or wid in ("pond_homeostat", "pond_satiety")),
        run_live_diag=bool(run_live_diag), diag_ticks=int(diag_ticks),
        chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend, device=dev,
    )

    if wid in ("pond_homeostat", "pond_satiety"):
        is_satiety = wid == "pond_satiety"
        summarize_fn = _summarize_satiety_res if is_satiety else _summarize_homeostat_res
        base_metrics = summarize_fn(e_base)
        base_j_vec = e_base["j_life"].detach().cpu()
        eff_ar = max(1, min(int(abl_reps), int(eval_reps)))
        traj_sample: dict[str, Any] | None = None
        if int(traj_stride) > 0 and len(seeds_l) > 0:
            pb_traj1 = w_entry.index_select_batch(pb_eval, torch.arange(1, dtype=torch.long, device=dev))
            e_traj1 = eval_v5_on_pond(
                genome=g, pond_batch=pb_traj1, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
                plast_mode=p_id, n_mid=int(n_mid), eval_reps=1, total_ticks=eff_t,
                return_traj_stride=int(traj_stride), chunk_trials=chunk_trials,
                gpu_profile=gpu_profile, backend=backend, device=dev,
            )
            if "traj" in e_traj1:
                traj_sample = {k: v[0].detach().cpu().tolist() for k, v in e_traj1["traj"].items()}
        out: dict[str, Any] = {
            "arm": cfg["arm"], "world_id": wid, "act_mode": a_name, "body_mode": b_name,
            "wire_mode": w_name, "n_mid": int(n_mid), "total_ticks": eff_t,
            "n_worlds": len(seeds_l), "eval_reps": int(eval_reps), "abl_reps": int(eff_ar),
            "config": {
                "arm": cfg["arm"], "world_id": wid, "body_mode": b_name, "body_mode_id": b_id,
                "act_mode": a_name, "act_mode_id": a_id, "wire_mode": w_name, "wire_mode_id": w_id,
                "rewire_mode": (w_id == V5_WIRE_REWIRE), "plast_mode": p_name, "plast_mode_id": p_id,
                "genome_dim": V5_DIM, "n_mid": int(n_mid), "a_ports": V5_A_PORTS, "g_glob": V5_G_GLOB, "n_out": V5_N_OUT,
                "total_ticks": eff_t, "eval_seeds": seeds_l, "polarities": pols,
                "eval_reps": int(eval_reps), "abl_reps": int(eff_ar),
            },
            "baseline": base_metrics, "j_life_mean": base_metrics["J_life"],
            "j_life": base_metrics["J_life"],
            "j_life_std": round(float(base_j_vec.std(unbiased=False).item()), 6),
            "summary": e_base["summary"], "world_means": e_base["world_means"],
            "live_diagnostics": e_base["dev_stats"],
            "traj_sample": traj_sample,
            "raw_genome": g.tolist(),
        }
        if verify_world_baselines and w_entry.verify_baselines is not None:
            out["world_baselines"] = _call_with_supported_kwargs(
                w_entry.verify_baselines,
                world_seeds=seeds_l,
                total_ticks=eff_t,
                device=dev,
                verbose=False,
            )

        if run_ablations:
            n_abl_b = eff_ar * len(seeds_l)
            base_abl_j = base_j_vec[:n_abl_b]
            rng_shuf = np.random.default_rng(20261217)
            intero_src = e_base["intero_trace"][:n_abl_b].detach().cpu().numpy()
            shuf_np = np.empty_like(intero_src)
            for r_i in range(intero_src.shape[0]):
                shuf_np[r_i] = intero_src[r_i, rng_shuf.permutation(intero_src.shape[1]), :]
            shuf_ext = torch.from_numpy(shuf_np).to(device=dev, dtype=torch.float32)

            ctx_key = "omit_satiety" if is_satiety else "omit_ctx"
            ctx_kw = {"omit_satiety": True} if is_satiety else {"omit_ctx": True}
            abl_specs: dict[str, dict[str, Any]] = {
                "no_plast": {"no_plast": True},
                "freeze_mid_plast": {"freeze_mid_plast": True},
                "shuf_intero": {"shuf_intero_ext": shuf_ext},
                "omit_intero": {"omit_intero": True},
                ctx_key: ctx_kw,
                "omit_body": {"omit_body": True},
                "zero_glob": {"zero_glob": True},
                "zero_semi": {"zero_semi": True},
                "no_rewire": {"no_rewire": True},
                "ablate_inhib": {"ablate_inhib": True},
                "omit_sens": {"omit_sens": True},
                "euclid_topo": {"euclid_topo": True, "zero_birth_mu": True},
                "zero_h_mid": {"zero_h_mid": True},
            }
            abl_order = V52_ABLATIONS if is_satiety else V51_ABLATIONS
            abl_results: dict[str, dict[str, Any]] = {}
            raw_pvals: dict[str, float] = {}
            base_abl_mean = float(base_abl_j.mean().item())
            base_world_means = base_abl_j.reshape(eff_ar, len(seeds_l)).mean(dim=0).numpy().astype(np.float64)
            for aname in abl_order:
                r_ab = eval_v5_on_pond(
                    genome=g, pond_batch=pb_eval, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
                    plast_mode=p_id, n_mid=int(n_mid), eval_reps=eff_ar, total_ticks=eff_t,
                    return_live_stats=True, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
                    backend=backend, device=dev, **abl_specs[aname],
                )
                ab_j = r_ab["j_life"].detach().cpu()
                ab_mean = float(ab_j.mean().item())
                delta = base_abl_mean - ab_mean
                win_frac = float((base_abl_j > ab_j).to(torch.float32).mean().item())
                ab_wm = ab_j.reshape(eff_ar, len(seeds_l)).mean(dim=0).numpy().astype(np.float64)
                p_ex = float(cstats.exact_paired_sign_perm_pvalue(base_world_means - ab_wm))
                raw_pvals[aname] = p_ex
                abl_results[aname] = {
                    **summarize_fn(r_ab),
                    "base_j_life": round(base_abl_mean, 6), "abl_j_life": round(ab_mean, 6),
                    "delta_j_life": round(delta, 6),
                    "ratio_j_life": round(ab_mean / base_abl_mean if abs(base_abl_mean) > 1e-8 else 0.0, 5),
                    "paired_win_frac": round(win_frac, 4), "p_exact": round(p_ex, 6),
                }
            for aname, ph in cstats.holm_bonferroni_adjust(raw_pvals).items():
                abl_results[aname]["p_holm"] = round(float(ph), 6)
            out["ablations"] = abl_results

        if run_audits:
            out["glu4_audit"] = compute_v5_glu4_audit(
                g, pond_batch=pb_eval if run_glu4_audit else None, world_id=wid,
                body_mode=b_id, act_mode=a_id, wire_mode=w_id, n_mid=int(n_mid),
                gate_ticks=min(int(diag_ticks), eff_t), device=dev,
            )
            b_aud = compute_v5_broadcast_audit(
                g, pond_batch=pb_eval if run_broadcast_audit else None, world_id=wid,
                body_mode=b_id, act_mode=a_id, wire_mode=w_id, n_mid=int(n_mid),
                audit_ticks=min(max(int(diag_ticks), 2000 if is_satiety else 240), eff_t),
                backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials, device=dev,
            )
            out["broadcast_audit"] = b_aud
            out["nuclei_audit"] = b_aud["nuclei_audit"]
            if run_adult_conv:
                out["adult_convergence"] = compute_v5_adult_convergence_profile(
                    genome=g, pond_batch=pb_eval, world_id=wid, body_mode=b_id, act_mode=a_id,
                    wire_mode=w_id, plast_mode=p_id, n_mid=int(n_mid), total_ticks=eff_t,
                    n_segments=12, backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials, device=dev,
                )
        out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
        return out

    # Standard PondWorld-V5 full evaluation (14 conditions incl. baseline)
    glu4_audit = (
        compute_v5_glu4_audit(
            g, pond_batch=pb_eval if run_glu4_audit else None, world_id=wid,
            body_mode=b_id, act_mode=a_id, wire_mode=w_id, n_mid=int(n_mid),
            gate_ticks=min(int(diag_ticks), eff_t), device=dev if run_glu4_audit else "cpu",
        )
    )
    broadcast_audit = compute_v5_broadcast_audit(
        g, pond_batch=(pb_eval if run_broadcast_audit else None), world_id=wid,
        body_mode=b_id, act_mode=a_id, wire_mode=w_id, n_mid=int(n_mid),
        audit_ticks=min(max(int(diag_ticks), 480), eff_t),
        backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials, device=dev,
    )

    out = {
        "config": {
            "arm": cfg["arm"], "world_id": wid, "body_mode": b_name, "body_mode_id": b_id,
            "act_mode": a_name, "act_mode_id": a_id, "wire_mode": w_name, "wire_mode_id": w_id,
            "rewire_mode": (w_id == V5_WIRE_REWIRE), "plast_mode": p_name, "plast_mode_id": p_id,
            "genome_dim": V5_DIM, "n_mid": int(n_mid), "a_ports": V5_A_PORTS, "g_glob": V5_G_GLOB, "n_out": V5_N_OUT,
            "total_ticks": eff_t, "eval_seeds": seeds_l, "polarities": pols,
            "eval_reps": int(eval_reps), "abl_reps": int(abl_reps),
        },
        "primary_metric": "j_life",
        "j_life": e_base["summary"]["j_life"]["mean"],
        "eval_7200": e_base["summary"],
        "summary": e_base["summary"],
        "world_means": {k: [round(v, 5) for v in vs] for k, vs in e_base["world_means"].items()},
        "dev_stats": e_base["dev_stats"],
        "live_stats": e_base["live_summary"],
        "glu4_audit": glu4_audit,
        "broadcast_audit": broadcast_audit,
        "nuclei_audit": broadcast_audit["nuclei_audit"],
        "raw_genome": [round(float(x), 6) for x in g.tolist()],
    }
    for dk in (
        "node_frac", "all_node_frac", "mot_types", "glob_types", "mot_inhib_frac",
        "edge_frac", "sens_edge_frac", "active_s2m_node_counts", "s2m_total_active",
        "alive_frac", "firing_density", "always_1_frac", "sat_frac", "neg_neg_frac",
        "dw_active_frac", "mot_dead_port_frac", "mot_alive_frac", "ctx_sens_diff",
        "rewire_cnt", "rewire_to_active", "rewire_to_active_rate",
        "active_pos", "silent_zero", "final_active_pos", "final_silent_zero",
    ):
        if dk in e_base["dev_stats"]:
            out[dk] = e_base["dev_stats"][dk]

    if run_ablations:
        n_w = len(seeds_l)
        eff_ar = min(int(abl_reps), int(eval_reps))
        base_jl_abl = np.mean(np.asarray(e_base["per_rep_world"]["j_life"][:eff_ar], dtype=np.float64), axis=0)
        base_fog_abl = np.mean(np.asarray(e_base["per_rep_world"]["fog_score"][:eff_ar], dtype=np.float64), axis=0)
        base_rev_abl = np.mean(np.asarray(e_base["per_rep_world"]["revisit_240"][:eff_ar], dtype=np.float64), axis=0)

        intero_base = e_base["intero_trace"][: eff_ar * n_w].detach().clone()
        shuf_intero = torch.empty_like(intero_base)
        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(seed_tag))
        for row_i in range(eff_ar * n_w):
            p_t = torch.randperm(int(intero_base.shape[1]), generator=perm_gen).to(device=intero_base.device)
            shuf_intero[row_i] = intero_base[row_i, p_t, :]

        abl_specs_v5: dict[str, dict[str, Any]] = {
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
        abl_out: dict[str, Any] = {}
        raw_pvals = {}
        for aname, kw in abl_specs_v5.items():
            er = eval_v5_on_pond(
                genome=g, pond_batch=pb_eval, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
                plast_mode=p_id, n_mid=int(n_mid), eval_reps=eff_ar, total_ticks=eff_t,
                run_live_diag=False, return_live_stats=False, chunk_trials=chunk_trials,
                gpu_profile=gpu_profile, backend=backend, device=dev, **kw,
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
        for aname, ph in cstats.holm_bonferroni_adjust(raw_pvals).items():
            abl_out[aname]["p_holm"] = round(float(ph), 6)
        out["ablations"] = abl_out
        out["ablations_7200"] = abl_out

    if int(traj_stride) > 0 and int(traj_worlds) > 0:
        n_tw = min(int(traj_worlds), len(seeds_l))
        pb_tw = w_entry.index_select_batch(pb_eval, torch.arange(n_tw, dtype=torch.long, device=dev))
        e_traj = eval_v5_on_pond(
            genome=g, pond_batch=pb_tw, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
            plast_mode=p_id, n_mid=int(n_mid), eval_reps=1, total_ticks=eff_t,
            return_traj_stride=int(traj_stride), chunk_trials=chunk_trials,
            gpu_profile=gpu_profile, backend=backend, device=dev,
        )
        if "traj" in e_traj:
            snap = _compact_traj_dict(
                e_traj["traj"], world_seeds=seeds_l[:n_tw], polarities=pols[:n_tw],
                stride=int(traj_stride), total_ticks=eff_t, max_worlds=n_tw,
            )
            snap["schema"] = "celltype_v5_traj_snapshot_v1"
            out["traj_snapshot"] = snap

    if run_audits and run_adult_conv:
        out["adult_convergence"] = compute_v5_adult_convergence_profile(
            genome=g, pond_batch=pb_eval, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
            plast_mode=p_id, n_mid=int(n_mid), total_ticks=eff_t, n_segments=12,
            backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials, device=dev,
        )
    if verify_world_baselines and w_entry.verify_baselines is not None:
        out["world_baselines"] = _call_with_supported_kwargs(
            w_entry.verify_baselines,
            world_seeds=seeds_l,
            total_ticks=eff_t,
            device=dev,
            verbose=False,
        )
    out["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


def evaluate_v51_full(genome: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
    """Backward-compatible alias evaluating `genome` on `pond_homeostat`."""
    kwargs.setdefault("world_id", "pond_homeostat")
    kwargs.setdefault("world_seeds", V51_EVAL_WORLD_SEEDS)
    return evaluate_v5_full(genome, **kwargs)


def evaluate_v52_full(genome: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper evaluating `genome` on `pond_satiety`."""
    kwargs.setdefault("world_id", "pond_satiety")
    kwargs.setdefault("world_seeds", V52_EVAL_WORLD_SEEDS)
    return evaluate_v5_full(genome, **kwargs)


@torch.no_grad()
def run_v5_extra_exams(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    world_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    eval_seeds: Sequence[int] | None = None,
    eval_reps: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    long_ticks: int = 14400,
    lesion_frac: float = 0.25,
    scale_mids: Sequence[int] = (384, 768, 1152),
    seed_tag: int = 0,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Run extended exams: brain scaling (`384/768/1152`), cross-body (if supported), `2x` horizon, 25% lesion."""
    enforce_pure_fp32()
    t0 = time.perf_counter()
    cfg = _resolve_arm_full(
        arm=arm, world_id=world_id, body_mode=body_mode, act_mode=act_mode,
        wire_mode=wire_mode, plast_mode=plast_mode,
    )
    wid = cfg["world_id"]
    w_entry = get_world(wid)
    b_name, b_id = cfg["body_name"], cfg["body_id"]
    a_name, a_id = cfg["act_name"], cfg["act_id"]
    w_name, w_id = cfg["wire_name"], cfg["wire_id"]
    p_name, p_id = cfg["plast_name"], cfg["plast_id"]

    dev = resolve_device_or_auto(device)
    g = canonicalize_v5_genome(genome.to(dtype=torch.float32).detach().cpu().reshape(V5_DIM))
    default_seeds = (
        V52_EVAL_WORLD_SEEDS if wid == "pond_satiety"
        else (V51_EVAL_WORLD_SEEDS if wid == "pond_homeostat" else EVAL_WORLD_SEEDS)
    )
    seeds_l = [int(s) for s in (eval_seeds if eval_seeds is not None else default_seeds)]
    pols = _balanced_polarities(wid, len(seeds_l))

    pb_native = w_entry.build_batch(seeds_l, body_mode=b_name, total_ticks=int(total_ticks), polarities=pols, device=dev)
    scale_res: dict[str, Any] = {}
    base_768_jl: float | None = None
    base_native_wm: np.ndarray | None = None
    for nm in scale_mids:
        e_nm = eval_v5_on_pond(
            genome=g, pond_batch=pb_native, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
            plast_mode=p_id, n_mid=int(nm), eval_reps=int(eval_reps), total_ticks=int(total_ticks),
            return_live_stats=True, chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend, device=dev,
        )
        jl_val = float(e_nm["summary"]["j_life"]["mean"])
        if int(nm) == DEFAULT_N_MID:
            base_768_jl = jl_val
        if int(nm) == int(n_mid):
            base_native_wm = np.asarray(e_nm["world_means"]["j_life"], dtype=np.float64)
        scale_res[str(int(nm))] = {
            "n_mid": int(nm), "j_life": jl_val, "J_life": jl_val,
            "s0_score": e_nm["summary"]["s0_score"]["mean"], "s1_score": e_nm["summary"]["s1_score"]["mean"],
            **({"s2_score": e_nm["summary"]["s2_score"]["mean"]} if "s2_score" in e_nm["summary"] else {}),
            **({"s3_score": e_nm["summary"]["s3_score"]["mean"]} if "s3_score" in e_nm["summary"] else {}),
            "revisit_240": e_nm["summary"]["revisit_240"]["mean"],
            **({"flip_240": e_nm["summary"]["flip_240"]["mean"]} if "flip_240" in e_nm["summary"] else {}),
            **({"fog_score": e_nm["summary"]["fog_score"]["mean"]} if "fog_score" in e_nm["summary"] else {}),
            **({"clear_score": e_nm["summary"]["clear_score"]["mean"]} if "clear_score" in e_nm["summary"] else {}),
            "node_frac": e_nm["dev_stats"]["node_frac"],
            "mot_types": e_nm["dev_stats"]["mot_types"],
            "glob_types": e_nm["dev_stats"]["glob_types"],
            "active_s2m_node_counts": e_nm["dev_stats"]["active_s2m_node_counts"],
            "s_out_min": e_nm["dev_stats"]["s_out_min"],
            "s_to_m_shortcuts": e_nm["dev_stats"]["s_to_m_shortcuts"],
            "live_stats": e_nm["live_summary"], "summary": e_nm["summary"],
        }
    if base_768_jl is not None:
        for blk in scale_res.values():
            blk["delta_vs_768"] = round(float(blk["j_life"]) - base_768_jl, 5)

    cross_res: dict[str, Any] | None = None
    if len(w_entry.spec.supported_bodies) > 1:
        other_body_id = 1 - b_id
        other_body_name = BODY_MODE_NAMES[other_body_id]
        pb_cross = w_entry.build_batch(seeds_l, body_mode=other_body_name, total_ticks=int(total_ticks), polarities=pols, device=dev)
        e_cross = eval_v5_on_pond(
            genome=g, pond_batch=pb_cross, world_id=wid, body_mode=other_body_id, act_mode=a_id, wire_mode=w_id,
            plast_mode=p_id, n_mid=int(n_mid), eval_reps=int(eval_reps), total_ticks=int(total_ticks),
            return_live_stats=True, chunk_trials=chunk_trials, gpu_profile=gpu_profile, backend=backend, device=dev,
        )
        cross_jl = e_cross["summary"]["j_life"]["mean"]
        cross_res = {
            "source_body": b_name, "target_body": other_body_name,
            "j_life": cross_jl, "J_life": cross_jl,
            "live_stats": e_cross["live_summary"], "summary": e_cross["summary"],
        }

    pb_long = w_entry.build_batch(seeds_l, body_mode=b_name, total_ticks=int(long_ticks), polarities=pols, device=dev)
    e_long = eval_v5_on_pond(
        genome=g, pond_batch=pb_long, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
        plast_mode=p_id, n_mid=int(n_mid), eval_reps=min(2, int(eval_reps)), total_ticks=int(long_ticks),
        return_rew_trace=True, return_live_stats=True, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        backend=backend, device=dev,
    )
    half_t = int(long_ticks) // 2
    rt_long = e_long["rew_trace"]
    first_h = round(float(rt_long[:, :half_t].float().mean().item()), 5) if half_t > 0 else 0.0
    second_h = round(float(rt_long[:, half_t:].float().mean().item()), 5) if half_t < int(long_ticks) else 0.0
    long_jl = e_long["summary"]["j_life"]["mean"]
    long_res = {
        "total_ticks": int(long_ticks), "j_life": long_jl, "J_life": long_jl,
        "first_half_score": first_h, "second_half_score": second_h, "second_minus_first": round(second_h - first_h, 5),
        "live_stats": e_long["live_summary"], "summary": e_long["summary"],
    }

    b_les = len(seeds_l) * int(eval_reps)
    n_les = max(1, int(round(float(lesion_frac) * int(n_mid))))
    l_gen = torch.Generator(device="cpu").manual_seed(777_000 + int(seed_tag) * 97 + int(n_mid))
    l_mask = torch.zeros((b_les, int(n_mid)), dtype=torch.bool)
    for bi in range(b_les):
        l_mask[bi, torch.randperm(int(n_mid), generator=l_gen)[:n_les]] = True
    e_les = eval_v5_on_pond(
        genome=g, pond_batch=pb_native, world_id=wid, body_mode=b_id, act_mode=a_id, wire_mode=w_id,
        plast_mode=p_id, n_mid=int(n_mid), eval_reps=int(eval_reps), total_ticks=int(total_ticks),
        lesion_mask=l_mask.to(device=dev), return_live_stats=True, chunk_trials=chunk_trials,
        gpu_profile=gpu_profile, backend=backend, device=dev,
    )
    les_wm = np.asarray(e_les["world_means"]["j_life"], dtype=np.float64)
    les_jl = e_les["summary"]["j_life"]["mean"]
    les_res: dict[str, Any] = {
        "lesion_frac": float(lesion_frac), "n_lesioned": int(n_les),
        "j_life": les_jl, "J_life": les_jl,
        "live_stats": e_les["live_summary"], "summary": e_les["summary"],
    }
    if base_native_wm is not None:
        diff_les = les_wm - base_native_wm
        les_res["delta_vs_intact"] = round(float(diff_les.mean()), 5)
        les_res["p_exact_vs_intact"] = round(float(cstats.exact_paired_sign_perm_pvalue(diff_les)), 6)
        base_m = float(base_native_wm.mean())
        les_res["retention_ratio"] = round(float(les_wm.mean()) / base_m, 5) if base_m > 1e-6 else None

    return {
        "arm": cfg["arm"], "world_id": wid, "body": b_name, "act": a_name, "wire": w_name, "plast": p_name,
        "n_mid": int(n_mid), "brain_scaling": scale_res, "cross_body": cross_res,
        "extended_life": long_res, "lesion_25": les_res, "wall_sec": round(time.perf_counter() - t0, 2),
    }


def run_v51_extra_exams(genome: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
    """Backward-compatible alias running extended exams on `pond_homeostat`."""
    kwargs.setdefault("world_id", "pond_homeostat")
    kwargs.setdefault("eval_seeds", V51_EVAL_WORLD_SEEDS)
    return run_v5_extra_exams(genome=genome, **kwargs)


def run_v52_extra_exams(genome: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper running extended exams on `pond_satiety`."""
    kwargs.setdefault("world_id", "pond_satiety")
    kwargs.setdefault("eval_seeds", V52_EVAL_WORLD_SEEDS)
    return run_v5_extra_exams(genome=genome, **kwargs)


# ---------------------------------------------------------------------------
# Orthogonal Training Entry (`train_v5_arm` via `validate_compatibility` + `ops.run_op`)
# ---------------------------------------------------------------------------


def train_v5_arm(
    *,
    arm: str | None = None,
    world_id: str | None = None,
    op_id: str | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int | None = None,
    train_seed: int = 0,
    evo_gens: int | None = None,
    n_pop: int = 192,
    n_dev: int = 4,
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V5_T_TOTAL,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    resume: bool = True,
    log_every: int = 5,
    milestone_gens: Sequence[int] | None = None,
    milestone_dir: Path | str | None = None,
    milestone_cb: Any | None = None,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train a 412D V5/V5.1/V5.2 arm on any compatible world using any registered black-box optimizer."""
    enforce_pure_fp32()
    cfg = _resolve_arm_full(
        arm=arm, world_id=world_id, op_id=op_id, body_mode=body_mode,
        act_mode=act_mode, wire_mode=wire_mode, plast_mode=plast_mode,
    )
    wid = cfg["world_id"]
    eff_op = cfg["op_id"]
    b_name, b_id = cfg["body_name"], cfg["body_id"]
    a_name, a_id = cfg["act_name"], cfg["act_id"]
    w_name, w_id = cfg["wire_name"], cfg["wire_id"]
    p_name, p_id = cfg["plast_name"], cfg["plast_id"]
    arm_key = cfg["arm"]

    w_entry = get_world(wid)
    validate_compatibility(BRAIN_SPEC, w_entry.spec, body=b_name)

    dev = torch.device("cuda" if (torch.cuda.is_available() and backend != "torch") else "cpu") if device is None else torch.device(device)
    eff_gens = int(evo_gens) if evo_gens is not None else (
        V52_DEFAULT_EVO_GENS if wid == "pond_satiety"
        else (V51_DEFAULT_EVO_GENS if wid == "pond_homeostat" else V5_DEFAULT_EVO_GENS)
    )
    eff_ticks = int(total_ticks)

    low, high = make_wide_v5_bounds(a_name)
    block_slices, core_blocks, whole_blocks = get_v5_blocks(p_name)

    eff_state_out = Path(state_out) if state_out is not None else None
    default_ms = (
        V52_MILESTONE_GENS if wid == "pond_satiety"
        else (V51_MILESTONE_GENS if wid == "pond_homeostat" else V5_MILESTONE_GENS)
    )
    req_ms = default_ms if milestone_gens is None else milestone_gens
    eff_ms_gens = tuple(sorted(set(int(g) for g in req_ms if 1 <= int(g) <= eff_gens)))
    eff_ms_dir: Path | None = (
        Path(milestone_dir)
        if milestone_dir is not None
        else (eff_state_out.parent if eff_state_out is not None else None)
    )
    saved_milestones: list[dict[str, Any]] = []

    val_seeds = (
        V52_VAL_DEV_SEEDS if wid == "pond_satiety"
        else (V51_VAL_DEV_SEEDS if wid == "pond_homeostat" else VAL_DEV_SEEDS)
    )
    pond_cache: OrderedDict[tuple[tuple[int, ...], int, str], Any] = OrderedDict()

    def _get_pond_for_seeds(seeds: Sequence[int], ticks_req: int) -> Any:
        s_tup = tuple(int(s) for s in seeds)
        ck = (s_tup, int(ticks_req), str(dev))
        if ck in pond_cache:
            pond_cache.move_to_end(ck)
            return pond_cache[ck]
        pols = _balanced_polarities(wid, len(s_tup))
        pb = w_entry.build_batch(list(s_tup), body_mode=b_name, total_ticks=int(ticks_req), polarities=pols, device=dev)
        pond_cache[ck] = pb
        while len(pond_cache) > 8:
            pond_cache.popitem(last=False)
        return pb

    def _build_stream(
        gen_i: int,
        seeds: Sequence[int],
        split_name: str,
        ticks_req: int,
        dev_arg: Any = None,
    ) -> Any:
        _ = (gen_i, split_name, dev_arg)
        return _get_pond_for_seeds(seeds, int(ticks_req) if int(ticks_req) > 0 else eff_ticks)

    def _eval_batch(
        cand_x: torch.Tensor,
        pond_dev: Any = None,
        b_seeds: Sequence[int] | None = None,
        gen_idx: int = 0,
        total_ticks_override: int | None = None,
    ) -> torch.Tensor:
        if isinstance(pond_dev, (int, np.integer)) and b_seeds is None:
            g = int(pond_dev)
            pond_dev = None
            eff_b = (
                [8_000 + int(train_seed) * 100 + r * 101 for r in range(8)]
                if g > eff_gens
                else [6_000 + int(train_seed) * 100 + g * 17]
            )
        else:
            g = int(gen_idx)
            if b_seeds is not None:
                eff_b = [int(x) for x in b_seeds]
            else:
                eff_b = (
                    [8_000 + int(train_seed) * 100 + r * 101 for r in range(8)]
                    if g > eff_gens
                    else [6_000 + int(train_seed) * 100 + g * 17]
                )

        ticks_use = int(total_ticks_override) if total_ticks_override is not None else eff_ticks
        pb = pond_dev
        if pb is None:
            if g > eff_gens:
                w_seeds = list(val_seeds[:8]) if wid in ("pond_homeostat", "pond_satiety") else list(val_seeds)
            else:
                w_seeds = dynamic_dev_seeds(int(train_seed), g, int(n_dev))
            pb = _get_pond_for_seeds(w_seeds, ticks_use)

        return eval_v5_candidates(
            cand_vecs=cand_x, pond_batch_dev=pb, birth_seeds_reps=list(eff_b), world_id=wid,
            body_mode=b_id, act_mode=a_id, wire_mode=w_id, plast_mode=p_id,
            n_mid=int(n_mid), total_ticks=ticks_use, chunk_trials=chunk_trials,
            gpu_profile=gpu_profile, backend=backend, device=dev,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        rep_c = canonicalize_v5_genome(rep_x)
        db = decode_v5_genomes(rep_c)
        dev_rep = develop_v5_batch(
            rep_c, birth_seeds=[42], n_mid=int(n_mid), body_mode=b_id,
            act_mode=a_id, wire_mode=w_id, plast_mode=p_id, device=torch.device("cpu"),
        )
        dstats = measure_v5_live_diagnostics(dev_rep, pond_batch=None, world_id=wid)
        nf, ef, s2m = dstats["node_frac"], dstats["edge_frac"], dstats["active_s2m_node_counts"]
        mt, gt = dstats["mot_types"], dstats["glob_types"]
        b_stds = [round(float(pop_stack[:, sl].std(dim=0).mean().item()), 4) for sl in block_slices]
        glu4_exc_n = round(float(torch.linalg.vector_norm(db["plast_w"][0]).item()), 4)
        glu4_inh_n = round(float(torch.linalg.vector_norm(db["plast_w"][1]).item()), 4)
        glu4_n = round(float(torch.linalg.vector_norm(db["plast_w"]).item()), 4)
        film_n = round(float(torch.linalg.vector_norm(db["W_film"]).item()), 4)
        nuc_mux = [round(float(x), 3) for x in db["nuc_mu"][:, 0].tolist()]
        nuc_ent = round(_compute_nuc_ent(dev_rep["fg_quotas"][0]), 4)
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
            "glu4_norm": glu4_n, "glu4_exc_norm": glu4_exc_n, "glu4_inhib_norm": glu4_inh_n,
            "film_norm": film_n, "block_stds": b_stds,
            "node_frac": nf, "edge_frac": ef, "mot_types": mt, "glob_types": gt,
            "active_s2m_node_counts": s2m, "s2m_total_active": dstats["s2m_total_active"],
            "nuc_mu_x": nuc_mux,
            "nuc_quotas": [int(x) for x in dev_rep["fg_quotas"][0].tolist()], "nuc_ent": nuc_ent,
        }
        summary_line = (
            f"swE={fields['exc_sigma_w0']:.2g} luE={fields['exc_lam_u']:.2f} "
            f"sWE={fields['exc_s_W']:.2g} bfe={fields['exc_b_fe']:+.1f} bfW={fields['exc_b_fW']:+.1f} "
            f"gN={glu4_n:.2f} fN={film_n:.2f} nf=[{nf[0]:.2f},{nf[1]:.2f}] ent={nuc_ent:.2f} s2m={s2m[0]}/{s2m[1]}"
        )
        return fields, summary_line

    def _on_milestone(gen_i: int, rep_genome: torch.Tensor, ms_meta: dict[str, Any]) -> None:
        ms_rec: dict[str, Any] = dict(ms_meta)
        rep_can = canonicalize_v5_genome(rep_genome.detach().cpu().clone())
        if eff_ms_dir is not None:
            eff_ms_dir.mkdir(parents=True, exist_ok=True)
            pt_path = eff_ms_dir / f"{arm_key}_s{int(train_seed)}_g{int(gen_i)}.pt"
            _save_atomic_pt(pt_path, {
                "arm": arm_key, "world_id": wid, "op_id": eff_op, "body_mode": b_name, "act_mode": a_name,
                "wire_mode": w_name, "plast_mode": p_name, "train_seed": int(train_seed), "gen": int(gen_i),
                "genome_dim": V5_DIM, "raw_genome": rep_can, "meta": ms_meta,
            })
            ms_rec["ckpt_path"] = str(pt_path)
        saved_milestones.append(ms_rec)
        if milestone_cb is not None:
            milestone_cb(gen_i, rep_can, ms_rec)

    if not bool(resume) and resume_from is None and eff_state_out is not None and eff_state_out.is_file():
        eff_state_out.unlink(missing_ok=True)
    eff_resume = Path(resume_from) if resume_from is not None else (eff_state_out if bool(resume) else None)

    op_res = run_op(
        eff_op,
        init_low=low,
        init_high=high,
        eval_batch_fn=_eval_batch,
        n_pop=int(n_pop),
        n_gens=eff_gens,
        train_seed=int(train_seed),
        canonicalize_fn=canonicalize_v5_genome,
        state_out=eff_state_out,
        resume_from=eff_resume,
        checkpoint_gens=eff_ms_gens,
        checkpoint_hook=_on_milestone,
        arm_tag=arm_key,
        banner_title=f"CELLTYPE V5 ({arm_key} | {wid} | {eff_op})",
        world_tag=wid,
        n_dev=int(n_dev),
        total_ticks=eff_ticks,
        input_mode="true_tick",
        block_slices=block_slices,
        core_block_indices=core_blocks,
        whole_block_indices=whole_blocks,
        force_mix=True,
        gene_uniform_prob=V5_GENE_UNIFORM_PROB,
        whole_swap_prob=V5_WHOLE_SWAP_PROB,
        log_every=int(log_every),
        val_dev_seeds=val_seeds,
        dynamic_dev_seeds_fn=dynamic_dev_seeds,
        decode_summary_fn=_decode_summary,
        build_stream_fn=_build_stream,
        device=dev,
        resume=bool(resume),
        resume_meta={
            "v5_arm": arm_key, "world_id": wid, "op_id": eff_op, "body_mode": b_name,
            "act_mode": a_name, "wire_mode": w_name, "plast_mode": p_name,
            "genome_dim": V5_DIM, "n_mid": int(n_mid), "total_ticks": eff_ticks,
        },
        **op_kwargs,
    )

    selected = canonicalize_v5_genome(op_res.best_genome)
    dev_sel = develop_v5_batch(
        selected, birth_seeds=[42], n_mid=int(n_mid), body_mode=b_id,
        act_mode=a_id, wire_mode=w_id, plast_mode=p_id, device=torch.device("cpu"),
    )
    aud_ticks = min(eff_ticks, 240)
    pb_aud = _get_pond_for_seeds(val_seeds[:2], aud_ticks)
    g_aud = compute_v5_glu4_audit(
        selected, pond_batch=pb_aud, world_id=wid, body_mode=b_id, act_mode=a_id,
        wire_mode=w_id, n_mid=int(n_mid), gate_ticks=aud_ticks, device=dev,
    )
    b_aud = compute_v5_broadcast_audit(
        selected, pond_batch=pb_aud, world_id=wid, body_mode=b_id, act_mode=a_id,
        wire_mode=w_id, n_mid=int(n_mid), audit_ticks=aud_ticks,
        backend=backend, gpu_profile=gpu_profile, chunk_trials=chunk_trials, device=dev,
    )
    tlog = dict(op_res.tlog)
    tlog.update({
        "v5_arm": arm_key,
        **({"v51_arm": arm_key} if wid == "pond_homeostat" else {}),
        **({"v52_arm": arm_key} if wid == "pond_satiety" else {}),
        "world_id": wid, "op_id": eff_op,
        "body_mode": b_name, "act_mode": a_name, "wire_mode": w_name, "plast_mode": p_name,
        "genome_dim": V5_DIM, "n_mid": int(n_mid), "total_ticks": eff_ticks,
        "milestone_gens": list(eff_ms_gens), "milestones": saved_milestones,
        "selected_dev_stats": measure_v5_live_diagnostics(dev_sel, pond_batch=None, world_id=wid),
        "glu4_audit": g_aud,
        "broadcast_audit": b_aud,
        "nuclei_audit": b_aud.get("nuclei_audit"),
        "best_score": float(op_res.best_score),
    })
    return selected, tlog


def train_v51_arm(*, arm: str | None = None, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    """Backward-compatible alias training `pond_homeostat` via `ga_natural`."""
    kwargs.setdefault("world_id", "pond_homeostat")
    kwargs.setdefault("op_id", "ga_natural")
    return train_v5_arm(arm=arm, **kwargs)


def train_v52_arm(*, arm: str | None = None, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    """Convenience wrapper training `pond_satiety` via `ga_spatial`."""
    kwargs.setdefault("world_id", "pond_satiety")
    kwargs.setdefault("op_id", "ga_spatial")
    return train_v5_arm(arm=arm, **kwargs)


def preflight_verify_v5(
    *,
    world_id: str = "pond_v5",
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run kernel resource + CUDA vs PyTorch parity preflight across `world_id` (`'pond_v5'|'pond_homeostat'|'pond_satiety'|'both'|'all'`)."""
    enforce_pure_fp32()
    rep = k_v5.verify_v5_cuda_parity(
        world_id=world_id, device=device, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
    )
    return {"passed": bool(rep["passed"]), "parity_report": rep}


def preflight_verify_v52(**kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper running V5.2 (`pond_satiety`) preflight verification."""
    kwargs.setdefault("world_id", "pond_satiety")
    return preflight_verify_v5(**kwargs)


def verify_v5_cuda_parity(**kwargs: Any) -> dict[str, Any]:
    """Delegate parity check directly to `experiments.evo.brains.celltype_v5_kernel.verify_v5_cuda_parity`."""
    return k_v5.verify_v5_cuda_parity(**kwargs)


def verify_v51_cuda_parity(**kwargs: Any) -> dict[str, Any]:
    """Backward-compatible alias verifying `pond_homeostat` parity."""
    kwargs.setdefault("world_id", "pond_homeostat")
    return k_v5.verify_v5_cuda_parity(**kwargs)


def verify_v52_cuda_parity(**kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper verifying `pond_satiety` parity."""
    kwargs.setdefault("world_id", "pond_satiety")
    return k_v5.verify_v5_cuda_parity(**kwargs)


# ---------------------------------------------------------------------------
# BrainSpec & BrainEntry Registration
# ---------------------------------------------------------------------------

BRAIN_SPEC = BrainSpec(
    brain_id="celltype_v5",
    display_name="Celltype V5 / V5.1 / V5.2 (412D 4-GLU Dual-Broadcast + Ring-Rewire)",
    family="celltype",
    version_tag="v5",
    genome_dim=V5_DIM,
    world_kind="pond",
    n_sens_ports=V5_P_SENS,
    n_out_ports=V5_A_PORTS,
    expects_external_r_env=False,
    supported_worlds=("pond_v5", "pond_homeostat", "pond_satiety"),
    supports_bodies=("fish", "jelly"),
    supports_canonicalize=True,
    description=(
        "412D developmental brain with 4 reflected Gaussian nuclei, 8D g_cell, "
        "f_wire ring-rewiring, type-split 4-GLU plasticity, and 2x4 motor/broadcast output wall."
    ),
)


def _v5_entry_bounds(*, act_mode: str | int = "bitanh", **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return make_wide_v5_bounds(act_mode=act_mode)


def _v5_entry_init(*, act_mode: str | int = "bitanh", **_: Any) -> torch.Tensor:
    return init_v5_genome(act_mode=act_mode)


def _v5_entry_decode(genome: torch.Tensor, **_: Any) -> dict[str, Any]:
    return decode_v5_genomes(genome)


def _v5_entry_zero(base_g: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
    return make_v5_zero_degenerate_genome(base_g)


def _v5_entry_develop(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int = 42,
    n_mid: int = DEFAULT_N_MID,
    arm: str | None = None,
    body_mode: str | int | None = None,
    body: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int = "glu4",
    allowed_types: tuple[int, ...] = (0, 1),
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
    **_: Any,
) -> dict[str, Any]:
    sp = parse_v5_arm(arm or "v5_fish_postanh_rewire")
    eff_body = body_mode if body_mode is not None else (body if body is not None else sp.body_mode)
    return develop_v5_batch(
        genomes, birth_seeds=birth_seeds, n_mid=int(n_mid), allowed_types=allowed_types,
        body_mode=eff_body, act_mode=sp.act_mode if act_mode is None else act_mode,
        wire_mode=sp.wire_mode if wire_mode is None else wire_mode, plast_mode=plast_mode,
        euclid_topo=bool(euclid_topo), zero_birth_mu=bool(zero_birth_mu),
        device=device, use_cuda_dev=bool(use_cuda_dev),
    )


def _v5_entry_eval(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: Sequence[int] | None = None,
    pond_batch_dev: Any = None,
    world: Any = None,
    world_id: str | None = None,
    arm: str | None = None,
    body: str | int | None = None,
    body_mode: str | int | None = None,
    act_mode: str | int | None = None,
    wire_mode: str | int | None = None,
    plast_mode: str | int = "glu4",
    allowed_types: tuple[int, ...] = (0, 1),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    eff_wid_str = infer_v5_world_id(pond_batch_dev, world_id, world=world)
    if arm is not None and str(arm).strip():
        eff_act_val = act_mode
        eff_wire_val = wire_mode
    else:
        is_fish_only = eff_wid_str in ("pond_homeostat", "pond_satiety")
        eff_act_val = ("postanh" if is_fish_only else "bitanh") if act_mode is None else act_mode
        eff_wire_val = ("rewire" if is_fish_only else "static") if wire_mode is None else wire_mode
    return eval_v5_candidates(
        cand_vecs, pond_batch_dev=pond_batch_dev, birth_seeds_reps=birth_seeds_reps,
        world_id=world_id, world=world, arm=arm,
        body_mode=body_mode if body_mode is not None else body,
        act_mode=eff_act_val,
        wire_mode=eff_wire_val,
        plast_mode=plast_mode, allowed_types=allowed_types, n_mid=int(n_mid),
        total_ticks=total_ticks, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        backend=backend, device=device,
    )


def _v5_entry_eval_full(*, genome: torch.Tensor, arm: str | None = None, **kwargs: Any) -> dict[str, Any]:
    return _call_with_supported_kwargs(evaluate_v5_full, genome=genome, arm=arm, **kwargs)


def _v5_entry_train(*, arm: str | None = None, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    return train_v5_arm(arm=arm, **kwargs)


BRAIN_ENTRY = _EvoBrainEntry(
    spec=BRAIN_SPEC,
    make_bounds=_v5_entry_bounds,
    init_genome=_v5_entry_init,
    decode_genome=_v5_entry_decode,
    develop_batch=_v5_entry_develop,
    eval_candidates=_v5_entry_eval,
    evaluate_full=_v5_entry_eval_full,
    canonicalize_fn=canonicalize_v5_genome,
    train_arm=_v5_entry_train,
    make_zero_degenerate_genome=_v5_entry_zero,
    arm_specs=COMBINED_ARM_SPECS,
    default_arm="v5_fish_postanh_rewire",
    extra={"version_code": "v5", "supports_v51": True, "supports_v52": True, "legacy_names": ("celltype_v5_model", "celltype_v51_model", "celltype_v52_model")},
)

BRAIN_ENTRIES: tuple[_EvoBrainEntry, ...] = (BRAIN_ENTRY,)


def get_brain_entries() -> tuple[_EvoBrainEntry, ...]:
    """Return `BrainEntry` descriptors provided by `celltype_v5`."""
    return BRAIN_ENTRIES


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unified Celltype Graph V5/V5.1/V5.2 Brain CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Run zero-spill + CUDA parity preflight")
    p_pre.add_argument("--world", type=str, default="both", choices=("pond_v5", "pond_homeostat", "pond_satiety", "both", "all"))
    p_pre.add_argument("--n-mid", type=int, default=192)
    p_pre.add_argument("--n-ticks", type=int, default=96)
    p_pre.add_argument("--gpu-profile", type=str, default="auto")
    p_pre.add_argument("--device", type=str, default="cuda")

    p_tr = sub.add_parser("train", help="Train a 412D arm on pond_v5, pond_homeostat, or pond_satiety with any op")
    p_tr.add_argument("--arm", type=str, default="v5_fish_postanh_rewire")
    p_tr.add_argument("--world", type=str, default=None)
    p_tr.add_argument("--op", type=str, default=None)
    p_tr.add_argument("--train-seed", type=int, default=0)
    p_tr.add_argument("--evo-gens", type=int, default=None)
    p_tr.add_argument("--n-pop", type=int, default=192)
    p_tr.add_argument("--n-dev", type=int, default=4)
    p_tr.add_argument("--n-mid", type=int, default=DEFAULT_N_MID)
    p_tr.add_argument("--total-ticks", type=int, default=V5_T_TOTAL)
    p_tr.add_argument("--device", type=str, default=None)
    p_tr.add_argument("--out-json", type=str, default=None)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "preflight":
        rep = preflight_verify_v5(
            world_id=args.world, device=args.device, n_mid=args.n_mid, n_ticks=args.n_ticks,
            gpu_profile=args.gpu_profile, verbose=True,
        )
        print(_json_sanitize(rep))
    elif args.cmd == "train":
        best_x, tlog = train_v5_arm(
            arm=args.arm, world_id=args.world, op_id=args.op, train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev, n_mid=args.n_mid,
            total_ticks=args.total_ticks, device=args.device,
        )
        if args.out_json:
            _atomic_write_json(Path(args.out_json), {"best_genome": best_x.tolist(), "tlog": tlog})
        print(_json_sanitize(tlog))


__all__ = [
    "BRAIN_SPEC",
    "BRAIN_ENTRY",
    "BRAIN_ENTRIES",
    "get_brain_entries",
    "V5_DIM",
    "V5_K_IN",
    "V5_K_CAND",
    "V5_P_SENS",
    "V5_A_PORTS",
    "V5_G_GLOB",
    "V5_N_OUT",
    "DEFAULT_N_MID",
    "V5_DEFAULT_EVO_GENS",
    "V51_DEFAULT_EVO_GENS",
    "V52_DEFAULT_EVO_GENS",
    "V5_T_TOTAL",
    "V51_T_TOTAL",
    "V52_T_TOTAL",
    "V5_MILESTONE_GENS",
    "V51_MILESTONE_GENS",
    "V52_MILESTONE_GENS",
    "V5_BLOCKS",
    "V5_CORE_BLOCKS",
    "V5_WHOLE_BLOCKS",
    "V5_ABLATIONS",
    "V51_ABLATIONS",
    "V52_ABLATIONS",
    "V5ArmSpec",
    "V51ArmSpec",
    "V52ArmSpec",
    "V5_ARM_SPECS",
    "V51_ARM_SPECS",
    "V52_ARM_SPECS",
    "COMBINED_ARM_SPECS",
    "ALL_V5_ARMS",
    "ALL_V51_ARMS",
    "ALL_V52_ARMS",
    "V5_JELLY_ARMS",
    "V5_FISH_ARMS",
    "V5_STATIC_ARMS",
    "V5_REWIRE_ARMS",
    "EVAL_WORLD_SEEDS",
    "VAL_DEV_SEEDS",
    "V51_EVAL_WORLD_SEEDS",
    "V51_VAL_DEV_SEEDS",
    "V52_EVAL_WORLD_SEEDS",
    "V52_VAL_DEV_SEEDS",
    "parse_v5_arm",
    "parse_v51_arm",
    "parse_v52_arm",
    "normalize_body_mode",
    "normalize_act_mode",
    "normalize_wire_mode",
    "normalize_plast_mode",
    "infer_v5_world_id",
    "get_v5_dim",
    "get_v5_blocks",
    "canonicalize_v5_genome",
    "init_v5_genome",
    "make_v5_zero_degenerate_genome",
    "make_zero_degen_v5_genome",
    "make_wide_v5_bounds",
    "decode_v5_genomes",
    "decode_v5_genome",
    "develop_v5_batch",
    "permute_v5_dev_bufs",
    "_unpack_glu4_params",
    "_glu4_pre_inv_branch",
    "_glu4_step_from_pre_inv",
    "rollout_v5_pytorch",
    "run_v5_rollout",
    "run_v51_rollout",
    "run_v52_rollout",
    "measure_v5_live_diagnostics",
    "compute_v5_glu4_audit",
    "compute_v5_broadcast_audit",
    "compute_v5_adult_convergence_profile",
    "eval_v5_candidates",
    "eval_v51_candidates",
    "eval_v52_candidates",
    "eval_v5_on_pond",
    "evaluate_v5_full",
    "evaluate_v51_full",
    "evaluate_v52_full",
    "run_v5_extra_exams",
    "run_v51_extra_exams",
    "run_v52_extra_exams",
    "train_v5_arm",
    "train_v51_arm",
    "train_v52_arm",
    "preflight_verify_v5",
    "preflight_verify_v52",
    "verify_v5_cuda_parity",
    "verify_v51_cuda_parity",
    "verify_v52_cuda_parity",
]


if __name__ == "__main__":
    main()
