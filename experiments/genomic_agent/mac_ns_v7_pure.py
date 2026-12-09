"""V7 Pure Incompressible MAC Navier-Stokes (`mac_v7_pure` / `mac_v7_leaky` / `mac_v7_leaky_mn`).

Supports:
  - `--input-mode {clamped,pulse}`: sustained sensory input or single-tick (`tau == 0`) pulse injection.
  - `--mem-mode {none,leaky}` (`14D` / `15D`): pure leaky membrane `u^+ = (1 - lam_u)*u + z` and real-time
    eligibility decay `lam_e = lam_e_tick / D`.
  - `--spatial-mode {uniform,multinuclei}` (`51D`): `6x6x6 = 216` fixed-spacing cubic background lattice +
    `552` foreground neurons across `G=3` Gaussian nuclei with full 7 per-neuron spatially RBF-interpolated traits.
  - `--gpu-profile {auto,legacy,sm89,sm120}`: hardware-tuned pure-FP32 NVRTC backends (`sm89` 4060 Ti / `sm120` PRO 6000).

Stripped strictly to the 5 core mechanisms with zero legacy patches:
  1. Pure Euclidean local topology (`N_mid=768, K_SYN=8`, 0 S->M shortcuts) and pure Gaussian birth weights `W_ij(0) ~ N(0, sigma_w0^2)`.
  2. Exact incompressible Chorin projection on a 16x16x16 rigid closed-box MAC grid
     (semi-Lagrangian advection + exp(-nu*dt) damping + unit-dir mid forcing + exact spectral
     viscosity + exact projection `div(v) = q_io - mean(q_io)` with no compressibility c_s/gamma_p).
  3. Half-wave velocity-edge dot weighting `g_{j->i} = max(0, v_i . u_{j->i})` (>90 deg -> 0) and
     zero-bias neural activation `z_i = sum g_{j->i} W_{ij} h_j`, `h_i = max(0, tanh(a_act * u_or_z))`.
  4. Volumetric S/M boundary flow `q_S = cio_sp*max(x,0)+cio_sn*max(-x,0)`, `q_M = cio_m * h_m`.
  5. First-order local plasticity `e_ij <- (1 - lam_e)*e_ij + lam_e * h_i * (g_{j->i} * h_j)`,
     `delta = r - r_bar`, `W_ij <- (1 - lam_w)*W_ij + eta_w * delta * e_ij`.

Also defines `BalancedTemporalJoint4World` (`world_tag="mirror_a4"`): a balanced 4-action fix
for Mirror A (`cls = 2*(c1 > 0) + (c2 > 0) in {0,1,2,3}`, 25% random blind-guess ceiling,
even/odd S_4 parity split between dev and eval with exact derangements across eras).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = (
    Path(os.environ.get("AGI_REPO_ROOT", "")).resolve()
    if os.environ.get("AGI_REPO_ROOT", "").strip()
    else Path(__file__).resolve().parents[2]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR = REPO_ROOT / "data" / "mac-ns-fluid"

from experiments.genomic_agent import mac_ns_v2_abc as v2  # noqa: E402
from experiments.genomic_agent import mac_ns_v4_box as v4  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_ioflow as v6  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_grid16 as g16  # noqa: E402
from experiments.genomic_agent import mac_ns_v7_kernel_sm89 as k_sm89  # noqa: E402
from experiments.genomic_agent import mac_ns_v7_kernel_sm120 as k_sm120  # noqa: E402
from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    _assert_disjoint_dev_seeds,
    build_dynamic_dev_stream,
    dynamic_dev_seeds,
)
from experiments.genomic_agent.highres_fluid_kernel import _init_nvrtc  # noqa: E402
from experiments.genomic_agent.kernel_fluid_kernel import (  # noqa: E402
    default_motor_coords,
    default_sensory_coords,
)
from experiments.genomic_agent.litmus_worlds import (  # noqa: E402
    PHASE_CUE1,
    PHASE_CUE2,
    PHASE_DIST,
    PHASE_READY,
)
from experiments.genomic_agent.minimal_ablation_study import (  # noqa: E402
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.v3_organism import _first_k_commit_hits  # noqa: E402
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS, _check_world_seed_split  # noqa: E402

MAC_N: int = 16
MAC_CELLS: int = 4096
N_MID: int = 768
K_SYN: int = 8
MAX_P: int = 16
MAX_A: int = 4
N_TIS: int = N_MID + MAX_A
N_SRC: int = MAX_P + N_TIS
V7_DIM: int = 14
V7_LEAKY_DIM: int = 15
V7_MN_N_BG_AXIS: int = 6
V7_MN_N_BG: int = V7_MN_N_BG_AXIS ** 3
V7_MN_N_FG: int = 768 - V7_MN_N_BG
V7_MN_N_NUCLEI: int = 3
V7_MN_NUC_DIM: int = 12
V7_LEAKY_MN_DIM: int = V7_LEAKY_DIM + V7_MN_N_NUCLEI * V7_MN_NUC_DIM
V7_MN_BG7_IDX: tuple[int, ...] = (1, 2, 3, 4, 11, 12, 14)
V7_MN_PARAM7_NAMES: tuple[str, ...] = ("sigma_w0", "a_act", "c_f", "lam_u", "eta_w", "lam_e_tick", "lam_w")
V7_BLOCKS: tuple[slice, slice, slice] = (slice(0, 4), slice(4, 10), slice(10, 14))
V7_LEAKY_BLOCKS: tuple[slice, slice, slice] = (slice(0, 5), slice(5, 11), slice(11, 15))
V7_LEAKY_MN_BLOCKS: tuple[slice, ...] = (
    slice(0, 5), slice(5, 11), slice(11, 15),
    slice(15, 27), slice(27, 39), slice(39, 51),
)
ALL_MEM_MODES: tuple[str, ...] = ("none", "leaky")
ALL_SPATIAL_MODES: tuple[str, ...] = ("uniform", "multinuclei")
ALL_GPU_PROFILES: tuple[str, ...] = ("auto", "legacy", "sm89", "sm120")
TOPO_NAME: str = "box768_k8_local_g16"
V7_NAME: str = "mac_v7_pure"
V7_LEAKY_NAME: str = "mac_v7_leaky"
V7_LEAKY_MN_NAME: str = "mac_v7_leaky_mn"
_DEFAULT_GPU_PROFILE: str = "auto"


def _normalize_spatial_mode(spatial_mode: str | None) -> str:
    sm = "uniform" if spatial_mode is None else str(spatial_mode).strip().lower()
    if sm not in ALL_SPATIAL_MODES:
        raise ValueError(f"Unknown spatial_mode={spatial_mode!r}, expected one of {ALL_SPATIAL_MODES}")
    return sm


def _normalize_gpu_profile(gpu_profile: str | None) -> str:
    gp = _DEFAULT_GPU_PROFILE if gpu_profile is None else str(gpu_profile).strip().lower()
    if gp not in ALL_GPU_PROFILES:
        raise ValueError(f"Unknown gpu_profile={gpu_profile!r}, expected one of {ALL_GPU_PROFILES}")
    return gp


def _resolve_gpu_profile(gpu_profile: str | None, props: Any, *, io_walls_only: bool = True) -> str:
    gp = _normalize_gpu_profile(gpu_profile)
    if not io_walls_only:
        return "legacy"
    if gp != "auto":
        return gp
    maj, min_ = int(props.major), int(props.minor)
    if maj >= 12:
        return "sm120"
    if (maj, min_) == (8, 9):
        return "sm89"
    return "sm89" if int(props.shared_memory_per_block_optin) >= 98304 else "legacy"


def _normalize_mem_mode(mem_mode: str | None) -> str:
    mm = "none" if mem_mode is None else str(mem_mode).strip().lower()
    if mm not in ALL_MEM_MODES:
        raise ValueError(f"Unknown mem_mode={mem_mode!r}, expected one of {ALL_MEM_MODES}")
    return mm


def _infer_modes_from_dim(
    dim: int,
    mem_mode: str | None = None,
    spatial_mode: str | None = None,
) -> tuple[str, str]:
    d = int(dim)
    if spatial_mode is not None:
        sm = _normalize_spatial_mode(spatial_mode)
        if sm == "multinuclei":
            if mem_mode is not None and _normalize_mem_mode(mem_mode) != "leaky":
                raise ValueError("spatial_mode='multinuclei' requires mem_mode='leaky'")
            if d != V7_LEAKY_MN_DIM:
                raise ValueError(f"Expected dim={V7_LEAKY_MN_DIM} for multinuclei, got {dim}")
            return "leaky", "multinuclei"
        mm = _normalize_mem_mode(mem_mode) if mem_mode is not None else ("leaky" if d == V7_LEAKY_DIM else "none")
        exp_d = V7_LEAKY_DIM if mm == "leaky" else V7_DIM
        if d != exp_d:
            raise ValueError(f"Expected dim={exp_d} for mem_mode={mm!r}, spatial_mode='uniform', got {dim}")
        return mm, "uniform"
    if mem_mode is not None:
        mm = _normalize_mem_mode(mem_mode)
        if mm == "leaky" and d == V7_LEAKY_MN_DIM:
            return "leaky", "multinuclei"
        exp_dim = V7_LEAKY_DIM if mm == "leaky" else V7_DIM
        if d != exp_dim:
            raise ValueError(f"Expected dim={exp_dim} for mem_mode={mm!r}, got {dim}")
        return mm, "uniform"
    if d == V7_DIM:
        return "none", "uniform"
    if d == V7_LEAKY_DIM:
        return "leaky", "uniform"
    if d == V7_LEAKY_MN_DIM:
        return "leaky", "multinuclei"
    raise ValueError(f"Expected dim in ({V7_DIM}, {V7_LEAKY_DIM}, {V7_LEAKY_MN_DIM}), got {dim}")


def _infer_mem_mode_from_dim(dim: int, mem_mode: str | None = None, spatial_mode: str | None = None) -> str:
    mm, _ = _infer_modes_from_dim(dim, mem_mode=mem_mode, spatial_mode=spatial_mode)
    return mm


def _v7_dim(mem_mode: str = "none", spatial_mode: str = "uniform") -> int:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    if sm == "multinuclei":
        if mm != "leaky":
            raise ValueError("spatial_mode='multinuclei' requires mem_mode='leaky'")
        return V7_LEAKY_MN_DIM
    return V7_LEAKY_DIM if mm == "leaky" else V7_DIM


def _v7_blocks(mem_mode: str = "none", spatial_mode: str = "uniform") -> tuple[slice, ...]:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    if sm == "multinuclei":
        if mm != "leaky":
            raise ValueError("spatial_mode='multinuclei' requires mem_mode='leaky'")
        return V7_LEAKY_MN_BLOCKS
    return V7_LEAKY_BLOCKS if mm == "leaky" else V7_BLOCKS


def _v7_arm_name(mem_mode: str = "none", spatial_mode: str = "uniform") -> str:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    if sm == "multinuclei":
        return V7_LEAKY_MN_NAME
    return V7_LEAKY_NAME if mm == "leaky" else V7_NAME


def _v7_ckpt_prefix(mem_mode: str = "none", spatial_mode: str = "uniform") -> str:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    if sm == "multinuclei":
        return "v7_leaky_mn"
    return "v7_leaky" if mm == "leaky" else "v7"


def _v7_gene_indices(mem_mode: str = "none", spatial_mode: str = "uniform") -> dict[str, Any]:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    if sm == "multinuclei":
        if mm != "leaky":
            raise ValueError("spatial_mode='multinuclei' requires mem_mode='leaky'")
        return {
            "d_ticks": 0, "sigma_w0": 1, "a_act": 2, "c_f": 3, "lam_u": 4,
            "dt": 5, "mu_visc": 6, "nu": 7, "c_io_s_pos": 8, "c_io_s_neg": 9, "c_io_m": 10,
            "eta_w": 11, "lam_e": 12, "lam_r": 13, "lam_w": 14,
            "c_f_all": (3, 22, 34, 46),
            "nuc_offsets": (15, 27, 39),
        }
    if mm == "leaky":
        return {
            "d_ticks": 0, "sigma_w0": 1, "a_act": 2, "c_f": 3, "lam_u": 4,
            "dt": 5, "mu_visc": 6, "nu": 7, "c_io_s_pos": 8, "c_io_s_neg": 9, "c_io_m": 10,
            "eta_w": 11, "lam_e": 12, "lam_r": 13, "lam_w": 14,
        }
    return {
        "d_ticks": 0, "sigma_w0": 1, "a_act": 2, "c_f": 3, "lam_u": None,
        "dt": 4, "mu_visc": 5, "nu": 6, "c_io_s_pos": 7, "c_io_s_neg": 8, "c_io_m": 9,
        "eta_w": 10, "lam_e": 11, "lam_r": 12, "lam_w": 13,
    }


def _zero_v7_forcing_genes(
    raw_g: torch.Tensor,
    key_names: tuple[str, ...] | list[str],
    mem_mode: str | None = None,
    spatial_mode: str | None = None,
) -> torch.Tensor:
    mm, sm = _infer_modes_from_dim(int(raw_g.shape[-1]), mem_mode=mem_mode, spatial_mode=spatial_mode)
    g_idx = _v7_gene_indices(mm, sm)
    out = raw_g.clone()
    for kn in key_names:
        if kn == "c_f" and sm == "multinuclei":
            for ci in g_idx["c_f_all"]:
                out[..., ci] = 0.0
        else:
            gi = g_idx[kn]
            assert gi is not None
            out[..., gi] = 0.0
    return out


CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9

_V7_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]] = {}
_V7_GEOM_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_V7_MN_SEED_CACHE: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V7_GEOM_CACHE: int = 256


# ---------------------------------------------------------------------------
# Balanced 4-Class Temporal Joint World (`mirror_a4`)
# ---------------------------------------------------------------------------

def _perm_parity(p: tuple[int, ...]) -> int:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv % 2


_ALL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(permutations(range(4)))
DEV_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(p for p in _ALL_PERMS_4 if _perm_parity(p) == 0)
EVAL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(p for p in _ALL_PERMS_4 if _perm_parity(p) == 1)


def _sample_joint4_era_rules(
    world_seed: int,
    split: str,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1021 + (41 if split == "dev" else 89))
    pool = DEV_PERMS_4 if split == "dev" else EVAL_PERMS_4
    r0 = pool[rng.randrange(len(pool))]
    derange = [r for r in pool if all(r[c] != r0[c] for c in range(4))]
    assert len(derange) == 3, f"Expected 3 parity-preserving derangements, got {len(derange)}"
    r1 = derange[rng.randrange(len(derange))]
    return (r0, r1, r0)


@dataclass(frozen=True)
class BalancedTemporalJoint4Config:
    """Configuration for 4-action balanced temporal joint cue world (`mirror_a4`)."""

    port_dim: int = 16
    action_dim: int = 4
    era_lengths: tuple[int, int, int] = (1200, 1200, 1200)
    delay_choices: tuple[int, ...] = (1, 2)
    noise_std: float = 0.02
    hit_reward: float = 1.0
    miss_penalty: float = -1.0
    reward_offset: float = 0.0

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


class BalancedTemporalJoint4World:
    """Mirror A4: 3-era cross-distractor 4-class joint-cue task (`cls = 2*(c1>0)+(c2>0)`)."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: BalancedTemporalJoint4Config | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        seeds = [int(world_seeds)] if isinstance(world_seeds, int) else [int(s) for s in world_seeds]
        if not seeds:
            raise ValueError("world_seeds must be non-empty")
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            _check_world_seed_split(s, split)

        self.seeds = tuple(seeds)
        self.batch_size = len(seeds)
        self.split = split
        self.config = config or BalancedTemporalJoint4Config()
        self.device = torch.device(device)
        self.port_dim = int(self.config.port_dim)
        self.action_dim = int(self.config.action_dim)
        if self.port_dim < 6 or self.action_dim != 4:
            raise ValueError("BalancedTemporalJoint4World expects port_dim>=6, action_dim==4")

        l0, l1, l2 = self.config.era_lengths
        self.era_bounds = (0, l0, l0 + l1, l0 + l1 + l2)
        self.total_ticks = int(self.config.total_ticks)

        era_rules = [_sample_joint4_era_rules(s, split) for s in seeds]
        self.era_rules = era_rules
        target_tbl = torch.zeros((self.batch_size, 3, 4), dtype=torch.long, device=self.device)
        for b_idx, er in enumerate(era_rules):
            for e_idx, perm4 in enumerate(er):
                for cls_id in range(4):
                    target_tbl[b_idx, e_idx, cls_id] = int(perm4[cls_id])
        self._target_tbl = target_tbl

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 43)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)

        max_steps = self.total_ticks + 8
        c1_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        c2_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        d_s = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        dist_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        noise_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        d_choices = tuple(int(c) for c in self.config.delay_choices)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 19)
            b1 = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            b2 = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            bd = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            c_idx = torch.randint(0, len(d_choices), (max_steps,), generator=g)
            c1_s[b_idx] = b1.to(dtype=torch.float32, device=self.device)
            c2_s[b_idx] = b2.to(dtype=torch.float32, device=self.device)
            dist_s[b_idx] = bd.to(dtype=torch.float32, device=self.device)
            d_s[b_idx] = torch.tensor([d_choices[int(i)] for i in c_idx], dtype=torch.long, device=self.device)
            noise_s[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g) * self.config.noise_std).to(self.device)

        self._c1_stream = c1_s
        self._c2_stream = c2_s
        self._delay_stream = d_s
        self._dist_stream = dist_s
        self._noise_stream = noise_s

        self.t = 0
        self.trial_idx = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.phase = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.wait_rem = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.c1 = self._c1_stream[:, 0].clone()
        self.c2 = self._c2_stream[:, 0].clone()

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        _, b1, b2, _ = self.era_bounds
        if t < b1:
            return 0
        if t < b2:
            return 1
        return 2

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.trial_idx.zero_()
        self.phase.fill_(PHASE_CUE1)
        self.wait_rem.zero_()
        self.c1 = self._c1_stream[:, 0].clone()
        self.c2 = self._c2_stream[:, 0].clone()
        return self._render_obs()

    def _render_obs(self) -> torch.Tensor:
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)
        is_c1 = self.phase == PHASE_CUE1
        is_dist = self.phase == PHASE_DIST
        is_c2 = self.phase == PHASE_CUE2
        is_ready = self.phase == PHASE_READY

        d_val = self._dist_stream[:, min(self.t, self.total_ticks)]
        cue_sig = torch.where(is_c1, self.c1, torch.where(is_c2, self.c2, 0.0))
        canon[:, 0] = cue_sig
        canon[:, 1] = -cue_sig

        dist_sig = torch.where(is_dist, d_val, 0.0)
        canon[:, 2] = dist_sig
        canon[:, 3] = -dist_sig

        rdy_sig = torch.where(is_ready, 1.0, 0.0)
        canon[:, 4] = rdy_sig
        canon[:, 5] = -rdy_sig

        canon = canon + self._noise_stream[:, min(self.t, self.total_ticks)]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        era = self.current_era()
        was_c1 = self.phase == PHASE_CUE1
        was_dist = self.phase == PHASE_DIST
        was_c2 = self.phase == PHASE_CUE2
        was_ready = self.phase == PHASE_READY

        cls_id = 2 * (self.c1 > 0.0).long() + (self.c2 > 0.0).long()
        target = self._target_tbl[b_idx, era, cls_id]
        is_hit = was_ready & (canon_act == target)

        reward = torch.full((self.batch_size,), float(self.config.reward_offset), dtype=torch.float32, device=self.device)
        reward = torch.where(was_ready & is_hit, float(self.config.hit_reward + self.config.reward_offset), reward)
        reward = torch.where(was_ready & (~is_hit), float(self.config.miss_penalty + self.config.reward_offset), reward)

        enter_cue2 = was_dist & (self.wait_rem <= 1)
        dec_dist = was_dist & (self.wait_rem > 1)
        t_cur = self.trial_idx.clamp(max=self._delay_stream.shape[1] - 1)
        d_ticks = self._delay_stream[b_idx, t_cur]

        next_phase = torch.zeros_like(self.phase)
        next_phase = torch.where(was_c1 | dec_dist, torch.full_like(next_phase, PHASE_DIST), next_phase)
        next_phase = torch.where(enter_cue2, torch.full_like(next_phase, PHASE_CUE2), next_phase)
        next_phase = torch.where(was_c2, torch.full_like(next_phase, PHASE_READY), next_phase)
        next_phase = torch.where(was_ready, torch.full_like(next_phase, PHASE_CUE1), next_phase)

        next_wait_rem = torch.zeros_like(self.wait_rem)
        next_wait_rem = torch.where(was_c1, d_ticks, next_wait_rem)
        next_wait_rem = torch.where(dec_dist, self.wait_rem - 1, next_wait_rem)

        self.t += 1
        self.trial_idx = self.trial_idx + was_ready.long()
        nt = self.trial_idx.clamp(max=self._c1_stream.shape[1] - 1)
        self.c1 = torch.where(was_ready, self._c1_stream[b_idx, nt], self.c1)
        self.c2 = torch.where(was_ready, self._c2_stream[b_idx, nt], self.c2)
        self.phase = next_phase
        self.wait_rem = next_wait_rem

        next_obs = self._render_obs()
        zeros_b = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        info = {
            "era": era,
            "tick": self.t - 1,
            "is_commit": was_ready,
            "is_hit": is_hit,
            "is_ready": was_ready,
            "is_probe": zeros_b,
            "was_probed": zeros_b,
            "was_ambig": zeros_b,
        }
        return next_obs, reward, info

    def compute_per_world_metrics(self, records: dict[str, Any]) -> list[dict[str, float]]:
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        t_total, b_size = rewards.shape
        _, b1, b2, _ = self.era_bounds

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            cm_all = is_commit[:, b]
            ht_all = is_hit[:, b]
            commit_acc = float(ht_all[cm_all].mean()) if int(cm_all.sum()) > 0 else 0.0

            cm_post = is_commit[b1:t_total, b]
            ht_post = is_hit[b1:t_total, b]
            post_acc = float(ht_post[cm_post].mean()) if int(cm_post.sum()) > 0 else 0.0

            e0_cm = is_commit[max(0, b1 - 100) : b1, b]
            e0_ht = is_hit[max(0, b1 - 100) : b1, b]
            e0_acc = float(e0_ht[e0_cm].mean()) if int(e0_cm.sum()) > 0 else 0.0

            e1_cm = is_commit[max(b1, b2 - 100) : b2, b]
            e1_ht = is_hit[max(b1, b2 - 100) : b2, b]
            e1_acc = float(e1_ht[e1_cm].mean()) if int(e1_cm.sum()) > 0 else 0.0

            rev4 = _first_k_commit_hits(cm_all, ht_all, b2, t_total, 4)
            per_world.append(
                {
                    "overall_return": float(rewards[:, b].mean()),
                    "commit_acc": commit_acc,
                    "era0_late_acc": e0_acc,
                    "era1_late_acc": e1_acc,
                    "post_switch_acc": post_acc,
                    "post_switch_return": float(rewards[b1:b2, b].mean()),
                    "revisit_first4_acc": float(sum(rev4) / float(max(1, len(rev4)))),
                }
            )
        return per_world


def build_v7_stream(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str = "dev",
    reward_offset: float = 0.0,
    era_len: int | None = None,
    device: torch.device,
) -> Any:
    """Build GPU-ready stream for `mirror_a4` (balanced) or `mirror_s_long`."""
    if str(world_tag) == "mirror_s_long":
        return build_dynamic_dev_stream(
            "mirror_s_long", world_seeds, split=split, reward_offset=float(reward_offset), era_len=era_len, device=device
        )
    if str(world_tag) != "mirror_a4":
        raise ValueError(f"Unknown V7 world_tag={world_tag!r}, expected 'mirror_a4' or 'mirror_s_long'")

    seeds_l = [int(s) for s in world_seeds]
    if split == "dev":
        _assert_disjoint_dev_seeds(seeds_l)
    e_l = 1200 if era_len is None else int(era_len)
    cfg = BalancedTemporalJoint4Config(
        port_dim=16, action_dim=4, era_lengths=(e_l, e_l, e_l), delay_choices=(1, 2), reward_offset=float(reward_offset)
    )
    w_ref = BalancedTemporalJoint4World(seeds_l, split=split, config=cfg, device="cpu")
    b_unit = len(seeds_l)
    p_dim = int(cfg.port_dim)
    a_dim = int(cfg.action_dim)
    tot_t = int(cfg.total_ticks)

    inv_act_np = torch.argsort(w_ref.action_perm, dim=1).numpy()
    c1_np = w_ref._c1_stream.numpy()
    c2_np = w_ref._c2_stream.numpy()
    del_np = w_ref._delay_stream.numpy()
    dist_np = w_ref._dist_stream.numpy()
    tbl_np = w_ref._target_tbl.numpy()
    max_tr = int(c1_np.shape[1]) - 1
    b1_e = int(cfg.era_lengths[0])
    b2_e = b1_e + int(cfg.era_lengths[1])

    cue_np = np.zeros((tot_t, b_unit), dtype=np.float32)
    dist_sig_np = np.zeros((tot_t, b_unit), dtype=np.float32)
    rdy_sig_np = np.zeros((tot_t, b_unit), dtype=np.float32)
    tgt_np = np.empty((tot_t, b_unit), dtype=np.int64)
    ready_np = np.zeros((tot_t, b_unit), dtype=np.bool_)
    phase_np = np.empty((tot_t, b_unit), dtype=np.int8)

    for bi in range(b_unit):
        phase = PHASE_CUE1
        wait_rem = 0
        tr = 0
        c1 = float(c1_np[bi, 0])
        c2 = float(c2_np[bi, 0])
        for k in range(tot_t):
            era = 0 if k < b1_e else (1 if k < b2_e else 2)
            if phase == PHASE_CUE1:
                cue_np[k, bi] = c1
            elif phase == PHASE_DIST:
                dist_sig_np[k, bi] = float(dist_np[bi, k])
            elif phase == PHASE_CUE2:
                cue_np[k, bi] = c2
            else:
                rdy_sig_np[k, bi] = 1.0
                ready_np[k, bi] = True
            phase_np[k, bi] = phase
            cls_id = (2 if c1 > 0.0 else 0) + (1 if c2 > 0.0 else 0)
            tgt_np[k, bi] = int(inv_act_np[bi, int(tbl_np[bi, era, cls_id])])

            if phase == PHASE_CUE1:
                wait_rem = int(del_np[bi, tr if tr < max_tr else max_tr])
                phase = PHASE_DIST
            elif phase == PHASE_DIST:
                if wait_rem <= 1:
                    wait_rem = 0
                    phase = PHASE_CUE2
                else:
                    wait_rem -= 1
            elif phase == PHASE_CUE2:
                wait_rem = 0
                phase = PHASE_READY
            else:
                tr += 1
                nt = tr if tr < max_tr else max_tr
                c1 = float(c1_np[bi, nt])
                c2 = float(c2_np[bi, nt])
                phase = PHASE_CUE1
                wait_rem = 0

    cue_t = torch.from_numpy(cue_np)
    dist_t = torch.from_numpy(dist_sig_np)
    rdy_t = torch.from_numpy(rdy_sig_np)
    canon = w_ref._noise_stream[:, :tot_t, :].permute(1, 0, 2).clone()
    canon[:, :, 0].add_(cue_t)
    canon[:, :, 1].sub_(cue_t)
    canon[:, :, 2].add_(dist_t)
    canon[:, :, 3].sub_(dist_t)
    canon[:, :, 4].add_(rdy_t)
    canon[:, :, 5].sub_(rdy_t)
    obs_cpu = torch.gather(canon, 2, w_ref.port_perm[None, :, :].expand(tot_t, b_unit, p_dim))
    tgt_cpu = torch.from_numpy(tgt_np)
    ready_cpu = torch.from_numpy(ready_np)
    phase_cpu = torch.from_numpy(phase_np)

    return v6._V6Stream(
        world_tag="mirror_a4",
        split=split,
        reward_offset=float(reward_offset),
        device=device,
        unit_seeds=seeds_l,
        b_unit=b_unit,
        world_ref=w_ref,
        cfg=cfg,
        port_dim=p_dim,
        action_dim=a_dim,
        total_ticks=tot_t,
        r_hit=float(cfg.hit_reward + cfg.reward_offset),
        r_miss=float(cfg.miss_penalty + cfg.reward_offset),
        r_off=float(cfg.reward_offset),
        obs_unit=obs_cpu.to(device).contiguous(),
        target_unit=tgt_cpu.to(device).contiguous(),
        ready_unit=ready_cpu.to(device).contiguous(),
        phase_unit=phase_cpu.to(device).contiguous(),
    )


# ---------------------------------------------------------------------------
# 14D Genome Encoding / Decoding + Speciated SHADE
# ---------------------------------------------------------------------------

def make_v7_init_center(mem_mode: str = "none", spatial_mode: str = "uniform") -> torch.Tensor:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    vals: list[float] = [
        # Block 0 (0..3 / 0..4): Time depth & fast neural / body force (+ optional lam_u)
        math.log(20.0),      # 0: d_ticks >= 1
        math.log(4.50),      # 1: sigma_w0 > 0
        math.log(3.50),      # 2: a_act > 0
        8.00,                # 3: c_f in R
    ]
    if mm == "leaky":
        vals.append(v2._logit(0.25))  # 4: lam_u in (0, 1), u^+ = (1 - lam_u)*u + z
    vals.extend([
        # Block 1: Incompressible MAC NS + S/M volumetric sources
        math.log(0.05),      # dt > 0
        math.log(0.005),     # mu_visc > 0
        math.log(1.50),      # nu > 0 (damping exp(-nu * dt))
        25.00,               # c_io_s_pos in R
        -12.00,              # c_io_s_neg in R
        -6.00,               # c_io_m in R
        # Block 2: 1st-order local learning rule
        math.log(0.05),      # eta_w > 0
        v2._logit(0.20),     # lam_e in (0, 1)
        v2._logit(0.06),     # lam_r in (0, 1)
        v2._logit(0.005),    # lam_w in (0, 1)
    ])
    if sm == "multinuclei":
        if mm != "leaky":
            raise ValueError("spatial_mode='multinuclei' requires mem_mode='leaky'")
        bg7 = [vals[idx] for idx in V7_MN_BG7_IDX]
        for _ in range(V7_MN_N_NUCLEI):
            vals.extend([0.0, 0.0, 0.0, math.log(0.18), 0.0])
            vals.extend(bg7)
    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == _v7_dim(mm, sm)
    return out


def make_v7_init_std(mem_mode: str = "none", spatial_mode: str = "uniform") -> torch.Tensor:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    stds = [0.45, 0.45, 0.45, 4.0]
    if mm == "leaky":
        stds.append(0.45)
    stds.extend([0.45, 0.45, 0.45, 12.0, 8.0, 4.0, 0.45, 0.45, 0.45, 0.45])
    if sm == "multinuclei":
        if mm != "leaky":
            raise ValueError("spatial_mode='multinuclei' requires mem_mode='leaky'")
        bg7_stds = [stds[idx] for idx in V7_MN_BG7_IDX]
        for _ in range(V7_MN_N_NUCLEI):
            stds.extend([0.0, 0.0, 0.0, 0.45, 0.45])
            stds.extend(bg7_stds)
    out = torch.tensor(stds, dtype=torch.float32)
    assert out.numel() == _v7_dim(mm, sm)
    return out


def sample_v7_init_population(
    n_pop: int,
    *,
    mem_mode: str = "none",
    spatial_mode: str = "uniform",
    rng: torch.Generator,
) -> torch.Tensor:
    mm = _normalize_mem_mode(mem_mode)
    sm = _normalize_spatial_mode(spatial_mode)
    v_dim = _v7_dim(mm, sm)
    center_init = make_v7_init_center(mm, sm)
    init_std = make_v7_init_std(mm, sm)
    pop = center_init[None, :] + init_std[None, :] * torch.randn((n_pop, v_dim), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    if sm == "multinuclei":
        mu_01 = 0.1 + 0.8 * torch.rand((n_pop, V7_MN_N_NUCLEI, 3), generator=rng, dtype=torch.float32)
        mu_raw = torch.logit(mu_01)
        for gi in range(V7_MN_N_NUCLEI):
            off_g = V7_LEAKY_DIM + gi * V7_MN_NUC_DIM
            pop[:, off_g : off_g + 3] = mu_raw[:, gi, :]
    return pop


def decode_v7_genome(
    raw_g: torch.Tensor,
    mem_mode: str | None = None,
    spatial_mode: str | None = None,
) -> dict[str, torch.Tensor]:
    mm, sm = _infer_modes_from_dim(int(raw_g.shape[-1]), mem_mode=mem_mode, spatial_mode=spatial_mode)
    off = 1 if mm == "leaky" else 0

    d_ticks_raw = torch.round(torch.exp(raw_g[..., 0])).clamp_min(1.0)
    d_ticks = torch.clamp(d_ticks_raw, max=1e6).to(torch.int32)
    sigma_w0 = torch.exp(raw_g[..., 1])
    a_act = torch.exp(raw_g[..., 2])
    c_f = raw_g[..., 3]

    dt = torch.exp(raw_g[..., 4 + off])
    mu_visc = torch.exp(raw_g[..., 5 + off])
    nu = torch.exp(raw_g[..., 6 + off])
    c_io_s_pos = raw_g[..., 7 + off]
    c_io_s_neg = raw_g[..., 8 + off]
    c_io_m = raw_g[..., 9 + off]

    eta_w = torch.exp(raw_g[..., 10 + off])
    lam_e_gene = torch.sigmoid(raw_g[..., 11 + off])
    lam_e = (lam_e_gene / d_ticks.to(torch.float32)) if mm == "leaky" else lam_e_gene
    lam_r = torch.sigmoid(raw_g[..., 12 + off])
    lam_w = torch.sigmoid(raw_g[..., 13 + off])

    out: dict[str, torch.Tensor] = {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "sigma_w0": sigma_w0,
        "a_act": a_act,
        "c_f": c_f,
        "dt": dt,
        "mu_visc": mu_visc,
        "nu": nu,
        "c_io_s_pos": c_io_s_pos,
        "c_io_s_neg": c_io_s_neg,
        "c_io_m": c_io_m,
        "eta_w": eta_w,
        "lam_e": lam_e,
        "lam_r": lam_r,
        "lam_w": lam_w,
    }
    if mm == "leaky":
        out["lam_u"] = torch.sigmoid(raw_g[..., 4])
        out["lam_e_tick"] = lam_e_gene
    if sm == "multinuclei":
        n_blocks = raw_g[..., V7_LEAKY_DIM:].reshape(*raw_g.shape[:-1], V7_MN_N_NUCLEI, V7_MN_NUC_DIM)
        out["bg_raw7"] = raw_g[..., list(V7_MN_BG7_IDX)]
        out["nuc_mu"] = torch.sigmoid(n_blocks[..., :3])
        out["nuc_sigma"] = torch.exp(n_blocks[..., 3])
        out["nuc_w_mix_raw"] = n_blocks[..., 4]
        out["nuc_w_mix"] = torch.exp(n_blocks[..., 4])
        out["nuc_raw7"] = n_blocks[..., 5:]
    return out


def format_decoded_v7_genome(
    g_cpu: torch.Tensor,
    mem_mode: str | None = None,
    spatial_mode: str | None = None,
) -> dict[str, Any]:
    mm, sm = _infer_modes_from_dim(int(g_cpu.shape[-1]), mem_mode=mem_mode, spatial_mode=spatial_mode)
    d = decode_v7_genome(g_cpu, mem_mode=mm, spatial_mode=sm)
    d_ticks_val = int(d["d_ticks"].item())
    out: dict[str, Any] = {
        "d_ticks": d_ticks_val,
        "sigma_w0": round(float(d["sigma_w0"].item()), 6),
        "a_act": round(float(d["a_act"].item()), 6),
        "c_f": round(float(d["c_f"].item()), 6),
    }
    if mm == "leaky":
        out["lam_u"] = round(float(d["lam_u"].item()), 6)
    out.update({
        "dt": round(float(d["dt"].item()), 6),
        "mu_visc": round(float(d["mu_visc"].item()), 6),
        "nu": round(float(d["nu"].item()), 6),
        "c_io_s_pos": round(float(d["c_io_s_pos"].item()), 6),
        "c_io_s_neg": round(float(d["c_io_s_neg"].item()), 6),
        "c_io_m": round(float(d["c_io_m"].item()), 6),
        "eta_w": round(float(d["eta_w"].item()), 6),
        **({"lam_e_tick": round(float(d["lam_e_tick"].item()), 6)} if mm == "leaky" else {}),
        "lam_e": round(float(d["lam_e"].item()), 6),
        "lam_r": round(float(d["lam_r"].item()), 6),
        "lam_w": round(float(d["lam_w"].item()), 6),
    })
    if sm == "multinuclei":
        nuclei_out: list[dict[str, Any]] = []
        nr = d["nuc_raw7"]
        for gi in range(V7_MN_N_NUCLEI):
            r7 = nr[gi]
            let_g = float(torch.sigmoid(r7[5]).item())
            nuclei_out.append({
                "nucleus": gi,
                "mu": [round(float(x), 5) for x in d["nuc_mu"][gi].tolist()],
                "sigma": round(float(d["nuc_sigma"][gi].item()), 6),
                "w_mix": round(float(d["nuc_w_mix"][gi].item()), 6),
                "sigma_w0": round(float(torch.exp(r7[0]).item()), 6),
                "a_act": round(float(torch.exp(r7[1]).item()), 6),
                "c_f": round(float(r7[2].item()), 6),
                "lam_u": round(float(torch.sigmoid(r7[3]).item()), 6),
                "eta_w": round(float(torch.exp(r7[4]).item()), 6),
                "lam_e_tick": round(let_g, 6),
                "lam_e": round(let_g / float(max(1, d_ticks_val)), 6),
                "lam_w": round(float(torch.sigmoid(r7[6]).item()), 6),
            })
        out["nuclei"] = nuclei_out
    return out


def v7_genome_to_phenotype_vec(
    raw_g: torch.Tensor,
    mem_mode: str | None = None,
    spatial_mode: str | None = None,
) -> torch.Tensor:
    mm, sm = _infer_modes_from_dim(int(raw_g.shape[-1]), mem_mode=mem_mode, spatial_mode=spatial_mode)
    dec = decode_v7_genome(raw_g, mem_mode=mm, spatial_mode=sm)
    feats = [
        torch.tanh(0.5 * torch.log(dec["d_ticks"].to(torch.float32).clamp_min(1.0))),
        torch.tanh(0.5 * torch.log(dec["sigma_w0"].clamp_min(1e-12))),
        torch.tanh(0.5 * torch.log(dec["a_act"].clamp_min(1e-12))),
        torch.tanh(0.35 * torch.asinh(dec["c_f"])),
    ]
    if mm == "leaky":
        feats.append(dec["lam_u"])
    feats.extend([
        torch.tanh(0.5 * torch.log(dec["dt"].clamp_min(1e-12))),
        torch.tanh(0.5 * torch.log(dec["mu_visc"].clamp_min(1e-12))),
        torch.tanh(0.5 * torch.log(dec["nu"].clamp_min(1e-12))),
        torch.tanh(0.25 * torch.asinh(dec["c_io_s_pos"])),
        torch.tanh(0.25 * torch.asinh(dec["c_io_s_neg"])),
        torch.tanh(0.25 * torch.asinh(dec["c_io_m"])),
        torch.tanh(0.5 * torch.log(dec["eta_w"].clamp_min(1e-12))),
        dec["lam_e_tick"] if mm == "leaky" else dec["lam_e"],
        dec["lam_r"],
        dec["lam_w"],
    ])
    if sm == "multinuclei":
        nr = dec["nuc_raw7"]
        for gi in range(V7_MN_N_NUCLEI):
            mu_g = dec["nuc_mu"][..., gi, :]
            sig_g = dec["nuc_sigma"][..., gi]
            wm_g = dec["nuc_w_mix"][..., gi]
            r7 = nr[..., gi, :]
            feats.extend([
                mu_g[..., 0],
                mu_g[..., 1],
                mu_g[..., 2],
                torch.tanh(0.5 * torch.log(sig_g.clamp_min(1e-12))),
                torch.tanh(0.5 * torch.log(wm_g.clamp_min(1e-12))),
                torch.tanh(0.5 * torch.log(torch.exp(r7[..., 0]).clamp_min(1e-12))),
                torch.tanh(0.5 * torch.log(torch.exp(r7[..., 1]).clamp_min(1e-12))),
                torch.tanh(0.35 * torch.asinh(r7[..., 2])),
                torch.sigmoid(r7[..., 3]),
                torch.tanh(0.5 * torch.log(torch.exp(r7[..., 4]).clamp_min(1e-12))),
                torch.sigmoid(r7[..., 5]),
                torch.sigmoid(r7[..., 6]),
            ])
    return torch.stack(feats, dim=-1)


def _apply_v7_shade_selection(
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
    min_sp: int = 6,
    max_sp: int = 12,
) -> tuple[torch.Tensor, list[list[int]], float, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, int, list[tuple[float, torch.Tensor]]]:
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f: list[float] = []
    impr_f: list[float] = []
    succ_cr: list[float] = []
    impr_cr: list[float] = []

    for i in range(n_pop):
        ps, os_val = float(p_scores[i].item()), float(o_scores[i].item())
        ema_scores[i] = os_val if float(ema_scores[i].item()) <= -1e5 else (0.75 * float(ema_scores[i].item()) + 0.25 * ps)
        if os_val > -1e5 and (os_val >= ps or ps <= -1e5):
            if os_val > ps and ps > -1e5:
                d_val = os_val - ps
                succ_f.append(float(f_used[i].item()))
                impr_f.append(d_val)
                succ_cr.append(float(cr_used[i].item()))
                impr_cr.append(d_val)
            archive.append((pop[i].clone(), phenos[i].clone()))
            pop[i] = offspring[i].clone()
            p_scores[i] = os_val
            ema_scores[i] = os_val

    max_arch = 2 * n_pop
    if len(archive) > max_arch:
        keep_idx = torch.randperm(len(archive), generator=rng)[:max_arch].tolist()
        archive = [archive[k] for k in keep_idx]

    mem_f, mem_cr, mem_ptr = v2.update_shade_memory(
        mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr, succ_f=succ_f, impr_f=impr_f, succ_cr=succ_cr, impr_cr=impr_cr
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

    new_phenos = v7_genome_to_phenotype_vec(pop)
    species, compat_thresh = v2.speciate_population_scaled(new_phenos, ema_scores, compat_thresh, min_sp=min_sp, max_sp=max_sp)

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
# Topology Construction, Batch Initialization, & Permutation Helpers
# ---------------------------------------------------------------------------

def _get_or_build_local_g16_geom(sk: int, p_dim: int, a_dim: int) -> dict[str, Any]:
    ckey = (TOPO_NAME, p_dim, N_MID, a_dim, sk)
    if ckey in _V7_GEOM_CACHE:
        _V7_GEOM_CACHE.move_to_end(ckey)
        return _V7_GEOM_CACHE[ckey]

    cpu_dev = torch.device("cpu")
    pos_s_1 = default_sensory_coords(p_dim, 3, cpu_dev)[None, :, :].contiguous()
    pos_m_1 = default_motor_coords(a_dim, 3, cpu_dev)[None, :, :].contiguous()
    accepted = None
    for attempt in range(64):
        eff_seed = sk if attempt == 0 else (sk + attempt * 1_000_003)
        g = torch.Generator(device="cpu").manual_seed(eff_seed)
        pos_mid_1 = torch.rand((1, N_MID, 3), generator=g, dtype=torch.float32)
        zw_1 = torch.randn((N_TIS, K_SYN), generator=g, dtype=torch.float32)
        syn_nb_1u, syn_d2_1u, syn_u_1u = v6._build_v6_syn_geometry(
            topo="box768_k8_local", pos_s_u=pos_s_1, pos_mid_u=pos_mid_1, pos_m_u=pos_m_1,
            port_dim=p_dim, n_mid=N_MID, action_dim=a_dim, long_range_scores_u=None,
        )
        syn_nb_1 = syn_nb_1u[0].contiguous()
        sc_1 = int((syn_nb_1[N_MID:, :] < p_dim).sum().item())
        gs = v6._compute_graph_stats(syn_nb_1, p_dim, N_MID, a_dim)
        if sc_1 == 0 and int(gs["s_out_min"]) >= 1 and int(gs["unreachable_pairs"]) == 0:
            accepted = {
                "pos_mid": pos_mid_1[0].contiguous(),
                "zw": zw_1.contiguous(),
                "syn_nb": syn_nb_1,
                "syn_d2": syn_d2_1u[0].contiguous(),
                "syn_u": syn_u_1u[0].contiguous(),
                "sc": sc_1,
                "eff_seed": int(eff_seed),
                "resample_attempts": int(attempt),
                "gstats": gs,
            }
            break
    if accepted is None:
        raise RuntimeError(f"Failed to sample fully reachable pure-local 8-NN graph in 64 attempts (seed={sk})")
    _V7_GEOM_CACHE[ckey] = accepted
    _V7_GEOM_CACHE.move_to_end(ckey)
    while len(_V7_GEOM_CACHE) > MAX_V7_GEOM_CACHE:
        _V7_GEOM_CACHE.popitem(last=False)
    return accepted


def pack_v7_coalesced_buffers(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    p_dim = int(pb["port_dim"])
    n_mid = int(pb["n_mid"])
    a_dim = int(pb["action_dim"])
    assert n_mid == N_MID

    pb["io_cell_port_u"], pb["io_cell_w_u"] = g16._build_io_port_p2g16_tables(pb["pos_src_u"], p_dim, n_mid, a_dim)
    pb["io_walls_only"] = bool((pb["io_cell_port_u"][:, 256:3840] < 0).all().item())
    pos_mid_u = pb["pos_src_u"][:, p_dim : p_dim + n_mid, :]
    pos_tis_u = pb["pos_src_u"][:, p_dim:, :]
    pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"] = g16._build_p2g16_csr_tables(pos_mid_u)
    pb["g2p_f4_u"] = g16._build_g2p16_precomp_f4(pos_tis_u)

    ux_s16 = v2._to_s16_unit(pb["syn_ux_uT"])
    uy_s16 = v2._to_s16_unit(pb["syn_uy_uT"])
    uz_s16 = v2._to_s16_unit(pb["syn_uz_uT"])
    nb_s16 = pb["syn_nb_uT"].to(torch.int16)
    u4_uT = torch.stack([ux_s16, uy_s16, uz_s16, nb_s16], dim=-1)

    pb["syn_u4_mL"] = u4_uT[:, :, :n_mid, :].contiguous()
    pb["syn_u4_aL"] = u4_uT[:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()

    sb["W_mL"] = sb["W_T"][:, :, :n_mid].contiguous()
    sb["W_aL"] = sb["W_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()
    sb["e_mL"] = sb["e_mat_T"][:, :, :n_mid].contiguous()
    sb["e_aL"] = sb["e_mat_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()


def sync_v7_W_T_from_L(sb: dict[str, Any]) -> None:
    w_m = sb["W_mL"].contiguous()
    w_a = sb["W_aL"].permute(0, 2, 1).contiguous()
    sb["W_T"] = torch.cat([w_m, w_a], dim=2).contiguous()
    e_m = sb["e_mL"].contiguous()
    e_a = sb["e_aL"].permute(0, 2, 1).contiguous()
    sb["e_mat_T"] = torch.cat([e_m, e_a], dim=2).contiguous()


def _multinuclei_bg_coords(device: torch.device) -> torch.Tensor:
    """Deterministic 6x6x6 fixed-spacing cubic background lattice in (0, 1)^3."""
    ax = (torch.arange(V7_MN_N_BG_AXIS, dtype=torch.float32, device=device) + 0.5) / float(V7_MN_N_BG_AXIS)
    gx, gy, gz = torch.meshgrid(ax, ax, ax, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(V7_MN_N_BG, 3).contiguous()


def _get_or_build_mn_seed_tpl(sk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(eps_fg [552, 3], zw [772, 8])` per birth seed."""
    key = int(sk)
    if key in _V7_MN_SEED_CACHE:
        _V7_MN_SEED_CACHE.move_to_end(key)
        return _V7_MN_SEED_CACHE[key]
    gen = torch.Generator(device="cpu").manual_seed(key)
    eps_fg = torch.randn((V7_MN_N_FG, 3), generator=gen, dtype=torch.float32)
    zw = torch.randn((N_TIS, K_SYN), generator=gen, dtype=torch.float32)
    _V7_MN_SEED_CACHE[key] = (eps_fg, zw)
    _V7_MN_SEED_CACHE.move_to_end(key)
    while len(_V7_MN_SEED_CACHE) > MAX_V7_GEOM_CACHE:
        _V7_MN_SEED_CACHE.popitem(last=False)
    return eps_fg, zw


def _reflect_closed_box01(p_raw: torch.Tensor) -> torch.Tensor:
    """Closed-box [0, 1]^3 mirror reflection matching `1 - |((x mod 2) - 1)|`."""
    return 1.0 - torch.abs(torch.remainder(p_raw, 2.0) - 1.0)


def _sample_multinuclei_pos_mid_u(
    *,
    nuc_mu_u: torch.Tensor,         # (U, 3, 3)
    nuc_sigma_u: torch.Tensor,      # (U, 3)
    nuc_w_mix_raw_u: torch.Tensor,  # (U, 3)
    eps_fg_u: torch.Tensor,         # (U, 552, 3)
) -> torch.Tensor:
    """Build `(U, 768, 3)` tissue coords = 216 6^3 lattice bg + 552 largest-remainder 3-Gaussian fg."""
    u_len = int(nuc_mu_u.shape[0])
    dev = nuc_mu_u.device
    probs = torch.softmax(nuc_w_mix_raw_u, dim=-1)  # (U, 3)
    exact = probs * float(V7_MN_N_FG)
    quotas = torch.floor(exact).to(torch.long)
    rem = exact - quotas.to(torch.float32)
    deficit = V7_MN_N_FG - quotas.sum(dim=-1)
    order_rem = torch.argsort(rem, dim=-1, descending=True)
    rank_rem = torch.argsort(order_rem, dim=-1)
    quotas = quotas + (rank_rem < deficit[:, None]).to(torch.long)

    ends = torch.cumsum(quotas, dim=-1)  # (U, 3)
    slots = torch.arange(V7_MN_N_FG, dtype=torch.long, device=dev)[None, :, None]
    g_of_m = (slots >= ends[:, None, :-1]).sum(dim=-1)  # (U, 552) in {0, 1, 2}
    mu_m = torch.gather(nuc_mu_u, 1, g_of_m[..., None].expand(u_len, V7_MN_N_FG, 3))
    sig_m = torch.gather(nuc_sigma_u, 1, g_of_m)[..., None]
    fg_pos = _reflect_closed_box01(mu_m + sig_m * eps_fg_u)
    bg_pos = _multinuclei_bg_coords(dev)[None, :, :].expand(u_len, V7_MN_N_BG, 3)
    return torch.cat([bg_pos, fg_pos], dim=1).contiguous()


def _interpolate_multinuclei_params(
    *,
    pos_tis_b: torch.Tensor,      # (B, 772, 3)
    dec: dict[str, torch.Tensor],
    d_ticks_t: torch.Tensor,      # (B,) int32
) -> dict[str, torch.Tensor]:
    """Evaluate 3-Gaussian + background spatial RBF fields in raw gene space across all 772 neurons."""
    b_size = int(pos_tis_b.shape[0])
    dev = pos_tis_b.device
    nuc_mu = dec["nuc_mu"]
    nuc_sigma = dec["nuc_sigma"]
    nuc_w_mix = dec["nuc_w_mix"]

    d_ng = pos_tis_b[:, :, None, :] - nuc_mu[:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (nuc_sigma * nuc_sigma).clamp_min(1e-24)[:, None, :]
    w_nuc = nuc_w_mix[:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    w_bg = torch.ones((b_size, N_TIS, 1), dtype=torch.float32, device=dev)
    w_all = torch.cat([w_bg, w_nuc], dim=-1)
    pi_ig = w_all / w_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    bg7 = dec["bg_raw7"][:, None, :]   # (B, 1, 7)
    nuc7 = dec["nuc_raw7"]              # (B, 3, 7)
    # Algebraically identical to sum_{g=0}^3 pi_ig * raw7_g, exact bit-zero delta when nuc7 == bg7
    raw7_n = bg7 + torch.einsum("bng,bgk->bnk", pi_ig[..., 1:], nuc7 - bg7)

    sigma_w0_n = torch.exp(raw7_n[..., 0])
    a_act_n = torch.exp(raw7_n[..., 1])
    c_f_n = raw7_n[..., 2]
    lam_u_n = torch.sigmoid(raw7_n[..., 3])
    eta_w_n = torch.exp(raw7_n[..., 4])
    lam_e_n = torch.sigmoid(raw7_n[..., 5]) / d_ticks_t.to(torch.float32)[:, None].clamp_min(1.0)
    lam_w_n = torch.sigmoid(raw7_n[..., 6])

    n_p4_b = torch.stack([a_act_n, c_f_n, 1.0 - lam_u_n, lam_e_n], dim=-1).contiguous()
    n_p2_b = torch.stack([eta_w_n, 1.0 - lam_w_n], dim=-1).contiguous()
    return {
        "sigma_w0_n": sigma_w0_n.contiguous(),
        "c_f_mid_max": c_f_n[:, :N_MID].abs().amax(dim=1).contiguous(),
        "n_p4_b": n_p4_b,
        "n_p2_b": n_p2_b,
    }


def init_mac_v7_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int = MAX_P,
    action_dim: int = MAX_A,
    mem_mode: str | None = None,
    spatial_mode: str | None = None,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    p_dim, a_dim = int(port_dim), int(action_dim)
    assert p_dim == MAX_P and a_dim == MAX_A

    eff_mm, eff_sm = _infer_modes_from_dim(int(g_dev.shape[-1]), mem_mode=mem_mode, spatial_mode=spatial_mode)
    dec = decode_v7_genome(g_dev, mem_mode=eff_mm, spatial_mode=eff_sm)
    d_ticks_t = dec["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()

    ps_base = default_sensory_coords(p_dim, 3, device)
    pm_base = default_motor_coords(a_dim, 3, device)
    per_neuron = eff_sm == "multinuclei"

    if not per_neuron:
        uniq_map: dict[int, int] = {}
        uniq_seeds: list[int] = []
        seed_idx_list: list[int] = []
        for rs in birth_seeds:
            sk = int(rs)
            if sk not in uniq_map:
                uniq_map[sk] = len(uniq_seeds)
                uniq_seeds.append(sk)
            seed_idx_list.append(uniq_map[sk])

        entries = [_get_or_build_local_g16_geom(sk, p_dim, a_dim) for sk in uniq_seeds]
        u_len = len(uniq_seeds)
        pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
        pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()
        pos_mid_u = torch.stack([e["pos_mid"] for e in entries], dim=0).to(device)
        zw_u = torch.stack([e["zw"] for e in entries], dim=0).to(device)
        syn_nb_u = torch.stack([e["syn_nb"] for e in entries], dim=0).to(device)
        syn_u_u = torch.stack([e["syn_u"] for e in entries], dim=0).to(device)
        s_to_m_shortcuts = sum(int(e["sc"]) for e in entries)
        assert s_to_m_shortcuts == 0
        pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()

        gather_idx = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
        geom_id_b = gather_idx.to(torch.int32).contiguous()
        zw_b = zw_u.index_select(0, gather_idx)
        sigma_w0 = dec["sigma_w0"].to(device=device, dtype=torch.float32).reshape(b_size)
        w_init = (sigma_w0[:, None, None] * zw_b).contiguous()
        cf_b_vec = dec["c_f"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()
        n_p4_b = None
        n_p2_b = None
    else:
        sp_slice = torch.cat(
            [
                dec["nuc_mu"].reshape(b_size, 9),
                dec["nuc_sigma"].reshape(b_size, 3),
                dec["nuc_w_mix_raw"].reshape(b_size, 3),
            ],
            dim=-1,
        ).detach().cpu().numpy()
        uniq_mn_map: dict[tuple[int, bytes], int] = {}
        rep_b_idx: list[int] = []
        rep_seeds: list[int] = []
        geom_idx_list: list[int] = []
        for bi, rs in enumerate(birth_seeds):
            key = (int(rs), sp_slice[bi].tobytes())
            if key not in uniq_mn_map:
                uniq_mn_map[key] = len(rep_b_idx)
                rep_b_idx.append(bi)
                rep_seeds.append(int(rs))
            geom_idx_list.append(uniq_mn_map[key])

        u_len = len(rep_b_idx)
        rep_idx_t = torch.tensor(rep_b_idx, dtype=torch.long, device=device)
        tpls = [_get_or_build_mn_seed_tpl(sk) for sk in rep_seeds]
        eps_fg_u = torch.stack([t[0] for t in tpls], dim=0).to(device)
        zw_tpl_u = torch.stack([t[1] for t in tpls], dim=0).to(device)
        pos_mid_u = _sample_multinuclei_pos_mid_u(
            nuc_mu_u=dec["nuc_mu"].index_select(0, rep_idx_t),
            nuc_sigma_u=dec["nuc_sigma"].index_select(0, rep_idx_t),
            nuc_w_mix_raw_u=dec["nuc_w_mix_raw"].index_select(0, rep_idx_t),
            eps_fg_u=eps_fg_u,
        )
        pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
        pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()
        pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()

        syn_nb_chunks: list[torch.Tensor] = []
        syn_u_chunks: list[torch.Tensor] = []
        chunk_u = 32
        for cs in range(0, u_len, chunk_u):
            ce = min(u_len, cs + chunk_u)
            nb_c, _, u_c = v6._build_v6_syn_geometry(
                topo="box768_k8_local",
                pos_s_u=pos_s_u[cs:ce],
                pos_mid_u=pos_mid_u[cs:ce],
                pos_m_u=pos_m_u[cs:ce],
                port_dim=p_dim,
                n_mid=N_MID,
                action_dim=a_dim,
                long_range_scores_u=None,
            )
            syn_nb_chunks.append(nb_c)
            syn_u_chunks.append(u_c)
        syn_nb_u = torch.cat(syn_nb_chunks, dim=0).contiguous()
        syn_u_u = torch.cat(syn_u_chunks, dim=0).contiguous()
        s_to_m_shortcuts = int((syn_nb_u[:, N_MID:, :] < p_dim).sum().item())
        assert s_to_m_shortcuts == 0, f"Unexpected S->M shortcuts in multinuclei graph: {s_to_m_shortcuts}"

        gather_idx = torch.tensor(geom_idx_list, dtype=torch.long, device=device)
        geom_id_b = gather_idx.to(torch.int32).contiguous()
        zw_b = zw_tpl_u.index_select(0, gather_idx)
        pos_tis_b = pos_src_u.index_select(0, gather_idx)[:, p_dim:, :]
        interp = _interpolate_multinuclei_params(pos_tis_b=pos_tis_b, dec=dec, d_ticks_t=d_ticks_t)
        w_init = (interp["sigma_w0_n"][:, :, None] * zw_b).contiguous()
        cf_b_vec = interp["c_f_mid_max"]
        n_p4_b = interp["n_p4_b"]
        n_p2_b = interp["n_p2_b"]

    w_T = w_init.transpose(1, 2).contiguous()

    pb: dict[str, Any] = {
        "topo": TOPO_NAME,
        "mem_mode": eff_mm,
        "spatial_mode": eff_sm,
        "per_neuron_params": bool(per_neuron),
        "k_syn": K_SYN,
        "space_dim": 3,
        "port_dim": p_dim,
        "n_mid": N_MID,
        "action_dim": a_dim,
        "n_tis": N_TIS,
        "n_src": N_SRC,
        "d_ticks": d_ticks_t,
        "s_to_m_shortcuts": int(s_to_m_shortcuts),
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_u,
        "syn_nb_uT": syn_nb_u.transpose(1, 2).contiguous(),
        "syn_ux_uT": syn_u_u[..., 0].transpose(1, 2).contiguous(),
        "syn_uy_uT": syn_u_u[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_uT": syn_u_u[..., 2].transpose(1, 2).contiguous(),
        "c_f_b": cf_b_vec,
        "n_p4_b": n_p4_b,
        "n_p2_b": n_p2_b,
    }
    for k_g in ("a_act", "dt", "mu_visc", "nu", "c_io_s_pos", "c_io_s_neg", "c_io_m", "eta_w", "lam_e", "lam_r", "lam_w"):
        pb[f"{k_g}_b"] = dec[k_g].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()
    if eff_mm == "leaky":
        pb["lam_u_b"] = dec["lam_u"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()
    else:
        pb["lam_u_b"] = torch.ones((b_size,), dtype=torch.float32, device=device)

    sb: dict[str, Any] = {
        "W_T": w_T,
        "e_mat_T": torch.zeros((b_size, K_SYN, N_TIS), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "z_mot": torch.zeros((b_size, MAX_A), dtype=torch.float32, device=device),
        "p": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "vel_x": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "vel_y": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "vel_z": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "g_nforce": torch.zeros((b_size, N_TIS, 4), dtype=torch.float32, device=device),
        "g_fc": torch.zeros((b_size, MAC_CELLS, 4), dtype=torch.float32, device=device),
        "g_adv_xy": torch.zeros((b_size, 2, MAC_CELLS), dtype=torch.float32, device=device),
    }
    pack_v7_coalesced_buffers(sb, pb)
    return sb, pb


def permute_mac_v7_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sync_v7_W_T_from_L(sb)
    dev = sb["h"].device
    p_dim = int(pb["port_dim"])
    n_mid = int(pb["n_mid"])

    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int16)

    sb_p: dict[str, Any] = {}
    for k, v in sb.items():
        if v is None or not isinstance(v, torch.Tensor):
            sb_p[k] = v
        elif k in ("W_T", "e_mat_T"):
            sb_p[k] = v[:, :, tis_perm].contiguous()
        elif k in ("h", "u", "p", "vel_x", "vel_y", "vel_z", "g_nforce"):
            sb_p[k] = v[:, tis_perm].contiguous()
        elif k == "z_mot":
            sb_p[k] = v[:, ap].contiguous()
        else:
            sb_p[k] = v.clone()

    pb_p: dict[str, Any] = {}
    for k, v in pb.items():
        if v is None or not isinstance(v, torch.Tensor):
            pb_p[k] = v
        elif k == "pos_src_u":
            pb_p[k] = v[:, src_perm, :].contiguous()
        elif k in ("syn_ux_uT", "syn_uy_uT", "syn_uz_uT"):
            pb_p[k] = v[:, :, tis_perm].contiguous()
        elif k == "syn_nb_uT":
            pb_p[k] = inv_src[v.long()][:, :, tis_perm].contiguous()
        elif k in ("n_p4_b", "n_p2_b"):
            pb_p[k] = v[:, tis_perm, :].contiguous()
        else:
            pb_p[k] = v.clone()

    pack_v7_coalesced_buffers(sb_p, pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# NVRTC CUDA Kernel (16^3 Pure Incompressible Chorin Projection, 0B Spill)
# ---------------------------------------------------------------------------

def _build_v7_g16_source(block_threads: int = 512) -> str:
    spec_consts = "\n".join(
        [
            v2._format_c_1d(g16._SPEC16_NP["lam_n"], "c_lam_N"),
            v2._format_c_1d(g16._SPEC16_NP["lam_d"], "c_lam_D"),
            v2._format_c_1d(g16._SPEC16_NP["dx_eig"], "c_dx_eig"),
            g16._format_c_2d(g16._SPEC16_NP["dct2_odd16"], "c_dct2_odd16"),
            g16._format_c_2d(g16._SPEC16_NP["dct2_odd16_t"], "c_dct2_odd16_t"),
            g16._format_c_2d(g16._SPEC16_NP["dst1_odd16"], "c_dst1_odd16"),
        ]
    )
    defs = f"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define INPUT_PULSE __PULSE__
#define USE_LEAKY_MEM __LEAKY__
#define PER_NEURON_PARAMS __PER_NEURON__
#define BLOCK_THREADS {int(block_threads)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define MIN_BLKS 1
#define K_SYN 8
#define K_SHIFT 3
#define K_MASK 7
#define K_RED_INIT 4
#define MAX_TIS 772
#define MAX_MID 768
#define MAX_SRC 788
#define MAX_P 16
#define MAX_A 4
#define MAC_N 16
#define MAC_CELLS 4096
#define INV_S16 (1.0f / 32767.0f)
#define INV_SQRT2 0.70710678118654752440f
#define ISQ8 0.35355339059327376f
#define C8_1 0.46193976625564338f
#define C8_3 0.19134171618254489f
#define C16_1 0.49039264020161522f
#define C16_3 0.41573480615127262f
#define C16_5 0.27778511650980111f
#define C16_7 0.09754516100806413f
"""
    helpers = r"""
__device__ __forceinline__ float fast_tanhf(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int mac_idx16(int ix, int iy, int iz) {
    return (ix << 8) | (iy << 4) | iz;
}

__device__ __forceinline__ float get_vx16(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 16) return 0.0f;
    iy = min(15, max(0, iy));
    iz = min(15, max(0, iz));
    return sh_vx[mac_idx16(ix, iy, iz)];
}

__device__ __forceinline__ float get_vy16(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 16) return 0.0f;
    ix = min(15, max(0, ix));
    iz = min(15, max(0, iz));
    return sh_vy[mac_idx16(ix, iy, iz)];
}

__device__ __forceinline__ float get_vz16(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 16) return 0.0f;
    ix = min(15, max(0, ix));
    iy = min(15, max(0, iy));
    return sh_vz[mac_idx16(ix, iy, iz)];
}

__device__ __forceinline__ void dct2_fwd8(float r[8]) {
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

__device__ __forceinline__ void dct2_inv8(float r[8]) {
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

__device__ __forceinline__ void dst1_sym8(float r[8]) {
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

__device__ __forceinline__ void dct2_fwd16(float r[16]) {
    float ev[8], df[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = r[i], b = r[15 - i];
        ev[i] = a + b;
        df[i] = a - b;
    }
    dct2_fwd8(ev);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        r[2 * p] = ev[p] * INV_SQRT2;
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) s += c_dct2_odd16[p][j] * df[j];
        r[2 * p + 1] = s;
    }
}

__device__ __forceinline__ void dct2_inv16(float r[16]) {
    float ev[8], od[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        ev[p] = r[2 * p] * INV_SQRT2;
        od[p] = r[2 * p + 1];
    }
    dct2_inv8(ev);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float md = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) md += c_dct2_odd16_t[i][p] * od[p];
        r[i] = ev[i] + md;
        r[15 - i] = ev[i] - md;
    }
}

__device__ __forceinline__ void dst1_sym16(float r[16]) {
    float ev[8], s[8];
    ev[0] = 0.0f;
    s[0] = r[8];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        float a = r[k], b = r[16 - k];
        ev[k] = a - b;
        s[k] = a + b;
    }
    dst1_sym8(ev);
    r[0] = 0.0f;
    #pragma unroll
    for (int p = 1; p < 8; ++p) r[2 * p] = ev[p] * INV_SQRT2;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc += c_dst1_odd16[p][k] * s[k];
        r[2 * p + 1] = acc;
    }
}

__device__ __forceinline__ float sample_vx16(const float* sh_vx, float gx, float gy, float gz) {
    float sx = fminf(16.0f, fmaxf(0.0f, gx));
    int i0 = min(15, (int)sx); float tx = sx - (float)i0; int i1 = (i0 + 1) & 15;
    float sy = fminf(15.0f, fmaxf(0.0f, gy));
    int j0 = min(14, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(15.0f, fmaxf(0.0f, gz));
    int k0 = min(14, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b0 = i0 << 8, b1 = i1 << 8, y0 = j0 << 4, y1 = j1 << 4;
    float v00 = wz0 * sh_vx[b0 | y0 | k0] + tz * sh_vx[b0 | y0 | k1];
    float v01 = wz0 * sh_vx[b0 | y1 | k0] + tz * sh_vx[b0 | y1 | k1];
    float v10 = wz0 * sh_vx[b1 | y0 | k0] + tz * sh_vx[b1 | y0 | k1];
    float v11 = wz0 * sh_vx[b1 | y1 | k0] + tz * sh_vx[b1 | y1 | k1];
    return (1.0f - tx) * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy16(const float* sh_vy, float gx, float gy, float gz) {
    float sx = fminf(15.0f, fmaxf(0.0f, gx));
    int i0 = min(14, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(16.0f, fmaxf(0.0f, gy));
    int j0 = min(15, (int)sy); float ty = sy - (float)j0; int j1 = (j0 + 1) & 15;
    float sz = fminf(15.0f, fmaxf(0.0f, gz));
    int k0 = min(14, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wz0 = 1.0f - tz;
    int x0 = i0 << 8, x1 = i1 << 8, y0 = j0 << 4, y1 = j1 << 4;
    float v00 = wz0 * sh_vy[x0 | y0 | k0] + tz * sh_vy[x0 | y0 | k1];
    float v10 = wz0 * sh_vy[x1 | y0 | k0] + tz * sh_vy[x1 | y0 | k1];
    float v01 = wz0 * sh_vy[x0 | y1 | k0] + tz * sh_vy[x0 | y1 | k1];
    float v11 = wz0 * sh_vy[x1 | y1 | k0] + tz * sh_vy[x1 | y1 | k1];
    return (1.0f - ty) * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
}

__device__ __forceinline__ float sample_vz16(const float* sh_vz, float gx, float gy, float gz) {
    float sx = fminf(15.0f, fmaxf(0.0f, gx));
    int i0 = min(14, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(15.0f, fmaxf(0.0f, gy));
    int j0 = min(14, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(16.0f, fmaxf(0.0f, gz));
    int k0 = min(15, (int)sz); float tz = sz - (float)k0; int k1 = (k0 + 1) & 15;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b00 = (i0 << 8) | (j0 << 4), b01 = (i0 << 8) | (j1 << 4);
    int b10 = (i1 << 8) | (j0 << 4), b11 = (i1 << 8) | (j1 << 4);
    float v00 = wz0 * sh_vz[b00 | k0] + tz * sh_vz[b00 | k1];
    float v01 = wz0 * sh_vz[b01 | k0] + tz * sh_vz[b01 | k1];
    float v10 = wz0 * sh_vz[b10 | k0] + tz * sh_vz[b10 | k1];
    float v11 = wz0 * sh_vz[b11 | k0] + tz * sh_vz[b11 | k1];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void g2p_from_f4_16(
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g2p_f4_u, int g, int n_tis, int tid_tis,
    float &vx_out, float &vy_out, float &vz_out
) {
    float4 d = __ldg(&g2p_f4_u[g * n_tis + tid_tis]);
    int pk = __float_as_int(d.w);
    int i0_c = pk & 15, j0_c = (pk >> 4) & 15, k0_c = (pk >> 8) & 15;
    float tx_c = d.x, ty_c = d.y, tz_c = d.z;
    float wx0_c = 1.0f - tx_c, wy0_c = 1.0f - ty_c, wz0_c = 1.0f - tz_c;
    int y0_c = j0_c << 4, y1_c = (j0_c + 1) << 4;
    {
        int i0_f = (pk >> 12) & 15;
        float tx_f = tx_c + 0.5f - (float)(i0_f - i0_c);
        int b0 = (i0_f & 15) << 8, b1 = ((i0_f + 1) & 15) << 8;
        float v00 = wz0_c * sh_vx[b0 | y0_c | k0_c] + tz_c * sh_vx[b0 | y0_c | (k0_c + 1)];
        float v01 = wz0_c * sh_vx[b0 | y1_c | k0_c] + tz_c * sh_vx[b0 | y1_c | (k0_c + 1)];
        float v10 = wz0_c * sh_vx[b1 | y0_c | k0_c] + tz_c * sh_vx[b1 | y0_c | (k0_c + 1)];
        float v11 = wz0_c * sh_vx[b1 | y1_c | k0_c] + tz_c * sh_vx[b1 | y1_c | (k0_c + 1)];
        vx_out = (1.0f - tx_f) * (wy0_c * v00 + ty_c * v01) + tx_f * (wy0_c * v10 + ty_c * v11);
    }
    {
        int j0_f = (pk >> 16) & 15;
        float ty_f = ty_c + 0.5f - (float)(j0_f - j0_c);
        int x0 = i0_c << 8, x1 = (i0_c + 1) << 8, yf0 = (j0_f & 15) << 4, yf1 = ((j0_f + 1) & 15) << 4;
        float v00 = wz0_c * sh_vy[x0 | yf0 | k0_c] + tz_c * sh_vy[x0 | yf0 | (k0_c + 1)];
        float v10 = wz0_c * sh_vy[x1 | yf0 | k0_c] + tz_c * sh_vy[x1 | yf0 | (k0_c + 1)];
        float v01 = wz0_c * sh_vy[x0 | yf1 | k0_c] + tz_c * sh_vy[x0 | yf1 | (k0_c + 1)];
        float v11 = wz0_c * sh_vy[x1 | yf1 | k0_c] + tz_c * sh_vy[x1 | yf1 | (k0_c + 1)];
        vy_out = (1.0f - ty_f) * (wx0_c * v00 + tx_c * v10) + ty_f * (wx0_c * v01 + tx_c * v11);
    }
    {
        int k0_f = (pk >> 20) & 15;
        float tz_f = tz_c + 0.5f - (float)(k0_f - k0_c);
        float wz0_f = 1.0f - tz_f;
        int kf0 = k0_f & 15, kf1 = (k0_f + 1) & 15;
        int b00 = (i0_c << 8) | y0_c, b01 = (i0_c << 8) | y1_c;
        int b10 = ((i0_c + 1) << 8) | y0_c, b11 = ((i0_c + 1) << 8) | y1_c;
        float v00 = wz0_f * sh_vz[b00 | kf0] + tz_f * sh_vz[b00 | kf1];
        float v01 = wz0_f * sh_vz[b01 | kf0] + tz_f * sh_vz[b01 | kf1];
        float v10 = wz0_f * sh_vz[b10 | kf0] + tz_f * sh_vz[b10 | kf1];
        float v11 = wz0_f * sh_vz[b11 | kf0] + tz_f * sh_vz[b11 | kf1];
        vz_out = wx0_c * (wy0_c * v00 + ty_c * v01) + tx_c * (wy0_c * v10 + ty_c * v11);
    }
}

__device__ __forceinline__ float sample_p_from_pos16(
    const float* sh_p, const float* pos_src_u, int g, int n_src, int p_dim, int tid_tis
) {
    int ps = (g * n_src + p_dim + tid_tis) * 3;
    float sx_c = fminf(15.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 0]) * 16.0f - 0.5f));
    float sy_c = fminf(15.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 1]) * 16.0f - 0.5f));
    float sz_c = fminf(15.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 2]) * 16.0f - 0.5f));
    int i0 = min(14, (int)sx_c); float tx = sx_c - (float)i0; int i1 = i0 + 1;
    int j0 = min(14, (int)sy_c); float ty = sy_c - (float)j0; int j1 = j0 + 1;
    int k0 = min(14, (int)sz_c); float tz = sz_c - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx16(i0, j0, k0)] + tz * sh_p[mac_idx16(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx16(i0, j1, k0)] + tz * sh_p[mac_idx16(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx16(i1, j0, k0)] + tz * sh_p[mac_idx16(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx16(i1, j1, k0)] + tz * sh_p[mac_idx16(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float step_b16_vx(
    int ix, int iy, int iz, float damp_v, float dt, float dt16, bool has_push,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int c = mac_idx16(ix, iy, iz), cm = c - 256;
    float ux = sh_vx[c];
    float uy = 0.25f * (get_vy16(sh_vy, ix - 1, iy, iz)     + get_vy16(sh_vy, ix, iy, iz)
                      + get_vy16(sh_vy, ix - 1, iy + 1, iz) + get_vy16(sh_vy, ix, iy + 1, iz));
    float uz = 0.25f * (get_vz16(sh_vz, ix - 1, iy, iz)     + get_vz16(sh_vz, ix, iy, iz)
                      + get_vz16(sh_vz, ix - 1, iy, iz + 1) + get_vz16(sh_vz, ix, iy, iz + 1));
    float avx = sample_vx16(sh_vx, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
    float fx = has_push ? (0.5f * dt * (g_fc_b[cm].x + fc_c.x)) : 0.0f;
    return damp_v * avx + fx;
}

__device__ __forceinline__ float step_b16_vy(
    int ix, int iy, int iz, float damp_v, float dt, float dt16, bool has_push,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int c = mac_idx16(ix, iy, iz), cm = c - 16;
    float ux = 0.25f * (get_vx16(sh_vx, ix, iy - 1, iz) + get_vx16(sh_vx, ix + 1, iy - 1, iz)
                      + get_vx16(sh_vx, ix, iy, iz)     + get_vx16(sh_vx, ix + 1, iy, iz));
    float uy = sh_vy[c];
    float uz = 0.25f * (get_vz16(sh_vz, ix, iy - 1, iz)     + get_vz16(sh_vz, ix, iy, iz)
                      + get_vz16(sh_vz, ix, iy - 1, iz + 1) + get_vz16(sh_vz, ix, iy, iz + 1));
    float avy = sample_vy16(sh_vy, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
    float fy = has_push ? (0.5f * dt * (g_fc_b[cm].y + fc_c.y)) : 0.0f;
    return damp_v * avy + fy;
}

__device__ __forceinline__ float step_b16_vz(
    int ix, int iy, int iz, float damp_v, float dt, float dt16, bool has_push,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int c = mac_idx16(ix, iy, iz), cm = c - 1;
    float ux = 0.25f * (get_vx16(sh_vx, ix, iy, iz - 1) + get_vx16(sh_vx, ix + 1, iy, iz - 1)
                      + get_vx16(sh_vx, ix, iy, iz)     + get_vx16(sh_vx, ix + 1, iy, iz));
    float uy = 0.25f * (get_vy16(sh_vy, ix, iy, iz - 1) + get_vy16(sh_vy, ix, iy + 1, iz - 1)
                      + get_vy16(sh_vy, ix, iy, iz)     + get_vy16(sh_vy, ix, iy + 1, iz));
    float uz = sh_vz[c];
    float avz = sample_vz16(sh_vz, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
    float fz = has_push ? (0.5f * dt * (g_fc_b[cm].z + fc_c.z)) : 0.0f;
    return damp_v * avz + fz;
}

__device__ __forceinline__ float step_neural_mid_v7(
    int b, int i, int n_mid, int n_tis, int g_ebase, int b_ebase,
    float vx_o, float vy_o, float vz_o,
    float a_act, float c_f, float lam_e,
#if USE_LEAKY_MEM
    float om_lu, float* sh_u,
#endif
    const float* sh_h,
    const short4* __restrict__ syn_u4_mL,
    const float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    float4* __restrict__ g_nforce
) {
    float v_dot_x = vx_o * INV_S16, v_dot_y = vy_o * INV_S16, v_dot_z = vz_o * INV_S16;
    float z_i = 0.0f;
#if !FROZEN_FLUID
    float jx = 0.0f, jy = 0.0f, jz = 0.0f;
#endif
#if PLASTIC
    float gh_r[K_SYN];
#endif
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_ebase + off]);
        float g_r = fmaxf(0.0f, v_dot_x * (float)u4.x + v_dot_y * (float)u4.y + v_dot_z * (float)u4.z);
        float gh = g_r * sh_h[(int)u4.w];
#if PLASTIC
        gh_r[r] = gh;
#endif
        float m_r = W_mL[b_ebase + off] * gh;
        z_i += m_r;
#if !FROZEN_FLUID
        jx += m_r * (float)u4.x;
        jy += m_r * (float)u4.y;
        jz += m_r * (float)u4.z;
#endif
    }
#if USE_LEAKY_MEM
    float u_i = om_lu * sh_u[i] + z_i;
    sh_u[i] = u_i;
    float hp_i = fmaxf(0.0f, fast_tanhf(a_act * u_i));
#else
    float hp_i = fmaxf(0.0f, fast_tanhf(a_act * z_i));
#endif
#if PLASTIC
    float om_le = 1.0f - lam_e, le_h = lam_e * hp_i;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        e_mL[bi] = om_le * e_mL[bi] + le_h * gh_r[r];
    }
#endif
#if !FROZEN_FLUID
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
    if (hp_i > 0.0f && c_f != 0.0f) {
        float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
        float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
        if (jn > 0.0f) {
            float fs = (c_f * hp_i) / (jn + 1e-8f);
            fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
        }
    }
    g_nforce[b * n_tis + i] = make_float4(fx_n, fy_n, fz_n, 0.0f);
#endif
    return hp_i;
}

#if PLASTIC
__device__ __forceinline__ void plastic_update_mid_v7(
    int i, int n_mid, int b_ebase,
    float eta_dl, float om_lw,
    float* __restrict__ W_mL, const float* __restrict__ e_mL
#if COLLECT_DIAG
    , float &local_mw
#endif
) {
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        float w_new = om_lw * W_mL[bi] + eta_dl * e_mL[bi];
        W_mL[bi] = w_new;
#if COLLECT_DIAG
        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
    }
}
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v7_pure_g16_chunk(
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
    float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    const short4* __restrict__ syn_u4_aL,
    float* __restrict__ W_aL,
    float* __restrict__ e_aL,
    const float* __restrict__ a_act_b,
    const float* __restrict__ c_f_b,
    const float* __restrict__ dt_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ c_io_s_pos_b,
    const float* __restrict__ c_io_s_neg_b,
    const float* __restrict__ c_io_m_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ lam_e_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ lam_w_b,
    const float* __restrict__ lam_u_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_z_mot,
    float* __restrict__ g_p,
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
    float* __restrict__ g_vel_z,
    float* __restrict__ g_grid_p,
    float* __restrict__ g_grid_vx,
    float* __restrict__ g_grid_vy,
    float* __restrict__ g_grid_vz,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_score_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_acc,
    float* __restrict__ diag_max_w,
    const short* __restrict__ p2g_csr_off_u,
    const short* __restrict__ p2g_csr_n_u,
    const float* __restrict__ p2g_csr_w_u,
    const float4* __restrict__ g2p_f4_u,
    float4* __restrict__ g_nforce,
    float4* __restrict__ g_fc,
    float* __restrict__ g_adv_xy,
    const signed char* __restrict__ io_cell_port_u,
    const float* __restrict__ io_cell_w_u,
    const float4* __restrict__ n_p4_b,
    const float2* __restrict__ n_p2_b
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    extern __shared__ float sh_dyn[];
    #define sh_vx     (sh_dyn)
    #define sh_vy     (sh_dyn + MAC_CELLS)
    #define sh_vz     (sh_dyn + 2 * MAC_CELLS)
    #define sh_p_grid (sh_dyn + 3 * MAC_CELLS)
#if !FROZEN_FLUID
    #define sh_tmp     (sh_dyn + 4 * MAC_CELLS)
    #define sh_vel_x   (sh_tmp)
    #define sh_vel_y   (sh_tmp + MAX_TIS)
    #define sh_vel_z   (sh_tmp + 2 * MAX_TIS)
    #define sh_hp_next (sh_tmp + 3 * MAX_TIS)
#else
    #define sh_vel_x   (sh_dyn + 4 * MAC_CELLS)
    #define sh_vel_y   (sh_dyn + 4 * MAC_CELLS + MAX_TIS)
    #define sh_vel_z   (sh_dyn + 4 * MAC_CELLS + 2 * MAX_TIS)
    #define sh_hp_next (sh_dyn + 4 * MAC_CELLS + 3 * MAX_TIS)
#endif

    __shared__ float sh_h[MAX_SRC];
#if USE_LEAKY_MEM
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_om_lu;
#endif
    __shared__ float sh_io_q[MAX_P + MAX_A];
    __shared__ float sh_mz[MAX_A];
    __shared__ float sh_mw[MAX_A * K_SYN];
#if PLASTIC
    __shared__ float sh_me[MAX_A * K_SYN];
#endif

    __shared__ float sh_a_act, sh_c_f, sh_dt, sh_mu_visc, sh_nu, sh_cio_sp, sh_cio_sn, sh_cio_m;
    __shared__ float sh_eta_w, sh_lam_e, sh_lam_r, sh_lam_w;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks, sh_has_push;

#if COLLECT_DIAG
    __shared__ float sh_wred[NUM_WARPS];
    __shared__ float sh_wred2[NUM_WARPS];
    __shared__ float sh_wmax[NUM_WARPS];
    __shared__ double sh_acc_vx;
    __shared__ double sh_acc_vn;
    __shared__ float sh_max_w_blk;
#endif

    if (tid == 0) {
        int g0 = geom_id_b[b];
        sh_g = g0;
        sh_a_act = a_act_b[b];
        float cf = c_f_b[b];
        sh_c_f = cf;
        sh_has_push = (cf != 0.0f) ? 1 : 0;
        sh_dt = dt_b[b];
        sh_mu_visc = mu_visc_b[b];
        sh_nu = nu_b[b];
        sh_cio_sp = c_io_s_pos_b[b];
        sh_cio_sn = c_io_s_neg_b[b];
        sh_cio_m = c_io_m_b[b];
        sh_eta_w = eta_w_b[b];
        sh_lam_e = lam_e_b[b];
        sh_lam_r = lam_r_b[b];
        sh_lam_w = lam_w_b[b];
#if USE_LEAKY_MEM
        sh_om_lu = 1.0f - lam_u_b[b];
#endif
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_g_ebase = g0 * (K_SYN * n_mid);
        sh_b_ebase = b * (K_SYN * n_mid);
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
#if COLLECT_DIAG
        sh_acc_vx = 0.0;
        sh_acc_vn = 0.0;
        sh_max_w_blk = diag_max_w ? diag_max_w[b] : 0.0f;
#endif
    }

    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        float hi = g_h[bt];
        sh_h[p_dim + i] = hi;
#if USE_LEAKY_MEM
        sh_u[i] = g_u[bt];
#endif
        if (i >= n_mid) {
            int am = i - n_mid;
            sh_mz[am] = g_z_mot[b * a_dim + am];
        }
    }
    __syncthreads();
    if (tid < a_dim) {
        sh_io_q[p_dim + tid] = sh_cio_m * sh_h[p_dim + n_mid + tid];
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        sh_me[tid] = e_aL[ai];
#endif
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
        sh_p_grid[c] = g_grid_p[bg];
        sh_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[c] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_vz[c] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
    }
    __syncthreads();

    bool has_push = (sh_has_push != 0);
    int g0_c = sh_g, g_eb_c = sh_g_ebase, b_eb_c = sh_b_ebase;
    float dt_c = sh_dt, mv_dt = sh_mu_visc * dt_c, damp_v = __expf(-(sh_nu * dt_c)), dt16 = dt_c * 16.0f;
    float inv_dt_p = 1.0f / fmaxf(dt_c, 1e-12f);

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];
            sh_h[tid] = sv;
            sh_io_q[tid] = sh_cio_sp * fmaxf(sv, 0.0f) + sh_cio_sn * fmaxf(-sv, 0.0f);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < sh_dticks; ++tau) {
#if INPUT_PULSE
            if (tau == 1) {
                if (tid < p_dim) {
                    sh_h[tid] = 0.0f;
                    sh_io_q[tid] = 0.0f;
                }
                __syncthreads();
            }
#endif
#if !FROZEN_FLUID
            // 1) Zero-atomic Mid P2G CSR
            if (has_push) {
                float4* g_fc_b = g_fc + b * MAC_CELLS;
                int off_base = g0_c * (MAC_CELLS + 1);
                int csr_base = g0_c * 6144;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int e0 = (int)__ldg(&p2g_csr_off_u[off_base + c]);
                    int e1 = (int)__ldg(&p2g_csr_off_u[off_base + c + 1]);
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                    for (int e = e0; e < e1; ++e) {
                        int nid = (int)__ldg(&p2g_csr_n_u[csr_base + e]);
                        float w = __ldg(&p2g_csr_w_u[csr_base + e]);
                        float4 nf = g_nforce[b * n_tis + nid];
                        sx += w * nf.x; sy += w * nf.y; sz += w * nf.z;
                    }
                    g_fc_b[c] = make_float4(sx, sy, sz, 0.0f);
                }
            }
            __syncthreads();

            // 2) Step B (adv + damp + mid push) + build q_io in sh_p_grid
            {
                const float4* g_fc_b = g_fc + b * MAC_CELLS;
                float* g_advx_b = g_adv_xy + (b * 2) * MAC_CELLS;
                float* g_advy_b = g_adv_xy + (b * 2 + 1) * MAC_CELLS;
                int io_base = g0_c * MAC_CELLS;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    float4 fc_c = has_push ? g_fc_b[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    g_advx_b[c] = (ix >= 1) ? step_b16_vx(ix, iy, iz, damp_v, dt_c, dt16, has_push, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    g_advy_b[c] = (iy >= 1) ? step_b16_vy(ix, iy, iz, damp_v, dt_c, dt16, has_push, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    sh_tmp[c]   = (iz >= 1) ? step_b16_vz(ix, iy, iz, damp_v, dt_c, dt16, has_push, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    signed char pid = __ldg(&io_cell_port_u[io_base + c]);
                    sh_p_grid[c] = (pid >= 0) ? (__ldg(&io_cell_w_u[io_base + c]) * sh_io_q[(int)pid]) : 0.0f;
                }
            }
            __syncthreads();

            // 2b) z_fwd -> sh_vx, sh_vy, sh_vz, sh_p_grid
            {
                const float* g_advx_b = g_adv_xy + (b * 2) * MAC_CELLS;
                const float* g_advy_b = g_adv_xy + (b * 2 + 1) * MAC_CELLS;
                for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                    int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15, base = line << 4;
                    const float* src = (f == 0) ? g_advx_b : ((f == 1) ? g_advy_b : ((f == 2) ? sh_tmp : sh_p_grid));
                    float* dst       = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz  : sh_p_grid));
                    if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                        float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(dst + base)      = z4;
                        *reinterpret_cast<float4*>(dst + base + 4)  = z4;
                        *reinterpret_cast<float4*>(dst + base + 8)  = z4;
                        *reinterpret_cast<float4*>(dst + base + 12) = z4;
                    } else {
                        float4 v0 = *reinterpret_cast<const float4*>(src + base);
                        float4 v1 = *reinterpret_cast<const float4*>(src + base + 4);
                        float4 v2 = *reinterpret_cast<const float4*>(src + base + 8);
                        float4 v3 = *reinterpret_cast<const float4*>(src + base + 12);
                        float r[16] = {
                            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                        };
                        if (f == 2) { r[0] = 0.0f; dst1_sym16(r); } else { dct2_fwd16(r); }
                        *reinterpret_cast<float4*>(dst + base)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                        *reinterpret_cast<float4*>(dst + base + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                        *reinterpret_cast<float4*>(dst + base + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                        *reinterpret_cast<float4*>(dst + base + 12) = make_float4(r[12], r[13], r[14], r[15]);
                    }
                }
            }
            __syncthreads();

            // 3) y_fwd
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + ((ix << 8) | iz);
                if ((f == 0 && ix == 0) || (f == 2 && iz == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = 0.0f;
                } else {
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
                    if (f == 1) { r[0] = 0.0f; dst1_sym16(r); } else { dct2_fwd16(r); }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
                }
            }
            __syncthreads();

            // 4) Fused x_fwd + exact viscosity + exact incompressible Chorin projection + x_inv
            #pragma unroll 1
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int line = id >> 2, f = id & 3, ky = line >> 4, kz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + line;
                float r[16];
                #pragma unroll
                for (int t = 0; t < 16; ++t) r[t] = ptr[t << 8];
                if (f == 0) {
                    r[0] = 0.0f; dst1_sym16(r);
                    float lyz = c_lam_N[ky] + c_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (c_lam_D[m - 1] + lyz));
                } else if (f == 1) {
                    if (ky == 0) {
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd16(r); float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (c_lam_N[m] + lyz));
                    }
                } else if (f == 2) {
                    if (kz == 0) {
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd16(r); float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (c_lam_N[m] + lyz));
                    }
                } else { dct2_fwd16(r); }

                int lane4_base = tid & 28;
                float lnyz = c_lam_N[ky] + c_lam_N[kz];
                float dy_vy = (ky >= 1) ? c_dx_eig[ky - 1] : 0.0f;
                float dz_vz = (kz >= 1) ? c_dx_eig[kz - 1] : 0.0f;
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    float mvx = __shfl_sync(0xffffffffu, r[m], lane4_base | 0);
                    float mvy = __shfl_sync(0xffffffffu, r[m], lane4_base | 1);
                    float mvz = __shfl_sync(0xffffffffu, r[m], lane4_base | 2);
                    float q_io_h = __shfl_sync(0xffffffffu, r[m], lane4_base | 3);
                    float dx_vx = (m >= 1) ? c_dx_eig[m - 1] : 0.0f;
                    float dv = dx_vx * mvx + dy_vy * mvy + dz_vz * mvz;
                    float phi_h = 0.0f;
                    if (!(m == 0 && line == 0)) {
                        float lam = c_lam_N[m] + lnyz;
                        phi_h = __fdividef(q_io_h - dv, lam);
                    }
                    if (f == 0)      r[m] = (m == 0) ? 0.0f : (r[m] + dx_vx * phi_h);
                    else if (f == 1) r[m] = (ky == 0) ? 0.0f : (r[m] + dy_vy * phi_h);
                    else if (f == 2) r[m] = (kz == 0) ? 0.0f : (r[m] + dz_vz * phi_h);
                    else             r[m] = phi_h * inv_dt_p;
                }
                if (f == 0) dst1_sym16(r);
                else if (f == 1) { if (ky != 0) dct2_inv16(r); }
                else if (f == 2) { if (kz != 0) dct2_inv16(r); }
                else dct2_inv16(r);
                #pragma unroll
                for (int t = 0; t < 16; ++t) ptr[t << 8] = r[t];
            }
            __syncthreads();

            // 5) y_inv
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + ((ix << 8) | iz);
                if ((f == 0 && ix == 0) || (f == 2 && iz == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = 0.0f;
                } else {
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
                    if (f == 1) { r[0] = 0.0f; dst1_sym16(r); r[0] = 0.0f; } else { dct2_inv16(r); }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
                }
            }
            __syncthreads();

            // 6) z_inv
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15, base = line << 4;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + base;
                if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4*>(ptr)      = z4;
                    *reinterpret_cast<float4*>(ptr + 4)  = z4;
                    *reinterpret_cast<float4*>(ptr + 8)  = z4;
                    *reinterpret_cast<float4*>(ptr + 12) = z4;
                } else {
                    float4 v0 = *reinterpret_cast<const float4*>(ptr);
                    float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
                    float4 v2 = *reinterpret_cast<const float4*>(ptr + 8);
                    float4 v3 = *reinterpret_cast<const float4*>(ptr + 12);
                    float r[16] = {
                        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                    };
                    if (f == 2) { r[0] = 0.0f; dst1_sym16(r); r[0] = 0.0f; } else { dct2_inv16(r); }
                    *reinterpret_cast<float4*>(ptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                    *reinterpret_cast<float4*>(ptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                    *reinterpret_cast<float4*>(ptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                    *reinterpret_cast<float4*>(ptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
                }
            }
            __syncthreads();
#endif

            // 7) G2P sampling (sh_tmp is free now in !FROZEN_FLUID)
#if COLLECT_DIAG
            float dvx = 0.0f, dvn = 0.0f;
#endif
            for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                float vxn, vyn, vzn;
                g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, i, vxn, vyn, vzn);
                sh_vel_x[i] = vxn; sh_vel_y[i] = vyn; sh_vel_z[i] = vzn;
#if COLLECT_DIAG
                dvx += vxn; dvn += sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
#endif
            }
#if COLLECT_DIAG
            for (int off_w = 16; off_w > 0; off_w >>= 1) {
                dvx += __shfl_down_sync(0xffffffffu, dvx, off_w);
                dvn += __shfl_down_sync(0xffffffffu, dvn, off_w);
            }
            if ((tid & 31) == 0) { sh_wred[tid >> 5] = dvx; sh_wred2[tid >> 5] = dvn; }
            __syncthreads();
            if (tid == 0) {
                float svx = 0.0f, svn = 0.0f;
                for (int w = 0; w < NUM_WARPS; ++w) { svx += sh_wred[w]; svn += sh_wred2[w]; }
                float inv_n = 1.0f / (float)n_tis;
                sh_acc_vx += (double)(svx * inv_n); sh_acc_vn += (double)(svn * inv_n);
            }
#else
            __syncthreads();
#endif

            // 8) Neural step (mid + motor): zero-bias max(0, tanh(a_act * u_or_z)) & max(0, v . u) dot weighting
            #pragma unroll 1
            for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
#if PER_NEURON_PARAMS
                float4 np4 = __ldg(&n_p4_b[b * n_tis + i]);
                sh_hp_next[i] = step_neural_mid_v7(
                    b, i, n_mid, n_tis, g_eb_c, b_eb_c,
                    sh_vel_x[i], sh_vel_y[i], sh_vel_z[i],
                    np4.x, np4.y, np4.w,
#if USE_LEAKY_MEM
                    np4.z, sh_u,
#endif
                    sh_h, syn_u4_mL, W_mL, e_mL, g_nforce
                );
#else
                sh_hp_next[i] = step_neural_mid_v7(
                    b, i, n_mid, n_tis, g_eb_c, b_eb_c,
                    sh_vel_x[i], sh_vel_y[i], sh_vel_z[i],
                    sh_a_act, sh_c_f, sh_lam_e,
#if USE_LEAKY_MEM
                    sh_om_lu, sh_u,
#endif
                    sh_h, syn_u4_mL, W_mL, e_mL, g_nforce
                );
#endif
            }
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> K_SHIFT, l8 = tid & K_MASK, ni = n_mid + am_i;
#if PER_NEURON_PARAMS
                float4 np4m = __ldg(&n_p4_b[b * n_tis + ni]);
                float a_act_m = np4m.x, lam_e_m = np4m.w;
#if USE_LEAKY_MEM
                float om_lu_m = np4m.z;
#endif
#else
                float a_act_m = sh_a_act, lam_e_m = sh_lam_e;
#if USE_LEAKY_MEM
                float om_lu_m = sh_om_lu;
#endif
#endif
#if USE_LEAKY_MEM
                float u_prev = sh_u[ni];
#endif
                float vdx = sh_vel_x[ni] * INV_S16, vdy = sh_vel_y[ni] * INV_S16, vdz = sh_vel_z[ni] * INV_S16;
                short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]);
                float g_r = fmaxf(0.0f, vdx * (float)u4.x + vdy * (float)u4.y + vdz * (float)u4.z);
                float gh = g_r * sh_h[(int)u4.w];
                float zm = sh_mw[tid] * gh;
                #pragma unroll
                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) zm += __shfl_xor_sync(0xffffffffu, zm, ow);
#if USE_LEAKY_MEM
                float u_m = om_lu_m * u_prev + zm;
                float hpm = fmaxf(0.0f, fast_tanhf(a_act_m * u_m));
                __syncwarp(0xffffffffu);
                if (l8 == 0) {
                    sh_u[ni] = u_m;
                    sh_mz[am_i] = u_m;
                    sh_hp_next[ni] = hpm;
                    sh_io_q[p_dim + am_i] = sh_cio_m * hpm;
                }
#else
                float hpm = fmaxf(0.0f, fast_tanhf(a_act_m * zm));
                if (l8 == 0) {
                    sh_mz[am_i] = zm;
                    sh_hp_next[ni] = hpm;
                    sh_io_q[p_dim + am_i] = sh_cio_m * hpm;
                }
#endif
#if PLASTIC
                sh_me[tid] = (1.0f - lam_e_m) * sh_me[tid] + lam_e_m * hpm * gh;
#endif
            }
            __syncthreads();

            for (int i = tid; i < n_tis; i += BLOCK_THREADS) sh_h[p_dim + i] = sh_hp_next[i];

            if (tau == sh_dticks - 1 && tid == 0) {
                int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                int best_a = 0; float best_v = sh_mz[0];
                int tie_cnt = 1;
                int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                for (int a = 1; a < a_dim; ++a) {
                    float val = sh_mz[a];
                    if (val > 0.0f) ++pos_cnt;
                    if (val > best_v) { best_v = val; best_a = a; tie_cnt = 1; }
                    else if (val == best_v) { ++tie_cnt; }
                }
                int hit = (rdy && (best_v > 0.0f) && (tie_cnt == 1) && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                sh_r_sum += r_env;
                if (score_mask && score_mask[k]) sh_score_sum += r_env;
                if (rdy) { if (best_v <= 0.0f) ++sh_dead_sum; sh_act_sum += pos_cnt; }
                if (rec_rew) rec_rew[k * B + b] = r_env;
                if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                sh_delta = 0.0f;
                if (PLASTIC && rdy) {
                    float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                    sh_delta = r_eff - sh_r_bar;
                    sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                }
            }
            __syncthreads();

#if PLASTIC
            if (tau == sh_dticks - 1) {
                float dl = sh_delta;
                if (dl != 0.0f) {
#if !PER_NEURON_PARAMS
                    float eta_dl = sh_eta_w * dl, om_lw = 1.0f - sh_lam_w;
#endif
#if COLLECT_DIAG
                    float local_mw = 0.0f;
#endif
                    #pragma unroll 1
                    for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
#if PER_NEURON_PARAMS
                        float2 np2 = __ldg(&n_p2_b[b * n_tis + i]);
                        float eta_dl_i = np2.x * dl, om_lw_i = np2.y;
#else
                        float eta_dl_i = eta_dl, om_lw_i = om_lw;
#endif
                        plastic_update_mid_v7(
                            i, n_mid, b_eb_c, eta_dl_i, om_lw_i, W_mL, e_mL
#if COLLECT_DIAG
                            , local_mw
#endif
                        );
                    }
                    if (tid < a_dim * K_SYN) {
#if PER_NEURON_PARAMS
                        float2 np2m = __ldg(&n_p2_b[b * n_tis + n_mid + (tid >> K_SHIFT)]);
                        float w_new = np2m.y * sh_mw[tid] + (np2m.x * dl) * sh_me[tid];
#else
                        float w_new = om_lw * sh_mw[tid] + eta_dl * sh_me[tid];
#endif
                        sh_mw[tid] = w_new;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                    }
#if COLLECT_DIAG
                    for (int off_w = 16; off_w > 0; off_w >>= 1) local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
                    if ((tid & 31) == 0) sh_wmax[tid >> 5] = local_mw;
                    __syncthreads();
                    if (tid == 0) {
                        float mw = sh_max_w_blk;
                        for (int w = 0; w < NUM_WARPS; ++w) mw = fmaxf(mw, sh_wmax[w]);
                        sh_max_w_blk = mw;
                    }
#endif
                }
                __syncthreads();
            }
#endif
        }
    }

    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        g_h[bt] = sh_h[p_dim + i];
#if USE_LEAKY_MEM
        g_u[bt] = sh_u[i];
#endif
        g_p[bt] = sample_p_from_pos16(sh_p_grid, pos_src_u, g0_c, n_src, p_dim, i);
        g_vel_x[bt] = sh_vel_x[i];
        g_vel_y[bt] = sh_vel_y[i];
        g_vel_z[bt] = sh_vel_z[i];
        if (i >= n_mid) g_z_mot[b * a_dim + (i - n_mid)] = sh_mz[i - n_mid];
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        W_aL[ai] = sh_mw[tid];
#if PLASTIC
        e_aL[ai] = sh_me[tid];
#endif
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c, ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
        g_grid_p[bg] = sh_p_grid[c];
        g_grid_vx[bg] = (ix >= 1) ? sh_vx[c] : 0.0f;
        g_grid_vy[bg] = (iy >= 1) ? sh_vy[c] : 0.0f;
        g_grid_vz[bg] = (iz >= 1) ? sh_vz[c] : 0.0f;
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_score_sum[b] = sh_score_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
#if COLLECT_DIAG
        if (diag_acc) { diag_acc[b * 2 + 0] += (float)sh_acc_vx; diag_acc[b * 2 + 1] += (float)sh_acc_vn; }
        if (diag_max_w) diag_max_w[b] = sh_max_w_blk;
#endif
    }
}
"""
    return spec_consts + "\n" + defs + "\n" + helpers + "\n" + kernel


def _get_v7_kernel(
    *,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str = "clamped",
    mem_mode: str = "none",
    per_neuron_params: bool = False,
    gpu_profile: str | None = None,
    io_walls_only: bool = True,
    device: torch.device,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    pl, dg, fr = int(bool(plastic)), int(bool(collect_diag)), int(bool(frozen_fluid))
    im_norm = v6._normalize_input_mode(input_mode)
    mm_norm = _normalize_mem_mode(mem_mode)
    eff_prof = _resolve_gpu_profile(gpu_profile, props, io_walls_only=io_walls_only)
    pu = 1 if im_norm == "pulse" else 0
    lk = 1 if mm_norm == "leaky" else 0
    pn = 1 if per_neuron_params else 0
    key = (maj, min_, pl, dg, fr, pu, lk, pn, eff_prof)

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int

    if key in _V7_KERNEL_CACHE:
        _, fn, attrs = _V7_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    if eff_prof == "sm89":
        mod, fn, attrs = k_sm89.build_v7_sm89_kernel(
            plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid,
            input_mode=im_norm, mem_mode=mm_norm, per_neuron_params=bool(per_neuron_params),
            nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name, props=props,
        )
        _V7_KERNEL_CACHE[key] = (mod, fn, attrs)
        return nvcuda, fn, attrs

    if eff_prof == "sm120":
        mod, fn, attrs = k_sm120.build_v7_sm120_kernel(
            plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid,
            input_mode=im_norm, mem_mode=mm_norm, per_neuron_params=bool(per_neuron_params),
            nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name, props=props,
        )
        _V7_KERNEL_CACHE[key] = (mod, fn, attrs)
        return nvcuda, fn, attrs

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    dyn_smem_bytes = (5 * MAC_CELLS * 4) if not frozen_fluid else ((4 * MAC_CELLS + 4 * N_TIS) * 4)
    max_optin = int(props.shared_memory_per_block_optin)

    mod = fn = attrs = None
    for bt_try in (512, 256):
        src_t = _build_v7_g16_source(bt_try)
        src = (
            src_t.replace("__PLASTIC__", str(pl))
            .replace("__DIAG__", str(dg))
            .replace("__FROZEN__", str(fr))
            .replace("__PULSE__", str(pu))
            .replace("__LEAKY__", str(lk))
            .replace("__PER_NEURON__", str(pn))
        )
        digest = hashlib.sha256(
            f"ns_mac_v7|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|bt={bt_try}|pl={pl}|dg={dg}|fr={fr}|pu={pu}|lk={lk}|pn={pn}|{src}".encode("utf-8")
        ).hexdigest()[:32]
        raw_bytes: bytes | None = None
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"ns_mac_v7_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

        if not raw_bytes:
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v7.cu", 0, None, None) == 0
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
                assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v7.cu", 0, None, None) == 0
                opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
                if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"NVRTC compile failed for V7:\n{lbuf.value.decode('utf-8', errors='replace')}")
                sz = ctypes.c_size_t()
                assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv7_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"ns_mac_v7_{digest}{ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v7_pure_g16_chunk") == 0

        shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem_bytes) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100) == 0
        blks_sm = ctypes.c_int()
        assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, bt_try, ctypes.c_size_t(dyn_smem_bytes)
        ) == 0

        total_shm = int(shm.value) + dyn_smem_bytes
        attrs = {
            "profile": "legacy",
            "static_shm_bytes": int(shm.value),
            "dyn_smem_bytes": int(dyn_smem_bytes),
            "shared_bytes": int(total_shm),
            "local_spill_bytes": int(loc.value),
            "num_regs": int(regs.value),
            "block_threads": int(bt_try),
            "active_blks_per_sm": int(blks_sm.value),
            "input_mode": im_norm,
            "mem_mode": mm_norm,
            "per_neuron_params": bool(per_neuron_params),
        }
        if total_shm <= max_optin and attrs["local_spill_bytes"] == 0 and attrs["active_blks_per_sm"] >= 1:
            break

    assert mod is not None and fn is not None and attrs is not None
    assert attrs["shared_bytes"] <= max_optin, f"V7 total smem {attrs['shared_bytes']} > optin {max_optin}: {attrs}"
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V7 (pl={pl}, dg={dg}, fr={fr}): {attrs}"
    assert attrs["active_blks_per_sm"] >= 1, f"Zero active blocks/SM in V7: {attrs}"
    _V7_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v7_rollout_cuda(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    input_mode: str = "clamped",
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
    gpu_profile: str | None = None,
) -> dict[str, Any]:
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    im_norm = v6._normalize_input_mode(input_mode)
    mm_norm = _normalize_mem_mode(param_bufs.get("mem_mode", "none"))
    req_prof = _normalize_gpu_profile(param_bufs.get("gpu_profile", gpu_profile))
    io_walls_only = bool(param_bufs.get("io_walls_only", True))
    per_neuron_params = bool(param_bufs.get("per_neuron_params", False))
    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, attrs = _get_v7_kernel(
        plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid,
        input_mode=im_norm, mem_mode=mm_norm, per_neuron_params=per_neuron_params,
        gpu_profile=req_prof, io_walls_only=io_walls_only, device=dev,
    )
    dyn_smem_bytes = int(attrs["dyn_smem_bytes"])
    block_threads = int(attrs["block_threads"])

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
    obs_c = obs_unit.contiguous()
    tgt_c = tgt_unit.to(torch.int32).contiguous()
    rdy_c = rdy_unit.to(torch.uint8).contiguous()
    mask_c = score_mask.to(torch.uint8).contiguous() if score_mask is not None else None
    mask_ptr = mask_c.data_ptr() if mask_c is not None else 0
    pos_src_c = param_bufs["pos_src_u"].contiguous()
    shuf_c = shuffled_rewards.contiguous() if shuffled_rewards is not None else None
    shuf_ptr = shuf_c.data_ptr() if shuf_c is not None else 0
    shuf_mode = 1 if shuf_c is not None else 0
    rec_rew_ptr = rec_rew.data_ptr() if rec_rew is not None else 0
    rec_cm_ptr = rec_cm.data_ptr() if rec_cm is not None else 0
    rec_ht_ptr = rec_ht.data_ptr() if rec_ht is not None else 0
    diag_acc_c = diag_acc.contiguous() if diag_acc is not None else None
    diag_acc_ptr = diag_acc_c.data_ptr() if diag_acc_c is not None else 0
    diag_mw_c = diag_max_w.contiguous() if diag_max_w is not None else None
    diag_mw_ptr = diag_mw_c.data_ptr() if diag_mw_c is not None else 0
    io_port_c = param_bufs["io_cell_port_u"].contiguous()
    io_w_c = param_bufs["io_cell_w_u"].contiguous()
    n_p4_c = param_bufs["n_p4_b"].contiguous() if per_neuron_params else None
    n_p2_c = param_bufs["n_p2_b"].contiguous() if per_neuron_params else None
    n_p4_ptr = n_p4_c.data_ptr() if n_p4_c is not None else 0
    n_p2_ptr = n_p2_c.data_ptr() if n_p2_c is not None else 0

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    eff_chunk = max(1, min(int(chunk_trials), int(k_end) - int(k_start)))
    for ks in range(int(k_start), int(k_end), eff_chunk):
        ke = min(int(k_end), ks + eff_chunk)
        c_args: list[Any] = [
            ctypes.c_int(ks),
            ctypes.c_int(ke),
            ctypes.c_int(b_size),
            ctypes.c_int(N_MID),
            ctypes.c_int(N_TIS),
            ctypes.c_int(N_SRC),
            ctypes.c_int(MAX_P),
            ctypes.c_int(MAX_A),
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
            ctypes.c_void_p(state_bufs["W_mL"].data_ptr()),
            ctypes.c_void_p(state_bufs["e_mL"].data_ptr()),
            ctypes.c_void_p(param_bufs["syn_u4_aL"].data_ptr()),
            ctypes.c_void_p(state_bufs["W_aL"].data_ptr()),
            ctypes.c_void_p(state_bufs["e_aL"].data_ptr()),
            ctypes.c_void_p(param_bufs["a_act_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_f_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["dt_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_visc_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["nu_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_neg_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_m_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_w_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_e_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_r_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_w_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_u_b"].data_ptr()),
            ctypes.c_void_p(state_bufs["h"].data_ptr()),
            ctypes.c_void_p(state_bufs["u"].data_ptr()),
            ctypes.c_void_p(state_bufs["z_mot"].data_ptr()),
            ctypes.c_void_p(state_bufs["p"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_x"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_y"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_z"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_p"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vx"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vy"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vz"].data_ptr()),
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
            ctypes.c_void_p(param_bufs["p2g_csr_off_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_csr_n_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_csr_w_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["g2p_f4_u"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_nforce"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_fc"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_adv_xy"].data_ptr()),
            ctypes.c_void_p(io_port_c.data_ptr()),
            ctypes.c_void_p(io_w_c.data_ptr()),
            ctypes.c_void_p(n_p4_ptr),
            ctypes.c_void_p(n_p2_ptr),
        ]
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(
            fn, b_size, 1, 1, block_threads, 1, 1, ctypes.c_uint(dyn_smem_bytes), stream, kparams, None
        )
        assert rc == 0, f"cuLaunchKernel failed with code {rc} (V7)"
    return attrs


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference Implementation
# ---------------------------------------------------------------------------

def mac_v7_step_torch(
    *,
    vx: torch.Tensor,
    vy: torch.Tensor,
    vz: torch.Tensor,
    fc_x: torch.Tensor,
    fc_y: torch.Tensor,
    fc_z: torch.Tensor,
    q_port_grid: torch.Tensor,
    dt: torch.Tensor,
    mu_visc: torch.Tensor,
    nu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = vx.device
    b = int(vx.shape[0])
    q_dct2 = torch.from_numpy(g16._SPEC16_NP["q_dct2"]).to(dev)
    q_dst1 = torch.from_numpy(g16._SPEC16_NP["q_dst1"]).to(dev)
    lam_n = torch.from_numpy(g16._SPEC16_NP["lam_n"]).to(dev)
    lam_d = torch.from_numpy(g16._SPEC16_NP["lam_d"]).to(dev)
    dx_eig = torch.from_numpy(g16._SPEC16_NP["dx_eig"]).to(dev)

    dx = 1.0 / 16.0
    gx = torch.arange(16, dtype=torch.float32, device=dev)
    xc_3d = ((gx + 0.5) * dx)[:, None, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    yc_3d = ((gx + 0.5) * dx)[None, :, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    zc_3d = ((gx + 0.5) * dx)[None, None, :].expand(16, 16, 16).reshape(1, MAC_CELLS)
    xf_3d = (gx * dx)[:, None, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    yf_3d = (gx * dx)[None, :, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    zf_3d = (gx * dx)[None, None, :].expand(16, 16, 16).reshape(1, MAC_CELLS)

    dt_s = dt[:, None]
    dt4 = dt[:, None, None, None]
    damp_v = torch.exp(-(nu * dt))[:, None, None, None]

    vx_pad = torch.cat([vx, torch.zeros((b, 1, 16, 16), dtype=vx.dtype, device=dev)], dim=1)
    vy_pad = torch.cat([vy, torch.zeros((b, 16, 1, 16), dtype=vy.dtype, device=dev)], dim=2)
    vz_pad = torch.cat([vz, torch.zeros((b, 16, 16, 1), dtype=vz.dtype, device=dev)], dim=3)
    n_sl = 15 * 16 * 16

    uy_at_x = 0.25 * (vy_pad[:, :-1, :-1, :] + vy_pad[:, 1:, :-1, :] + vy_pad[:, :-1, 1:, :] + vy_pad[:, 1:, 1:, :])
    uz_at_x = 0.25 * (vz_pad[:, :-1, :, :-1] + vz_pad[:, 1:, :, :-1] + vz_pad[:, :-1, :, 1:] + vz_pad[:, 1:, :, 1:])
    adv_vx_int = g16._torch_sample_box16_face(
        vx,
        torch.clamp(xf_3d[:, 256:] - dt_s * vx[:, 1:].reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(yc_3d[:, 256:] - dt_s * uy_at_x.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(zc_3d[:, 256:] - dt_s * uz_at_x.reshape(b, n_sl), 0.0, 1.0),
        "x",
    ).reshape(b, 15, 16, 16)
    adv_vx = torch.cat(
        [torch.zeros((b, 1, 16, 16), dtype=vx.dtype, device=dev), damp_v * adv_vx_int + 0.5 * dt4 * (fc_x[:, :-1] + fc_x[:, 1:])],
        dim=1,
    )

    ux_at_y = 0.25 * (vx_pad[:, :-1, :-1, :] + vx_pad[:, 1:, :-1, :] + vx_pad[:, :-1, 1:, :] + vx_pad[:, 1:, 1:, :])
    uz_at_y = 0.25 * (vz_pad[:, :, :-1, :-1] + vz_pad[:, :, 1:, :-1] + vz_pad[:, :, :-1, 1:] + vz_pad[:, :, 1:, 1:])
    adv_vy_int = g16._torch_sample_box16_face(
        vy,
        torch.clamp(xc_3d.reshape(1, 16, 16, 16)[:, :, 1:, :].reshape(1, n_sl) - dt_s * ux_at_y.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(yf_3d.reshape(1, 16, 16, 16)[:, :, 1:, :].reshape(1, n_sl) - dt_s * vy[:, :, 1:].reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(zc_3d.reshape(1, 16, 16, 16)[:, :, 1:, :].reshape(1, n_sl) - dt_s * uz_at_y.reshape(b, n_sl), 0.0, 1.0),
        "y",
    ).reshape(b, 16, 15, 16)
    adv_vy = torch.cat(
        [torch.zeros((b, 16, 1, 16), dtype=vy.dtype, device=dev), damp_v * adv_vy_int + 0.5 * dt4 * (fc_y[:, :, :-1] + fc_y[:, :, 1:])],
        dim=2,
    )

    ux_at_z = 0.25 * (vx_pad[:, :-1, :, :-1] + vx_pad[:, 1:, :, :-1] + vx_pad[:, :-1, :, 1:] + vx_pad[:, 1:, :, 1:])
    uy_at_z = 0.25 * (vy_pad[:, :, :-1, :-1] + vy_pad[:, :, 1:, :-1] + vy_pad[:, :, :-1, 1:] + vy_pad[:, :, 1:, 1:])
    adv_vz_int = g16._torch_sample_box16_face(
        vz,
        torch.clamp(xc_3d.reshape(1, 16, 16, 16)[:, :, :, 1:].reshape(1, n_sl) - dt_s * ux_at_z.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(yc_3d.reshape(1, 16, 16, 16)[:, :, :, 1:].reshape(1, n_sl) - dt_s * uy_at_z.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(zf_3d.reshape(1, 16, 16, 16)[:, :, :, 1:].reshape(1, n_sl) - dt_s * vz[:, :, :, 1:].reshape(b, n_sl), 0.0, 1.0),
        "z",
    ).reshape(b, 16, 16, 15)
    adv_vz = torch.cat(
        [torch.zeros((b, 16, 16, 1), dtype=vz.dtype, device=dev), damp_v * adv_vz_int + 0.5 * dt4 * (fc_z[:, :, :, :-1] + fc_z[:, :, :, 1:])],
        dim=3,
    )

    mv_dt = (mu_visc * dt)[:, None, None, None]
    lam_vx = lam_d[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]
    lam_vy = lam_n[None, :, None, None] + lam_d[None, None, :, None] + lam_n[None, None, None, :]
    lam_vz = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_d[None, None, None, :]
    lam_3d = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]

    vx_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dst1, q_dct2, q_dct2, adv_vx[:, 1:]) / (1.0 + mv_dt * lam_vx)
    vy_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dst1, q_dct2, adv_vy[:, :, 1:]) / (1.0 + mv_dt * lam_vy)
    vz_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dst1, adv_vz[:, :, :, 1:]) / (1.0 + mv_dt * lam_vz)

    q_hat = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dct2, q_port_grid)
    d_hat = torch.zeros_like(q_hat)
    d_hat[:, 1:, :, :] = d_hat[:, 1:, :, :] + dx_eig[None, :, None, None] * vx_h_int
    d_hat[:, :, 1:, :] = d_hat[:, :, 1:, :] + dx_eig[None, None, :, None] * vy_h_int
    d_hat[:, :, :, 1:] = d_hat[:, :, :, 1:] + dx_eig[None, None, None, :] * vz_h_int

    is_dc = torch.zeros((1, 16, 16, 16), dtype=torch.bool, device=dev)
    is_dc[0, 0, 0, 0] = True
    phi_hat = torch.where(is_dc, torch.zeros_like(q_hat), (q_hat - d_hat) / lam_3d.clamp_min(1e-12))

    vx_hn = vx_h_int + dx_eig[None, :, None, None] * phi_hat[:, 1:, :, :]
    vy_hn = vy_h_int + dx_eig[None, None, :, None] * phi_hat[:, :, 1:, :]
    vz_hn = vz_h_int + dx_eig[None, None, None, :] * phi_hat[:, :, :, 1:]

    z_x = torch.zeros((b, 1, 16, 16), dtype=vx.dtype, device=dev)
    z_y = torch.zeros((b, 16, 1, 16), dtype=vy.dtype, device=dev)
    z_z = torch.zeros((b, 16, 16, 1), dtype=vz.dtype, device=dev)
    vx_new = torch.cat([z_x, torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_hn)], dim=1)
    vy_new = torch.cat([z_y, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_hn)], dim=2)
    vz_new = torch.cat([z_z, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_hn)], dim=3)
    p_hat = phi_hat / dt4.clamp_min(1e-12)
    p_new = torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dct2, p_hat)
    return p_new, vx_new, vy_new, vz_new


@torch.no_grad()
def run_mac_v7_rollout_torch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    input_mode: str = "clamped",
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
    im_norm = v6._normalize_input_mode(input_mode)
    mm_norm = _normalize_mem_mode(param_bufs.get("mem_mode", "none"))
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])

    sync_v7_W_T_from_L(state_bufs)
    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)
    pos_tis = pos_src[:, p_dim:, :]
    px_t, py_t, pz_t = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]

    px_m, py_m, pz_m = px_t[:, :n_mid], py_t[:, :n_mid], pz_t[:, :n_mid]
    sx_p = torch.clamp(px_m * 16.0 - 0.5, 0.0, 15.0)
    sy_p = torch.clamp(py_m * 16.0 - 0.5, 0.0, 15.0)
    sz_p = torch.clamp(pz_m * 16.0 - 0.5, 0.0, 15.0)
    i0_p = torch.clamp(torch.floor(sx_p).to(torch.long), 0, 14); tx_p = sx_p - i0_p.to(torch.float32); i1_p = i0_p + 1
    j0_p = torch.clamp(torch.floor(sy_p).to(torch.long), 0, 14); ty_p = sy_p - j0_p.to(torch.float32); j1_p = j0_p + 1
    k0_p = torch.clamp(torch.floor(sz_p).to(torch.long), 0, 14); tz_p = sz_p - k0_p.to(torch.float32); k1_p = k0_p + 1
    wx0_p, wy0_p, wz0_p = 1.0 - tx_p, 1.0 - ty_p, 1.0 - tz_p
    p2g_idx_mid = torch.stack(
        [
            (i0_p << 8) | (j0_p << 4) | k0_p, (i0_p << 8) | (j0_p << 4) | k1_p,
            (i0_p << 8) | (j1_p << 4) | k0_p, (i0_p << 8) | (j1_p << 4) | k1_p,
            (i1_p << 8) | (j0_p << 4) | k0_p, (i1_p << 8) | (j0_p << 4) | k1_p,
            (i1_p << 8) | (j1_p << 4) | k0_p, (i1_p << 8) | (j1_p << 4) | k1_p,
        ],
        dim=-1,
    )
    p2g_w_mid = torch.stack(
        [
            wx0_p * wy0_p * wz0_p, wx0_p * wy0_p * tz_p, wx0_p * ty_p * wz0_p, wx0_p * ty_p * tz_p,
            tx_p * wy0_p * wz0_p,  tx_p * wy0_p * tz_p,  tx_p * ty_p * wz0_p,  tx_p * ty_p * tz_p,
        ],
        dim=-1,
    )

    io_port_b = param_bufs["io_cell_port_u"].index_select(0, g_idx)
    io_w_b = param_bufs["io_cell_w_u"].index_select(0, g_idx)
    safe_io_pid = io_port_b.clamp_min(0).long()

    syn_nb = param_bufs["syn_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_nb = pos_src[b_idx, syn_nb]

    d_ji = pos_tis[:, :, None, :] - pos_nb
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_d_ji = torch.where(d2_ji > 1e-12, torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_d_ji[..., None]
    if quantize_u_s16:
        u_ji = torch.round(u_ji.clamp(-1.0, 1.0) * 32767.0) * (1.0 / 32767.0)

    W = state_bufs["W_T"].transpose(1, 2).clone()
    e_mat = state_bufs["e_mat_T"].transpose(1, 2).clone()
    h = state_bufs["h"].clone()
    u = state_bufs["u"].clone() if "u" in state_bufs else torch.zeros_like(h)
    z_mot = state_bufs["z_mot"].clone()
    f_mid_cur = state_bufs["g_nforce"][:, :n_mid, :3].clone()
    vel = torch.stack([state_bufs["vel_x"], state_bufs["vel_y"], state_bufs["vel_z"]], dim=-1)

    grid_p = state_bufs["grid_p"].reshape(b_size, 16, 16, 16).clone()
    grid_vx = state_bufs["grid_vx"].reshape(b_size, 16, 16, 16).clone()
    grid_vy = state_bufs["grid_vy"].reshape(b_size, 16, 16, 16).clone()
    grid_vz = state_bufs["grid_vz"].reshape(b_size, 16, 16, 16).clone()

    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    score_sum = state_bufs["score_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    per_neuron = bool(param_bufs.get("per_neuron_params", False))
    if per_neuron:
        np4 = param_bufs["n_p4_b"]
        np2 = param_bufs["n_p2_b"]
        a_act = np4[:, :, 0]
        c_f_mid = np4[:, :n_mid, 1]
        om_lu = np4[:, :, 2]
        lam_e = np4[:, :, 3][..., None]
        eta_w = np2[:, :, 0][..., None]
        om_lw = np2[:, :, 1][..., None]
    else:
        a_act = param_bufs["a_act_b"][:, None]
        c_f_mid = param_bufs["c_f_b"][:, None]
        om_lu = (1.0 - param_bufs["lam_u_b"][:, None]) if "lam_u_b" in param_bufs else torch.zeros((b_size, 1), dtype=torch.float32, device=dev)
        lam_e = param_bufs["lam_e_b"][:, None, None]
        eta_w = param_bufs["eta_w_b"][:, None, None]
        om_lw = (1.0 - param_bufs["lam_w_b"])[:, None, None]
    dt = param_bufs["dt_b"]
    mu_visc = param_bufs["mu_visc_b"]
    nu = param_bufs["nu_b"]
    cio_sp = param_bufs["c_io_s_pos_b"][:, None]
    cio_sn = param_bufs["c_io_s_neg_b"][:, None]
    cio_m = param_bufs["c_io_m_b"][:, None]
    lam_r = param_bufs["lam_r_b"]

    acc_vx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    max_w_v = W.abs().amax(dim=(1, 2)) if diag_max_w is None else diag_max_w.clone()

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size)
    max_d = int(d_ticks_t.max().item())
    b_world_idx = torch.arange(b_size, device=dev) % int(obs_unit.shape[1])

    px_c = torch.clamp(px_t, 0.03125, 0.96875)
    py_c = torch.clamp(py_t, 0.03125, 0.96875)
    pz_c = torch.clamp(pz_t, 0.03125, 0.96875)

    for k in range(int(k_start), int(k_end)):
        x_k = torch.zeros((b_size, p_dim), device=dev) if omit_sensory else obs_unit[k, b_world_idx]
        q_s = cio_sp * torch.clamp_min(x_k, 0.0) + cio_sn * torch.clamp_min(-x_k, 0.0)
        tgt_k = tgt_unit[k, b_world_idx].to(torch.int64)
        rdy_k = rdy_unit[k, b_world_idx].bool()
        sc_m = bool(score_mask[k].item()) if score_mask is not None else False

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            act4 = active_b[:, None, None, None]
            is_commit_b = tau == (d_ticks_t - 1)
            x_tau = x_k if (im_norm == "clamped" or tau == 0) else torch.zeros_like(x_k)
            q_s_tau = q_s if (im_norm == "clamped" or tau == 0) else torch.zeros_like(q_s)

            if not frozen_fluid:
                q_m = cio_m * h[:, n_mid:]
                io_q = torch.cat([q_s_tau, q_m], dim=1)
                q_port_flat = torch.where(io_port_b >= 0, io_w_b * io_q.gather(1, safe_io_pid), 0.0)

                fc_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                if bool((c_f_mid != 0.0).any().item()):
                    flat_idx = p2g_idx_mid.reshape(b_size, -1)
                    fc_x.scatter_add_(1, flat_idx, (p2g_w_mid * f_mid_cur[..., 0:1]).reshape(b_size, -1))
                    fc_y.scatter_add_(1, flat_idx, (p2g_w_mid * f_mid_cur[..., 1:2]).reshape(b_size, -1))
                    fc_z.scatter_add_(1, flat_idx, (p2g_w_mid * f_mid_cur[..., 2:3]).reshape(b_size, -1))

                p_n, vx_n, vy_n, vz_n = mac_v7_step_torch(
                    vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x.reshape(b_size, 16, 16, 16),
                    fc_y=fc_y.reshape(b_size, 16, 16, 16),
                    fc_z=fc_z.reshape(b_size, 16, 16, 16),
                    q_port_grid=q_port_flat.reshape(b_size, 16, 16, 16),
                    dt=dt, mu_visc=mu_visc, nu=nu,
                )
                grid_p = torch.where(act4, p_n, grid_p)
                grid_vx = torch.where(act4, vx_n, grid_vx)
                grid_vy = torch.where(act4, vy_n, grid_vy)
                grid_vz = torch.where(act4, vz_n, grid_vz)

            vel_new = torch.stack(
                [
                    g16._torch_sample_box16_face(grid_vx, px_c, py_t, pz_t, "x"),
                    g16._torch_sample_box16_face(grid_vy, px_t, py_c, pz_t, "y"),
                    g16._torch_sample_box16_face(grid_vz, px_t, py_t, pz_c, "z"),
                ],
                dim=-1,
            )
            vel = torch.where(act3, vel_new, vel)
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))
            acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1), acc_vx)
            acc_vn = torch.where(active_b, acc_vn + vnorm.mean(dim=-1), acc_vn)

            src = torch.cat([x_tau, h], dim=1)
            src_nb = src[b_idx, syn_nb]
            g_edge = torch.clamp_min((vel[:, :, None, :] * u_ji).sum(dim=-1), 0.0)
            gh = g_edge * src_nb
            m_mat = W * gh
            z_all = m_mat.sum(dim=-1)
            if mm_norm == "leaky":
                u_new = om_lu * u + z_all
                hp = torch.clamp_min(torch.tanh(a_act * u_new), 0.0)
                mot_out = u_new[:, n_mid:]
            else:
                u_new = u
                hp = torch.clamp_min(torch.tanh(a_act * z_all), 0.0)
                mot_out = z_all[:, n_mid:]

            if plastic:
                e_new = (1.0 - lam_e) * e_mat + lam_e * hp[:, :, None] * gh
                e_mat = torch.where(act3, e_new, e_mat)

            if not frozen_fluid:
                j_mid = (m_mat[:, :n_mid, :, None] * u_ji[:, :n_mid, :, :]).sum(dim=2)
                jn = torch.sqrt((j_mid * j_mid).sum(dim=-1, keepdim=True))
                f_new = torch.where(
                    (hp[:, :n_mid, None] > 0.0) & (c_f_mid[..., None] != 0.0) & (jn > 0.0),
                    j_mid * (c_f_mid * hp[:, :n_mid] / (jn[..., 0] + 1e-8))[..., None],
                    0.0,
                )
                f_mid_cur = torch.where(act3[:, :1, :], f_new, f_mid_cur)

            h = torch.where(act2, hp, h)
            if mm_norm == "leaky":
                u = torch.where(act2, u_new, u)
            z_mot = torch.where(act2[:, :1], mot_out, z_mot)

            delta = torch.zeros((b_size,), device=dev)
            if bool(is_commit_b.any().item()):
                m_log = z_mot
                best_v, act = torch.max(m_log, dim=-1)
                tie_cnt = (m_log == best_v[:, None]).sum(dim=-1)
                hit = rdy_k & (best_v > 0.0) & (tie_cnt == 1) & (act == tgt_k)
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
                    w_new = om_lw * W + (eta_w * delta[:, None, None]) * e_mat
                    W = torch.where(do_w_b[:, None, None], w_new, W)
                    max_w_v = torch.where(do_w_b, torch.maximum(max_w_v, W.abs().amax(dim=(1, 2))), max_w_v)

    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["e_mat_T"].copy_(e_mat.transpose(1, 2))
    pack_v7_coalesced_buffers(state_bufs, param_bufs)
    state_bufs["h"].copy_(h)
    if "u" in state_bufs:
        state_bufs["u"].copy_(u)
    state_bufs["z_mot"].copy_(z_mot)
    state_bufs["g_nforce"][:, :n_mid, :3].copy_(f_mid_cur)
    state_bufs["p"].copy_(g16._torch_sample_box16_p(grid_p, px_t, py_t, pz_t))
    state_bufs["vel_x"].copy_(vel[..., 0])
    state_bufs["vel_y"].copy_(vel[..., 1])
    state_bufs["vel_z"].copy_(vel[..., 2])
    state_bufs["grid_p"].copy_(grid_p.reshape(b_size, MAC_CELLS))
    state_bufs["grid_vx"].copy_(grid_vx.reshape(b_size, MAC_CELLS))
    state_bufs["grid_vy"].copy_(grid_vy.reshape(b_size, MAC_CELLS))
    state_bufs["grid_vz"].copy_(grid_vz.reshape(b_size, MAC_CELLS))
    state_bufs["r_bar"].copy_(r_bar)
    state_bufs["reward_sum"].copy_(reward_sum)
    state_bufs["score_sum"].copy_(score_sum)
    state_bufs["dead_cnt"].copy_(dead_cnt)
    state_bufs["act_cnt"].copy_(act_cnt)
    if diag_acc is not None:
        diag_acc[:, 0].add_(acc_vx)
        diag_acc[:, 1].add_(acc_vn)
    if diag_max_w is not None:
        diag_max_w.copy_(max_w_v)


# ---------------------------------------------------------------------------
# Diagnostics, Preflight, Training & Blind Evaluation
# ---------------------------------------------------------------------------

def measure_live_v7_flow(
    *,
    world_tag: str = "mirror_a4",
    genome: torch.Tensor,
    input_mode: str = "clamped",
    device: torch.device,
) -> dict[str, Any]:
    im_norm = v6._normalize_input_mode(input_mode)
    s_par = build_v7_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    b_seeds = [5111, 5112, 5113, 5114]
    raw_live = genome.to(torch.float32)[None, :].repeat(4, 1)
    sb_l, pb_l = init_mac_v7_batch(raw_genomes=raw_live, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
    vxs, vys, vzs, vels, vx_t_means = [], [], [], [], []
    for k_t in range(20):
        run_mac_v7_rollout_cuda(
            b_size=4, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=s_par.obs_unit[:20], tgt_unit=s_par.target_unit[:20], rdy_unit=s_par.ready_unit[:20],
            score_mask=None, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=1,
        )
        gvx = sb_l["grid_vx"].reshape(4, 16, 16, 16)
        vxs.append(gvx.clone())
        vys.append(sb_l["grid_vy"].reshape(4, 16, 16, 16).clone())
        vzs.append(sb_l["grid_vz"].reshape(4, 16, 16, 16).clone())
        vels.append(torch.stack([sb_l["vel_x"], sb_l["vel_y"], sb_l["vel_z"]], dim=-1).clone())
        vx_t_means.append(float(gvx[:, 1:, :, :].mean().item()))

    vx_ef, vy_ef, vz_ef, div_r, curl_r = g16._compute_box16_vorticity_and_energy(
        torch.stack(vxs, 0), torch.stack(vys, 0), torch.stack(vzs, 0)
    )
    sp_div = v4._compute_spatial_dir_diversity(torch.stack(vels, 0))
    vn_l = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    pos_x_l = pb_l["pos_src_u"][pb_l["geom_id_b"].long(), 16:, 0]
    vn_front = float(vn_l[pos_x_l < 0.25].mean().item())
    vn_mid = float(vn_l[(pos_x_l >= 0.35) & (pos_x_l <= 0.65)].mean().item())
    vn_mot = float(vn_l[:, N_MID:].mean().item())
    vx_arr = np.array(vx_t_means, dtype=np.float64)
    vx_m = float(vx_arr.mean())
    cv_vx = float(vx_arr.std()) / (abs(vx_m) + 1e-6)

    obs_sil = torch.zeros((40, 4, 16), dtype=torch.float32, device=device)
    tgt_sil = s_par.target_unit[:40, :4].contiguous()
    rdy_sil = torch.zeros((40, 4), dtype=torch.uint8, device=device)
    run_mac_v7_rollout_cuda(
        b_size=4, k_start=0, k_end=40, plastic=False, omit_sensory=True, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_sil, tgt_unit=tgt_sil, rdy_unit=rdy_sil,
        score_mask=None, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=40,
    )
    vn_sil = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)

    return {
        "v_front": round(vn_front, 5),
        "v_mid": round(vn_mid, 5),
        "v_mot": round(vn_mot, 5),
        "vx_mean": round(vx_m, 5),
        "cv_vx": round(cv_vx, 4),
        "ex": round(vx_ef, 4),
        "ey": round(vy_ef, 4),
        "ez": round(vz_ef, 4),
        "div_rms": round(div_r, 6),
        "curl_rms": round(curl_r, 5),
        "sp_dir_div": round(sp_div, 4),
        "drain_max_h": float(sb_l["h"].abs().max().item()),
        "drain_max_v": float(vn_sil.max().item()),
        "drain_max_p": float(sb_l["grid_p"].abs().max().item()),
    }


def eval_v7_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    chunk_trials: int,
    max_d_ticks: int,
    input_mode: str = "clamped",
    device: torch.device,
) -> torch.Tensor:
    im_norm = v6._normalize_input_mode(input_mode)
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)
    g_dim = int(cand_vecs.shape[-1])
    mm, sm = _infer_modes_from_dim(g_dim)

    dec = decode_v7_genome(cand_vecs, mem_mode=mm, spatial_mode=sm)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(cand_vecs).all(dim=-1)
    for k, v in dec.items():
        if k != "d_ticks":
            v_fin = torch.isfinite(v)
            while v_fin.ndim > fin_mask.ndim:
                v_fin = v_fin.all(dim=-1)
            fin_mask = fin_mask & v_fin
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
    ready_cnt_u = (stream_dev.ready_unit & score_mask[:, None]).to(torch.float32).sum(dim=0).clamp_min(1.0)

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(v_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, g_dim).reshape(b_tot, g_dim).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        sb, pb = init_mac_v7_batch(raw_genomes=batched_g, birth_seeds=b_seeds_flat, port_dim=int(stream_dev.port_dim), action_dim=int(stream_dev.action_dim), mem_mode=mm, device=device)
        run_mac_v7_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
        )
        raw_ret = (
            (sb["score_sum"].reshape(k_c, n_reps, n_dev) / ready_cnt_u[None, None, :])
            .reshape(k_c, w_per_cand)
            .detach()
            .cpu()
            .to(torch.float32)
        )
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    return scores


def preflight_verify_v7(
    device: torch.device,
    *,
    world_tag: str = "mirror_a4",
    input_mode: str = "clamped",
    mem_mode: str = "none",
    spatial_mode: str = "uniform",
    gpu_profile: str | None = None,
    bench_gen: bool = True,
) -> dict[str, Any]:
    global _DEFAULT_GPU_PROFILE
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    im_norm = v6._normalize_input_mode(input_mode)
    mm_norm = _normalize_mem_mode(mem_mode)
    sm_norm = _normalize_spatial_mode(spatial_mode)
    req_prof = _normalize_gpu_profile(gpu_profile)
    _DEFAULT_GPU_PROFILE = req_prof
    v_dim = _v7_dim(mm_norm, sm_norm)
    g_idx = _v7_gene_indices(mm_norm, sm_norm)
    arm_tag = _v7_arm_name(mm_norm, sm_norm).upper()
    per_neuron_flag = sm_norm == "multinuclei"
    print(f"\n=== PREFLIGHT {arm_tag} ({TOPO_NAME} [{world_tag} | input={im_norm} | mem={mm_norm} | spatial={sm_norm} | profile={req_prof}] 768/K=8/16^3 {v_dim}D, GPU={torch.cuda.get_device_name(0)}) ===", flush=True)

    # 1) Compile all 6 NVRTC variants and verify 0B spill
    var_attrs: dict[str, Any] = {}
    for pl_k, dg_k, fr_k in (
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (False, False, False),
        (False, False, True),
        (False, True, False),
    ):
        _, _, ka = _get_v7_kernel(
            plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k,
            input_mode=im_norm, mem_mode=mm_norm, per_neuron_params=per_neuron_flag,
            gpu_profile=req_prof, device=device,
        )
        tag = f"pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
        var_attrs[tag] = ka
        print(
            f"  kernel v7_{tag} [{ka.get('profile', req_prof)}]: bt={ka['block_threads']}, regs={ka['num_regs']}, shm={ka['shared_bytes']}B "
            f"(static={ka['static_shm_bytes']}+dyn={ka['dyn_smem_bytes']}), spill={ka['local_spill_bytes']}B, blks/SM={ka['active_blks_per_sm']}",
            flush=True,
        )

    # 2) Mirror A4 balanced stream + parity isolation + 40-tick step match check
    s_par = build_v7_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    b_par, k_par = 4, 40
    obs_par = s_par.obs_unit[:k_par].contiguous()
    tgt_par = s_par.target_unit[:k_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par].contiguous()
    mask_par = v2.build_late_score_mask(k_par, (0, 12, 24, 40), device=device)
    b_seeds = [5111, 5112, 5113, 5114]

    if world_tag == "mirror_a4":
        assert set(DEV_PERMS_4).isdisjoint(set(EVAL_PERMS_4)) and len(DEV_PERMS_4) == 12 and len(EVAL_PERMS_4) == 12
        for si in range(b_par):
            r0, r1, r2 = s_par.world_ref.era_rules[si]
            assert r0 in DEV_PERMS_4 and r1 in DEV_PERMS_4 and r2 == r0
            assert all(r1[c] != r0[c] for c in range(4))
        w_chk = BalancedTemporalJoint4World(
            [101, 202, 303, 404], split="dev",
            config=BalancedTemporalJoint4Config(port_dim=16, action_dim=4, era_lengths=(1200, 1200, 1200), delay_choices=(1, 2)),
            device="cpu",
        )
        act_gen = torch.Generator(device="cpu").manual_seed(90909)
        obs_c = w_chk.reset()
        max_obs_diff = 0.0
        for tk in range(k_par):
            max_obs_diff = max(max_obs_diff, float((obs_c - obs_par[tk].cpu()).abs().max().item()))
            rand_a = torch.randint(0, 4, (b_par,), generator=act_gen, dtype=torch.long)
            obs_c, _, info_w = w_chk.step(rand_a)
            assert torch.equal(info_w["is_ready"], rdy_par[tk].cpu())
            exp_hit = info_w["is_ready"] & (rand_a == tgt_par[tk].cpu())
            assert torch.equal(info_w["is_hit"], exp_hit)
        assert max_obs_diff == 0.0
        b0, b1, b2, b3 = s_par.world_ref.era_bounds
        for wi in range(b_par):
            for ei, (lo, hi) in enumerate(((b0, b1), (b1, b2), (b2, b3))):
                tg_e = s_par.target_unit[lo:hi, wi][s_par.ready_unit[lo:hi, wi]]
                counts = torch.bincount(tg_e, minlength=4).float()
                frac = counts / counts.sum().clamp_min(1.0)
                assert float((frac - 0.25).abs().max().item()) < 0.06, (wi, ei, frac.tolist())
        print(f"  stream_parity [{world_tag}]: 40-step bit-exact PASS, 4-class balanced (<6% dev) & A4/S4\\A4 derangement PASS", flush=True)

    # 3) Exact Incompressible Chorin Divergence & Zero-Wall Projection Check
    b_div = 3
    torch.manual_seed(777)
    vx_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32); vx_t[:, 0] = 0.0
    vy_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32); vy_t[:, :, 0] = 0.0
    vz_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32); vz_t[:, :, :, 0] = 0.0
    fx_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32) * 0.5
    fy_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32) * 0.5
    fz_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32) * 0.5
    q_t = torch.randn((b_div, 16, 16, 16), device=device, dtype=torch.float32)
    q_t[0].zero_()
    _, vx_p, vy_p, vz_p = mac_v7_step_torch(
        vx=vx_t, vy=vy_t, vz=vz_t, fc_x=fx_t, fc_y=fy_t, fc_z=fz_t, q_port_grid=q_t,
        dt=torch.tensor([0.05, 0.08, 0.02], device=device),
        mu_visc=torch.tensor([0.01, 0.05, 0.002], device=device),
        nu=torch.tensor([1.0, 2.5, 0.5], device=device),
    )
    zx = torch.zeros((b_div, 1, 16, 16), device=device)
    zy = torch.zeros((b_div, 16, 1, 16), device=device)
    zz = torch.zeros((b_div, 16, 16, 1), device=device)
    vx_f = torch.cat([vx_p, zx], dim=1)
    vy_f = torch.cat([vy_p, zy], dim=2)
    vz_f = torch.cat([vz_p, zz], dim=3)
    div_field = ((vx_f[:, 1:] - vx_f[:, :-1]) + (vy_f[:, :, 1:] - vy_f[:, :, :-1]) + (vz_f[:, :, :, 1:] - vz_f[:, :, :, :-1])) * 16.0
    q_zm = q_t - q_t.mean(dim=(1, 2, 3), keepdim=True)
    div_err = float((div_field - q_zm).abs().max().item())
    rel_div_err = div_err / max(1.0, float(q_zm.abs().max().item()))
    wall0 = max(float(vx_p[:, 0].abs().max()), float(vy_p[:, :, 0].abs().max()), float(vz_p[:, :, :, 0].abs().max()))
    assert rel_div_err < 1e-5 and div_err < 2e-5 and wall0 == 0.0, (div_err, rel_div_err, wall0)
    print(f"  incompressible Chorin projection: max|div(v)-(q-qbar)|={div_err:.2e} (rel={rel_div_err:.2e} <1e-5), wall0={wall0:.1e} PASS", flush=True)

    # 4) 3-Regime NVRTC vs PyTorch Parity (normal, strong drive, frozen fluid)
    def _make_regime(cf_list, io_list, sig_ov: float | None = None, act_ov: float | None = None):
        base = make_v7_init_center(mm_norm, sm_norm)
        if sig_ov is not None:
            base[g_idx["sigma_w0"]] = math.log(sig_ov)
        if act_ov is not None:
            base[g_idx["a_act"]] = math.log(act_ov)
        if per_neuron_flag:
            mus = [(0.22, 0.30, 0.70), (0.52, 0.75, 0.28), (0.82, 0.45, 0.55)]
            sigs = [0.16, 0.22, 0.14]
            wmixs = [1.5, 0.8, 1.8]
            offsets7 = [
                (-0.35, -0.30, +3.0, +0.40, +0.35, -0.30, +0.30),
                (+0.05, -0.15, -4.0, -0.45, -0.30, +0.40, -0.25),
                (-0.20, +0.05, +6.0, +0.15, +0.50, -0.15, +0.10),
            ]
            for gi, off_g in enumerate(g_idx["nuc_offsets"]):
                base[off_g : off_g + 3] = torch.tensor([v2._logit(x) for x in mus[gi]], dtype=torch.float32)
                base[off_g + 3] = math.log(sigs[gi])
                base[off_g + 4] = math.log(wmixs[gi])
                for p_i, d_raw in enumerate(offsets7[gi]):
                    base[off_g + 5 + p_i] = base[V7_MN_BG7_IDX[p_i]] + float(d_raw)
        out = []
        for ci, (cfv, iov) in enumerate(zip(cf_list, io_list)):
            g = base.clone()
            g[0] = math.log(float([12, 14, 18, 22][ci]))
            cf_shift = float(cfv) - float(g[g_idx["c_f"]].item())
            if per_neuron_flag:
                for ci_idx in g_idx["c_f_all"]:
                    g[ci_idx] = g[ci_idx] + cf_shift
            else:
                g[g_idx["c_f"]] = float(cfv)
            g[g_idx["c_io_s_pos"]], g[g_idx["c_io_s_neg"]], g[g_idx["c_io_m"]] = [float(x) for x in iov]
            out.append(g)
        return torch.stack(out, dim=0)

    io_mix = [(25.0, -12.0, -6.0), (20.0, -15.0, 5.0), (35.0, -8.0, -10.0), (18.0, 12.0, -4.0)]
    parity_out: dict[str, Any] = {}
    k_norm = 1 if (mm_norm == "leaky" and per_neuron_flag) else (4 if mm_norm == "leaky" else k_par)
    regime_specs: list[tuple[str, list[float], bool, int, float | None, float | None]] = [
        ("normal", [8.0, -7.0, 10.0, 6.0], False, k_norm, None, None),
        ("strong", [16.0, -14.0, 20.0, -15.0], False, 1, None, None),
        ("frozen", [8.0, -7.0, 10.0, 6.0], True, k_norm, None, None),
    ]
    if mm_norm == "leaky":
        # Add full 40-tick subcritical regime (avoids chaotic tanh-kink amplification while verifying multi-era plasticity & carry-over)
        regime_specs.append(("long40", [8.0, -7.0, 10.0, 6.0], False, k_par, 1.2, 1.0))

    for rtag, cfl, fr_flag, k_run, sig_ov, act_ov in regime_specs:
        raw_r = _make_regime(cfl, io_mix, sig_ov=sig_ov, act_ov=act_ov)
        sb_c, pb_c = init_mac_v7_batch(raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, device=device)
        sb_t, pb_t = init_mac_v7_batch(raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, device=device)
        if fr_flag:
            snap = _capture_steady_v7_fields(genome=raw_r[0], stream=s_par, train_seed=0, input_mode=im_norm, device=device, k_snap=20)
            for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
                f_b = snap[fk].to(device)[None, :].expand(b_par, MAC_CELLS)
                sb_c[fk].copy_(f_b)
                sb_t[fk].copy_(f_b)

        rw_c = torch.zeros((k_run, b_par), dtype=torch.float32, device=device)
        cm_c = torch.zeros((k_run, b_par), dtype=torch.bool, device=device)
        ht_c = torch.zeros((k_run, b_par), dtype=torch.bool, device=device)
        rw_t, cm_t, ht_t = torch.zeros_like(rw_c), torch.zeros_like(cm_c), torch.zeros_like(ht_c)
        da_c, da_t = torch.zeros((b_par, 2), dtype=torch.float32, device=device), torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        dmw_c, dmw_t = torch.zeros((b_par,), dtype=torch.float32, device=device), torch.zeros((b_par,), dtype=torch.float32, device=device)

        run_mac_v7_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, frozen_fluid=fr_flag, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_run], tgt_unit=tgt_par[:k_run], rdy_unit=rdy_par[:k_run], score_mask=mask_par[:k_run], shuffled_rewards=None,
            state_bufs=sb_c, param_bufs=pb_c, rec_rew=rw_c, rec_cm=cm_c, rec_ht=ht_c, diag_acc=da_c, diag_max_w=dmw_c, chunk_trials=min(8, k_run),
        )
        run_mac_v7_rollout_torch(
            b_size=b_par, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, frozen_fluid=fr_flag, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_run], tgt_unit=tgt_par[:k_run], rdy_unit=rdy_par[:k_run], score_mask=mask_par[:k_run], shuffled_rewards=None,
            state_bufs=sb_t, param_bufs=pb_t, rec_rew=rw_t, rec_cm=cm_t, rec_ht=ht_t, diag_acc=da_t, diag_max_w=dmw_t, quantize_u_s16=True,
        )
        sync_v7_W_T_from_L(sb_c)
        s_hit = int((ht_c ^ ht_t).sum().item())
        s_h = float((sb_c["h"] - sb_t["h"]).abs().max().item())
        s_u = float((sb_c["u"] - sb_t["u"]).abs().max().item())
        s_w = float((sb_c["W_T"] - sb_t["W_T"]).abs().max().item())
        s_vel = max(float((sb_c[vk] - sb_t[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        s_gp = float((sb_c["grid_p"] - sb_t["grid_p"]).abs().max().item())
        s_gv = max(float((sb_c[gk] - sb_t[gk]).abs().max().item()) for gk in ("grid_vx", "grid_vy", "grid_vz"))
        s_sc = float((sb_c["score_sum"] - sb_t["score_sum"]).abs().max().item())
        s_zm = float((sb_c["z_mot"] - sb_t["z_mot"]).abs().max().item())
        h_tol = 2e-4 if (rtag == "strong" or (per_neuron_flag and rtag == "frozen")) else 1e-4
        u_tol = 5e-4 if rtag == "strong" else 3e-4
        assert s_hit == 0 and s_h < h_tol and s_u < u_tol and s_w < 1e-4 and s_vel < 1e-4 and s_gp < 5e-4 and s_gv < 1e-4 and s_sc < 1e-5 and s_zm < 2e-4, (
            rtag, s_hit, s_h, s_u, s_w, s_vel, s_gp, s_gv, s_sc, s_zm
        )
        parity_out[rtag] = {"hit": s_hit, "h": s_h, "u": s_u, "w": s_w, "vel": s_vel, "gv": s_gv}
        print(f"  parity [{rtag:6s}]: hit={s_hit}, h={s_h:.2e}, u={s_u:.2e}, w={s_w:.2e}, vel={s_vel:.2e}, gv={s_gv:.2e} PASS", flush=True)

    # 5) Pure-local 8-NN topology connectivity stats (+ multinuclei spatial degeneracy check)
    if not per_neuron_flag:
        g_entries = [_get_or_build_local_g16_geom(sk, 16, 4) for sk in b_seeds]
        d_all = np.concatenate([np.sqrt(e["syn_d2"].numpy().ravel()) for e in g_entries])
        hops_med = [int(e["gstats"]["sm_hops_med"]) for e in g_entries]
        hops_min = [int(e["gstats"]["sm_hops_min"]) for e in g_entries]
        hops_max = [int(e["gstats"]["sm_hops_max"]) for e in g_entries]
        unreach_sum = sum(int(e["gstats"]["unreachable_pairs"]) for e in g_entries)
        sout_min = min(int(e["gstats"]["s_out_min"]) for e in g_entries)
        resamp_max = max(int(e["resample_attempts"]) for e in g_entries)
        assert unreach_sum == 0 and sout_min >= 1
        print(
            f"  topology [{TOPO_NAME}]: hops min={min(hops_min)} med={np.median(hops_med):.1f} max={max(hops_max)} | "
            f"s_out_min={sout_min} unreach={unreach_sum} resamples_max={resamp_max} | "
            f"edge d_med={np.median(d_all):.4f} d_p90={np.quantile(d_all, 0.9):.4f} PASS",
            flush=True,
        )
    else:
        raw_top = _make_regime([8.0, -7.0, 10.0, 6.0], io_mix)
        _, pb_top = init_mac_v7_batch(raw_genomes=raw_top, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, spatial_mode=sm_norm, device=device)
        syn_nb_top = pb_top["syn_nb_uT"].transpose(1, 2).cpu()
        pos_src_top = pb_top["pos_src_u"].cpu()
        pos_tis_top = pos_src_top[:, 16:, :]
        d2_top = ((pos_tis_top[:, :, None, :] - pos_src_top[torch.arange(b_par)[:, None, None], syn_nb_top.long()]) ** 2).sum(dim=-1)
        gstats_l = [v6._compute_graph_stats(syn_nb_top[bi], 16, N_MID, 4) for bi in range(b_par)]
        hops_med = [int(gs["sm_hops_med"]) for gs in gstats_l]
        hops_min = [int(gs["sm_hops_min"]) for gs in gstats_l]
        hops_max = [int(gs["sm_hops_max"]) for gs in gstats_l]
        unreach_sum = sum(int(gs["unreachable_pairs"]) for gs in gstats_l)
        sout_min = min(int(gs["s_out_min"]) for gs in gstats_l)
        d_all = np.sqrt(d2_top.numpy().ravel())
        assert unreach_sum == 0 and sout_min >= 1 and int(pb_top["s_to_m_shortcuts"]) == 0
        print(
            f"  topology [{TOPO_NAME}+6x6x6bg+3nuc]: hops min={min(hops_min)} med={np.median(hops_med):.1f} max={max(hops_max)} | "
            f"s_out_min={sout_min} unreach={unreach_sum} | edge d_med={np.median(d_all):.4f} d_p90={np.quantile(d_all, 0.9):.4f} PASS",
            flush=True,
        )
        # Degeneracy parity: when nuc7 == bg7, per_neuron_params=True CUDA kernel matches per_neuron_params=False scalar CUDA kernel to 0
        k_deg = 4
        raw_deg = make_v7_init_center(mm_norm, sm_norm)[None, :].repeat(b_par, 1)
        sb_d1, pb_d1 = init_mac_v7_batch(raw_genomes=raw_deg, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, spatial_mode=sm_norm, device=device)
        sb_d0, pb_d0 = init_mac_v7_batch(raw_genomes=raw_deg, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, spatial_mode=sm_norm, device=device)
        pb_d0["per_neuron_params"] = False
        pb_d0["c_f_b"] = decode_v7_genome(raw_deg, mem_mode=mm_norm, spatial_mode=sm_norm)["c_f"].to(device)
        run_mac_v7_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_deg, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_deg], tgt_unit=tgt_par[:k_deg], rdy_unit=rdy_par[:k_deg], score_mask=mask_par[:k_deg], shuffled_rewards=None,
            state_bufs=sb_d1, param_bufs=pb_d1, chunk_trials=k_deg,
        )
        run_mac_v7_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_deg, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_deg], tgt_unit=tgt_par[:k_deg], rdy_unit=rdy_par[:k_deg], score_mask=mask_par[:k_deg], shuffled_rewards=None,
            state_bufs=sb_d0, param_bufs=pb_d0, chunk_trials=k_deg,
        )
        sync_v7_W_T_from_L(sb_d1)
        sync_v7_W_T_from_L(sb_d0)
        mn_deg_h = float((sb_d1["h"] - sb_d0["h"]).abs().max().item())
        mn_deg_u = float((sb_d1["u"] - sb_d0["u"]).abs().max().item())
        mn_deg_w = float((sb_d1["W_T"] - sb_d0["W_T"]).abs().max().item())
        mn_deg_z = float((sb_d1["z_mot"] - sb_d0["z_mot"]).abs().max().item())
        assert mn_deg_h == 0.0 and mn_deg_u == 0.0 and mn_deg_w == 0.0 and mn_deg_z == 0.0, (mn_deg_h, mn_deg_u, mn_deg_w, mn_deg_z)
        print(f"  multinuclei_to_scalar_degeneracy (nuc7==bg7): h={mn_deg_h:.1e}, u={mn_deg_u:.1e}, w={mn_deg_w:.1e}, z_mot={mn_deg_z:.1e} PASS", flush=True)

    # 6) Dual (S + M) Permutation Equivariance
    rng = torch.Generator(device="cpu").manual_seed(20261208)
    raw_eq = _make_regime([8.0, -7.0, 10.0, 6.0], io_mix)
    if im_norm == "pulse":
        raw_eq[:, g_idx["sigma_w0"]] = math.log(12.0)
        raw_eq[:, g_idx["nu"]] = math.log(0.05)
        raw_eq[:, g_idx["c_io_s_pos"]] = 120.0
    pp = torch.randperm(16, generator=rng).to(device)
    ap = torch.randperm(4, generator=rng).to(device)
    inv_ap = torch.argsort(ap)
    sb_a, pb_a = init_mac_v7_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, device=device)
    sb_b, pb_b = permute_mac_v7_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a, rh_b = torch.zeros((k_par, b_par), dtype=torch.bool, device=device), torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v7_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8,
    )
    run_mac_v7_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par.long()].to(torch.int32).contiguous(),
        rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8,
    )
    sync_v7_W_T_from_L(sb_a)
    sync_v7_W_T_from_L(sb_b)
    tis_p = torch.cat([torch.arange(N_MID, dtype=torch.long, device=device), N_MID + ap], dim=0)
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
    dp_u = float((sb_a["u"][:, tis_p] - sb_b["u"]).abs().max().item())
    dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
    zm_peak = float(sb_a["z_mot"].abs().max().item())
    assert zm_peak > 0.01, zm_peak
    assert dp_hit == 0 and dp_w < 1e-5 and dp_u < 1e-5 and dp_vel < 1e-5 and dp_g < 1e-5, (dp_hit, dp_w, dp_u, dp_vel, dp_g)
    print(f"  dual_perm (S+M): hit={dp_hit}, w={dp_w:.2e}, u={dp_u:.2e}, vel={dp_vel:.2e}, grid={dp_g:.2e}, zm_peak={zm_peak:.3f} PASS", flush=True)

    # 7) Strict Zero-Dark-Self-Ignition & Zero-Forcing Null Hard Gates (+ leaky->none degeneracy)
    raw_dark = _make_regime([12.0, -10.0, 15.0, -9.0], io_mix)
    sb_dk, pb_dk = init_mac_v7_batch(raw_genomes=raw_dark, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, device=device)
    w0_dk = torch.cat([sb_dk["W_mL"].clone(), sb_dk["W_aL"].permute(0, 2, 1).clone()], dim=2)
    rh_dk = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v7_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=True, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_dk, param_bufs=pb_dk, rec_ht=rh_dk, chunk_trials=8,
    )
    sync_v7_W_T_from_L(sb_dk)
    dk_h = float(sb_dk["h"].abs().max().item())
    dk_u = float(sb_dk["u"].abs().max().item())
    dk_v = max(float(sb_dk[k].abs().max().item()) for k in ("grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    dk_e = float(sb_dk["e_mat_T"].abs().max().item())
    dk_hits = int(rh_dk.sum().item())
    scale_w = (sb_dk["W_T"] * w0_dk).sum(dim=1, keepdim=True) / w0_dk.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
    dk_hebb = float((sb_dk["W_T"] - scale_w * w0_dk).abs().max().item())
    assert dk_h == 0.0 and dk_u == 0.0 and dk_v == 0.0 and dk_e == 0.0 and dk_hits == 0 and dk_hebb < 1e-5 and float(scale_w.min()) > 0.0 and float(scale_w.max()) <= 1.0 + 1e-6, (
        dk_h, dk_u, dk_v, dk_e, dk_hits, dk_hebb, float(scale_w.min()), float(scale_w.max())
    )
    print(
        f"  zero_dark_self_ignition (omit_sensory=True): max|h|={dk_h:.1e}, max|u|={dk_u:.1e}, max|v|={dk_v:.1e}, max|e|={dk_e:.1e}, hits={dk_hits}, hebb_res={dk_hebb:.2e}, w_scale=[{float(scale_w.min()):.4f},{float(scale_w.max()):.4f}] PASS",
        flush=True,
    )

    raw_zf = _zero_v7_forcing_genes(
        make_v7_init_center(mm_norm, sm_norm)[None, :].repeat(b_par, 1),
        ("c_f", "c_io_s_pos", "c_io_s_neg", "c_io_m"),
        mem_mode=mm_norm,
        spatial_mode=sm_norm,
    )
    sb_zf, pb_zf = init_mac_v7_batch(raw_genomes=raw_zf, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode=mm_norm, device=device)
    run_mac_v7_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_zf, param_bufs=pb_zf, chunk_trials=8,
    )
    zf_h = float(sb_zf["h"].abs().max().item())
    zf_u = float(sb_zf["u"].abs().max().item())
    zf_v = max(float(sb_zf[k].abs().max().item()) for k in ("grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    assert zf_v == 0.0 and zf_h == 0.0 and zf_u == 0.0, (zf_v, zf_h, zf_u)
    print(f"  zero_all_forcing_null: max|v|={zf_v:.1e}, max|h|={zf_h:.1e}, max|u|={zf_u:.1e} PASS", flush=True)

    if mm_norm == "leaky":
        raw_base_d = make_v7_init_center("none")[None, :].repeat(b_par, 1)
        raw_leak_d = make_v7_init_center("leaky")[None, :].repeat(b_par, 1)
        raw_leak_d[:, 4] = 20.0
        dec_l = decode_v7_genome(raw_leak_d[0], mem_mode="leaky")
        assert abs(float(dec_l["lam_e"].item()) - float(dec_l["lam_e_tick"].item()) / float(dec_l["d_ticks"].item())) < 1e-7
        raw_base_d[:, 11] = v2._logit(float(dec_l["lam_e"].item()))
        sb_bn, pb_bn = init_mac_v7_batch(raw_genomes=raw_base_d, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode="none", device=device)
        sb_bl, pb_bl = init_mac_v7_batch(raw_genomes=raw_leak_d, birth_seeds=b_seeds, port_dim=16, action_dim=4, mem_mode="leaky", device=device)
        run_mac_v7_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
            state_bufs=sb_bn, param_bufs=pb_bn, chunk_trials=8,
        )
        run_mac_v7_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
            state_bufs=sb_bl, param_bufs=pb_bl, chunk_trials=8,
        )
        sync_v7_W_T_from_L(sb_bn)
        sync_v7_W_T_from_L(sb_bl)
        deg_h = float((sb_bn["h"] - sb_bl["h"]).abs().max().item())
        deg_w = float((sb_bn["W_T"] - sb_bl["W_T"]).abs().max().item())
        deg_z = float((sb_bn["z_mot"] - sb_bl["z_mot"]).abs().max().item())
        assert deg_h < 1e-6 and deg_w < 1e-6 and deg_z < 1e-6, (deg_h, deg_w, deg_z)
        print(f"  leaky_to_none_degeneracy (lam_u->1): h={deg_h:.2e}, w={deg_w:.2e}, z_mot={deg_z:.2e} PASS", flush=True)

    # 8) Live 16^3 box flow + drain
    c0 = make_v7_init_center(mm_norm, sm_norm)
    flow_live = measure_live_v7_flow(world_tag=world_tag, genome=c0, input_mode=im_norm, device=device)
    if im_norm == "pulse":
        assert flow_live["v_front"] > 1e-5 and flow_live["v_mid"] > 1e-5 and flow_live["v_mot"] > 5e-6, flow_live
    else:
        assert flow_live["v_front"] > 1e-4 and flow_live["v_mid"] > 1e-4 and flow_live["v_mot"] > 1e-4, flow_live
    assert math.isfinite(flow_live["drain_max_h"]) and math.isfinite(flow_live["drain_max_v"])
    print(
        f"  untrained live 16^3 box: v(front/mid/mot)=({flow_live['v_front']:.4f}/{flow_live['v_mid']:.4f}/{flow_live['v_mot']:.4f}), "
        f"vx_mean={flow_live['vx_mean']:+.4f}, curl={flow_live['curl_rms']:.4f}, 40-tick silent max_h={flow_live['drain_max_h']:.1e} max_v={flow_live['drain_max_v']:.2e} PASS",
        flush=True,
    )

    sec_per_gen_est = None
    if bench_gen:
        rng_b = torch.Generator(device="cpu").manual_seed(4242)
        pop_b = sample_v7_init_population(192, mem_mode=mm_norm, spatial_mode=sm_norm, rng=rng_b)
        st_b = build_v7_stream(world_tag, dynamic_dev_seeds(0, 1, 4), split="dev", era_len=1200, device=device)
        sm_b = v2.build_late_score_mask(st_b.total_ticks, st_b.world_ref.era_bounds, device=device)
        c_tr = 3600 if sys.platform != "win32" else 10
        torch.cuda.synchronize(device)
        tb0 = time.perf_counter()
        _ = eval_v7_candidates(cand_vecs=pop_b, birth_seeds_reps=[6117], stream_dev=st_b, score_mask=sm_b, chunk_trials=c_tr, max_d_ticks=96, input_mode=im_norm, device=device)
        torch.cuda.synchronize(device)
        sec_per_gen_est = round(time.perf_counter() - tb0, 2)
        print(f"  bench 1-gen (pop=96+96, chunk={c_tr}): {sec_per_gen_est:.2f}s/gen", flush=True)

    return {
        "variants": var_attrs,
        "parity": parity_out,
        "div_err": div_err,
        "zero_dark": {"h": dk_h, "v": dk_v, "e": dk_e, "hits": dk_hits, "hebb_res": dk_hebb},
        "zero_forcing": {"h": zf_h, "v": zf_v},
        "live_flow": flow_live,
        "sec_per_gen": sec_per_gen_est,
    }


def train_v7_shade(
    *,
    world_tag: str = "mirror_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 96,
    n_dev: int = 4,
    chunk_trials: int = 10,
    max_d_ticks: int = 96,
    era_len: int = 1200,
    input_mode: str = "clamped",
    mem_mode: str = "none",
    spatial_mode: str = "uniform",
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    im_norm = v6._normalize_input_mode(input_mode)
    mm_norm = _normalize_mem_mode(mem_mode)
    sm_norm = _normalize_spatial_mode(spatial_mode)
    arm_name = _v7_arm_name(mm_norm, sm_norm)
    v_dim = _v7_dim(mm_norm, sm_norm)
    v_blocks = _v7_blocks(mm_norm, sm_norm)
    rng = torch.Generator(device="cpu").manual_seed(41_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = sample_v7_init_population(n_pop, mem_mode=mm_norm, spatial_mode=sm_norm, rng=rng)
    phenos = v7_genome_to_phenotype_vec(pop, mem_mode=mm_norm, spatial_mode=sm_norm)

    val_stream = build_v7_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v2.build_late_score_mask(val_stream.total_ticks, val_stream.world_ref.era_bounds, device=device)

    w_seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = build_v7_stream(world_tag, w_seeds_0, split="dev", era_len=era_len, device=device)
    scores = eval_v7_candidates(
        cand_vecs=pop, birth_seeds_reps=[6_000 + int(train_seed) * 100], stream_dev=stream_0,
        score_mask=score_mask, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, input_mode=im_norm, device=device,
    )
    ema_scores = scores.clone()
    p_scores = scores.clone()
    gen0_sorted = torch.sort(scores[scores > -1e5], descending=True).values
    gen0_stats = {
        "center": round(float(scores[0].item()), 5),
        "min": round(float(gen0_sorted[-1].item()), 5) if gen0_sorted.numel() > 0 else -1e6,
        "median": round(float(torch.median(gen0_sorted).item()), 5) if gen0_sorted.numel() > 0 else -1e6,
        "max": round(float(gen0_sorted[0].item()), 5) if gen0_sorted.numel() > 0 else -1e6,
        "top5": [round(float(x), 5) for x in gen0_sorted[:5].tolist()],
    }

    compat_thresh = 1.25 * math.sqrt(float(v_dim) / 20.0)
    species, compat_thresh = v2.speciate_population_scaled(phenos, ema_scores, compat_thresh, min_sp=6, max_sp=12)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.5, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.7, dtype=torch.float32)
    mem_ptr = 0
    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    gen_log: list[dict[str, Any]] = []
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []
    start_gen = 1

    if state_out is not None and state_out.is_file():
        st = torch.load(state_out, map_location="cpu", weights_only=False)
        if (
            int(st.get("n_pop", -1)) == n_pop
            and st.get("world_tag") == world_tag
            and st.get("input_mode", "clamped") == im_norm
            and st.get("mem_mode", "none") == mm_norm
            and st.get("spatial_mode", "uniform") == sm_norm
            and int(st["pop"].shape[1]) == v_dim
            and int(st.get("train_seed", -1)) == train_seed
        ):
            pop = st["pop"].clone()
            phenos = v7_genome_to_phenotype_vec(pop, mem_mode=mm_norm, spatial_mode=sm_norm)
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
            gen_log = list(st.get("gen_log", []))
            species_counts = list(st["species_counts"])
            gen_times = list(st["gen_times"])
            rng.set_state(st["rng_state"])
            start_gen = int(st["last_gen"]) + 1
            print(f"\nResumed [{arm_name} | {world_tag} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== {arm_name.upper()} SHADE [{arm_name}:{TOPO_NAME} | world={world_tag} | input={im_norm} | mem={mm_norm} | spatial={sm_norm} | seed={train_seed}] (gens={evo_gens}, pop={n_pop}, dim={v_dim}, N_mid={N_MID}, K={K_SYN}, MAC=16^3, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=v_blocks,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = build_v7_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v7_candidates(
            cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g,
            score_mask=score_mask, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, input_mode=im_norm, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = _apply_v7_shade_selection(
            pop=pop, offspring=offspring, phenos=phenos, ema_scores=ema_scores,
            p_scores=p_scores, o_scores=o_scores, f_used=f_used, cr_used=cr_used,
            archive=archive, mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
            compat_thresh=compat_thresh, hof=hof, gen_idx=gen_idx, rng=rng, min_sp=6, max_sp=12,
        )
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        g_best_idx = int(torch.argmax(p_scores).item())
        g_best_sc = float(p_scores[g_best_idx].item())
        dev_trace.append(round(g_best_sc, 4))

        if (gen_idx % log_every == 0) or (gen_idx == evo_gens):
            db = decode_v7_genome(pop[g_best_idx], mem_mode=mm_norm, spatial_mode=sm_norm)
            p_abs_max = round(float(pop.abs().max().item()), 3)
            g_entry = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "late_dyn": round(g_best_sc, 5),
                "species": len(species),
                "d_ticks": int(db["d_ticks"].item()),
                "a_act": round(float(db["a_act"].item()), 4),
                "c_f": round(float(db["c_f"].item()), 4),
                **({"lam_u": round(float(db["lam_u"].item()), 5)} if "lam_u" in db else {}),
                "dt": round(float(db["dt"].item()), 5),
                "mu_visc": round(float(db["mu_visc"].item()), 6),
                "nu": round(float(db["nu"].item()), 4),
                "c_io_s_pos": round(float(db["c_io_s_pos"].item()), 4),
                "c_io_s_neg": round(float(db["c_io_s_neg"].item()), 4),
                "c_io_m": round(float(db["c_io_m"].item()), 4),
                "eta_w": round(float(db["eta_w"].item()), 5),
                **({"lam_e_tick": round(float(db["lam_e_tick"].item()), 5)} if "lam_e_tick" in db else {}),
                "pop_abs_max": p_abs_max,
            }
            gen_log.append(g_entry)
            lu_str = f" | lu={float(db['lam_u'].item()):.3f}" if "lam_u" in db else ""
            let_str = f" | let={float(db['lam_e_tick'].item()):.3f}" if "lam_e_tick" in db else ""
            print(
                f"  [{arm_name} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={int(db['d_ticks'].item()):2d}{lu_str}{let_str} | cf={float(db['c_f'].item()):+.2f} "
                f"| ioS=({float(db['c_io_s_pos'].item()):+.2f},{float(db['c_io_s_neg'].item()):+.2f}) "
                f"| ioM={float(db['c_io_m'].item()):+.2f} | ew={float(db['eta_w'].item()):.3g} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                torch.save(
                    {
                        "arm": arm_name, "topo": TOPO_NAME, "world_tag": world_tag, "input_mode": im_norm, "mem_mode": mm_norm, "spatial_mode": sm_norm,
                        "train_seed": int(train_seed),
                        "n_pop": int(n_pop), "evo_gens": int(evo_gens), "last_gen": gen_idx, "layout": "v7_g16_512",
                        "pop": pop, "ema_scores": ema_scores, "p_scores": p_scores, "species": species,
                        "compat_thresh": compat_thresh, "archive": archive, "mem_f": mem_f, "mem_cr": mem_cr,
                        "mem_ptr": mem_ptr, "hof": hof, "dev_trace": dev_trace, "gen_log": gen_log,
                        "species_counts": species_counts, "gen_times": gen_times, "rng_state": rng.get_state(),
                    },
                    tmp_p,
                )
                os.replace(tmp_p, state_out)

    cand_pool = [pop[sp[0]] for sp in species[:8] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(g for _, g in hof[:8])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        if all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_v7_candidates(
        cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream,
        score_mask=score_mask, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, input_mode=im_norm, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_v7_genome(selected, mem_mode=mm_norm, spatial_mode=sm_norm)
    t_end = time.perf_counter()

    return selected, {
        "arm": arm_name,
        "topo": TOPO_NAME,
        "world_tag": world_tag,
        "input_mode": im_norm,
        "mem_mode": mm_norm,
        "spatial_mode": sm_norm,
        "train_seed": int(train_seed),
        "evo_gens": int(evo_gens),
        "layout": "v7_g16_512",
        "worker_gpu": torch.cuda.get_device_name(0),
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "gen0_stats": gen0_stats,
        "init_best_dyn_dev": round(float(scores[best_idx_0].item()), 5),
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "selected_d_ticks": int(dec_sel["d_ticks"].item()),
        "species_count_range": [int(min(species_counts)), int(max(species_counts))],
        "archive_size": len(archive),
        "dyn_dev_trace": dev_trace,
        "gen_log": gen_log,
    }


@torch.no_grad()
def _capture_steady_v7_fields(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    input_mode: str = "clamped",
    device: torch.device,
    k_snap: int = 100,
) -> dict[str, torch.Tensor]:
    im_norm = v6._normalize_input_mode(input_mode)
    b_snap = min(4, int(stream.b_unit))
    k_run = max(1, min(int(k_snap), int(stream.total_ticks)))
    g_dim = int(genome.numel())
    mm_norm = _infer_mem_mode_from_dim(g_dim)
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_snap, g_dim).contiguous()
    b_seeds = [90_000 + int(train_seed) * 100 + w for w in range(b_snap)]
    sb, pb = init_mac_v7_batch(raw_genomes=g_batch, birth_seeds=b_seeds, port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), mem_mode=mm_norm, device=device)
    run_mac_v7_rollout_cuda(
        b_size=b_snap, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run, :b_snap].contiguous(),
        tgt_unit=stream.target_unit[:k_run, :b_snap].contiguous(),
        rdy_unit=stream.ready_unit[:k_run, :b_snap].contiguous(),
        score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=k_run,
    )
    return {fk: sb[fk].mean(dim=0).detach().cpu() for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz")}


def eval_v7_on_stream(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    chunk_trials: int = 10,
    n_reps: int = 4,
    input_mode: str = "clamped",
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    omit_cue1: bool = False,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    im_norm = v6._normalize_input_mode(input_mode)
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = v2.build_late_score_mask(k_total, stream.world_ref.era_bounds, device=device)

    g_dim = int(genome.numel())
    mm_norm = _infer_mem_mode_from_dim(g_dim)
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, g_dim).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]
    sb, pb = init_mac_v7_batch(raw_genomes=g_batch, birth_seeds=b_seeds, port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), mem_mode=mm_norm, device=device)
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    eff_obs = stream.obs_unit
    phase_u = getattr(stream, "phase_unit", None)
    if omit_cue1 and phase_u is not None:
        eff_obs = torch.where(phase_u[:, :, None] == PHASE_CUE1, torch.zeros_like(eff_obs), eff_obs).contiguous()

    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v7_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=omit_sensory, frozen_fluid=frozen_fluid, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=eff_obs, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=score_mask, shuffled_rewards=shuffled_rewards, state_bufs=sb, param_bufs=pb,
        rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=chunk_trials,
    )

    rows = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    b0, b1, b2, b3 = stream.world_ref.era_bounds
    era_l = max(1, b1 - b0)
    tail300 = max(1, era_l // 4)
    ht_f = rec_ht.float()
    cm_f = rec_cm.float()

    def _masked_acc(lo: int, hi: int, idxs: list[int]) -> float:
        num = float((ht_f[lo:hi, idxs] * cm_f[lo:hi, idxs]).sum().item())
        den = float(cm_f[lo:hi, idxs].sum().item())
        return num / den if den > 0.0 else 0.0

    def _first8_acc(ri: int) -> float:
        c_idx = torch.nonzero(rec_cm[b2:b3, ri], as_tuple=False).squeeze(-1)[:8]
        return float(ht_f[b2:b3, ri][c_idx].mean().item()) if c_idx.numel() > 0 else 0.0

    per_world: list[dict[str, float]] = []
    for wi in range(n_eval):
        rep_idxs = [r * n_eval + wi for r in range(n_reps)]
        row_d: dict[str, float] = {}
        for m in PROBE_METRICS:
            if all(m in rows[ri] for ri in rep_idxs):
                row_d[m] = float(np.mean([float(rows[ri][m]) for ri in rep_idxs]))
            elif m == "revisit_first8_acc":
                row_d[m] = float(np.mean([_first8_acc(ri) for ri in rep_idxs]))
            else:
                raise KeyError(f"Metric {m!r} missing from world metrics")
        e2_late = _masked_acc(max(b2, b3 - 100), b3, rep_idxs)
        l3_300 = float(
            np.mean(
                [
                    _masked_acc(max(b0, b1 - tail300), b1, rep_idxs),
                    _masked_acc(max(b1, b2 - tail300), b2, rep_idxs),
                    _masked_acc(max(b2, b3 - tail300), b3, rep_idxs),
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


def evaluate_v7_runs(
    *,
    world_tag: str = "mirror_a4",
    runs_dir: Path,
    out_json: Path,
    chunk_trials: int = 10,
    eval_reps: int = 4,
    eval_seeds: list[int] | None = None,
    input_mode: str = "clamped",
    mem_mode: str = "none",
    spatial_mode: str = "uniform",
    device: torch.device,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    im_norm = v6._normalize_input_mode(input_mode)
    mm_norm = _normalize_mem_mode(mem_mode)
    sm_norm = _normalize_spatial_mode(spatial_mode)
    arm_name = _v7_arm_name(mm_norm, sm_norm)
    prefix = _v7_ckpt_prefix(mm_norm, sm_norm)
    v_dim = _v7_dim(mm_norm, sm_norm)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    if eval_seeds is None:
        found: list[int] = []
        for p in runs_dir.glob(f"{prefix}_{world_tag}{im_suf}_s*.pt"):
            m = re.fullmatch(rf"{re.escape(prefix)}_{re.escape(world_tag)}{re.escape(im_suf)}_s(\d+)", p.stem)
            if m:
                found.append(int(m.group(1)))
        seeds_list = sorted(found) if found else [0]
    else:
        seeds_list = [int(x) for x in eval_seeds]

    eval_1200 = build_v7_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = build_v7_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    per_seed_res: dict[str, Any] = {}
    pw12_by_seed, pw24_by_seed = [], []
    evo_gens_obs = 160

    for s in seeds_list:
        ck_path = runs_dir / f"{prefix}_{world_tag}{im_suf}_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained V7 checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        _infer_modes_from_dim(int(g_champ.numel()), mem_mode=mm_norm, spatial_mode=sm_norm)
        tlog = tr_data["tlog"]
        evo_gens_obs = int(tlog.get("evo_gens", evo_gens_obs))

        print(f"\n=== EVALUATING [{arm_name} | world={world_tag} | input={im_norm} | mem={mm_norm} | spatial={sm_norm} | seed={s}] ===", flush=True)
        ev12, pw12, rew12 = eval_v7_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, device=device, plastic=True)
        ev24, pw24, _ = eval_v7_on_stream(genome=g_champ, stream=eval_2400, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, device=device, plastic=True)
        np12, _, _ = eval_v7_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, device=device, plastic=False)

        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + s)
        n_eval = int(eval_1200.b_unit)
        shuf_r = rew12[:, : 2 * n_eval].clone()
        for wi in range(n_eval):
            rdy_idx = torch.nonzero(eval_1200.ready_unit[:, wi], as_tuple=False).squeeze(-1)
            if rdy_idx.numel() > 1:
                for rep in range(2):
                    col = rep * n_eval + wi
                    p_r = torch.randperm(rdy_idx.numel(), generator=perm_gen).to(device)
                    shuf_r[rdy_idx, col] = shuf_r[rdy_idx[p_r], col]
        shuf12, _, _ = eval_v7_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, device=device, plastic=True, shuffled_rewards=shuf_r)
        osens12, _, _ = eval_v7_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, device=device, plastic=True, omit_sensory=True)
        flow_diag = measure_live_v7_flow(world_tag=world_tag, genome=g_champ, input_mode=im_norm, device=device)

        mech_ab: dict[str, Any] = {}
        for ktag, key_names in (
            ("zero_all_forcing_1200", ("c_f", "c_io_s_pos", "c_io_s_neg", "c_io_m")),
            ("zero_io_only_1200", ("c_io_s_pos", "c_io_s_neg", "c_io_m")),
            ("zero_mid_force_only_1200", ("c_f",)),
        ):
            g_z = _zero_v7_forcing_genes(g_champ, key_names, mem_mode=mm_norm, spatial_mode=sm_norm)
            zk12, pw_zk12, _ = eval_v7_on_stream(genome=g_z, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, device=device, plastic=True)
            mech_ab[ktag] = {
                "summary": zk12,
                "delta_vs_full": _paired_comparison([pw["late3_mean_acc_300"] for pw in pw_zk12], [pw["late3_mean_acc_300"] for pw in pw12]),
            }

        steady_fields = _capture_steady_v7_fields(genome=g_champ, stream=eval_1200, train_seed=s, input_mode=im_norm, device=device)
        frz12, pw_frz12, _ = eval_v7_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps,
            input_mode=im_norm, device=device, plastic=True, frozen_fluid=True, frozen_fields=steady_fields,
        )
        mech_ab["frozen_fluid_1200"] = {
            "summary": frz12,
            "delta_vs_full": _paired_comparison([pw["late3_mean_acc_300"] for pw in pw_frz12], [pw["late3_mean_acc_300"] for pw in pw12]),
        }
        if world_tag == "mirror_a4":
            oc1_12, pw_oc1_12, _ = eval_v7_on_stream(
                genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps,
                input_mode=im_norm, device=device, plastic=True, omit_cue1=True,
            )
            mech_ab["omit_cue1_1200"] = {
                "summary": oc1_12,
                "delta_vs_full": _paired_comparison([pw["late3_mean_acc_300"] for pw in pw_oc1_12], [pw["late3_mean_acc_300"] for pw in pw12]),
            }

        per_seed_res[str(s)] = {
            "train_log": tlog,
            "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
            "decoded_genome": format_decoded_v7_genome(g_champ, mem_mode=mm_norm, spatial_mode=sm_norm),
            "eval_1200": ev12,
            "eval_2400": ev24,
            "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12, "omit_sensory": osens12},
            "mechanism_ablations_1200_reps4": mech_ab,
            "live_flow_diag": flow_diag,
        }
        pw12_by_seed.append(pw12)
        pw24_by_seed.append(pw24)
        extra_str = f" | frz={mech_ab['frozen_fluid_1200']['delta_vs_full']['diff_mean']:+.4f}"
        if "omit_cue1_1200" in mech_ab:
            extra_str += f" | omitC1={mech_ab['omit_cue1_1200']['delta_vs_full']['diff_mean']:+.4f}"
        print(
            f"  [{arm_name} s{s}] EVAL-1200={ev12['late3_mean_acc_300']['mean']:.4f} | EVAL-2400={ev24['late3_mean_acc_300']['mean']:.4f} "
            f"| omitSens={osens12['late3_mean_acc_300']['mean']:.4f} | zIO={mech_ab['zero_io_only_1200']['delta_vs_full']['diff_mean']:+.4f}{extra_str}",
            flush=True,
        )

    n_w, n_seeds = len(pw12_by_seed[0]), len(seeds_list)
    agg_keys = ("overall_return", "commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc")
    agg_pw_12 = {m: [float(np.mean([pw12_by_seed[si][wi][m] for si in range(n_seeds)])) for wi in range(n_w)] for m in agg_keys}
    agg_pw_24 = {m: [float(np.mean([pw24_by_seed[si][wi][m] for si in range(n_seeds)])) for wi in range(n_w)] for m in agg_keys}

    ddof_val = 1 if n_seeds > 1 else 0
    seed_stats_12, seed_stats_24 = {}, {}
    for m in ("commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc"):
        vals12 = [float(per_seed_res[str(si)]["eval_1200"][m]["mean"]) for si in seeds_list]
        vals24 = [float(per_seed_res[str(si)]["eval_2400"][m]["mean"]) for si in seeds_list]
        seed_stats_12[m] = {"per_seed": [round(v, 5) for v in vals12], "mean": round(float(np.mean(vals12)), 5), "std": round(float(np.std(vals12, ddof=ddof_val)), 5), "min": round(float(min(vals12)), 5)}
        seed_stats_24[m] = {"per_seed": [round(v, 5) for v in vals24], "mean": round(float(np.mean(vals24)), 5), "std": round(float(np.std(vals24, ddof=ddof_val)), 5), "min": round(float(min(vals24)), 5)}

    payload = {
        "config": {
            "arm_name": arm_name,
            "topo": TOPO_NAME,
            "world_tag": world_tag,
            "input_mode": im_norm,
            "mem_mode": mm_norm,
            "spatial_mode": sm_norm,
            "dim": v_dim,
            "n_mid": N_MID,
            "k_syn": K_SYN,
            "mac_n": MAC_N,
            "evo_gens": evo_gens_obs,
            "seeds": seeds_list,
            "eval_gpu": torch.cuda.get_device_name(0),
        },
        "per_seed": per_seed_res,
        "seed_stats_1200": seed_stats_12,
        "seed_stats_2400": seed_stats_24,
        "world_agg_1200": {m: _summarize_vector(v) for m, v in agg_pw_12.items()},
        "world_agg_2400": {m: _summarize_vector(v) for m, v in agg_pw_24.items()},
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {arm_name} results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "train", "eval"])
    parser.add_argument("--world", type=str, default="mirror_a4", choices=["mirror_a4", "mirror_s_long"])
    parser.add_argument("--input-mode", type=str, default="clamped", choices=list(v6.ALL_INPUT_MODES))
    parser.add_argument("--mem-mode", type=str, default="none", choices=list(ALL_MEM_MODES))
    parser.add_argument("--spatial-mode", type=str, default="uniform", choices=list(ALL_SPATIAL_MODES))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=list(ALL_GPU_PROFILES))
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="auto")
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "pure_v7_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    global _DEFAULT_GPU_PROFILE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"
    im_norm = v6._normalize_input_mode(args.input_mode)
    mm_norm = _normalize_mem_mode(args.mem_mode)
    sm_norm = _normalize_spatial_mode(args.spatial_mode)
    _DEFAULT_GPU_PROFILE = _normalize_gpu_profile(args.gpu_profile)
    arm_name = _v7_arm_name(mm_norm, sm_norm)
    prefix = _v7_ckpt_prefix(mm_norm, sm_norm)
    _v7_dim(mm_norm, sm_norm)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"

    if args.mode == "preflight":
        preflight_verify_v7(device, world_tag=args.world, input_mode=im_norm, mem_mode=mm_norm, spatial_mode=sm_norm, gpu_profile=_DEFAULT_GPU_PROFILE, bench_gen=not args.no_bench)
        print(f"{arm_name} preflight passed cleanly.", flush=True)
        return

    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    res_prof = _resolve_gpu_profile(_DEFAULT_GPU_PROFILE, props)
    if int(args.chunk_trials) > 0:
        eff_chunk = int(args.chunk_trials)
    elif sys.platform != "win32":
        eff_chunk = k_sm120.suggest_sm120_chunk_trials(total_ticks=int(args.era_len) * 3) if res_prof == "sm120" else int(args.era_len) * 3
    else:
        eff_chunk = k_sm89.suggest_sm89_chunk_trials(96, total_ticks=int(args.era_len) * 3) if res_prof == "sm89" else 10
    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"{prefix}_{args.world}{im_suf}_s{args.train_seed}.pt"
        state_path = runs_dir / f"{prefix}_{args.world}{im_suf}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v7_shade(
            world_tag=args.world, train_seed=args.train_seed, evo_gens=args.evo_gens, n_pop=args.n_pop,
            n_dev=args.n_dev, chunk_trials=eff_chunk, max_d_ticks=96, era_len=args.era_len,
            input_mode=im_norm, mem_mode=mm_norm, spatial_mode=sm_norm, device=device, state_out=state_path, log_every=args.log_every,
        )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "arm": arm_name, "topo": TOPO_NAME, "world_tag": args.world, "input_mode": im_norm, "mem_mode": mm_norm, "spatial_mode": sm_norm,
                "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog,
            },
            tmp_c,
        )
        os.replace(tmp_c, ckpt_path)
        print(f"Saved {arm_name} checkpoint to {ckpt_path} and resume state to {state_path}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / f"ns_mac_{prefix}_{args.world}{im_suf}_results.json")
        es_arg = str(args.eval_seeds).strip()
        eval_seeds_parsed = None if es_arg.lower() == "auto" else [int(x.strip()) for x in es_arg.split(",") if x.strip()]
        evaluate_v7_runs(
            world_tag=args.world, runs_dir=Path(args.runs_dir), out_json=out_j,
            chunk_trials=eff_chunk, eval_reps=args.eval_reps, eval_seeds=eval_seeds_parsed,
            input_mode=im_norm, mem_mode=mm_norm, spatial_mode=sm_norm, device=device,
        )
        return


if __name__ == "__main__":
    main()
