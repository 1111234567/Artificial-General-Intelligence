"""T4 (thetrybe v4): Vascular-Router Dual-Role Closed-Box Neural Fluid (`ep3_a4` / `mirror_a4`).

Distilled from T3-Local + V9/V10-A (`origin/main`) to give 3D Navier-Stokes fluid a structural
advantage over pure synaptic graphs:
  1. Role A (3D Slow-Vortex Context Router — Bidirectional Read + Write Gating):
     Persistent `8x8x8` closed-box recirculation vortices `v` align with incoming local edge vectors
     `u_ji` via `s_ik = v_hat_i . u_ji`:
       - Forward routing gate:  `g_read  = 1 + alpha_read * tanh(beta_read * s_ik)`
       - Plasticity write-lock: `g_write = 2 * sigmoid(beta_write * s_ik)`
     Different 1-tick `CTX` pulses induce distinct vortex orientations that persist across `DIST`
     interference to switch active sub-circuits AND lock non-aligned synapses against forgetting.
  2. Role B (Vascular Advected Volumetric Modulator — Neumann Closed Box):
     Fixes T3's 300x right-wall velocity boundary attenuation by replacing wall-bounded velocity
     impulses with a reflecting Neumann scalar neuromodulator concentration `c` on `[0, 1]^3`:
       - Released at motor ports `M` (`inj_m = delta * d_m`) on READY ticks;
       - Advected into the interior ONLY along Role A's background 3D slow vortex `(vx, vy, vz)` +
         strictly stable reflecting 6-neighbor diffusion (`mu_diff_c < 1/6`) + decay `gamma_c`;
       - Calibrated per-node via running RMS (`c_rms`) -> `c_hat`, giving pure-local mid-layer credit.
  3. Default Option 2 Topology (`k_syn=16, max_lsyn=0.25, mod_steps=3`) + `meta4i_v3` 4-Island GA
     targeting Jerry's `ep3_a4` (3-episode Klein-4 pulse switching) and `mirror_a4`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import permutations
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t4_meta_ga  # noqa: E402
import t4_nvrtc_kernel as t4_cuda  # noqa: E402

from t1_slow_vortex import (  # noqa: E402
    ACTION_DIM,
    AGI_REPO_ROOT,
    FIXED_C_S,
    FIXED_GAMMA_P,
    FIXED_J_SAT,
    FIXED_V_SAT,
    MAC_CELLS,
    MAC_N,
    PORT_DIM,
    _get_box_spectral_tables,
    _pick_device,
    _sample_box_face,
    build_t1_stream,
    compute_box_flow_diagnostics,
    compute_late_metrics,
    mac_box_ns_step,
)
from t3_slow_vortex import _build_single_t3_geom  # noqa: E402

from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    VAL_DEV_SEEDS,
    dynamic_dev_seeds,
)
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
from experiments.genomic_agent.world import (  # noqa: E402
    DEV_WORLD_SEEDS,
    EVAL_WORLD_SEEDS,
    _check_world_seed_split,
)


# ---------------------------------------------------------------------------
# Constants, EP3 / Mirror-A4 Exact Permutations & 22D Genome
# ---------------------------------------------------------------------------

T4_DIM: int = 22
PHASE_CTX: int = 4

def _perm_parity(p: tuple[int, int, int, int]) -> int:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv % 2


_ALL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(permutations(range(4)))
DEV_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(p for p in _ALL_PERMS_4 if _perm_parity(p) == 0)
EVAL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(p for p in _ALL_PERMS_4 if _perm_parity(p) == 1)

KLEIN4_NONID: tuple[tuple[int, int, int, int], ...] = (
    (1, 0, 3, 2),
    (2, 3, 0, 1),
    (3, 2, 1, 0),
)

EP3_METRICS: tuple[str, ...] = (
    "mix_exam_acc",
    "ep0_mix_acc",
    "ep1_mix_acc",
    "ep2_mix_acc",
    "mix_exam_min_ep_acc",
    "ep_switch_acc",
)

T4_GENOME_NAMES: tuple[str, ...] = (
    # Block 0 — Fast Bipolar Neural Tissue (6D)
    "d_ticks_raw",
    "sigma_w0_raw",
    "a_act_raw",
    "lam_u_raw",
    "l_syn_raw",
    "temp_act_raw",
    # Block 1 — Trial-Scale EH Plasticity & Oja Stability (5D)
    "eta_w_raw",
    "lam_w_raw",
    "lam_e_trial_raw",
    "lam_ubar_raw",
    "lam_r_raw",
    # Block 2 — Role A Slow-Vortex Context Router (7D)
    "nu_raw",
    "mu_visc_raw",
    "mu_adv_raw",
    "c_f_raw",
    "c_v2u_raw",
    "alpha_read_raw",
    "beta_read_raw",
    # Block 3 — Role A Write-Lock + Role B Vascular Modulator (4D)
    "beta_write_raw",
    "gamma_c_raw",
    "mu_diff_c_raw",
    "beta_mod_raw",
)


def make_t4_init_center() -> torch.Tensor:
    """Balanced 22D initialization center for T4."""
    return torch.tensor(
        [
            # Block 0 (6D)
            -0.5,   # d_ticks ~ 10
            0.0,    # sigma_w0 = 1.20
            0.0,    # a_act = 1.00
            -1.1,   # lam_u ~ 0.25
            0.0,    # l_syn = 0.22
            0.0,    # temp_act = 0.25
            # Block 1 (5D)
            0.0,    # eta_w = 0.05
            0.0,    # lam_w = 0.01
            -0.6,   # lam_e_trial ~ 0.36
            -1.4,   # lam_ubar ~ 0.20
            -1.7,   # lam_r ~ 0.05
            # Block 2 (7D)
            -1.4,   # nu ~ 0.19
            0.0,    # mu_visc = 0.02
            0.5,    # mu_adv ~ 0.66
            2.0,    # c_f ~ 2.0
            0.5,    # c_v2u
            1.2,    # alpha_read
            0.0,    # beta_read = 3.0
            # Block 3 (4D)
            1.2,    # beta_write
            -1.0,   # gamma_c ~ 0.29
            0.0,    # mu_diff_c ~ 0.061
            2.0,    # beta_mod
        ],
        dtype=torch.float32,
    )


def decode_t4_genome(
    raw_g: torch.Tensor,
    *,
    max_d: int = 24,
    max_lsyn: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Decode raw unconstrained 22D vector into bounded T4 physical parameters."""
    if int(raw_g.shape[-1]) != T4_DIM:
        raise ValueError(f"Expected T4 genome dim={T4_DIM}, got {raw_g.shape[-1]}")
    g = raw_g.to(dtype=torch.float32)
    md = max(2, int(max_d))

    d_ticks = torch.round(2.0 + float(md - 2) * torch.sigmoid(g[..., 0])).to(torch.int64).clamp(2, md)
    sigma_w0 = 1.20 * torch.exp(g[..., 1].clamp(-3.5, 2.5))
    a_act = 1.00 * torch.exp(g[..., 2].clamp(-3.0, 2.5))
    lam_u = 0.005 + 0.985 * torch.sigmoid(g[..., 3])
    l_syn = 0.22 * torch.exp(g[..., 4].clamp(-2.5, 2.5))
    if max_lsyn > 0.0:
        l_syn = l_syn.clamp(max=float(max_lsyn))
    temp_act = 0.25 * torch.exp(g[..., 5].clamp(-4.5, 2.5))

    eta_w = 0.05 * torch.exp(g[..., 6].clamp(-4.5, 3.0))
    lam_w = 0.01 * torch.exp(g[..., 7].clamp(-5.0, 3.0))
    lam_e_trial = 0.02 + 0.97 * torch.sigmoid(g[..., 8])
    lam_ubar = 0.01 + 0.98 * torch.sigmoid(g[..., 9])
    lam_r = 0.005 + 0.295 * torch.sigmoid(g[..., 10])

    nu = 0.02 + 0.88 * torch.sigmoid(g[..., 11])
    mu_visc = 0.02 * torch.exp(g[..., 12].clamp(-4.0, 3.2))
    mu_adv = 0.40 * torch.exp(g[..., 13].clamp(-4.4, 2.52))
    c_f = 5.0 * torch.tanh(g[..., 14] / 2.5)
    c_v2u = 4.0 * torch.tanh(g[..., 15] / 2.5)
    alpha_read = 0.92 * torch.tanh(g[..., 16] / 2.5)
    beta_read = 6.0 * torch.sigmoid(g[..., 17])

    beta_write = 6.0 * torch.tanh(g[..., 18] / 2.5)
    gamma_c = 0.05 + 0.90 * torch.sigmoid(g[..., 19])
    # Strictly < 1/6 (0.1667) for unconditional explicit 6-neighbor diffusion stability
    mu_diff_c = 0.002 + 0.118 * torch.sigmoid(g[..., 20])
    beta_mod = 5.0 * torch.tanh(g[..., 21] / 2.5)

    return {
        "d_ticks": d_ticks,
        "sigma_w0": sigma_w0,
        "a_act": a_act,
        "lam_u": lam_u,
        "l_syn": l_syn,
        "temp_act": temp_act,
        "eta_w": eta_w,
        "lam_w": lam_w,
        "lam_e_trial": lam_e_trial,
        "lam_ubar": lam_ubar,
        "lam_r": lam_r,
        "nu": nu,
        "mu_visc": mu_visc,
        "mu_adv": mu_adv,
        "c_f": c_f,
        "c_v2u": c_v2u,
        "alpha_read": alpha_read,
        "beta_read": beta_read,
        "beta_write": beta_write,
        "gamma_c": gamma_c,
        "mu_diff_c": mu_diff_c,
        "beta_mod": beta_mod,
    }


def format_decoded_t4_genome(raw_g: torch.Tensor, *, max_d: int = 24, max_lsyn: float = 0.25) -> dict[str, Any]:
    dec = decode_t4_genome(raw_g.detach().cpu(), max_d=max_d, max_lsyn=max_lsyn)
    out: dict[str, Any] = {}
    for k, v in dec.items():
        val = v.item()
        out[k] = int(val) if k == "d_ticks" else round(float(val), 6)
    return out


# ---------------------------------------------------------------------------
# Self-Contained Batched Streams (`ep3_a4`, `mirror_a4`, `mirror_s_long`)
# ---------------------------------------------------------------------------

@dataclass
class T4Stream:
    """Bit-exact device-resident world stream matching `origin/main` V9 `ep3_a4` & V7 `mirror_a4`."""

    world_tag: str
    split: str
    unit_seeds: list[int]
    b_unit: int
    total_ticks: int
    era_len: int
    split_tick: int
    r_hit: float
    r_miss: float
    r_off: float
    obs_unit: torch.Tensor                  # (T, B_unit, 16)
    target_unit: torch.Tensor               # (T, B_unit)
    ready_unit: torch.Tensor                # (T, B_unit) bool
    phase_unit: torch.Tensor                # (T, B_unit) int64
    ep_tick_unit: torch.Tensor | None = None    # (T, B_unit) int8 for ep3_a4
    ep_switch_unit: torch.Tensor | None = None  # (T, B_unit) bool for ep3_a4


def _assert_disjoint_dev_seeds(seeds: list[int]) -> None:
    ev = set(EVAL_WORLD_SEEDS)
    for s in seeds:
        if int(s) in ev:
            raise ValueError(f"Seed {s} is inside EVAL_WORLD_SEEDS; forbidden for split='dev'")


def _sample_ep3_rules(world_seed: int, split: str) -> tuple[tuple[int, int, int, int], ...]:
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1031 + (53 if split == "dev" else 97))
    pool = DEV_PERMS_4 if split == "dev" else EVAL_PERMS_4
    r0 = pool[rng.randrange(len(pool))]
    k1, k2 = rng.sample(KLEIN4_NONID, 2)
    r1 = tuple(r0[k1[c]] for c in range(4))
    r2 = tuple(r0[k2[c]] for c in range(4))
    return (r0, r1, r2)


def _sample_joint4_era_rules(world_seed: int, split: str) -> tuple[tuple[int, int, int, int], ...]:
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1021 + (41 if split == "dev" else 89))
    pool = DEV_PERMS_4 if split == "dev" else EVAL_PERMS_4
    r0 = pool[rng.randrange(len(pool))]
    derange = [r for r in pool if all(r[c] != r0[c] for c in range(4))]
    r1 = derange[rng.randrange(len(derange))]
    return (r0, r1, r0)


def _build_ep3_a4_stream(seeds: list[int], *, split: str, era_len: int, device: torch.device) -> T4Stream:
    """Build exact `ThreeEpisodePulseJoint4World` (`ep3_a4`) stream on `device`."""
    b_unit = len(seeds)
    tot_t = 3 * int(era_len)
    sp_t = max(1, min(tot_t - 1, int(round(0.60 * tot_t))))
    d_choices = (1, 2)
    noise_std = 0.02
    bmin, bmax = 20, 40

    target_tbl = np.zeros((b_unit, 3, 4), dtype=np.int64)
    port_perm = np.zeros((b_unit, PORT_DIM), dtype=np.int64)
    inv_act = np.zeros((b_unit, ACTION_DIM), dtype=np.int64)
    max_steps = tot_t + 8

    c1_np = np.zeros((b_unit, max_steps), dtype=np.float32)
    c2_np = np.zeros((b_unit, max_steps), dtype=np.float32)
    del_np = np.zeros((b_unit, max_steps), dtype=np.int64)
    dist_np = np.zeros((b_unit, max_steps), dtype=np.float32)
    noise_np = np.zeros((b_unit, max_steps, PORT_DIM), dtype=np.float32)

    for bi, s in enumerate(seeds):
        er = _sample_ep3_rules(s, split)
        for ei, p4 in enumerate(er):
            for cid in range(4):
                target_tbl[bi, ei, cid] = int(p4[cid])

        g_lay = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 43)
        port_perm[bi] = torch.randperm(PORT_DIM, generator=g_lay).numpy()
        act_p = torch.randperm(ACTION_DIM, generator=g_lay)
        inv_act[bi] = torch.argsort(act_p).numpy()

        g_str = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 19)
        b1 = (torch.randint(0, 2, (max_steps,), generator=g_str) * 2 - 1).to(torch.float32).numpy()
        b2 = (torch.randint(0, 2, (max_steps,), generator=g_str) * 2 - 1).to(torch.float32).numpy()
        bd = (torch.randint(0, 2, (max_steps,), generator=g_str) * 2 - 1).to(torch.float32).numpy()
        c_idx = torch.randint(0, len(d_choices), (max_steps,), generator=g_str).tolist()
        c1_np[bi] = b1
        c2_np[bi] = b2
        dist_np[bi] = bd
        del_np[bi] = np.array([d_choices[i] for i in c_idx], dtype=np.int64)
        noise_np[bi] = (torch.randn((max_steps, PORT_DIM), generator=g_str) * noise_std).numpy()

    cue_np = np.zeros((tot_t, b_unit), dtype=np.float32)
    dist_sig_np = np.zeros((tot_t, b_unit), dtype=np.float32)
    rdy_sig_np = np.zeros((tot_t, b_unit), dtype=np.float32)
    ctx_np = np.zeros((tot_t, b_unit, 3), dtype=np.float32)
    tgt_np = np.empty((tot_t, b_unit), dtype=np.int64)
    ready_np = np.zeros((tot_t, b_unit), dtype=np.bool_)
    phase_np = np.empty((tot_t, b_unit), dtype=np.int64)
    ep_tick_np = np.empty((tot_t, b_unit), dtype=np.int8)
    ep_switch_np = np.zeros((tot_t, b_unit), dtype=np.bool_)
    max_tr = max_steps - 1

    for bi, s in enumerate(seeds):
        ep_rng = random.Random(int(s) * 9781 + (37 if split == "dev" else 71))
        init_order = [0, 1, 2]
        ep_rng.shuffle(init_order)
        blk_idx = 0
        cur_ep = init_order[0]
        block_rem = ep_rng.randint(bmin, bmax) - 1
        prev_block_ep = cur_ep
        prev_trial_ep: int | None = None

        phase = PHASE_CTX
        wait_rem = 0
        tr = 0
        c1 = float(c1_np[bi, 0])
        c2 = float(c2_np[bi, 0])

        for k in range(tot_t):
            if phase == PHASE_CTX:
                ctx_np[k, bi, cur_ep] = 1.0
            elif phase == PHASE_CUE1:
                cue_np[k, bi] = c1
            elif phase == PHASE_DIST:
                dist_sig_np[k, bi] = float(dist_np[bi, k])
            elif phase == PHASE_CUE2:
                cue_np[k, bi] = c2
            else:
                rdy_sig_np[k, bi] = 1.0
                ready_np[k, bi] = True
                if k >= sp_t and prev_trial_ep is not None and cur_ep != prev_trial_ep:
                    ep_switch_np[k, bi] = True

            phase_np[k, bi] = phase
            ep_tick_np[k, bi] = cur_ep
            cls_id = (2 if c1 > 0.0 else 0) + (1 if c2 > 0.0 else 0)
            tgt_np[k, bi] = int(inv_act[bi, int(target_tbl[bi, cur_ep, cls_id])])

            if phase == PHASE_CTX:
                phase = PHASE_CUE1
            elif phase == PHASE_CUE1:
                wait_rem = int(del_np[bi, min(tr, max_tr)])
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
                prev_trial_ep = cur_ep
                tr += 1
                nt = min(tr, max_tr)
                c1 = float(c1_np[bi, nt])
                c2 = float(c2_np[bi, nt])
                phase = PHASE_CTX
                wait_rem = 0
                if (k + 1) < sp_t:
                    if block_rem <= 0:
                        blk_idx += 1
                        if blk_idx < 3:
                            cur_ep = init_order[blk_idx]
                        else:
                            cands_e = [e for e in (0, 1, 2) if e != prev_block_ep]
                            cur_ep = cands_e[ep_rng.randrange(len(cands_e))]
                        prev_block_ep = cur_ep
                        block_rem = ep_rng.randint(bmin, bmax) - 1
                    else:
                        block_rem -= 1
                else:
                    cur_ep = ep_rng.randrange(3)

    canon = torch.from_numpy(noise_np[:, :tot_t, :]).permute(1, 0, 2).clone()
    cue_t = torch.from_numpy(cue_np)
    dist_t = torch.from_numpy(dist_sig_np)
    rdy_t = torch.from_numpy(rdy_sig_np)
    ctx_t = torch.from_numpy(ctx_np)
    canon[:, :, 0].add_(cue_t)
    canon[:, :, 1].sub_(cue_t)
    canon[:, :, 2].add_(dist_t)
    canon[:, :, 3].sub_(dist_t)
    canon[:, :, 4].add_(rdy_t)
    canon[:, :, 5].sub_(rdy_t)
    canon[:, :, 6].add_(ctx_t[:, :, 0])
    canon[:, :, 7].sub_(ctx_t[:, :, 0])
    canon[:, :, 8].add_(ctx_t[:, :, 1])
    canon[:, :, 9].sub_(ctx_t[:, :, 1])
    canon[:, :, 10].add_(ctx_t[:, :, 2])
    canon[:, :, 11].sub_(ctx_t[:, :, 2])

    pp_t = torch.from_numpy(port_perm)[None, :, :].expand(tot_t, b_unit, PORT_DIM)
    obs_u = torch.gather(canon, 2, pp_t).to(device=device).contiguous()
    return T4Stream(
        world_tag="ep3_a4",
        split=split,
        unit_seeds=list(seeds),
        b_unit=b_unit,
        total_ticks=tot_t,
        era_len=int(era_len),
        split_tick=sp_t,
        r_hit=1.0,
        r_miss=-1.0,
        r_off=0.0,
        obs_unit=obs_u,
        target_unit=torch.from_numpy(tgt_np).to(device=device).contiguous(),
        ready_unit=torch.from_numpy(ready_np).to(device=device).contiguous(),
        phase_unit=torch.from_numpy(phase_np).to(device=device).contiguous(),
        ep_tick_unit=torch.from_numpy(ep_tick_np).to(device=device).contiguous(),
        ep_switch_unit=torch.from_numpy(ep_switch_np).to(device=device).contiguous(),
    )


def _build_mirror_a4_stream(seeds: list[int], *, split: str, era_len: int, device: torch.device) -> T4Stream:
    """Build exact `BalancedTemporalJoint4World` (`mirror_a4`) stream on `device`."""
    b_unit = len(seeds)
    e_l = int(era_len)
    tot_t = 3 * e_l
    b1, b2 = e_l, 2 * e_l
    d_choices = (1, 2)
    noise_std = 0.02
    max_steps = tot_t + 8

    obs_u = torch.empty((tot_t, b_unit, PORT_DIM), dtype=torch.float32)
    tgt_u = torch.empty((tot_t, b_unit), dtype=torch.long)
    rdy_u = torch.empty((tot_t, b_unit), dtype=torch.bool)
    phase_u = torch.empty((tot_t, b_unit), dtype=torch.long)

    for bi, s in enumerate(seeds):
        era_rules = _sample_joint4_era_rules(s, split)
        g_lay = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 43)
        p_perm = torch.randperm(PORT_DIM, generator=g_lay)
        a_perm = torch.randperm(ACTION_DIM, generator=g_lay)
        inv_act = torch.argsort(a_perm)

        g_str = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 19)
        c1_s = (torch.randint(0, 2, (max_steps,), generator=g_str) * 2 - 1).to(torch.float32)
        c2_s = (torch.randint(0, 2, (max_steps,), generator=g_str) * 2 - 1).to(torch.float32)
        dist_s = (torch.randint(0, 2, (max_steps,), generator=g_str) * 2 - 1).to(torch.float32)
        c_idx = torch.randint(0, len(d_choices), (max_steps,), generator=g_str).tolist()
        del_s = [d_choices[i] for i in c_idx]
        noise_s = torch.randn((max_steps, PORT_DIM), generator=g_str) * noise_std

        phase = PHASE_CUE1
        wait_rem = 0
        tr = 0
        c1 = float(c1_s[0].item())
        c2 = float(c2_s[0].item())

        for k in range(tot_t):
            era = 0 if k < b1 else (1 if k < b2 else 2)
            canon = torch.zeros((PORT_DIM,), dtype=torch.float32)
            if phase == PHASE_CUE1:
                canon[0] = c1
                canon[1] = -c1
            elif phase == PHASE_DIST:
                d_val = float(dist_s[k].item())
                canon[2] = d_val
                canon[3] = -d_val
            elif phase == PHASE_CUE2:
                canon[0] = c2
                canon[1] = -c2
            else:
                canon[4] = 1.0
                canon[5] = -1.0
            canon = canon + noise_s[k]
            obs_u[k, bi] = canon.index_select(0, p_perm)

            is_rdy = (phase == PHASE_READY)
            cls_id = (2 if c1 > 0.0 else 0) + (1 if c2 > 0.0 else 0)
            tgt_u[k, bi] = int(inv_act[int(era_rules[era][cls_id])].item())
            rdy_u[k, bi] = is_rdy
            phase_u[k, bi] = phase

            if phase == PHASE_CUE1:
                wait_rem = int(del_s[min(tr, max_steps - 1)])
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
                nt = min(tr, max_steps - 1)
                c1 = float(c1_s[nt].item())
                c2 = float(c2_s[nt].item())
                phase = PHASE_CUE1
                wait_rem = 0

    return T4Stream(
        world_tag="mirror_a4",
        split=split,
        unit_seeds=list(seeds),
        b_unit=b_unit,
        total_ticks=tot_t,
        era_len=e_l,
        split_tick=b1,
        r_hit=1.0,
        r_miss=-1.0,
        r_off=0.0,
        obs_unit=obs_u.to(device=device).contiguous(),
        target_unit=tgt_u.to(device=device).contiguous(),
        ready_unit=rdy_u.to(device=device).contiguous(),
        phase_unit=phase_u.to(device=device).contiguous(),
    )


def build_t4_stream(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str = "dev",
    era_len: int = 1200,
    device: torch.device,
) -> T4Stream:
    """Build deterministic device-resident T4 stream for `ep3_a4`, `mirror_a4`, or `mirror_s_long`."""
    seeds_l = [int(s) for s in world_seeds]
    if not seeds_l:
        raise ValueError("world_seeds must be non-empty")
    if split not in ("dev", "eval"):
        raise ValueError(f"Unsupported split={split!r}")
    if split == "dev":
        _assert_disjoint_dev_seeds(seeds_l)

    wt = str(world_tag).strip()
    if wt == "ep3_a4":
        return _build_ep3_a4_stream(seeds_l, split=split, era_len=int(era_len), device=device)
    if wt == "mirror_a4":
        return _build_mirror_a4_stream(seeds_l, split=split, era_len=int(era_len), device=device)
    if wt in ("mirror_s_long", "mirror_a"):
        st1 = build_t1_stream(wt, seeds_l, split=split, era_len=int(era_len), device=device)
        ph = st1.phase_unit if st1.phase_unit is not None else torch.zeros_like(st1.target_unit)
        return T4Stream(
            world_tag=wt,
            split=split,
            unit_seeds=list(st1.unit_seeds),
            b_unit=st1.b_unit,
            total_ticks=st1.total_ticks,
            era_len=st1.era_len,
            split_tick=int(era_len),
            r_hit=st1.r_hit,
            r_miss=st1.r_miss,
            r_off=st1.r_off,
            obs_unit=st1.obs_unit,
            target_unit=st1.target_unit,
            ready_unit=st1.ready_unit,
            phase_unit=ph,
        )
    raise ValueError(f"Unsupported world_tag={world_tag!r}; expected 'ep3_a4', 'mirror_a4', 'mirror_s_long', or 'mirror_a'")


def compute_ep3_metrics(
    rec_cm: torch.Tensor,
    rec_ht: torch.Tensor,
    rec_rew: torch.Tensor,
    stream: T4Stream,
) -> dict[str, torch.Tensor]:
    """Compute per-organism metrics for `ep3_a4` (and standard worlds via `compute_late_metrics`)."""
    if stream.world_tag != "ep3_a4":
        return compute_late_metrics(rec_cm, rec_ht, rec_rew, era_len=stream.era_len)

    t_tot, b_size = rec_cm.shape
    sp_t = min(t_tot - 1, int(stream.split_tick))
    cm_np = rec_cm.detach().cpu().numpy().astype(bool)
    ht_np = rec_ht.detach().cpu().numpy().astype(bool)
    rew_np = rec_rew.detach().cpu().numpy().astype(np.float32)
    assert stream.ep_tick_unit is not None and stream.ep_switch_unit is not None
    ep_np = stream.ep_tick_unit.detach().cpu().numpy()
    sw_np = stream.ep_switch_unit.detach().cpu().numpy().astype(bool)
    b_unit = int(stream.b_unit)

    mix_acc = np.zeros((b_size,), dtype=np.float32)
    ep_acc = np.zeros((3, b_size), dtype=np.float32)
    min_ep = np.zeros((b_size,), dtype=np.float32)
    sw_acc = np.zeros((b_size,), dtype=np.float32)
    commit_acc = np.zeros((b_size,), dtype=np.float32)
    ret_all = np.zeros((b_size,), dtype=np.float32)

    for b in range(b_size):
        wi = b % b_unit
        cm_b = cm_np[:, b]
        ht_b = ht_np[:, b]
        commit_acc[b] = float(ht_b[cm_b].mean()) if int(cm_b.sum()) > 0 else 0.0
        ret_all[b] = float(rew_np[:, b].mean())

        cm_m = cm_np[sp_t:t_tot, b]
        ht_m = ht_np[sp_t:t_tot, b]
        mix_acc[b] = float(ht_m[cm_m].mean()) if int(cm_m.sum()) > 0 else 0.0

        ep_m = ep_np[sp_t:t_tot, wi]
        ea: list[float] = []
        for eid in range(3):
            msk = cm_m & (ep_m == eid)
            v = float(ht_m[msk].mean()) if int(msk.sum()) > 0 else 0.0
            ep_acc[eid, b] = v
            ea.append(v)
        min_ep[b] = float(min(ea))

        sw_m = cm_m & sw_np[sp_t:t_tot, wi]
        sw_acc[b] = float(ht_m[sw_m].mean()) if int(sw_m.sum()) > 0 else 0.0

    dev = rec_cm.device
    return {
        "mix_exam_acc": torch.from_numpy(mix_acc).to(dev),
        "ep0_mix_acc": torch.from_numpy(ep_acc[0]).to(dev),
        "ep1_mix_acc": torch.from_numpy(ep_acc[1]).to(dev),
        "ep2_mix_acc": torch.from_numpy(ep_acc[2]).to(dev),
        "mix_exam_min_ep_acc": torch.from_numpy(min_ep).to(dev),
        "ep_switch_acc": torch.from_numpy(sw_acc).to(dev),
        "commit_acc": torch.from_numpy(commit_acc).to(dev),
        "overall_return": torch.from_numpy(ret_all).to(dev),
    }


# ---------------------------------------------------------------------------
# Role B Vascular Modulator Step: Closed-Box Advection + Neumann Diffusion
# ---------------------------------------------------------------------------

_CELL_COORD_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_cell_coords_3d(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    if key not in _CELL_COORD_CACHE:
        g = (torch.arange(MAC_N, dtype=torch.float32, device=device) + 0.5) * 0.125
        xc = g[:, None, None].expand(MAC_N, MAC_N, MAC_N).contiguous()
        yc = g[None, :, None].expand(MAC_N, MAC_N, MAC_N).contiguous()
        zc = g[None, None, :].expand(MAC_N, MAC_N, MAC_N).contiguous()
        _CELL_COORD_CACHE[key] = (xc, yc, zc)
    return _CELL_COORD_CACHE[key]


def _sample_box_cell(
    field: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Cell-centered trilinear interpolation on `[0, 1]^3` `8x8x8` grid (no wall zeroing)."""
    b = int(field.shape[0])
    b_idx = torch.arange(b, device=field.device)[:, None]

    def _c(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 8.0 - 0.5, 0.0, 7.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 6)
        return i0, i0 + 1, s - i0.to(torch.float32)

    i0, i1, tx = _c(x)
    j0, j1, ty = _c(y)
    k0, k1, tz = _c(z)

    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * field[b_idx, i0, j0, k0] + tz * field[b_idx, i0, j0, k1]
    v01 = wz0 * field[b_idx, i0, j1, k0] + tz * field[b_idx, i0, j1, k1]
    v10 = wz0 * field[b_idx, i1, j0, k0] + tz * field[b_idx, i1, j0, k1]
    v11 = wz0 * field[b_idx, i1, j1, k0] + tz * field[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def mac_box_modulator_step(
    *,
    c_grid: torch.Tensor,
    bg_vx: torch.Tensor,
    bg_vy: torch.Tensor,
    bg_vz: torch.Tensor,
    inj_grid: torch.Tensor | None,
    gamma_step: torch.Tensor | float,
    mu_diff_c: torch.Tensor,
    mu_adv: torch.Tensor,
    advect: bool = True,
) -> torch.Tensor:
    """Advance Neumann closed-box 8x8x8 vascular neuromodulator concentration field.

    Strictly conservative under reflecting walls (`replicate` padding) when `gamma_step=0` and
    `inj_grid=None`, with discrete maximum principle guaranteed by `mu_diff_c < 1/6`.
    """
    dev = c_grid.device
    b = int(c_grid.shape[0])
    if advect:
        xc_3d, yc_3d, zc_3d = _get_cell_coords_3d(dev)
        bg_vx_pad = torch.cat([bg_vx, torch.zeros((b, 1, 8, 8), dtype=bg_vx.dtype, device=dev)], dim=1)
        bg_vy_pad = torch.cat([bg_vy, torch.zeros((b, 8, 1, 8), dtype=bg_vy.dtype, device=dev)], dim=2)
        bg_vz_pad = torch.cat([bg_vz, torch.zeros((b, 8, 8, 1), dtype=bg_vz.dtype, device=dev)], dim=3)
        uc_x = 0.5 * (bg_vx_pad[:, :-1, :, :] + bg_vx_pad[:, 1:, :, :])
        uc_y = 0.5 * (bg_vy_pad[:, :, :-1, :] + bg_vy_pad[:, :, 1:, :])
        uc_z = 0.5 * (bg_vz_pad[:, :, :, :-1] + bg_vz_pad[:, :, :, 1:])

        ma = mu_adv[:, None, None, None]
        xs = torch.clamp(xc_3d[None] - ma * uc_x, 0.0625, 0.9375).reshape(b, MAC_CELLS)
        ys = torch.clamp(yc_3d[None] - ma * uc_y, 0.0625, 0.9375).reshape(b, MAC_CELLS)
        zs = torch.clamp(zc_3d[None] - ma * uc_z, 0.0625, 0.9375).reshape(b, MAC_CELLS)
        c_adv = _sample_box_cell(c_grid, xs, ys, zs).reshape(b, MAC_N, MAC_N, MAC_N)
    else:
        c_adv = c_grid

    c_pad = F.pad(c_adv, (1, 1, 1, 1, 1, 1), mode="replicate")
    lap = (
        c_pad[:, :-2, 1:-1, 1:-1]
        + c_pad[:, 2:, 1:-1, 1:-1]
        + c_pad[:, 1:-1, :-2, 1:-1]
        + c_pad[:, 1:-1, 2:, 1:-1]
        + c_pad[:, 1:-1, 1:-1, :-2]
        + c_pad[:, 1:-1, 1:-1, 2:]
        - 6.0 * c_adv
    )
    c_diff = c_adv + mu_diff_c[:, None, None, None] * lap
    if isinstance(gamma_step, torch.Tensor):
        om_g = 1.0 - gamma_step[:, None, None, None]
    else:
        om_g = 1.0 - float(gamma_step)
    c_next = om_g * c_diff
    if inj_grid is not None:
        c_next = c_next + inj_grid
    return c_next


# ---------------------------------------------------------------------------
# Tissue Initialization & Dual-Permutation
# ---------------------------------------------------------------------------

def init_t4_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    n_mid: int = 192,
    k_syn: int = 16,
    max_d: int = 24,
    max_lsyn: float = 0.25,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Initialize batched Euclidean closed-box geometry and zero-dark initial T4 state."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"birth_seeds len ({len(birth_seeds)}) != batch ({b_size})")

    n_tis = int(n_mid) + ACTION_DIM
    dec = decode_t4_genome(raw_genomes.to(device=device, dtype=torch.float32), max_d=max_d, max_lsyn=max_lsyn)

    uniq_map: dict[int, int] = {}
    uniq_entries: list[tuple[Any, ...]] = []
    seed_idx_list: list[int] = []
    for sk_raw in birth_seeds:
        sk = int(sk_raw)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_entries)
            uniq_entries.append(_build_single_t3_geom(int(n_mid), int(k_syn), sk))
        seed_idx_list.append(uniq_map[sk])

    pos_tis_u = torch.stack([e[0] for e in uniq_entries], dim=0).to(device=device)
    zw_u = torch.stack([e[1] for e in uniq_entries], dim=0).to(device=device)
    syn_nb_u = torch.stack([e[2] for e in uniq_entries], dim=0).to(device=device)
    syn_d2_u = torch.stack([e[3] for e in uniq_entries], dim=0).to(device=device)
    u_ji_u = torch.stack([e[4] for e in uniq_entries], dim=0).to(device=device)
    p2g_idx_u = torch.stack([e[5] for e in uniq_entries], dim=0).to(device=device)
    p2g_w_u = torch.stack([e[6] for e in uniq_entries], dim=0).to(device=device)
    sc_u = [int(e[7]) for e in uniq_entries]

    seed_idx_t = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    pos_tis = pos_tis_u[seed_idx_t].contiguous()
    zw = zw_u[seed_idx_t].contiguous()
    syn_nb = syn_nb_u[seed_idx_t].contiguous()
    syn_d2 = syn_d2_u[seed_idx_t].contiguous()
    u_ji = u_ji_u[seed_idx_t].contiguous()
    p2g_idx = p2g_idx_u[seed_idx_t].contiguous()
    p2g_w = p2g_w_u[seed_idx_t].contiguous()
    s_to_m_shortcuts = sum(sc_u[idx] for idx in seed_idx_list)

    l_syn2 = (2.0 * (dec["l_syn"] ** 2))[:, None, None]
    raw_k = torch.exp(-syn_d2 / l_syn2.clamp_min(1e-12))
    inv_z = 1.0 / torch.sqrt((raw_k * raw_k).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    k_syn_hat = (raw_k * inv_z).contiguous()
    W = dec["sigma_w0"][:, None, None] * zw

    state: dict[str, torch.Tensor] = {
        "W": W,
        "e_mat": torch.zeros((b_size, n_tis, int(k_syn)), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "u_bar": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "v_rms": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "c_rms": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel": torch.zeros((b_size, n_tis, 3), dtype=torch.float32, device=device),
        "c_node": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_c": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    geom: dict[str, Any] = {
        "n_mid": int(n_mid),
        "k_syn": int(k_syn),
        "n_tis": n_tis,
        "pos_tis": pos_tis,
        "syn_nb": syn_nb,
        "syn_nb_flat": syn_nb.reshape(b_size, -1).contiguous(),
        "u_ji": u_ji,
        "k_syn_hat": k_syn_hat,
        "p2g_idx": p2g_idx,
        "p2g_w": p2g_w,
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "_geom_id_b": seed_idx_t.to(torch.int32).contiguous(),
        "_pos_tis_u": pos_tis_u,
        "_syn_nb_u": syn_nb_u,
        "_u_ji_u": u_ji_u,
        "_t4_geom_dedup_valid": True,
    }
    for k, v in dec.items():
        geom[k] = v
    return state, geom


def permute_t4_state_and_geom(
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    perm_mid: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Permute mid-neuron indices across T4 state and geometry for exact equivariance tests."""
    dev = state["W"].device
    n_mid = int(geom["n_mid"])
    p_mid = perm_mid.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([p_mid, n_mid + torch.arange(ACTION_DIM, device=dev, dtype=torch.long)], dim=0)
    inv_tis = torch.argsort(tis_perm)
    src_remap = torch.cat([torch.arange(PORT_DIM, device=dev, dtype=torch.long), PORT_DIM + inv_tis], dim=0)

    new_state = {
        "W": state["W"][:, tis_perm, :].clone(),
        "e_mat": state["e_mat"][:, tis_perm, :].clone(),
        "u": state["u"][:, tis_perm].clone(),
        "h": state["h"][:, tis_perm].clone(),
        "u_bar": state["u_bar"][:, tis_perm].clone(),
        "v_rms": state["v_rms"][:, tis_perm].clone(),
        "c_rms": state["c_rms"][:, tis_perm].clone(),
        "vel": state["vel"][:, tis_perm, :].clone(),
        "c_node": state["c_node"][:, tis_perm].clone(),
        "grid_p": state["grid_p"].clone(),
        "grid_vx": state["grid_vx"].clone(),
        "grid_vy": state["grid_vy"].clone(),
        "grid_vz": state["grid_vz"].clone(),
        "grid_c": state["grid_c"].clone(),
        "r_bar": state["r_bar"].clone(),
    }
    new_geom = dict(geom)
    new_geom["pos_tis"] = geom["pos_tis"][:, tis_perm, :].clone()
    new_syn_nb = src_remap[geom["syn_nb"][:, tis_perm, :]].contiguous()
    new_geom["syn_nb"] = new_syn_nb
    new_geom["syn_nb_flat"] = new_syn_nb.reshape(int(state["W"].shape[0]), -1).contiguous()
    new_geom["u_ji"] = geom["u_ji"][:, tis_perm, :, :].clone()
    new_geom["k_syn_hat"] = geom["k_syn_hat"][:, tis_perm, :].clone()
    new_geom["p2g_idx"] = geom["p2g_idx"][:, tis_perm, :].clone()
    new_geom["p2g_w"] = geom["p2g_w"][:, tis_perm, :].clone()
    new_geom["_t4_geom_dedup_valid"] = False
    new_geom.pop("_nvrtc_packed", None)
    return new_state, new_geom


def resolve_t4_backend(
    backend: str,
    *,
    device: torch.device,
    n_mid: int,
    k_syn: int,
) -> str:
    """Resolve active execution backend (`cuda` NVRTC kernel vs `pytorch` reference)."""
    req = str(backend).strip().lower()
    if req not in ("auto", "cuda", "pytorch"):
        raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'cuda', or 'pytorch'")
    if req == "pytorch":
        return "pytorch"
    if req == "cuda":
        if device.type != "cuda":
            raise RuntimeError(f"backend='cuda' requested, but device is {device}")
        return "cuda"
    if device.type == "cuda" and int(k_syn) in (8, 16, 32) and int(n_mid) <= 256:
        try:
            t4_cuda._t4_layout_candidates(int(n_mid), int(k_syn))
            return "cuda"
        except ValueError:
            return "pytorch"
    return "pytorch"


# ---------------------------------------------------------------------------
# Dual-Role T4 Rollout (PyTorch Reference + Surgical Causal Ablations)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_t4_rollout(
    *,
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    stream: T4Stream,
    k_start: int = 0,
    k_end: int | None = None,
    input_mode: str = "clamped",
    plastic: bool = True,
    frozen_fluid: bool = False,
    no_read_gate: bool = False,
    no_write_gate: bool = False,
    no_fwd_flow: bool = False,
    no_modulator: bool = False,
    no_advect_c: bool = False,
    zero_force: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    omit_sensory: bool = False,
    use_gumbel: bool = True,
    gumbel_seed: int = 12345,
    paired_halves: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    fluid_substeps: int = 1,
    mod_steps: int = 3,
    mid_glob_weight: float = 0.0,
    record_traces: bool = False,
    backend: str = "auto",
    gpu_profile: str = "auto",
    step_callback: Any = None,
) -> dict[str, Any]:
    """Run T4 vascular-router closed-box rollout with surgical causal ablation switches."""
    im_norm = str(input_mode).strip().lower()
    if im_norm not in ("clamped", "pulse"):
        raise ValueError(f"Unsupported input_mode={input_mode!r}; expected 'clamped' or 'pulse'")

    dev = state["W"].device
    b_size = int(state["W"].shape[0])
    n_mid = int(geom["n_mid"])
    n_tis = int(geom["n_tis"])
    k_syn = int(geom["k_syn"])
    t_end = int(stream.total_ticks if k_end is None else k_end)

    active_backend = "pytorch" if step_callback is not None else resolve_t4_backend(backend, device=dev, n_mid=n_mid, k_syn=k_syn)
    if active_backend == "cuda":
        return t4_cuda.run_t4_rollout_cuda(
            state=state,
            geom=geom,
            stream=stream,
            k_start=k_start,
            k_end=k_end,
            input_mode=im_norm,
            plastic=plastic,
            frozen_fluid=frozen_fluid,
            no_read_gate=no_read_gate,
            no_write_gate=no_write_gate,
            no_fwd_flow=no_fwd_flow,
            no_modulator=no_modulator,
            no_advect_c=no_advect_c,
            zero_force=zero_force,
            omit_ctx=omit_ctx,
            omit_cue1=omit_cue1,
            omit_sensory=omit_sensory,
            use_gumbel=use_gumbel,
            gumbel_seed=gumbel_seed,
            paired_halves=paired_halves,
            shuffled_rewards=shuffled_rewards,
            fluid_substeps=fluid_substeps,
            mod_steps=mod_steps,
            mid_glob_weight=mid_glob_weight,
            record_traces=record_traces,
            gpu_profile=gpu_profile,
        )

    if dev.type == "cuda":
        t4_cuda.enforce_pure_fp32()

    if paired_halves and b_size % 2 != 0:
        raise ValueError(f"paired_halves=True requires even batch size, got {b_size}")

    W = state["W"].clone()
    e_mat = state["e_mat"].clone()
    u = state["u"].clone()
    h = state["h"].clone()
    u_bar = state["u_bar"].clone()
    v_rms = state["v_rms"].clone()
    c_rms = state["c_rms"].clone()
    vel = state["vel"].clone()
    c_node = state["c_node"].clone()
    grid_p = state["grid_p"].clone()
    grid_vx = state["grid_vx"].clone()
    grid_vy = state["grid_vy"].clone()
    grid_vz = state["grid_vz"].clone()
    grid_c = state["grid_c"].clone()
    r_bar = state["r_bar"].clone()

    syn_nb_flat = geom["syn_nb_flat"]
    u_ji = geom["u_ji"]
    k_syn_hat = geom["k_syn_hat"]
    p2g_idx = geom["p2g_idx"]
    p2g_w = geom["p2g_w"]
    flat_p2g_idx = p2g_idx.reshape(b_size, -1)
    flat_p2g_m = p2g_idx[:, n_mid:, :].reshape(b_size, -1)
    p2g_w_m = p2g_w[:, n_mid:, :]

    px_t, py_t, pz_t = geom["pos_tis"][..., 0], geom["pos_tis"][..., 1], geom["pos_tis"][..., 2]
    px_c = torch.clamp(px_t, 0.0625, 0.9375)
    py_c = torch.clamp(py_t, 0.0625, 0.9375)
    pz_c = torch.clamp(pz_t, 0.0625, 0.9375)

    a_act = geom["a_act"][:, None]
    lam_u = geom["lam_u"][:, None]
    temp_act = geom["temp_act"][:, None]
    eta_w = geom["eta_w"][:, None, None]
    lam_w = geom["lam_w"][:, None, None]
    lam_e_trial = geom["lam_e_trial"][:, None, None]
    lam_ubar = geom["lam_ubar"][:, None]
    lam_r = geom["lam_r"]
    nu = geom["nu"]
    mu_visc = geom["mu_visc"]
    mu_adv = geom["mu_adv"]
    c_f = geom["c_f"][:, None]
    c_v2u = geom["c_v2u"][:, None]
    alpha_read = geom["alpha_read"][:, None, None]
    beta_read = geom["beta_read"][:, None, None]
    beta_write = geom["beta_write"][:, None, None]
    gamma_c = geom["gamma_c"]
    mu_diff_c = geom["mu_diff_c"]
    beta_mod = geom["beta_mod"]

    d_ticks = geom["d_ticks"].reshape(b_size)
    max_d = int(d_ticks.max().item())
    inv_dticks = 1.0 / d_ticks.to(torch.float32)[:, None, None]
    b_world = torch.arange(b_size, device=dev) % int(stream.b_unit)

    src = torch.empty((b_size, PORT_DIM + n_tis), dtype=torch.float32, device=dev)
    ones_motor = torch.ones((b_size, ACTION_DIM), dtype=torch.float32, device=dev)
    zero_fc_grid = torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=dev)
    zero_fc_flat = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
    g_act = torch.Generator(device=dev).manual_seed(int(gumbel_seed)) if use_gumbel else None

    r_hit_t = torch.tensor(float(stream.r_hit), dtype=torch.float32, device=dev)
    r_miss_t = torch.tensor(float(stream.r_miss), dtype=torch.float32, device=dev)
    r_off_t = torch.tensor(float(stream.r_off), dtype=torch.float32, device=dev)

    rdy_any_k = stream.ready_unit.any(dim=1).cpu().tolist()
    f_acc = torch.empty((b_size, n_tis, 3), dtype=torch.float32, device=dev)
    c_acc = torch.empty((b_size, n_tis, k_syn), dtype=torch.float32, device=dev)

    n_k = t_end - int(k_start)
    rec_rew = torch.empty((n_k, b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((n_k, b_size), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.empty((n_k, b_size), dtype=torch.bool, device=dev) if record_traces else None

    r_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    rdy_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    c_rms_acc = torch.zeros((), dtype=torch.float32, device=dev)
    c_rms_cnt = 0
    g_read_std_acc = torch.zeros((), dtype=torch.float32, device=dev)
    g_write_std_acc = torch.zeros((), dtype=torch.float32, device=dev)

    vsat2 = FIXED_V_SAT * FIXED_V_SAT
    jsat2 = FIXED_J_SAT * FIXED_J_SAT
    substeps = max(1, int(fluid_substeps))
    k_mod = max(1, int(mod_steps))
    mg_w = float(mid_glob_weight)

    need_fwd_force = (not frozen_fluid) and (not zero_force)
    allow_read_gate = (not frozen_fluid) and (not no_read_gate)
    allow_write_gate = (not frozen_fluid) and (not no_write_gate)
    allow_fwd_flow = (not frozen_fluid) and (not no_fwd_flow)
    allow_modulator = (not frozen_fluid) and (not no_modulator)

    obs_eff = stream.obs_unit
    if (not omit_sensory) and omit_ctx and stream.phase_unit is not None:
        obs_eff = torch.where((stream.phase_unit == PHASE_CTX)[..., None], torch.zeros_like(obs_eff), obs_eff)
    if (not omit_sensory) and omit_cue1 and stream.phase_unit is not None:
        obs_eff = torch.where((stream.phase_unit == PHASE_CUE1)[..., None], torch.zeros_like(obs_eff), obs_eff)

    for idx_k, k in enumerate(range(int(k_start), t_end)):
        is_rdy_tick = bool(rdy_any_k[k])

        if omit_sensory:
            src[:, :PORT_DIM].zero_()
        else:
            src[:, :PORT_DIM] = obs_eff[k, b_world]
        src[:, PORT_DIM:] = h

        # 1. Role A directional alignment s_ik -> read routing + write lock + additive readout
        v_n2 = (vel * vel).sum(dim=-1, keepdim=True)
        v_hat = vel * torch.rsqrt(v_n2 + vsat2)
        s_ik = (v_hat[:, :, None, :] * u_ji).sum(dim=-1)

        if allow_read_gate:
            g_read = 1.0 + alpha_read * torch.tanh(beta_read * s_ik)
        else:
            g_read = torch.ones((b_size, n_tis, k_syn), dtype=torch.float32, device=dev)

        if allow_write_gate:
            g_write = 2.0 * torch.sigmoid(beta_write * s_ik)
        else:
            g_write = torch.ones((b_size, n_tis, k_syn), dtype=torch.float32, device=dev)

        g_read_std_acc = g_read_std_acc + g_read.std()
        g_write_std_acc = g_write_std_acc + g_write.std()

        W_eff = (k_syn_hat * g_read * W).contiguous()
        if allow_fwd_flow:
            m_vec = (W_eff[..., None] * u_ji).sum(dim=2)
            m_hat = m_vec * torch.rsqrt((m_vec * m_vec).sum(dim=-1, keepdim=True) + jsat2)
            u_flow = c_v2u * (v_hat * m_hat).sum(dim=-1)
        else:
            u_flow = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)

        e_mat = (1.0 - lam_e_trial) * e_mat
        f_acc.zero_()
        c_acc.zero_()

        # 2. Fast bipolar neural settling loop
        for d in range(max_d):
            if im_norm == "pulse" and d > 0:
                src[:, :PORT_DIM].zero_()
            active = (d < d_ticks)
            x_nb = torch.gather(src, 1, syn_nb_flat).reshape(b_size, n_tis, k_syn)
            wke = W_eff * x_nb
            z = wke.sum(dim=-1) + u_flow
            u_cand = (1.0 - lam_u) * u + lam_u * z
            h_cand = torch.tanh(a_act * u_cand)

            act_2d = active[:, None]
            u = torch.where(act_2d, u_cand, u)
            h = torch.where(act_2d, h_cand, h)
            src[:, PORT_DIM:] = h

            if need_fwd_force:
                j_vec = (wke[..., None] * u_ji).sum(dim=2)
                j_hat = j_vec * torch.rsqrt((j_vec * j_vec).sum(dim=-1, keepdim=True) + jsat2)
                f_step = (c_f * h)[..., None] * j_hat
                f_acc = f_acc + torch.where(active[:, None, None], f_step, 0.0)

            if plastic:
                psi_mid = torch.tanh(a_act * (u_cand[:, :n_mid] - u_bar[:, :n_mid]))
                c_mid = psi_mid[:, :, None] * x_nb[:, :n_mid, :]
                c_m = x_nb[:, n_mid:, :]
                c_step = torch.cat([c_mid, c_m], dim=1)
                c_acc = c_acc + torch.where(active[:, None, None], c_step, 0.0)

        u_bar = (1.0 - lam_ubar) * u_bar + lam_ubar * u
        if plastic:
            e_mat = e_mat + lam_e_trial * (c_acc * inv_dticks)

        # 3. Equivariant Gumbel-Softmax readout with exact zero-dark protection
        motor_logits = u[:, n_mid:]
        is_dead = motor_logits.abs().amax(dim=-1) < 1e-12
        pi = F.softmax(motor_logits / temp_act, dim=-1)
        if use_gumbel:
            if paired_halves:
                g_b = b_size // 2
                u_half = torch.rand((g_b, ACTION_DIM), generator=g_act, device=dev, dtype=torch.float32)
                u_rnd = torch.cat([u_half, u_half], dim=0)
            else:
                u_rnd = torch.rand((b_size, ACTION_DIM), generator=g_act, device=dev, dtype=torch.float32)
            gumb = -torch.log(-torch.log(u_rnd.clamp(1e-6, 1.0 - 1e-6)))
            act = torch.argmax(torch.log(pi.clamp_min(1e-12)) + gumb, dim=-1)
        else:
            act = torch.argmax(motor_logits, dim=-1)

        rdy_k = stream.ready_unit[k, b_world]
        tgt_k = stream.target_unit[k, b_world]
        hit = rdy_k & (~is_dead) & (act == tgt_k)
        r_env = torch.where(rdy_k, torch.where(hit, r_hit_t, r_miss_t), r_off_t)
        delta_k = torch.zeros((b_size,), dtype=torch.float32, device=dev)

        r_sum = r_sum + r_env
        rdy_cnt = rdy_cnt + rdy_k.float()
        dead_cnt = dead_cnt + (rdy_k & is_dead).float()
        if rec_rew is not None:
            rec_rew[idx_k] = r_env
            rec_cm[idx_k] = rdy_k
            rec_ht[idx_k] = hit

        # 4. Role B Vascular Modulator + Write-Locked RMS Oja Plasticity
        if plastic and is_rdy_tick:
            one_hot = F.one_hot(act, num_classes=ACTION_DIM).to(torch.float32)
            valid_rdy = rdy_k & (~is_dead)
            d_m = torch.where(valid_rdy[:, None], one_hot - pi, 0.0)
            r_eff = shuffled_rewards[k, b_world] if shuffled_rewards is not None else r_env
            delta = torch.where(valid_rdy, r_eff - r_bar, 0.0)
            delta_k = delta
            r_bar = torch.where(rdy_k, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)
            do_upd = valid_rdy & (delta != 0.0)

            if allow_modulator:
                q_m = delta[:, None] * d_m
                inj_flat = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                inj_flat.scatter_add_(1, flat_p2g_m, (p2g_w_m * q_m[..., None]).reshape(b_size, -1))
                inj_grid = inj_flat.reshape(b_size, MAC_N, MAC_N, MAC_N)

                for es in range(k_mod):
                    grid_c = mac_box_modulator_step(
                        c_grid=grid_c,
                        bg_vx=grid_vx,
                        bg_vy=grid_vy,
                        bg_vz=grid_vz,
                        inj_grid=inj_grid if es == 0 else None,
                        gamma_step=gamma_c if es == 0 else 0.0,
                        mu_diff_c=mu_diff_c,
                        mu_adv=mu_adv,
                        advect=(not no_advect_c),
                    )
                c_flat = grid_c.reshape(b_size, MAC_CELLS)
                c_node = (torch.gather(c_flat, 1, flat_p2g_idx).reshape(b_size, n_tis, 8) * p2g_w).sum(dim=-1)
                c_rms = torch.where(do_upd[:, None], (1.0 - lam_r[:, None]) * c_rms + lam_r[:, None] * (c_node * c_node), c_rms)
                c_hat = c_node * torch.rsqrt(c_rms + 1e-8)
                c_rms_acc = c_rms_acc + c_node.abs().mean()
                c_rms_cnt += 1
            elif no_modulator:
                c_node.zero_()
                c_hat = torch.zeros_like(c_node)
            else:
                c_hat = torch.zeros_like(c_node)

            e_tilde = e_mat.clone()
            e_tilde[:, n_mid:, :] = d_m[:, :, None] * e_mat[:, n_mid:, :]
            ms_i = (e_tilde * e_tilde).mean(dim=-1)
            v_rms = torch.where(do_upd[:, None], (1.0 - lam_r[:, None]) * v_rms + lam_r[:, None] * ms_i, v_rms)
            e_hat = e_tilde * torch.rsqrt(v_rms[:, :, None] + 1e-8)

            drive_m = delta[:, None, None] * e_hat[:, n_mid:, :]
            mid_sig = (beta_mod[:, None, None] * c_hat[:, :n_mid, None] + mg_w * delta[:, None, None])
            drive_mid = mid_sig * e_hat[:, :n_mid, :]

            drive = torch.cat([drive_mid, drive_m], dim=1)
            has_drive = do_upd[:, None] & (drive.abs().amax(dim=-1) > 0.0)
            w_upd = W + g_write * (eta_w * torch.tanh(drive) - lam_w * ((h * h)[:, :, None] * W))
            W = torch.where(has_drive[:, :, None], w_upd, W)
        elif allow_modulator:
            grid_c = mac_box_modulator_step(
                c_grid=grid_c,
                bg_vx=grid_vx,
                bg_vy=grid_vy,
                bg_vz=grid_vz,
                inj_grid=None,
                gamma_step=gamma_c,
                mu_diff_c=mu_diff_c,
                mu_adv=mu_adv,
                advect=(not no_advect_c),
            )
            c_flat = grid_c.reshape(b_size, MAC_CELLS)
            c_node = (torch.gather(c_flat, 1, flat_p2g_idx).reshape(b_size, n_tis, 8) * p2g_w).sum(dim=-1)
        elif no_modulator:
            c_node.zero_()

        # 5. Role A: Slow closed-box forward fluid macro-step
        if not frozen_fluid:
            fc_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            if not zero_force:
                f_mean = f_acc * inv_dticks
                fc_x.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 0:1]).reshape(b_size, -1))
                fc_y.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 1:2]).reshape(b_size, -1))
                fc_z.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 2:3]).reshape(b_size, -1))

            fc_x3 = fc_x.reshape(b_size, MAC_N, MAC_N, MAC_N)
            fc_y3 = fc_y.reshape(b_size, MAC_N, MAC_N, MAC_N)
            fc_z3 = fc_z.reshape(b_size, MAC_N, MAC_N, MAC_N)
            fc_d3 = zero_fc_flat.reshape(b_size, MAC_N, MAC_N, MAC_N)
            for _ in range(substeps):
                grid_p, grid_vx, grid_vy, grid_vz = mac_box_ns_step(
                    p_grid=grid_p, vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x3, fc_y=fc_y3, fc_z=fc_z3, fc_d=fc_d3,
                    nu=nu, gamma_p=FIXED_GAMMA_P, c_s=FIXED_C_S, mu_visc=mu_visc, mu_adv=mu_adv,
                )
            vel = torch.stack(
                [
                    _sample_box_face(grid_vx, px_c, py_t, pz_t, "x"),
                    _sample_box_face(grid_vy, px_t, py_c, pz_t, "y"),
                    _sample_box_face(grid_vz, px_t, py_t, pz_c, "z"),
                ],
                dim=-1,
            )

        if step_callback is not None:
            step_callback(
                k,
                {
                    "x_k": src[:, :PORT_DIM],
                    "h": h,
                    "pi": pi,
                    "act": act,
                    "tgt": tgt_k,
                    "rdy": rdy_k,
                    "hit": hit,
                    "delta": delta_k,
                    "grid_p": grid_p,
                    "grid_vx": grid_vx,
                    "grid_vy": grid_vy,
                    "grid_vz": grid_vz,
                    "grid_c": grid_c,
                    "vel": vel,
                    "c_node": c_node,
                    "W": W,
                },
            )

    state["W"].copy_(W)
    state["e_mat"].copy_(e_mat)
    state["u"].copy_(u)
    state["h"].copy_(h)
    state["u_bar"].copy_(u_bar)
    state["v_rms"].copy_(v_rms)
    state["c_rms"].copy_(c_rms)
    state["vel"].copy_(vel)
    state["c_node"].copy_(c_node)
    state["grid_p"].copy_(grid_p)
    state["grid_vx"].copy_(grid_vx)
    state["grid_vy"].copy_(grid_vy)
    state["grid_vz"].copy_(grid_vz)
    state["grid_c"].copy_(grid_c)
    state["r_bar"].copy_(r_bar)

    flow_diag = compute_box_flow_diagnostics(grid_vx, grid_vy, grid_vz, vel)
    flow_diag["c_rms_mean"] = float((c_rms_acc / max(1, c_rms_cnt)).item()) if c_rms_cnt > 0 else 0.0
    flow_diag["g_read_std"] = float((g_read_std_acc / max(1, n_k)).item()) if n_k > 0 else 0.0
    flow_diag["g_write_std"] = float((g_write_std_acc / max(1, n_k)).item()) if n_k > 0 else 0.0

    out: dict[str, Any] = {
        "mean_return_per_ready": (r_sum / rdy_cnt.clamp_min(1.0)),
        "dead_motor_frac": float((dead_cnt / rdy_cnt.clamp_min(1.0)).mean().item()),
        "flow_diag": flow_diag,
    }
    if record_traces:
        out["rec_rew"] = rec_rew
        out["rec_cm"] = rec_cm
        out["rec_ht"] = rec_ht
    return out


# ---------------------------------------------------------------------------
# GA Evolution (`meta4i_v3`) & Full 11-Arm Held-Out Causal Ablations
# ---------------------------------------------------------------------------

def _primary_metric_key(world_tag: str) -> str:
    return "mix_exam_acc" if str(world_tag).strip() == "ep3_a4" else "late3_mean_acc"


def _eval_population_t4(
    *,
    pop: torch.Tensor,
    world_seeds: list[int],
    world_tag: str,
    era_len: int,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    input_mode: str,
    fluid_substeps: int,
    mod_steps: int,
    mid_glob_weight: float,
    gen_seed: int,
    device: torch.device,
    shared_crn_birth: bool = True,
    stream: T4Stream | None = None,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> tuple[torch.Tensor, dict[str, float]]:
    if stream is None:
        stream = build_t4_stream(world_tag, world_seeds, split="dev", era_len=era_len, device=device)
    n_pop = int(pop.shape[0])
    n_dev = len(world_seeds)
    rep_pop = pop.repeat_interleave(n_dev, dim=0)
    if shared_crn_birth:
        b_seeds = [int(gen_seed) * 1009 + w for _ in range(n_pop) for w in range(n_dev)]
    else:
        b_seeds = [int(gen_seed) * 1009 + i * 37 + w for i in range(n_pop) for w in range(n_dev)]

    st, gm = init_t4_batch(
        raw_genomes=rep_pop, birth_seeds=b_seeds,
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    res = run_t4_rollout(
        state=st, geom=gm, stream=stream, input_mode=input_mode,
        use_gumbel=True, gumbel_seed=12345 + int(gen_seed),
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
        record_traces=True, backend=backend, gpu_profile=gpu_profile,
    )
    met = compute_ep3_metrics(res["rec_cm"], res["rec_ht"], res["rec_rew"], stream)
    pkey = _primary_metric_key(world_tag)
    fit = met[pkey].reshape(n_pop, n_dev).mean(dim=1)
    return fit, res["flow_diag"]


def train_t4_ga(
    *,
    world_tag: str,
    train_seed: int,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    era_len: int,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    input_mode: str,
    fluid_substeps: int,
    mod_steps: int,
    mid_glob_weight: float,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
    raw_bound: float = 5.0,
    val_n: int = 16,
    log_every: int = 5,
    state_out: Path | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train T4 22D genome using zero-SA `meta4i_v3` 4-island GA."""
    if device.type == "cuda":
        t4_cuda.enforce_pure_fp32()

    n_val = int(val_n) if int(val_n) > 0 else max(4, min(16, n_dev * 2))
    val_seeds = list(VAL_DEV_SEEDS[: min(len(VAL_DEV_SEEDS), n_val)])
    val_stream = build_t4_stream(world_tag, val_seeds, split="dev", era_len=era_len, device=device)

    def _eval_dev(cand_cpu: torch.Tensor, gen_idx: int) -> torch.Tensor:
        dev_seeds = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        d_cands = decode_t4_genome(cand_cpu, max_d=max_d, max_lsyn=max_lsyn)["d_ticks"]
        order = torch.argsort(d_cands, descending=True)
        cand_sorted = cand_cpu.index_select(0, order)
        fit_sorted, _ = _eval_population_t4(
            pop=cand_sorted.to(device), world_seeds=dev_seeds, world_tag=world_tag, era_len=era_len,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, input_mode=input_mode,
            fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
            gen_seed=train_seed * 1000 + gen_idx, device=device,
            shared_crn_birth=True, backend=backend, gpu_profile=gpu_profile,
        )
        fit_out = torch.empty_like(fit_sorted)
        fit_out.index_copy_(0, order.to(fit_sorted.device), fit_sorted)
        return fit_out

    def _eval_val(cand_cpu: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        return _eval_population_t4(
            pop=cand_cpu.to(device), world_seeds=val_seeds, world_tag=world_tag, era_len=era_len,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, input_mode=input_mode,
            fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
            gen_seed=9000 + train_seed, device=device, stream=val_stream,
            shared_crn_birth=True, backend=backend, gpu_profile=gpu_profile,
        )

    return t4_meta_ga.run_t4_meta4i_ga(
        train_seed=train_seed,
        evo_gens=evo_gens,
        n_pop=n_pop,
        n_dev=n_dev,
        raw_bound=raw_bound,
        max_lsyn=max_lsyn,
        max_d=max_d,
        eval_dev_fn=_eval_dev,
        eval_val_fn=_eval_val,
        format_decoded_fn=lambda g: format_decoded_t4_genome(g, max_d=max_d, max_lsyn=max_lsyn),
        log_every=log_every,
        state_out=state_out,
        resume_meta=resume_meta,
    )


def evaluate_t4_with_ablations(
    *,
    raw_genome: torch.Tensor,
    world_tag: str,
    era_len: int,
    eval_seeds: list[int],
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    input_mode: str,
    fluid_substeps: int,
    mod_steps: int,
    mid_glob_weight: float,
    eval_reps: int = 4,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Run held-out evaluation PLUS full surgical causal ablations for T4."""
    if device.type == "cuda":
        t4_cuda.enforce_pure_fp32()
    stream = build_t4_stream(world_tag, eval_seeds, split="eval", era_len=era_len, device=device)
    n_w = len(eval_seeds)
    b_tot = n_w * int(eval_reps)
    rep_g = raw_genome.to(device)[None, :].expand(b_tot, T4_DIM).contiguous()
    b_seeds = [61001 + rep * 131 + wi for rep in range(int(eval_reps)) for wi in range(n_w)]
    pkey = _primary_metric_key(world_tag)

    def _run_arm(
        *,
        plastic: bool = True,
        frozen_fluid: bool = False,
        no_read_gate: bool = False,
        no_write_gate: bool = False,
        no_fwd_flow: bool = False,
        no_modulator: bool = False,
        no_advect_c: bool = False,
        zero_force: bool = False,
        omit_ctx: bool = False,
        omit_cue1: bool = False,
        omit_sensory: bool = False,
        shuffled: bool = False,
        reps_override: int | None = None,
    ) -> tuple[dict[str, Any], list[float]]:
        r_use = int(eval_reps if reps_override is None else reps_override)
        b_use = n_w * r_use
        st, gm = init_t4_batch(
            raw_genomes=rep_g[:b_use], birth_seeds=b_seeds[:b_use],
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
        )
        shuf_t = None
        if shuffled:
            g_sh = torch.Generator(device="cpu").manual_seed(424242)
            perm = torch.randperm(stream.total_ticks, generator=g_sh).to(device)
            rnd_hit = (torch.rand(stream.ready_unit.shape, generator=g_sh) < 0.25).to(device)
            raw_r = torch.where(
                stream.ready_unit,
                torch.where(
                    rnd_hit,
                    torch.tensor(float(stream.r_hit), dtype=torch.float32, device=device),
                    torch.tensor(float(stream.r_miss), dtype=torch.float32, device=device),
                ),
                torch.tensor(float(stream.r_off), dtype=torch.float32, device=device),
            )
            shuf_t = raw_r[perm]
        res = run_t4_rollout(
            state=st, geom=gm, stream=stream, input_mode=input_mode,
            plastic=plastic, frozen_fluid=frozen_fluid,
            no_read_gate=no_read_gate, no_write_gate=no_write_gate,
            no_fwd_flow=no_fwd_flow, no_modulator=no_modulator,
            no_advect_c=no_advect_c, zero_force=zero_force,
            omit_ctx=omit_ctx, omit_cue1=omit_cue1, omit_sensory=omit_sensory,
            use_gumbel=True, gumbel_seed=424242, shuffled_rewards=shuf_t,
            fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
            record_traces=True, backend=backend, gpu_profile=gpu_profile,
        )
        met = compute_ep3_metrics(res["rec_cm"], res["rec_ht"], res["rec_rew"], stream)
        summary: dict[str, Any] = {}
        primary_pw: list[float] = []
        for mk, mv in met.items():
            pw = [float(x) for x in mv.reshape(r_use, n_w).mean(dim=0).tolist()]
            summary[mk] = _summarize_vector(pw)
            if mk == pkey:
                primary_pw = pw
        summary["dead_motor_frac"] = round(res["dead_motor_frac"], 5)
        summary["flow_diag"] = {k: round(v, 5) for k, v in res["flow_diag"].items()}
        return summary, primary_pw

    full_sum, full_pw = _run_arm()
    ablations: dict[str, Any] = {"full": full_sum}
    for name, kw in (
        ("frozen_fluid", {"frozen_fluid": True}),
        ("no_read_gate", {"no_read_gate": True}),
        ("no_write_gate", {"no_write_gate": True}),
        ("no_fwd_flow", {"no_fwd_flow": True}),
        ("no_modulator", {"no_modulator": True}),
        ("no_advect_c", {"no_advect_c": True}),
        ("zero_force", {"zero_force": True}),
    ):
        s_arm, pw_arm = _run_arm(**kw)
        ablations[name] = {"summary": s_arm, "delta_vs_full": _paired_comparison(pw_arm, full_pw)}

    if world_tag == "ep3_a4":
        s_ctx, pw_ctx = _run_arm(omit_ctx=True)
        ablations["omit_ctx"] = {"summary": s_ctx, "delta_vs_full": _paired_comparison(pw_ctx, full_pw)}
    if world_tag in ("ep3_a4", "mirror_a4", "mirror_a"):
        s_c1, pw_c1 = _run_arm(omit_cue1=True)
        ablations["omit_cue1"] = {"summary": s_c1, "delta_vs_full": _paired_comparison(pw_c1, full_pw)}

    ctrl_reps = min(2, int(eval_reps))
    np_sum, _ = _run_arm(plastic=False, reps_override=ctrl_reps)
    sh_sum, _ = _run_arm(shuffled=True, reps_override=ctrl_reps)
    os_sum, _ = _run_arm(omit_sensory=True, reps_override=1)
    ablations["no_plasticity"] = np_sum
    ablations["shuffled_reward"] = sh_sum
    ablations["omit_sensory"] = os_sum
    return ablations


# ---------------------------------------------------------------------------
# Built-in Smoke Verification (Zero Dark, Conservation, Equivariance, Switches)
# ---------------------------------------------------------------------------

def run_t4_smoke_checks(
    *,
    world_tag: str = "ep3_a4",
    n_mid: int = 192,
    k_syn: int = 16,
    max_d: int = 24,
    max_lsyn: float = 0.25,
    input_mode: str = "clamped",
    fluid_substeps: int = 1,
    mod_steps: int = 3,
    mid_glob_weight: float = 0.0,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    active_backend = resolve_t4_backend(backend, device=device, n_mid=n_mid, k_syn=k_syn)
    g = make_t4_init_center()
    raw = torch.stack([g, g + 0.1 * torch.randn(T4_DIM)], dim=0).to(device)
    st, gm = init_t4_batch(
        raw_genomes=raw, birth_seeds=[5101, 5102],
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    assert gm["s_to_m_shortcuts"] == 0, f"Unexpected S->M shortcuts: {gm['s_to_m_shortcuts']}"

    stream = build_t4_stream(world_tag, [101, 202], split="dev", era_len=24, device=device)
    t0 = time.perf_counter()
    res = run_t4_rollout(
        state=st, geom=gm, stream=stream, input_mode=input_mode, use_gumbel=True, gumbel_seed=12345,
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
        record_traces=True, backend=active_backend, gpu_profile=gpu_profile,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    smoke_sec = time.perf_counter() - t0

    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert res["flow_diag"]["curl_rms"] > 0.0, "Expected non-zero 3D curl vorticity!"
    assert res["flow_diag"]["c_rms_mean"] > 0.0, "Expected non-zero vascular modulator concentration!"

    # Zero-dark self-excitation (`omit_sensory=True`)
    st_os, gm_os = init_t4_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w_os0 = st_os["W"].clone()
    r_os = run_t4_rollout(
        state=st_os, geom=gm_os, stream=stream, input_mode=input_mode, omit_sensory=True,
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, record_traces=True,
        backend=active_backend, gpu_profile=gpu_profile,
    )
    omit_dark_max = max(
        float(st_os["u"].abs().max().item()),
        float(st_os["h"].abs().max().item()),
        float(st_os["vel"].abs().max().item()),
        float(st_os["grid_c"].abs().max().item()),
        float((st_os["W"] - w_os0).abs().max().item()),
        float(r_os["rec_ht"].float().sum().item()),
    )
    assert omit_dark_max == 0.0, f"Zero-dark violation: {omit_dark_max}"

    # Causal switches: frozen_fluid, no_modulator, no_plasticity
    st_f, gm_f = init_t4_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    r_f = run_t4_rollout(
        state=st_f, geom=gm_f, stream=stream, input_mode=input_mode, frozen_fluid=True,
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert float(st_f["vel"].abs().max().item()) == 0.0 and float(st_f["grid_c"].abs().max().item()) == 0.0
    assert r_f["flow_diag"]["c_rms_mean"] == 0.0

    st_nm, gm_nm = init_t4_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w_nm0 = st_nm["W"].clone()
    r_nm = run_t4_rollout(
        state=st_nm, geom=gm_nm, stream=stream, input_mode=input_mode, no_modulator=True, mid_glob_weight=0.0,
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert r_nm["flow_diag"]["c_rms_mean"] == 0.0
    assert float((st_nm["W"][:, :n_mid] - w_nm0[:, :n_mid]).abs().max().item()) == 0.0

    # Equivariance check (16 ticks)
    st_a, gm_a = init_t4_batch(raw_genomes=raw[:1], birth_seeds=[5101], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    perm_mid = torch.randperm(n_mid, generator=torch.Generator(device="cpu").manual_seed(77))
    st_b, gm_b = permute_t4_state_and_geom(st_a, gm_a, perm_mid)
    r_a = run_t4_rollout(
        state=st_a, geom=gm_a, stream=stream, k_end=16, input_mode=input_mode, use_gumbel=False,
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
        record_traces=True, backend=active_backend, gpu_profile=gpu_profile,
    )
    r_b = run_t4_rollout(
        state=st_b, geom=gm_b, stream=stream, k_end=16, input_mode=input_mode, use_gumbel=False,
        fluid_substeps=fluid_substeps, mod_steps=mod_steps, mid_glob_weight=mid_glob_weight,
        record_traces=True, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_c"] - st_b["grid_c"]).abs().max().item()) < 1e-5
    h_diff = float((st_a["h"][:, perm_mid] - st_b["h"][:, :n_mid]).abs().max().item())
    assert h_diff < 1e-4, f"Equivariance diff too high: {h_diff}"

    return {
        "world": world_tag,
        "device": str(device),
        "backend": active_backend,
        "k_syn": int(k_syn),
        "max_lsyn": float(max_lsyn),
        "smoke_sec": round(smoke_sec, 4),
        "s_to_m_shortcuts": gm["s_to_m_shortcuts"],
        "omit_sensory_max": omit_dark_max,
        "flow_diag": {k: round(v, 5) for k, v in res["flow_diag"].items()},
        "perm_h_diff": h_diff,
    }


def _collect_backend_info(device: torch.device, *, backend: str, gpu_profile: str, n_mid: int, k_syn: int) -> dict[str, Any]:
    active = resolve_t4_backend(backend, device=device, n_mid=n_mid, k_syn=k_syn)
    info: dict[str, Any] = {"backend": active, "device": str(device)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        prof = t4_cuda.resolve_t4_gpu_profile(gpu_profile, props)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_profile": prof,
                "sm_count": int(props.multi_processor_count),
                "vram_gb": round(float(props.total_memory) / float(1024 ** 3), 2),
                "recommended_parallel_seeds": t4_cuda.recommended_parallel_seeds(props, gpu_profile=prof),
            }
        )
        if active == "cuda":
            _, _, attrs = t4_cuda.compile_t4_nvrtc_kernel(
                n_mid=n_mid, k_syn=k_syn, plastic=True, frozen_fluid=False, gpu_profile=prof, strict_fp32=True
            )
            info["cuda_attrs"] = attrs
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="T4: Vascular-Router Dual-Role Closed-Box Neural Fluid")
    parser.add_argument("--mode", choices=["smoke", "fast", "train", "parity"], default="smoke")
    parser.add_argument("--world", choices=["ep3_a4", "mirror_a4", "mirror_s_long"], default="ep3_a4")
    parser.add_argument("--input-mode", choices=["clamped", "pulse"], default="clamped")
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--k-syn", type=int, default=16)
    parser.add_argument("--max-d", type=int, default=24)
    parser.add_argument("--max-lsyn", type=float, default=0.25)
    parser.add_argument("--fluid-substeps", type=int, default=1)
    parser.add_argument("--mod-steps", type=int, default=3)
    parser.add_argument("--mid-glob-weight", type=float, default=0.0)
    parser.add_argument("--raw-bound", type=float, default=5.0)
    parser.add_argument("--val-n", type=int, default=16)
    parser.add_argument("--tag-prefix", type=str, default="t4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gens", type=int, default=0)
    parser.add_argument("--n-pop", type=int, default=0)
    parser.add_argument("--era-len", type=int, default=0)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-2400", action="store_true", help="Also run era_len=2400 held-out eval + frozen/ctx/cue1 ablations")
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs_t4"))
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", choices=["auto", "cuda", "pytorch"], default="auto")
    parser.add_argument("--gpu-profile", choices=list(t4_cuda.ALL_T4_GPU_PROFILES), default="auto")
    args = parser.parse_args()

    device = _pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "parity":
        if device.type != "cuda":
            raise RuntimeError("--mode parity requires a CUDA GPU.")
        print(f"=== T4 Pure-FP32 NVRTC CUDA Parity Audit + 1-Gen Bench (profile={args.gpu_profile}, k_syn={args.k_syn}, mod_steps={args.mod_steps}) ===", flush=True)
        parity_rep = t4_cuda.verify_t4_cuda_parity(
            era_len=args.era_len or 80,
            n_mid=args.n_mid,
            k_syn=args.k_syn,
            max_d=args.max_d,
            mod_steps=args.mod_steps,
            gpu_profile=args.gpu_profile,
        )
        bench_rep = t4_cuda.bench_t4_cuda_gen(
            world_tag=args.world,
            n_pop=args.n_pop or 96,
            era_len=args.era_len or 2400,
            n_mid=args.n_mid,
            k_syn=args.k_syn,
            max_d=args.max_d,
            mod_steps=args.mod_steps,
            gpu_profile=args.gpu_profile,
        )
        print("T4 PARITY PASS:", json.dumps({"variants": len(parity_rep), "bench": bench_rep}, ensure_ascii=False), flush=True)
        return

    if args.mode == "smoke":
        sm = run_t4_smoke_checks(
            world_tag=args.world, n_mid=args.n_mid, k_syn=args.k_syn,
            max_d=args.max_d, max_lsyn=args.max_lsyn, input_mode=args.input_mode,
            fluid_substeps=args.fluid_substeps, mod_steps=args.mod_steps,
            mid_glob_weight=args.mid_glob_weight, device=device,
            backend=args.backend, gpu_profile=args.gpu_profile,
        )
        print("T4 SMOKE PASS:", json.dumps(sm, ensure_ascii=False))
        return

    is_fast = args.mode == "fast"
    gens = args.gens or (12 if is_fast else 360)
    n_pop = args.n_pop or (24 if is_fast else 96)
    n_dev = 2 if is_fast else 4
    era_len = args.era_len or (400 if is_fast else 2400)
    eval_seeds = list(EVAL_WORLD_SEEDS[:8] if is_fast else EVAL_WORLD_SEEDS)
    eval_reps = 2 if is_fast else int(args.eval_reps)

    b_info = _collect_backend_info(device, backend=args.backend, gpu_profile=args.gpu_profile, n_mid=args.n_mid, k_syn=args.k_syn)
    tag = f"{args.tag_prefix}_{args.mode}_{args.world}_s{args.seed}"
    state_ckpt = None if args.no_resume else (out_dir / f"{tag}_state.pt")
    run_meta = {
        "world_tag": args.world,
        "input_mode": args.input_mode,
        "era_len": int(era_len),
        "k_syn": int(args.k_syn),
        "mod_steps": int(args.mod_steps),
    }

    print(
        f"=== T4 {args.mode.upper()} | world={args.world} input={args.input_mode} seed={args.seed} "
        f"backend={b_info['backend']} gens={gens} pop={n_pop}x{n_dev} era={era_len} "
        f"k_syn={args.k_syn} max_lsyn={args.max_lsyn} mod_steps={args.mod_steps} ===",
        flush=True,
    )
    train_res = train_t4_ga(
        world_tag=args.world, train_seed=args.seed, evo_gens=gens, n_pop=n_pop, n_dev=n_dev,
        era_len=era_len, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
        input_mode=args.input_mode, fluid_substeps=args.fluid_substeps, mod_steps=args.mod_steps,
        mid_glob_weight=args.mid_glob_weight, device=device, backend=args.backend,
        gpu_profile=args.gpu_profile, raw_bound=args.raw_bound, val_n=args.val_n,
        log_every=args.log_every, state_out=state_ckpt, resume_meta=run_meta,
    )

    best_g = torch.tensor(train_res["best_raw_genome"], dtype=torch.float32)
    eval_12 = evaluate_t4_with_ablations(
        raw_genome=best_g, world_tag=args.world, era_len=min(era_len, 1200) if not is_fast else era_len,
        eval_seeds=eval_seeds, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
        input_mode=args.input_mode, fluid_substeps=args.fluid_substeps, mod_steps=args.mod_steps,
        mid_glob_weight=args.mid_glob_weight, eval_reps=eval_reps, device=device,
        backend=args.backend, gpu_profile=args.gpu_profile,
    )

    out_payload: dict[str, Any] = {
        "config": {**vars(args), **run_meta, "eval_gens": gens, "n_pop": n_pop, "n_dev": n_dev},
        "backend_info": b_info,
        "train": train_res,
        "ablations_1200": eval_12,
    }
    if (args.eval_2400 or (not is_fast and args.world == "ep3_a4")) and era_len >= 2400:
        eval_24 = evaluate_t4_with_ablations(
            raw_genome=best_g, world_tag=args.world, era_len=2400,
            eval_seeds=eval_seeds, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            input_mode=args.input_mode, fluid_substeps=args.fluid_substeps, mod_steps=args.mod_steps,
            mid_glob_weight=args.mid_glob_weight, eval_reps=eval_reps, device=device,
            backend=args.backend, gpu_profile=args.gpu_profile,
        )
        out_payload["ablations_2400"] = eval_24

    out_path = out_dir / f"{tag}.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if state_ckpt is not None and state_ckpt.is_file():
        state_ckpt.unlink()

    pkey = _primary_metric_key(args.world)
    ab_show = out_payload.get("ablations_2400", eval_12)
    print(f"SAVED {out_path}", flush=True)
    print(
        f"SUMMARY | full={ab_show['full'][pkey]['mean']:.4f} "
        f"| frz={ab_show['frozen_fluid']['delta_vs_full']['diff_mean']:+.4f} "
        f"| no_rd={ab_show['no_read_gate']['delta_vs_full']['diff_mean']:+.4f} "
        f"| no_wr={ab_show['no_write_gate']['delta_vs_full']['diff_mean']:+.4f} "
        f"| no_mod={ab_show['no_modulator']['delta_vs_full']['diff_mean']:+.4f} "
        f"| no_adv={ab_show['no_advect_c']['delta_vs_full']['diff_mean']:+.4f} "
        f"| omit_sens={ab_show['omit_sensory'][pkey]['mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
