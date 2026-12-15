"""3-Episode Context-Pulse World (`ep3_a4`) & Real-Coded Genetic Algorithm (`--optimizer ga`) for V9."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v6_ioflow as v6
from experiments.genomic_agent import mac_ns_v7_pure as v7

PHASE_CTX: int = 4

# Non-identity elements of Klein four-group V_4 in S_4 (even parity, zero fixed points, mutually disjoint).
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


def sample_ep3_rules(
    world_seed: int,
    split: str,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Sample 3 parity-preserving, pairwise conflict-free 4-class action permutations."""
    v7._check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1031 + (53 if split == "dev" else 97))
    pool = v7.DEV_PERMS_4 if split == "dev" else v7.EVAL_PERMS_4
    r0 = pool[rng.randrange(len(pool))]
    k1, k2 = rng.sample(KLEIN4_NONID, 2)
    r1 = tuple(r0[k1[c]] for c in range(4))
    r2 = tuple(r0[k2[c]] for c in range(4))
    assert r1 in pool and r2 in pool
    for c in range(4):
        assert r0[c] != r1[c] and r0[c] != r2[c] and r1[c] != r2[c]
    return (r0, r1, r2)


@dataclass(frozen=True)
class ThreeEpisodePulseJoint4Config:
    """Configuration for 3-episode context-pulse task (`ep3_a4`)."""

    port_dim: int = 16
    action_dim: int = 4
    total_ticks: int = 3600
    train_frac: float = 0.60
    block_min_trials: int = 20
    block_max_trials: int = 40
    delay_choices: tuple[int, ...] = (1, 2)
    noise_std: float = 0.02
    hit_reward: float = 1.0
    miss_penalty: float = -1.0
    reward_offset: float = 0.0


class ThreeEpisodePulseJoint4World:
    """Ep3 A4: 60% short-block rotation + 40% interleaved mixed exam with 1-tick entry CTX pulse."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: ThreeEpisodePulseJoint4Config | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        seeds = [int(world_seeds)] if isinstance(world_seeds, int) else [int(s) for s in world_seeds]
        if not seeds:
            raise ValueError("world_seeds must be non-empty")
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            v7._check_world_seed_split(s, split)

        self.seeds = tuple(seeds)
        self.batch_size = len(seeds)
        self.split = split
        self.config = config or ThreeEpisodePulseJoint4Config()
        self.device = torch.device(device)
        self.port_dim = int(self.config.port_dim)
        self.action_dim = int(self.config.action_dim)
        if self.port_dim < 12 or self.action_dim != 4:
            raise ValueError("ThreeEpisodePulseJoint4World expects port_dim>=12, action_dim==4")

        self.total_ticks = int(self.config.total_ticks)
        self.split_tick = max(1, min(self.total_ticks - 1, int(round(float(self.config.train_frac) * self.total_ticks))))
        self.era_bounds = (0, self.split_tick // 2, self.split_tick, self.total_ticks)

        ep_rules = [sample_ep3_rules(s, split) for s in seeds]
        self.ep_rules = ep_rules
        target_tbl = torch.zeros((self.batch_size, 3, 4), dtype=torch.long, device=self.device)
        for b_idx, er in enumerate(ep_rules):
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
        c1_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32)
        c2_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32)
        d_s = torch.zeros((self.batch_size, max_steps), dtype=torch.long)
        dist_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32)
        noise_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32)
        d_choices = tuple(int(c) for c in self.config.delay_choices)

        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 19)
            b1 = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            b2 = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            bd = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            c_idx = torch.randint(0, len(d_choices), (max_steps,), generator=g)
            c1_s[b_idx] = b1.to(dtype=torch.float32)
            c2_s[b_idx] = b2.to(dtype=torch.float32)
            dist_s[b_idx] = bd.to(dtype=torch.float32)
            d_s[b_idx] = torch.tensor([d_choices[int(i)] for i in c_idx], dtype=torch.long)
            noise_s[b_idx] = torch.randn((max_steps, self.port_dim), generator=g) * self.config.noise_std

        self._c1_stream = c1_s
        self._c2_stream = c2_s
        self._delay_stream = d_s
        self._dist_stream = dist_s
        self._noise_stream = noise_s

        tot_t = self.total_ticks
        inv_act_np = torch.argsort(self.action_perm.cpu(), dim=1).numpy()
        c1_np = c1_s.numpy()
        c2_np = c2_s.numpy()
        del_np = d_s.numpy()
        dist_np = dist_s.numpy()
        tbl_np = target_tbl.cpu().numpy()
        max_tr = int(c1_np.shape[1]) - 1
        bmin = int(self.config.block_min_trials)
        bmax = max(bmin, int(self.config.block_max_trials))

        cue_np = np.zeros((tot_t, self.batch_size), dtype=np.float32)
        dist_sig_np = np.zeros((tot_t, self.batch_size), dtype=np.float32)
        rdy_sig_np = np.zeros((tot_t, self.batch_size), dtype=np.float32)
        ctx_np = np.zeros((tot_t, self.batch_size, 3), dtype=np.float32)
        tgt_np = np.empty((tot_t, self.batch_size), dtype=np.int64)
        ready_np = np.zeros((tot_t, self.batch_size), dtype=np.bool_)
        phase_np = np.empty((tot_t, self.batch_size), dtype=np.int8)
        ep_tick_np = np.empty((tot_t, self.batch_size), dtype=np.int8)
        ep_switch_tick_np = np.zeros((tot_t, self.batch_size), dtype=np.bool_)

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
                elif phase == v7.PHASE_CUE1:
                    cue_np[k, bi] = c1
                elif phase == v7.PHASE_DIST:
                    dist_sig_np[k, bi] = float(dist_np[bi, k])
                elif phase == v7.PHASE_CUE2:
                    cue_np[k, bi] = c2
                else:
                    rdy_sig_np[k, bi] = 1.0
                    ready_np[k, bi] = True
                    if k >= self.split_tick and prev_trial_ep is not None and cur_ep != prev_trial_ep:
                        ep_switch_tick_np[k, bi] = True

                phase_np[k, bi] = phase
                ep_tick_np[k, bi] = cur_ep
                cls_id = (2 if c1 > 0.0 else 0) + (1 if c2 > 0.0 else 0)
                tgt_np[k, bi] = int(inv_act_np[bi, int(tbl_np[bi, cur_ep, cls_id])])

                if phase == PHASE_CTX:
                    phase = v7.PHASE_CUE1
                elif phase == v7.PHASE_CUE1:
                    wait_rem = int(del_np[bi, tr if tr < max_tr else max_tr])
                    phase = v7.PHASE_DIST
                elif phase == v7.PHASE_DIST:
                    if wait_rem <= 1:
                        wait_rem = 0
                        phase = v7.PHASE_CUE2
                    else:
                        wait_rem -= 1
                elif phase == v7.PHASE_CUE2:
                    wait_rem = 0
                    phase = v7.PHASE_READY
                else:
                    prev_trial_ep = cur_ep
                    tr += 1
                    nt = tr if tr < max_tr else max_tr
                    c1 = float(c1_np[bi, nt])
                    c2 = float(c2_np[bi, nt])
                    phase = PHASE_CTX
                    wait_rem = 0
                    if (k + 1) < self.split_tick:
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

        self.ep_tick_np = ep_tick_np
        self.ep_switch_tick_np = ep_switch_tick_np
        self._canon_clean = None

        canon = noise_s[:, :tot_t, :].permute(1, 0, 2).clone()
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

        self._obs_stream = torch.gather(
            canon, 2, self.port_perm.cpu()[None, :, :].expand(tot_t, self.batch_size, self.port_dim)
        )
        self._tgt_stream = torch.from_numpy(tgt_np)
        self._rdy_stream = torch.from_numpy(ready_np)
        self._phase_stream = torch.from_numpy(phase_np)
        self._ctx_sig_stream = ctx_t
        self.t = 0

    def reset(self) -> torch.Tensor:
        self.t = 0
        return self._obs_stream[0].to(self.device)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        t_cur = min(self.t, self.total_ticks - 1)
        is_rdy = self._rdy_stream[t_cur].to(self.device)
        tgt = self._tgt_stream[t_cur].to(self.device)
        is_hit = is_rdy & (act == tgt)
        reward = torch.full((self.batch_size,), float(self.config.reward_offset), dtype=torch.float32, device=self.device)
        reward = torch.where(is_rdy & is_hit, float(self.config.hit_reward + self.config.reward_offset), reward)
        reward = torch.where(is_rdy & (~is_hit), float(self.config.miss_penalty + self.config.reward_offset), reward)
        self.t += 1
        next_obs = (
            self._obs_stream[self.t].to(self.device)
            if self.t < self.total_ticks
            else torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)
        )
        zeros_b = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        info = {
            "era": 2 if t_cur >= self.split_tick else (1 if t_cur >= self.split_tick // 2 else 0),
            "tick": t_cur,
            "is_commit": is_rdy,
            "is_hit": is_hit,
            "is_ready": is_rdy,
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
        sp_t = min(t_total - 1, int(self.split_tick)) if t_total == self.total_ticks else int(round(0.60 * t_total))

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            wi = b % self.batch_size
            cm_all = is_commit[:, b]
            ht_all = is_hit[:, b]
            commit_acc = float(ht_all[cm_all].mean()) if int(cm_all.sum()) > 0 else 0.0

            cm_mix = is_commit[sp_t:t_total, b]
            ht_mix = is_hit[sp_t:t_total, b]
            mix_acc = float(ht_mix[cm_mix].mean()) if int(cm_mix.sum()) > 0 else 0.0

            ep_mix = self.ep_tick_np[sp_t:t_total, wi]
            ep_accs: list[float] = []
            for ep_id in range(3):
                m_ep = cm_mix & (ep_mix == ep_id)
                ep_accs.append(float(ht_mix[m_ep].mean()) if int(m_ep.sum()) > 0 else 0.0)

            sw_mask = cm_mix & self.ep_switch_tick_np[sp_t:t_total, wi]
            sw_acc = float(ht_mix[sw_mask].mean()) if int(sw_mask.sum()) > 0 else 0.0

            per_world.append(
                {
                    "overall_return": float(rewards[:, b].mean()),
                    "commit_acc": commit_acc,
                    "era0_late_acc": ep_accs[0],
                    "era1_late_acc": ep_accs[1],
                    "post_switch_acc": mix_acc,
                    "post_switch_return": float(rewards[sp_t:t_total, b].mean()),
                    "revisit_first4_acc": sw_acc,
                    "revisit_first8_acc": sw_acc,
                    "mix_exam_acc": mix_acc,
                    "ep0_mix_acc": ep_accs[0],
                    "ep1_mix_acc": ep_accs[1],
                    "ep2_mix_acc": ep_accs[2],
                    "mix_exam_min_ep_acc": min(ep_accs),
                    "ep_switch_acc": sw_acc,
                }
            )
        return per_world


def build_v9_stream(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str = "dev",
    reward_offset: float = 0.0,
    era_len: int | None = None,
    device: torch.device,
) -> Any:
    """Build GPU-ready stream for `mirror_a4`, `mirror_s_long`, or `ep3_a4`."""
    wtag = str(world_tag).strip()
    if wtag in ("mirror_a4", "mirror_s_long"):
        return v7.build_v7_stream(
            wtag, world_seeds, split=split, reward_offset=float(reward_offset), era_len=era_len, device=device
        )
    if wtag != "ep3_a4":
        raise ValueError(f"Unknown V9 world_tag={world_tag!r}, expected 'mirror_a4', 'mirror_s_long', or 'ep3_a4'")

    seeds_l = [int(s) for s in world_seeds]
    if split == "dev":
        v7._assert_disjoint_dev_seeds(seeds_l)
    e_l = 1200 if era_len is None else int(era_len)
    tot_t = 3 * e_l
    cfg = ThreeEpisodePulseJoint4Config(
        port_dim=16,
        action_dim=4,
        total_ticks=tot_t,
        train_frac=0.60,
        block_min_trials=20,
        block_max_trials=40,
        delay_choices=(1, 2),
        reward_offset=float(reward_offset),
    )
    w_ref = ThreeEpisodePulseJoint4World(seeds_l, split=split, config=cfg, device="cpu")
    return v6._V6Stream(
        world_tag="ep3_a4",
        split=split,
        reward_offset=float(reward_offset),
        device=device,
        unit_seeds=seeds_l,
        b_unit=len(seeds_l),
        world_ref=w_ref,
        cfg=cfg,
        port_dim=int(cfg.port_dim),
        action_dim=int(cfg.action_dim),
        total_ticks=tot_t,
        r_hit=float(cfg.hit_reward + cfg.reward_offset),
        r_miss=float(cfg.miss_penalty + cfg.reward_offset),
        r_off=float(cfg.reward_offset),
        obs_unit=w_ref._obs_stream.to(device).contiguous(),
        target_unit=w_ref._tgt_stream.to(device).contiguous(),
        ready_unit=w_ref._rdy_stream.to(device).contiguous(),
        phase_unit=w_ref._phase_stream.to(device).contiguous(),
    )


def build_v9_score_mask(
    world_tag: str,
    total_ticks: int,
    world_ref: Any,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build scoring mask (tail-40% random mixed exam for `ep3_a4`, per-era late-25% otherwise)."""
    if str(world_tag).strip() == "ep3_a4":
        tot = int(total_ticks)
        if tot == int(world_ref.total_ticks) and hasattr(world_ref, "split_tick"):
            sp_t = int(world_ref.split_tick)
        else:
            sp_t = max(1, min(tot - 1, int(round(0.60 * tot))))
        mask = torch.zeros((tot,), dtype=torch.uint8, device=device)
        mask[sp_t:tot] = 1
        assert int(mask.sum().item()) > 0
        return mask
    return v2.build_late_score_mask(int(total_ticks), world_ref.era_bounds, device=device)


# ---------------------------------------------------------------------------
# Textbook Real-Coded Genetic Algorithm (51D, Unconstrained, Zero Clamping)
# ---------------------------------------------------------------------------

def make_v9_ga_scale(make_init_std_fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Positive per-coordinate Gaussian mutation scale (fills zero nuc_mu std with 1.1)."""
    s0 = make_init_std_fn().to(dtype=torch.float32).clone()
    for off_g in (15, 27, 39):
        s0[off_g : off_g + 3] = 1.1
    assert bool((s0 > 0.0).all().item()), f"Non-positive GA scale entry: {s0}"
    return s0


def ga_tournament_pick(
    pool: list[dict[str, Any]],
    *,
    k: int = 3,
    probs: tuple[float, float, float] = (0.85, 0.10, 0.05),
    rng: torch.Generator,
    exclude_idx: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Probabilistic k-tournament parent/survivor selection ranked by `rank_sc`."""
    if not pool:
        raise ValueError("Cannot run tournament selection on empty pool")
    cand_idxs = [i for i in range(len(pool)) if i != exclude_idx]
    if not cand_idxs:
        cand_idxs = list(range(len(pool)))
    k_eff = min(max(1, int(k)), len(cand_idxs))
    perm = torch.randperm(len(cand_idxs), generator=rng)[:k_eff].tolist()
    chosen = [cand_idxs[p] for p in perm]
    chosen.sort(key=lambda idx: float(pool[idx]["rank_sc"]), reverse=True)
    w_raw = probs[:k_eff]
    w_sum = float(sum(w_raw))
    u = float(torch.rand((), generator=rng).item()) * w_sum
    acc = 0.0
    for rank_i, c_idx in enumerate(chosen):
        acc += float(w_raw[rank_i])
        if u <= acc or rank_i == k_eff - 1:
            return c_idx, pool[c_idx]
    return chosen[0], pool[chosen[0]]


def ga_crossover(
    p1: torch.Tensor,
    p2: torch.Tensor,
    *,
    block_slices: tuple[slice, ...],
    p_cross: float = 0.85,
    alpha_blx: float = 0.25,
    rng: torch.Generator,
) -> torch.Tensor:
    """Functional-block + bounded BLX-alpha crossover without unbounded differential amplification."""
    if float(torch.rand((), generator=rng).item()) >= float(p_cross):
        pick = p1 if float(torch.rand((), generator=rng).item()) < 0.5 else p2
        return pick.clone()

    n_dim = int(p1.numel())
    child = torch.empty_like(p1)
    covered = [False] * n_dim

    def _blend_indices(idxs: slice | list[int]) -> None:
        s1 = p1[idxs]
        s2 = p2[idxs]
        if float(torch.rand((), generator=rng).item()) < 0.5:
            child[idxs] = s1 if float(torch.rand((), generator=rng).item()) < 0.5 else s2
        else:
            lo = torch.minimum(s1, s2)
            diff = torch.abs(s1 - s2)
            u_blx = torch.rand(s1.shape, generator=rng, dtype=s1.dtype) * (1.0 + 2.0 * float(alpha_blx)) - float(alpha_blx)
            child[idxs] = lo + u_blx * diff

    for sl in block_slices:
        for idx in range(*sl.indices(n_dim)):
            covered[idx] = True
        _blend_indices(sl)

    leftover = [i for i, flag in enumerate(covered) if not flag]
    if leftover:
        _blend_indices(leftover)
    return child


def ga_mutate(
    child: torch.Tensor,
    *,
    scale_std: torch.Tensor,
    scale_mult: float,
    p_mut_gene: float = 0.15,
    rng: torch.Generator,
) -> torch.Tensor:
    """Additive multi-scale per-gene Gaussian mutation without box clamping."""
    n_dim = int(child.numel())
    mask = torch.rand((n_dim,), generator=rng) < float(p_mut_gene)
    if not bool(mask.any().item()):
        mask[int(torch.randint(0, n_dim, (1,), generator=rng).item())] = True

    heavy = torch.rand((n_dim,), generator=rng) < 0.20
    step_mult = torch.where(heavy, 1.0, 0.35) * float(scale_mult)
    noise = torch.randn((n_dim,), generator=rng, dtype=child.dtype) * (scale_std * step_mult)
    out = child.clone()
    out[mask] = out[mask] + noise[mask]
    return out


def ga_select_survivors(
    candidates: list[dict[str, Any]],
    *,
    pop_size: int,
    gen_idx: int,
    evo_gens: int,
    rng: torch.Generator,
    elite_frac: float = 0.125,
    inferior_frac: float = 0.125,
    dedup_tol: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    """Select survivors via hard elitism (12.5%), probabilistic tournament (~75%), and Boltzmann acceptance (~12.5%)."""
    valid = [c for c in candidates if float(c["last"]) > -1e5 and bool(torch.isfinite(c["x"]).all().item())]
    if not valid:
        return [], {"t_temp": 0.20, "boltz_acc": 0, "n_valid": 0}

    valid.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
    unique_valid: list[dict[str, Any]] = []
    if len(valid) == 1:
        unique_valid.append(valid[0])
    elif len(valid) > 1:
        tol = float(dedup_tol)
        xs = torch.stack([e["x"].detach().to(dtype=torch.float32) for e in valid], dim=0)
        dmat = torch.cdist(xs, xs, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()
        kept_idx: list[int] = []
        for i, ent in enumerate(valid):
            row = dmat[i]
            if not kept_idx or all(float(row[k]) > tol for k in kept_idx):
                kept_idx.append(i)
                unique_valid.append(ent)

    pool = list(unique_valid)
    target_n = int(pop_size)
    if len(pool) < target_n:
        used_xs = [e["x"] for e in pool]
        for ent in valid:
            if len(pool) >= target_n:
                break
            if any(float(torch.norm(ent["x"] - ux, p=2).item()) <= float(dedup_tol) for ux in used_xs):
                continue
            pool.append(ent)
        while len(pool) < target_n and valid:
            pool.append(dict(valid[len(pool) % len(valid)], x=valid[len(pool) % len(valid)]["x"].clone()))

    n_elite = min(target_n, max(2, int(round(float(elite_frac) * target_n))))
    n_inferior = min(max(0, target_n - n_elite), max(1, int(round(float(inferior_frac) * target_n))))
    n_tourn = max(0, target_n - n_elite - n_inferior)

    selected: list[dict[str, Any]] = list(pool[:n_elite])
    rem: list[dict[str, Any]] = list(pool[n_elite:])

    for _ in range(n_tourn):
        if not rem:
            break
        pick_idx, pick_ent = ga_tournament_pick(rem, k=3, rng=rng)
        selected.append(pick_ent)
        rem.pop(pick_idx)

    prog = float(gen_idx) / float(max(1, int(evo_gens)))
    t_temp = 0.05 + 0.15 * max(0.0, min(1.0, 1.0 - prog))
    s_ref = min((float(e["rank_sc"]) for e in selected), default=0.0)
    boltz_acc = 0

    if rem and len(selected) < target_n:
        perm_rem = torch.randperm(len(rem), generator=rng).tolist()
        kept_idx: set[int] = set()
        for r_i in perm_rem:
            if len(selected) >= target_n:
                break
            delta_s = min(0.0, float(rem[r_i]["rank_sc"]) - s_ref)
            p_acc = math.exp(max(-60.0, delta_s / max(1e-6, t_temp)))
            if float(torch.rand((), generator=rng).item()) < p_acc:
                selected.append(rem[r_i])
                kept_idx.add(r_i)
                boltz_acc += 1
        rem = [e for idx, e in enumerate(rem) if idx not in kept_idx]

    while len(selected) < target_n and rem:
        pick_idx, pick_ent = ga_tournament_pick(rem, k=3, rng=rng)
        selected.append(pick_ent)
        rem.pop(pick_idx)

    while len(selected) < target_n:
        clone_src = selected[len(selected) % len(selected)]
        selected.append(dict(clone_src, x=clone_src["x"].clone()))

    return selected[:target_n], {"t_temp": round(t_temp, 4), "boltz_acc": int(boltz_acc), "n_valid": len(valid)}


def make_wide_v9_bounds() -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-prior wide multi-order-of-magnitude physical scatter bounds for 51D V9 genomes.

    Used strictly for gen-0 LHS sampling, immigrant exploration, and natural dimensionless step scale
    `(high - low) / 6.0`. Evolution remains 100% unconstrained after birth (zero box clamping).
    """
    low = torch.zeros((51,), dtype=torch.float32)
    high = torch.zeros((51,), dtype=torch.float32)

    # Block 0 [0:5]: D (initial [2, 48] to avoid gen-0 stragglers), sigma_w0, a_act, c_f, lam_u
    low[0], high[0] = math.log(2.0), math.log(48.0)
    low[1], high[1] = -3.0, 3.0       # sigma_w0 in [0.05, 20.1]
    low[2], high[2] = -4.0, 3.0       # a_act in [0.018, 20.1]
    low[3], high[3] = -25.0, 25.0     # c_f
    low[4], high[4] = -4.0, 3.0       # lam_u in [0.018, 0.953]

    # Block 1 [5:11]: NS fluid dt, mu_visc, nu, c_io_s+, c_io_s-, c_io_m
    low[5], high[5] = -5.0, -1.0      # dt_ns in [0.0067, 0.368]
    low[6], high[6] = -7.5, -1.5      # mu_visc in [0.00055, 0.223]
    low[7], high[7] = -3.0, 3.0       # nu in [0.05, 20.1]
    low[8], high[8] = -30.0, 30.0     # c_io_s+
    low[9], high[9] = -30.0, 30.0     # c_io_s-
    low[10], high[10] = -30.0, 30.0   # c_io_m

    # Block 2 [11:15]: eta_w, lam_e_tick, lam_r, lam_w
    low[11], high[11] = -5.0, 3.0     # eta_w in [0.0067, 20.1]
    low[12], high[12] = -4.0, 4.5     # lam_e_tick in [0.018, 0.989]
    low[13], high[13] = -4.5, 1.0     # lam_r in [0.011, 0.731]
    low[14], high[14] = -7.0, 2.5     # lam_w in [0.0009, 0.924]

    # Blocks 3..5 [15:51]: 3 spatial Gaussian nuclei (12D each)
    bg7_idx = (1, 2, 3, 4, 11, 12, 14)
    for off in (15, 27, 39):
        low[off : off + 3] = -2.5
        high[off : off + 3] = 2.5
        low[off + 3], high[off + 3] = -2.8, -0.5  # sigma in [0.06, 0.61]
        low[off + 4], high[off + 4] = -2.5, 2.0   # w_mix in [0.08, 7.4]
        for j, b_i in enumerate(bg7_idx):
            low[off + 5 + j] = low[b_i]
            high[off + 5 + j] = high[b_i]
    return low, high


def make_wide_v8_bounds(arm: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-prior wide physical scatter bounds for 54D (Arm A) / 56D (Arm B/C) V8 genomes."""
    arm_n = str(arm).strip().lower()
    if arm_n not in ("a", "b", "c"):
        raise ValueError(f"Unsupported V8 arm for wide bounds: {arm!r}")
    l51, h51 = make_wide_v9_bounds()
    dim = 54 if arm_n == "a" else 56
    low = torch.zeros((dim,), dtype=torch.float32)
    high = torch.zeros((dim,), dtype=torch.float32)
    low[:51], high[:51] = l51, h51
    low[51], high[51] = -5.0, 1.0     # log(temp_act) -> T in [0.0067, 2.72]
    if arm_n == "a":
        low[52], high[52] = -4.0, 3.5     # logit(lam_ubar)
        low[53], high[53] = -15.0, 15.0   # beta_flow
    elif arm_n == "b":
        low[52], high[52] = -4.0, 3.5     # logit(lam_ubar)
        low[53], high[53] = -15.0, 15.0   # beta_flow
        low[54], high[54] = -30.0, 30.0   # c_fb
        low[55], high[55] = -4.5, 3.0     # logit(beta_glob)
    else:
        low[52], high[52] = -4.0, 4.0     # log(kappa_nudge)
        low[53], high[53] = -25.0, 25.0   # beta_nudge
        low[54], high[54] = -30.0, 30.0   # c_fb
        low[55], high[55] = -4.5, 3.0     # logit(beta_glob)
    return low, high


def make_bounds_scale(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Natural dimensionless per-gene step scale `(high - low) / 6.0`."""
    return ((high - low) / 6.0).clamp_min(1e-3).to(dtype=torch.float32)


def sample_wide_lhs(
    n: int,
    low: torch.Tensor,
    high: torch.Tensor,
    *,
    rng: torch.Generator,
) -> torch.Tensor:
    """Stratified Latin Hypercube Sampling across `[low, high]` for uniform multi-scale coverage."""
    n_i = max(1, int(n))
    dim = int(low.numel())
    out = torch.empty((n_i, dim), dtype=torch.float32)
    span = (high - low).to(dtype=torch.float32)
    lo = low.to(dtype=torch.float32)
    for d in range(dim):
        perm = torch.randperm(n_i, generator=rng, dtype=torch.float32)
        u = (perm + torch.rand((n_i,), generator=rng, dtype=torch.float32)) / float(n_i)
        out[:, d] = lo[d] + u * span[d]
    return out


def ga_crossover_blocks(
    p1: torch.Tensor,
    p2: torch.Tensor,
    *,
    block_slices: tuple[slice, ...],
    whole_block_indices: tuple[int, ...] = (),
    p_cross: float = 0.85,
    alpha_blx: float = 0.30,
    force_mix: bool = False,
    gene_uniform_prob: float = 0.0,
    whole_swap_prob: float = 0.5,
    rng: torch.Generator,
) -> torch.Tensor:
    """Modular crossover: configurable 3-way mix (whole-block swap / per-gene uniform / variance-safe BLX-0.30).

    Defaults (`gene_uniform_prob=0.0, whole_swap_prob=0.5`) reproduce the legacy V0-V3 bit-identical behavior
    (50% whole-slice pick / 50% BLX-alpha on non-whole blocks). Setting `whole_block_indices=()`,
    `gene_uniform_prob=0.40`, `whole_swap_prob=0.20` yields the locked V4 Mode-1 mix:
    20% whole-block swap / 40% per-gene 50-50 uniform swap / 40% BLX-alpha.
    """
    if not force_mix and float(torch.rand((), generator=rng).item()) >= float(p_cross):
        pick = p1 if float(torch.rand((), generator=rng).item()) < 0.5 else p2
        return pick.clone()

    n_dim = int(p1.numel())
    whole_set = set(int(i) for i in whole_block_indices)
    child = torch.empty_like(p1)
    covered = [False] * n_dim
    n_blocks = len(block_slices)

    picks_from_p2: list[bool] = [float(torch.rand((), generator=rng).item()) < 0.5 for _ in range(n_blocks)]
    if force_mix and n_blocks >= 2:
        if all(picks_from_p2):
            picks_from_p2[int(torch.randint(0, n_blocks, (1,), generator=rng).item())] = False
        elif not any(picks_from_p2):
            picks_from_p2[int(torch.randint(0, n_blocks, (1,), generator=rng).item())] = True

    def _blend_indices(idxs: slice | list[int], *, whole_only: bool, use_p2: bool) -> None:
        s1 = p1[idxs]
        s2 = p2[idxs]
        if whole_only:
            child[idxs] = s2 if use_p2 else s1
            return
        u_mode = float(torch.rand((), generator=rng).item())
        p_ws = float(whole_swap_prob)
        p_gu = float(gene_uniform_prob)
        if u_mode < p_ws:
            child[idxs] = s2 if use_p2 else s1
        elif p_gu > 0.0 and u_mode < p_ws + p_gu:
            mask_p2 = torch.rand(s1.shape, generator=rng) < 0.5
            child[idxs] = torch.where(mask_p2, s2, s1)
        else:
            lo = torch.minimum(s1, s2)
            diff = torch.abs(s1 - s2)
            u_blx = torch.rand(s1.shape, generator=rng, dtype=s1.dtype) * (1.0 + 2.0 * float(alpha_blx)) - float(alpha_blx)
            child[idxs] = lo + u_blx * diff

    for bi, sl in enumerate(block_slices):
        for idx in range(*sl.indices(n_dim)):
            covered[idx] = True
        _blend_indices(sl, whole_only=(bi in whole_set), use_p2=picks_from_p2[bi])

    leftover = [i for i, flag in enumerate(covered) if not flag]
    if leftover:
        _blend_indices(leftover, whole_only=False, use_p2=(float(torch.rand((), generator=rng).item()) < 0.5))
    return child


def ga_de_step(
    x_cur: torch.Tensor,
    x_pbest: torch.Tensor,
    x_r1: torch.Tensor,
    x_r2: torch.Tensor,
    *,
    scale_std: torch.Tensor,
    step_mult: float = 1.0,
    max_step_mult: float = 4.0,
    d_idx: int | None = 0,
    rng: torch.Generator,
) -> torch.Tensor:
    """Safe clamped `current-to-pbest/1` differential jump (prevents unbounded exponential blow-up)."""
    n_dim = int(x_cur.numel())
    f1 = float(0.30 + 0.60 * float(torch.rand((), generator=rng).item()))
    f2 = float(0.25 + 0.65 * float(torch.rand((), generator=rng).item()))
    cr = float(0.35 + 0.55 * float(torch.rand((), generator=rng).item()))
    delta = (f1 * (x_pbest - x_cur) + f2 * (x_r1 - x_r2)) * float(step_mult)
    cap = scale_std * float(max_step_mult)
    delta = torch.clamp(delta, -cap, cap)
    if d_idx is not None and 0 <= int(d_idx) < n_dim:
        delta[int(d_idx)] = torch.clamp(delta[int(d_idx)], -1.2, 1.2)
    mask = torch.rand((n_dim,), generator=rng) < cr
    mask[int(torch.randint(0, n_dim, (1,), generator=rng).item())] = True
    out = x_cur.clone()
    out[mask] = out[mask] + delta[mask]
    return out


def ga_cauchy_jump(
    parent: torch.Tensor,
    *,
    block_slices: tuple[slice, ...],
    core_block_indices: tuple[int, ...] = (),
    scale_std: torch.Tensor,
    step_mult: float = 1.0,
    max_jump_mult: float = 8.0,
    d_idx: int | None = 0,
    rng: torch.Generator,
) -> torch.Tensor:
    """Pure-parent truncated Cauchy heavy-tail cross-basin jump (zero BLX contraction)."""
    n_dim = int(parent.numel())
    out = parent.clone()
    n_blocks = len(block_slices)
    if n_blocks == 0:
        selected_indices = list(range(n_dim))
    else:
        core_set = [i for i in core_block_indices if 0 <= int(i) < n_blocks]
        n_pick = 1 if float(torch.rand((), generator=rng).item()) < 0.55 else min(2, n_blocks)
        chosen_blocks: list[int] = []
        for _ in range(n_pick):
            if core_set and float(torch.rand((), generator=rng).item()) < 0.65:
                bi = core_set[int(torch.randint(0, len(core_set), (1,), generator=rng).item())]
            else:
                bi = int(torch.randint(0, n_blocks, (1,), generator=rng).item())
            if bi not in chosen_blocks:
                chosen_blocks.append(bi)
        selected_indices = []
        for bi in chosen_blocks:
            selected_indices.extend(range(*block_slices[bi].indices(n_dim)))
        if not selected_indices:
            selected_indices = list(range(n_dim))

    idx_t = torch.tensor(selected_indices, dtype=torch.long)
    k_sel = int(idx_t.numel())
    # Keep at least 1 gene active; within chosen block(s) mutate ~45% of coordinates heavily
    m_local = torch.rand((k_sel,), generator=rng) < 0.45
    if not bool(m_local.any().item()):
        m_local[int(torch.randint(0, k_sel, (1,), generator=rng).item())] = True
    u_c = torch.rand((k_sel,), generator=rng, dtype=torch.float32).clamp(0.02, 0.98)
    cauchy_raw = torch.tan(math.pi * (u_c - 0.5))
    jump = cauchy_raw * (scale_std[idx_t] * (0.85 * float(step_mult)))
    cap = scale_std[idx_t] * float(max_jump_mult)
    jump = torch.clamp(jump, -cap, cap)
    active_idx = idx_t[m_local]
    active_jump = jump[m_local]
    if d_idx is not None:
        d_mask = active_idx == int(d_idx)
        if bool(d_mask.any().item()):
            active_jump = torch.where(d_mask, torch.clamp(active_jump, -1.2, 1.2), active_jump)
    out[active_idx] = out[active_idx] + active_jump
    return out


def ga_obl_reflect(
    elite: torch.Tensor,
    box_low: torch.Tensor,
    box_high: torch.Tensor,
    *,
    d_idx: int | None = 0,
    d_low: float = math.log(2.0),
    d_high: float = math.log(48.0),
    rng: torch.Generator,
) -> torch.Tensor:
    """Box-based Opposition-Based Learning reflection (zero handcrafted prior center)."""
    u = 0.5 + 0.5 * torch.rand(elite.shape, generator=rng, dtype=elite.dtype)
    refl = box_low + box_high - elite
    mid = 0.5 * (box_low + box_high)
    out = mid + u * (refl - mid)
    if d_idx is not None and 0 <= int(d_idx) < int(elite.numel()):
        out[int(d_idx)] = torch.clamp(out[int(d_idx)], float(d_low), float(d_high))
    return out


def ga_select_island_survivors(
    candidates: list[dict[str, Any]],
    *,
    target_n: int,
    gen_idx: int,
    evo_gens: int,
    stagnation: int,
    rng: torch.Generator,
    elite_frac: float = 0.125,
    inferior_frac: float = 0.125,
    newcomer_frac: float = 0.0833,
    dedup_tol: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    """4-layer noise-robust island selection: verified elites + tournament + scale-normalized Boltzmann + newcomer protection."""
    valid = [c for c in candidates if float(c["last"]) > -1e5 and bool(torch.isfinite(c["x"]).all().item())]
    if not valid:
        return [], {"t_temp": 0.05, "boltz_acc": 0, "newc_acc": 0, "n_valid": 0}

    valid.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
    unique_valid: list[dict[str, Any]] = []
    if len(valid) == 1:
        unique_valid.append(valid[0])
    elif len(valid) > 1:
        tol = float(dedup_tol)
        xs = torch.stack([e["x"].detach().to(dtype=torch.float32) for e in valid], dim=0)
        dmat = torch.cdist(xs, xs, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()
        kept_idx: list[int] = []
        for i, ent in enumerate(valid):
            row = dmat[i]
            if not kept_idx or all(float(row[k]) > tol for k in kept_idx):
                kept_idx.append(i)
                unique_valid.append(ent)

    pool = list(unique_valid)
    t_n = max(4, int(target_n))
    n_elite = min(t_n, max(2, int(round(float(elite_frac) * t_n))))
    n_newc = min(max(0, t_n - n_elite), max(2, int(round(float(newcomer_frac) * t_n)))) if gen_idx > 0 else 0
    n_inf = min(max(0, t_n - n_elite - n_newc), max(1, int(round(float(inferior_frac) * t_n))))
    n_tourn = max(0, t_n - n_elite - n_newc - n_inf)

    # Layer 1: Hard elites strictly prefer verified multi-gen parents (age >= 1) ranked by EMA
    verified = [e for e in pool if int(e["age"]) >= 1]
    verified.sort(key=lambda e: float(e["ema"]), reverse=True)
    selected: list[dict[str, Any]] = []
    chosen_ids: set[int] = set()
    for ent in verified[:n_elite]:
        selected.append(ent)
        chosen_ids.add(id(ent))
    if len(selected) < n_elite:
        for ent in pool:
            if len(selected) >= n_elite:
                break
            if id(ent) not in chosen_ids:
                selected.append(ent)
                chosen_ids.add(id(ent))

    rem = [e for e in pool if id(e) not in chosen_ids]

    # Layer 2: Newcomer exploration protection (top age==0 offspring by raw current score)
    newc_acc = 0
    if n_newc > 0 and rem:
        newcomers = [e for e in rem if int(e["age"]) == 0]
        newcomers.sort(key=lambda e: float(e["last"]), reverse=True)
        for ent in newcomers[:n_newc]:
            selected.append(ent)
            chosen_ids.add(id(ent))
            newc_acc += 1
        rem = [e for e in rem if id(e) not in chosen_ids]

    # Layer 3: Probabilistic k=3 tournament selection on rank_sc
    for _ in range(n_tourn):
        if not rem:
            break
        pick_idx, pick_ent = ga_tournament_pick(rem, k=3, rng=rng)
        selected.append(pick_ent)
        rem.pop(pick_idx)

    # Layer 4: Scale-normalized Boltzmann inferior acceptance (adapts automatically to score spread & stagnation)
    top_half = pool[: max(2, len(pool) // 2)]
    top_scores = [float(e["rank_sc"]) for e in top_half]
    sigma_pop = float(np.std(top_scores)) if len(top_scores) >= 2 else 0.03
    prog = float(gen_idx) / float(max(1, int(evo_gens)))
    tau_base = 0.55 + 1.15 * max(0.0, min(1.0, 1.0 - prog))
    tau_eff = min(2.2, tau_base * (1.0 + 0.04 * min(20, int(stagnation))))
    t_eff = max(0.015, tau_eff * max(sigma_pop, 0.02))
    s_ref = min((float(e["rank_sc"]) for e in selected), default=0.0)
    boltz_acc = 0

    if rem and len(selected) < t_n:
        perm_rem = torch.randperm(len(rem), generator=rng).tolist()
        kept_idx: set[int] = set()
        for r_i in perm_rem:
            if len(selected) >= t_n:
                break
            delta_s = min(0.0, float(rem[r_i]["rank_sc"]) - s_ref)
            p_acc = math.exp(max(-60.0, delta_s / max(1e-6, t_eff)))
            if float(torch.rand((), generator=rng).item()) < p_acc:
                selected.append(rem[r_i])
                kept_idx.add(r_i)
                boltz_acc += 1
        rem = [e for idx, e in enumerate(rem) if idx not in kept_idx]

    while len(selected) < t_n and rem:
        pick_idx, pick_ent = ga_tournament_pick(rem, k=3, rng=rng)
        selected.append(pick_ent)
        rem.pop(pick_idx)

    while len(selected) < t_n:
        clone_src = selected[len(selected) % len(selected)]
        selected.append(dict(clone_src, x=clone_src["x"].clone()))

    return selected[:t_n], {
        "t_temp": round(t_eff, 4),
        "boltz_acc": int(boltz_acc),
        "newc_acc": int(newc_acc),
        "n_valid": len(valid),
    }


def _clone_ga_entry(ent: dict[str, Any]) -> dict[str, Any]:
    return {
        "x": ent["x"].to(dtype=torch.float32).clone(),
        "ema": float(ent["ema"]),
        "last": float(ent["last"]),
        "age": int(ent["age"]),
        "rank_sc": float(ent["rank_sc"]),
    }


def run_metaheuristic_ga(
    *,
    arm_tag: str,
    banner_title: str,
    world_tag: str = "ep3_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 192,
    n_dev: int = 4,
    n_islands: int = 4,
    migrate_every: int = 10,
    era_len: int = 2400,
    input_mode: str = "pulse",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    block_slices: tuple[slice, ...],
    core_block_indices: tuple[int, ...] = (0, 1, 2),
    whole_block_indices: tuple[int, ...] = (),
    force_mix: bool = False,
    d_idx: int | None = 0,
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
    val_dev_seeds: tuple[int, ...] | list[int],
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]],
    eval_batch_fn: Callable[[torch.Tensor, Any, list[int], int], torch.Tensor],
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]],
    guard_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    custom_offspring_fn: Callable[[list[dict[str, Any]], int, torch.Generator], list[torch.Tensor]] | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """4-Island Global+Local Metaheuristic GA (zero-prior wide LHS + 4-track breeding + stagnation escape)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = torch.Generator(device="cpu").manual_seed(41_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    low = init_low.to(dtype=torch.float32).clone()
    high = init_high.to(dtype=torch.float32).clone()
    n_dim = int(low.numel())
    scale_std = make_bounds_scale(low, high)
    pop_size = max(16, int(n_pop))
    eff_islands = int(n_islands)
    if pop_size < 16:
        eff_islands = 1
    elif pop_size < eff_islands * 8:
        eff_islands = max(1, pop_size // 8)
    base_isl_sz = pop_size // eff_islands
    isl_sizes = [base_isl_sz + (1 if i < (pop_size % eff_islands) else 0) for i in range(eff_islands)]
    n_total = 2 * pop_size

    def _post_vec(v: torch.Tensor) -> torch.Tensor:
        out = v
        if guard_fn is not None:
            out = guard_fn(out)
        if canonicalize_fn is not None:
            out = canonicalize_fn(out)
        return out

    def _sample_fresh(count: int) -> torch.Tensor:
        xs = sample_wide_lhs(count, low, high, rng=rng)
        if guard_fn is not None or canonicalize_fn is not None:
            xs = torch.stack([_post_vec(xs[i]) for i in range(count)], dim=0)
        return xs

    val_stream = build_v9_stream(world_tag, val_dev_seeds, split="dev", era_len=era_len, device=device)

    resumed_st: dict[str, Any] | None = None
    if state_out is not None and state_out.is_file():
        st_cand = torch.load(state_out, map_location="cpu", weights_only=False)
        if (
            st_cand.get("ga_version") == "meta4i_v2"
            and st_cand.get("arm", "") == arm_tag
            and int(st_cand.get("n_pop", -1)) == pop_size
            and int(st_cand.get("n_islands", -1)) == eff_islands
            and int(st_cand.get("era_len", -1)) == int(era_len)
            and st_cand.get("world_tag") == world_tag
            and st_cand.get("input_mode", "pulse") == input_mode
            and int(st_cand.get("dim", -1)) == n_dim
            and int(st_cand.get("train_seed", -1)) == int(train_seed)
            and isinstance(st_cand.get("gen0_stats"), dict)
        ):
            resumed_st = st_cand

    if resumed_st is not None:
        gen0_stats = dict(resumed_st["gen0_stats"])
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        islands = [[_clone_ga_entry(e) for e in isl] for isl in resumed_st["islands"]]
        isl_best_ema = list(resumed_st["isl_best_ema"])
        isl_stag = list(resumed_st["isl_stag"])
        isl_step = list(resumed_st["isl_step"])
        hof = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st["hof"]]
        dev_trace = list(resumed_st["dev_trace"])
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st["gen_times"])
        rng.set_state(resumed_st["rng_state"])
        start_gen = int(resumed_st["last_gen"]) + 1
        print(f"\nResumed [{arm_tag} | meta4i_v2 | {world_tag} era={era_len} pop={pop_size} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)
    else:
        x0_pop = _sample_fresh(n_total).to(dtype=torch.float32)
        stream_0 = build_v9_stream(world_tag, dynamic_dev_seeds_fn(train_seed, 0, n_dev), split="dev", era_len=era_len, device=device)
        sc0 = eval_batch_fn(x0_pop, stream_0, [6_000 + int(train_seed) * 100], 0)
        gen0_valid = torch.sort(sc0[sc0 > -1e5], descending=True).values
        gen0_stats = {
            "center": round(float(sc0[0].item()), 5),
            "min": round(float(gen0_valid[-1].item()), 5) if gen0_valid.numel() > 0 else -1e6,
            "median": round(float(torch.median(gen0_valid).item()), 5) if gen0_valid.numel() > 0 else -1e6,
            "max": round(float(gen0_valid[0].item()), 5) if gen0_valid.numel() > 0 else -1e6,
            "top5": [round(float(v), 5) for v in gen0_valid[:5].tolist()],
        }

        islands = []
        isl_best_ema = []
        isl_stag = []
        isl_step = []
        cursor = 0
        for ii, sz in enumerate(isl_sizes):
            seg_n = 2 * sz
            seg_entries = [
                {
                    "x": x0_pop[cursor + j].clone(),
                    "ema": float(sc0[cursor + j].item()),
                    "last": float(sc0[cursor + j].item()),
                    "age": 0,
                    "rank_sc": float(sc0[cursor + j].item()),
                }
                for j in range(seg_n)
            ]
            cursor += seg_n
            kept, _ = ga_select_island_survivors(seg_entries, target_n=sz, gen_idx=0, evo_gens=evo_gens, stagnation=0, rng=rng)
            if len(kept) < sz:
                fb = _sample_fresh(sz - len(kept))
                for k_f in range(fb.shape[0]):
                    kept.append({"x": fb[k_f].clone(), "ema": -1e6, "last": -1e6, "age": 0, "rank_sc": -1e6})
            islands.append(kept[:sz])
            # Initialize stagnation tracker at random baseline (-0.50), NOT noisy 1-eval gen-0 coin-flip max
            isl_best_ema.append(-0.50)
            isl_stag.append(0)
            isl_step.append(1.0)

        best0_idx = int(torch.argmax(sc0).item())
        init_best_dyn_dev = round(float(sc0[best0_idx].item()), 5)
        hof = []
        if float(sc0[best0_idx].item()) > -1e5:
            hof.append((float(sc0[best0_idx].item()), x0_pop[best0_idx].clone()))
        dev_trace = [round(float(sc0[best0_idx].item()), 4)]
        gen_log = []
        gen_times = []
        start_gen = 1

    print(
        f"\n=== {banner_title} [META4I-GA | islands={eff_islands} | pop={pop_size}+off={pop_size}={n_total} | "
        f"era={era_len} (T={3 * int(era_len)}) | dim={n_dim} | gens={evo_gens} | seed={train_seed} | "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}] ===",
        flush=True,
    )
    print(
        f"  [{arm_tag} s{train_seed}] gen=  0 | wide-LHS init max={gen0_stats['max']:+.4f} "
        f"med={gen0_stats['median']:+.4f} min={gen0_stats['min']:+.4f}",
        flush=True,
    )

    last_t_temp = 0.05
    d_lo_val = float(low[int(d_idx)].item()) if d_idx is not None else 0.0
    d_hi_val = float(high[int(d_idx)].item()) if d_idx is not None else 4.0

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()

        # Ring migration across islands every `migrate_every` generations (top 2 verified elites)
        if eff_islands > 1 and migrate_every > 0 and gen_idx > 1 and (gen_idx % int(migrate_every) == 0):
            migrants: list[list[dict[str, Any]]] = []
            for isl in islands:
                ver = sorted([e for e in isl if float(e["last"]) > -1e5], key=lambda e: float(e["ema"]), reverse=True)
                migrants.append([_clone_ga_entry(e) for e in ver[:2]])
            for ii in range(eff_islands):
                src_m = migrants[(ii - 1) % eff_islands]
                if not src_m:
                    continue
                islands[ii].sort(key=lambda e: float(e["rank_sc"]), reverse=True)
                for k_m, mig in enumerate(src_m):
                    if len(islands[ii]) > k_m + 2:
                        islands[ii][-(k_m + 1)] = mig

        parent_blocks: list[torch.Tensor] = []
        offspring_blocks: list[torch.Tensor] = []
        for ii, isl in enumerate(islands):
            sz = isl_sizes[ii]
            p_stack = torch.stack([e["x"] for e in isl], dim=0)
            parent_blocks.append(p_stack)

            valid_isl = [e for e in isl if float(e["last"]) > -1e5] or list(isl)
            valid_isl.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
            v_stack = torch.stack([e["x"] for e in valid_isl], dim=0)
            box_lo = torch.minimum(low, v_stack.min(dim=0).values)
            box_hi = torch.maximum(high, v_stack.max(dim=0).values)

            stag = int(isl_stag[ii])
            step_s = float(isl_step[ii])
            if stag >= 10:
                p_a, p_b, p_c, p_d = 0.20, 0.20, 0.38, 0.22
            else:
                p_a, p_b, p_c, p_d = 0.35, 0.25, 0.25, 0.15

            off_list: list[torch.Tensor] = []
            if custom_offspring_fn is not None:
                custom_children = custom_offspring_fn(valid_isl, ii, rng)
                for cc in custom_children:
                    if len(off_list) < sz:
                        off_list.append(_post_vec(cc))

            rem_off = sz - len(off_list)
            n_d = max(1, int(round(rem_off * p_d)))
            n_imm = max(1, n_d // 2)
            imm_pool = _sample_fresh(n_imm)
            imm_cursor = 0

            pbest_k = max(2, int(round(0.20 * len(valid_isl))))
            for k_o in range(rem_off):
                u_tr = float(torch.rand((), generator=rng).item())
                if k_o < n_imm:
                    # Track D1: Fresh global wide-LHS immigrant
                    child = imm_pool[imm_cursor]
                    imm_cursor += 1
                elif k_o < n_d:
                    # Track D2: Island-box Opposition-Based Learning reflection around an elite
                    e_src = valid_isl[int(torch.randint(0, min(pbest_k, len(valid_isl)), (1,), generator=rng).item())]["x"]
                    child = ga_obl_reflect(e_src, box_lo, box_hi, d_idx=d_idx, d_low=d_lo_val, d_high=d_hi_val, rng=rng)
                elif u_tr < (p_a / max(1e-6, p_a + p_b + p_c)):
                    # Track A: Functional-block BLX-0.50 (or whole-block MLP swap) + gentle LOCAL refinement
                    i1, p1_e = ga_tournament_pick(valid_isl, k=3, rng=rng)
                    _, p2_e = ga_tournament_pick(valid_isl, k=3, rng=rng, exclude_idx=i1)
                    child = ga_crossover_blocks(
                        p1_e["x"], p2_e["x"], block_slices=block_slices, whole_block_indices=whole_block_indices,
                        p_cross=0.85, alpha_blx=0.50, force_mix=force_mix, rng=rng,
                    )
                    loc_mult = 0.20 if stag < 12 else 0.30
                    child = ga_mutate(child, scale_std=scale_std, scale_mult=loc_mult, p_mut_gene=0.12, rng=rng)
                elif u_tr < ((p_a + p_b) / max(1e-6, p_a + p_b + p_c)):
                    # Track B: Safe clamped DE current-to-pbest/1 directional jump
                    _, cur_e = ga_tournament_pick(valid_isl, k=2, rng=rng)
                    pb_e = valid_isl[int(torch.randint(0, min(pbest_k, len(valid_isl)), (1,), generator=rng).item())]
                    r1_e = valid_isl[int(torch.randint(0, len(valid_isl), (1,), generator=rng).item())]
                    r2_e = valid_isl[int(torch.randint(0, len(valid_isl), (1,), generator=rng).item())]
                    child = ga_de_step(
                        cur_e["x"], pb_e["x"], r1_e["x"], r2_e["x"],
                        scale_std=scale_std, step_mult=min(1.5, step_s), max_step_mult=4.0, d_idx=d_idx, rng=rng,
                    )
                else:
                    # Track C: Pure-parent truncated Cauchy heavy-tail cross-basin jump
                    _, par_e = ga_tournament_pick(valid_isl, k=3, rng=rng)
                    child = ga_cauchy_jump(
                        par_e["x"], block_slices=block_slices, core_block_indices=core_block_indices,
                        scale_std=scale_std, step_mult=min(1.8, step_s), max_jump_mult=6.0, d_idx=d_idx, rng=rng,
                    )
                off_list.append(_post_vec(child))
            offspring_blocks.append(torch.stack(off_list, dim=0))

        parent_x = torch.cat(parent_blocks, dim=0).to(dtype=torch.float32)
        offspring_x = torch.cat(offspring_blocks, dim=0).to(dtype=torch.float32)
        cand_x = torch.cat([parent_x, offspring_x], dim=0).to(dtype=torch.float32)
        assert int(cand_x.shape[0]) == n_total

        stream_g = build_v9_stream(
            world_tag, dynamic_dev_seeds_fn(train_seed, gen_idx, n_dev), split="dev", era_len=era_len, device=device
        )
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        scores = eval_batch_fn(cand_x, stream_g, b_seeds_g, gen_idx)

        # Update each island independently with 4-layer noise-robust survivor selection + stagnation adaptation
        p_off = 0
        o_off = pop_size
        tot_boltz = 0
        tot_newc = 0
        t_temps: list[float] = []
        restarts = 0

        for ii, sz in enumerate(isl_sizes):
            isl = islands[ii]
            joint_isl: list[dict[str, Any]] = []
            for j in range(sz):
                sp = float(scores[p_off + j].item())
                if sp > -1e5:
                    old_e = isl[j]
                    new_age = int(old_e["age"]) + 1
                    alpha_a = max(0.25, 1.0 / float(new_age + 1))
                    old_ema = float(old_e["ema"]) if float(old_e["ema"]) > -1e5 else sp
                    ema_new = (1.0 - alpha_a) * old_ema + alpha_a * sp
                    joint_isl.append({"x": old_e["x"].clone(), "ema": ema_new, "last": sp, "age": new_age, "rank_sc": ema_new})
            for j in range(sz):
                sj = float(scores[o_off + j].item())
                if sj > -1e5:
                    # Mild 0.5-sigma LCB conservatism on 1-eval newcomers so coin flips don't steal verified thrones
                    joint_isl.append({"x": offspring_blocks[ii][j].clone(), "ema": sj, "last": sj, "age": 0, "rank_sc": sj - 0.012})
            p_off += sz
            o_off += sz

            new_isl, st_i = ga_select_island_survivors(
                joint_isl, target_n=sz, gen_idx=gen_idx, evo_gens=evo_gens, stagnation=isl_stag[ii], rng=rng,
            )
            if new_isl:
                islands[ii] = new_isl
            tot_boltz += int(st_i["boltz_acc"])
            tot_newc += int(st_i["newc_acc"])
            t_temps.append(float(st_i["t_temp"]))

            # Per-island stagnation & step-scale self-adaptation (verified multi-gen elites only)
            ver_i = [e for e in islands[ii] if int(e["age"]) >= 2 and float(e["last"]) > -1e5]
            if not ver_i:
                ver_i = [e for e in islands[ii] if int(e["age"]) >= 1 and float(e["last"]) > -1e5]
            cur_best_ema = max((float(e["ema"]) for e in ver_i), default=isl_best_ema[ii])
            if cur_best_ema >= isl_best_ema[ii] + 0.010:
                isl_best_ema[ii] = cur_best_ema
                isl_stag[ii] = 0
                isl_step[ii] = max(0.65, float(isl_step[ii]) * 0.92)
            else:
                isl_best_ema[ii] = max(isl_best_ema[ii], cur_best_ema)
                isl_stag[ii] += 1
                if isl_stag[ii] >= 12:
                    isl_step[ii] = min(1.80, float(isl_step[ii]) * 1.06)
                # Dead-island partial soft restart only if truly trapped near random floor for >= 35 gens
                if isl_stag[ii] >= 35 and isl_best_ema[ii] < -0.45 and sz > 4:
                    islands[ii].sort(key=lambda e: float(e["ema"]), reverse=True)
                    keep_top = islands[ii][:3]
                    fb_n = sz - len(keep_top)
                    fb_x = _sample_fresh(fb_n)
                    islands[ii] = keep_top + [
                        {"x": fb_x[k].clone(), "ema": -0.50, "last": -0.50, "age": 0, "rank_sc": -0.51}
                        for k in range(fb_n)
                    ]
                    isl_stag[ii] = 0
                    isl_step[ii] = 1.15
                    restarts += 1

        last_t_temp = float(np.mean(t_temps)) if t_temps else 0.05
        all_pop = [e for isl in islands for e in isl]
        all_pop_sorted = sorted(all_pop, key=lambda e: (1 if int(e["age"]) >= 1 else 0, float(e["ema"])), reverse=True)

        valid_all = scores > -1e5
        n_valid_all = int(valid_all.sum().item())
        best_sc_cur = float(scores[valid_all].max().item()) if n_valid_all > 0 else float(scores.max().item())
        best_idx_cur = int(torch.argmax(scores).item())
        if best_sc_cur > -1e5:
            g_win = cand_x[best_idx_cur].detach().cpu().clone()
            if all(float(torch.norm(g_win - hg, p=2).item()) > 1e-3 for _, hg in hof):
                hof.append((best_sc_cur, g_win))
                hof.sort(key=lambda item: item[0], reverse=True)
                hof = hof[:12]

        dev_trace.append(round(best_sc_cur, 4))
        gen_times.append(time.perf_counter() - tg0)

        if gen_idx == 1 or gen_idx == evo_gens or (log_every > 0 and gen_idx % int(log_every) == 0):
            pop_stack = torch.stack([e["x"] for e in all_pop], dim=0)
            rep_ent = all_pop_sorted[0]
            rep_x = rep_ent["x"]
            extra_fields, extra_str = decode_summary_fn(rep_x, pop_stack)
            pop_mean_sc = (
                float(np.mean([float(e["last"]) for e in all_pop if float(e["last"]) > -1e5]))
                if any(float(e["last"]) > -1e5 for e in all_pop)
                else best_sc_cur
            )
            p_abs_max = round(float(pop_stack.abs().max().item()), 3)
            elite_best_ema = float(rep_ent["ema"])
            mean_step = round(float(np.mean(isl_step)), 3)
            max_stag = int(max(isl_stag))
            g_entry: dict[str, Any] = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "mean_score": round(pop_mean_sc, 5),
                "elite_ema": round(elite_best_ema, 5),
                "best_cur": round(best_sc_cur, 5),
                "valid_cnt": n_valid_all,
                "total_cnt": n_total,
                "t_temp": round(last_t_temp, 4),
                "boltz_acc": int(tot_boltz),
                "newc_acc": int(tot_newc),
                "step_scale": mean_step,
                "max_stag": max_stag,
                "restarts": int(restarts),
                "pop_abs_max": p_abs_max,
                **extra_fields,
            }
            gen_log.append(g_entry)
            rst_str = f" rst={restarts}" if restarts > 0 else ""
            print(
                f"  [{arm_tag} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | "
                f"elite={elite_best_ema:+.4f}(a{int(rep_ent['age'])}) popM={pop_mean_sc:+.4f} best={best_sc_cur:+.4f} | "
                f"v={n_valid_all}/{n_total} T={last_t_temp:.3f} b={tot_boltz:2d} n={tot_newc:2d} sc={mean_step:.2f} stg={max_stag:2d}{rst_str} | "
                f"{extra_str} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                payload: dict[str, Any] = {
                    "ga_version": "meta4i_v2",
                    "optimizer": "ga",
                    "arm": arm_tag,
                    "world_tag": world_tag,
                    "input_mode": input_mode,
                    "train_seed": int(train_seed),
                    "n_pop": int(pop_size),
                    "n_islands": int(eff_islands),
                    "era_len": int(era_len),
                    "dim": int(n_dim),
                    "evo_gens": int(evo_gens),
                    "last_gen": gen_idx,
                    "islands": islands,
                    "isl_best_ema": isl_best_ema,
                    "isl_stag": isl_stag,
                    "isl_step": isl_step,
                    "hof": hof,
                    "dev_trace": dev_trace,
                    "gen_log": gen_log,
                    "gen_times": gen_times,
                    "gen0_stats": gen0_stats,
                    "init_best_dyn_dev": init_best_dyn_dev,
                    "rng_state": rng.get_state(),
                }
                if resume_meta:
                    payload.update(resume_meta)
                torch.save(payload, tmp_p)
                os.replace(tmp_p, state_out)

    # Final validation on held-out VAL_DEV_SEEDS across top island elites + HoF
    cand_pool: list[torch.Tensor] = []
    for isl in islands:
        ver_i = sorted([e for e in isl if float(e["last"]) > -1e5], key=lambda e: float(e["ema"]), reverse=True)
        cand_pool.extend(e["x"] for e in ver_i[:3])
    cand_pool.extend(g for _, g in hof[:10])
    if not cand_pool and all_pop:
        cand_pool.append(all_pop[0]["x"])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        c_p = _post_vec(c)
        if torch.isfinite(c_p).all() and all(float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c_p)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_batch_fn(cand_stack, val_stream, val_b_seeds, int(evo_gens) + 1)
    win_idx = int(torch.argmax(val_scores).item())
    selected = _post_vec(cand_stack[win_idx].detach().cpu())
    t_end = time.perf_counter()

    return selected, {
        "ga_version": "meta4i_v2",
        "optimizer": "ga",
        "arm": arm_tag,
        "world_tag": world_tag,
        "input_mode": input_mode,
        "train_seed": int(train_seed),
        "n_pop": int(pop_size),
        "n_islands": int(eff_islands),
        "era_len": int(era_len),
        "evo_gens": int(evo_gens),
        "worker_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "gen0_stats": gen0_stats,
        "init_best_dyn_dev": init_best_dyn_dev,
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "ga_final_t_temp": round(float(last_t_temp), 4),
        "dyn_dev_trace": dev_trace,
        "gen_log": gen_log,
    }


# ---------------------------------------------------------------------------
# Pure Textbook Real-Coded Genetic Algorithm (Zero Extra Heuristics / Zero SA)
# ---------------------------------------------------------------------------

def textbook_tournament_select(
    scores: torch.Tensor,
    valid_indices: list[int],
    *,
    k: int = 3,
    exclude_idx: int | None = None,
    rng: torch.Generator,
) -> int:
    """Standard deterministic k-tournament selection (always picks highest fitness among k random draws)."""
    cand = [i for i in valid_indices if i != exclude_idx] if exclude_idx is not None else list(valid_indices)
    if not cand:
        cand = list(valid_indices)
    k_eff = min(max(1, int(k)), len(cand))
    perm = torch.randperm(len(cand), generator=rng)[:k_eff].tolist()
    chosen = [cand[p] for p in perm]
    return max(chosen, key=lambda idx: float(scores[idx].item()))


def textbook_sbx_crossover(
    p1: torch.Tensor,
    p2: torch.Tensor,
    *,
    p_cross: float = 0.85,
    eta_c: float = 5.0,
    block_slices: tuple[slice, ...] = (),
    whole_block_indices: tuple[int, ...] = (),
    force_mix: bool = False,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Textbook Simulated Binary Crossover (SBX) with optional whole-block uniform swap for MLP puzzle blocks."""
    if not force_mix and float(torch.rand((), generator=rng).item()) >= float(p_cross):
        return p1.clone(), p2.clone()

    n_dim = int(p1.numel())
    u = torch.rand((n_dim,), generator=rng, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    exp_p = 1.0 / (float(eta_c) + 1.0)
    beta = torch.where(u <= 0.5, (2.0 * u).pow(exp_p), (0.5 / (1.0 - u)).pow(exp_p))
    c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)

    # Standard SBX applies recombination per coordinate with prob 0.5 (preserves untouched genes)
    keep_mask = torch.rand((n_dim,), generator=rng) < 0.5
    c1 = torch.where(keep_mask, p1, c1)
    c2 = torch.where(keep_mask, p2, c2)

    # Preserve indivisible MLP blocks via textbook whole-block uniform crossover
    whole_set = [int(bi) for bi in whole_block_indices if 0 <= int(bi) < len(block_slices)]
    if whole_set:
        swaps = [float(torch.rand((), generator=rng).item()) < 0.5 for _ in whole_set]
        if force_mix and len(swaps) >= 2:
            if all(swaps):
                swaps[int(torch.randint(0, len(swaps), (1,), generator=rng).item())] = False
            elif not any(swaps):
                swaps[int(torch.randint(0, len(swaps), (1,), generator=rng).item())] = True
        for bi, do_swap in zip(whole_set, swaps):
            sl = block_slices[bi]
            if do_swap:
                c1[sl] = p2[sl]
                c2[sl] = p1[sl]
            else:
                c1[sl] = p1[sl]
                c2[sl] = p2[sl]
    return c1, c2


def textbook_gaussian_mutate(
    child: torch.Tensor,
    *,
    scale_std: torch.Tensor,
    p_mut: float,
    mut_sigma: float = 0.15,
    rng: torch.Generator,
) -> torch.Tensor:
    """Textbook small-probability zero-mean Gaussian mutation (fixed gentle scale, no annealing/Cauchy)."""
    n_dim = int(child.numel())
    mask = torch.rand((n_dim,), generator=rng) < float(p_mut)
    if not bool(mask.any().item()):
        mask[int(torch.randint(0, n_dim, (1,), generator=rng).item())] = True
    noise = torch.randn((n_dim,), generator=rng, dtype=child.dtype) * (scale_std * float(mut_sigma))
    out = child.clone()
    out[mask] = out[mask] + noise[mask]
    return out


def run_textbook_ga(
    *,
    arm_tag: str,
    banner_title: str,
    world_tag: str = "ep3_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 192,
    n_dev: int = 4,
    era_len: int = 2400,
    input_mode: str = "pulse",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    block_slices: tuple[slice, ...] = (),
    whole_block_indices: tuple[int, ...] = (),
    force_mix: bool = False,
    elite_frac: float = 0.05,
    tournament_k: int = 3,
    p_cross: float = 0.85,
    eta_c: float = 5.0,
    p_mut: float | None = None,
    mut_sigma: float = 0.15,
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
    val_dev_seeds: tuple[int, ...] | list[int],
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]],
    eval_batch_fn: Callable[[torch.Tensor, Any, list[int], int], torch.Tensor],
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]],
    guard_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    custom_offspring_fn: Callable[[list[dict[str, Any]], int, torch.Generator], list[torch.Tensor]] | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Pure textbook generational Real-Coded Genetic Algorithm.

    Only the 5 textbook steps:
      1. Uniform random initialization in `[init_low, init_high]`
      2. Fitness evaluation of current population (size `n_pop`) on generation's dev worlds
      3. Elitism (carry top `elite_frac` unchanged into next generation, naturally re-evaluated next gen)
      4. Deterministic `k`-tournament selection + SBX (or whole-block MLP) crossover
      5. Fixed small-probability gentle Gaussian mutation + full generational replacement.
    Zero simulated annealing, zero Boltzmann temperature, zero islands, zero Cauchy/OBL/DE/immigrants/EMA.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = torch.Generator(device="cpu").manual_seed(41_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    low = init_low.to(dtype=torch.float32).clone()
    high = init_high.to(dtype=torch.float32).clone()
    n_dim = int(low.numel())
    scale_std = make_bounds_scale(low, high)
    pop_size = max(8, int(n_pop))
    n_elite = min(pop_size - 2, max(2, int(round(float(elite_frac) * pop_size))))
    eff_p_mut = float(p_mut) if p_mut is not None else float(min(0.10, max(0.02, 3.0 / float(max(1, n_dim)))))

    def _post_vec(v: torch.Tensor) -> torch.Tensor:
        out = v
        if guard_fn is not None:
            out = guard_fn(out)
        if canonicalize_fn is not None:
            out = canonicalize_fn(out)
        return out

    def _sample_uniform(count: int) -> torch.Tensor:
        u = torch.rand((int(count), n_dim), generator=rng, dtype=torch.float32)
        xs = low[None, :] + u * (high - low)[None, :]
        if guard_fn is not None or canonicalize_fn is not None:
            xs = torch.stack([_post_vec(xs[i]) for i in range(int(count))], dim=0)
        return xs

    val_stream = build_v9_stream(world_tag, val_dev_seeds, split="dev", era_len=era_len, device=device)

    resumed_st: dict[str, Any] | None = None
    if state_out is not None and state_out.is_file():
        st_cand = torch.load(state_out, map_location="cpu", weights_only=False)
        if (
            st_cand.get("ga_version") == "textbook_ga_v1"
            and st_cand.get("arm", "") == arm_tag
            and int(st_cand.get("n_pop", -1)) == pop_size
            and int(st_cand.get("era_len", -1)) == int(era_len)
            and st_cand.get("world_tag") == world_tag
            and st_cand.get("input_mode", "pulse") == input_mode
            and int(st_cand.get("dim", -1)) == n_dim
            and int(st_cand.get("train_seed", -1)) == int(train_seed)
        ):
            resumed_st = st_cand

    if resumed_st is not None:
        pop = resumed_st["pop"].to(dtype=torch.float32).clone()
        gen0_stats = dict(resumed_st["gen0_stats"])
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        hof = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st["hof"]]
        dev_trace = list(resumed_st["dev_trace"])
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st["gen_times"])
        rng.set_state(resumed_st["rng_state"])
        start_gen = int(resumed_st["last_gen"]) + 1
        print(f"\nResumed [{arm_tag} | textbook_ga_v1 | {world_tag} era={era_len} pop={pop_size} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)
    else:
        pop = _sample_uniform(pop_size)
        gen0_stats = {}
        init_best_dyn_dev = -1.0
        hof = []
        dev_trace = []
        gen_log = []
        gen_times = []
        start_gen = 1

    print(
        f"\n=== {banner_title} [TEXTBOOK-GA | pop={pop_size} elite={n_elite} k={tournament_k} "
        f"pc={p_cross:.2f} sbx_eta={eta_c:.1f} pm={eff_p_mut:.3f} sig={mut_sigma:.2f} | "
        f"era={era_len} (T={3 * int(era_len)}) | dim={n_dim} | gens={evo_gens} | seed={train_seed} | "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}] ===",
        flush=True,
    )

    last_ranked_pop = pop
    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()

        # 1) Evaluate current population on generation's dev worlds
        stream_g = build_v9_stream(
            world_tag, dynamic_dev_seeds_fn(train_seed, gen_idx, n_dev), split="dev", era_len=era_len, device=device
        )
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        scores = eval_batch_fn(pop, stream_g, b_seeds_g, gen_idx).detach().cpu().to(dtype=torch.float32)

        valid_mask = (scores > -1e5) & torch.isfinite(scores)
        valid_indices = [i for i in range(pop_size) if bool(valid_mask[i].item())]
        valid_indices.sort(key=lambda i: float(scores[i].item()), reverse=True)
        n_valid = len(valid_indices)

        if gen_idx == 1 and not gen0_stats:
            v_sc = scores[valid_indices] if valid_indices else scores
            gen0_stats = {
                "center": round(float(scores[0].item()), 5),
                "min": round(float(v_sc.min().item()), 5),
                "median": round(float(torch.median(v_sc).item()), 5),
                "max": round(float(v_sc.max().item()), 5),
                "top5": [round(float(v), 5) for v in v_sc[:5].tolist()],
            }
            init_best_dyn_dev = round(float(v_sc.max().item()), 5)

        if n_valid == 0:
            # Degenerate all-invalid fallback: reinitialize cleanly
            pop = _sample_uniform(pop_size)
            last_ranked_pop = pop
            gen_times.append(time.perf_counter() - tg0)
            continue

        best_idx = valid_indices[0]
        best_sc = float(scores[best_idx].item())
        mean_sc = float(scores[valid_indices].mean().item())
        med_sc = float(torch.median(scores[valid_indices]).item())
        last_ranked_pop = pop[valid_indices]

        # Lightweight Hall-of-Fame archive for final validation pool
        g_best = pop[best_idx].clone()
        if all(float(torch.norm(g_best - hg, p=2).item()) > 1e-3 for _, hg in hof):
            hof.append((best_sc, g_best))
            hof.sort(key=lambda item: item[0], reverse=True)
            hof = hof[:10]
        dev_trace.append(round(best_sc, 4))

        # 2) Elitism + 3) Tournament Selection + 4) SBX/Block Crossover + 5) Small-Prob Gaussian Mutation
        next_list: list[torch.Tensor] = [pop[idx].clone() for idx in valid_indices[:n_elite]]

        if custom_offspring_fn is not None:
            ranked_dicts = [{"x": pop[idx], "last": float(scores[idx].item())} for idx in valid_indices]
            for cc in custom_offspring_fn(ranked_dicts, 0, rng):
                if len(next_list) < pop_size:
                    next_list.append(_post_vec(cc))

        while len(next_list) < pop_size:
            i1 = textbook_tournament_select(scores, valid_indices, k=tournament_k, rng=rng)
            i2 = textbook_tournament_select(scores, valid_indices, k=tournament_k, exclude_idx=i1, rng=rng)
            c1, c2 = textbook_sbx_crossover(
                pop[i1], pop[i2],
                p_cross=p_cross, eta_c=eta_c,
                block_slices=block_slices, whole_block_indices=whole_block_indices,
                force_mix=force_mix, rng=rng,
            )
            c1 = _post_vec(textbook_gaussian_mutate(c1, scale_std=scale_std, p_mut=eff_p_mut, mut_sigma=mut_sigma, rng=rng))
            next_list.append(c1)
            if len(next_list) < pop_size:
                c2 = _post_vec(textbook_gaussian_mutate(c2, scale_std=scale_std, p_mut=eff_p_mut, mut_sigma=mut_sigma, rng=rng))
                next_list.append(c2)

        gen_times.append(time.perf_counter() - tg0)

        if gen_idx == 1 or gen_idx == evo_gens or (log_every > 0 and gen_idx % int(log_every) == 0):
            extra_fields, extra_str = decode_summary_fn(g_best, last_ranked_pop)
            p_abs_max = round(float(last_ranked_pop.abs().max().item()), 3)
            g_entry: dict[str, Any] = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "best_score": round(best_sc, 5),
                "mean_score": round(mean_sc, 5),
                "median_score": round(med_sc, 5),
                "valid_cnt": n_valid,
                "total_cnt": pop_size,
                "pop_abs_max": p_abs_max,
                **extra_fields,
            }
            gen_log.append(g_entry)
            print(
                f"  [{arm_tag} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | "
                f"best={best_sc:+.4f} mean={mean_sc:+.4f} med={med_sc:+.4f} | "
                f"v={n_valid}/{pop_size} | {extra_str} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                payload: dict[str, Any] = {
                    "ga_version": "textbook_ga_v1",
                    "optimizer": "ga",
                    "arm": arm_tag,
                    "world_tag": world_tag,
                    "input_mode": input_mode,
                    "train_seed": int(train_seed),
                    "n_pop": int(pop_size),
                    "era_len": int(era_len),
                    "dim": int(n_dim),
                    "evo_gens": int(evo_gens),
                    "last_gen": gen_idx,
                    "pop": torch.stack(next_list[:pop_size], dim=0),
                    "hof": hof,
                    "dev_trace": dev_trace,
                    "gen_log": gen_log,
                    "gen_times": gen_times,
                    "gen0_stats": gen0_stats,
                    "init_best_dyn_dev": init_best_dyn_dev,
                    "rng_state": rng.get_state(),
                }
                if resume_meta:
                    payload.update(resume_meta)
                torch.save(payload, tmp_p)
                os.replace(tmp_p, state_out)

        # 6) Full generational replacement
        pop = torch.stack(next_list[:pop_size], dim=0)

    # Final validation on held-out VAL_DEV_SEEDS across top final-gen elites + HoF
    cand_pool: list[torch.Tensor] = [last_ranked_pop[i].clone() for i in range(min(16, int(last_ranked_pop.shape[0])))]
    cand_pool.extend(g.clone() for _, g in hof[:10])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        c_p = _post_vec(c)
        if torch.isfinite(c_p).all() and all(float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c_p)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_batch_fn(cand_stack, val_stream, val_b_seeds, int(evo_gens) + 1)
    win_idx = int(torch.argmax(val_scores).item())
    selected = _post_vec(cand_stack[win_idx].detach().cpu())
    t_end = time.perf_counter()

    return selected, {
        "ga_version": "textbook_ga_v1",
        "optimizer": "ga",
        "arm": arm_tag,
        "world_tag": world_tag,
        "input_mode": input_mode,
        "train_seed": int(train_seed),
        "n_pop": int(pop_size),
        "era_len": int(era_len),
        "evo_gens": int(evo_gens),
        "worker_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "gen0_stats": gen0_stats,
        "init_best_dyn_dev": init_best_dyn_dev,
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "dyn_dev_trace": dev_trace,
        "gen_log": gen_log,
    }


# ---------------------------------------------------------------------------
# Upgraded 4-Island Heterogeneous SHADE-GA (`meta4i_v3`)
#   - ZERO Simulated Annealing / ZERO Boltzmann losers
#   - ZERO Score/Task Priors (100% invariant to affine transforms a*f + b, a>0)
# ---------------------------------------------------------------------------

def _robust_score_scale(vals: list[float]) -> float:
    """Affine-equivariant robust score dispersion (IQR, falling back to 0.5*range when tied)."""
    if len(vals) < 2:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr = float(q75 - q25)
    if iqr > 0.0:
        return iqr
    return 0.5 * float(arr.max() - arr.min())


def ga_select_island_survivors_v3(
    candidates: list[dict[str, Any]],
    *,
    target_n: int,
    gen_idx: int,
    scale_std: torch.Tensor | None = None,
    rng: torch.Generator,
    elite_frac: float = 0.125,
    diversity_frac: float = 0.125,
    newcomer_frac: float = 0.0833,
    tournament_k: int = 3,
    dedup_tol: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Surgical `meta4i_v2` upgrade: ZERO simulated annealing / ZERO Boltzmann / ZERO score priors.

    Layer 1: Hard verified elitism (`age >= 1`, top `12.5%` by `ema` — fast pivot, no `age>=2` glass ceiling).
    Layer 2: Newcomer exploration slots (`age == 0`, top `8.3%` by raw score if >= pool median).
    Layer 3: Rank-based probabilistic `k=3` tournament (`75%/20%/5%`) for `~66.7%` of slots.
    Layer 4: Top-half Farthest-Point Diversity (`12.5%` slots) — picks the most genotypically distinct
             candidates strictly from the UPPER HALF of remaining valid candidates (replaces Boltzmann SA
             with zero temperature, zero garbage losers, and 100% affine invariance).
    """
    valid = [c for c in candidates if float(c["last"]) > -1e5 and bool(torch.isfinite(c["x"]).all().item())]
    if not valid:
        return [], {"newc_acc": 0, "div_acc": 0, "n_valid": 0}

    valid.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
    unique_valid: list[dict[str, Any]] = []
    if len(valid) == 1:
        unique_valid.append(valid[0])
    elif len(valid) > 1:
        tol = float(dedup_tol)
        xs = torch.stack([e["x"].detach().to(dtype=torch.float32) for e in valid], dim=0)
        dmat = torch.cdist(xs, xs, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()
        kept_idx: list[int] = []
        for i, ent in enumerate(valid):
            row = dmat[i]
            if not kept_idx or all(float(row[k]) > tol for k in kept_idx):
                kept_idx.append(i)
                unique_valid.append(ent)

    pool = list(unique_valid)
    t_n = max(4, int(target_n))
    if len(pool) < t_n:
        for ent in valid:
            if len(pool) >= t_n:
                break
            if ent not in pool:
                pool.append(ent)

    n_elite = min(t_n, max(2, int(round(float(elite_frac) * t_n))))
    n_newc = min(max(0, t_n - n_elite), max(2, int(round(float(newcomer_frac) * t_n)))) if gen_idx > 0 else 0
    n_div = min(max(0, t_n - n_elite - n_newc), max(1, int(round(float(diversity_frac) * t_n)))) if gen_idx > 0 else 0
    n_tourn = max(0, t_n - n_elite - n_newc - n_div)
    selected: list[dict[str, Any]] = []
    chosen_ids: set[int] = set()

    # Layer 1: Hard verified elitism (`age >= 1` ranked directly by EMA so breakthroughs pivot immediately)
    verified = [e for e in pool if int(e["age"]) >= 1]
    verified.sort(key=lambda e: float(e["ema"]), reverse=True)
    for ent in verified[:n_elite]:
        selected.append(ent)
        chosen_ids.add(id(ent))
    if len(selected) < n_elite:
        for ent in pool:
            if len(selected) >= n_elite:
                break
            if id(ent) not in chosen_ids:
                selected.append(ent)
                chosen_ids.add(id(ent))

    rem = [e for e in pool if id(e) not in chosen_ids]

    # Layer 2: Qualified newcomer exploration slots (strictly >= pool median)
    newc_acc = 0
    if n_newc > 0 and rem:
        med_last = float(np.median([float(e["last"]) for e in pool]))
        newcomers = [e for e in rem if int(e["age"]) == 0 and float(e["last"]) >= med_last]
        newcomers.sort(key=lambda e: float(e["last"]), reverse=True)
        for ent in newcomers[:n_newc]:
            selected.append(ent)
            chosen_ids.add(id(ent))
            newc_acc += 1
        rem = [e for e in rem if id(e) not in chosen_ids]

    # Layer 3: Rank-based probabilistic k=3 tournament (75/20/5)
    k_eff_cfg = max(2, int(tournament_k))
    for _ in range(n_tourn):
        if not rem:
            break
        pick_idx, pick_ent = ga_tournament_pick(rem, k=k_eff_cfg, rng=rng)
        selected.append(pick_ent)
        rem.pop(pick_idx)

    # Layer 4: Top-Half Farthest-Point Diversity (zero SA, zero temperature, zero bottom-half garbage)
    div_acc = 0
    if n_div > 0 and rem and selected:
        rem.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
        top_n = max(n_div, (len(rem) + 1) // 2)
        cand_div = rem[:top_n]
        inv_s = (1.0 / scale_std.clamp_min(1e-6)) if scale_std is not None else None
        sel_vecs = torch.stack([e["x"] for e in selected], dim=0)
        cand_vecs = torch.stack([e["x"] for e in cand_div], dim=0)
        if inv_s is not None:
            sel_vecs = sel_vecs * inv_s[None, :]
            cand_vecs = cand_vecs * inv_s[None, :]
        # Maintain minimum distance from each candidate to the growing selected set
        min_d = torch.cdist(cand_vecs, sel_vecs, p=2).min(dim=1).values
        picked_local: set[int] = set()
        for _ in range(min(n_div, len(cand_div))):
            if picked_local:
                for pl in picked_local:
                    min_d[pl] = -1.0
            best_loc = int(torch.argmax(min_d).item())
            if best_loc in picked_local:
                break
            picked_local.add(best_loc)
            selected.append(cand_div[best_loc])
            div_acc += 1
            new_d = torch.norm(cand_vecs - cand_vecs[best_loc][None, :], p=2, dim=-1)
            min_d = torch.minimum(min_d, new_d)
        picked_ids = {id(cand_div[pl]) for pl in picked_local}
        rem = [e for e in rem if id(e) not in picked_ids]

    while len(selected) < t_n and rem:
        pick_idx, pick_ent = ga_tournament_pick(rem, k=k_eff_cfg, rng=rng)
        selected.append(pick_ent)
        rem.pop(pick_idx)

    while len(selected) < t_n and selected:
        clone_src = selected[len(selected) % len(selected)]
        selected.append(_clone_ga_entry(clone_src))

    return selected[:t_n], {"newc_acc": int(newc_acc), "div_acc": int(div_acc), "n_valid": len(valid)}


def ga_de_step_v3(
    x_cur: torch.Tensor,
    x_pbest: torch.Tensor,
    x_r1: torch.Tensor,
    x_r2: torch.Tensor,
    *,
    scale_std: torch.Tensor,
    step_mult: float = 1.0,
    max_step_mult: float = 4.0,
    block_slices: tuple[slice, ...] = (),
    whole_block_indices: tuple[int, ...] = (),
    d_idx: int | None = 0,
    rng: torch.Generator,
) -> torch.Tensor:
    """Clamped `current-to-pbest/1` DE jump with optional whole-block MLP protection for V10-A."""
    out = ga_de_step(
        x_cur, x_pbest, x_r1, x_r2,
        scale_std=scale_std, step_mult=step_mult, max_step_mult=max_step_mult,
        d_idx=d_idx, rng=rng,
    )
    whole_set = [int(bi) for bi in whole_block_indices if 0 <= int(bi) < len(block_slices)]
    if whole_set:
        for bi in whole_set:
            sl = block_slices[bi]
            u_b = float(torch.rand((), generator=rng).item())
            if u_b < 0.35:
                out[sl] = x_pbest[sl]
            elif u_b < 0.70:
                out[sl] = x_cur[sl]
            else:
                m_blk = torch.rand(x_cur[sl].shape, generator=rng) < 0.15
                noise_blk = torch.randn(x_cur[sl].shape, generator=rng, dtype=x_cur.dtype) * (scale_std[sl] * (0.25 * float(step_mult)))
                out[sl] = torch.where(m_blk, x_cur[sl] + noise_blk, x_cur[sl])
    return out


def run_meta4i_v3(
    *,
    arm_tag: str,
    banner_title: str,
    world_tag: str = "ep3_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 192,
    n_dev: int = 4,
    n_islands: int = 4,
    migrate_every: int = 10,
    era_len: int = 2400,
    input_mode: str = "pulse",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    block_slices: tuple[slice, ...],
    core_block_indices: tuple[int, ...] = (0, 1, 2),
    whole_block_indices: tuple[int, ...] = (),
    force_mix: bool = False,
    gene_uniform_prob: float = 0.0,
    whole_swap_prob: float = 0.5,
    d_idx: int | None = 0,
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
    milestone_gens: tuple[int, ...] = (),
    milestone_cb: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    val_dev_seeds: tuple[int, ...] | list[int],
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]],
    eval_batch_fn: Callable[[torch.Tensor, Any, list[int], int], torch.Tensor],
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]],
    guard_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    custom_offspring_fn: Callable[[list[dict[str, Any]], int, torch.Generator], list[torch.Tensor]] | None = None,
    build_stream_fn: Callable[[int, list[int], str, int, torch.device], Any] | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Surgical `meta4i_v2` upgrade (`meta4i_v3`):
    1. ZERO Simulated Annealing / ZERO Boltzmann losers — replaced by Top-Half Farthest-Point Diversity (`12.5%`).
    2. ZERO Score/Task Priors — strictly invariant to any affine score transform `a*f + b` (`a > 0`).
    3. Preserves `meta4i_v2`'s fast breakthrough pivot (`alpha_min=0.25`, no `age>=1` LCB lag) and full 4-track
       unbounded exploration (`BLX-0.50`, whole-block-safe `DE`, `25%–38%` block-Cauchy, `15%–20%` LHS/OBL),
       while fixing the one-way stagnation ratchet and 8-seed verified final `val_dev` selection.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = torch.Generator(device="cpu").manual_seed(41_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    low = init_low.to(dtype=torch.float32).clone()
    high = init_high.to(dtype=torch.float32).clone()
    n_dim = int(low.numel())
    scale_std = make_bounds_scale(low, high)
    inv_sc = 1.0 / scale_std.clamp_min(1e-6)
    pop_size = max(16, int(n_pop))
    eff_islands = int(n_islands)
    if pop_size < 16:
        eff_islands = 1
    elif pop_size < eff_islands * 8:
        eff_islands = max(1, pop_size // 8)
    base_isl_sz = pop_size // eff_islands
    isl_sizes = [base_isl_sz + (1 if i < (pop_size % eff_islands) else 0) for i in range(eff_islands)]
    n_total = 2 * pop_size

    def _post_vec(v: torch.Tensor) -> torch.Tensor:
        out = v
        if guard_fn is not None:
            out = guard_fn(out)
        if canonicalize_fn is not None:
            out = canonicalize_fn(out)
        return out

    def _sample_fresh(count: int) -> torch.Tensor:
        xs = sample_wide_lhs(count, low, high, rng=rng)
        if guard_fn is not None or canonicalize_fn is not None:
            xs = torch.stack([_post_vec(xs[i]) for i in range(count)], dim=0)
        return xs

    def _build_stream(gen_i: int, seeds: list[int] | tuple[int, ...], split: str) -> Any:
        seeds_l = [int(s) for s in seeds]
        if build_stream_fn is not None:
            return build_stream_fn(int(gen_i), seeds_l, str(split), int(era_len), device)
        return build_v9_stream(world_tag, seeds_l, split=split, era_len=era_len, device=device)

    val_stream = _build_stream(-1, val_dev_seeds, "dev")

    resumed_st: dict[str, Any] | None = None
    if state_out is not None and state_out.is_file():
        st_cand = torch.load(state_out, map_location="cpu", weights_only=False)
        if (
            st_cand.get("ga_version") == "meta4i_v3"
            and st_cand.get("arm", "") == arm_tag
            and int(st_cand.get("n_pop", -1)) == pop_size
            and int(st_cand.get("n_islands", -1)) == eff_islands
            and int(st_cand.get("era_len", -1)) == int(era_len)
            and st_cand.get("world_tag") == world_tag
            and st_cand.get("input_mode", "pulse") == input_mode
            and int(st_cand.get("dim", -1)) == n_dim
            and int(st_cand.get("train_seed", -1)) == int(train_seed)
            and isinstance(st_cand.get("gen0_stats"), dict)
        ):
            resumed_st = st_cand

    if resumed_st is not None:
        gen0_stats = dict(resumed_st["gen0_stats"])
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        islands = [[_clone_ga_entry(e) for e in isl] for isl in resumed_st["islands"]]
        isl_ref_ema = list(resumed_st["isl_ref_ema"])
        isl_stag = list(resumed_st["isl_stag"])
        isl_step = list(resumed_st["isl_step"])
        hof = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st["hof"]]
        hof_ver = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st.get("hof_ver", [])]
        dev_trace = list(resumed_st["dev_trace"])
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st["gen_times"])
        rng.set_state(resumed_st["rng_state"])
        start_gen = int(resumed_st["last_gen"]) + 1
        print(f"\nResumed [{arm_tag} | meta4i_v3 | {world_tag} era={era_len} pop={pop_size} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)
    else:
        x0_pop = _sample_fresh(n_total).to(dtype=torch.float32)
        stream_0 = _build_stream(0, dynamic_dev_seeds_fn(train_seed, 0, n_dev), "dev")
        sc0 = eval_batch_fn(x0_pop, stream_0, [6_000 + int(train_seed) * 100], 0).detach().cpu()
        gen0_valid = torch.sort(sc0[sc0 > -1e5], descending=True).values
        gen0_stats = {
            "center": round(float(sc0[0].item()), 5),
            "min": round(float(gen0_valid[-1].item()), 5) if gen0_valid.numel() > 0 else -1e6,
            "median": round(float(torch.median(gen0_valid).item()), 5) if gen0_valid.numel() > 0 else -1e6,
            "max": round(float(gen0_valid[0].item()), 5) if gen0_valid.numel() > 0 else -1e6,
            "top5": [round(float(v), 5) for v in gen0_valid[:5].tolist()],
        }

        islands = []
        isl_ref_ema = [-math.inf for _ in range(eff_islands)]
        isl_stag = [0 for _ in range(eff_islands)]
        isl_step = [1.0 for _ in range(eff_islands)]
        cursor = 0
        for ii, sz in enumerate(isl_sizes):
            seg_n = 2 * sz
            seg_entries = [
                {
                    "x": x0_pop[cursor + j].clone(),
                    "ema": float(sc0[cursor + j].item()),
                    "last": float(sc0[cursor + j].item()),
                    "age": 0,
                    "rank_sc": float(sc0[cursor + j].item()),
                }
                for j in range(seg_n)
            ]
            cursor += seg_n
            kept, _ = ga_select_island_survivors_v3(seg_entries, target_n=sz, gen_idx=0, scale_std=scale_std, rng=rng)
            if len(kept) < sz:
                fb = _sample_fresh(sz - len(kept))
                for k_f in range(fb.shape[0]):
                    kept.append({"x": fb[k_f].clone(), "ema": -1e6, "last": -1e6, "age": -1, "rank_sc": -1e6})
            islands.append(kept[:sz])

        best0_idx = int(torch.argmax(sc0).item())
        init_best_dyn_dev = round(float(sc0[best0_idx].item()), 5)
        hof = []
        if float(sc0[best0_idx].item()) > -1e5:
            hof.append((float(sc0[best0_idx].item()), x0_pop[best0_idx].clone()))
        hof_ver: list[tuple[float, torch.Tensor]] = []
        dev_trace = [round(float(sc0[best0_idx].item()), 4)]
        gen_log = []
        gen_times = []
        start_gen = 1

    print(
        f"\n=== {banner_title} [META4I-V3 FP-DIV GA | islands={eff_islands} | pop={pop_size}+off={pop_size}={n_total} | "
        f"zero_SA | zero_score_prior | era={era_len} (T={3 * int(era_len)}) | dim={n_dim} | gens={evo_gens} | seed={train_seed} | "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}] ===",
        flush=True,
    )
    print(
        f"  [{arm_tag} s{train_seed}] gen=  0 | wide-LHS init max={gen0_stats['max']:+.4f} "
        f"med={gen0_stats['median']:+.4f} min={gen0_stats['min']:+.4f}",
        flush=True,
    )

    d_lo_val = float(low[int(d_idx)].item()) if d_idx is not None else 0.0
    d_hi_val = float(high[int(d_idx)].item()) if d_idx is not None else 4.0
    milestone_set = {int(g) for g in milestone_gens if int(g) > 0}

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()

        # Ring migration every `migrate_every` gens (top 2 verified elites)
        if eff_islands > 1 and migrate_every > 0 and gen_idx > 1 and (gen_idx % int(migrate_every) == 0):
            migrants: list[list[dict[str, Any]]] = []
            for isl in islands:
                ver = sorted([e for e in isl if int(e["age"]) >= 1 and float(e["last"]) > -1e5], key=lambda e: float(e["ema"]), reverse=True)
                if not ver:
                    ver = sorted([e for e in isl if float(e["last"]) > -1e5], key=lambda e: float(e["rank_sc"]), reverse=True)
                migrants.append([_clone_ga_entry(e) for e in ver[:2]])
            for ii in range(eff_islands):
                src_m = migrants[(ii - 1) % eff_islands]
                if not src_m:
                    continue
                islands[ii].sort(key=lambda e: float(e["rank_sc"]), reverse=True)
                rep_slot = len(islands[ii]) - 1
                for mig in src_m:
                    if rep_slot <= 4:
                        break
                    if all(float(torch.norm((mig["x"] - ex["x"]) * inv_sc, p=2).item()) > 1e-2 for ex in islands[ii][:rep_slot]):
                        islands[ii][rep_slot] = mig
                        rep_slot -= 1

        parent_blocks: list[torch.Tensor] = []
        offspring_blocks: list[torch.Tensor] = []
        for ii, isl in enumerate(islands):
            sz = isl_sizes[ii]
            p_stack = torch.stack([e["x"] for e in isl], dim=0)
            parent_blocks.append(p_stack)

            valid_isl = [e for e in isl if float(e["last"]) > -1e5] or list(isl)
            valid_isl.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
            v_stack = torch.stack([e["x"] for e in valid_isl], dim=0)
            box_lo = torch.minimum(low, v_stack.min(dim=0).values)
            box_hi = torch.maximum(high, v_stack.max(dim=0).values)

            stag = int(isl_stag[ii])
            step_s = float(isl_step[ii])
            if stag >= 10:
                p_a, p_b, p_c, p_d = 0.22, 0.20, 0.38, 0.20
            else:
                p_a, p_b, p_c, p_d = 0.35, 0.25, 0.25, 0.15

            off_list: list[torch.Tensor] = []
            if custom_offspring_fn is not None:
                for cc in custom_offspring_fn(valid_isl, ii, rng):
                    if len(off_list) < sz:
                        off_list.append(_post_vec(cc))

            rem_off = sz - len(off_list)
            n_d = max(1, int(round(rem_off * p_d)))
            n_imm = max(1, n_d // 2)
            imm_pool = _sample_fresh(n_imm)
            imm_cursor = 0

            pbest_k = max(2, int(round(0.20 * len(valid_isl))))
            for k_o in range(rem_off):
                u_tr = float(torch.rand((), generator=rng).item())
                if k_o < n_imm:
                    child = imm_pool[imm_cursor]
                    imm_cursor += 1
                elif k_o < n_d:
                    e_src = valid_isl[int(torch.randint(0, min(pbest_k, len(valid_isl)), (1,), generator=rng).item())]["x"]
                    child = ga_obl_reflect(e_src, box_lo, box_hi, d_idx=d_idx, d_low=d_lo_val, d_high=d_hi_val, rng=rng)
                elif u_tr < (p_a / max(1e-6, p_a + p_b + p_c)):
                    # Track A: Functional-block BLX-0.30 (< 0.366 variance-expansion threshold, kills neutral FP-Div runaway) + local refinement
                    i1, p1_e = ga_tournament_pick(valid_isl, k=3, rng=rng)
                    _, p2_e = ga_tournament_pick(valid_isl, k=3, rng=rng, exclude_idx=i1)
                    child = ga_crossover_blocks(
                        p1_e["x"], p2_e["x"], block_slices=block_slices, whole_block_indices=whole_block_indices,
                        p_cross=0.85, alpha_blx=0.30, force_mix=force_mix,
                        gene_uniform_prob=gene_uniform_prob, whole_swap_prob=whole_swap_prob, rng=rng,
                    )
                    loc_mult = 0.20 if stag < 12 else 0.30
                    child = ga_mutate(child, scale_std=scale_std, scale_mult=loc_mult, p_mut_gene=0.12, rng=rng)
                elif u_tr < ((p_a + p_b) / max(1e-6, p_a + p_b + p_c)):
                    # Track B: Safe clamped DE current-to-pbest/1 directional jump (whole-block safe for V10-A)
                    i_cur, cur_e = ga_tournament_pick(valid_isl, k=2, rng=rng)
                    pb_e = valid_isl[int(torch.randint(0, min(pbest_k, len(valid_isl)), (1,), generator=rng).item())]
                    r1_i = int(torch.randint(0, len(valid_isl), (1,), generator=rng).item())
                    if len(valid_isl) >= 2 and r1_i == i_cur:
                        r1_i = (r1_i + 1) % len(valid_isl)
                    r2_i = int(torch.randint(0, len(valid_isl), (1,), generator=rng).item())
                    if len(valid_isl) >= 3:
                        for _ in range(6):
                            if r2_i != i_cur and r2_i != r1_i:
                                break
                            r2_i = int(torch.randint(0, len(valid_isl), (1,), generator=rng).item())
                    child = ga_de_step_v3(
                        cur_e["x"], pb_e["x"], valid_isl[r1_i]["x"], valid_isl[r2_i]["x"],
                        scale_std=scale_std, step_mult=min(1.5, step_s), max_step_mult=4.0,
                        block_slices=block_slices, whole_block_indices=whole_block_indices,
                        d_idx=d_idx, rng=rng,
                    )
                else:
                    # Track C: 1-2 functional-block truncated Cauchy heavy-tail jump
                    _, par_e = ga_tournament_pick(valid_isl, k=3, rng=rng)
                    child = ga_cauchy_jump(
                        par_e["x"], block_slices=block_slices, core_block_indices=core_block_indices,
                        scale_std=scale_std, step_mult=min(1.8, step_s), max_jump_mult=6.0, d_idx=d_idx, rng=rng,
                    )
                off_list.append(_post_vec(child))
            offspring_blocks.append(torch.stack(off_list, dim=0))

        parent_x = torch.cat(parent_blocks, dim=0).to(dtype=torch.float32)
        offspring_x = torch.cat(offspring_blocks, dim=0).to(dtype=torch.float32)
        cand_x = torch.cat([parent_x, offspring_x], dim=0).to(dtype=torch.float32)
        assert int(cand_x.shape[0]) == n_total

        stream_g = _build_stream(gen_idx, dynamic_dev_seeds_fn(train_seed, gen_idx, n_dev), "dev")
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        scores = eval_batch_fn(cand_x, stream_g, b_seeds_g, gen_idx).detach().cpu()

        p_off = 0
        o_off = pop_size
        tot_newc = 0
        tot_div = 0

        for ii, sz in enumerate(isl_sizes):
            isl = islands[ii]
            par_valid_sc = [float(scores[p_off + j].item()) for j in range(sz) if float(scores[p_off + j].item()) > -1e5]
            off_valid_sc = [float(scores[o_off + j].item()) for j in range(sz) if float(scores[o_off + j].item()) > -1e5]
            isl_iqr = _robust_score_scale(par_valid_sc + off_valid_sc)

            joint_isl: list[dict[str, Any]] = []
            for j in range(sz):
                sp = float(scores[p_off + j].item())
                if sp > -1e5:
                    old_e = isl[j]
                    old_age = int(old_e["age"])
                    if old_age < 0 or float(old_e["ema"]) <= -1e5:
                        new_age = 0
                        ema_new = sp
                        r_sc = sp - 0.15 * isl_iqr
                    else:
                        new_age = old_age + 1
                        alpha_a = max(0.25, 1.0 / float(new_age + 1))
                        ema_new = (1.0 - alpha_a) * float(old_e["ema"]) + alpha_a * sp
                        r_sc = ema_new
                    joint_isl.append({"x": old_e["x"].clone(), "ema": ema_new, "last": sp, "age": new_age, "rank_sc": r_sc})
            for j in range(sz):
                sj = float(scores[o_off + j].item())
                if sj > -1e5:
                    # Scale-free mild newcomer conservatism (0.15 * IQR, zero lag once age >= 1)
                    joint_isl.append({"x": offspring_blocks[ii][j].clone(), "ema": sj, "last": sj, "age": 0, "rank_sc": sj - 0.15 * isl_iqr})
            p_off += sz
            o_off += sz

            new_isl, st_i = ga_select_island_survivors_v3(joint_isl, target_n=sz, gen_idx=gen_idx, scale_std=scale_std, rng=rng)
            if new_isl:
                islands[ii] = new_isl
            tot_newc += int(st_i["newc_acc"])
            tot_div += int(st_i["div_acc"])

            # Fixed scale-free stagnation watermark (NO one-way ratchet, NO hardcoded score floor!)
            ver_i = [e for e in islands[ii] if int(e["age"]) >= 2 and float(e["last"]) > -1e5]
            if not ver_i:
                ver_i = [e for e in islands[ii] if int(e["age"]) >= 1 and float(e["last"]) > -1e5]
            if ver_i:
                cur_best_ema = max(float(e["ema"]) for e in ver_i)
                if (not math.isfinite(isl_ref_ema[ii])) or (cur_best_ema >= isl_ref_ema[ii] + 0.12 * isl_iqr):
                    isl_ref_ema[ii] = cur_best_ema
                    isl_stag[ii] = 0
                    isl_step[ii] = max(0.65, float(isl_step[ii]) * 0.92)
                else:
                    isl_stag[ii] += 1
                    if isl_stag[ii] >= 12:
                        isl_step[ii] = min(1.80, float(isl_step[ii]) * 1.06)
            else:
                isl_stag[ii] += 1

        all_pop = [e for isl in islands for e in isl]
        all_pop_sorted = sorted(all_pop, key=lambda e: (1 if int(e["age"]) >= 1 else 0, float(e["ema"])), reverse=True)

        # Permanent verified (age>=3) Hall of Fame
        for ent_v in all_pop:
            if int(ent_v["age"]) >= 3 and float(ent_v["last"]) > -1e5:
                sc_v = float(ent_v["ema"])
                xv = ent_v["x"].clone()
                replaced = False
                for idx_h, (old_sc_h, old_xh) in enumerate(hof_ver):
                    if float(torch.norm((xv - old_xh) * inv_sc, p=2).item()) <= 0.10:
                        if sc_v > old_sc_h:
                            hof_ver[idx_h] = (sc_v, xv)
                        replaced = True
                        break
                if not replaced:
                    hof_ver.append((sc_v, xv))
        if hof_ver:
            hof_ver.sort(key=lambda item: item[0], reverse=True)
            hof_ver = hof_ver[:8]

        valid_all = scores > -1e5
        n_valid_all = int(valid_all.sum().item())
        best_sc_cur = float(scores[valid_all].max().item()) if n_valid_all > 0 else float(scores.max().item())
        best_idx_cur = int(torch.argmax(scores).item())
        if best_sc_cur > -1e5:
            g_win = cand_x[best_idx_cur].detach().cpu().clone()
            if all(float(torch.norm(g_win - hg, p=2).item()) > 1e-3 for _, hg in hof):
                hof.append((best_sc_cur, g_win))
                hof.sort(key=lambda item: item[0], reverse=True)
                hof = hof[:6]

        dev_trace.append(round(best_sc_cur, 4))
        gen_times.append(time.perf_counter() - tg0)

        if (
            gen_idx == 1
            or gen_idx == evo_gens
            or (log_every > 0 and gen_idx % int(log_every) == 0)
            or (gen_idx in milestone_set)
        ):
            pop_stack = torch.stack([e["x"] for e in all_pop_sorted], dim=0)
            rep_ent = all_pop_sorted[0]
            rep_x = rep_ent["x"]
            extra_fields, extra_str = decode_summary_fn(rep_x, pop_stack)
            pop_mean_sc = (
                float(np.mean([float(e["last"]) for e in all_pop if float(e["last"]) > -1e5]))
                if any(float(e["last"]) > -1e5 for e in all_pop)
                else best_sc_cur
            )
            p_abs_max = round(float(pop_stack.abs().max().item()), 3)
            g_std = round(float(pop_stack.std(dim=0).mean().item()), 2)
            elite_best_ema = float(rep_ent["ema"])
            mean_step = round(float(np.mean(isl_step)), 3)
            max_stag = int(max(isl_stag))
            g_entry: dict[str, Any] = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "mean_score": round(pop_mean_sc, 5),
                "elite_ema": round(elite_best_ema, 5),
                "elite_age": int(rep_ent["age"]),
                "best_cur": round(best_sc_cur, 5),
                "valid_cnt": n_valid_all,
                "total_cnt": n_total,
                "newc_acc": int(tot_newc),
                "div_acc": int(tot_div),
                "step_scale": mean_step,
                "max_stag": max_stag,
                "global_std": g_std,
                "pop_abs_max": p_abs_max,
                **extra_fields,
            }
            gen_log.append(g_entry)
            print(
                f"  [{arm_tag} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | "
                f"elite={elite_best_ema:+.4f}(a{int(rep_ent['age'])}) popM={pop_mean_sc:+.4f} best={best_sc_cur:+.4f} | "
                f"v={n_valid_all}/{n_total} n={tot_newc:2d} d={tot_div:2d} sc={mean_step:.2f} stg={max_stag:2d} std={g_std:.2f} | "
                f"{extra_str} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                payload: dict[str, Any] = {
                    "ga_version": "meta4i_v3",
                    "optimizer": "ga",
                    "arm": arm_tag,
                    "world_tag": world_tag,
                    "input_mode": input_mode,
                    "train_seed": int(train_seed),
                    "n_pop": int(pop_size),
                    "n_islands": int(eff_islands),
                    "era_len": int(era_len),
                    "dim": int(n_dim),
                    "evo_gens": int(evo_gens),
                    "last_gen": gen_idx,
                    "islands": islands,
                    "isl_ref_ema": isl_ref_ema,
                    "isl_stag": isl_stag,
                    "isl_step": isl_step,
                    "hof": hof,
                    "hof_ver": hof_ver,
                    "dev_trace": dev_trace,
                    "gen_log": gen_log,
                    "gen_times": gen_times,
                    "gen0_stats": gen0_stats,
                    "init_best_dyn_dev": init_best_dyn_dev,
                    "rng_state": rng.get_state(),
                }
                if resume_meta:
                    payload.update(resume_meta)
                torch.save(payload, tmp_p)
                os.replace(tmp_p, state_out)
        if milestone_cb is not None and gen_idx in milestone_set:
            ms_meta: dict[str, Any] = {
                "gen": int(gen_idx),
                "elite_ema": round(float(elite_best_ema), 5),
                "elite_age": int(rep_ent["age"]),
                "best_cur": round(float(best_sc_cur), 5),
                "mean_score": round(float(pop_mean_sc), 5),
                "pop_abs_max": float(p_abs_max),
                "global_std": float(g_std),
                "hof_ver": [(round(float(sc_h), 5), gx_h.detach().cpu().clone()) for sc_h, gx_h in hof_ver],
            }
            milestone_cb(int(gen_idx), rep_x.detach().cpu().clone(), ms_meta)

    # Final validation on held-out VAL_DEV_SEEDS across verified island elites + verified HoF (8 birth seeds)
    cand_pool: list[torch.Tensor] = []
    for isl in islands:
        ver_i = sorted([e for e in isl if int(e["age"]) >= 2 and float(e["last"]) > -1e5], key=lambda e: float(e["ema"]), reverse=True)
        if not ver_i:
            ver_i = sorted([e for e in isl if int(e["age"]) >= 1 and float(e["last"]) > -1e5], key=lambda e: float(e["ema"]), reverse=True)
        if not ver_i:
            ver_i = sorted([e for e in isl if float(e["last"]) > -1e5], key=lambda e: float(e["rank_sc"]), reverse=True)
        cand_pool.extend(e["x"] for e in ver_i[:3])
    cand_pool.extend(g for _, g in hof_ver[:8])
    if len(cand_pool) < 4:
        cand_pool.extend(g for _, g in hof[:6])
    if not cand_pool and all_pop:
        cand_pool.append(all_pop[0]["x"])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        c_p = _post_vec(c)
        if torch.isfinite(c_p).all() and all(float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c_p)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(8)]
    val_scores = eval_batch_fn(cand_stack, val_stream, val_b_seeds, int(evo_gens) + 1)
    win_idx = int(torch.argmax(val_scores).item())
    selected = _post_vec(cand_stack[win_idx].detach().cpu())
    t_end = time.perf_counter()

    return selected, {
        "ga_version": "meta4i_v3",
        "optimizer": "ga",
        "arm": arm_tag,
        "world_tag": world_tag,
        "input_mode": input_mode,
        "train_seed": int(train_seed),
        "n_pop": int(pop_size),
        "n_islands": int(eff_islands),
        "era_len": int(era_len),
        "evo_gens": int(evo_gens),
        "worker_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "gen0_stats": gen0_stats,
        "init_best_dyn_dev": init_best_dyn_dev,
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "dyn_dev_trace": dev_trace,
        "gen_log": gen_log,
    }


def train_v9_ga(
    *,
    arm: str = "a",
    arm_tag: str,
    out_mode: str,
    topo_name: str,
    world_tag: str = "ep3_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 192,
    n_dev: int = 4,
    chunk_trials: int = 10,
    max_d_ticks: int = 256,
    era_len: int = 2400,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
    val_dev_seeds: tuple[int, ...] | list[int],
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]],
    sample_init_pop_fn: Callable[..., torch.Tensor],
    make_init_std_fn: Callable[[], torch.Tensor],
    block_slices: tuple[slice, ...],
    decode_genome_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    eval_candidates_fn: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Optimize 51D unconstrained V9 genomes via 4-Island Global+Local Metaheuristic GA."""
    _ = sample_init_pop_fn, make_init_std_fn
    low, high = make_wide_v9_bounds()
    score_mask_cache: dict[int, torch.Tensor] = {}

    def _eval_batch(cand_x: torch.Tensor, stream_dev: Any, b_seeds: list[int], _g: int) -> torch.Tensor:
        tot_t = int(stream_dev.total_ticks)
        if tot_t not in score_mask_cache:
            score_mask_cache[tot_t] = build_v9_score_mask(world_tag, tot_t, stream_dev.world_ref, device=device)
        return eval_candidates_fn(
            cand_vecs=cand_x, birth_seeds_reps=b_seeds, stream_dev=stream_dev,
            score_mask=score_mask_cache[tot_t], arm=arm, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
            input_mode=input_mode, gpu_profile=gpu_profile, device=device,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        dec_pop = decode_genome_fn(pop_stack)
        unique_d = int(len(set(int(d) for d in dec_pop["d_ticks"].tolist())))
        db = decode_genome_fn(rep_x)
        fields = {
            "unique_d": unique_d,
            "d_ticks": int(db["d_ticks"].item()),
            "sigma_w0": round(float(db["sigma_w0"].item()), 5),
            "a_act": round(float(db["a_act"].item()), 4),
            "c_f": round(float(db["c_f"].item()), 4),
            "lam_u": round(float(db["lam_u"].item()), 5),
            "dt": round(float(db["dt"].item()), 5),
            "mu_visc": round(float(db["mu_visc"].item()), 6),
            "nu": round(float(db["nu"].item()), 4),
            "c_io_s_pos": round(float(db["c_io_s_pos"].item()), 4),
            "c_io_s_neg": round(float(db["c_io_s_neg"].item()), 4),
            "c_io_m": round(float(db["c_io_m"].item()), 4),
            "eta_w": round(float(db["eta_w"].item()), 5),
            "lam_e_tick": round(float(db["lam_e_tick"].item()), 5),
            "lam_w": round(float(db["lam_w"].item()), 5),
        }
        s = (
            f"uD={unique_d:2d} D={fields['d_ticks']:2d} sw={fields['sigma_w0']:.2g} "
            f"lu={fields['lam_u']:.3f} let={fields['lam_e_tick']:.3f} "
            f"ew={fields['eta_w']:.3g} lw={fields['lam_w']:.3g} cf={fields['c_f']:+.1f} ioM={fields['c_io_m']:+.1f}"
        )
        return fields, s

    selected, tlog = run_meta4i_v3(
        arm_tag=arm_tag,
        banner_title=f"{arm_tag.upper()} ({topo_name} | out={out_mode} | {world_tag} | {input_mode})",
        world_tag=world_tag,
        train_seed=train_seed,
        evo_gens=evo_gens,
        n_pop=n_pop,
        n_dev=n_dev,
        n_islands=4,
        migrate_every=10,
        era_len=era_len,
        input_mode=input_mode,
        init_low=low,
        init_high=high,
        block_slices=block_slices,
        core_block_indices=(0, 1, 2),
        d_idx=0,
        device=device,
        state_out=state_out,
        log_every=log_every,
        val_dev_seeds=val_dev_seeds,
        dynamic_dev_seeds_fn=dynamic_dev_seeds_fn,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        resume_meta={"topo": topo_name, "output_flow_mode": out_mode},
    )
    dec_sel = decode_genome_fn(selected)
    tlog["topo"] = topo_name
    tlog["output_flow_mode"] = out_mode
    tlog["selected_d_ticks"] = int(dec_sel["d_ticks"].item())
    return selected, tlog
