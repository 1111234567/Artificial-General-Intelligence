"""Self-contained 4-Island Global+Local Metaheuristic GA (`meta4i_v2`) for T3 18D Dual-Role Genomes.

Zero-prior wide Latin Hypercube initialization + 4-island ring migration + 4-track breeding:
  - Track A: Functional-block BLX-0.50 crossover + gentle local Gaussian refinement
  - Track B: Clamped current-to-pbest/1 differential evolution directional jump
  - Track C: Pure-parent truncated Cauchy heavy-tail cross-basin jump
  - Track D: Wide-LHS global immigrants + island-box Opposition-Based Learning (OBL) reflection

Survivor selection uses 4-layer noise-robust gating calibrated to T3's `[0, 1]` `late3_mean_acc` scale:
  - Verified multi-gen hard elitism (`12.5%`)
  - Newcomer exploration protection (`8.3%`)
  - Probabilistic `k=3` tournament with mild LCB on 1-eval offspring
  - Scale-normalized Boltzmann inferior acceptance + dead-island soft restart
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch


T3_BLOCK_SLICES: tuple[slice, ...] = (
    slice(0, 6),    # Block 0: Fast Bipolar Neural Tissue (6D)
    slice(6, 11),   # Block 1: Trial-Scale EH Plasticity & Oja Stability (5D)
    slice(11, 18),  # Block 2: Dual-Role Closed-Box 3D Fluid (7D)
)


def make_wide_t3_bounds(*, raw_bound: float = 12.0, max_lsyn: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-prior wide multi-order scatter bounds for T3's 18D genome, strictly inside `[-raw_bound, +raw_bound]`."""
    rb = max(0.5, float(raw_bound))
    low = torch.tensor(
        [
            # Block 0: d_ticks, sigma_w0, a_act, lam_u, l_syn, temp_act
            -2.5, -2.5, -2.5, -3.5, -2.5, -4.0,
            # Block 1: eta_w, lam_w, lam_e_trial, lam_ubar, lam_r
            -4.0, -4.5, -3.5, -3.5, -3.5,
            # Block 2: nu, mu_visc, mu_adv, c_f, c_v2u, c_fb, beta_echo
            -3.5, -3.5, -3.5, -rb, -rb, -rb, -rb,
        ],
        dtype=torch.float32,
    )
    lsyn_hi = min(0.0, math.log(max(float(max_lsyn), 1e-4) / 0.22) + 0.35) if float(max_lsyn) > 0.0 else 2.5
    high = torch.tensor(
        [
            # Block 0
            2.5, 2.0, 2.0, 3.0, lsyn_hi, 2.0,
            # Block 1
            2.8, 2.8, 3.5, 3.5, 2.5,
            # Block 2
            3.0, 2.5, 2.2, rb, rb, rb, rb,
        ],
        dtype=torch.float32,
    )
    low = low.clamp(-rb, rb)
    high = high.clamp(-rb, rb)
    # Guarantee positive width on every coordinate even for tiny raw_bound
    high = torch.maximum(high, (low + 0.25).clamp(max=rb))
    low = torch.minimum(low, (high - 0.25).clamp(min=-rb))
    return low, high


def sample_wide_lhs(n: int, low: torch.Tensor, high: torch.Tensor, *, rng: torch.Generator) -> torch.Tensor:
    """Stratified Latin Hypercube Sampling across `[low, high]`."""
    n_i = max(1, int(n))
    dim = int(low.numel())
    out = torch.empty((n_i, dim), dtype=torch.float32)
    span = high - low
    for d in range(dim):
        perm = torch.randperm(n_i, generator=rng, dtype=torch.float32)
        u = (perm + torch.rand((n_i,), generator=rng, dtype=torch.float32)) / float(n_i)
        out[:, d] = low[d] + u * span[d]
    return out


def _tourn_pick(
    pool: list[dict[str, Any]],
    *,
    k: int = 3,
    probs: tuple[float, float, float] = (0.85, 0.10, 0.05),
    rng: torch.Generator,
    exclude_idx: int | None = None,
) -> tuple[int, dict[str, Any]]:
    idxs = [i for i in range(len(pool)) if i != exclude_idx] or list(range(len(pool)))
    k_eff = min(max(1, int(k)), len(idxs))
    perm = torch.randperm(len(idxs), generator=rng)[:k_eff].tolist()
    chosen = sorted([idxs[p] for p in perm], key=lambda i: float(pool[i]["rank_sc"]), reverse=True)
    w = probs[:k_eff]
    u = float(torch.rand((), generator=rng).item()) * float(sum(w))
    acc = 0.0
    for ri, ci in enumerate(chosen):
        acc += float(w[ri])
        if u <= acc or ri == k_eff - 1:
            return ci, pool[ci]
    return chosen[0], pool[chosen[0]]


def _crossover_blocks(
    p1: torch.Tensor,
    p2: torch.Tensor,
    *,
    block_slices: tuple[slice, ...],
    p_cross: float = 0.85,
    alpha_blx: float = 0.50,
    rng: torch.Generator,
) -> torch.Tensor:
    if float(torch.rand((), generator=rng).item()) >= float(p_cross):
        return (p1 if float(torch.rand((), generator=rng).item()) < 0.5 else p2).clone()
    child = torch.empty_like(p1)
    for sl in block_slices:
        s1, s2 = p1[sl], p2[sl]
        if float(torch.rand((), generator=rng).item()) < 0.5:
            child[sl] = s1 if float(torch.rand((), generator=rng).item()) < 0.5 else s2
        else:
            lo = torch.minimum(s1, s2)
            diff = torch.abs(s1 - s2)
            u = torch.rand(s1.shape, generator=rng, dtype=s1.dtype) * (1.0 + 2.0 * float(alpha_blx)) - float(alpha_blx)
            child[sl] = lo + u * diff
    return child


def _mutate_local(
    child: torch.Tensor,
    *,
    scale_std: torch.Tensor,
    scale_mult: float,
    p_mut: float = 0.18,
    rng: torch.Generator,
) -> torch.Tensor:
    n_dim = int(child.numel())
    mask = torch.rand((n_dim,), generator=rng) < float(p_mut)
    if not bool(mask.any().item()):
        mask[int(torch.randint(0, n_dim, (1,), generator=rng).item())] = True
    heavy = torch.rand((n_dim,), generator=rng) < 0.20
    step = torch.where(heavy, 1.0, 0.35) * float(scale_mult)
    noise = torch.randn((n_dim,), generator=rng, dtype=child.dtype) * (scale_std * step)
    out = child.clone()
    out[mask] = out[mask] + noise[mask]
    return out


def _de_step(
    x_cur: torch.Tensor,
    x_pbest: torch.Tensor,
    x_r1: torch.Tensor,
    x_r2: torch.Tensor,
    *,
    scale_std: torch.Tensor,
    step_mult: float,
    max_step_mult: float = 4.0,
    rng: torch.Generator,
) -> torch.Tensor:
    n_dim = int(x_cur.numel())
    f1 = 0.30 + 0.60 * float(torch.rand((), generator=rng).item())
    f2 = 0.25 + 0.65 * float(torch.rand((), generator=rng).item())
    cr = 0.35 + 0.55 * float(torch.rand((), generator=rng).item())
    cap = scale_std * float(max_step_mult)
    delta = torch.clamp((f1 * (x_pbest - x_cur) + f2 * (x_r1 - x_r2)) * float(step_mult), -cap, cap)
    mask = torch.rand((n_dim,), generator=rng) < cr
    mask[int(torch.randint(0, n_dim, (1,), generator=rng).item())] = True
    out = x_cur.clone()
    out[mask] = out[mask] + delta[mask]
    return out


def _cauchy_jump(
    parent: torch.Tensor,
    *,
    block_slices: tuple[slice, ...],
    scale_std: torch.Tensor,
    step_mult: float,
    max_jump_mult: float = 6.0,
    rng: torch.Generator,
) -> torch.Tensor:
    n_dim = int(parent.numel())
    n_b = len(block_slices)
    n_pick = 1 if float(torch.rand((), generator=rng).item()) < 0.55 else min(2, n_b)
    chosen_b: list[int] = []
    for _ in range(n_pick):
        bi = int(torch.randint(0, n_b, (1,), generator=rng).item())
        if bi not in chosen_b:
            chosen_b.append(bi)
    sel_idx: list[int] = []
    for bi in chosen_b:
        sel_idx.extend(range(*block_slices[bi].indices(n_dim)))
    idx_t = torch.tensor(sel_idx, dtype=torch.long)
    k_sel = int(idx_t.numel())
    m_loc = torch.rand((k_sel,), generator=rng) < 0.45
    if not bool(m_loc.any().item()):
        m_loc[int(torch.randint(0, k_sel, (1,), generator=rng).item())] = True
    u_c = torch.rand((k_sel,), generator=rng, dtype=torch.float32).clamp(0.02, 0.98)
    cap = scale_std[idx_t] * float(max_jump_mult)
    jump = torch.clamp(torch.tan(math.pi * (u_c - 0.5)) * (scale_std[idx_t] * (0.85 * float(step_mult))), -cap, cap)
    out = parent.clone()
    out[idx_t[m_loc]] = out[idx_t[m_loc]] + jump[m_loc]
    return out


def _obl_reflect(
    elite: torch.Tensor,
    box_lo: torch.Tensor,
    box_hi: torch.Tensor,
    *,
    rng: torch.Generator,
) -> torch.Tensor:
    u = 0.5 + 0.5 * torch.rand(elite.shape, generator=rng, dtype=elite.dtype)
    refl = box_lo + box_hi - elite
    mid = 0.5 * (box_lo + box_hi)
    return mid + u * (refl - mid)


def _select_island(
    candidates: list[dict[str, Any]],
    *,
    target_n: int,
    gen_idx: int,
    evo_gens: int,
    stagnation: int,
    rng: torch.Generator,
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    valid = [c for c in candidates if math.isfinite(float(c["last"])) and float(c["last"]) > -1e4]
    if not valid:
        return [], {"t_temp": 0.02, "boltz_acc": 0, "newc_acc": 0}
    valid.sort(key=lambda e: float(e["rank_sc"]), reverse=True)

    unique_valid: list[dict[str, Any]] = []
    for ent in valid:
        if all(float(torch.norm(ent["x"] - k["x"], p=2).item()) > 1e-4 for k in unique_valid):
            unique_valid.append(ent)
    pool = list(unique_valid)
    t_n = max(2, int(target_n))
    n_elite = min(t_n, max(1, int(round(0.125 * t_n))))
    n_newc = min(max(0, t_n - n_elite), max(1, int(round(0.0833 * t_n)))) if (gen_idx > 0 and t_n >= 6) else 0
    n_inf = min(max(0, t_n - n_elite - n_newc), max(1, int(round(0.125 * t_n)))) if t_n >= 6 else 0
    n_tourn = max(0, t_n - n_elite - n_newc - n_inf)

    verified = sorted([e for e in pool if int(e["age"]) >= 1], key=lambda e: float(e["ema"]), reverse=True)
    selected: list[dict[str, Any]] = []
    chosen_ids: set[int] = set()
    for ent in verified[:n_elite]:
        selected.append(ent)
        chosen_ids.add(id(ent))
    for ent in pool:
        if len(selected) >= n_elite:
            break
        if id(ent) not in chosen_ids:
            selected.append(ent)
            chosen_ids.add(id(ent))
    rem = [e for e in pool if id(e) not in chosen_ids]

    newc_acc = 0
    if n_newc > 0 and rem:
        newcs = sorted([e for e in rem if int(e["age"]) == 0], key=lambda e: float(e["last"]), reverse=True)
        for ent in newcs[:n_newc]:
            selected.append(ent)
            chosen_ids.add(id(ent))
            newc_acc += 1
        rem = [e for e in rem if id(e) not in chosen_ids]

    for _ in range(n_tourn):
        if not rem:
            break
        pi, pe = _tourn_pick(rem, k=3, rng=rng)
        selected.append(pe)
        rem.pop(pi)

    top_sc = [float(e["rank_sc"]) for e in pool[: max(2, len(pool) // 2)]]
    sigma_pop = float(np.std(top_sc)) if len(top_sc) >= 2 else 0.015
    prog = float(gen_idx) / float(max(1, int(evo_gens)))
    tau_eff = min(2.2, (0.55 + 1.15 * max(0.0, min(1.0, 1.0 - prog))) * (1.0 + 0.04 * min(20, int(stagnation))))
    t_eff = max(0.008, tau_eff * max(sigma_pop, 0.01))
    s_ref = min((float(e["rank_sc"]) for e in selected), default=0.0)
    boltz_acc = 0
    if rem and len(selected) < t_n:
        kept: set[int] = set()
        for ri in torch.randperm(len(rem), generator=rng).tolist():
            if len(selected) >= t_n:
                break
            ds = min(0.0, float(rem[ri]["rank_sc"]) - s_ref)
            if float(torch.rand((), generator=rng).item()) < math.exp(max(-60.0, ds / max(1e-6, t_eff))):
                selected.append(rem[ri])
                kept.add(ri)
                boltz_acc += 1
        rem = [e for i, e in enumerate(rem) if i not in kept]

    while len(selected) < t_n and rem:
        pi, pe = _tourn_pick(rem, k=3, rng=rng)
        selected.append(pe)
        rem.pop(pi)
    while len(selected) < t_n:
        src = selected[len(selected) % len(selected)]
        selected.append(dict(src, x=src["x"].clone()))
    return selected[:t_n], {"t_temp": round(t_eff, 4), "boltz_acc": boltz_acc, "newc_acc": newc_acc}


def _clone_ent(e: dict[str, Any]) -> dict[str, Any]:
    return {
        "x": e["x"].to(dtype=torch.float32).clone(),
        "ema": float(e["ema"]),
        "last": float(e["last"]),
        "age": int(e["age"]),
        "rank_sc": float(e["rank_sc"]),
    }


def run_t3_meta4i_ga(
    *,
    train_seed: int,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    raw_bound: float,
    max_lsyn: float,
    max_d: int,
    eval_dev_fn: Callable[[torch.Tensor, int], torch.Tensor],
    eval_val_fn: Callable[[torch.Tensor], tuple[torch.Tensor, dict[str, float]]],
    format_decoded_fn: Callable[[torch.Tensor], dict[str, Any]],
) -> dict[str, Any]:
    """Run 4-Island Global+Local Metaheuristic GA (`meta4i_v2`) for T3 returning exact T3 train schema."""
    rng = torch.Generator(device="cpu").manual_seed(int(train_seed) * 7919 + 42)
    t0 = time.perf_counter()

    rb = max(0.5, float(raw_bound))
    low, high = make_wide_t3_bounds(raw_bound=rb, max_lsyn=max_lsyn)
    scale_std = ((high - low) / 6.0).clamp_min(1e-3)

    pop_size = max(4, int(n_pop))
    eff_islands = 4 if pop_size >= 32 else (2 if pop_size >= 16 else 1)
    base_sz = pop_size // eff_islands
    isl_sizes = [base_sz + (1 if i < (pop_size % eff_islands) else 0) for i in range(eff_islands)]
    n_total = 2 * pop_size

    def _clamp_vec(v: torch.Tensor) -> torch.Tensor:
        return v.to(dtype=torch.float32).clamp(-rb, rb)

    # Gen-0 wide LHS across 2*pop_size initial candidates
    x0 = sample_wide_lhs(n_total, low, high, rng=rng).clamp(-rb, rb)
    sc0 = eval_dev_fn(x0, 0).detach().cpu().to(dtype=torch.float32)

    islands: list[list[dict[str, Any]]] = []
    isl_best_ema: list[float] = []
    isl_stag: list[int] = []
    isl_step: list[float] = []
    cur = 0
    for sz in isl_sizes:
        seg = [
            {"x": x0[cur + j].clone(), "ema": float(sc0[cur + j].item()), "last": float(sc0[cur + j].item()), "age": 0, "rank_sc": float(sc0[cur + j].item())}
            for j in range(2 * sz)
        ]
        cur += 2 * sz
        kept, _ = _select_island(seg, target_n=sz, gen_idx=0, evo_gens=evo_gens, stagnation=0, rng=rng)
        islands.append(kept[:sz])
        isl_best_ema.append(0.25)
        isl_stag.append(0)
        isl_step.append(1.0)

    hof: list[tuple[float, torch.Tensor]] = []
    b0 = int(torch.argmax(sc0).item())
    hof.append((float(sc0[b0].item()), x0[b0].clone()))

    best_val = -1.0
    best_genome = x0[b0].clone()
    trace: list[dict[str, Any]] = []

    print(
        f"[META4I-GA] islands={eff_islands} pop={pop_size}+off={pop_size}={n_total} "
        f"rb={rb:.1f} | gen0 max={float(sc0.max().item()):.4f} med={float(torch.median(sc0).item()):.4f}",
        flush=True,
    )

    for gen in range(1, int(evo_gens) + 1):
        tg0 = time.perf_counter()

        # Ring migration every 10 gens
        if eff_islands > 1 and gen > 1 and (gen % 10 == 0):
            migs = [
                [_clone_ent(e) for e in sorted(isl, key=lambda z: float(z["ema"]), reverse=True)[:2]]
                for isl in islands
            ]
            for ii in range(eff_islands):
                islands[ii].sort(key=lambda z: float(z["rank_sc"]), reverse=True)
                for km, m in enumerate(migs[(ii - 1) % eff_islands]):
                    if len(islands[ii]) > km + 2:
                        islands[ii][-(km + 1)] = m

        parent_blocks: list[torch.Tensor] = []
        offspring_blocks: list[torch.Tensor] = []
        for ii, isl in enumerate(islands):
            sz = isl_sizes[ii]
            p_stack = torch.stack([e["x"] for e in isl], dim=0)
            parent_blocks.append(p_stack)
            v_isl = sorted(isl, key=lambda e: float(e["rank_sc"]), reverse=True)
            v_stack = torch.stack([e["x"] for e in v_isl], dim=0)
            box_lo = torch.minimum(low, v_stack.min(dim=0).values)
            box_hi = torch.maximum(high, v_stack.max(dim=0).values)

            stag = int(isl_stag[ii])
            step_s = float(isl_step[ii])
            p_a, p_b, p_c, p_d = (0.20, 0.20, 0.38, 0.22) if stag >= 10 else (0.35, 0.25, 0.25, 0.15)
            n_d = max(1, int(round(sz * p_d))) if sz >= 4 else 0
            n_imm = max(1, n_d // 2) if n_d > 0 else 0
            imm_pool = sample_wide_lhs(max(1, n_imm), low, high, rng=rng).clamp(-rb, rb)
            pbest_k = max(2, int(round(0.20 * len(v_isl))))

            off_l: list[torch.Tensor] = []
            for ko in range(sz):
                u_tr = float(torch.rand((), generator=rng).item())
                if ko < n_imm:
                    ch = imm_pool[ko]
                elif ko < n_d:
                    es = v_isl[int(torch.randint(0, min(pbest_k, len(v_isl)), (1,), generator=rng).item())]["x"]
                    ch = _obl_reflect(es, box_lo, box_hi, rng=rng)
                elif u_tr < (p_a / max(1e-6, p_a + p_b + p_c)):
                    i1, e1 = _tourn_pick(v_isl, k=3, rng=rng)
                    _, e2 = _tourn_pick(v_isl, k=3, rng=rng, exclude_idx=i1)
                    ch = _crossover_blocks(e1["x"], e2["x"], block_slices=T3_BLOCK_SLICES, alpha_blx=0.50, rng=rng)
                    loc_m = 0.20 if stag < 12 else 0.30
                    ch = _mutate_local(ch, scale_std=scale_std, scale_mult=loc_m, rng=rng)
                elif u_tr < ((p_a + p_b) / max(1e-6, p_a + p_b + p_c)):
                    _, ec = _tourn_pick(v_isl, k=2, rng=rng)
                    ep = v_isl[int(torch.randint(0, min(pbest_k, len(v_isl)), (1,), generator=rng).item())]
                    r1 = v_isl[int(torch.randint(0, len(v_isl), (1,), generator=rng).item())]
                    r2 = v_isl[int(torch.randint(0, len(v_isl), (1,), generator=rng).item())]
                    ch = _de_step(ec["x"], ep["x"], r1["x"], r2["x"], scale_std=scale_std, step_mult=min(1.5, step_s), rng=rng)
                else:
                    _, ep = _tourn_pick(v_isl, k=3, rng=rng)
                    ch = _cauchy_jump(ep["x"], block_slices=T3_BLOCK_SLICES, scale_std=scale_std, step_mult=min(1.8, step_s), rng=rng)
                off_l.append(_clamp_vec(ch))
            offspring_blocks.append(torch.stack(off_l, dim=0))

        cand_x = torch.cat([torch.cat(parent_blocks, dim=0), torch.cat(offspring_blocks, dim=0)], dim=0)
        scores = eval_dev_fn(cand_x, gen).detach().cpu().to(dtype=torch.float32)

        p_off, o_off = 0, pop_size
        restarts = 0
        for ii, sz in enumerate(isl_sizes):
            isl = islands[ii]
            joint: list[dict[str, Any]] = []
            for j in range(sz):
                sp = float(scores[p_off + j].item())
                if math.isfinite(sp):
                    oe = isl[j]
                    na = int(oe["age"]) + 1
                    al = max(0.25, 1.0 / float(na + 1))
                    em = (1.0 - al) * float(oe["ema"]) + al * sp
                    joint.append({"x": oe["x"].clone(), "ema": em, "last": sp, "age": na, "rank_sc": em})
            for j in range(sz):
                sj = float(scores[o_off + j].item())
                if math.isfinite(sj):
                    joint.append({"x": offspring_blocks[ii][j].clone(), "ema": sj, "last": sj, "age": 0, "rank_sc": sj - 0.006})
            p_off += sz
            o_off += sz

            new_isl, _ = _select_island(joint, target_n=sz, gen_idx=gen, evo_gens=evo_gens, stagnation=isl_stag[ii], rng=rng)
            if new_isl:
                islands[ii] = new_isl

            ver_i = [e for e in islands[ii] if int(e["age"]) >= 2] or [e for e in islands[ii] if int(e["age"]) >= 1]
            cur_ema = max((float(e["ema"]) for e in ver_i), default=isl_best_ema[ii])
            if cur_ema >= isl_best_ema[ii] + 0.005:
                isl_best_ema[ii] = cur_ema
                isl_stag[ii] = 0
                isl_step[ii] = max(0.65, float(isl_step[ii]) * 0.92)
            else:
                isl_best_ema[ii] = max(isl_best_ema[ii], cur_ema)
                isl_stag[ii] += 1
                if isl_stag[ii] >= 12:
                    isl_step[ii] = min(1.80, float(isl_step[ii]) * 1.06)
                if isl_stag[ii] >= 30 and isl_best_ema[ii] < 0.275 and sz > 4:
                    islands[ii].sort(key=lambda e: float(e["ema"]), reverse=True)
                    keep_t = islands[ii][:3]
                    fb_n = sz - len(keep_t)
                    fb_x = sample_wide_lhs(fb_n, low, high, rng=rng).clamp(-rb, rb)
                    islands[ii] = keep_t + [
                        {"x": fb_x[k].clone(), "ema": 0.25, "last": 0.25, "age": 0, "rank_sc": 0.244}
                        for k in range(fb_n)
                    ]
                    isl_stag[ii] = 0
                    isl_step[ii] = 1.15
                    restarts += 1

        bi = int(torch.argmax(scores).item())
        bsc = float(scores[bi].item())
        if math.isfinite(bsc):
            gw = cand_x[bi].clone()
            if all(float(torch.norm(gw - hg, p=2).item()) > 1e-3 for _, hg in hof):
                hof.append((bsc, gw))
                hof.sort(key=lambda it: it[0], reverse=True)
                hof = hof[:12]

        gen_dt = time.perf_counter() - tg0
        if gen == 1 or gen % 5 == 0 or gen == int(evo_gens):
            all_pop = [e for isl in islands for e in isl]
            ver_all = sorted(all_pop, key=lambda e: (1 if int(e["age"]) >= 1 else 0, float(e["ema"])), reverse=True)
            cand_pool = [e["x"] for e in ver_all[:6]] + [g for _, g in hof[:4]]
            uniq_v: list[torch.Tensor] = []
            for c in cand_pool:
                if all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in uniq_v):
                    uniq_v.append(c)
            top_v = torch.stack(uniq_v[:6], dim=0)
            v_fit, v_fl = eval_val_fn(top_v)
            vi = int(torch.argmax(v_fit).item())
            vs = float(v_fit[vi].item())
            if vs > best_val:
                best_val = vs
                best_genome = top_v[vi].detach().cpu().clone()
            dec_b = format_decoded_fn(best_genome)
            pop_m = float(np.mean([float(e["last"]) for e in all_pop]))
            rst_s = f" rst={restarts}" if restarts > 0 else ""
            print(
                f"[gen {gen:3d}/{evo_gens}] {gen_dt:.1f}s | dev_best={bsc:.4f} popM={pop_m:.4f} "
                f"| val_best={best_val:.4f} sc={float(np.mean(isl_step)):.2f} stg={max(isl_stag):2d}{rst_s} "
                f"| D={dec_b['d_ticks']} lu={dec_b['lam_u']:.3f} lsyn={dec_b['l_syn']:.3f} "
                f"nu={dec_b['nu']:.3f} cv2u={dec_b['c_v2u']:.2f} cfb={dec_b['c_fb']:.2f} "
                f"becho={dec_b['beta_echo']:.2f} | curl={v_fl['curl_rms']:.4f} echo={v_fl['echo_v_rms']:.4f}",
                flush=True,
            )
            trace.append(
                {
                    "gen": gen,
                    "sec": round(gen_dt, 2),
                    "dev_best": round(bsc, 5),
                    "pop_mean": round(pop_m, 5),
                    "val_best": round(best_val, 5),
                    "curl_rms": round(v_fl["curl_rms"], 5),
                    "v_norm": round(v_fl["v_norm_mean"], 5),
                    "echo_v_rms": round(v_fl["echo_v_rms"], 5),
                }
            )

    return {
        "optimizer": "ga",
        "ga_version": "meta4i_v2",
        "best_raw_genome": [float(x) for x in best_genome.tolist()],
        "decoded_genome": format_decoded_fn(best_genome),
        "best_val_score": round(best_val, 5),
        "train_wall_sec": round(time.perf_counter() - t0, 2),
        "trace": trace,
    }
