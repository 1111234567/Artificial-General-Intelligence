"""Self-contained 4-Island Zero-SA, Zero-Score-Prior Metaheuristic GA (`meta4i_v3`) for T3 18D Dual-Role Genomes.

Clean upgrade over `meta4i_v2`:
  1. ZERO Simulated Annealing / ZERO Boltzmann losers — Layer 4 uses Top-Half Farthest-Point
     Diversity (`12.5%` slots, picked strictly from the upper half of remaining valid candidates
     in `scale_std`-normalized genotype space).
  2. ZERO Score/Task Priors — strictly invariant to any positive affine score transform `a * f(x) + b`
     (`a > 0`): scale-free IQR mild newcomer conservatism (`0.15 * IQR`), scale-free stagnation watermark
     (`ref_ema + 0.12 * IQR`, no one-way ratchet, no hardcoded `0.25` / `0.275` floor), and `best_val = -inf`.
  3. Preserves fast breakthrough pivoting (`alpha_min = 0.25`, no `age >= 1` LCB lag), permanent verified
     (`age >= 3`) Hall of Fame, ring migration every 10 gens, 4-track exploration (functional-block BLX-0.50,
     clamped current-to-pbest/1 DE, 1-2-block truncated Cauchy, wide-LHS + island-box OBL), and atomic
     checkpoint resume (`state_out`) for long Colab L4 runs.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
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


def _tourn_pick(
    pool: list[dict[str, Any]],
    *,
    k: int = 3,
    probs: tuple[float, float, float] = (0.75, 0.20, 0.05),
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


def _clone_ent(e: dict[str, Any]) -> dict[str, Any]:
    return {
        "x": e["x"].to(dtype=torch.float32).clone(),
        "ema": float(e["ema"]),
        "last": float(e["last"]),
        "age": int(e["age"]),
        "rank_sc": float(e["rank_sc"]),
    }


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
    """Zero-SA, zero-score-prior 4-layer island survivor selection (`meta4i_v3`).

    Layer 1: Hard verified elitism (`age >= 1`, top `12.5%` by `ema` — immediate pivot on breakthroughs).
    Layer 2: Qualified newcomer slots (`age == 0`, top `8.3%` by `last` strictly >= pool median).
    Layer 3: Rank-based probabilistic `k=3` tournament (`75%/20%/5%`) for `~66.7%` of slots.
    Layer 4: Top-Half Farthest-Point Diversity (`12.5%` slots) — picks the most genotypically distinct
             candidates strictly from the UPPER HALF of remaining valid candidates in `scale_std`-normalized
             space (replaces Boltzmann SA with zero temperature, zero garbage losers, 100% affine invariance).
    """
    valid = [
        c for c in candidates
        if math.isfinite(float(c["last"])) and bool(torch.isfinite(c["x"]).all().item())
    ]
    if not valid:
        return [], {"newc_acc": 0, "div_acc": 0, "n_valid": 0}
    valid.sort(key=lambda e: float(e["rank_sc"]), reverse=True)

    unique_valid: list[dict[str, Any]] = []
    for ent in valid:
        if all(float(torch.norm(ent["x"] - k["x"], p=2).item()) > float(dedup_tol) for k in unique_valid):
            unique_valid.append(ent)
    pool = list(unique_valid)
    t_n = max(2, int(target_n))
    if len(pool) < t_n:
        for ent in valid:
            if len(pool) >= t_n:
                break
            if ent not in pool:
                pool.append(ent)

    n_elite = min(t_n, max(1, int(round(float(elite_frac) * t_n))))
    n_newc = min(max(0, t_n - n_elite), max(1, int(round(float(newcomer_frac) * t_n)))) if (float(newcomer_frac) > 0.0 and gen_idx > 0 and t_n >= 6) else 0
    n_div = min(max(0, t_n - n_elite - n_newc), max(1, int(round(float(diversity_frac) * t_n)))) if (float(diversity_frac) > 0.0 and gen_idx > 0 and t_n >= 6) else 0
    n_tourn = max(0, t_n - n_elite - n_newc - n_div)

    # Layer 1: Hard verified elitism (`age >= 1` ranked directly by EMA)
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

    # Layer 2: Qualified newcomer exploration slots (strictly >= pool median)
    newc_acc = 0
    if n_newc > 0 and rem:
        med_last = float(np.median([float(e["last"]) for e in pool]))
        newcs = sorted(
            [e for e in rem if int(e["age"]) == 0 and float(e["last"]) >= med_last],
            key=lambda e: float(e["last"]),
            reverse=True,
        )
        for ent in newcs[:n_newc]:
            selected.append(ent)
            chosen_ids.add(id(ent))
            newc_acc += 1
        rem = [e for e in rem if id(e) not in chosen_ids]

    # Layer 3: Rank-based probabilistic k=3 tournament (75/20/5)
    k_eff_cfg = max(2, int(tournament_k))
    for _ in range(n_tourn):
        if not rem:
            break
        pi, pe = _tourn_pick(rem, k=k_eff_cfg, rng=rng)
        selected.append(pe)
        rem.pop(pi)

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
        pi, pe = _tourn_pick(rem, k=k_eff_cfg, rng=rng)
        selected.append(pe)
        rem.pop(pi)
    while len(selected) < t_n and selected:
        src = selected[len(selected) % len(selected)]
        selected.append(_clone_ent(src))

    return selected[:t_n], {"newc_acc": int(newc_acc), "div_acc": int(div_acc), "n_valid": len(valid)}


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
    log_every: int = 5,
    state_out: Path | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 4-Island Zero-SA, Zero-Score-Prior Metaheuristic GA (`meta4i_v3`) for T3 returning exact T3 train schema."""
    rng = torch.Generator(device="cpu").manual_seed(int(train_seed) * 7919 + 42)
    t0 = time.perf_counter()

    rb = max(0.5, float(raw_bound))
    low, high = make_wide_t3_bounds(raw_bound=rb, max_lsyn=max_lsyn)
    scale_std = ((high - low) / 6.0).clamp_min(1e-3)
    inv_sc = 1.0 / scale_std.clamp_min(1e-6)

    pop_size = max(4, int(n_pop))
    eff_islands = 4 if pop_size >= 32 else (2 if pop_size >= 16 else 1)
    base_sz = pop_size // eff_islands
    isl_sizes = [base_sz + (1 if i < (pop_size % eff_islands) else 0) for i in range(eff_islands)]
    n_total = 2 * pop_size

    def _clamp_vec(v: torch.Tensor) -> torch.Tensor:
        return v.to(dtype=torch.float32).clamp(-rb, rb)

    # Optional atomic resume from compatible `meta4i_v3` state checkpoint
    resumed_st: dict[str, Any] | None = None
    if state_out is not None and state_out.is_file():
        st_cand = torch.load(state_out, map_location="cpu", weights_only=False)
        meta_ok = True
        if resume_meta:
            for mk, mv in resume_meta.items():
                if st_cand.get(mk) != mv:
                    meta_ok = False
                    break
        if (
            meta_ok
            and st_cand.get("ga_version") == "meta4i_v3"
            and int(st_cand.get("train_seed", -1)) == int(train_seed)
            and int(st_cand.get("n_pop", -1)) == pop_size
            and int(st_cand.get("n_islands", -1)) == eff_islands
            and abs(float(st_cand.get("raw_bound", -1.0)) - rb) < 1e-6
            and abs(float(st_cand.get("max_lsyn", -1.0)) - float(max_lsyn)) < 1e-6
            and int(st_cand.get("max_d", -1)) == int(max_d)
        ):
            resumed_st = st_cand

    if resumed_st is not None:
        islands = [[_clone_ent(e) for e in isl] for isl in resumed_st["islands"]]
        isl_ref_ema = [float(x) for x in resumed_st["isl_ref_ema"]]
        isl_stag = [int(x) for x in resumed_st["isl_stag"]]
        isl_step = [float(x) for x in resumed_st["isl_step"]]
        hof = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st["hof"]]
        hof_ver = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st["hof_ver"]]
        best_val = float(resumed_st["best_val"])
        best_genome = resumed_st["best_genome"].to(dtype=torch.float32).clone()
        trace = list(resumed_st["trace"])
        gen_times = [float(x) for x in resumed_st.get("gen_times", [])]
        elapsed_prev = float(resumed_st.get("elapsed_sec", 0.0))
        rng.set_state(resumed_st["rng_state"])
        start_gen = int(resumed_st["last_gen"]) + 1
        print(
            f"[META4I-GA] meta4i_v3 RESUMED from gen {start_gen - 1}/{evo_gens} | islands={eff_islands} "
            f"pop={pop_size}+off={pop_size}={n_total} rb={rb:.1f} | best_val={best_val:.4f}",
            flush=True,
        )
    else:
        # Gen-0 wide LHS across 2*pop_size initial candidates
        x0 = sample_wide_lhs(n_total, low, high, rng=rng).clamp(-rb, rb)
        sc0 = eval_dev_fn(x0, 0).detach().cpu().to(dtype=torch.float32)

        islands = []
        isl_ref_ema = [-math.inf for _ in range(eff_islands)]
        isl_stag = [0 for _ in range(eff_islands)]
        isl_step = [1.0 for _ in range(eff_islands)]
        cur = 0
        for sz in isl_sizes:
            seg = [
                {
                    "x": x0[cur + j].clone(),
                    "ema": float(sc0[cur + j].item()),
                    "last": float(sc0[cur + j].item()),
                    "age": 0,
                    "rank_sc": float(sc0[cur + j].item()),
                }
                for j in range(2 * sz)
            ]
            cur += 2 * sz
            kept, _ = ga_select_island_survivors_v3(seg, target_n=sz, gen_idx=0, scale_std=scale_std, rng=rng)
            if len(kept) < sz:
                fb = sample_wide_lhs(sz - len(kept), low, high, rng=rng).clamp(-rb, rb)
                for kf in range(fb.shape[0]):
                    kept.append({"x": fb[kf].clone(), "ema": float("nan"), "last": float("nan"), "age": -1, "rank_sc": float("-inf")})
            islands.append(kept[:sz])

        hof = []
        hof_ver = []
        finite0 = torch.isfinite(sc0)
        b0 = int(torch.argmax(torch.where(finite0, sc0, torch.full_like(sc0, float("-inf")))).item())
        if bool(finite0[b0].item()):
            hof.append((float(sc0[b0].item()), x0[b0].clone()))

        best_val = -math.inf
        best_genome = x0[b0].clone()
        trace = []
        gen_times = []
        elapsed_prev = 0.0
        start_gen = 1

        sc0_fin = sc0[finite0]
        sc0_max = float(sc0_fin.max().item()) if sc0_fin.numel() > 0 else float("nan")
        sc0_med = float(torch.median(sc0_fin).item()) if sc0_fin.numel() > 0 else float("nan")
        print(
            f"[META4I-GA] meta4i_v3 zero_SA zero_score_prior | islands={eff_islands} pop={pop_size}+off={pop_size}={n_total} "
            f"rb={rb:.1f} | gen0 max={sc0_max:.4f} med={sc0_med:.4f}",
            flush=True,
        )

    for gen in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()

        # Ring migration every 10 gens (top 2 verified elites with scale_std-normalized dedup)
        if eff_islands > 1 and gen > 1 and (gen % 10 == 0):
            migs: list[list[dict[str, Any]]] = []
            for isl in islands:
                ver_m = sorted(
                    [e for e in isl if int(e["age"]) >= 1 and math.isfinite(float(e["last"]))],
                    key=lambda z: float(z["ema"]),
                    reverse=True,
                )
                if not ver_m:
                    ver_m = sorted(
                        [e for e in isl if math.isfinite(float(e["last"]))],
                        key=lambda z: float(z["rank_sc"]),
                        reverse=True,
                    )
                migs.append([_clone_ent(e) for e in ver_m[:2]])
            for ii in range(eff_islands):
                src_m = migs[(ii - 1) % eff_islands]
                if not src_m:
                    continue
                islands[ii].sort(key=lambda z: float(z["rank_sc"]), reverse=True)
                rep_slot = len(islands[ii]) - 1
                min_keep = min(4, max(1, len(islands[ii]) // 2))
                for m in src_m:
                    if rep_slot <= min_keep:
                        break
                    if all(float(torch.norm((m["x"] - ex["x"]) * inv_sc, p=2).item()) > 1e-2 for ex in islands[ii][:rep_slot]):
                        islands[ii][rep_slot] = m
                        rep_slot -= 1

        parent_blocks: list[torch.Tensor] = []
        offspring_blocks: list[torch.Tensor] = []
        for ii, isl in enumerate(islands):
            sz = isl_sizes[ii]
            p_stack = torch.stack([e["x"] for e in isl], dim=0)
            parent_blocks.append(p_stack)

            v_isl = [e for e in isl if math.isfinite(float(e["last"]))] or list(isl)
            v_isl.sort(key=lambda e: float(e["rank_sc"]), reverse=True)
            v_stack = torch.stack([e["x"] for e in v_isl], dim=0)
            box_lo = torch.minimum(low, v_stack.min(dim=0).values)
            box_hi = torch.maximum(high, v_stack.max(dim=0).values)

            stag = int(isl_stag[ii])
            step_s = float(isl_step[ii])
            p_a, p_b, p_c, p_d = (0.22, 0.20, 0.38, 0.20) if stag >= 10 else (0.35, 0.25, 0.25, 0.15)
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
                    i_cur, ec = _tourn_pick(v_isl, k=2, rng=rng)
                    ep = v_isl[int(torch.randint(0, min(pbest_k, len(v_isl)), (1,), generator=rng).item())]
                    r1_i = int(torch.randint(0, len(v_isl), (1,), generator=rng).item())
                    if len(v_isl) >= 2 and r1_i == i_cur:
                        r1_i = (r1_i + 1) % len(v_isl)
                    r2_i = int(torch.randint(0, len(v_isl), (1,), generator=rng).item())
                    if len(v_isl) >= 3:
                        for _ in range(6):
                            if r2_i != i_cur and r2_i != r1_i:
                                break
                            r2_i = int(torch.randint(0, len(v_isl), (1,), generator=rng).item())
                    ch = _de_step(
                        ec["x"], ep["x"], v_isl[r1_i]["x"], v_isl[r2_i]["x"],
                        scale_std=scale_std, step_mult=min(1.5, step_s), rng=rng,
                    )
                else:
                    _, ep = _tourn_pick(v_isl, k=3, rng=rng)
                    ch = _cauchy_jump(
                        ep["x"], block_slices=T3_BLOCK_SLICES,
                        scale_std=scale_std, step_mult=min(1.8, step_s), rng=rng,
                    )
                off_l.append(_clamp_vec(ch))
            offspring_blocks.append(torch.stack(off_l, dim=0))

        cand_x = torch.cat([torch.cat(parent_blocks, dim=0), torch.cat(offspring_blocks, dim=0)], dim=0)
        scores = eval_dev_fn(cand_x, gen).detach().cpu().to(dtype=torch.float32)

        p_off, o_off = 0, pop_size
        tot_newc = 0
        tot_div = 0
        for ii, sz in enumerate(isl_sizes):
            isl = islands[ii]
            par_valid_sc = [float(scores[p_off + j].item()) for j in range(sz) if math.isfinite(float(scores[p_off + j].item()))]
            off_valid_sc = [float(scores[o_off + j].item()) for j in range(sz) if math.isfinite(float(scores[o_off + j].item()))]
            isl_iqr = _robust_score_scale(par_valid_sc + off_valid_sc)

            joint: list[dict[str, Any]] = []
            for j in range(sz):
                sp = float(scores[p_off + j].item())
                if math.isfinite(sp):
                    oe = isl[j]
                    old_age = int(oe["age"])
                    if old_age < 0 or not math.isfinite(float(oe["ema"])):
                        na = 0
                        em = sp
                        rsc = sp - 0.15 * isl_iqr
                    else:
                        na = old_age + 1
                        al = max(0.25, 1.0 / float(na + 1))
                        em = (1.0 - al) * float(oe["ema"]) + al * sp
                        rsc = em
                    joint.append({"x": oe["x"].clone(), "ema": em, "last": sp, "age": na, "rank_sc": rsc})
            for j in range(sz):
                sj = float(scores[o_off + j].item())
                if math.isfinite(sj):
                    # Scale-free mild newcomer conservatism (0.15 * IQR, zero lag once age >= 1)
                    joint.append({"x": offspring_blocks[ii][j].clone(), "ema": sj, "last": sj, "age": 0, "rank_sc": sj - 0.15 * isl_iqr})
            p_off += sz
            o_off += sz

            new_isl, st_i = ga_select_island_survivors_v3(joint, target_n=sz, gen_idx=gen, scale_std=scale_std, rng=rng)
            if new_isl:
                islands[ii] = new_isl
            tot_newc += int(st_i["newc_acc"])
            tot_div += int(st_i["div_acc"])

            # Fixed scale-free stagnation watermark (NO one-way ratchet, NO hardcoded score floor!)
            ver_i = [e for e in islands[ii] if int(e["age"]) >= 2 and math.isfinite(float(e["last"]))]
            if not ver_i:
                ver_i = [e for e in islands[ii] if int(e["age"]) >= 1 and math.isfinite(float(e["last"]))]
            if ver_i:
                cur_ema = max(float(e["ema"]) for e in ver_i)
                if (not math.isfinite(isl_ref_ema[ii])) or (cur_ema >= isl_ref_ema[ii] + 0.12 * isl_iqr):
                    isl_ref_ema[ii] = cur_ema
                    isl_stag[ii] = 0
                    isl_step[ii] = max(0.65, float(isl_step[ii]) * 0.92)
                else:
                    isl_stag[ii] += 1
                    if isl_stag[ii] >= 12:
                        isl_step[ii] = min(1.80, float(isl_step[ii]) * 1.06)
            else:
                isl_stag[ii] += 1

        all_pop = [e for isl in islands for e in isl]

        # Permanent verified (`age >= 3`) Hall of Fame (deduped in scale_std-normalized space)
        for ent_v in all_pop:
            if int(ent_v["age"]) >= 3 and math.isfinite(float(ent_v["last"])):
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
            hof_ver.sort(key=lambda it: it[0], reverse=True)
            hof_ver = hof_ver[:8]

        finite_s = torch.isfinite(scores)
        bi = int(torch.argmax(torch.where(finite_s, scores, torch.full_like(scores, float("-inf")))).item())
        bsc = float(scores[bi].item())
        if math.isfinite(bsc):
            gw = cand_x[bi].clone()
            if all(float(torch.norm(gw - hg, p=2).item()) > 1e-3 for _, hg in hof):
                hof.append((bsc, gw))
                hof.sort(key=lambda it: it[0], reverse=True)
                hof = hof[:6]

        gen_dt = time.perf_counter() - tg0
        gen_times.append(gen_dt)

        do_log = (gen == 1) or (gen == int(evo_gens)) or (log_every > 0 and gen % int(log_every) == 0)
        if do_log:
            cand_pool: list[torch.Tensor] = []
            if gen == int(evo_gens):
                # Final generation: thorough cross-island verified candidate sweep + full verified HoF
                for isl in islands:
                    ver_i = sorted([e for e in isl if int(e["age"]) >= 2 and math.isfinite(float(e["last"]))], key=lambda e: float(e["ema"]), reverse=True)
                    if not ver_i:
                        ver_i = sorted([e for e in isl if int(e["age"]) >= 1 and math.isfinite(float(e["last"]))], key=lambda e: float(e["ema"]), reverse=True)
                    if not ver_i:
                        ver_i = sorted([e for e in isl if math.isfinite(float(e["last"]))], key=lambda e: float(e["rank_sc"]), reverse=True)
                    cand_pool.extend(e["x"] for e in ver_i[:3])
                cand_pool.extend(g for _, g in hof_ver[:8])
                if len(cand_pool) < 4:
                    cand_pool.extend(g for _, g in hof[:6])
                max_val_cands = 16
            else:
                ver_all = sorted(
                    [e for e in all_pop if math.isfinite(float(e["last"]))],
                    key=lambda e: (1 if int(e["age"]) >= 1 else 0, float(e["ema"])),
                    reverse=True,
                )
                cand_pool.extend(e["x"] for e in ver_all[:4])
                cand_pool.extend(g for _, g in hof_ver[:4])
                if len(cand_pool) < 4:
                    cand_pool.extend(g for _, g in hof[:4])
                max_val_cands = 6

            uniq_v: list[torch.Tensor] = []
            for c in cand_pool:
                if torch.isfinite(c).all() and all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in uniq_v):
                    uniq_v.append(c)
            if not uniq_v:
                uniq_v.append(best_genome)
            top_v = torch.stack(uniq_v[:max_val_cands], dim=0)
            v_fit, v_fl = eval_val_fn(top_v)
            v_fit_cpu = v_fit.detach().cpu().to(dtype=torch.float32)
            vi = int(torch.argmax(v_fit_cpu).item())
            vs = float(v_fit_cpu[vi].item())
            if math.isfinite(vs) and vs > best_val:
                best_val = vs
                best_genome = top_v[vi].detach().cpu().clone()

            dec_b = format_decoded_fn(best_genome)
            valid_lasts = [float(e["last"]) for e in all_pop if math.isfinite(float(e["last"]))]
            pop_m = float(np.mean(valid_lasts)) if valid_lasts else bsc
            g_std = float(torch.stack([e["x"] for e in all_pop], dim=0).std(dim=0).mean().item())
            print(
                f"[gen {gen:3d}/{evo_gens}] {gen_dt:.1f}s | dev_best={bsc:.4f} popM={pop_m:.4f} "
                f"| val_best={best_val:.4f} n={tot_newc:2d} d={tot_div:2d} sc={float(np.mean(isl_step)):.2f} "
                f"stg={max(isl_stag):2d} std={g_std:.2f} "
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
                    "newc_acc": int(tot_newc),
                    "div_acc": int(tot_div),
                    "step_scale": round(float(np.mean(isl_step)), 3),
                    "max_stag": int(max(isl_stag)),
                    "global_std": round(g_std, 3),
                    "curl_rms": round(v_fl["curl_rms"], 5),
                    "v_norm": round(v_fl["v_norm_mean"], 5),
                    "echo_v_rms": round(v_fl["echo_v_rms"], 5),
                }
            )

            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                payload: dict[str, Any] = {
                    "ga_version": "meta4i_v3",
                    "optimizer": "ga",
                    "train_seed": int(train_seed),
                    "n_pop": int(pop_size),
                    "n_islands": int(eff_islands),
                    "raw_bound": float(rb),
                    "max_lsyn": float(max_lsyn),
                    "max_d": int(max_d),
                    "evo_gens": int(evo_gens),
                    "last_gen": int(gen),
                    "islands": islands,
                    "isl_ref_ema": isl_ref_ema,
                    "isl_stag": isl_stag,
                    "isl_step": isl_step,
                    "hof": hof,
                    "hof_ver": hof_ver,
                    "best_val": float(best_val),
                    "best_genome": best_genome.clone(),
                    "trace": trace,
                    "gen_times": gen_times,
                    "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
                    "rng_state": rng.get_state(),
                }
                if resume_meta:
                    payload.update(resume_meta)
                torch.save(payload, tmp_p)
                os.replace(tmp_p, state_out)

    total_wall = elapsed_prev + (time.perf_counter() - t0)
    return {
        "optimizer": "ga",
        "ga_version": "meta4i_v3",
        "n_pop": int(pop_size),
        "n_islands": int(eff_islands),
        "evo_gens": int(evo_gens),
        "best_raw_genome": [float(x) for x in best_genome.tolist()],
        "decoded_genome": format_decoded_fn(best_genome),
        "best_val_score": round(best_val, 5),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "train_wall_sec": round(total_wall, 2),
        "trace": trace,
    }
