"""Pure black-box Speciated SHADE optimizer extracted from `highres_fluid_genetics.py`."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.evo.io_utils import _atomic_torch_save, _json_sanitize
from experiments.evo.ops.base import (
    eval_blackbox_batch,
    make_bounds_scale,
    normalize_bounds,
    normalize_init_center,
    prepare_state_paths,
    sample_wide_lhs,
    sanitize_checkpoint_gens,
)
from experiments.evo.spec import OpResult, OpSpec


SHADE_SPEC = OpSpec(
    op_id="shade_speciated",
    display_name="Speciated SHADE (Niche Leaders + Archive + M_F/M_CR Lehmer)",
    category="differential_evolution",
    supports_canonicalize=True,
    supports_resume=True,
    default_n_pop=192,
    description=(
        "Pure black-box Speciated SHADE with adaptive compatibility radius, external archive, "
        "Cauchy F / Normal CR historical Lehmer memory pools, current-to-pbest/1 mutation, "
        "binomial crossover, and boundary clamping."
    ),
)


def default_feature_vec(
    x: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
) -> torch.Tensor:
    """Map `[..., D]` vectors into bounded normalized `[-1, 1]^D` coordinates for speciation."""
    mid = 0.5 * (low + high).to(device=x.device, dtype=x.dtype)
    half_span = (0.5 * (high - low)).clamp_min(1e-6).to(device=x.device, dtype=x.dtype)
    return torch.tanh((x - mid) / half_span)


def speciate_population(
    phenos: torch.Tensor,
    scores: torch.Tensor,
    compat_thresh: float,
    *,
    min_thresh: float = 0.15,
    max_thresh: float = 6.0,
) -> tuple[list[list[int]], float]:
    """Group living individuals into distance niches using fitness-ordered greedy leaders."""
    order = torch.argsort(scores, descending=True).tolist()
    leaders: list[torch.Tensor] = []
    species: list[list[int]] = []

    for idx in order:
        p = phenos[idx]
        if not leaders:
            leaders.append(p)
            species.append([idx])
            continue
        dists = [float(torch.norm(p - l_vec, p=2).item()) for l_vec in leaders]
        best_s = int(np.argmin(dists))
        if dists[best_s] <= compat_thresh:
            species[best_s].append(idx)
        else:
            leaders.append(p)
            species.append([idx])

    k_sp = len(species)
    new_thresh = float(compat_thresh)
    if k_sp < 3:
        new_thresh = max(float(min_thresh), new_thresh * 0.90)
    elif k_sp > 8:
        new_thresh = min(float(max_thresh), new_thresh * 1.12)
    return species, new_thresh


def _sample_cauchy_pos(rng: torch.Generator, loc: float, scale: float = 0.1) -> float:
    for _ in range(32):
        u = float(torch.rand((), generator=rng).item())
        val = loc + scale * math.tan(math.pi * (min(0.999, max(0.001, u)) - 0.5))
        if val > 0.0:
            return min(1.0, val)
    return max(0.05, min(1.0, loc))


def _sample_norm_unit(rng: torch.Generator, loc: float, scale: float = 0.1) -> float:
    z = float(torch.randn((), generator=rng).item())
    return max(0.0, min(1.0, loc + scale * z))


def generate_shade_offspring(
    *,
    pop: torch.Tensor,
    phenos: torch.Tensor,
    scores: torch.Tensor,
    species: list[list[int]],
    archive: list[tuple[torch.Tensor, torch.Tensor]],
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    compat_thresh: float,
    scale_std: torch.Tensor,
    low: torch.Tensor | None = None,
    high: torch.Tensor | None = None,
    clamp_bounds: bool = True,
    pbest_frac: float = 0.35,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate within-species SHADE `current-to-pbest/1` + binomial crossover offspring with optional clamping."""
    _ = scores
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    h_sz = int(mem_f.numel())
    offspring = torch.empty_like(pop)
    f_used = torch.empty((n_pop,), dtype=torch.float32)
    cr_used = torch.empty((n_pop,), dtype=torch.float32)

    species_leaders = [phenos[sp[0]] for sp in species]
    ind_to_sp: dict[int, int] = {}
    for s_idx, sp in enumerate(species):
        for i_m in sp:
            ind_to_sp[i_m] = s_idx

    arch_phenos = torch.stack([a[1] for a in archive], dim=0) if archive else None
    arch_genomes = torch.stack([a[0] for a in archive], dim=0) if archive else None

    for i in range(n_pop):
        s_idx = ind_to_sp[i]
        sp = species[s_idx]
        r_h = int(torch.randint(0, h_sz, (), generator=rng).item())
        f_i = _sample_cauchy_pos(rng, float(mem_f[r_h].item()), 0.1)
        cr_raw = float(mem_cr[r_h].item())
        cr_i = 0.0 if cr_raw < 0.0 else _sample_norm_unit(rng, cr_raw, 0.1)
        f_used[i] = f_i
        cr_used[i] = cr_i

        p_top = max(1, int(math.ceil(float(pbest_frac) * len(sp))))
        pb_idx = sp[int(torch.randint(0, p_top, (), generator=rng).item())]
        x_i = pop[i]
        x_pbest = pop[pb_idx]

        if arch_phenos is not None and arch_genomes is not None:
            d_arch = torch.norm(arch_phenos - species_leaders[s_idx][None, :], p=2, dim=-1)
            keep_a = torch.nonzero(d_arch <= 1.25 * compat_thresh, as_tuple=False).squeeze(-1)
            arch_sub = arch_genomes[keep_a] if keep_a.numel() > 0 else torch.empty((0, dim), dtype=torch.float32)
        else:
            arch_sub = torch.empty((0, dim), dtype=torch.float32)

        sp_others = [m for m in sp if m != i]
        if len(sp_others) >= 2:
            perm_r = torch.randperm(len(sp_others), generator=rng)
            r1 = pop[sp_others[int(perm_r[0].item())]]
            cands_r2 = [pop[sp_others[k]] for k in range(len(sp_others)) if k != int(perm_r[0].item())]
            for a_row in arch_sub:
                cands_r2.append(a_row)
            r2 = cands_r2[int(torch.randint(0, len(cands_r2), (), generator=rng).item())]
            v_i = x_i + f_i * (x_pbest - x_i) + f_i * (r1 - r2)
        elif len(sp_others) == 1:
            r1 = pop[sp_others[0]]
            if arch_sub.shape[0] > 0:
                r2 = arch_sub[int(torch.randint(0, arch_sub.shape[0], (), generator=rng).item())]
                v_i = x_i + f_i * (x_pbest - x_i) + f_i * (r1 - r2)
            else:
                v_i = x_i + f_i * (x_pbest - x_i) + 0.15 * f_i * scale_std * torch.randn(
                    (dim,), generator=rng, dtype=torch.float32
                )
        else:
            other_all = [j for j in range(n_pop) if j != i]
            if len(other_all) >= 2 and float(torch.rand((), generator=rng).item()) < 0.25:
                o1, o2 = torch.randperm(len(other_all), generator=rng)[:2].tolist()
                v_i = x_i + 0.35 * f_i * (pop[other_all[o1]] - pop[other_all[o2]])
            else:
                v_i = x_i + 0.20 * scale_std * torch.randn((dim,), generator=rng, dtype=torch.float32)
                f_used[i] = -1.0

        j_rand = int(torch.randint(0, dim, (), generator=rng).item())
        mask = torch.rand((dim,), generator=rng, dtype=torch.float32) < cr_i
        mask[j_rand] = True
        u_i = torch.where(mask, v_i, x_i)
        if clamp_bounds and low is not None and high is not None:
            u_i = torch.clamp(u_i, low, high)
        offspring[i] = u_i

    return offspring, f_used, cr_used


def update_shade_memory(
    *,
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    mem_ptr: int,
    succ_f: list[float],
    impr_f: list[float],
    succ_cr: list[float],
    impr_cr: list[float],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Update SHADE historical `(M_F, M_CR)` via improvement-weighted Lehmer mean."""
    if not succ_cr and not succ_f:
        return mem_f, mem_cr, mem_ptr

    mem_f_out = mem_f.clone()
    mem_cr_out = mem_cr.clone()
    h_sz = int(mem_f_out.numel())

    if succ_f:
        wf = np.asarray(impr_f, dtype=np.float32)
        wf_sum = float(wf.sum())
        wf_norm = (wf / wf_sum) if wf_sum > 1e-12 else np.full_like(wf, 1.0 / float(len(wf)))
        f_arr = np.asarray(succ_f, dtype=np.float32)
        m_f_new = float(np.sum(wf_norm * f_arr * f_arr) / max(1e-12, float(np.sum(wf_norm * f_arr))))
        mem_f_out[mem_ptr] = max(0.05, min(1.0, m_f_new))

    if succ_cr:
        wc = np.asarray(impr_cr, dtype=np.float32)
        wc_sum = float(wc.sum())
        wc_norm = (wc / wc_sum) if wc_sum > 1e-12 else np.full_like(wc, 1.0 / float(len(wc)))
        cr_arr = np.asarray(succ_cr, dtype=np.float32)
        if np.all(cr_arr == 0.0):
            mem_cr_out[mem_ptr] = -1.0
        else:
            m_cr_new = float(np.sum(wc_norm * cr_arr * cr_arr) / max(1e-12, float(np.sum(wc_norm * cr_arr))))
            mem_cr_out[mem_ptr] = max(0.0, min(1.0, m_cr_new))

    return mem_f_out, mem_cr_out, (mem_ptr + 1) % h_sz


def apply_shade_selection_step(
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
    min_thresh: float,
    max_thresh: float,
    scale_std: torch.Tensor,
    low: torch.Tensor | None,
    high: torch.Tensor | None,
    clamp_bounds: bool,
    hof: list[tuple[float, torch.Tensor]],
    gen_idx: int,
    rng: torch.Generator,
    pheno_fn: Callable[[torch.Tensor], torch.Tensor],
    post_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[
    torch.Tensor,
    list[list[int]],
    float,
    list[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
    int,
    list[tuple[float, torch.Tensor]],
]:
    """Execute 1-on-1 SHADE selection, archive maintenance, Lehmer memory update, and speciation."""
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f: list[float] = []
    impr_f: list[float] = []
    succ_cr: list[float] = []
    impr_cr: list[float] = []

    for i in range(n_pop):
        ps = float(p_scores[i].item())
        os_v = float(o_scores[i].item())
        prev_ema = float(ema_scores[i].item())
        if os_v >= ps and os_v > -1e5:
            if ps > -1e5:
                archive.append((pop[i].clone(), phenos[i].clone()))
            pop[i] = offspring[i].clone()
            ema_scores[i] = os_v if (ps <= -1e5 or prev_ema <= -1e5) else (0.5 * prev_ema + 0.5 * os_v)
            p_scores[i] = os_v
            if os_v > ps and ps > -1e5:
                gain = os_v - ps
                succ_cr.append(float(cr_used[i].item()))
                impr_cr.append(gain)
                if float(f_used[i].item()) > 0.0:
                    succ_f.append(float(f_used[i].item()))
                    impr_f.append(gain)
        else:
            if ps <= -1e5 or prev_ema <= -1e5:
                ema_scores[i] = ps
            else:
                ema_scores[i] = 0.7 * prev_ema + 0.3 * ps

    max_arch = 2 * n_pop
    if len(archive) > max_arch:
        keep_idx = torch.randperm(len(archive), generator=rng)[:max_arch].tolist()
        archive = [archive[k] for k in keep_idx]

    mem_f, mem_cr, mem_ptr = update_shade_memory(
        mem_f=mem_f,
        mem_cr=mem_cr,
        mem_ptr=mem_ptr,
        succ_f=succ_f,
        impr_f=impr_f,
        succ_cr=succ_cr,
        impr_cr=impr_cr,
    )

    if gen_idx % 8 == 0:
        elite_order = torch.argsort(ema_scores, descending=True).tolist()
        valid_elites = [idx for idx in elite_order if float(ema_scores[idx].item()) > -1e5]
        lethal_slots = [idx for idx in range(n_pop) if float(p_scores[idx].item()) <= -1e5]
        if valid_elites:
            for l_i, slot in enumerate(lethal_slots):
                src_e = pop[valid_elites[l_i % min(4, len(valid_elites))]]
                cand = src_e + 0.15 * scale_std * torch.randn((dim,), generator=rng, dtype=torch.float32)
                if clamp_bounds and low is not None and high is not None:
                    cand = torch.clamp(cand, low, high)
                if post_fn is not None:
                    cand = post_fn(cand)
                pop[slot] = cand
                ema_scores[slot] = -1e6

    new_phenos = pheno_fn(pop)
    species, compat_thresh = speciate_population(
        new_phenos,
        ema_scores,
        compat_thresh,
        min_thresh=min_thresh,
        max_thresh=max_thresh,
    )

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
        hof = hof[:12]

    return new_phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof


def run_shade_speciated(
    *,
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    eval_batch_fn: Callable[[torch.Tensor, int], torch.Tensor],
    n_pop: int = 192,
    n_gens: int = 64,
    train_seed: int = 0,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    init_center: torch.Tensor | None = None,
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    checkpoint_gens: Sequence[int] | set[int] | None = None,
    checkpoint_hook: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    **op_kwargs: Any,
) -> OpResult:
    """Run pure black-box Speciated SHADE and return unified `OpResult`."""
    low, high = normalize_bounds(init_low, init_high)
    n_dim = int(low.numel())
    center_vec = normalize_init_center(init_center, n_dim)
    pop_size = max(4, int(n_pop))
    scale_std = make_bounds_scale(low, high)
    kwargs = dict(op_kwargs)
    resume = bool(kwargs.pop("resume", True))

    clamp_bounds = bool(kwargs.pop("clamp_bounds", True))
    mem_size = max(1, int(kwargs.pop("mem_size", 6)))
    pbest_frac = float(kwargs.pop("pbest_frac", 0.35))
    log_every = int(kwargs.pop("log_every", 10))
    sqrt_d = math.sqrt(float(max(1, n_dim)))
    init_thresh = float(kwargs.pop("compat_thresh", 0.45 * sqrt_d))
    min_thresh = float(kwargs.pop("min_compat_thresh", 0.03 * sqrt_d))
    max_thresh = float(kwargs.pop("max_compat_thresh", 1.50 * sqrt_d))
    pheno_fn_user = kwargs.pop("pheno_fn", None)

    def _pheno_fn(x: torch.Tensor) -> torch.Tensor:
        if pheno_fn_user is not None:
            return pheno_fn_user(x)
        return default_feature_vec(x, low, high)

    def _post_vec(v: torch.Tensor) -> torch.Tensor:
        out = torch.clamp(v, low, high) if clamp_bounds else v
        return canonicalize_fn(out) if canonicalize_fn is not None else out

    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()
    load_path, save_path = prepare_state_paths(state_out, resume_from, resume=resume)
    ckpt_set = sanitize_checkpoint_gens(checkpoint_gens)

    resumed_st: dict[str, Any] | None = None
    if load_path is not None and load_path.is_file():
        st_c = torch.load(load_path, map_location="cpu", weights_only=False)
        if (
            st_c.get("op_id") == "shade_speciated"
            and int(st_c.get("n_pop", -1)) == pop_size
            and int(st_c.get("dim", -1)) == n_dim
            and int(st_c.get("train_seed", -1)) == int(train_seed)
            and "rng_state" in st_c
        ):
            resumed_st = st_c

    if resumed_st is not None:
        pop = resumed_st["pop"].to(dtype=torch.float32).clone()
        ema_scores = resumed_st["ema_scores"].to(dtype=torch.float32).clone()
        p_scores = resumed_st["p_scores"].to(dtype=torch.float32).clone()
        phenos = _pheno_fn(pop)
        compat_thresh = float(resumed_st["compat_thresh"])
        species, compat_thresh = speciate_population(
            phenos, ema_scores, compat_thresh, min_thresh=min_thresh, max_thresh=max_thresh
        )
        archive = [(g.clone(), p.clone()) for g, p in resumed_st.get("archive", [])]
        mem_f = resumed_st["mem_f"].to(dtype=torch.float32).clone()
        mem_cr = resumed_st["mem_cr"].to(dtype=torch.float32).clone()
        mem_ptr = int(resumed_st["mem_ptr"])
        hof = [(float(sc_h), g_h.clone()) for sc_h, g_h in resumed_st.get("hof", [])]
        dev_trace = list(resumed_st.get("dev_trace", []))
        species_counts = list(resumed_st.get("species_counts", []))
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st.get("gen_times", []))
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        start_gen = int(resumed_st["last_gen"]) + 1
        rng.set_state(resumed_st["rng_state"])
    else:
        pop = sample_wide_lhs(pop_size, low, high, rng=rng)
        if center_vec is not None:
            pop[0].copy_(center_vec)
        pop = torch.stack([_post_vec(pop[i]) for i in range(pop_size)], dim=0)
        phenos = _pheno_fn(pop)
        p_scores = eval_blackbox_batch(eval_batch_fn, pop, 0)
        ema_scores = p_scores.clone()
        compat_thresh = float(init_thresh)
        species, compat_thresh = speciate_population(
            phenos, ema_scores, compat_thresh, min_thresh=min_thresh, max_thresh=max_thresh
        )
        archive = []
        mem_f = torch.full((mem_size,), 0.50, dtype=torch.float32)
        mem_cr = torch.full((mem_size,), 0.70, dtype=torch.float32)
        mem_ptr = 0
        best_idx_0 = int(torch.argmax(p_scores).item())
        init_best_dyn_dev = float(p_scores[best_idx_0].item())
        hof = [(init_best_dyn_dev, pop[best_idx_0].clone())]
        dev_trace = [round(init_best_dyn_dev, 4)]
        species_counts = [len(species)]
        gen_log = []
        gen_times = []
        start_gen = 1

    for gen_idx in range(start_gen, int(n_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = generate_shade_offspring(
            pop=pop,
            phenos=phenos,
            scores=ema_scores,
            species=species,
            archive=archive,
            mem_f=mem_f,
            mem_cr=mem_cr,
            compat_thresh=compat_thresh,
            scale_std=scale_std,
            low=low,
            high=high,
            clamp_bounds=clamp_bounds,
            pbest_frac=pbest_frac,
            rng=rng,
        )
        if canonicalize_fn is not None:
            offspring = torch.stack([_post_vec(offspring[i]) for i in range(pop_size)], dim=0)

        joint_scores = eval_blackbox_batch(eval_batch_fn, torch.cat([pop, offspring], dim=0), gen_idx)
        p_scores = joint_scores[:pop_size]
        o_scores = joint_scores[pop_size:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = apply_shade_selection_step(
            pop=pop,
            offspring=offspring,
            phenos=phenos,
            ema_scores=ema_scores,
            p_scores=p_scores,
            o_scores=o_scores,
            f_used=f_used,
            cr_used=cr_used,
            archive=archive,
            mem_f=mem_f,
            mem_cr=mem_cr,
            mem_ptr=mem_ptr,
            compat_thresh=compat_thresh,
            min_thresh=min_thresh,
            max_thresh=max_thresh,
            scale_std=scale_std,
            low=low,
            high=high,
            clamp_bounds=clamp_bounds,
            hof=hof,
            gen_idx=gen_idx,
            rng=rng,
            pheno_fn=_pheno_fn,
            post_fn=_post_vec,
        )

        g_best_idx = int(torch.argmax(p_scores).item())
        g_best_sc = float(p_scores[g_best_idx].item())
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        dev_trace.append(round(g_best_sc, 4))

        if gen_idx == 1 or gen_idx == int(n_gens) or (log_every > 0 and gen_idx % log_every == 0) or (gen_idx in ckpt_set):
            entry = {
                "gen": int(gen_idx),
                "sec_per_gen": round(float(gen_times[-1]), 3),
                "best_cur": round(g_best_sc, 5),
                "mean_score": round(float(p_scores.mean().item()), 5),
                "n_species": int(len(species)),
                "compat_thresh": round(float(compat_thresh), 4),
                "archive_size": int(len(archive)),
            }
            gen_log.append(entry)
            if save_path is not None:
                _atomic_torch_save(
                    save_path,
                    {
                        "op_id": "shade_speciated",
                        "n_pop": pop_size,
                        "dim": n_dim,
                        "train_seed": int(train_seed),
                        "last_gen": int(gen_idx),
                        "pop": pop.detach().cpu().clone(),
                        "ema_scores": ema_scores.detach().cpu().clone(),
                        "p_scores": p_scores.detach().cpu().clone(),
                        "compat_thresh": float(compat_thresh),
                        "archive": [(g.detach().cpu().clone(), p.detach().cpu().clone()) for g, p in archive],
                        "mem_f": mem_f.detach().cpu().clone(),
                        "mem_cr": mem_cr.detach().cpu().clone(),
                        "mem_ptr": int(mem_ptr),
                        "hof": [(float(sc_h), g_h.detach().cpu().clone()) for sc_h, g_h in hof],
                        "dev_trace": list(dev_trace),
                        "species_counts": list(species_counts),
                        "gen_log": list(gen_log),
                        "gen_times": list(gen_times),
                        "init_best_dyn_dev": float(init_best_dyn_dev),
                        "rng_state": rng.get_state(),
                    },
                )
            if checkpoint_hook is not None and gen_idx in ckpt_set:
                checkpoint_hook(int(gen_idx), pop[g_best_idx].detach().cpu().clone(), dict(entry))

    cand_pool: list[torch.Tensor] = [pop[sp[0]] for sp in species[:6] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(g for _, g in hof[:6])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        c_p = _post_vec(c)
        if torch.isfinite(c_p).all() and all(float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c_p)
    cand_stack = torch.stack(unique_cands or [_post_vec(pop[0])], dim=0)
    val_scores = eval_blackbox_batch(eval_batch_fn, cand_stack, int(n_gens) + 1)
    win_idx = int(torch.argmax(val_scores).item())
    selected = _post_vec(cand_stack[win_idx].detach().cpu())
    best_score = float(val_scores[win_idx].item())
    t_end = time.perf_counter()

    tlog = _json_sanitize(
        {
            "op_id": "shade_speciated",
            "optimizer": "shade_speciated",
            "train_seed": int(train_seed),
            "n_pop": int(pop_size),
            "evo_gens": int(n_gens),
            "train_sec": round(t_end - t_start, 2),
            "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
            "init_best_dyn_dev": round(float(init_best_dyn_dev), 5),
            "final_val_dev_score": round(best_score, 5),
            "n_val_candidates": len(unique_cands),
            "species_count_range": [int(min(species_counts)), int(max(species_counts))],
            "archive_size": int(len(archive)),
            "final_mem_F": [round(float(x), 4) for x in mem_f.tolist()],
            "final_mem_CR": [round(float(x), 4) for x in mem_cr.tolist()],
            "dyn_dev_trace": dev_trace,
            "gen_log": gen_log,
        }
    )
    return OpResult(
        op_id="shade_speciated",
        best_genome=selected,
        best_score=best_score,
        final_pop=pop.detach().cpu().to(dtype=torch.float32),
        final_scores=p_scores.detach().cpu().to(dtype=torch.float32),
        tlog=tlog,
        op_meta={
            "species_count_range": tlog["species_count_range"],
            "archive_size": len(archive),
            "final_mem_F": tlog["final_mem_F"],
            "final_mem_CR": tlog["final_mem_CR"],
        },
    )


__all__ = [
    "SHADE_SPEC",
    "default_feature_vec",
    "speciate_population",
    "generate_shade_offspring",
    "update_shade_memory",
    "apply_shade_selection_step",
    "run_shade_speciated",
]
