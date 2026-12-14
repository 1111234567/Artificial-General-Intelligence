"""4-Island Zero-SA, Zero-Score-Prior Metaheuristic GA (`meta4i_v3`) for T4 22D Genomes.

Reuses the verified `meta4i_v3` selection and variation primitives from `t3_meta_ga`
with 4 functional blocks matching T4's 22D vascular-router genome and Option 2 defaults
(`raw_bound=5.0, max_lsyn=0.25`).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch

from t3_meta_ga import (
    _cauchy_jump,
    _clone_ent,
    _crossover_blocks,
    _de_step,
    _mutate_local,
    _obl_reflect,
    _robust_score_scale,
    _tourn_pick,
    ga_select_island_survivors_v3,
    sample_wide_lhs,
)


T4_BLOCK_SLICES: tuple[slice, ...] = (
    slice(0, 6),    # Block 0: Fast Bipolar Neural Tissue (6D)
    slice(6, 11),   # Block 1: Trial-Scale EH Plasticity & Oja Stability (5D)
    slice(11, 18),  # Block 2: Role A Closed-Box Slow-Vortex Context Router (7D)
    slice(18, 22),  # Block 3: Role A Write-Lock + Role B Vascular Modulator (4D)
)


def make_wide_t4_bounds(*, raw_bound: float = 5.0, max_lsyn: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-prior wide bounds for T4's 22D genome strictly inside `[-raw_bound, +raw_bound]`."""
    rb = max(0.5, float(raw_bound))
    low = torch.tensor(
        [
            # Block 0: d_ticks, sigma_w0, a_act, lam_u, l_syn, temp_act
            -2.5, -2.5, -2.5, -3.5, -2.5, -4.0,
            # Block 1: eta_w, lam_w, lam_e_trial, lam_ubar, lam_r
            -4.0, -4.5, -3.5, -3.5, -3.5,
            # Block 2: nu, mu_visc, mu_adv, c_f, c_v2u, alpha_read, beta_read
            -3.5, -3.5, -3.5, -rb, -rb, -rb, -4.0,
            # Block 3: beta_write, gamma_c, mu_diff_c, beta_mod
            -rb, -4.0, -4.0, -rb,
        ],
        dtype=torch.float32,
    )
    lsyn_hi = min(2.5, math.log(max(float(max_lsyn), 1e-4) / 0.22) + 0.35) if float(max_lsyn) > 0.0 else 2.5
    high = torch.tensor(
        [
            # Block 0
            2.5, 2.0, 2.0, 3.0, lsyn_hi, 2.0,
            # Block 1
            2.8, 2.8, 3.5, 3.5, 2.5,
            # Block 2
            3.0, 2.5, 2.2, rb, rb, rb, 4.0,
            # Block 3
            rb, 4.0, 4.0, rb,
        ],
        dtype=torch.float32,
    )
    low = low.clamp(-rb, rb)
    high = high.clamp(-rb, rb)
    high = torch.maximum(high, (low + 0.25).clamp(max=rb))
    low = torch.minimum(low, (high - 0.25).clamp(min=-rb))
    return low, high


def run_t4_meta4i_ga(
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
    """Run 4-Island Zero-SA, Zero-Score-Prior Metaheuristic GA (`meta4i_v3`) for T4's 22D genome."""
    rng = torch.Generator(device="cpu").manual_seed(int(train_seed) * 7919 + 42)
    t0 = time.perf_counter()

    rb = max(0.5, float(raw_bound))
    low, high = make_wide_t4_bounds(raw_bound=rb, max_lsyn=max_lsyn)
    scale_std = ((high - low) / 6.0).clamp_min(1e-3)
    inv_sc = 1.0 / scale_std.clamp_min(1e-6)

    pop_size = max(4, int(n_pop))
    eff_islands = 4 if pop_size >= 32 else (2 if pop_size >= 16 else 1)
    base_sz = pop_size // eff_islands
    isl_sizes = [base_sz + (1 if i < (pop_size % eff_islands) else 0) for i in range(eff_islands)]
    n_total = 2 * pop_size

    def _clamp_vec(v: torch.Tensor) -> torch.Tensor:
        return v.to(dtype=torch.float32).clamp(-rb, rb)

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
            and st_cand.get("ga_version") == "t4_meta4i_v3"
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
            f"[T4-GA] meta4i_v3 RESUMED from gen {start_gen - 1}/{evo_gens} | islands={eff_islands} "
            f"pop={pop_size}+off={pop_size}={n_total} rb={rb:.1f} | best_val={best_val:.4f}",
            flush=True,
        )
    else:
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
            f"[T4-GA] meta4i_v3 zero_SA zero_score_prior | islands={eff_islands} pop={pop_size}+off={pop_size}={n_total} "
            f"rb={rb:.1f} | gen0 max={sc0_max:.4f} med={sc0_med:.4f}",
            flush=True,
        )

    for gen in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()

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
                    ch = _crossover_blocks(e1["x"], e2["x"], block_slices=T4_BLOCK_SLICES, alpha_blx=0.50, rng=rng)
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
                        ep["x"], block_slices=T4_BLOCK_SLICES,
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
                    joint.append({"x": offspring_blocks[ii][j].clone(), "ema": sj, "last": sj, "age": 0, "rank_sc": sj - 0.15 * isl_iqr})
            p_off += sz
            o_off += sz

            new_isl, st_i = ga_select_island_survivors_v3(joint, target_n=sz, gen_idx=gen, scale_std=scale_std, rng=rng)
            if new_isl:
                islands[ii] = new_isl
            tot_newc += int(st_i["newc_acc"])
            tot_div += int(st_i["div_acc"])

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
                f"| D={dec_b['d_ticks']} lsyn={dec_b['l_syn']:.3f} nu={dec_b['nu']:.3f} "
                f"ar={dec_b['alpha_read']:+.2f} bw={dec_b['beta_write']:+.2f} bm={dec_b['beta_mod']:+.2f} "
                f"| curl={v_fl['curl_rms']:.4f} c_rms={v_fl.get('c_rms_mean', 0.0):.4f}",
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
                    "c_rms_mean": round(v_fl.get("c_rms_mean", 0.0), 5),
                    "g_read_std": round(v_fl.get("g_read_std", 0.0), 5),
                    "g_write_std": round(v_fl.get("g_write_std", 0.0), 5),
                }
            )

            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                payload: dict[str, Any] = {
                    "ga_version": "t4_meta4i_v3",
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
        "ga_version": "t4_meta4i_v3",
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
