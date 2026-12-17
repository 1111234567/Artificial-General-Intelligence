"""Pure black-box `ga_natural` spatial torus evolutionary optimizer migrated from `celltype_v51_ga.py`."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.evo.io_utils import _atomic_torch_save, _json_sanitize
from experiments.evo.ops.base import (
    _robust_score_scale,
    call_world_eval_batch,
    make_bounds_scale,
    normalize_bounds,
    normalize_init_center,
    prepare_state_paths,
    sample_wide_lhs,
    sanitize_checkpoint_gens,
)
from experiments.evo.spec import OpResult, OpSpec


V51_GA_VERSION: str = "ga_natural"
V51_META_NAMES: tuple[str, ...] = ("l_geo", "l_gen", "p_mut", "sigma_mut", "nu_tail")
V51_DEFAULT_GRID_SHAPE: tuple[int, int] = (8, 24)
V51_DEFAULT_TAU_LIFE: float = 25.0
V51_DEFAULT_CROSS_MEAN: float = 3.0
V51_DEFAULT_META_TAU: float = 0.15
V51_DEFAULT_BETA_FIT: float = 2.5
V51_DEFAULT_NEIGHBOR_REPL_R: float = 1.5
V51_DEFAULT_N_POP: int = 192
V51_DEFAULT_N_DEV: int = 4
V51_DEFAULT_EVO_GENS: int = 5120
V51_DEFAULT_TOTAL_TICKS: int = 7200

GA_NATURAL_SPEC = OpSpec(
    op_id="ga_natural",
    display_name="GA-Natural (Spatial Torus + 5 Meta-Genes + Senescence)",
    category="spatial_ga",
    supports_canonicalize=True,
    supports_resume=True,
    default_n_pop=V51_DEFAULT_N_POP,
    description=(
        "Black-box 2D torus spatial GA with 5 heritable log-space meta-genes, "
        "robust bounded genetic distance, homologous segment crossover, Student-t mutation, "
        "and Weibull senescence mortality."
    ),
)


def json_sanitize_v51(obj: Any) -> Any:
    """Recursively convert tensors, arrays, Paths, and non-finite floats into JSON-safe primitives."""
    return _json_sanitize(obj)


def resolve_torus_grid(n_pop: int) -> tuple[int, int]:
    """Return `(H, W)` with `H * W == n_pop` nearest a `1:3` ratio (`(8, 24)` for `192`)."""
    n = int(n_pop)
    if n <= 0:
        raise ValueError(f"n_pop must be positive, got {n_pop}")
    if n == 192:
        return V51_DEFAULT_GRID_SHAPE
    best, best_key = (1, n), (float("inf"), float("inf"), 0)
    for h in range(1, math.isqrt(n) + 1):
        if n % h == 0:
            w = n // h
            ratio = float(w) / float(h)
            key = (abs(math.log(ratio / 3.0)), abs(ratio - 3.0), -h)
            if key < best_key:
                best, best_key = (h, w), key
    return best


def compute_torus_geo_dist(H: int, W: int) -> torch.Tensor:
    """Compute periodic Euclidean distance matrix `[N, N]` (`float32`) on an `H x W` torus."""
    h, w = int(H), int(W)
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({H}, {W})")
    idx = torch.arange(h * w, dtype=torch.long)
    r, c = idx // w, idx % w
    dr, dc = (r[:, None] - r[None, :]).abs(), (c[:, None] - c[None, :]).abs()
    dr, dc = torch.minimum(dr, h - dr).to(dtype=torch.float32), torch.minimum(dc, w - dc).to(dtype=torch.float32)
    return torch.sqrt(dr * dr + dc * dc)


def compute_meta_bounds(
    dim: int,
    grid_shape: tuple[int, int] = V51_DEFAULT_GRID_SHAPE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(log_lo, log_hi, init_log_lo, init_log_hi)` `[5]` tensors for log-space meta-genes."""
    d_f, h, w = float(max(1, int(dim))), int(grid_shape[0]), int(grid_shape[1])
    lg_lo, lg_hi = 0.8, max(0.8, min(3.5, 0.5 * float(max(h, w))))
    lg_i0, lg_i1 = max(lg_lo, min(1.0, lg_hi)), max(lg_lo, min(2.5, lg_hi))
    p_mut_hi = min(0.25, max(1.0 / d_f, 40.0 / d_f))
    p_mut_lo = min(p_mut_hi, 1.0 / d_f)
    p_mut_i0, p_mut_i1 = max(p_mut_lo, min(p_mut_hi, 2.0 / d_f)), max(p_mut_lo, min(p_mut_hi, 12.0 / d_f))
    lo = torch.tensor([lg_lo, 0.04, p_mut_lo, 0.02, 1.5], dtype=torch.float32)
    hi = torch.tensor([lg_hi, 0.80, p_mut_hi, 2.00, 30.0], dtype=torch.float32)
    ilo = torch.tensor([lg_i0, 0.08, p_mut_i0, 0.08, 2.0], dtype=torch.float32)
    ihi = torch.tensor([max(lg_i0, lg_i1), 0.45, max(p_mut_i0, p_mut_i1), 0.60, 12.0], dtype=torch.float32)
    return torch.log(lo), torch.log(hi), torch.log(ilo), torch.log(ihi)


def reflect_log_bounds(z: torch.Tensor, log_lo: torch.Tensor, log_hi: torch.Tensor) -> torch.Tensor:
    """Smooth triangle-wave folding of `z` into `[log_lo, log_hi]`."""
    lo, hi = log_lo.to(device=z.device, dtype=z.dtype), log_hi.to(device=z.device, dtype=z.dtype)
    span = hi - lo
    safe_span = span.clamp_min(1e-12)
    tri = (1.0 - torch.abs(torch.remainder((z - lo) / safe_span, 2.0) - 1.0)).clamp(0.0, 1.0)
    return torch.where(span > 1e-12, lo + safe_span * tri, lo)


def inherit_meta_genes(
    z1: torch.Tensor,
    z2: torch.Tensor,
    log_lo: torch.Tensor,
    log_hi: torch.Tensor,
    meta_tau: float = V51_DEFAULT_META_TAU,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Midpoint meta-gene inheritance plus Gaussian perturbation and smooth log-reflection."""
    mid = 0.5 * (z1 + z2)
    gen_dev = rng.device if rng is not None else mid.device
    eps = torch.randn(mid.shape, generator=rng, dtype=mid.dtype, device=gen_dev).to(device=mid.device)
    return reflect_log_bounds(mid + float(meta_tau) * eps, log_lo, log_hi)


def compute_robust_gen_dist(pop_x: torch.Tensor, base_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bounded genetic distance `d_gen [N, N]` (`float32`) and per-locus dispersion `s_m [D]`."""
    x, bs = pop_x.to(dtype=torch.float32), base_scale.to(device=pop_x.device, dtype=torch.float32)
    iqr = torch.quantile(x, 0.75, dim=0) - torch.quantile(x, 0.25, dim=0)
    s_m = torch.maximum(torch.maximum(iqr, 0.5 * x.std(dim=0, unbiased=False)), 0.05 * bs).clamp_min(1e-4)
    n, d = int(x.shape[0]), int(x.shape[1])
    d_gen = torch.empty((n, n), dtype=torch.float32, device=x.device)
    chunk = max(1, 16_000_000 // max(1, n * d))
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        d_gen[lo:hi] = torch.tanh(torch.abs(x[lo:hi, None, :] - x[None, :, :]) / s_m[None, None, :]).mean(dim=-1)
    d_gen.fill_diagonal_(0.0)
    return d_gen, s_m


def compute_mating_probs(
    scores: torch.Tensor | Sequence[float],
    d_geo: torch.Tensor,
    d_gen: torch.Tensor,
    meta_params: torch.Tensor | dict[str, torch.Tensor],
    beta_fit: float = V51_DEFAULT_BETA_FIT,
) -> torch.Tensor:
    """Compute `[N, N]` mating transition probabilities via `K_geo * K_gen * W_fit` without selfing."""
    dg = d_geo.to(dtype=torch.float32)
    dev, n = dg.device, int(dg.shape[0])
    if n == 1:
        return torch.ones((1, 1), dtype=torch.float32, device=dev)
    dn, sc = d_gen.to(device=dev, dtype=torch.float32), torch.as_tensor(scores, dtype=torch.float32, device=dev).reshape(n)
    if isinstance(meta_params, dict):
        l_geo = torch.as_tensor(meta_params["l_geo"], dtype=torch.float32, device=dev).reshape(n)
        l_gen = torch.as_tensor(meta_params["l_gen"], dtype=torch.float32, device=dev).reshape(n)
    else:
        mp = torch.as_tensor(meta_params, dtype=torch.float32, device=dev)
        l_geo, l_gen = mp[:, 0], mp[:, 1]

    w_fit = torch.zeros((n,), dtype=torch.float32, device=dev)
    valid_idx = torch.nonzero((sc > -1e5) & torch.isfinite(sc), as_tuple=False).reshape(-1).cpu().numpy()
    m_valid = int(valid_idx.size)
    if m_valid == 1:
        w_fit[int(valid_idx[0])] = 1.0
    elif m_valid > 1:
        sc_v = sc.detach().cpu().numpy()[valid_idx]
        order, ranks, i = np.argsort(-sc_v, kind="mergesort"), np.empty(m_valid, dtype=np.float32), 0
        while i < m_valid:
            j = i + 1
            while j < m_valid and sc_v[order[j]] == sc_v[order[i]]:
                j += 1
            ranks[order[i:j]] = 0.5 * float(i + j - 1) / float(m_valid - 1)
            i = j
        w_fit[torch.from_numpy(valid_idx).to(device=dev)] = torch.from_numpy(
            np.exp(-float(beta_fit) * ranks).astype(np.float32)
        ).to(device=dev)

    k_geo = torch.exp(-(dg * dg) / (2.0 * l_geo.clamp_min(1e-6)[:, None] ** 2))
    k_gen = torch.exp(-(dn * dn) / (l_gen[:, None] * l_gen[None, :]).clamp_min(1e-8))
    off_diag, w_mat = ~torch.eye(n, dtype=torch.bool, device=dev), w_fit[None, :]
    primary = torch.where(off_diag, k_geo * k_gen * w_mat, torch.zeros_like(k_geo))
    fb_geo = torch.where(off_diag, k_geo * w_mat, torch.zeros_like(k_geo))
    fb_uni = torch.where(off_diag, torch.full_like(k_geo, 1.0 / float(n - 1)), torch.zeros_like(k_geo))
    p_sum, g_sum = primary.sum(dim=1, keepdim=True), fb_geo.sum(dim=1, keepdim=True)
    probs = torch.where(p_sum > 1e-12, primary / p_sum.clamp_min(1e-12), fb_geo / g_sum.clamp_min(1e-12))
    return torch.where((p_sum > 1e-12) | (g_sum > 1e-12), probs, fb_uni)


def homologous_segment_crossover(
    p1: torch.Tensor,
    p2: torch.Tensor,
    cross_mean: float = V51_DEFAULT_CROSS_MEAN,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact allele-copy segment crossover with geometric strand switching (`p_cx = min(0.5, cross_mean / D)`)."""
    d = int(p1.numel())
    if d == 0:
        return p1.clone()
    gen_dev = rng.device if rng is not None else torch.device("cpu")
    start_p2 = int(float(torch.rand((), generator=rng, device=gen_dev).item()) < 0.5)
    if d == 1:
        return (p2 if start_p2 else p1).clone()
    p_cx = min(0.5, max(0.0, float(cross_mean)) / float(d))
    sw = (torch.rand((d - 1,), generator=rng, device=gen_dev) < p_cx).to(dtype=torch.int64)
    sw_full = torch.cat([torch.tensor([start_p2], dtype=torch.int64, device=gen_dev), sw], dim=0)
    return torch.where((torch.cumsum(sw_full, dim=0) & 1).to(device=p1.device, dtype=torch.bool), p2, p1).clone()


def mutate_student_t(
    child_x: torch.Tensor,
    loc_scale: torch.Tensor,
    p_mut: float,
    sigma_mut: float,
    nu_tail: float,
    np_rng: np.random.Generator | None = None,
    torch_rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply Bernoulli `p_mut` masked Student-t(`nu_tail`) noise clipped to `[-20, 20]` scaled by `sigma_mut * loc_scale`."""
    if np_rng is None:
        np_rng = np.random.default_rng()
    gen_dev = torch_rng.device if torch_rng is not None else torch.device("cpu")
    mask = (torch.rand(child_x.shape, generator=torch_rng, device=gen_dev) < float(p_mut)).to(device=child_x.device)
    t_clip = np.clip(np_rng.standard_t(float(nu_tail), size=tuple(child_x.shape)), -20.0, 20.0).astype(np.float32)
    noise = torch.from_numpy(t_clip).to(device=child_x.device, dtype=child_x.dtype)
    return torch.where(
        mask,
        child_x + noise * (float(sigma_mut) * loc_scale.to(device=child_x.device, dtype=child_x.dtype)),
        child_x,
    ).clone()


def senescence_mortality_prob(age: int | float | torch.Tensor, tau_life: float = V51_DEFAULT_TAU_LIFE) -> float | torch.Tensor:
    """Weibull senescence hazard `P_die(age) = 1 - exp(-(age / tau_life)^2)`."""
    tau = max(1e-6, float(tau_life))
    if isinstance(age, torch.Tensor):
        return 1.0 - torch.exp(-((age.to(dtype=torch.float32).clamp_min(0.0) / tau) ** 2))
    return float(1.0 - math.exp(-((max(0.0, float(age)) / tau) ** 2)))


def _compute_local_scale(pop_x: torch.Tensor, d_geo: torch.Tensor, l_geo: torch.Tensor, base_scale: torch.Tensor) -> torch.Tensor:
    n, d = int(pop_x.shape[0]), int(pop_x.shape[1])
    k_geo = torch.exp(-(d_geo * d_geo) / (2.0 * l_geo.clamp_min(1e-6)[:, None] ** 2))
    k_norm = k_geo / k_geo.sum(dim=1, keepdim=True).clamp_min(1e-12)
    loc_mean, loc_var = k_norm @ pop_x, torch.empty((n, d), dtype=torch.float32, device=pop_x.device)
    chunk = max(1, 16_000_000 // max(1, n * d))
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        diff = pop_x[None, :, :] - loc_mean[lo:hi, None, :]
        loc_var[lo:hi] = (k_norm[lo:hi, :, None] * diff * diff).sum(dim=1)
    return torch.sqrt(loc_var.clamp_min(0.0) + (0.02 * base_scale[None, :]) ** 2)


def _call_eval_scores(
    eval_batch_fn: Callable[..., Any],
    cand_x: torch.Tensor,
    pond_dev: Any,
    b_seeds: list[int],
    gen_idx: int,
    total_ticks_override: int | None = None,
) -> torch.Tensor:
    return call_world_eval_batch(
        eval_batch_fn,
        cand_x,
        pond_dev,
        b_seeds,
        gen_idx,
        total_ticks_override=total_ticks_override,
    )


def _meta_summary(z_meta: torch.Tensor) -> tuple[dict[str, float], dict[str, float]]:
    cur = torch.exp(z_meta)
    return (
        {nm: round(float(v), 5) for nm, v in zip(V51_META_NAMES, cur.mean(dim=0).tolist())},
        {nm: round(float(v), 5) for nm, v in zip(V51_META_NAMES, cur.std(dim=0, unbiased=False).tolist())},
    )


def _update_observer_hof(
    observer_hof: list[tuple[float, torch.Tensor]],
    pop_x: torch.Tensor,
    pop_age: list[int],
    pop_last: list[float],
    pop_ema: list[float],
    inv_sc: torch.Tensor,
) -> list[tuple[float, torch.Tensor]]:
    for i in range(int(pop_x.shape[0])):
        if int(pop_age[i]) >= 3 and float(pop_last[i]) > -1e5 and math.isfinite(float(pop_ema[i])):
            sc_v, xv, replaced = float(pop_ema[i]), pop_x[i].clone(), False
            for h_i, (old_sc, old_x) in enumerate(observer_hof):
                if float(torch.norm((xv - old_x) * inv_sc, p=2).item()) <= 0.10:
                    if sc_v > old_sc:
                        observer_hof[h_i] = (sc_v, xv)
                    replaced = True
                    break
            if not replaced:
                observer_hof.append((sc_v, xv))
    observer_hof.sort(key=lambda item: item[0], reverse=True)
    return observer_hof[:8]


def _save_state_ckpt(state_out: Path, cfg_meta: dict[str, Any], resume_meta: dict[str, Any] | None, extra: dict[str, Any]) -> None:
    payload: dict[str, Any] = dict(json_sanitize_v51(resume_meta)) if resume_meta else {}
    payload.update(cfg_meta)
    payload.update(extra)
    _atomic_torch_save(state_out, payload)


def _optional_resume_meta_matches(st_c: dict[str, Any], cfg_meta: dict[str, Any]) -> bool:
    """Verify optional `cfg_meta` fields when present in loaded checkpoints, staying backward-compatible."""
    if "n_dev" in st_c and st_c["n_dev"] is not None:
        try:
            if int(st_c["n_dev"]) != int(cfg_meta["n_dev"]):
                return False
        except (TypeError, ValueError):
            return False
    for key in ("tau_life", "cross_mean", "meta_tau", "beta_fit", "neighbor_repl_r"):
        if key in st_c and st_c[key] is not None:
            try:
                if not math.isclose(float(st_c[key]), float(cfg_meta[key]), rel_tol=1e-6, abs_tol=1e-9):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def _run_ga_natural_core(
    *,
    arm_tag: str = "ga_natural",
    banner_title: str = "GA-NATURAL",
    world_tag: str = "pond_v51_fish",
    train_seed: int = 0,
    evo_gens: int = V51_DEFAULT_EVO_GENS,
    n_pop: int = V51_DEFAULT_N_POP,
    n_dev: int = V51_DEFAULT_N_DEV,
    total_ticks: int = V51_DEFAULT_TOTAL_TICKS,
    input_mode: str = "true_tick",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    grid_shape: tuple[int, int] | None = None,
    tau_life: float = V51_DEFAULT_TAU_LIFE,
    cross_mean: float = V51_DEFAULT_CROSS_MEAN,
    meta_tau: float = V51_DEFAULT_META_TAU,
    beta_fit: float = V51_DEFAULT_BETA_FIT,
    neighbor_repl_r: float = V51_DEFAULT_NEIGHBOR_REPL_R,
    device: torch.device | str = "cpu",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    resume: bool = True,
    log_every: int = 5,
    milestone_gens: Sequence[int] | set[int] = (),
    milestone_cb: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    val_dev_seeds: Sequence[int] = (10000,),
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]] | None = None,
    eval_batch_fn: Callable[..., Any],
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]] | None = None,
    guard_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    build_stream_fn: Callable[[int, list[int], str, int, torch.device], Any] | None = None,
    resume_meta: dict[str, Any] | None = None,
    init_center: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, dict[str, Any]]:
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    dev_obj = torch.device(device)
    seed_base = 41_000 + int(train_seed) * 131 + 17
    torch_rng = torch.Generator(device="cpu").manual_seed(seed_base)
    np_rng = np.random.default_rng(seed_base)
    t_start = time.perf_counter()

    low, high = normalize_bounds(init_low, init_high)
    n_dim = int(low.numel())
    center_vec = normalize_init_center(init_center, n_dim)
    base_scale = make_bounds_scale(low, high)
    inv_sc, pop_size, eff_ticks = 1.0 / base_scale.clamp_min(1e-6), max(2, int(n_pop)), int(total_ticks)
    h_grid, w_grid = resolve_torus_grid(pop_size) if grid_shape is None else (int(grid_shape[0]), int(grid_shape[1]))
    if h_grid * w_grid != pop_size:
        raise ValueError(f"grid_shape {(h_grid, w_grid)} product != n_pop {pop_size}")
    d_geo = compute_torus_geo_dist(h_grid, w_grid)
    nbhd_mask = d_geo <= (float(neighbor_repl_r) + 1e-6)
    log_lo, log_hi, init_log_lo, init_log_hi = compute_meta_bounds(n_dim, (h_grid, w_grid))
    cfg_meta = {
        "ga_version": V51_GA_VERSION,
        "optimizer": V51_GA_VERSION,
        "arm": arm_tag,
        "world_tag": world_tag,
        "input_mode": input_mode,
        "train_seed": int(train_seed),
        "n_pop": int(pop_size),
        "n_dev": int(n_dev),
        "grid_shape": [int(h_grid), int(w_grid)],
        "total_ticks": int(eff_ticks),
        "evo_gens": int(evo_gens),
        "tau_life": float(tau_life),
        "cross_mean": float(cross_mean),
        "meta_tau": float(meta_tau),
        "beta_fit": float(beta_fit),
        "neighbor_repl_r": float(neighbor_repl_r),
    }

    def _post_vec(v: torch.Tensor) -> torch.Tensor:
        out = guard_fn(v) if guard_fn is not None else v
        return canonicalize_fn(out) if canonicalize_fn is not None else out

    def _dyn_seeds(g: int) -> list[int]:
        if dynamic_dev_seeds_fn is not None:
            return [int(x) for x in dynamic_dev_seeds_fn(int(train_seed), int(g), int(n_dev))]
        return [1_000 + int(train_seed) * 100 + int(g) * 10 + i for i in range(int(n_dev))]

    def _build_stream(g: int, s: Sequence[int], sp: str, t: int) -> Any:
        return build_stream_fn(int(g), [int(x) for x in s], str(sp), int(t), dev_obj) if build_stream_fn is not None else None

    val_stream = _build_stream(-1, [int(s) for s in val_dev_seeds][:8], "dev", eff_ticks)
    load_path, save_path = prepare_state_paths(state_out, resume_from, resume=bool(resume))

    resumed_st = None
    if load_path is not None and load_path.is_file():
        st_c = torch.load(load_path, map_location="cpu", weights_only=False)
        if (
            all(
                st_c.get(k) == cfg_meta[k]
                for k in ("ga_version", "arm", "n_pop", "grid_shape", "total_ticks", "world_tag", "input_mode", "train_seed")
            )
            and _optional_resume_meta_matches(st_c, cfg_meta)
            and int(st_c.get("dim", -1)) == n_dim
            and isinstance(st_c.get("gen0_stats"), dict)
            and "torch_rng_state" in st_c
            and "np_rng_state" in st_c
        ):
            resumed_st = st_c

    if resumed_st is not None:
        gen0_stats = dict(resumed_st["gen0_stats"])
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        pop_x = resumed_st["pop_x"].to(dtype=torch.float32).clone()
        z_meta = resumed_st["z_meta"].to(dtype=torch.float32).clone()
        pop_age = [int(a) for a in resumed_st["pop_age"]]
        pop_ema = [float(e) for e in resumed_st["pop_ema"]]
        pop_last = [float(l) for l in resumed_st["pop_last"]]
        observer_hof = [(float(s_h), g_h.clone()) for s_h, g_h in resumed_st.get("observer_hof", [])]
        dev_trace = list(resumed_st["dev_trace"])
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st["gen_times"])
        raw_elapsed = resumed_st.get("elapsed_sec")
        prior_elapsed_sec = (
            max(0.0, float(raw_elapsed))
            if raw_elapsed is not None
            else float(sum(float(t) for t in gen_times))
        )
        raw_ms = resumed_st.get("saved_milestones", [])
        saved_milestones: list[Any] = list(raw_ms) if isinstance(raw_ms, (list, tuple)) else []
        start_gen = int(resumed_st["last_gen"]) + 1
        torch_rng.set_state(resumed_st["torch_rng_state"])
        np_rng.bit_generator.state = resumed_st["np_rng_state"]
        print(
            f"\nResumed [{arm_tag} | {V51_GA_VERSION} | {h_grid}x{w_grid} T={eff_ticks} s{train_seed}] "
            f"from gen {start_gen - 1}/{evo_gens}",
            flush=True,
        )
    else:
        pop_x = sample_wide_lhs(pop_size, low, high, rng=torch_rng).to(dtype=torch.float32)
        if center_vec is not None:
            pop_x[0].copy_(center_vec)
        if guard_fn is not None or canonicalize_fn is not None:
            pop_x = torch.stack([_post_vec(pop_x[i]) for i in range(pop_size)], dim=0)
        z_meta = init_log_lo[None, :] + torch.rand((pop_size, 5), generator=torch_rng, dtype=torch.float32) * (
            init_log_hi - init_log_lo
        )[None, :]
        sc0 = _call_eval_scores(
            eval_batch_fn,
            pop_x,
            _build_stream(0, _dyn_seeds(0), "dev", eff_ticks),
            [6_000 + int(train_seed) * 100],
            0,
            total_ticks_override=eff_ticks,
        )
        g0_v = torch.sort(sc0[sc0 > -1e5], descending=True).values
        gen0_stats = {
            "n_valid": int(g0_v.numel()),
            "min": round(float(g0_v[-1].item()), 5) if g0_v.numel() > 0 else -1e6,
            "median": round(float(torch.median(g0_v).item()), 5) if g0_v.numel() > 0 else -1e6,
            "max": round(float(g0_v[0].item()), 5) if g0_v.numel() > 0 else -1e6,
            "top5": [round(float(v), 5) for v in g0_v[:5].tolist()],
        }
        pop_age = [0 for _ in range(pop_size)]
        pop_ema = [float(sc0[i].item()) for i in range(pop_size)]
        pop_last = list(pop_ema)
        observer_hof, gen_log, gen_times, start_gen = [], [], [], 1
        prior_elapsed_sec = 0.0
        saved_milestones = []
        b0 = int(torch.argmax(sc0).item())
        init_best_dyn_dev = round(float(sc0[b0].item()), 5)
        dev_trace = [round(float(sc0[b0].item()), 4)]

    print(
        f"\n=== {banner_title} [GA-NATURAL | grid={h_grid}x{w_grid} pop={pop_size} | T={eff_ticks} | dim={n_dim} | "
        f"gens={evo_gens} | seed={train_seed} | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}] ===",
        flush=True,
    )
    print(
        f"  [{arm_tag} s{train_seed}] gen=  0 | max={gen0_stats['max']:+.4f} med={gen0_stats['median']:+.4f} "
        f"min={gen0_stats['min']:+.4f}",
        flush=True,
    )

    milestone_set = sanitize_checkpoint_gens(milestone_gens)
    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        d_gen, _ = compute_robust_gen_dist(pop_x, base_scale)
        meta_params = torch.exp(z_meta)
        m_scores = torch.tensor(
            [pop_ema[i] if (pop_last[i] > -1e5 and math.isfinite(pop_ema[i])) else pop_last[i] for i in range(pop_size)],
            dtype=torch.float32,
        )
        mating_probs = compute_mating_probs(m_scores, d_geo, d_gen, meta_params, beta_fit=beta_fit)
        loc_scale = _compute_local_scale(pop_x, d_geo, meta_params[:, 0], base_scale)
        mates = torch.multinomial(mating_probs, 1, generator=torch_rng).squeeze(1)
        chd_z_meta = inherit_meta_genes(z_meta, z_meta[mates], log_lo, log_hi, meta_tau=meta_tau, rng=torch_rng)
        chd_meta = torch.exp(chd_z_meta)
        chd_x = torch.stack(
            [
                _post_vec(
                    mutate_student_t(
                        homologous_segment_crossover(
                            pop_x[i],
                            pop_x[int(mates[i].item())],
                            cross_mean=cross_mean,
                            rng=torch_rng,
                        ),
                        loc_scale[i],
                        float(chd_meta[i, 2].item()),
                        float(chd_meta[i, 3].item()),
                        float(chd_meta[i, 4].item()),
                        np_rng,
                        torch_rng,
                    )
                )
                for i in range(pop_size)
            ],
            dim=0,
        ).to(dtype=torch.float32)

        scores = _call_eval_scores(
            eval_batch_fn,
            torch.cat([pop_x, chd_x], dim=0),
            _build_stream(gen_idx, _dyn_seeds(gen_idx), "dev", eff_ticks),
            [6_000 + int(train_seed) * 100 + int(gen_idx) * 17],
            gen_idx,
            total_ticks_override=eff_ticks,
        )
        fit_par, fit_chd = scores[:pop_size], scores[pop_size:]
        valid_par = (fit_par > -1e5) & torch.isfinite(fit_par)
        valid_chd = (fit_chd > -1e5) & torch.isfinite(fit_chd)
        any_valid_chd = bool(valid_chd.any().item())
        best_global_chd = (
            int(torch.argmax(torch.where(valid_chd, fit_chd, torch.full_like(fit_chd, -1e9))).item())
            if any_valid_chd
            else -1
        )

        new_x, new_z_meta = pop_x.clone(), z_meta.clone()
        new_age, new_ema, new_last = list(pop_age), list(pop_ema), list(pop_last)
        child_win_cnt, mortality_cnt = 0, 0
        for i in range(pop_size):
            fp, fc = float(fit_par[i].item()), float(fit_chd[i].item())
            vp, vc = bool(valid_par[i].item()), bool(valid_chd[i].item())
            if vc and ((not vp) or (fc >= fp)):
                new_x[i] = chd_x[i].clone()
                new_z_meta[i] = chd_z_meta[i].clone()
                new_age[i], new_ema[i], new_last[i] = 0, fc, fc
                child_win_cnt += 1
                continue
            age_next = max(0, int(pop_age[i])) + 1
            if vp:
                alpha_a, old_e = max(0.25, 1.0 / float(age_next + 1)), float(pop_ema[i])
                ema_next = fp if (old_e <= -1e5 or not math.isfinite(old_e)) else ((1.0 - alpha_a) * old_e + alpha_a * fp)
                last_next = fp
            else:
                ema_next, last_next = float(pop_ema[i]), (fp if math.isfinite(fp) else -1e6)
            if float(torch.rand((), generator=torch_rng).item()) < float(
                senescence_mortality_prob(age_next, tau_life=tau_life)
            ):
                mortality_cnt += 1
                nb_v = nbhd_mask[i] & valid_chd
                col_j = (
                    int(torch.argmax(torch.where(nb_v, fit_chd, torch.full_like(fit_chd, -1e9))).item())
                    if bool(nb_v.any().item())
                    else (best_global_chd if any_valid_chd else -1)
                )
                if col_j >= 0:
                    fc_col = float(fit_chd[col_j].item())
                    new_x[i] = chd_x[col_j].clone()
                    new_z_meta[i] = chd_z_meta[col_j].clone()
                    new_age[i], new_ema[i], new_last[i] = 0, fc_col, fc_col
                    continue
            new_age[i], new_ema[i], new_last[i] = age_next, ema_next, last_next

        pop_x, z_meta, pop_age, pop_ema, pop_last = new_x, new_z_meta, new_age, new_ema, new_last
        observer_hof = _update_observer_hof(observer_hof, pop_x, pop_age, pop_last, pop_ema, inv_sc)
        valid_all = scores > -1e5
        n_valid_all = int(valid_all.sum().item())
        best_sc_cur = float(scores[valid_all].max().item()) if n_valid_all > 0 else float(scores.max().item())
        dev_trace.append(round(best_sc_cur, 4))
        gen_times.append(time.perf_counter() - tg0)

        if gen_idx == 1 or gen_idx == evo_gens or (log_every > 0 and gen_idx % int(log_every) == 0) or (gen_idx in milestone_set):
            rep_idx = max(
                range(pop_size),
                key=lambda i: (1 if (pop_age[i] >= 1 and pop_last[i] > -1e5) else 0, pop_ema[i] if math.isfinite(pop_ema[i]) else -1e9),
            )
            rep_x = pop_x[rep_idx]
            extra_fields, extra_str = decode_summary_fn(rep_x, pop_x) if decode_summary_fn is not None else ({}, "")
            valid_last = [float(l) for l in pop_last if float(l) > -1e5 and math.isfinite(float(l))]
            pop_mean_sc = float(np.mean(valid_last)) if valid_last else best_sc_cur
            meta_means, meta_stds = _meta_summary(z_meta)
            mean_age = round(float(np.mean(pop_age)), 3)
            g_std = round(float(pop_x.std(dim=0, unbiased=False).mean().item()), 4)
            p_abs_max = round(float(pop_x.abs().max().item()), 3)
            base_m = {
                "gen": int(gen_idx),
                "mean_score": round(pop_mean_sc, 5),
                "elite_ema": round(float(pop_ema[rep_idx]), 5),
                "elite_age": int(pop_age[rep_idx]),
                "best_cur": round(best_sc_cur, 5),
                "meta_means": meta_means,
                "meta_stds": meta_stds,
                "mean_age": mean_age,
                "mortality_cnt": int(mortality_cnt),
                "child_win_cnt": int(child_win_cnt),
                "global_std": g_std,
                "pop_abs_max": p_abs_max,
            }
            gen_log.append(
                json_sanitize_v51(
                    {
                        **base_m,
                        "sec_per_gen": round(float(gen_times[-1]), 2),
                        "valid_cnt": int(n_valid_all),
                        "total_cnt": int(2 * pop_size),
                        **extra_fields,
                    }
                )
            )
            print(
                f"  [{arm_tag} s{train_seed}] gen={gen_idx:4d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | "
                f"elite={pop_ema[rep_idx]:+.4f}(a{pop_age[rep_idx]}) popM={pop_mean_sc:+.4f} best={best_sc_cur:+.4f} | "
                f"cw={child_win_cnt:3d} mort={mortality_cnt:2d} ageM={mean_age:.1f} "
                f"lg={meta_means['l_geo']:.2f}/{meta_means['l_gen']:.2f} pm={meta_means['p_mut']:.3f} "
                f"sm={meta_means['sigma_mut']:.2f} nu={meta_means['nu_tail']:.1f} | {extra_str} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if gen_idx in milestone_set:
                ms_payload = json_sanitize_v51(
                    {
                        **base_m,
                        "ga_version": V51_GA_VERSION,
                        "observer_hof_scores": [round(float(s_h), 5) for s_h, _ in observer_hof],
                        "observer_hof_count": int(len(observer_hof)),
                    }
                )
                seen_ms_gens = {
                    int(m["gen"]) if isinstance(m, dict) and "gen" in m else int(m)
                    for m in saved_milestones
                }
                if int(gen_idx) not in seen_ms_gens:
                    if milestone_cb is not None:
                        milestone_cb(int(gen_idx), rep_x.detach().cpu().clone(), ms_payload)
                    saved_milestones.append(ms_payload)
            if save_path is not None:
                _save_state_ckpt(
                    save_path,
                    cfg_meta,
                    resume_meta,
                    {
                        "dim": int(n_dim),
                        "last_gen": int(gen_idx),
                        "elapsed_sec": float(prior_elapsed_sec + (time.perf_counter() - t_start)),
                        "saved_milestones": list(saved_milestones),
                        "pop_x": pop_x.detach().cpu().clone(),
                        "z_meta": z_meta.detach().cpu().clone(),
                        "pop_age": list(pop_age),
                        "pop_ema": list(pop_ema),
                        "pop_last": list(pop_last),
                        "observer_hof": [(float(s_h), g_h.detach().cpu().clone()) for s_h, g_h in observer_hof],
                        "dev_trace": list(dev_trace),
                        "gen_log": list(gen_log),
                        "gen_times": list(gen_times),
                        "gen0_stats": dict(gen0_stats),
                        "init_best_dyn_dev": float(init_best_dyn_dev),
                        "torch_rng_state": torch_rng.get_state(),
                        "np_rng_state": np_rng.bit_generator.state,
                    },
                )

    res_order = sorted(
        range(pop_size),
        key=lambda i: (1 if (pop_age[i] >= 1 and pop_last[i] > -1e5) else 0, pop_ema[i] if math.isfinite(pop_ema[i]) else -1e9),
        reverse=True,
    )
    unique_cands: list[torch.Tensor] = []
    for c in [pop_x[i] for i in res_order[:8]] + [g for _, g in observer_hof[:8]]:
        c_p = _post_vec(c)
        if torch.isfinite(c_p).all() and all(float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c_p)
    cand_stack = torch.stack(unique_cands or [_post_vec(pop_x[0])], dim=0)
    val_scores = _call_eval_scores(
        eval_batch_fn,
        cand_stack,
        val_stream,
        [8_000 + int(train_seed) * 100 + r * 101 for r in range(8)],
        int(evo_gens) + 1,
        total_ticks_override=eff_ticks,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = _post_vec(cand_stack[win_idx].detach().cpu())
    best_score_exact = float(val_scores[win_idx].item())
    final_meta_means, final_meta_stds = _meta_summary(z_meta)
    tlog = json_sanitize_v51(
        {
            **cfg_meta,
            "worker_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "train_sec": round(prior_elapsed_sec + (time.perf_counter() - t_start), 2),
            "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
            "gen0_stats": gen0_stats,
            "init_best_dyn_dev": init_best_dyn_dev,
            "final_val_dev_score": round(best_score_exact, 5),
            "n_val_candidates": len(unique_cands),
            "final_meta_means": final_meta_means,
            "final_meta_stds": final_meta_stds,
            "milestones": list(saved_milestones),
            "dyn_dev_trace": dev_trace,
            "gen_log": gen_log,
        }
    )
    final_scores_t = torch.tensor(pop_last, dtype=torch.float32)
    return selected, best_score_exact, pop_x.detach().cpu().to(dtype=torch.float32), final_scores_t, tlog


def run_ga_natural(
    *,
    arm_tag: str = "ga_natural",
    banner_title: str = "GA-NATURAL",
    world_tag: str = "pond_v51_fish",
    train_seed: int = 0,
    evo_gens: int = V51_DEFAULT_EVO_GENS,
    n_pop: int = V51_DEFAULT_N_POP,
    n_dev: int = V51_DEFAULT_N_DEV,
    total_ticks: int = V51_DEFAULT_TOTAL_TICKS,
    input_mode: str = "true_tick",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    grid_shape: tuple[int, int] | None = None,
    tau_life: float = V51_DEFAULT_TAU_LIFE,
    cross_mean: float = V51_DEFAULT_CROSS_MEAN,
    meta_tau: float = V51_DEFAULT_META_TAU,
    beta_fit: float = V51_DEFAULT_BETA_FIT,
    neighbor_repl_r: float = V51_DEFAULT_NEIGHBOR_REPL_R,
    device: torch.device | str = "cpu",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    resume: bool = True,
    log_every: int = 5,
    milestone_gens: tuple[int, ...] = (),
    milestone_cb: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    val_dev_seeds: tuple[int, ...] | list[int] = (10000,),
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]] | None = None,
    eval_batch_fn: Callable[..., Any],
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]] | None = None,
    guard_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    build_stream_fn: Callable[[int, list[int], str, int, torch.device], Any] | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run `ga_natural`: spatial torus GA with heritable meta-genes, homologous crossover, and senescence."""
    eff_resume = resume_from if resume_from is not None else (state_out if bool(resume) else None)
    selected, _, _, _, tlog = _run_ga_natural_core(
        arm_tag=arm_tag,
        banner_title=banner_title,
        world_tag=world_tag,
        train_seed=train_seed,
        evo_gens=evo_gens,
        n_pop=n_pop,
        n_dev=n_dev,
        total_ticks=total_ticks,
        input_mode=input_mode,
        init_low=init_low,
        init_high=init_high,
        grid_shape=grid_shape,
        tau_life=tau_life,
        cross_mean=cross_mean,
        meta_tau=meta_tau,
        beta_fit=beta_fit,
        neighbor_repl_r=neighbor_repl_r,
        device=device,
        state_out=state_out,
        resume_from=eff_resume,
        resume=bool(resume),
        log_every=log_every,
        milestone_gens=milestone_gens,
        milestone_cb=milestone_cb,
        val_dev_seeds=val_dev_seeds,
        dynamic_dev_seeds_fn=dynamic_dev_seeds_fn,
        eval_batch_fn=eval_batch_fn,
        decode_summary_fn=decode_summary_fn,
        guard_fn=guard_fn,
        canonicalize_fn=canonicalize_fn,
        build_stream_fn=build_stream_fn,
        resume_meta=resume_meta,
    )
    return selected, tlog


def run_ga_natural_op(
    *,
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    eval_batch_fn: Callable[[torch.Tensor, int], torch.Tensor],
    n_pop: int = V51_DEFAULT_N_POP,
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
    """Unified black-box `OpResult` entry point for `ga_natural`."""
    kwargs = dict(op_kwargs)
    resume = bool(kwargs.pop("resume", True))
    selected, best_score, final_pop, final_scores, tlog = _run_ga_natural_core(
        arm_tag=str(kwargs.pop("arm_tag", "ga_natural")),
        banner_title=str(kwargs.pop("banner_title", "GA-NATURAL")),
        world_tag=str(kwargs.pop("world_tag", "blackbox")),
        train_seed=int(train_seed),
        evo_gens=int(n_gens),
        n_pop=int(n_pop),
        n_dev=int(kwargs.pop("n_dev", V51_DEFAULT_N_DEV)),
        total_ticks=int(kwargs.pop("total_ticks", V51_DEFAULT_TOTAL_TICKS)),
        input_mode=str(kwargs.pop("input_mode", "blackbox")),
        init_low=init_low,
        init_high=init_high,
        grid_shape=kwargs.pop("grid_shape", None),
        tau_life=float(kwargs.pop("tau_life", V51_DEFAULT_TAU_LIFE)),
        cross_mean=float(kwargs.pop("cross_mean", V51_DEFAULT_CROSS_MEAN)),
        meta_tau=float(kwargs.pop("meta_tau", V51_DEFAULT_META_TAU)),
        beta_fit=float(kwargs.pop("beta_fit", V51_DEFAULT_BETA_FIT)),
        neighbor_repl_r=float(kwargs.pop("neighbor_repl_r", V51_DEFAULT_NEIGHBOR_REPL_R)),
        device=kwargs.pop("device", "cpu"),
        state_out=state_out,
        resume_from=resume_from,
        resume=resume,
        log_every=int(kwargs.pop("log_every", 5)),
        milestone_gens=checkpoint_gens if checkpoint_gens is not None else kwargs.pop("milestone_gens", ()),
        milestone_cb=checkpoint_hook if checkpoint_hook is not None else kwargs.pop("milestone_cb", None),
        val_dev_seeds=kwargs.pop("val_dev_seeds", (10000,)),
        dynamic_dev_seeds_fn=kwargs.pop("dynamic_dev_seeds_fn", None),
        eval_batch_fn=eval_batch_fn,
        decode_summary_fn=kwargs.pop("decode_summary_fn", None),
        guard_fn=kwargs.pop("guard_fn", None),
        canonicalize_fn=canonicalize_fn,
        build_stream_fn=kwargs.pop("build_stream_fn", None),
        resume_meta=kwargs.pop("resume_meta", None),
        init_center=init_center,
    )
    return OpResult(
        op_id="ga_natural",
        best_genome=selected,
        best_score=best_score,
        final_pop=final_pop,
        final_scores=final_scores,
        tlog=tlog,
        op_meta={
            "ga_version": V51_GA_VERSION,
            "grid_shape": tlog.get("grid_shape"),
            "final_meta_means": tlog.get("final_meta_means"),
            "final_meta_stds": tlog.get("final_meta_stds"),
            "n_val_candidates": tlog.get("n_val_candidates"),
        },
    )


__all__ = [
    "V51_GA_VERSION",
    "V51_META_NAMES",
    "V51_DEFAULT_GRID_SHAPE",
    "V51_DEFAULT_TAU_LIFE",
    "V51_DEFAULT_CROSS_MEAN",
    "V51_DEFAULT_META_TAU",
    "V51_DEFAULT_BETA_FIT",
    "V51_DEFAULT_NEIGHBOR_REPL_R",
    "V51_DEFAULT_N_POP",
    "V51_DEFAULT_N_DEV",
    "V51_DEFAULT_EVO_GENS",
    "V51_DEFAULT_TOTAL_TICKS",
    "GA_NATURAL_SPEC",
    "_robust_score_scale",
    "make_bounds_scale",
    "sample_wide_lhs",
    "json_sanitize_v51",
    "resolve_torus_grid",
    "compute_torus_geo_dist",
    "compute_meta_bounds",
    "reflect_log_bounds",
    "inherit_meta_genes",
    "compute_robust_gen_dist",
    "compute_mating_probs",
    "homologous_segment_crossover",
    "mutate_student_t",
    "senescence_mortality_prob",
    "run_ga_natural",
    "run_ga_natural_op",
]
