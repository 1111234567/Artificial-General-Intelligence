"""Minimalist pure black-box `ga_spatial` torus evolutionary operator (V5.2)."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.evo.io_utils import _atomic_torch_save, _json_sanitize
from experiments.evo.ops.base import (
    call_world_eval_batch,
    make_bounds_scale,
    normalize_bounds,
    normalize_init_center,
    prepare_state_paths,
    sample_wide_lhs,
    sanitize_checkpoint_gens,
)
from experiments.evo.spec import OpResult, OpSpec


V52_GA_VERSION: str = "ga_spatial"
V52_DEFAULT_GRID_SHAPE: tuple[int, int] = (4, 48)
V52_DEFAULT_TAU_LIFE: float = 15.0
V52_DEFAULT_MARGIN_K: float = 0.25
V52_DEFAULT_MATE_BETA: float = 2.5
V52_DEFAULT_LAMBDA_CX: float = 0.04
V52_DEFAULT_LAMBDA_MUT: float = 0.025
V52_DEFAULT_SIGMA_MUT: float = 0.10
V52_DEFAULT_NU_TAIL: float = 1.5
V52_DEFAULT_N_POP: int = 192
V52_DEFAULT_N_DEV: int = 4
V52_DEFAULT_EVO_GENS: int = 5120
V52_DEFAULT_TOTAL_TICKS: int = 7200

GA_SPATIAL_SPEC = OpSpec(
    op_id="ga_spatial",
    display_name="GA-Spatial (4x48 Torus + Heavy-Tail CX/Mut + Weibull Senescence)",
    category="spatial_ga",
    supports_canonicalize=True,
    supports_resume=True,
    default_n_pop=V52_DEFAULT_N_POP,
    description=(
        "Minimalist 2D stretched-torus spatial GA with 3x3 Moore local mating, "
        "Cauchy-modulated segment crossover, dual-distribution Student-t mutation, "
        "IQR noise-margin replacement, Weibull senescence, and stratified final validation."
    ),
)


def json_sanitize_v52(obj: Any) -> Any:
    """Recursively convert tensors, arrays, Paths, and non-finite floats into JSON-safe primitives."""
    return _json_sanitize(obj)


def resolve_spatial_grid(n_pop: int) -> tuple[int, int]:
    """Return `(H, W)` (`H <= W`, `H * W == n_pop`) closest to `1:12`, preferring 2D (`H >= 2`) when possible."""
    n = int(n_pop)
    if n <= 0:
        raise ValueError(f"n_pop must be positive, got {n_pop}")
    if n == 192:
        return V52_DEFAULT_GRID_SHAPE
    best, best_key = (1, n), (2, float("inf"), float("inf"), 0)
    for h in range(1, math.isqrt(n) + 1):
        if n % h == 0:
            w = n // h
            ratio = float(w) / float(h)
            is_1d = 1 if (h == 1 and n > 1) else 0
            key = (is_1d, abs(math.log(ratio / 12.0)), abs(ratio - 12.0), -h)
            if key < best_key:
                best, best_key = (h, w), key
    return best


def build_torus_moore_neighbors(
    h_grid: int,
    w_grid: int,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Build periodic 3x3 Moore neighborhood mask `[N, N]` (with self) and deduplicated neighbor lists."""
    h, w = int(h_grid), int(w_grid)
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({h_grid}, {w_grid})")
    n = h * w
    nbhd_mask = torch.zeros((n, n), dtype=torch.bool)
    nbhd_lists: list[list[int]] = []
    for i in range(n):
        r, c = divmod(i, w)
        seen: set[int] = set()
        nbrs: list[int] = []
        for dr in (-1, 0, 1):
            nr = (r + dr) % h
            for dc in (-1, 0, 1):
                nc = (c + dc) % w
                j = nr * w + nc
                if j not in seen:
                    seen.add(j)
                    nbrs.append(j)
                    nbhd_mask[i, j] = True
        nbhd_lists.append(nbrs)
    return nbhd_mask, nbhd_lists


def compute_local_mating_probs(
    scores: torch.Tensor | Sequence[float],
    nbhd_mask: torch.Tensor,
    mate_beta: float = V52_DEFAULT_MATE_BETA,
) -> torch.Tensor:
    """Compute `[N, N]` local Moore-neighborhood softmax mating probabilities without selfing."""
    mask = nbhd_mask.to(dtype=torch.bool)
    n = int(mask.shape[0])
    dev = mask.device
    if mask.shape != (n, n):
        raise ValueError(f"Expected square nbhd_mask [N, N], got {tuple(mask.shape)}")
    if n == 1:
        return torch.ones((1, 1), dtype=torch.float32, device=dev)

    sc = torch.as_tensor(scores, dtype=torch.float32, device=dev).reshape(n)
    valid = (sc > -1e5) & torch.isfinite(sc)
    mate_mask = mask.clone()
    mate_mask.fill_diagonal_(False)
    nb_valid = mate_mask & valid[None, :]

    probs = torch.zeros((n, n), dtype=torch.float32, device=dev)
    beta = float(mate_beta)
    uniform_off = (1.0 - torch.eye(n, dtype=torch.float32, device=dev)) / float(n - 1)

    for i in range(n):
        row_v = nb_valid[i]
        if bool(row_v.any().item()):
            nb_idx = torch.nonzero(row_v, as_tuple=False).reshape(-1)
            nb_sc = sc[nb_idx].to(dtype=torch.float64)
            nb_std = float(nb_sc.std(unbiased=False).item()) if int(nb_sc.numel()) > 1 else 0.0
            logits = beta * (nb_sc - nb_sc.max()) / max(nb_std, 1e-4)
            probs[i, nb_idx] = torch.softmax(logits, dim=0).to(dtype=torch.float32)
        else:
            probs[i] = uniform_off[i]
    return probs


def unified_heavy_tail_crossover(
    p1: torch.Tensor,
    p2: torch.Tensor,
    lambda_cx: float = V52_DEFAULT_LAMBDA_CX,
    np_rng: np.random.Generator | None = None,
    torch_rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Pure allele-copy crossover with per-child Cauchy-modulated switching rate `p_cx in (0, 0.5)`."""
    if p1.shape != p2.shape:
        raise ValueError(f"Parent shape mismatch: p1={tuple(p1.shape)} vs p2={tuple(p2.shape)}")
    squeeze_out = p1.ndim == 1
    if p1.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D parent tensors, got shape {tuple(p1.shape)}")
    p1_b = p1.unsqueeze(0) if squeeze_out else p1
    p2_b = p2.unsqueeze(0) if squeeze_out else p2
    n, d = int(p1_b.shape[0]), int(p1_b.shape[1])
    if d == 0 or n == 0:
        out = p1_b.clone()
        return out[0] if squeeze_out else out

    if np_rng is None:
        np_rng = np.random.default_rng()
    gen_dev = torch_rng.device if torch_rng is not None else torch.device("cpu")

    c_mag = np.abs(np_rng.standard_cauchy(n))
    p_cx_np = 0.5 * (1.0 - np.exp(-max(0.0, float(lambda_cx)) * c_mag))
    p_cx_np = np.where(np.isfinite(p_cx_np), p_cx_np, 0.5).astype(np.float32)

    start_p2 = (torch.rand((n, 1), generator=torch_rng, device=gen_dev) < 0.5).to(dtype=torch.int64)
    if d == 1:
        sw_full = start_p2
    else:
        p_cx_t = torch.from_numpy(p_cx_np).to(device=gen_dev, dtype=torch.float32)[:, None]
        sw = (torch.rand((n, d - 1), generator=torch_rng, device=gen_dev) < p_cx_t).to(dtype=torch.int64)
        sw_full = torch.cat([start_p2, sw], dim=1)

    take_p2 = ((torch.cumsum(sw_full, dim=1) & 1) != 0).to(device=p1_b.device)
    out = torch.where(take_p2, p2_b, p1_b).clone()
    return out[0] if squeeze_out else out


def dual_dist_mutate(
    child_x: torch.Tensor,
    base_scale: torch.Tensor,
    lambda_mut: float = V52_DEFAULT_LAMBDA_MUT,
    sigma_mut: float = V52_DEFAULT_SIGMA_MUT,
    nu_tail: float = V52_DEFAULT_NU_TAIL,
    np_rng: np.random.Generator | None = None,
    torch_rng: torch.Generator | None = None,
    *,
    return_counts: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply Cauchy-rate mutation counts (`0..D`, zero floor) and unclipped Student-t step sizes."""
    squeeze_out = child_x.ndim == 1
    if child_x.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D child_x, got shape {tuple(child_x.shape)}")
    x_b = child_x.unsqueeze(0) if squeeze_out else child_x
    n, d = int(x_b.shape[0]), int(x_b.shape[1])
    if d == 0 or n == 0:
        out = x_b.clone()
        counts = torch.zeros((n,), dtype=torch.long)
        res_x = out[0] if squeeze_out else out
        return (res_x, counts) if return_counts else res_x

    bs = torch.as_tensor(base_scale, dtype=x_b.dtype, device=x_b.device).reshape(1, d)
    if np_rng is None:
        np_rng = np.random.default_rng()
    gen_dev = torch_rng.device if torch_rng is not None else torch.device("cpu")

    c_mut = np.abs(np_rng.standard_cauchy(n))
    p_mut_np = 1.0 - np.exp(-max(0.0, float(lambda_mut)) * c_mut)
    p_mut_np = np.where(np.isfinite(p_mut_np), p_mut_np, 1.0).astype(np.float32)
    p_mut_t = torch.from_numpy(p_mut_np).to(device=gen_dev, dtype=torch.float32)[:, None]

    mask = (torch.rand((n, d), generator=torch_rng, device=gen_dev) < p_mut_t).to(device=x_b.device)
    t_raw = np_rng.standard_t(float(nu_tail), size=(n, d)).astype(np.float32)
    step = torch.from_numpy(t_raw).to(device=x_b.device, dtype=x_b.dtype) * (float(sigma_mut) * bs)
    finite_step = torch.isfinite(step)
    eff_mask = mask & finite_step
    step_safe = torch.where(finite_step, step, torch.zeros_like(step))
    out = torch.where(eff_mask, x_b + step_safe, x_b).clone()
    counts = eff_mask.sum(dim=1).to(dtype=torch.long).cpu()
    res_x = out[0] if squeeze_out else out
    return (res_x, counts) if return_counts else res_x


def senescence_mortality_prob(
    age: int | float | torch.Tensor,
    tau_life: float = V52_DEFAULT_TAU_LIFE,
) -> float | torch.Tensor:
    """Weibull senescence hazard `P_die(age) = 1 - exp(-(age / tau_life)^2)`."""
    tau = max(1e-6, float(tau_life))
    if isinstance(age, torch.Tensor):
        return 1.0 - torch.exp(-((age.to(dtype=torch.float32).clamp_min(0.0) / tau) ** 2))
    return float(1.0 - math.exp(-((max(0.0, float(age)) / tau) ** 2)))


def _select_stratified_candidates(
    pop_x: torch.Tensor,
    pop_age: Sequence[int],
    pop_ema: Sequence[float],
    pop_last: Sequence[float],
    h_grid: int,
    w_grid: int,
    post_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    n_zones: int = 8,
    max_global: int = 8,
    max_total: int = 16,
) -> list[torch.Tensor]:
    """Select up to 8 spatially stratified zone elites plus top-8 global seasoned adults, deduplicated."""
    pop_size = int(pop_x.shape[0])
    use_cols = w_grid >= h_grid
    long_len = max(1, w_grid if use_cols else h_grid)

    def _is_valid(idx: int) -> bool:
        return float(pop_last[idx]) > -1e5 and math.isfinite(float(pop_ema[idx]))

    def _rank_key(idx: int) -> tuple[int, float]:
        age = int(pop_age[idx])
        tier = 2 if age >= 3 else (1 if age >= 1 else 0)
        return (tier, float(pop_ema[idx]))

    zones: list[list[int]] = [[] for _ in range(n_zones)]
    valid_all: list[int] = []
    for i in range(pop_size):
        if not _is_valid(i):
            continue
        valid_all.append(i)
        pos = (i % w_grid) if use_cols else (i // w_grid)
        z_idx = min(n_zones - 1, (pos * n_zones) // long_len)
        zones[z_idx].append(i)

    cand_pool: list[torch.Tensor] = []
    for z_cells in zones:
        if z_cells:
            best_z = max(z_cells, key=_rank_key)
            cand_pool.append(pop_x[best_z])

    valid_all.sort(key=_rank_key, reverse=True)
    for i in valid_all[:max_global]:
        cand_pool.append(pop_x[i])

    if not cand_pool:
        fallback_i = max(
            range(pop_size),
            key=lambda i: float(pop_last[i]) if math.isfinite(float(pop_last[i])) else -1e9,
        )
        cand_pool.append(pop_x[fallback_i])

    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        c_p = post_fn(c)
        if bool(torch.isfinite(c_p).all().item()) and all(
            float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands
        ):
            unique_cands.append(c_p)
            if len(unique_cands) >= max_total:
                break
    return unique_cands or [post_fn(pop_x[0])]


def _save_state_ckpt(
    state_out: Path,
    cfg_meta: dict[str, Any],
    resume_meta: dict[str, Any] | None,
    extra: dict[str, Any],
) -> None:
    payload: dict[str, Any] = dict(json_sanitize_v52(resume_meta)) if resume_meta else {}
    payload.update(cfg_meta)
    payload["cfg_meta"] = dict(cfg_meta)
    payload.update(extra)
    _atomic_torch_save(state_out, payload)


def _optional_resume_meta_matches(st_c: dict[str, Any], cfg_meta: dict[str, Any]) -> bool:
    """Verify optional `cfg_meta` fields when present in loaded checkpoints."""
    if "n_dev" in st_c and st_c["n_dev"] is not None:
        try:
            if int(st_c["n_dev"]) != int(cfg_meta["n_dev"]):
                return False
        except (TypeError, ValueError):
            return False
    for key in ("tau_life", "margin_k", "mate_beta", "lambda_cx", "lambda_mut", "sigma_mut", "nu_tail"):
        if key in st_c and st_c[key] is not None:
            try:
                if not math.isclose(float(st_c[key]), float(cfg_meta[key]), rel_tol=1e-6, abs_tol=1e-9):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def _run_ga_spatial_core(
    *,
    arm_tag: str = "ga_spatial",
    banner_title: str = "GA-SPATIAL",
    world_tag: str = "pond_satiety",
    train_seed: int = 0,
    evo_gens: int = V52_DEFAULT_EVO_GENS,
    n_pop: int = V52_DEFAULT_N_POP,
    n_dev: int = V52_DEFAULT_N_DEV,
    total_ticks: int = V52_DEFAULT_TOTAL_TICKS,
    input_mode: str = "true_tick",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    grid_shape: tuple[int, int] | None = None,
    tau_life: float = V52_DEFAULT_TAU_LIFE,
    margin_k: float = V52_DEFAULT_MARGIN_K,
    mate_beta: float = V52_DEFAULT_MATE_BETA,
    lambda_cx: float = V52_DEFAULT_LAMBDA_CX,
    lambda_mut: float = V52_DEFAULT_LAMBDA_MUT,
    sigma_mut: float = V52_DEFAULT_SIGMA_MUT,
    nu_tail: float = V52_DEFAULT_NU_TAIL,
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
    pop_size = int(n_pop)
    if pop_size <= 0:
        raise ValueError(f"n_pop must be positive, got {n_pop}")
    eff_ticks = int(total_ticks)
    eff_gens = max(0, int(evo_gens))

    h_grid, w_grid = resolve_spatial_grid(pop_size) if grid_shape is None else (int(grid_shape[0]), int(grid_shape[1]))
    if h_grid <= 0 or w_grid <= 0 or h_grid * w_grid != pop_size:
        raise ValueError(f"grid_shape {(h_grid, w_grid)} invalid for n_pop={pop_size}")
    nbhd_mask, _ = build_torus_moore_neighbors(h_grid, w_grid)

    cfg_meta: dict[str, Any] = {
        "ga_version": V52_GA_VERSION,
        "op_id": V52_GA_VERSION,
        "optimizer": V52_GA_VERSION,
        "arm": arm_tag,
        "world_tag": world_tag,
        "input_mode": input_mode,
        "train_seed": int(train_seed),
        "n_pop": int(pop_size),
        "n_dev": int(n_dev),
        "grid_shape": [int(h_grid), int(w_grid)],
        "total_ticks": int(eff_ticks),
        "evo_gens": int(eff_gens),
        "tau_life": float(tau_life),
        "margin_k": float(margin_k),
        "mate_beta": float(mate_beta),
        "lambda_cx": float(lambda_cx),
        "lambda_mut": float(lambda_mut),
        "sigma_mut": float(sigma_mut),
        "nu_tail": float(nu_tail),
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

    resumed_st: dict[str, Any] | None = None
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
        pop_age = [int(a) for a in resumed_st["pop_age"]]
        pop_ema = [float(e) for e in resumed_st["pop_ema"]]
        pop_last = [float(l) for l in resumed_st["pop_last"]]
        dev_trace = list(resumed_st["dev_trace"])
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st.get("gen_times", []))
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
            f"\nResumed [{arm_tag} | {V52_GA_VERSION} | {h_grid}x{w_grid} T={eff_ticks} s{train_seed}] "
            f"from gen {start_gen - 1}/{eff_gens}",
            flush=True,
        )
    else:
        pop_x = sample_wide_lhs(pop_size, low, high, rng=torch_rng).to(dtype=torch.float32)
        if center_vec is not None:
            pop_x[0].copy_(center_vec)
        if guard_fn is not None or canonicalize_fn is not None:
            pop_x = torch.stack([_post_vec(pop_x[i]) for i in range(pop_size)], dim=0)
        sc0 = call_world_eval_batch(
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
        gen_log, gen_times, start_gen = [], [], 1
        prior_elapsed_sec = 0.0
        saved_milestones = []
        b0 = int(torch.argmax(sc0).item())
        init_best_dyn_dev = round(float(sc0[b0].item()), 5)
        dev_trace = [round(float(sc0[b0].item()), 4)]

        if eff_gens <= 0 and save_path is not None:
            _save_state_ckpt(
                save_path,
                cfg_meta,
                resume_meta,
                {
                    "dim": int(n_dim),
                    "last_gen": 0,
                    "elapsed_sec": float(time.perf_counter() - t_start),
                    "saved_milestones": list(saved_milestones),
                    "pop_x": pop_x.detach().cpu().clone(),
                    "pop_age": list(pop_age),
                    "pop_ema": list(pop_ema),
                    "pop_last": list(pop_last),
                    "dev_trace": list(dev_trace),
                    "gen_log": list(gen_log),
                    "gen_times": list(gen_times),
                    "gen0_stats": dict(gen0_stats),
                    "init_best_dyn_dev": float(init_best_dyn_dev),
                    "torch_rng_state": torch_rng.get_state(),
                    "np_rng_state": np_rng.bit_generator.state,
                },
            )

    print(
        f"\n=== {banner_title} [GA-SPATIAL | grid={h_grid}x{w_grid} pop={pop_size} | T={eff_ticks} | dim={n_dim} | "
        f"gens={eff_gens} | seed={train_seed} | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}] ===",
        flush=True,
    )
    print(
        f"  [{arm_tag} s{train_seed}] gen=  0 | max={gen0_stats['max']:+.4f} med={gen0_stats['median']:+.4f} "
        f"min={gen0_stats['min']:+.4f}",
        flush=True,
    )

    milestone_set = sanitize_checkpoint_gens(milestone_gens)
    for gen_idx in range(start_gen, eff_gens + 1):
        tg0 = time.perf_counter()
        m_scores = torch.tensor(
            [pop_ema[i] if (pop_last[i] > -1e5 and math.isfinite(pop_ema[i])) else pop_last[i] for i in range(pop_size)],
            dtype=torch.float32,
        )
        mating_probs = compute_local_mating_probs(m_scores, nbhd_mask, mate_beta=mate_beta)
        mates = torch.multinomial(mating_probs, 1, generator=torch_rng).squeeze(1)

        chd_raw = unified_heavy_tail_crossover(
            pop_x,
            pop_x[mates],
            lambda_cx=lambda_cx,
            np_rng=np_rng,
            torch_rng=torch_rng,
        )
        chd_mut, mut_counts = dual_dist_mutate(
            chd_raw,
            base_scale,
            lambda_mut=lambda_mut,
            sigma_mut=sigma_mut,
            nu_tail=nu_tail,
            np_rng=np_rng,
            torch_rng=torch_rng,
            return_counts=True,
        )
        if guard_fn is not None or canonicalize_fn is not None:
            chd_x = torch.stack([_post_vec(chd_mut[i]) for i in range(pop_size)], dim=0).to(dtype=torch.float32)
        else:
            chd_x = chd_mut.to(dtype=torch.float32)

        scores = call_world_eval_batch(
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

        valid_fit_par = fit_par[valid_par]
        if int(valid_fit_par.numel()) >= 2:
            q75 = float(torch.quantile(valid_fit_par, 0.75).item())
            q25 = float(torch.quantile(valid_fit_par, 0.25).item())
            pop_iqr = max(0.0, q75 - q25)
        else:
            pop_iqr = 0.0
        margin = float(margin_k) * pop_iqr

        new_x = pop_x.clone()
        new_age, new_ema, new_last = list(pop_age), list(pop_ema), list(pop_last)
        child_win_cnt, beat_cnt, mortality_cnt = 0, 0, 0

        for i in range(pop_size):
            fp, fc = float(fit_par[i].item()), float(fit_chd[i].item())
            vp, vc = bool(valid_par[i].item()), bool(valid_chd[i].item())
            age_next = max(0, int(pop_age[i])) + 1

            u_die = float(torch.rand((), generator=torch_rng).item())
            p_die = float(senescence_mortality_prob(age_next, tau_life=tau_life))
            if u_die < p_die:
                nb_v = nbhd_mask[i] & valid_chd
                col_j = (
                    int(torch.argmax(torch.where(nb_v, fit_chd, torch.full_like(fit_chd, -1e9))).item())
                    if bool(nb_v.any().item())
                    else (best_global_chd if any_valid_chd else -1)
                )
                if col_j >= 0:
                    fc_col = float(fit_chd[col_j].item())
                    new_x[i] = chd_x[col_j].clone()
                    new_age[i], new_ema[i], new_last[i] = 0, fc_col, fc_col
                    mortality_cnt += 1
                    child_win_cnt += 1
                    continue
            elif vc and ((not vp) or (fc > fp + margin)):
                new_x[i] = chd_x[i].clone()
                new_age[i], new_ema[i], new_last[i] = 0, fc, fc
                beat_cnt += 1
                child_win_cnt += 1
                continue

            if vp:
                alpha_a = max(0.20, 1.0 / float(age_next + 1))
                old_e = float(pop_ema[i])
                ema_next = fp if (old_e <= -1e5 or not math.isfinite(old_e)) else ((1.0 - alpha_a) * old_e + alpha_a * fp)
                last_next = fp
            else:
                ema_next = float(pop_ema[i])
                last_next = fp if math.isfinite(fp) else -1e6
            new_age[i], new_ema[i], new_last[i] = age_next, ema_next, last_next

        pop_x, pop_age, pop_ema, pop_last = new_x, new_age, new_ema, new_last
        valid_all = scores > -1e5
        n_valid_all = int(valid_all.sum().item())
        best_sc_cur = float(scores[valid_all].max().item()) if n_valid_all > 0 else float(scores.max().item())
        dev_trace.append(round(best_sc_cur, 4))
        gen_times.append(time.perf_counter() - tg0)

        if gen_idx == 1 or gen_idx == eff_gens or (log_every > 0 and gen_idx % int(log_every) == 0) or (gen_idx in milestone_set):
            rep_idx = max(
                range(pop_size),
                key=lambda idx: (
                    2 if (pop_age[idx] >= 3 and pop_last[idx] > -1e5) else (1 if (pop_age[idx] >= 1 and pop_last[idx] > -1e5) else 0),
                    pop_ema[idx] if (pop_last[idx] > -1e5 and math.isfinite(pop_ema[idx])) else -1e9,
                ),
            )
            rep_x = pop_x[rep_idx]
            extra_fields, extra_str = decode_summary_fn(rep_x, pop_x) if decode_summary_fn is not None else ({}, "")
            valid_last = [float(l) for l in pop_last if float(l) > -1e5 and math.isfinite(float(l))]
            pop_mean_sc = float(np.mean(valid_last)) if valid_last else best_sc_cur
            mean_age = round(float(np.mean(pop_age)), 3)
            max_age = int(max(pop_age))
            g_std = round(float(pop_x.std(dim=0, unbiased=False).mean().item()), 4)
            p_abs_max = round(float(pop_x.abs().max().item()), 3)
            mut_np = mut_counts.numpy()
            k0_frac = round(float(np.mean(mut_np == 0)), 4)
            med_mut_k = round(float(np.median(mut_np)), 2)
            max_mut_k = int(np.max(mut_np))
            cur_elapsed = float(prior_elapsed_sec + (time.perf_counter() - t_start))

            base_m: dict[str, Any] = {
                "gen": int(gen_idx),
                "elite_ema": round(float(pop_ema[rep_idx]), 5),
                "elite_age": int(pop_age[rep_idx]),
                "pop_mean": round(pop_mean_sc, 5),
                "mean_score": round(pop_mean_sc, 5),
                "best_dyn_dev": round(best_sc_cur, 5),
                "best_cur": round(best_sc_cur, 5),
                "child_win_cnt": int(child_win_cnt),
                "beat_cnt": int(beat_cnt),
                "mortality_cnt": int(mortality_cnt),
                "mean_age": mean_age,
                "max_age": max_age,
                "global_std": g_std,
                "pop_abs_max": p_abs_max,
                "k0_frac": k0_frac,
                "med_mut_k": med_mut_k,
                "max_mut_k": max_mut_k,
                "elapsed_sec": round(cur_elapsed, 3),
            }
            gen_log.append(
                json_sanitize_v52(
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
                f"  [{arm_tag} s{train_seed}] gen={gen_idx:4d}/{eff_gens} ({gen_times[-1]:.2f}s/gen) | "
                f"elite={pop_ema[rep_idx]:+.4f}(a{pop_age[rep_idx]}) popM={pop_mean_sc:+.4f} best={best_sc_cur:+.4f} | "
                f"cw={child_win_cnt:3d}(beat={beat_cnt:3d},mort={mortality_cnt:2d}) ageM={mean_age:.1f}(max={max_age}) "
                f"k0={k0_frac:.2f} kMed={med_mut_k:.1f} kMax={max_mut_k:3d} | {extra_str} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if gen_idx in milestone_set:
                ms_payload = json_sanitize_v52(
                    {
                        **base_m,
                        "ga_version": V52_GA_VERSION,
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
                        "pop_age": list(pop_age),
                        "pop_ema": list(pop_ema),
                        "pop_last": list(pop_last),
                        "dev_trace": list(dev_trace),
                        "gen_log": list(gen_log),
                        "gen_times": list(gen_times),
                        "gen0_stats": dict(gen0_stats),
                        "init_best_dyn_dev": float(init_best_dyn_dev),
                        "torch_rng_state": torch_rng.get_state(),
                        "np_rng_state": np_rng.bit_generator.state,
                    },
                )

    unique_cands = _select_stratified_candidates(
        pop_x,
        pop_age,
        pop_ema,
        pop_last,
        h_grid,
        w_grid,
        _post_vec,
    )
    cand_stack = torch.stack(unique_cands, dim=0)
    val_scores = call_world_eval_batch(
        eval_batch_fn,
        cand_stack,
        val_stream,
        [8_000 + int(train_seed) * 100 + r * 101 for r in range(8)],
        int(eff_gens) + 1,
        total_ticks_override=eff_ticks,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = _post_vec(cand_stack[win_idx].detach().cpu())
    best_score_exact = float(val_scores[win_idx].item())

    valid_ema_vals = [float(pop_ema[i]) for i in range(pop_size) if float(pop_last[i]) > -1e5 and math.isfinite(float(pop_ema[i]))]
    final_elite_ema = round(max(valid_ema_vals), 5) if valid_ema_vals else round(float(best_score_exact), 5)
    tlog = json_sanitize_v52(
        {
            **cfg_meta,
            "worker_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "train_sec": round(prior_elapsed_sec + (time.perf_counter() - t_start), 2),
            "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
            "gen0_stats": gen0_stats,
            "init_best_dyn_dev": init_best_dyn_dev,
            "final_val_dev_score": round(best_score_exact, 5),
            "n_val_candidates": len(unique_cands),
            "elite_ema": final_elite_ema,
            "mean_age": round(float(np.mean(pop_age)), 3),
            "max_age": int(max(pop_age)),
            "milestones": list(saved_milestones),
            "dyn_dev_trace": dev_trace,
            "gen_log": gen_log,
        }
    )
    final_scores_t = torch.tensor(pop_last, dtype=torch.float32)
    return selected, best_score_exact, pop_x.detach().cpu().to(dtype=torch.float32), final_scores_t, tlog


def run_ga_spatial(
    *,
    arm_tag: str = "ga_spatial",
    banner_title: str = "GA-SPATIAL",
    world_tag: str = "pond_satiety",
    train_seed: int = 0,
    evo_gens: int = V52_DEFAULT_EVO_GENS,
    n_pop: int = V52_DEFAULT_N_POP,
    n_dev: int = V52_DEFAULT_N_DEV,
    total_ticks: int = V52_DEFAULT_TOTAL_TICKS,
    input_mode: str = "true_tick",
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    grid_shape: tuple[int, int] | None = None,
    tau_life: float = V52_DEFAULT_TAU_LIFE,
    margin_k: float = V52_DEFAULT_MARGIN_K,
    mate_beta: float = V52_DEFAULT_MATE_BETA,
    lambda_cx: float = V52_DEFAULT_LAMBDA_CX,
    lambda_mut: float = V52_DEFAULT_LAMBDA_MUT,
    sigma_mut: float = V52_DEFAULT_SIGMA_MUT,
    nu_tail: float = V52_DEFAULT_NU_TAIL,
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
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run `ga_spatial`: stretched torus spatial GA without meta-genes or HoF."""
    eff_resume = resume_from if resume_from is not None else (state_out if bool(resume) else None)
    selected, _, _, _, tlog = _run_ga_spatial_core(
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
        margin_k=margin_k,
        mate_beta=mate_beta,
        lambda_cx=lambda_cx,
        lambda_mut=lambda_mut,
        sigma_mut=sigma_mut,
        nu_tail=nu_tail,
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
        init_center=init_center,
    )
    return selected, tlog


def run_ga_spatial_op(
    *,
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    eval_batch_fn: Callable[[torch.Tensor, int], torch.Tensor],
    n_pop: int = V52_DEFAULT_N_POP,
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
    """Unified black-box `OpResult` entry point for `ga_spatial`."""
    kwargs = dict(op_kwargs)
    resume = bool(kwargs.pop("resume", True))
    selected, best_score, final_pop, final_scores, tlog = _run_ga_spatial_core(
        arm_tag=str(kwargs.pop("arm_tag", "ga_spatial")),
        banner_title=str(kwargs.pop("banner_title", "GA-SPATIAL")),
        world_tag=str(kwargs.pop("world_tag", "blackbox")),
        train_seed=int(train_seed),
        evo_gens=int(n_gens),
        n_pop=int(n_pop),
        n_dev=int(kwargs.pop("n_dev", V52_DEFAULT_N_DEV)),
        total_ticks=int(kwargs.pop("total_ticks", V52_DEFAULT_TOTAL_TICKS)),
        input_mode=str(kwargs.pop("input_mode", "blackbox")),
        init_low=init_low,
        init_high=init_high,
        grid_shape=kwargs.pop("grid_shape", None),
        tau_life=float(kwargs.pop("tau_life", V52_DEFAULT_TAU_LIFE)),
        margin_k=float(kwargs.pop("margin_k", V52_DEFAULT_MARGIN_K)),
        mate_beta=float(kwargs.pop("mate_beta", V52_DEFAULT_MATE_BETA)),
        lambda_cx=float(kwargs.pop("lambda_cx", V52_DEFAULT_LAMBDA_CX)),
        lambda_mut=float(kwargs.pop("lambda_mut", V52_DEFAULT_LAMBDA_MUT)),
        sigma_mut=float(kwargs.pop("sigma_mut", V52_DEFAULT_SIGMA_MUT)),
        nu_tail=float(kwargs.pop("nu_tail", V52_DEFAULT_NU_TAIL)),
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
        op_id="ga_spatial",
        best_genome=selected,
        best_score=best_score,
        final_pop=final_pop,
        final_scores=final_scores,
        tlog=tlog,
        op_meta={
            "ga_version": V52_GA_VERSION,
            "grid_shape": tlog.get("grid_shape"),
            "tau_life": float(tlog.get("tau_life", V52_DEFAULT_TAU_LIFE)),
            "margin_k": float(tlog.get("margin_k", V52_DEFAULT_MARGIN_K)),
            "mate_beta": float(tlog.get("mate_beta", V52_DEFAULT_MATE_BETA)),
            "lambda_cx": float(tlog.get("lambda_cx", V52_DEFAULT_LAMBDA_CX)),
            "lambda_mut": float(tlog.get("lambda_mut", V52_DEFAULT_LAMBDA_MUT)),
            "sigma_mut": float(tlog.get("sigma_mut", V52_DEFAULT_SIGMA_MUT)),
            "nu_tail": float(tlog.get("nu_tail", V52_DEFAULT_NU_TAIL)),
            "n_val_candidates": tlog.get("n_val_candidates"),
        },
    )


__all__ = [
    "V52_GA_VERSION",
    "V52_DEFAULT_GRID_SHAPE",
    "V52_DEFAULT_TAU_LIFE",
    "V52_DEFAULT_MARGIN_K",
    "V52_DEFAULT_MATE_BETA",
    "V52_DEFAULT_LAMBDA_CX",
    "V52_DEFAULT_LAMBDA_MUT",
    "V52_DEFAULT_SIGMA_MUT",
    "V52_DEFAULT_NU_TAIL",
    "V52_DEFAULT_N_POP",
    "V52_DEFAULT_N_DEV",
    "V52_DEFAULT_EVO_GENS",
    "V52_DEFAULT_TOTAL_TICKS",
    "GA_SPATIAL_SPEC",
    "json_sanitize_v52",
    "resolve_spatial_grid",
    "build_torus_moore_neighbors",
    "compute_local_mating_probs",
    "unified_heavy_tail_crossover",
    "dual_dist_mutate",
    "senescence_mortality_prob",
    "run_ga_spatial",
    "run_ga_spatial_op",
]
