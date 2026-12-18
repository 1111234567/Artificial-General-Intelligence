"""Pure black-box dimensionless `ga_spatial_v6` torus evolutionary operator (`V6-Clean`)."""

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
    count_positional_params,
    normalize_bounds,
    normalize_init_center,
    prepare_state_paths,
    sample_wide_lhs,
    sanitize_checkpoint_gens,
)
from experiments.evo.spec import OpResult, OpSpec


V6_GA_VERSION: str = "ga_spatial_v6"
V6_DEFAULT_N_POP: int = 384
V6_DEFAULT_GRID_SHAPE: tuple[int, int] = (6, 64)
V6_DEFAULT_N_DEV: int = 4
V6_DEFAULT_EVO_GENS: int = 5120
V6_DEFAULT_TOTAL_TICKS: int = 3600
V6_DEFAULT_TAU_LIFE: float = 15.0
V6_DEFAULT_MATE_BETA: float = 2.5
V6_DEFAULT_CX_BASE_P: float = 0.5
V6_DEFAULT_MUT_ALPHA: float = 1.5
V6_DEFAULT_SIGMA_MUT: float = 0.05
V6_DEFAULT_NU_TAIL: float = 2.5

V6_FINAL_N_ZONES: int = 8
V6_FINAL_MAX_GLOBAL: int = 8
V6_FINAL_MAX_CANDS: int = 16
V6_FINAL_VAL_WORLDS: int = 16
V6_FINAL_BIRTH_SEEDS: int = 2
V6_DEFAULT_VAL_DEV_SEEDS: tuple[int, ...] = tuple(10_000 + i for i in range(V6_FINAL_VAL_WORLDS))

GA_SPATIAL_V6_SPEC = OpSpec(
    op_id="ga_spatial_v6",
    display_name="GA-Spatial-V6 (6x64 Torus + Scale-Invariant CX/Mut + Local-Champ Exemption)",
    category="spatial_ga",
    supports_canonicalize=False,
    supports_resume=True,
    default_n_pop=V6_DEFAULT_N_POP,
    description=(
        "Pure black-box dimensionless 6x64 stretched-torus spatial GA with current-gen CRN fit_par "
        "local Moore mating, scale-invariant p_cx = 0.5*D^(-u) segment crossover, zero-clone discrete "
        "power-law k^(-1.5) mutation with Student-t(2.5) steps (sigma=0.05), strict fc > fp replacement, "
        "local-champion senescence exemption, and 8-zone + top-8 32-trial final validation."
    ),
)


def json_sanitize_v6(obj: Any) -> Any:
    """Recursively convert tensors, arrays, Paths, and non-finite floats into JSON-safe primitives."""
    return _json_sanitize(obj)


def resolve_v6_spatial_grid(n_pop: int) -> tuple[int, int]:
    """Return `(H, W)` (`H <= W`, `H * W == n_pop`) closest to `1:12`, returning `(6, 64)` for `384`."""
    if isinstance(n_pop, bool):
        raise ValueError(f"n_pop must be a positive integer, got {n_pop!r}")
    n = int(n_pop)
    if n <= 0:
        raise ValueError(f"n_pop must be positive, got {n_pop}")
    if n == V6_DEFAULT_N_POP:
        return V6_DEFAULT_GRID_SHAPE
    if n == 192:
        return (4, 48)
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


def build_v6_moore_tables(
    h_grid: int,
    w_grid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build vectorized `nbr8 [N, 8]` (no self), `nbr9 [N, 9]` (with self), and unique-entry masks."""
    h, w = int(h_grid), int(w_grid)
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({h_grid}, {w_grid})")
    n = h * w
    idx = torch.arange(n, dtype=torch.long)
    r = idx // w
    c = idx % w
    offsets9 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    offsets8 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
    nbr9 = torch.stack([((r + dr) % h) * w + ((c + dc) % w) for dr, dc in offsets9], dim=1)
    nbr8 = torch.stack([((r + dr) % h) * w + ((c + dc) % w) for dr, dc in offsets8], dim=1)

    if h >= 3 and w >= 3:
        nbr8_valid = torch.ones((n, 8), dtype=torch.bool)
        nbr9_valid = torch.ones((n, 9), dtype=torch.bool)
    else:
        eq9 = nbr9[:, :, None] == nbr9[:, None, :]
        tril9 = torch.tril(torch.ones((9, 9), dtype=torch.bool), diagonal=-1)
        nbr9_valid = ~(eq9 & tril9[None, :, :]).any(dim=2)

        eq8 = nbr8[:, :, None] == nbr8[:, None, :]
        tril8 = torch.tril(torch.ones((8, 8), dtype=torch.bool), diagonal=-1)
        nbr8_valid = (nbr8 != idx[:, None]) & ~(eq8 & tril8[None, :, :]).any(dim=2)
    return nbr8, nbr9, nbr8_valid, nbr9_valid


def compute_v6_local_mating_probs(
    scores: torch.Tensor | Sequence[float],
    nbr8: torch.Tensor,
    nbr8_valid: torch.Tensor | None = None,
    mate_beta: float = V6_DEFAULT_MATE_BETA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized `[N, 8]` affine-invariant local Moore mating probs and `has_valid [N]` mask."""
    n = int(nbr8.shape[0])
    if nbr8.shape != (n, 8):
        raise ValueError(f"Expected nbr8 shape [N, 8], got {tuple(nbr8.shape)}")
    dev = nbr8.device
    sc32 = torch.as_tensor(scores, dtype=torch.float32, device=dev).reshape(n)
    valid = (sc32 > -1e5) & torch.isfinite(sc32)

    if nbr8_valid is None:
        base_mask = nbr8 != torch.arange(n, dtype=torch.long, device=dev)[:, None]
    else:
        base_mask = nbr8_valid.to(device=dev, dtype=torch.bool)
    v_mask = base_mask & valid[nbr8]
    cnt = v_mask.sum(dim=1)
    has_valid = cnt > 0

    sc64 = torch.where(valid, sc32.to(dtype=torch.float64), torch.full((n,), -1e6, dtype=torch.float64, device=dev))
    nb_sc = sc64[nbr8]
    nb_max = torch.where(v_mask, nb_sc, torch.full_like(nb_sc, -float("inf"))).max(dim=1, keepdim=True).values
    nb_max = torch.where(has_valid[:, None], nb_max, torch.zeros_like(nb_max))

    cnt_f = cnt[:, None].to(dtype=torch.float64).clamp_min(1.0)
    nb_mean = torch.where(v_mask, nb_sc, 0.0).sum(dim=1, keepdim=True) / cnt_f
    nb_var = torch.where(v_mask, (nb_sc - nb_mean) ** 2, 0.0).sum(dim=1, keepdim=True) / cnt_f
    nb_std = torch.sqrt(nb_var.clamp_min(0.0)).clamp_min(1e-4)

    logits = float(mate_beta) * (nb_sc - nb_max) / nb_std
    logits = torch.where(v_mask, logits, torch.full_like(logits, -float("inf")))
    logits = torch.where(has_valid[:, None], logits, torch.zeros_like(logits))
    probs8 = torch.softmax(logits, dim=1).to(dtype=torch.float32) * has_valid[:, None].to(dtype=torch.float32)
    return probs8, has_valid


def _sample_v6_mates(
    fit_par: torch.Tensor,
    nbr8: torch.Tensor,
    nbr8_valid: torch.Tensor,
    mate_beta: float,
    torch_rng: torch.Generator,
) -> torch.Tensor:
    """Sample one non-self mate index per grid cell using current-gen `fit_par`."""
    n = int(fit_par.shape[0])
    if n == 1:
        return torch.zeros((1,), dtype=torch.long)

    probs8, has_valid = compute_v6_local_mating_probs(
        fit_par, nbr8, nbr8_valid=nbr8_valid, mate_beta=mate_beta
    )
    if bool(has_valid.all().item()):
        slots = torch.multinomial(probs8, 1, generator=torch_rng).squeeze(1)
        return nbr8.gather(1, slots[:, None]).squeeze(1)

    mates = torch.empty((n,), dtype=torch.long)
    if bool(has_valid.any().item()):
        hv_idx = torch.nonzero(has_valid, as_tuple=False).squeeze(1)
        slots = torch.multinomial(probs8[hv_idx], 1, generator=torch_rng).squeeze(1)
        mates[hv_idx] = nbr8[hv_idx].gather(1, slots[:, None]).squeeze(1)

    fb_idx = torch.nonzero(~has_valid, as_tuple=False).squeeze(1)
    valid_global = (fit_par > -1e5) & torch.isfinite(fit_par)
    for idx_t in fb_idx:
        i = int(idx_t.item())
        cand_mask = valid_global.clone()
        cand_mask[i] = False
        if bool(cand_mask.any().item()):
            pool = torch.nonzero(cand_mask, as_tuple=False).squeeze(1)
            pick = int(torch.randint(0, int(pool.numel()), (1,), generator=torch_rng).item())
            mates[i] = pool[pick]
        else:
            r_off = int(torch.randint(0, n - 1, (1,), generator=torch_rng).item())
            mates[i] = r_off + (1 if r_off >= i else 0)
    return mates


def scale_invariant_segment_crossover(
    p1: torch.Tensor,
    p2: torch.Tensor,
    cx_base_p: float = V6_DEFAULT_CX_BASE_P,
    torch_rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Pure black-box allele-copy crossover with `p_cx(D) = cx_base_p * D^(-u), u ~ U(0, 1)`."""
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

    gen_dev = torch_rng.device if torch_rng is not None else torch.device("cpu")
    u = torch.rand((n, 1), generator=torch_rng, device=gen_dev, dtype=torch.float64)
    p_cx = (float(cx_base_p) * (float(d) ** (-u))).clamp(0.0, 1.0).to(dtype=torch.float32)

    sigma0 = (torch.rand((n, 1), generator=torch_rng, device=gen_dev) < 0.5).to(dtype=torch.int64)
    if d == 1:
        sw_full = sigma0
    else:
        delta = (torch.rand((n, d - 1), generator=torch_rng, device=gen_dev) < p_cx).to(dtype=torch.int64)
        sw_full = torch.cat([sigma0, delta], dim=1)

    take_p2 = ((torch.cumsum(sw_full, dim=1) & 1) != 0).to(device=p1_b.device)
    out = torch.where(take_p2, p2_b, p1_b).clone()
    return out[0] if squeeze_out else out


def build_powerlaw_k_cdf(dim: int, alpha: float = V6_DEFAULT_MUT_ALPHA) -> torch.Tensor:
    """Build exact normalized discrete power-law CDF on `{1, ..., dim}` with `P(K=k) proportional to k^(-alpha)`."""
    d = int(dim)
    if d <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    k = torch.arange(1, d + 1, dtype=torch.float64)
    weights = k.pow(-float(alpha))
    pmf = weights / weights.sum()
    cdf = torch.cumsum(pmf, dim=0)
    cdf[-1] = 1.0
    return cdf


def powerlaw_student_t_mutate(
    child_x: torch.Tensor,
    *,
    mut_alpha: float = V6_DEFAULT_MUT_ALPHA,
    sigma_mut: float = V6_DEFAULT_SIGMA_MUT,
    nu_tail: float = V6_DEFAULT_NU_TAIL,
    np_rng: np.random.Generator | None = None,
    torch_rng: torch.Generator | None = None,
    cdf: torch.Tensor | None = None,
    return_counts: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mutate `K_i >= 1` distinct coordinates per child with unclipped dimensionless `sigma_mut * t(nu_tail)`."""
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

    gen_dev = torch_rng.device if torch_rng is not None else torch.device("cpu")
    cdf_t = (
        cdf.to(device=gen_dev, dtype=torch.float64)
        if cdf is not None
        else build_powerlaw_k_cdf(d, alpha=mut_alpha).to(device=gen_dev)
    )
    if int(cdf_t.numel()) != d:
        raise ValueError(f"CDF length mismatch: expected {d}, got {int(cdf_t.numel())}")

    u_k = torch.rand((n,), generator=torch_rng, device=gen_dev, dtype=torch.float64)
    k_counts = (torch.searchsorted(cdf_t, u_k, right=True) + 1).clamp(1, d)

    scores = torch.rand((n, d), generator=torch_rng, device=gen_dev, dtype=torch.float64)
    order = torch.argsort(scores, dim=1)
    max_k = int(k_counts.max().item())
    slot_idx = torch.arange(max_k, device=gen_dev, dtype=torch.long)[None, :]
    active = slot_idx < k_counts[:, None]
    chosen_rows, chosen_slots = torch.nonzero(active, as_tuple=True)
    chosen_cols = order[chosen_rows, chosen_slots]
    total_mut = int(chosen_cols.numel())

    if np_rng is not None:
        eff_np_rng = np_rng
    elif torch_rng is not None:
        sub_seed = int(torch.randint(0, 2**63 - 1, (1,), generator=torch_rng, device=gen_dev).item())
        eff_np_rng = np.random.default_rng(sub_seed)
    else:
        eff_np_rng = np.random.default_rng()

    t_raw = eff_np_rng.standard_t(float(nu_tail), size=total_mut).astype(np.float32)
    step = torch.from_numpy(t_raw).to(device=x_b.device, dtype=x_b.dtype) * float(sigma_mut)
    step_safe = torch.where(torch.isfinite(step), step, torch.zeros_like(step))

    out = x_b.clone()
    out[chosen_rows.to(device=x_b.device), chosen_cols.to(device=x_b.device)] += step_safe
    counts_cpu = k_counts.to(dtype=torch.long).cpu()
    res_x = out[0] if squeeze_out else out
    return (res_x, counts_cpu) if return_counts else res_x


def senescence_mortality_prob(
    age: int | float | torch.Tensor,
    tau_life: float = V6_DEFAULT_TAU_LIFE,
) -> float | torch.Tensor:
    """Weibull senescence hazard `P_die(age) = 1 - exp(-(age / tau_life)^2)`."""
    tau = max(1e-6, float(tau_life))
    if isinstance(age, torch.Tensor):
        return 1.0 - torch.exp(-((age.to(dtype=torch.float32).clamp_min(0.0) / tau) ** 2))
    return float(1.0 - math.exp(-((max(0.0, float(age)) / tau) ** 2)))


def select_v6_stratified_candidates(
    pop_x: torch.Tensor,
    pop_age: Sequence[int],
    pop_rel_ema: Sequence[float],
    pop_last: Sequence[float],
    h_grid: int,
    w_grid: int,
    *,
    n_zones: int = V6_FINAL_N_ZONES,
    max_global: int = V6_FINAL_MAX_GLOBAL,
    max_total: int = V6_FINAL_MAX_CANDS,
) -> list[torch.Tensor]:
    """Select up to `n_zones` long-axis zone elites + `max_global` global elites, L2-deduped to `<= max_total`."""
    pop_size = int(pop_x.shape[0])
    use_cols = w_grid >= h_grid
    long_len = max(1, w_grid if use_cols else h_grid)

    def _is_valid(idx: int) -> bool:
        return (
            float(pop_last[idx]) > -1e5
            and math.isfinite(float(pop_last[idx]))
            and math.isfinite(float(pop_rel_ema[idx]))
        )

    def _rank_key(idx: int) -> tuple[int, float, float]:
        age = int(pop_age[idx])
        tier = 2 if age >= 3 else (1 if age >= 1 else 0)
        return (tier, float(pop_rel_ema[idx]), float(pop_last[idx]))

    zones: list[list[int]] = [[] for _ in range(int(n_zones))]
    valid_all: list[int] = []
    for i in range(pop_size):
        if not _is_valid(i):
            continue
        valid_all.append(i)
        pos = (i % w_grid) if use_cols else (i // w_grid)
        z_idx = min(int(n_zones) - 1, (pos * int(n_zones)) // long_len)
        zones[z_idx].append(i)

    cand_pool: list[torch.Tensor] = []
    for z_cells in zones:
        if z_cells:
            cand_pool.append(pop_x[max(z_cells, key=_rank_key)])

    valid_all.sort(key=_rank_key, reverse=True)
    for i in valid_all[: int(max_global)]:
        cand_pool.append(pop_x[i])

    if not cand_pool:
        fallback_i = max(
            range(pop_size),
            key=lambda i: float(pop_last[i]) if math.isfinite(float(pop_last[i])) else -1e9,
        )
        cand_pool.append(pop_x[fallback_i])

    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        c_p = c.detach().cpu().to(dtype=torch.float32).clone()
        if bool(torch.isfinite(c_p).all().item()) and all(
            float(torch.norm(c_p - u, p=2).item()) > 1e-4 for u in unique_cands
        ):
            unique_cands.append(c_p)
            if len(unique_cands) >= int(max_total):
                break
    return unique_cands or [pop_x[0].detach().cpu().to(dtype=torch.float32).clone()]


def _resolve_v6_bounds(
    *,
    init_low: torch.Tensor | Sequence[float] | None,
    init_high: torch.Tensor | Sequence[float] | None,
    dim: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (init_low is None) != (init_high is None):
        raise ValueError("init_low and init_high must both be provided or both be None")
    if init_low is None and init_high is None:
        if dim is None or isinstance(dim, bool) or int(dim) <= 0:
            raise ValueError(f"dim must be a positive integer when bounds are omitted, got {dim!r}")
        d = int(dim)
        return torch.full((d,), -1.0, dtype=torch.float32), torch.full((d,), 1.0, dtype=torch.float32)
    low, high = normalize_bounds(init_low, init_high)  # type: ignore[arg-type]
    if dim is not None:
        if isinstance(dim, bool) or int(dim) <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if int(dim) != int(low.numel()):
            raise ValueError(f"dim={int(dim)} mismatches init_low/init_high length {int(low.numel())}")
    return low, high


def _compute_batch_centered_scores(scores: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Center valid scores via batch z-score (`(x - mean) / max(std, 1e-4)`) for `rel_ema` tracking."""
    n_valid = int(valid_mask.sum().item())
    if n_valid <= 0:
        return torch.zeros_like(scores)
    valid_vals = scores[valid_mask].to(dtype=torch.float64)
    mu = valid_vals.mean()
    sd = valid_vals.std(unbiased=False).clamp_min(1e-4) if n_valid >= 2 else torch.tensor(1.0, dtype=torch.float64)
    z = ((scores.to(dtype=torch.float64) - mu) / sd).to(dtype=scores.dtype)
    return torch.where(valid_mask, z, torch.zeros_like(scores))


def _save_v6_state_ckpt(
    state_out: Path,
    cfg_meta: dict[str, Any],
    resume_meta: dict[str, Any] | None,
    extra: dict[str, Any],
) -> None:
    payload: dict[str, Any] = dict(json_sanitize_v6(resume_meta)) if resume_meta else {}
    payload.update(cfg_meta)
    payload["cfg_meta"] = dict(cfg_meta)
    payload.update(extra)
    _atomic_torch_save(state_out, payload)


def _optional_v6_resume_matches(st_c: dict[str, Any], cfg_meta: dict[str, Any]) -> bool:
    if "n_dev" in st_c and st_c["n_dev"] is not None:
        try:
            if int(st_c["n_dev"]) != int(cfg_meta["n_dev"]):
                return False
        except (TypeError, ValueError):
            return False
    for key in ("tau_life", "mate_beta", "cx_base_p", "mut_alpha", "sigma_mut", "nu_tail"):
        if key in st_c and st_c[key] is not None:
            try:
                if not math.isclose(float(st_c[key]), float(cfg_meta[key]), rel_tol=1e-6, abs_tol=1e-9):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def _run_ga_spatial_v6_core(
    *,
    arm_tag: str = "ga_spatial_v6",
    banner_title: str = "GA-SPATIAL-V6",
    world_tag: str = "pond_v6",
    train_seed: int = 0,
    evo_gens: int = V6_DEFAULT_EVO_GENS,
    n_pop: int = V6_DEFAULT_N_POP,
    n_dev: int = V6_DEFAULT_N_DEV,
    total_ticks: int = V6_DEFAULT_TOTAL_TICKS,
    input_mode: str = "true_tick",
    init_low: torch.Tensor | Sequence[float] | None = None,
    init_high: torch.Tensor | Sequence[float] | None = None,
    dim: int | None = None,
    grid_shape: tuple[int, int] | None = None,
    tau_life: float = V6_DEFAULT_TAU_LIFE,
    mate_beta: float = V6_DEFAULT_MATE_BETA,
    cx_base_p: float = V6_DEFAULT_CX_BASE_P,
    mut_alpha: float = V6_DEFAULT_MUT_ALPHA,
    sigma_mut: float = V6_DEFAULT_SIGMA_MUT,
    nu_tail: float = V6_DEFAULT_NU_TAIL,
    device: torch.device | str = "cpu",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    resume: bool = True,
    log_every: int = 5,
    milestone_gens: Sequence[int] | set[int] = (),
    milestone_cb: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    val_dev_seeds: Sequence[int] = V6_DEFAULT_VAL_DEV_SEEDS,
    val_birth_seeds: Sequence[int] | None = None,
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]] | None = None,
    eval_batch_fn: Callable[..., Any],
    final_eval_fn: Callable[..., Any] | None = None,
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]] | None = None,
    build_stream_fn: Callable[[int, list[int], str, int, torch.device], Any] | None = None,
    resume_meta: dict[str, Any] | None = None,
    init_center: torch.Tensor | None = None,
    final_n_zones: int = V6_FINAL_N_ZONES,
    final_max_global: int = V6_FINAL_MAX_GLOBAL,
    final_max_cands: int = V6_FINAL_MAX_CANDS,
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

    low, high = _resolve_v6_bounds(init_low=init_low, init_high=init_high, dim=dim)
    n_dim = int(low.numel())
    center_vec = normalize_init_center(init_center, n_dim)
    pop_size = int(n_pop)
    if pop_size <= 0:
        raise ValueError(f"n_pop must be positive, got {n_pop}")
    eff_ticks = int(total_ticks)
    eff_gens = max(0, int(evo_gens))

    h_grid, w_grid = resolve_v6_spatial_grid(pop_size) if grid_shape is None else (int(grid_shape[0]), int(grid_shape[1]))
    if h_grid <= 0 or w_grid <= 0 or h_grid * w_grid != pop_size:
        raise ValueError(f"grid_shape {(h_grid, w_grid)} invalid for n_pop={pop_size}")
    nbr8, nbr9, nbr8_valid, nbr9_valid = build_v6_moore_tables(h_grid, w_grid)
    mut_cdf = build_powerlaw_k_cdf(n_dim, alpha=mut_alpha)

    cfg_meta: dict[str, Any] = {
        "ga_version": V6_GA_VERSION,
        "op_id": V6_GA_VERSION,
        "optimizer": V6_GA_VERSION,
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
        "mate_beta": float(mate_beta),
        "cx_base_p": float(cx_base_p),
        "mut_alpha": float(mut_alpha),
        "sigma_mut": float(sigma_mut),
        "nu_tail": float(nu_tail),
    }

    def _dyn_seeds(g: int) -> list[int]:
        if dynamic_dev_seeds_fn is not None:
            return [int(x) for x in dynamic_dev_seeds_fn(int(train_seed), int(g), int(n_dev))]
        return [1_000 + int(train_seed) * 100 + int(g) * 10 + i for i in range(int(n_dev))]

    def _build_stream(g: int, s: Sequence[int], sp: str, t: int) -> Any:
        return build_stream_fn(int(g), [int(x) for x in s], str(sp), int(t), dev_obj) if build_stream_fn is not None else None

    load_path, save_path = prepare_state_paths(state_out, resume_from, resume=bool(resume))
    resumed_st: dict[str, Any] | None = None
    if load_path is not None and load_path.is_file():
        st_c = torch.load(load_path, map_location="cpu", weights_only=False)
        if (
            all(
                st_c.get(k) == cfg_meta[k]
                for k in ("ga_version", "arm", "n_pop", "grid_shape", "total_ticks", "world_tag", "input_mode", "train_seed")
            )
            and _optional_v6_resume_matches(st_c, cfg_meta)
            and int(st_c.get("dim", -1)) == n_dim
            and isinstance(st_c.get("gen0_stats"), dict)
            and "torch_rng_state" in st_c
            and "np_rng_state" in st_c
            and "pop_rel_ema" in st_c
        ):
            resumed_st = st_c

    if resumed_st is not None:
        gen0_stats = dict(resumed_st["gen0_stats"])
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        pop_x = resumed_st["pop_x"].to(dtype=torch.float32).clone()
        pop_age = [int(a) for a in resumed_st["pop_age"]]
        pop_rel_ema = [float(e) for e in resumed_st["pop_rel_ema"]]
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
            f"\nResumed [{arm_tag} | {V6_GA_VERSION} | {h_grid}x{w_grid} T={eff_ticks} s{train_seed}] "
            f"from gen {start_gen - 1}/{eff_gens}",
            flush=True,
        )
    else:
        pop_x = sample_wide_lhs(pop_size, low, high, rng=torch_rng).to(dtype=torch.float32)
        if center_vec is not None:
            pop_x[0].copy_(center_vec)
        sc0 = call_world_eval_batch(
            eval_batch_fn,
            pop_x,
            _build_stream(0, _dyn_seeds(0), "dev", eff_ticks),
            [6_000 + int(train_seed) * 100],
            0,
            total_ticks_override=eff_ticks,
        )
        valid0 = (sc0 > -1e5) & torch.isfinite(sc0)
        g0_v = torch.sort(sc0[valid0], descending=True).values
        gen0_stats = {
            "n_valid": int(g0_v.numel()),
            "min": round(float(g0_v[-1].item()), 5) if g0_v.numel() > 0 else -1e6,
            "median": round(float(torch.median(g0_v).item()), 5) if g0_v.numel() > 0 else -1e6,
            "max": round(float(g0_v[0].item()), 5) if g0_v.numel() > 0 else -1e6,
            "top5": [round(float(v), 5) for v in g0_v[:5].tolist()],
        }
        rel0 = _compute_batch_centered_scores(sc0, valid0)
        pop_age = [0 for _ in range(pop_size)]
        pop_rel_ema = [float(rel0[i].item()) for i in range(pop_size)]
        pop_last = [float(sc0[i].item()) for i in range(pop_size)]
        gen_log, gen_times, start_gen = [], [], 1
        prior_elapsed_sec = 0.0
        saved_milestones = []
        b0 = int(torch.argmax(sc0).item())
        init_best_dyn_dev = round(float(sc0[b0].item()), 5)
        dev_trace = [round(float(sc0[b0].item()), 4)]

        if eff_gens <= 0 and save_path is not None:
            _save_v6_state_ckpt(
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
                    "pop_rel_ema": list(pop_rel_ema),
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
        f"\n=== {banner_title} [GA-SPATIAL-V6 | grid={h_grid}x{w_grid} pop={pop_size} | T={eff_ticks} | dim={n_dim} | "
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
        stream_g = _build_stream(gen_idx, _dyn_seeds(gen_idx), "dev", eff_ticks)
        b_seeds_g = [6_000 + int(train_seed) * 100 + int(gen_idx) * 17]

        # 1. Current-gen CRN parent evaluation -> local Moore mating without historical EMA
        fit_par = call_world_eval_batch(
            eval_batch_fn,
            pop_x,
            stream_g,
            b_seeds_g,
            gen_idx,
            total_ticks_override=eff_ticks,
        )
        valid_par = (fit_par > -1e5) & torch.isfinite(fit_par)
        fit_par_safe = torch.where(torch.isfinite(fit_par), fit_par, torch.full_like(fit_par, -1e6))

        mates = _sample_v6_mates(fit_par_safe, nbr8, nbr8_valid, float(mate_beta), torch_rng)

        # 2. Pure black-box scale-invariant crossover & zero-clone power-law Student-t(2.5) mutation
        chd_raw = scale_invariant_segment_crossover(
            pop_x,
            pop_x[mates],
            cx_base_p=cx_base_p,
            torch_rng=torch_rng,
        )
        chd_x, mut_counts = powerlaw_student_t_mutate(
            chd_raw,
            mut_alpha=mut_alpha,
            sigma_mut=sigma_mut,
            nu_tail=nu_tail,
            np_rng=np_rng,
            torch_rng=torch_rng,
            cdf=mut_cdf,
            return_counts=True,
        )
        chd_x = chd_x.to(dtype=torch.float32)

        # 3. Current-gen CRN child evaluation on the exact same stream & birth seeds
        fit_chd = call_world_eval_batch(
            eval_batch_fn,
            chd_x,
            stream_g,
            b_seeds_g,
            gen_idx,
            total_ticks_override=eff_ticks,
        )
        valid_chd = (fit_chd > -1e5) & torch.isfinite(fit_chd)
        fit_chd_safe = torch.where(torch.isfinite(fit_chd), fit_chd, torch.full_like(fit_chd, -1e6))
        any_valid_chd = bool(valid_chd.any().item())
        best_global_chd = (
            int(torch.argmax(torch.where(valid_chd, fit_chd_safe, torch.full_like(fit_chd_safe, -1e9))).item())
            if any_valid_chd
            else -1
        )

        # 4. Weibull senescence (exempting 3x3 local champions) & strict fc > fp replacement
        age_next_t = torch.tensor([max(0, int(a)) + 1 for a in pop_age], dtype=torch.long)
        u_die = torch.rand((pop_size,), generator=torch_rng, dtype=torch.float32)
        p_die = senescence_mortality_prob(age_next_t, tau_life=tau_life)

        local_max_par = torch.where(
            nbr9_valid,
            fit_par_safe[nbr9],
            torch.full((pop_size, 9), -float("inf"), dtype=torch.float32),
        ).max(dim=1).values
        is_local_champ = valid_par & (fit_par_safe >= local_max_par)
        senescence_triggered = (~is_local_champ) & (u_die < p_die)

        nb_chd_valid = nbr9_valid & valid_chd[nbr9]
        nb_chd_scores = torch.where(
            nb_chd_valid,
            fit_chd_safe[nbr9],
            torch.full((pop_size, 9), -float("inf"), dtype=torch.float32),
        )
        best_local_slots = torch.argmax(nb_chd_scores, dim=1)
        best_local_chd = nbr9.gather(1, best_local_slots[:, None]).squeeze(1)
        has_local_chd = nb_chd_valid.any(dim=1)

        rel_fit = _compute_batch_centered_scores(fit_par_safe, valid_par)

        new_x = pop_x.clone()
        new_age = list(pop_age)
        new_rel_ema = list(pop_rel_ema)
        new_last = list(pop_last)
        aging_deaths, beat_cnt, replacements = 0, 0, 0

        for i in range(pop_size):
            fp = float(fit_par_safe[i].item())
            fc = float(fit_chd_safe[i].item())
            vp = bool(valid_par[i].item())
            vc = bool(valid_chd[i].item())
            age_next = int(age_next_t[i].item())

            if bool(senescence_triggered[i].item()):
                col_j = (
                    int(best_local_chd[i].item())
                    if bool(has_local_chd[i].item())
                    else (best_global_chd if any_valid_chd else -1)
                )
                if col_j >= 0:
                    fc_col = float(fit_chd_safe[col_j].item())
                    new_x[i] = chd_x[col_j].clone()
                    new_age[i] = 0
                    new_rel_ema[i] = 0.0
                    new_last[i] = fc_col
                    aging_deaths += 1
                    replacements += 1
                    continue
            elif vc and ((not vp) or (fc > fp)):
                new_x[i] = chd_x[i].clone()
                new_age[i] = 0
                new_rel_ema[i] = 0.0
                new_last[i] = fc
                beat_cnt += 1
                replacements += 1
                continue

            if vp:
                alpha_a = max(0.20, 1.0 / float(age_next))
                old_r = float(pop_rel_ema[i])
                rel_now = float(rel_fit[i].item())
                rel_next = rel_now if (not math.isfinite(old_r) or pop_age[i] <= 0) else ((1.0 - alpha_a) * old_r + alpha_a * rel_now)
                last_next = fp
            else:
                rel_next = float(pop_rel_ema[i]) if math.isfinite(float(pop_rel_ema[i])) else 0.0
                last_next = fp
            new_age[i] = age_next
            new_rel_ema[i] = rel_next
            new_last[i] = last_next

        pop_x, pop_age, pop_rel_ema, pop_last = new_x, new_age, new_rel_ema, new_last
        scores_all = torch.cat([fit_par_safe, fit_chd_safe], dim=0)
        valid_all = torch.cat([valid_par, valid_chd], dim=0)
        n_valid_all = int(valid_all.sum().item())
        best_sc_cur = (
            float(scores_all[valid_all].max().item())
            if n_valid_all > 0
            else float(scores_all.max().item())
        )
        dev_trace.append(round(best_sc_cur, 4))
        gen_times.append(time.perf_counter() - tg0)

        if gen_idx == 1 or gen_idx == eff_gens or (log_every > 0 and gen_idx % int(log_every) == 0) or (gen_idx in milestone_set):
            rep_idx = max(
                range(pop_size),
                key=lambda idx: (
                    2 if (pop_age[idx] >= 3 and pop_last[idx] > -1e5) else (1 if (pop_age[idx] >= 1 and pop_last[idx] > -1e5) else 0),
                    pop_rel_ema[idx] if (pop_last[idx] > -1e5 and math.isfinite(pop_rel_ema[idx])) else -1e9,
                    pop_last[idx] if math.isfinite(pop_last[idx]) else -1e9,
                ),
            )
            rep_x = pop_x[rep_idx]
            extra_fields, extra_str = decode_summary_fn(rep_x, pop_x) if decode_summary_fn is not None else ({}, "")
            valid_last = [float(l) for l in pop_last if float(l) > -1e5 and math.isfinite(float(l))]
            pop_mean_sc = float(np.mean(valid_last)) if valid_last else best_sc_cur
            med_fit_sc = float(np.median(valid_last)) if valid_last else best_sc_cur
            mean_age = round(float(np.mean(pop_age)), 3)
            max_age = int(max(pop_age))
            g_std = round(float(pop_x.std(dim=0, unbiased=False).mean().item()), 4)
            p_abs_max = round(float(pop_x.abs().max().item()), 3)
            elite_l2 = round(float(torch.norm(rep_x, p=2).item()), 5)
            mut_np = mut_counts.numpy()
            k0_frac = round(float(np.mean(mut_np == 0)), 4)
            med_mut_k = round(float(np.median(mut_np)), 2)
            max_mut_k = int(np.max(mut_np))
            cur_elapsed = float(prior_elapsed_sec + (time.perf_counter() - t_start))

            base_m: dict[str, Any] = {
                "gen": int(gen_idx),
                "best_fit": round(best_sc_cur, 5),
                "med_fit": round(med_fit_sc, 5),
                "best_dyn_dev": round(best_sc_cur, 5),
                "best_cur": round(best_sc_cur, 5),
                "pop_mean": round(pop_mean_sc, 5),
                "mean_score": round(pop_mean_sc, 5),
                "elite_ema": round(float(pop_last[rep_idx]), 5),
                "elite_rel_ema": round(float(pop_rel_ema[rep_idx]), 5),
                "elite_age": int(pop_age[rep_idx]),
                "elite_l2": elite_l2,
                "mean_age": mean_age,
                "max_age": max_age,
                "aging_deaths": int(aging_deaths),
                "mortality_cnt": int(aging_deaths),
                "beat_cnt": int(beat_cnt),
                "replacements": int(replacements),
                "child_win_cnt": int(replacements),
                "global_std": g_std,
                "pop_abs_max": p_abs_max,
                "k0_frac": k0_frac,
                "med_mut_k": med_mut_k,
                "max_mut_k": max_mut_k,
                "elapsed_sec": round(cur_elapsed, 3),
            }
            gen_log.append(
                json_sanitize_v6(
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
                f"best={best_sc_cur:+.4f} med={med_fit_sc:+.4f} popM={pop_mean_sc:+.4f} | "
                f"rep={replacements:3d}(beat={beat_cnt:3d},age_die={aging_deaths:2d}) ageM={mean_age:.1f}(max={max_age}) "
                f"k0={k0_frac:.2f} kMed={med_mut_k:.1f} kMax={max_mut_k:3d} | {extra_str} | eL2={elite_l2:.1f}",
                flush=True,
            )
            if gen_idx in milestone_set:
                ms_payload = json_sanitize_v6(
                    {
                        **base_m,
                        "ga_version": V6_GA_VERSION,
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
                _save_v6_state_ckpt(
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
                        "pop_rel_ema": list(pop_rel_ema),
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

    unique_cands = select_v6_stratified_candidates(
        pop_x,
        pop_age,
        pop_rel_ema,
        pop_last,
        h_grid,
        w_grid,
        n_zones=int(final_n_zones),
        max_global=int(final_max_global),
        max_total=int(final_max_cands),
    )
    cand_stack = torch.stack(unique_cands, dim=0)

    val_world_seeds = [int(s) for s in val_dev_seeds][:V6_FINAL_VAL_WORLDS]
    if not val_world_seeds:
        val_world_seeds = list(V6_DEFAULT_VAL_DEV_SEEDS)
    val_b_seeds = (
        [int(s) for s in val_birth_seeds]
        if val_birth_seeds is not None
        else [8_000 + int(train_seed) * 100 + r * 101 for r in range(V6_FINAL_BIRTH_SEEDS)]
    )
    if not val_b_seeds:
        val_b_seeds = [8_000 + int(train_seed) * 100]

    val_fn = final_eval_fn if final_eval_fn is not None else eval_batch_fn
    n_pos_val = count_positional_params(val_fn)
    val_stream = None if (final_eval_fn is not None and n_pos_val in (1, 2)) else _build_stream(-1, val_world_seeds, "dev", eff_ticks)
    val_scores = call_world_eval_batch(
        val_fn,
        cand_stack,
        val_stream,
        val_b_seeds,
        int(eff_gens) + 1,
        total_ticks_override=eff_ticks,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu().to(dtype=torch.float32).clone()
    best_score_exact = float(val_scores[win_idx].item())

    valid_last_all = [float(l) for l in pop_last if float(l) > -1e5 and math.isfinite(float(l))]
    final_elite_score = round(max(valid_last_all), 5) if valid_last_all else round(float(best_score_exact), 5)
    last_gl = gen_log[-1] if gen_log else {}
    tlog = json_sanitize_v6(
        {
            **cfg_meta,
            "worker_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "train_sec": round(prior_elapsed_sec + (time.perf_counter() - t_start), 2),
            "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
            "gen0_stats": gen0_stats,
            "init_best_dyn_dev": init_best_dyn_dev,
            "final_val_dev_score": round(best_score_exact, 5),
            "n_val_candidates": len(unique_cands),
            "val_world_count": len(val_world_seeds),
            "val_birth_seed_count": len(val_b_seeds),
            "val_trial_count": len(val_world_seeds) * len(val_b_seeds),
            "elite_ema": final_elite_score,
            "mean_age": round(float(np.mean(pop_age)), 3),
            "max_age": int(max(pop_age)),
            "aging_deaths": last_gl.get("aging_deaths", 0),
            "replacements": last_gl.get("replacements", 0),
            "mortality_cnt": last_gl.get("mortality_cnt", 0),
            "child_win_cnt": last_gl.get("child_win_cnt", 0),
            "milestones": list(saved_milestones),
            "dyn_dev_trace": dev_trace,
            "gen_log": gen_log,
        }
    )
    final_scores_t = torch.tensor(pop_last, dtype=torch.float32)
    return selected, best_score_exact, pop_x.detach().cpu().to(dtype=torch.float32), final_scores_t, tlog


def run_ga_spatial_v6(
    *,
    arm_tag: str = "ga_spatial_v6",
    banner_title: str = "GA-SPATIAL-V6",
    world_tag: str = "pond_v6",
    train_seed: int = 0,
    evo_gens: int = V6_DEFAULT_EVO_GENS,
    n_pop: int = V6_DEFAULT_N_POP,
    n_dev: int = V6_DEFAULT_N_DEV,
    total_ticks: int = V6_DEFAULT_TOTAL_TICKS,
    input_mode: str = "true_tick",
    init_low: torch.Tensor | Sequence[float] | None = None,
    init_high: torch.Tensor | Sequence[float] | None = None,
    dim: int | None = None,
    grid_shape: tuple[int, int] | None = None,
    tau_life: float = V6_DEFAULT_TAU_LIFE,
    mate_beta: float = V6_DEFAULT_MATE_BETA,
    cx_base_p: float = V6_DEFAULT_CX_BASE_P,
    mut_alpha: float = V6_DEFAULT_MUT_ALPHA,
    sigma_mut: float = V6_DEFAULT_SIGMA_MUT,
    nu_tail: float = V6_DEFAULT_NU_TAIL,
    device: torch.device | str = "cpu",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    resume: bool = True,
    log_every: int = 5,
    milestone_gens: Sequence[int] | set[int] = (),
    milestone_cb: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    val_dev_seeds: Sequence[int] = V6_DEFAULT_VAL_DEV_SEEDS,
    val_birth_seeds: Sequence[int] | None = None,
    dynamic_dev_seeds_fn: Callable[[int, int, int], list[int]] | None = None,
    eval_batch_fn: Callable[..., Any],
    final_eval_fn: Callable[..., Any] | None = None,
    decode_summary_fn: Callable[[torch.Tensor, torch.Tensor], tuple[dict[str, Any], str]] | None = None,
    build_stream_fn: Callable[[int, list[int], str, int, torch.device], Any] | None = None,
    resume_meta: dict[str, Any] | None = None,
    init_center: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run `ga_spatial_v6`: dimensionless pure black-box 6x64 spatial torus GA returning `(selected, tlog)`."""
    eff_resume = resume_from if resume_from is not None else (state_out if bool(resume) else None)
    selected, _, _, _, tlog = _run_ga_spatial_v6_core(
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
        dim=dim,
        grid_shape=grid_shape,
        tau_life=tau_life,
        mate_beta=mate_beta,
        cx_base_p=cx_base_p,
        mut_alpha=mut_alpha,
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
        val_birth_seeds=val_birth_seeds,
        dynamic_dev_seeds_fn=dynamic_dev_seeds_fn,
        eval_batch_fn=eval_batch_fn,
        final_eval_fn=final_eval_fn,
        decode_summary_fn=decode_summary_fn,
        build_stream_fn=build_stream_fn,
        resume_meta=resume_meta,
        init_center=init_center,
    )
    return selected, tlog


def run_ga_spatial_v6_op(
    *,
    init_low: torch.Tensor | Sequence[float] | None = None,
    init_high: torch.Tensor | Sequence[float] | None = None,
    dim: int | None = None,
    eval_batch_fn: Callable[..., Any],
    final_eval_fn: Callable[..., Any] | None = None,
    n_pop: int = V6_DEFAULT_N_POP,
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
    """Unified black-box `OpResult` entry point for `ga_spatial_v6`."""
    _ = canonicalize_fn  # Pure black-box: canonicalize_fn is never applied (supports_canonicalize=False).
    kwargs = dict(op_kwargs)
    resume = bool(kwargs.pop("resume", True))
    selected, best_score, final_pop, final_scores, tlog = _run_ga_spatial_v6_core(
        arm_tag=str(kwargs.pop("arm_tag", "ga_spatial_v6")),
        banner_title=str(kwargs.pop("banner_title", "GA-SPATIAL-V6")),
        world_tag=str(kwargs.pop("world_tag", "pond_v6")),
        train_seed=int(train_seed),
        evo_gens=int(n_gens),
        n_pop=int(n_pop),
        n_dev=int(kwargs.pop("n_dev", V6_DEFAULT_N_DEV)),
        total_ticks=int(kwargs.pop("total_ticks", V6_DEFAULT_TOTAL_TICKS)),
        input_mode=str(kwargs.pop("input_mode", "blackbox")),
        init_low=init_low,
        init_high=init_high,
        dim=dim,
        grid_shape=kwargs.pop("grid_shape", None),
        tau_life=float(kwargs.pop("tau_life", V6_DEFAULT_TAU_LIFE)),
        mate_beta=float(kwargs.pop("mate_beta", V6_DEFAULT_MATE_BETA)),
        cx_base_p=float(kwargs.pop("cx_base_p", V6_DEFAULT_CX_BASE_P)),
        mut_alpha=float(kwargs.pop("mut_alpha", V6_DEFAULT_MUT_ALPHA)),
        sigma_mut=float(kwargs.pop("sigma_mut", V6_DEFAULT_SIGMA_MUT)),
        nu_tail=float(kwargs.pop("nu_tail", V6_DEFAULT_NU_TAIL)),
        device=kwargs.pop("device", "cpu"),
        state_out=state_out,
        resume_from=resume_from,
        resume=resume,
        log_every=int(kwargs.pop("log_every", 5)),
        milestone_gens=checkpoint_gens if checkpoint_gens is not None else kwargs.pop("milestone_gens", ()),
        milestone_cb=checkpoint_hook if checkpoint_hook is not None else kwargs.pop("milestone_cb", None),
        val_dev_seeds=kwargs.pop("val_dev_seeds", V6_DEFAULT_VAL_DEV_SEEDS),
        val_birth_seeds=kwargs.pop("val_birth_seeds", None),
        dynamic_dev_seeds_fn=kwargs.pop("dynamic_dev_seeds_fn", None),
        eval_batch_fn=eval_batch_fn,
        final_eval_fn=final_eval_fn,
        decode_summary_fn=kwargs.pop("decode_summary_fn", None),
        build_stream_fn=kwargs.pop("build_stream_fn", None),
        resume_meta=kwargs.pop("resume_meta", None),
        init_center=init_center,
        final_n_zones=int(kwargs.pop("final_n_zones", V6_FINAL_N_ZONES)),
        final_max_global=int(kwargs.pop("final_max_global", V6_FINAL_MAX_GLOBAL)),
        final_max_cands=int(kwargs.pop("final_max_cands", V6_FINAL_MAX_CANDS)),
    )
    return OpResult(
        op_id="ga_spatial_v6",
        best_genome=selected,
        best_score=best_score,
        final_pop=final_pop,
        final_scores=final_scores,
        tlog=tlog,
        op_meta={
            "ga_version": V6_GA_VERSION,
            "grid_shape": tlog.get("grid_shape"),
            "tau_life": float(tlog.get("tau_life", V6_DEFAULT_TAU_LIFE)),
            "mate_beta": float(tlog.get("mate_beta", V6_DEFAULT_MATE_BETA)),
            "cx_base_p": float(tlog.get("cx_base_p", V6_DEFAULT_CX_BASE_P)),
            "mut_alpha": float(tlog.get("mut_alpha", V6_DEFAULT_MUT_ALPHA)),
            "sigma_mut": float(tlog.get("sigma_mut", V6_DEFAULT_SIGMA_MUT)),
            "nu_tail": float(tlog.get("nu_tail", V6_DEFAULT_NU_TAIL)),
            "n_val_candidates": tlog.get("n_val_candidates"),
            "val_world_count": tlog.get("val_world_count"),
            "val_birth_seed_count": tlog.get("val_birth_seed_count"),
            "val_trial_count": tlog.get("val_trial_count"),
        },
    )


__all__ = [
    "V6_GA_VERSION",
    "V6_DEFAULT_N_POP",
    "V6_DEFAULT_GRID_SHAPE",
    "V6_DEFAULT_N_DEV",
    "V6_DEFAULT_EVO_GENS",
    "V6_DEFAULT_TOTAL_TICKS",
    "V6_DEFAULT_TAU_LIFE",
    "V6_DEFAULT_MATE_BETA",
    "V6_DEFAULT_CX_BASE_P",
    "V6_DEFAULT_MUT_ALPHA",
    "V6_DEFAULT_SIGMA_MUT",
    "V6_DEFAULT_NU_TAIL",
    "V6_FINAL_N_ZONES",
    "V6_FINAL_MAX_GLOBAL",
    "V6_FINAL_MAX_CANDS",
    "V6_FINAL_VAL_WORLDS",
    "V6_FINAL_BIRTH_SEEDS",
    "V6_DEFAULT_VAL_DEV_SEEDS",
    "GA_SPATIAL_V6_SPEC",
    "json_sanitize_v6",
    "resolve_v6_spatial_grid",
    "build_v6_moore_tables",
    "compute_v6_local_mating_probs",
    "scale_invariant_segment_crossover",
    "build_powerlaw_k_cdf",
    "powerlaw_student_t_mutate",
    "senescence_mortality_prob",
    "select_v6_stratified_candidates",
    "run_ga_spatial_v6",
    "run_ga_spatial_v6_op",
]
