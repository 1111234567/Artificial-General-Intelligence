"""Pure black-box Antithetic Diagonal NES optimizer extracted from `evolve.py` and `v2_evolve.py`."""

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
    normalize_bounds,
    normalize_init_center,
    prepare_state_paths,
    sanitize_checkpoint_gens,
)
from experiments.evo.spec import OpResult, OpSpec


ES_NES_SPEC = OpSpec(
    op_id="es_nes",
    display_name="Antithetic Diagonal NES (Adam + Linear Sigma Decay)",
    category="evolution_strategies",
    supports_canonicalize=True,
    supports_resume=True,
    default_n_pop=192,
    description=(
        "Pure black-box antithetic-pair Natural Evolution Strategies (center +/- sigma * eps) "
        "with centered-rank or z-score fitness shaping, diagonal Adam step updates, and linear sigma decay."
    ),
)


def shape_nes_utilities(fits: torch.Tensor | np.ndarray, mode: str = "centered_rank") -> torch.Tensor:
    """Transform `2 * K` offspring scores into zero-mean utility weights."""
    arr = np.asarray(fits, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n <= 1:
        return torch.zeros((n,), dtype=torch.float32)
    m = str(mode).strip().lower()
    if m == "centered_rank":
        ranks = np.empty(n, dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        i = 0
        while i < n:
            j = i + 1
            while j < n and arr[order[j]] == arr[order[i]]:
                j += 1
            ranks[order[i:j]] = 0.5 * float(i + j - 1)
            i = j
        shaped = (ranks / float(n - 1)) - 0.5
        return torch.from_numpy(shaped.astype(np.float32))
    if m == "zscore":
        mean_v = float(arr.mean())
        std_v = float(arr.std())
        if std_v <= 1e-8:
            return torch.zeros((n,), dtype=torch.float32)
        return torch.from_numpy(((arr - mean_v) / std_v).astype(np.float32))
    raise ValueError(f"Unsupported utility_mode={mode!r}; expected 'centered_rank' or 'zscore'")


def run_es_nes(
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
    """Run antithetic diagonal NES with Adam ascent and linear sigma decay."""
    low, high = normalize_bounds(init_low, init_high)
    n_dim = int(low.numel())
    center_init_raw = normalize_init_center(init_center, n_dim)
    mid = 0.5 * (low + high)
    half_span = (0.5 * (high - low)).clamp_min(1e-6)

    kwargs = dict(op_kwargs)
    resume = bool(kwargs.pop("resume", True))
    pop_pairs = int(kwargs.pop("pop_pairs", max(1, (int(n_pop) - 1) // 2)))
    sigma_start = float(kwargs.pop("sigma_start", 0.30))
    sigma_end = float(kwargs.pop("sigma_end", 0.02))
    evo_lr = float(kwargs.pop("evo_lr", kwargs.pop("lr", 0.08)))
    utility_mode = str(kwargs.pop("utility_mode", "centered_rank"))
    weight_decay = float(kwargs.pop("weight_decay", 0.0))
    clamp_bounds = bool(kwargs.pop("clamp_bounds", False))
    log_every = int(kwargs.pop("log_every", 10))
    sigma_gens_opt = kwargs.pop("sigma_gens", None)

    def _to_world(u_vec: torch.Tensor) -> torch.Tensor:
        x = mid + half_span * u_vec
        if clamp_bounds:
            x = torch.clamp(x, low, high)
        return canonicalize_fn(x) if canonicalize_fn is not None else x

    rng = torch.Generator(device="cpu").manual_seed(int(train_seed) * 97 + 7)
    t_start = time.perf_counter()
    load_path, save_path = prepare_state_paths(state_out, resume_from, resume=resume)
    ckpt_set = sanitize_checkpoint_gens(checkpoint_gens)

    resumed_st: dict[str, Any] | None = None
    if load_path is not None and load_path.is_file():
        st_c = torch.load(load_path, map_location="cpu", weights_only=False)
        if (
            st_c.get("op_id") == "es_nes"
            and int(st_c.get("pop_pairs", -1)) == pop_pairs
            and int(st_c.get("dim", -1)) == n_dim
            and int(st_c.get("train_seed", -1)) == int(train_seed)
            and "rng_state" in st_c
        ):
            resumed_st = st_c

    if resumed_st is not None:
        center_u = resumed_st["center_u"].to(dtype=torch.float32).clone()
        m_adam = resumed_st["m_adam"].to(dtype=torch.float32).clone()
        v_adam = resumed_st["v_adam"].to(dtype=torch.float32).clone()
        best_vec = resumed_st["best_vec"].to(dtype=torch.float32).clone()
        best_fit = float(resumed_st["best_fit"])
        init_best_dyn_dev = float(resumed_st["init_best_dyn_dev"])
        dev_trace = list(resumed_st.get("dev_trace", []))
        gen_log = list(resumed_st.get("gen_log", []))
        gen_times = list(resumed_st.get("gen_times", []))
        last_pop = resumed_st["last_pop"].to(dtype=torch.float32).clone()
        last_scores = resumed_st["last_scores"].to(dtype=torch.float32).clone()
        start_gen = int(resumed_st["last_gen"]) + 1
        rng.set_state(resumed_st["rng_state"])
    else:
        if center_init_raw is not None:
            center_u = (center_init_raw - mid) / half_span
        else:
            center_u = 2.0 * torch.rand((n_dim,), generator=rng, dtype=torch.float32) - 1.0
        m_adam = torch.zeros((n_dim,), dtype=torch.float32)
        v_adam = torch.zeros((n_dim,), dtype=torch.float32)
        best_vec = _to_world(center_u)
        best_fit = float(eval_blackbox_batch(eval_batch_fn, best_vec[None, :], 0)[0].item())
        init_best_dyn_dev = best_fit
        dev_trace = [round(best_fit, 4)]
        gen_log = []
        gen_times = []
        last_pop = best_vec[None, :].clone()
        last_scores = torch.tensor([best_fit], dtype=torch.float32)
        start_gen = 1

    eff_gens = max(0, int(n_gens))
    sigma_horizon = max(1, int(sigma_gens_opt) if sigma_gens_opt is not None else eff_gens)
    for gen_idx in range(start_gen, eff_gens + 1):
        tg0 = time.perf_counter()
        frac = float(gen_idx - 1) / float(max(1, sigma_horizon - 1))
        sigma = float(sigma_start) + (float(sigma_end) - float(sigma_start)) * min(1.0, frac)
        eps_half = torch.randn((pop_pairs, n_dim), generator=rng, dtype=torch.float32)

        cand_list: list[torch.Tensor] = [_to_world(center_u)]
        for idx in range(pop_pairs):
            cand_list.append(_to_world(center_u + sigma * eps_half[idx]))
            cand_list.append(_to_world(center_u - sigma * eps_half[idx]))
        cand_stack = torch.stack(cand_list, dim=0)
        cand_scores = eval_blackbox_batch(eval_batch_fn, cand_stack, gen_idx)

        last_pop = cand_stack.detach().cpu().clone()
        last_scores = cand_scores.detach().cpu().clone()

        gen_best_idx = int(torch.argmax(cand_scores).item())
        gen_best_sc = float(cand_scores[gen_best_idx].item())
        if gen_best_sc > best_fit:
            best_fit = gen_best_sc
            best_vec = cand_stack[gen_best_idx].detach().cpu().clone()

        shaped = shape_nes_utilities(cand_scores[1:].numpy(), mode=utility_mode)
        grad_u = ((shaped[0::2] - shaped[1::2])[:, None] * eps_half).sum(dim=0) / float(
            2.0 * pop_pairs * max(1e-8, sigma)
        )
        if weight_decay != 0.0:
            grad_u = grad_u - float(weight_decay) * center_u

        t_step = gen_idx
        m_adam.mul_(0.9).add_(grad_u, alpha=0.1)
        v_adam.mul_(0.999).addcmul_(grad_u, grad_u, value=0.001)
        m_hat = m_adam / (1.0 - 0.9**t_step)
        v_hat = v_adam / (1.0 - 0.999**t_step)
        center_u = center_u + evo_lr * m_hat / (v_hat.sqrt() + 1e-8)
        if clamp_bounds:
            center_u = torch.clamp(center_u, -1.0, 1.0)

        gen_times.append(time.perf_counter() - tg0)
        dev_trace.append(round(gen_best_sc, 4))

        if gen_idx == 1 or gen_idx == eff_gens or (log_every > 0 and gen_idx % log_every == 0) or (gen_idx in ckpt_set):
            entry = {
                "gen": int(gen_idx),
                "sec_per_gen": round(float(gen_times[-1]), 3),
                "center_fitness": round(float(cand_scores[0].item()), 5),
                "best_cand_fitness": round(gen_best_sc, 5),
                "mean_score": round(float(cand_scores.mean().item()), 5),
                "sigma": round(float(sigma), 5),
            }
            gen_log.append(entry)
            if save_path is not None:
                _atomic_torch_save(
                    save_path,
                    {
                        "op_id": "es_nes",
                        "pop_pairs": pop_pairs,
                        "dim": n_dim,
                        "train_seed": int(train_seed),
                        "last_gen": int(gen_idx),
                        "center_u": center_u.detach().cpu().clone(),
                        "m_adam": m_adam.detach().cpu().clone(),
                        "v_adam": v_adam.detach().cpu().clone(),
                        "best_vec": best_vec.detach().cpu().clone(),
                        "best_fit": float(best_fit),
                        "init_best_dyn_dev": float(init_best_dyn_dev),
                        "dev_trace": list(dev_trace),
                        "gen_log": list(gen_log),
                        "gen_times": list(gen_times),
                        "last_pop": last_pop,
                        "last_scores": last_scores,
                        "rng_state": rng.get_state(),
                    },
                )
            if checkpoint_hook is not None and gen_idx in ckpt_set:
                checkpoint_hook(int(gen_idx), best_vec.detach().cpu().clone(), dict(entry))

    center_x = _to_world(center_u)
    val_cands_list = [best_vec]
    if float(torch.norm(center_x - best_vec, p=2).item()) > 1e-5:
        val_cands_list.append(center_x)
    val_stack = torch.stack(val_cands_list, dim=0)
    val_scores = eval_blackbox_batch(eval_batch_fn, val_stack, eff_gens + 1)
    win_idx = int(torch.argmax(val_scores).item())
    selected = val_stack[win_idx].detach().cpu().to(dtype=torch.float32)
    final_best_score = float(val_scores[win_idx].item())
    t_end = time.perf_counter()

    tlog = _json_sanitize(
        {
            "op_id": "es_nes",
            "optimizer": "es_nes",
            "train_seed": int(train_seed),
            "n_pop": int(2 * pop_pairs + 1),
            "pop_pairs": int(pop_pairs),
            "evo_gens": int(eff_gens),
            "sigma_start": float(sigma_start),
            "sigma_end": float(sigma_end),
            "evo_lr": float(evo_lr),
            "utility_mode": utility_mode,
            "train_sec": round(t_end - t_start, 2),
            "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
            "init_best_dyn_dev": round(float(init_best_dyn_dev), 5),
            "final_val_dev_score": round(final_best_score, 5),
            "n_val_candidates": len(val_cands_list),
            "dyn_dev_trace": dev_trace,
            "gen_log": gen_log,
        }
    )
    return OpResult(
        op_id="es_nes",
        best_genome=selected,
        best_score=final_best_score,
        final_pop=last_pop,
        final_scores=last_scores,
        tlog=tlog,
        op_meta={
            "pop_pairs": pop_pairs,
            "sigma_start": sigma_start,
            "sigma_end": sigma_end,
            "evo_lr": evo_lr,
            "utility_mode": utility_mode,
        },
    )


__all__ = [
    "ES_NES_SPEC",
    "shape_nes_utilities",
    "run_es_nes",
]
