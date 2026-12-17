"""Black-box wrapper reusing `experiments.genomic_agent.mac_ns_v9_ga.run_textbook_ga`."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable, Sequence

import torch

from experiments.evo.io_utils import _json_sanitize
from experiments.evo.ops.base import (
    eval_blackbox_batch,
    normalize_bounds,
    normalize_init_center,
    sample_wide_lhs,
    sanitize_checkpoint_gens,
    seed_v9_state_file,
)
from experiments.evo.spec import OpResult, OpSpec
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga


_V9_STREAM_PATCH_LOCK = threading.Lock()

TEXTBOOK_GA_SPEC = OpSpec(
    op_id="textbook_ga",
    display_name="Textbook GA (Elitism + k-Tournament + SBX + Gaussian)",
    category="generational_ga",
    supports_canonicalize=True,
    supports_resume=True,
    default_n_pop=192,
    description=(
        "Black-box adapter around mac_ns_v9_ga.run_textbook_ga (standard generational GA "
        "with elitism, k-tournament selection, SBX crossover, and fixed Gaussian mutation)."
    ),
)


def _row_key(row: torch.Tensor) -> bytes:
    return row.detach().cpu().to(dtype=torch.float32).contiguous().numpy().tobytes()


def run_textbook_ga_op(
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
    """Run `mac_ns_v9_ga.run_textbook_ga` cleanly under the black-box `OpResult` contract."""
    low, high = normalize_bounds(init_low, init_high)
    n_dim = int(low.numel())
    center_vec = normalize_init_center(init_center, n_dim)
    kwargs = dict(op_kwargs)
    resume = bool(kwargs.pop("resume", True))

    if int(n_gens) <= 0:
        rng = torch.Generator(device="cpu").manual_seed(41_000 + int(train_seed) * 131 + 17)
        pop0 = sample_wide_lhs(max(1, int(n_pop)), low, high, rng=rng)
        if center_vec is not None:
            pop0[0].copy_(center_vec)
        if canonicalize_fn is not None:
            pop0 = torch.stack([canonicalize_fn(pop0[i]) for i in range(int(pop0.shape[0]))], dim=0)
        sc0 = eval_blackbox_batch(eval_batch_fn, pop0, 0)
        best_idx = int(torch.argmax(sc0).item())
        best_x = pop0[best_idx].detach().cpu().to(dtype=torch.float32).clone()
        best_sc = float(sc0[best_idx].item())
        return OpResult(
            op_id="textbook_ga",
            best_genome=best_x,
            best_score=best_sc,
            final_pop=pop0,
            final_scores=sc0,
            tlog={"ga_version": "textbook_ga_v1", "optimizer": "ga", "evo_gens": 0, "final_val_dev_score": round(best_sc, 5)},
            op_meta={"ga_version": "textbook_ga_v1", "n_pop": int(pop0.shape[0])},
        )

    block_slices = tuple(kwargs.pop("block_slices", ()))
    whole_block_indices = tuple(kwargs.pop("whole_block_indices", ()))
    user_decode_summary = kwargs.pop("decode_summary_fn", None)
    user_custom_offspring = kwargs.pop("custom_offspring_fn", None)
    build_stream_fn = kwargs.pop("build_stream_fn", None)
    use_v9_stream = bool(kwargs.pop("use_v9_stream", False))
    eff_era_len = int(kwargs.pop("era_len", 2400))
    eff_device = torch.device(kwargs.pop("device", "cpu"))

    ckpt_set = sanitize_checkpoint_gens(checkpoint_gens)
    ckpt_fired: set[int] = set()
    last_eval_map: dict[bytes, float] = {}
    last_pop_box: list[torch.Tensor | None] = [None, None]
    val_box: list[torch.Tensor | None] = [None, None]
    captured_final_pop: list[torch.Tensor | None] = [None]
    center_injected = [False]

    def _wrapped_eval(cand_x: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        _ = (stream, b_seeds)
        sc = eval_blackbox_batch(eval_batch_fn, cand_x, int(gen_idx))
        c_cpu = cand_x.detach().cpu().to(dtype=torch.float32)
        if int(gen_idx) <= int(n_gens):
            last_pop_box[0] = c_cpu.clone()
            last_pop_box[1] = sc.clone()
            for idx in range(int(c_cpu.shape[0])):
                last_eval_map[_row_key(c_cpu[idx])] = float(sc[idx].item())
            if checkpoint_hook is not None and int(gen_idx) in ckpt_set and int(gen_idx) not in ckpt_fired:
                ckpt_fired.add(int(gen_idx))
                b_i = int(torch.argmax(sc).item())
                checkpoint_hook(
                    int(gen_idx),
                    c_cpu[b_i].clone(),
                    {
                        "gen": int(gen_idx),
                        "ga_version": "textbook_ga_v1",
                        "best_cur": round(float(sc[b_i].item()), 5),
                        "mean_score": round(float(sc.mean().item()), 5),
                    },
                )
        else:
            val_box[0] = c_cpu.clone()
            val_box[1] = sc.clone()
        return sc

    def _wrapped_decode(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        captured_final_pop[0] = pop_stack.detach().cpu().to(dtype=torch.float32).clone()
        if user_decode_summary is not None:
            return user_decode_summary(rep_x, pop_stack)
        return {}, ""

    def _wrapped_offspring(ranked_dicts: list[dict[str, Any]], isl_idx: int, rng: torch.Generator) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        if center_vec is not None and not center_injected[0]:
            out.append(center_vec.clone())
            center_injected[0] = True
        if user_custom_offspring is not None:
            out.extend(user_custom_offspring(ranked_dicts, isl_idx, rng))
        return out

    custom_fn = _wrapped_offspring if (center_vec is not None or user_custom_offspring is not None) else None

    eff_state_out, tmp_dir = seed_v9_state_file(state_out, resume_from, resume=resume)
    try:
        call_kwargs = dict(
            arm_tag=str(kwargs.pop("arm_tag", "textbook_ga")),
            banner_title=str(kwargs.pop("banner_title", "TEXTBOOK-GA")),
            world_tag=str(kwargs.pop("world_tag", "blackbox")),
            train_seed=int(train_seed),
            evo_gens=int(n_gens),
            n_pop=int(n_pop),
            n_dev=int(kwargs.pop("n_dev", 4)),
            era_len=eff_era_len,
            input_mode=str(kwargs.pop("input_mode", "blackbox")),
            init_low=low,
            init_high=high,
            block_slices=block_slices,
            whole_block_indices=whole_block_indices,
            force_mix=bool(kwargs.pop("force_mix", False)),
            elite_frac=float(kwargs.pop("elite_frac", 0.05)),
            tournament_k=int(kwargs.pop("tournament_k", 3)),
            p_cross=float(kwargs.pop("p_cross", 0.85)),
            eta_c=float(kwargs.pop("eta_c", 5.0)),
            p_mut=kwargs.pop("p_mut", None),
            mut_sigma=float(kwargs.pop("mut_sigma", 0.15)),
            device=eff_device,
            state_out=eff_state_out,
            log_every=int(kwargs.pop("log_every", 5)),
            val_dev_seeds=kwargs.pop("val_dev_seeds", (10000,)),
            dynamic_dev_seeds_fn=kwargs.pop(
                "dynamic_dev_seeds_fn",
                lambda ts, g, nd: [1_000 + int(ts) * 100 + int(g) * 10 + i for i in range(int(nd))],
            ),
            eval_batch_fn=_wrapped_eval,
            decode_summary_fn=_wrapped_decode,
            guard_fn=kwargs.pop("guard_fn", None),
            canonicalize_fn=canonicalize_fn,
            custom_offspring_fn=custom_fn,
            resume_meta=kwargs.pop("resume_meta", None),
        )
        if use_v9_stream and build_stream_fn is None:
            selected, tlog = v9_ga.run_textbook_ga(**call_kwargs)
        else:
            with _V9_STREAM_PATCH_LOCK:
                orig_build_stream = v9_ga.build_v9_stream

                def _patched_stream(w_tag: str, w_seeds: Any, *, split: str = "dev", reward_offset: float = 0.0, era_len: int | None = None, device: torch.device = eff_device) -> Any:
                    _ = (w_tag, reward_offset)
                    if build_stream_fn is not None:
                        return build_stream_fn(-1, [int(s) for s in w_seeds], str(split), int(era_len or eff_era_len), device)
                    return None

                v9_ga.build_v9_stream = _patched_stream  # type: ignore[assignment]
                try:
                    selected, tlog = v9_ga.run_textbook_ga(**call_kwargs)
                finally:
                    v9_ga.build_v9_stream = orig_build_stream
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    selected_cpu = selected.detach().cpu().to(dtype=torch.float32).reshape(n_dim)
    val_cands, val_scores = val_box
    if val_cands is not None and val_scores is not None and int(val_scores.numel()) > 0:
        win_idx = int(torch.argmax(val_scores).item())
        best_score = float(val_scores[win_idx].item())
    else:
        best_score = float(eval_blackbox_batch(eval_batch_fn, selected_cpu[None, :], int(n_gens) + 1)[0].item())

    final_pop = captured_final_pop[0] if captured_final_pop[0] is not None else (
        last_pop_box[0] if last_pop_box[0] is not None else selected_cpu[None, :]
    )
    missing_idx: list[int] = []
    final_scores_list: list[float] = [0.0] * int(final_pop.shape[0])
    for i in range(int(final_pop.shape[0])):
        k = _row_key(final_pop[i])
        if k in last_eval_map:
            final_scores_list[i] = last_eval_map[k]
        else:
            missing_idx.append(i)
    if missing_idx:
        miss_sc = eval_blackbox_batch(eval_batch_fn, final_pop[missing_idx], int(n_gens))
        for pos, sc_val in zip(missing_idx, miss_sc.tolist()):
            final_scores_list[pos] = float(sc_val)
    final_scores = torch.tensor(final_scores_list, dtype=torch.float32)

    clean_tlog = _json_sanitize(tlog)
    return OpResult(
        op_id="textbook_ga",
        best_genome=selected_cpu,
        best_score=best_score,
        final_pop=final_pop,
        final_scores=final_scores,
        tlog=clean_tlog,
        op_meta={
            "ga_version": "textbook_ga_v1",
            "n_pop": clean_tlog.get("n_pop"),
            "n_val_candidates": clean_tlog.get("n_val_candidates"),
        },
    )


run_textbook_ga = v9_ga.run_textbook_ga

__all__ = [
    "TEXTBOOK_GA_SPEC",
    "run_textbook_ga",
    "run_textbook_ga_op",
]
