"""Black-box wrapper reusing `experiments.genomic_agent.mac_ns_v9_ga.run_meta4i_v3`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from experiments.evo.io_utils import _json_sanitize
from experiments.evo.ops.base import (
    call_world_eval_batch,
    normalize_bounds,
    normalize_init_center,
    sample_wide_lhs,
    sanitize_checkpoint_gens,
    seed_v9_state_file,
)
from experiments.evo.spec import OpResult, OpSpec
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga


META4I_V3_SPEC = OpSpec(
    op_id="meta4i_v3",
    display_name="Meta4i-V3 (4-Island FP-Div + BLX/DE/Cauchy/OBL)",
    category="island_ga",
    supports_canonicalize=True,
    supports_resume=True,
    default_n_pop=192,
    description=(
        "Black-box adapter around mac_ns_v9_ga.run_meta4i_v3 (4-island heterogeneous GA "
        "with top-half farthest-point diversity, BLX-0.30, DE current-to-pbest/1, Cauchy jumps, and OBL)."
    ),
)


def _row_key(row: torch.Tensor) -> bytes:
    return row.detach().cpu().to(dtype=torch.float32).contiguous().numpy().tobytes()


def run_meta4i_v3_op(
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
    """Run `mac_ns_v9_ga.run_meta4i_v3` cleanly under the black-box `OpResult` contract."""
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
        sc0 = call_world_eval_batch(eval_batch_fn, pop0, None, [6_000 + int(train_seed) * 100], 0)
        best_idx = int(torch.argmax(sc0).item())
        best_x = pop0[best_idx].detach().cpu().to(dtype=torch.float32).clone()
        best_sc = float(sc0[best_idx].item())
        return OpResult(
            op_id="meta4i_v3",
            best_genome=best_x,
            best_score=best_sc,
            final_pop=pop0,
            final_scores=sc0,
            tlog={"ga_version": "meta4i_v3", "optimizer": "ga", "evo_gens": 0, "final_val_dev_score": round(best_sc, 5)},
            op_meta={"ga_version": "meta4i_v3", "n_islands": 1, "n_pop": int(pop0.shape[0])},
        )

    block_slices = tuple(kwargs.pop("block_slices", (slice(0, n_dim),)))
    core_block_indices = tuple(kwargs.pop("core_block_indices", tuple(range(len(block_slices)))))
    whole_block_indices = tuple(kwargs.pop("whole_block_indices", ()))
    user_decode_summary = kwargs.pop("decode_summary_fn", None)
    user_custom_offspring = kwargs.pop("custom_offspring_fn", None)
    build_stream_fn = kwargs.pop("build_stream_fn", lambda g, s, sp, el, dev: None)
    eff_era_len = int(kwargs.pop("era_len", 2400))
    eff_device = torch.device(kwargs.pop("device", "cpu"))
    val_dev_seeds = kwargs.pop("val_dev_seeds", (10000,))

    ms_gens_arg = kwargs.pop("milestone_gens", ())
    ms_cb_arg = kwargs.pop("milestone_cb", None)
    eff_ms_gens = tuple(sorted(sanitize_checkpoint_gens(checkpoint_gens))) if checkpoint_gens is not None else tuple(ms_gens_arg)
    eff_ms_cb = checkpoint_hook if checkpoint_hook is not None else ms_cb_arg

    last_eval_map: dict[bytes, float] = {}
    last_cand_box: list[torch.Tensor | None] = [None, None]
    val_box: list[torch.Tensor | None] = [None, None]
    captured_final_pop: list[torch.Tensor | None] = [None]
    center_injected = [False]

    def _wrapped_eval(cand_x: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        sc = call_world_eval_batch(eval_batch_fn, cand_x, stream, b_seeds, int(gen_idx))
        c_cpu = cand_x.detach().cpu().to(dtype=torch.float32)
        if int(gen_idx) <= int(n_gens):
            last_cand_box[0] = c_cpu.clone()
            last_cand_box[1] = sc.clone()
            for idx in range(int(c_cpu.shape[0])):
                last_eval_map[_row_key(c_cpu[idx])] = float(sc[idx].item())
        else:
            val_box[0] = c_cpu.clone()
            val_box[1] = sc.clone()
        return sc

    def _wrapped_decode(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        captured_final_pop[0] = pop_stack.detach().cpu().to(dtype=torch.float32).clone()
        if user_decode_summary is not None:
            return user_decode_summary(rep_x, pop_stack)
        return {}, ""

    def _wrapped_offspring(valid_isl: list[dict[str, Any]], isl_idx: int, rng: torch.Generator) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        if center_vec is not None and not center_injected[0] and int(isl_idx) == 0:
            out.append(center_vec.clone())
            center_injected[0] = True
        if user_custom_offspring is not None:
            out.extend(user_custom_offspring(valid_isl, isl_idx, rng))
        return out

    custom_fn = _wrapped_offspring if (center_vec is not None or user_custom_offspring is not None) else None

    eff_state_out, tmp_dir = seed_v9_state_file(state_out, resume_from, resume=resume)
    resumed_pop_fallback: torch.Tensor | None = None
    try:
        selected, tlog = v9_ga.run_meta4i_v3(
            arm_tag=str(kwargs.pop("arm_tag", "meta4i_v3")),
            banner_title=str(kwargs.pop("banner_title", "META4I-V3")),
            world_tag=str(kwargs.pop("world_tag", "blackbox")),
            train_seed=int(train_seed),
            evo_gens=int(n_gens),
            n_pop=int(n_pop),
            n_dev=int(kwargs.pop("n_dev", 4)),
            n_islands=int(kwargs.pop("n_islands", 4)),
            migrate_every=int(kwargs.pop("migrate_every", 10)),
            era_len=eff_era_len,
            input_mode=str(kwargs.pop("input_mode", "blackbox")),
            init_low=low,
            init_high=high,
            block_slices=block_slices,
            core_block_indices=core_block_indices,
            whole_block_indices=whole_block_indices,
            force_mix=bool(kwargs.pop("force_mix", False)),
            gene_uniform_prob=float(kwargs.pop("gene_uniform_prob", 0.40)),
            whole_swap_prob=float(kwargs.pop("whole_swap_prob", 0.20)),
            d_idx=kwargs.pop("d_idx", None),
            device=eff_device,
            state_out=eff_state_out,
            log_every=int(kwargs.pop("log_every", 5)),
            milestone_gens=eff_ms_gens,
            milestone_cb=eff_ms_cb,
            val_dev_seeds=val_dev_seeds,
            dynamic_dev_seeds_fn=kwargs.pop(
                "dynamic_dev_seeds_fn",
                lambda ts, g, nd: [1_000 + int(ts) * 100 + int(g) * 10 + i for i in range(int(nd))],
            ),
            eval_batch_fn=_wrapped_eval,
            decode_summary_fn=_wrapped_decode,
            guard_fn=kwargs.pop("guard_fn", None),
            canonicalize_fn=canonicalize_fn,
            custom_offspring_fn=custom_fn,
            build_stream_fn=build_stream_fn,
            resume_meta=kwargs.pop("resume_meta", None),
        )
        if (
            captured_final_pop[0] is None
            and last_cand_box[0] is None
            and eff_state_out is not None
            and eff_state_out.is_file()
        ):
            try:
                st_c = torch.load(eff_state_out, map_location="cpu", weights_only=False)
                if isinstance(st_c, dict):
                    if isinstance(st_c.get("islands"), list):
                        all_pop = [
                            e
                            for isl in st_c["islands"]
                            if isinstance(isl, list)
                            for e in isl
                            if isinstance(e, dict) and "x" in e
                        ]
                        if all_pop:
                            all_pop.sort(
                                key=lambda e: (1 if int(e.get("age", 0)) >= 1 else 0, float(e.get("ema", -1e9))),
                                reverse=True,
                            )
                            resumed_pop_fallback = torch.stack(
                                [torch.as_tensor(e["x"], dtype=torch.float32).detach().cpu().reshape(n_dim) for e in all_pop],
                                dim=0,
                            )
                    elif isinstance(st_c.get("pop"), torch.Tensor):
                        resumed_pop_fallback = st_c["pop"].detach().cpu().to(dtype=torch.float32).reshape(-1, n_dim)
            except Exception:
                resumed_pop_fallback = None
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    selected_cpu = selected.detach().cpu().to(dtype=torch.float32).reshape(n_dim)
    val_cands, val_scores = val_box
    if val_cands is not None and val_scores is not None and int(val_scores.numel()) > 0:
        win_idx = int(torch.argmax(val_scores).item())
        best_score = float(val_scores[win_idx].item())
    else:
        val_stream = (
            build_stream_fn(-1, [int(s) for s in val_dev_seeds], "dev", eff_era_len, eff_device)
            if build_stream_fn is not None
            else None
        )
        best_score = float(
            call_world_eval_batch(
                eval_batch_fn,
                selected_cpu[None, :],
                val_stream,
                [8_000 + int(train_seed) * 100 + r * 101 for r in range(8)],
                int(n_gens) + 1,
            )[0].item()
        )

    final_pop = captured_final_pop[0]
    if final_pop is None:
        if last_cand_box[0] is not None:
            final_pop = last_cand_box[0][: max(1, int(tlog.get("n_pop", n_pop)))]
        elif resumed_pop_fallback is not None:
            final_pop = resumed_pop_fallback
        else:
            final_pop = selected_cpu[None, :]

    missing_idx: list[int] = []
    final_scores_list: list[float] = [0.0] * int(final_pop.shape[0])
    for i in range(int(final_pop.shape[0])):
        k = _row_key(final_pop[i])
        if k in last_eval_map:
            final_scores_list[i] = last_eval_map[k]
        else:
            missing_idx.append(i)
    if missing_idx:
        miss_sc = call_world_eval_batch(
            eval_batch_fn,
            final_pop[missing_idx],
            None,
            [6_000 + int(train_seed) * 100 + int(n_gens) * 17],
            int(n_gens),
        )
        for pos, sc_val in zip(missing_idx, miss_sc.tolist()):
            final_scores_list[pos] = float(sc_val)
    final_scores = torch.tensor(final_scores_list, dtype=torch.float32)

    clean_tlog = _json_sanitize(tlog)
    return OpResult(
        op_id="meta4i_v3",
        best_genome=selected_cpu,
        best_score=best_score,
        final_pop=final_pop,
        final_scores=final_scores,
        tlog=clean_tlog,
        op_meta={
            "ga_version": "meta4i_v3",
            "n_islands": clean_tlog.get("n_islands"),
            "n_pop": clean_tlog.get("n_pop"),
            "n_val_candidates": clean_tlog.get("n_val_candidates"),
        },
    )


run_meta4i_v3 = v9_ga.run_meta4i_v3

__all__ = [
    "META4I_V3_SPEC",
    "run_meta4i_v3",
    "run_meta4i_v3_op",
]
