"""Read-only thin `BrainEntry` adapters for legacy `experiments.genomic_agent` brains.

STRICT CONTRACT:
- Never modifies any file under `experiments/genomic_agent/`.
- Exposes `mac_ns_v10a`, `mac_ns_v8`, `laminar_fluid_18d`, `readout_free`, and
  `minimal_compact` under unified `BrainSpec` + `BrainEntry` interfaces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from experiments.evo.brains.base import (
    BrainEntry,
    make_cached_pulse_op_eval,
    resolve_device_or_auto,
    resolve_pulse_stream_and_mask,
    run_brain_blackbox_op,
)
from experiments.evo.io_utils import _call_with_supported_kwargs
from experiments.evo.spec import BrainSpec
from experiments.genomic_agent import (
    highres_fluid_genetics as hfg,
    mac_ns_v10a_puzzle as v10a,
    mac_ns_v8_credit as v8,
    mac_ns_v9_ga as v9_ga,
    minimal_ablation_study as mas,
    minimal_compact_study as mcs,
    readout_free_probe as rfp,
)


def _symmetric_bounds_around(center: torch.Tensor, half_width: float) -> tuple[torch.Tensor, torch.Tensor]:
    c = center.detach().to(device="cpu", dtype=torch.float32).reshape(-1).clone()
    hw = float(half_width)
    return (c - hw).contiguous(), (c + hw).contiguous()


def _world_tag_from_arg(world: Any, world_tag: str | None, default_tag: str) -> str:
    if world_tag is not None and str(world_tag).strip():
        return str(world_tag).strip()
    if isinstance(world, str) and world.strip():
        return world.strip()
    if world is not None:
        if hasattr(world, "world_tag"):
            return str(world.world_tag)
        if hasattr(world, "world_id"):
            return str(world.world_id)
        if hasattr(world, "spec") and hasattr(world.spec, "world_id"):
            return str(world.spec.world_id)
    return default_tag


# ---------------------------------------------------------------------------
# 1) mac_ns_v10a (`experiments/genomic_agent/mac_ns_v10a_puzzle.py`)
# ---------------------------------------------------------------------------

MAC_NS_V10A_SPEC = BrainSpec(
    brain_id="mac_ns_v10a",
    display_name="MAC-NS V10-A (416D Puzzle)",
    family="mac_ns",
    version_tag="v10a",
    genome_dim=int(v10a.V10A_DIM),
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=("ep3_a4", "mirror_a4", "mirror_s_long"),
    supports_bodies=("discrete",),
    supports_canonicalize=True,
    description="416D developmental nuclei + MAC puzzle wiring brain (V10-A, read-only legacy adapter).",
)


def _v10a_make_bounds(**_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = v10a.make_wide_v10a_bounds()
    return lo.detach().to(device="cpu", dtype=torch.float32), hi.detach().to(device="cpu", dtype=torch.float32)


def _v10a_init_genome(**_: Any) -> torch.Tensor:
    g_v9 = v10a.v9.make_v9_init_center()
    g0 = v10a.make_v10a_v9_degenerate_genome(g_v9)
    return v10a.canonicalize_nuclei_by_x(g0).detach().to(device="cpu", dtype=torch.float32)


def _v10a_make_zero_degenerate(base_g: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
    if base_g is not None and int(base_g.numel()) == int(v10a.v9.V9_DIM if hasattr(v10a.v9, "V9_DIM") else 51):
        g_v9 = base_g
    else:
        g_v9 = v10a.v9.make_v9_init_center()
    return v10a.make_v10a_v9_degenerate_genome(g_v9).detach().to(device="cpu", dtype=torch.float32)


def _v10a_decode_genome(raw_g: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    return v10a.decode_v10a_genome(raw_g.detach().to(device="cpu", dtype=torch.float32))


def _v10a_develop_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    out_flow_arm: str | None = None,
    gpu_profile: str = "auto",
    zero_birth_mu: bool = False,
    euclid_topo: bool = False,
    return_wb_cache: bool = False,
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    g_bat = genomes.to(device=dev, dtype=torch.float32)
    if g_bat.ndim == 1:
        g_bat = g_bat.unsqueeze(0)
    b_seeds = [int(birth_seeds)] if isinstance(birth_seeds, int) else [int(s) for s in birth_seeds]
    eff_arm = str(out_flow_arm or arm or "a")
    sb, pb = v10a.init_mac_v10a_batch(
        raw_genomes=g_bat,
        birth_seeds=b_seeds,
        out_flow_arm=eff_arm,
        gpu_profile=str(gpu_profile),
        zero_birth_mu=bool(zero_birth_mu),
        euclid_topo=bool(euclid_topo),
        return_wb_cache=bool(return_wb_cache),
        device=dev,
    )
    return {"state_bufs": sb, "param_bufs": pb}


def _v10a_eval_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    world_tag: str | None = None,
    score_mask: torch.Tensor | None = None,
    arm: str | None = None,
    out_flow_arm: str | None = None,
    chunk_trials: int = 0,
    max_d_ticks: int = 256,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = resolve_device_or_auto(device)
    wt = _world_tag_from_arg(world, world_tag, "ep3_a4")
    st, sm = resolve_pulse_stream_and_mask(
        stream_dev=stream_dev,
        world=world,
        score_mask=score_mask,
        build_stream_fn=lambda w_tag, seeds, **kw: v9_ga.build_v9_stream(
            w_tag, seeds, split=str(kw.get("split", "dev")), device=dev
        ),
        world_tag=wt,
        device=dev,
    )
    return v10a.eval_v10a_candidates(
        cand_vecs=cand_vecs,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        stream_dev=st,
        score_mask=sm,
        out_flow_arm=str(out_flow_arm or arm or "a"),
        chunk_trials=int(chunk_trials),
        max_d_ticks=int(max_d_ticks),
        input_mode=str(input_mode),
        gpu_profile=str(gpu_profile),
        device=dev,
    )


def _v10a_evaluate_full(
    *,
    genome: torch.Tensor,
    stream: Any = None,
    world: Any = None,
    world_tag: str = "ep3_a4",
    arm: str | None = None,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    st = stream
    if st is None:
        wt = _world_tag_from_arg(world, world_tag, "ep3_a4")
        st = v9_ga.build_v9_stream(wt, list(range(5201, 5205)), split="eval", device=dev)
    return _call_with_supported_kwargs(
        v10a.eval_v10a_on_stream,
        genome=genome,
        stream=st,
        out_flow_arm=str(kwargs.pop("out_flow_arm", arm or "a")),
        device=dev,
        **kwargs,
    )


def _v10a_train_arm(
    *,
    arm: str = "a",
    world_tag: str = "ep3_a4",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = 120,
    n_pop: int = 192,
    n_dev: int = 4,
    chunk_trials: int = 0,
    max_d_ticks: int = 256,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    log_every: int = 5,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    eff_world = str(world_id or world_tag)
    dev = torch.device(device)
    if op_id is None or str(op_id).strip() in ("", "meta4i_v3"):
        return _call_with_supported_kwargs(
            v10a.train_v10a_ga,
            out_flow_arm=str(arm),
            world_tag=eff_world,
            train_seed=int(train_seed),
            evo_gens=int(evo_gens),
            n_pop=int(n_pop),
            n_dev=int(n_dev),
            chunk_trials=int(chunk_trials),
            max_d_ticks=int(max_d_ticks),
            input_mode=str(input_mode),
            gpu_profile=str(gpu_profile),
            device=dev,
            state_out=Path(state_out) if state_out is not None else None,
            log_every=int(log_every),
        )
    low, high = _v10a_make_bounds()
    eval_op = make_cached_pulse_op_eval(
        world_tag=eff_world,
        n_dev=int(n_dev),
        era_len=1200,
        build_stream_fn=lambda wt, seeds, **kw: v9_ga.build_v9_stream(wt, seeds, split="dev", device=dev),
        stream_kwargs={},
        eval_fn=lambda cand_x, st, sm, b_seeds: v10a.eval_v10a_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sm,
            out_flow_arm=str(arm),
            chunk_trials=int(chunk_trials),
            max_d_ticks=int(max_d_ticks),
            input_mode=str(input_mode),
            gpu_profile=str(gpu_profile),
            device=dev,
        ),
        device=dev,
    )
    return run_brain_blackbox_op(
        op_id=str(op_id),
        init_low=low,
        init_high=high,
        eval_batch_fn=eval_op,
        n_pop=int(n_pop),
        evo_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=v10a.canonicalize_nuclei_by_x,
        init_center=_v10a_init_genome(),
        state_out=state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


MAC_NS_V10A_ENTRY = BrainEntry(
    spec=MAC_NS_V10A_SPEC,
    make_bounds=_v10a_make_bounds,
    init_genome=_v10a_init_genome,
    decode_genome=_v10a_decode_genome,
    develop_batch=_v10a_develop_batch,
    eval_candidates=_v10a_eval_candidates,
    evaluate_full=_v10a_evaluate_full,
    canonicalize_fn=v10a.canonicalize_nuclei_by_x,
    train_arm=_v10a_train_arm,
    make_zero_degenerate_genome=_v10a_make_zero_degenerate,
    arm_specs={"a": "a", "b": "b"},
    default_arm="a",
    extra={"source_module": "experiments.genomic_agent.mac_ns_v10a_puzzle"},
)


# ---------------------------------------------------------------------------
# 2) mac_ns_v8 (`experiments/genomic_agent/mac_ns_v8_credit.py`)
# ---------------------------------------------------------------------------

MAC_NS_V8_ARMS: dict[str, int] = dict(v8.V8_ARM_DIMS)

MAC_NS_V8_SPEC = BrainSpec(
    brain_id="mac_ns_v8",
    display_name="MAC-NS V8 (54D/56D Credit)",
    family="mac_ns",
    version_tag="v8",
    genome_dim=int(MAC_NS_V8_ARMS["b"]),
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=tuple(v8.ALL_V8_WORLDS),
    supports_bodies=("discrete",),
    supports_canonicalize=False,
    description="54D/56D MAC-NS credit-assignment fluid brain (arms a/b/c, read-only legacy adapter).",
)


def _v8_resolve_arm(arm: str | None) -> str:
    a = "b" if arm is None or not str(arm).strip() else str(arm).strip().lower()
    if a not in MAC_NS_V8_ARMS:
        raise KeyError(f"Unknown mac_ns_v8 arm {a!r}, expected one of {tuple(MAC_NS_V8_ARMS.keys())}")
    return a


def _v8_make_bounds(*, arm: str | None = None, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = v9_ga.make_wide_v8_bounds(_v8_resolve_arm(arm))
    return lo.detach().to(device="cpu", dtype=torch.float32), hi.detach().to(device="cpu", dtype=torch.float32)


def _v8_init_genome(*, arm: str | None = None, **_: Any) -> torch.Tensor:
    return v8.make_v8_init_center(_v8_resolve_arm(arm)).detach().to(device="cpu", dtype=torch.float32)


def _v8_decode_genome(raw_g: torch.Tensor, *, arm: str | None = None, **_: Any) -> dict[str, torch.Tensor]:
    return v8.decode_v8_genome(raw_g.detach().to(device="cpu", dtype=torch.float32), arm=_v8_resolve_arm(arm))


def _v8_develop_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    r_bar_init: float = 0.0,
    port_dim: int = 16,
    action_dim: int = 4,
    need_fluid_out: bool = True,
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    g_bat = genomes.to(device=dev, dtype=torch.float32)
    if g_bat.ndim == 1:
        g_bat = g_bat.unsqueeze(0)
    b_seeds = [int(birth_seeds)] if isinstance(birth_seeds, int) else [int(s) for s in birth_seeds]
    sb, pb = v8.init_mac_v8_batch(
        raw_genomes=g_bat,
        birth_seeds=b_seeds,
        arm=_v8_resolve_arm(arm),
        r_bar_init=float(r_bar_init),
        port_dim=int(port_dim),
        action_dim=int(action_dim),
        device=dev,
        need_fluid_out=bool(need_fluid_out),
    )
    return {"state_bufs": sb, "param_bufs": pb}


def _v8_eval_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    world_tag: str | None = None,
    score_mask: torch.Tensor | None = None,
    gumbel_unit: torch.Tensor | None = None,
    arm: str | None = None,
    chunk_trials: int = 0,
    max_d_ticks: int = 64,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    gumbel_seed: int = 1234,
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = resolve_device_or_auto(device)
    eff_arm = _v8_resolve_arm(arm)
    wt = _world_tag_from_arg(world, world_tag, "ep3_a4")
    st, sm = resolve_pulse_stream_and_mask(
        stream_dev=stream_dev,
        world=world,
        score_mask=score_mask,
        build_stream_fn=lambda w_tag, seeds, **kw: v9_ga.build_v9_stream(
            w_tag, seeds, split=str(kw.get("split", "dev")), device=dev
        ),
        world_tag=wt,
        device=dev,
    )
    gu = gumbel_unit
    if gu is None:
        gu = v8.sample_gumbel_stream(int(st.total_ticks), int(st.b_unit), 4, seed=int(gumbel_seed), device=dev)
    return v8.eval_v8_candidates(
        cand_vecs=cand_vecs,
        arm=eff_arm,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        stream_dev=st,
        score_mask=sm,
        gumbel_unit=gu,
        chunk_trials=int(chunk_trials),
        max_d_ticks=int(max_d_ticks),
        input_mode=str(input_mode),
        gpu_profile=str(gpu_profile),
        device=dev,
    )


def _v8_evaluate_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    stream: Any = None,
    world: Any = None,
    world_tag: str = "ep3_a4",
    train_seed: int = 0,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    st = stream
    if st is None:
        wt = _world_tag_from_arg(world, world_tag, "ep3_a4")
        st = v9_ga.build_v9_stream(wt, list(range(5201, 5205)), split="eval", device=dev)
    summary, rows, scores_t = _call_with_supported_kwargs(
        v8.eval_v8_on_stream,
        genome=genome,
        arm=_v8_resolve_arm(arm),
        stream=st,
        train_seed=int(train_seed),
        device=dev,
        **kwargs,
    )
    return {"summary": summary, "rows": rows, "scores": scores_t}


def _v8_train_arm(
    *,
    arm: str = "b",
    world_tag: str = "ep3_a4",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = 160,
    n_pop: int = 192,
    n_dev: int = 4,
    chunk_trials: int = 0,
    max_d_ticks: int = 64,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    log_every: int = 5,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    eff_arm = _v8_resolve_arm(arm)
    eff_world = str(world_id or world_tag)
    dev = torch.device(device)
    if op_id is None or str(op_id).strip() in ("", "meta4i_v3"):
        return _call_with_supported_kwargs(
            v8.train_v8_ga,
            arm=eff_arm,
            world_tag=eff_world,
            train_seed=int(train_seed),
            evo_gens=int(evo_gens),
            n_pop=int(n_pop),
            n_dev=int(n_dev),
            chunk_trials=int(chunk_trials),
            max_d_ticks=int(max_d_ticks),
            input_mode=str(input_mode),
            gpu_profile=str(gpu_profile),
            device=dev,
            state_out=Path(state_out) if state_out is not None else None,
            log_every=int(log_every),
        )
    low, high = _v8_make_bounds(arm=eff_arm)
    eval_op = make_cached_pulse_op_eval(
        world_tag=eff_world,
        n_dev=int(n_dev),
        era_len=1200,
        build_stream_fn=lambda wt, seeds, **kw: v9_ga.build_v9_stream(wt, seeds, split="dev", device=dev),
        stream_kwargs={},
        eval_fn=lambda cand_x, st, sm, b_seeds: _v8_eval_candidates(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sm,
            arm=eff_arm,
            chunk_trials=int(chunk_trials),
            max_d_ticks=int(max_d_ticks),
            input_mode=str(input_mode),
            gpu_profile=str(gpu_profile),
            device=dev,
        ),
        device=dev,
    )
    return run_brain_blackbox_op(
        op_id=str(op_id),
        init_low=low,
        init_high=high,
        eval_batch_fn=eval_op,
        n_pop=int(n_pop),
        evo_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=None,
        init_center=_v8_init_genome(arm=eff_arm),
        state_out=state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


MAC_NS_V8_ENTRY = BrainEntry(
    spec=MAC_NS_V8_SPEC,
    make_bounds=_v8_make_bounds,
    init_genome=_v8_init_genome,
    decode_genome=_v8_decode_genome,
    develop_batch=_v8_develop_batch,
    eval_candidates=_v8_eval_candidates,
    evaluate_full=_v8_evaluate_full,
    canonicalize_fn=None,
    train_arm=_v8_train_arm,
    make_zero_degenerate_genome=None,
    arm_specs=MAC_NS_V8_ARMS,
    default_arm="b",
    extra={
        "source_module": "experiments.genomic_agent.mac_ns_v8_credit",
        "genome_dim_by_arm": MAC_NS_V8_ARMS,
    },
)


# ---------------------------------------------------------------------------
# 3) laminar_fluid_18d (`experiments/genomic_agent/highres_fluid_genetics.py`)
# ---------------------------------------------------------------------------

LAMINAR_FLUID_18D_SPEC = BrainSpec(
    brain_id="laminar_fluid_18d",
    display_name="Laminar Fluid 18D (Decoupled 3D)",
    family="laminar_fluid",
    version_tag="fluid_18d",
    genome_dim=int(hfg.GENOME_DIM),
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=tuple(hfg.WORLD_TAGS),
    supports_bodies=("discrete",),
    supports_canonicalize=False,
    description="18D decoupled 3D laminar fluid cortex genome (read-only adapter for highres_fluid_genetics.py).",
)


def _hfg_init_genome(**_: Any) -> torch.Tensor:
    return hfg.make_decoupled_3d_init_center().detach().to(device="cpu", dtype=torch.float32)


def _hfg_make_bounds(*, half_width: float = 3.5, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return _symmetric_bounds_around(_hfg_init_genome(), half_width=float(half_width))


def _hfg_decode_genome(raw_g: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    return hfg.decode_decoupled_3d_genome(raw_g.detach().to(device="cpu", dtype=torch.float32))


def _hfg_develop_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    port_dim: int = 16,
    n_mid: int = int(hfg.DEFAULT_N_MID),
    action_dim: int = 4,
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    g_bat = genomes.to(device=dev, dtype=torch.float32)
    if g_bat.ndim == 1:
        g_bat = g_bat.unsqueeze(0)
    b_seeds = [int(birth_seeds)] if isinstance(birth_seeds, int) else [int(s) for s in birth_seeds]
    sb, pb = hfg.init_decoupled_3d_batch(
        raw_genomes=g_bat,
        birth_seeds=b_seeds,
        port_dim=int(port_dim),
        n_mid=int(n_mid),
        action_dim=int(action_dim),
        device=dev,
    )
    return {"state_bufs": sb, "param_bufs": pb}


def _hfg_eval_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    world_tag: str | None = None,
    n_mid: int = int(hfg.DEFAULT_N_MID),
    chunk_trials: int = int(hfg.DEFAULT_CHUNK_TRIALS),
    max_d_ticks: int = int(hfg.DEFAULT_MAX_D_TICKS),
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = resolve_device_or_auto(device)
    st = stream_dev
    if st is None:
        if world is not None and hasattr(world, "obs_unit") and hasattr(world, "target_unit"):
            st = world
        else:
            wt = _world_tag_from_arg(world, world_tag, "mirror_b4")
            st = hfg.build_dynamic_dev_stream(wt, list(hfg.DEV_WORLD_SEEDS[:4]), split="dev", device=dev)
    return hfg._eval_candidates_with_guard(
        cand_vecs=cand_vecs,
        birth_seeds_reps=list(birth_seeds_reps or [101, 202]),
        stream_dev=st,
        n_mid=int(n_mid),
        chunk_trials=int(chunk_trials),
        max_d_ticks=int(max_d_ticks),
        device=dev,
    )


def _hfg_evaluate_full(
    *,
    genome: torch.Tensor,
    world_tag: str = "mirror_b4",
    train_seed: int = 0,
    n_mid: int = int(hfg.DEFAULT_N_MID),
    chunk_trials: int = int(hfg.DEFAULT_CHUNK_TRIALS),
    n_reps: int = 4,
    registry: Any = None,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    reg = registry if registry is not None else hfg._RFStreamRegistry(n_eval=len(hfg.EVAL_WORLD_SEEDS), device=dev)
    rows, scores_t, diag = _call_with_supported_kwargs(
        hfg._evaluate_genome_on_eval,
        world_tag=str(world_tag),
        genome=genome,
        train_seed=int(train_seed),
        n_mid=int(n_mid),
        chunk_trials=int(chunk_trials),
        n_reps=int(n_reps),
        registry=reg,
        device=dev,
        **kwargs,
    )
    return {"rows": rows, "scores": scores_t, "diagnostics": diag}


def _hfg_train_arm(
    *,
    arm: str = "laminar_fluid_18d",
    world_tag: str = "mirror_b4",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = 80,
    n_pop: int = 64,
    n_dev: int = 4,
    n_mid: int = int(hfg.DEFAULT_N_MID),
    chunk_trials: int = int(hfg.DEFAULT_CHUNK_TRIALS),
    max_d_ticks: int = int(hfg.DEFAULT_MAX_D_TICKS),
    device: torch.device | str = "cuda",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    _ = arm
    eff_world = str(world_id or world_tag)
    eff_op = str(op_id) if op_id and str(op_id).strip() else "shade_speciated"
    dev = torch.device(device)
    low, high = _hfg_make_bounds()

    def _eval_op(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        g = int(gen_idx)
        w_seeds = [int(hfg.DEV_WORLD_SEEDS[(g * 3 + i) % len(hfg.DEV_WORLD_SEEDS)]) for i in range(max(1, int(n_dev)))]
        st = hfg.build_dynamic_dev_stream(eff_world, w_seeds, split="dev", device=dev)
        b_seeds = [int(2000 + g * 13 + r) for r in range(2)]
        return hfg._eval_candidates_with_guard(
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            n_mid=int(n_mid),
            chunk_trials=int(chunk_trials),
            max_d_ticks=int(max_d_ticks),
            device=dev,
        )

    return run_brain_blackbox_op(
        op_id=eff_op,
        init_low=low,
        init_high=high,
        eval_batch_fn=_eval_op,
        n_pop=int(n_pop),
        evo_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=None,
        init_center=_hfg_init_genome(),
        state_out=state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


LAMINAR_FLUID_18D_ENTRY = BrainEntry(
    spec=LAMINAR_FLUID_18D_SPEC,
    make_bounds=_hfg_make_bounds,
    init_genome=_hfg_init_genome,
    decode_genome=_hfg_decode_genome,
    develop_batch=_hfg_develop_batch,
    eval_candidates=_hfg_eval_candidates,
    evaluate_full=_hfg_evaluate_full,
    canonicalize_fn=None,
    train_arm=_hfg_train_arm,
    make_zero_degenerate_genome=None,
    arm_specs={"laminar_fluid_18d": hfg.GENOME_DIM},
    default_arm="laminar_fluid_18d",
    extra={"source_module": "experiments.genomic_agent.highres_fluid_genetics"},
)


# ---------------------------------------------------------------------------
# 4) readout_free (`experiments/genomic_agent/readout_free_probe.py`)
# ---------------------------------------------------------------------------

READOUT_FREE_ARMS: dict[str, rfp.RFArmSpec] = {sp.name: sp for sp in rfp.ARMS}

READOUT_FREE_SPEC = BrainSpec(
    brain_id="readout_free",
    display_name="Readout-Free Fluid Probe (9-44D)",
    family="laminar_fluid",
    version_tag="rf_probe",
    genome_dim=int(READOUT_FREE_ARMS["RF_Blueprint_NP"].dim),
    world_kind="pulse",
    n_sens_ports=16,
    n_out_ports=4,
    expects_external_r_env=True,
    supported_worlds=tuple(rfp.WORLD_TAGS),
    supports_bodies=("discrete",),
    supports_canonicalize=False,
    description="Readout-free neural-plasticity fluid cortex probe arms (read-only adapter for readout_free_probe.py).",
)


def _rf_resolve_arm(arm: str | None) -> rfp.RFArmSpec:
    name = "RF_Blueprint_NP" if arm is None or not str(arm).strip() else str(arm).strip()
    if name not in READOUT_FREE_ARMS:
        raise KeyError(f"Unknown readout_free arm {name!r}, expected one of {tuple(READOUT_FREE_ARMS.keys())}")
    return READOUT_FREE_ARMS[name]


def _rf_init_genome(*, arm: str | None = None, **_: Any) -> torch.Tensor:
    return rfp.make_rf_init_center(_rf_resolve_arm(arm)).detach().to(device="cpu", dtype=torch.float32)


def _rf_make_bounds(*, arm: str | None = None, half_width: float = 4.0, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return _symmetric_bounds_around(_rf_init_genome(arm=arm), half_width=float(half_width))


def _rf_decode_genome(raw_g: torch.Tensor, *, arm: str | None = None, **_: Any) -> dict[str, Any]:
    return rfp.decode_rf_genome(_rf_resolve_arm(arm), raw_g.detach().to(device="cpu", dtype=torch.float32))


def _rf_develop_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    port_dim: int = 16,
    num_neurons: int = int(rfp.DEFAULT_NEURONS),
    n_mid: int | None = None,
    action_dim: int = 4,
    noise_seed: int = 1000,
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    sp = _rf_resolve_arm(arm)
    g_bat = genomes.to(device=dev, dtype=torch.float32)
    if g_bat.ndim == 1:
        g_bat = g_bat.unsqueeze(0)
    b_seeds = [int(birth_seeds)] if isinstance(birth_seeds, int) else [int(s) for s in birth_seeds]
    n_n = int(num_neurons if n_mid is None else n_mid)
    sb, pb = rfp.init_rf_arm_batch(
        sp,
        raw_genomes=g_bat,
        birth_seeds=b_seeds,
        port_dim=int(port_dim),
        num_neurons=n_n,
        action_dim=int(action_dim),
        noise_seed=int(noise_seed),
        device=dev,
    )
    return {"state_bufs": sb, "param_bufs": pb}


def _rf_eval_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    stream_dev: Any = None,
    world: Any = None,
    world_tag: str | None = None,
    arm: str | None = None,
    noise_seed: int = 40_000,
    gumbel_unit_by_rep: list[torch.Tensor] | None = None,
    num_neurons: int = int(rfp.DEFAULT_NEURONS),
    n_mid: int | None = None,
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = resolve_device_or_auto(device)
    sp = _rf_resolve_arm(arm)
    b_reps = list(birth_seeds_reps or [101, 202])
    st = stream_dev
    if st is None:
        if world is not None and hasattr(world, "obs_unit") and hasattr(world, "target_unit"):
            st = world
        else:
            wt = _world_tag_from_arg(world, world_tag, "mirror_s")
            st = rfp._PrecomputedRFStream(world_tag=wt, split="dev", reward_offset=0.0, device=dev)
    gu = gumbel_unit_by_rep
    if gu is None:
        gu = [
            rfp.sample_gumbel_stream(int(st.total_ticks), int(st.b_unit), int(st.action_dim), seed=30_000 + r, device=dev)
            for r in range(len(b_reps))
        ]
    n_n = int(num_neurons if n_mid is None else n_mid)
    return rfp._eval_candidates_on_dev(
        spec=sp,
        cand_vecs=cand_vecs,
        birth_seeds_reps=b_reps,
        noise_seed=int(noise_seed),
        stream_dev=st,
        gumbel_unit_by_rep=gu,
        num_neurons=n_n,
        device=dev,
    )


def _rf_evaluate_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    world_tag: str = "mirror_s",
    train_seed: int = 0,
    num_neurons: int = int(rfp.DEFAULT_NEURONS),
    n_reps: int = 4,
    registry: Any = None,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    sp = _rf_resolve_arm(arm)
    reg = registry if registry is not None else rfp._RFStreamRegistry(device=dev)
    rows, scores_t, diag = _call_with_supported_kwargs(
        rfp._evaluate_arm_probe,
        world_tag=str(world_tag),
        spec=sp,
        genome=genome,
        train_seed=int(train_seed),
        num_neurons=int(num_neurons),
        n_reps=int(n_reps),
        registry=reg,
        device=dev,
        **kwargs,
    )
    return {"rows": rows, "scores": scores_t, "diagnostics": diag}


def _rf_train_arm(
    *,
    arm: str = "RF_Blueprint_NP",
    world_tag: str = "mirror_s",
    world_id: str | None = None,
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = 80,
    n_pop: int = 64,
    num_neurons: int = int(rfp.DEFAULT_NEURONS),
    device: torch.device | str = "cuda",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    sp = _rf_resolve_arm(arm)
    eff_world = str(world_id or world_tag)
    eff_op = str(op_id) if op_id and str(op_id).strip() else "es_nes"
    dev = torch.device(device)
    st = rfp._PrecomputedRFStream(world_tag=eff_world, split="dev", reward_offset=0.0, device=dev)
    low, high = _rf_make_bounds(arm=sp.name)

    def _eval_op(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        g = int(gen_idx)
        b_seeds = [int(2000 + g * 13 + r) for r in range(2)]
        gu = [
            rfp.sample_gumbel_stream(
                int(st.total_ticks), int(st.b_unit), int(st.action_dim), seed=200_000 + g * 10 + r, device=dev
            )
            for r in range(2)
        ]
        return rfp._eval_candidates_on_dev(
            spec=sp,
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            noise_seed=40_000 + g,
            stream_dev=st,
            gumbel_unit_by_rep=gu,
            num_neurons=int(num_neurons),
            device=dev,
        )

    return run_brain_blackbox_op(
        op_id=eff_op,
        init_low=low,
        init_high=high,
        eval_batch_fn=_eval_op,
        n_pop=int(n_pop),
        evo_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=None,
        init_center=_rf_init_genome(arm=sp.name),
        state_out=state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


READOUT_FREE_ENTRY = BrainEntry(
    spec=READOUT_FREE_SPEC,
    make_bounds=_rf_make_bounds,
    init_genome=_rf_init_genome,
    decode_genome=_rf_decode_genome,
    develop_batch=_rf_develop_batch,
    eval_candidates=_rf_eval_candidates,
    evaluate_full=_rf_evaluate_full,
    canonicalize_fn=None,
    train_arm=_rf_train_arm,
    make_zero_degenerate_genome=None,
    arm_specs=READOUT_FREE_ARMS,
    default_arm="RF_Blueprint_NP",
    extra={
        "source_module": "experiments.genomic_agent.readout_free_probe",
        "genome_dim_by_arm": {k: int(v.dim) for k, v in READOUT_FREE_ARMS.items()},
    },
)


# ---------------------------------------------------------------------------
# 5) minimal_compact (`experiments/genomic_agent/minimal_compact_study.py`)
# ---------------------------------------------------------------------------

MINIMAL_COMPACT_ARMS: dict[str, mcs.CompactArmSpec] = dict(mcs.COMPACT_ARM_BY_NAME)
_MCS_WORLD_CFG = mcs.make_world_config()

MINIMAL_COMPACT_SPEC = BrainSpec(
    brain_id="minimal_compact",
    display_name="Minimal Compact Fluid Study (9-20D)",
    family="laminar_fluid",
    version_tag="minimal_compact",
    genome_dim=int(MINIMAL_COMPACT_ARMS["Compact_15_fixT"].dim),
    world_kind="pulse",
    n_sens_ports=int(_MCS_WORLD_CFG.port_dim),
    n_out_ports=int(_MCS_WORLD_CFG.action_dim),
    expects_external_r_env=True,
    supported_worlds=("mixed_horizon_revisit", "compositional_causal"),
    supports_bodies=("discrete",),
    supports_canonicalize=False,
    description="9D-20D ultra-compact fluid-cortex ablation family on MixedHorizonRevisitWorld (read-only adapter).",
)


def _mcs_resolve_arm(arm: str | None) -> mcs.CompactArmSpec:
    name = "Compact_15_fixT" if arm is None or not str(arm).strip() else str(arm).strip()
    if name not in MINIMAL_COMPACT_ARMS:
        raise KeyError(f"Unknown minimal_compact arm {name!r}, expected one of {tuple(MINIMAL_COMPACT_ARMS.keys())}")
    return MINIMAL_COMPACT_ARMS[name]


def _mcs_init_genome(*, arm: str | None = None, **_: Any) -> torch.Tensor:
    return mcs.make_compact_init_center(_mcs_resolve_arm(arm)).detach().to(device="cpu", dtype=torch.float32)


def _mcs_make_bounds(*, arm: str | None = None, half_width: float = 4.0, **_: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return _symmetric_bounds_around(_mcs_init_genome(arm=arm), half_width=float(half_width))


def _mcs_decode_genome(raw_g: torch.Tensor, *, arm: str | None = None, **_: Any) -> dict[str, torch.Tensor]:
    sp = _mcs_resolve_arm(arm)
    raw_cpu = raw_g.detach().to(device="cpu", dtype=torch.float32)
    if sp.mode == "bridge_bilinear":
        return mas.decode_genome(mcs._BRIDGE_ARMSPEC, raw_cpu)
    return mcs.decode_compact_params(sp, raw_cpu)


def _mcs_develop_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: list[int] | tuple[int, ...] | int,
    arm: str | None = None,
    port_dim: int = int(_MCS_WORLD_CFG.port_dim),
    num_neurons: int = int(mcs.DEFAULT_NEURONS),
    n_mid: int | None = None,
    action_dim: int = int(_MCS_WORLD_CFG.action_dim),
    device: torch.device | str | None = None,
    **_: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    sp = _mcs_resolve_arm(arm)
    g_bat = genomes.to(device=dev, dtype=torch.float32)
    if g_bat.ndim == 1:
        g_bat = g_bat.unsqueeze(0)
    b_seeds = [int(birth_seeds)] if isinstance(birth_seeds, int) else [int(s) for s in birth_seeds]
    n_n = int(num_neurons if n_mid is None else n_mid)
    sb, pb = mcs.init_compact_batch(
        spec=sp,
        raw_genomes=g_bat,
        birth_seeds=b_seeds,
        port_dim=int(port_dim),
        num_neurons=n_n,
        action_dim=int(action_dim),
        device=dev,
    )
    return {"state_bufs": sb, "param_bufs": pb}


def _mcs_eval_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int] | None = None,
    worlds_cache: dict[int, Any] | None = None,
    gumbel_unit_by_rep: list[torch.Tensor] | None = None,
    arm: str | None = None,
    num_neurons: int = int(mcs.DEFAULT_NEURONS),
    n_mid: int | None = None,
    device: torch.device | str | None = None,
    **_: Any,
) -> torch.Tensor:
    dev = resolve_device_or_auto(device)
    sp = _mcs_resolve_arm(arm)
    b_reps = list(birth_seeds_reps or [101, 202])
    w_cache: dict[int, Any] = {} if worlds_cache is None else worlds_cache
    cfg = _MCS_WORLD_CFG
    gu = gumbel_unit_by_rep
    if gu is None:
        n_dev = len(mcs.DEV_WORLD_SEEDS)
        gu = [
            mcs.sample_gumbel_stream(int(cfg.total_ticks), n_dev, int(cfg.action_dim), seed=30_000 + r, device=dev)
            for r in range(len(b_reps))
        ]
    n_n = int(num_neurons if n_mid is None else n_mid)
    return mcs._eval_compact_on_dev(
        spec=sp,
        cand_vecs=cand_vecs,
        birth_seeds_reps=b_reps,
        worlds_cache=w_cache,
        gumbel_unit_by_rep=gu,
        num_neurons=n_n,
        device=dev,
    )


def _mcs_evaluate_full(
    *,
    genome: torch.Tensor,
    arm: str | None = None,
    train_seed: int = 0,
    num_neurons: int = int(mcs.DEFAULT_NEURONS),
    n_reps: int = 4,
    worlds_cache: dict[tuple[float, bool], Any] | None = None,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    dev = resolve_device_or_auto(device)
    sp = _mcs_resolve_arm(arm)
    w_cache: dict[tuple[float, bool], Any] = {} if worlds_cache is None else worlds_cache
    rows, scores_t = _call_with_supported_kwargs(
        mcs.evaluate_compact_on_eval,
        spec=sp,
        genome=genome,
        train_seed=int(train_seed),
        num_neurons=int(num_neurons),
        n_reps=int(n_reps),
        device=dev,
        worlds_cache=w_cache,
        **kwargs,
    )
    return {"rows": rows, "scores": scores_t}


def _mcs_train_arm(
    *,
    arm: str = "Compact_15_fixT",
    op_id: str | None = None,
    train_seed: int = 0,
    evo_gens: int = int(mcs.COMPACT_EVO_GENS),
    n_pop: int = 64,
    num_neurons: int = int(mcs.DEFAULT_NEURONS),
    device: torch.device | str = "cuda",
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    sp = _mcs_resolve_arm(arm)
    eff_op = str(op_id) if op_id and str(op_id).strip() else "es_nes"
    dev = torch.device(device)
    cfg = _MCS_WORLD_CFG
    n_dev = len(mcs.DEV_WORLD_SEEDS)
    w_cache: dict[int, Any] = {}
    low, high = _mcs_make_bounds(arm=sp.name)

    def _eval_op(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        g = int(gen_idx)
        b_seeds = [int(2000 + g * 13 + r) for r in range(2)]
        gu = [
            mcs.sample_gumbel_stream(int(cfg.total_ticks), n_dev, int(cfg.action_dim), seed=200_000 + g * 10 + r, device=dev)
            for r in range(2)
        ]
        return mcs._eval_compact_on_dev(
            spec=sp,
            cand_vecs=cand_x,
            birth_seeds_reps=b_seeds,
            worlds_cache=w_cache,
            gumbel_unit_by_rep=gu,
            num_neurons=int(num_neurons),
            device=dev,
        )

    return run_brain_blackbox_op(
        op_id=eff_op,
        init_low=low,
        init_high=high,
        eval_batch_fn=_eval_op,
        n_pop=int(n_pop),
        evo_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=None,
        init_center=_mcs_init_genome(arm=sp.name),
        state_out=state_out,
        resume_from=resume_from,
        **op_kwargs,
    )


MINIMAL_COMPACT_ENTRY = BrainEntry(
    spec=MINIMAL_COMPACT_SPEC,
    make_bounds=_mcs_make_bounds,
    init_genome=_mcs_init_genome,
    decode_genome=_mcs_decode_genome,
    develop_batch=_mcs_develop_batch,
    eval_candidates=_mcs_eval_candidates,
    evaluate_full=_mcs_evaluate_full,
    canonicalize_fn=None,
    train_arm=_mcs_train_arm,
    make_zero_degenerate_genome=None,
    arm_specs=MINIMAL_COMPACT_ARMS,
    default_arm="Compact_15_fixT",
    extra={
        "source_module": "experiments.genomic_agent.minimal_compact_study",
        "genome_dim_by_arm": {k: int(v.dim) for k, v in MINIMAL_COMPACT_ARMS.items()},
    },
)


# ---------------------------------------------------------------------------
# Public Registry & Discovery Exports
# ---------------------------------------------------------------------------

BRAIN_ENTRIES: tuple[BrainEntry, ...] = (
    MAC_NS_V10A_ENTRY,
    MAC_NS_V8_ENTRY,
    LAMINAR_FLUID_18D_ENTRY,
    READOUT_FREE_ENTRY,
    MINIMAL_COMPACT_ENTRY,
)

LEGACY_BRAIN_REGISTRY: dict[str, BrainEntry] = {entry.brain_id: entry for entry in BRAIN_ENTRIES}


def get_brain_entries() -> tuple[BrainEntry, ...]:
    """Return all 5 legacy fluid/MAC-NS `BrainEntry` descriptors."""
    return BRAIN_ENTRIES


def get_legacy_brain(brain_id: str) -> BrainEntry:
    """Lookup one legacy `BrainEntry` by `brain_id`."""
    key = str(brain_id).strip()
    if key not in LEGACY_BRAIN_REGISTRY:
        raise KeyError(
            f"Unknown legacy brain {brain_id!r} (available: {tuple(LEGACY_BRAIN_REGISTRY.keys())})"
        )
    return LEGACY_BRAIN_REGISTRY[key]


def list_legacy_brains() -> tuple[BrainSpec, ...]:
    """Return `BrainSpec` metadata for all 5 legacy brains."""
    return tuple(entry.spec for entry in BRAIN_ENTRIES)


__all__ = [
    "MAC_NS_V10A_SPEC",
    "MAC_NS_V10A_ENTRY",
    "MAC_NS_V8_SPEC",
    "MAC_NS_V8_ENTRY",
    "LAMINAR_FLUID_18D_SPEC",
    "LAMINAR_FLUID_18D_ENTRY",
    "READOUT_FREE_SPEC",
    "READOUT_FREE_ENTRY",
    "MINIMAL_COMPACT_SPEC",
    "MINIMAL_COMPACT_ENTRY",
    "BRAIN_ENTRIES",
    "LEGACY_BRAIN_REGISTRY",
    "get_brain_entries",
    "get_legacy_brain",
    "list_legacy_brains",
]
