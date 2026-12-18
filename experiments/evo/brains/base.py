"""Base registry entry and unified runtime interface for `experiments.evo.brains`."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from experiments.evo.spec import BrainSpec, WorldSpec, validate_compatibility


@dataclass(frozen=True)
class BrainEntry:
    """Unified registration descriptor and runtime hooks for an `evo` brain."""

    spec: BrainSpec
    make_bounds: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    init_genome: Callable[..., torch.Tensor]
    decode_genome: Callable[..., dict[str, Any]]
    develop_batch: Callable[..., dict[str, Any]] | None = None
    eval_candidates: Callable[..., torch.Tensor] | None = None
    evaluate_full: Callable[..., dict[str, Any]] | None = None
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    train_arm: Callable[..., tuple[torch.Tensor, dict[str, Any]]] | None = None
    make_zero_degenerate_genome: Callable[..., torch.Tensor] | None = None
    preflight_fn: Callable[..., dict[str, Any]] | None = None
    run_extra_exams: Callable[..., dict[str, Any]] | None = None
    summarize_fn: Callable[..., dict[str, Any]] | None = None
    pack_files: tuple[str, ...] = ()
    arm_specs: Mapping[str, Any] = field(default_factory=dict)
    default_arm: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def brain_id(self) -> str:
        """Return the canonical `brain_id` of this brain entry."""
        return self.spec.brain_id

    @property
    def genome_dim(self) -> int:
        """Return the canonical genome dimensionality from `spec`."""
        return self.spec.genome_dim

    def validate_world(self, world: WorldSpec, *, body: str | None = None) -> None:
        """Validate architectural compatibility against a `WorldSpec`."""
        validate_compatibility(self.spec, world, body=body)

    def list_arms(self) -> tuple[str, ...]:
        """Return configured arm tags registered on this brain entry."""
        return tuple(str(k) for k in self.arm_specs.keys())

    def resolve_arm(self, arm: str | None = None) -> str:
        """Resolve an explicit arm tag or fall back to `default_arm`."""
        if arm is None or not str(arm).strip():
            return self.default_arm
        arm_str = str(arm).strip()
        if self.arm_specs and arm_str not in self.arm_specs:
            raise KeyError(
                f"Unknown arm {arm_str!r} for brain {self.brain_id!r} "
                f"(available: {tuple(self.arm_specs.keys())})"
            )
        return arm_str


def resolve_device_or_auto(device: torch.device | str | None) -> torch.device:
    """Resolve explicit device or default to CUDA when available, else CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_pulse_stream_and_mask(
    *,
    stream_dev: Any = None,
    world: Any = None,
    score_mask: torch.Tensor | None = None,
    build_stream_fn: Callable[..., Any],
    world_tag: str = "ep3_a4",
    seeds: tuple[int, ...] = (1001, 1002),
    era_len: int = 2400,
    port_mode: str = "typed",
    a_ports: int = 4,
    input_mode: str = "pulse",
    device: torch.device,
) -> tuple[Any, torch.Tensor]:
    """Resolve a pulse stream (from stream or `WorldEntry`) and its binary `score_mask`."""
    st = stream_dev
    if st is None and world is not None:
        if hasattr(world, "obs_unit") and hasattr(world, "total_ticks"):
            st = world
        elif hasattr(world, "build_stream") and callable(world.build_stream):
            st = world.build_stream(seeds=list(seeds), split="dev", device=device)
    if st is None:
        st = build_stream_fn(
            world_tag,
            list(seeds),
            era_len=int(era_len),
            port_mode=port_mode,
            a_ports=int(a_ports),
            input_mode=str(input_mode),
            split="dev",
            device=device,
        )
    sm = score_mask
    if sm is None:
        from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: PLC0415

        sm = v9_ga.build_v9_score_mask(
            getattr(st, "world_tag", world_tag),
            int(st.total_ticks),
            getattr(st, "world_ref", None),
            device=device,
        )
    return st, sm


def resolve_pond_batch(
    *,
    pond_batch_dev: Any = None,
    world: Any = None,
    build_batch_fn: Callable[..., Any] | None = None,
    body_mode: str = "jelly",
    seeds: tuple[int, ...] = (5201, 5202),
    total_ticks: int = 7200,
    device: torch.device,
) -> Any:
    """Resolve a 2D pond batch from an explicit batch, a `WorldEntry`, or fallback builder."""
    if pond_batch_dev is not None:
        return pond_batch_dev
    if world is not None:
        if hasattr(world, "blob_x0") or hasattr(world, "body_mode"):
            return world
        if hasattr(world, "build_batch") and callable(world.build_batch):
            return world.build_batch(list(seeds), body_mode=str(body_mode), total_ticks=int(total_ticks), device=device)
    if build_batch_fn is None:
        raise ValueError("Either pond_batch_dev, world, or build_batch_fn must be provided.")
    return build_batch_fn(list(seeds), body_mode=str(body_mode), total_ticks=int(total_ticks), device=device)


def make_cached_pulse_op_eval(
    *,
    world_tag: str,
    n_dev: int,
    era_len: int,
    build_stream_fn: Callable[..., Any],
    stream_kwargs: Mapping[str, Any],
    eval_fn: Callable[[torch.Tensor, Any, torch.Tensor, list[int]], torch.Tensor],
    device: torch.device,
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """Create a black-box `(cand_x, gen_idx) -> scores[B]` closure for pulse-world ops."""
    from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: PLC0415

    stream_cache: OrderedDict[int, Any] = OrderedDict()

    def _eval_op(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        g = int(gen_idx)
        st = stream_cache.get(g)
        if st is None:
            dev_seeds = [int(1000 + g * 17 + i) for i in range(max(1, int(n_dev)))]
            st = build_stream_fn(
                world_tag,
                dev_seeds,
                era_len=int(era_len),
                split="dev",
                device=device,
                **stream_kwargs,
            )
            stream_cache[g] = st
            while len(stream_cache) > 4:
                stream_cache.popitem(last=False)
        sm = v9_ga.build_v9_score_mask(world_tag, int(st.total_ticks), st.world_ref, device=device)
        b_seeds = [int(2000 + g * 13 + r) for r in range(2)]
        return eval_fn(cand_x, st, sm, b_seeds)

    return _eval_op


def run_brain_blackbox_op(
    *,
    op_id: str,
    init_low: torch.Tensor | None = None,
    init_high: torch.Tensor | None = None,
    eval_batch_fn: Callable[[torch.Tensor, int], torch.Tensor],
    n_pop: int,
    evo_gens: int,
    train_seed: int,
    dim: int | None = None,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    init_center: torch.Tensor | None = None,
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    eval_devices: Sequence[torch.device | str] | None = None,
    **op_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Delegate brain optimization to `experiments.evo.ops.run_op` cleanly."""
    from experiments.evo.ops import run_op  # noqa: PLC0415

    forwarded_kwargs = dict(op_kwargs)
    if eval_devices is not None:
        forwarded_kwargs.setdefault("eval_devices", tuple(eval_devices))

    if init_low is None or init_high is None:
        if dim is None:
            raise ValueError("run_brain_blackbox_op requires (init_low, init_high) or dim")
        eff_dim = int(dim)
        if init_center is not None:
            eff_dev = init_center.device
        elif "device" in forwarded_kwargs and forwarded_kwargs["device"] is not None:
            eff_dev = torch.device(forwarded_kwargs["device"])
        elif eval_devices:
            eff_dev = torch.device(eval_devices[0])
        else:
            eff_dev = torch.device("cpu")
        if init_low is None:
            init_low = torch.full((eff_dim,), -1.0, dtype=torch.float32, device=eff_dev)
        if init_high is None:
            init_high = torch.full((eff_dim,), 1.0, dtype=torch.float32, device=eff_dev)

    res = run_op(
        str(op_id),
        init_low=init_low,
        init_high=init_high,
        eval_batch_fn=eval_batch_fn,
        n_pop=int(n_pop),
        n_gens=int(evo_gens),
        train_seed=int(train_seed),
        canonicalize_fn=canonicalize_fn,
        init_center=init_center,
        state_out=Path(state_out) if state_out is not None else None,
        resume_from=Path(resume_from) if resume_from is not None else None,
        **forwarded_kwargs,
    )
    tlog_out = dict(res.tlog)
    tlog_out.setdefault("op_id", res.op_id)
    tlog_out.setdefault("best_score", float(res.best_score))
    return res.best_genome, tlog_out


__all__ = [
    "BrainEntry",
    "resolve_device_or_auto",
    "resolve_pulse_stream_and_mask",
    "resolve_pond_batch",
    "make_cached_pulse_op_eval",
    "run_brain_blackbox_op",
]
