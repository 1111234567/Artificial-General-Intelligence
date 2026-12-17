"""Read-only `WorldSpec` / `WorldEntry` adapters for all 9 `genomic_agent` pulse/causal worlds.

Strictly wraps `experiments.genomic_agent` worlds without modifying any file inside
`experiments/genomic_agent/`. Registers:
  - `ep3_a4` (`ThreeEpisodePulseJoint4World`, P=16, A=4, T=3600)
  - `mirror_a` (`TemporalXORDistractorWorld`, P=12, A=4, T=2160)
  - `mirror_b` (`SubspaceDriftWorld`, P=16, A=4, T=1800)
  - `mirror_s` (`StructuredRevisitWorld`, P=16, A=4, T=1080)
  - `mirror_s_long` (`StructuredRevisitWorld`, P=16, A=4, T=3600)
  - `mirror_b4` (`RotatingSubspace4ClassWorld`, P=16, A=4, T=3600)
  - `temporal_xor` (`TemporalXORDistractorWorld`, P=12, A=4, T=720)
  - `subspace_drift` (`SubspaceDriftWorld`, P=32, A=3, T=900)
  - `compositional_causal` (`CompositionalCausalWorld`, P=12, A=5, T=400)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from experiments.evo.spec import WorldSpec
from experiments.evo.worlds.base import WorldEntry

PULSE_WORLD_IDS: tuple[str, ...] = (
    "ep3_a4",
    "mirror_a",
    "mirror_b",
    "mirror_s",
    "mirror_s_long",
    "mirror_b4",
    "temporal_xor",
    "subspace_drift",
    "compositional_causal",
)


@dataclass(frozen=True)
class PulseWorldBatch:
    """Batch descriptor for instantiating a `genomic_agent` discrete/pulse world."""

    world_id: str
    seeds: tuple[int, ...]
    split: str = "eval"
    device: str = "cpu"
    randomize_layout_per_seed: bool = True
    reward_offset: float = 0.0
    config: Any = None

    @property
    def batch_size(self) -> int:
        return len(self.seeds)

    def to(self, device: torch.device | str) -> "PulseWorldBatch":
        return PulseWorldBatch(
            world_id=self.world_id,
            seeds=self.seeds,
            split=self.split,
            device=str(device),
            randomize_layout_per_seed=self.randomize_layout_per_seed,
            reward_offset=self.reward_offset,
            config=self.config,
        )


def _normalize_seeds(seeds: Sequence[int] | int) -> tuple[int, ...]:
    if isinstance(seeds, int):
        return (int(seeds),)
    seed_tup = tuple(int(s) for s in seeds)
    if not seed_tup:
        raise ValueError("seeds must be non-empty")
    return seed_tup


def _resolve_backend(world_id: str) -> tuple[type[Any], Callable[[float], Any], int]:
    """Lazily import underlying `genomic_agent` world class and calibrated config factory."""
    wid = str(world_id).strip()
    if wid == "ep3_a4":
        from experiments.genomic_agent.mac_ns_v9_ga import (
            ThreeEpisodePulseJoint4Config,
            ThreeEpisodePulseJoint4World,
        )

        return (
            ThreeEpisodePulseJoint4World,
            lambda r_off: ThreeEpisodePulseJoint4Config(reward_offset=float(r_off)),
            3600,
        )
    if wid == "mirror_a":
        from experiments.genomic_agent.litmus_worlds import TemporalXORDistractorWorld
        from experiments.genomic_agent.spatial_local_probe import make_litmus_world_config

        return (
            TemporalXORDistractorWorld,
            lambda r_off: make_litmus_world_config("mirror_a", reward_offset=float(r_off)),
            2160,
        )
    if wid == "mirror_b":
        from experiments.genomic_agent.litmus_worlds import SubspaceDriftWorld
        from experiments.genomic_agent.spatial_local_probe import make_litmus_world_config

        return (
            SubspaceDriftWorld,
            lambda r_off: make_litmus_world_config("mirror_b", reward_offset=float(r_off)),
            1800,
        )
    if wid == "mirror_s":
        from experiments.genomic_agent.spatial_local_probe import (
            StructuredRevisitWorld,
            make_probe_world_config,
        )

        return (
            StructuredRevisitWorld,
            lambda r_off: make_probe_world_config("mirror_s", reward_offset=float(r_off)),
            1080,
        )
    if wid == "mirror_s_long":
        from experiments.genomic_agent.readout_free_probe import (
            StructuredRevisitWorld,
            make_probe_world_config,
        )

        return (
            StructuredRevisitWorld,
            lambda r_off: make_probe_world_config("mirror_s_long", reward_offset=float(r_off)),
            3600,
        )
    if wid == "mirror_b4":
        from experiments.genomic_agent.readout_free_probe import (
            RotatingSubspace4ClassWorld,
            make_probe_world_config,
        )

        return (
            RotatingSubspace4ClassWorld,
            lambda r_off: make_probe_world_config("mirror_b4", reward_offset=float(r_off)),
            3600,
        )
    if wid == "temporal_xor":
        from experiments.genomic_agent.litmus_worlds import (
            TemporalXORDistractorConfig,
            TemporalXORDistractorWorld,
        )

        return (
            TemporalXORDistractorWorld,
            lambda r_off: TemporalXORDistractorConfig(reward_offset=float(r_off)),
            720,
        )
    if wid == "subspace_drift":
        from experiments.genomic_agent.litmus_worlds import (
            SubspaceDriftConfig,
            SubspaceDriftWorld,
        )

        return (
            SubspaceDriftWorld,
            lambda r_off: SubspaceDriftConfig(reward_offset=float(r_off)),
            900,
        )
    if wid == "compositional_causal":
        from experiments.genomic_agent.world import CompositionalCausalWorld, WorldConfig

        def _make_comp_cfg(r_off: float) -> Any:
            if abs(float(r_off)) > 1e-12:
                raise ValueError("compositional_causal WorldConfig does not support reward_offset != 0.0")
            return WorldConfig()

        return CompositionalCausalWorld, _make_comp_cfg, 400
    raise KeyError(f"Unknown pulse world_id={world_id!r}; expected one of {PULSE_WORLD_IDS}")


class PulseWorldAdapter:
    """Thin read-only wrapper around a `genomic_agent` world with unified lifecycle helpers."""

    def __init__(
        self,
        world_id: str,
        seeds_or_batch: PulseWorldBatch | Sequence[int] | int,
        *,
        split: str = "eval",
        config: Any = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
        reward_offset: float = 0.0,
    ) -> None:
        if isinstance(seeds_or_batch, PulseWorldBatch):
            batch = seeds_or_batch
            if batch.world_id != world_id:
                raise ValueError(f"PulseWorldBatch world_id={batch.world_id!r} != {world_id!r}")
            seeds_tup = batch.seeds
            split_s = batch.split
            cfg_in = batch.config if config is None else config
            dev_s = batch.device if device == "cpu" else device
            rand_layout = batch.randomize_layout_per_seed
            r_off = batch.reward_offset if reward_offset == 0.0 else reward_offset
        else:
            seeds_tup = _normalize_seeds(seeds_or_batch)
            split_s = str(split)
            cfg_in = config
            dev_s = device
            rand_layout = bool(randomize_layout_per_seed)
            r_off = float(reward_offset)

        backend_cls, cfg_fn, default_tot = _resolve_backend(world_id)
        cfg = cfg_fn(r_off) if cfg_in is None else cfg_in

        self.world_id: str = str(world_id)
        self.cfg = cfg
        self.world = backend_cls(
            list(seeds_tup),
            split=split_s,
            config=cfg,
            device=dev_s,
            randomize_layout_per_seed=rand_layout,
        )
        self.B: int = len(seeds_tup)
        self.device: torch.device = torch.device(dev_s)
        self.n_sens_ports: int = int(getattr(cfg, "port_dim"))
        self.n_out_ports: int = int(getattr(cfg, "action_dim"))
        tot = getattr(cfg, "total_ticks", None)
        if tot is None:
            era_lengths = getattr(cfg, "era_lengths", ())
            tot = sum(int(x) for x in era_lengths) if era_lengths else default_tot
        self.total_ticks: int = int(tot)
        self.t: int = 0
        self._r_sum: torch.Tensor = torch.zeros((self.B,), dtype=torch.float32, device=self.device)

    @property
    def batch_size(self) -> int:
        return self.B

    def reset(self) -> torch.Tensor:
        self.t = 0
        self._r_sum.zero_()
        return self.world.reset()

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        obs_next, r_env, info = self.world.step(action)
        self.t += 1
        self._r_sum.add_(r_env.to(device=self.device, dtype=torch.float32))
        return obs_next, r_env, info

    def summary(self) -> dict[str, torch.Tensor]:
        t_f = float(max(1, self.t))
        return {
            "j_life": self._r_sum / t_f,
            "r_sum": self._r_sum.clone(),
        }

    @torch.no_grad()
    def run_controller(
        self,
        controller_fn: Callable[[Any, torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        return_rew_trace: bool = False,
    ) -> dict[str, Any]:
        obs_t = self.reset()
        tot = self.total_ticks if total_ticks is None else int(total_ticks)
        rew_trace = (
            torch.empty((self.B, tot), dtype=torch.float32, device=self.device)
            if return_rew_trace
            else None
        )
        for t in range(tot):
            act = controller_fn(self, obs_t, t)
            obs_t, r_t, _ = self.step(act)
            if rew_trace is not None:
                rew_trace[:, t] = r_t.to(device=self.device, dtype=torch.float32)
        out: dict[str, Any] = self.summary()
        if rew_trace is not None:
            out["rew_trace"] = rew_trace
        return out


def _make_pulse_world_cls(world_id: str) -> type[PulseWorldAdapter]:
    class _BoundPulseWorld(PulseWorldAdapter):
        def __init__(
            self,
            seeds_or_batch: PulseWorldBatch | Sequence[int] | int,
            *,
            split: str = "eval",
            config: Any = None,
            device: torch.device | str = "cpu",
            randomize_layout_per_seed: bool = True,
            reward_offset: float = 0.0,
        ) -> None:
            super().__init__(
                world_id,
                seeds_or_batch,
                split=split,
                config=config,
                device=device,
                randomize_layout_per_seed=randomize_layout_per_seed,
                reward_offset=reward_offset,
            )

    _BoundPulseWorld.__name__ = f"PulseWorld_{world_id}"
    _BoundPulseWorld.__qualname__ = _BoundPulseWorld.__name__
    return _BoundPulseWorld


def build_pulse_batch(
    world_id: str,
    seeds: Sequence[int] | int,
    *,
    split: str = "eval",
    reward_offset: float = 0.0,
    device: torch.device | str = "cpu",
    randomize_layout_per_seed: bool = True,
    config: Any = None,
) -> PulseWorldBatch:
    """Construct a `PulseWorldBatch` for `world_id`."""
    _resolve_backend(world_id)
    return PulseWorldBatch(
        world_id=str(world_id),
        seeds=_normalize_seeds(seeds),
        split=str(split),
        device=str(device),
        randomize_layout_per_seed=bool(randomize_layout_per_seed),
        reward_offset=float(reward_offset),
        config=config,
    )


def build_pulse_world(
    world_id: str,
    seeds: Sequence[int] | int,
    *,
    split: str = "eval",
    reward_offset: float = 0.0,
    device: torch.device | str = "cpu",
    randomize_layout_per_seed: bool = True,
    config: Any = None,
) -> PulseWorldAdapter:
    """Instantiate a read-only `PulseWorldAdapter` wrapping the matching `genomic_agent` world."""
    batch = build_pulse_batch(
        world_id,
        seeds,
        split=split,
        reward_offset=reward_offset,
        device=device,
        randomize_layout_per_seed=randomize_layout_per_seed,
        config=config,
    )
    return PulseWorldAdapter(world_id, batch)


def build_pulse_stream(
    world_id: str,
    world_seeds: Sequence[int] | int,
    *,
    split: str = "dev",
    reward_offset: float = 0.0,
    era_len: int | None = None,
    device: torch.device | str = "cpu",
) -> Any:
    """Wrap `genomic_agent` GPU stream builders when available, or precompute via `PulseWorldAdapter`."""
    wid = str(world_id).strip()
    seeds_l = list(_normalize_seeds(world_seeds))
    dev = torch.device(device)
    if wid == "ep3_a4":
        from experiments.genomic_agent.mac_ns_v9_ga import build_v9_stream

        return build_v9_stream(
            "ep3_a4",
            seeds_l,
            split=split,
            reward_offset=float(reward_offset),
            era_len=era_len,
            device=dev,
        )
    if wid in ("mirror_s", "mirror_s_long", "mirror_b4"):
        from experiments.genomic_agent.highres_fluid_genetics import build_dynamic_dev_stream

        return build_dynamic_dev_stream(
            wid,
            seeds_l,
            split=split,
            reward_offset=float(reward_offset),
            era_len=era_len,
            device=dev,
        )
    return build_pulse_world(
        wid,
        seeds_l,
        split=split,
        reward_offset=float(reward_offset),
        device=dev,
    )


def _make_pulse_entry(
    world_id: str,
    *,
    display_name: str,
    n_sens_ports: int,
    n_out_ports: int,
    horizon_ticks: int,
    description: str,
) -> WorldEntry:
    spec = WorldSpec(
        world_id=world_id,
        display_name=display_name,
        world_kind="pulse",
        n_sens_ports=n_sens_ports,
        n_out_ports=n_out_ports,
        provides_external_r_env=True,
        supported_bodies=("discrete",),
        horizon_ticks=horizon_ticks,
        has_cuda_snippet=False,
        description=description,
    )
    world_cls = _make_pulse_world_cls(world_id)

    def _build_batch(
        seeds: Sequence[int] | int,
        *,
        split: str = "eval",
        reward_offset: float = 0.0,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
        config: Any = None,
    ) -> PulseWorldBatch:
        return build_pulse_batch(
            world_id,
            seeds,
            split=split,
            reward_offset=reward_offset,
            device=device,
            randomize_layout_per_seed=randomize_layout_per_seed,
            config=config,
        )

    def _run_controller(
        batch_or_seeds: PulseWorldBatch | Sequence[int] | int,
        controller_fn: Callable[[Any, torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        return_rew_trace: bool = False,
        split: str = "eval",
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        if isinstance(batch_or_seeds, PulseWorldBatch):
            world = world_cls(batch_or_seeds)
        else:
            world = build_pulse_world(world_id, batch_or_seeds, split=split, device=device)
        return world.run_controller(
            controller_fn,
            total_ticks=total_ticks,
            return_rew_trace=return_rew_trace,
        )

    def _build_stream(
        world_seeds: Sequence[int] | int,
        *,
        split: str = "dev",
        reward_offset: float = 0.0,
        era_len: int | None = None,
        device: torch.device | str = "cpu",
    ) -> Any:
        return build_pulse_stream(
            world_id,
            world_seeds,
            split=split,
            reward_offset=reward_offset,
            era_len=era_len,
            device=device,
        )

    return WorldEntry(
        spec=spec,
        world_cls=world_cls,
        build_batch=_build_batch,
        run_controller=_run_controller,
        build_stream=_build_stream,
    )


WORLD_ENTRIES: dict[str, WorldEntry] = {
    "ep3_a4": _make_pulse_entry(
        "ep3_a4",
        display_name="3-Episode Pulse Joint-4 (ep3_a4)",
        n_sens_ports=16,
        n_out_ports=4,
        horizon_ticks=3600,
        description="Episodic delayed pulse-and-cue world with 4-action joint temporal reasoning.",
    ),
    "mirror_a": _make_pulse_entry(
        "mirror_a",
        display_name="Mirror-A Temporal XOR Distractor (P=12)",
        n_sens_ports=12,
        n_out_ports=4,
        horizon_ticks=2160,
        description="3-era temporal XOR + delayed distractor discrete causal world (calibrated P=12, T=2160).",
    ),
    "mirror_b": _make_pulse_entry(
        "mirror_b",
        display_name="Mirror-B Subspace Drift 4-Action (P=16)",
        n_sens_ports=16,
        n_out_ports=4,
        horizon_ticks=1800,
        description="3-era rotating-subspace XOR2-4act causal world (calibrated P=16, T=1800).",
    ),
    "mirror_s": _make_pulse_entry(
        "mirror_s",
        display_name="Mirror-S Structured Revisit (T=1080)",
        n_sens_ports=16,
        n_out_ports=4,
        horizon_ticks=1080,
        description="Short 3-era structured sensory revisit probe world (360+360+360).",
    ),
    "mirror_s_long": _make_pulse_entry(
        "mirror_s_long",
        display_name="Mirror-S Long Structured Revisit (T=3600)",
        n_sens_ports=16,
        n_out_ports=4,
        horizon_ticks=3600,
        description="Long-horizon 3-era structured revisit world (1200+1200+1200).",
    ),
    "mirror_b4": _make_pulse_entry(
        "mirror_b4",
        display_name="Mirror-B4 Rotating Subspace 4-Class (T=3600)",
        n_sens_ports=16,
        n_out_ports=4,
        horizon_ticks=3600,
        description="4-class rotating-subspace continual learning probe world (1200+1200+1200).",
    ),
    "temporal_xor": _make_pulse_entry(
        "temporal_xor",
        display_name="Temporal XOR Distractor Litmus (T=720)",
        n_sens_ports=12,
        n_out_ports=4,
        horizon_ticks=720,
        description="Litmus 3-era delayed temporal XOR world with irrelevant distractors (240+240+240).",
    ),
    "subspace_drift": _make_pulse_entry(
        "subspace_drift",
        display_name="Subspace Drift Hybrid Litmus (P=32, A=3)",
        n_sens_ports=32,
        n_out_ports=3,
        horizon_ticks=900,
        description="Litmus 3-era high-dimensional subspace-drift hybrid XOR3 world (300+300+300).",
    ),
    "compositional_causal": _make_pulse_entry(
        "compositional_causal",
        display_name="Compositional Causal World (P=12, A=5)",
        n_sens_ports=12,
        n_out_ports=5,
        horizon_ticks=400,
        description="4-era compositional causal inference world with probe-or-act trade-offs (140+100+100+60).",
    ),
}

WORLD_SPECS: dict[str, WorldSpec] = {wid: entry.spec for wid, entry in WORLD_ENTRIES.items()}


__all__ = [
    "PULSE_WORLD_IDS",
    "PulseWorldBatch",
    "PulseWorldAdapter",
    "WORLD_ENTRIES",
    "WORLD_SPECS",
    "build_pulse_batch",
    "build_pulse_world",
    "build_pulse_stream",
]
