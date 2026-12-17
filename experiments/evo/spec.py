"""Orthogonal specifications and compatibility validation for the unified `evo` framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class BrainSpec:
    """Static architecture contract for a brain family/version."""

    brain_id: str
    display_name: str
    family: str
    version_tag: str
    genome_dim: int
    world_kind: str
    n_sens_ports: int
    n_out_ports: int
    expects_external_r_env: bool
    supported_worlds: tuple[str, ...]
    supports_bodies: tuple[str, ...]
    supports_canonicalize: bool
    description: str = ""

    def __post_init__(self) -> None:
        self.genome_dim = int(self.genome_dim)
        self.n_sens_ports = int(self.n_sens_ports)
        self.n_out_ports = int(self.n_out_ports)
        self.expects_external_r_env = bool(self.expects_external_r_env)
        self.supports_canonicalize = bool(self.supports_canonicalize)
        self.supported_worlds = tuple(str(w) for w in self.supported_worlds)
        self.supports_bodies = tuple(str(b) for b in self.supports_bodies)


@dataclass
class WorldSpec:
    """Static environment contract for a world engine."""

    world_id: str
    display_name: str
    world_kind: str
    n_sens_ports: int
    n_out_ports: int
    provides_external_r_env: bool
    supported_bodies: tuple[str, ...]
    horizon_ticks: int
    has_cuda_snippet: bool
    description: str = ""

    def __post_init__(self) -> None:
        self.n_sens_ports = int(self.n_sens_ports)
        self.n_out_ports = int(self.n_out_ports)
        self.provides_external_r_env = bool(self.provides_external_r_env)
        self.supported_bodies = tuple(str(b) for b in self.supported_bodies)
        self.horizon_ticks = int(self.horizon_ticks)
        self.has_cuda_snippet = bool(self.has_cuda_snippet)


@dataclass
class OpSpec:
    """Static metadata for a black-box evolutionary optimization operator."""

    op_id: str
    display_name: str
    category: str
    supports_canonicalize: bool
    supports_resume: bool
    default_n_pop: int
    description: str = ""

    def __post_init__(self) -> None:
        self.supports_canonicalize = bool(self.supports_canonicalize)
        self.supports_resume = bool(self.supports_resume)
        self.default_n_pop = int(self.default_n_pop)


@dataclass
class OpResult:
    """Unified output container returned by every optimization operator."""

    op_id: str
    best_genome: torch.Tensor
    best_score: float
    final_pop: torch.Tensor
    final_scores: torch.Tensor
    tlog: dict[str, Any] = field(default_factory=dict)
    op_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.best_genome = self.best_genome.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        self.best_score = float(self.best_score)
        self.final_pop = self.final_pop.detach().to(device="cpu", dtype=torch.float32)
        self.final_scores = self.final_scores.detach().to(device="cpu", dtype=torch.float32).reshape(-1)


@dataclass
class RunConfig:
    """Orthogonal execution configuration pairing a brain, world, and optimizer."""

    brain_id: str
    world_id: str
    op_id: str
    arm_tag: str = ""
    body: str = "fish"
    act_mode: str = "postanh"
    train_seed: int = 0
    evo_gens: int = 64
    n_pop: int = 192
    n_dev: int = 4
    n_mid: int = 384
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.train_seed = int(self.train_seed)
        self.evo_gens = int(self.evo_gens)
        self.n_pop = int(self.n_pop)
        self.n_dev = int(self.n_dev)
        self.n_mid = int(self.n_mid)


def validate_compatibility(brain: BrainSpec, world: WorldSpec, *, body: str | None = None) -> None:
    """Validate structural port, reward-channel, world-kind, and body compatibility.

    Raises:
        ValueError: With explicit diagnostic details if any contract mismatches.
    """
    errors: list[str] = []

    if brain.world_kind != world.world_kind:
        errors.append(
            f"world_kind mismatch (brain={brain.world_kind!r} vs world={world.world_kind!r})"
        )

    if (brain.n_sens_ports, brain.n_out_ports) != (world.n_sens_ports, world.n_out_ports):
        errors.append(
            f"port count mismatch (brain=(sens={brain.n_sens_ports}, out={brain.n_out_ports}) "
            f"vs world=(sens={world.n_sens_ports}, out={world.n_out_ports}))"
        )

    if brain.expects_external_r_env != world.provides_external_r_env:
        errors.append(
            f"external reward channel mismatch (brain.expects_external_r_env={brain.expects_external_r_env} "
            f"vs world.provides_external_r_env={world.provides_external_r_env})"
        )

    if body is not None:
        body_str = str(body)
        in_brain = body_str in brain.supports_bodies
        in_world = body_str in world.supported_bodies
        if not (in_brain and in_world):
            errors.append(
                f"body {body_str!r} not jointly supported "
                f"(brain.supports_bodies={brain.supports_bodies}, "
                f"world.supported_bodies={world.supported_bodies})"
            )
    elif brain.supports_bodies and world.supported_bodies:
        shared_bodies = set(brain.supports_bodies) & set(world.supported_bodies)
        if not shared_bodies:
            errors.append(
                f"no shared supported body "
                f"(brain.supports_bodies={brain.supports_bodies}, "
                f"world.supported_bodies={world.supported_bodies})"
            )

    if errors:
        joined = "; ".join(errors)
        raise ValueError(
            f"Incompatible brain={brain.brain_id!r} and world={world.world_id!r}: {joined}"
        )


__all__ = [
    "BrainSpec",
    "WorldSpec",
    "OpSpec",
    "OpResult",
    "RunConfig",
    "validate_compatibility",
]
