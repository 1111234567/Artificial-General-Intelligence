"""Base registry entry and shared interfaces for `experiments.evo.worlds`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from experiments.evo.spec import WorldSpec


@dataclass(frozen=True)
class WorldEntry:
    """Unified registration descriptor and runtime hooks for an `evo` world."""

    spec: WorldSpec
    world_cls: type[Any]
    build_batch: Callable[..., Any]
    repeat_batch: Callable[..., Any] | None = None
    index_select_batch: Callable[..., Any] | None = None
    flip_polarity: Callable[..., Any] | None = None
    permute_ports: Callable[..., Any] | None = None
    run_controller: Callable[..., Any] | None = None
    verify_baselines: Callable[..., Any] | None = None
    build_stream: Callable[..., Any] | None = None
    cuda_snippet_fn: Callable[..., dict[str, Any]] | None = None

    @property
    def world_id(self) -> str:
        """Return the canonical `world_id` of this world entry."""
        return self.spec.world_id

    def get_cuda_world_snippet(
        self,
        *,
        body_mode: int | str = 1,
        act_mode: int | str = 1,
        no_abl: bool = False,
    ) -> dict[str, Any]:
        """Return the Warp-25 CUDA world snippet dictionary if supported."""
        if not self.spec.has_cuda_snippet or self.cuda_snippet_fn is None:
            raise NotImplementedError(
                f"World {self.spec.world_id!r} does not provide a fused Warp-25 CUDA snippet."
            )
        return self.cuda_snippet_fn(
            body_mode=body_mode,
            act_mode=act_mode,
            no_abl=bool(no_abl),
        )


__all__ = ["WorldEntry"]
