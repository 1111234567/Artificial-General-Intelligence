"""RTX PRO 6000 Blackwell (`sm_120`) NVRTC CUDA kernel & scheduling backend for V7 MAC-NS.

Hardware tuning (`sm_120`, 188 SMs / 95 GB GDDR7 / Linux):
  - Prioritizes `BLOCK_THREADS = 384` (exact `2` iterations on `768`-neuron/spectral loops,
    up to ~170 regs/thread budget with `0 B` spill) and strict pure-FP32 compliance (`--fmad=false` off -> standard IEEE FMA allowed without fast-math).
  - Full-episode `chunk_trials = era_len * 3` (no Windows TDR limit) and `recommended_parallel_seeds = 3`
    so 3 independent seeds run concurrently (`2,304` blocks total) to eliminate the 188-SM Wave-5 tail idle gap.
"""

from __future__ import annotations

from typing import Any

from experiments.genomic_agent.mac_ns_v7_kernel_sm89 import compile_v7_opt_kernel


def suggest_sm120_chunk_trials(*, total_ticks: int = 3600) -> int:
    """Full-horizon single kernel launch per rollout on Linux RTX PRO 6000 (no WDDM TDR)."""
    return max(1, int(total_ticks))


def recommended_sm120_parallel_seeds() -> int:
    """Concurrent seed count on 188-SM PRO 6000 to saturate wave scheduling (~2 GB total VRAM)."""
    return 3


def build_v7_sm120_kernel(
    *,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str,
    mem_mode: str,
    per_neuron_params: bool = False,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
    bt_candidates: tuple[int, ...] = (384, 256, 512),
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile RTX PRO 6000 Blackwell (`sm_120`) tuned V7 NVRTC kernel."""
    return compile_v7_opt_kernel(
        profile_tag="sm120",
        bt_candidates=bt_candidates,
        extra_nvrtc_opts=(),
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        input_mode=input_mode,
        mem_mode=mem_mode,
        per_neuron_params=per_neuron_params,
        nvrtc=nvrtc,
        nvcuda=nvcuda,
        nvrtc_name=nvrtc_name,
        props=props,
    )
