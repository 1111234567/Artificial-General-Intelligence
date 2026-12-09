"""NVIDIA L4 (Ada sm_89, 58 SMs, 24 GB VRAM, Linux Colab) backend for V8 MAC-NS."""

from __future__ import annotations

import sys
from typing import Any

GPU_PROFILE: str = "l4"
SM_COUNT: int = 58
VRAM_GB: int = 24
L2_CACHE_MB: int = 48
BT_CANDIDATES: tuple[int, ...] = (384, 512, 256)


def suggest_l4_chunk_trials(
    max_d_ticks: int,
    *,
    arm: str,
    b_size: int = 768,
    platform: str | None = None,
    total_ticks: int = 3600,
    fast_neural: bool = False,
) -> int:
    """Use full single-launch rollout on Linux L4; fall back safely on Windows WDDM."""
    plat = sys.platform if platform is None else str(platform)
    if plat != "win32":
        return int(total_ticks)
    from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_chunk_trials

    return suggest_4060ti_chunk_trials(
        max_d_ticks, arm=arm, b_size=b_size, platform=plat, total_ticks=total_ticks, fast_neural=fast_neural
    )


def suggest_l4_max_eval_b(
    max_d_ticks: int,
    *,
    n_dev: int = 4,
    n_reps: int = 1,
    platform: str | None = None,
    fast_neural: bool = False,
) -> int:
    """Evaluate all 192x4=768 candidates in a single LPT-sorted launch on Linux L4 (24 GB VRAM)."""
    plat = sys.platform if platform is None else str(platform)
    if plat == "win32":
        from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_max_eval_b

        return suggest_4060ti_max_eval_b(max_d_ticks, n_dev=n_dev, n_reps=n_reps, fast_neural=fast_neural)
    per_cand = max(1, int(n_dev) * int(n_reps))
    if per_cand >= 768:
        return per_cand
    return max(per_cand, (768 // per_cand) * per_cand)


def compile_v8_l4_kernel(
    *,
    arm: str,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    zero_fb_flow: bool,
    input_mode: str,
    fast_neural: bool = False,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    from experiments.genomic_agent.mac_ns_v8_kernel import compile_v8_kernel_profile

    return compile_v8_kernel_profile(
        arm=arm,
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        zero_fb_flow=zero_fb_flow,
        input_mode=input_mode,
        fast_neural=fast_neural,
        profile_tag=GPU_PROFILE,
        bt_candidates=BT_CANDIDATES,
        nvrtc=nvrtc,
        nvcuda=nvcuda,
        nvrtc_name=nvrtc_name,
        props=props,
    )
