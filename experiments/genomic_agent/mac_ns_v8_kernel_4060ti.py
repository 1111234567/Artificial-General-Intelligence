"""RTX 4060 Ti (Ada sm_89, 34 SMs, 8 GB VRAM, Windows WDDM) backend for V8 MAC-NS."""

from __future__ import annotations

import math
import sys
from typing import Any

GPU_PROFILE: str = "4060ti"
SM_COUNT: int = 34
VRAM_GB: int = 8
L2_CACHE_MB: int = 32
BT_CANDIDATES: tuple[int, ...] = (384, 512, 256)


def suggest_4060ti_chunk_trials(
    max_d_ticks: int,
    *,
    arm: str,
    b_size: int = 136,
    platform: str | None = None,
    total_ticks: int = 3600,
    fast_neural: bool = False,
) -> int:
    """Choose WDDM-2s-safe trial chunk size scaled by 34-SM block waves and D_max."""
    plat = sys.platform if platform is None else str(platform)
    if plat != "win32":
        return int(total_ticks)
    from experiments.genomic_agent.mac_ns_v8_kernel import normalize_v8_arm

    waves = max(1, math.ceil(max(1, int(b_size)) / SM_COUNT))
    d_m = max(1, int(max_d_ticks))
    if fast_neural:
        return max(8, min(int(total_ticks), 600, 240_000 // (waves * d_m)))
    budget = 2800 if normalize_v8_arm(arm) == "c" else 3600
    return max(2, min(int(total_ticks), budget // (waves * d_m)))


def suggest_4060ti_max_eval_b(
    max_d_ticks: int,
    *,
    n_dev: int = 4,
    n_reps: int = 1,
    fast_neural: bool = False,
) -> int:
    """Align candidate batch size to 34-SM waves (or 768 on low-SMEM fast neural path)."""
    per_cand = max(1, int(n_dev) * int(n_reps))
    if fast_neural:
        if per_cand >= 768:
            return per_cand
        return max(per_cand, (768 // per_cand) * per_cand)
    target_blocks = (4 * SM_COUNT) if int(max_d_ticks) <= 32 else (2 * SM_COUNT)
    if per_cand >= target_blocks:
        return per_cand
    return max(per_cand, (target_blocks // per_cand) * per_cand)


def compile_v8_4060ti_kernel(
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
