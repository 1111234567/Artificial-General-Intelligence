"""RTX PRO 6000 Blackwell (`sm_120`, gpu-g4, 188 SMs, 95 GB VRAM) kernel profile for V9 MAC-NS."""

from __future__ import annotations

from typing import Any

from experiments.genomic_agent import mac_ns_v9_kernel as k9

GPU_PROFILE: str = "sm120"
GPU_DISPLAY_NAME: str = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
SM_COUNT: int = 188
VRAM_GB: int = 95
L2_CACHE_MB: int = 128
BT_CANDIDATES: tuple[int, ...] = (384, 256, 512)
EXTRA_NVRTC_OPTS: tuple[str, ...] = ()
DEFAULT_WORKERS: int = 6


def suggest_g4_chunk_trials(max_d_ticks: int, *, total_ticks: int = 3600) -> int:
    """Return full-horizon ticks/launch for headless G4 (zero WDDM TDR, persistent register residency)."""
    _ = max_d_ticks
    return max(1, int(total_ticks))


def suggest_g4_max_eval_b(total_ticks: int = 3600) -> int:
    """Maximum single-launch candidate-world batch size fitted to 188 SMs & 95 GB VRAM."""
    tot = max(1, int(total_ticks))
    return 1536 if tot <= 14400 else 1024


def compile_v9_g4_kernel(
    *,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str,
    output_flow_mode: str,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile V9 NVRTC CUDA kernel tuned for gpu-g4 (`sm_120`, bt=384 register-resident mid)."""
    return k9.compile_v9_kernel(
        profile_tag=GPU_PROFILE,
        bt_candidates=BT_CANDIDATES,
        extra_nvrtc_opts=EXTRA_NVRTC_OPTS,
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        input_mode=input_mode,
        output_flow_mode=output_flow_mode,
        nvrtc=nvrtc,
        nvcuda=nvcuda,
        nvrtc_name=nvrtc_name,
        props=props,
    )
