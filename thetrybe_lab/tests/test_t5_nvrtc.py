"""Offline CPU verification tests for T5 pure-FP32 NVRTC CUDA kernel source, packing, and suite runner."""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import sys

import torch

_LAB_DIR = Path(__file__).resolve().parents[1]
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import run_t5_suite as suite  # noqa: E402
import t5_chemfield_brain as brain  # noqa: E402
import t5_nvrtc_kernel as t5_cuda  # noqa: E402
import t5_pond_satiety as pw  # noqa: E402


def test_t5_cuda_block_threads_and_edge_packing() -> None:
    assert t5_cuda.compute_t5_block_threads(192) == 512
    assert t5_cuda.compute_t5_block_threads(384) == 512
    assert t5_cuda.compute_t5_block_threads(768) == 832

    nb_pk = torch.randint(0, 800, (3, 196, 12), dtype=torch.int32)
    nb_pk |= (torch.randint(0, 2, (3, 196, 12), dtype=torch.int32) << 12)
    pk6 = t5_cuda.pack_t5_edges_u32(nb_pk)
    assert pk6.shape == (3, 196, 6)
    unp = t5_cuda.unpack_t5_edges_u32(pk6)
    assert torch.equal(nb_pk, unp)

    # Launch parameter packing must accept ctypes ints and pointers safely without TypeError
    args = [ctypes.c_int(7), ctypes.c_void_p(0x1234)]
    kparams = t5_cuda._pack_launch_kparams(args)
    assert len(kparams) == 2


def test_t5_cuda_source_fp32_purity_and_balance() -> None:
    for am in ("lif", "postanh"):
        for nm in (192, 384, 768):
            src = t5_cuda.build_t5_cuda_source(n_mid=nm, act_mode=am, no_abl=False, min_blks=2)
            assert src.count("{") == src.count("}"), f"Unbalanced braces for {am}/{nm}"
            assert "t5_rollout_chunk" in src
            assert "SEC_SCALE" in src
            assert "t5_world_step_stage1_warp(\n                lane, b, t, shuf_t_base, rec_T" in src
            assert "t5_world_step_stage2_warp(lane, b, t, shuf_t_base, rec_T, rec_rew, sp, s_xraw)" in src
            # Zero untyped double-precision literals (outside scientific/macro headers)
            body = src.split("extern \"C\"", 1)[1]
            # Strip comments
            body_nc = re.sub(r"//.*", "", body)
            for tok in re.findall(r"(?<![A-Za-z0-9_])([0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?)(?![A-Za-z0-9_f])", body_nc):
                raise AssertionError(f"Untyped double literal {tok!r} in CUDA kernel ({am}/{nm})")

    # Verify T5_ABL_* macro alignment between Python and CUDA header
    src0 = t5_cuda.build_t5_cuda_source(n_mid=384, act_mode="lif")
    for k, bit in pw.T5_ABLATE_FLAGS.items():
        if k == "ablate_inhib":
            macro = "T5_ABL_INHIB"
        else:
            macro = "T5_ABL_" + k.upper()
        assert f"#define {macro}" in src0
        assert re.search(rf"#define\s+{macro}\s+{bit}\b", src0), f"Mismatch for {macro}"


def test_t5_suite_commands_and_markdown() -> None:
    jobs = suite.build_t5_suite_jobs(mode="train", arms=["lif", "postanh"], seeds=[0], out_dir=Path("/tmp/r5"))
    assert len(jobs) == 2
    assert jobs[0].act == "lif" and "--act" in jobs[0].cmd
    assert jobs[1].act == "postanh"

    dummy_ab = {
        "full": {
            "J_life": {"mean": 0.0412},
            "min_epoch_score": {"mean": 0.0321},
            "flip_240": {"mean": 0.0211},
            "in_band_frac": {"mean": 0.885},
            "satiety_selectivity": {"mean": 0.512},
        }
    }
    for k in brain.T5_ABLATION_ORDER:
        dummy_ab[k] = {"delta_vs_full": {"diff_mean": -0.015, "p_exact": 0.002}}
    rec = {
        "config": {"arm": "t5_fish_lif_chem3d", "seed": 0},
        "train": {"best_val_score": 0.045, "train_wall_sec": 1234.5},
        "final": {
            "ablations": dummy_ab,
            "extended": {
                "brain_scaling": {"N192": {"J_life": {"mean": 0.035}}, "N384": {"J_life": {"mean": 0.041}}, "N768": {"J_life": {"mean": 0.039}}},
                "lifetime_2x": {"J_life": {"mean": 0.038}},
                "lesion_25pct": {"summary": {"J_life": {"mean": 0.039}}, "retention_pct": 94.6},
            },
        },
    }
    md = suite.format_t5_suite_markdown([rec])
    assert "t5_fish_lif_chem3d" in md
    assert "94.6%" in md
