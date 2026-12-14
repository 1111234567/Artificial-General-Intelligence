"""Offline CPU unit tests for T4 pure-FP32 NVRTC CUDA source, Gumbel/pack roundtrip & suite CLI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import t4_nvrtc_kernel as t4_cuda  # noqa: E402
import t4_vascular_router as t4  # noqa: E402


@pytest.mark.parametrize("k_syn,tpn,reg_wek,bt", [(16, 2, 1, 384), (16, 2, 0, 384), (8, 1, 1, 256), (32, 4, 1, 768)])
@pytest.mark.parametrize("plastic", [0, 1])
@pytest.mark.parametrize("frozen_fluid", [0, 1])
def test_t4_cuda_source_pure_fp32_and_symbols(
    k_syn: int,
    tpn: int,
    reg_wek: int,
    bt: int,
    plastic: int,
    frozen_fluid: int,
) -> None:
    src = t4_cuda.build_t4_cuda_source(
        max_mid=192,
        k_syn=k_syn,
        tpn=tpn,
        reg_wek=reg_wek,
        block_threads=bt,
        min_blks=1,
        plastic=plastic,
        frozen_fluid=frozen_fluid,
    )
    cleaned = (
        src.replace("__constant__", "")
        .replace("__device__", "")
        .replace("__forceinline__", "")
        .replace("__noinline__", "")
        .replace("__shared__", "")
        .replace("__global__", "")
        .replace("__restrict__", "")
        .replace("__launch_bounds__", "")
        .replace("__syncthreads", "")
        .replace("__shfl_xor_sync", "")
        .replace("__shfl_sync", "")
        .replace("__shfl_down_sync", "")
        .replace("__float_as_int", "")
        .replace("__ldg", "")
    )
    assert "__" not in cleaned
    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")
    assert "__expf" not in src
    assert "__fdividef" not in src
    assert "fmaf(" not in src
    assert "t4_rollout_chunk" in src
    for sym in ("mac_box_modulator_step_dev", "sh_grid_c", "sh_c_rms", "sh_alpha_read", "sh_beta_write"):
        assert sym in src


def test_t4_gumbel_pack_and_dedup_cache() -> None:
    cpu = torch.device("cpu")
    for paired in (False, True):
        n_k, b_size = 10, 6
        s_all = t4_cuda.build_t4_gumbel_stream(
            n_k=n_k, b_size=b_size, gumbel_seed=777, paired_halves=paired, device=cpu
        )
        g_b = (b_size // 2) if paired else b_size
        g_act = torch.Generator(device=cpu).manual_seed(777)
        for k in range(n_k):
            u_g = torch.rand((g_b, t4.ACTION_DIM), generator=g_act, device=cpu, dtype=torch.float32)
            ref = -torch.log(-torch.log(u_g.clamp(1e-6, 1.0 - 1e-6)))
            assert torch.equal(s_all[k], ref)

    t = torch.randn((4, 196, 16), dtype=torch.float32)
    mL, aL = t4_cuda._pack_state_mL_aL(t, n_mid=192, k_syn=16, tpn=2)
    back = t4_cuda._unpack_state_mL_aL(mL, aL, n_mid=192, k_syn=16, tpn=2)
    assert torch.equal(t, back)

    raw = t4.make_t4_init_center()[None, :].repeat(3, 1)
    raw[1, 4] = -1.2
    st, gm = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101, 5101, 5102], n_mid=192, k_syn=16, max_lsyn=0.25, device=cpu)
    assert gm["_t4_geom_dedup_valid"] is True
    assert gm["_geom_id_b"].tolist() == [0, 0, 1]
    packed = t4_cuda._pack_t4_coalesced_geometry(geom=gm, n_mid=192, k_syn=16, tpn=2)
    assert packed["syn_u4_mL"].shape[0] == 2
    assert packed["k_syn_mL"].shape[0] == 3

    perm = torch.randperm(192, generator=torch.Generator(device="cpu").manual_seed(9))
    _, gm_p = t4.permute_t4_state_and_geom(st, gm, perm)
    assert gm_p["_t4_geom_dedup_valid"] is False


def test_t4_suite_dry_run_and_layout_candidates() -> None:
    assert (2, 1, 384, 2) in t4_cuda._t4_layout_candidates(192, 16)
    res = subprocess.run(
        [sys.executable, "-B", str(LAB_DIR / "run_t4_suite.py"), "--dry-run"],
        check=True, capture_output=True, text=True,
    )
    out = res.stdout
    assert "k_syn=16 max_lsyn=0.25 mod_steps=3" in out
    assert "[DRY-RUN 1/3] t4_train_ep3_a4_s0:" in out
    assert "[DRY-RUN 3/3] t4_train_ep3_a4_s2:" in out
    assert "--eval-2400" in out
