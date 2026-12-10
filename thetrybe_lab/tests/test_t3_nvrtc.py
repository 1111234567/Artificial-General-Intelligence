"""Offline CPU unit tests for T3 NVRTC CUDA kernel, Gumbel/spectral parity, caching, and suite runner."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import run_t3_suite as suite  # noqa: E402
import t1_slow_vortex as t1  # noqa: E402
import t3_nvrtc_kernel as t3_cuda  # noqa: E402
import t3_slow_vortex as t3  # noqa: E402


def test_spectral_butterflies_match_t1_tables() -> None:
    sp = t1._get_box_spectral_tables(torch.device("cpu"))
    q_dct2 = sp["q_dct2"]
    q_dst1 = sp["q_dst1"]

    rng = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.randn((8,), generator=rng, dtype=torch.float32)

    fwd_ref = q_dct2 @ x
    fwd_btf = torch.tensor(t3_cuda._py_dct2_fwd8(x.tolist()), dtype=torch.float32)
    assert float((fwd_ref - fwd_btf).abs().max().item()) < 1e-6

    inv_ref = q_dct2.T @ fwd_ref
    inv_btf = torch.tensor(t3_cuda._py_dct2_inv8(fwd_btf.tolist()), dtype=torch.float32)
    assert float((inv_ref - inv_btf).abs().max().item()) < 1e-6
    assert float((inv_btf - x).abs().max().item()) < 1e-6

    y = torch.randn((8,), generator=rng, dtype=torch.float32)
    y[0] = 0.0
    dst_ref = q_dst1 @ y[1:]
    dst_btf = torch.tensor(t3_cuda._py_dst1_sym8(y.tolist()), dtype=torch.float32)
    assert float(dst_btf[0].item()) == 0.0
    assert float((dst_ref - dst_btf[1:]).abs().max().item()) < 1e-6


@pytest.mark.parametrize("k_syn,tpn,reg_wek,bt", [(32, 4, 1, 768), (32, 2, 0, 384), (16, 4, 1, 768), (8, 1, 1, 256), (8, 2, 1, 384)])
@pytest.mark.parametrize("plastic", [0, 1])
@pytest.mark.parametrize("frozen_fluid", [0, 1])
def test_cuda_source_generation_pure_fp32_and_balanced(
    k_syn: int,
    tpn: int,
    reg_wek: int,
    bt: int,
    plastic: int,
    frozen_fluid: int,
) -> None:
    src = t3_cuda.build_t3_cuda_source(
        max_mid=192,
        k_syn=k_syn,
        tpn=tpn,
        reg_wek=reg_wek,
        block_threads=bt,
        min_blks=1,
        plastic=plastic,
        frozen_fluid=frozen_fluid,
    )
    assert "__" not in src.replace("__constant__", "").replace("__device__", "").replace("__forceinline__", "").replace(
        "__noinline__", ""
    ).replace(
        "__shared__", ""
    ).replace("__global__", "").replace("__restrict__", "").replace("__launch_bounds__", "").replace(
        "__syncthreads", ""
    ).replace("__shfl_xor_sync", "").replace("__shfl_sync", "").replace("__shfl_down_sync", "").replace(
        "__float_as_int", ""
    ).replace("__ldg", "")
    assert src.count("{") == src.count("}")
    assert "__expf" not in src
    assert "__fdividef" not in src
    assert "c_lam_N[8]" in src and "c_lam_D[7]" in src and "c_dx_eig[7]" in src
    assert "t3_rollout_chunk" in src


def test_gumbel_stream_and_pack_unpack_roundtrip() -> None:
    cpu = torch.device("cpu")
    for paired in (False, True):
        n_k, b_size = 12, 6
        stream_all = t3_cuda.build_t3_gumbel_stream(
            n_k=n_k, b_size=b_size, gumbel_seed=999, paired_halves=paired, device=cpu
        )
        g_b = (b_size // 2) if paired else b_size
        g_act = torch.Generator(device=cpu).manual_seed(999)
        for k in range(n_k):
            u_g = torch.rand((g_b, t3.ACTION_DIM), generator=g_act, device=cpu, dtype=torch.float32)
            ref = -torch.log(-torch.log(u_g.clamp(1e-6, 1.0 - 1e-6)))
            assert torch.equal(stream_all[k], ref)

    for k_syn, tpn in ((32, 4), (32, 2), (16, 4), (8, 2)):
        t = torch.randn((5, 192 + t3.ACTION_DIM, k_syn), dtype=torch.float32)
        mL, aL = t3_cuda._pack_state_mL_aL(t, n_mid=192, k_syn=k_syn, tpn=tpn)
        back = t3_cuda._unpack_state_mL_aL(mL, aL, n_mid=192, k_syn=k_syn, tpn=tpn)
        assert torch.equal(t, back)


def test_dedup_geom_cache_and_distinct_lsyn_and_perm_bypass() -> None:
    cpu = torch.device("cpu")
    g0 = t3.make_t3_init_center()
    g1 = g0.clone()
    g1[4] = 1.5  # different l_syn with same birth_seed!
    raw = torch.stack([g0, g1, g0], dim=0)

    t3._T3_GEOM_CACHE.clear()
    st, gm = t3.init_t3_batch(raw_genomes=raw, birth_seeds=[5101, 5101, 5102], device=cpu)
    assert gm["_t3_geom_dedup_valid"] is True
    assert gm["_geom_id_b"].tolist() == [0, 0, 1]
    assert gm["_pos_tis_u"].shape[0] == 2
    assert torch.equal(gm["pos_tis"][0], gm["pos_tis"][1])
    assert not torch.allclose(gm["k_syn_hat"][0], gm["k_syn_hat"][1])

    # Coalesced packing keeps per-organism k_syn_hat separate while deduplicating syn_u4
    packed = t3_cuda._pack_t3_coalesced_geometry(geom=gm, n_mid=192, k_syn=32, tpn=4)
    assert packed["syn_u4_mL"].shape[0] == 2
    assert packed["k_syn_mL"].shape[0] == 3
    k_rt = t3_cuda._unpack_state_mL_aL(packed["k_syn_mL"], packed["k_syn_aL"], n_mid=192, k_syn=32, tpn=4)
    assert torch.equal(k_rt, gm["k_syn_hat"])

    # Permute bypasses dedup cache cleanly
    perm_mid = torch.randperm(192, generator=torch.Generator(device="cpu").manual_seed(11))
    _, gm_p = t3.permute_t3_state_and_params(st, gm, perm_mid)
    assert gm_p["_t3_geom_dedup_valid"] is False
    packed_p = t3_cuda._pack_t3_coalesced_geometry(geom=gm_p, n_mid=192, k_syn=32, tpn=4)
    assert packed_p["syn_u4_mL"].shape[0] == 3


def test_hardware_profiles_chunking_and_concurrency() -> None:
    pro6000 = SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell", major=12, minor=0, multi_processor_count=188, total_memory=96 * 1024**3)
    a100 = SimpleNamespace(name="NVIDIA A100-SXM4-40GB", major=8, minor=0, multi_processor_count=108, total_memory=40 * 1024**3)
    l4 = SimpleNamespace(name="NVIDIA L4", major=8, minor=9, multi_processor_count=58, total_memory=24 * 1024**3)
    rtx4060ti = SimpleNamespace(name="NVIDIA GeForce RTX 4060 Ti", major=8, minor=9, multi_processor_count=34, total_memory=8 * 1024**3)
    t4 = SimpleNamespace(name="Tesla T4", major=7, minor=5, multi_processor_count=40, total_memory=15 * 1024**3)

    assert t3_cuda.resolve_t3_gpu_profile("auto", pro6000) == "sm120"
    assert t3_cuda.resolve_t3_gpu_profile("auto", a100) == "a100"
    assert t3_cuda.resolve_t3_gpu_profile("auto", l4) == "l4"
    assert t3_cuda.resolve_t3_gpu_profile("auto", rtx4060ti) == "4060ti"
    assert t3_cuda.resolve_t3_gpu_profile("auto", t4) == "t4"

    assert t3_cuda.recommended_parallel_seeds(pro6000) == 3
    assert t3_cuda.recommended_parallel_seeds(a100) == 2
    assert t3_cuda.recommended_parallel_seeds(l4) == 2
    assert t3_cuda.recommended_parallel_seeds(rtx4060ti) == 1
    assert t3_cuda.recommended_parallel_seeds(t4) == 1

    assert t3_cuda.suggest_t3_chunk_trials(24, b_size=384, total_ticks=3600, platform="linux") == 3600
    wddm_ck = t3_cuda.suggest_t3_chunk_trials(24, b_size=384, total_ticks=3600, gpu_profile="4060ti", platform="win32", sm_count=34)
    assert 32 <= wddm_ck < 3600


def test_suite_runner_dry_run_and_colab_notebook(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        "-B",
        str(LAB_DIR / "run_t3_suite.py"),
        "--dry-run",
        "--out-dir", str(tmp_path / "runs"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[DRY-RUN 1/6] t3_train_mirror_a_s0:" in proc.stdout
    assert "[DRY-RUN 6/6] t3_train_mirror_s_long_s2:" in proc.stdout

    nb = json.loads((LAB_DIR / "t3_colab_gpu.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 6
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "--mode parity" in all_src
    assert "run_t3_suite.py" in all_src
