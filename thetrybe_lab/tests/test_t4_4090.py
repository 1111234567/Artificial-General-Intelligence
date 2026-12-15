"""Offline CPU unit tests for `t4_autodl_4090.py` and RTX 4090 GPU profile helpers."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import t3_nvrtc_kernel as t3_cuda  # noqa: E402
import t4_autodl_4090 as autodl4090  # noqa: E402
import t4_nvrtc_kernel as t4_cuda  # noqa: E402


def _make_synthetic_ablation_block(
    *,
    full_mean: float,
    min_ep_mean: float,
    sw_mean: float,
    frozen_diff: float,
    no_rd_diff: float,
    no_wr_diff: float,
    no_mod_diff: float,
    omit_ctx_diff: float,
    no_plast_mean: float,
    omit_sens_mean: float,
    curl_rms: float,
    c_rms_mean: float,
) -> dict[str, object]:
    def _stat(v: float) -> dict[str, object]:
        return {"n": 20, "mean": v, "std": 0.05}

    def _paired(diff: float, p_val: float = 0.001) -> dict[str, object]:
        return {
            "summary": {"mix_exam_acc": _stat(full_mean + diff)},
            "delta_vs_full": {"n": 20, "diff_mean": diff, "p_exact": p_val},
        }

    return {
        "full": {
            "mix_exam_acc": _stat(full_mean),
            "ep0_mix_acc": _stat(full_mean + 0.02),
            "ep1_mix_acc": _stat(full_mean - 0.01),
            "ep2_mix_acc": _stat(full_mean - 0.01),
            "mix_exam_min_ep_acc": _stat(min_ep_mean),
            "ep_switch_acc": _stat(sw_mean),
            "dead_motor_frac": 0.0,
            "flow_diag": {
                "curl_rms": curl_rms,
                "c_rms_mean": c_rms_mean,
                "g_read_std": 0.12,
                "g_write_std": 0.18,
            },
        },
        "frozen_fluid": _paired(frozen_diff, 1e-4),
        "no_read_gate": _paired(no_rd_diff, 2e-4),
        "no_write_gate": _paired(no_wr_diff, 5e-4),
        "no_fwd_flow": _paired(-0.02, 0.01),
        "no_modulator": _paired(no_mod_diff, 3e-4),
        "no_advect_c": _paired(-0.03, 0.005),
        "zero_force": _paired(-0.01, 0.04),
        "omit_ctx": _paired(omit_ctx_diff, 1e-5),
        "omit_cue1": _paired(-0.12, 1e-5),
        "no_plasticity": {"mix_exam_acc": _stat(no_plast_mean)},
        "shuffled_reward": {"mix_exam_acc": _stat(0.25)},
        "omit_sensory": {"mix_exam_acc": _stat(omit_sens_mean)},
    }


def test_t4_4090_gpu_profiles_and_parallel_seeds() -> None:
    pro6000 = SimpleNamespace(
        name="NVIDIA RTX PRO 6000 Blackwell",
        major=12,
        minor=0,
        multi_processor_count=188,
        total_memory=96 * 1024**3,
    )
    rtx4090 = SimpleNamespace(
        name="NVIDIA GeForce RTX 4090",
        major=8,
        minor=9,
        multi_processor_count=128,
        total_memory=24 * 1024**3,
    )
    rtx4090d = SimpleNamespace(
        name="NVIDIA GeForce RTX 4090 D",
        major=8,
        minor=9,
        multi_processor_count=114,
        total_memory=24 * 1024**3,
    )
    rtx4090d_anon = SimpleNamespace(
        name="NVIDIA Ada Lovelace GPU",
        major=8,
        minor=9,
        multi_processor_count=114,
        total_memory=24 * 1024**3,
    )
    l4 = SimpleNamespace(
        name="NVIDIA L4",
        major=8,
        minor=9,
        multi_processor_count=58,
        total_memory=24 * 1024**3,
    )
    rtx4060ti = SimpleNamespace(
        name="NVIDIA GeForce RTX 4060 Ti",
        major=8,
        minor=9,
        multi_processor_count=34,
        total_memory=8 * 1024**3,
    )

    assert "4090" in t4_cuda.ALL_T4_GPU_PROFILES
    assert t4_cuda.resolve_t4_gpu_profile("auto", rtx4090) == "4090"
    assert t4_cuda.resolve_t4_gpu_profile("4090", rtx4090) == "4090"
    assert t4_cuda.resolve_t4_gpu_profile("auto", rtx4090d) == "4090"
    assert t4_cuda.resolve_t4_gpu_profile("auto", rtx4090d_anon) == "4090"
    assert t4_cuda.resolve_t4_gpu_profile("auto", l4) == "l4"
    assert t4_cuda.resolve_t4_gpu_profile("auto", rtx4060ti) == "4060ti"
    assert t4_cuda.resolve_t4_gpu_profile("auto", pro6000) == "sm120"

    assert t4_cuda.recommended_parallel_seeds(rtx4090) == 2
    assert t4_cuda.recommended_parallel_seeds(rtx4090d) == 2
    assert t4_cuda.recommended_parallel_seeds(rtx4090d_anon) == 2
    assert t4_cuda.recommended_parallel_seeds(l4) == 2
    assert t4_cuda.recommended_parallel_seeds(rtx4060ti) == 1
    assert t4_cuda.recommended_parallel_seeds(pro6000) == 3

    assert t3_cuda.suggest_t3_chunk_trials(24, b_size=768, total_ticks=7200, gpu_profile="4090", platform="linux") == 7200
    wddm_4090 = t3_cuda.suggest_t3_chunk_trials(24, b_size=768, total_ticks=7200, gpu_profile="4090", platform="win32")
    assert 32 <= wddm_4090 < 7200


def test_t4_autodl_pack_deterministic_and_isolated_unpack_import(tmp_path: Path) -> None:
    pack1 = tmp_path / "pack1"
    pack2 = tmp_path / "pack2"
    script_path = str(LAB_DIR / "t4_autodl_4090.py")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    for pd in (pack1, pack2):
        subprocess.run(
            [sys.executable, "-B", script_path, "--mode", "pack", "--pack-dir", str(pd)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

    tar1 = pack1 / "thetrybe_t4_4090_pack.tar.gz"
    tar2 = pack2 / "thetrybe_t4_4090_pack.tar.gz"
    manifest1 = json.loads((pack1 / "manifest.json").read_text(encoding="utf-8"))
    manifest2 = json.loads((pack2 / "manifest.json").read_text(encoding="utf-8"))
    guide1 = (pack1 / "AUTODL_4090_LAUNCH_COMMANDS.md").read_text(encoding="utf-8")

    assert tar1.is_file() and tar2.is_file()
    assert tar1.read_bytes() == tar2.read_bytes()
    assert manifest1["archive_sha256"] == manifest2["archive_sha256"]
    assert manifest1["sha256"] == manifest1["archive_sha256"]
    assert manifest1["archive_size_bytes"] == tar1.stat().st_size

    assert "AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache" in guide1
    assert "--mode preflight" in guide1
    assert "--mode run" in guide1
    assert "--mode summary" in guide1

    with tarfile.open(tar1, "r:gz") as tf:
        members = tf.getnames()

    assert all("\\" not in m for m in members)
    py_members = [m for m in members if m.endswith(".py")]
    assert py_members == sorted(py_members)
    assert manifest1["file_list"] == py_members
    assert len(manifest1["files"]) == len(py_members)
    for entry in manifest1["files"]:
        assert entry["size_bytes"] > 0
        assert len(entry["sha256"]) == 64

    for req in (
        "thetrybe_lab/t4_autodl_4090.py",
        "thetrybe_lab/run_t4_suite.py",
        "thetrybe_lab/t4_vascular_router.py",
        "thetrybe_lab/t4_nvrtc_kernel.py",
        "thetrybe_lab/t4_meta_ga.py",
        "thetrybe_lab/t1_slow_vortex.py",
        "experiments/genomic_agent/world.py",
    ):
        assert req in members

    for m in members:
        parts = m.split("/")
        assert "tests" not in parts
        assert "__pycache__" not in parts
        assert ".git" not in parts
        assert not any(p.startswith("runs") for p in parts)
        assert not Path(m).name.startswith("test_")

    unpack_dir = tmp_path / "unpack"
    unpack_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar1, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(unpack_dir, filter="data")
        else:
            tf.extractall(unpack_dir)

    sub_env = os.environ.copy()
    sub_env.pop("AGI_REPO_ROOT", None)
    sub_env.pop("PYTHONPATH", None)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""

    probe_code = (
        "import json, sys; from pathlib import Path; "
        "sys.path.insert(0, str((Path.cwd() / 'thetrybe_lab').resolve())); "
        "import t4_autodl_4090, t4_vascular_router; "
        "print(json.dumps({"
        "'autodl_file': str(Path(t4_autodl_4090.__file__).resolve()), "
        "'router_file': str(Path(t4_vascular_router.__file__).resolve()), "
        "'repo_root': str(t4_vascular_router.AGI_REPO_ROOT.resolve()), "
        "'dim': int(t4_vascular_router.T4_DIM)"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        cwd=str(unpack_dir),
        env=sub_env,
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(proc.stdout.strip())
    unpack_res = str(unpack_dir.resolve())
    assert info["autodl_file"].startswith(unpack_res)
    assert info["router_file"].startswith(unpack_res)
    assert info["repo_root"] == unpack_res
    assert info["dim"] == 22


def test_t4_autodl_dry_run_resume_and_summary(tmp_path: Path) -> None:
    script_path = str(LAB_DIR / "t4_autodl_4090.py")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    out_dir = tmp_path / "runs"
    cache_dir = tmp_path / "nvrtc_cache"
    res = subprocess.run(
        [
            sys.executable,
            "-B",
            script_path,
            "--mode", "run",
            "--dry-run",
            "--gpus", "0,1",
            "--seeds", "0,1,2",
            "--out-dir", str(out_dir),
            "--cache-dir", str(cache_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    out = res.stdout
    assert "gpu_slots=['0', '1']" in out
    assert "[DRY-RUN 1/3] t4_train_ep3_a4_s0" in out
    assert "[DRY-RUN 2/3] t4_train_ep3_a4_s1" in out
    assert "[DRY-RUN 3/3] t4_train_ep3_a4_s2" in out
    assert "t4_vascular_router.py --mode train" in out
    assert "--eval-2400" in out

    res_no24 = subprocess.run(
        [
            sys.executable,
            "-B",
            script_path,
            "--mode", "run",
            "--dry-run",
            "--gpus", "0",
            "--seeds", "0",
            "--no-eval-2400",
            "--out-dir", str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "--eval-2400" not in res_no24.stdout

    # Resume gate checks
    j_missing = tmp_path / "missing.json"
    assert autodl4090.is_t4_job_completed(j_missing, no_eval_2400=False) is False

    j_partial = tmp_path / "partial.json"
    j_partial.write_text(json.dumps({"ablations_1200": {"full": {}}, "ablations_2400": None}), encoding="utf-8")
    assert autodl4090.is_t4_job_completed(j_partial, no_eval_2400=False) is False
    assert autodl4090.is_t4_job_completed(j_partial, no_eval_2400=True) is True

    j_full = tmp_path / "full.json"
    j_full.write_text(json.dumps({"ablations_1200": {"full": {}}, "ablations_2400": {"full": {}}}), encoding="utf-8")
    assert autodl4090.is_t4_job_completed(j_full, no_eval_2400=False) is True

    # Synthetic summary fixtures
    out_dir.mkdir(parents=True, exist_ok=True)
    pf_fixture = {
        "schema": "thetrybe_t4_stage0_preflight_v1",
        "status": "passed",
        "gpu": "NVIDIA GeForce RTX 4090 (sm_89)",
        "profile": "4090",
        "cuda_attrs": {
            "k_syn": 16,
            "block_threads": 384,
            "tpn": 2,
            "reg_wek": 1,
            "num_regs": 76,
            "shared_bytes": 12288,
            "local_spill_bytes": 0,
            "active_blks_per_sm": 2,
        },
        "bench": {
            "gen_sec": 0.42,
            "est_360g_1seed_min": 2.52,
            "est_360g_1seed_rmb": 0.0882,
            "est_360g_3seeds_rmb": 0.2646,
        },
    }
    (out_dir / "stage0_preflight.json").write_text(json.dumps(pf_fixture, indent=2), encoding="utf-8")

    seed_specs = [
        (0, 0.70, 0.80, 0.84, 1.2, 2.0),
        (1, 0.75, 0.84, 0.88, 1.4, 2.2),
        (2, 0.80, 0.88, 0.92, 1.6, 2.4),
    ]
    for seed, bv, f12, f24, curl, crms in seed_specs:
        rec = {
            "config": {"world": "ep3_a4", "seed": seed},
            "train": {"best_val_score": bv, "train_wall_sec": 150.0 + seed * 10.0},
            "ablations_1200": _make_synthetic_ablation_block(
                full_mean=f12,
                min_ep_mean=f12 - 0.06,
                sw_mean=f12 - 0.03,
                frozen_diff=-0.20,
                no_rd_diff=-0.10,
                no_wr_diff=-0.08,
                no_mod_diff=-0.11,
                omit_ctx_diff=-0.18,
                no_plast_mean=0.25,
                omit_sens_mean=0.0,
                curl_rms=curl,
                c_rms_mean=crms,
            ),
            "ablations_2400": _make_synthetic_ablation_block(
                full_mean=f24,
                min_ep_mean=f24 - 0.05,
                sw_mean=f24 - 0.02,
                frozen_diff=-0.22,
                no_rd_diff=-0.12,
                no_wr_diff=-0.09,
                no_mod_diff=-0.13,
                omit_ctx_diff=-0.20,
                no_plast_mean=0.25,
                omit_sens_mean=0.0,
                curl_rms=curl + 0.1,
                c_rms_mean=crms + 0.1,
            ),
        }
        (out_dir / f"t4_train_ep3_a4_s{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

    sum_res = subprocess.run(
        [sys.executable, "-B", script_path, "--mode", "summary", "--out-dir", str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "ablations_1200" in sum_res.stdout
    assert "ablations_2400" in sum_res.stdout

    sum_json = json.loads((out_dir / "t4_suite_summary.json").read_text(encoding="utf-8"))
    readme_txt = (out_dir / "README.md").read_text(encoding="utf-8")

    assert sum_json["n_runs"] == 3
    assert sum_json["stage0_preflight"]["profile"] == "4090"

    w12 = sum_json["ablations_1200"]["by_world"]["ep3_a4"]
    w24 = sum_json["ablations_2400"]["by_world"]["ep3_a4"]
    assert math.isclose(w12["full"]["mean"], 0.84, abs_tol=1e-5)
    assert math.isclose(w12["full"]["std"], 0.04, abs_tol=1e-5)
    assert math.isclose(w24["full"]["mean"], 0.88, abs_tol=1e-5)
    assert math.isclose(w24["full"]["std"], 0.04, abs_tol=1e-5)
    assert math.isclose(w24["paired"]["frozen_fluid"]["diff_mean"]["mean"], -0.22, abs_tol=1e-5)

    assert "## Stage 0 Preflight" in readme_txt
    assert "## ablations_1200" in readme_txt
    assert "## ablations_2400" in readme_txt
    assert "mean±std (n=3)" in readme_txt
    assert "0.8400 ± 0.0400" in readme_txt
    assert "0.8800 ± 0.0400" in readme_txt


def test_t4_autodl_preflight_mocked_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    import t4_vascular_router as t4

    fake_props = SimpleNamespace(
        name="NVIDIA GeForce RTX 4090",
        major=8,
        minor=9,
        multi_processor_count=128,
        total_memory=24 * 1024**3,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx=0: fake_props)
    monkeypatch.setattr(torch.cuda, "device", lambda idx=0: None, raising=False)
    monkeypatch.setattr(t4_cuda, "enforce_pure_fp32", lambda: None)

    compiled: list[tuple[int, bool, bool]] = []

    def _fake_compile(*, n_mid: int, k_syn: int, plastic: bool, frozen_fluid: bool, gpu_profile: str = "auto", strict_fp32: bool = True):
        compiled.append((k_syn, plastic, frozen_fluid))
        attrs = {
            "profile": "4090",
            "sm": "sm_89",
            "sm_count": 128,
            "tpn": 2 if k_syn == 16 else 1,
            "reg_wek": 1,
            "block_threads": 384 if k_syn == 16 else 256,
            "shared_bytes": 12288,
            "local_spill_bytes": 0,
            "num_regs": 76,
            "active_blks_per_sm": 2,
        }
        return None, None, attrs

    parity_calls: list[dict[str, object]] = []

    def _fake_parity(**kw):
        parity_calls.append(dict(kw))
        return {
            "ep3_a4/full_clamped": {"hit_diff": 0, "cm_diff": 0, "max_diff": 2.5e-4, "spill_bytes": 0, "active_blks_per_sm": 2}
        }

    monkeypatch.setattr(t4_cuda, "compile_t4_nvrtc_kernel", _fake_compile)
    monkeypatch.setattr(t4_cuda, "verify_t4_cuda_parity", _fake_parity)
    monkeypatch.setattr(
        t4_cuda,
        "bench_t4_cuda_gen",
        lambda **kw: {
            "gpu": "NVIDIA GeForce RTX 4090",
            "profile": "4090",
            "sm_count": 128,
            "recommended_parallel_seeds": 2,
            "gen_sec": 0.5,
            "est_360g_1seed_min": 3.0,
            "cuda_attrs": {"active_blks_per_sm": 2},
        },
    )
    monkeypatch.setattr(
        t4,
        "run_t4_smoke_checks",
        lambda **kw: {
            "world": "ep3_a4",
            "backend": "cuda",
            "smoke_sec": 0.2,
            "s_to_m_shortcuts": 0,
            "omit_sensory_max": 0.0,
            "flow_diag": {"curl_rms": 1.25},
            "perm_h_diff": float("nan"),
        },
    )

    out_dir = tmp_path / "pf_out"
    cache_dir = tmp_path / "nvrtc_cache"
    rep = autodl4090.run_preflight(out_dir=out_dir, gpu_profile="auto", cache_dir=cache_dir)

    assert (16, True, False) in compiled
    assert (16, True, True) in compiled
    assert (16, False, False) in compiled
    assert (16, False, True) in compiled
    assert (8, True, False) in compiled
    assert len(compiled) == 5

    assert rep["profile"] == "4090"
    assert len(parity_calls) == 1
    assert parity_calls[0].get("tol") == 2e-3
    assert math.isclose(rep["bench"]["est_360g_1seed_rmb"], 0.105, rel_tol=1e-6)
    assert math.isclose(rep["bench"]["est_360g_3seeds_rmb"], 0.315, rel_tol=1e-6)

    saved = json.loads((out_dir / "stage0_preflight.json").read_text(encoding="utf-8"))
    assert saved["status"] == "passed"
    assert saved["gates"]["smoke_checks"]["perm_h_diff"] is None

    monkeypatch.setattr(
        t4_cuda,
        "verify_t4_cuda_parity",
        lambda **kw: {
            "ep3_a4/full_clamped": {"hit_diff": 0, "cm_diff": 0, "max_diff": 3.0e-3, "spill_bytes": 0, "active_blks_per_sm": 2}
        },
    )
    with pytest.raises(AssertionError, match="Gate 2 FAIL"):
        autodl4090.run_preflight(out_dir=out_dir, gpu_profile="auto", cache_dir=cache_dir)


def test_t4_autodl_run_suite_resume_and_failure_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "run_out"
    cache_dir = tmp_path / "run_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed 0 is complete (has both ablations_1200 and ablations_2400); Seed 1 only has ablations_1200; Seed 2 is missing.
    (out_dir / "t4_train_ep3_a4_s0.json").write_text(
        json.dumps({"config": {"world": "ep3_a4", "seed": 0}, "ablations_1200": {"full": {}}, "ablations_2400": {"full": {}}}),
        encoding="utf-8",
    )
    (out_dir / "t4_train_ep3_a4_s1.json").write_text(
        json.dumps({"config": {"world": "ep3_a4", "seed": 1}, "ablations_1200": {"full": {}}}),
        encoding="utf-8",
    )

    calls: list[tuple[str, str]] = []

    def _fake_logged(*, label: str, cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path, io_lock) -> int:
        calls.append((label, env.get("CUDA_VISIBLE_DEVICES", "")))
        if label.endswith("_s2"):
            return 2
        return 0

    monkeypatch.setattr(autodl4090, "_run_subprocess_logged", _fake_logged)

    args = autodl4090.build_arg_parser().parse_args(
        [
            "--mode", "run",
            "--gpus", "0,1",
            "--seeds", "0,1,2",
            "--resume",
            "--out-dir", str(out_dir),
            "--cache-dir", str(cache_dir),
        ]
    )

    with pytest.raises(SystemExit) as exc_info:
        autodl4090.run_suite(args)
    assert exc_info.value.code == 1

    labels = [lbl for lbl, _ in calls]
    assert "stage0_preflight" in labels
    assert "t4_train_ep3_a4_s0" not in labels
    assert "t4_train_ep3_a4_s1" in labels
    assert "t4_train_ep3_a4_s2" in labels
    assert (out_dir / "t4_suite_summary.json").is_file()
    assert (out_dir / "README.md").is_file()


def test_t4_modulator_advection_uniform_wall_conservation() -> None:
    import torch
    import t4_vascular_router as t4

    cpu = torch.device("cpu")
    b = 2
    c_grid = torch.ones((b, t4.MAC_N, t4.MAC_N, t4.MAC_N), dtype=torch.float32, device=cpu)
    rng = torch.Generator(device="cpu").manual_seed(20261215)
    bg_vx = 0.35 * torch.randn((b, t4.MAC_N, t4.MAC_N, t4.MAC_N), generator=rng, dtype=torch.float32, device=cpu)
    bg_vy = 0.35 * torch.randn((b, t4.MAC_N, t4.MAC_N, t4.MAC_N), generator=rng, dtype=torch.float32, device=cpu)
    bg_vz = 0.35 * torch.randn((b, t4.MAC_N, t4.MAC_N, t4.MAC_N), generator=rng, dtype=torch.float32, device=cpu)
    # Closed-box normal velocity boundary (`vx[:,0]=0, vy[:,:,0]=0, vz[:,:,:,0]=0`)
    bg_vx[:, 0, :, :] = 0.0
    bg_vy[:, :, 0, :] = 0.0
    bg_vz[:, :, :, 0] = 0.0

    mu_diff_c = torch.tensor([0.05, 0.12], dtype=torch.float32, device=cpu)
    mu_adv = torch.tensor([0.4, 1.1], dtype=torch.float32, device=cpu)

    c_cur = c_grid.clone()
    for _ in range(5):
        c_cur = t4.mac_box_modulator_step(
            c_grid=c_cur,
            bg_vx=bg_vx,
            bg_vy=bg_vy,
            bg_vz=bg_vz,
            inj_grid=None,
            gamma_step=0.0,
            mu_diff_c=mu_diff_c,
            mu_adv=mu_adv,
            advect=True,
        )

    assert float((c_cur - 1.0).abs().max().item()) < 1e-6
    assert float((c_cur[:, :, :, 0] - 1.0).abs().max().item()) < 1e-6
    assert float((c_cur[:, :, :, t4.MAC_N - 1] - 1.0).abs().max().item()) < 1e-6


