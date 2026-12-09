"""Offline CPU unit tests for T2 (thetrybe v2) slow-vortex + exploration noise + trial-scale eligibility."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import t2_slow_vortex as t2  # noqa: E402
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


def test_t2_genome_decode_scaling_and_finiteness() -> None:
    center = t2.make_t2_init_center()
    batch = torch.stack([center, center - 8.0, center + 8.0], dim=0)
    dec = t2.decode_t2_genome(batch, max_d=16, max_lsyn=0.25)
    assert all(torch.isfinite(v).all().item() for v in dec.values())
    assert bool((dec["d_ticks"] >= 2).all().item()) and bool((dec["d_ticks"] <= 16).all().item())
    assert bool((dec["w_scale"] > dec["sigma_w0"]).all().item())
    assert bool((dec["l_syn"] <= 0.25 + 1e-6).all().item())
    assert torch.allclose(dec["eta_th"] * dec["d_ticks"].to(torch.float32), dec["eta_th_trial"], atol=1e-6)
    assert torch.allclose(dec["c_f_pos"], dec["c_f_pos_ss"] * dec["nu"], atol=1e-6)
    assert torch.allclose(dec["c_f_neg"], dec["c_f_neg_ss"] * dec["nu"], atol=1e-6)
    assert float(dec["c_f_pos_ss"][1].item()) < 0.0 < float(dec["c_f_pos_ss"][2].item())


def test_t2_closed_box_geometry_and_wall_zero() -> None:
    cpu = torch.device("cpu")
    g = t2.make_t2_init_center()[None, :]
    st, gm = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    assert gm["s_to_m_shortcuts"] == 0

    stream = t2.build_t1_stream("mirror_s_long", [101], split="dev", era_len=16, device=cpu)
    res = t2.run_t2_rollout(state=st, geom=gm, stream=stream, use_noise=True, fluid_substeps=1, record_traces=True)
    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert math.isfinite(res["flow_diag"]["curl_rms"]) and res["flow_diag"]["curl_rms"] > 0.0

    st_zf, gm_zf = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t2.run_t2_rollout(state=st_zf, geom=gm_zf, stream=stream, zero_force=True)
    for k in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel"):
        assert float(st_zf[k].abs().max().item()) == 0.0, k


def test_t2_causal_switches_and_exploration_noise() -> None:
    cpu = torch.device("cpu")
    g = t2.make_t2_init_center()[None, :]
    stream_s = t2.build_t1_stream("mirror_s_long", [101], split="dev", era_len=16, device=cpu)

    # 1. plastic=False leaves W unchanged
    st_np, gm_np = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    w0 = st_np["W"].clone()
    t2.run_t2_rollout(state=st_np, geom=gm_np, stream=stream_s, plastic=False)
    assert float((st_np["W"] - w0).abs().max().item()) == 0.0

    # 2. frozen_fluid keeps fluid state zero
    st_ff, gm_ff = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t2.run_t2_rollout(state=st_ff, geom=gm_ff, stream=stream_s, frozen_fluid=True)
    for k in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel"):
        assert float(st_ff[k].abs().max().item()) == 0.0, k

    # 3. use_noise=True changes neural activity / plasticity compared to use_noise=False
    st_n1, gm_n1 = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    st_n0, gm_n0 = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t2.run_t2_rollout(state=st_n1, geom=gm_n1, stream=stream_s, use_noise=True, noise_seed=777)
    t2.run_t2_rollout(state=st_n0, geom=gm_n0, stream=stream_s, use_noise=False)
    assert float((st_n1["W"] - st_n0["W"]).abs().max().item()) > 1e-4

    # 4. explicit shuffled_rewards alters final weights vs normal rewards
    st_r1, gm_r1 = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    st_rs, gm_rs = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    shuf = torch.full((stream_s.total_ticks, stream_s.b_unit), stream_s.r_miss, dtype=torch.float32)
    t2.run_t2_rollout(state=st_r1, geom=gm_r1, stream=stream_s, use_noise=False)
    t2.run_t2_rollout(state=st_rs, geom=gm_rs, stream=stream_s, use_noise=False, shuffled_rewards=shuf)
    assert float((st_r1["W"] - st_rs["W"]).abs().max().item()) > 1e-4

    # 5. omit_cue1 alters state on mirror_a
    stream_a = t2.build_t1_stream("mirror_a", [101], split="dev", era_len=20, device=cpu)
    st_a1, gm_a1 = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    st_a2, gm_a2 = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t2.run_t2_rollout(state=st_a1, geom=gm_a1, stream=stream_a, omit_cue1=False, use_noise=False, record_traces=True)
    t2.run_t2_rollout(state=st_a2, geom=gm_a2, stream=stream_a, omit_cue1=True, use_noise=False, record_traces=True)
    assert float((st_a1["vel"] - st_a2["vel"]).abs().max().item()) > 0.0


def test_t2_dual_perm_equivariance_and_paired_crn() -> None:
    cpu = torch.device("cpu")
    g = t2.make_t2_init_center()[None, :]
    st_a, gm_a = t2.init_t2_batch(raw_genomes=g, birth_seeds=[5103], device=cpu)
    perm_mid = torch.randperm(int(gm_a["n_mid"]), generator=torch.Generator(device="cpu").manual_seed(99))
    st_b, gm_b = t2.permute_t2_state_and_params(st_a, gm_a, perm_mid)

    stream = t2.build_t1_stream("mirror_s_long", [101], split="dev", era_len=16, device=cpu)
    r_a = t2.run_t2_rollout(state=st_a, geom=gm_a, stream=stream, use_noise=False, record_traces=True)
    r_b = t2.run_t2_rollout(state=st_b, geom=gm_b, stream=stream, use_noise=False, record_traces=True)
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_p"] - st_b["grid_p"]).abs().max().item()) < 1e-5
    assert float((st_a["h"][:, perm_mid] - st_b["h"][:, : gm_a["n_mid"]]).abs().max().item()) < 1e-5
    assert float((st_a["vel"][:, perm_mid, :] - st_b["vel"][:, : gm_a["n_mid"], :]).abs().max().item()) < 1e-5

    # Paired CRN determinism: identical halves share identical trajectories & final W
    g2 = torch.stack([t2.make_t2_init_center(), t2.make_t2_init_center()], dim=0)
    st_p, gm_p = t2.init_t2_batch(raw_genomes=g2, birth_seeds=[5201, 5201], device=cpu)
    r_p1 = t2.run_t2_rollout(state=st_p, geom=gm_p, stream=stream, use_noise=True, noise_seed=888, paired_halves=True, record_traces=True)
    assert float((st_p["W"][0] - st_p["W"][1]).abs().max().item()) == 0.0
    assert int((r_p1["rec_ht"][:, 0] != r_p1["rec_ht"][:, 1]).sum().item()) == 0

    st_p2, gm_p2 = t2.init_t2_batch(raw_genomes=g2, birth_seeds=[5201, 5201], device=cpu)
    t2.run_t2_rollout(state=st_p2, geom=gm_p2, stream=stream, use_noise=True, noise_seed=888, paired_halves=True, record_traces=False)
    assert float((st_p["W"] - st_p2["W"]).abs().max().item()) == 0.0


def test_t2_both_worlds_ablation_runner() -> None:
    cpu = torch.device("cpu")
    g = t2.make_t2_init_center()
    for world_tag in ("mirror_s_long", "mirror_a"):
        abls = t2.evaluate_t2_with_ablations(
            raw_genome=g,
            world_tag=world_tag,
            era_len=16,
            eval_seeds=list(EVAL_WORLD_SEEDS[:2]),
            n_mid=64,
            k_syn=16,
            max_d=8,
            max_lsyn=0.0,
            fluid_substeps=1,
            eval_reps=1,
            device=cpu,
        )
        assert math.isfinite(abls["full"]["late3_mean_acc"]["mean"])
        assert math.isfinite(abls["frozen_fluid"]["delta_vs_full"]["diff_mean"])
        assert math.isfinite(abls["zero_force"]["delta_vs_full"]["diff_mean"])
        assert math.isfinite(abls["no_noise"]["delta_vs_full"]["diff_mean"])
        assert math.isfinite(abls["no_plasticity"]["commit_acc"]["mean"])
        assert math.isfinite(abls["shuffled_reward"]["commit_acc"]["mean"])
        if world_tag == "mirror_a":
            assert "omit_cue1" in abls
            assert math.isfinite(abls["omit_cue1"]["delta_vs_full"]["diff_mean"])
        else:
            assert "omit_cue1" not in abls


def test_t2_shade_train_and_cli_checkpoint(tmp_path: Path) -> None:
    tr = t2.train_t2_shade(
        world_tag="mirror_a",
        train_seed=0,
        evo_gens=2,
        n_pop=4,
        n_dev=1,
        era_len=12,
        n_mid=32,
        k_syn=8,
        max_d=4,
        max_lsyn=0.0,
        fluid_substeps=1,
        device=torch.device("cpu"),
    )
    assert math.isfinite(float(tr["best_val_score"]))
    assert len(tr["best_raw_genome"]) == t2.T2_DIM
    assert len(tr["trace"]) >= 1

    out_dir = tmp_path / "t2_cli"
    cmd = [
        sys.executable,
        "-B",
        str(LAB_DIR / "t2_slow_vortex.py"),
        "--mode", "fast",
        "--world", "mirror_a",
        "--gens", "1",
        "--n-pop", "4",
        "--era-len", "16",
        "--n-mid", "32",
        "--k-syn", "8",
        "--max-d", "4",
        "--out-dir", str(out_dir),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Saved training checkpoint to" in proc.stdout
    assert "RESULT full_late3=" in proc.stdout
    assert "no_noise_delta=" in proc.stdout
    assert "omit_cue1=" in proc.stdout

    ckpt_path = out_dir / "t2_fast_mirror_a_s0.json"
    assert ckpt_path.is_file()
    payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert payload["ablations"] is not None
    assert "no_noise" in payload["ablations"]
