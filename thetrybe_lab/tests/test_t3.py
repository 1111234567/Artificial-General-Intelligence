"""Offline CPU unit tests for T3 (thetrybe v3 — Route 1A): dual-role slow-vortex + advected volumetric echo."""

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

import t3_slow_vortex as t3  # noqa: E402
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


def test_t3_genome_decode_scaling_and_w_no_double_invz() -> None:
    center = t3.make_t3_init_center()
    batch = torch.stack([center, center - 8.0, center + 8.0], dim=0)
    dec = t3.decode_t3_genome(batch, max_d=24, max_lsyn=0.25)
    assert all(torch.isfinite(v).all().item() for v in dec.values())
    assert bool((dec["d_ticks"] >= 2).all().item()) and bool((dec["d_ticks"] <= 24).all().item())
    assert bool((dec["l_syn"] <= 0.25 + 1e-6).all().item())
    assert float(dec["c_f"][1].item()) < 0.0 < float(dec["c_f"][2].item())

    # Regression test: W must NOT be shrunk by a second inv_z factor (~1/sqrt(k_syn))
    cpu = torch.device("cpu")
    st, gm = t3.init_t3_batch(raw_genomes=center[None, :], birth_seeds=[5101], n_mid=192, k_syn=32, device=cpu)
    w_std = float(st["W"].std().item())
    sig = float(gm["sigma_w0"].item())
    assert abs(w_std - sig) < 0.10 * sig, f"Expected W std ~ sigma_w0={sig}, got {w_std}"
    k_l2 = torch.sqrt((gm["k_syn_hat"] ** 2).sum(dim=-1))
    assert torch.allclose(k_l2, torch.ones_like(k_l2), atol=1e-5)


def test_t3_closed_box_wall_zero_and_zero_dark_self_excitation() -> None:
    cpu = torch.device("cpu")
    g = t3.make_t3_init_center()[None, :]
    st, gm = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    assert gm["s_to_m_shortcuts"] == 0

    stream = t3.build_t1_stream("mirror_a", [101], split="dev", era_len=20, device=cpu)
    res = t3.run_t3_rollout(state=st, geom=gm, stream=stream, fluid_substeps=1, echo_steps=2, record_traces=True)
    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert math.isfinite(res["flow_diag"]["curl_rms"]) and res["flow_diag"]["curl_rms"] > 0.0
    assert math.isfinite(res["flow_diag"]["echo_v_rms"]) and res["flow_diag"]["echo_v_rms"] > 0.0

    # Strict zero-dark-self-excitation check
    st_os, gm_os = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    w0 = st_os["W"].clone()
    r_os = t3.run_t3_rollout(state=st_os, geom=gm_os, stream=stream, omit_sensory=True, record_traces=True)
    for k in ("u", "h", "u_bar", "vel", "vel_fb", "grid_p", "grid_vx", "grid_vy", "grid_vz"):
        assert float(st_os[k].abs().max().item()) == 0.0, k
    assert float((st_os["W"] - w0).abs().max().item()) == 0.0
    assert int(r_os["rec_ht"].sum().item()) == 0
    assert r_os["flow_diag"]["echo_v_rms"] == 0.0


def test_t3_causal_switches_and_pure_echo_mid_isolation() -> None:
    cpu = torch.device("cpu")
    g = t3.make_t3_init_center()[None, :]
    stream_a = t3.build_t1_stream("mirror_a", [101], split="dev", era_len=20, device=cpu)
    n_mid = 64

    # 1. plastic=False keeps all weights unchanged
    st_np, gm_np = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    w0 = st_np["W"].clone()
    t3.run_t3_rollout(state=st_np, geom=gm_np, stream=stream_a, plastic=False)
    assert float((st_np["W"] - w0).abs().max().item()) == 0.0

    # 2. frozen_fluid zeroes both forward fluid and echo fluid
    st_ff, gm_ff = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    r_ff = t3.run_t3_rollout(state=st_ff, geom=gm_ff, stream=stream_a, frozen_fluid=True)
    for k in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel", "vel_fb"):
        assert float(st_ff[k].abs().max().item()) == 0.0, k
    assert r_ff["flow_diag"]["echo_v_rms"] == 0.0

    # 3. zero_force zeroes forward vortex while echo still fires on READY ticks
    st_zf, gm_zf = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    r_zf = t3.run_t3_rollout(state=st_zf, geom=gm_zf, stream=stream_a, zero_force=True)
    for k in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel"):
        assert float(st_zf[k].abs().max().item()) == 0.0, k
    assert r_zf["flow_diag"]["echo_v_rms"] > 0.0

    # 4. zero_echo with mid_glob_weight=0.0 stops mid-layer updates while motor updates still proceed
    st_ne, gm_ne = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    w_ne0 = st_ne["W"].clone()
    r_ne = t3.run_t3_rollout(state=st_ne, geom=gm_ne, stream=stream_a, zero_echo=True, mid_glob_weight=0.0)
    assert r_ne["flow_diag"]["echo_v_rms"] == 0.0
    assert float((st_ne["W"][:, :n_mid] - w_ne0[:, :n_mid]).abs().max().item()) == 0.0
    assert float((st_ne["W"][:, n_mid:] - w_ne0[:, n_mid:]).abs().max().item()) > 1e-4

    # 5. no_fwd_flow keeps forward vortex nonzero while ablating readout u_flow
    st_nf, gm_nf = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    st_full, gm_full = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    t3.run_t3_rollout(state=st_nf, geom=gm_nf, stream=stream_a, no_fwd_flow=True, use_gumbel=False)
    t3.run_t3_rollout(state=st_full, geom=gm_full, stream=stream_a, no_fwd_flow=False, use_gumbel=False)
    assert float(st_nf["vel"].abs().max().item()) > 0.0
    assert float((st_nf["u"] - st_full["u"]).abs().max().item()) > 1e-5

    # 6. shuffled_rewards alters final weights
    st_r1, gm_r1 = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    st_rs, gm_rs = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    shuf = torch.full((stream_a.total_ticks, stream_a.b_unit), stream_a.r_miss, dtype=torch.float32)
    t3.run_t3_rollout(state=st_r1, geom=gm_r1, stream=stream_a, use_gumbel=False)
    t3.run_t3_rollout(state=st_rs, geom=gm_rs, stream=stream_a, use_gumbel=False, shuffled_rewards=shuf)
    assert float((st_r1["W"] - st_rs["W"]).abs().max().item()) > 1e-4

    # 7. omit_cue1 alters state on mirror_a
    st_c1, gm_c1 = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    st_c0, gm_c0 = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5101], n_mid=n_mid, k_syn=16, device=cpu)
    t3.run_t3_rollout(state=st_c1, geom=gm_c1, stream=stream_a, omit_cue1=False, use_gumbel=False)
    t3.run_t3_rollout(state=st_c0, geom=gm_c0, stream=stream_a, omit_cue1=True, use_gumbel=False)
    assert float((st_c1["vel"] - st_c0["vel"]).abs().max().item()) > 0.0


def test_t3_dual_perm_equivariance_and_paired_crn() -> None:
    cpu = torch.device("cpu")
    g = t3.make_t3_init_center()[None, :]
    st_a, gm_a = t3.init_t3_batch(raw_genomes=g, birth_seeds=[5103], device=cpu)
    perm_mid = torch.randperm(int(gm_a["n_mid"]), generator=torch.Generator(device="cpu").manual_seed(99))
    st_b, gm_b = t3.permute_t3_state_and_params(st_a, gm_a, perm_mid)

    stream = t3.build_t1_stream("mirror_a", [101], split="dev", era_len=20, device=cpu)
    r_a = t3.run_t3_rollout(state=st_a, geom=gm_a, stream=stream, k_end=16, use_gumbel=False, record_traces=True)
    r_b = t3.run_t3_rollout(state=st_b, geom=gm_b, stream=stream, k_end=16, use_gumbel=False, record_traces=True)
    n_m = int(gm_a["n_mid"])
    assert int(r_a["rec_cm"].sum().item()) > 0
    assert r_a["flow_diag"]["echo_v_rms"] > 0.0
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_p"] - st_b["grid_p"]).abs().max().item()) < 1e-5
    assert float((st_a["h"][:, perm_mid] - st_b["h"][:, :n_m]).abs().max().item()) < 1e-4
    assert float((st_a["vel"][:, perm_mid, :] - st_b["vel"][:, :n_m, :]).abs().max().item()) < 1e-5
    assert float((st_a["vel_fb"][:, perm_mid, :] - st_b["vel_fb"][:, :n_m, :]).abs().max().item()) < 1e-5
    assert float((st_a["W"][:, perm_mid, :] - st_b["W"][:, :n_m, :]).abs().max().item()) < 1e-5

    # Paired CRN determinism with Gumbel exploration
    g2 = torch.stack([t3.make_t3_init_center(), t3.make_t3_init_center()], dim=0)
    st_p, gm_p = t3.init_t3_batch(raw_genomes=g2, birth_seeds=[5201, 5201], device=cpu)
    r_p = t3.run_t3_rollout(state=st_p, geom=gm_p, stream=stream, use_gumbel=True, gumbel_seed=888, paired_halves=True, record_traces=True)
    assert float((st_p["W"][0] - st_p["W"][1]).abs().max().item()) == 0.0
    assert int((r_p["rec_ht"][:, 0] != r_p["rec_ht"][:, 1]).sum().item()) == 0


def test_t3_both_worlds_ablation_runner() -> None:
    cpu = torch.device("cpu")
    g = t3.make_t3_init_center()
    for world_tag in ("mirror_s_long", "mirror_a"):
        abls = t3.evaluate_t3_with_ablations(
            raw_genome=g,
            world_tag=world_tag,
            era_len=16,
            eval_seeds=list(EVAL_WORLD_SEEDS[:2]),
            n_mid=64,
            k_syn=16,
            max_d=8,
            max_lsyn=0.0,
            fluid_substeps=1,
            echo_steps=2,
            mid_glob_weight=0.0,
            eval_reps=1,
            device=cpu,
        )
        for key in ("frozen_fluid", "no_fwd_flow", "no_echo", "zero_force"):
            assert math.isfinite(abls[key]["delta_vs_full"]["diff_mean"])
        assert math.isfinite(abls["full"]["late3_mean_acc"]["mean"])
        assert math.isfinite(abls["no_plasticity"]["commit_acc"]["mean"])
        assert math.isfinite(abls["shuffled_reward"]["commit_acc"]["mean"])
        if world_tag == "mirror_a":
            assert "omit_cue1" in abls
            assert math.isfinite(abls["omit_cue1"]["delta_vs_full"]["diff_mean"])
        else:
            assert "omit_cue1" not in abls


def test_t3_shade_train_and_cli_checkpoint(tmp_path: Path) -> None:
    tr = t3.train_t3_shade(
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
        echo_steps=2,
        mid_glob_weight=0.0,
        device=torch.device("cpu"),
    )
    assert math.isfinite(float(tr["best_val_score"]))
    assert len(tr["best_raw_genome"]) == t3.T3_DIM
    assert len(tr["trace"]) >= 1

    out_dir = tmp_path / "t3_cli"
    cmd = [
        sys.executable,
        "-B",
        str(LAB_DIR / "t3_slow_vortex.py"),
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
    assert "no_echo_delta=" in proc.stdout
    assert "omit_cue1=" in proc.stdout

    ckpt_path = out_dir / "t3_fast_mirror_a_s0.json"
    assert ckpt_path.is_file()
    payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert payload["ablations"] is not None
    for k in ("frozen_fluid", "no_fwd_flow", "no_echo", "zero_force", "no_plasticity", "shuffled_reward", "omit_cue1"):
        assert k in payload["ablations"]


def test_t3_local_preset_cli_and_suite_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "t3_local_cli"
    cmd = [
        sys.executable,
        "-B",
        str(LAB_DIR / "t3_slow_vortex.py"),
        "--preset", "local",
        "--mode", "fast",
        "--world", "mirror_a",
        "--gens", "1",
        "--n-pop", "4",
        "--era-len", "16",
        "--n-mid", "32",
        "--max-d", "4",
        "--out-dir", str(out_dir),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "preset=local" in proc.stdout
    assert "k_syn=8" in proc.stdout

    ckpt_path = out_dir / "t3_local_fast_mirror_a_s0.json"
    assert ckpt_path.is_file()
    payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    cfg = payload["config"]
    assert cfg["preset"] == "local"
    assert cfg["k_syn"] == 8
    assert abs(float(cfg["max_lsyn"]) - 0.15) < 1e-6
    assert cfg["echo_steps"] == 3
    assert abs(float(cfg["raw_bound"]) - 5.0) < 1e-6
    assert cfg["val_n"] == 16
    assert float(payload["train"]["decoded_genome"]["l_syn"]) <= 0.15 + 1e-6
    assert max(abs(float(x)) for x in payload["train"]["best_raw_genome"]) <= 5.0 + 1e-6

    # Suite dry-run forwarding
    suite_cmd = [
        sys.executable,
        "-B",
        str(LAB_DIR / "run_t3_suite.py"),
        "--preset", "local",
        "--mode", "train",
        "--worlds", "mirror_a,mirror_s_long",
        "--seeds", "0,1",
        "--dry-run",
        "--out-dir", str(out_dir / "suite"),
    ]
    s_proc = subprocess.run(suite_cmd, capture_output=True, text=True, check=True)
    assert "t3_local_train_mirror_a_s0" in s_proc.stdout
    assert "--preset local" in s_proc.stdout
    assert "--k-syn 8" in s_proc.stdout
    assert "--max-lsyn 0.15" in s_proc.stdout
    assert "--echo-steps 3" in s_proc.stdout
    assert "--raw-bound 5.0" in s_proc.stdout
    assert "--val-n 16" in s_proc.stdout


def test_t3_local_meta4i_ga_cli_and_invariants(tmp_path: Path) -> None:
    out_dir = tmp_path / "t3_local_ga_cli"
    cmd = [
        sys.executable,
        "-B",
        str(LAB_DIR / "t3_slow_vortex.py"),
        "--preset", "local",
        "--optimizer", "ga",
        "--mode", "fast",
        "--world", "mirror_a",
        "--gens", "2",
        "--n-pop", "8",
        "--era-len", "16",
        "--n-mid", "32",
        "--max-d", "4",
        "--out-dir", str(out_dir),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "opt=ga" in proc.stdout
    assert "[META4I-GA]" in proc.stdout

    ckpt_path = out_dir / "t3_local_fast_mirror_a_s0.json"
    assert ckpt_path.is_file()
    payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert payload["config"]["optimizer"] == "ga"
    assert payload["train"]["optimizer"] == "ga"
    assert payload["train"]["ga_version"] == "meta4i_v3"
    assert float(payload["train"]["decoded_genome"]["l_syn"]) <= 0.15 + 1e-6
    assert max(abs(float(x)) for x in payload["train"]["best_raw_genome"]) <= 5.0 + 1e-6
    assert payload["ablations"] is not None
    for row in payload["train"]["trace"]:
        assert "boltz_acc" not in row and "t_temp" not in row
        assert "div_acc" in row and "newc_acc" in row


def test_t3_meta4i_v3_zero_sa_affine_invariance_and_resume(tmp_path: Path) -> None:
    import t3_meta_ga

    # 1. Layer 4 Top-Half Farthest-Point Diversity must NEVER pick bottom-half garbage
    rng_sel = torch.Generator(device="cpu").manual_seed(77)
    scale_std = torch.ones((t3.T3_DIM,), dtype=torch.float32)
    cands = []
    for i in range(24):
        x = torch.zeros((t3.T3_DIM,), dtype=torch.float32)
        if i < 16:
            x[0] = float(i) * 0.25
            sc = 10.0 - 0.1 * float(i)
        else:
            # Far away in genotype space, but bottom-half garbage scores
            x[0] = 100.0 + float(i)
            sc = -100.0 - float(i)
        cands.append({"x": x, "ema": sc, "last": sc, "age": 1 if i < 6 else 0, "rank_sc": sc})
    kept, stats = t3_meta_ga.ga_select_island_survivors_v3(
        cands,
        target_n=8,
        gen_idx=5,
        scale_std=scale_std,
        rng=rng_sel,
        elite_frac=0.5,
        newcomer_frac=0.0,
        diversity_frac=0.5,
    )
    assert len(kept) == 8
    assert stats["div_acc"] == 4
    assert all(float(e["last"]) > 0.0 for e in kept), "Layer 4 must stay strictly within upper half"

    # 2. Exact affine invariance under 1000 * f(x) + 500 AND atomic mid-run resume parity
    target = torch.linspace(-1.5, 1.5, t3.T3_DIM, dtype=torch.float32)

    def _raw_obj(xs: torch.Tensor) -> torch.Tensor:
        return -((xs - target[None, :]) ** 2).mean(dim=-1)

    def _fmt(g: torch.Tensor) -> dict[str, float | int]:
        return t3.format_decoded_t3_genome(g, max_d=24, max_lsyn=0.15)

    def _run_affine(a: float, b: float, gens: int, state_out: Path | None = None) -> dict:
        return t3_meta_ga.run_t3_meta4i_ga(
            train_seed=3,
            evo_gens=gens,
            n_pop=32,
            n_dev=2,
            raw_bound=5.0,
            max_lsyn=0.15,
            max_d=24,
            eval_dev_fn=lambda xs, g: a * _raw_obj(xs) + b,
            eval_val_fn=lambda xs: (a * _raw_obj(xs) + b, {"curl_rms": 0.1, "v_norm_mean": 0.2, "echo_v_rms": 0.3}),
            format_decoded_fn=_fmt,
            log_every=2,
            state_out=state_out,
        )

    r_base = _run_affine(1.0, 0.0, gens=4)
    r_aff = _run_affine(1000.0, 500.0, gens=4)
    g_base = torch.tensor(r_base["best_raw_genome"], dtype=torch.float32)
    g_aff = torch.tensor(r_aff["best_raw_genome"], dtype=torch.float32)
    assert float((g_base - g_aff).abs().max().item()) < 1e-5
    assert abs(float(r_aff["best_val_score"]) - (1000.0 * float(r_base["best_val_score"]) + 500.0)) < 1e-2
    assert r_base["trace"][-1]["max_stag"] == r_aff["trace"][-1]["max_stag"]
    assert abs(float(r_base["trace"][-1]["step_scale"]) - float(r_aff["trace"][-1]["step_scale"])) < 1e-6

    # 3. Mid-run atomic checkpoint + resume equals uninterrupted run
    st_file = tmp_path / "t3_meta4i_v3_state.pt"
    _run_affine(1.0, 0.0, gens=2, state_out=st_file)
    assert st_file.is_file()
    r_res = _run_affine(1.0, 0.0, gens=4, state_out=st_file)
    g_res = torch.tensor(r_res["best_raw_genome"], dtype=torch.float32)
    assert float((g_base - g_res).abs().max().item()) < 1e-6
    assert abs(float(r_base["best_val_score"]) - float(r_res["best_val_score"])) < 1e-6


