"""Offline CPU unit tests for T1 (thetrybe v1) fast-neuron + slow-recirculation closed-box fluid."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import t1_slow_vortex as t1  # noqa: E402
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


def test_t1_genome_decode_and_finiteness() -> None:
    center = t1.make_t1_init_center()
    batch = torch.stack(
        [
            center,
            center - 8.0,
            center + 8.0,
        ],
        dim=0,
    )
    dec = t1.decode_t1_genome(batch, max_d=16, max_lsyn=0.25)
    assert all(torch.isfinite(v).all().item() for v in dec.values())
    assert bool((dec["d_ticks"] >= 2).all().item()) and bool((dec["d_ticks"] <= 16).all().item())
    assert bool((dec["w_scale"] > dec["sigma_w0"]).all().item())
    assert bool((dec["l_syn"] <= 0.25 + 1e-6).all().item())
    assert float(dec["c_f_pos"][1].item()) < 0.0 < float(dec["c_f_pos"][2].item())


def test_t1_closed_box_geometry_and_wall_zero() -> None:
    cpu = torch.device("cpu")
    g = t1.make_t1_init_center()[None, :]
    st, gm = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    assert gm["s_to_m_shortcuts"] == 0

    stream = t1.build_t1_stream("mirror_s_long", [101], split="dev", era_len=16, device=cpu)
    res = t1.run_t1_rollout(state=st, geom=gm, stream=stream, fluid_substeps=1, record_traces=True)
    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert math.isfinite(res["flow_diag"]["curl_rms"]) and res["flow_diag"]["curl_rms"] > 0.0

    st_zf, gm_zf = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t1.run_t1_rollout(state=st_zf, geom=gm_zf, stream=stream, zero_force=True)
    for k in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel"):
        assert float(st_zf[k].abs().max().item()) == 0.0, k


def test_t1_causal_switches() -> None:
    cpu = torch.device("cpu")
    g = t1.make_t1_init_center()[None, :]

    stream_s = t1.build_t1_stream("mirror_s_long", [101], split="dev", era_len=16, device=cpu)
    st_np, gm_np = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    w0 = st_np["W"].clone()
    t1.run_t1_rollout(state=st_np, geom=gm_np, stream=stream_s, plastic=False)
    assert float((st_np["W"] - w0).abs().max().item()) == 0.0

    st_ff, gm_ff = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t1.run_t1_rollout(state=st_ff, geom=gm_ff, stream=stream_s, frozen_fluid=True)
    for k in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel"):
        assert float(st_ff[k].abs().max().item()) == 0.0, k

    stream_a = t1.build_t1_stream("mirror_a", [101], split="dev", era_len=20, device=cpu)
    st_a1, gm_a1 = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    st_a2, gm_a2 = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5101], device=cpu)
    t1.run_t1_rollout(state=st_a1, geom=gm_a1, stream=stream_a, omit_cue1=False, record_traces=True)
    t1.run_t1_rollout(state=st_a2, geom=gm_a2, stream=stream_a, omit_cue1=True, record_traces=True)
    assert float((st_a1["vel"] - st_a2["vel"]).abs().max().item()) > 0.0


def test_t1_dual_perm_equivariance() -> None:
    cpu = torch.device("cpu")
    g = t1.make_t1_init_center()[None, :]
    st_a, gm_a = t1.init_t1_batch(raw_genomes=g, birth_seeds=[5103], device=cpu)
    perm_mid = torch.randperm(int(gm_a["n_mid"]), generator=torch.Generator(device="cpu").manual_seed(99))
    st_b, gm_b = t1.permute_t1_state_and_params(st_a, gm_a, perm_mid)

    stream = t1.build_t1_stream("mirror_s_long", [101], split="dev", era_len=16, device=cpu)
    r_a = t1.run_t1_rollout(state=st_a, geom=gm_a, stream=stream, record_traces=True)
    r_b = t1.run_t1_rollout(state=st_b, geom=gm_b, stream=stream, record_traces=True)
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_p"] - st_b["grid_p"]).abs().max().item()) < 1e-5
    assert float((st_a["h"][:, perm_mid] - st_b["h"][:, : gm_a["n_mid"]]).abs().max().item()) < 1e-5
    assert float((st_a["vel"][:, perm_mid, :] - st_b["vel"][:, : gm_a["n_mid"], :]).abs().max().item()) < 1e-5


def test_t1_both_worlds_rollout_and_ablation_runner() -> None:
    cpu = torch.device("cpu")
    g = t1.make_t1_init_center()
    for world_tag in ("mirror_s_long", "mirror_a"):
        abls = t1.evaluate_t1_with_ablations(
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
        assert math.isfinite(abls["no_plasticity"]["commit_acc"]["mean"])
        assert math.isfinite(abls["shuffled_reward"]["commit_acc"]["mean"])
        if world_tag == "mirror_a":
            assert "omit_cue1" in abls
            assert math.isfinite(abls["omit_cue1"]["delta_vs_full"]["diff_mean"])
        else:
            assert "omit_cue1" not in abls


def test_t1_shade_train_end_to_end() -> None:
    tr = t1.train_t1_shade(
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
    assert len(tr["best_raw_genome"]) == t1.T1_DIM
    assert len(tr["trace"]) >= 1
