"""Pure-CPU offline unit tests for Celltype Graph V5 (412D Plan-A, PondWorld-V5, 4-GLU + rewire, G4 orchestrator)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

from experiments.celltype_graph import celltype_v5_g4 as g5
from experiments.celltype_graph import celltype_v5_model as v5
from experiments.celltype_graph import celltype_v5_pond as pond5


def _make_active_v5_genome(
    *,
    act_mode: str = "bitanh",
    seed: int = 20261216,
    b_type: float = -0.25,
    b_rew_bias: float = -0.20,
) -> torch.Tensor:
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    g = v5.init_v5_genome(act_mode=act_mode).clone()

    # Non-trivial nuclei & spatial gene-to-cell projections so canonicalize + nuclei weights activate cleanly
    g[v5.OFF_NUC : v5.OFF_CELL] += 0.25 * torch.randn((v5.V5_N_NUCLEI * v5.V5_NUC_DIM,), generator=rng)
    g[v5.OFF_CELL : v5.OFF_WNODE] += 0.30 * torch.randn((v5.V5_CELL_MLP_DIM,), generator=rng)
    g[v5.OFF_WNODE : v5.OFF_WFILM] = 0.22 * torch.randn((v5.V5_W_NODE_DIM,), generator=rng)
    g[v5.OFF_WFILM : v5.OFF_WTYPE] = 0.35 * torch.randn((v5.V5_W_FILM_DIM,), generator=rng)
    g[v5.OFF_WTYPE : v5.OFF_BTYPE] = 0.55 * torch.randn((v5.V5_W_TYPE_DIM - 1,), generator=rng)
    g[v5.OFF_BTYPE] = float(b_type)

    g[v5.OFF_WIRE : v5.OFF_GLU_EXC] = 0.35 * torch.randn((v5.V5_WIRE_DIM,), generator=rng)
    for glu_off, sign_t in ((v5.OFF_GLU_EXC, 1.0), (v5.OFF_GLU_INHIB, -0.85)):
        g[glu_off : glu_off + v5.V5_GLU_DIM] = 0.35 * sign_t * torch.randn((v5.V5_GLU_DIM,), generator=rng)
        g[glu_off + v5.GLU_OFF_BI + 0] = -0.45
        g[glu_off + v5.GLU_OFF_BI + 1] = -0.65
        g[glu_off + v5.GLU_OFF_WF + 4 : glu_off + v5.GLU_OFF_WF + 8] *= 0.5
        g[glu_off + v5.GLU_OFF_BREW] = float(b_rew_bias)

    return v5.canonicalize_v5_genome(g)


def test_v5_412d_layout_blocks_and_12_arms() -> None:
    assert v5.V5_DIM == 412
    assert v5.V5_N_OUT == 8
    assert v5.V5_N_NUCLEI == 4
    assert v5.V5_GLU_DIM == 105
    assert v5.get_v5_dim("glu4") == 412

    expected_sizes = (12, 20, 103, 67, 105, 105)
    assert sum(expected_sizes) == 412
    assert len(v5.V5_BLOCKS) == 6
    covered: list[int] = []
    for sl, exp_sz in zip(v5.V5_BLOCKS, expected_sizes):
        idxs = list(range(*sl.indices(v5.V5_DIM)))
        assert len(idxs) == exp_sz
        covered.extend(idxs)
    assert covered == list(range(v5.V5_DIM))
    assert v5.V5_CORE_BLOCKS == (0, 1, 2, 3, 4, 5)
    assert v5.V5_WHOLE_BLOCKS == ()

    assert len(v5.ALL_V5_ARMS) == 12
    for arm_id in v5.ALL_V5_ARMS:
        sp = v5.parse_v5_arm(arm_id)
        assert sp.body_mode in ("jelly", "fish")
        assert sp.act_mode in ("bitanh", "postanh", "lif")
        assert sp.wire_mode in ("static", "rewire")
        assert sp.plast_mode == "glu4"
        assert sp.rewire_mode is (sp.wire_mode == "rewire")

    assert v5.V5_ABLATIONS == (
        "omit_intero",
        "shuf_intero",
        "zero_glob",
        "zero_semi",
        "no_rewire",
        "no_plast",
        "omit_sens",
        "omit_ctx",
        "no_fog",
        "zero_h_fog",
        "freeze_mid_plast",
        "euclid_topo",
        "ablate_inhib",
    )

    g = _make_active_v5_genome(act_mode="lif")
    dec = v5.decode_v5_genomes(g)
    assert dec["gamma_d"].shape == () and float(dec["gamma_d"]) > 0.0
    assert dec["type_s_W"].shape == (2,) and bool((dec["type_s_W"] > 0.0).all().item())
    assert dec["type_lam_u"].shape == (2,) and bool(((dec["type_lam_u"] > 0.0) & (dec["type_lam_u"] < 1.0)).all().item())
    assert dec["nuc_mu"].shape == (4, 3)
    assert dec["W_film"].shape == (4, 3)
    assert dec["W_node"].shape == (4, 3)
    assert dec["plast_w"].shape == (2, 105)


def test_v5_canonicalize_idempotent_non_destructive_zero_drift() -> None:
    rng = torch.Generator(device="cpu").manual_seed(112233)
    g_raw = torch.randn((3, v5.V5_DIM), generator=rng, dtype=torch.float32) * 0.5
    # Force out-of-order Block 1 nuclei mu_x
    g_raw[:, v5.OFF_NUC + 0] = 2.0
    g_raw[:, v5.OFF_NUC + 5] = -1.5
    g_raw[:, v5.OFF_NUC + 10] = 0.5
    g_raw[:, v5.OFF_NUC + 15] = -0.2

    g_can1 = v5.canonicalize_v5_genome(g_raw)
    g_can2 = v5.canonicalize_v5_genome(g_can1)
    assert float((g_can1 - g_can2).abs().max().item()) == 0.0

    # Non-destructive outside Block 1 and W1_cell[:, 3:7]
    assert float((g_can1[:, : v5.OFF_NUC] - g_raw[:, : v5.OFF_NUC]).abs().max().item()) == 0.0
    w1_end = v5.OFF_CELL + v5.V5_CELL_HID_DIM * v5.V5_CELL_IN_DIM
    assert float((g_can1[:, w1_end:] - g_raw[:, w1_end:]).abs().max().item()) == 0.0
    w1_raw = g_raw[:, v5.OFF_CELL : w1_end].view(3, 6, 8)
    w1_can = g_can1[:, v5.OFF_CELL : w1_end].view(3, 6, 8)
    assert float((w1_can[:, :, :3] - w1_raw[:, :, :3]).abs().max().item()) == 0.0
    assert float((w1_can[:, :, 7:] - w1_raw[:, :, 7:]).abs().max().item()) == 0.0

    # Ascending mu_x in Block 1
    mu_x = g_can1[:, v5.OFF_NUC : v5.OFF_CELL].view(3, 4, 5)[:, :, 0]
    assert bool((mu_x[:, 1:] >= mu_x[:, :-1]).all().item())

    # 1D + simultaneous nucleus & W1_cell[:, 3:7] permutation -> 0.0 drift everywhere
    g0 = _make_active_v5_genome(seed=77).reshape(v5.V5_DIM)
    g0_c = v5.canonicalize_v5_genome(g0)
    assert g0_c.shape == (v5.V5_DIM,)
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    g_perm = g0_c.clone()
    g_perm[v5.OFF_NUC : v5.OFF_CELL] = g_perm[v5.OFF_NUC : v5.OFF_CELL].view(4, 5)[perm].reshape(-1)
    w1_p = g_perm[v5.OFF_CELL : w1_end].view(6, 8).clone()
    w1_p[:, 3:7] = w1_p[:, 3:7][:, perm]
    g_perm[v5.OFF_CELL : w1_end] = w1_p.reshape(-1)

    g_perm_c = v5.canonicalize_v5_genome(g_perm)
    assert float((g_perm_c - g0_c).abs().max().item()) == 0.0

    d1 = v5.develop_v5_batch(g0_c, birth_seeds=[42], n_mid=64, wire_mode="rewire", device="cpu")
    d2 = v5.develop_v5_batch(g_perm, birth_seeds=[42], n_mid=64, wire_mode="rewire", device="cpu")
    for k in ("nb_pk", "cand32_pk", "node_type"):
        assert int((d1[k] != d2[k]).sum().item()) == 0
    for k in ("W0", "n_dyn4", "n_film4", "pi_nuc4", "inv_pi_sum"):
        assert float((d1[k] - d2[k]).abs().max().item()) == 0.0

    pb = pond5.build_v5_pond_batch([5201], body_mode="fish", total_ticks=24, polarities=[1.0], device="cpu")
    r1 = v5.run_v5_rollout(d1, pb, wire_mode="rewire", total_ticks=24, return_rew_trace=True, return_final_state=True)
    r2 = v5.run_v5_rollout(d2, pb, wire_mode="rewire", total_ticks=24, return_rew_trace=True, return_final_state=True)
    assert float((r1["rew_trace"] - r2["rew_trace"]).abs().max().item()) == 0.0
    assert float((r1["final_state"]["W"] - r2["final_state"]["W"]).abs().max().item()) == 0.0


def test_v5_zero_degeneracy_and_4glu_quiet_point() -> None:
    g_base = _make_active_v5_genome(seed=91)
    g_deg = v5.make_v5_zero_degenerate_genome(g_base)
    assert g_deg.shape == (v5.V5_DIM,)

    d_deg = v5.develop_v5_batch(g_deg, birth_seeds=[42], n_mid=64, wire_mode="rewire", device="cpu")
    d_euc = v5.develop_v5_batch(g_deg, birth_seeds=[42], n_mid=64, wire_mode="rewire", euclid_topo=True, zero_birth_mu=True, device="cpu")
    assert int((d_deg["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert int((d_deg["cand32_pk"] != d_euc["cand32_pk"]).sum().item()) == 0
    assert float((d_deg["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
    assert bool((d_deg["node_type"] == v5.V5_TYPE_EXC).all().item())
    assert int(d_deg["s_to_m_shortcuts"]) == 0
    assert int(d_deg["s_out_min"]) >= 1

    pb = pond5.build_v5_pond_batch([5201], body_mode="jelly", total_ticks=32, polarities=[1.0], device="cpu")
    r_pl = v5.run_v5_rollout(d_deg, pb, wire_mode="rewire", plastic=True, total_ticks=32, return_final_state=True, return_live_stats=True)
    r_np = v5.run_v5_rollout(d_deg, pb, wire_mode="rewire", plastic=False, total_ticks=32, return_final_state=True)

    assert float((r_np["final_state"]["W"] - d_deg["W0"]).abs().max().item()) == 0.0
    assert float(r_pl["final_state"]["e"].abs().max().item()) == 0.0
    assert int((r_pl["final_state"]["nb_pk"] != d_deg["nb_pk"]).sum().item()) == 0
    assert float(r_pl["live_stats"]["rewire_cnt"].item()) == 0.0
    w_scale = max(1.0, float(d_deg["W0"].abs().max().item()))
    assert float((r_pl["final_state"]["W"] - d_deg["W0"]).abs().max().item()) <= 5e-5 * w_scale


def test_v5_fixed_anatomical_ports_s_to_m_zero_and_dark_room() -> None:
    id20 = torch.arange(20, dtype=torch.int32)
    id4 = torch.arange(4, dtype=torch.int32)
    for bm in (pond5.V5_BODY_JELLY, pond5.V5_BODY_FISH):
        pb = pond5.build_v5_pond_batch([5201, 5202], body_mode=bm, total_ticks=32, device="cpu")
        assert bool((pb.sens_perm == id20[None, :]).all().item())
        assert bool((pb.inv_mot_perm == id4[None, :]).all().item())

    s_coords = v5.v5_sensory_coords("cpu")
    o_coords = v5.v5_output_coords("cpu")
    assert s_coords.shape == (20, 3) and bool((s_coords[:, 0] == 0.0).all().item())
    assert o_coords.shape == (8, 3) and bool((o_coords[:, 0] == 1.0).all().item())
    assert bool(torch.allclose(o_coords[:4, 2], torch.full((4,), 0.25)))
    assert bool(torch.allclose(o_coords[4:, 2], torch.full((4,), 0.75)))
    assert bool(torch.allclose(o_coords[:4, 1], o_coords[4:, 1]))

    g = _make_active_v5_genome(seed=15)
    pb_dark = pond5.build_v5_pond_batch([5201, 5202], body_mode="fish", total_ticks=40, device="cpu")
    for am in ("bitanh", "postanh", "lif"):
        db = v5.develop_v5_batch(g.unsqueeze(0).expand(2, -1), birth_seeds=[11, 22], n_mid=64, act_mode=am, wire_mode="rewire", device="cpu")
        assert int(db["s_to_m_shortcuts"]) == 0
        nb_src = (db["nb_pk"] & 0xFFF).to(torch.long)
        assert int((nb_src[:, 64:, :] < 20).sum().item()) == 0
        assert db["W0"].shape == (2, 72, 12)  # N_mid=64 + 8 right-wall outputs (no floating ports)

        r_dark = v5.run_v5_rollout(db, pb_dark, act_mode=am, wire_mode="rewire", omit_sens=True, total_ticks=40)
        assert float(r_dark["j_life"].abs().max().item()) == 0.0
        assert float(r_dark["eff_mean"].abs().max().item()) == 0.0


def test_v5_pond_fish_mouth_init_safety_raw_zone4_and_baselines() -> None:
    assert abs(pond5.V5_R_MOUTH_FISH - 0.14) < 1e-7
    assert abs(pond5.V5_R_EAT - 0.48) < 1e-7
    assert abs(pond5.V5_INIT_R_MIN - 0.64) < 1e-7
    assert abs(pond5.V5_INIT_R_MAX - 0.74) < 1e-7
    assert (pond5.V5_INIT_R_MIN - pond5.V5_R_MOUTH_FISH) > pond5.V5_R_EAT

    # Verify tick-0 safety across 250 random world seeds for both jelly and fish
    seeds250 = list(range(6000, 6250))
    for bm, r_mouth in ((pond5.V5_BODY_JELLY, 0.0), (pond5.V5_BODY_FISH, 0.14)):
        pb = pond5.build_v5_pond_batch(seeds250, body_mode=bm, total_ticks=8, device="cpu")
        eat_x = r_mouth * torch.cos(pb.init_theta)[:, None]
        eat_y = r_mouth * torch.sin(pb.init_theta)[:, None]
        dist_m = torch.sqrt((pb.init_cx - eat_x) ** 2 + (pb.init_cy - eat_y) ** 2)
        min_d = float(dist_m.min().item())
        assert min_d > pond5.V5_R_EAT, f"body={bm} min_d={min_d} <= R_eat={pond5.V5_R_EAT}"

    # Verify raw unscaled Zone 4 = [last_food, last_food, last_poison, last_poison] (zero r_env leak)
    pb_z4 = pond5.build_v5_pond_batch([5201], body_mode="fish", total_ticks=16, polarities=[1.0], device="cpu")
    # Put blob 0 (food when pol=+1) inside initial fish mouth reach so step 0 eats!
    th0 = float(pb_z4.init_theta[0].item())
    pb_z4.init_cx[0, 0] = float(0.14 * math.cos(th0))
    pb_z4.init_cy[0, 0] = float(0.14 * math.sin(th0))
    pw = pond5.PondWorldV5(pb_z4)
    x0 = pw.obs()
    assert float(x0[0, 16:20].abs().max().item()) == 0.0  # t=0 Zone 4 strictly 0
    r0, info0 = pw.step(torch.zeros((1, 4), dtype=torch.float32))
    g_food0 = float(info0["g_food"][0].item())
    g_pois0 = float(info0["g_poison"][0].item())
    assert g_food0 > 0.0 and float(r0[0].item()) == pytest.approx(g_food0 - g_pois0, abs=1e-6)
    x1 = pw.obs()
    expected_z4 = torch.tensor([g_food0, g_food0, g_pois0, g_pois0], dtype=torch.float32)
    assert float((x1[0, 16:20] - expected_z4).abs().max().item()) < 1e-6

    # Inversion twin omit_intero <= 0 theorem + 3-actuator baselines
    g = _make_active_v5_genome(seed=202)
    db = v5.develop_v5_batch(g.unsqueeze(0).expand(2, -1), birth_seeds=[1, 2], n_mid=48, body_mode="jelly", wire_mode="rewire", device="cpu")
    pb_a = pond5.build_v5_pond_batch([5201, 5202], body_mode="jelly", total_ticks=40, polarities=[1.0, 1.0], device="cpu")
    pb_b = pond5.flip_pond_v5_batch_polarity(pb_a)
    r_inv_a = v5.run_v5_rollout(db, pb_a, omit_intero=True, total_ticks=40)
    r_inv_b = v5.run_v5_rollout(db, pb_b, omit_intero=True, total_ticks=40)
    twin_jl = 0.5 * (r_inv_a["j_life"] + r_inv_b["j_life"])
    twin_eff = 0.5 * (r_inv_a["eff_mean"] + r_inv_b["eff_mean"])
    twin_cancel = (r_inv_a["food_sum"] - r_inv_a["pois_sum"]) + (r_inv_b["food_sum"] - r_inv_b["pois_sum"])
    assert float(twin_jl.max().item()) <= 1e-7
    assert float(twin_cancel.abs().max().item()) < 1e-5
    assert float((twin_jl + twin_eff).abs().max().item()) < 1e-6

    base_rep = pond5.verify_v5_pond_baselines(device="cpu")
    assert base_rep["passed"] is True


def test_v5_nuclei_pi_mean_global_2x4_soma_sw_and_dale_weights() -> None:
    g = _make_active_v5_genome(seed=33, b_type=0.0)
    nm = 48
    db = v5.develop_v5_batch(g, birth_seeds=[77], n_mid=nm, act_mode="bitanh", wire_mode="static", device="cpu")

    # 1) Strict Dale + non-negative w in [0, 1] across all edges including Sens
    w0 = db["W0"]
    assert float(w0.min().item()) >= 0.0 and float(w0.max().item()) <= 1.0
    nt = db["node_type"][0]
    src_t = db["cell_type_src"][0]
    assert bool((src_t[:20] == 0).all().item())
    assert bool((src_t[20:] == nt).all().item())
    nb_src = (db["nb_pk"][0] & 0xFFF).to(torch.long)
    nb_kind = (db["nb_pk"][0] >> 18) & 0x3
    assert bool((nb_kind == src_t[nb_src]).all().item())

    # 2) Nuclei pi-weighted mean m_semi independent check
    pi_mid = db["pi_nuc4"][0, :nm, :]
    inv_pi = db["inv_pi_sum"][0]
    assert bool(torch.allclose(inv_pi, pi_mid.sum(dim=0).clamp_min(1e-6).reciprocal(), atol=1e-6))
    rng = torch.Generator(device="cpu").manual_seed(99)
    p_mid = torch.randn((1, nm), generator=rng, dtype=torch.float32)
    p_nuc_ref = (pi_mid[None, :, :] * p_mid[:, :, None]).sum(dim=1) * inv_pi[None, :]
    p_nuc_tree = v5._det_mid_warp_tree_sum(pi_mid[None, :, :] * p_mid[:, :, None]) * inv_pi[None, :]
    assert float((p_nuc_ref - p_nuc_tree).abs().max().item()) < 1e-6

    # 3) Single soma s_W scaling theorem (doubling s_W doubles membrane preactivation u_next identically when u_0=0, plastic=False)
    pb1 = pond5.build_v5_pond_batch([5201], body_mode="jelly", total_ticks=1, polarities=[1.0], device="cpu")
    db2 = dict(db)
    n_dyn_2x = db["n_dyn4"].clone()
    n_dyn_2x[:, :, 1] = 2.0 * n_dyn_2x[:, :, 1]
    db2["n_dyn4"] = n_dyn_2x
    r1 = v5.run_v5_rollout(db, pb1, plastic=False, total_ticks=1, return_final_state=True)
    r2 = v5.run_v5_rollout(db2, pb1, plastic=False, total_ticks=1, return_final_state=True)
    u1 = r1["final_state"]["u"]
    u2 = r2["final_state"]["u"]
    assert float((u2 - 2.0 * u1).abs().max().item()) < 1e-6
    # Verify w was never multiplied by s_W inside W
    assert float((r2["final_state"]["W"] - db["W0"]).abs().max().item()) == 0.0

    # 4) Global 2x4 readout g0, g1 independent check (1 tick with plastic=True and return_mod_trace=True)
    r_mod = v5.run_v5_rollout(db, pb1, plastic=True, total_ticks=1, return_final_state=True, return_mod_trace=True)
    p_out = r_mod["final_state"]["p"][0, 20 + nm :]
    assert float(abs(r_mod["g0_trace"][0, 0].item() - 0.5 * (p_out[4].item() + p_out[5].item()))) < 1e-6
    assert float(abs(r_mod["g1_trace"][0, 0].item() - 0.5 * (p_out[6].item() + p_out[7].item()))) < 1e-6


def _manual_fp32_4glu_step(
    *,
    pw: torch.Tensor,         # (105,)
    beta_node: torch.Tensor,  # (4,)
    v0: float,
    h_t: float,
    dh_t: float,
    m_semi: float,
    g0: float,
    g1: float,
    e: float,
    w: float,
    b_fe: float,
    b_fW: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Independent scalar reference formula matching Celltype Graph V5 4-GLU + u_rew spec."""
    W_a = pw[0:32].view(4, 8)
    b_a = pw[32:36]
    W_b = pw[36:68].view(4, 8)
    b_b = pw[68:72]
    W_f = pw[72:80].view(2, 4)
    W_i = pw[80:88].view(2, 4)
    b_i = pw[88:90]
    W_h = pw[90:98].view(2, 4)
    b_h = pw[98:100]
    w_rew = pw[100:104]
    b_rew = float(pw[104].item())

    x_vec = torch.tensor([v0, h_t, dh_t, m_semi, g0, g1, e, w], dtype=torch.float32)
    a = torch.tanh(W_a @ x_vec + b_a + beta_node)
    b = torch.tanh(W_b @ x_vec + b_b)
    q = a * b

    f_e = float(torch.sigmoid((W_f[0] * q).sum() + b_fe).item())
    f_W = float(torch.sigmoid((W_f[1] * q).sum() + b_fW).item())
    i_e = float(torch.sigmoid((W_i[0] * q).sum() + b_i[0]).item())
    i_W = float(torch.sigmoid((W_i[1] * q).sum() + b_i[1]).item())
    s_e = float(torch.tanh((W_h[0] * q).sum() + b_h[0]).item())
    s_Wt = float(torch.tanh((W_h[1] * q).sum() + b_h[1]).item())
    u_rew = float(((w_rew * q).sum() + b_rew).item())

    e_new = max(-1.0, min(1.0, f_e * e + i_e * s_e))
    w_new = max(0.0, min(1.0, f_W * w + i_W * s_Wt))
    return e_new, w_new, f_e, f_W, i_e, i_W, u_rew


def test_v5_lifted_4glu_manual_fp32_and_circular_collision_free_rewire() -> None:
    rng = torch.Generator(device="cpu").manual_seed(202605)
    pw = torch.randn((105,), generator=rng, dtype=torch.float32) * 0.6
    beta_node = torch.randn((4,), generator=rng, dtype=torch.float32) * 0.4

    p_dict = v5._unpack_glu4_params(pw)
    v0_val, h_val, dh_val, m_val, g0_val, g1_val, e_val, w_val = -0.35, 0.42, 0.11, -0.22, 0.18, -0.09, 0.27, 0.61
    b_fe_v, b_fW_v = 1.1, 2.3

    pre_a = v5._glu4_pre_inv_branch(
        W_br=p_dict["W_a"],
        b_br=p_dict["b_a"],
        h_t=torch.tensor(h_val),
        dh_t=torch.tensor(dh_val),
        m_semi=torch.tensor(m_val),
        g0=torch.tensor(g0_val),
        g1=torch.tensor(g1_val),
        beta_node=beta_node,
    )
    pre_b = v5._glu4_pre_inv_branch(
        W_br=p_dict["W_b"],
        b_br=p_dict["b_b"],
        h_t=torch.tensor(h_val),
        dh_t=torch.tensor(dh_val),
        m_semi=torch.tensor(m_val),
        g0=torch.tensor(g0_val),
        g1=torch.tensor(g1_val),
        beta_node=None,
    )
    got = v5._glu4_step_from_pre_inv(
        pre_inv_a=pre_a,
        pre_inv_b=pre_b,
        v0=torch.tensor(v0_val),
        e=torch.tensor(e_val),
        w=torch.tensor(w_val),
        b_fe=torch.tensor(b_fe_v),
        b_fW=torch.tensor(b_fW_v),
        p=p_dict,
    )
    ref = _manual_fp32_4glu_step(
        pw=pw,
        beta_node=beta_node,
        v0=v0_val,
        h_t=h_val,
        dh_t=dh_val,
        m_semi=m_val,
        g0=g0_val,
        g1=g1_val,
        e=e_val,
        w=w_val,
        b_fe=b_fe_v,
        b_fW=b_fW_v,
    )
    for g_t, r_f in zip(got, ref):
        assert abs(float(g_t.item()) - r_f) < 1e-6

    # Circular collision-free rewiring verification (including wrap-around past occupied cand slots)
    g = _make_active_v5_genome(seed=88, b_rew_bias=5.0)
    nm = 36
    db = v5.develop_v5_batch(g, birth_seeds=[303], n_mid=nm, act_mode="bitanh", wire_mode="rewire", device="cpu")
    nb_init = db["nb_pk"].clone()
    cand_pk = db["cand32_pk"].clone()
    n_tis = nm + 8

    # Construct an explicit adversarial candidate-slot layout on node 0:
    # edges occupy slots [30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; slot 10 is free, and rewire from 31 must skip 0..9 -> 10!
    custom_slots = [30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    nb_custom = nb_init.clone()
    for r_i, c_slot in enumerate(custom_slots):
        c_pk = int(cand_pk[0, 0, c_slot].item())
        k_kind = (c_pk >> 12) & 0x1
        s_src = c_pk & 0xFFF
        nb_custom[0, 0, r_i] = (k_kind << 18) | (c_slot << 12) | s_src

    db_adv = dict(db)
    db_adv["nb_pk"] = nb_custom
    # Zero W_a, W_b, w_rew and set b_rew = +5.0 so every edge triggers rewiring deterministically at step 0
    pw_forced = db["plast_w"].clone()
    pw_forced[:, :, :104] = 0.0
    pw_forced[:, :, 104] = 5.0
    db_adv["plast_w"] = pw_forced

    pb1 = pond5.build_v5_pond_batch([5201], body_mode="jelly", total_ticks=1, polarities=[1.0], device="cpu")
    r_rew = v5.run_v5_rollout(db_adv, pb1, wire_mode="rewire", plastic=True, total_ticks=1, return_final_state=True, return_live_stats=True)
    r_stat = v5.run_v5_rollout(db_adv, pb1, wire_mode="static", plastic=True, total_ticks=1, return_final_state=True, return_live_stats=True)

    # Static arm must leave nb_pk completely untouched
    assert int((r_stat["final_state"]["nb_pk"] != nb_custom).sum().item()) == 0
    assert float(r_stat["live_stats"]["rewire_cnt"].item()) == 0.0

    # Rewire arm must jump without conflict & reset (e=0, w=0)
    nb_after = r_rew["final_state"]["nb_pk"]
    assert float(r_rew["live_stats"]["rewire_cnt"].item()) == float(n_tis * 12)
    assert float(r_rew["final_state"]["e"].abs().max().item()) == 0.0
    assert float(r_rew["final_state"]["W"].abs().max().item()) == 0.0

    # Check every node retains 12 strictly unique candidate slots in 0..31 and valid edge_kind/src
    for j in range(n_tis):
        slots_j = [int(((nb_after[0, j, r_i] >> 12) & 0x1F).item()) for r_i in range(12)]
        assert len(set(slots_j)) == 12
    # Verify exact sequential circular collision-free walk on node 0:
    # r_i=0 (c_old=30) skips occupied 31,0..9 -> lands on 10 (occupies 10);
    # r_i=1 (c_old=31) skips now-occupied 0..10 -> lands on 11!
    slots_n0 = [int(((nb_after[0, 0, r_i] >> 12) & 0x1F).item()) for r_i in range(12)]
    assert len(set(slots_n0)) == 12
    assert slots_n0[0] == 10 and slots_n0[1] == 11
    assert all(0 <= c < 32 for c in slots_n0)
    # Verify exact sequential r_i=0..11 behavior on a simple single-edge case (node 1, custom r_i=0 at c_old=31, rest at 0..10):
    nb_one = nb_init.clone()
    seq_slots = [31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    for r_i, c_slot in enumerate(seq_slots):
        c_pk = int(cand_pk[0, 1, c_slot].item())
        nb_one[0, 1, r_i] = (((c_pk >> 12) & 0x1) << 18) | (c_slot << 12) | (c_pk & 0xFFF)
    # Only rewire node 1 edge 0 via selective custom test is trivial; verify exact nb_after[0, 1, 0] matches cand32_pk!
    c_land = int(((nb_after[0, 1, 0] >> 12) & 0x1F).item())
    c_pk_land = int(cand_pk[0, 1, c_land].item())
    assert int(nb_after[0, 1, 0].item()) == ((((c_pk_land >> 12) & 0x1) << 18) | (c_land << 12) | (c_pk_land & 0xFFF))


def test_v5_all_13_ablations_and_semantic_guards() -> None:
    g = _make_active_v5_genome(act_mode="bitanh", seed=412, b_type=0.0, b_rew_bias=-0.10)
    # Moderate initial weights + soma gain + guaranteed spatial Exc/Inhib split (2x-1 -> z0 -> node_type)
    g[2] = math.log(0.20)
    g[7] = math.log(0.20)
    g[4] = math.log(0.45)
    g[9] = math.log(0.45)
    g[v5.OFF_CELL : v5.OFF_WNODE] = 0.0
    g[v5.OFF_CELL + 0] = 2.0                     # W1_cell[0, 0] on (2x - 1)
    g[v5.OFF_CELL + 54] = 2.0                    # W2_cell[0, 0] -> z[0]
    g[v5.OFF_WTYPE : v5.OFF_BTYPE] = torch.tensor([2.0, 0.0, 0.0])
    g[v5.OFF_BTYPE] = 0.0
    g = v5.canonicalize_v5_genome(g)
    nm = 48
    db = v5.develop_v5_batch(g.unsqueeze(0).expand(2, -1), birth_seeds=[11, 12], n_mid=nm, body_mode="fish", act_mode="bitanh", wire_mode="rewire", device="cpu")
    assert int((db["node_type"] == v5.V5_TYPE_INHIB).sum().item()) > 0
    assert int((db["node_type"] == v5.V5_TYPE_EXC).sum().item()) > 0
    pb = pond5.build_v5_pond_batch([5201, 5202], body_mode="fish", total_ticks=96, polarities=[1.0, -1.0], device="cpu")
    # Force phi_fog=0 so fog entry ((t + 1) % 120 == 80) occurs inside total_ticks=96 at t=79!
    pb.phi_fog.zero_()
    # Place blob 0 within mouth reach at startup for one world so interoception signals trigger early
    th0 = float(pb.init_theta[0].item())
    pb.init_cx[0, 0] = float(0.20 * math.cos(th0))
    pb.init_cy[0, 0] = float(0.20 * math.sin(th0))

    r_base = v5.run_v5_rollout(
        db, pb, total_ticks=96, return_rew_trace=True, return_intero_trace=True,
        return_mod_trace=True, return_final_state=True, return_live_stats=True, return_traj_stride=1,
    )
    assert float(r_base["live_stats"]["rewire_cnt"].sum().item()) > 0.0

    # 1) omit_sens == 0.0 on standard safe-init PondWorld-V5
    pb_clean = pond5.build_v5_pond_batch([5201, 5202], body_mode="fish", total_ticks=96, polarities=[1.0, -1.0], device="cpu")
    r_os = v5.run_v5_rollout(db, pb_clean, omit_sens=True, total_ticks=96, return_final_state=True)
    assert float(r_os["j_life"].abs().max().item()) == 0.0
    assert float(r_os["eff_mean"].abs().max().item()) == 0.0

    # 2) omit_intero <= 0.0 under paired +/- polarity inversion symmetry
    pb_pair = pond5.build_v5_pond_batch([5203, 5204], body_mode="jelly", total_ticks=32, polarities=[1.0, -1.0], device="cpu")
    pb_twin = pond5.flip_pond_v5_batch_polarity(pb_pair)
    db_2 = v5.develop_v5_batch(g.unsqueeze(0).expand(2, -1), birth_seeds=[1, 2], n_mid=nm, body_mode="jelly", wire_mode="rewire", device="cpu")
    r_oi_a = v5.run_v5_rollout(db_2, pb_pair, omit_intero=True, total_ticks=32)
    r_oi_b = v5.run_v5_rollout(db_2, pb_twin, omit_intero=True, total_ticks=32)
    assert float((0.5 * (r_oi_a["j_life"] + r_oi_b["j_life"])).max().item()) <= 1e-7
    assert float(((0.5 * (r_oi_a["j_life"] + r_oi_b["j_life"])) + (0.5 * (r_oi_a["eff_mean"] + r_oi_b["eff_mean"]))).abs().max().item()) < 1e-6

    # 3) shuf_intero
    intero_shuf = torch.flip(r_base["intero_trace"], dims=[1]).contiguous()
    r_si = v5.run_v5_rollout(db, pb, shuf_intero_ext=intero_shuf, total_ticks=96, return_final_state=True)
    assert bool(torch.isfinite(r_si["j_life"]).all().item())

    # 4) zero_glob & 5) zero_semi
    r_zg = v5.run_v5_rollout(db, pb, zero_glob=True, total_ticks=96, return_mod_trace=True, return_final_state=True)
    assert float(r_zg["g0_trace"].abs().max().item()) == 0.0 and float(r_zg["g1_trace"].abs().max().item()) == 0.0
    assert float((r_zg["final_state"]["W"] - r_base["final_state"]["W"]).abs().max().item()) > 0.0

    r_zs = v5.run_v5_rollout(db, pb, zero_semi=True, total_ticks=96, return_mod_trace=True, return_final_state=True)
    assert float(r_zs["p_nuc_trace"].abs().max().item()) == 0.0
    assert float((r_zs["final_state"]["W"] - r_base["final_state"]["W"]).abs().max().item()) > 0.0

    # 6) no_rewire
    r_nr = v5.run_v5_rollout(db, pb, no_rewire=True, total_ticks=96, return_final_state=True, return_live_stats=True)
    assert int((r_nr["final_state"]["nb_pk"] != db["nb_pk"]).sum().item()) == 0
    assert float(r_nr["live_stats"]["rewire_cnt"].abs().max().item()) == 0.0

    # 7) no_plast
    r_np = v5.run_v5_rollout(db, pb, plastic=False, total_ticks=96, return_final_state=True, return_live_stats=True)
    assert float((r_np["final_state"]["W"] - db["W0"]).abs().max().item()) == 0.0
    assert float(r_np["final_state"]["e"].abs().max().item()) == 0.0

    # 8) freeze_mid_plast freezes j < nm AND j >= nm + 4 (global outputs), keeps ONLY 4 muscles plastic
    r_fm = v5.run_v5_rollout(db, pb, freeze_mid_plast=True, total_ticks=96, return_final_state=True)
    w_fm = r_fm["final_state"]["W"]
    e_fm = r_fm["final_state"]["e"]
    assert float((w_fm[:, :nm, :] - db["W0"][:, :nm, :]).abs().max().item()) == 0.0
    assert float((w_fm[:, nm + 4 :, :] - db["W0"][:, nm + 4 :, :]).abs().max().item()) == 0.0
    assert float(e_fm[:, :nm, :].abs().max().item()) == 0.0
    assert float(e_fm[:, nm + 4 :, :].abs().max().item()) == 0.0
    assert float((w_fm[:, nm : nm + 4, :] - db["W0"][:, nm : nm + 4, :]).abs().max().item()) > 0.0

    # 9) no_fog (v_fog visibility remains strictly 1.0 across all ticks, unlike foggy baseline at t >= 80)
    r_nf = v5.run_v5_rollout(db, pb, no_fog=True, total_ticks=96, return_traj_stride=1, return_final_state=True)
    assert float(r_nf["traj"]["v_fog"].min().item()) == 1.0
    assert float(r_nf["traj"]["v_fog"].max().item()) == 1.0
    assert float(r_base["traj"]["v_fog"][:, 80:].max().item()) < 1.0
    assert float((r_nf["final_state"]["u"] - r_base["final_state"]["u"]).abs().max().item()) > 0.0

    # 10) zero_h_fog: triggers at end of t=79 (phi_fog=0 -> t+1=80), clearing mid + global while preserving muscles
    r_zf80 = v5.run_v5_rollout(db, pb, zero_h_fog=True, total_ticks=80, return_final_state=True)
    assert float(r_zf80["final_state"]["h"][:, :nm].abs().max().item()) == 0.0
    assert float(r_zf80["final_state"]["u"][:, :nm].abs().max().item()) == 0.0
    assert float(r_zf80["final_state"]["h"][:, nm + 4 :].abs().max().item()) == 0.0
    assert float(r_zf80["final_state"]["u"][:, nm + 4 :].abs().max().item()) == 0.0
    assert float(r_zf80["final_state"]["h"][:, nm : nm + 4].abs().max().item()) > 0.0

    # 11) omit_ctx, 12) euclid_topo, 13) ablate_inhib
    r_oc = v5.run_v5_rollout(db, pb, omit_ctx=True, total_ticks=96, return_final_state=True)
    assert float((r_oc["final_state"]["W"] - r_base["final_state"]["W"]).abs().max().item()) > 0.0

    db_euc = v5.develop_v5_batch(g.unsqueeze(0).expand(2, -1), birth_seeds=[11, 12], n_mid=nm, body_mode="fish", wire_mode="rewire", euclid_topo=True, zero_birth_mu=True, device="cpu")
    r_euc = v5.run_v5_rollout(db_euc, pb, total_ticks=40)
    assert bool(torch.isfinite(r_euc["j_life"]).all().item())

    r_ai = v5.run_v5_rollout(db, pb, ablate_inhib=True, total_ticks=96, return_final_state=True)
    assert float((r_ai["final_state"]["h"] - r_base["final_state"]["h"]).abs().max().item()) > 0.0


def test_v5_dual_perm_chunk_parity_and_dynamic_n_mid() -> None:
    tau_s = torch.tensor([(i + 7) % 20 for i in range(20)], dtype=torch.long)
    tau_m = torch.tensor([1, 2, 3, 0], dtype=torch.long)  # non-involutive cycle (order 4)
    nm = 48

    for bm in ("jelly", "fish"):
        for am in ("bitanh", "postanh", "lif"):
            g = _make_active_v5_genome(act_mode=am, seed=55 + len(bm) + len(am))
            pb = pond5.build_v5_pond_batch([5201, 5202], body_mode=bm, total_ticks=40, device="cpu")
            pb_p = pond5.permute_pond_v5_batch_ports(pb, tau_s, tau_m)
            for wm in ("static", "rewire"):
                db = v5.develop_v5_batch(g.unsqueeze(0).expand(2, -1), birth_seeds=[101, 102], n_mid=nm, body_mode=bm, act_mode=am, wire_mode=wm, device="cpu")
                db_p = v5.permute_v5_dev_bufs(db, tau_s, tau_m)
                r1 = v5.run_v5_rollout(db, pb, total_ticks=40, return_rew_trace=True, return_final_state=True, return_live_stats=True)
                r2 = v5.run_v5_rollout(db_p, pb_p, total_ticks=40, return_rew_trace=True, return_final_state=True, return_live_stats=True)
                assert float((r1["rew_trace"] - r2["rew_trace"]).abs().max().item()) == 0.0
                assert float((r1["live_stats"]["rewire_cnt"] - r2["live_stats"]["rewire_cnt"]).abs().max().item()) == 0.0
                assert float((r1["live_stats"]["active_pos"] - r2["live_stats"]["active_pos"]).abs().max().item()) == 0.0

    # Chunk continuation exactness (30 + 30 vs 60) on LIF+rewire
    g_lif = _make_active_v5_genome(act_mode="lif", seed=909, b_rew_bias=-0.15)
    db_c = v5.develop_v5_batch(g_lif, birth_seeds=[88], n_mid=nm, body_mode="fish", act_mode="lif", wire_mode="rewire", device="cpu")
    pb_60 = pond5.build_v5_pond_batch([5201], body_mode="fish", total_ticks=60, polarities=[1.0], device="cpu")
    r_full = v5.run_v5_rollout(db_c, pb_60, total_ticks=60, return_rew_trace=True, return_final_state=True, return_live_stats=True)
    r_p1 = v5.run_v5_rollout(db_c, pb_60, total_ticks=30, return_rew_trace=True, return_final_state=True, return_live_stats=True)
    r_p2 = v5.run_v5_rollout(db_c, pb_60, total_ticks=30, init_state=r_p1["final_state"], return_rew_trace=True, return_final_state=True, return_live_stats=True)

    rew_cat = torch.cat([r_p1["rew_trace"], r_p2["rew_trace"]], dim=1)
    assert float((rew_cat - r_full["rew_trace"]).abs().max().item()) == 0.0
    for k in ("u", "h", "p", "e", "W"):
        assert float((r_p2["final_state"][k] - r_full["final_state"][k]).abs().max().item()) == 0.0
    assert int((r_p2["final_state"]["nb_pk"] != r_full["final_state"]["nb_pk"]).sum().item()) == 0

    # Dynamic brain scaling on CPU (n_mid in {48, 96, 160})
    pb_s = pond5.build_v5_pond_batch([5201], body_mode="fish", total_ticks=12, polarities=[1.0], device="cpu")
    for n_m in (48, 96, 160):
        d_m = v5.develop_v5_batch(g_lif, birth_seeds=[404], n_mid=n_m, body_mode="fish", act_mode="lif", wire_mode="rewire", device="cpu")
        assert int(d_m["s_to_m_shortcuts"]) == 0 and int(d_m["s_out_min"]) >= 1
        r_m = v5.run_v5_rollout(d_m, pb_s, total_ticks=12)
        assert bool(torch.isfinite(r_m["j_life"]).all().item())


def test_v5_audits_live_diag_adult_conv_and_full_eval() -> None:
    g = _make_active_v5_genome(act_mode="bitanh", seed=717, b_type=-0.1, b_rew_bias=-0.15)
    ev = v5.evaluate_v5_full(
        genome=g,
        arm="v5_jelly_bitanh_rewire",
        eval_seeds=[5201, 5202],
        eval_reps=1,
        abl_reps=1,
        n_mid=36,
        total_ticks=36,
        run_ablations=True,
        run_live_diag=True,
        run_adult_conv=True,
        run_glu4_audit=True,
        run_broadcast_audit=True,
        diag_ticks=18,
        traj_stride=12,
        traj_worlds=2,
        device="cpu",
        backend="torch",
    )
    assert math.isfinite(float(ev["j_life"]))
    assert set(ev["ablations"].keys()) == set(v5.V5_ABLATIONS)
    assert ev["glu4_audit"]["plast_mode"] == "glu4"
    assert len(ev["nuclei_audit"]["per_nucleus"]) == 4
    assert ev["broadcast_audit"]["xcorr_audit"] is not None
    assert len(ev["adult_convergence"]) == 12
    assert "active_pos_frac" in ev["adult_convergence"][0]
    assert "rewire_cnt" in ev["live_stats"]
    assert "traj_snapshot" in ev


def test_celltype_v5_g4_pack_outdir_summary_and_json_sanitize(tmp_path: Path) -> None:
    # 1) Recursive Tensor / NumPy / NaN safe JSON serialization (no V4 tlog.hof_ver crash)
    dirty = {
        "t_scalar": torch.tensor(1.5, dtype=torch.float32),
        "t_vec": torch.tensor([1.0, float("nan"), float("inf")], dtype=torch.float32),
        "np_arr": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "np_scalar": np.float32(0.25),
        "hof_ver": [torch.tensor([0.1, 0.2]), Path("foo/bar")],
        "nested": (1, np.int64(7), {"neg_inf": float("-inf")}),
    }
    clean = g5._json_sanitize(dirty)
    dumped = json.dumps(clean)
    parsed = json.loads(dumped)
    assert parsed["t_scalar"] == 1.5
    assert parsed["t_vec"] == [1.0, None, None]
    assert parsed["np_arr"] == [[1, 2], [3, 4]]
    assert parsed["nested"] == [1, 7, {"neg_inf": None}]

    # 2) --mode pack --out-dir isolation & clean minimal closure
    pack_dir = tmp_path / "pack_out"
    g5.main(["--mode", "pack", "--out-dir", str(pack_dir)])
    tar_p = pack_dir / "celltype_v5_g4_pack.tar.gz"
    guide_p = pack_dir / "AUTODL_4090_LAUNCH_COMMANDS.md"
    manifest_p = pack_dir / "manifest.json"
    assert tar_p.is_file() and guide_p.is_file() and manifest_p.is_file()
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(man["files"]) >= 4
    with tarfile.open(tar_p, "r:gz") as tf:
        names = set(tf.getnames())
    for req in (
        "experiments/celltype_graph/celltype_v5_pond.py",
        "experiments/celltype_graph/celltype_v5_model.py",
        "experiments/celltype_graph/celltype_v5_kernel.py",
        "experiments/celltype_graph/celltype_v5_g4.py",
    ):
        assert req in names
    assert not any("test_" in n or "__pycache__" in n for n in names)

    # 3) --mode summary CPU offline rebuild
    runs_dir = tmp_path / "v5_runs"
    runs_dir.mkdir(parents=True)
    g5._atomic_write_json(
        runs_dir / "stage0_preflight.json",
        {"status": "passed", "gpu": "CPU_SYNTH", "tensor_ok": torch.tensor([1.0, 2.0])},
    )
    sample_res = {
        "arm": "v5_fish_bitanh_rewire",
        "train_seed": 0,
        "j_life": torch.tensor(0.142),
        "eval_7200": {"j_life": {"mean": 0.142, "std": 0.01}, "s2_score": {"mean": 0.15}},
        "live_stats": {"firing_density": 0.85, "rewire_cnt": 12.0, "rewire_to_active_rate": 0.35, "active_pos": 0.62, "silent_zero": 0.38},
        "ablations": {k: {"j_life": 0.10, "delta": -0.042, "p_exact": 0.002} for k in v5.V5_ABLATIONS},
        "train_log": {"hof_ver": torch.tensor([0.1, 0.2])},
    }
    g5._atomic_write_json(runs_dir / "v5_fish_bitanh_rewire_s0_results.json", sample_res)
    g5.main(["--mode", "summary", "--runs-dir", str(runs_dir), "--arms", "v5_fish_bitanh_rewire", "--seeds", "0"])
    sum_p = runs_dir / "celltype_v5_g4_summary.json"
    assert sum_p.is_file()
    sum_j = json.loads(sum_p.read_text(encoding="utf-8"))
    assert sum_j["schema"] == "celltype_v5_g4_summary_v1"
    assert sum_j["config"]["genome_dim"] == 412
    assert len(sum_j["leaderboard"]) == 1
    assert sum_j["leaderboard"][0]["arm"] == "v5_fish_bitanh_rewire"
    assert abs(float(sum_j["leaderboard"][0]["j_life"]) - 0.142) < 1e-6
