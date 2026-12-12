"""Offline CPU unit tests for V10-A 416D puzzle developmental genome, bottleneck write-back, and G4 runner."""

from __future__ import annotations

import math

import torch

from experiments.genomic_agent import mac_ns_v9_ga as v9_ga
from experiments.genomic_agent import mac_ns_v9_outgoing as v9
from experiments.genomic_agent import mac_ns_v10a_g4 as v10a_g4
from experiments.genomic_agent import mac_ns_v10a_puzzle as v10a


def test_v10a_416d_schema_and_decode_invariants() -> None:
    assert v10a.V10A_DIM == 416
    assert len(v10a.V10A_BLOCKS) == 7
    covered: list[int] = []
    for sl in v10a.V10A_BLOCKS:
        covered.extend(range(*sl.indices(v10a.V10A_DIM)))
    assert covered == list(range(v10a.V10A_DIM))

    lo, hi = v10a.make_wide_v10a_bounds()
    assert lo.shape == (416,) and hi.shape == (416,)
    assert bool((hi > lo).all().item())

    rng = torch.Generator(device="cpu").manual_seed(20261210)
    xs = v9_ga.sample_wide_lhs(5, lo, hi, rng=rng)
    dec = v10a.decode_v10a_genome(xs)
    assert dec["nuc_mu"].shape == (5, 4, 3)
    assert dec["cell_w1"].shape == (5, 6, 6)
    assert dec["w_node"].shape == (5, 7, 3)
    assert dec["wire_w1"].shape == (5, 4, 5, 10)
    assert dec["wire_w2"].shape == (5, 4, 2, 5)
    assert dec["wire_b2"].shape == (5, 4, 2)
    assert bool((dec["gamma_d"] > 0.0).all().item())
    for k, v in dec.items():
        if k != "d_ticks":
            assert bool(torch.isfinite(v).all().item()), k


def test_v10a_exact_v9_zero_degeneracy_cpu() -> None:
    dev = torch.device("cpu")
    g_v9 = v9.make_v9_init_center()
    g_deg = v10a.make_v10a_v9_degenerate_genome(g_v9)
    assert g_deg.shape == (416,)

    sb_v9, pb_v9 = v9.init_mac_v9_batch(raw_genomes=g_v9[None, :], birth_seeds=[123], arm="a", device=dev)
    sb_10, pb_10 = v10a.init_mac_v10a_batch(raw_genomes=g_deg[None, :], birth_seeds=[123], out_flow_arm="a", device=dev)
    sb_10e, pb_10e = v10a.init_mac_v10a_batch(
        raw_genomes=g_deg[None, :], birth_seeds=[123], out_flow_arm="a", euclid_topo=True, zero_birth_mu=True, device=dev
    )

    assert float((pb_v9["pos_src_u"] - pb_10["pos_src_u"]).abs().max().item()) == 0.0
    assert float((pb_v9["n_send_p4_b"] - pb_10["n_send_p4_b"]).abs().max().item()) < 1e-6
    assert float((pb_v9["n_tis_p2_b"] - pb_10["n_tis_p2_b"]).abs().max().item()) < 1e-6
    assert float((pb_v9["syn_d2_u"].sort(dim=-1).values - pb_10["syn_d2_u"].sort(dim=-1).values).abs().max().item()) < 1e-6
    assert float((sb_v9["W_out"] - sb_10["W_out"]).abs().max().item()) < 1e-6
    assert int((pb_10["syn_dst_out"] != pb_10e["syn_dst_out"]).sum().item()) == 0
    assert float((sb_10["W_out"] - sb_10e["W_out"]).abs().max().item()) == 0.0


def test_v10a_canonicalize_nuclei_by_x_zero_drift() -> None:
    dev = torch.device("cpu")
    rng = torch.Generator(device="cpu").manual_seed(777)
    lo, hi = v10a.make_wide_v10a_bounds()
    g0 = v10a.canonicalize_nuclei_by_x(v9_ga.sample_wide_lhs(1, lo, hi, rng=rng)[0])

    # Apply non-trivial permutation to the 4 nuclei AND columns 1..4 of W1_cell
    perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    g_perm = g0.clone()
    g_perm[v10a.OFF_NUC : v10a.OFF_CELL] = g_perm[v10a.OFF_NUC : v10a.OFF_CELL].view(4, 12)[perm].reshape(-1)
    w1 = g_perm[v10a.OFF_CELL : v10a.OFF_CELL + 36].view(6, 6).clone()
    w1[:, 1:5] = w1[:, 1:5][:, perm]
    g_perm[v10a.OFF_CELL : v10a.OFF_CELL + 36] = w1.reshape(-1)

    g_rec = v10a.canonicalize_nuclei_by_x(g_perm)
    assert float((g0 - g_rec).abs().max().item()) == 0.0

    sb1, pb1 = v10a.init_mac_v10a_batch(raw_genomes=g0[None, :], birth_seeds=[55], device=dev)
    sb2, pb2 = v10a.init_mac_v10a_batch(raw_genomes=g_perm[None, :], birth_seeds=[55], device=dev)
    assert int((pb1["syn_dst_out"] != pb2["syn_dst_out"]).sum().item()) == 0
    assert float((sb1["W_out"] - sb2["W_out"]).abs().max().item()) == 0.0
    assert float((pb1["n_send_p4_b"] - pb2["n_send_p4_b"]).abs().max().item()) == 0.0


def test_v10a_fused_parallel_wire_matches_naive_branches() -> None:
    rng = torch.Generator(device="cpu").manual_seed(999)
    c_sz, e_sz = 3, 64
    e_f = torch.randn((c_sz, e_sz, 10), generator=rng)
    w1 = torch.randn((c_sz, 4, 5, 10), generator=rng)
    b1 = torch.randn((c_sz, 4, 5), generator=rng)
    w2 = torch.randn((c_sz, 4, 2, 5), generator=rng)
    b2 = torch.randn((c_sz, 4, 2), generator=rng)

    fused = v10a._eval_parallel_wire_fused(e_f, w1, b1, w2, b2)
    naive = torch.zeros((c_sz, e_sz, 2), dtype=torch.float32)
    for m in range(4):
        q = torch.tanh(torch.bmm(e_f, w1[:, m].transpose(1, 2)) + b1[:, m, None, :])
        naive = naive + torch.bmm(q, w2[:, m].transpose(1, 2)) + b2[:, m, None, :]
    assert float((fused - naive).abs().max().item()) < 1e-5


def test_v10a_topology_ablations_and_cpu_dual_perm() -> None:
    dev = torch.device("cpu")
    rng = torch.Generator(device="cpu").manual_seed(1234)
    lo, hi = v10a.make_wide_v10a_bounds()
    g = v9_ga.sample_wide_lhs(2, lo, hi, rng=rng)
    g[:, 0] = math.log(4.0)

    sb_full, pb_full = v10a.init_mac_v10a_batch(raw_genomes=g, birth_seeds=[11, 12], device=dev)
    sb_zmu, pb_zmu = v10a.init_mac_v10a_batch(raw_genomes=g, birth_seeds=[11, 12], zero_birth_mu=True, device=dev)
    sb_euc, pb_euc = v10a.init_mac_v10a_batch(raw_genomes=g, birth_seeds=[11, 12], euclid_topo=True, device=dev)

    # Zero S->M shortcuts and zero self-loops
    gs = v9.compute_outgoing_graph_stats(pb_full["syn_dst_out"][0].T)
    assert gs["s_to_m_shortcuts"] == 0
    mid_dst = pb_full["syn_dst_out"][0, :, v10a.P_DIM :].T  # (768, 8)
    self_ids = torch.arange(v10a.N_MID, dtype=torch.int16)[:, None]
    assert int((mid_dst == self_ids).sum().item()) == 0

    # zero_birth_mu keeps topology identical while changing birth weights
    assert int((pb_full["syn_dst_out"] != pb_zmu["syn_dst_out"]).sum().item()) == 0
    assert float((sb_full["W_out"] - sb_zmu["W_out"]).abs().max().item()) > 1e-3
    # euclid_topo changes at least some selected outgoing edges for non-zero wire weights
    assert int((pb_full["syn_dst_out"] != pb_euc["syn_dst_out"]).sum().item()) > 0

    # CPU pure-FP32 dual_perm equivariance on 3-tick rollout
    st = v9_ga.build_v9_stream("ep3_a4", [5101, 5102], split="dev", era_len=30, device=dev)
    k_run = 3
    pp = torch.randperm(v10a.P_DIM, generator=rng)
    ap = torch.tensor([1, 0], dtype=torch.long)
    mid_i = torch.arange(v10a.N_MID, dtype=torch.long)
    tis_p = torch.cat([mid_i, v10a.N_MID + ap], dim=0)
    send_p = torch.cat([pp, v10a.P_DIM + mid_i], dim=0)

    sb_a, pb_a = v10a.init_mac_v10a_batch(raw_genomes=g, birth_seeds=[21, 22], device=dev)
    sb_b, pb_b = v9.permute_mac_v9_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    v9.run_mac_v9_rollout_torch(
        b_size=2, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, input_mode="pulse",
        r_hit=st.r_hit, r_miss=st.r_miss, r_off=st.r_off,
        obs_unit=st.obs_unit[:k_run], tgt_unit=st.target_unit[:k_run], rdy_unit=st.ready_unit[:k_run],
        score_mask=None, shuffled_rewards=None, state_bufs=sb_a, param_bufs=pb_a,
    )
    v9.run_mac_v9_rollout_torch(
        b_size=2, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, input_mode="pulse",
        r_hit=st.r_hit, r_miss=st.r_miss, r_off=st.r_off,
        obs_unit=st.obs_unit[:k_run, :, pp].contiguous(),
        tgt_unit=v9.map_dual_sign_target(st.target_unit[:k_run], ap).contiguous(),
        rdy_unit=st.ready_unit[:k_run], score_mask=None, shuffled_rewards=None,
        state_bufs=sb_b, param_bufs=pb_b,
    )
    assert float((sb_a["h"][:, tis_p] - sb_b["h"]).abs().max().item()) < 1e-5
    assert float((sb_a["W_out"][:, :, send_p] - sb_b["W_out"]).abs().max().item()) < 1e-5


def test_v10a_bottleneck_writeback_mse_drop_and_frozen_topo_row() -> None:
    dev = torch.device("cpu")
    rng = torch.Generator(device="cpu").manual_seed(2026)
    lo, hi = v10a.make_wide_v10a_bounds()
    g_p = v10a.canonicalize_nuclei_by_x(v9_ga.sample_wide_lhs(2, lo, hi, rng=rng))
    _, pb = v10a.init_mac_v10a_batch(raw_genomes=g_p, birth_seeds=[31, 32], return_wb_cache=True, device=dev)

    dw = torch.randn((2, v10a.K_SYN * v10a.N_SEND), generator=rng) * 0.3
    g_new, st = v10a.run_v10a_bottleneck_writeback(
        parent_genomes=g_p, wb_e_sel=pb["wb_e_sel"], wb_dw=dw,
        beta_lam=0.20, lam_reg=1e-2, lr=0.02, n_steps=15, device=dev,
    )
    assert st["wb_mse_after"] < st["wb_mse_before"]
    assert st["wb_delta_l2"] > 0.0
    assert bool(torch.isfinite(g_new).all().item())
    # Non-wire blocks [0:148] untouched
    assert float((g_p[:, : v10a.OFF_WIRE] - g_new[:, : v10a.OFF_WIRE]).abs().max().item()) == 0.0
    # Topology row W2_a [55:60] and b2_a [65:66] strictly frozen
    wp = g_p[:, v10a.OFF_WIRE :].reshape(2, 4, 67)
    wn = g_new[:, v10a.OFF_WIRE :].reshape(2, 4, 67)
    assert float((wp[:, :, 55:60] - wn[:, :, 55:60]).abs().max().item()) == 0.0
    assert float((wp[:, :, 65:66] - wn[:, :, 65:66]).abs().max().item()) == 0.0


def test_v10a_g4_helpers() -> None:
    assert v10a.normalize_v10a_arm("ga") == "ga"
    assert v10a.normalize_v10a_arm("wb") == "wb"
    assert v10a.v10a_arm_name("wb") == "v10a_wb"
    assert v10a_g4.V10A_SCRIPT.endswith("mac_ns_v10a_puzzle.py")
    assert v10a_g4._resolve_backup_dir("none") is None
