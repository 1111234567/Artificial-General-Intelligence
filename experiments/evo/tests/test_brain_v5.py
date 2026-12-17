from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from experiments.evo.brains import celltype_v5 as v5
from experiments.evo.brains import celltype_v5_kernel as k_v5
from experiments.evo.spec import validate_compatibility
from experiments.evo.worlds import get_world, pond_homeostat, pond_v5


# ---------------------------------------------------------------------------
# 1. 412D Layout, Canonicalization, Bounds, Init & Zero-Degeneracy
# ---------------------------------------------------------------------------


def test_v5_412d_layout_blocks_arms_canonicalize_and_zero_degen() -> None:
    assert v5.V5_DIM == 412
    assert v5.V5_P_SENS == 20
    assert v5.V5_A_PORTS == 4
    assert v5.V5_G_GLOB == 4
    assert v5.V5_N_OUT == 8
    assert v5.V5_N_NUCLEI == 4
    assert v5.V5_GLU_DIM == 105
    assert v5.get_v5_dim("glu4") == 412

    blocks, core_idx, whole_idx = v5.get_v5_blocks("glu4")
    assert len(blocks) == 6
    covered: list[int] = []
    for sl in blocks:
        assert isinstance(sl, slice)
        assert 0 <= sl.start < sl.stop <= v5.V5_DIM
        covered.extend(range(sl.start, sl.stop))
    assert covered == list(range(v5.V5_DIM))
    assert set(core_idx) | set(whole_idx) == set(range(len(blocks)))
    assert not (set(core_idx) & set(whole_idx))

    assert len(v5.ALL_V5_ARMS) == 12
    assert v5.ALL_V51_ARMS == ("v51_fish_postanh_rewire", "v51_fish_lif_rewire")
    for arm in v5.ALL_V5_ARMS:
        sp = v5.parse_v5_arm(arm)
        assert sp.world_id == "pond_v5"
        assert sp.op_id == "meta4i_v3"
        assert sp.plast_mode == "glu4"
    for arm in v5.ALL_V51_ARMS:
        sp = v5.parse_v51_arm(arm)
        assert sp.world_id == "pond_homeostat"
        assert sp.op_id == "ga_natural"
        assert sp.body_mode == "fish" and sp.wire_mode == "rewire"
    with pytest.raises(ValueError):
        v5.parse_v5_arm("v5_nonexistent_arm")
    with pytest.raises(ValueError):
        v5.parse_v51_arm("v51_fish_postanh_static")

    # Wide bounds + init_v5_genome
    for act_mode, expected_sw0 in (("bitanh", 0.45), ("postanh", 0.45), ("lif", 1.2)):
        low, high = v5.make_wide_v5_bounds(act_mode)
        assert low.shape == (412,) and high.shape == (412,)
        assert bool(torch.isfinite(low).all().item()) and bool(torch.isfinite(high).all().item())
        assert bool((high > low).all().item())
        g0 = v5.init_v5_genome(act_mode)
        assert g0.shape == (412,) and bool(torch.isfinite(g0).all().item())
        dec0 = v5.decode_v5_genomes(g0)
        assert abs(float(dec0["type_sigma_w0"][0].item()) - expected_sw0) < 1e-4

    # Canonicalization sorts 4 Gaussian nuclei by mu_x AND co-permutes W1_cell[:, 3:7]
    rng = torch.Generator(device="cpu").manual_seed(2026)
    g_raw = torch.randn((412,), generator=rng, dtype=torch.float32) * 0.6
    g_can = v5.canonicalize_v5_genome(g_raw)
    assert torch.equal(g_can, v5.canonicalize_v5_genome(g_can))
    dec_can = v5.decode_v5_genomes(g_can)
    mu_x = dec_can["nuc_mu"][:, 0]
    assert bool((mu_x[:-1] <= mu_x[1:]).all().item())

    # Permuting the 4 nuclei slots + W1_cell columns 3:7 yields exact same canonicalized genome
    g_perm = g_can.clone()
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    nucs = g_perm[v5.OFF_NUC : v5.OFF_CELL].reshape(4, 5)
    g_perm[v5.OFF_NUC : v5.OFF_CELL] = nucs[perm].reshape(-1)
    w1_end = v5.OFF_CELL + 6 * 8
    w1 = g_perm[v5.OFF_CELL : w1_end].reshape(6, 8)
    w1[:, 3:7] = w1[:, 3:7][:, perm]
    g_perm[v5.OFF_CELL : w1_end] = w1.reshape(-1)
    g_recan = v5.canonicalize_v5_genome(g_perm)
    assert torch.equal(g_can, g_recan)

    # Batch canonicalize + zero-degenerate genome invariants
    g_bat = v5.canonicalize_v5_genome(torch.stack([g_raw, g_perm], dim=0))
    assert g_bat.shape == (2, 412)
    g_zero = v5.make_v5_zero_degenerate_genome()
    dec_z = v5.decode_v5_genomes(g_zero)
    assert float(dec_z["W2_mu"].abs().max().item()) == 0.0
    assert float(dec_z["W_h"].abs().max().item()) == 0.0
    assert float(dec_z["W_f"].abs().max().item()) == 0.0
    assert float(dec_z["b_i"][..., 0].max().item()) <= -14.0
    assert float(dec_z["b_rew"].max().item()) <= -14.0


# ---------------------------------------------------------------------------
# 2. Port Layout & Exact 0.0 Dual Port-Permutation across Both Worlds
# ---------------------------------------------------------------------------


def test_v5_port_layout_and_dual_permutation_zero_both_worlds() -> None:
    validate_compatibility(v5.BRAIN_SPEC, get_world("pond_v5").spec, body="jelly")
    validate_compatibility(v5.BRAIN_SPEC, get_world("pond_v5").spec, body="fish")
    validate_compatibility(v5.BRAIN_SPEC, get_world("pond_homeostat").spec, body="fish")

    rng = torch.Generator(device="cpu").manual_seed(91)
    tau_s = torch.randperm(20, generator=rng, dtype=torch.long)
    tau_m = torch.randperm(4, generator=rng, dtype=torch.long)
    g = v5.canonicalize_v5_genome(v5.init_v5_genome("postanh") + 0.12 * torch.randn((412,), generator=rng))

    for wid, bm, am in (
        ("pond_v5", "jelly", "bitanh"),
        ("pond_v5", "fish", "lif"),
        ("pond_homeostat", "fish", "postanh"),
    ):
        we = get_world(wid)
        pb = we.build_batch([5201, 5202], body_mode=bm, total_ticks=20, device="cpu")
        pb_perm = we.permute_ports(pb, tau_s, tau_m)

        dev_b = v5.develop_v5_batch(
            g[None, :].expand(2, 412),
            birth_seeds=[101, 202],
            n_mid=64,
            body_mode=bm,
            act_mode=am,
            wire_mode="rewire",
            device="cpu",
        )
        assert dev_b["s_to_m_shortcuts"] == 0
        assert dev_b["s_out_min"] >= 1
        assert dev_b["node_type"].shape == (2, 72)
        assert bool((dev_b["node_type"][:, 64:] == v5.V5_TYPE_EXC).all().item())

        dev_perm = v5.permute_v5_dev_bufs(dev_b, tau_s, tau_m)
        r_a = v5.rollout_v5_pytorch(
            pb,
            nb_pk=dev_b["nb_pk"],
            cand32_pk=dev_b["cand32_pk"],
            node_type=dev_b["node_type"],
            W_init=dev_b["W0"],
            n_dyn4=dev_b["n_dyn4"],
            n_film4=dev_b["n_film4"],
            pi_nuc4=dev_b["pi_nuc4"],
            inv_pi_sum=dev_b["inv_pi_sum"],
            plast_w=dev_b["plast_w"],
            g_lam_pre=dev_b["g_lam_pre"],
            n_mid=64,
            body_mode=bm,
            act_mode=am,
            wire_mode="rewire",
            world_id=wid,
            total_ticks=16,
            return_rew_trace=True,
            return_mod_trace=True,
        )
        r_b = v5.rollout_v5_pytorch(
            pb_perm,
            nb_pk=dev_perm["nb_pk"],
            cand32_pk=dev_perm["cand32_pk"],
            node_type=dev_perm["node_type"],
            W_init=dev_perm["W0"],
            n_dyn4=dev_perm["n_dyn4"],
            n_film4=dev_perm["n_film4"],
            pi_nuc4=dev_perm["pi_nuc4"],
            inv_pi_sum=dev_perm["inv_pi_sum"],
            plast_w=dev_perm["plast_w"],
            g_lam_pre=dev_perm["g_lam_pre"],
            n_mid=64,
            body_mode=bm,
            act_mode=am,
            wire_mode="rewire",
            world_id=wid,
            total_ticks=16,
            return_rew_trace=True,
            return_mod_trace=True,
        )
        assert float((r_a["j_life"] - r_b["j_life"]).abs().max().item()) == 0.0
        assert float((r_a["rew_trace"] - r_b["rew_trace"]).abs().max().item()) == 0.0
        assert float((r_a["g0_trace"] - r_b["g0_trace"]).abs().max().item()) == 0.0
        assert float((r_a["p_nuc_trace"] - r_b["p_nuc_trace"]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Pairwise Tree-Sum p_nuc, s_W Scaling, 4-GLU Manual FP32 & Ring Rewire
# ---------------------------------------------------------------------------


def test_v5_nuclei_pi_tree_sum_sw_scaling_and_broadcast() -> None:
    rng = torch.Generator(device="cpu").manual_seed(33)
    for n_mid in (64, 192, 384):
        pi4 = torch.softmax(torch.randn((3, n_mid, 4), generator=rng, dtype=torch.float32), dim=-1)
        p_mid = torch.randn((3, n_mid), generator=rng, dtype=torch.float32)
        inv_sum = 1.0 / pi4.sum(dim=1).clamp_min(1e-6)
        tree_res = k_v5._reduce_pnuc_tree_torch(pi4, p_mid, inv_sum)
        direct_res = (pi4 * p_mid[:, :, None]).sum(dim=1) * inv_sum
        assert tree_res.shape == (3, 4) and tree_res.dtype == torch.float32
        assert float((tree_res - direct_res).abs().max().item()) < 1e-5

    g = v5.canonicalize_v5_genome(v5.init_v5_genome("bitanh") + 0.15 * torch.randn((412,), generator=rng))
    dev_b = v5.develop_v5_batch(g[None, :], birth_seeds=[77], n_mid=64, device="cpu")
    assert dev_b["pi_nuc4"].shape == (1, 72, 4)
    assert bool((dev_b["pi_nuc4"].sum(dim=-1) <= 1.0 + 1e-5).all().item())
    assert dev_b["n_dyn4"].shape == (1, 72, 4)
    assert bool((dev_b["s_W"] > 0.0).all().item())
    assert dev_b["inv_pi_sum"].shape == (1, 4) and bool(torch.isfinite(dev_b["inv_pi_sum"]).all().item())


def test_v5_manual_fp32_4glu_plasticity_and_circular_rewire() -> None:
    rng = torch.Generator(device="cpu").manual_seed(404)
    g = v5.canonicalize_v5_genome(v5.init_v5_genome("bitanh") + 0.2 * torch.randn((412,), generator=rng))
    # Strongly positive b_rew and b_i so rewiring and plasticity trigger on tick 0
    g[v5.OFF_GLU_EXC + v5.GLU_OFF_BREW] = 3.0
    g[v5.OFF_GLU_INHIB + v5.GLU_OFF_BREW] = 3.0
    g[v5.OFF_GLU_EXC + v5.GLU_OFF_BI + 0] = 1.0
    g[v5.OFF_GLU_EXC + v5.GLU_OFF_BI + 1] = 1.0
    g[v5.OFF_GLU_INHIB + v5.GLU_OFF_BI + 0] = 1.0
    g[v5.OFF_GLU_INHIB + v5.GLU_OFF_BI + 1] = 1.0

    dev_b = v5.develop_v5_batch(
        g[None, :],
        birth_seeds=[17],
        n_mid=64,
        body_mode="jelly",
        act_mode="bitanh",
        wire_mode="rewire",
        device="cpu",
    )
    pb = pond_v5.build_v5_pond_batch([5201], body_mode="jelly", total_ticks=4, device="cpu")

    # Run 2 ticks in rollout_v5_pytorch
    res = v5.rollout_v5_pytorch(
        pb,
        nb_pk=dev_b["nb_pk"],
        cand32_pk=dev_b["cand32_pk"],
        node_type=dev_b["node_type"],
        W_init=dev_b["W0"],
        n_dyn4=dev_b["n_dyn4"],
        n_film4=dev_b["n_film4"],
        pi_nuc4=dev_b["pi_nuc4"],
        inv_pi_sum=dev_b["inv_pi_sum"],
        plast_w=dev_b["plast_w"],
        g_lam_pre=dev_b["g_lam_pre"],
        n_mid=64,
        body_mode="jelly",
        act_mode="bitanh",
        wire_mode="rewire",
        world_id="pond_v5",
        total_ticks=2,
        return_final_state=True,
        return_live_stats=True,
    )
    fs = res["final_state"]
    assert float(res["live_stats"]["rewire_cnt"].sum().item()) > 0.0
    assert not torch.equal(fs["nb_pk"], dev_b["nb_pk"])

    # Manual FP32 single-tick reference on tick 0 using _unpack_glu4_params & helpers
    nm = 64
    n_tis = nm + 8
    pw_world = pond_v5.PondWorldV5(pb)
    x0 = pw_world.obs()
    u0 = torch.zeros((1, n_tis), dtype=torch.float32)
    h0 = torch.zeros((1, n_tis), dtype=torch.float32)
    h_in = torch.cat([x0, h0], dim=1)
    nb0 = dev_b["nb_pk"].clone()
    src0 = (nb0 & 0xFFF).to(torch.long)
    inh0 = (nb0 & (1 << 18)) != 0
    h_i0 = torch.gather(h_in, 1, src0.reshape(1, n_tis * 12)).view(1, n_tis, 12)
    wh0 = dev_b["W0"] * h_i0
    z_pos = torch.where(~inh0, wh0, 0.0).sum(dim=-1)
    z_inh = torch.where(inh0, wh0, 0.0).sum(dim=-1)
    s_W = dev_b["n_dyn4"][..., 1]
    lam_u = dev_b["n_dyn4"][..., 0]
    u1 = (1.0 - lam_u) * u0 + s_W * (z_pos - z_inh)
    h1 = torch.tanh(u1)
    dh1 = h1 - h0

    p_nuc = k_v5._reduce_pnuc_tree_torch(dev_b["pi_nuc4"][:, :nm, :], h1[:, :nm], dev_b["inv_pi_sum"])
    m_semi = (dev_b["pi_nuc4"] * p_nuc[:, None, :]).sum(dim=-1)
    g0_v = 0.5 * (h1[:, nm + 4] + h1[:, nm + 5])
    g1_v = 0.5 * (h1[:, nm + 6] + h1[:, nm + 7])

    nt_l = dev_b["node_type"].to(torch.long)
    pl_node = torch.gather(dev_b["plast_w"], 1, nt_l[:, :, None].expand(1, n_tis, v5.V5_GLU_DIM))
    glu_p = v5._unpack_glu4_params(pl_node)
    pre_a = v5._glu4_pre_inv_branch(
        W_br=glu_p["W_a"], b_br=glu_p["b_a"], h_t=h1[:, :, None], dh_t=dh1[:, :, None],
        m_semi=m_semi[:, :, None], g0=g0_v[:, None, None], g1=g1_v[:, None, None], beta_node=dev_b["n_film4"],
    )
    pre_b = v5._glu4_pre_inv_branch(
        W_br=glu_p["W_b"], b_br=glu_p["b_b"], h_t=h1[:, :, None], dh_t=dh1[:, :, None],
        m_semi=m_semi[:, :, None], g0=g0_v[:, None, None], g1=g1_v[:, None, None], beta_node=None,
    )
    p_r0 = torch.gather(h_in, 1, src0[:, :, 0])
    v0_r0 = torch.where(inh0[:, :, 0], -p_r0, p_r0)
    e1_r0, w1_r0, f_e, f_W, i_e, i_W, u_rew_r0 = v5._glu4_step_from_pre_inv(
        pre_inv_a=pre_a, pre_inv_b=pre_b, v0=v0_r0,
        e=torch.zeros((1, n_tis), dtype=torch.float32),
        w=dev_b["W0"][:, :, 0],
        b_fe=dev_b["n_dyn4"][:, :, 2],
        b_fW=dev_b["n_dyn4"][:, :, 3],
        p=glu_p,
    )
    assert bool((f_e > 0.0).all().item()) and bool((f_W < 1.0).all().item())
    assert bool((i_e > 0.0).all().item()) and bool((i_W > 0.0).all().item())

    r_tick1 = v5.rollout_v5_pytorch(
        pb,
        nb_pk=dev_b["nb_pk"],
        cand32_pk=dev_b["cand32_pk"],
        node_type=dev_b["node_type"],
        W_init=dev_b["W0"],
        n_dyn4=dev_b["n_dyn4"],
        n_film4=dev_b["n_film4"],
        pi_nuc4=dev_b["pi_nuc4"],
        inv_pi_sum=dev_b["inv_pi_sum"],
        plast_w=dev_b["plast_w"],
        g_lam_pre=dev_b["g_lam_pre"],
        n_mid=64,
        body_mode="jelly",
        act_mode="bitanh",
        wire_mode="rewire",
        world_id="pond_v5",
        total_ticks=1,
        return_final_state=True,
    )
    do_rew = u_rew_r0 > 0.0
    assert bool(do_rew.any().item())
    # Rewired synapses reset e=0, W=0; un-rewired synapses match manual FP32 equation < 1e-6
    fs1 = r_tick1["final_state"]
    assert float(fs1["e"][:, :, 0][do_rew].abs().max().item()) == 0.0
    assert float(fs1["W"][:, :, 0][do_rew].abs().max().item()) == 0.0
    if bool((~do_rew).any().item()):
        assert float((fs1["e"][:, :, 0][~do_rew] - e1_r0[~do_rew]).abs().max().item()) < 1e-6
        assert float((fs1["W"][:, :, 0][~do_rew] - w1_r0[~do_rew]).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 4. Chunked Rollout Exact Parity (Both Worlds) & Dynamic n_mid Scaling
# ---------------------------------------------------------------------------


def test_v5_chunked_rollout_exact_parity_both_worlds() -> None:
    rng = torch.Generator(device="cpu").manual_seed(55)
    g = v5.canonicalize_v5_genome(v5.init_v5_genome("postanh") + 0.15 * torch.randn((412,), generator=rng))

    for wid, bm, am in (
        ("pond_v5", "jelly", "bitanh"),
        ("pond_homeostat", "fish", "postanh"),
        ("pond_homeostat", "fish", "lif"),
    ):
        we = get_world(wid)
        pb = we.build_batch([5201, 5202], body_mode=bm, total_ticks=16, device="cpu")
        dev_b = v5.develop_v5_batch(
            g[None, :].expand(2, 412),
            birth_seeds=[31, 47],
            n_mid=64,
            body_mode=bm,
            act_mode=am,
            wire_mode="rewire",
            device="cpu",
        )
        kw = dict(
            nb_pk=dev_b["nb_pk"],
            cand32_pk=dev_b["cand32_pk"],
            node_type=dev_b["node_type"],
            W_init=dev_b["W0"],
            n_dyn4=dev_b["n_dyn4"],
            n_film4=dev_b["n_film4"],
            pi_nuc4=dev_b["pi_nuc4"],
            inv_pi_sum=dev_b["inv_pi_sum"],
            plast_w=dev_b["plast_w"],
            g_lam_pre=dev_b["g_lam_pre"],
            n_mid=64,
            body_mode=bm,
            act_mode=am,
            wire_mode="rewire",
            world_id=wid,
            return_rew_trace=True,
            return_mod_trace=True,
            return_final_state=True,
        )
        full_r = v5.rollout_v5_pytorch(pb, total_ticks=16, **kw)
        c1 = v5.rollout_v5_pytorch(pb, total_ticks=7, **kw)
        c2 = v5.rollout_v5_pytorch(pb, total_ticks=9, init_state=c1["final_state"], **kw)

        rew_cat = torch.cat([c1["rew_trace"], c2["rew_trace"]], dim=1)
        assert float((full_r["rew_trace"] - rew_cat).abs().max().item()) == 0.0
        assert float((full_r["j_life"] - c2["j_life"]).abs().max().item()) == 0.0
        for sk in ("u", "h", "p", "e", "W"):
            assert float((full_r["final_state"][sk] - c2["final_state"][sk]).abs().max().item()) == 0.0
        assert torch.equal(full_r["final_state"]["nb_pk"], c2["final_state"]["nb_pk"])


def test_v5_dynamic_n_mid_scaling_and_stitched_source() -> None:
    g = v5.init_v5_genome("postanh")[None, :]
    for nm in (64, 192, 384):
        dev_b = v5.develop_v5_batch(g, birth_seeds=[12], n_mid=nm, body_mode="fish", act_mode="postanh", wire_mode="rewire", device="cpu")
        assert dev_b["nb_pk"].shape == (1, nm + 8, 12)
        assert dev_b["cand32_pk"].shape == (1, nm + 8, 32)
        assert dev_b["s_out_min"] >= 1
        assert dev_b["s_to_m_shortcuts"] == 0

    for nm in k_v5.V5_N_MIDS:
        plan = k_v5._select_launch_plan(nm)
        assert len(plan) >= 1 and all(isinstance(p, tuple) and len(p) == 4 for p in plan)

    src_v5 = k_v5.build_v5_cuda_source(body_mode="jelly", act_mode="bitanh", rewire_mode=True, n_mid=384)
    assert "#define N_MID 384" in src_v5
    assert "world=pond_v5" in src_v5
    assert "#define ABL_ZERO_H_FOG" in src_v5
    assert "__global__ void" in src_v5

    src_v51 = k_v5.build_v51_cuda_source(act_mode="postanh", rewire_mode=True, n_mid=768)
    assert "#define N_MID 768" in src_v51
    assert "world=pond_homeostat" in src_v51
    assert "#define V51_FLIP_TICK" in src_v51
    assert "V51_ZERO_H_PERIOD" in src_v51
    assert "#define V51_ABL_OMIT_BODY" in src_v51


# ---------------------------------------------------------------------------
# 5. V5 (13) & V5.1 (13) Causal Ablations (incl. omit_body, zero_h_mid, zero_h_fog)
# ---------------------------------------------------------------------------


def test_v5_and_v51_ablation_flags_and_mechanics() -> None:
    assert len(v5.V5_ABLATIONS) == 13
    assert {"no_fog", "zero_h_fog", "omit_intero", "shuf_intero", "no_rewire", "no_plast", "freeze_mid_plast"} <= set(v5.V5_ABLATIONS)
    assert len(v5.V51_ABLATIONS) == 13
    assert {"omit_body", "zero_h_mid", "omit_intero", "omit_ctx", "freeze_mid_plast", "no_rewire"} <= set(v5.V51_ABLATIONS)

    # Snippet bitflag mapping checks
    snip_v5 = get_world("pond_v5").get_cuda_world_snippet(body_mode="fish", act_mode="postanh", no_abl=False)["ablate_flags"]
    snip_v51 = get_world("pond_homeostat").get_cuda_world_snippet(body_mode="fish", act_mode="postanh", no_abl=False)["ablate_flags"]
    assert k_v5._pack_ablate_flags(snip_v5, no_fog=True) == int(snip_v5["no_fog"])
    assert k_v5._pack_ablate_flags(snip_v5, zero_h_fog=True) == int(snip_v5["zero_h_fog"])
    assert k_v5._pack_ablate_flags(snip_v51, omit_body=True) == int(snip_v51["omit_body"])
    assert k_v5._pack_ablate_flags(snip_v51, zero_h_mid=True) == int(snip_v51["zero_h_mid"])

    rng = torch.Generator(device="cpu").manual_seed(707)
    g = v5.canonicalize_v5_genome(v5.init_v5_genome("postanh") + 0.15 * torch.randn((412,), generator=rng))
    nm = 64
    dev_b = v5.develop_v5_batch(
        g[None, :].expand(2, 412), birth_seeds=[11, 22], n_mid=nm,
        body_mode="fish", act_mode="postanh", wire_mode="rewire", device="cpu",
    )
    common = dict(
        nb_pk=dev_b["nb_pk"], cand32_pk=dev_b["cand32_pk"], node_type=dev_b["node_type"],
        W_init=dev_b["W0"], n_dyn4=dev_b["n_dyn4"], n_film4=dev_b["n_film4"],
        pi_nuc4=dev_b["pi_nuc4"], inv_pi_sum=dev_b["inv_pi_sum"], plast_w=dev_b["plast_w"],
        g_lam_pre=dev_b["g_lam_pre"], n_mid=nm, body_mode="fish", act_mode="postanh",
        rewire_mode=True, return_rew_trace=True, return_mod_trace=True, return_final_state=True,
    )

    # A) PondV5 switches: no_plast, freeze_mid_plast, zero_glob, zero_semi, zero_h_fog (suppressed by no_fog)
    pb5 = pond_v5.build_v5_pond_batch([5201, 5202], body_mode="fish", total_ticks=12, device="cpu")
    pb5.phi_fog = torch.tensor([75, 0], dtype=torch.int32)  # world 0 hits (t+1+phi_fog)%120==80 at t=4!
    r_np = k_v5.run_v5_rollout_torch(pb5, world_id="pond_v5", total_ticks=5, plastic=False, **common)
    assert float((r_np["final_state"]["W"] - dev_b["W0"]).abs().max().item()) == 0.0
    assert float(r_np["g0_trace"].abs().max().item()) == 0.0 and float(r_np["p_nuc_trace"].abs().max().item()) == 0.0

    r_fmp = k_v5.run_v5_rollout_torch(pb5, world_id="pond_v5", total_ticks=5, freeze_mid_plast=True, **common)
    assert float((r_fmp["final_state"]["W"][:, :nm, :] - dev_b["W0"][:, :nm, :]).abs().max().item()) == 0.0

    r_zg = k_v5.run_v5_rollout_torch(pb5, world_id="pond_v5", total_ticks=5, zero_glob=True, zero_semi=True, **common)
    assert float(r_zg["g0_trace"].abs().max().item()) == 0.0
    assert float(r_zg["g1_trace"].abs().max().item()) == 0.0
    assert float(r_zg["p_nuc_trace"].abs().max().item()) == 0.0

    r_zhf = k_v5.run_v5_rollout_torch(pb5, world_id="pond_v5", total_ticks=5, zero_h_fog=True, **common)
    fs_zhf = r_zhf["final_state"]
    assert float(fs_zhf["u"][0, :nm].abs().max().item()) == 0.0
    assert float(fs_zhf["h"][0, :nm].abs().max().item()) == 0.0
    assert float(fs_zhf["u"][0, nm + 4 :].abs().max().item()) == 0.0
    assert float(fs_zhf["u"][1, :nm].abs().max().item()) > 0.0  # world 1 phi_fog=0 does not hit at t=4
    assert float(fs_zhf["u"][0, nm : nm + 4].abs().max().item()) > 0.0  # muscles preserved!

    r_zhf_nofog = k_v5.run_v5_rollout_torch(pb5, world_id="pond_v5", total_ticks=5, zero_h_fog=True, no_fog=True, **common)
    assert float(r_zhf_nofog["final_state"]["u"][0, :nm].abs().max().item()) > 0.0

    # B) PondHomeostat switches: omit_body == (omit_ctx + omit_intero) & zero_h_mid @ t % 600 == 0
    pb51 = pond_homeostat.build_v51_pond_batch([5201, 5202], body_mode="fish", total_ticks=610, device="cpu")
    r_ob = k_v5.run_v5_rollout_torch(pb51, world_id="pond_homeostat", total_ticks=10, omit_body=True, **common)
    r_ci = k_v5.run_v5_rollout_torch(pb51, world_id="pond_homeostat", total_ticks=10, omit_ctx=True, omit_intero=True, **common)
    assert float((r_ob["rew_trace"] - r_ci["rew_trace"]).abs().max().item()) == 0.0
    assert float((r_ob["final_state"]["W"] - r_ci["final_state"]["W"]).abs().max().item()) == 0.0
    assert float((r_ob["final_state"]["h"] - r_ci["final_state"]["h"]).abs().max().item()) == 0.0

    # Advance 1 chunk then test tick t=600 boundary for zero_h_mid: must fire at t%600==0 (t=600), leaving muscles intact!
    r_pre = k_v5.run_v5_rollout_torch(pb51, world_id="pond_homeostat", total_ticks=4, **common)
    st_599 = dict(r_pre["final_state"])
    ps_599 = dict(st_599["pond_state"])
    ps_599["t_done"] = 599
    st_599["pond_state"] = ps_599
    r_zhm_base = k_v5.run_v5_rollout_torch(pb51, world_id="pond_homeostat", total_ticks=2, zero_h_mid=False, init_state=st_599, **common)
    r_zhm = k_v5.run_v5_rollout_torch(pb51, world_id="pond_homeostat", total_ticks=2, zero_h_mid=True, init_state=st_599, **common)
    fs_b, fs_z = r_zhm_base["final_state"], r_zhm["final_state"]
    assert float(fs_b["u"][:, :nm].abs().max().item()) > 0.0
    assert float(fs_z["u"][:, :nm].abs().max().item()) == 0.0
    assert float(fs_z["h"][:, :nm].abs().max().item()) == 0.0
    assert float(fs_z["u"][:, nm + 4 :].abs().max().item()) == 0.0
    assert float(fs_z["u"][:, nm : nm + 4].abs().max().item()) > 0.0
    assert float((fs_z["u"][:, nm : nm + 4] - fs_b["u"][:, nm : nm + 4]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Stitched CUDA Zero-Spill & Parity (< 1e-5, dual_perm == 0.0, chunk == 0.0)
# ---------------------------------------------------------------------------


def test_v5_stitched_cuda_zero_spill_and_parity_both_worlds() -> None:
    assert torch.cuda.is_available(), "CUDA required for stitched NVRTC V5/V5.1 kernel parity tests"
    dev = torch.device("cuda")

    # 1) Representative stitched variants across pond_v5 & pond_homeostat: 0 B spill, 0 < regs <= 255, >= 1 blk/SM
    variants = (
        ("pond_v5", 192, "jelly", "bitanh", False, True),
        ("pond_v5", 384, "fish", "postanh", True, True),
        ("pond_v5", 768, "fish", "lif", True, True),
        ("pond_v5", 1152, "fish", "postanh", True, True),
        ("pond_homeostat", 192, "fish", "postanh", True, True),
        ("pond_homeostat", 384, "fish", "postanh", True, True),
        ("pond_homeostat", 768, "fish", "lif", True, True),
        ("pond_homeostat", 1152, "fish", "postanh", True, True),
    )
    for wid, nm, bm, am, rw, pl in variants:
        attrs = k_v5.probe_v5_kernel_attrs(
            world_id=wid, n_mid=nm, body_mode=bm, act_mode=am, rewire_mode=rw, plastic=pl, device=dev,
        )
        assert attrs["local_spill_bytes"] == 0, f"Spill on {(wid, nm, bm, am)}: {attrs}"
        assert 0 < int(attrs["num_regs"]) <= 255
        assert int(attrs["active_blks_per_sm"]) >= 1

    # 2) CUDA vs PyTorch parity < 1e-5 + chunk_state_diff == 0.0 + dual_perm == 0.0 on both worlds
    rep_cases = (
        ("pond_v5", k_v5.BODY_JELLY, k_v5.ACT_BITANH, True),
        ("pond_v5", k_v5.BODY_FISH, k_v5.ACT_POSTANH, True),
        ("pond_homeostat", k_v5.BODY_FISH, k_v5.ACT_POSTANH, True),
        ("pond_homeostat", k_v5.BODY_FISH, k_v5.ACT_LIF, True),
    )
    rng_dp = torch.Generator(device="cpu").manual_seed(5151)
    tau_s = torch.randperm(20, generator=rng_dp, dtype=torch.long, device="cpu").to(dev)
    tau_m = torch.randperm(4, generator=rng_dp, dtype=torch.long, device="cpu").to(dev)

    for wid, bm_id, am_id, rw_flag in rep_cases:
        prob = k_v5._make_synthetic_v5_problem(
            world_id=wid, B=4, n_mid=192, T=24, body_mode=bm_id, act_mode=am_id,
            rewire_mode=rw_flag, seed=9100 + bm_id * 17 + am_id, device=dev,
        )
        r_pt = k_v5.run_v5_rollout_torch(
            **prob, world_id=wid, total_ticks=24, plastic=True,
            return_rew_trace=True, return_mod_trace=True, return_final_state=True,
        )
        r_cu = k_v5.run_v5_rollout_cuda(
            **prob, world_id=wid, total_ticks=24, plastic=True,
            return_rew_trace=True, return_mod_trace=True, return_final_state=True,
        )
        max_diff = max(
            float((r_pt["rew_trace"] - r_cu["rew_trace"]).abs().max().item()),
            float((r_pt["final_state"]["W"] - r_cu["final_state"]["W"]).abs().max().item()),
            float((r_pt["final_state"]["e"] - r_cu["final_state"]["e"]).abs().max().item()),
            float((r_pt["g0_trace"] - r_cu["g0_trace"]).abs().max().item()),
            float((r_pt["p_nuc_trace"] - r_cu["p_nuc_trace"]).abs().max().item()),
        )
        assert max_diff < 1e-5, f"{wid} CUDA vs PyTorch max_diff={max_diff}"
        assert torch.equal(r_pt["final_state"]["nb_pk"], r_cu["final_state"]["nb_pk"])

        # Chunk parity == 0.0 on CUDA
        c1 = k_v5.run_v5_rollout_cuda(**prob, world_id=wid, total_ticks=12, plastic=True, return_final_state=True)
        c2 = k_v5.run_v5_rollout_cuda(**prob, world_id=wid, total_ticks=12, plastic=True, init_state=c1["final_state"], return_final_state=True)
        chunk_state_diff = max(
            float((c2["j_life"] - r_cu["j_life"]).abs().max().item()),
            float((c2["final_state"]["W"] - r_cu["final_state"]["W"]).abs().max().item()),
            float((c2["final_state"]["e"] - r_cu["final_state"]["e"]).abs().max().item()),
            float((c2["final_state"]["u"] - r_cu["final_state"]["u"]).abs().max().item()),
        )
        assert chunk_state_diff == 0.0, f"{wid} chunk_state_diff={chunk_state_diff}"
        assert torch.equal(c2["final_state"]["nb_pk"], r_cu["final_state"]["nb_pk"])

        # Dual port permutation == 0.0 on CUDA
        nm = 192
        n_tis = nm + 8
        src_remap = torch.arange(20 + n_tis, dtype=torch.int32, device=dev)
        src_remap[:20] = tau_s.to(torch.int32)
        src_remap[20 + nm : 20 + nm + 4] = (20 + nm) + tau_m.to(torch.int32)
        row_perm = torch.arange(n_tis, dtype=torch.long, device=dev)
        row_perm[nm : nm + 4] = nm + tau_m
        inv_row_perm = torch.empty_like(row_perm)
        inv_row_perm[row_perm] = torch.arange(n_tis, dtype=torch.long, device=dev)

        def _remap(pk: torch.Tensor) -> torch.Tensor:
            return (src_remap[(pk & 0xFFF).to(torch.long)] | (pk & (~0xFFF))).index_select(1, inv_row_perm).contiguous()

        prob_p = dict(prob)
        prob_p["pond_batch"] = get_world(wid).permute_ports(prob["pond_batch"], tau_s, tau_m)
        prob_p["nb_pk"] = _remap(prob["nb_pk"])
        prob_p["cand32_pk"] = _remap(prob["cand32_pk"])
        for tk in ("W_init", "node_type", "n_dyn4", "n_film4", "pi_nuc4"):
            prob_p[tk] = prob[tk].index_select(1, inv_row_perm).contiguous()
        r_cu_p = k_v5.run_v5_rollout_cuda(
            **prob_p, world_id=wid, total_ticks=24, plastic=True, return_rew_trace=True,
        )
        dual_perm = max(
            float((r_cu["j_life"] - r_cu_p["j_life"]).abs().max().item()),
            float((r_cu["rew_trace"] - r_cu_p["rew_trace"]).abs().max().item()),
        )
        assert dual_perm == 0.0, f"{wid} dual_perm={dual_perm}"


# ---------------------------------------------------------------------------
# 7. Candidate Eval, Full V5/V5.1 Evaluation (p_exact/p_holm/Audits) & Training Smoke
# ---------------------------------------------------------------------------


def test_v5_eval_candidates_and_evaluate_full_both_worlds() -> None:
    rng = torch.Generator(device="cpu").manual_seed(601)
    g0 = v5.canonicalize_v5_genome(v5.init_v5_genome("postanh") + 0.1 * torch.randn((412,), generator=rng))
    g_bad = g0.clone()
    g_bad[10] = float("nan")
    cands = torch.stack([g0, g_bad], dim=0)

    # eval_v5_candidates & eval_v51_candidates handle valid + non-finite candidates safely
    pb5 = pond_v5.build_v5_pond_batch([5201], body_mode="fish", total_ticks=12, device="cpu")
    sc5 = v5.eval_v5_candidates(
        cands, pond_batch_dev=pb5, birth_seeds_reps=[11],
        world_id="pond_v5", body_mode="fish", act_mode="postanh", wire_mode="rewire",
        n_mid=64, total_ticks=12, backend="torch", device="cpu",
    )
    assert sc5.shape == (2,) and sc5.dtype == torch.float32
    assert bool(torch.isfinite(sc5[0]).item()) and float(sc5[1].item()) == -1e6

    pb51 = pond_homeostat.build_v51_pond_batch([5201], body_mode="fish", total_ticks=16, device="cpu")
    sc51 = v5.eval_v51_candidates(
        cands, pond_batch_dev=pb51, birth_seeds_reps=[11],
        act_mode="postanh", n_mid=64, total_ticks=16, backend="torch", device="cpu",
    )
    assert sc51.shape == (2,) and sc51.dtype == torch.float32
    assert bool(torch.isfinite(sc51[0]).item()) and float(sc51[1].item()) == -1e6

    # V5 14-item (baseline + 13 ablations) full evaluation
    rep5 = v5.evaluate_v5_full(
        g0, arm="v5_fish_postanh_rewire", world_id="pond_v5",
        world_seeds=[5201, 5202], eval_reps=1, abl_reps=1,
        n_mid=64, total_ticks=24, diag_ticks=12, traj_stride=12, traj_worlds=1,
        backend="torch", device="cpu",
    )
    assert rep5["primary_metric"] == "j_life"
    assert set(rep5["ablations"].keys()) == set(v5.V5_ABLATIONS)
    for row in rep5["ablations"].values():
        assert 0.0 <= row["p_exact"] <= row["p_holm"] <= 1.0
    assert "glu4_audit" in rep5 and "broadcast_audit" in rep5 and "nuclei_audit" in rep5
    assert len(rep5["adult_convergence"]) == 12
    assert "traj_snapshot" in rep5

    # V5.1 13-item causal ablations + evaluate_v51_full
    rep51 = v5.evaluate_v51_full(
        g0, arm="v51_fish_postanh_rewire",
        world_seeds=[5201, 5202], eval_reps=1, abl_reps=1,
        n_mid=64, total_ticks=24, diag_ticks=12, backend="torch", device="cpu",
    )
    assert rep51["world_id"] == "pond_homeostat"
    assert {"J_life", "mean_min_reserve", "bloat_total", "need_match_selectivity"} <= set(rep51["baseline"].keys())
    assert set(rep51["ablations"].keys()) == set(v5.V51_ABLATIONS)
    for row in rep51["ablations"].values():
        assert 0.0 <= row["p_exact"] <= row["p_holm"] <= 1.0
    assert "glu4_audit" in rep51 and "broadcast_audit" in rep51
    assert len(rep51["adult_convergence"]) == 12


def test_v5_train_arm_meta4i_v3_and_ga_natural_smoke(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        v5.train_v5_arm(arm="v5_jelly_bitanh_rewire", world_id="pond_homeostat", device="cpu")

    # 1) meta4i_v3 on pond_v5 + checkpoint resume + milestone
    ckpt5 = tmp_path / "v5_m4i_ckpt.pt"
    ms5_dir = tmp_path / "ms5"
    seen_ms5: list[int] = []
    v5.train_v5_arm(
        arm="v5_fish_postanh_rewire", world_id="pond_v5", op_id="meta4i_v3",
        train_seed=5, evo_gens=1, n_pop=8, n_dev=1, n_mid=64, total_ticks=12,
        backend="torch", device="cpu", state_out=ckpt5, resume=False,
        milestone_gens=(1, 2), milestone_dir=ms5_dir,
        milestone_cb=lambda g_i, _x, _m: seen_ms5.append(int(g_i)),
    )
    best5, tlog5 = v5.train_v5_arm(
        arm="v5_fish_postanh_rewire", world_id="pond_v5", op_id="meta4i_v3",
        train_seed=5, evo_gens=2, n_pop=8, n_dev=1, n_mid=64, total_ticks=12,
        backend="torch", device="cpu", state_out=ckpt5, resume_from=ckpt5,
        milestone_gens=(1, 2), milestone_dir=ms5_dir,
        milestone_cb=lambda g_i, _x, _m: seen_ms5.append(int(g_i)),
    )
    assert best5.shape == (412,) and bool(torch.isfinite(best5).all().item())
    assert tlog5["op_id"] == "meta4i_v3" and tlog5["world_id"] == "pond_v5"
    assert sorted(seen_ms5) == [1, 2]
    assert len(list(ms5_dir.glob("*.pt"))) == 2
    json.dumps(tlog5)

    # 2) ga_natural on pond_homeostat (train_v51_arm) + checkpoint resume + milestone
    ckpt51 = tmp_path / "v51_ganat_ckpt.pt"
    ms51_dir = tmp_path / "ms51"
    seen_ms51: list[int] = []
    v5.train_v51_arm(
        arm="v51_fish_postanh_rewire",
        train_seed=9, evo_gens=1, n_pop=12, n_dev=1, n_mid=64, total_ticks=12,
        backend="torch", device="cpu", state_out=ckpt51, resume=False,
        milestone_gens=(1, 2), milestone_dir=ms51_dir,
        milestone_cb=lambda g_i, _x, _m: seen_ms51.append(int(g_i)),
    )
    best51, tlog51 = v5.train_v51_arm(
        arm="v51_fish_postanh_rewire",
        train_seed=9, evo_gens=2, n_pop=12, n_dev=1, n_mid=64, total_ticks=12,
        backend="torch", device="cpu", state_out=ckpt51, resume_from=ckpt51,
        milestone_gens=(1, 2), milestone_dir=ms51_dir,
        milestone_cb=lambda g_i, _x, _m: seen_ms51.append(int(g_i)),
    )
    assert best51.shape == (412,) and bool(torch.isfinite(best51).all().item())
    assert tlog51["op_id"] == "ga_natural" and tlog51["world_id"] == "pond_homeostat"
    assert sorted(seen_ms51) == [1, 2]
    assert len(list(ms51_dir.glob("*.pt"))) == 2
    json.dumps(tlog51)


# ---------------------------------------------------------------------------
# 8. Unified Presets & Runner Offline Tests (pack / summary / preflight)
# ---------------------------------------------------------------------------


def test_v5_and_v51_presets_and_runner_offline_pack_summary_preflight(tmp_path: Path) -> None:
    import tarfile

    from experiments.evo import presets, runner

    # Presets parity checks
    p_v5 = presets.get_preset("v5")
    p_v51 = presets.get_preset("v51")
    assert p_v5.brain_id == "celltype_v5" and p_v5.world_id == "pond_v5" and p_v5.op_id == "meta4i_v3"
    assert len(p_v5.arms) == 12 and len(p_v5.ablation_keys) == 13
    assert p_v51.brain_id == "celltype_v5" and p_v51.world_id == "pond_homeostat" and p_v51.op_id == "ga_natural"
    assert p_v51.arms == ("v51_fish_postanh_rewire", "v51_fish_lif_rewire")
    assert len(p_v51.ablation_keys) == 13
    assert presets.parse_arms_spec("v5", "fish") == list(presets.V5_FISH_6_ARMS)
    assert presets.parse_arms_spec("v51", "all") == list(presets.V51_ALL_2_ARMS)
    assert presets.parse_arm_body("v5", "v5_jelly_bitanh_static") == "jelly"
    assert presets.parse_arm_body("v51", "v51_fish_postanh_rewire") == "fish"

    # Incompatible combo blocked by resolve_target
    with pytest.raises(ValueError):
        runner.resolve_target(brain_id="celltype_v5", world_id="pond_v3")

    # Validate-only preflight offline checks via API & CLI main
    t_v5 = runner.resolve_target(preset_id="v5", arms_spec="v5_fish_postanh_rewire", seeds_spec="0")
    pf_v5 = runner.run_preflight(t_v5, validate_only=True, verbose=False)
    assert pf_v5["passed"] is True and pf_v5["compatible"] is True and pf_v5["world_id"] == "pond_v5"

    t_v51 = runner.resolve_target(preset_id="v51", seeds_spec="0")
    pf_v51 = runner.run_preflight(t_v51, validate_only=True, verbose=False)
    assert pf_v51["passed"] is True and pf_v51["torus_grid"] == [8, 24]
    assert runner.main(["preflight", "--preset", "v51", "--validate-only"]) == 0

    # Minimal transitive closure pack (zero tests / zero data / strictly evo + continual_benchmark)
    repo_root = runner._resolve_repo_root(allow_extract=False)
    m_v5 = runner.pack_bundle(repo_root=repo_root, out_dir=tmp_path / "pack_v5", preset_id="v5")
    m_v51 = runner.pack_bundle(repo_root=repo_root, out_dir=tmp_path / "pack_v51", preset_id="v51")
    for man, expected_manifest in ((m_v5, "manifest.json"), (m_v51, "pack_manifest.json")):
        tar_p = Path(man["tar_path"])
        assert man["passed"] is True
        assert tar_p.is_file() and len(man["sha256"]) == 64
        with tarfile.open(tar_p, "r:gz") as tf:
            names = tf.getnames()
        assert expected_manifest in names
        assert not any(("/tests/" in n or "/test_" in n or n.startswith("data/") or "/data/" in n) for n in names)
        py_members = [n for n in names if n.endswith(".py")]
        assert len(py_members) >= 10
        assert all(
            n == "experiments/__init__.py"
            or n.startswith("experiments/evo/")
            or n.startswith("experiments/continual_benchmark/")
            or n.startswith("experiments/genomic_agent/")
            for n in py_members
        )
    assert m_v51["grid_shape"] == [8, 24]
    with tarfile.open(m_v5["tar_path"], "r:gz") as tf:
        assert "AUTODL_4090_LAUNCH_COMMANDS.md" in tf.getnames()
    with tarfile.open(m_v51["tar_path"], "r:gz") as tf:
        assert "run_v51_autodl.sh" in tf.getnames()

    # Offline unified summary rebuild for V5
    v5_runs = tmp_path / "v5_runs"
    v5_runs.mkdir()
    (v5_runs / "stage0_preflight.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    (v5_runs / "v5_fish_postanh_rewire_s0_results.json").write_text(
        json.dumps(
            {
                "arm": "v5_fish_postanh_rewire",
                "seed": 0,
                "j_life": 1.25,
                "s0_score": 1.4,
                "s1_score": 1.1,
                "s2_score": 1.2,
                "revisit_240": 0.9,
                "fog_score": 1.0,
                "clear_score": 1.3,
                "ablations": {k: {"delta": -0.1, "p_exact": 0.05} for k in v5.V5_ABLATIONS},
                "rewire_cnt": 42.0,
            }
        ),
        encoding="utf-8",
    )
    (v5_runs / "v5_jelly_bitanh_static_s0_results.json").write_text(
        json.dumps(
            {
                "arm": "v5_jelly_bitanh_static",
                "seed": 0,
                "j_life": 0.85,
                "ablations": {k: {"delta": -0.05, "p_exact": 0.25} for k in v5.V5_ABLATIONS},
            }
        ),
        encoding="utf-8",
    )
    sum_v5 = runner.build_unified_summary(
        preset_id="v5",
        runs_dir=v5_runs,
        arms=("v5_fish_postanh_rewire", "v5_jelly_bitanh_static"),
        seeds=(0,),
    )
    assert sum_v5["schema"] == "celltype_v5_g4_summary_v1"
    assert [r["arm"] for r in sum_v5["leaderboard"]] == ["v5_fish_postanh_rewire", "v5_jelly_bitanh_static"]
    assert "fish" in sum_v5["leaderboard_by_body"] and "jelly" in sum_v5["leaderboard_by_body"]
    assert (v5_runs / "celltype_v5_g4_summary.json").is_file()
    assert runner.main(["summary", "--preset", "v5", "--runs-dir", str(v5_runs), "--arms", "v5_fish_postanh_rewire,v5_jelly_bitanh_static", "--seeds", "0"]) == 0

    # Offline V5.1 summary rebuild (eval + extra + train_logs)
    v51_dir = tmp_path / "v51_runs"
    (v51_dir / "eval").mkdir(parents=True)
    (v51_dir / "extra").mkdir()
    (v51_dir / "train_logs").mkdir()
    (v51_dir / "summary").mkdir()
    (v51_dir / "train_logs" / "v51_fish_postanh_rewire_s0.json").write_text(
        json.dumps({"arm": "v51_fish_postanh_rewire", "train_seed": 0, "n_pop": 192, "evo_gens": 5120, "final_val_dev_score": 1.1}),
        encoding="utf-8",
    )
    (v51_dir / "eval" / "v51_fish_postanh_rewire_s0_final.json").write_text(
        json.dumps(
            {
                "arm": "v51_fish_postanh_rewire",
                "seed": 0,
                "eval_gen": 5120,
                "baseline": {
                    "J_life": 1.32,
                    "s0_score": 1.41,
                    "s1_score": 1.23,
                    "rev240_score": 1.15,
                    "min_season_score": 1.23,
                    "mean_min_reserve": 0.42,
                    "mean_reserve_balance": 0.08,
                    "bloat_total": 0.01,
                    "need_match_selectivity": 0.77,
                },
                "ablations": {k: {"delta_j_life": 0.2, "p_exact": 0.01} for k in v5.V51_ABLATIONS},
            }
        ),
        encoding="utf-8",
    )
    (v51_dir / "extra" / "v51_fish_postanh_rewire_s0_extra.json").write_text(
        json.dumps({"scaling": {"768": {"J_life": 1.32}}}),
        encoding="utf-8",
    )
    sum_v51 = runner.build_v51_summary(v51_dir, verbose=False)
    assert sum_v51["schema"] == "celltype_v51_g4_summary_v1"
    assert sum_v51["n_eval_runs"] == 1 and sum_v51["n_extra_runs"] == 1 and sum_v51["n_train_runs"] == 1
    assert sum_v51["leaderboard"][0]["arm"] == "v51_fish_postanh_rewire"
    assert (v51_dir / "summary" / "v51_summary.json").is_file()
    assert (v51_dir / "summary" / "v51_summary.md").is_file()


# ---------------------------------------------------------------------------
# 9. Category-A Regression Tests ([P0-A1]..[P2-A8])
# ---------------------------------------------------------------------------


def test_p0_a1_and_p1_a2_train_v5_arm_dynamic_b_seeds_val_stream_and_force_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[int], int]] = []
    orig_eval = v5.eval_v5_candidates

    def _spy_eval_candidates(*args, **kwargs):
        cands = args[0] if args else kwargs["cand_vecs"]
        pb = kwargs.get("pond_batch_dev", args[1] if len(args) > 1 else None)
        b_reps = list(kwargs.get("birth_seeds_reps", args[2] if len(args) > 2 else []) or [])
        n_w = int(pb.s0_val.shape[0]) if pb is not None else 0
        calls.append((b_reps, n_w))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(v5, "eval_v5_candidates", _spy_eval_candidates)

    # 1) ga_natural on pond_homeostat: dynamic per-gen b_seeds (never [42]), 8x8 final val
    ckpt_gan = tmp_path / "gan_state.pt"
    v5.train_v5_arm(
        arm="v51_fish_postanh_rewire",
        world_id="pond_homeostat",
        op_id="ga_natural",
        train_seed=2,
        evo_gens=2,
        n_pop=6,
        n_dev=2,
        n_mid=64,
        total_ticks=8,
        backend="torch",
        device="cpu",
        state_out=ckpt_gan,
        resume=False,
    )
    assert len(calls) >= 4
    train_b = [bs for bs, nw in calls[:-1]]
    assert all(bs != [42] for bs in train_b)
    assert len({tuple(bs) for bs in train_b}) >= 3  # gen 0, 1, 2 distinct dynamic b_seeds
    val_b, val_nw = calls[-1]
    assert val_nw == 8 and len(val_b) == 8 and val_b != [42] and len(set(val_b)) == 8
    assert val_b == [8_000 + 2 * 100 + r * 101 for r in range(8)]

    # [P1-A2] resume=False ignores existing state even at last_gen == evo_gens
    calls.clear()
    v5.train_v5_arm(
        arm="v51_fish_postanh_rewire",
        world_id="pond_homeostat",
        op_id="ga_natural",
        train_seed=2,
        evo_gens=2,
        n_pop=6,
        n_dev=2,
        n_mid=64,
        total_ticks=8,
        backend="torch",
        device="cpu",
        state_out=ckpt_gan,
        resume=False,
    )
    assert any(bs == [6_000 + 2 * 100] for bs, _ in calls)
    assert any(bs == [6_000 + 2 * 100 + 17] for bs, _ in calls)

    # 2) meta4i_v3 on pond_v5: dynamic per-gen b_seeds + 20-world x 8-seed val_stream
    calls.clear()
    v5.train_v5_arm(
        arm="v5_fish_postanh_rewire",
        world_id="pond_v5",
        op_id="meta4i_v3",
        train_seed=3,
        evo_gens=2,
        n_pop=8,
        n_dev=2,
        n_mid=64,
        total_ticks=8,
        backend="torch",
        device="cpu",
        resume=False,
    )
    assert all(bs != [42] for bs, _ in calls)
    val_b5, val_nw5 = calls[-1]
    assert val_nw5 == len(v5.VAL_DEV_SEEDS) == 20
    assert val_b5 == [8_000 + 3 * 100 + r * 101 for r in range(8)]

    # 3) Generic 2-arg op (es_nes) on pond_homeostat: dynamic b_seeds & 8-world x 8-seed final val
    calls.clear()
    v5.train_v5_arm(
        arm="v51_fish_postanh_rewire",
        world_id="pond_homeostat",
        op_id="es_nes",
        train_seed=1,
        evo_gens=2,
        n_pop=6,
        n_dev=2,
        n_mid=64,
        total_ticks=8,
        backend="torch",
        device="cpu",
        resume=False,
    )
    assert all(bs != [42] for bs, _ in calls)
    assert len({tuple(bs) for bs, _ in calls[:-1]}) >= 2
    val_b_es, val_nw_es = calls[-1]
    assert val_nw_es == 8 and val_b_es == [8_000 + 1 * 100 + r * 101 for r in range(8)]


def test_p1_a3_presets_v51_ablation_keys_reps_and_runs_subdirs() -> None:
    from experiments.evo import presets

    assert presets.V51_ABLATION_KEYS == v5.V51_ABLATIONS
    assert len(presets.V51_ABLATION_KEYS) == 13
    for pid in ("v0", "v1", "v2", "v3", "v4", "v5", "v51"):
        assert presets.get_preset(pid).default_runs_subdir == f"{pid}_g4_runs"
    for pid in ("v5", "v51"):
        sp = presets.get_preset(pid)
        assert (sp.eval_reps, sp.abl_reps, sp.extra_reps) == (4, 2, 2)

    g0 = v5.canonicalize_v5_genome(v5.init_v5_genome("postanh"))
    rep = v5.evaluate_v51_full(
        g0,
        world_seeds=[5201, 5202],
        eval_reps=4,
        abl_reps=2,
        n_mid=64,
        total_ticks=12,
        diag_ticks=8,
        run_ablations=False,
        run_audits=False,
        traj_stride=0,
        backend="torch",
        device="cpu",
    )
    assert rep["abl_reps"] == 2
    assert rep["config"]["abl_reps"] == 2
    assert len(rep["raw_genome"]) == 412


def test_p1_a4_glu4_audit_multiframe_nonzero_dh_and_overall_key() -> None:
    rng = torch.Generator(device="cpu").manual_seed(123)
    g_base = v5.canonicalize_v5_genome(v5.init_v5_genome("postanh") + 0.15 * torch.randn((412,), generator=rng))
    # Amplify W_f, W_rew & b_b so gate outputs strongly reflect pre_inv_a and dh_t column W_a[:, 2]
    for glu_off in (v5.OFF_GLU_EXC, v5.OFF_GLU_INHIB):
        g_base[glu_off + v5.GLU_OFF_BB : glu_off + v5.GLU_OFF_WF] = 1.0
        g_base[glu_off + v5.GLU_OFF_WF : glu_off + v5.GLU_OFF_WI] = 2.0
        g_base[glu_off + v5.GLU_OFF_WREW : glu_off + v5.GLU_OFF_BREW] = 2.0
    g_dh0 = g_base.clone()
    g_dh5 = g_base.clone()
    for glu_off in (v5.OFF_GLU_EXC, v5.OFF_GLU_INHIB):
        for row in range(4):
            g_dh0[glu_off + v5.GLU_OFF_WA + row * 8 + 2] = 0.0
            g_dh5[glu_off + v5.GLU_OFF_WA + row * 8 + 2] = 5.0

    pb = pond_homeostat.build_v51_pond_batch([5201, 5202], total_ticks=24, device="cpu")
    aud0 = v5.compute_v5_glu4_audit(
        g_dh0,
        pond_batch=pb,
        world_id="pond_homeostat",
        body_mode="fish",
        act_mode="postanh",
        wire_mode="rewire",
        n_mid=64,
        gate_ticks=24,
        gate_sample_stride=4,
        device="cpu",
    )
    aud5 = v5.compute_v5_glu4_audit(
        g_dh5,
        pond_batch=pb,
        world_id="pond_homeostat",
        body_mode="fish",
        act_mode="postanh",
        wire_mode="rewire",
        n_mid=64,
        gate_ticks=24,
        gate_sample_stride=4,
        device="cpu",
    )
    rgq0 = aud0["rollout_gate_quantiles"]
    rgq5 = aud5["rollout_gate_quantiles"]
    assert rgq0["n_sampled_ticks"] == 6 and rgq0["n_sampled_ticks"] > 1
    assert rgq0["gate_sample_stride"] == 4
    assert {"overall", "exc", "inhib"} <= set(rgq0.keys())
    assert rgq0["overall"]["f_e"]["n_samples"] == 6 * 2 * (64 + 8) * 12
    # Non-zero dh_t changes gate statistics (both f_e and u_rew) when W_a[:, 2] changes
    assert abs(float(rgq5["overall"]["f_e"]["mean"]) - float(rgq0["overall"]["f_e"]["mean"])) > 1e-3
    assert abs(float(rgq5["overall"]["u_rew"]["mean"]) - float(rgq0["overall"]["u_rew"]["mean"])) > 1e-2


def test_p1_a5_and_p2_a8_traj_stride_cuda_cpu_batch_and_truthful_arm_tags() -> None:
    assert torch.cuda.is_available(), "CUDA required for CPU pond_batch & chunked no_rewire checks"
    rng = torch.Generator(device="cpu").manual_seed(777)
    g = v5.canonicalize_v5_genome(v5.init_v5_genome("lif") + 0.12 * torch.randn((412,), generator=rng))

    # [P1-A5] traj_stride > 0 returns non-None traj_sample; traj_stride=0 -> None
    rep12 = v5.evaluate_v51_full(
        g,
        act_mode="lif",
        world_seeds=[5201, 5202],
        eval_reps=1,
        abl_reps=1,
        n_mid=64,
        total_ticks=24,
        run_ablations=False,
        run_audits=False,
        traj_stride=12,
        backend="torch",
        device="cpu",
    )
    assert rep12["traj_sample"] is not None
    assert len(rep12["traj_sample"]["x"]) == 2
    assert rep12["arm"] == "v51_fish_lif_rewire"

    rep0 = v5.evaluate_v51_full(
        g,
        arm="v51_fish_postanh_rewire",
        act_mode="lif",
        world_seeds=[5201, 5202],
        eval_reps=1,
        abl_reps=1,
        n_mid=64,
        total_ticks=24,
        run_ablations=False,
        run_audits=False,
        traj_stride=0,
        backend="torch",
        device="cpu",
    )
    assert rep0["traj_sample"] is None
    assert rep0["arm"] == "v51_fish_lif_rewire"  # [P2-A8] overrides regenerate truthful arm tag

    # [P2-A8] eval_v5_on_pond records live_ticks & run_v51_extra_exams preserves J_life + node_frac
    pb_cpu = pond_homeostat.build_v51_pond_batch([5201, 5202], total_ticks=24, device="cpu")
    ev_live = v5.eval_v5_on_pond(
        genome=g,
        pond_batch=pb_cpu,
        world_id="pond_homeostat",
        body_mode="fish",
        act_mode="lif",
        wire_mode="rewire",
        n_mid=64,
        eval_reps=1,
        total_ticks=24,
        return_live_stats=True,
        run_live_diag=False,
        backend="torch",
        device="cpu",
    )
    assert ev_live["live_ticks"] == 24 and ev_live["live_summary"]["live_ticks"] == 24

    ex51 = v5.run_v51_extra_exams(
        genome=g,
        act_mode="lif",
        eval_seeds=[5201, 5202],
        eval_reps=1,
        n_mid=64,
        total_ticks=16,
        long_ticks=32,
        scale_mids=(64,),
        backend="torch",
        device="cpu",
    )
    assert ex51["arm"] == "v51_fish_lif_rewire"
    assert ex51["cross_body"] is None
    assert "J_life" in ex51["brain_scaling"]["64"] and "node_frac" in ex51["brain_scaling"]["64"]
    assert "J_life" in ex51["extended_life"] and "J_life" in ex51["lesion_25"]

    # [P1-A5] run_v5_rollout_cuda accepts CPU pond_batch with CUDA dev_bufs cleanly
    dev_cuda = torch.device("cuda")
    dev_b = v5.develop_v5_batch(
        g[None, :].expand(2, 412),
        birth_seeds=[11, 22],
        n_mid=192,
        body_mode="fish",
        act_mode="lif",
        wire_mode="rewire",
        device=dev_cuda,
    )
    r_cu = k_v5.run_v5_rollout_cuda(
        pb_cpu,
        nb_pk=dev_b["nb_pk"],
        cand32_pk=dev_b["cand32_pk"],
        node_type=dev_b["node_type"],
        W_init=dev_b["W0"],
        n_dyn4=dev_b["n_dyn4"],
        n_film4=dev_b["n_film4"],
        pi_nuc4=dev_b["pi_nuc4"],
        inv_pi_sum=dev_b["inv_pi_sum"],
        plast_w=dev_b["plast_w"],
        g_lam_pre=dev_b["g_lam_pre"],
        n_mid=192,
        body_mode="fish",
        act_mode="lif",
        rewire_mode=True,
        world_id="pond_homeostat",
        total_ticks=12,
        return_final_state=True,
        return_live_stats=True,
    )
    assert r_cu["backend"] == "cuda"
    assert float(r_cu["j_life"].shape[0]) == 2 and bool(torch.isfinite(r_cu["j_life"]).all().item())

    # [P2-A8] chunked no_rewire=True on pond_homeostat matches PyTorch (rewire_to_active == 0.0)
    r_nr = k_v5.run_v5_rollout_cuda(
        pb_cpu,
        nb_pk=dev_b["nb_pk"],
        cand32_pk=dev_b["cand32_pk"],
        node_type=dev_b["node_type"],
        W_init=dev_b["W0"],
        n_dyn4=dev_b["n_dyn4"],
        n_film4=dev_b["n_film4"],
        pi_nuc4=dev_b["pi_nuc4"],
        inv_pi_sum=dev_b["inv_pi_sum"],
        plast_w=dev_b["plast_w"],
        g_lam_pre=dev_b["g_lam_pre"],
        n_mid=192,
        body_mode="fish",
        act_mode="lif",
        rewire_mode=True,
        no_rewire=True,
        world_id="pond_homeostat",
        total_ticks=8,
        init_state=r_cu["final_state"],
        return_live_stats=True,
    )
    assert float(r_nr["live_stats"]["rewire_cnt"].abs().max().item()) == 0.0
    assert float(r_nr["live_stats"]["rewire_to_active"].abs().max().item()) == 0.0


def test_p1_a6_v51_trimmed_pack_unpack_preflight_summary_and_unified_zero_score(tmp_path: Path) -> None:
    import subprocess
    import sys
    import tarfile

    from experiments.evo import runner

    # 1) Trimmed v51 bundle: no dashboard, no unrelated v1/v4/legacy_fluid/pulse/meta4i, portable .sh, passes preflight
    repo_root = runner._resolve_repo_root(allow_extract=False)
    man = runner.pack_bundle(repo_root=repo_root, out_dir=tmp_path / "pack_v51", preset_id="v51")
    tar_p = Path(man["tar_path"])
    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
        sh_txt = tf.extractfile("run_v51_autodl.sh").read().decode("utf-8")
        assert not any("dashboard" in n for n in names)
        for unrelated in ("celltype_v1", "celltype_v4", "legacy_fluid", "pulse_worlds", "meta4i_v3", "shade", "es_nes", "textbook_ga"):
            assert not any(unrelated in n for n in names), f"Unrelated module {unrelated} leaked into v51 pack"
        assert "/content/agi" not in sh_txt and "ROOT_DIR=" in sh_txt

        unpack_dir = tmp_path / "unpacked_v51"
        unpack_dir.mkdir()
        tf.extractall(unpack_dir)

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "experiments.evo", "preflight", "--preset", "v51", "--validate-only"],
        cwd=str(unpack_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unpacked v51 preflight failed: {proc.stderr}\n{proc.stdout}"

    # 2) Compact build_v51_summary (< 250 KB) with milestones + ablations + extra sections even with huge train gen_log
    v51_dir = tmp_path / "v51_compact"
    for sub in ("eval", "extra", "train_logs", "summary"):
        (v51_dir / sub).mkdir(parents=True)
    (v51_dir / "preflight.json").write_text(json.dumps({"passed": True, "gpu": "TestGPU"}), encoding="utf-8")
    giant_gen_log = [{"gen": i, "elite_ema": 0.01, "mean_age": 1.2, "nuc_ent": 0.8} for i in range(1, 5121)]
    (v51_dir / "train_logs" / "v51_fish_postanh_rewire_s0.json").write_text(
        json.dumps(
            {
                "arm": "v51_fish_postanh_rewire",
                "train_seed": 0,
                "n_pop": 192,
                "evo_gens": 5120,
                "grid_shape": [8, 24],
                "final_val_dev_score": 0.015,
                "dyn_dev_trace": [0.01] * 5121,
                "gen_log": giant_gen_log,
                "milestones": [{"gen": 2560, "elite_ema": 0.012}],
            }
        ),
        encoding="utf-8",
    )
    (v51_dir / "eval" / "v51_fish_postanh_rewire_s0_g2560.json").write_text(
        json.dumps({"arm": "v51_fish_postanh_rewire", "seed": 0, "eval_gen": 2560, "baseline": {"J_life": 0.008}}),
        encoding="utf-8",
    )
    (v51_dir / "eval" / "v51_fish_postanh_rewire_s0_final.json").write_text(
        json.dumps(
            {
                "arm": "v51_fish_postanh_rewire",
                "seed": 0,
                "eval_gen": 5120,
                "baseline": {"J_life": 0.012, "s0_score": 0.02, "s1_score": 0.004, "rev240_score": 0.005},
                "live_diagnostics": {"node_frac": [0.75, 0.25], "live_stats": {"rewire_cnt": 12.0}},
                "ablations": {k: {"delta_j_life": 0.005, "p_exact": 0.01} for k in v5.V51_ABLATIONS},
            }
        ),
        encoding="utf-8",
    )
    (v51_dir / "extra" / "v51_fish_postanh_rewire_s0_extra.json").write_text(
        json.dumps({"brain_scaling": {"768": {"J_life": 0.012}}, "extended_life": {"J_life": 0.010}, "lesion_25": {"J_life": 0.009}}),
        encoding="utf-8",
    )
    sum_v51 = runner.build_v51_summary(v51_dir, verbose=False)
    sum_json_p = v51_dir / "summary" / "v51_summary.json"
    md_txt = (v51_dir / "summary" / "v51_summary.md").read_text(encoding="utf-8")
    assert sum_json_p.stat().st_size < 250_000
    assert sum_v51["stage0_preflight"]["passed"] is True
    assert sum_v51["leaderboard"][0]["node_frac"] == [0.75, 0.25]
    assert "2560" in sum_v51["leaderboard"][0]["milestone_evals"]
    for hdr in ("## Training Summary", "## Evaluation Leaderboard", "## Ablations (delta J_life)", "## Extra Exams"):
        assert hdr in md_txt

    # 3) build_unified_summary handles 0.0 > -0.5, milestone_evals["1280"] fallback, _g/_m milestones, raw_genome compat
    u_runs = tmp_path / "u_runs"
    u_runs.mkdir()
    (u_runs / "v5_fish_postanh_rewire_s0_results.json").write_text(
        json.dumps({"arm": "v5_fish_postanh_rewire", "seed": 0, "j_life": 0.0, "milestone_evals": {"1280": {"j_life": 0.11}}}),
        encoding="utf-8",
    )
    (u_runs / "v5_fish_postanh_rewire_s1_results.json").write_text(
        json.dumps({"arm": "v5_fish_postanh_rewire", "seed": 1, "j_life": -0.5}),
        encoding="utf-8",
    )
    u_sum = runner.build_unified_summary(preset_id="v5", runs_dir=u_runs, arms=("v5_fish_postanh_rewire",), seeds=(0, 1))
    assert u_sum["leaderboard"][0]["best_seed"] == 0
    assert u_sum["leaderboard"][0]["j_life_1280"] == pytest.approx(0.11)

    m_ckpt = u_runs / "v5_fish_postanh_rewire_s0_m1280.pt"
    torch.save({"raw_genome": torch.zeros(412)}, m_ckpt)
    assert runner.arm_milestone_ckpt_path(u_runs, "v5_fish_postanh_rewire", 0, 1280) == m_ckpt
    assert runner._load_ckpt_genome(torch.load(m_ckpt, map_location="cpu", weights_only=False), m_ckpt).shape == (412,)

    # 4) Multi-GPU worker subcmd isolation & --backup-dir mirroring
    import argparse

    t51 = runner.resolve_target(preset_id="v51", runs_dir=v51_dir)
    sub_cmd = runner._build_worker_subcmd("train", t51, "v51_fish_lif_rewire", 0, argparse.Namespace(gpu_profile="auto"))
    assert "--gpus" in sub_cmd and sub_cmd[sub_cmd.index("--gpus") + 1] == "0"
    assert "--workers" in sub_cmd and sub_cmd[sub_cmd.index("--workers") + 1] == "1"
    bak_dir = tmp_path / "bak_v51"
    assert runner._resolve_backup_dir(str(bak_dir)) == bak_dir
    runner._backup_artifacts_to_dir(v51_dir, bak_dir)
    assert (bak_dir / "summary" / "v51_summary.json").is_file()
    assert (bak_dir / "eval" / "v51_fish_postanh_rewire_s0_final.json").is_file()


