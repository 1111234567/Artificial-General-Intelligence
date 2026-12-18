"""Comprehensive offline & CUDA unit tests for CellType-V6.1 (`celltype_v61`, `pond_v61`, `ga_spatial_v61`)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import math
import tarfile
import pytest
import torch

from experiments.evo.brains import get_brain
from experiments.evo.brains import celltype_v61 as m61
from experiments.evo.brains import celltype_v61_kernel as k61
from experiments.evo.dashboard import interface as dash
from experiments.evo.ops import run_op
from experiments.evo.ops import ga_spatial_v61 as op61
from experiments.evo import runner
from experiments.evo.worlds import pond_v61 as w61


def _explicit_s_to_motor_bfs(dev_bufs: dict[str, object], b_idx: int) -> int | None:
    """Independent BFS over decoded `nb_pk & 0x3FFF` adjacency from S(0..16) to motor."""
    n_mid = int(dev_bufs["n_mid"])  # type: ignore[arg-type]
    n_tis = int(dev_bufs["n_tis"])  # type: ignore[arg-type]
    n_src = int(dev_bufs["n_src"])  # type: ignore[arg-type]
    nb_pk = dev_bufs["nb_pk"][b_idx].detach().cpu().tolist()  # type: ignore[index]

    adj: list[list[int]] = [[] for _ in range(n_src)]
    for dst_local in range(n_tis):
        dst_global = k61.V61_P_SENS + dst_local
        for pk in nb_pk[dst_local]:
            src_global = int(pk) & 0x3FFF
            adj[src_global].append(dst_global)

    dist = [-1] * n_src
    q: deque[int] = deque()
    for s_idx in range(k61.V61_P_SENS):
        dist[s_idx] = 0
        q.append(s_idx)

    while q:
        cur = q.popleft()
        d_cur = dist[cur]
        for nxt in adj[cur]:
            if dist[nxt] == -1:
                dist[nxt] = d_cur + 1
                q.append(nxt)

    mot0 = dist[k61.V61_P_SENS + n_mid]
    mot1 = dist[k61.V61_P_SENS + n_mid + 1]
    reached = [d for d in (mot0, mot1) if d >= 0]
    return min(reached) if reached else None


def _assert_zero_diff_dicts(lhs: dict[str, object], rhs: dict[str, object], *, tol: float = 0.0) -> None:
    for key in ("J_life", "u_rot_sum", "bite_sum", "in_band_1", "in_band_2", "bloat_honest_frac"):
        diff = float((lhs[key] - rhs[key]).abs().max().item())  # type: ignore[operator]
        assert diff <= tol, f"Mismatch on {key}: max_diff={diff} > {tol}"
    if "final_state" in lhs and "final_state" in rhs:
        fs_l, fs_r = lhs["final_state"], rhs["final_state"]
        assert isinstance(fs_l, dict) and isinstance(fs_r, dict)
        for fk in ("W", "u", "e", "h", "p"):
            fdiff = float((fs_l[fk] - fs_r[fk]).abs().max().item())
            assert fdiff <= tol, f"Mismatch on final_state[{fk}]: max_diff={fdiff} > {tol}"
    ls_l = lhs["live_stats"]
    ls_r = rhs["live_stats"]
    assert isinstance(ls_l, dict) and isinstance(ls_r, dict)
    for lk in ("firing_density", "alive_frac", "w_mean", "mot_fire_rate", "glob_fire_rate"):
        ldiff = float((ls_l[lk] - ls_r[lk]).abs().max().item())
        ls_tol = max(tol, 1e-6 if lk == "w_mean" else 0.0)
        assert ldiff <= ls_tol, f"Mismatch on live_stats[{lk}]: max_diff={ldiff} > {ls_tol}"


# ---------------------------------------------------------------------------
# 1. 1,633D Dimensionless Decode, Anchors (g_theta-0.7, b_type-0.5, b_i-3.0), w0 & LHS
# ---------------------------------------------------------------------------


def test_v61_1633d_spec_decode_anchors_w0_and_lhs_init() -> None:
    sp = m61.V61_BRAIN_SPEC
    assert sp.brain_id == "celltype_v61"
    assert sp.genome_dim == 1633
    assert sp.world_kind == "pond"
    assert sp.n_sens_ports == 17
    assert sp.n_out_ports == 2
    assert sp.expects_external_r_env is False
    assert sp.supported_worlds == ("pond_v61",)
    assert sp.supports_bodies == ("fish",)
    assert sp.supports_canonicalize is False

    assert get_brain("celltype_v61").spec == sp
    for alias in ("v61", "v6.1", "v6_1", "celltype_v61_model"):
        assert get_brain(alias).brain_id == "celltype_v61"
    assert m61.BRAIN_ENTRY.spec == sp

    # Exact layout decomposition: port_dyn[0:5] + 4 * 407D == 1633
    assert k61.V61_PORT_DYN_DIM == 5
    assert k61.V61_REG_DIM == 407
    assert k61.V61_CELL_DIM == 55
    assert k61.V61_DYN_DIM == 10
    assert k61.V61_WIRE_DIM == 66
    assert k61.V61_PLAST_DIM == 100
    assert k61.V61_TYPE_DIM == 176
    assert k61.V61_CELL_DIM + 2 * k61.V61_TYPE_DIM == k61.V61_REG_DIM
    assert k61.V61_DYN_DIM + k61.V61_WIRE_DIM + k61.V61_PLAST_DIM == k61.V61_TYPE_DIM
    assert k61.V61_PORT_DYN_DIM + k61.V61_R * k61.V61_REG_DIM == k61.V61_DIM == 1633

    # Exact offset isolation check: [0:5] affects only port_dyn; each 407D block affects only its region
    base = torch.zeros((1, 1633), dtype=torch.float32)
    dec0 = k61.decode_v61_genomes(base)

    g_pd = base.clone()
    g_pd[:, :5] = 0.75
    dec_pd = k61.decode_v61_genomes(g_pd)
    for pk in ("g_lam_p_S", "g_lam_mot", "g_theta_mot", "g_lam_glob", "g_theta_glob"):
        assert not torch.equal(dec_pd["port_dyn"][pk], dec0["port_dyn"][pk])
    for r in range(4):
        assert torch.equal(dec_pd["regions"][r]["b_type"], dec0["regions"][r]["b_type"])
        assert torch.equal(dec_pd["regions"][r]["types"][0]["plast_vec"], dec0["regions"][r]["types"][0]["plast_vec"])

    for r_target in range(4):
        lo = 5 + r_target * 407
        hi = lo + 407
        g_reg = base.clone()
        g_reg[:, lo:hi] = 0.42
        dec_reg = k61.decode_v61_genomes(g_reg)
        for pk in dec0["port_dyn"]:
            assert torch.equal(dec_reg["port_dyn"][pk], dec0["port_dyn"][pk])
        for r in range(4):
            changed = not torch.equal(dec_reg["regions"][r]["b_type"], dec0["regions"][r]["b_type"])
            assert changed == (r == r_target), f"Offset leak between region {r_target} and {r}"

    # Three physical zero-point anchors at raw_g == 0: g_theta - 0.7, b_type - 0.5, b_i - 3.0
    pd0 = dec0["port_dyn"]
    assert k61.V61_ANCHOR_GTHETA == pytest.approx(-0.7, abs=1e-7)
    assert k61.V61_ANCHOR_BTYPE == -0.5
    assert k61.V61_ANCHOR_BI == -3.0
    assert float(pd0["g_theta_mot"].item()) == pytest.approx(k61.V61_ANCHOR_GTHETA, abs=1e-7)
    assert float(pd0["g_theta_glob"].item()) == pytest.approx(k61.V61_ANCHOR_GTHETA, abs=1e-7)
    assert float(pd0["theta_mot"].item()) == pytest.approx(math.exp(-0.7), abs=1e-6)
    assert float(pd0["theta_glob"].item()) == pytest.approx(math.exp(-0.7), abs=1e-6)
    assert float(pd0["lam_p_S"].item()) == pytest.approx(0.5, abs=1e-6)

    for r in range(4):
        reg0 = dec0["regions"][r]
        assert float(reg0["b_type_raw"].item()) == pytest.approx(0.0, abs=1e-7)
        assert float(reg0["b_type"].item()) == pytest.approx(-0.5, abs=1e-7)
        for tk in range(2):
            td = reg0["types"][tk]
            assert float(td["g_theta_raw"].item()) == pytest.approx(0.0, abs=1e-7)
            assert float(td["g_theta"].item()) == pytest.approx(-0.7, abs=1e-7)
            assert float(td["b_i_raw"].max().item()) == pytest.approx(0.0, abs=1e-7)
            assert float(td["b_i"].min().item()) == pytest.approx(-3.0, abs=1e-7)
            assert float(td["b_i"].max().item()) == pytest.approx(-3.0, abs=1e-7)
            assert float(td["lam_p"].item()) == pytest.approx(0.5, abs=1e-6)
            assert float(td["sigma_w"].item()) == pytest.approx(1.0, abs=1e-6)

    # w0 = sigmoid(...) check: strictly in (0, 1) with 0.0 zero fraction at t=0
    zg = m61.make_v61_zero_degenerate_genome()
    assert zg.shape == (1633,) and torch.all(zg == 0.0)
    dev_sig = k61.develop_v61_batch(zg, birth_seeds=42, n_mid=384, w0_mode="sigmoid", use_cuda_dev=False)
    assert dev_sig["w0_mode"] == "sigmoid"
    assert float(dev_sig["W0"].min().item()) > 0.0 and float(dev_sig["W0"].max().item()) < 1.0
    assert float((dev_sig["W0"] <= 1e-6).to(torch.float32).mean().item()) == 0.0
    # Compare against raw eps_w for R0: top_mu == 0 and sigma_w == 1 -> W0 == sigmoid(eps_w)
    _, _, eps_r0 = k61._sample_region_birth_noise_cpu([42], 0, 78, 96)
    assert torch.allclose(dev_sig["W0"][0, :96], torch.sigmoid(eps_r0[0]), atol=1e-6)

    # Unified [-1, 1]^1633 bounds & LHS initialization
    low, high = m61.make_v61_bounds("v61_fish_lif_4reg")
    assert low.shape == (1633,) and high.shape == (1633,)
    assert torch.all(low == -1.0) and torch.all(high == 1.0)
    assert torch.equal(m61.init_v61_genome("v61_fish_lif_4reg", zero_degenerate=True), zg)

    g_single = m61.init_v61_genome("v61_fish_lif_4reg", seed=17, init_mode="lhs")
    assert g_single.shape == (1633,) and float(g_single.min()) >= -1.0 and float(g_single.max()) <= 1.0

    n_pop = 32
    pop = m61.init_v61_population(n_pop, seed=11)
    assert pop.shape == (n_pop, 1633) and pop.dtype == torch.float32
    assert float(pop.min()) >= -1.0 and float(pop.max()) <= 1.0
    bins = torch.clamp(((pop + 1.0) * 0.5 * n_pop).floor().to(torch.int64), 0, n_pop - 1)
    bins_sorted, _ = torch.sort(bins, dim=0)
    expected_bins = torch.arange(n_pop, dtype=torch.int64)[:, None].expand(n_pop, 1633)
    assert torch.equal(bins_sorted, expected_bins)


# ---------------------------------------------------------------------------
# 2. Diamond 4-Region Invariants, K_cand=64, Port Repair & 6-Hop Zero-Shortcut BFS
# ---------------------------------------------------------------------------


def test_v61_diamond_topology_k64_port_repair_r0_cols_and_6hop_bfs() -> None:
    # Diamond per-region int counts & K_cand=64 <= min_legal_src (64 <= 95 @ 384)
    assert k61.V61_PARTNERS == ((1, 2), (0, 2, 3), (0, 1, 3), (1, 2))
    assert k61.V61_N_PROJ_REG == (16, 24, 24, 16)
    assert k61.V61_N_INBUS_REG == (16, 24, 24, 16)
    assert k61.V61_K_CAND == 64

    for n_mid, exp_tis, exp_reg, exp_int_reg in (
        (384, 388, 96, (78, 70, 70, 78)),
        (768, 772, 192, (174, 166, 166, 174)),
        (1152, 1156, 288, (270, 262, 262, 270)),
    ):
        nm, n_per_reg, n_int_reg, n_tis = k61.validate_v61_n_mid(n_mid)
        assert (nm, n_per_reg, n_int_reg, n_tis) == (n_mid, exp_reg, exp_int_reg, exp_tis)
        assert n_tis == n_mid + 4
        min_legal = min((n_per_reg + (4 if r == 3 else 0)) - 1 for r in range(4))
        assert min_legal >= k61.V61_K_CAND
        if n_mid == 384:
            assert min_legal == 95 and 64 <= 95

    assert sum((174, 166, 166, 174)) == 680
    with pytest.raises(ValueError):
        # n_mid=256 -> n_per_reg=64 -> min_legal=63 < K_cand=64
        k61.validate_v61_n_mid(256)

    # Fixed diamond coordinate symmetries across R0..R3
    fc0 = k61._build_region_fixed_coords(0, torch.device("cpu"))
    pos_s = fc0["pos_s"]
    assert pos_s.shape == (17, 3)
    assert bool(torch.allclose(pos_s[:, 0], torch.zeros(17)))
    s_yz = sorted((round(float(y), 5), round(float(z), 5)) for _, y, z in pos_s)
    s_yz_mirror = sorted((round(1.0 - float(y), 5), round(float(z), 5)) for _, y, z in pos_s)
    assert s_yz == s_yz_mirror, "R0 17 S ports must be symmetric about y=0.5"

    for r, exp_n_ports, exp_z_layers in ((0, 16, 2), (1, 24, 3), (2, 24, 3), (3, 16, 2)):
        fc = k61._build_region_fixed_coords(r, torch.device("cpu"))
        for key, exp_y in (("pos_in", 0.0), ("pos_proj", 1.0)):
            pts = fc[key]
            assert pts.shape == (exp_n_ports, 3)
            assert bool(torch.allclose(pts[:, 1], torch.full((exp_n_ports,), exp_y)))
            assert len({round(float(x), 5) for x in pts[:, 0].tolist()}) == 4
            assert len({round(float(z), 5) for z in pts[:, 2].tolist()}) == 2 * exp_z_layers
            pts_t = sorted((round(float(x), 5), round(float(z), 5)) for x, _, z in pts)
            pts_z_sym = sorted((round(float(x), 5), round(1.0 - float(z), 5)) for x, _, z in pts)
            assert pts_t == pts_z_sym, f"Region {r} {key} must be z-layer symmetric"
        assert torch.allclose(fc["pos_in"][:, [0, 2]], fc["pos_proj"][:, [0, 2]])
        loc = fc["pos_loc"]
        assert loc.shape == (2, 3)
        assert float(loc[0, 0] + loc[1, 0]) == pytest.approx(1.0, abs=1e-6)

    fc3 = k61._build_region_fixed_coords(3, torch.device("cpu"))
    for key in ("pos_mot", "pos_glob"):
        pts = fc3[key]
        assert pts.shape == (2, 3)
        assert float(pts[0, 1] + pts[1, 1]) == pytest.approx(1.0, abs=1e-6)

    # Develop 16 LHS genomes at N_mid=768 (CPU reference) and verify all diamond & K_cand=64 invariants
    pop = m61.init_v61_population(16, seed=42)
    dev = k61.develop_v61_batch(pop, birth_seeds=list(range(42, 58)), n_mid=768, use_cuda_dev=False)
    assert dev["n_tis"] == 772
    assert dev["n_int"] == 680
    assert dev["n_int_reg"] == (174, 166, 166, 174)
    assert dev["k_cand"] == 64
    assert dev["s_out_min"] >= 1
    assert dev["in_out_min"] >= 1
    assert dev["shortcut_cnt"] == 0

    topo = k61.check_v61_diamond_topology(dev)
    assert topo["passed"] is True
    assert topo["r0_to_r3_edges"] == 0
    assert topo["r3_to_r0_edges"] == 0
    assert topo["min_hops_s_to_motor"] == 6
    assert topo["shortcut_cnt"] == 0
    assert topo["s_out_min"] >= 1
    assert topo["in_out_min"] >= 1

    # Balanced R0 col 3 sensory edges (s2=p7, bite_prev=p11 are no longer starved)
    r0_cols = k61.compute_v61_r0_s_col_counts(dev)
    assert len(r0_cols["cols_0_to_3_mean_per_brain"]) == 4
    assert min(r0_cols["cols_0_to_3_mean_per_brain"]) > 10.0
    assert r0_cols["cols_0_to_3_mean_per_brain"][3] > 10.0
    assert r0_cols["s2_port7_mean"] >= 2.0
    assert r0_cols["bite_port11_mean"] >= 2.0

    # Only free internal nodes (174/166/166/174) have non-zero birth xi and Exc/Inhib differentiation
    node_reg = dev["node_reg"]
    node_type = dev["node_type"]
    is_free = dev["is_free_int"]
    xi_sum_abs = 0.0
    for r, exp_ni in enumerate((174, 166, 166, 174)):
        idx_r = torch.where(node_reg == r)[0]
        assert len(idx_r) == (192 if r < 3 else 196)
        assert bool(torch.all(is_free[idx_r[:exp_ni]]))
        assert not bool(torch.any(is_free[idx_r[exp_ni:]]))
        free_nt = node_type[:, idx_r[:exp_ni]]
        port_nt = node_type[:, idx_r[exp_ni:]]
        assert bool(torch.all((free_nt == 0) | (free_nt == 1)))
        assert bool(torch.all(port_nt == 0)), f"Fixed ports in R{r} must stay strictly Exc (0)"
        n_tis_r = int(len(idx_r)) + k61.V61_N_INBUS_REG[r]
        _, xi_int, _ = k61._sample_region_birth_noise_cpu([42, 43], r, exp_ni, n_tis_r)
        assert xi_int.shape == (2, exp_ni)
        xi_sum_abs += float(xi_int.abs().sum().item())
    assert xi_sum_abs > 0.0
    assert int((node_type == 1).sum().item()) > 0

    # Independent BFS over decoded nb_pk & zero R0<->R3 / zero <6-hop shortcut invariants
    reach = k61.compute_s_to_motor_reachability(dev)
    nb_pk = dev["nb_pk"]
    nb_is_bus = dev["nb_is_bus"]
    s_set = set(range(k61.V61_P_SENS))
    assert dev["n_src"] == k61.V61_P_SENS + dev["n_tis"]

    r0_range = set(range(k61.V61_P_SENS, k61.V61_P_SENS + 192))
    r3_range = set(range(k61.V61_P_SENS + 3 * 192, k61.V61_P_SENS + 772))
    for bi in range(16):
        bfs_hops = _explicit_s_to_motor_bfs(dev, bi)
        expected_h = reach["min_hops_list"][bi]
        if bfs_hops is None:
            assert expected_h == 999
        else:
            assert bfs_hops == expected_h
            assert bfs_hops >= 6, f"Detected <6-hop shortcut on genome {bi}: hops={bfs_hops}"

        # Exact 0 R0 <-> R3 edges
        r0_srcs = set((nb_pk[bi, :192] & 0x3FFF).reshape(-1).tolist())
        r3_srcs = set((nb_pk[bi, 3 * 192 :] & 0x3FFF).reshape(-1).tolist())
        assert not (r0_srcs & r3_range), "Direct R3 -> R0 edge detected"
        assert not (r3_srcs & r0_range), "Direct R0 -> R3 edge detected"

        # No fixed output/port node may connect directly from S, IN-bus, or itself
        for r, exp_ni in enumerate((174, 166, 166, 174)):
            idx_r = torch.where(node_reg == r)[0]
            for dst_local in idx_r[exp_ni:].tolist():
                dst_global = k61.V61_P_SENS + dst_local
                assert not bool(nb_is_bus[bi, dst_local].any().item()), "Shortcut edge from IN-bus to fixed port node"
                srcs = (nb_pk[bi, dst_local] & 0x3FFF).tolist()
                assert torch.equal(nb_pk[bi, dst_local] & 0x3FFF, dev["nb_src"][bi, dst_local])
                assert dst_global not in srcs, "Self-loop detected on fixed port node"
                for sg in srcs:
                    assert sg not in s_set, "Shortcut edge from S to fixed port node"

    # Adversarial port repair test (verify K_cand=64 + repair guarantees s_out_min>=1 & in_out_min>=1 even when f_wire avoids ports)
    g_adv = torch.zeros((2, 1633), dtype=torch.float32)
    for r in range(4):
        off = k61.V61_PORT_DYN_DIM + r * k61.V61_REG_DIM
        for c_off in (
            k61.V61_CELL_DIM + k61.V61_DYN_DIM,
            k61.V61_CELL_DIM + k61.V61_TYPE_DIM + k61.V61_DYN_DIM,
        ):
            g_adv[:, off + c_off : off + c_off + 50] = -1.0
            g_adv[:, off + c_off + 55 : off + c_off + 60] = 1.0
    dev_adv = k61.develop_v61_batch(g_adv, birth_seeds=[301, 302], n_mid=384, use_cuda_dev=False)
    assert dev_adv["port_repair_cnt"] > 0
    assert dev_adv["s_out_min"] >= 1
    assert dev_adv["in_out_min"] >= 1
    assert k61.check_v61_diamond_topology(dev_adv)["passed"] is True

    # Verify non-repaired port nodes in R3 strictly select incoming edges inside K_cand=64 Euclidean nearest legal sources
    fc3_cpu = k61._build_region_fixed_coords(3, torch.device("cpu"))
    pos_int3, _, _ = k61._sample_region_birth_noise_cpu([42], 3, 174, 196)
    pos_tis3 = torch.cat([pos_int3[0], fc3_cpu["pos_proj"], fc3_cpu["pos_loc"], fc3_cpu["pos_mot"], fc3_cpu["pos_glob"]], dim=0)
    mot0_tis_local = 192
    d_mot0 = torch.linalg.norm(pos_tis3 - pos_tis3[mot0_tis_local : mot0_tis_local + 1], dim=-1)
    d_mot0[mot0_tis_local] = float("inf")
    nn64_global = set((k61.V61_P_SENS + 3 * 192 + torch.argsort(d_mot0)[:64]).tolist())
    assert set(dev["nb_src"][0, 768].tolist()).issubset(nn64_global)


# ---------------------------------------------------------------------------
# 3. PondWorld-V6.1 Uniform Spawn, Conservation Odor & 10-Controller Ladder
# ---------------------------------------------------------------------------


def test_v61_world_uniform_spawn_conservation_odor_and_10controllers() -> None:
    report = w61.verify_v61_pond_baselines(device="cpu")
    assert report["passed"] is True
    assert report["init_good_rot_overlap_any"] == 0.0
    assert report["min_origin_dist"] >= w61.V61_INIT_MIN_ORIGIN_DIST - 1e-6
    assert report["min_good_rot_dist"] >= w61.V61_INIT_MIN_GOOD_ROT_DIST - 1e-6
    assert report["min_any_pair_dist"] >= w61.V61_INIT_MIN_ANY_PAIR_DIST - 1e-6
    assert report["intake_t0_max"] == 0.0
    assert report["intake_step0_max"] == 0.0
    assert report["bloat_honest_frac"] == 1.0
    assert report["oracle_full_ov_tick_frac"] == 0.0
    assert report["oracle_full_ov_resp_frac"] == 0.0
    assert report["dual_perm_max_diff"] == 0.0

    jm = report["j_means"]
    assert "blind_circle" in jm and len(jm) == 10
    assert jm["still"] < jm["blind_rand"] < jm["blind_circle"] < jm["chase_any"]
    assert jm["chase_any"] < min(jm["oracle_fixed_pol"], jm["chase_good_nostop"])
    assert max(jm["oracle_fixed_pol"], jm["chase_good_nostop"]) < jm["chase_dual_ign_rot_veto"]
    assert (
        jm["chase_dual_ign_rot_veto"]
        < jm["oracle_cap85"]
        < jm["chase_dual_avoid_rot_noveto"]
        < jm["oracle_full"]
    ), f"10-controller ranking broken: {jm}"

    # 128 arbitrary random seeds + EVAL/DEV/VAL_DEV splits: uniform in [-0.74, 0.74]^2, ||c_m||>=0.46, min_gr>=0.56, 0% overlap
    for seeds_split in (
        w61.EVAL_WORLD_SEEDS,
        w61.DEV_WORLD_SEEDS,
        w61.VAL_DEV_SEEDS,
        list(range(90001, 90129)),
    ):
        batch_s, st_s = w61.build_v61_pond_batch(seeds_split, total_ticks=10, device="cpu", return_stats=True)
        assert float(batch_s.init_cx.abs().max().item()) <= w61.V61_BLOB_BOUND + 1e-6
        assert float(batch_s.init_cy.abs().max().item()) <= w61.V61_BLOB_BOUND + 1e-6
        r_orig = torch.sqrt(batch_s.init_cx ** 2 + batch_s.init_cy ** 2)
        assert float(r_orig.min().item()) >= 0.46 - 1e-6
        good_xy = torch.stack([batch_s.init_cx[:, :4], batch_s.init_cy[:, :4]], dim=-1)
        rot_xy = torch.stack([batch_s.init_cx[:, 4:], batch_s.init_cy[:, 4:]], dim=-1)
        d_opp = torch.linalg.norm(good_xy[:, :, None, :] - rot_xy[:, None, :, :], dim=-1)
        assert float(d_opp.min().item()) >= 0.56 - 1e-6
        assert st_s["min_good_rot_dist"] >= 0.56 - 1e-6
        assert st_s["min_any_pair_dist"] >= 0.36 - 1e-6
        ov = w61.check_odor_and_overlap(batch_s)
        assert ov["init_good_rot_overlap_any"] == 0.0
        assert ov["intake_t0_max"] == 0.0

    # Conservation rotten odor check: O_A = k0 + k1 + 0.5*(k4+k5), O_B = k2 + k3 + 0.5*(k4+k5)
    pb_od = w61.build_v61_pond_batch([5201], total_ticks=16, device="cpu")
    pb_od.init_theta.zero_()
    pb_od.inv_mot_perm[:] = torch.tensor([[0, 1]], dtype=torch.int32)
    pb_od.sens_perm[:] = torch.arange(17, dtype=torch.int32)[None, :]
    pb_od.init_cx[0] = torch.tensor([0.50, -0.60, 0.70, -0.70, 0.48, -0.55], dtype=torch.float32)
    pb_od.init_cy[0] = torch.tensor([0.05, 0.00, 0.40, -0.40, 0.02, 0.00], dtype=torch.float32)
    pb_od.init_E[0] = torch.ones((6,), dtype=torch.float32)
    w_od = w61.PondWorldV61Clean(pb_od)
    obs_od = w_od.obs()
    # Antennae at (0.15, 0.0) for fwd, (0.0, 0.15) for left, (0.0, -0.15) for right
    sx = [0.15, 0.0, 0.0]
    sy = [0.0, 0.15, -0.15]
    denom = 2.0 * (w61.V61_SIGMA_ODOR ** 2)
    for k_ant in range(3):
        kappas = [
            math.exp(-((sx[k_ant] - float(pb_od.init_cx[0, m])) ** 2 + (sy[k_ant] - float(pb_od.init_cy[0, m])) ** 2) / denom)
            for m in range(6)
        ]
        exp_oa = kappas[0] + kappas[1] + 0.5 * (kappas[4] + kappas[5])
        exp_ob = kappas[2] + kappas[3] + 0.5 * (kappas[4] + kappas[5])
        assert float(obs_od[0, k_ant].item()) == pytest.approx(exp_oa, abs=1e-6)
        assert float(obs_od[0, 3 + k_ant].item()) == pytest.approx(exp_ob, abs=1e-6)

    # 2-fin no-reverse, dark-room omit_sens, and bipolar wall reaction force
    pb = w61.build_v61_pond_batch([5201, 5202, 5203, 5204], total_ticks=16, device="cpu")
    pb.init_theta.zero_()
    pb.inv_mot_perm[:] = torch.tensor([[0, 1]] * 4, dtype=torch.int32)
    world = w61.PondWorldV61Clean(pb)
    obs_raw = world.obs(omit_sens=False)
    obs_dark = world.obs(omit_sens=True)
    assert obs_raw.shape == (4, 17) and obs_dark.shape == (4, 17)
    assert float(obs_dark.abs().max().item()) == 0.0
    assert float(obs_raw.max().item()) > 0.0

    m_phys = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    world.step(m_phys)
    assert float(world.vx[0]) == pytest.approx(w61.V61_F_MAX, abs=1e-6)
    assert float(world.vy[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(world.om[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(world.vx[1]) > 0.0 and float(world.vx[2]) > 0.0
    assert float(world.om[1]) == pytest.approx(-w61.V61_TAU_MAX, abs=1e-6)
    assert float(world.om[2]) == pytest.approx(+w61.V61_TAU_MAX, abs=1e-6)
    assert float(world.vx[3]) == 0.0 and float(world.om[3]) == 0.0

    world_w = w61.PondWorldV61Clean(pb)
    world_w.x[:] = torch.tensor([0.95, -0.95, 0.0, 0.0], dtype=torch.float32)
    world_w.y[:] = torch.tensor([0.0, 0.0, 0.95, -0.95], dtype=torch.float32)
    world_w.vx.zero_()
    world_w.vy.zero_()
    world_w.th.zero_()
    world_w.om.zero_()
    world_w.step(torch.zeros((4, 2), dtype=torch.float32))
    exp_f = w61.V61_K_WALL * (0.95 - w61.V61_WALL_MARGIN)
    assert float(world_w.vx[0]) == pytest.approx(-exp_f, abs=1e-6)
    assert float(world_w.vx[1]) == pytest.approx(+exp_f, abs=1e-6)
    assert float(world_w.vy[2]) == pytest.approx(-exp_f, abs=1e-6)
    assert float(world_w.vy[3]) == pytest.approx(+exp_f, abs=1e-6)
    assert float(world_w.x.abs().max()) <= 1.0 and float(world_w.y.abs().max()) <= 1.0


# ---------------------------------------------------------------------------
# 4. Zeroable 1-Gate GRU + NVRTC Zero-Spill CUDA & Multi-GPU Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v61_lif_zeroable_gru_cuda_zero_spill_parity_ablations_dual_perm_and_multigpu() -> None:
    # A. 0 B spill across N_mid in {384, 768, 1152} & dev kernels
    probe = k61.probe_all_v61_kernels(n_mids=(384, 768, 1152), device="cuda")
    assert probe["passed"] is True
    assert probe["all_zero_spill"] is True
    assert probe["max_local_spill_bytes"] == 0
    for tag, info in probe["rollout_variants"].items():
        assert info["local_spill_bytes"] == 0, f"Spill in {tag}: {info}"

    dev_attrs = k61.get_v61_dev_wire_attrs("cuda")
    assert dev_attrs["local_spill_bytes"] == 0
    assert dev_attrs["wire_attrs"]["local_spill_bytes"] == 0
    assert dev_attrs["repair_attrs"]["local_spill_bytes"] == 0

    # B. Develop parity (PyTorch vs CUDA, incl. out-of-64-NN adversarial repair) + Rollout parity with return_traj_stride > 0
    pop = m61.init_v61_population(4, seed=31)
    g_adv = torch.zeros((2, 1633), dtype=torch.float32, device="cuda")
    for r in range(4):
        off = k61.V61_PORT_DYN_DIM + r * k61.V61_REG_DIM
        for c_off in (k61.V61_CELL_DIM + k61.V61_DYN_DIM, k61.V61_CELL_DIM + k61.V61_TYPE_DIM + k61.V61_DYN_DIM):
            g_adv[:, off + c_off : off + c_off + 50] = -1.0
            g_adv[:, off + c_off + 55 : off + c_off + 60] = 1.0
    for n_mid in (384, 768, 1152):
        adv_pt = k61.develop_v61_batch(g_adv, birth_seeds=[401, 402], n_mid=n_mid, device="cuda", use_cuda_dev=False)
        adv_gpu = k61.develop_v61_batch(g_adv, birth_seeds=[401, 402], n_mid=n_mid, device="cuda", use_cuda_dev=True)
        assert adv_pt["port_repair_cnt"] == adv_gpu["port_repair_cnt"]
        assert adv_pt["port_repair_cnt"] > 0
        assert torch.equal(adv_pt["nb_pk"], adv_gpu["nb_pk"])
        assert float((adv_pt["W0"] - adv_gpu["W0"]).abs().max().item()) <= 1e-5

        dev_cpu = k61.develop_v61_batch(pop, birth_seeds=[11, 12, 13, 14], n_mid=n_mid, device="cpu", use_cuda_dev=False)
        dev_gpu = k61.develop_v61_batch(pop, birth_seeds=[11, 12, 13, 14], n_mid=n_mid, device="cuda", use_cuda_dev=True)
        assert torch.equal(dev_cpu["nb_pk"], dev_gpu["nb_pk"].cpu())
        assert float((dev_cpu["W0"] - dev_gpu["W0"].cpu()).abs().max().item()) <= 1e-5
        assert float((dev_cpu["n_dyn4"] - dev_gpu["n_dyn4"].cpu()).abs().max().item()) <= 1e-5

        pb = w61.build_v61_pond_batch([5201, 5202, 5203, 5204], total_ticks=64, polarities=w61.balanced_polarities(4), device="cuda")
        common_kw = dict(
            nb_pk=dev_gpu["nb_pk"],
            W_init=dev_gpu["W0"],
            n_dyn4=dev_gpu["n_dyn4"],
            rule_idx=dev_gpu["rule_idx"],
            node_type=dev_gpu["node_type"],
            plast_w=dev_gpu["plast_w"],
            lam_p_S=dev_gpu["lam_p_S"],
            n_mid=n_mid,
            total_ticks=64,
            return_rew_trace=True,
            return_traj_stride=10,
            return_final_state=True,
            return_live_stats=True,
        )
        # Explicitly tests PyTorch rollout with return_traj_stride > 0 succeeds without KeyError: 'shadow'
        out_th = k61.run_v61_rollout_torch(pb, **common_kw)
        out_cu = k61.run_v61_rollout_cuda(pb, **common_kw)
        assert "shadow" in out_th["traj"] and "shadow" in out_cu["traj"]
        assert float((out_th["J_life"] - out_cu["J_life"]).abs().max().item()) <= 1e-5
        assert float((out_th["final_state"]["W"] - out_cu["final_state"]["W"]).abs().max().item()) <= 1e-5
        assert float((out_th["rew_trace"] - out_cu["rew_trace"]).abs().max().item()) <= 1e-5
        assert float((out_th["traj"]["shadow"] - out_cu["traj"]["shadow"]).abs().max().item()) <= 1e-5
        assert float((out_th["traj"]["m_log"] - out_cu["traj"]["m_log"]).abs().max().item()) <= 1e-5
        ps_th, ps_cu = out_th["final_state"]["pond_state"], out_cu["final_state"]["pond_state"]
        assert float((ps_th["x"] - ps_cu["x"]).abs().max().item()) <= 1e-5
        assert float((ps_th["s1"] - ps_cu["s1"]).abs().max().item()) <= 1e-5
        assert float((ps_th["s2"] - ps_cu["s2"]).abs().max().item()) <= 1e-5

    # C. 1-Gate GRU max(0, tanh(z_h1)) decays weights to < 1e-6 on forced negative drive
    g_decay = torch.zeros((2, 1633), dtype=torch.float32, device="cuda")
    for r in range(4):
        off = k61.V61_PORT_DYN_DIM + r * k61.V61_REG_DIM
        for c_off in (
            k61.V61_CELL_DIM + k61.V61_DYN_DIM + k61.V61_WIRE_DIM,
            k61.V61_CELL_DIM + k61.V61_TYPE_DIM + k61.V61_DYN_DIM + k61.V61_WIRE_DIM,
        ):
            g_decay[:, off + c_off + 89] = 0.5   # b_i[1] = -2.5
            g_decay[:, off + c_off + 99] = -2.0  # b_h[1] = -2.0 -> max(0, tanh(-2.0)) == 0
    db_dec = k61.develop_v61_batch(g_decay, birth_seeds=[77, 78], n_mid=384, device="cuda")
    pb_dec = w61.build_v61_pond_batch([5201, 5202], total_ticks=300, device="cuda")
    dec_kw = dict(
        nb_pk=db_dec["nb_pk"],
        W_init=db_dec["W0"],
        n_dyn4=db_dec["n_dyn4"],
        rule_idx=db_dec["rule_idx"],
        node_type=db_dec["node_type"],
        plast_w=db_dec["plast_w"],
        lam_p_S=db_dec["lam_p_S"],
        n_mid=384,
        total_ticks=300,
        return_final_state=True,
        return_live_stats=True,
    )
    r_dec_pt = k61.run_v61_rollout_torch(pb_dec, **dec_kw)
    r_dec_cu = k61.run_v61_rollout_cuda(pb_dec, **dec_kw)
    for tag_d, res_d in (("torch", r_dec_pt), ("cuda", r_dec_cu)):
        w_fin = res_d["final_state"]["W"]
        assert float(w_fin.max().item()) < 1e-6, f"{tag_d} failed <1e-6 decay: max={w_fin.max().item()}"
        assert float(res_d["live_stats"]["w_zero_frac"].mean().item()) == 1.0
    assert float((r_dec_pt["final_state"]["W"] - r_dec_cu["final_state"]["W"]).abs().max().item()) < 1e-6

    # D. All 11 core ablations + omit_sens + zero_inter_bus + shuf_intero + lesion_25 at N_mid=384
    dev384 = k61.develop_v61_batch(pop, birth_seeds=[21, 22, 23, 24], n_mid=384, device="cuda", use_cuda_dev=True)
    pb_ab = w61.build_v61_pond_batch([5201, 5202, 5203, 5204], total_ticks=64, polarities=w61.balanced_polarities(4), device="cuda")
    shuf_rng = torch.Generator(device="cpu").manual_seed(99)
    shuf_ext = (torch.rand((4, 64, 4), generator=shuf_rng, dtype=torch.float32) * 0.4).to("cuda")
    shuf_perm = w61.build_v61_shuf_intero_perm(2026, 64, device="cuda")
    lesion_mask = torch.zeros((4, dev384["n_int"]), dtype=torch.bool, device="cuda")
    lesion_mask[:, ::4] = True

    ablation_cases: list[tuple[str, dict[str, object]]] = [
        ("baseline", {}),
        ("no_plast", {"no_plast": True}),
        ("freeze_mid_plast", {"freeze_mid_plast": True}),
        ("ablate_inhib", {"ablate_inhib": True}),
        ("zero_glob", {"zero_glob": True}),
        ("zero_loc", {"zero_loc": True}),
        ("zero_hidden_regions", {"zero_hidden_regions": True}),
        ("zero_h_mid", {"zero_h_mid": True}),
        ("omit_satiety", {"omit_satiety": True}),
        ("omit_shadow", {"omit_shadow": True}),
        ("shuf_intero_ext", {"shuf_intero": True, "shuf_intero_ext": shuf_ext}),
        ("shuf_intero_perm", {"shuf_intero": True, "shuf_intero_ext": shuf_ext, "shuf_intero_perm": shuf_perm}),
        ("omit_sens", {"omit_sens": True}),
        ("zero_inter_bus", {"zero_inter_bus": True}),
        ("lesion_25", {"lesion_mask": lesion_mask}),
    ]
    dev_euc = k61.develop_v61_batch(pop, birth_seeds=[21, 22, 23, 24], n_mid=384, euclid_topo=True, device="cuda", use_cuda_dev=True)
    ablation_cases.append(("euclid_topo", {}))

    for name, sw in ablation_cases:
        db = dev_euc if name == "euclid_topo" else dev384
        kw = dict(
            nb_pk=db["nb_pk"],
            W_init=db["W0"],
            n_dyn4=db["n_dyn4"],
            rule_idx=db["rule_idx"],
            node_type=db["node_type"],
            plast_w=db["plast_w"],
            lam_p_S=db["lam_p_S"],
            n_mid=384,
            total_ticks=64,
            return_rew_trace=True,
            return_final_state=True,
            return_live_stats=True,
            **sw,
        )
        r_th = k61.run_v61_rollout_torch(pb_ab, **kw)
        r_cu = k61.run_v61_rollout_cuda(pb_ab, **kw)
        j_diff = float((r_th["J_life"] - r_cu["J_life"]).abs().max().item())
        w_diff = float((r_th["final_state"]["W"] - r_cu["final_state"]["W"]).abs().max().item())
        assert j_diff <= 1e-5, f"Ablation {name} J_life parity diff={j_diff}"
        assert w_diff <= 1e-5, f"Ablation {name} W parity diff={w_diff}"

    # E. Chunked continuation parity across ticks (590 + 25 across t=600 boundary)
    pb_620 = w61.build_v61_pond_batch([11, 22, 33, 44], total_ticks=620, polarities=w61.balanced_polarities(4), device="cuda")
    chk_base = dict(
        nb_pk=dev384["nb_pk"],
        W_init=dev384["W0"],
        n_dyn4=dev384["n_dyn4"],
        rule_idx=dev384["rule_idx"],
        node_type=dev384["node_type"],
        plast_w=dev384["plast_w"],
        lam_p_S=dev384["lam_p_S"],
        n_mid=384,
        zero_h_mid=True,
        return_final_state=True,
        return_live_stats=True,
    )
    full_615 = k61.run_v61_rollout_cuda(pb_620, total_ticks=615, **chk_base)
    c_a = k61.run_v61_rollout_cuda(pb_620, total_ticks=590, **chk_base)
    c_b = k61.run_v61_rollout_cuda(pb_620, total_ticks=25, init_state=c_a["final_state"], **chk_base)
    assert float((full_615["J_life"] - c_b["J_life"]).abs().max().item()) <= 1e-6
    assert float((full_615["final_state"]["W"] - c_b["final_state"]["W"]).abs().max().item()) <= 1e-6
    assert float((full_615["final_state"]["u"] - c_b["final_state"]["u"]).abs().max().item()) <= 1e-6

    # F. Exact dual_perm_max_diff == 0.0 on BOTH PyTorch and CUDA (17 S x 2 motor simultaneous random perm)
    perm_rng = torch.Generator(device="cpu").manual_seed(707)
    tau_s = torch.randperm(k61.V61_P_SENS, generator=perm_rng)
    tau_m = torch.tensor([1, 0], dtype=torch.int64)
    dev_perm = k61.permute_v61_dev_bufs(dev384, tau_s, tau_m)
    pb_perm = w61.permute_v61_pond_ports(pb_ab, tau_s, tau_m)
    for fn_name, fn in (("torch", k61.run_v61_rollout_torch), ("cuda", k61.run_v61_rollout_cuda)):
        res_unperm = fn(
            pb_ab,
            nb_pk=dev384["nb_pk"], W_init=dev384["W0"], n_dyn4=dev384["n_dyn4"], rule_idx=dev384["rule_idx"],
            node_type=dev384["node_type"], plast_w=dev384["plast_w"], lam_p_S=dev384["lam_p_S"],
            n_mid=384, total_ticks=64, return_final_state=True, return_live_stats=True,
        )
        res_perm = fn(
            pb_perm,
            nb_pk=dev_perm["nb_pk"], W_init=dev_perm["W0"], n_dyn4=dev_perm["n_dyn4"], rule_idx=dev_perm["rule_idx"],
            node_type=dev_perm["node_type"], plast_w=dev_perm["plast_w"], lam_p_S=dev_perm["lam_p_S"],
            n_mid=384, total_ticks=64, return_final_state=True, return_live_stats=True,
        )
        tis_gather = torch.arange(dev384["n_tis"], dtype=torch.long, device="cuda")
        inv_tm = torch.argsort(tau_m).to("cuda")
        tis_gather[384 : 384 + k61.V61_N_MOT] = 384 + inv_tm
        assert float((res_unperm["J_life"] - res_perm["J_life"]).abs().max().item()) == 0.0, f"{fn_name} dual_perm failed"
        assert float((res_unperm["final_state"]["W"][:, tis_gather] - res_perm["final_state"]["W"]).abs().max().item()) == 0.0

    # G. omit_sens == 0.0, zero_inter_bus stops R1..R3, zero_hidden_regions cuts all S->motor, gen=0 W300 & world_sens_diff
    pop24 = m61.init_v61_population(24, seed=99)
    dev24 = k61.develop_v61_batch(pop24, birth_seeds=list(range(200, 224)), n_mid=384, device="cuda", use_cuda_dev=True)
    pb24 = w61.build_v61_pond_batch([5201 + (i % 4) for i in range(24)], total_ticks=300, device="cuda")

    base24 = k61.run_v61_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"], W_init=dev24["W0"], n_dyn4=dev24["n_dyn4"], rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"], plast_w=dev24["plast_w"], lam_p_S=dev24["lam_p_S"],
        n_mid=384, total_ticks=300, return_live_stats=True,
    )
    assert float(base24["live_stats"]["w_zero_frac"].max().item()) < 0.95

    dark24 = k61.run_v61_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"], W_init=dev24["W0"], n_dyn4=dev24["n_dyn4"], rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"], plast_w=dev24["plast_w"], lam_p_S=dev24["lam_p_S"],
        n_mid=384, total_ticks=300, omit_sens=True, return_live_stats=True,
    )
    assert float(dark24["live_stats"]["mot_fire_rate"].max().item()) == 0.0
    assert float(dark24["live_stats"]["reg_fire_rates"].max().item()) == 0.0
    assert float(dark24["u_rot_sum"].abs().max().item()) == 0.0

    zbus = k61.run_v61_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"], W_init=dev24["W0"], n_dyn4=dev24["n_dyn4"], rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"], plast_w=dev24["plast_w"], lam_p_S=dev24["lam_p_S"],
        n_mid=384, total_ticks=120, zero_inter_bus=True, return_live_stats=True,
    )
    assert float(zbus["live_stats"]["reg_fire_rates"][:, 1:].abs().max().item()) == 0.0
    assert float(zbus["live_stats"]["mot_fire_rate"].abs().max().item()) == 0.0

    zhid = k61.run_v61_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"], W_init=dev24["W0"], n_dyn4=dev24["n_dyn4"], rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"], plast_w=dev24["plast_w"], lam_p_S=dev24["lam_p_S"],
        n_mid=384, total_ticks=120, zero_hidden_regions=True, return_live_stats=True,
    )
    assert float(zhid["live_stats"]["reg_fire_rates"][:, 1:].abs().max().item()) == 0.0
    assert float(zhid["live_stats"]["mot_fire_rate"].abs().max().item()) == 0.0

    ws_24 = k61.compute_v61_world_sens_diff(
        pop24.to("cuda"), birth_seeds=list(range(200, 224)), n_mid=384, total_ticks=120, device="cuda"
    )
    assert float(ws_24["world_sens_diff"]) >= 0.0

    # H. Multi-GPU sharding bit-exact vs single-GPU (run_v61_rollout_multi_gpu & eval_candidates_v61 return_per_world)
    out_single = k61.run_v61_rollout_multi_gpu(
        dev384, pb_ab, eval_devices=["cuda:0"], n_mid=384, total_ticks=64, return_final_state=True, return_live_stats=True
    )
    out_multi = k61.run_v61_rollout_multi_gpu(
        dev384, pb_ab, eval_devices=["cuda:0", "cuda:0"], n_mid=384, total_ticks=64, return_final_state=True, return_live_stats=True
    )
    _assert_zero_diff_dicts(out_single, out_multi, tol=0.0)

    c_single = m61.eval_candidates_v61(
        pop[:4], world_seeds=[5201, 5202, 5203, 5204], birth_seeds=42, n_mid=384, total_ticks=64,
        eval_devices=["cuda:0"], return_per_world=True,
    )
    c_multi = m61.eval_candidates_v61(
        pop[:4], world_seeds=[5201, 5202, 5203, 5204], birth_seeds=42, n_mid=384, total_ticks=64,
        eval_devices=["cuda:0", "cuda:0"], return_per_world=True,
    )
    assert tuple(c_single.shape) == (4, 4)
    assert float((c_single - c_multi).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. ga_spatial_v61 (No Tie Freeze, CRN >=3/4 Majority, Binomial p_mut) & Runner / Dashboard E2E
# ---------------------------------------------------------------------------


def test_v61_ga_spatial_and_runner_presets_dashboard_e2e_smoke(tmp_path: Path) -> None:
    assert op61.resolve_v61_spatial_grid(512) == (8, 64)
    assert op61.resolve_v61_spatial_grid(384) == (6, 64)
    assert op61.resolve_v61_spatial_grid(192) == (4, 48)
    assert op61.GA_SPATIAL_V61_SPEC.supports_canonicalize is False
    assert op61.GA_SPATIAL_V61_SPEC.default_n_pop == 512

    # 1. Binomial mutation p_mut = 0.5*D^(-u) with 0% clones (k0_frac == 0.0) at D=1633
    dim_hi = 1633
    x_mut_in = torch.zeros((256, dim_hi), dtype=torch.float32)
    x_mut_out, k_cnts = op61.scale_invariant_binomial_mutate(
        x_mut_in, torch_rng=torch.Generator(device="cpu").manual_seed(77), return_counts=True
    )
    assert int(k_cnts.min().item()) >= 1
    assert float((k_cnts == 0).to(torch.float32).mean().item()) == 0.0
    assert int(k_cnts.max().item()) > 100
    assert bool(torch.all((x_mut_out != x_mut_in).sum(dim=1) == k_cnts))

    target_hi = torch.linspace(-0.5, 0.5, dim_hi)
    res_hi = run_op(
        "ga_spatial_v61",
        dim=dim_hi,
        eval_batch_fn=lambda x, _g: -((x - target_hi.to(x.device)) ** 2).sum(dim=-1),
        n_pop=12,
        n_gens=3,
        train_seed=19,
    )
    assert res_hi.best_genome.shape == (dim_hi,)
    assert res_hi.final_pop.shape == (12, dim_hi)
    assert bool(torch.isfinite(res_hi.final_pop).all().item())
    for row in res_hi.tlog["gen_log"]:
        assert float(row["k0_frac"]) == 0.0
        assert float(row["med_mut_k"]) >= 1.0

    # 2. NO -1.92 tie freeze: flat -1.92 fitness must still age & replace via Weibull senescence (mean_age stays low)
    res_tie = run_op(
        "ga_spatial_v61",
        dim=8,
        eval_batch_fn=lambda x, _g: torch.full((x.shape[0],), -1.92, dtype=torch.float32, device=x.device),
        n_pop=24,
        n_gens=100,
        tau_life=15.0,
        log_every=10,
        train_seed=23,
    )
    assert float(res_tie.tlog["mean_age"]) < 10.0, f"Tie freeze detected: mean_age={res_tie.tlog['mean_age']}"
    assert sum(int(r["aging_deaths"]) for r in res_tie.tlog["gen_log"]) > 0
    assert sum(int(r["beat_cnt"]) for r in res_tie.tlog["gen_log"]) == 0

    # 3. Local-champion senescence exemption REMOVED: even local champ ages out when tau_life=0.01
    res_no_exempt = run_op(
        "ga_spatial_v61",
        dim=8,
        eval_batch_fn=lambda x, _g: torch.where(
            (x - 0.9).abs().max(dim=-1).values < 0.05,
            torch.full((x.shape[0],), 100.0, device=x.device),
            -((x - 0.0) ** 2).sum(dim=-1),
        ),
        init_center=torch.full((8,), 0.9),
        n_pop=12,
        n_gens=8,
        tau_life=0.01,
        log_every=1,
        train_seed=29,
    )
    assert all(int(r["aging_deaths"]) == 12 for r in res_no_exempt.tlog["gen_log"])
    assert float(res_no_exempt.tlog["mean_age"]) == 0.0

    # 4. CRN >= 3/4 majority replacement: rejects 2/4 flukes (even with higher mean) while allowing 3/4 wins
    assert op61.should_replace_crn_majority(
        parent_score=0.0, child_score=4.95, parent_valid=True, child_valid=True,
        parent_per_world=[0.0, 0.0, 0.0, 0.0], child_per_world=[10.0, 10.0, -0.1, -0.1],
    ) is False
    assert op61.should_replace_crn_majority(
        parent_score=0.0, child_score=0.125, parent_valid=True, child_valid=True,
        parent_per_world=[0.0, 0.0, 0.0, 0.0], child_per_world=[0.2, 0.2, 0.2, -0.1],
    ) is True
    assert op61.should_replace_crn_majority(
        parent_score=0.0, child_score=-0.24, parent_valid=True, child_valid=True,
        parent_per_world=[0.0, 0.0, 0.0, 0.0], child_per_world=[0.01, 0.01, 0.01, -1.0],
    ) is False

    # End-to-end inside run_op: 2/4 huge-mean fluke yields 0 beat_cnt; 3/4 modest win yields >0 beat_cnt
    fluke_phase = {"call": 0}

    def _eval_2of4_fluke(x: torch.Tensor, _s: object, _bs: list[int], gen_idx: int, *, return_per_world: bool = False) -> torch.Tensor:
        n = int(x.shape[0])
        if gen_idx == 0 or (fluke_phase["call"] % 2 == 0):
            pw = torch.zeros((n, 4), dtype=torch.float32)
        else:
            pw = torch.tensor([[10.0, 10.0, -0.1, -0.1]] * n, dtype=torch.float32)
        if gen_idx > 0:
            fluke_phase["call"] += 1
        return pw if return_per_world else pw.mean(dim=1)

    res_fluke = run_op(
        "ga_spatial_v61",
        dim=6,
        eval_batch_fn=_eval_2of4_fluke,
        n_pop=12,
        n_dev=4,
        n_gens=5,
        tau_life=1e6,
        log_every=1,
        train_seed=41,
    )
    assert res_fluke.op_meta["used_per_world_crn"] is True
    assert res_fluke.op_meta["crn_world_cnt"] == 4
    assert sum(int(r["beat_cnt"]) for r in res_fluke.tlog["gen_log"]) == 0

    win_phase = {"call": 0}

    def _eval_3of4_win(x: torch.Tensor, _s: object, _bs: list[int], gen_idx: int, *, return_per_world: bool = False) -> torch.Tensor:
        n = int(x.shape[0])
        if gen_idx == 0 or (win_phase["call"] % 2 == 0):
            pw = torch.zeros((n, 4), dtype=torch.float32)
        else:
            pw = torch.tensor([[0.2, 0.2, 0.2, -0.1]] * n, dtype=torch.float32)
        if gen_idx > 0:
            win_phase["call"] += 1
        return pw if return_per_world else pw.mean(dim=1)

    res_win = run_op(
        "ga_spatial_v61",
        dim=6,
        eval_batch_fn=_eval_3of4_win,
        n_pop=12,
        n_dev=4,
        n_gens=5,
        tau_life=1e6,
        log_every=1,
        train_seed=41,
    )
    assert sum(int(r["beat_cnt"]) for r in res_win.tlog["gen_log"]) == 12 * 5

    # 5. Bit-exact checkpoint resume & VAL_DEV finalist selection
    dim_sm = 8
    t_sm = torch.linspace(-0.6, 0.6, dim_sm)
    seen_val_cands: list[int] = []

    def _sphere_sm(x: torch.Tensor, _g: int) -> torch.Tensor:
        return -((x - t_sm.to(x.device)) ** 2).sum(dim=-1)

    def _final_eval(cands: torch.Tensor) -> torch.Tensor:
        seen_val_cands.append(int(cands.shape[0]))
        return -((cands - t_sm.to(cands.device)) ** 2).sum(dim=-1)

    res_full = run_op(
        "ga_spatial_v61", dim=dim_sm, eval_batch_fn=_sphere_sm, final_eval_fn=_final_eval,
        n_pop=12, n_gens=4, train_seed=37,
    )
    assert 1 <= seen_val_cands[-1] <= op61.V61_FINAL_MAX_CANDS

    ckpt_r = tmp_path / "ga_v61_resume.pt"
    run_op(
        "ga_spatial_v61", dim=dim_sm, eval_batch_fn=_sphere_sm, final_eval_fn=_final_eval,
        n_pop=12, n_gens=2, train_seed=37, state_out=ckpt_r,
    )
    res_resumed = run_op(
        "ga_spatial_v61", dim=dim_sm, eval_batch_fn=_sphere_sm, final_eval_fn=_final_eval,
        n_pop=12, n_gens=4, train_seed=37, resume_from=ckpt_r, state_out=ckpt_r, resume=True,
    )
    assert torch.equal(res_full.best_genome, res_resumed.best_genome)
    assert torch.equal(res_full.final_pop, res_resumed.final_pop)
    assert torch.equal(res_full.final_scores, res_resumed.final_scores)

    # 6. Direct module E2E fast smoke: train_v61_arm -> evaluate_v61_full -> run_v61_extra_exams
    ms_dir = tmp_path / "direct_ms"
    best_g, meta = m61.train_v61_arm(
        arm="v61_fish_lif_4reg",
        train_seed=0,
        n_pop=12,
        evo_gens=2,
        n_dev=4,
        n_mid=384,
        total_ticks=120,
        val_dev_seeds=(10000, 10001),
        milestone_gens=(2,),
        milestone_dir=ms_dir,
        checkpoint_dir=ms_dir,
        state_out=ms_dir / "state.pt",
    )
    assert best_g.shape == (1633,)
    assert "tlog" in meta and "op_meta" in meta
    assert meta["tlog"]["used_per_world_crn"] is True
    assert meta["tlog"]["crn_world_cnt"] == 4

    ev_full = m61.evaluate_v61_full(best_g, eval_reps=1, abl_reps=1, n_mid=384, total_ticks=120)
    assert set(ev_full["ablations"].keys()) == set(m61.V61_ABLATION_KEYS)
    assert ev_full["ablations"]["zero_hidden_regions"]["role"] == "diamond_topology_integrity_check"
    assert "omit_sens" in ev_full["stage0_diagnostics"]
    assert "zero_inter_bus" in ev_full["stage0_diagnostics"]
    assert "zero_hidden_regions" in ev_full["stage0_diagnostics"]
    assert "world_sens_diff" in ev_full["stage0_diagnostics"]
    assert "world_sens_diff" in ev_full["live_diagnostics"]

    ex_full = m61.run_v61_extra_exams(
        best_g, eval_reps=1, n_mid=384, total_ticks=120, long_ticks=240, scale_mids=(384, 768)
    )
    for ek in ("brain_scaling", "extended_life", "lesion_25"):
        assert ek in ex_full

    # 7. CLI/API E2E: inspect, preflight --validate-only, pack_bundle + tarball contents, train/eval/extra/summary, dashboard
    assert runner.main(["inspect", "--preset", "v61"]) == 0
    assert runner.main(["preflight", "--preset", "v61", "--validate-only"]) == 0

    pack_res = runner.pack_bundle(out_dir=tmp_path / "pack", preset_id="v61")
    assert pack_res["passed"] is True
    tar_path = Path(pack_res["tar_path"])
    assert tar_path.is_file()
    assert pack_res["grid_shape"] == [8, 64]
    extract_dir = tmp_path / "pack_extract"
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_dir)
    for rel_f in (
        "experiments/evo/brains/celltype_v61.py",
        "experiments/evo/brains/celltype_v61_kernel.py",
        "experiments/evo/worlds/pond_v61.py",
        "experiments/evo/ops/ga_spatial_v61.py",
    ):
        assert (extract_dir / rel_f).is_file(), f"Missing {rel_f} in V6.1 pack bundle"

    runs_dir = tmp_path / "v61_runs"
    assert runner.main([
        "train",
        "--preset", "v61",
        "--out-dir", str(runs_dir),
        "--arms", "v61_fish_lif_4reg",
        "--seeds", "0",
        "--n-pop", "12",
        "--evo-gens", "2",
        "--n-dev", "4",
        "--n-mid", "384",
        "--total-ticks", "120",
        "--eval-milestones", "2",
    ]) == 0
    assert runner.main([
        "eval",
        "--preset", "v61",
        "--out-dir", str(runs_dir),
        "--arms", "v61_fish_lif_4reg",
        "--seeds", "0",
        "--eval-reps", "1",
        "--abl-reps", "1",
        "--n-mid", "384",
        "--total-ticks", "120",
    ]) == 0
    assert runner.main([
        "extra",
        "--preset", "v61",
        "--out-dir", str(runs_dir),
        "--arms", "v61_fish_lif_4reg",
        "--seeds", "0",
        "--eval-reps", "1",
        "--n-mid", "384",
        "--total-ticks", "120",
        "--long-ticks", "240",
        "--scale-mids", "384,768",
    ]) == 0
    assert runner.main(["summary", "--preset", "v61", "--out-dir", str(runs_dir)]) == 0
    assert (runs_dir / "summary" / "v61_summary.json").is_file()
    assert (runs_dir / "summary" / "v61_summary.md").is_file()

    # Dashboard catalog, adapter runtime ops, dataset loading, and HTML export
    cats = dash.load_spec_catalogs()
    assert cats["brains"]["celltype_v61"]["genome_dim"] == 1633
    assert cats["brains"]["celltype_v61"]["n_sens_ports"] == 17
    assert cats["brains"]["celltype_v61"]["n_out_ports"] == 2
    assert cats["brains"]["celltype_v61"]["supports_canonicalize"] is False
    assert cats["ops"]["ga_spatial_v61"]["supports_canonicalize"] is False
    assert cats["worlds"]["pond_v61"]["n_sens_ports"] == 17
    assert cats["worlds"]["pond_v61"]["n_out_ports"] == 2
    assert "17" in cats["worlds"]["pond_v61"]["port_contract"]
    assert "2" in cats["worlds"]["pond_v61"]["port_contract"]

    g_dash = dash.init_genome("v61_fish_lif_4reg")
    assert g_dash.shape == (1633,)
    g_degen = dash.make_zero_degenerate_genome("v61_fish_lif_4reg", g_dash)
    assert g_degen.shape == (1633,)
    dec_dash = dash.decode_genome("v61_fish_lif_4reg", g_dash)
    assert "port_dyn" in dec_dash and "regions" in dec_dash
    dev_dash = dash.develop_batch("v61_fish_lif_4reg", g_dash.unsqueeze(0), birth_seeds=[1001], n_mid=384)
    assert dev_dash["n_tis"] == 388

    ds = dash.load_version_dataset("v61", runs_dir=runs_dir)
    assert len(ds["arms"]) == 1
    out_html = tmp_path / "v61_dash.html"
    assert runner.main([
        "dashboard",
        "--versions", "v61",
        "--extra-run", str(runs_dir),
        "--out", str(out_html),
        "--no-frozen-fallback",
        "--no-evo-runs",
    ]) == 0
    assert out_html.is_file() and out_html.stat().st_size > 1000
