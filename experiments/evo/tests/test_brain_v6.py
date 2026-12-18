"""Comprehensive offline & CUDA unit tests for Celltype-V6 (`celltype_v6`, `pond_v6`, `ga_spatial_v6`)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import inspect
import json
import math
import pytest
import torch

from experiments.evo.brains import get_brain
from experiments.evo.brains import celltype_v6 as m6
from experiments.evo.brains import celltype_v6_kernel as k6
from experiments.evo.dashboard import interface as dash
from experiments.evo.ops import get_op, run_op
from experiments.evo.ops import ga_spatial_v6 as op6
from experiments.evo import runner
from experiments.evo.worlds import pond_v6 as w6


def _explicit_s_to_motor_bfs(dev_bufs: dict[str, object], b_idx: int) -> int | None:
    """Independent BFS over decoded `nb_pk >> 2` adjacency from S(0..16) to motor."""
    n_mid = int(dev_bufs["n_mid"])  # type: ignore[arg-type]
    n_tis = int(dev_bufs["n_tis"])  # type: ignore[arg-type]
    n_src = int(dev_bufs["n_src"])  # type: ignore[arg-type]
    nb_pk = dev_bufs["nb_pk"][b_idx].detach().cpu().tolist()  # type: ignore[index]

    adj: list[list[int]] = [[] for _ in range(n_src)]
    for dst_local in range(n_tis):
        dst_global = k6.V6_P_SENS + dst_local
        for pk in nb_pk[dst_local]:
            src_global = int(pk) & 0x1FFFF
            adj[src_global].append(dst_global)

    dist = [-1] * n_src
    q: deque[int] = deque()
    for s_idx in range(k6.V6_P_SENS):
        dist[s_idx] = 0
        q.append(s_idx)

    while q:
        cur = q.popleft()
        d_cur = dist[cur]
        for nxt in adj[cur]:
            if dist[nxt] == -1:
                dist[nxt] = d_cur + 1
                q.append(nxt)

    mot0 = dist[k6.V6_P_SENS + n_mid]
    mot1 = dist[k6.V6_P_SENS + n_mid + 1]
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
        # CUDA reduction order across [n_tis, 12] in w_mean can differ by 1 FP32 ULP (~6e-8) even when W is bit-exact
        ls_tol = max(tol, 1e-6 if lk == "w_mean" else 0.0)
        assert ldiff <= ls_tol, f"Mismatch on live_stats[{lk}]: max_diff={ldiff} > {ls_tol}"


# ---------------------------------------------------------------------------
# 1. 1,633D Dimensionless Decode, Physical Zero Anchors & LHS Initialization
# ---------------------------------------------------------------------------


def test_v6_1633d_spec_decode_anchors_and_lhs_init() -> None:
    sp = m6.V6_BRAIN_SPEC
    assert sp.brain_id == "celltype_v6"
    assert sp.genome_dim == 1633
    assert sp.world_kind == "pond"
    assert sp.n_sens_ports == 17
    assert sp.n_out_ports == 2
    assert sp.expects_external_r_env is False
    assert sp.supported_worlds == ("pond_v6",)
    assert sp.supports_bodies == ("fish",)
    assert sp.supports_canonicalize is False

    assert get_brain("celltype_v6").spec == sp
    assert get_brain("v6").brain_id == "celltype_v6"
    assert m6.BRAIN_ENTRY.spec == sp

    # Exact layout decomposition: port_dyn[0:5] + 4 * 407D == 1633
    assert k6.V6_PORT_DYN_DIM == 5
    assert k6.V6_REG_DIM == 407
    assert k6.V6_CELL_DIM == 55
    assert k6.V6_DYN_DIM == 10
    assert k6.V6_WIRE_DIM == 66
    assert k6.V6_PLAST_DIM == 100
    assert k6.V6_TYPE_DIM == 176
    assert k6.V6_CELL_DIM + 2 * k6.V6_TYPE_DIM == k6.V6_REG_DIM
    assert k6.V6_DYN_DIM + k6.V6_WIRE_DIM + k6.V6_PLAST_DIM == k6.V6_TYPE_DIM
    assert k6.V6_PORT_DYN_DIM + k6.V6_R * k6.V6_REG_DIM == k6.V6_DIM == 1633

    # Exact offset isolation check: perturbing [0:5] affects only port_dyn; perturbing each 407D block affects only that region
    base = torch.zeros((1, 1633), dtype=torch.float32)
    dec0 = k6.decode_v6_genomes(base)

    g_pd = base.clone()
    g_pd[:, :5] = 0.75
    dec_pd = k6.decode_v6_genomes(g_pd)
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
        dec_reg = k6.decode_v6_genomes(g_reg)
        for pk in dec0["port_dyn"]:
            assert torch.equal(dec_reg["port_dyn"][pk], dec0["port_dyn"][pk])
        for r in range(4):
            changed = not torch.equal(dec_reg["regions"][r]["b_type"], dec0["regions"][r]["b_type"])
            assert changed == (r == r_target), f"Offset leak between region {r_target} and {r}"

    # Three physical zero-point anchors at raw_g == 0
    pd0 = dec0["port_dyn"]
    assert float(pd0["g_theta_mot"].item()) == pytest.approx(k6.V6_ANCHOR_GTHETA, abs=1e-7)
    assert float(pd0["g_theta_glob"].item()) == pytest.approx(k6.V6_ANCHOR_GTHETA, abs=1e-7)
    assert float(pd0["theta_mot"].item()) == pytest.approx(math.exp(-1.0), abs=1e-6)
    assert float(pd0["theta_glob"].item()) == pytest.approx(math.exp(-1.0), abs=1e-6)
    assert float(pd0["lam_p_S"].item()) == pytest.approx(0.5, abs=1e-6)

    for r in range(4):
        reg0 = dec0["regions"][r]
        assert float(reg0["b_type_raw"].item()) == pytest.approx(0.0, abs=1e-7)
        assert float(reg0["b_type"].item()) == pytest.approx(k6.V6_ANCHOR_BTYPE, abs=1e-7)
        assert k6.V6_ANCHOR_BTYPE == -0.5
        for tk in range(2):
            td = reg0["types"][tk]
            assert float(td["g_theta_raw"].item()) == pytest.approx(0.0, abs=1e-7)
            assert float(td["g_theta"].item()) == pytest.approx(k6.V6_ANCHOR_GTHETA, abs=1e-7)
            assert float(td["b_i_raw"].max().item()) == pytest.approx(0.0, abs=1e-7)
            assert float(td["b_i"].min().item()) == pytest.approx(k6.V6_ANCHOR_BI, abs=1e-7)
            assert float(td["b_i"].max().item()) == pytest.approx(k6.V6_ANCHOR_BI, abs=1e-7)
            assert k6.V6_ANCHOR_BI == -3.0
            assert float(td["lam_p"].item()) == pytest.approx(0.5, abs=1e-6)
            assert float(td["sigma_w"].item()) == pytest.approx(1.0, abs=1e-6)

    # Unified [-1, 1]^1633 bounds & LHS initialization
    low, high = m6.make_v6_bounds("v6_fish_lif_4reg")
    assert low.shape == (1633,) and high.shape == (1633,)
    assert torch.all(low == -1.0) and torch.all(high == 1.0)

    zg = m6.make_v6_zero_degenerate_genome()
    assert zg.shape == (1633,) and torch.all(zg == 0.0)
    zg2 = m6.init_v6_genome("v6_fish_lif_4reg", zero_degenerate=True)
    assert torch.equal(zg2, zg)

    g_single = m6.init_v6_genome("v6_fish_lif_4reg", seed=17, init_mode="lhs")
    assert g_single.shape == (1633,) and float(g_single.min()) >= -1.0 and float(g_single.max()) <= 1.0

    n_pop = 32
    pop = m6.init_v6_population(n_pop, seed=11)
    assert pop.shape == (n_pop, 1633) and pop.dtype == torch.float32
    assert float(pop.min()) >= -1.0 and float(pop.max()) <= 1.0
    # Verify Latin Hypercube stratification per dimension across all 1633 dims
    bins = torch.clamp(((pop + 1.0) * 0.5 * n_pop).floor().to(torch.int64), 0, n_pop - 1)
    bins_sorted, _ = torch.sort(bins, dim=0)
    expected_bins = torch.arange(n_pop, dtype=torch.int64)[:, None].expand(n_pop, 1633)
    assert torch.equal(bins_sorted, expected_bins)


# ---------------------------------------------------------------------------
# 2. 4-Region Topology, Symmetry, Port Repair & >= 4-Hop Zero-Shortcut BFS
# ---------------------------------------------------------------------------


def test_v6_4region_topology_symmetry_port_repair_and_4hop_bfs() -> None:
    for n_mid, exp_tis, exp_reg, exp_int in (
        (384, 388, 96, 70),
        (768, 772, 192, 166),
        (1152, 1156, 288, 262),
    ):
        nm, n_per_reg, n_int, n_tis = k6.validate_v6_n_mid(n_mid)
        assert (nm, n_per_reg, n_int, n_tis) == (n_mid, exp_reg, exp_int, exp_tis)
        assert n_tis == n_mid + 4

    # Fixed coordinate symmetries across R0..R3
    fc0 = k6._build_region_fixed_coords(0, torch.device("cpu"))
    pos_s = fc0["pos_s"]
    assert pos_s.shape == (17, 3)
    assert bool(torch.allclose(pos_s[:, 0], torch.zeros(17)))
    s_yz = sorted((round(float(y), 5), round(float(z), 5)) for _, y, z in pos_s)
    s_yz_mirror = sorted((round(1.0 - float(y), 5), round(float(z), 5)) for _, y, z in pos_s)
    assert s_yz == s_yz_mirror, "R0 17 S ports must be symmetric about y=0.5"

    for r in range(4):
        fc = k6._build_region_fixed_coords(r, torch.device("cpu"))
        for key, exp_y in (("pos_in", 0.0), ("pos_proj", 1.0)):
            pts = fc[key]
            assert pts.shape == (24, 3)  # 3 partner regions x (4 x 2) = 24
            assert bool(torch.allclose(pts[:, 1], torch.full((24,), exp_y)))
            assert len({round(float(x), 5) for x in pts[:, 0].tolist()}) == 4
            assert len({round(float(z), 5) for z in pts[:, 2].tolist()}) == 6
            pts_t = sorted((round(float(x), 5), round(float(z), 5)) for x, _, z in pts)
            pts_z_sym = sorted((round(float(x), 5), round(1.0 - float(z), 5)) for x, _, z in pts)
            assert pts_t == pts_z_sym, f"Region {r} {key} must be z-layer symmetric"
        # pos_in and pos_proj must mirror across y=0 <-> y=1
        assert torch.allclose(fc["pos_in"][:, [0, 2]], fc["pos_proj"][:, [0, 2]])
        loc = fc["pos_loc"]
        assert loc.shape == (2, 3)
        assert float(loc[0, 0] + loc[1, 0]) == pytest.approx(1.0, abs=1e-6)

    fc3 = k6._build_region_fixed_coords(3, torch.device("cpu"))
    for key in ("pos_mot", "pos_glob"):
        pts = fc3[key]
        assert pts.shape == (2, 3)
        assert float(pts[0, 1] + pts[1, 1]) == pytest.approx(1.0, abs=1e-6)

    # Develop 8 random LHS genomes at N_mid=768 (CPU reference) and check all structural invariants
    pop = m6.init_v6_population(8, seed=21)
    dev = k6.develop_v6_batch(pop, birth_seeds=list(range(101, 109)), n_mid=768, use_cuda_dev=False)
    assert dev["n_tis"] == 772
    assert dev["n_int"] == 166
    assert dev["port_repair_cnt"] > 0
    assert dev["s_out_min"] >= 1
    assert dev["in_out_min"] >= 1
    assert dev["shortcut_cnt"] == 0

    # Only free internal nodes (166 per region) have non-zero birth xi and Exc/Inhib differentiation
    node_reg = dev["node_reg"]
    node_type = dev["node_type"]
    xi_sum_abs = 0.0
    for r in range(4):
        idx_r = torch.where(node_reg == r)[0]
        assert len(idx_r) == (192 if r < 3 else 196)
        free_nt = node_type[:, idx_r[:166]]
        port_nt = node_type[:, idx_r[166:]]
        assert bool(torch.all((free_nt == 0) | (free_nt == 1)))
        assert bool(torch.all(port_nt == 0)), f"Fixed ports in R{r} must stay strictly Exc (0)"
        n_tis_r = int(len(idx_r)) + k6.V6_N_INBUS
        _, xi_int, _ = k6._sample_region_birth_noise_cpu([101, 102], r, 166, n_tis_r)
        assert xi_int.shape == (2, 166)
        xi_sum_abs += float(xi_int.abs().sum().item())
    assert xi_sum_abs > 0.0
    assert int((node_type == 1).sum().item()) > 0

    # Verify explicit BFS on decoded nb_pk matches helper and strictly satisfies >= 4 hops (0 <4-hop shortcuts)
    reach = k6.compute_s_to_motor_reachability(dev)
    nb_pk = dev["nb_pk"]
    nb_is_bus = dev["nb_is_bus"]
    s_set = set(range(k6.V6_P_SENS))
    assert dev["n_src"] == k6.V6_P_SENS + dev["n_tis"]

    for bi in range(8):
        bfs_hops = _explicit_s_to_motor_bfs(dev, bi)
        expected_h = reach["min_hops_list"][bi]
        if bfs_hops is None:
            assert expected_h == 999
        else:
            assert bfs_hops == expected_h
            assert bfs_hops >= 4, f"Detected <4 hop shortcut on genome {bi}: hops={bfs_hops}"

        # No fixed output/port node (proj, loc, motor, glob) may connect directly from S, IN-bus, or itself
        for r in range(4):
            idx_r = torch.where(node_reg == r)[0]
            for dst_local in idx_r[166:].tolist():
                dst_global = k6.V6_P_SENS + dst_local
                assert not bool(nb_is_bus[bi, dst_local].any().item()), "Shortcut edge from IN-bus to fixed port node"
                srcs = (nb_pk[bi, dst_local] & 0x1FFFF).tolist()
                assert torch.equal(nb_pk[bi, dst_local] & 0x1FFFF, dev["nb_src"][bi, dst_local])
                assert dst_global not in srcs, "Self-loop detected on fixed port node"
                for sg in srcs:
                    assert sg not in s_set, "Shortcut edge from S to fixed port node"


# ---------------------------------------------------------------------------
# 3. PondWorld-V6-Clean Physics, 17 Sensory Ports & 9-Controller Gradient
# ---------------------------------------------------------------------------


def test_v6_world_physics_17ports_birth_safety_and_9controllers() -> None:
    report = w6.verify_v6_pond_baselines(device="cpu")
    assert report["passed"] is True
    assert report["eval_resamples_max"] == 0
    assert report["dev_resamples_max"] == 0
    assert report["val_dev_resamples_max"] == 0
    assert report["init_good_rot_overlap_any"] == 0.0
    assert report["min_good_rot_dist"] >= 0.56
    assert report["bloat_honest_frac"] == 1.0
    assert report["oracle_full_ov_tick_frac"] == 0.0
    assert report["oracle_full_ov_resp_frac"] == 0.0
    assert report["dual_perm_max_diff"] == 0.0

    jm = report["j_means"]
    expected_order = (
        "still",
        "blind_rand",
        "chase_any",
        "chase_good_nostop",
        "oracle_fixed_pol",
        "chase_dual_ign_rot_veto",
        "oracle_cap85",
        "chase_dual_avoid_rot_noveto",
        "oracle_full",
    )
    vals = [jm[name] for name in expected_order]
    assert all(a < b for a, b in zip(vals, vals[1:])), f"9-controller ranking broken: {jm}"

    # 128 arbitrary random seeds must all maintain d_opp >= 0.56 (0.0% hetero overlap at t=0)
    rand_seeds = list(range(90001, 90129))
    batch_rand, resamples_rand = w6.build_v6_pond_batch(
        rand_seeds, total_ticks=10, device="cpu", return_resample_counts=True
    )
    assert isinstance(resamples_rand, list) and len(resamples_rand) == 128
    assert min(resamples_rand) >= 0
    good_xy = torch.stack([batch_rand.init_cx[:, :4], batch_rand.init_cy[:, :4]], dim=-1)
    rot_xy = torch.stack([batch_rand.init_cx[:, 4:], batch_rand.init_cy[:, 4:]], dim=-1)
    d_opp = torch.linalg.norm(good_xy[:, :, None, :] - rot_xy[:, None, :, :], dim=-1)
    assert float(d_opp.min().item()) >= 2.0 * w6.V6_R_EAT - 1e-6

    # EVAL (5201..5220), DEV (1001..1004), VAL_DEV (10000..10019) must trigger 0 resamples
    for seeds_split in (w6.EVAL_WORLD_SEEDS, w6.DEV_WORLD_SEEDS, w6.VAL_DEV_SEEDS):
        _, rs = w6.build_v6_pond_batch(seeds_split, total_ticks=10, device="cpu", return_resample_counts=True)
        assert max(rs) == 0

    # 2-fin no-reverse, dark-room omit_sens, and bipolar +/- wall reaction force
    pb = w6.build_v6_pond_batch([5201, 5202, 5203, 5204], total_ticks=16, device="cpu")
    # Force zero initial heading (+x) and identity motor map; PondWorldV6Clean spawns at (0, 0)
    pb.init_theta.zero_()
    pb.inv_mot_perm[:] = torch.tensor([[0, 1]] * 4, dtype=torch.int32)
    world = w6.PondWorldV6Clean(pb)

    obs_raw = world.obs(omit_sens=False)
    obs_dark = world.obs(omit_sens=True)
    assert obs_raw.shape == (4, 17)
    assert obs_dark.shape == (4, 17)
    assert float(obs_dark.abs().max().item()) == 0.0
    assert float(obs_raw.max().item()) > 0.0

    # Case 0: both fins firing -> pure forward thrust, zero yaw, no reverse
    # Case 1/2: left vs right fin only -> symmetric forward + equal opposite yaw
    # Case 3: no fins -> stays still
    m_phys = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    world.step(m_phys)
    assert float(world.vx[0]) == pytest.approx(w6.V6_F_MAX, abs=1e-6)
    assert float(world.vy[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(world.om[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(world.vx[1]) > 0.0 and float(world.vx[2]) > 0.0
    assert float(world.om[1]) == pytest.approx(-w6.V6_TAU_MAX, abs=1e-6)
    assert float(world.om[2]) == pytest.approx(+w6.V6_TAU_MAX, abs=1e-6)
    assert float(world.vx[3]) == 0.0 and float(world.om[3]) == 0.0

    # Bipolar wall reaction force check near +x, -x, +y, -y walls
    world_w = w6.PondWorldV6Clean(pb)
    world_w.x[:] = torch.tensor([0.95, -0.95, 0.0, 0.0], dtype=torch.float32)
    world_w.y[:] = torch.tensor([0.0, 0.0, 0.95, -0.95], dtype=torch.float32)
    world_w.vx.zero_()
    world_w.vy.zero_()
    world_w.th.zero_()
    world_w.om.zero_()
    world_w.step(torch.zeros((4, 2), dtype=torch.float32))
    exp_f = w6.V6_K_WALL * (0.95 - w6.V6_WALL_MARGIN)
    assert float(world_w.vx[0]) == pytest.approx(-exp_f, abs=1e-6)
    assert float(world_w.vx[1]) == pytest.approx(+exp_f, abs=1e-6)
    assert float(world_w.vy[2]) == pytest.approx(-exp_f, abs=1e-6)
    assert float(world_w.vy[3]) == pytest.approx(+exp_f, abs=1e-6)
    assert float(world_w.x.abs().max()) <= 1.0 and float(world_w.y.abs().max()) <= 1.0


# ---------------------------------------------------------------------------
# 4. Pure LIF + 1-Gate GRU + NVRTC Zero-Spill CUDA & Multi-GPU Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v6_lif_gru_cuda_zero_spill_parity_ablations_dual_perm_and_multigpu() -> None:
    # A. 0 B spill across N_mid in {384, 768, 1152} & dev kernels
    probe = k6.probe_all_v6_kernels(n_mids=(384, 768, 1152), device="cuda")
    assert probe["passed"] is True
    assert probe["all_zero_spill"] is True
    assert probe["max_local_spill_bytes"] == 0
    for tag, info in probe["rollout_variants"].items():
        assert info["local_spill_bytes"] == 0, f"Spill in {tag}: {info}"

    dev_attrs = k6.get_v6_dev_wire_attrs("cuda")
    assert dev_attrs["local_spill_bytes"] == 0
    assert dev_attrs["wire_attrs"]["local_spill_bytes"] == 0
    assert dev_attrs["repair_attrs"]["local_spill_bytes"] == 0

    # B. Develop parity (PyTorch vs CUDA) + Rollout parity across N_mid={384, 768, 1152} & all ablations
    pop = m6.init_v6_population(4, seed=31)
    for n_mid in (384, 768, 1152):
        dev_cpu = k6.develop_v6_batch(pop, birth_seeds=[11, 12, 13, 14], n_mid=n_mid, device="cpu", use_cuda_dev=False)
        dev_gpu = k6.develop_v6_batch(pop, birth_seeds=[11, 12, 13, 14], n_mid=n_mid, device="cuda", use_cuda_dev=True)
        assert torch.equal(dev_cpu["nb_pk"], dev_gpu["nb_pk"].cpu())
        assert float((dev_cpu["W0"] - dev_gpu["W0"].cpu()).abs().max().item()) <= 1e-5
        assert float((dev_cpu["n_dyn4"] - dev_gpu["n_dyn4"].cpu()).abs().max().item()) <= 1e-5

        pb = w6.build_v6_pond_batch([5201, 5202, 5203, 5204], total_ticks=64, polarities=w6.balanced_polarities(4), device="cuda")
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
            return_final_state=True,
            return_live_stats=True,
        )
        out_th = k6.run_v6_rollout_torch(pb, **common_kw)
        out_cu = k6.run_v6_rollout_cuda(pb, **common_kw)
        assert float((out_th["J_life"] - out_cu["J_life"]).abs().max().item()) <= 1e-5
        assert float((out_th["final_state"]["W"] - out_cu["final_state"]["W"]).abs().max().item()) <= 1e-5
        assert float((out_th["rew_trace"] - out_cu["rew_trace"]).abs().max().item()) <= 1e-5

    # All 11 core ablations + omit_sens + zero_inter_bus + shuf_intero + lesion_25 at N_mid=384
    dev384 = k6.develop_v6_batch(pop, birth_seeds=[21, 22, 23, 24], n_mid=384, device="cuda", use_cuda_dev=True)
    pb_ab = w6.build_v6_pond_batch([5201, 5202, 5203, 5204], total_ticks=64, polarities=w6.balanced_polarities(4), device="cuda")
    shuf_rng = torch.Generator(device="cpu").manual_seed(99)
    shuf_ext = (torch.rand((4, 64, 4), generator=shuf_rng, dtype=torch.float32) * 0.4).to("cuda")
    shuf_perm = w6.build_v6_shuf_intero_perm(2026, 64, device="cuda")
    lesion_mask = torch.zeros((4, dev384["n_tis"]), dtype=torch.bool, device="cuda")
    for r in range(4):
        idx_r = torch.where(dev384["node_reg"].to("cuda") == r)[0][: dev384["n_int"]]
        lesion_mask[:, idx_r[::4]] = True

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
    # Also include euclid_topo develop branch
    dev_euc = k6.develop_v6_batch(pop, birth_seeds=[21, 22, 23, 24], n_mid=384, euclid_topo=True, device="cuda", use_cuda_dev=True)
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
        r_th = k6.run_v6_rollout_torch(pb_ab, **kw)
        r_cu = k6.run_v6_rollout_cuda(pb_ab, **kw)
        j_diff = float((r_th["J_life"] - r_cu["J_life"]).abs().max().item())
        w_diff = float((r_th["final_state"]["W"] - r_cu["final_state"]["W"]).abs().max().item())
        assert j_diff <= 1e-5, f"Ablation {name} J_life parity diff={j_diff}"
        assert w_diff <= 1e-5, f"Ablation {name} W parity diff={w_diff}"

    # C. Chunked continuation parity across ticks (60 + 60 = 120, and 590 + 25 across t=600 boundary)
    pb_620 = w6.build_v6_pond_batch([11, 22, 33, 44], total_ticks=620, polarities=w6.balanced_polarities(4), device="cuda")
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
    full_615 = k6.run_v6_rollout_cuda(pb_620, total_ticks=615, **chk_base)
    c_a = k6.run_v6_rollout_cuda(pb_620, total_ticks=590, **chk_base)
    c_b = k6.run_v6_rollout_cuda(pb_620, total_ticks=25, init_state=c_a["final_state"], **chk_base)
    assert float((full_615["J_life"] - c_b["J_life"]).abs().max().item()) <= 1e-6
    assert float((full_615["final_state"]["W"] - c_b["final_state"]["W"]).abs().max().item()) <= 1e-6
    assert float((full_615["final_state"]["u"] - c_b["final_state"]["u"]).abs().max().item()) <= 1e-6

    # D. Exact dual_perm_max_diff == 0.0 on BOTH PyTorch and CUDA (17 S x 2 motor simultaneous random perm)
    perm_rng = torch.Generator(device="cpu").manual_seed(707)
    tau_s = torch.randperm(k6.V6_P_SENS, generator=perm_rng)
    tau_m = torch.tensor([1, 0], dtype=torch.int64)
    dev_perm = k6.permute_v6_dev_bufs(dev384, tau_s, tau_m)
    pb_perm = w6.permute_v6_pond_ports(pb_ab, tau_s, tau_m)
    for fn_name, fn in (("torch", k6.run_v6_rollout_torch), ("cuda", k6.run_v6_rollout_cuda)):
        res_unperm = fn(
            pb_ab,
            nb_pk=dev384["nb_pk"],
            W_init=dev384["W0"],
            n_dyn4=dev384["n_dyn4"],
            rule_idx=dev384["rule_idx"],
            node_type=dev384["node_type"],
            plast_w=dev384["plast_w"],
            lam_p_S=dev384["lam_p_S"],
            n_mid=384,
            total_ticks=64,
            return_final_state=True,
            return_live_stats=True,
        )
        res_perm = fn(
            pb_perm,
            nb_pk=dev_perm["nb_pk"],
            W_init=dev_perm["W0"],
            n_dyn4=dev_perm["n_dyn4"],
            rule_idx=dev_perm["rule_idx"],
            node_type=dev_perm["node_type"],
            plast_w=dev_perm["plast_w"],
            lam_p_S=dev_perm["lam_p_S"],
            n_mid=384,
            total_ticks=64,
            return_final_state=True,
            return_live_stats=True,
        )
        tis_gather = torch.arange(dev384["n_tis"], dtype=torch.long, device="cuda")
        inv_tm = torch.argsort(tau_m).to("cuda")
        tis_gather[384 : 384 + k6.V6_N_MOT] = 384 + inv_tm
        assert float((res_unperm["J_life"] - res_perm["J_life"]).abs().max().item()) == 0.0, f"{fn_name} dual_perm failed"
        assert float((res_unperm["final_state"]["W"][:, tis_gather] - res_perm["final_state"]["W"]).abs().max().item()) == 0.0

    # E. omit_sens (dark room -> 0 motor spikes -> still), zero_inter_bus (R1..R3 == 0), gen=0 W300 0% zero collapse
    pop24 = m6.init_v6_population(24, seed=99)
    dev24 = k6.develop_v6_batch(pop24, birth_seeds=list(range(200, 224)), n_mid=384, device="cuda", use_cuda_dev=True)
    pb24 = w6.build_v6_pond_batch([5201 + (i % 4) for i in range(24)], total_ticks=300, device="cuda")

    base24 = k6.run_v6_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"],
        W_init=dev24["W0"],
        n_dyn4=dev24["n_dyn4"],
        rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"],
        plast_w=dev24["plast_w"],
        lam_p_S=dev24["lam_p_S"],
        n_mid=384,
        total_ticks=300,
        return_live_stats=True,
    )
    assert float(base24["live_stats"]["w_zero_frac"].max().item()) == 0.0

    dark24 = k6.run_v6_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"],
        W_init=dev24["W0"],
        n_dyn4=dev24["n_dyn4"],
        rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"],
        plast_w=dev24["plast_w"],
        lam_p_S=dev24["lam_p_S"],
        n_mid=384,
        total_ticks=300,
        omit_sens=True,
        return_live_stats=True,
    )
    assert float(dark24["live_stats"]["mot_fire_rate"].max().item()) == 0.0
    assert float(dark24["u_rot_sum"].abs().max().item()) == 0.0

    zbus = k6.run_v6_rollout_cuda(
        pb24,
        nb_pk=dev24["nb_pk"],
        W_init=dev24["W0"],
        n_dyn4=dev24["n_dyn4"],
        rule_idx=dev24["rule_idx"],
        node_type=dev24["node_type"],
        plast_w=dev24["plast_w"],
        lam_p_S=dev24["lam_p_S"],
        n_mid=384,
        total_ticks=120,
        zero_inter_bus=True,
        return_live_stats=True,
    )
    assert float(zbus["live_stats"]["reg_fire_rates"][:, 1:].abs().max().item()) == 0.0

    # F. Multi-GPU sharding bit-exact vs single-GPU (run_v6_rollout_multi_gpu & eval_candidates_v6)
    out_single = k6.run_v6_rollout_multi_gpu(
        dev384, pb_ab, eval_devices=["cuda:0"], n_mid=384, total_ticks=64, return_final_state=True, return_live_stats=True
    )
    out_multi = k6.run_v6_rollout_multi_gpu(
        dev384, pb_ab, eval_devices=["cuda:0", "cuda:0"], n_mid=384, total_ticks=64, return_final_state=True, return_live_stats=True
    )
    _assert_zero_diff_dicts(out_single, out_multi, tol=0.0)

    c_single = m6.eval_candidates_v6(
        pop[:4], world_seeds=[5201, 5202], birth_seeds=42, n_mid=384, total_ticks=64, eval_devices=["cuda:0"]
    )
    c_multi = m6.eval_candidates_v6(
        pop[:4], world_seeds=[5201, 5202], birth_seeds=42, n_mid=384, total_ticks=64, eval_devices=["cuda:0", "cuda:0"]
    )
    assert float((c_single - c_multi).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. ga_spatial_v6 & Runner / Presets / Dashboard E2E Smoke
# ---------------------------------------------------------------------------


def test_v6_ga_spatial_and_runner_presets_dashboard_e2e_smoke(tmp_path: Path) -> None:
    assert op6.resolve_v6_spatial_grid(384) == (6, 64)
    assert op6.resolve_v6_spatial_grid(192) == (4, 48)
    assert op6.GA_SPATIAL_V6_SPEC.supports_canonicalize is False
    assert op6.GA_SPATIAL_V6_SPEC.default_n_pop == 384

    # 1. Zero clones (k0_frac == 0.0) + dimensionless 1633D run_op
    dim_hi = 1633
    target_hi = torch.linspace(-0.5, 0.5, dim_hi)
    res_hi = run_op(
        "ga_spatial_v6",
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

    # 2. Strict fc > fp replacement: equal constant scores -> 0 replacements
    res_eq = run_op(
        "ga_spatial_v6",
        dim=8,
        eval_batch_fn=lambda x, _g: torch.zeros(x.shape[0], dtype=torch.float32, device=x.device),
        n_pop=12,
        n_gens=4,
        train_seed=23,
    )
    assert sum(int(r["replacements"]) for r in res_eq.tlog["gen_log"]) == 0

    # 3. Local 3x3 champion senescence exemption (tiny tau_life=0.01 keeps local champ immune while neighbors age out)
    res_champ = run_op(
        "ga_spatial_v6",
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
        train_seed=29,
    )
    assert res_champ.best_score == pytest.approx(100.0, abs=1e-6)
    assert int(res_champ.tlog["aging_deaths"]) > 0

    # 4. Bit-exact checkpoint resume & VAL_DEV finalist selection
    dim_sm = 8
    t_sm = torch.linspace(-0.6, 0.6, dim_sm)
    seen_val_cands: list[int] = []

    def _sphere_sm(x: torch.Tensor, _g: int) -> torch.Tensor:
        return -((x - t_sm.to(x.device)) ** 2).sum(dim=-1)

    def _final_eval(cands: torch.Tensor) -> torch.Tensor:
        seen_val_cands.append(int(cands.shape[0]))
        return -((cands - t_sm.to(cands.device)) ** 2).sum(dim=-1)

    res_full = run_op(
        "ga_spatial_v6",
        dim=dim_sm,
        eval_batch_fn=_sphere_sm,
        final_eval_fn=_final_eval,
        n_pop=12,
        n_gens=4,
        train_seed=37,
    )
    assert 1 <= seen_val_cands[-1] <= op6.V6_FINAL_MAX_CANDS

    ckpt_r = tmp_path / "ga_v6_resume.pt"
    run_op(
        "ga_spatial_v6",
        dim=dim_sm,
        eval_batch_fn=_sphere_sm,
        final_eval_fn=_final_eval,
        n_pop=12,
        n_gens=2,
        train_seed=37,
        state_out=ckpt_r,
    )
    res_resumed = run_op(
        "ga_spatial_v6",
        dim=dim_sm,
        eval_batch_fn=_sphere_sm,
        final_eval_fn=_final_eval,
        n_pop=12,
        n_gens=4,
        train_seed=37,
        resume_from=ckpt_r,
        state_out=ckpt_r,
        resume=True,
    )
    assert torch.equal(res_full.best_genome, res_resumed.best_genome)
    assert torch.equal(res_full.final_pop, res_resumed.final_pop)
    assert torch.equal(res_full.final_scores, res_resumed.final_scores)

    # 5. Direct module E2E fast smoke: train_v6_arm -> evaluate_v6_full -> run_v6_extra_exams
    ms_dir = tmp_path / "direct_ms"
    best_g, meta = m6.train_v6_arm(
        arm="v6_fish_lif_4reg",
        train_seed=0,
        n_pop=12,
        evo_gens=2,
        n_dev=2,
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
    ev_full = m6.evaluate_v6_full(best_g, eval_reps=1, abl_reps=1, n_mid=384, total_ticks=120)
    assert set(ev_full["ablations"].keys()) == set(m6.V6_ABLATION_KEYS)
    assert "omit_sens" in ev_full["stage0_diagnostics"]
    assert "zero_inter_bus" in ev_full["stage0_diagnostics"]
    ex_full = m6.run_v6_extra_exams(
        best_g, eval_reps=1, n_mid=384, total_ticks=120, long_ticks=240, scale_mids=(384, 768)
    )
    for ek in ("brain_scaling", "extended_life", "lesion_25"):
        assert ek in ex_full

    # 6. CLI/API E2E: inspect, preflight --validate-only, pack_bundle, train/eval/extra/summary, dashboard
    assert runner.main(["inspect", "--preset", "v6"]) == 0
    assert runner.main(["preflight", "--preset", "v6", "--validate-only"]) == 0

    pack_res = runner.pack_bundle(out_dir=tmp_path / "pack", preset_id="v6")
    assert pack_res["passed"] is True
    assert Path(pack_res["tar_path"]).is_file()
    assert pack_res["grid_shape"] == [6, 64]

    runs_dir = tmp_path / "v6_runs"
    assert runner.main([
        "train",
        "--preset", "v6",
        "--out-dir", str(runs_dir),
        "--arms", "v6_fish_lif_4reg",
        "--seeds", "0",
        "--n-pop", "12",
        "--evo-gens", "2",
        "--n-dev", "2",
        "--n-mid", "384",
        "--total-ticks", "120",
        "--eval-milestones", "2",
    ]) == 0
    assert runner.main([
        "eval",
        "--preset", "v6",
        "--out-dir", str(runs_dir),
        "--arms", "v6_fish_lif_4reg",
        "--seeds", "0",
        "--eval-reps", "1",
        "--abl-reps", "1",
        "--n-mid", "384",
        "--total-ticks", "120",
    ]) == 0
    assert runner.main([
        "extra",
        "--preset", "v6",
        "--out-dir", str(runs_dir),
        "--arms", "v6_fish_lif_4reg",
        "--seeds", "0",
        "--eval-reps", "1",
        "--n-mid", "384",
        "--total-ticks", "120",
        "--long-ticks", "240",
        "--scale-mids", "384,768",
    ]) == 0
    assert runner.main(["summary", "--preset", "v6", "--out-dir", str(runs_dir)]) == 0
    assert (runs_dir / "summary" / "v6_summary.json").is_file()
    assert (runs_dir / "summary" / "v6_summary.md").is_file()

    # Dashboard catalog, adapter runtime ops, dataset loading, and HTML export
    cats = dash.load_spec_catalogs()
    assert cats["brains"]["celltype_v6"]["genome_dim"] == 1633
    assert cats["brains"]["celltype_v6"]["n_sens_ports"] == 17
    assert cats["brains"]["celltype_v6"]["n_out_ports"] == 2
    assert cats["brains"]["celltype_v6"]["supports_canonicalize"] is False
    assert cats["ops"]["ga_spatial_v6"]["supports_canonicalize"] is False
    assert cats["worlds"]["pond_v6"]["n_sens_ports"] == 17
    assert cats["worlds"]["pond_v6"]["n_out_ports"] == 2
    assert "17" in cats["worlds"]["pond_v6"]["port_contract"]
    assert "2" in cats["worlds"]["pond_v6"]["port_contract"]

    g_dash = dash.init_genome("v6_fish_lif_4reg")
    assert g_dash.shape == (1633,)
    g_degen = dash.make_zero_degenerate_genome("v6_fish_lif_4reg", g_dash)
    assert g_degen.shape == (1633,)
    dec_dash = dash.decode_genome("v6_fish_lif_4reg", g_dash)
    assert "port_dyn" in dec_dash and "regions" in dec_dash
    dev_dash = dash.develop_batch("v6_fish_lif_4reg", g_dash.unsqueeze(0), birth_seeds=[1001], n_mid=384)
    assert dev_dash["n_tis"] == 388

    ds = dash.load_version_dataset("v6", runs_dir=runs_dir)
    assert len(ds["arms"]) == 1
    out_html = tmp_path / "v6_dash.html"
    assert runner.main([
        "dashboard",
        "--versions", "v6",
        "--extra-run", str(runs_dir),
        "--out", str(out_html),
        "--no-frozen-fallback",
        "--no-evo-runs",
    ]) == 0
    assert out_html.is_file() and out_html.stat().st_size > 1000
