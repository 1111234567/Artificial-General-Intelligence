"""Offline CPU unit tests for Celltype Graph V0 (`experiments.evo.brains.celltype_v0`) 425D 5-celltype genome, dynamics, ablations, scaling, and preset/runner pack helpers."""

from __future__ import annotations

import math
from typing import Any

import torch

from experiments.evo import io_utils, presets, runner
from experiments.evo.brains import celltype_v0 as v10b
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga


def _unpack_nb_pk(nb_pk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    src_type = (nb_pk >> 12) & 0xF
    src_idx = nb_pk & 0xFFF
    return src_type, src_idx


def _graph_invariants(nb_pk_one: torch.Tensor, *, n_mid: int, a_ports: int) -> dict[str, int]:
    """Compute exact incoming-graph invariants for a single developed individual `nb_pk[N_tis, K_IN]`."""
    n_tis = int(nb_pk_one.shape[0])
    assert n_tis == n_mid + a_ports
    _, src_idx = _unpack_nb_pk(nb_pk_one)

    # S->M shortcuts: motor rows [n_mid : n_tis] receiving from sensory [0 : P_DIM]
    motor_src = src_idx[n_mid:n_tis]
    s_to_m_shortcuts = int((motor_src < v10b.P_DIM).sum().item())

    # Self loops: tissue node j has source id P_DIM + j
    self_ids = torch.arange(v10b.P_DIM, v10b.P_DIM + n_tis, dtype=src_idx.dtype, device=src_idx.device)[:, None]
    self_loops = int((src_idx == self_ids).sum().item())

    # Sensory out-degree into I (and total)
    mid_src = src_idx[:n_mid]
    s_out_counts = torch.bincount(mid_src[mid_src < v10b.P_DIM].reshape(-1).to(torch.long), minlength=v10b.P_DIM)
    s_out_min = int(s_out_counts.min().item())

    # M->I efference copy edges
    m_to_i_edges = int((mid_src >= (v10b.P_DIM + n_mid)).sum().item())
    return {
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "self_loops": self_loops,
        "s_out_min": s_out_min,
        "m_to_i_edges": m_to_i_edges,
    }


def _make_rich_5type_genomes(n: int = 2, seed: int = 20261212) -> torch.Tensor:
    """Build non-chaotic 425D genomes with active 3D wiring, ~45% Drive backbone, and all 5 cell types >= 8%."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    lo, hi = v10b.make_wide_v10b_bounds()
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    g_base = v10b.init_v10b_genome()
    gs = g_base[None, :].repeat(n, 1)
    # Non-chaotic edge-of-chaos physical parameters so pulse reaches M cleanly with zero FP32 Lyapunov blowup
    gs[:, 0] = math.log(8.0)       # d_ticks = 8
    gs[:, 1] = math.log(1.25)      # sigma_w0 = 1.25
    gs[:, 2] = math.log(1.15)      # a_act = 1.15
    gs[:, 3] = 0.6                 # lam_u ~= 0.65
    gs[:, 4] = math.log(0.15)      # eta_w = 0.15
    gs[:, 9] = 1.0                 # beta_glob = 1.0
    gs[:, v10b.OFF_NUC : v10b.OFF_CELL] = g_base[v10b.OFF_NUC : v10b.OFF_CELL]
    for k in range(v10b.N_NUCLEI):
        off = v10b.OFF_NUC + k * v10b.NUC_DIM
        gs[:, off + 5 : off + 11] = gs[:, 1:7] + 0.08 * torch.randn((n, 6), generator=rng)
    gs[:, v10b.OFF_WIRE :] = g_lhs[:, v10b.OFF_WIRE :] * 0.5
    gs[:, v10b.OFF_WNODE : v10b.OFF_WTYPE] = g_lhs[:, v10b.OFF_WNODE : v10b.OFF_WTYPE] * 0.2

    # Construct g_cell so z_cell[:, 0..2] is zero-centered across all octants via xi and symmetric nuclei differences
    cell_w1 = torch.zeros((n, 6, 6), dtype=torch.float32)
    cell_w1[:, 0, 5] = 1.8
    cell_w1[:, 1, 1] = 3.0
    cell_w1[:, 1, 4] = -3.0
    cell_w1[:, 2, 2] = 3.0
    cell_w1[:, 2, 3] = -3.0
    cell_w1[:, 3, 5] = -1.8
    cell_w1[:, 4, 1] = 2.0
    cell_w1[:, 4, 3] = -2.0
    cell_w1[:, 5, 2] = 2.0
    cell_w1[:, 5, 4] = -2.0
    cell_b1 = torch.zeros((n, 6), dtype=torch.float32)
    cell_w2 = torch.zeros((n, 3, 6), dtype=torch.float32)
    cell_w2[:, 0, 0] = 1.5
    cell_w2[:, 0, 1] = 1.0
    cell_w2[:, 1, 2] = 1.5
    cell_w2[:, 1, 4] = 1.0
    cell_w2[:, 2, 3] = 1.2
    cell_w2[:, 2, 5] = 1.2
    cell_b2 = torch.zeros((n, 3), dtype=torch.float32)

    p = v10b.OFF_CELL
    gs[:, p : p + 36] = cell_w1.reshape(n, 36)
    gs[:, p + 36 : p + 42] = cell_b1
    gs[:, p + 42 : p + 60] = cell_w2.reshape(n, 18)
    gs[:, p + 60 : p + 63] = cell_b2

    # Balanced 5-type readout head: ~50% Drive backbone + ~10-15% each of Mul, Gate, Inhib, Mod
    w_t = torch.tensor(
        [
            [ 0.0,  0.0,  0.0],   # Drive (broad center backbone)
            [ 2.2,  0.0,  0.0],   # Mul
            [-2.2,  0.0,  0.0],   # Gate
            [ 0.0,  2.8,  0.0],   # Inhib
            [ 0.0, -2.8,  0.0],   # Mod
        ],
        dtype=torch.float32,
    )
    b_t = torch.tensor([2.05, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    gs[:, v10b.OFF_WTYPE : v10b.OFF_WTYPE + 15] = w_t.reshape(1, 15).expand(n, 15)
    gs[:, v10b.OFF_WTYPE + 15 : v10b.OFF_WIRE] = b_t[None, :].expand(n, 5)
    return v10b.canonicalize_nuclei_by_x(gs)


def test_v10b_425d_schema_arms_and_decode_invariants() -> None:
    assert v10b.P_DIM == 16
    assert v10b.K_IN == 12
    assert v10b.K_CAND == 32
    assert v10b.N_NUCLEI == 4
    assert v10b.NUC_DIM == 11
    assert v10b.N_ZONES == 5
    assert v10b.Z_CELL_DIM == 3
    assert v10b.CELL_IN_DIM == 6
    assert v10b.CELL_HID_DIM == 6
    assert v10b.CELL_MLP_DIM == 63
    assert v10b.W_NODE_DIM == 18
    assert v10b.W_TYPE_DIM == 20
    assert v10b.N_BRANCHES == 4
    assert v10b.WIRE_IN_DIM == 10
    assert v10b.WIRE_HID_DIM == 5
    assert v10b.WIRE_OUT_DIM == 2
    assert v10b.WIRE_BR_DIM == 67

    assert v10b.OFF_BASE == 0
    assert v10b.OFF_NUC == 12
    assert v10b.OFF_CELL == 56
    assert v10b.OFF_WNODE == 119
    assert v10b.OFF_WTYPE == 137
    assert v10b.OFF_WIRE == 157
    assert v10b.V10B_DIM == 425
    assert v10b.MAX_D_TICKS == 48

    assert v10b.TYPE_DRIVE == 0
    assert v10b.TYPE_MUL == 1
    assert v10b.TYPE_GATE == 2
    assert v10b.TYPE_INHIB == 3
    assert v10b.TYPE_MOD == 4
    assert v10b.N_CELL_TYPES == 5
    assert v10b.READOUT_MAP == {"ro4_direct": 0, "ro2_sign": 1, "ro4_wta": 2}

    assert v10b.V10B_BLOCKS == (
        slice(0, 12),
        slice(12, 56),
        slice(56, 157),
        slice(157, 224),
        slice(224, 291),
        slice(291, 358),
        slice(358, 425),
    )
    assert v10b.V10B_WHOLE_BLOCKS == (2, 3, 4, 5, 6)
    covered: list[int] = []
    for sl in v10b.V10B_BLOCKS:
        covered.extend(range(*sl.indices(v10b.V10B_DIM)))
    assert covered == list(range(v10b.V10B_DIM))

    expected_arms = {
        "a1_drive_ro4": ("ro4_direct", "typed", (0,)),
        "a2_5type_ro4": ("ro4_direct", "typed", (0, 1, 2, 3, 4)),
        "a3_drive_ro2": ("ro2_sign", "typed", (0,)),
        "a4_5type_ro2": ("ro2_sign", "typed", (0, 1, 2, 3, 4)),
        "a5_drive_wta": ("ro4_wta", "typed", (0,)),
        "a6_5type_wta": ("ro4_wta", "typed", (0, 1, 2, 3, 4)),
        "b1_inhib_ro4": ("ro4_direct", "typed", (0, 3)),
        "b2_gate_ro4": ("ro4_direct", "typed", (0, 2)),
        "b3_mul_ro4": ("ro4_direct", "typed", (0, 1)),
        "b4_mod_ro4": ("ro4_direct", "typed", (0, 4)),
        "c1_5type_ro4_perm": ("ro4_direct", "full_perm", (0, 1, 2, 3, 4)),
        "c2_5type_wta_perm": ("ro4_wta", "full_perm", (0, 1, 2, 3, 4)),
    }
    for arm_name, (exp_ro, exp_pm, exp_types) in expected_arms.items():
        assert arm_name in v10b.ARM_SPECS
        _, ro, pm, allowed = v10b.parse_v10b_arm(arm_name)
        assert ro == exp_ro, arm_name
        assert pm == exp_pm, arm_name
        assert tuple(allowed) == exp_types, arm_name

    lo, hi = v10b.make_wide_v10b_bounds()
    assert lo.shape == (425,) and hi.shape == (425,)
    assert bool((hi > lo).all().item())

    g_init = v10b.init_v10b_genome()
    assert g_init.shape == (425,)
    assert bool(torch.isfinite(g_init).all().item())

    rng = torch.Generator(device="cpu").manual_seed(101)
    xs = v9_ga.sample_wide_lhs(5, lo, hi, rng=rng)
    dec = v10b.decode_v10b_genome(xs)
    assert bool(((dec["d_ticks"] >= 1) & (dec["d_ticks"] <= v10b.MAX_D_TICKS)).all().item())
    assert bool(((dec["lam_r"] > 0.0) & (dec["lam_r"] < 1.0)).all().item())
    assert bool((dec["kappa_delta"] > 0.0).all().item())
    assert bool((dec["gamma_d"] > 0.0).all().item())
    assert bool((dec["temp_wta"] > 0.0).all().item())
    for k, v in dec.items():
        if isinstance(v, torch.Tensor):
            assert bool(torch.isfinite(v).all().item()), k


def test_v10b_canonicalize_nuclei_by_x_zero_drift() -> None:
    dev = torch.device("cpu")
    rng = torch.Generator(device="cpu").manual_seed(777)
    lo, hi = v10b.make_wide_v10b_bounds()
    g0 = v10b.canonicalize_nuclei_by_x(v9_ga.sample_wide_lhs(1, lo, hi, rng=rng)[0])

    # Permute 4 nuclei (each 11D) AND columns 1..4 of W1_cell (6x6)
    perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    g_perm = g0.clone()
    g_perm[v10b.OFF_NUC : v10b.OFF_CELL] = (
        g_perm[v10b.OFF_NUC : v10b.OFF_CELL].view(v10b.N_NUCLEI, v10b.NUC_DIM)[perm].reshape(-1)
    )
    w1 = g_perm[v10b.OFF_CELL : v10b.OFF_CELL + 36].view(6, 6).clone()
    w1[:, 1:5] = w1[:, 1:5][:, perm]
    g_perm[v10b.OFF_CELL : v10b.OFF_CELL + 36] = w1.reshape(-1)

    g_rec = v10b.canonicalize_nuclei_by_x(g_perm)
    assert float((g0 - g_rec).abs().max().item()) == 0.0

    dev0 = v10b.develop_v10b_batch(g0[None, :], birth_seeds=[55], n_mid=192, readout="ro4_direct", device=dev)
    dev1 = v10b.develop_v10b_batch(g_perm[None, :], birth_seeds=[55], n_mid=192, readout="ro4_direct", device=dev)
    assert int((dev0["nb_pk"] != dev1["nb_pk"]).sum().item()) == 0
    assert int((dev0["cell_type_src"] != dev1["cell_type_src"]).sum().item()) == 0
    assert float((dev0["W0"] - dev1["W0"]).abs().max().item()) == 0.0
    assert float((dev0["W_mod_in"] - dev1["W_mod_in"]).abs().max().item()) == 0.0


def test_v10b_zero_degenerate_euclid_pure_drive() -> None:
    dev = torch.device("cpu")
    g_deg = v10b.make_v10b_zero_degenerate_genome()
    assert g_deg.shape == (425,)

    d_full = v10b.develop_v10b_batch(
        g_deg[None, :], birth_seeds=[123], n_mid=192, readout="ro4_direct",
        allowed_types=(0, 1, 2, 3, 4), euclid_topo=False, device=dev,
    )
    d_euc = v10b.develop_v10b_batch(
        g_deg[None, :], birth_seeds=[123], n_mid=192, readout="ro4_direct",
        allowed_types=(0,), euclid_topo=True, device=dev,
    )
    # 100% pure Drive cell type
    assert int((d_full["cell_type_src"] != v10b.TYPE_DRIVE).sum().item()) == 0
    # Zero Mod weights
    assert float(d_full["W_mod_in"].abs().max().item()) == 0.0
    # Exact Euclidean K_IN=12 topology & identical birth weights
    assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0


def test_v10b_graph_invariants_shortcuts_s_out_min_inhib_and_mod() -> None:
    dev = torch.device("cpu")
    gs = _make_rich_5type_genomes(n=2, seed=31415)

    for readout, exp_ap in (("ro4_direct", 4), ("ro2_sign", 2)):
        d = v10b.develop_v10b_batch(
            gs, birth_seeds=[11, 12], n_mid=192, readout=readout,
            allowed_types=(0, 1, 2, 3, 4), euclid_topo=False, device=dev,
        )
        d_euc = v10b.develop_v10b_batch(
            gs, birth_seeds=[11, 12], n_mid=192, readout=readout,
            allowed_types=(0, 1, 2, 3, 4), euclid_topo=True, device=dev,
        )
        n_tis = 192 + exp_ap
        assert d["nb_pk"].shape == (2, n_tis, v10b.K_IN)
        assert d["W0"].shape == (2, n_tis, v10b.K_IN)
        assert d["W_mod_in"].shape == (2, 192, 4)

        for b in range(2):
            inv = _graph_invariants(d["nb_pk"][b], n_mid=192, a_ports=exp_ap)
            assert inv["s_to_m_shortcuts"] == 0
            assert inv["self_loops"] == 0
            assert inv["s_out_min"] >= 1

            # S and M must be strictly TYPE_DRIVE
            cts = d["cell_type_src"][b]
            assert int((cts[: v10b.P_DIM] != v10b.TYPE_DRIVE).sum().item()) == 0
            assert int((cts[v10b.P_DIM + 192 :] != v10b.TYPE_DRIVE).sum().item()) == 0

            # nb_pk type bits match cell_type_src
            src_type, src_idx = _unpack_nb_pk(d["nb_pk"][b])
            expected_type = cts[src_idx.to(torch.long)]
            assert int((src_type != expected_type).sum().item()) == 0

            # Inhib edges must be non-negative
            inh_mask = src_type == v10b.TYPE_INHIB
            if bool(inh_mask.any().item()):
                assert float(d["W0"][b][inh_mask].min().item()) >= 0.0

            # Non-Mod nodes must have W_mod_in == 0
            mid_types = cts[v10b.P_DIM : v10b.P_DIM + 192]
            non_mod = mid_types != v10b.TYPE_MOD
            assert float(d["W_mod_in"][b][non_mod].abs().max().item()) == 0.0
            if exp_ap == 2:
                assert float(d["W_mod_in"][b, :, 2:].abs().max().item()) == 0.0

        # Non-zero f_wire should alter topology relative to pure Euclidean
        assert int((d["nb_pk"] != d_euc["nb_pk"]).sum().item()) > 0


def test_v10b_typed_vs_full_perm_ports_and_no_plast_25pct() -> None:
    dev = torch.device("cpu")
    seeds = [5101, 5102, 5103, 5104, 5105, 5106]

    st_typed = v10b.build_v10b_stream("ep3_a4", seeds, split="dev", era_len=60, port_mode="typed", device=dev)
    st_perm = v10b.build_v10b_stream("ep3_a4", seeds, split="dev", era_len=60, port_mode="full_perm", device=dev)

    # Check typed port zoning: CTX pulses strictly in 10..15, main cues strictly in 0..9
    ctx_mask = st_typed.phase_unit == v9_ga.PHASE_CTX  # (T, B)
    assert bool(ctx_mask.any().item())
    ctx_obs = st_typed.obs_unit[ctx_mask]  # (N_ctx, 16)
    # Signal channels have magnitude ~1.0 while background noise has std 0.02
    assert float(ctx_obs[:, 10:16].abs().max().item()) > 0.5
    assert float(ctx_obs[:, 0:10].abs().max().item()) < 0.35

    non_ctx_obs = st_typed.obs_unit[~ctx_mask]
    assert float(non_ctx_obs[:, 0:10].abs().max().item()) > 0.5
    assert float(non_ctx_obs[:, 10:16].abs().max().item()) < 0.35

    # In full_perm, high-amplitude CTX pulses appear in both 0..9 and 10..15 across seeds
    ctx_perm_obs = st_perm.obs_unit[st_perm.phase_unit == v9_ga.PHASE_CTX]
    assert float(ctx_perm_obs[:, 0:10].abs().max().item()) > 0.5
    assert float(ctx_perm_obs[:, 10:16].abs().max().item()) > 0.5

    # Mirror streams build cleanly in typed mode
    for w_name in ("mirror_a4", "mirror_b4"):
        st_m = v10b.build_v10b_stream(w_name, [5101, 5102], split="dev", era_len=60, port_mode="typed", device=dev)
        assert st_m.obs_unit.shape[-1] == v10b.P_DIM
        assert bool(torch.isfinite(st_m.obs_unit).all().item())

    # No-plasticity chance level (~25%): fixed random/init agent on typed ep3_a4 across 16 seeds
    g_deg = v10b.make_v10b_zero_degenerate_genome()
    g_deg[0] = math.log(2.0)
    eval_seeds = [5101 + i for i in range(16)]
    st_np = v10b.build_v10b_stream("ep3_a4", eval_seeds, split="dev", era_len=120, port_mode="typed", device=dev)
    gs_np = g_deg[None, :].expand(len(eval_seeds), -1).contiguous()
    dev_np = v10b.develop_v10b_batch(
        gs_np, birth_seeds=[900 + i for i in range(len(eval_seeds))], n_mid=192, readout="ro4_direct", device=dev
    )
    out_np = v10b.run_v10b_rollout(
        dev_np, st_np, plastic=False, record_traces=True, backend="torch",
    )
    acc_np = float(out_np["rec_ht"].sum().item()) / max(1.0, float(out_np["rec_cm"].sum().item()))
    assert 0.15 <= acc_np <= 0.35, f"Expected chance-level ~0.25 with plastic=False, got {acc_np}"


def test_v10b_dark_room_omit_sensory_exact_zero() -> None:
    dev = torch.device("cpu")
    gs = _make_rich_5type_genomes(n=2, seed=404)
    st = v10b.build_v10b_stream("ep3_a4", [5101, 5102], split="dev", era_len=30, port_mode="typed", device=dev)

    for readout in ("ro4_direct", "ro2_sign", "ro4_wta"):
        d = v10b.develop_v10b_batch(
            gs, birth_seeds=[41, 42], n_mid=192, readout=readout, allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        w0_ref = d["W0"].clone()
        out = v10b.run_v10b_rollout(
            d, st, plastic=True, omit_sensory=True, record_traces=True, return_state=True, backend="torch",
        )
        assert int(out["rec_ht"].sum().item()) == 0, readout
        assert float(out["dead_cnt"].sum().item()) == float(out["rec_cm"].sum().item()), readout
        assert float(out["u"].abs().max().item()) == 0.0, readout
        assert float(out["h"].abs().max().item()) == 0.0, readout
        assert float((out["W"] - w0_ref).abs().max().item()) == 0.0, readout


def test_v10b_tax_neg005_exact_translation_invariance() -> None:
    dev = torch.device("cpu")
    gs = _make_rich_5type_genomes(n=2, seed=505)
    st_base = v10b.build_v10b_stream("ep3_a4", [5101, 5102], split="dev", era_len=30, port_mode="typed", device=dev)
    st_tax = v10b.build_v10b_stream(
        "ep3_a4", [5101, 5102], split="dev", era_len=30, port_mode="typed",
        reward_offset=-0.05, device=dev,
    )

    for readout in ("ro4_direct", "ro2_sign", "ro4_wta"):
        d1 = v10b.develop_v10b_batch(
            gs, birth_seeds=[61, 62], n_mid=192, readout=readout, allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        d2 = v10b.develop_v10b_batch(
            gs, birth_seeds=[61, 62], n_mid=192, readout=readout, allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        out1 = v10b.run_v10b_rollout(
            d1, st_base, plastic=True, gumbel_seed=12345, record_traces=True, return_state=True, backend="torch"
        )
        out2 = v10b.run_v10b_rollout(
            d2, st_tax, plastic=True, gumbel_seed=12345, record_traces=True, return_state=True, backend="torch"
        )
        assert int((out1["rec_ht"] ^ out2["rec_ht"]).sum().item()) == 0, readout
        assert float((out1["u"] - out2["u"]).abs().max().item()) < 1e-5, readout
        assert float((out1["W"] - out2["W"]).abs().max().item()) < 1e-5, readout

    # Regression check: evaluate_v10b_full with abl_reps < eval_reps must keep exact paired tax_neg005 == 0.0
    ev = v10b.evaluate_v10b_full(
        genome=gs[0],
        arm="a2_5type_ro4",
        eval_seeds=[1001, 1002],
        eval_reps=2,
        abl_reps=1,
        n_mid=64,
        era_short=30,
        era_long=30,
        device=dev,
        backend="torch",
    )
    assert float(ev["ablations_2400"]["tax_neg005"]["max_world_abs_diff"]) == 0.0
    assert float(ev["ablations_2400"]["tax_neg005"]["delta"]) == 0.0


def test_v10b_pure_fp32_dual_perm_equivariance() -> None:
    v10b.enforce_pure_fp32()
    dev = torch.device("cpu")
    rng = torch.Generator(device="cpu").manual_seed(606)
    gs = _make_rich_5type_genomes(n=2, seed=606)
    k_run = 36
    st = v10b.build_v10b_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="full_perm", device=dev)

    for readout in ("ro4_direct", "ro2_sign", "ro4_wta"):
        _, ro_mode, ap_len = v10b.normalize_readout(readout)
        pp = torch.randperm(v10b.P_DIM, generator=rng)
        ap = torch.tensor([1, 0], dtype=torch.long) if ap_len == 2 else torch.tensor([2, 0, 3, 1], dtype=torch.long)

        db_a = v10b.develop_v10b_batch(
            gs, birth_seeds=[71, 72], n_mid=192, readout=readout, allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        db_b, _ = v10b.permute_v10b_state_and_params(db_a, port_perm=pp, action_perm=ap)
        st_b = v10b.V10BStream(
            **{
                **st.__dict__,
                "obs_unit": st.obs_unit[:, :, pp].contiguous(),
                "target_unit": v10b.map_v10b_target(st.target_unit, ap, ro_mode).contiguous(),
            }
        )
        g_u_a = None
        g_u_b = None
        if ro_mode == 2:
            b_v = torch.arange(2, dtype=torch.int64)
            k_v = torch.arange(k_run, dtype=torch.int64)
            m_v = torch.arange(4, dtype=torch.int64)
            g_u_a = v10b.pcg_u01_torch(20261212, b_v[None, :, None], k_v[:, None, None], m_v[None, None, :]).contiguous()
            g_u_b = g_u_a[:, :, ap].contiguous()

        out_a = v10b.run_v10b_rollout(
            db_a, st, k_end=k_run, plastic=True, gumbel_u=g_u_a, record_traces=True, return_state=True, backend="torch"
        )
        out_b = v10b.run_v10b_rollout(
            db_b, st_b, k_end=k_run, plastic=True, gumbel_u=g_u_b, record_traces=True, return_state=True, backend="torch"
        )
        mid_ar = torch.arange(192, dtype=torch.long)
        tis_p = torch.cat([mid_ar, 192 + ap], dim=0)
        assert int((out_a["rec_ht"] ^ out_b["rec_ht"]).sum().item()) == 0, readout
        assert float((out_a["h"][:, tis_p] - out_b["h"]).abs().max().item()) == 0.0, readout
        assert float((out_a["W"][:, tis_p, :] - out_b["W"]).abs().max().item()) == 0.0, readout


def test_v10b_three_readouts_and_all_ablations() -> None:
    dev = torch.device("cpu")
    gs = _make_rich_5type_genomes(n=2, seed=808)
    # Increase learning rate slightly so plasticity effects are unmistakably visible in 36 ticks
    gs[:, 4] = math.log(0.25)
    st = v10b.build_v10b_stream("ep3_a4", [5101, 5102], split="dev", era_len=36, port_mode="typed", device=dev)

    # Verify all 3 readouts run cleanly and produce finite non-zero activity
    for readout in ("ro4_direct", "ro2_sign", "ro4_wta"):
        d = v10b.develop_v10b_batch(
            gs, birth_seeds=[81, 82], n_mid=192, readout=readout, allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        out = v10b.run_v10b_rollout(
            d, st, plastic=True, gumbel_seed=777, record_traces=True, return_state=True, backend="torch"
        )
        assert bool(torch.isfinite(out["u"]).all().item())
        assert bool(torch.isfinite(out["W"]).all().item())
        assert float(out["u"].abs().max().item()) > 1e-4

    # Verify pcg_u01_torch strictly lies in [2^-24, 1 - 2^-24] (never hits 0 or 1)
    u_chk = v10b.pcg_u01_torch(
        20261212,
        torch.arange(4, dtype=torch.int64)[None, :, None],
        torch.arange(64, dtype=torch.int64)[:, None, None],
        torch.arange(4, dtype=torch.int64)[None, None, :],
    )
    assert float(u_chk.min().item()) >= 2.0 ** -24
    assert float(u_chk.max().item()) <= 1.0 - (2.0 ** -24)

    # Detailed ablation tests on ro4_direct with all 5 types active
    d0 = v10b.develop_v10b_batch(
        gs, birth_seeds=[81, 82], n_mid=192, readout="ro4_direct", allowed_types=(0, 1, 2, 3, 4), device=dev
    )
    src_type, _ = _unpack_nb_pk(d0["nb_pk"])
    base = v10b.run_v10b_rollout(d0, st, plastic=True, record_traces=True, return_state=True, backend="torch")

    # Mod edges stay frozen at W0; Inhib edges stay >= 0 after plastic updates
    mod_edge_mask = src_type == v10b.TYPE_MOD
    if bool(mod_edge_mask.any().item()):
        assert float((base["W"][mod_edge_mask] - d0["W0"][mod_edge_mask]).abs().max().item()) == 0.0
    inh_edge_mask = src_type == v10b.TYPE_INHIB
    if bool(inh_edge_mask.any().item()):
        assert float(base["W"][inh_edge_mask].min().item()) >= 0.0

    # no_plast: W == W0 bit-exact
    out_np = v10b.run_v10b_rollout(d0, st, plastic=False, return_state=True, backend="torch")
    assert float((out_np["W"] - d0["W0"]).abs().max().item()) == 0.0
    assert float((base["W"] - d0["W0"]).abs().max().item()) > 1e-5

    # freeze_mid_plast: mid weights frozen at W0, motor weights still update!
    out_fmp = v10b.run_v10b_rollout(
        d0, st, plastic=True, freeze_mid_plast=True, return_state=True, backend="torch"
    )
    assert float((out_fmp["W"][:, :192, :] - d0["W0"][:, :192, :]).abs().max().item()) == 0.0
    assert float((out_fmp["W"][:, 192:, :] - d0["W0"][:, 192:, :]).abs().max().item()) > 1e-5

    # Shuffled rewards tensor constructed by permuting ready-tick rewards
    shuf_r = base["rec_rew"].clone()
    rng_s = torch.Generator(device="cpu").manual_seed(9999)
    for bi in range(2):
        rdy_i = torch.nonzero(st.ready_unit[:, bi], as_tuple=False).squeeze(-1)
        shuf_r[rdy_i, bi] = -shuf_r[rdy_i, bi]  # deterministic sign flip on ready ticks guarantees distinct reward trace
        p_r = torch.randperm(int(rdy_i.numel()), generator=rng_s)
        shuf_r[rdy_i, bi] = shuf_r[rdy_i[p_r], bi]

    # ablate_mul, ablate_gate, ablate_inhib, ablate_mod, omit_ctx, omit_cue1, shuffled_rewards
    out_mul = v10b.run_v10b_rollout(d0, st, plastic=True, ablate_mul=True, return_state=True, backend="torch")
    out_gate = v10b.run_v10b_rollout(d0, st, plastic=True, ablate_gate=True, return_state=True, backend="torch")
    out_inh = v10b.run_v10b_rollout(d0, st, plastic=True, ablate_inhib=True, return_state=True, backend="torch")
    out_mod = v10b.run_v10b_rollout(d0, st, plastic=True, ablate_mod=True, return_state=True, backend="torch")
    out_octx = v10b.run_v10b_rollout(d0, st, plastic=True, omit_ctx=True, return_state=True, backend="torch")
    out_oc1 = v10b.run_v10b_rollout(d0, st, plastic=True, omit_cue1=True, return_state=True, backend="torch")
    out_shuf = v10b.run_v10b_rollout(d0, st, plastic=True, shuffled_rewards=shuf_r, return_state=True, backend="torch")

    assert float((out_mul["u"] - base["u"]).abs().max().item()) > 1e-5
    assert float((out_gate["u"] - base["u"]).abs().max().item()) > 1e-5
    assert float((out_inh["u"] - base["u"]).abs().max().item()) > 1e-5
    assert float((out_mod["W"] - base["W"]).abs().max().item()) > 1e-6
    assert float((out_octx["u"] - base["u"]).abs().max().item()) > 1e-5
    assert float((out_oc1["u"] - base["u"]).abs().max().item()) > 1e-5
    assert float((out_shuf["W"] - base["W"]).abs().max().item()) > 1e-5


def test_v10b_dynamic_brain_scaling_n_mid() -> None:
    dev = torch.device("cpu")
    g = _make_rich_5type_genomes(n=1, seed=909)
    st = v10b.build_v10b_stream("ep3_a4", [5101], split="dev", era_len=12, port_mode="typed", device=dev)

    for n_mid in (192, 384, 768, 1152):
        d = v10b.develop_v10b_batch(
            g, birth_seeds=[101], n_mid=n_mid, readout="ro4_direct", allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        inv = _graph_invariants(d["nb_pk"][0], n_mid=n_mid, a_ports=4)
        assert inv["s_to_m_shortcuts"] == 0, n_mid
        assert inv["self_loops"] == 0, n_mid
        assert inv["s_out_min"] >= 1, n_mid

        out = v10b.run_v10b_rollout(d, st, plastic=True, return_state=True, backend="torch")
        assert out["u"].shape == (1, n_mid + 4)
        assert bool(torch.isfinite(out["u"]).all().item())
        assert bool(torch.isfinite(out["W"]).all().item())


def test_v10b_meta4i_v3_affine_invariance_and_whole_block_protection() -> None:
    lo, hi = v10b.make_wide_v10b_bounds()
    scale_std = v9_ga.make_bounds_scale(lo, hi)

    # 1) Whole-block protection under ga_crossover_blocks and ga_de_step_v3
    rng_w = torch.Generator(device="cpu").manual_seed(2026)
    xs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng_w)
    p1, p2, r1, r2 = xs[0], xs[1], xs[2], xs[3]

    for trial in range(10):
        child_cx = v9_ga.ga_crossover_blocks(
            p1, p2,
            block_slices=v10b.V10B_BLOCKS,
            whole_block_indices=v10b.V10B_WHOLE_BLOCKS,
            rng=rng_w,
        )
        for bi in v10b.V10B_WHOLE_BLOCKS:
            sl = v10b.V10B_BLOCKS[bi]
            eq1 = float((child_cx[sl] - p1[sl]).abs().max().item()) == 0.0
            eq2 = float((child_cx[sl] - p2[sl]).abs().max().item()) == 0.0
            assert eq1 or eq2, f"Whole block {bi} was broken by BLX crossover on trial {trial}"

        child_de = v9_ga.ga_de_step_v3(
            p1, p2, r1, r2,
            scale_std=scale_std,
            block_slices=v10b.V10B_BLOCKS,
            whole_block_indices=v10b.V10B_WHOLE_BLOCKS,
            d_idx=0,
            rng=rng_w,
        )
        # Verify DE whole blocks are never contaminated by (r1 - r2): check deterministic seed replay with modified r1/r2
        assert bool(torch.isfinite(child_de).all().item())

    # Confirm ga_de_step_v3 whole blocks do NOT depend on r1, r2 at all
    rng_a = torch.Generator(device="cpu").manual_seed(4242)
    rng_b = torch.Generator(device="cpu").manual_seed(4242)
    de_a = v9_ga.ga_de_step_v3(
        p1, p2, r1, r2, scale_std=scale_std,
        block_slices=v10b.V10B_BLOCKS, whole_block_indices=v10b.V10B_WHOLE_BLOCKS, d_idx=0, rng=rng_a,
    )
    de_b = v9_ga.ga_de_step_v3(
        p1, p2, r1 + 100.0, r2 - 100.0, scale_std=scale_std,
        block_slices=v10b.V10B_BLOCKS, whole_block_indices=v10b.V10B_WHOLE_BLOCKS, d_idx=0, rng=rng_b,
    )
    for bi in v10b.V10B_WHOLE_BLOCKS:
        sl = v10b.V10B_BLOCKS[bi]
        assert float((de_a[sl] - de_b[sl]).abs().max().item()) == 0.0

    # 2) Strict affine invariance of run_meta4i_v3 on 425D genomes
    target_vec = v10b.init_v10b_genome()

    def _run_synthetic(a_scale: float, b_shift: float) -> tuple[torch.Tensor, dict[str, Any]]:
        def _eval_fn(pop: torch.Tensor, _stream: Any, _bseeds: list[int], _gidx: int) -> torch.Tensor:
            raw = -((pop - target_vec[None, :]).pow(2).mean(dim=-1))
            return a_scale * raw + b_shift

        def _dec_sum(g_best: torch.Tensor, _sc: torch.Tensor) -> tuple[dict[str, Any], str]:
            return {"d_ticks": int(v10b.decode_v10b_genome(g_best)["d_ticks"].item())}, "ok"

        return v9_ga.run_meta4i_v3(
            arm_tag="v10b_affine_test",
            banner_title="V10-B Affine Test",
            world_tag="ep3_a4",
            train_seed=7,
            evo_gens=2,
            n_pop=16,
            n_dev=2,
            n_islands=2,
            migrate_every=2,
            era_len=12,
            init_low=lo,
            init_high=hi,
            block_slices=v10b.V10B_BLOCKS,
            core_block_indices=(0, 1, 2, 3, 4, 5, 6),
            whole_block_indices=v10b.V10B_WHOLE_BLOCKS,
            d_idx=0,
            device=torch.device("cpu"),
            state_out=None,
            log_every=10,
            val_dev_seeds=[5101, 5102],
            dynamic_dev_seeds_fn=lambda ts, g, nd: [5101 + (ts + g + i) % 8 for i in range(nd)],
            eval_batch_fn=_eval_fn,
            decode_summary_fn=_dec_sum,
            canonicalize_fn=v10b.canonicalize_nuclei_by_x,
        )

    g_raw, _ = _run_synthetic(1.0, 0.0)
    g_aff, _ = _run_synthetic(3.5, 12.7)
    assert float((g_raw - g_aff).abs().max().item()) == 0.0


def test_v10b_diagnostics_and_g4_helpers() -> None:
    dev = torch.device("cpu")
    gs = _make_rich_5type_genomes(n=1, seed=1111)
    d = v10b.develop_v10b_batch(
        gs, birth_seeds=[101], n_mid=192, readout="ro4_direct", allowed_types=(0, 1, 2, 3, 4), device=dev
    )
    diag = v10b.compute_v10b_dev_stats(d)
    for k in ("node_frac", "edge_frac", "ctx_zone_types", "obs_zone_types"):
        vec = diag[k]
        assert len(vec) == v10b.N_CELL_TYPES, k
        assert abs(sum(float(x) for x in vec) - 1.0) < 1e-4, (k, vec)

    # Preset & runner pack helper checks
    assert len(presets.V10B_ALL_12_ARMS) == 12
    assert len(presets.V10B_GROUP_A_ARMS) == 6
    assert len(presets.V10B_GROUP_B_ARMS) == 4
    assert len(presets.V10B_GROUP_C_ARMS) == 2
    for arm in presets.V10B_ALL_12_ARMS:
        assert arm in v10b.ARM_SPECS
    assert presets.parse_v10b_arms_spec("half1") == list(presets.V10B_GROUP_A_ARMS)
    assert presets.parse_v10b_arms_spec("half2") == list(presets.V10B_GROUP_B_ARMS + presets.V10B_GROUP_C_ARMS)
    assert presets.parse_v10b_arms_spec("a2_5type_ro4,c1_5type_ro4_perm") == ["a2_5type_ro4", "c1_5type_ro4_perm"]
    assert presets.parse_arms_spec("v0", "half1") == list(presets.V10B_GROUP_A_ARMS)
    assert runner._resolve_backup_dir("none") is None
    repo_root = io_utils._resolve_repo_root(allow_extract=False)
    pack_files = runner.collect_minimal_evo_files("v0", repo_root)
    assert "experiments/evo/brains/celltype_v0.py" in pack_files
    assert "experiments/evo/brains/celltype_v0_kernel.py" in pack_files
    assert "experiments/evo/presets.py" in pack_files
    assert "experiments/evo/runner.py" in pack_files
    assert all("test_" not in p and "/tests/" not in p and not p.endswith("_test.py") for p in pack_files)
    io_utils.assert_no_secrets_in_files(repo_root, pack_files)
