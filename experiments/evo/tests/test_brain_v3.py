"""Offline CPU regression unit tests for Celltype Graph V3 (experiments.evo.brains.celltype_v3):
- Dual-dimension 150D (hand) / 210D (mlp: shared base 20D + Exc/Inhib 2x20D residuals) slices,
  WHOLE_BLOCKS protection (`(1, 2)` / `(1, 2, 3)`), topology zero-degeneracy, and 210D double
  plasticity zero-degeneracy (`Delta=0` -> pure shared; `W2_base=dW2=0` -> exact `no_plast`).
- 100% privilege-free unified motor neurons (no `mot5`, no `p_j=2`, all `N_tis = N_mid + 4` nodes
  share `g_cell / type5 / act_mode / f_plast`, `M->I / M->M` edges strictly obey source Dale >= 0,
  `ablate_inhib` masks all Inhib edges while muscles directly read `h_{t, N_mid+k}`, Dale Inhib
  negative eligibility trace sign on both middle and motor nodes).
- `PondWorld` Inversion-Twin Theorem across both `jelly` and `fish`, all 3 activations
  (`BiTanh / PosTanh / LIF`) and random `W0` (`no_plast` field reward cancels to exact `0.0`,
  total score strictly `<= 0.0`), SplitMix32 bit-exact determinism, `C^1` quartic energy-reward
  conservation law (`dE = -0.030 * R`, zero outside `R_eat = 0.48`), and 3-actuator anti-cheat
  baselines (`still == 0`, `blind_sat == -0.040`, `edge_camper <= 0`, `max|p| <= 1.0`).
- All 24 arms (`2 bodies x 3 act x 2 trace x 2 plast`): dark room `omit_sens` exact `m == 0,
  pos == 0, r == 0, dW == 0`, arbitrary `S_16 x S_4` `dual_perm == 0.0` (including `M->I / M->M`
  feedback edges AND pre-permutation logical `omit_ctx` masking), and `tax_neg005` shift invariance
  from `t = 0`.
- All 10 paired causal ablations (`no_plast`, `shuf_rew`, `omit_sens`, `omit_ctx`, `no_fog`,
  `zero_h_fog`, `freeze_mid_plast`, `euclid_topo`, `ablate_inhib`, `tax_neg005`), `2x` extended
  lifetime (`T = 14400` season wrap), zero-shot cross-body (`jelly <-> fish`) & `N_mid` scaling
  (`192..1152`), `25%` middle-layer lesion, chunk state continuation parity (`chunk_state_diff == 0.0`),
  and `meta4i_v3(d_idx=None, build_stream_fn=...)` `1000*f+500` affine invariance + zero hard clamping.
- `experiments.evo.presets` / `runner` 24-arm parser, `jelly/fish/hand/mlp` filters, per-body Top-K selection, minimal
  packer transitive closure (zero tests/secrets), offline CPU `--mode summary`, and repo registrations.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from experiments.evo import io_utils, presets, runner
from experiments.evo.brains import celltype_v3 as v3
from experiments.evo.worlds import pond_v3 as pond
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga
from scripts import check_docs
from scripts.scheduler import suite_builders


# ---------------------------------------------------------------------------
# Local Test Helpers
# ---------------------------------------------------------------------------

def _logit(p: float) -> float:
    pc = min(0.999999, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def _unpack_nb_pk(nb_pk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    edge_kind = (nb_pk >> 12) & 0xF
    src_idx = nb_pk & 0xFFF
    return edge_kind, src_idx


def _clone_dev_bufs(dev_bufs: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in dev_bufs.items()}


def _graph_invariants(nb_pk_one: torch.Tensor, *, n_mid: int, a_ports: int = 4) -> dict[str, int]:
    n_tis = int(nb_pk_one.shape[0])
    assert n_tis == n_mid + a_ports
    _, src_idx = _unpack_nb_pk(nb_pk_one)

    motor_src = src_idx[n_mid:n_tis]
    s_to_m_shortcuts = int((motor_src < v3.V3_P_SENS).sum().item())

    self_ids = torch.arange(
        v3.V3_P_SENS, v3.V3_P_SENS + n_tis, dtype=src_idx.dtype, device=src_idx.device
    )[:, None]
    self_loops = int((src_idx == self_ids).sum().item())

    mid_src = src_idx[:n_mid]
    s_out_counts = torch.bincount(
        mid_src[mid_src < v3.V3_P_SENS].reshape(-1).to(torch.long),
        minlength=v3.V3_P_SENS,
    )
    s_out_min = int(s_out_counts.min().item())
    m_to_i_edges = int((mid_src >= (v3.V3_P_SENS + n_mid)).sum().item())
    m_to_m_edges = int((motor_src >= (v3.V3_P_SENS + n_mid)).sum().item())
    return {
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "self_loops": self_loops,
        "s_out_min": s_out_min,
        "m_to_i_edges": m_to_i_edges,
        "m_to_m_edges": m_to_m_edges,
    }


def _make_rich_v3_genomes(
    n: int = 2,
    *,
    act_mode: str = "bitanh",
    plast_mode: str = "hand",
    seed: int = 20261214,
) -> torch.Tensor:
    """Build non-chaotic 150D (hand) or 210D (mlp) V3 genomes with both Exc & Inhib across mid + right wall."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    is_mlp = str(plast_mode).lower() in ("mlp", "1")
    dim = v3.V3_DIM_MLP if is_mlp else v3.V3_DIM_HAND
    lo, hi = v3.make_wide_v3_bounds(act_mode=act_mode, plast_mode=plast_mode)
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    gs = torch.zeros((n, dim), dtype=torch.float32)

    # Block 0 [0:13]: 0=logit_lam_r, 1=log_gamma_d, 2=logit_lam_pre, 3..7=Exc type5, 8..12=Inhib type5
    gs[:, 0] = _logit(0.15)
    gs[:, 1] = math.log(1.0)
    gs[:, 2] = _logit(0.35)

    sw0 = 2.6 if str(act_mode).lower() in ("lif", "2") else 0.95
    lam_u = _logit(0.45) if str(act_mode).lower() in ("lif", "2") else _logit(0.65)
    eta_w = 0.08 if is_mlp else 0.18
    exc5 = torch.tensor(
        [math.log(sw0), lam_u, math.log(eta_w), _logit(0.25), _logit(0.02)],
        dtype=torch.float32,
    )
    inh5 = torch.tensor(
        [math.log(sw0 * 0.90), lam_u - 0.15, math.log(eta_w * 0.90), _logit(0.30), _logit(0.025)],
        dtype=torch.float32,
    )
    gs[:, 3:8] = exc5[None, :]
    gs[:, 8:13] = inh5[None, :]

    # Block 1 [13:83] (70D): g_cell(4->6->3) + W_node(5,3) + w_type(3) + b_type(1)
    # Deliberately couples y-coord (c_1) into z_1 -> w_type so right-wall 2x2 motors get BOTH Exc and Inhib!
    w1_cell = torch.zeros((n, 6, 4), dtype=torch.float32)
    w1_cell[:, 0, 0] = 2.0
    w1_cell[:, 1, 1] = 2.2
    w1_cell[:, 2, 2] = 2.0
    w1_cell[:, 3, 3] = 1.4
    w1_cell[:, 4, 0] = 1.2
    w1_cell[:, 4, 1] = -1.2
    w1_cell[:, 5, 1] = 1.4
    w1_cell[:, 5, 2] = -1.1
    b1_cell = torch.zeros((n, 6), dtype=torch.float32)

    w2_cell = torch.zeros((n, 3, 6), dtype=torch.float32)
    w2_cell[:, 0, 0] = 1.4
    w2_cell[:, 0, 3] = 0.7
    w2_cell[:, 1, 1] = 1.6
    w2_cell[:, 1, 5] = 0.6
    w2_cell[:, 2, 2] = 1.4
    w2_cell[:, 2, 4] = 0.6
    b2_cell = torch.zeros((n, 3), dtype=torch.float32)

    gs[:, 13:37] = w1_cell.reshape(n, 24)
    gs[:, 37:43] = b1_cell
    gs[:, 43:61] = w2_cell.reshape(n, 18)
    gs[:, 61:64] = b2_cell
    gs[:, 64:79] = g_lhs[:, 64:79] * 0.15
    # w_type . z + b_type > 0 -> Inhib; strong y-dependence guarantees both Exc & Inhib on right-wall 2x2 grid
    gs[:, 79:82] = torch.tensor([0.3, 2.2, -0.4], dtype=torch.float32)[None, :]
    gs[:, 82] = -0.25

    # Block 2 [83:150] (67D): moderate f_wire (10->5->2)
    gs[:, 83:150] = g_lhs[:, 83:150] * 0.45

    # Block 3 [150:210] (60D, mlp only): base(20D) + dExc(20D) + dInhib(20D)
    if is_mlp:
        w1_base = torch.tensor(
            [
                [1.2, 0.25, -0.15, -0.30],
                [-0.5, 0.80, 0.20, -0.45],
                [0.7, -0.30, 0.40, -0.25],
                [0.4, 0.20, -0.35, -0.60],
            ],
            dtype=torch.float32,
        )
        w2_base = torch.tensor([0.75, 0.35, -0.25, 0.50], dtype=torch.float32)
        gs[:, 150:166] = w1_base.reshape(1, 16).expand(n, 16) + 0.04 * g_lhs[:, 150:166]
        gs[:, 166:170] = w2_base.reshape(1, 4).expand(n, 4) + 0.04 * g_lhs[:, 166:170]
        gs[:, 170:190] = g_lhs[:, 170:190]
        gs[:, 190:210] = g_lhs[:, 190:210]

    return gs


# ---------------------------------------------------------------------------
# 1. Dual 150D/210D Genome Slices, WHOLE_BLOCKS, Bounds & 24 Arms
# ---------------------------------------------------------------------------

def test_v3_dual_genome_dims_blocks_whole_blocks_and_24arms() -> None:
    assert v3.V3_DIM_HAND == 150
    assert v3.V3_DIM_MLP == 210
    assert v3.V3_N_TYPES == 2
    assert v3.V3_N_PLAST_TYPES == 2
    assert v3.V3_P_SENS == 16
    assert v3.V3_A_PORTS == 4
    assert v3.V3_K_IN == 12
    assert v3.V3_K_CAND == 32
    assert v3.V3_TYPE_EXC == 0
    assert v3.V3_TYPE_INHIB == 1
    assert v3.V3_EDGE_SENS == 2
    assert tuple(v3.V3_TYPE_NAMES) == ("Exc", "Inhib")
    assert v3.V3_T_TOTAL == 7200
    assert v3.V3_SEASON_LEN == 2400
    assert v3.V3_FOG_PERIOD == 120
    assert v3.V3_DEFAULT_EVO_GENS == 1280

    assert v3.V3_HAND_BLOCKS == (slice(0, 13), slice(13, 83), slice(83, 150))
    assert v3.V3_HAND_CORE_BLOCKS == (0, 1, 2)
    assert v3.V3_HAND_WHOLE_BLOCKS == (1, 2)

    assert v3.V3_MLP_BLOCKS == (slice(0, 13), slice(13, 83), slice(83, 150), slice(150, 210))
    assert v3.V3_MLP_CORE_BLOCKS == (0, 1, 2, 3)
    assert v3.V3_MLP_WHOLE_BLOCKS == (1, 2, 3)

    cov_h = [i for sl in v3.V3_HAND_BLOCKS for i in range(*sl.indices(150))]
    cov_m = [i for sl in v3.V3_MLP_BLOCKS for i in range(*sl.indices(210))]
    assert cov_h == list(range(150))
    assert cov_m == list(range(210))

    assert len(v3.ALL_V3_ARMS) == 24
    assert len(set(v3.ALL_V3_ARMS)) == 24
    assert len(v3.V3_JELLY_ARMS) == 12 and len(v3.V3_FISH_ARMS) == 12
    assert len(v3.V3_HAND_ARMS) == 12 and len(v3.V3_MLP_ARMS) == 12
    for arm in v3.ALL_V3_ARMS:
        sp = v3.parse_v3_arm(arm)
        assert sp.body_mode in ("jelly", "fish")
        assert sp.act_mode in ("bitanh", "postanh", "lif")
        assert sp.trace_mode in ("state", "diff")
        assert sp.plast_mode in ("hand", "mlp")
    with pytest.raises(ValueError):
        v3.parse_v3_arm("v3_nonexistent_arm")

    # Wide bounds calibration: no log_d_ticks, no mot5; unified LIF [-0.5, 2.2] / [-2.5, 1.5]; MLP base + 2 residuals
    lo_bi_h, hi_bi_h = v3.make_wide_v3_bounds("bitanh", "hand")
    lo_pos_m, hi_pos_m = v3.make_wide_v3_bounds("postanh", "mlp")
    lo_lif_m, hi_lif_m = v3.make_wide_v3_bounds("lif", "mlp")
    assert lo_bi_h.shape == (150,) and hi_bi_h.shape == (150,)
    assert lo_pos_m.shape == (210,) and hi_pos_m.shape == (210,)
    assert lo_lif_m.shape == (210,) and hi_lif_m.shape == (210,)
    for lo, hi in ((lo_bi_h, hi_bi_h), (lo_pos_m, hi_pos_m), (lo_lif_m, hi_lif_m)):
        assert bool((hi > lo).all().item())
        assert bool(torch.isfinite(lo).all().item()) and bool(torch.isfinite(hi).all().item())

    for base_off in (3, 8):  # Exc type5[0] and Inhib type5[1]
        assert math.isclose(float(lo_bi_h[base_off].item()), -2.0, abs_tol=1e-5)
        assert math.isclose(float(hi_bi_h[base_off].item()), 1.5, abs_tol=1e-5)
        assert math.isclose(float(lo_pos_m[base_off].item()), -2.0, abs_tol=1e-5)
        assert math.isclose(float(hi_pos_m[base_off].item()), 1.5, abs_tol=1e-5)
        assert math.isclose(float(lo_lif_m[base_off].item()), -0.5, abs_tol=1e-5)
        assert math.isclose(float(hi_lif_m[base_off].item()), 2.2, abs_tol=1e-5)
        assert math.isclose(float(lo_lif_m[base_off + 1].item()), -2.5, abs_tol=1e-5)
        assert math.isclose(float(hi_lif_m[base_off + 1].item()), 1.5, abs_tol=1e-5)

    assert float((lo_pos_m[150:170] - (-1.5)).abs().max().item()) < 1e-6
    assert float((hi_pos_m[150:170] - 1.5).abs().max().item()) < 1e-6
    assert float((lo_pos_m[170:210] - (-0.15)).abs().max().item()) < 1e-6
    assert float((hi_pos_m[170:210] - 0.15).abs().max().item()) < 1e-6

    rng = torch.Generator(device="cpu").manual_seed(1101)
    xs_h = v9_ga.sample_wide_lhs(3, lo_bi_h, hi_bi_h, rng=rng)
    xs_m = v9_ga.sample_wide_lhs(3, lo_lif_m, hi_lif_m, rng=rng)
    dec_h = v3.decode_v3_genomes(xs_h)
    dec_m = v3.decode_v3_genomes(xs_m)
    for dec in (dec_h, dec_m):
        assert "d_ticks" not in dec and "mot5" not in dec and "a_act" not in dec
        assert bool(((dec["lam_r"] > 0.0) & (dec["lam_r"] < 1.0)).all().item())
        assert bool((dec["gamma_d"] > 0.0).all().item())
        assert bool(((dec["lam_pre"] > 0.0) & (dec["lam_pre"] < 1.0)).all().item())
        assert dec["type_raw5"].shape == (3, 2, 5)
    assert "W1_pl" not in dec_h and "W2_pl" not in dec_h
    assert dec_m["W1_pl"].shape == (3, 2, 4, 4) and dec_m["W2_pl"].shape == (3, 2, 4)
    # Exact base + residual composition
    w1_b = xs_m[:, 150:166].reshape(3, 4, 4)
    w2_b = xs_m[:, 166:170].reshape(3, 4)
    dw1_e = xs_m[:, 170:186].reshape(3, 4, 4)
    dw2_e = xs_m[:, 186:190].reshape(3, 4)
    dw1_i = xs_m[:, 190:206].reshape(3, 4, 4)
    dw2_i = xs_m[:, 206:210].reshape(3, 4)
    assert float((dec_m["W1_pl"][:, 0] - (w1_b + dw1_e)).abs().max().item()) == 0.0
    assert float((dec_m["W2_pl"][:, 0] - (w2_b + dw2_e)).abs().max().item()) == 0.0
    assert float((dec_m["W1_pl"][:, 1] - (w1_b + dw1_i)).abs().max().item()) == 0.0
    assert float((dec_m["W2_pl"][:, 1] - (w2_b + dw2_i)).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 2. Topology Zero-Degeneracy & 210D Double Plasticity Zero-Degeneracy
# ---------------------------------------------------------------------------

def test_v3_topology_and_210d_double_zero_degeneracy() -> None:
    dev = torch.device("cpu")
    n_mid = 96

    # (A) Topology zero-degeneracy to pure Euclidean 12-NN for both 150D & 210D
    for plast_mode, exp_dim in (("hand", 150), ("mlp", 210)):
        g_deg = v3.make_zero_degen_v3_genome(plast_mode=plast_mode)
        assert g_deg.shape == (exp_dim,)
        assert float(g_deg[43:61].abs().max().item()) == 0.0   # W2_cell
        assert float(g_deg[61:64].abs().max().item()) == 0.0   # b2_cell
        assert float(g_deg[64:79].abs().max().item()) == 0.0   # W_node
        assert float(g_deg[138:150].abs().max().item()) == 0.0  # w2_a, w2_mu, b2_wire

        d_full = v3.develop_v3_batch(
            g_deg[None, :], birth_seeds=[123], n_mid=n_mid, plast_mode=plast_mode,
            euclid_topo=False, zero_birth_mu=False, device=dev,
        )
        d_euc = v3.develop_v3_batch(
            g_deg[None, :], birth_seeds=[123], n_mid=n_mid, plast_mode=plast_mode,
            euclid_topo=True, zero_birth_mu=True, device=dev,
        )
        assert d_full["node_type"].shape == (1, n_mid + 4)
        assert bool((d_full["node_type"] == v3.V3_TYPE_EXC).all().item())
        assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
        assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
        assert float((d_full["n_p4"] - d_euc["n_p4"]).abs().max().item()) == 0.0
        inv = _graph_invariants(d_full["nb_pk"][0], n_mid=n_mid)
        assert inv["s_to_m_shortcuts"] == 0 and inv["self_loops"] == 0 and inv["s_out_min"] >= 1

    # (B) 210D double zero-degeneracy:
    #   1) Delta = 0 -> pure shared f_plast_base (Exc == Inhib == base, residual ratio == 0.0)
    g_210 = _make_rich_v3_genomes(n=1, act_mode="bitanh", plast_mode="mlp", seed=2026)[0]
    g_shared = v3.make_shared_only_v3_genome(g_210)
    assert float(g_shared[170:210].abs().max().item()) == 0.0
    dec_sh = v3.decode_v3_genomes(g_shared)
    assert float((dec_sh["W1_pl"][0] - dec_sh["W1_pl"][1]).abs().max().item()) == 0.0
    assert float((dec_sh["W2_pl"][0] - dec_sh["W2_pl"][1]).abs().max().item()) == 0.0
    assert float((dec_sh["W1_pl"][0] - dec_sh["W1_pl_base"]).abs().max().item()) == 0.0
    assert float((dec_sh["W2_pl"][0] - dec_sh["W2_pl_base"]).abs().max().item()) == 0.0
    audit_sh = v3.compute_fplast_audit(g_shared)
    assert audit_sh["plast_mode"] == "mlp"
    assert float(audit_sh["residual_diff_ratio"]["exc"]) == 0.0
    assert float(audit_sh["residual_diff_ratio"]["inhib"]) == 0.0
    assert float(audit_sh["eff_type_diff_ratio"]) == 0.0

    #   2) W2_base = dW2_exc = dW2_inhib = 0 -> exact bit-identical `no_plast` degeneracy
    g_w2z = g_210.clone()
    g_w2z[166:170] = 0.0
    g_w2z[186:190] = 0.0
    g_w2z[206:210] = 0.0
    pb = pond.build_v3_pond_batch([5101], body_mode=pond.V3_BODY_JELLY, total_ticks=24, polarities=[1.0], device=dev)
    db_z = v3.develop_v3_batch(
        g_w2z[None, :], birth_seeds=[42], n_mid=n_mid, act_mode="bitanh", plast_mode="mlp", device=dev
    )
    r_pl = v3.run_v3_rollout(
        db_z, pb, body_mode="jelly", act_mode="bitanh", trace_mode="diff", plast_mode="mlp",
        plastic=True, total_ticks=24, return_rew_trace=True, return_final_state=True, backend="torch",
    )
    r_np = v3.run_v3_rollout(
        db_z, pb, body_mode="jelly", act_mode="bitanh", trace_mode="diff", plast_mode="mlp",
        plastic=False, total_ticks=24, return_rew_trace=True, return_final_state=True, backend="torch",
    )
    assert float((r_pl["final_state"]["W"] - r_np["final_state"]["W"]).abs().max().item()) == 0.0
    assert float((r_pl["final_state"]["W"] - db_z["W0"]).abs().max().item()) == 0.0
    assert float((r_pl["rew_trace"] - r_np["rew_trace"]).abs().max().item()) == 0.0

    #   3) Non-vacuous Exc vs Inhib f_plast residual isolation on tick 2 (when first dW fires)
    g_e_pert = g_210.clone()
    g_e_pert[170:190] += 0.35
    g_i_pert = g_210.clone()
    g_i_pert[190:210] += 0.35
    db_0 = v3.develop_v3_batch(g_210[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", plast_mode="mlp", device=dev)
    db_e = v3.develop_v3_batch(g_e_pert[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", plast_mode="mlp", device=dev)
    db_i = v3.develop_v3_batch(g_i_pert[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", plast_mode="mlp", device=dev)
    # Run 2 ticks: on tick 0 delta=0 & e_0!=0 -> mlp updates via e & rho^2*W, and since h_0 is identical,
    # tick-0 W updates depend ONLY on each node's own f_plast[node_type[j]]!
    o0 = v3.run_v3_rollout(db_0, pb, total_ticks=1, plastic=True, return_final_state=True, backend="torch")
    oe = v3.run_v3_rollout(db_e, pb, total_ticks=1, plastic=True, return_final_state=True, backend="torch")
    oi = v3.run_v3_rollout(db_i, pb, total_ticks=1, plastic=True, return_final_state=True, backend="torch")
    nt = db_0["node_type"][0]
    m_exc = nt == v3.V3_TYPE_EXC
    m_inh = nt == v3.V3_TYPE_INHIB
    assert bool(m_exc.any().item()) and bool(m_inh.any().item())
    diff_e = (oe["final_state"]["W"][0] - o0["final_state"]["W"][0]).abs()
    diff_i = (oi["final_state"]["W"][0] - o0["final_state"]["W"][0]).abs()
    assert float(diff_e[m_exc].max().item()) > 1e-4 and float(diff_e[m_inh].max().item()) == 0.0
    assert float(diff_i[m_inh].max().item()) > 1e-4 and float(diff_i[m_exc].max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. 100% Privilege-Free Unified Motor Neurons, M->I/M->M Dale & ablate_inhib
# ---------------------------------------------------------------------------

def test_v3_privilege_free_unified_motor_neurons_and_ablate_inhib() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    g0 = _make_rich_v3_genomes(n=1, act_mode="bitanh", plast_mode="hand", seed=31415)[0]
    d0 = v3.develop_v3_batch(g0[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", plast_mode="hand", device=dev)

    # (A) All N_tis = N_mid + 4 nodes strictly in {0:Exc, 1:Inhib}, NO motor type=2, and right wall has BOTH types!
    nt = d0["node_type"][0]
    assert nt.shape == (n_mid + 4,)
    assert set(int(x) for x in nt.unique().tolist()) == {v3.V3_TYPE_EXC, v3.V3_TYPE_INHIB}
    mot_nt = nt[n_mid:]
    assert bool((mot_nt == v3.V3_TYPE_EXC).any().item()) and bool((mot_nt == v3.V3_TYPE_INHIB).any().item()), (
        f"Expected right-wall motor nodes to differentiate into both Exc and Inhib via g_cell, got {mot_nt.tolist()}"
    )

    # (B) type5[0] and type5[1] affect middle AND right-wall motor nodes uniformly by node_type (zero mot5!)
    delta5 = torch.tensor([0.20, 0.30, 0.25, 0.20, 0.20], dtype=torch.float32)
    for t_id, off in ((v3.V3_TYPE_EXC, 3), (v3.V3_TYPE_INHIB, 8)):
        gt = g0.clone()
        gt[off : off + 5] += delta5
        dt = v3.develop_v3_batch(gt[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", plast_mode="hand", device=dev)
        assert int((dt["nb_pk"] != d0["nb_pk"]).sum().item()) == 0
        mask_t = nt == t_id
        for c in range(4):  # lam_u, eta_w, lam_e, lam_w in n_p4
            diff = (dt["n_p4"][0, :, c] - d0["n_p4"][0, :, c]).abs()
            assert float(diff[mask_t].min().item()) > 1e-4, (t_id, c)
            assert float(diff[~mask_t].max().item()) == 0.0, (t_id, c)
            # Explicitly check right-wall motor subset too!
            mot_mask_t = mot_nt == t_id
            assert float(diff[n_mid:][mot_mask_t].min().item()) > 1e-4, (t_id, c)
            assert float(diff[n_mid:][~mot_mask_t].max().item()) == 0.0, (t_id, c)

    # (C) M->I / M->M feedback edges carry source node_type in {0, 1} and strictly obey Dale W >= 0 (before & after plast)
    ek, src_idx = _unpack_nb_pk(d0["nb_pk"][0])
    is_sens = src_idx < v3.V3_P_SENS
    is_tis = ~is_sens
    is_m_fb = src_idx >= (v3.V3_P_SENS + n_mid)
    assert bool(is_m_fb.any().item()), "Expected M->I / M->M feedback edges in 3D uniform tissue"
    assert bool((ek[is_sens] == v3.V3_EDGE_SENS).all().item())
    assert bool((ek[is_tis] == nt[(src_idx[is_tis] - v3.V3_P_SENS).to(torch.long)]).all().item())
    assert bool((ek[is_m_fb] != v3.V3_EDGE_SENS).all().item())
    assert float(d0["W0"][0][is_tis].min().item()) >= 0.0
    assert float(d0["W0"][0][is_m_fb].min().item()) >= 0.0

    pb = pond.build_v3_pond_batch([5101], body_mode=pond.V3_BODY_JELLY, total_ticks=20, polarities=[1.0], device=dev)
    for act_m in ("bitanh", "postanh", "lif"):
        for pl_m in ("hand", "mlp"):
            g_a = _make_rich_v3_genomes(n=1, act_mode=act_m, plast_mode=pl_m, seed=31416)
            d_a = v3.develop_v3_batch(g_a, birth_seeds=[77], n_mid=n_mid, act_mode=act_m, plast_mode=pl_m, device=dev)
            ek_a, src_a = _unpack_nb_pk(d_a["nb_pk"][0])
            out_a = v3.run_v3_rollout(
                d_a, pb, body_mode="jelly", act_mode=act_m, trace_mode="diff", plast_mode=pl_m,
                plastic=True, total_ticks=20, return_final_state=True, backend="torch",
            )
            w_fin = out_a["final_state"]["W"][0]
            assert float(w_fin[src_a >= v3.V3_P_SENS].min().item()) >= 0.0, (act_m, pl_m)

    # (D) Right-wall motor neurons use exact same act_mode (BiTanh (-1,1), PosTanh [0,1), LIF {0,1} + hard reset)
    #     AND ablate_inhib masks M0->mid Inhib feedback while muscle m_0 STILL directly reads Inhib motor neuron M0!
    n_syn = 32
    d_syn = _clone_dev_bufs(
        v3.develop_v3_batch(g0[None, :], birth_seeds=[88], n_mid=n_syn, act_mode="bitanh", plast_mode="hand", device=dev)
    )
    nb_s = torch.zeros_like(d_syn["nb_pk"])
    w_s = torch.zeros_like(d_syn["W0"])
    nt_s = torch.zeros_like(d_syn["node_type"])
    # Make mid 0 Exc (driven by sens 0), mid 1 Inhib (driven by sens 0),
    # motor 0 (idx n_syn) Inhib (driven positively by mid 0 -> h > 0),
    # motor 1 (idx n_syn+1) Exc (driven negatively by mid 1 -> u < 0),
    # mid 2 Exc (driven by sens 0 AND inhibited by M0 feedback edge!)
    nt_s[0, 0] = v3.V3_TYPE_EXC
    nt_s[0, 1] = v3.V3_TYPE_INHIB
    nt_s[0, 2] = v3.V3_TYPE_EXC
    nt_s[0, n_syn] = v3.V3_TYPE_INHIB
    nt_s[0, n_syn + 1] = v3.V3_TYPE_EXC

    sens_hi = v3.V3_EDGE_SENS << 12
    exc_hi = v3.V3_TYPE_EXC << 12
    inh_hi = v3.V3_TYPE_INHIB << 12

    # Note: on tick 0, Zone 3 (logical 12..15) has constant non-zero signal (p_a=1.0), so drive from ALL 16 sens!
    for r in range(12):
        nb_s[0, 0, r] = sens_hi | r
        w_s[0, 0, r] = 1.5
        nb_s[0, 1, r] = sens_hi | r
        w_s[0, 1, r] = 1.5
        nb_s[0, 2, r] = sens_hi | r
        w_s[0, 2, r] = 0.5
    # Put sens 12..15 on slot 0..3 of mid 0,1,2 so guaranteed positive input regardless of perm
    for slot, s_port in enumerate((12, 13, 14, 15)):
        nb_s[0, 0, slot] = sens_hi | s_port
        w_s[0, 0, slot] = 2.0
        nb_s[0, 1, slot] = sens_hi | s_port
        w_s[0, 1, slot] = 2.0
        nb_s[0, 2, slot] = sens_hi | s_port
        w_s[0, 2, slot] = 0.8
    # M0 (Inhib) receives positive Exc from mid 0 (weight 2.5 -> u_pre > 1.0 even for LIF!)
    nb_s[0, n_syn, 0] = exc_hi | (v3.V3_P_SENS + 0)
    w_s[0, n_syn, 0] = 2.5
    # M1 (Exc) receives Inhib from mid 1 (weight 2.0 -> u_pre < 0!)
    nb_s[0, n_syn + 1, 0] = inh_hi | (v3.V3_P_SENS + 1)
    w_s[0, n_syn + 1, 0] = 2.0
    # mid 2 receives M0->mid Inhib feedback on slot 4!
    nb_s[0, 2, 4] = inh_hi | (v3.V3_P_SENS + n_syn)
    w_s[0, 2, 4] = 3.0

    d_syn["nb_pk"] = nb_s.contiguous()
    d_syn["W0"] = w_s.contiguous()
    d_syn["node_type"] = nt_s.contiguous()
    p4 = torch.zeros_like(d_syn["n_p4"])
    p4[:, :, 0] = 1.0  # lam_u = 1.0 (pure single-tick drive)
    p4[:, :, 1] = 0.2  # eta_w
    p4[:, :, 2] = 1.0  # lam_e
    p4[:, :, 3] = 0.0  # lam_w
    d_syn["n_p4"] = p4.contiguous()

    pb_s = pond.build_v3_pond_batch([5101], body_mode=pond.V3_BODY_JELLY, total_ticks=4, polarities=[1.0], device=dev)
    # Identity sens_perm & inv_mot_perm for deterministic inspection
    pb_s.sens_perm[0] = torch.arange(16, dtype=torch.int32)
    pb_s.inv_mot_perm[0] = torch.arange(4, dtype=torch.int32)

    # Check exact activation semantics on right-wall motors M0 (positive drive) & M1 (negative drive) at tick 2
    for act_m in ("bitanh", "postanh", "lif"):
        o2 = v3.run_v3_rollout(
            d_syn, pb_s, body_mode="jelly", act_mode=act_m, trace_mode="state", plast_mode="hand",
            plastic=False, total_ticks=2, return_final_state=True, backend="torch",
        )
        h_m0 = float(o2["final_state"]["h"][0, n_syn].item())
        h_m1 = float(o2["final_state"]["h"][0, n_syn + 1].item())
        u_m0 = float(o2["final_state"]["u"][0, n_syn].item())
        if act_m == "bitanh":
            assert h_m0 > 0.5 and h_m1 < -0.5
        elif act_m == "postanh":
            assert 0.5 < h_m0 < 1.0 and h_m1 == 0.0
        else:  # lif
            assert h_m0 == 1.0 and u_m0 == 0.0 and h_m1 == 0.0

    # Check ablate_inhib on M0 (Inhib neuron!) -> mid 2 Inhib feedback vs muscle readout m_0
    o_on = v3.run_v3_rollout(
        d_syn, pb_s, body_mode="jelly", act_mode="postanh", trace_mode="state", plast_mode="hand",
        plastic=False, ablate_inhib=False, total_ticks=3, return_final_state=True, return_traj_stride=1, backend="torch",
    )
    o_off = v3.run_v3_rollout(
        d_syn, pb_s, body_mode="jelly", act_mode="postanh", trace_mode="state", plast_mode="hand",
        plastic=False, ablate_inhib=True, total_ticks=3, return_final_state=True, return_traj_stride=1, backend="torch",
    )
    # Muscle m_0 STILL directly reads M0 (an Inhib neuron!) -> identical non-zero motor tension on tick 1 & 2!
    assert float(o_on["traj"]["m_log"][0, 1, 0].item()) > 0.5
    assert float((o_on["traj"]["m_log"][0, :, 0] - o_off["traj"]["m_log"][0, :, 0]).abs().max().item()) == 0.0
    # Meanwhile M0->mid2 Inhib feedback WAS ablated, so mid 2 membrane potential strictly increases!
    assert float(o_off["final_state"]["u"][0, 2].item()) > float(o_on["final_state"]["u"][0, 2].item()) + 1.0

    # (E) Dale Inhib negative eligibility trace sign (`sgn_r = -1`) on BOTH mid and right-wall motor nodes
    d_tr = _clone_dev_bufs(d_syn)
    nb_t = d_tr["nb_pk"].clone()
    w_t = d_tr["W0"].clone()
    # Connect mid 3 and motor 2 (n_syn+2) to Exc mid 0 (slot 0) and Inhib mid 1 (slot 1) with positive net drive
    for j_tgt in (3, n_syn + 2):
        nb_t[0, j_tgt, 0] = exc_hi | (v3.V3_P_SENS + 0)
        w_t[0, j_tgt, 0] = 2.0
        nb_t[0, j_tgt, 1] = inh_hi | (v3.V3_P_SENS + 1)
        w_t[0, j_tgt, 1] = 0.5
    d_tr["nb_pk"] = nb_t.contiguous()
    d_tr["W0"] = w_t.contiguous()
    p4_tr = d_tr["n_p4"].clone()
    p4_tr[:, :, 1] = 0.0  # zero eta_w to isolate exact eligibility trace sign without modifying weights
    d_tr["n_p4"] = p4_tr.contiguous()
    for act_m in ("bitanh", "postanh", "lif"):
        o_tr = v3.run_v3_rollout(
            d_tr, pb_s, body_mode="jelly", act_mode=act_m, trace_mode="state", plast_mode="hand",
            plastic=True, total_ticks=2, return_final_state=True, backend="torch",
        )
        for j_tgt in (3, n_syn + 2):
            e_exc = float(o_tr["final_state"]["e"][0, j_tgt, 0].item())
            e_inh = float(o_tr["final_state"]["e"][0, j_tgt, 1].item())
            assert e_exc > 0.1 and e_inh < -0.1, (act_m, j_tgt, e_exc, e_inh)
            assert abs(e_exc + e_inh) < 1e-6, (act_m, j_tgt, e_exc, e_inh)


# ---------------------------------------------------------------------------
# 4. PondWorld Inversion-Twin Theorem, SplitMix32 & Energy Conservation Law
# ---------------------------------------------------------------------------

def test_v3_pond_inversion_twin_theorem_splitmix32_and_conservation_law() -> None:
    dev = torch.device("cpu")

    # (A) Inversion-Twin Theorem: across jelly/fish x BiTanh/PosTanh/LIF x hand/mlp random W0,
    #     no_plast has BIT-EXACT identical trajectory on (w, w*), field rewards cancel to exact 0.0,
    #     and average total score is strictly <= 0.0 (== -eff_mean).
    seeds = [5201, 5202, 5203, 5204]
    n_mid = 64
    for body_id, body_name in ((pond.V3_BODY_JELLY, "jelly"), (pond.V3_BODY_FISH, "fish")):
        pb_w = pond.build_v3_pond_batch(seeds, body_mode=body_id, total_ticks=60, polarities=[1.0, -1.0, 1.0, -1.0], device=dev)
        pb_w_star = pond.flip_pond_batch_polarity(pb_w)
        assert bool((pb_w.s0_val == -pb_w_star.s0_val).all().item())
        for act_m in ("bitanh", "postanh", "lif"):
            pl_m = "mlp" if act_m == "lif" else "hand"
            gs = _make_rich_v3_genomes(n=4, act_mode=act_m, plast_mode=pl_m, seed=4001 + body_id * 10)
            db = v3.develop_v3_batch(
                gs, birth_seeds=[11, 12, 13, 14], n_mid=n_mid, body_mode=body_id, act_mode=act_m, plast_mode=pl_m, device=dev
            )
            rw = v3.run_v3_rollout(
                db, pb_w, body_mode=body_id, act_mode=act_m, trace_mode="diff", plast_mode=pl_m,
                plastic=False, total_ticks=60, return_rew_trace=True, return_final_state=True, backend="torch",
            )
            rws = v3.run_v3_rollout(
                db, pb_w_star, body_mode=body_id, act_mode=act_m, trace_mode="diff", plast_mode=pl_m,
                plastic=False, total_ticks=60, return_rew_trace=True, return_final_state=True, backend="torch",
            )
            tag = f"{body_name}/{act_m}"
            ps_w = rw["final_state"]["pond_state"]
            ps_ws = rws["final_state"]["pond_state"]
            assert float((ps_w["x"] - ps_ws["x"]).abs().max().item()) == 0.0, tag
            assert float((ps_w["y"] - ps_ws["y"]).abs().max().item()) == 0.0, tag
            assert float((ps_w["th"] - ps_ws["th"]).abs().max().item()) == 0.0, tag
            assert float((ps_w["cx"] - ps_ws["cx"]).abs().max().item()) == 0.0, tag
            assert float((ps_w["E"] - ps_ws["E"]).abs().max().item()) == 0.0, tag
            assert float((rw["eff_mean"] - rws["eff_mean"]).abs().max().item()) == 0.0, tag
            assert float((rw["food_sum"] - rws["pois_sum"]).abs().max().item()) == 0.0, tag
            assert float((rw["pois_sum"] - rws["food_sum"]).abs().max().item()) == 0.0, tag

            # Average total score over (w, w*) == -eff_mean <= 0.0 (field reward cancels to exact 0.0!)
            avg_total = 0.5 * (rw["j_life"] + rws["j_life"])
            assert float((avg_total + rw["eff_mean"]).abs().max().item()) < 1e-6, tag
            assert float(avg_total.max().item()) <= 1e-7, tag
            # Confirm non-vacuous movement (effort > 0 -> strictly negative total score)
            assert float(rw["eff_mean"].max().item()) > 0.0 and float(avg_total.min().item()) < 0.0, tag

    # (B) SplitMix32 exact bit-level formula & batch parity
    for w_seed in (0, 1, 5201, 0x12345678, 0xDEADBEEF):
        for cnt in (0, 1, 17, 1023):
            z0 = (w_seed * 0x9E3779B9 + cnt * 0x7F4A7C15) & 0xFFFFFFFF
            z1 = ((z0 ^ (z0 >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
            z2 = ((z1 ^ (z1 >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
            z3 = (z2 ^ (z2 >> 16)) & 0xFFFFFFFF
            u_ref = float(z3 >> 8) / float(1 << 24)
            assert pond.splitmix32_hash_u32(w_seed, cnt) == z3
            next_cnt, u_got = pond.splitmix32_step_u32(w_seed, cnt)
            assert next_cnt == cnt + 1
            assert u_got == u_ref
            assert 0.0 <= u_got < 1.0
    ws_t = torch.tensor([5201, 5202, 12345], dtype=torch.int32)
    rc_t = torch.tensor([0, 5, 31], dtype=torch.int32)
    nxt_t, u_bat = pond.splitmix32_step_batch_u32(ws_t, rc_t)
    for i in range(3):
        nc_i, u_i = pond.splitmix32_step_u32(int(ws_t[i].item()), int(rc_t[i].item()))
        assert int(nxt_t[i].item()) == nc_i and float(u_bat[i].item()) == u_i

    # (C) Initial geometry, C^1 quartic conservation law dE = -kappa_eat * R_m, season zero-sum, fog period & Zone 3 L1
    pb_geo = pond.build_v3_pond_batch(list(pond.V3_EVAL_WORLD_SEEDS), body_mode=pond.V3_BODY_JELLY, device=dev)
    assert float(pb_geo.init_cx.abs().max().item()) <= 0.74 + 1e-6
    assert float(pb_geo.init_cy.abs().max().item()) <= 0.74 + 1e-6
    radii = torch.sqrt(pb_geo.init_cx ** 2 + pb_geo.init_cy ** 2)
    assert float(radii.min().item()) >= 0.50 - 1e-5 and float(radii.max().item()) <= 0.74 + 1e-5
    # Exact paired inversion symmetry c_m + c_{m+3} == 0
    assert float((pb_geo.init_cx[:, :3] + pb_geo.init_cx[:, 3:]).abs().max().item()) == 0.0
    assert float((pb_geo.init_cy[:, :3] + pb_geo.init_cy[:, 3:]).abs().max().item()) == 0.0

    # u_season exact zero integral over 0..7199
    t_all = torch.arange(pond.V3_T_TOTAL, dtype=torch.long)
    u_seas = pond.u_season_at(t_all[:, None], pb_geo.s2_bounds[None, :, :])  # or per-tick
    assert abs(float(u_seas.sum(dim=0).abs().max().item())) < 1e-4

    # v_fog exact 72 clear / 8 fade-in / 32 dark / 8 fade-out per 120-tick cycle
    phi0 = torch.zeros((1,), dtype=torch.int32)
    t_120 = torch.arange(120, dtype=torch.long)
    vf = torch.stack([pond.v_fog_at(int(t), phi0)[0] for t in t_120])
    assert bool((vf[:72] == 1.0).all().item())
    assert bool(((vf[72:80] > 0.0) & (vf[72:80] < 1.0)).all().item())
    assert bool((vf[80:112] == 0.0).all().item())
    assert bool(((vf[112:120] > 0.0) & (vf[112:120] < 1.0)).all().item())

    # Conservation law dE_m == -0.030 * R_m inside R_eat=0.48, and exact 0.0 outside d >= 0.48!
    pb_c = pond.build_v3_pond_batch([5201], body_mode=pond.V3_BODY_JELLY, total_ticks=10, polarities=[1.0], device=dev)
    pb_c.init_cx[0] = torch.tensor([0.20, 0.48, 0.65, -0.65, -0.65, -0.65], dtype=torch.float32)
    pb_c.init_cy[0] = torch.tensor([0.00, 0.00, 0.00, 0.00, 0.30, -0.30], dtype=torch.float32)
    pb_c.init_E[0] = torch.ones(6, dtype=torch.float32)
    w_con = pond.PondWorld(pb_c)
    obs0 = w_con.obs()
    # Zone 3 L1 == 2.0 (invariant under Zone 3 internal permutation)
    assert abs(float(obs0[0, 12:16].sum().item()) - 2.0) < 1e-6
    e_before = w_con.E.clone()
    r0, _ = w_con.step(torch.zeros((1, 4), dtype=torch.float32))
    e_after = w_con.E.clone()
    dE = e_before[0] - e_after[0]
    expected_q0 = (1.0 - (0.20 ** 2) / (0.48 ** 2)) ** 2
    assert abs(float(r0[0].item()) - expected_q0) < 1e-6
    assert abs(float(dE[0].item()) - pond.V3_KAPPA_EAT * expected_q0) < 1e-6
    # Patches 1..5 are at d >= 0.48 -> strictly 0.0 depletion & 0.0 reward!
    assert float(dE[1:].abs().max().item()) == 0.0

    # (D) 3-actuator anti-cheat verification (`still == 0`, `blind_sat == -0.040`, `edge_camper <= 0.005`, `max|p| <= 1.0`)
    for body_id in (pond.V3_BODY_JELLY, pond.V3_BODY_FISH):
        pb_ac = pond.build_v3_pond_batch(
            [5201, 5202, 5203, 5204], body_mode=body_id, total_ticks=480,
            polarities=pond.balanced_polarities(4), device=dev,
        )
        for act_m in pond.V3_ACTUATORS:
            r_st = pond.run_pond_controller(pb_ac, "still", actuator=act_m, total_ticks=480)
            r_bs = pond.run_pond_controller(pb_ac, "blind_sat", actuator=act_m, total_ticks=480)
            r_ec = pond.run_pond_controller(pb_ac, "edge_camper", actuator=act_m, total_ticks=480)
            assert float(r_st["j_life"].mean().item()) == 0.0
            assert abs(float(r_bs["j_life"].mean().item()) - (-0.040)) < 1e-5
            assert float(r_ec["j_life"].mean().item()) <= 0.005, (body_id, act_m, r_ec["j_life"].mean().item())
            assert float(r_ec["max_abs_p"].max().item()) <= 1.0


# ---------------------------------------------------------------------------
# 5. All 24 Arms: Dark Room `omit_sens`, `dual_perm == 0.0` (+ `omit_ctx`), `tax_neg005`
# ---------------------------------------------------------------------------

def test_v3_all_24_arms_dark_room_dual_perm_with_omit_ctx_and_tax_neg005() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    n_ticks = 28
    rng = torch.Generator(device="cpu").manual_seed(20261214)
    # Arbitrary S_16 permutation that scrambles logical Zone 3 (12..15) across ALL physical ports!
    tau_s = torch.tensor([12, 5, 14, 0, 9, 13, 3, 7, 15, 2, 10, 4, 1, 8, 11, 6], dtype=torch.long)
    tau_m = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_tm = torch.argsort(tau_m)
    tis_gather = torch.cat([torch.arange(n_mid, dtype=torch.long), n_mid + inv_tm], dim=0)

    pb_by_body = {
        bm: pond.build_v3_pond_batch([5101, 5102], body_mode=bm, total_ticks=n_ticks, polarities=[1.0, -1.0], device=dev)
        for bm in (pond.V3_BODY_JELLY, pond.V3_BODY_FISH)
    }
    pb_perm_by_body = {
        bm: pond.permute_pond_batch_ports(pb_by_body[bm], tau_s, tau_m)
        for bm in (pond.V3_BODY_JELLY, pond.V3_BODY_FISH)
    }

    saw_m_fb_edges = False
    for arm in v3.ALL_V3_ARMS:
        sp = v3.parse_v3_arm(arm)
        _, b_id = v3.normalize_body_mode(sp.body_mode)
        pb = pb_by_body[b_id]
        pb_p = pb_perm_by_body[b_id]

        gs = _make_rich_v3_genomes(n=2, act_mode=sp.act_mode, plast_mode=sp.plast_mode, seed=5000)
        db = v3.develop_v3_batch(
            gs, birth_seeds=[101, 102], n_mid=n_mid, body_mode=b_id,
            act_mode=sp.act_mode, trace_mode=sp.trace_mode, plast_mode=sp.plast_mode, device=dev,
        )
        inv = _graph_invariants(db["nb_pk"][0], n_mid=n_mid)
        if inv["m_to_i_edges"] + inv["m_to_m_edges"] > 0:
            saw_m_fb_edges = True

        # (1) Dark room omit_sens: m == 0, pos == 0, r == 0, dW == 0 (strictly 0.0!)
        r_dk = v3.run_v3_rollout(
            db, pb, total_ticks=n_ticks, plastic=True, omit_sens=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        assert float(r_dk["final_state"]["h"].abs().max().item()) == 0.0, arm
        assert float(r_dk["final_state"]["u"].abs().max().item()) == 0.0, arm
        assert float(r_dk["max_abs_p"].abs().max().item()) == 0.0, arm
        assert float(r_dk["rew_trace"].abs().max().item()) == 0.0, arm
        assert float((r_dk["final_state"]["W"] - db["W0"]).abs().max().item()) == 0.0, arm

        # (2) Baseline rollout + strict bit-exact dual_perm == 0.0 (including M->I / M->M edges!)
        r_base = v3.run_v3_rollout(
            db, pb, total_ticks=n_ticks, plastic=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        db_p = v3.permute_v3_dev_bufs(db, tau_s=tau_s, tau_m=tau_m)
        r_dp = v3.run_v3_rollout(
            db_p, pb_p, total_ticks=n_ticks, plastic=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        assert float((r_base["final_state"]["pond_state"]["x"] - r_dp["final_state"]["pond_state"]["x"]).abs().max().item()) == 0.0, arm
        assert float((r_base["final_state"]["pond_state"]["y"] - r_dp["final_state"]["pond_state"]["y"]).abs().max().item()) == 0.0, arm
        assert float((r_base["rew_trace"] - r_dp["rew_trace"]).abs().max().item()) == 0.0, arm
        assert float((r_base["final_state"]["h"][:, tis_gather] - r_dp["final_state"]["h"]).abs().max().item()) == 0.0, arm
        assert float((r_base["final_state"]["W"][:, tis_gather, :] - r_dp["final_state"]["W"]).abs().max().item()) == 0.0, arm

        # (3) dual_perm + omit_ctx == 0.0 (proves omit_ctx masks PRE-permutation logical Zone 3!)
        r_ctx = v3.run_v3_rollout(
            db, pb, total_ticks=n_ticks, plastic=True, omit_ctx=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        r_ctx_dp = v3.run_v3_rollout(
            db_p, pb_p, total_ticks=n_ticks, plastic=True, omit_ctx=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        assert float((r_ctx["rew_trace"] - r_ctx_dp["rew_trace"]).abs().max().item()) == 0.0, arm
        assert float((r_ctx["final_state"]["W"][:, tis_gather, :] - r_ctx_dp["final_state"]["W"]).abs().max().item()) == 0.0, arm

        # (4) tax_neg005 exact shift invariance from t = 0 (first-tick r_bar(0) = r_plast(0) -> delta'(0) == 0.0)
        r_t0_base = v3.run_v3_rollout(
            db, pb, total_ticks=1, plastic=True, tax_offset=0.0, return_final_state=True, backend="torch"
        )
        r_t0_tax = v3.run_v3_rollout(
            db, pb, total_ticks=1, plastic=True, tax_offset=-0.05, return_final_state=True, backend="torch"
        )
        assert float((r_t0_base["final_state"]["W"] - r_t0_tax["final_state"]["W"]).abs().max().item()) == 0.0, arm

        r_tax = v3.run_v3_rollout(
            db, pb, total_ticks=n_ticks, plastic=True, tax_offset=-0.05,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        assert float((r_base["final_state"]["W"] - r_tax["final_state"]["W"]).abs().max().item()) < 1e-5, arm
        assert float((r_base["rew_trace"] - r_tax["rew_trace"]).abs().max().item()) < 1e-5, arm

    assert saw_m_fb_edges, "Expected M->I / M->M feedback edges in dual_perm test brains"


# ---------------------------------------------------------------------------
# 6. All 10 Paired Causal Ablations (`zero_h_fog`, `no_fog`, `shuf_rew`, ...)
# ---------------------------------------------------------------------------

def test_v3_all_10_ablations_zero_h_fog_no_fog_shuf_rew_and_evaluate_full() -> None:
    dev = torch.device("cpu")
    n_mid = 64

    # (A) Mechanism checks on individual switches, especially `zero_h_fog`, `no_fog`, `shuf_rew`, `freeze_mid_plast`
    gs = _make_rich_v3_genomes(n=2, act_mode="bitanh", plast_mode="hand", seed=6161)
    db = v3.develop_v3_batch(gs, birth_seeds=[51, 52], n_mid=n_mid, body_mode="jelly", act_mode="bitanh", plast_mode="hand", device=dev)
    pb = pond.build_v3_pond_batch([5201, 5202], body_mode=pond.V3_BODY_JELLY, total_ticks=120, polarities=[1.0, -1.0], device=dev)
    pb.phi_fog[:] = 0  # Dark fog strictly begins at t = 80 (triggered at end of t = 79)!

    # zero_h_fog: at t_done = 80, mid u/h/p must be strictly 0.0, while W, e, and motor wall remain untouched!
    r_z80_on = v3.run_v3_rollout(
        db, pb, total_ticks=80, plastic=True, zero_h_fog=True, return_final_state=True, backend="torch"
    )
    r_z80_off = v3.run_v3_rollout(
        db, pb, total_ticks=80, plastic=True, zero_h_fog=False, return_final_state=True, backend="torch"
    )
    fs_on = r_z80_on["final_state"]
    fs_off = r_z80_off["final_state"]
    assert float(fs_on["u"][:, :n_mid].abs().max().item()) == 0.0
    assert float(fs_on["h"][:, :n_mid].abs().max().item()) == 0.0
    assert float(fs_on["p"][:, v3.V3_P_SENS : v3.V3_P_SENS + n_mid].abs().max().item()) == 0.0
    # Baseline had non-zero mid state at t = 80, and zero_h_fog preserved W, e, and right-wall motors!
    assert float(fs_off["h"][:, :n_mid].abs().max().item()) > 1e-3
    assert float((fs_on["W"] - fs_off["W"]).abs().max().item()) == 0.0
    assert float((fs_on["e"] - fs_off["e"]).abs().max().item()) == 0.0
    assert float((fs_on["h"][:, n_mid:] - fs_off["h"][:, n_mid:]).abs().max().item()) == 0.0

    # Continuing into fog (t = 0..100), zero_h_fog diverges from baseline
    r_base_100 = v3.run_v3_rollout(
        db, pb, total_ticks=100, plastic=True, return_rew_trace=True, return_final_state=True, backend="torch"
    )
    r_zhf_100 = v3.run_v3_rollout(
        db, pb, total_ticks=100, plastic=True, zero_h_fog=True, return_final_state=True, backend="torch"
    )
    assert float((r_zhf_100["final_state"]["h"] - r_base_100["final_state"]["h"]).abs().max().item()) > 1e-4

    # no_fog: keeps odor channels active inside dark window [80, 100), diverging from foggy baseline
    r_nf_100 = v3.run_v3_rollout(
        db, pb, total_ticks=100, plastic=True, no_fog=True, return_final_state=True, backend="torch"
    )
    assert float((r_nf_100["final_state"]["h"] - r_base_100["final_state"]["h"]).abs().max().item()) > 1e-4

    # shuf_rew: externally shuffled reward alters W while pond physics still compute true rewards
    r_shuf = -r_base_100["rew_trace"].clone() + 0.25
    r_sr = v3.run_v3_rollout(
        db, pb, total_ticks=100, plastic=True, r_shuf_ext=r_shuf, return_final_state=True, backend="torch"
    )
    assert float((r_sr["final_state"]["W"] - r_base_100["final_state"]["W"]).abs().max().item()) > 1e-4

    # freeze_mid_plast: mid W frozen == 0.0 diff while motor W updates!
    r_fm = v3.run_v3_rollout(
        db, pb, total_ticks=40, plastic=True, freeze_mid_plast=True, return_final_state=True, backend="torch"
    )
    assert float((r_fm["final_state"]["W"][:, :n_mid, :] - db["W0"][:, :n_mid, :]).abs().max().item()) == 0.0
    assert float((r_fm["final_state"]["W"][:, n_mid:, :] - db["W0"][:, n_mid:, :]).abs().max().item()) > 1e-5

    # (B) Full `evaluate_v3_full` CPU smoke covering ALL 10 ablations, stats, traj_snapshot, adult_convergence, f_plast_audit
    expected_10 = (
        "no_plast", "shuf_rew", "omit_sens", "omit_ctx", "no_fog",
        "zero_h_fog", "freeze_mid_plast", "euclid_topo", "ablate_inhib", "tax_neg005",
    )
    assert v3.V3_ABLATIONS == expected_10

    g_hand = _make_rich_v3_genomes(n=1, act_mode="postanh", plast_mode="hand", seed=6162)[0]
    g_mlp = _make_rich_v3_genomes(n=1, act_mode="bitanh", plast_mode="mlp", seed=6163)[0]
    for arm_name, g_one in (("v3_jelly_postanh_diff_hand", g_hand), ("v3_fish_bitanh_diff_mlp", g_mlp)):
        ev = v3.evaluate_v3_full(
            genome=g_one,
            arm=arm_name,
            eval_seeds=[5201, 5202],
            eval_reps=1,
            abl_reps=1,
            n_mid=48,
            total_ticks=120,
            run_ablations=True,
            run_live_diag=True,
            run_adult_conv=True,
            diag_ticks=48,
            traj_stride=12,
            traj_worlds=2,
            device=dev,
            backend="torch",
        )
        assert "ablations" in ev and set(ev["ablations"].keys()) == set(expected_10)
        for ak in expected_10:
            assert "j_life" in ev["ablations"][ak]
            assert "p_exact" in ev["ablations"][ak] and "p_holm" in ev["ablations"][ak]
        assert float(ev["ablations"]["omit_sens"]["j_life"]) == 0.0
        assert float(ev["ablations"]["tax_neg005"]["max_world_abs_diff"]) < 1e-5
        assert "traj_snapshot" in ev and "data" in ev["traj_snapshot"]
        assert "x" in ev["traj_snapshot"]["data"] and "m_log" in ev["traj_snapshot"]["data"]
        assert "adult_convergence" in ev and len(ev["adult_convergence"]) == 12
        assert "mot_dead_port_frac" in ev and "mot_types" in ev and "always_1_frac" in ev
        assert "f_plast_audit" in ev


# ---------------------------------------------------------------------------
# 7. 2x Extended Life, Cross-Body, Dynamic N_mid Scaling, 25% Lesion & Chunk Parity
# ---------------------------------------------------------------------------

def test_v3_extended_life_cross_body_scaling_lesion_and_chunk_parity() -> None:
    dev = torch.device("cpu")

    # (A) 2x Extended Life season wrap across t = 7199 -> 7200 (T = 14400)
    pb_wrap = pond.build_v3_pond_batch([5201, 5202], body_mode=pond.V3_BODY_JELLY, total_ticks=14400, polarities=[1.0, -1.0], device=dev)
    u_0 = pond.u_season_at(0, pb_wrap.s2_bounds)
    u_7200 = pond.u_season_at(7200 % pond.V3_T_TOTAL, pb_wrap.s2_bounds)
    assert float((u_0 - u_7200).abs().max().item()) == 0.0
    # Step a PondWorld across the 7199 -> 7200 boundary cleanly via init_state t_done=7198
    w_wrap = pond.PondWorld(pb_wrap)
    st_w = w_wrap.get_state()
    st_w["t_done"] = 7198
    w_wrap.load_state(st_w)
    for _ in range(4):
        r_step, info_step = w_wrap.step(torch.zeros((2, 4), dtype=torch.float32))
        assert bool(torch.isfinite(r_step).all().item())
    assert w_wrap.get_state()["t_done"] == 7202

    # (B) Chunk state continuation parity == 0.0 (crossing BOTH phi==80 zero_h_fog AND SplitMix32 respawn!)
    n_mid = 64
    gs2 = _make_rich_v3_genomes(n=2, act_mode="lif", plast_mode="mlp", seed=7171)
    db2 = v3.develop_v3_batch(gs2, birth_seeds=[21, 22], n_mid=n_mid, body_mode="fish", act_mode="lif", plast_mode="mlp", device=dev)
    pb_chk = pond.build_v3_pond_batch([5201, 5202], body_mode=pond.V3_BODY_FISH, total_ticks=96, polarities=[1.0, -1.0], device=dev)
    pb_chk.phi_fog[:] = 0
    pb_chk.init_cx[0, 0] = 0.0
    pb_chk.init_cy[0, 0] = 0.0
    pb_chk.init_E[0, 0] = 0.152  # guaranteed SplitMix32 respawn!

    r_full = v3.run_v3_rollout(
        db2, pb_chk, body_mode="fish", act_mode="lif", trace_mode="diff", plast_mode="mlp",
        plastic=True, zero_h_fog=True, total_ticks=96, return_rew_trace=True, return_final_state=True, backend="torch",
    )
    c1 = v3.run_v3_rollout(
        db2, pb_chk, body_mode="fish", act_mode="lif", trace_mode="diff", plast_mode="mlp",
        plastic=True, zero_h_fog=True, total_ticks=80, return_rew_trace=True, return_final_state=True, backend="torch",
    )
    c2 = v3.run_v3_rollout(
        db2, pb_chk, body_mode="fish", act_mode="lif", trace_mode="diff", plast_mode="mlp",
        plastic=True, zero_h_fog=True, total_ticks=16, init_state=c1["final_state"],
        return_rew_trace=True, return_final_state=True, backend="torch",
    )
    assert float(r_full["patches_depleted"][0].item()) >= 1.0
    assert float((c2["j_life"] - r_full["j_life"]).abs().max().item()) == 0.0
    assert float((torch.cat([c1["rew_trace"], c2["rew_trace"]], dim=1) - r_full["rew_trace"]).abs().max().item()) == 0.0
    for fk in ("u", "h", "p", "e", "W", "r_bar"):
        assert float((c2["final_state"][fk] - r_full["final_state"][fk]).abs().max().item()) == 0.0, fk
    for pk in ("x", "y", "vx", "vy", "th", "om", "cx", "cy", "E"):
        assert float((c2["final_state"]["pond_state"][pk] - r_full["final_state"]["pond_state"][pk]).abs().max().item()) == 0.0, pk

    # (C) 25% middle-layer lesion semantics: lesioned nodes stay strictly u=h=p=e=0 and W==W0
    l_mask = torch.zeros((2, n_mid), dtype=torch.bool)
    l_mask[:, : n_mid // 4] = True
    r_les = v3.run_v3_rollout(
        db2, pb_chk, body_mode="fish", act_mode="lif", trace_mode="diff", plast_mode="mlp",
        plastic=True, lesion_mask=l_mask, total_ticks=32, return_final_state=True, backend="torch",
    )
    fs_l = r_les["final_state"]
    assert float(fs_l["u"][:, : n_mid // 4].abs().max().item()) == 0.0
    assert float(fs_l["h"][:, : n_mid // 4].abs().max().item()) == 0.0
    assert float(fs_l["p"][:, v3.V3_P_SENS : v3.V3_P_SENS + n_mid // 4].abs().max().item()) == 0.0
    assert float(fs_l["e"][:, : n_mid // 4, :].abs().max().item()) == 0.0
    assert float((fs_l["W"][:, : n_mid // 4, :] - db2["W0"][:, : n_mid // 4, :]).abs().max().item()) == 0.0

    # (D) Dynamic brain scaling N_mid in {192, 384, 768, 1152} across hand & mlp
    pb_sc = pond.build_v3_pond_batch([5201], body_mode=pond.V3_BODY_JELLY, total_ticks=6, polarities=[1.0], device=dev)
    for pl_m in ("hand", "mlp"):
        g_sc = _make_rich_v3_genomes(n=1, act_mode="bitanh", plast_mode=pl_m, seed=7172)
        for nm in (192, 384, 768, 1152):
            db_sc = v3.develop_v3_batch(
                g_sc, birth_seeds=[101], n_mid=nm, body_mode="jelly", act_mode="bitanh", plast_mode=pl_m, device=dev
            )
            assert db_sc["nb_pk"].shape == (1, nm + 4, 12)
            assert db_sc["node_type"].shape == (1, nm + 4)
            inv = _graph_invariants(db_sc["nb_pk"][0], n_mid=nm)
            assert inv["s_to_m_shortcuts"] == 0 and inv["self_loops"] == 0 and inv["s_out_min"] >= 1
            out_sc = v3.run_v3_rollout(
                db_sc, pb_sc, body_mode="jelly", act_mode="bitanh", trace_mode="diff", plast_mode=pl_m,
                plastic=True, total_ticks=6, return_final_state=True, backend="torch",
            )
            assert out_sc["final_state"]["h"].shape == (1, nm + 4)
            assert bool(torch.isfinite(out_sc["final_state"]["W"]).all().item())

    # (E) `run_v3_extra_exams` full CPU smoke (brain_scaling, cross_body jelly<->fish, extended_life, lesion_25)
    g_ex = _make_rich_v3_genomes(n=1, act_mode="bitanh", plast_mode="hand", seed=7173)[0]
    ex_j = v3.run_v3_extra_exams(
        genome=g_ex,
        arm="v3_jelly_bitanh_diff_hand",
        eval_seeds=[5201, 5202],
        eval_reps=1,
        n_mid=48,
        total_ticks=60,
        long_ticks=120,
        lesion_frac=0.25,
        scale_mids=(32, 48, 64),
        device=dev,
        backend="torch",
    )
    assert set(ex_j["brain_scaling"].keys()) == {"32", "48", "64"}
    assert ex_j["cross_body"]["source_body"] == "jelly" and ex_j["cross_body"]["target_body"] == "fish"
    assert ex_j["extended_life"]["total_ticks"] == 120
    assert ex_j["lesion_25"]["lesion_frac"] == 0.25


# ---------------------------------------------------------------------------
# 8. `meta4i_v3(d_idx=None, build_stream_fn=...)` Affine Invariance & Zero Clamp
# ---------------------------------------------------------------------------

def test_v3_meta4i_v3_d_idx_none_zero_clamp_build_stream_fn_and_affine_invariance() -> None:
    rng_w = torch.Generator(device="cpu").manual_seed(2026)

    # (A) Whole-block protection for 150D (1,2) and 210D (1,2,3) under crossover & DE with d_idx=None
    for plast_mode, blocks, whole_blocks in (
        ("hand", v3.V3_HAND_BLOCKS, v3.V3_HAND_WHOLE_BLOCKS),
        ("mlp", v3.V3_MLP_BLOCKS, v3.V3_MLP_WHOLE_BLOCKS),
    ):
        lo, hi = v3.make_wide_v3_bounds(act_mode="bitanh", plast_mode=plast_mode)
        scale_std = v9_ga.make_bounds_scale(lo, hi)
        xs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng_w)
        p1, p2, r1, r2 = xs[0], xs[1], xs[2], xs[3]

        for trial in range(12):
            child = v9_ga.ga_crossover_blocks(
                p1, p2, block_slices=blocks, whole_block_indices=whole_blocks, rng=rng_w
            )
            for bi in whole_blocks:
                sl = blocks[bi]
                eq1 = float((child[sl] - p1[sl]).abs().max().item()) == 0.0
                eq2 = float((child[sl] - p2[sl]).abs().max().item()) == 0.0
                assert eq1 or eq2, f"{plast_mode} whole block {bi} broken on trial {trial}"

        rng_a = torch.Generator(device="cpu").manual_seed(4242)
        rng_b = torch.Generator(device="cpu").manual_seed(4242)
        de_a = v9_ga.ga_de_step_v3(
            p1, p2, r1, r2, scale_std=scale_std, block_slices=blocks,
            whole_block_indices=whole_blocks, d_idx=None, rng=rng_a,
        )
        de_b = v9_ga.ga_de_step_v3(
            p1, p2, r1 + 50.0, r2 - 50.0, scale_std=scale_std, block_slices=blocks,
            whole_block_indices=whole_blocks, d_idx=None, rng=rng_b,
        )
        for bi in whole_blocks:
            sl = blocks[bi]
            assert float((de_a[sl] - de_b[sl]).abs().max().item()) == 0.0, (plast_mode, bi)

    # (B) Zero hard clamping on g[0] (logit_lam_r) when d_idx=None (contrast with d_idx=0!)
    lo_m, hi_m = v3.make_wide_v3_bounds("lif", "mlp")
    scale_m = v9_ga.make_bounds_scale(lo_m, hi_m)
    x_cur = 0.5 * (lo_m + hi_m)
    x_pb = x_cur.clone()
    x_r1 = x_cur.clone()
    x_r2 = x_cur.clone()
    x_cur[0] = 20.0
    x_pb[0] = 28.0
    x_r1[0] = 35.0
    x_r2[0] = 5.0
    de_unbounded = v9_ga.ga_de_step_v3(
        x_cur, x_pb, x_r1, x_r2, scale_std=scale_m, block_slices=v3.V3_MLP_BLOCKS,
        whole_block_indices=v3.V3_MLP_WHOLE_BLOCKS, d_idx=None,
        rng=torch.Generator(device="cpu").manual_seed(999),
    )
    assert float(de_unbounded[0].item()) > float(hi_m[0].item()) + 15.0, (
        f"g[0] was unexpectedly clamped with d_idx=None: {de_unbounded[0].item()} vs hi={hi_m[0].item()}"
    )

    # (C) Exact `1000 * f + 500` affine invariance on 210D genome with `d_idx=None` & custom `build_stream_fn`
    target_vec = v3.make_zero_degen_v3_genome(plast_mode="mlp")
    target_vec[0] = 12.0  # outside init_high[0]=0.0 to also exercise zero hard-clamping inside meta4i_v3!
    stream_calls: list[tuple[int, list[int], str]] = []

    def _run_synthetic(a_scale: float, b_shift: float) -> tuple[torch.Tensor, dict[str, Any]]:
        def _build_pond(gen_i: int, seeds: list[int], split: str, era_len: int, device: torch.device) -> pond.PondBatch:
            stream_calls.append((int(gen_i), list(seeds), str(split)))
            pols = pond.balanced_polarities(len(seeds))
            assert sum(1 for p in pols if p > 0) == sum(1 for p in pols if p < 0)
            return pond.build_v3_pond_batch(seeds, body_mode=pond.V3_BODY_JELLY, total_ticks=era_len, polarities=pols, device=device)

        def _eval_fn(pop: torch.Tensor, st: pond.PondBatch, _bseeds: list[int], _gidx: int) -> torch.Tensor:
            assert isinstance(st, pond.PondBatch)
            raw = -((pop - target_vec[None, :]).pow(2).mean(dim=-1))
            return a_scale * raw + b_shift

        def _dec_sum(g_best: torch.Tensor, _sc: torch.Tensor) -> tuple[dict[str, Any], str]:
            return {"lam_r": float(v3.decode_v3_genomes(g_best)["lam_r"].item())}, "ok"

        return v9_ga.run_meta4i_v3(
            arm_tag="v3_mlp_210d_affine_test",
            banner_title="Celltype V3 210D Affine Test",
            world_tag="pond_jelly",
            train_seed=7,
            evo_gens=3,
            n_pop=16,
            n_dev=4,
            n_islands=2,
            migrate_every=2,
            era_len=16,
            init_low=lo_m,
            init_high=hi_m,
            block_slices=v3.V3_MLP_BLOCKS,
            core_block_indices=v3.V3_MLP_CORE_BLOCKS,
            whole_block_indices=v3.V3_MLP_WHOLE_BLOCKS,
            d_idx=None,
            device=torch.device("cpu"),
            state_out=None,
            log_every=10,
            val_dev_seeds=[10000, 10001, 10002, 10003],
            dynamic_dev_seeds_fn=v3.dynamic_dev_seeds,
            eval_batch_fn=_eval_fn,
            decode_summary_fn=_dec_sum,
            build_stream_fn=_build_pond,
        )

    g_raw, _ = _run_synthetic(1.0, 0.0)
    g_aff, _ = _run_synthetic(1000.0, 500.0)
    assert float((g_raw - g_aff).abs().max().item()) == 0.0
    assert any(c[0] == -1 for c in stream_calls) and any(c[0] == 0 for c in stream_calls)

    # Confirm train_v3_arm defaults to evo_gens=1280 and calls run_meta4i_v3 with d_idx=None & build_stream_fn
    train_sig = inspect.signature(v3.train_v3_arm)
    assert int(train_sig.parameters["evo_gens"].default) == 1280
    train_src = inspect.getsource(v3.train_v3_arm)
    assert "d_idx=None" in train_src and "build_stream_fn=" in train_src


# ---------------------------------------------------------------------------
# 9. `presets` / `runner` 24-Arm Parser, Body Filters, Top-K, Packer & Summary
# ---------------------------------------------------------------------------

def test_v3_g4_24arm_parser_body_filters_topk_packer_and_offline_summary(tmp_path: Path) -> None:
    # (A) 24-arm list & alias parser
    assert len(presets.V3_ALL_24_ARMS) == 24
    assert set(presets.V3_ALL_24_ARMS) == set(v3.ALL_V3_ARMS)
    assert int(presets.V3_DEFAULT_EVO_GENS) == 1280
    assert int(presets.get_preset("v3").evo_gens) == 1280

    assert len(presets.parse_v3_arms_spec("all")) == 24
    assert len(presets.parse_v3_arms_spec("24")) == 24
    j_arms = presets.parse_v3_arms_spec("jelly")
    f_arms = presets.parse_v3_arms_spec("fish")
    assert len(j_arms) == 12 and all("_jelly_" in a for a in j_arms)
    assert len(f_arms) == 12 and all("_fish_" in a for a in f_arms)
    assert set(j_arms + f_arms) == set(presets.V3_ALL_24_ARMS)
    assert presets.parse_v3_arms_spec("half1") == j_arms
    assert presets.parse_v3_arms_spec("half2") == f_arms

    h_arms = presets.parse_v3_arms_spec("hand")
    m_arms = presets.parse_v3_arms_spec("mlp")
    assert len(h_arms) == 12 and all(a.endswith("_hand") for a in h_arms)
    assert len(m_arms) == 12 and all(a.endswith("_mlp") for a in m_arms)
    assert len(presets.parse_v3_arms_spec("jelly_hand")) == 6
    assert len(presets.parse_v3_arms_spec("fish_mlp")) == 6
    assert len(presets.parse_v3_arms_spec("lif")) == 8 and all("_lif_" in a for a in presets.parse_v3_arms_spec("lif"))
    assert len(presets.parse_v3_arms_spec("diff")) == 12 and len(presets.parse_v3_arms_spec("state")) == 12
    assert presets.parse_v3_arms_spec("v3_fish_lif_state_mlp,v3_jelly_bitanh_diff_hand,v3_fish_lif_state_mlp") == [
        "v3_fish_lif_state_mlp",
        "v3_jelly_bitanh_diff_hand",
    ]
    assert presets.parse_arms_spec("v3", "jelly") == j_arms
    with pytest.raises(ValueError):
        presets.parse_v3_arms_spec("v3_unknown_arm")

    # (B) Per-body Top-K selection: jelly Top-2 + fish Top-2 when all present; Top-2 when single body
    mock_lb = [
        {"arm": "v3_jelly_bitanh_diff_mlp", "body": "jelly", "best_seed": 0, "j_life": 0.25},
        {"arm": "v3_jelly_bitanh_diff_hand", "body": "jelly", "best_seed": 0, "j_life": 0.21},
        {"arm": "v3_jelly_postanh_diff_mlp", "body": "jelly", "best_seed": 0, "j_life": 0.19},
        {"arm": "v3_fish_bitanh_diff_mlp", "body": "fish", "best_seed": 0, "j_life": 0.22},
        {"arm": "v3_fish_lif_diff_mlp", "body": "fish", "best_seed": 0, "j_life": 0.18},
        {"arm": "v3_fish_postanh_state_hand", "body": "fish", "best_seed": 0, "j_life": 0.12},
    ]
    w_all = runner._select_top_k_extra_winners(mock_lb, top_k_per_body=2, preset_id="v3")
    assert [w["arm"] for w in w_all] == [
        "v3_jelly_bitanh_diff_mlp",
        "v3_jelly_bitanh_diff_hand",
        "v3_fish_bitanh_diff_mlp",
        "v3_fish_lif_diff_mlp",
    ]
    w_jelly = runner._select_top_k_extra_winners([r for r in mock_lb if r["body"] == "jelly"], top_k_per_body=2, preset_id="v3")
    assert [w["arm"] for w in w_jelly] == ["v3_jelly_bitanh_diff_mlp", "v3_jelly_bitanh_diff_hand"]
    w_fish = runner._select_top_k_extra_winners([r for r in mock_lb if r["body"] == "fish"], top_k_per_body=2, preset_id="v3")
    assert [w["arm"] for w in w_fish] == ["v3_fish_bitanh_diff_mlp", "v3_fish_lif_diff_mlp"]

    # (C) Minimal self-contained pack closure: includes all V3 + transitive deps, zero tests/secrets
    repo_root = io_utils._resolve_repo_root(allow_extract=False)
    pack_files = runner.collect_minimal_evo_files("v3", repo_root)
    for req in (
        "experiments/evo/worlds/pond_v3.py",
        "experiments/evo/brains/celltype_v3.py",
        "experiments/evo/brains/celltype_v3_kernel.py",
        "experiments/evo/brains/celltype_v2_kernel.py",
        "experiments/evo/presets.py",
        "experiments/evo/runner.py",
        "experiments/genomic_agent/mac_ns_v9_ga.py",
    ):
        assert req in pack_files, f"Missing {req} from minimal pack closure"
    assert all("test_" not in p and "/tests/" not in p and not p.endswith("_test.py") for p in pack_files)
    io_utils.assert_no_secrets_in_files(repo_root, pack_files)

    # (D) Offline CPU `--mode summary` rebuild + leaderboard formatting on tmp_path
    runs_dir = tmp_path / "v3_runs"
    runs_dir.mkdir(parents=True)
    for arm, jl, s0, s1, s2, fog in (
        ("v3_jelly_bitanh_diff_mlp", 0.2410, 0.26, 0.24, 0.22, 0.18),
        ("v3_fish_lif_state_mlp", 0.1950, 0.21, 0.19, 0.18, 0.14),
    ):
        res_doc = {
            "arm": arm,
            "j_life": jl,
            "summary": {
                "j_life": {"mean": jl},
                "s0_score": {"mean": s0},
                "s1_score": {"mean": s1},
                "s2_score": {"mean": s2},
                "revisit_240": {"mean": 0.17},
                "fog_score": {"mean": fog},
                "clear_score": {"mean": 0.27},
            },
            "firing_density": 0.22,
            "always_1_frac": 0.01,
            "mot_dead_port_frac": 0.0,
            "ablations": {
                "no_plast": {"j_life": -0.002},
                "omit_sens": {"j_life": 0.0},
                "omit_ctx": {"j_life": 0.15},
                "zero_h_fog": {"j_life": 0.16},
                "freeze_mid_plast": {"j_life": 0.05},
                "ablate_inhib": {"j_life": 0.11},
            },
        }
        (runs_dir / f"{arm}_s0_results.json").write_text(json.dumps(res_doc), encoding="utf-8")
    (runs_dir / "v3_jelly_bitanh_diff_mlp_s0_extra_exams.json").write_text(
        json.dumps(
            {
                "brain_scaling": {"384": {"j_life": 0.21}, "768": {"j_life": 0.24}, "1152": {"j_life": 0.25}},
                "cross_body": {"j_life": 0.13},
                "extended_life": {"j_life": 0.23},
                "lesion_25": {"j_life": 0.19},
            }
        ),
        encoding="utf-8",
    )

    rc = runner.main(["--mode", "summary", "--preset", "v3", "--runs-dir", str(runs_dir), "--arms", "all", "--seeds", "0"])
    assert rc == 0
    sum_p = runs_dir / "celltype_v3_g4_summary.json"
    assert sum_p.is_file()
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    assert summary["schema"] == "celltype_v3_g4_summary_v1"
    assert len(summary["leaderboard"]) == 2
    assert summary["leaderboard"][0]["arm"] == "v3_jelly_bitanh_diff_mlp"
    assert len(summary["leaderboard_by_body"]["jelly"]) == 1
    assert len(summary["leaderboard_by_body"]["fish"]) == 1
    assert "v3_jelly_bitanh_diff_mlp_s0" in summary["top_k_extra_exams"]
    lb_txt = "\n".join(runner._format_leaderboard_lines(summary, preset_id="v3"))
    assert "v3_jelly_bitanh_diff_mlp" in lb_txt and "v3_fish_lif_state_mlp" in lb_txt and "cross_body=0.1300" in lb_txt

    # (E) Repo registrations in suite_builders & check_docs
    assert "experiments/evo/tests/test_brain_v3.py" in suite_builders.DEFAULT_PYTEST_TARGETS
    assert "docs/experiments/06-celltype-graph/celltype-graph-v3.md" in check_docs.REQUIRED
