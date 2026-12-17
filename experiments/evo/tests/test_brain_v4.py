"""Offline pure-CPU regression unit tests for Celltype Graph V4 (experiments.evo.brains.celltype_v4):
- 183D unified genome layout (`BiTanh / PosTanh / LIF`), 4 contiguous blocks (`V4_WHOLE_BLOCKS == ()`),
  12-arm symmetric matrix (zero `hand` arms, zero `lam_r / lam_w`), and Section 4.2 wide bounds.
- Mode-1 3-way fine-grained crossover (`20% whole / 40% uniform / 40% BLX-0.30`), V0-V3 default
  backward compatibility (`gene_uniform_prob=0.0, whole_swap_prob=0.5`), full-183D continuous DE
  on Block 3 (`whole_block_indices=()`), and `run_meta4i_v3` `milestone_gens` / `milestone_cb`.
- 183D topology zero-degeneracy (`euclid_topo=True, zero_birth_mu=True`), 2D GRU quiet point,
  100% privilege-free right-wall motor differentiation, strict Dale `W >= 0` (including `M->I / M->M`),
  and signed `Sens` edges (`W < 0` allowed).
- Pure-FP32 Cho-2014 vanilla 2D GRU single/multi-step left-associative numerical parity (`state` & `diff`,
  LIF `p_sens/p_mid` EMA + hard reset, zero `r_bar`, linear `s_W` target scaling without entering `tanh`),
  Theorem 1 convex-hull boundedness (`|e| < 1`, `|W| <= max(|W0|, s_W)`), Theorem 2 dark room
  (`omit_sens == 0.0` across all 12 arms even with large drift biases), and Theorem 3 (`dual_perm == 0.0`
  + `no_plast` inversion-twin zero free lunch).
- Chunk continuation parity across `zero_h_fog` & SplitMix32 respawn, all 10 ablations (`freeze_mid_plast`,
  `ablate_inhib`, `lesion_mask`, `tax_neg005` non-zero sensitivity proving `r_bar` removal, ...),
  `compute_v4_gru2d_audit`, `compute_v4_adult_convergence_profile`, dynamic `n_mid` scaling, and
  `experiments.evo.presets` / `runner` parsers, bundle packer (zero test/secret files), and offline summary.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
import tarfile
from typing import Any

import pytest
import torch

from experiments.evo import io_utils, presets, runner
from experiments.evo.brains import celltype_v4 as v4
from experiments.evo.worlds import pond_v3 as pond
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga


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
    s_to_m_shortcuts = int((motor_src < v4.V4_P_SENS).sum().item())

    self_ids = torch.arange(
        v4.V4_P_SENS, v4.V4_P_SENS + n_tis, dtype=src_idx.dtype, device=src_idx.device
    )[:, None]
    self_loops = int((src_idx == self_ids).sum().item())

    mid_src = src_idx[:n_mid]
    s_out_counts = torch.bincount(
        mid_src[mid_src < v4.V4_P_SENS].reshape(-1).to(torch.long),
        minlength=v4.V4_P_SENS,
    )
    s_out_min = int(s_out_counts.min().item())
    m_to_i_edges = int((mid_src >= (v4.V4_P_SENS + n_mid)).sum().item())
    m_to_m_edges = int((motor_src >= (v4.V4_P_SENS + n_mid)).sum().item())
    return {
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "self_loops": self_loops,
        "s_out_min": s_out_min,
        "m_to_i_edges": m_to_i_edges,
        "m_to_m_edges": m_to_m_edges,
    }


def _make_rich_v4_genomes(
    n: int = 2,
    *,
    act_mode: str = "bitanh",
    seed: int = 20261215,
) -> torch.Tensor:
    """Build non-chaotic 183D V4 genomes with Exc & Inhib across BOTH mid and right-wall motors."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    act_name, _ = v4.normalize_act_mode(act_mode)
    lo, hi = v4.make_wide_v4_bounds(act_mode=act_name)
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    gs = v4.init_v4_genome(act_name)[None, :].repeat(n, 1)

    gs[:, 0] = 0.0           # log_gamma_d -> gamma_d = 1.0
    gs[:, 1] = _logit(0.35)  # logit_lam_pre -> lam_pre = 0.35

    if act_name == "lif":
        sw0, lu_logit, sw_cap = 2.6, -0.5, 2.2
    elif act_name == "postanh":
        sw0, lu_logit, sw_cap = 1.05, 0.5, 1.5
    else:
        sw0, lu_logit, sw_cap = 0.85, 0.5, 1.2

    exc5 = torch.tensor([math.log(sw0), lu_logit, math.log(sw_cap), -1.2, -2.0], dtype=torch.float32)
    inh5 = torch.tensor([math.log(sw0 * 0.85), lu_logit - 0.15, math.log(sw_cap * 0.85), -1.0, -1.8], dtype=torch.float32)
    gs[:, 2:7] = exc5[None, :]
    gs[:, 7:12] = inh5[None, :]

    # Block 1 [12:82]: couple y-coord (c_1) strongly into z_1 -> w_type so right-wall 2x2 motors split Exc/Inhib
    w1_c = torch.zeros((n, 6, 4), dtype=torch.float32)
    w1_c[:, 0, 0] = 2.0
    w1_c[:, 1, 1] = 2.2
    w1_c[:, 2, 2] = 2.0
    w1_c[:, 3, 3] = 1.4
    w1_c[:, 4, 0] = 1.2
    w1_c[:, 4, 1] = -1.2
    w1_c[:, 5, 1] = 1.4
    w1_c[:, 5, 2] = -1.1
    w2_c = torch.zeros((n, 3, 6), dtype=torch.float32)
    w2_c[:, 0, 0] = 1.4
    w2_c[:, 0, 3] = 0.7
    w2_c[:, 1, 1] = 1.6
    w2_c[:, 1, 5] = 0.6
    w2_c[:, 2, 2] = 1.4
    w2_c[:, 2, 4] = 0.6

    p = v4.OFF_CELL
    gs[:, p : p + 24] = w1_c.reshape(n, 24)
    gs[:, p + 24 : p + 30] = 0.0
    gs[:, p + 30 : p + 48] = w2_c.reshape(n, 18)
    gs[:, p + 48 : p + 51] = 0.0
    gs[:, v4.OFF_WNODE : v4.OFF_WTYPE] = g_lhs[:, v4.OFF_WNODE : v4.OFF_WTYPE] * 0.15
    gs[:, v4.OFF_WTYPE : v4.OFF_BTYPE] = torch.tensor([0.3, 2.2, -0.4], dtype=torch.float32)[None, :]
    gs[:, v4.OFF_BTYPE] = -0.25

    # Block 2 [82:149]: moderate f_wire
    gs[:, v4.OFF_WIRE : v4.OFF_GRU] = g_lhs[:, v4.OFF_WIRE : v4.OFF_GRU] * 0.40

    # Block 3 [149:183]: active non-zero vanilla 2D GRU (reward-sensitive & trace-forming)
    gru_base = torch.tensor(
        [
            0.40, 0.30, 0.50,
            0.25, 0.35, 0.80,
            -0.25, 0.15,
            0.20, -0.15,
            0.35, -0.20, 0.45,
            -0.15, 0.35, 0.40,
            0.25, -0.15,
            0.20, 0.25,
            0.10, -0.10,
            0.65, 0.55, 0.35,
            0.35, 0.30, 0.75,
            0.30, -0.10,
            0.55, 0.25,
            -0.05, 0.15,
        ],
        dtype=torch.float32,
    )
    gs[:, v4.OFF_GRU : v4.V4_DIM] = gru_base[None, :].expand(n, v4.V4_GRU_DIM) + 0.05 * torch.randn(
        (n, v4.V4_GRU_DIM), generator=rng
    )
    return gs


# ---------------------------------------------------------------------------
# 1. `183D` Unified Genome Layout & 12-Arm Matrix
# ---------------------------------------------------------------------------

def test_v4_183d_unified_genome_layout_bounds_and_12arms() -> None:
    assert v4.V4_DIM == 183
    assert v4.get_v4_dim() == 183
    assert v4.V4_GRU_DIM == 34
    assert v4.V4_NODE_PARAM_DIM == 5
    assert v4.V4_N_TYPES == 2
    assert v4.V4_P_SENS == 16
    assert v4.V4_A_PORTS == 4
    assert v4.V4_K_IN == 12
    assert v4.V4_K_CAND == 32
    assert v4.V4_DEFAULT_EVO_GENS == 2560
    assert v4.V4_MILESTONE_GENS == (640, 1280, 1920, 2560)

    # Exact 4 contiguous non-overlapping blocks + Mode-1 unlocked whole_block_indices
    expected_blocks = (slice(0, 12), slice(12, 82), slice(82, 149), slice(149, 183))
    assert v4.V4_BLOCKS == expected_blocks
    assert v4.V4_CORE_BLOCKS == (0, 1, 2, 3)
    assert v4.V4_WHOLE_BLOCKS == ()
    assert v4.get_v4_blocks() == (expected_blocks, (0, 1, 2, 3), ())
    assert v4.V4_GENE_UNIFORM_PROB == 0.40
    assert v4.V4_WHOLE_SWAP_PROB == 0.20

    assert (v4.OFF_BASE, v4.OFF_CELL, v4.OFF_WNODE, v4.OFF_WTYPE, v4.OFF_BTYPE, v4.OFF_WIRE, v4.OFF_GRU) == (
        0, 12, 63, 78, 81, 82, 149
    )
    assert (
        v4.OFF_GRU_WZ, v4.OFF_GRU_UZ, v4.OFF_GRU_WR, v4.OFF_GRU_UR,
        v4.OFF_GRU_BR, v4.OFF_GRU_WH, v4.OFF_GRU_UH, v4.OFF_GRU_BH,
    ) == (149, 155, 159, 165, 169, 171, 177, 181)

    cov = [i for sl in v4.V4_BLOCKS for i in range(*sl.indices(183))]
    assert cov == list(range(183))

    # Identical 183D across BiTanh, PosTanh, LIF
    for act_m in ("bitanh", "postanh", "lif"):
        g_init = v4.init_v4_genome(act_m)
        lo_a, hi_a = v4.make_wide_v4_bounds(act_m)
        assert g_init.shape == (183,)
        assert lo_a.shape == (183,) and hi_a.shape == (183,)
        assert bool((hi_a > lo_a).all().item())
        assert bool(torch.isfinite(lo_a).all().item()) and bool(torch.isfinite(hi_a).all().item())

    # Exact 12-arm symmetric matrix (2 bodies x 3 act x 2 trace x gru2d), zero hand arms
    assert len(v4.ALL_V4_ARMS) == 12
    assert len(set(v4.ALL_V4_ARMS)) == 12
    assert len(v4.V4_JELLY_ARMS) == 6 and len(v4.V4_FISH_ARMS) == 6
    assert all("hand" not in a and a.endswith("_gru2d") for a in v4.ALL_V4_ARMS)
    seen_combos: set[tuple[str, str, str, str]] = set()
    for arm in v4.ALL_V4_ARMS:
        sp = v4.parse_v4_arm(arm)
        assert sp.body_mode in ("jelly", "fish")
        assert sp.act_mode in ("bitanh", "postanh", "lif")
        assert sp.trace_mode in ("state", "diff")
        assert sp.plast_mode == "gru2d"
        seen_combos.add((sp.body_mode, sp.act_mode, sp.trace_mode, sp.plast_mode))
    assert len(seen_combos) == 12
    with pytest.raises(ValueError):
        v4.parse_v4_arm("v4_jelly_bitanh_diff_hand")
    with pytest.raises(ValueError):
        v4.normalize_plast_mode("hand")

    # Section 4.2 exact bounds table checks for Bi/Pos vs LIF
    lo_bi, hi_bi = v4.make_wide_v4_bounds("bitanh")
    lo_po, hi_po = v4.make_wide_v4_bounds("postanh")
    lo_lf, hi_lf = v4.make_wide_v4_bounds("lif")
    assert float((lo_bi - lo_po).abs().max().item()) == 0.0
    assert float((hi_bi - hi_po).abs().max().item()) == 0.0

    # Block 0 [0:12]
    assert math.isclose(float(lo_bi[0].item()), -1.0, abs_tol=1e-6)
    assert math.isclose(float(hi_bi[0].item()), 1.5, abs_tol=1e-6)
    assert math.isclose(float(lo_bi[1].item()), -2.5, abs_tol=1e-6)
    assert math.isclose(float(hi_bi[1].item()), 2.5, abs_tol=1e-6)
    assert math.isclose(float(lo_lf[0].item()), -1.0, abs_tol=1e-6)
    assert math.isclose(float(hi_lf[0].item()), 1.5, abs_tol=1e-6)

    # Exc == Inhib bounds in type5[0] (2:7) and type5[1] (7:12)
    assert float((lo_bi[2:7] - lo_bi[7:12]).abs().max().item()) == 0.0
    assert float((hi_bi[2:7] - hi_bi[7:12]).abs().max().item()) == 0.0
    assert float((lo_lf[2:7] - lo_lf[7:12]).abs().max().item()) == 0.0
    assert float((hi_lf[2:7] - hi_lf[7:12]).abs().max().item()) == 0.0

    expected_bipos_lo = [-2.0, -3.0, -1.5, -5.0, -7.0]
    expected_bipos_hi = [1.5, 3.0, 2.0, 2.0, 0.0]
    expected_lif_lo = [-0.5, -2.5, -0.5, -5.0, -7.0]
    expected_lif_hi = [2.2, 1.5, 2.5, 2.0, 0.0]
    for off in (2, 7):
        assert torch.allclose(lo_bi[off : off + 5], torch.tensor(expected_bipos_lo, dtype=torch.float32), atol=1e-6)
        assert torch.allclose(hi_bi[off : off + 5], torch.tensor(expected_bipos_hi, dtype=torch.float32), atol=1e-6)
        assert torch.allclose(lo_lf[off : off + 5], torch.tensor(expected_lif_lo, dtype=torch.float32), atol=1e-6)
        assert torch.allclose(hi_lf[off : off + 5], torch.tensor(expected_lif_hi, dtype=torch.float32), atol=1e-6)

    # Block 1 [12:82], Block 2 [82:149], Block 3 [149:183]
    for lo, hi in ((lo_bi, hi_bi), (lo_lf, hi_lf)):
        assert float((lo[12:36] - (-1.5)).abs().max().item()) == 0.0 and float((hi[12:36] - 1.5).abs().max().item()) == 0.0
        assert float((lo[36:42] - (-0.75)).abs().max().item()) == 0.0 and float((hi[36:42] - 0.75).abs().max().item()) == 0.0
        assert float((lo[42:60] - (-1.5)).abs().max().item()) == 0.0 and float((hi[42:60] - 1.5).abs().max().item()) == 0.0
        assert float((lo[60:63] - (-0.75)).abs().max().item()) == 0.0 and float((hi[60:63] - 0.75).abs().max().item()) == 0.0
        assert float((lo[63:78] - (-0.6)).abs().max().item()) == 0.0 and float((hi[63:78] - 0.6).abs().max().item()) == 0.0
        assert float((lo[78:81] - (-1.5)).abs().max().item()) == 0.0 and float((hi[78:81] - 1.5).abs().max().item()) == 0.0
        assert math.isclose(float(lo[81].item()), -1.5, abs_tol=1e-6) and math.isclose(float(hi[81].item()), 0.5, abs_tol=1e-6)

        assert float((lo[82:132] - (-1.2)).abs().max().item()) == 0.0 and float((hi[82:132] - 1.2).abs().max().item()) == 0.0
        assert float((lo[132:137] - (-0.6)).abs().max().item()) == 0.0 and float((hi[132:137] - 0.6).abs().max().item()) == 0.0
        assert float((lo[137:142] - (-0.6)).abs().max().item()) == 0.0 and float((hi[137:142] - 0.6).abs().max().item()) == 0.0
        assert float((lo[142:147] - (-0.3)).abs().max().item()) == 0.0 and float((hi[142:147] - 0.3).abs().max().item()) == 0.0
        assert float((lo[147:149] - (-0.15)).abs().max().item()) == 0.0 and float((hi[147:149] - 0.15).abs().max().item()) == 0.0

        # Block 3: gru_w weights [-1.5, 1.5], b_r [169:171] & b_h [181:183] in [-1.0, 1.0]
        for w_sl in (slice(149, 169), slice(171, 181)):
            assert float((lo[w_sl] - (-1.5)).abs().max().item()) == 0.0
            assert float((hi[w_sl] - 1.5).abs().max().item()) == 0.0
        for b_sl in (slice(169, 171), slice(181, 183)):
            assert float((lo[b_sl] - (-1.0)).abs().max().item()) == 0.0
            assert float((hi[b_sl] - 1.0).abs().max().item()) == 0.0

    # Decode checks: zero `lam_r`, `lam_w`, `mot5`, `d_ticks`, `r_bar`, `eta_w`, `lam_e`
    rng = torch.Generator(device="cpu").manual_seed(20261215)
    xs = v9_ga.sample_wide_lhs(3, lo_bi, hi_bi, rng=rng)
    dec = v4.decode_v4_genomes(xs)
    for forbidden in ("lam_r", "lam_w", "type_lam_w", "type_eta_w", "type_lam_e", "mot5", "d_ticks", "r_bar", "W1_pl"):
        assert forbidden not in dec
    assert dec["gamma_d"].shape == (3,) and bool((dec["gamma_d"] > 0.0).all().item())
    assert dec["lam_pre"].shape == (3,) and bool(((dec["lam_pre"] > 0.0) & (dec["lam_pre"] < 1.0)).all().item())
    assert dec["type_raw5"].shape == (3, 2, 5)
    assert dec["type_s_W"].shape == (3, 2) and bool((dec["type_s_W"] > 0.0).all().item())
    assert dec["type_b_ze"].shape == (3, 2) and dec["type_b_zW"].shape == (3, 2)
    assert dec["gru_w"].shape == (3, 34)
    assert dec["W_z"].shape == (3, 2, 3) and dec["U_z"].shape == (3, 2, 2)
    assert dec["W_r"].shape == (3, 2, 3) and dec["U_r"].shape == (3, 2, 2) and dec["b_r"].shape == (3, 2)
    assert dec["W_h"].shape == (3, 2, 3) and dec["U_h"].shape == (3, 2, 2) and dec["b_h"].shape == (3, 2)
    dec1 = v4.decode_v4_genomes(xs[0])
    assert dec1["gru_w"].shape == (34,) and dec1["W_z"].shape == (2, 3)


# ---------------------------------------------------------------------------
# 2. Mode-1 Fine-Grained 3-Way Crossover, V0-V3 Backward Compat, DE & Milestones
# ---------------------------------------------------------------------------

def test_v4_mode1_three_way_crossover_de_and_milestone_callbacks() -> None:
    p1 = torch.full((v4.V4_DIM,), 1.0, dtype=torch.float32)
    p2 = torch.full((v4.V4_DIM,), 2.0, dtype=torch.float32)

    # (A) Statistical 3-way mix check: ~20% whole / ~40% per-gene 50-50 uniform / ~40% BLX-0.30
    rng_stat = torch.Generator(device="cpu").manual_seed(4201)
    n_trials = 1000
    cnt_whole = 0
    cnt_uniform = 0
    cnt_blx = 0
    uniform_p2_fracs: list[float] = []
    blx_outside_unit = False

    # Use Blocks 1 (70D), 2 (67D), 3 (34D) where random all-equal collision in uniform mode is <= 2^-33 (~1e-10)
    stat_blocks = v4.V4_BLOCKS[1:]
    for _ in range(n_trials):
        child = v9_ga.ga_crossover_blocks(
            p1,
            p2,
            block_slices=v4.V4_BLOCKS,
            whole_block_indices=v4.V4_WHOLE_BLOCKS,
            p_cross=1.0,
            alpha_blx=0.30,
            force_mix=True,
            gene_uniform_prob=v4.V4_GENE_UNIFORM_PROB,
            whole_swap_prob=v4.V4_WHOLE_SWAP_PROB,
            rng=rng_stat,
        )
        for sl in stat_blocks:
            seg = child[sl]
            is_p1 = bool((seg == 1.0).all().item())
            is_p2 = bool((seg == 2.0).all().item())
            if is_p1 or is_p2:
                cnt_whole += 1
            elif bool(((seg == 1.0) | (seg == 2.0)).all().item()):
                cnt_uniform += 1
                uniform_p2_fracs.append(float((seg == 2.0).to(torch.float32).mean().item()))
            else:
                cnt_blx += 1
                assert float(seg.min().item()) >= 1.0 - 0.30 - 1e-6
                assert float(seg.max().item()) <= 2.0 + 0.30 + 1e-6
                if float(seg.min().item()) < 1.0 or float(seg.max().item()) > 2.0:
                    blx_outside_unit = True

    tot_blk = n_trials * len(stat_blocks)
    f_whole = cnt_whole / tot_blk
    f_unif = cnt_uniform / tot_blk
    f_blx = cnt_blx / tot_blk
    mean_p2_unif = sum(uniform_p2_fracs) / max(1, len(uniform_p2_fracs))
    assert 0.17 <= f_whole <= 0.23, f"whole swap rate={f_whole:.4f} (expected ~0.20)"
    assert 0.37 <= f_unif <= 0.43, f"uniform rate={f_unif:.4f} (expected ~0.40)"
    assert 0.37 <= f_blx <= 0.43, f"BLX-0.30 rate={f_blx:.4f} (expected ~0.40)"
    assert 0.47 <= mean_p2_unif <= 0.53, f"uniform per-gene p2 mean={mean_p2_unif:.4f}"
    assert blx_outside_unit

    # (B) V0-V3 Backward Compatibility: default (gene_uniform_prob=0.0, whole_swap_prob=0.5)
    sig_cb = inspect.signature(v9_ga.ga_crossover_blocks)
    assert sig_cb.parameters["whole_block_indices"].default == ()
    assert sig_cb.parameters["gene_uniform_prob"].default == 0.0
    assert sig_cb.parameters["whole_swap_prob"].default == 0.5
    assert sig_cb.parameters["alpha_blx"].default == 0.30

    v3_blocks = (slice(0, 13), slice(13, 83), slice(83, 150), slice(150, 210))
    v3_whole = (1, 2, 3)
    q1 = torch.full((210,), 1.0, dtype=torch.float32)
    q2 = torch.full((210,), 2.0, dtype=torch.float32)

    for sd_t in range(12):
        r_def = torch.Generator(device="cpu").manual_seed(900 + sd_t)
        r_exp = torch.Generator(device="cpu").manual_seed(900 + sd_t)
        c_def = v9_ga.ga_crossover_blocks(
            q1, q2, block_slices=v3_blocks, whole_block_indices=v3_whole, rng=r_def
        )
        c_exp = v9_ga.ga_crossover_blocks(
            q1, q2, block_slices=v3_blocks, whole_block_indices=v3_whole,
            gene_uniform_prob=0.0, whole_swap_prob=0.5, rng=r_exp,
        )
        assert float((c_def - c_exp).abs().max().item()) == 0.0

    # Verify whole blocks behave identically to whole_only=True AND zero per-gene uniform mixing on Block 0
    rng_leg = torch.Generator(device="cpu").manual_seed(1337)
    leg_whole_0 = 0
    leg_blx_0 = 0
    leg_unif_0 = 0
    for _ in range(400):
        c_leg = v9_ga.ga_crossover_blocks(
            q1, q2, block_slices=v3_blocks, whole_block_indices=v3_whole, p_cross=1.0, rng=rng_leg
        )
        for bi in v3_whole:
            seg = c_leg[v3_blocks[bi]]
            assert bool((seg == 1.0).all().item()) or bool((seg == 2.0).all().item())
        s0 = c_leg[v3_blocks[0]]
        if bool((s0 == 1.0).all().item()) or bool((s0 == 2.0).all().item()):
            leg_whole_0 += 1
        elif bool(((s0 == 1.0) | (s0 == 2.0)).all().item()):
            leg_unif_0 += 1
        else:
            leg_blx_0 += 1
    assert leg_unif_0 == 0, f"Unexpected per-gene uniform mixing in legacy defaults: {leg_unif_0}"
    assert 0.42 <= (leg_whole_0 / 400.0) <= 0.58 and 0.42 <= (leg_blx_0 / 400.0) <= 0.58

    # (C) ga_de_step_v3(..., whole_block_indices=()) applies continuous directional DE to Block 3 [149:183]
    lo, hi = v4.make_wide_v4_bounds("bitanh")
    scale_std = v9_ga.make_bounds_scale(lo, hi)
    x_cur = torch.zeros((v4.V4_DIM,), dtype=torch.float32)
    x_pb = torch.zeros((v4.V4_DIM,), dtype=torch.float32)
    x_r1 = torch.zeros((v4.V4_DIM,), dtype=torch.float32)
    x_r2 = torch.zeros((v4.V4_DIM,), dtype=torch.float32)
    x_pb[v4.OFF_GRU : v4.V4_DIM] = 1.0
    x_r1[v4.OFF_GRU : v4.V4_DIM] = 1.0
    # Unclamp index 0 check too (d_idx=None)
    x_cur[0], x_pb[0], x_r1[0], x_r2[0] = 20.0, 28.0, 35.0, 5.0

    de_v4 = v9_ga.ga_de_step_v3(
        x_cur, x_pb, x_r1, x_r2,
        scale_std=scale_std, block_slices=v4.V4_BLOCKS, whole_block_indices=v4.V4_WHOLE_BLOCKS,
        d_idx=None, rng=torch.Generator(device="cpu").manual_seed(777),
    )
    de_diff_r = v9_ga.ga_de_step_v3(
        x_cur, x_pb, torch.zeros_like(x_r1), x_r2,
        scale_std=scale_std, block_slices=v4.V4_BLOCKS, whole_block_indices=v4.V4_WHOLE_BLOCKS,
        d_idx=None, rng=torch.Generator(device="cpu").manual_seed(777),
    )
    b3_v4 = de_v4[v4.OFF_GRU : v4.V4_DIM]
    # Continuous positive directional jump (strictly >= 0, neither frozen at 0 nor copied to 1.0 nor negative blind noise)
    assert bool((b3_v4 >= 0.0).all().item())
    assert bool(((b3_v4 > 0.0) & (b3_v4 != 1.0)).any().item())
    # Must depend continuously on (x_r1 - x_r2) in Block 3 (unlike whole_block_indices=(1, 2, 3))
    assert float((b3_v4 - de_diff_r[v4.OFF_GRU : v4.V4_DIM]).abs().max().item()) > 0.1
    # Contrast with locked Block 3 in legacy mode
    de_locked_a = v9_ga.ga_de_step_v3(
        x_cur, x_pb, x_r1, x_r2,
        scale_std=scale_std, block_slices=v4.V4_BLOCKS, whole_block_indices=(1, 2, 3),
        d_idx=None, rng=torch.Generator(device="cpu").manual_seed(777),
    )
    de_locked_b = v9_ga.ga_de_step_v3(
        x_cur, x_pb, torch.zeros_like(x_r1), x_r2,
        scale_std=scale_std, block_slices=v4.V4_BLOCKS, whole_block_indices=(1, 2, 3),
        d_idx=None, rng=torch.Generator(device="cpu").manual_seed(777),
    )
    assert float((de_locked_a[v4.OFF_GRU : v4.V4_DIM] - de_locked_b[v4.OFF_GRU : v4.V4_DIM]).abs().max().item()) == 0.0
    assert float(de_v4[0].item()) > float(hi[0].item()) + 15.0

    # (D) `run_meta4i_v3` `milestone_gens` & `milestone_cb` fire at exact generations on synthetic 2-gen objective
    target = v4.init_v4_genome("bitanh")
    ms_events: list[tuple[int, tuple[int, ...], dict[str, Any]]] = []

    def _ms_cb(gen_i: int, rep_x: torch.Tensor, meta: dict[str, Any]) -> None:
        ms_events.append((int(gen_i), tuple(rep_x.shape), dict(meta)))

    def _build_dummy_stream(_gen_i: int, seeds: list[int], _split: str, _era: int, _dev: torch.device) -> list[int]:
        return list(seeds)

    def _eval_quad(pop: torch.Tensor, _st: Any, _bs: list[int], _gidx: int) -> torch.Tensor:
        return -((pop - target[None, :]).pow(2).mean(dim=-1))

    def _dec_sum(rep_x: torch.Tensor, _pop_s: torch.Tensor) -> tuple[dict[str, Any], str]:
        return {"gru_norm": float(torch.linalg.vector_norm(rep_x[v4.OFF_GRU:]).item())}, "ok"

    sel, tlog = v9_ga.run_meta4i_v3(
        arm_tag="v4_milestone_unit",
        banner_title="V4 Milestone Unit",
        world_tag="synthetic_quad",
        train_seed=0,
        evo_gens=2,
        n_pop=16,
        n_dev=2,
        n_islands=2,
        migrate_every=5,
        era_len=8,
        init_low=lo,
        init_high=hi,
        block_slices=v4.V4_BLOCKS,
        core_block_indices=v4.V4_CORE_BLOCKS,
        whole_block_indices=v4.V4_WHOLE_BLOCKS,
        force_mix=True,
        gene_uniform_prob=v4.V4_GENE_UNIFORM_PROB,
        whole_swap_prob=v4.V4_WHOLE_SWAP_PROB,
        d_idx=None,
        device=torch.device("cpu"),
        state_out=None,
        log_every=10,
        milestone_gens=(1, 2, 5),
        milestone_cb=_ms_cb,
        val_dev_seeds=[10000, 10001],
        dynamic_dev_seeds_fn=v4.dynamic_dev_seeds,
        eval_batch_fn=_eval_quad,
        decode_summary_fn=_dec_sum,
        build_stream_fn=_build_dummy_stream,
    )
    assert sel.shape == (v4.V4_DIM,)
    assert [ev[0] for ev in ms_events] == [1, 2]
    for gen_i, shp, meta in ms_events:
        assert shp == (v4.V4_DIM,)
        assert meta["gen"] == gen_i
        assert "elite_ema" in meta and "best_cur" in meta and "hof_ver" in meta
    assert tlog["evo_gens"] == 2

    # Also verify `train_v4_arm` wiring passes `d_idx=None`, `whole_block_indices=()`, 3-way crossover probs
    train_src = inspect.getsource(v4.train_v4_arm)
    assert "d_idx=None" in train_src
    assert "whole_block_indices=whole_blocks" in train_src
    assert "gene_uniform_prob=V4_GENE_UNIFORM_PROB" in train_src
    assert "whole_swap_prob=V4_WHOLE_SWAP_PROB" in train_src


# ---------------------------------------------------------------------------
# 3. Zero-Degeneracy, Strict Dale & Privilege-Free Right-Wall Motors
# ---------------------------------------------------------------------------

def test_v4_zero_degeneracy_privilege_free_motors_and_strict_dale() -> None:
    dev = torch.device("cpu")
    n_mid = 64

    # (A) `make_zero_degen_v4_genome`: exact match with `euclid_topo=True, zero_birth_mu=True`
    g_base = _make_rich_v4_genomes(n=1, act_mode="bitanh", seed=3001)[0]
    g_deg = v4.make_zero_degen_v4_genome(g_base)
    assert g_deg.shape == (v4.V4_DIM,)
    assert float(g_deg[v4.OFF_CELL + 30 : v4.OFF_WNODE].abs().max().item()) == 0.0
    assert float(g_deg[v4.OFF_WNODE : v4.OFF_WTYPE].abs().max().item()) == 0.0
    assert float(g_deg[v4.OFF_WTYPE : v4.OFF_BTYPE].abs().max().item()) == 0.0
    assert float(g_deg[v4.OFF_BTYPE].item()) == -1.0
    assert float(g_deg[v4.OFF_WIRE + 55 : v4.OFF_GRU].abs().max().item()) == 0.0
    assert float(g_deg[5].item()) == -15.0 and float(g_deg[6].item()) == -15.0
    assert float(g_deg[10].item()) == -15.0 and float(g_deg[11].item()) == -15.0
    assert float(g_deg[v4.OFF_GRU_WZ : v4.OFF_GRU_WR].abs().max().item()) == 0.0
    assert float(g_deg[v4.OFF_GRU_WH : v4.V4_DIM].abs().max().item()) == 0.0

    d_full = v4.develop_v4_batch(
        g_deg[None, :], birth_seeds=[42], n_mid=n_mid, euclid_topo=False, zero_birth_mu=False, device=dev
    )
    d_euc = v4.develop_v4_batch(
        g_deg[None, :], birth_seeds=[42], n_mid=n_mid, euclid_topo=True, zero_birth_mu=True, device=dev
    )
    assert d_full["node_type"].shape == (1, n_mid + 4)
    assert bool((d_full["node_type"] == v4.V4_TYPE_EXC).all().item())
    assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
    assert float((d_full["n_p4"] - d_euc["n_p4"]).abs().max().item()) == 0.0
    inv_deg = _graph_invariants(d_full["nb_pk"][0], n_mid=n_mid)
    assert inv_deg["s_to_m_shortcuts"] == 0 and inv_deg["self_loops"] == 0 and inv_deg["s_out_min"] >= 1
    assert d_full["s_to_m_shortcuts"] == 0 and d_full["s_out_min"] >= 1

    pb_q = pond.build_v3_pond_batch([5101], body_mode=pond.V3_BODY_JELLY, total_ticks=20, polarities=[1.0], device=dev)
    r_q = v4.run_v4_rollout(d_full, pb_q, total_ticks=20, plastic=True, return_final_state=True, backend="torch")
    assert float(r_q["final_state"]["e"].abs().max().item()) == 0.0
    w_scale = max(1.0, float(d_full["W0"].abs().max().item()))
    assert float((r_q["final_state"]["W"] - d_full["W0"]).abs().max().item()) <= 5e-5 * w_scale

    # (B) Privilege-free right-wall motors: w_type . z_j + b_type differentiation, uniform n_p4, Dale M->I/M->M, signed Sens
    g_rich = _make_rich_v4_genomes(n=1, act_mode="bitanh", seed=3002)[0]
    d0 = v4.develop_v4_batch(g_rich[None, :], birth_seeds=[77], n_mid=128, device=dev)
    nt = d0["node_type"][0]
    assert nt.shape == (132,)
    assert set(int(x) for x in nt.unique().tolist()) == {v4.V4_TYPE_EXC, v4.V4_TYPE_INHIB}
    mot_nt = nt[128:]
    assert bool((mot_nt == v4.V4_TYPE_EXC).any().item()) and bool((mot_nt == v4.V4_TYPE_INHIB).any().item()), (
        f"Expected right-wall motors to differentiate into both Exc and Inhib, got {mot_nt.tolist()}"
    )

    # Exact w_type . z_j + b_type > 0 equivalence across ALL N_tis = n_mid + 4 nodes
    dec0 = v4.decode_v4_genomes(g_rich[None, :])
    z_tis = d0["z_cell"][:, v4.V4_P_SENS :, :]
    expected_nt = ((torch.bmm(z_tis, dec0["w_type"][:, :, None]).squeeze(-1) + dec0["b_type"][:, None]) > 0.0).to(torch.int32)[0]
    assert int((expected_nt != nt).sum().item()) == 0

    # `type5[Exc]` and `type5[Inhib]` control `n_p4 = [lam_u, s_W, b_ze, b_zW]` uniformly across mid + motor!
    delta5 = torch.tensor([0.25, 0.30, 0.25, 0.25, 0.25], dtype=torch.float32)
    for t_id, off in ((v4.V4_TYPE_EXC, 2), (v4.V4_TYPE_INHIB, 7)):
        gt = g_rich.clone()
        gt[off : off + 5] += delta5
        dt = v4.develop_v4_batch(gt[None, :], birth_seeds=[77], n_mid=128, device=dev)
        assert int((dt["nb_pk"] != d0["nb_pk"]).sum().item()) == 0
        mask_t = nt == t_id
        mot_mask_t = mot_nt == t_id
        for c in range(4):  # lam_u, s_W, b_ze, b_zW
            diff = (dt["n_p4"][0, :, c] - d0["n_p4"][0, :, c]).abs()
            assert float(diff[mask_t].min().item()) > 1e-4, (t_id, c)
            assert float(diff[~mask_t].max().item()) == 0.0, (t_id, c)
            assert float(diff[128:][mot_mask_t].min().item()) > 1e-4, (t_id, c)
            assert float(diff[128:][~mot_mask_t].max().item()) == 0.0, (t_id, c)

    # `M->I / M->M` obey source node_type + strict Dale `W >= 0`, while `Sens` edges allow negative values
    ek, src_idx = _unpack_nb_pk(d0["nb_pk"][0])
    is_sens = src_idx < v4.V4_P_SENS
    is_tis = ~is_sens
    is_m_fb = src_idx >= (v4.V4_P_SENS + 128)
    assert bool(is_sens.any().item()) and bool(is_m_fb.any().item())
    assert bool((ek[is_sens] == v4.V4_EDGE_SENS).all().item())
    assert bool((ek[is_tis] == nt[(src_idx[is_tis] - v4.V4_P_SENS).to(torch.long)]).all().item())
    assert bool((ek[is_m_fb] != v4.V4_EDGE_SENS).all().item())
    assert float(d0["W0"][0][is_tis].min().item()) >= 0.0
    assert float(d0["W0"][0][is_m_fb].min().item()) >= 0.0
    assert float(d0["W0"][0][is_sens].min().item()) < 0.0, "Sensory edges should allow negative W0 values"

    # Also verify Dale >= 0 on M->I / M->M and negative W on Sens after plastic=True rollout
    g_neg_sens = g_rich.clone()
    g_neg_sens[v4.OFF_GRU_BH + 1] = -2.0  # push h_W negative
    g_neg_sens[6] = 1.0  # b_zW[Exc] high
    g_neg_sens[11] = 1.0  # b_zW[Inhib] high
    d_ns = v4.develop_v4_batch(g_neg_sens[None, :], birth_seeds=[77], n_mid=128, device=dev)
    r_ns = v4.run_v4_rollout(d_ns, pb_q, total_ticks=10, plastic=True, return_final_state=True, backend="torch")
    w_fin = r_ns["final_state"]["W"][0]
    assert float(w_fin[is_tis].min().item()) >= 0.0
    assert float(w_fin[is_m_fb].min().item()) >= 0.0
    assert float(w_fin[is_sens].min().item()) < 0.0


# ---------------------------------------------------------------------------
# 4. Vanilla 2D GRU Exact Equations, `s_W` Scaling & Three Mathematical Theorems
# ---------------------------------------------------------------------------

def _manual_v4_step_reference(
    *,
    pond_world: pond.PondWorld,
    nb_pk: torch.Tensor,
    W: torch.Tensor,
    e: torch.Tensor,
    u: torch.Tensor,
    h: torch.Tensor,
    p_src: torch.Tensor,
    n_p4: torch.Tensor,
    gru_w: torch.Tensor,
    g_lam_pre: torch.Tensor,
    n_mid: int,
    act_id: int,
    trace_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent manual FP32 step implementing Cho-2014 2D GRU with left-associative parentheses."""
    x_t = pond_world.obs()
    b_size, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    nb_src = (nb_pk & 0xFFF).to(torch.long)
    nb_kind = (nb_pk >> 12) & 0x7
    is_inh = nb_kind == v4.V4_TYPE_INHIB
    is_dale = (nb_kind == v4.V4_TYPE_EXC) | is_inh

    lam_pre = g_lam_pre.reshape(b_size, 1)
    h_in = torch.cat([x_t, h], dim=1)
    if act_id == v4.V4_ACT_LIF:
        p_s_new = (1.0 - lam_pre) * p_src[:, : v4.V4_P_SENS] + lam_pre * x_t
        p_in = torch.cat([p_s_new, p_src[:, v4.V4_P_SENS :]], dim=1)
    else:
        p_s_new = None
        p_in = h_in

    h_i = torch.gather(h_in, 1, nb_src.reshape(b_size, -1)).view(b_size, n_tis, k_in)
    p_i = torch.gather(p_in, 1, nb_src.reshape(b_size, -1)).view(b_size, n_tis, k_in) if act_id == v4.V4_ACT_LIF else h_i

    z_drv_pos = torch.zeros((b_size, n_tis), dtype=torch.float32)
    z_drv_inh = torch.zeros((b_size, n_tis), dtype=torch.float32)
    for r_i in range(k_in):
        wh_r = W[:, :, r_i] * h_i[:, :, r_i]
        z_drv_pos = z_drv_pos + torch.where(~is_inh[:, :, r_i], wh_r, 0.0)
        z_drv_inh = z_drv_inh + torch.where(is_inh[:, :, r_i], wh_r, 0.0)
    z_drv = z_drv_pos - z_drv_inh
    lam_u = n_p4[..., 0]
    u_pre = (1.0 - lam_u) * u + z_drv

    if act_id == v4.V4_ACT_BITANH:
        u_next = u_pre
        h_next = torch.tanh(u_next)
        p_tis_next = h_next
    elif act_id == v4.V4_ACT_POSTANH:
        u_next = u_pre
        h_next = torch.where(u_next > 0.0, torch.tanh(u_next), 0.0)
        p_tis_next = h_next
    else:
        h_next = (u_pre > 1.0).to(torch.float32)
        u_next = (1.0 - h_next) * u_pre
        p_tis_next = (1.0 - lam_pre) * p_src[:, v4.V4_P_SENS :] + lam_pre * h_next

    psi = h_next if trace_id == v4.V4_TRACE_STATE else (h_next - h)
    p_src_next = torch.cat([p_s_new, p_tis_next], dim=1) if act_id == v4.V4_ACT_LIF else torch.cat([x_t, p_tis_next], dim=1)

    m_phys = h_next[:, n_mid : n_mid + v4.V4_A_PORTS]
    r_true, _ = pond_world.step(m_phys)

    # Pure bare 3D input (zero r_bar): x = [sgn * p_in, psi, r_true]
    x0 = torch.where(is_inh, -p_i, p_i)
    x1 = psi[:, :, None].expand(b_size, n_tis, k_in)
    x2 = r_true[:, None, None].expand(b_size, n_tis, k_in)
    s0 = e
    s1 = W

    Wz = gru_w[:, 0:6].reshape(b_size, 2, 3)[:, None, None, :, :]
    Uz = gru_w[:, 6:10].reshape(b_size, 2, 2)[:, None, None, :, :]
    Wr = gru_w[:, 10:16].reshape(b_size, 2, 3)[:, None, None, :, :]
    Ur = gru_w[:, 16:20].reshape(b_size, 2, 2)[:, None, None, :, :]
    br = gru_w[:, 20:22][:, None, None, :]
    Wh = gru_w[:, 22:28].reshape(b_size, 2, 3)[:, None, None, :, :]
    Uh = gru_w[:, 28:32].reshape(b_size, 2, 2)[:, None, None, :, :]
    bh = gru_w[:, 32:34][:, None, None, :]

    s_W = n_p4[..., 1][:, :, None]
    b_ze = n_p4[..., 2][:, :, None]
    b_zW = n_p4[..., 3][:, :, None]

    # Exact left-associative parentheses: (((w0*x0 + w1*x1) + w2*x2) + (u0*v0 + u1*v1)) + b
    pre_ze = (((Wz[..., 0, 0] * x0 + Wz[..., 0, 1] * x1) + Wz[..., 0, 2] * x2) + (Uz[..., 0, 0] * s0 + Uz[..., 0, 1] * s1)) + b_ze
    pre_zW = (((Wz[..., 1, 0] * x0 + Wz[..., 1, 1] * x1) + Wz[..., 1, 2] * x2) + (Uz[..., 1, 0] * s0 + Uz[..., 1, 1] * s1)) + b_zW
    pre_re = (((Wr[..., 0, 0] * x0 + Wr[..., 0, 1] * x1) + Wr[..., 0, 2] * x2) + (Ur[..., 0, 0] * s0 + Ur[..., 0, 1] * s1)) + br[..., 0]
    pre_rW = (((Wr[..., 1, 0] * x0 + Wr[..., 1, 1] * x1) + Wr[..., 1, 2] * x2) + (Ur[..., 1, 0] * s0 + Ur[..., 1, 1] * s1)) + br[..., 1]

    ze = torch.sigmoid(pre_ze)
    zW = torch.sigmoid(pre_zW)
    re = torch.sigmoid(pre_re)
    rW = torch.sigmoid(pre_rW)

    v0 = re * s0
    v1 = rW * s1

    pre_he = (((Wh[..., 0, 0] * x0 + Wh[..., 0, 1] * x1) + Wh[..., 0, 2] * x2) + (Uh[..., 0, 0] * v0 + Uh[..., 0, 1] * v1)) + bh[..., 0]
    pre_hW = (((Wh[..., 1, 0] * x0 + Wh[..., 1, 1] * x1) + Wh[..., 1, 2] * x2) + (Uh[..., 1, 0] * v0 + Uh[..., 1, 1] * v1)) + bh[..., 1]

    he = torch.tanh(pre_he)
    hW = torch.tanh(pre_hW)

    e_new = (1.0 - ze) * s0 + ze * he
    W_new = (1.0 - zW) * s1 + zW * (s_W * hW)
    W_new = torch.where(is_dale, W_new.clamp_min(0.0), W_new)
    return u_next, h_next, p_src_next, e_new, W_new, r_true


def test_v4_gru2d_exact_equations_sw_and_three_theorems() -> None:
    dev = torch.device("cpu")
    n_mid = 48

    # (A) Exact numerical hand-check across BiTanh/PosTanh/LIF x state/diff over 2 ticks (zero r_bar!)
    pb_hand = pond.build_v3_pond_batch([5101, 5102], body_mode=pond.V3_BODY_JELLY, total_ticks=4, polarities=[1.0, -1.0], device=dev)
    pb_hand.init_cx[:, 0] = 0.05  # ensure non-zero reward r_true on tick 0 & 1!
    pb_hand.init_cy[:, 0] = 0.05
    for act_m, act_id in (("bitanh", 0), ("postanh", 1), ("lif", 2)):
        g_m = _make_rich_v4_genomes(n=2, act_mode=act_m, seed=4100 + act_id)
        db = v4.develop_v4_batch(
            g_m, birth_seeds=[11, 12], n_mid=n_mid, body_mode="jelly", act_mode=act_m, device=dev
        )
        for tr_m, tr_id in (("state", 0), ("diff", 1)):
            for ticks in (1, 2):
                out = v4.run_v4_rollout(
                    db, pb_hand, body_mode="jelly", act_mode=act_m, trace_mode=tr_m,
                    plastic=True, total_ticks=ticks, return_rew_trace=True, return_final_state=True, backend="torch",
                )
                assert "r_bar" not in out and "r_bar" not in out["final_state"]

                pw = pond.PondWorld(pb_hand)
                u_ref = torch.zeros((2, n_mid + 4), dtype=torch.float32)
                h_ref = torch.zeros((2, n_mid + 4), dtype=torch.float32)
                p_ref = torch.zeros((2, v4.V4_P_SENS + n_mid + 4), dtype=torch.float32)
                e_ref = torch.zeros((2, n_mid + 4, v4.V4_K_IN), dtype=torch.float32)
                w_ref = db["W0"].clone()
                r_refs = []
                for _ in range(ticks):
                    u_ref, h_ref, p_ref, e_ref, w_ref, r_step = _manual_v4_step_reference(
                        pond_world=pw,
                        nb_pk=db["nb_pk"],
                        W=w_ref,
                        e=e_ref,
                        u=u_ref,
                        h=h_ref,
                        p_src=p_ref,
                        n_p4=db["n_p4"],
                        gru_w=db["gru_w"],
                        g_lam_pre=db["g_lam_pre"],
                        n_mid=n_mid,
                        act_id=act_id,
                        trace_id=tr_id,
                    )
                    r_refs.append(r_step)
                r_ref_t = torch.stack(r_refs, dim=1)
                fs = out["final_state"]
                tag = f"{act_m}/{tr_m}/t={ticks}"
                assert float((fs["u"] - u_ref).abs().max().item()) == 0.0, tag
                assert float((fs["h"] - h_ref).abs().max().item()) == 0.0, tag
                assert float((fs["p"] - p_ref).abs().max().item()) == 0.0, tag
                assert float((fs["e"] - e_ref).abs().max().item()) == 0.0, tag
                assert float((fs["W"] - w_ref).abs().max().item()) == 0.0, tag
                assert float((out["rew_trace"] - r_ref_t).abs().max().item()) == 0.0, tag
                if act_m == "lif" and ticks == 2:
                    # Confirm hard reset u = (1-h)*u_pre and EMA p_sens / p_mid actually occurred
                    assert bool(((fs["h"] == 0.0) | (fs["h"] == 1.0)).all().item())
                    assert bool((fs["p"] > 0.0).any().item()) and bool((fs["p"] < 1.0).any().item())

    # (B) `s_W` scales the `W` candidate target `(1 - zW)*W + zW*(s_W * hW)` linearly without entering `tanh`
    g_sw = v4.init_v4_genome("bitanh")
    g_sw[v4.OFF_GRU : v4.V4_DIM] = 0.0
    g_sw[v4.OFF_GRU_BH] = 0.40
    g_sw[v4.OFF_GRU_BH + 1] = 0.70  # h_W = tanh(0.70) != 0, independent of s_W!
    g_sw[5] = 0.25   # b_ze[Exc]
    g_sw[6] = -0.50  # b_zW[Exc] -> z_W = sigmoid(-0.50)
    db_sw_base = _clone_dev_bufs(v4.develop_v4_batch(g_sw[None, :], birth_seeds=[1], n_mid=32, device=dev))
    db_sw_base["W0"].zero_()
    pb_sw = pond.build_v3_pond_batch([5101], body_mode=pond.V3_BODY_JELLY, total_ticks=2, polarities=[1.0], device=dev)

    scaled_ratios: list[torch.Tensor] = []
    e_ticks: list[torch.Tensor] = []
    for sw_val in (0.5, 2.0, 10.0, 40.0):
        db_k = _clone_dev_bufs(db_sw_base)
        db_k["n_p4"][:, :, 1] = sw_val
        r_k = v4.run_v4_rollout(db_k, pb_sw, total_ticks=1, plastic=True, return_final_state=True, backend="torch")
        w1_k = r_k["final_state"]["W"]
        e1_k = r_k["final_state"]["e"]
        expected_w1 = torch.sigmoid(torch.tensor(-0.50)) * (sw_val * torch.tanh(torch.tensor(0.70)))
        assert float((w1_k - expected_w1).abs().max().item()) < 1e-5
        scaled_ratios.append(w1_k / sw_val)
        e_ticks.append(e1_k)
    for k_i in range(1, len(scaled_ratios)):
        assert float((scaled_ratios[k_i] - scaled_ratios[0]).abs().max().item()) < 1e-6
        assert float((e_ticks[k_i] - e_ticks[0]).abs().max().item()) == 0.0

    # (C) Theorem 1 (Convex-Hull Boundedness): extreme weights/rewards and `e` in [-0.9, 0.9]
    lo_b, hi_b = v4.make_wide_v4_bounds("bitanh")
    g_ext = _make_rich_v4_genomes(n=2, act_mode="bitanh", seed=4202)
    # Case 1: Section 4.2 extreme corners + b_ze=+2, b_zW=+2 + unit rewards -> strict |e| < 1.0 and |W| <= max(|W0|, s_W)
    g_ext[:, v4.OFF_GRU : v4.V4_DIM] = torch.where(
        torch.arange(v4.V4_GRU_DIM) % 2 == 0, hi_b[v4.OFF_GRU : v4.V4_DIM], lo_b[v4.OFF_GRU : v4.V4_DIM]
    )[None, :]
    g_ext[:, 5] = 2.0   # b_ze[Exc]
    g_ext[:, 6] = 2.0   # b_zW[Exc]
    g_ext[:, 10] = 2.0  # b_ze[Inhib]
    g_ext[:, 11] = 2.0  # b_zW[Inhib]
    g_ext[:, 4] = math.log(1.5)   # s_W[Exc] = 1.5
    g_ext[:, 9] = math.log(0.25)  # s_W[Inhib] = 0.25 (< W0 possible)
    db_ext = v4.develop_v4_batch(g_ext, birth_seeds=[91, 92], n_mid=n_mid, device=dev)
    nb_k_ext = (db_ext["nb_pk"] >> 12) & 0x7
    is_dale_ext = nb_k_ext != v4.V4_EDGE_SENS
    pb_ext = pond.build_v3_pond_batch([5101, 5102], body_mode=pond.V3_BODY_FISH, total_ticks=40, polarities=[1.0, -1.0], device=dev)
    rng_ext = torch.Generator(device="cpu").manual_seed(4203)
    r_ext_mod = (torch.randint(0, 2, (2, 40), generator=rng_ext).to(torch.float32) * 2.0 - 1.0) * 1.0
    e_init_9 = (torch.rand(db_ext["W0"].shape, generator=rng_ext) * 1.8) - 0.9  # uniformly in [-0.9, 0.9]

    w_bound_ext = torch.maximum(db_ext["W0"].abs(), db_ext["s_W"][:, :, None]) + 1e-6
    for start_e in (torch.zeros_like(e_init_9), e_init_9):
        st_cur: dict[str, Any] = {
            "u": torch.zeros((2, n_mid + 4), dtype=torch.float32),
            "h": torch.zeros((2, n_mid + 4), dtype=torch.float32),
            "p": torch.zeros((2, v4.V4_P_SENS + n_mid + 4), dtype=torch.float32),
            "e": start_e.clone(),
            "W": db_ext["W0"].clone(),
            "pond_state": pond.PondWorld(pb_ext).get_state(),
        }
        for _ in range(4):
            res_chk = v4.run_v4_rollout(
                db_ext, pb_ext, body_mode="fish", act_mode="bitanh", trace_mode="diff",
                plastic=True, r_shuf_ext=r_ext_mod, init_state=st_cur, total_ticks=10,
                return_final_state=True, backend="torch",
            )
            st_cur = res_chk["final_state"]
            assert bool(torch.isfinite(st_cur["e"]).all().item())
            assert bool(torch.isfinite(st_cur["W"]).all().item())
            assert float(st_cur["e"].abs().max().item()) < 1.0
            assert bool((st_cur["W"].abs() <= w_bound_ext).all().item()), (
                float((st_cur["W"].abs() - w_bound_ext).max().item())
            )
            assert float(st_cur["W"][is_dale_ext].min().item()) >= 0.0

    # Case 2: Catastrophic +/-12 weights & +/-500 rewards -> still zero exponential blow-up (|e| <= 1.0 in FP32, |W| <= max(|W0|, s_W))
    g_cat = g_ext.clone()
    g_cat[:, v4.OFF_GRU : v4.V4_DIM] = torch.tensor(
        [12.0 if i % 2 == 0 else -12.0 for i in range(v4.V4_GRU_DIM)], dtype=torch.float32
    )[None, :]
    g_cat[:, 5] = 10.0
    g_cat[:, 6] = 10.0
    g_cat[:, 10] = 10.0
    g_cat[:, 11] = 10.0
    db_cat = v4.develop_v4_batch(g_cat, birth_seeds=[91, 92], n_mid=n_mid, device=dev)
    wb_cat = torch.maximum(db_cat["W0"].abs(), db_cat["s_W"][:, :, None]) + 1e-6
    r_ext_500 = (torch.randint(0, 2, (2, 40), generator=rng_ext).to(torch.float32) * 2.0 - 1.0) * 500.0
    st_cat: dict[str, Any] = {
        "u": torch.zeros((2, n_mid + 4), dtype=torch.float32),
        "h": torch.zeros((2, n_mid + 4), dtype=torch.float32),
        "p": torch.zeros((2, v4.V4_P_SENS + n_mid + 4), dtype=torch.float32),
        "e": e_init_9.clone(),
        "W": db_cat["W0"].clone(),
        "pond_state": pond.PondWorld(pb_ext).get_state(),
    }
    res_cat = v4.run_v4_rollout(
        db_cat, pb_ext, body_mode="fish", act_mode="bitanh", trace_mode="diff",
        plastic=True, r_shuf_ext=r_ext_500, init_state=st_cat, total_ticks=40,
        return_final_state=True, backend="torch",
    )
    fs_cat = res_cat["final_state"]
    assert bool(torch.isfinite(fs_cat["e"]).all().item()) and bool(torch.isfinite(fs_cat["W"]).all().item())
    assert float(fs_cat["e"].abs().max().item()) <= 1.0
    assert bool((fs_cat["W"].abs() <= wb_cat).all().item())
    assert float(fs_cat["W"][is_dale_ext].min().item()) >= 0.0

    # (D) Theorem 2 (`omit_sens == 0.0` Dark Room Invariant) across ALL 12 arms with large drift biases!
    pb_dk_by_body = {
        bm: pond.build_v3_pond_batch([5101, 5102], body_mode=bm, total_ticks=24, polarities=[1.0, -1.0], device=dev)
        for bm in (pond.V3_BODY_JELLY, pond.V3_BODY_FISH)
    }
    pb_perm_by_body = {}
    tau_s = torch.tensor([12, 5, 14, 0, 9, 13, 3, 7, 15, 2, 10, 4, 1, 8, 11, 6], dtype=torch.long)
    tau_m = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_tm = torch.argsort(tau_m)
    tis_gather = torch.cat([torch.arange(n_mid, dtype=torch.long), n_mid + inv_tm], dim=0)
    for bm in (pond.V3_BODY_JELLY, pond.V3_BODY_FISH):
        pb_perm_by_body[bm] = pond.permute_pond_batch_ports(pb_dk_by_body[bm], tau_s, tau_m)

    for arm in v4.ALL_V4_ARMS:
        sp = v4.parse_v4_arm(arm)
        _, b_id = v4.normalize_body_mode(sp.body_mode)
        g_dk = _make_rich_v4_genomes(n=2, act_mode=sp.act_mode, seed=4300)
        # Inject large non-zero drift biases: b_ze=+3, b_zW=+3, b_r=-2, b_h=+2 (W drifts in the dark!)
        g_dk[:, 5] = 3.0
        g_dk[:, 6] = 3.0
        g_dk[:, 10] = 3.0
        g_dk[:, 11] = 3.0
        g_dk[:, v4.OFF_GRU_BR : v4.OFF_GRU_BR + 2] = -2.0
        g_dk[:, v4.OFF_GRU_BH : v4.V4_DIM] = 2.0

        db_dk = v4.develop_v4_batch(
            g_dk, birth_seeds=[201, 202], n_mid=n_mid,
            body_mode=b_id, act_mode=sp.act_mode, trace_mode=sp.trace_mode, device=dev,
        )
        pb_b = pb_dk_by_body[b_id]
        r_dk = v4.run_v4_rollout(
            db_dk, pb_b, total_ticks=24, plastic=True, omit_sens=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        fs_dk = r_dk["final_state"]
        ps_dk = fs_dk["pond_state"]
        # Confirm W actually drifted in the dark (non-vacuous bias drift test!)
        assert float((fs_dk["W"] - db_dk["W0"]).abs().max().item()) > 1e-2, arm
        assert bool(torch.isfinite(fs_dk["W"]).all().item())
        assert float(fs_dk["u"].abs().max().item()) == 0.0, arm
        assert float(fs_dk["h"].abs().max().item()) == 0.0, arm
        assert float(r_dk["max_abs_p"].abs().max().item()) == 0.0, arm
        assert float(ps_dk["x"].abs().max().item()) == 0.0, arm
        assert float(ps_dk["y"].abs().max().item()) == 0.0, arm
        assert float(r_dk["mean_speed"].abs().max().item()) == 0.0, arm
        assert float(r_dk["rew_trace"].abs().max().item()) == 0.0, arm

        # (E) Theorem 3 (`dual_perm == 0.0` across ALL 12 arms, including `omit_ctx`)
        r_b0 = v4.run_v4_rollout(
            db_dk, pb_b, total_ticks=24, plastic=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        db_p = v4.permute_v4_dev_bufs(db_dk, tau_s=tau_s, tau_m=tau_m)
        r_dp = v4.run_v4_rollout(
            db_p, pb_perm_by_body[b_id], total_ticks=24, plastic=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        assert float((r_b0["final_state"]["pond_state"]["x"] - r_dp["final_state"]["pond_state"]["x"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["final_state"]["pond_state"]["y"] - r_dp["final_state"]["pond_state"]["y"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["final_state"]["pond_state"]["th"] - r_dp["final_state"]["pond_state"]["th"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["rew_trace"] - r_dp["rew_trace"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["final_state"]["u"][:, tis_gather] - r_dp["final_state"]["u"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["final_state"]["h"][:, tis_gather] - r_dp["final_state"]["h"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["final_state"]["W"][:, tis_gather, :] - r_dp["final_state"]["W"]).abs().max().item()) == 0.0, arm
        assert float((r_b0["final_state"]["e"][:, tis_gather, :] - r_dp["final_state"]["e"]).abs().max().item()) == 0.0, arm

        r_ctx = v4.run_v4_rollout(
            db_dk, pb_b, total_ticks=24, plastic=True, omit_ctx=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        r_ctx_dp = v4.run_v4_rollout(
            db_p, pb_perm_by_body[b_id], total_ticks=24, plastic=True, omit_ctx=True,
            return_rew_trace=True, return_final_state=True, backend="torch",
        )
        assert float((r_ctx["rew_trace"] - r_ctx_dp["rew_trace"]).abs().max().item()) == 0.0, arm
        assert float((r_ctx["final_state"]["W"][:, tis_gather, :] - r_ctx_dp["final_state"]["W"]).abs().max().item()) == 0.0, arm

    # (F) Theorem 3 (`no_plast`): W == W0, e == 0.0, and inversion-twin `0.5*(j_orig + j_flip) <= 1e-7`
    for bm, bname in ((pond.V3_BODY_JELLY, "jelly"), (pond.V3_BODY_FISH, "fish")):
        pb_w = pond.build_v3_pond_batch([5201, 5202, 5203, 5204], body_mode=bm, total_ticks=48, polarities=[1.0, -1.0, 1.0, -1.0], device=dev)
        pb_flip = pond.flip_pond_batch_polarity(pb_w)
        for act_m in ("bitanh", "postanh", "lif"):
            g_np = _make_rich_v4_genomes(n=4, act_mode=act_m, seed=4400 + bm)
            db_np = v4.develop_v4_batch(
                g_np, birth_seeds=[301, 302, 303, 304], n_mid=n_mid, body_mode=bm, act_mode=act_m, device=dev
            )
            r1 = v4.run_v4_rollout(db_np, pb_w, total_ticks=48, plastic=False, return_rew_trace=True, return_final_state=True, backend="torch")
            r2 = v4.run_v4_rollout(db_np, pb_flip, total_ticks=48, plastic=False, return_rew_trace=True, return_final_state=True, backend="torch")
            assert float((r1["final_state"]["W"] - db_np["W0"]).abs().max().item()) == 0.0, (bname, act_m)
            assert float(r1["final_state"]["e"].abs().max().item()) == 0.0, (bname, act_m)
            avg_j = 0.5 * (r1["j_life"] + r2["j_life"])
            assert float(avg_j.max().item()) <= 1e-7, (bname, act_m, avg_j.tolist())
            assert float((avg_j + r1["eff_mean"]).abs().max().item()) < 1e-6, (bname, act_m)
            assert float(r1["eff_mean"].max().item()) > 0.0, (bname, act_m)


# ---------------------------------------------------------------------------
# 5. Ablation Switches, Chunk Parity, Audits, Scaling & `presets`/`runner`
# ---------------------------------------------------------------------------

def test_v4_ablations_chunk_parity_audits_scaling_and_g4(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    n_mid = 48

    # (A) Chunk state continuation parity == 0.0 across `zero_h_fog` boundary (t=80) + SplitMix32 respawn
    gs = _make_rich_v4_genomes(n=2, act_mode="lif", seed=5001)
    db = v4.develop_v4_batch(
        gs, birth_seeds=[31, 32], n_mid=n_mid, body_mode="fish", act_mode="lif", trace_mode="diff", device=dev
    )
    pb = pond.build_v3_pond_batch([5201, 5202], body_mode=pond.V3_BODY_FISH, total_ticks=96, polarities=[1.0, -1.0], device=dev)
    pb.phi_fog[:] = 0      # dark fog starts at t=80 (triggered at end of t=79)
    pb.init_cx[0, 0] = 0.0
    pb.init_cy[0, 0] = 0.0
    pb.init_E[0, 0] = 0.152  # guaranteed SplitMix32 respawn

    r_full = v4.run_v4_rollout(
        db, pb, body_mode="fish", act_mode="lif", trace_mode="diff",
        plastic=True, zero_h_fog=True, total_ticks=96,
        return_rew_trace=True, return_final_state=True, backend="torch",
    )
    c1 = v4.run_v4_rollout(
        db, pb, body_mode="fish", act_mode="lif", trace_mode="diff",
        plastic=True, zero_h_fog=True, total_ticks=80,
        return_rew_trace=True, return_final_state=True, backend="torch",
    )
    c2 = v4.run_v4_rollout(
        db, pb, body_mode="fish", act_mode="lif", trace_mode="diff",
        plastic=True, zero_h_fog=True, total_ticks=16, init_state=c1["final_state"],
        return_rew_trace=True, return_final_state=True, backend="torch",
    )
    assert "r_bar" not in c1["final_state"] and "r_bar" not in c2["final_state"] and "r_bar" not in r_full["final_state"]
    assert float(r_full["patches_depleted"][0].item()) >= 1.0
    assert float(c1["final_state"]["u"][:, :n_mid].abs().max().item()) == 0.0
    assert float(c1["final_state"]["h"][:, :n_mid].abs().max().item()) == 0.0
    assert float(c1["final_state"]["p"][:, v4.V4_P_SENS : v4.V4_P_SENS + n_mid].abs().max().item()) == 0.0
    assert float((c2["j_life"] - r_full["j_life"]).abs().max().item()) == 0.0
    assert float((torch.cat([c1["rew_trace"], c2["rew_trace"]], dim=1) - r_full["rew_trace"]).abs().max().item()) == 0.0
    for fk in ("u", "h", "p", "e", "W"):
        assert float((c2["final_state"][fk] - r_full["final_state"][fk]).abs().max().item()) == 0.0, fk
    for pk in ("x", "y", "vx", "vy", "th", "om", "cx", "cy", "E"):
        assert float((c2["final_state"]["pond_state"][pk] - r_full["final_state"]["pond_state"][pk]).abs().max().item()) == 0.0, pk

    # (B) Individual ablation switches: `freeze_mid_plast`, `ablate_inhib`, `lesion_mask`, `tax_neg005`
    g_bi = _make_rich_v4_genomes(n=2, act_mode="bitanh", seed=5002)
    db_bi = v4.develop_v4_batch(
        g_bi, birth_seeds=[41, 42], n_mid=n_mid, body_mode="jelly", act_mode="bitanh", trace_mode="diff", device=dev
    )
    pb_j = pond.build_v3_pond_batch([5201, 5202], body_mode=pond.V3_BODY_JELLY, total_ticks=40, polarities=[1.0, -1.0], device=dev)

    # freeze_mid_plast: mid W frozen == W0, mid e == 0.0, motor W updates
    r_fm = v4.run_v4_rollout(db_bi, pb_j, total_ticks=24, plastic=True, freeze_mid_plast=True, return_final_state=True, backend="torch")
    assert float((r_fm["final_state"]["W"][:, :n_mid, :] - db_bi["W0"][:, :n_mid, :]).abs().max().item()) == 0.0
    assert float(r_fm["final_state"]["e"][:, :n_mid, :].abs().max().item()) == 0.0
    assert float((r_fm["final_state"]["W"][:, n_mid:, :] - db_bi["W0"][:, n_mid:, :]).abs().max().item()) > 1e-5

    # lesion_mask: u=h=p=e=0 and frozen W == W0 on lesioned middle nodes
    l_mask = torch.zeros((2, n_mid), dtype=torch.bool)
    l_mask[:, : n_mid // 4] = True
    r_les = v4.run_v4_rollout(db_bi, pb_j, total_ticks=24, plastic=True, lesion_mask=l_mask, return_final_state=True, backend="torch")
    fs_l = r_les["final_state"]
    assert float(fs_l["u"][:, : n_mid // 4].abs().max().item()) == 0.0
    assert float(fs_l["h"][:, : n_mid // 4].abs().max().item()) == 0.0
    assert float(fs_l["p"][:, v4.V4_P_SENS : v4.V4_P_SENS + n_mid // 4].abs().max().item()) == 0.0
    assert float(fs_l["e"][:, : n_mid // 4, :].abs().max().item()) == 0.0
    assert float((fs_l["W"][:, : n_mid // 4, :] - db_bi["W0"][:, : n_mid // 4, :]).abs().max().item()) == 0.0

    # ablate_inhib: masks Inhib synaptic drive (including M->I feedback) while muscle m_k STILL reads Inhib motor neuron!
    d_syn = _clone_dev_bufs(db_bi)
    d_syn["nb_pk"].zero_()
    d_syn["W0"].zero_()
    d_syn["node_type"].zero_()
    d_syn["node_type"][:, 0] = v4.V4_TYPE_EXC
    d_syn["node_type"][:, 1] = v4.V4_TYPE_INHIB
    d_syn["node_type"][:, 2] = v4.V4_TYPE_EXC
    d_syn["node_type"][:, n_mid] = v4.V4_TYPE_INHIB
    sens_hi, exc_hi, inh_hi = v4.V4_EDGE_SENS << 12, v4.V4_TYPE_EXC << 12, v4.V4_TYPE_INHIB << 12
    for slot, sp in enumerate((12, 13, 14, 15)):
        d_syn["nb_pk"][:, 0, slot] = sens_hi | sp
        d_syn["W0"][:, 0, slot] = 2.0
        d_syn["nb_pk"][:, 2, slot] = sens_hi | sp
        d_syn["W0"][:, 2, slot] = 0.8
    d_syn["nb_pk"][:, n_mid, 0] = exc_hi | (v4.V4_P_SENS + 0)
    d_syn["W0"][:, n_mid, 0] = 2.5
    d_syn["nb_pk"][:, 2, 4] = inh_hi | (v4.V4_P_SENS + n_mid)
    d_syn["W0"][:, 2, 4] = 3.0
    d_syn["n_p4"][:, :, 0] = 1.0  # lam_u = 1.0

    pb_syn = pond.build_v3_pond_batch([5101, 5102], body_mode=pond.V3_BODY_JELLY, total_ticks=4, polarities=[1.0, -1.0], device=dev)
    pb_syn.sens_perm[:] = torch.arange(16, dtype=torch.int32)
    pb_syn.inv_mot_perm[:] = torch.arange(4, dtype=torch.int32)
    o_inh_on = v4.run_v4_rollout(d_syn, pb_syn, act_mode="postanh", plastic=False, ablate_inhib=False, total_ticks=3, return_final_state=True, return_traj_stride=1, backend="torch")
    o_inh_off = v4.run_v4_rollout(d_syn, pb_syn, act_mode="postanh", plastic=False, ablate_inhib=True, total_ticks=3, return_final_state=True, return_traj_stride=1, backend="torch")
    assert float(o_inh_on["traj"]["m_log"][0, 1, 0].item()) > 0.5
    assert float((o_inh_on["traj"]["m_log"][:, :, 0] - o_inh_off["traj"]["m_log"][:, :, 0]).abs().max().item()) == 0.0
    assert float(o_inh_off["final_state"]["u"][0, 2].item()) > float(o_inh_on["final_state"]["u"][0, 2].item()) + 1.0

    # tax_neg005: non-zero sensitivity from t=1 when b_zW is active, proving `r_bar` was truly removed!
    r_base_1 = v4.run_v4_rollout(db_bi, pb_j, total_ticks=1, plastic=True, tax_offset=0.0, return_final_state=True, backend="torch")
    r_tax_1 = v4.run_v4_rollout(db_bi, pb_j, total_ticks=1, plastic=True, tax_offset=-0.05, return_final_state=True, backend="torch")
    assert float((r_base_1["final_state"]["W"] - r_tax_1["final_state"]["W"]).abs().max().item()) > 1e-4

    # no_fog & shuf_rew direct mechanism checks inside fog window [80, 100)
    pb_fog = pond.build_v3_pond_batch([5201, 5202], body_mode=pond.V3_BODY_JELLY, total_ticks=100, polarities=[1.0, -1.0], device=dev)
    pb_fog.phi_fog[:] = 0
    r_fbase = v4.run_v4_rollout(db_bi, pb_fog, total_ticks=100, plastic=True, return_rew_trace=True, return_final_state=True, backend="torch")
    r_nf = v4.run_v4_rollout(db_bi, pb_fog, total_ticks=100, plastic=True, no_fog=True, return_final_state=True, backend="torch")
    assert float((r_nf["final_state"]["h"] - r_fbase["final_state"]["h"]).abs().max().item()) > 1e-4
    r_sh = v4.run_v4_rollout(
        db_bi, pb_fog, total_ticks=100, plastic=True,
        r_shuf_ext=(-r_fbase["rew_trace"] + 0.3), return_final_state=True, backend="torch",
    )
    assert float((r_sh["final_state"]["W"] - r_fbase["final_state"]["W"]).abs().max().item()) > 1e-4

    # (C) Full `evaluate_v4_full` smoke + `compute_v4_gru2d_audit` + `compute_v4_adult_convergence_profile`
    expected_10 = (
        "no_plast", "shuf_rew", "omit_sens", "omit_ctx", "no_fog",
        "zero_h_fog", "freeze_mid_plast", "euclid_topo", "ablate_inhib", "tax_neg005",
    )
    assert v4.V4_ABLATIONS == expected_10
    ev = v4.evaluate_v4_full(
        genome=g_bi[0],
        arm="v4_jelly_bitanh_diff_gru2d",
        eval_seeds=[5201, 5202],
        eval_reps=1,
        abl_reps=1,
        n_mid=n_mid,
        total_ticks=48,
        run_ablations=True,
        run_live_diag=True,
        run_adult_conv=True,
        run_gru2d_audit=True,
        diag_ticks=24,
        traj_stride=12,
        traj_worlds=2,
        device=dev,
        backend="torch",
    )
    assert set(ev["ablations"].keys()) == set(expected_10)
    for ak in expected_10:
        assert "j_life" in ev["ablations"][ak] and "p_exact" in ev["ablations"][ak] and "p_holm" in ev["ablations"][ak]
    assert float(ev["ablations"]["omit_sens"]["j_life"]) == 0.0
    assert float(ev["ablations"]["tax_neg005"]["max_world_abs_diff"]) >= 0.0

    # `compute_v4_gru2d_audit` shapes & Exc/Inhib splits
    aud = ev["gru2d_audit"]
    assert aud["plast_mode"] == "gru2d" and aud["gru_dim"] == 34
    assert aud["dominant_type"] in ("exc", "inhib")
    assert set(aud["per_type_analytical"].keys()) == {"exc", "inhib"}
    dom_ana = aud["per_type_analytical"][aud["dominant_type"]]
    assert aud["quadrant_three_factor_score"] == dom_ana["quadrant_three_factor_score"]
    assert aud["quadrant_three_factor_score_op_mean"] == dom_ana["quadrant_three_factor_score_op_mean"]
    assert aud["e_channel_hebb_corr"] == dom_ana["e_channel_hebb_corr"]
    assert aud["reset_at_reward"] == dom_ana["reset_at_reward"]
    assert len(aud["operating_points"]) == 4
    for op in aud["operating_points"]:
        assert len(op["truth_table"]) == 8
        assert "quadrant_three_factor_corr" in op
    assert isinstance(aud["quadrant_three_factor_score"], float)
    rar = aud["reset_at_reward"]
    assert set(rar.keys()) >= {
        "z_e_idle_r0", "z_e_reward_pos02", "z_e_reward_neg02", "clear_trace_on_reward",
    }
    qg = aud["rollout_gate_quantiles"]
    assert qg is not None and qg["n_sampled_ticks"] >= 1
    for split_k in ("overall", "exc", "inhib"):
        for gn in ("z_e", "z_W", "r_e", "r_W"):
            st_g = qg[split_k][gn]
            assert st_g["n_samples"] > 0
            assert 0.0 <= st_g["p10"] <= st_g["med"] <= st_g["p90"] <= 1.0

    # `compute_v4_adult_convergence_profile`: all 12 segments contain both `w_*` and `e_*` keys
    ac = ev["adult_convergence"]
    assert len(ac) == 12
    for seg_i, row in enumerate(ac):
        assert row["seg"] == seg_i
        assert "seg_score" in row
        for wk in ("w_mid_mean_abs", "w_mid_max_abs", "w_mot_mean_abs", "w_mot_max_abs", "dw_seg_mean_abs", "dw_seg_max_abs"):
            assert wk in row and math.isfinite(row[wk])
        for ek in ("e_mid_mean_abs", "e_mid_max_abs", "e_mot_mean_abs", "e_mot_max_abs", "de_seg_mean_abs", "de_seg_max_abs"):
            assert ek in row and math.isfinite(row[ek])

    # (D) Dynamic scaling `n_mid in {48, 64}`
    pb_sc = pond.build_v3_pond_batch([5201], body_mode=pond.V3_BODY_FISH, total_ticks=6, polarities=[1.0], device=dev)
    for nm in (48, 64):
        db_sc = v4.develop_v4_batch(g_bi[:1], birth_seeds=[101], n_mid=nm, body_mode="fish", act_mode="bitanh", device=dev)
        assert db_sc["nb_pk"].shape == (1, nm + 4, 12)
        assert db_sc["node_type"].shape == (1, nm + 4)
        assert db_sc["n_p4"].shape == (1, nm + 4, 4)
        inv_sc = _graph_invariants(db_sc["nb_pk"][0], n_mid=nm)
        assert inv_sc["s_to_m_shortcuts"] == 0 and inv_sc["self_loops"] == 0 and inv_sc["s_out_min"] >= 1
        out_sc = v4.run_v4_rollout(db_sc, pb_sc, total_ticks=6, plastic=True, return_final_state=True, backend="torch")
        assert out_sc["final_state"]["h"].shape == (1, nm + 4)
        assert bool(torch.isfinite(out_sc["final_state"]["W"]).all().item())

    # (E) `presets` & `runner` helpers: `parse_v4_arms_spec`, `parse_v4_arm_body`, `_pack_g4_bundle` (zero test/secret files)
    assert len(presets.V4_ALL_12_ARMS) == 12
    assert set(presets.V4_ALL_12_ARMS) == set(v4.ALL_V4_ARMS)
    assert len(presets.parse_v4_arms_spec("all")) == 12
    assert len(presets.parse_v4_arms_spec("12")) == 12
    assert len(presets.parse_v4_arms_spec("gru2d")) == 12
    j_arms = presets.parse_v4_arms_spec("jelly")
    f_arms = presets.parse_v4_arms_spec("fish")
    assert len(j_arms) == 6 and all(presets.parse_v4_arm_body(a) == "jelly" for a in j_arms)
    assert len(f_arms) == 6 and all(presets.parse_v4_arm_body(a) == "fish" for a in f_arms)
    assert presets.parse_v4_arms_spec("half1") == j_arms
    assert presets.parse_v4_arms_spec("half2") == f_arms
    assert len(presets.parse_v4_arms_spec("lif")) == 4
    assert len(presets.parse_v4_arms_spec("diff")) == 6 and len(presets.parse_v4_arms_spec("state")) == 6
    assert presets.parse_v4_arms_spec("v4_fish_lif_state_gru2d,v4_jelly_bitanh_diff_gru2d,v4_fish_lif_state_gru2d") == [
        "v4_fish_lif_state_gru2d",
        "v4_jelly_bitanh_diff_gru2d",
    ]
    assert presets.parse_arms_spec("v4", "jelly") == j_arms
    assert presets.parse_arm_body("v4", "v4_fish_lif_state_gru2d") == "fish"
    with pytest.raises(ValueError):
        presets.parse_v4_arms_spec("v4_jelly_bitanh_diff_hand")
    with pytest.raises(ValueError):
        presets.parse_v4_arm_body("unknown_body_arm")

    repo_root = io_utils._resolve_repo_root(allow_extract=False)
    tar_out = tmp_path / "celltype_v4_g4_pack.tar.gz"
    manifest = runner._pack_g4_bundle(repo_root, tar_out, preset_id="v4")
    assert tar_out.is_file()
    assert (tmp_path / "AUTODL_4090_LAUNCH_COMMANDS.md").is_file()
    assert (tmp_path / "manifest.json").is_file()
    assert hashlib.sha256(tar_out.read_bytes()).hexdigest() == manifest["sha256"]

    with tarfile.open(tar_out, "r:gz") as tf:
        members = tf.getnames()
    for req in (
        "experiments/evo/worlds/pond_v3.py",
        "experiments/evo/brains/celltype_v4.py",
        "experiments/evo/brains/celltype_v4_kernel.py",
        "experiments/evo/presets.py",
        "experiments/evo/runner.py",
        "experiments/genomic_agent/mac_ns_v9_ga.py",
        "AUTODL_4090_LAUNCH_COMMANDS.md",
        "manifest.json",
    ):
        assert req in members, f"Missing {req} from packed bundle"
    py_members = [m for m in members if m.endswith(".py")]
    assert all("/tests/" not in m and not Path(m).name.startswith("test_") and not m.endswith("_test.py") for m in py_members)
    io_utils.assert_no_secrets_in_files(repo_root, py_members)

    # Offline CPU `--mode summary` rebuild in tmp_path
    runs_dir = tmp_path / "v4_runs"
    runs_dir.mkdir(parents=True)
    for arm, jl, s0, s1, s2, fog in (
        ("v4_jelly_bitanh_diff_gru2d", 0.251, 0.27, 0.25, 0.23, 0.19),
        ("v4_fish_lif_state_gru2d", 0.198, 0.22, 0.19, 0.18, 0.14),
    ):
        (runs_dir / f"{arm}_s0_results.json").write_text(
            json.dumps(
                {
                    "arm": arm,
                    "j_life": jl,
                    "summary": {
                        "j_life": {"mean": jl},
                        "s0_score": {"mean": s0},
                        "s1_score": {"mean": s1},
                        "s2_score": {"mean": s2},
                        "revisit_240": {"mean": 0.18},
                        "fog_score": {"mean": fog},
                        "clear_score": {"mean": 0.28},
                    },
                    "firing_density": 0.24,
                    "always_1_frac": 0.01,
                    "mot_dead_port_frac": 0.0,
                    "ablations": {
                        "no_plast": {"j_life": -0.002},
                        "shuf_rew": {"j_life": 0.01},
                        "omit_sens": {"j_life": 0.0},
                        "omit_ctx": {"j_life": 0.16},
                        "zero_h_fog": {"j_life": 0.17},
                        "freeze_mid_plast": {"j_life": 0.05},
                        "ablate_inhib": {"j_life": 0.12},
                        "tax_neg005": {"j_life": 0.21},
                    },
                }
            ),
            encoding="utf-8",
        )
    rc = runner.main(["--mode", "summary", "--preset", "v4", "--runs-dir", str(runs_dir), "--arms", "all", "--seeds", "0"])
    assert rc == 0
    sum_p = runs_dir / "celltype_v4_g4_summary.json"
    assert sum_p.is_file()
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    assert summary["schema"] == "celltype_v4_g4_summary_v1"
    assert [r["arm"] for r in summary["leaderboard"]] == [
        "v4_jelly_bitanh_diff_gru2d",
        "v4_fish_lif_state_gru2d",
    ]
    lb_txt = "\n".join(runner._format_leaderboard_lines(summary, preset_id="v4"))
    assert "v4_jelly_bitanh_diff_gru2d" in lb_txt and "v4_fish_lif_state_gru2d" in lb_txt


def test_v4_atomic_json_sanitizes_hof_tensors(tmp_path: Path) -> None:
    """Verify JSON writers recursively convert Tensors (e.g. `hof_ver`), NumPy scalars/arrays, Paths, and NaN/Inf."""
    import numpy as np

    payload = {
        "train_log": {
            "milestones": {
                640: {"hof_ver": [(0.123, torch.full((v4.V4_DIM,), 0.25, dtype=torch.float32))]},
                1280: {"hof_ver": [(0.145, torch.arange(v4.V4_DIM, dtype=torch.float32))]},
            }
        },
        "metrics": np.asarray([1.5, float("nan"), float("inf")], dtype=np.float32),
        "scalar": np.float64(2.25),
        "ckpt": tmp_path / "arm_s0.pt",
    }
    p_g4 = tmp_path / "g4_out.json"
    p_mod = tmp_path / "model_out.json"
    io_utils._atomic_write_json(p_g4, payload)
    v4._save_atomic_json(p_mod, payload)

    d_g4 = json.loads(p_g4.read_text(encoding="utf-8"))
    d_mod = json.loads(p_mod.read_text(encoding="utf-8"))
    assert d_g4 == d_mod
    assert d_g4["train_log"]["milestones"]["640"]["hof_ver"][0][1] == [0.25] * v4.V4_DIM
    assert len(d_g4["train_log"]["milestones"]["1280"]["hof_ver"][0][1]) == v4.V4_DIM
    assert d_g4["metrics"] == [1.5, None, None]
    assert d_g4["scalar"] == 2.25
    assert isinstance(d_g4["ckpt"], str)


def test_v4_gru2d_audit_dominant_type_and_per_type_analytical() -> None:
    """Verify `compute_v4_gru2d_audit` evaluates both Exc/Inhib and resolves `dominant_type` consistently."""
    g = v4.init_v4_genome("bitanh").clone()
    # Set distinct Exc [2:7] vs Inhib [7:12] type5 params & positive GRU weights
    g[2:7] = torch.tensor([-1.0, 0.0, 0.0, -4.0, -3.0], dtype=torch.float32)   # Exc: s_W=1, b_ze=-4, b_zW=-3
    g[7:12] = torch.tensor([-1.0, 0.5, 1.5, 2.0, 4.0], dtype=torch.float32)    # Inhib: s_W=exp(1.5), b_ze=2, b_zW=4
    g[v4.OFF_GRU:] = 0.35

    # Without explicit dominant_type: follows b_type sign (>0 -> inhib, <=0 -> exc)
    g[v4.OFF_BTYPE] = 2.5
    aud_auto_inh = v4.compute_v4_gru2d_audit(g, pond_batch=None)
    assert aud_auto_inh["dominant_type"] == "inhib"
    assert set(aud_auto_inh["per_type_analytical"].keys()) == {"exc", "inhib"}
    exc_a = aud_auto_inh["per_type_analytical"]["exc"]
    inh_a = aud_auto_inh["per_type_analytical"]["inhib"]
    assert exc_a["reset_at_reward"] != inh_a["reset_at_reward"]
    assert aud_auto_inh["reset_at_reward"] == inh_a["reset_at_reward"]
    assert aud_auto_inh["quadrant_three_factor_score"] == inh_a["quadrant_three_factor_score"]

    # Explicit dominant_type override when pond_batch is absent
    aud_force_exc = v4.compute_v4_gru2d_audit(g, pond_batch=None, dominant_type="exc")
    assert aud_force_exc["dominant_type"] == "exc"
    assert aud_force_exc["reset_at_reward"] == exc_a["reset_at_reward"]
    assert aud_force_exc["quadrant_three_factor_score"] == exc_a["quadrant_three_factor_score"]

    # Default b_type <= 0 picks exc
    g[v4.OFF_BTYPE] = -2.5
    aud_auto_exc = v4.compute_v4_gru2d_audit(g, pond_batch=None)
    assert aud_auto_exc["dominant_type"] == "exc"
    assert aud_auto_exc["reset_at_reward"] == exc_a["reset_at_reward"]

