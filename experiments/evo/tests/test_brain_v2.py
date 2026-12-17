"""Offline CPU unit tests for Celltype Graph V2 Final (experiments.evo.brains.celltype_v2):
Dual-dimension subtractive 12-arm platform (`156D hand` / `216D mlp`, `3 act x 2 trace x 2 plast`),
universal removal of `a_act` (`a_act === 1.0`) and `* lam_u` drive shrinkage (`u_pre = (1-lam_u)*u + z_drv`),
whole-block crossover protection (`V2_HAND_WHOLE_BLOCKS=(1,2)`, `V2_MLP_WHOLE_BLOCKS=(1,2,3,4,5)`),
3 independent per-type `f_plast` subnets (`Exc / Inhib / Motor`, 3 x 20D = 60D) with zero cross-talk,
exact zero-degeneracy to pure Euclidean 12-NN, zero-nuclei 3D uniform development with strict Dale E/I,
Dale Inhib negative eligibility trace (`sgn_r=-1`), unbiased linear RPE (`delta = r_eff - r_bar`),
bounded LIF EMA `p_mid <= 1.0` & tick-mean `rho_bar` decay, every-outer-tick bias-free 20D `f_plast`
(`4->4(tanh)->1` with silent-edge exact 0.0 skip, non-reward updates, `W2_pl==0` no_plast degeneracy,
and `lam_w` independence), 12-mode dark-room exact 0.0 & `ro4_direct` unique-max tie rejection,
`dual_perm == 0.0`, `tax_neg005` shift invariance, all 9 paired causal ablations, dynamic `N_mid`
scaling `{192, 384, 768, 1152}`, `meta4i_v3` (`1000*f + 500`) affine invariance, live diagnostics
(incl. `always_1_frac`), gen=0 LIF survival probe, and 12-arm preset/runner helpers.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import pytest
import torch

from experiments.evo import io_utils, presets, runner
from experiments.evo.brains import celltype_v0 as v0
from experiments.evo.brains import celltype_v2 as v2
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


def _build_stream(world_tag: str, seeds: list[int], **kwargs: Any) -> Any:
    fn = getattr(v2, "build_v10b_stream", v0.build_v10b_stream)
    return fn(world_tag, seeds, **kwargs)


def _call_supported(fn: Any, *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _get_node_param(dev_bufs: dict[str, Any], name: str) -> torch.Tensor:
    """Read per-node parameter from packed `n_p4 = [lam_u, eta_w, lam_e_tick, lam_w]` or direct alias."""
    p4_map = {"lam_u": 0, "eta_w": 1, "lam_e_tick": 2, "lam_w": 3}
    if "n_p4" in dev_bufs and name in p4_map:
        return dev_bufs["n_p4"][:, :, p4_map[name]]
    if name in dev_bufs and isinstance(dev_bufs[name], torch.Tensor):
        return dev_bufs[name]
    raise KeyError(f"Parameter {name!r} not found in dev_bufs keys={sorted(dev_bufs.keys())}")


def _set_node_param(dev_bufs: dict[str, Any], name: str, val: torch.Tensor) -> None:
    """Update per-node parameter consistently across packed `n_p4` and direct aliases."""
    p4_map = {"lam_u": 0, "eta_w": 1, "lam_e_tick": 2, "lam_w": 3}
    if "n_p4" in dev_bufs and name in p4_map:
        n_p4 = dev_bufs["n_p4"].clone()
        n_p4[:, :, p4_map[name]] = val
        dev_bufs["n_p4"] = n_p4.contiguous()
    if name in dev_bufs and isinstance(dev_bufs[name], torch.Tensor):
        dev_bufs[name] = val.clone().contiguous()


def _set_global_param(dev_bufs: dict[str, Any], short_name: str, val: torch.Tensor) -> None:
    """Update global per-organism parameter across `g_<name>` and `<name>` aliases."""
    for key in (f"g_{short_name}", short_name):
        if key in dev_bufs and isinstance(dev_bufs[key], torch.Tensor):
            dev_bufs[key] = val.clone().contiguous()


def _clone_dev_bufs(dev_bufs: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in dev_bufs.items()}


def _graph_invariants(nb_pk_one: torch.Tensor, *, n_mid: int, a_ports: int = 4) -> dict[str, int]:
    """Compute exact incoming-graph invariants for a single developed organism `nb_pk[N_tis, K_IN]`."""
    n_tis = int(nb_pk_one.shape[0])
    assert n_tis == n_mid + a_ports
    _, src_idx = _unpack_nb_pk(nb_pk_one)

    motor_src = src_idx[n_mid:n_tis]
    s_to_m_shortcuts = int((motor_src < v2.V2_P_SENS).sum().item())

    self_ids = torch.arange(
        v2.V2_P_SENS, v2.V2_P_SENS + n_tis, dtype=src_idx.dtype, device=src_idx.device
    )[:, None]
    self_loops = int((src_idx == self_ids).sum().item())

    mid_src = src_idx[:n_mid]
    s_out_counts = torch.bincount(
        mid_src[mid_src < v2.V2_P_SENS].reshape(-1).to(torch.long),
        minlength=v2.V2_P_SENS,
    )
    s_out_min = int(s_out_counts.min().item())
    m_to_i_edges = int((mid_src >= (v2.V2_P_SENS + n_mid)).sum().item())
    return {
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "self_loops": self_loops,
        "s_out_min": s_out_min,
        "m_to_i_edges": m_to_i_edges,
    }


def _permute_v2_dev_bufs(
    dev_bufs: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> dict[str, Any]:
    """Permute sensory ports S and motor ports M identically across V2 developed buffers."""
    if hasattr(v2, "permute_v2_state_and_params"):
        res = v2.permute_v2_state_and_params(dev_bufs, port_perm=port_perm, action_perm=action_perm)
        return res[0] if isinstance(res, tuple) else res

    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    a_ports = int(dev_bufs.get("a_ports", v2.V2_A_PORTS))
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    assert int(pp.numel()) == v2.V2_P_SENS and int(ap.numel()) == a_ports

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    tis_perm = torch.cat([mid_ar, n_mid + ap], dim=0)
    src_perm = torch.cat([pp, v2.V2_P_SENS + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(torch.long)
    kind_old = nb_old & (~0xFFF)
    nb_new = (kind_old | inv_src[src_old])[:, tis_perm, :].contiguous()

    dev_p: dict[str, Any] = dict(dev_bufs)
    dev_p["nb_pk"] = nb_new
    dev_p["W0"] = dev_bufs["W0"][:, tis_perm, :].contiguous()
    if "n_p4" in dev_bufs and isinstance(dev_bufs["n_p4"], torch.Tensor):
        dev_p["n_p4"] = dev_bufs["n_p4"][:, tis_perm, :].contiguous()
    if "node_type" in dev_bufs and isinstance(dev_bufs["node_type"], torch.Tensor):
        dev_p["node_type"] = dev_bufs["node_type"][:, tis_perm].contiguous()
    for kn in ("pos_src", "z_cell", "cell_type_src"):
        if kn in dev_bufs and isinstance(dev_bufs[kn], torch.Tensor):
            dev_p[kn] = dev_bufs[kn][:, src_perm].contiguous()
    for kn in ("sigma_w0", "lam_u", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
        if kn in dev_bufs and isinstance(dev_bufs[kn], torch.Tensor):
            dev_p[kn] = dev_bufs[kn][:, tis_perm].contiguous()
    return dev_p


def _make_rich_v2_genomes(
    n: int = 2,
    *,
    act_mode: str = "bitanh",
    plast_mode: str = "hand",
    seed: int = 20261214,
) -> torch.Tensor:
    """Build non-chaotic 156D (hand) or 216D (mlp) V2 genomes with active 3D wiring and Exc + Inhib types."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dim = v2.V2_DIM_MLP if str(plast_mode).lower() in ("mlp", "1") else v2.V2_DIM_HAND
    lo, hi = v2.make_wide_v2_bounds(act_mode=act_mode, plast_mode=plast_mode)
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    gs = torch.zeros((n, dim), dtype=torch.float32)

    # Block 0 [0:19] (19D):
    #   0=log_d_ticks, 1=logit_lam_r, 2=log_gamma_d, 3=logit_lam_pre,
    #   4..8=type5[0] (Exc), 9..13=type5[1] (Inhib), 14..18=mot5
    #   each 5D = [log_sw0, logit_lam_u, log_eta_w, logit_lam_e_tick, logit_lam_w]
    gs[:, 0] = math.log(5.0)    # d_ticks = 5
    gs[:, 1] = _logit(0.15)     # lam_r = 0.15
    gs[:, 2] = math.log(1.0)    # gamma_d = 1.0
    gs[:, 3] = _logit(0.35)     # lam_pre = 0.35

    sw0_mid = 3.2 if act_mode == "lif" else 0.95
    sw0_mot = 2.4 if act_mode == "lif" else 0.90
    lam_u_mid = _logit(0.45) if act_mode == "lif" else _logit(0.65)
    eta_mid = 0.08 if dim == v2.V2_DIM_MLP else 0.20
    exc5 = torch.tensor(
        [math.log(sw0_mid), lam_u_mid, math.log(eta_mid), _logit(0.25), _logit(0.02)],
        dtype=torch.float32,
    )
    inh5 = torch.tensor(
        [math.log(sw0_mid * 0.90), lam_u_mid - 0.15, math.log(eta_mid * 0.9), _logit(0.30), _logit(0.025)],
        dtype=torch.float32,
    )
    mot5 = torch.tensor(
        [math.log(sw0_mot), lam_u_mid, math.log(eta_mid * 1.1), _logit(0.25), _logit(0.02)],
        dtype=torch.float32,
    )
    gs[:, 4:9] = exc5[None, :]
    gs[:, 9:14] = inh5[None, :]
    gs[:, 14:19] = mot5[None, :]

    # Block 1 [19:89] (70D):
    #   W1_cell(6,4)=24 [19:43], b1_cell(6)=6 [43:49],
    #   W2_cell(3,6)=18 [49:67], b2_cell(3)=3 [67:70],
    #   W_node(5,3)=15 [70:85], w_type(3)=3 [85:88], b_type(1)=1 [88:89]
    w1_cell = torch.zeros((n, 6, 4), dtype=torch.float32)
    w1_cell[:, 0, 0] = 2.0
    w1_cell[:, 1, 1] = 2.0
    w1_cell[:, 2, 2] = 2.0
    w1_cell[:, 3, 3] = 1.6
    w1_cell[:, 4, 0] = 1.5
    w1_cell[:, 4, 3] = -1.2
    w1_cell[:, 5, 1] = -1.4
    w1_cell[:, 5, 2] = 1.4
    b1_cell = torch.zeros((n, 6), dtype=torch.float32)

    w2_cell = torch.zeros((n, 3, 6), dtype=torch.float32)
    w2_cell[:, 0, 0] = 1.4
    w2_cell[:, 0, 3] = 0.9
    w2_cell[:, 1, 1] = 1.4
    w2_cell[:, 1, 4] = 0.8
    w2_cell[:, 2, 2] = 1.4
    w2_cell[:, 2, 5] = 0.8
    b2_cell = torch.zeros((n, 3), dtype=torch.float32)

    gs[:, 19:43] = w1_cell.reshape(n, 24)
    gs[:, 43:49] = b1_cell
    gs[:, 49:67] = w2_cell.reshape(n, 18)
    gs[:, 67:70] = b2_cell
    gs[:, 70:85] = g_lhs[:, 70:85] * 0.15
    # ~70% Exc, ~30% Inhib via w_type . z_n + b_type > 0
    gs[:, 85:88] = torch.tensor([1.8, 0.6, -0.5], dtype=torch.float32)[None, :]
    gs[:, 88] = -0.55

    # Block 2 [89:156] (67D): moderate single f_wire (10->5->2)
    gs[:, 89:156] = g_lhs[:, 89:156] * 0.45

    # Blocks 3..5 [156:216] (3 x 20D = 60D, mlp only):
    #   Block 3 [156:176] = f_plast_exc
    #   Block 4 [176:196] = f_plast_inhib
    #   Block 5 [196:216] = f_plast_mot
    if dim == v2.V2_DIM_MLP:
        w1_base = torch.tensor(
            [
                [ 1.2,  0.25, -0.15, -0.30],
                [-0.5,  0.80,  0.20, -0.45],
                [ 0.7, -0.30,  0.40, -0.25],
                [ 0.4,  0.20, -0.35, -0.60],
            ],
            dtype=torch.float32,
        )
        w2_base = torch.tensor([0.75, 0.35, -0.25, 0.50], dtype=torch.float32)
        for pt in range(3):
            off = 156 + pt * 20
            scale_pt = 1.0 + 0.12 * float(pt)
            gs[:, off : off + 16] = (w1_base * scale_pt).reshape(1, 16).expand(n, 16) + 0.05 * g_lhs[:, off : off + 16]
            gs[:, off + 16 : off + 20] = (w2_base * (1.0 - 0.10 * float(pt))).reshape(1, 4).expand(n, 4) + 0.05 * g_lhs[:, off + 16 : off + 20]

    return gs


def _make_custom_stream(
    obs_unit: torch.Tensor,
    *,
    ready_unit: torch.Tensor | None = None,
    target_unit: torch.Tensor | None = None,
    phase_unit: torch.Tensor | None = None,
    input_mode: str = "clamped",
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
) -> v0.V10BStream:
    """Create a tiny deterministic V10BStream for exact mathematical unit checks."""
    k_ticks, b_unit, p_dim = obs_unit.shape
    assert p_dim == v2.V2_P_SENS
    dev = obs_unit.device
    if ready_unit is None:
        ready_unit = torch.zeros((k_ticks, b_unit), dtype=torch.bool, device=dev)
    if target_unit is None:
        target_unit = torch.zeros((k_ticks, b_unit), dtype=torch.int64, device=dev)
    if phase_unit is None:
        phase_unit = torch.full((k_ticks, b_unit), int(v0.PHASE_CUE1), dtype=torch.int8, device=dev)
    return v0.V10BStream(
        world_tag="ep3_a4",
        split="dev",
        port_mode="typed",
        a_ports=v2.V2_A_PORTS,
        input_mode=input_mode,
        reward_offset=0.0,
        device=dev,
        unit_seeds=[5101 + i for i in range(b_unit)],
        b_unit=b_unit,
        world_ref=None,
        cfg=None,
        port_dim=v2.V2_P_SENS,
        action_dim=v2.V2_A_PORTS,
        total_ticks=k_ticks,
        r_hit=r_hit,
        r_miss=r_miss,
        r_off=r_off,
        obs_unit=obs_unit.contiguous(),
        target_unit=target_unit.contiguous(),
        ready_unit=ready_unit.contiguous(),
        phase_unit=phase_unit.contiguous(),
    )


def _decode_fn() -> Any:
    return getattr(v2, "decode_v2_genomes", getattr(v2, "decode_v2_genome", None))


def _zero_degen_fn() -> Any:
    return getattr(
        v2,
        "make_zero_degen_v2_genome",
        getattr(v2, "make_v2_zero_degenerate_genome", None),
    )


# ---------------------------------------------------------------------------
# 1. Dual 156D/216D Genome Dims, 3/6 Block Partitions, Whole Blocks & 12 Arms
# ---------------------------------------------------------------------------

def test_v2_dual_genome_dims_blocks_whole_blocks_and_12arms() -> None:
    assert v2.V2_DIM_HAND == 156
    assert v2.V2_DIM_MLP == 216
    assert v2.V2_N_PLAST_TYPES == 3
    assert v2.V2_K_IN == 12
    assert v2.V2_K_CAND == 32
    assert v2.V2_P_SENS == 16
    assert v2.V2_A_PORTS == 4
    assert v2.V2_N_TYPES == 2
    assert v2.V2_TYPE_EXC == 0
    assert v2.V2_TYPE_INHIB == 1
    assert v2.V2_EDGE_SENSMOT == 2
    assert tuple(v2.V2_TYPE_NAMES) == ("Exc", "Inhib")

    assert v2.V2_ACT_BITANH == 0
    assert v2.V2_ACT_POSTANH == 1
    assert v2.V2_ACT_LIF == 2
    assert v2.V2_TRACE_STATE == 0
    assert v2.V2_TRACE_DIFF == 1
    assert v2.V2_PLAST_HAND == 0
    assert v2.V2_PLAST_MLP == 1

    # 7-bit ablate_flags shared 1:1 with celltype_v2_kernel
    assert v2.ABL_NO_PLAST == (1 << 0)
    assert v2.ABL_OMIT_SENSORY == (1 << 1)
    assert v2.ABL_OMIT_CTX == (1 << 2)
    assert v2.ABL_OMIT_CUE1 == (1 << 3)
    assert v2.ABL_FREEZE_MID_PLAST == (1 << 4)
    assert v2.ABL_INHIB == (1 << 5)
    assert v2.ABL_HOLD_INPUT == (1 << 6)

    # Exact 3-block hand (156D) and 6-block mlp (216D) partitions
    assert v2.V2_HAND_BLOCKS == (slice(0, 19), slice(19, 89), slice(89, 156))
    assert v2.V2_HAND_WHOLE_BLOCKS == (1, 2)
    assert v2.V2_MLP_BLOCKS == (
        slice(0, 19),
        slice(19, 89),
        slice(89, 156),
        slice(156, 176),
        slice(176, 196),
        slice(196, 216),
    )
    assert v2.V2_MLP_WHOLE_BLOCKS == (1, 2, 3, 4, 5)

    cov_h = [i for sl in v2.V2_HAND_BLOCKS for i in range(*sl.indices(156))]
    cov_m = [i for sl in v2.V2_MLP_BLOCKS for i in range(*sl.indices(216))]
    assert cov_h == list(range(156))
    assert cov_m == list(range(216))

    # Full 12-arm matrix (3 act x 2 trace x 2 plast)
    expected_hand = (
        "v2_bitanh_diff_hand",
        "v2_bitanh_state_hand",
        "v2_postanh_diff_hand",
        "v2_postanh_state_hand",
        "v2_lif_diff_hand",
        "v2_lif_state_hand",
    )
    expected_mlp = (
        "v2_bitanh_diff_mlp",
        "v2_bitanh_state_mlp",
        "v2_postanh_diff_mlp",
        "v2_postanh_state_mlp",
        "v2_lif_diff_mlp",
        "v2_lif_state_mlp",
    )
    expected_12 = expected_hand + expected_mlp
    assert len(v2.ALL_V2_ARMS) == 12
    assert set(v2.ALL_V2_ARMS) == set(expected_12)
    assert set(v2.V2_ARM_SPECS.keys()) == set(expected_12)

    for arm in expected_12:
        spec = v2.parse_v2_arm(arm)
        assert spec is not None
    with pytest.raises(ValueError):
        v2.parse_v2_arm("v2_nonexistent_arm")

    # Bounds calibration: bitanh/postanh log_sw0 in [-2.0, 1.5], lif log_sw0 in [0.0, 2.6] & logit_lam_u in [-2.5, 1.5],
    # mlp Blocks 3..5 [156:216] in [-1.5, 1.5]
    lo_bi_h, hi_bi_h = v2.make_wide_v2_bounds(act_mode="bitanh", plast_mode="hand")
    lo_pos_m, hi_pos_m = v2.make_wide_v2_bounds(act_mode="postanh", plast_mode="mlp")
    lo_lif_m, hi_lif_m = v2.make_wide_v2_bounds(act_mode="lif", plast_mode="mlp")
    assert lo_bi_h.shape == (156,) and hi_bi_h.shape == (156,)
    assert lo_pos_m.shape == (216,) and hi_pos_m.shape == (216,)
    assert lo_lif_m.shape == (216,) and hi_lif_m.shape == (216,)
    for lo, hi in ((lo_bi_h, hi_bi_h), (lo_pos_m, hi_pos_m), (lo_lif_m, hi_lif_m)):
        assert bool((hi > lo).all().item())
        assert bool(torch.isfinite(lo).all().item()) and bool(torch.isfinite(hi).all().item())

    for base_off in (4, 9, 14):  # Exc, Inhib, Mot 5D base params [log_sw0, logit_lam_u, ...]
        assert math.isclose(float(lo_bi_h[base_off].item()), -2.0, abs_tol=1e-5)
        assert math.isclose(float(hi_bi_h[base_off].item()), 1.5, abs_tol=1e-5)
        assert math.isclose(float(lo_pos_m[base_off].item()), -2.0, abs_tol=1e-5)
        assert math.isclose(float(hi_pos_m[base_off].item()), 1.5, abs_tol=1e-5)
        assert math.isclose(float(lo_lif_m[base_off].item()), 0.0, abs_tol=1e-5)
        assert math.isclose(float(hi_lif_m[base_off].item()), 2.6, abs_tol=1e-5)
        assert math.isclose(float(lo_lif_m[base_off + 1].item()), -2.5, abs_tol=1e-5)
        assert math.isclose(float(hi_lif_m[base_off + 1].item()), 1.5, abs_tol=1e-5)

    assert float((lo_pos_m[156:216] - (-1.5)).abs().max().item()) < 1e-6
    assert float((hi_pos_m[156:216] - 1.5).abs().max().item()) < 1e-6

    decode_fn = _decode_fn()
    assert decode_fn is not None
    rng = torch.Generator(device="cpu").manual_seed(1101)
    for lo, hi, is_mlp in ((lo_bi_h, hi_bi_h, False), (lo_lif_m, hi_lif_m, True)):
        xs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng)
        dec = decode_fn(xs)
        assert bool(((dec["d_ticks"] >= 1) & (dec["d_ticks"] <= 48)).all().item())
        assert bool(((dec["lam_r"] > 0.0) & (dec["lam_r"] < 1.0)).all().item())
        assert bool((dec["gamma_d"] > 0.0).all().item())
        assert bool(((dec["lam_pre"] > 0.0) & (dec["lam_pre"] < 1.0)).all().item())
        assert "kappa_delta" not in dec and "beta_glob" not in dec and "a_act" not in dec
        if is_mlp:
            assert dec["W1_pl"].shape == (4, 3, 4, 4) and dec["W2_pl"].shape == (4, 3, 4)
        else:
            assert "W1_pl" not in dec and "W2_pl" not in dec
        for k, val in dec.items():
            if isinstance(val, torch.Tensor):
                assert bool(torch.isfinite(val).all().item()), k


# ---------------------------------------------------------------------------
# 2. Exact Zero-Degeneracy to Pure Euclidean 12-NN (Both 156D & 216D)
# ---------------------------------------------------------------------------

def test_v2_zero_degeneracy_exact_euclidean_12nn_both_dims() -> None:
    dev = torch.device("cpu")
    zero_fn = _zero_degen_fn()
    assert zero_fn is not None

    for plast_mode, exp_dim in (("hand", 156), ("mlp", 216)):
        g_deg = _call_supported(zero_fn, plast_mode=plast_mode)
        assert g_deg.shape == (exp_dim,), (plast_mode, g_deg.shape)
        assert bool(torch.isfinite(g_deg).all().item())

        # Exact zero checks on W2_cell [49:67], b2_cell [67:70], W_node [70:85], W2_wire+b2_wire [144:156]
        assert float(g_deg[49:67].abs().max().item()) == 0.0
        assert float(g_deg[67:70].abs().max().item()) == 0.0
        assert float(g_deg[70:85].abs().max().item()) == 0.0
        assert float(g_deg[144:156].abs().max().item()) == 0.0
        if plast_mode == "mlp":
            for pt in range(3):
                w2_sl = slice(156 + pt * 20 + 16, 156 + pt * 20 + 20)
                assert float(g_deg[w2_sl].abs().max().item()) == 0.0, f"W2_pl[{pt}] must be 0 in zero-degenerate mlp genome"

        d_full = _call_supported(
            v2.develop_v2_batch,
            g_deg[None, :],
            birth_seeds=[123],
            n_mid=128,
            act_mode="bitanh",
            plast_mode=plast_mode,
            allowed_types=(0, 1),
            euclid_topo=False,
            zero_birth_mu=False,
            device=dev,
        )
        d_euc = _call_supported(
            v2.develop_v2_batch,
            g_deg[None, :],
            birth_seeds=[123],
            n_mid=128,
            act_mode="bitanh",
            plast_mode=plast_mode,
            allowed_types=(0,),
            euclid_topo=True,
            zero_birth_mu=True,
            device=dev,
        )
        assert "n_p4" in d_full and d_full["n_p4"].shape == (1, 132, 4)
        assert "node_type" in d_full and d_full["node_type"].shape == (1, 132)
        assert int((d_full["node_type"][0, :128] != 0).sum().item()) == 0
        assert int((d_full["node_type"][0, 128:] != 2).sum().item()) == 0
        assert "n_p1" not in d_full, "n_p1 must be completely removed in favor of packed n_p4"
        assert int((d_full["cell_type_mid"] != v2.V2_TYPE_EXC).sum().item()) == 0
        assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
        assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
        assert float((d_full["n_p4"] - d_euc["n_p4"]).abs().max().item()) == 0.0
        for c in range(4):
            mid_vals = d_full["n_p4"][0, :128, c]
            assert float((mid_vals.max() - mid_vals.min()).item()) == 0.0, (plast_mode, c)


# ---------------------------------------------------------------------------
# 3. Zero-Nuclei 3D Uniform Dev, Strict Dale E/I & 5D Type Isolation
# ---------------------------------------------------------------------------

def test_v2_zero_nuclei_uniform_dev_dale_and_5d_type_isolation() -> None:
    dev = torch.device("cpu")
    n_mid = 192
    gs = _make_rich_v2_genomes(n=2, act_mode="bitanh", plast_mode="hand", seed=31415)

    d_bi = _call_supported(
        v2.develop_v2_batch,
        gs,
        birth_seeds=[11, 12],
        n_mid=n_mid,
        act_mode="bitanh",
        plast_mode="hand",
        allowed_types=(0, 1),
        device=dev,
    )
    pos_mid = d_bi["pos_src"][:, v2.V2_P_SENS : v2.V2_P_SENS + n_mid, :]
    assert float(pos_mid.min().item()) >= 0.02 - 1e-6
    assert float(pos_mid.max().item()) <= 0.98 + 1e-6
    assert float((pos_mid[0] - pos_mid[1]).abs().max().item()) > 1e-2

    # node_type alignment: mid matches cell_type_mid in {0,1}, motor is strictly 2
    nt = d_bi["node_type"]
    assert int((nt[:, :n_mid].to(torch.long) != d_bi["cell_type_mid"].to(torch.long)).sum().item()) == 0
    assert int((nt[:, n_mid:] != 2).sum().item()) == 0

    for b in range(2):
        inv = _graph_invariants(d_bi["nb_pk"][b], n_mid=n_mid, a_ports=v2.V2_A_PORTS)
        assert inv["s_to_m_shortcuts"] == 0
        assert inv["self_loops"] == 0
        assert inv["s_out_min"] >= 1

    edge_kind, src_idx = _unpack_nb_pk(d_bi["nb_pk"])
    is_sm = (src_idx < v2.V2_P_SENS) | (src_idx >= v2.V2_P_SENS + n_mid)
    assert int((edge_kind[is_sm] != v2.V2_EDGE_SENSMOT).sum().item()) == 0
    is_mid = ~is_sm
    b_idx = torch.arange(2, dtype=torch.long)[:, None, None].expand_as(src_idx)
    src_mid_t = d_bi["cell_type_mid"][b_idx[is_mid], (src_idx[is_mid] - v2.V2_P_SENS).to(torch.long)]
    assert int((edge_kind[is_mid] != src_mid_t).sum().item()) == 0

    m_exc = edge_kind == v2.V2_TYPE_EXC
    m_inh = edge_kind == v2.V2_TYPE_INHIB
    m_sm = edge_kind == v2.V2_EDGE_SENSMOT
    assert bool(m_exc.any().item()) and bool(m_inh.any().item()) and bool(m_sm.any().item())
    assert float(d_bi["W0"][m_exc].min().item()) >= 0.0
    assert float(d_bi["W0"][m_inh].min().item()) >= 0.0
    assert float(d_bi["W0"][m_sm].min().item()) < 0.0 and float(d_bi["W0"][m_sm].max().item()) > 0.0

    # Per-type 5D base isolation: Exc [4:9], Inhib [9:14], Mot [14:19]
    g0 = gs[0]
    d0 = _call_supported(
        v2.develop_v2_batch, g0[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", device=dev
    )
    ct0 = d0["cell_type_mid"][0]
    assert int((ct0 == 0).sum().item()) >= 10 and int((ct0 == 1).sum().item()) >= 10
    delta5 = torch.tensor([0.25, 0.35, 0.25, 0.25, 0.25], dtype=torch.float32)

    for t, off in ((0, 4), (1, 9)):
        g_t = g0.clone()
        g_t[off : off + 5] = g_t[off : off + 5] + delta5
        d_t = _call_supported(
            v2.develop_v2_batch, g_t[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", device=dev
        )
        assert int((d_t["nb_pk"] != d0["nb_pk"]).sum().item()) == 0
        mask_t = ct0 == t
        for kn in ("lam_u", "eta_w", "lam_e_tick", "lam_w"):
            diff = (_get_node_param(d_t, kn)[0] - _get_node_param(d0, kn)[0]).abs()
            assert float(diff[:n_mid][mask_t].min().item()) > 1e-4, (t, kn)
            assert float(diff[:n_mid][~mask_t].max().item()) == 0.0, (t, kn)
            assert float(diff[n_mid:].max().item()) == 0.0, (t, kn)

    g_m = g0.clone()
    g_m[14:19] = g_m[14:19] + delta5
    d_m = _call_supported(
        v2.develop_v2_batch, g_m[None, :], birth_seeds=[77], n_mid=n_mid, act_mode="bitanh", device=dev
    )
    for kn in ("lam_u", "eta_w", "lam_e_tick", "lam_w"):
        diff = (_get_node_param(d_m, kn)[0] - _get_node_param(d0, kn)[0]).abs()
        assert float(diff[:n_mid].max().item()) == 0.0, kn
        assert float(diff[n_mid:].min().item()) > 1e-4, kn

    # Post-plasticity Dale preservation across ALL 12 (3 act x 2 trace x 2 plast) modes
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)
    for plast_mode in ("hand", "mlp"):
        for act_mode in ("bitanh", "postanh", "lif"):
            g_act = _make_rich_v2_genomes(n=2, act_mode=act_mode, plast_mode=plast_mode, seed=31420)
            g_act[:, [6, 11, 16]] = math.log(0.35)  # strong eta_w
            d_act = _call_supported(
                v2.develop_v2_batch,
                g_act,
                birth_seeds=[11, 12],
                n_mid=128,
                act_mode=act_mode,
                plast_mode=plast_mode,
                device=dev,
            )
            ek, _ = _unpack_nb_pk(d_act["nb_pk"])
            for trace_mode in ("state", "diff"):
                out = v2.run_v2_rollout(
                    d_act, st, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    plastic=True, return_state=True, backend="torch",
                )
                tag = f"{act_mode}/{trace_mode}/{plast_mode}"
                assert float((out["W"] - d_act["W0"]).abs().max().item()) > 1e-4, tag
                assert float(out["W"][ek == v2.V2_TYPE_EXC].min().item()) >= 0.0, tag
                assert float(out["W"][ek == v2.V2_TYPE_INHIB].min().item()) >= 0.0, tag
                assert float(out["W"][ek == v2.V2_EDGE_SENSMOT].min().item()) < 0.0, tag


# ---------------------------------------------------------------------------
# 4. Universal Removal of `a_act` (`=== 1.0`) & `* lam_u` Drive Shrinkage
# ---------------------------------------------------------------------------

def test_v2_universal_no_a_act_and_no_lam_u_drive_shrinkage() -> None:
    """Verify ALL 3 activations (BiTanh, PosTanh, LIF) share exact `u_pre = (1-lam_u)*u + z_drv`
    and `a_act === 1.0` on BOTH middle and motor nodes (including motor `rho_acc += tanh(u_new)`).
    """
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_v2_genomes(n=1, act_mode="bitanh", plast_mode="hand", seed=4040)
    d_base = _call_supported(
        v2.develop_v2_batch, g, birth_seeds=[40], n_mid=n_mid, act_mode="bitanh", plast_mode="hand", device=dev
    )
    sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
    exc_hi = int(v2.V2_TYPE_EXC) << 12

    for act_mode in ("bitanh", "postanh", "lif"):
        d = _clone_dev_bufs(d_base)
        nb_pk = d["nb_pk"].clone()
        w0 = torch.zeros_like(d["W0"])
        nb_pk[0, 0, 0] = sm_hi | 0
        w0[0, 0, 0] = 0.6
        nb_pk[0, 1, 0] = sm_hi | 0
        w0[0, 1, 0] = -0.6
        nb_pk[0, 2, 0] = sm_hi | 0
        w0[0, 2, 0] = 1.2
        nb_pk[0, n_mid, 0] = exc_hi | (v2.V2_P_SENS + 2)
        w0[0, n_mid, 0] = 0.8

        d["nb_pk"] = nb_pk.contiguous()
        d["W0"] = w0.contiguous()
        _set_global_param(d, "d_ticks", torch.tensor([1], dtype=torch.int32, device=dev))
        _set_node_param(d, "lam_u", torch.full((1, n_mid + 4), 0.05, dtype=torch.float32, device=dev))
        _set_node_param(d, "eta_w", torch.zeros((1, n_mid + 4), dtype=torch.float32, device=dev))
        _set_node_param(d, "lam_w", torch.full((1, n_mid + 4), 0.5, dtype=torch.float32, device=dev))

        obs = torch.zeros((2, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
        obs[:, 0, 0] = 1.0
        ready = torch.tensor([[False], [True]], dtype=torch.bool, device=dev)
        st = _make_custom_stream(obs, ready_unit=ready, input_mode="clamped")

        out0 = v2.run_v2_rollout(
            d, st, act_mode=act_mode, trace_mode="state", plast_mode="hand",
            plastic=False, k_end=1, input_mode="clamped", return_state=True, backend="torch",
        )
        out1 = v2.run_v2_rollout(
            d, st, act_mode=act_mode, trace_mode="state", plast_mode="hand",
            plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
        )

        # Tick 0: Node 0 MUST have u = 0.6 (NOT 0.05*0.6 = 0.03!), Node 1 MUST have u = -0.6
        assert abs(float(out0["u"][0, 0].item()) - 0.6) < 1e-6, (act_mode, out0["u"][0, 0].item())
        assert abs(float(out0["u"][0, 1].item()) - (-0.6)) < 1e-6, (act_mode, out0["u"][0, 1].item())

        if act_mode == "bitanh":
            assert abs(float(out0["h"][0, 0].item()) - math.tanh(0.6)) < 1e-6
            assert abs(float(out0["h"][0, 1].item()) - math.tanh(-0.6)) < 1e-6
            assert abs(float(out0["h"][0, 2].item()) - math.tanh(1.2)) < 1e-6
            h2_t0 = math.tanh(1.2)
            assert abs(float(out1["u"][0, 0].item()) - (0.95 * 0.6 + 0.6)) < 1e-6
        elif act_mode == "postanh":
            assert abs(float(out0["h"][0, 0].item()) - math.tanh(0.6)) < 1e-6
            assert float(out0["h"][0, 1].item()) == 0.0
            assert abs(float(out0["h"][0, 2].item()) - math.tanh(1.2)) < 1e-6
            h2_t0 = math.tanh(1.2)
            assert abs(float(out1["u"][0, 0].item()) - (0.95 * 0.6 + 0.6)) < 1e-6
        else:  # lif
            assert float(out0["h"][0, 0].item()) == 0.0
            assert float(out0["h"][0, 1].item()) == 0.0
            assert float(out0["h"][0, 2].item()) == 1.0
            assert float(out0["u"][0, 2].item()) == 0.0
            h2_t0 = 1.0
            assert float(out1["h"][0, 0].item()) == 1.0
            assert float(out1["u"][0, 0].item()) == 0.0

        exp_u_mot = 0.8 * h2_t0
        assert abs(float(out1["u"][0, n_mid].item()) - exp_u_mot) < 1e-6, act_mode
        assert abs(float(out1["h"][0, n_mid].item()) - math.tanh(exp_u_mot)) < 1e-6, act_mode
        exp_w_mot = 0.8 * (1.0 - 0.5 * (math.tanh(exp_u_mot) ** 2))
        assert abs(float(out1["W"][0, n_mid, 0].item()) - exp_w_mot) < 1e-6, act_mode


# ---------------------------------------------------------------------------
# 5. Dale Inhib Negative Eligibility Trace (`sgn_r = -1`) & Signed Updates
# ---------------------------------------------------------------------------

def test_v2_dale_inhib_negative_eligibility_trace_sign() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_v2_genomes(n=1, act_mode="postanh", plast_mode="hand", seed=4141)
    d_base = _call_supported(
        v2.develop_v2_batch, g, birth_seeds=[41], n_mid=n_mid, act_mode="postanh", plast_mode="hand", device=dev
    )

    for act_mode in ("postanh", "bitanh", "lif"):
        for trace_mode in ("state", "diff"):
            d = _clone_dev_bufs(d_base)
            nb_pk = d["nb_pk"].clone()
            w0 = torch.zeros_like(d["W0"])
            ct_mid = d["cell_type_mid"].clone()
            ct_mid[0, 0] = v2.V2_TYPE_EXC
            ct_mid[0, 1] = v2.V2_TYPE_INHIB
            d["cell_type_mid"] = ct_mid
            nt = d["node_type"].clone()
            nt[0, 0] = 0
            nt[0, 1] = 1
            d["node_type"] = nt

            sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
            exc_hi = int(v2.V2_TYPE_EXC) << 12
            inh_hi = int(v2.V2_TYPE_INHIB) << 12

            nb_pk[0, 0, 0] = sm_hi | 0
            w0[0, 0, 0] = 2.0
            nb_pk[0, 1, 0] = sm_hi | 0
            w0[0, 1, 0] = 2.0

            nb_pk[0, 2, 0] = exc_hi | (v2.V2_P_SENS + 0)
            w0[0, 2, 0] = 1.2
            nb_pk[0, 2, 1] = inh_hi | (v2.V2_P_SENS + 1)
            w0[0, 2, 1] = 0.5
            nb_pk[0, 2, 2] = sm_hi | 1
            w0[0, 2, 2] = 2.0

            nb_pk[0, n_mid, 0] = exc_hi | (v2.V2_P_SENS + 0)
            w0[0, n_mid, 0] = 1.2
            nb_pk[0, n_mid, 1] = inh_hi | (v2.V2_P_SENS + 1)
            w0[0, n_mid, 1] = 0.5

            d["nb_pk"] = nb_pk.contiguous()
            d["W0"] = w0.contiguous()
            _set_global_param(d, "d_ticks", torch.tensor([1], dtype=torch.int32, device=dev))
            _set_global_param(d, "lam_r", torch.tensor([0.1], dtype=torch.float32, device=dev))
            _set_global_param(d, "lam_pre", torch.tensor([0.5], dtype=torch.float32, device=dev))
            _set_node_param(d, "lam_u", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
            _set_node_param(d, "eta_w", torch.full((1, n_mid + 4), 0.2, dtype=torch.float32, device=dev))
            _set_node_param(d, "lam_e_tick", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
            _set_node_param(d, "lam_w", torch.zeros((1, n_mid + 4), dtype=torch.float32, device=dev))

            obs = torch.zeros((2, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
            obs[0, 0, 0] = 1.0
            obs[1, 0, 0] = 1.0
            obs[1, 0, 1] = 1.0
            ready_hit = torch.tensor([[False], [True]], dtype=torch.bool, device=dev)
            tgt_hit = torch.tensor([[0], [0]], dtype=torch.int64, device=dev)
            tgt_miss = torch.tensor([[0], [1]], dtype=torch.int64, device=dev)

            st_hit = _make_custom_stream(obs, ready_unit=ready_hit, target_unit=tgt_hit, input_mode="clamped")
            st_miss = _make_custom_stream(obs, ready_unit=ready_hit, target_unit=tgt_miss, input_mode="clamped")

            out_hit = v2.run_v2_rollout(
                d, st_hit, act_mode=act_mode, trace_mode=trace_mode, plast_mode="hand",
                plastic=True, input_mode="clamped", return_state=True, backend="torch",
            )
            out_miss = v2.run_v2_rollout(
                d, st_miss, act_mode=act_mode, trace_mode=trace_mode, plast_mode="hand",
                plastic=True, input_mode="clamped", return_state=True, backend="torch",
            )

            tag = f"{act_mode}/{trace_mode}"
            e_mid_exc = float(out_hit["e"][0, 2, 0].item())
            e_mid_inh = float(out_hit["e"][0, 2, 1].item())
            assert e_mid_exc > 0.1 and e_mid_inh < -0.1, (tag, e_mid_exc, e_mid_inh)
            assert abs(e_mid_exc + e_mid_inh) < 1e-6, tag

            e_mot_exc = float(out_hit["e"][0, n_mid, 0].item())
            e_mot_inh = float(out_hit["e"][0, n_mid, 1].item())
            assert e_mot_exc > 0.1 and e_mot_inh < -0.1, (tag, e_mot_exc, e_mot_inh)
            assert abs(e_mot_exc + e_mot_inh) < 1e-6, tag

            dw_hit_exc = float((out_hit["W"][0, 2, 0] - w0[0, 2, 0]).item())
            dw_hit_inh = float((out_hit["W"][0, 2, 1] - w0[0, 2, 1]).item())
            dw_miss_exc = float((out_miss["W"][0, 2, 0] - w0[0, 2, 0]).item())
            dw_miss_inh = float((out_miss["W"][0, 2, 1] - w0[0, 2, 1]).item())
            assert dw_hit_exc > 1e-3 and dw_hit_inh < -1e-3, (tag, dw_hit_exc, dw_hit_inh)
            assert dw_miss_exc < -1e-3 and dw_miss_inh > 1e-3, (tag, dw_miss_exc, dw_miss_inh)
            assert abs(dw_hit_exc + dw_hit_inh) < 1e-6, tag
            assert abs(dw_miss_exc + dw_miss_inh) < 1e-6, tag


# ---------------------------------------------------------------------------
# 6. Unbiased Linear RPE (`delta = r_eff - r_bar`) Under 25% Hit / 75% Miss
# ---------------------------------------------------------------------------

def test_v2_unbiased_linear_rpe_25_75_zero_mean() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_v2_genomes(n=1, act_mode="postanh", plast_mode="hand", seed=5151)
    d = _call_supported(
        v2.develop_v2_batch, g, birth_seeds=[51], n_mid=n_mid, act_mode="postanh", plast_mode="hand", device=dev
    )

    nb_pk = d["nb_pk"].clone()
    w0 = torch.zeros_like(d["W0"])
    sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
    exc_hi = int(v2.V2_TYPE_EXC) << 12

    nb_pk[0, 0, 0] = sm_hi | 0
    w0[0, 0, 0] = 20.0
    nb_pk[0, n_mid + 0, 0] = exc_hi | (v2.V2_P_SENS + 0)
    w0[0, n_mid + 0, 0] = 2.0

    nb_pk[0, 1, 0] = sm_hi | 1
    w0[0, 1, 0] = 1.0
    nb_pk[0, 1, 1] = sm_hi | 0
    w0[0, 1, 1] = 20.0

    d["nb_pk"] = nb_pk.contiguous()
    d["W0"] = w0.contiguous()
    lam_r = 0.05
    eta_probe = 0.01
    _set_global_param(d, "d_ticks", torch.tensor([1], dtype=torch.int32, device=dev))
    _set_global_param(d, "lam_r", torch.tensor([lam_r], dtype=torch.float32, device=dev))
    _set_node_param(d, "lam_u", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
    eta_t = torch.zeros((1, n_mid + 4), dtype=torch.float32, device=dev)
    eta_t[0, 1] = eta_probe
    _set_node_param(d, "eta_w", eta_t)
    _set_node_param(d, "lam_e_tick", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
    _set_node_param(d, "lam_w", torch.zeros((1, n_mid + 4), dtype=torch.float32, device=dev))

    k_warm = 1
    n_cycles = 60
    k_total = k_warm + 4 * n_cycles
    obs = torch.zeros((k_total, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    obs[:, 0, 0] = 1.0
    obs[:, 0, 1] = 0.01
    ready = torch.ones((k_total, 1), dtype=torch.bool, device=dev)
    ready[0, 0] = False
    target = torch.ones((k_total, 1), dtype=torch.int64, device=dev)
    target[k_warm::4, 0] = 0

    st = _make_custom_stream(obs, ready_unit=ready, target_unit=target, input_mode="clamped")
    out_pre = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="state", plast_mode="hand", plastic=True,
        k_end=k_total - 4, input_mode="clamped", return_state=True, backend="torch",
    )
    out_end = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="state", plast_mode="hand", plastic=True,
        k_end=k_total, input_mode="clamped", return_state=True, backend="torch",
    )

    r_bar_ref = 0.0
    deltas: list[float] = []
    dw_cycle_ref = 0.0
    for idx in range(4 * n_cycles):
        r_eff = 1.0 if (idx % 4 == 0) else -1.0
        delta = r_eff - r_bar_ref
        deltas.append(delta)
        if idx >= 4 * (n_cycles - 1):
            dw_cycle_ref += eta_probe * math.tanh(delta * 0.01)
        r_bar_ref = r_bar_ref + lam_r * delta

    assert abs(float(out_end["r_bar"][0].item()) - r_bar_ref) < 1e-5
    assert abs(r_bar_ref - (-0.50)) < 0.05
    assert abs(sum(deltas[-80:]) / 80.0) < 1e-3

    dw_cycle_actual = float((out_end["W"][0, 1, 0] - out_pre["W"][0, 1, 0]).item())
    assert abs(dw_cycle_actual - dw_cycle_ref) < 1e-6
    assert abs(dw_cycle_actual / (4.0 * eta_probe * 0.01)) < 0.015


# ---------------------------------------------------------------------------
# 7. LIF Bounded EMA `p_mid <= 1.0` & Tick-Mean `rho_bar` Early-Spike Decay
# ---------------------------------------------------------------------------

def test_v2_lif_bounded_ema_p_and_rho_bar_decay() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_v2_genomes(n=1, act_mode="lif", plast_mode="hand", seed=6161)
    d_base = _call_supported(
        v2.develop_v2_batch, g, birth_seeds=[61], n_mid=n_mid, act_mode="lif", plast_mode="hand", device=dev
    )

    sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
    exc_hi = int(v2.V2_TYPE_EXC) << 12

    d_ema = _clone_dev_bufs(d_base)
    nb_ema = d_ema["nb_pk"].clone()
    w_ema = torch.zeros_like(d_ema["W0"])
    nb_ema[0, 0, 0] = sm_hi | 0
    w_ema[0, 0, 0] = 1.5
    d_ema["nb_pk"] = nb_ema.contiguous()
    d_ema["W0"] = w_ema.contiguous()
    _set_global_param(d_ema, "d_ticks", torch.tensor([8], dtype=torch.int32, device=dev))
    _set_global_param(d_ema, "lam_pre", torch.tensor([0.25], dtype=torch.float32, device=dev))
    _set_node_param(d_ema, "lam_u", torch.full((1, n_mid + 4), 0.1, dtype=torch.float32, device=dev))

    obs_ema = torch.zeros((4, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    obs_ema[:, 0, 0] = 1.0
    st_ema = _make_custom_stream(obs_ema, input_mode="clamped")
    out_ema = v2.run_v2_rollout(
        d_ema, st_ema, act_mode="lif", trace_mode="state", plast_mode="hand",
        plastic=False, input_mode="clamped", return_state=True, backend="torch",
    )
    p_src = out_ema["p_src"]
    p_mid = p_src[:, v2.V2_P_SENS : v2.V2_P_SENS + n_mid]
    p_sens = p_src[:, : v2.V2_P_SENS]
    assert float(p_mid.min().item()) >= 0.0 and float(p_mid.max().item()) <= 1.0 + 1e-6
    assert float(p_sens.min().item()) >= 0.0 and float(p_sens.max().item()) <= 1.0 + 1e-6
    expected_p32 = 1.0 - (1.0 - 0.25) ** 32
    assert abs(float(p_mid[0, 0].item()) - expected_p32) < 1e-5
    assert abs(float(p_sens[0, 0].item()) - expected_p32) < 1e-5

    d_rho = _clone_dev_bufs(d_base)
    nb_rho = d_rho["nb_pk"].clone()
    w_rho = torch.zeros_like(d_rho["W0"])
    nb_rho[0, 0, 0] = sm_hi | 0
    w_rho[0, 0, 0] = 2.0
    nb_rho[0, n_mid, 0] = exc_hi | (v2.V2_P_SENS + 0)
    w_rho[0, n_mid, 0] = 1.5

    d_rho["nb_pk"] = nb_rho.contiguous()
    d_rho["W0"] = w_rho.contiguous()
    _set_global_param(d_rho, "d_ticks", torch.tensor([4], dtype=torch.int32, device=dev))
    _set_node_param(d_rho, "lam_u", torch.full((1, n_mid + 4), 0.2, dtype=torch.float32, device=dev))
    _set_node_param(d_rho, "eta_w", torch.zeros((1, n_mid + 4), dtype=torch.float32, device=dev))
    _set_node_param(d_rho, "lam_w", torch.full((1, n_mid + 4), 0.4, dtype=torch.float32, device=dev))

    obs_rho = torch.zeros((1, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    obs_rho[0, 0, 0] = 1.0
    ready_rho = torch.ones((1, 1), dtype=torch.bool, device=dev)
    st_rho = _make_custom_stream(obs_rho, ready_unit=ready_rho, input_mode="pulse")
    out_rho = v2.run_v2_rollout(
        d_rho, st_rho, act_mode="lif", trace_mode="state", plast_mode="hand",
        plastic=True, input_mode="pulse", return_state=True, backend="torch",
    )
    assert float(out_rho["h"][0, 0].item()) == 0.0
    assert abs(float(out_rho["W"][0, 0, 0].item()) - 2.0 * (1.0 - 0.4 * (0.25 ** 2))) < 1e-6


# ---------------------------------------------------------------------------
# 8. Every-Tick `f_plast` (`PLAST_MLP`): Formula, Silent Skip, Non-Reward,
#    `W2_pl==0` Degeneracy, `lam_w` Independence, `freeze_mid_plast` & Dale
# ---------------------------------------------------------------------------

def test_v2_f_plast_mlp_every_tick_silent_zero_nonreward_and_w2_zero_degen() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_v2_genomes(n=1, act_mode="postanh", plast_mode="mlp", seed=8282)
    d_base = _call_supported(
        v2.develop_v2_batch, g, birth_seeds=[82], n_mid=n_mid, act_mode="postanh", plast_mode="mlp", device=dev
    )

    sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
    exc_hi = int(v2.V2_TYPE_EXC) << 12

    d = _clone_dev_bufs(d_base)
    nb_pk = d["nb_pk"].clone()
    w0 = torch.zeros_like(d["W0"])
    nt = d["node_type"].clone()
    nt[0, 0] = 0  # Exc
    nt[0, 1] = 0  # Silent Exc
    nt[0, n_mid:] = 2  # Motor
    d["node_type"] = nt

    nb_pk[0, 0, 0] = sm_hi | 0
    w0[0, 0, 0] = 1.5
    nb_pk[0, 0, 1] = sm_hi | 2
    w0[0, 0, 1] = 0.65
    nb_pk[0, 1, 0] = sm_hi | 2
    w0[0, 1, 0] = 0.77
    nb_pk[0, n_mid, 0] = exc_hi | (v2.V2_P_SENS + 0)
    w0[0, n_mid, 0] = 2.0

    w1_exc = torch.tensor(
        [
            [ 1.1,  0.4, -0.2, -0.5],
            [-0.3,  0.9,  0.3, -0.6],
            [ 0.8, -0.2,  0.5, -0.3],
            [ 0.5,  0.3, -0.4, -0.8],
        ],
        dtype=torch.float32,
        device=dev,
    )
    w2_exc = torch.tensor([0.8, -0.4, 0.6, 0.5], dtype=torch.float32, device=dev)
    w1_pl = torch.stack([w1_exc, w1_exc * 0.7, w1_exc * 1.2], dim=0)[None, ...]  # (1, 3, 4, 4)
    w2_pl = torch.stack([w2_exc, w2_exc * 0.8, w2_exc * 0.9], dim=0)[None, ...]  # (1, 3, 4)

    d["nb_pk"] = nb_pk.contiguous()
    d["W0"] = w0.contiguous()
    d["w1_pl"] = w1_pl.contiguous()
    d["w2_pl"] = w2_pl.contiguous()
    eta_val = 0.25
    _set_global_param(d, "d_ticks", torch.tensor([1], dtype=torch.int32, device=dev))
    _set_global_param(d, "lam_r", torch.tensor([0.1], dtype=torch.float32, device=dev))
    _set_node_param(d, "lam_u", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
    _set_node_param(d, "eta_w", torch.full((1, n_mid + 4), eta_val, dtype=torch.float32, device=dev))
    _set_node_param(d, "lam_e_tick", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
    _set_node_param(d, "lam_w", torch.full((1, n_mid + 4), 0.3, dtype=torch.float32, device=dev))

    obs = torch.zeros((2, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    obs[:, 0, 0] = 1.0
    ready_none = torch.zeros((2, 1), dtype=torch.bool, device=dev)
    ready_t1 = torch.tensor([[False], [True]], dtype=torch.bool, device=dev)
    tgt = torch.zeros((2, 1), dtype=torch.int64, device=dev)

    st_nr = _make_custom_stream(obs, ready_unit=ready_none, target_unit=tgt, input_mode="clamped")
    st_r1 = _make_custom_stream(obs, ready_unit=ready_t1, target_unit=tgt, input_mode="clamped")

    # (A) Non-reward tick (ready=False): HAND does NOT update; MLP DOES update active Exc node 0, while silent node 1 stays 0.0!
    out_hand_nr = v2.run_v2_rollout(
        d, st_nr, act_mode="postanh", trace_mode="state", plast_mode="hand",
        plastic=True, k_end=1, input_mode="clamped", return_state=True, backend="torch",
    )
    out_mlp_nr = v2.run_v2_rollout(
        d, st_nr, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=1, input_mode="clamped", return_state=True, backend="torch",
    )
    assert float((out_hand_nr["W"] - w0).abs().max().item()) == 0.0
    assert float(out_mlp_nr["r_bar"][0].item()) == 0.0
    assert float((out_mlp_nr["W"][0, 1, 0] - 0.77).abs().item()) == 0.0

    h0 = math.tanh(1.5)
    x_t0 = torch.tensor([0.0, h0, abs(h0) * 1.5, (h0 ** 2) * 1.5], dtype=torch.float32)
    y_t0 = float((w2_exc * torch.tanh(w1_exc @ x_t0)).sum().item())
    w_t0_exp = 1.5 + eta_val * math.tanh(y_t0)
    assert abs(float(out_mlp_nr["W"][0, 0, 0].item()) - w_t0_exp) < 1e-6
    assert abs(w_t0_exp - 1.5) > 1e-3

    # Exact analytical check of sparse fast-path `e == 0 && rho_bar != 0` (slot 1 of active node 0, x = [0, 0, 0, rho_sq * W])
    x_t0_s1 = torch.tensor([0.0, 0.0, 0.0, (h0 ** 2) * 0.65], dtype=torch.float32)
    y_t0_s1 = float((w2_exc * torch.tanh(w1_exc @ x_t0_s1)).sum().item())
    w_t0_s1_exp = 0.65 + eta_val * math.tanh(y_t0_s1)
    assert abs(float(out_mlp_nr["W"][0, 0, 1].item()) - w_t0_s1_exp) < 1e-6
    assert abs(w_t0_s1_exp - 0.65) > 1e-4

    # Exact analytical check of sparse fast-path `L == 0 && rho_bar == 0 && e != 0` (x = [0, e, |e| * W, 0]):
    # Keep lam_e_tick=0.5 so trace e decays to 0.5*h0 on tick 1 while obs[0]=0 -> h1=0 -> rho_bar=0!
    d_l0r0 = _clone_dev_bufs(d)
    _set_node_param(d_l0r0, "lam_e_tick", torch.full((1, n_mid + 4), 0.5, dtype=torch.float32, device=dev))
    obs_l0r0 = torch.zeros((2, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    obs_l0r0[0, 0, 0] = 1.0  # tick 0 active; tick 1 completely zero obs -> h=0, rho_bar=0, e = 0.5*h0!
    st_l0r0 = _make_custom_stream(obs_l0r0, ready_unit=ready_none, target_unit=tgt, input_mode="clamped")
    out_l0r0 = v2.run_v2_rollout(
        d_l0r0, st_l0r0, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    e_t1_s0 = 0.5 * h0
    x_l0r0 = torch.tensor([0.0, e_t1_s0, abs(e_t1_s0) * w_t0_exp, 0.0], dtype=torch.float32)
    y_l0r0 = float((w2_exc * torch.tanh(w1_exc @ x_l0r0)).sum().item())
    w_l0r0_exp = w_t0_exp + eta_val * math.tanh(y_l0r0)
    assert float(out_l0r0["h"][0, 0].item()) == 0.0
    assert abs(float(out_l0r0["e"][0, 0, 0].item()) - e_t1_s0) < 1e-6
    assert abs(float(out_l0r0["W"][0, 0, 0].item()) - w_l0r0_exp) < 1e-6
    assert abs(w_l0r0_exp - w_t0_exp) > 1e-4

    # (B) Reward tick 1 (ready=True, HIT -> delta=+1.0): exact analytical check on Exc node 0!
    out_mlp_r1 = v2.run_v2_rollout(
        d, st_r1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    h1 = math.tanh(w_t0_exp)
    x_t1 = torch.tensor([1.0 * h1, h1, abs(h1) * w_t0_exp, (h1 ** 2) * w_t0_exp], dtype=torch.float32)
    y_t1 = float((w2_exc * torch.tanh(w1_exc @ x_t1)).sum().item())
    w_t1_exp = w_t0_exp + eta_val * math.tanh(y_t1)
    assert abs(float(out_mlp_r1["W"][0, 0, 0].item()) - w_t1_exp) < 1e-6
    assert float((out_mlp_r1["W"][0, 1, 0] - 0.77).abs().item()) == 0.0

    # (C) Zero-degeneracy: W2_pl == 0 degrades bit-exact to no_plast
    d_w2z = _clone_dev_bufs(d)
    d_w2z["w2_pl"] = torch.zeros_like(w2_pl)
    out_w2z = v2.run_v2_rollout(
        d_w2z, st_r1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    out_np = v2.run_v2_rollout(
        d_w2z, st_r1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=False, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    assert float((out_w2z["W"] - w0).abs().max().item()) == 0.0
    assert float((out_w2z["u"] - out_np["u"]).abs().max().item()) == 0.0
    assert float((out_w2z["h"] - out_np["h"]).abs().max().item()) == 0.0

    # (D) PLAST_MLP ignores `lam_w`, while PLAST_HAND uses `lam_w`
    d_lw = _clone_dev_bufs(d)
    _set_node_param(d_lw, "lam_w", torch.full((1, n_mid + 4), 0.9, dtype=torch.float32, device=dev))
    out_mlp_lw = v2.run_v2_rollout(
        d_lw, st_r1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    assert float((out_mlp_lw["W"] - out_mlp_r1["W"]).abs().max().item()) == 0.0
    out_hand_a = v2.run_v2_rollout(
        d, st_r1, act_mode="postanh", trace_mode="state", plast_mode="hand",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    out_hand_b = v2.run_v2_rollout(
        d_lw, st_r1, act_mode="postanh", trace_mode="state", plast_mode="hand",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    assert float((out_hand_a["W"] - out_hand_b["W"]).abs().max().item()) > 0.1

    # (E) freeze_mid_plast freezes mid weights bit-exact under PLAST_MLP while motor updates!
    out_fm = v2.run_v2_rollout(
        d, st_r1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, freeze_mid_plast=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    assert float((out_fm["W"][:, :n_mid, :] - w0[:, :n_mid, :]).abs().max().item()) == 0.0
    assert float((out_fm["W"][:, n_mid:, :] - w0[:, n_mid:, :]).abs().max().item()) > 1e-4

    # (F) Strongly negative f_plast still respects strict Dale >= 0 on Exc/Inhib while Sens/Mot can go negative
    d_neg = _clone_dev_bufs(d)
    d_neg["w1_pl"] = torch.ones_like(w1_pl) * 2.0
    d_neg["w2_pl"] = torch.full_like(w2_pl, -5.0)
    _set_node_param(d_neg, "eta_w", torch.full((1, n_mid + 4), 5.0, dtype=torch.float32, device=dev))
    out_neg = v2.run_v2_rollout(
        d_neg, st_r1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=2, input_mode="clamped", return_state=True, backend="torch",
    )
    assert float(out_neg["W"][0, n_mid, 0].item()) == 0.0
    assert float(out_neg["W"][0, 0, 0].item()) < 0.0


# ---------------------------------------------------------------------------
# 9. Three Independent Per-Type `f_plast` (`Exc / Inhib / Motor`) Zero Cross-Talk
# ---------------------------------------------------------------------------

def test_v2_3type_independent_f_plast_exc_inhib_mot_zero_crosstalk() -> None:
    """Prove Exc (Block 3), Inhib (Block 4), and Motor (Block 5) strictly use their own
    independent 20D `f_plast` with bit-exact 0.0 cross-talk between the 3 neuron types.
    """
    dev = torch.device("cpu")
    n_mid = 128
    g0 = _make_rich_v2_genomes(n=1, act_mode="postanh", plast_mode="mlp", seed=9393)[0]
    g0[[6, 11, 16]] = math.log(0.25)  # active eta_w across Exc, Inhib, Motor

    d0 = _call_supported(
        v2.develop_v2_batch, g0[None, :], birth_seeds=[93], n_mid=n_mid,
        act_mode="postanh", plast_mode="mlp", device=dev,
    )
    nt = d0["node_type"][0]
    m_exc = nt == 0
    m_inh = nt == 1
    m_mot = nt == 2
    assert int(m_exc.sum().item()) >= 10 and int(m_inh.sum().item()) >= 10 and int(m_mot.sum().item()) == 4

    # Single ready tick (k_end=1) so every neuron executes forward + 1 plastic update with NO cross-tick recurrence!
    obs = torch.ones((1, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    ready = torch.ones((1, 1), dtype=torch.bool, device=dev)
    tgt = torch.zeros((1, 1), dtype=torch.int64, device=dev)
    st1 = _make_custom_stream(obs, ready_unit=ready, target_unit=tgt, input_mode="clamped")

    out0 = v2.run_v2_rollout(
        d0, st1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
        plastic=True, k_end=1, input_mode="clamped", return_state=True, backend="torch",
    )

    # 1) Perturbing ONLY Block 3/4/5 changes ONLY its corresponding neuron type (0.0 diff on the other 2 types!)
    type_blocks = [
        (0, "Exc", slice(156, 176), m_exc),
        (1, "Inhib", slice(176, 196), m_inh),
        (2, "Motor", slice(196, 216), m_mot),
    ]
    for pt_idx, name, sl, mask_self in type_blocks:
        g_p = g0.clone()
        g_p[sl] = -g_p[sl] * 1.5 - 0.3
        d_p = _call_supported(
            v2.develop_v2_batch, g_p[None, :], birth_seeds=[93], n_mid=n_mid,
            act_mode="postanh", plast_mode="mlp", device=dev,
        )
        assert int((d_p["nb_pk"] != d0["nb_pk"]).sum().item()) == 0
        assert float((d_p["W0"] - d0["W0"]).abs().max().item()) == 0.0
        out_p = v2.run_v2_rollout(
            d_p, st1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
            plastic=True, k_end=1, input_mode="clamped", return_state=True, backend="torch",
        )
        dw = (out_p["W"][0] - out0["W"][0]).abs()
        assert float(dw[mask_self].max().item()) > 1e-4, f"Perturbing {name} f_plast had no effect on {name}!"
        assert float(dw[~mask_self].max().item()) == 0.0, (
            f"CROSS-TALK DETECTED: perturbing {name} (Block {3 + pt_idx}) modified non-{name} weights!"
        )

    # 2) Selective W2_pl zeroing freezes ONLY that single neuron type while the other 2 still update
    for pt_idx, name, _sl, mask_self in type_blocks:
        d_z = _clone_dev_bufs(d0)
        w2_z = d_z["w2_pl"].clone()
        w2_z[:, pt_idx, :] = 0.0
        d_z["w2_pl"] = w2_z.contiguous()
        out_z = v2.run_v2_rollout(
            d_z, st1, act_mode="postanh", trace_mode="state", plast_mode="mlp",
            plastic=True, k_end=1, input_mode="clamped", return_state=True, backend="torch",
        )
        dw_from_w0 = (out_z["W"][0] - d0["W0"][0]).abs()
        dw_vs_base = (out_z["W"][0] - out0["W"][0]).abs()
        assert float(dw_from_w0[mask_self].max().item()) == 0.0, f"Zeroing W2_pl[{name}] must freeze {name}!"
        assert float(dw_vs_base[~mask_self].max().item()) == 0.0, f"Zeroing W2_pl[{name}] must not affect other types!"
        assert float(dw_from_w0[~mask_self].max().item()) > 1e-4, f"Other types must still update when {name} is zeroed!"


# ---------------------------------------------------------------------------
# 10. All 12 Modes Dark Room Exact Zero (`omit_sens == 0.0`) & `ro4_direct` Ties
# ---------------------------------------------------------------------------

def test_v2_all_12_modes_dark_room_zero_and_ro4_unique_max_tie_rejection() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)

    for plast_mode in ("hand", "mlp"):
        for act_mode in ("bitanh", "postanh", "lif"):
            gs = _make_rich_v2_genomes(n=2, act_mode=act_mode, plast_mode=plast_mode, seed=7171)
            d = _call_supported(
                v2.develop_v2_batch, gs, birth_seeds=[31, 32], n_mid=n_mid,
                act_mode=act_mode, plast_mode=plast_mode, device=dev,
            )
            for trace_mode in ("state", "diff"):
                w0_ref = d["W0"].clone()
                out_dk = v2.run_v2_rollout(
                    d, st, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    plastic=True, omit_sensory=True, record_traces=True, return_state=True, backend="torch",
                )
                tag = f"{act_mode}/{trace_mode}/{plast_mode}"
                assert int(out_dk["rec_ht"].sum().item()) == 0, tag
                assert float(out_dk["dead_cnt"].sum().item()) == float(out_dk["rec_cm"].sum().item()), tag
                assert float(out_dk["u"].abs().max().item()) == 0.0, tag
                assert float(out_dk["h"].abs().max().item()) == 0.0, tag
                assert float(out_dk["p_src"].abs().max().item()) == 0.0, tag
                assert float((out_dk["W"] - w0_ref).abs().max().item()) == 0.0, tag

            if plast_mode == "hand":
                out_live = v2.run_v2_rollout(
                    d, st, act_mode=act_mode, trace_mode="state", plast_mode="hand",
                    plastic=True, return_state=True, backend="torch",
                )
                if act_mode == "bitanh":
                    assert float(out_live["h"].min().item()) < -1e-4 and float(out_live["h"].max().item()) > 1e-4
                elif act_mode == "postanh":
                    assert float(out_live["h"].min().item()) >= 0.0 and float(out_live["h"].max().item()) > 1e-4
                else:
                    h_mid = out_live["h"][:, :n_mid]
                    h_mot = out_live["h"][:, n_mid:]
                    assert bool(((h_mid == 0.0) | (h_mid == 1.0)).all().item())
                    assert float(h_mot.min().item()) >= 0.0 and float(h_mot.max().item()) <= 1.0

    gs_tie = _make_rich_v2_genomes(n=2, act_mode="lif", plast_mode="hand", seed=7172)
    d_tie = _call_supported(
        v2.develop_v2_batch, gs_tie, birth_seeds=[33, 34], n_mid=n_mid, act_mode="lif", plast_mode="hand", device=dev
    )
    _set_global_param(d_tie, "d_ticks", torch.ones((2,), dtype=torch.int32, device=dev))
    _set_node_param(d_tie, "lam_u", torch.zeros((2, n_mid + 4), dtype=torch.float32, device=dev))
    d_tie["W0"] = torch.zeros_like(d_tie["W0"])

    st_tie = _make_custom_stream(
        torch.zeros((1, 2, v2.V2_P_SENS), dtype=torch.float32, device=dev),
        ready_unit=torch.ones((1, 2), dtype=torch.bool, device=dev),
        target_unit=torch.ones((1, 2), dtype=torch.int64, device=dev),
    )
    for tie_vec in ([-0.12, 0.0, 0.0, 0.0], [0.5, 0.5, -0.1, 0.0]):
        sb_tie = v2.init_v2_state(d_tie, r_off=0.0)
        sb_tie["u"][:, n_mid : n_mid + 4] = torch.tensor(tie_vec, dtype=torch.float32)
        out_tie = v2.run_v2_rollout(
            d_tie, st_tie, act_mode="lif", plast_mode="hand", plastic=True, state_bufs=sb_tie,
            record_traces=True, return_state=True, backend="torch",
        )
        assert int(out_tie["rec_ht"].sum().item()) == 0
        assert float(out_tie["dead_cnt"].sum().item()) == 2.0


# ---------------------------------------------------------------------------
# 11. Differential Hebbian Trace (`diff`) Zero on Steady Plateau & Signed Edges
# ---------------------------------------------------------------------------

def test_v2_diff_trace_zero_on_plateau_and_signed_transitions() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_v2_genomes(n=1, act_mode="postanh", plast_mode="hand", seed=8181)
    d = _call_supported(
        v2.develop_v2_batch, g, birth_seeds=[99], n_mid=n_mid, act_mode="postanh", plast_mode="hand", device=dev
    )

    nb_pk = d["nb_pk"].clone()
    w0 = torch.zeros_like(d["W0"])
    sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
    nb_pk[0, 0, 0] = sm_hi | 0
    nb_pk[0, 0, 1] = sm_hi | 1
    w0[0, 0, 0] = 1.0
    w0[0, 0, 1] = 20.0

    d["nb_pk"] = nb_pk.contiguous()
    d["W0"] = w0.contiguous()
    _set_global_param(d, "d_ticks", torch.tensor([1], dtype=torch.int32, device=dev))
    _set_node_param(d, "lam_u", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))
    _set_node_param(d, "lam_e_tick", torch.ones((1, n_mid + 4), dtype=torch.float32, device=dev))

    obs = torch.zeros((4, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev)
    obs[:, 0, 0] = 1.0
    obs[0, 0, 1] = -1.0
    obs[1, 0, 1] = 1.0
    obs[2, 0, 1] = 1.0
    obs[3, 0, 1] = -1.0
    st = _make_custom_stream(obs, input_mode="clamped")

    out_rise = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        ablate_inhib=True, input_mode="clamped", k_end=2, return_state=True, backend="torch",
    )
    out_plat_diff = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        ablate_inhib=True, input_mode="clamped", k_end=3, return_state=True, backend="torch",
    )
    out_fall = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        ablate_inhib=True, input_mode="clamped", k_end=4, return_state=True, backend="torch",
    )
    out_plat_state = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="state", plast_mode="hand", plastic=True,
        ablate_inhib=True, input_mode="clamped", k_end=3, return_state=True, backend="torch",
    )

    assert float(out_rise["e"][0, 0, 0].item()) > 0.99
    assert abs(float(out_plat_diff["e"][0, 0, 0].item())) < 1e-6
    assert float(out_fall["e"][0, 0, 0].item()) < -0.99
    assert float(out_plat_state["e"][0, 0, 0].item()) > 0.99


# ---------------------------------------------------------------------------
# 12. Pure FP32 `dual_perm == 0.0` Across All 12 (`3x2x2`) Modes
# ---------------------------------------------------------------------------

def test_v2_dual_perm_exact_equivariance_all_12_modes() -> None:
    v2.enforce_pure_fp32()
    dev = torch.device("cpu")
    n_mid = 128
    rng = torch.Generator(device="cpu").manual_seed(6060)
    k_run = 24
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=18, port_mode="full_perm", device=dev)

    pp = torch.randperm(v2.V2_P_SENS, generator=rng)
    ap = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_ap = torch.argsort(ap)
    st_b = v0.V10BStream(
        **{
            **st.__dict__,
            "obs_unit": st.obs_unit[:, :, pp].contiguous(),
            "target_unit": inv_ap[st.target_unit.to(torch.long)].contiguous(),
        }
    )

    mid_ar = torch.arange(n_mid, dtype=torch.long)
    tis_p = torch.cat([mid_ar, n_mid + ap], dim=0)

    for plast_mode in ("hand", "mlp"):
        for act_mode in ("bitanh", "postanh", "lif"):
            gs = _make_rich_v2_genomes(n=2, act_mode=act_mode, plast_mode=plast_mode, seed=6061)
            db_a = _call_supported(
                v2.develop_v2_batch, gs, birth_seeds=[71, 72], n_mid=n_mid,
                act_mode=act_mode, plast_mode=plast_mode, device=dev,
            )
            db_b = _permute_v2_dev_bufs(db_a, port_perm=pp, action_perm=ap)
            for trace_mode in ("state", "diff"):
                out_a = v2.run_v2_rollout(
                    db_a, st, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    k_end=k_run, plastic=True, record_traces=True, return_state=True, backend="torch",
                )
                out_b = v2.run_v2_rollout(
                    db_b, st_b, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    k_end=k_run, plastic=True, record_traces=True, return_state=True, backend="torch",
                )
                tag = f"{act_mode}/{trace_mode}/{plast_mode}"
                assert float((out_a["W"] - db_a["W0"]).abs().max().item()) > 1e-5, f"Non-vacuous check failed on {tag}"
                assert int((out_a["rec_ht"] ^ out_b["rec_ht"]).sum().item()) == 0, tag
                assert float((out_a["u"][:, tis_p] - out_b["u"]).abs().max().item()) == 0.0, tag
                assert float((out_a["h"][:, tis_p] - out_b["h"]).abs().max().item()) == 0.0, tag
                assert float((out_a["W"][:, tis_p, :] - out_b["W"]).abs().max().item()) == 0.0, tag


# ---------------------------------------------------------------------------
# 13. Exact `tax_neg005` Reward-Shift Invariance Across All 12 (`3x2x2`) Modes
# ---------------------------------------------------------------------------

def test_v2_tax_neg005_shift_invariance_all_12_modes() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    st_base = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)
    st_tax = _build_stream(
        "ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", reward_offset=-0.05, device=dev
    )
    st_dyadic = _build_stream(
        "ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", reward_offset=-0.0625, device=dev
    )

    for plast_mode in ("hand", "mlp"):
        for act_mode in ("bitanh", "postanh", "lif"):
            gs = _make_rich_v2_genomes(n=2, act_mode=act_mode, plast_mode=plast_mode, seed=7071)
            d = _call_supported(
                v2.develop_v2_batch, gs, birth_seeds=[61, 62], n_mid=n_mid,
                act_mode=act_mode, plast_mode=plast_mode, device=dev,
            )
            for trace_mode in ("state", "diff"):
                out1 = v2.run_v2_rollout(
                    d, st_base, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    plastic=True, record_traces=True, return_state=True, backend="torch",
                )
                out2 = v2.run_v2_rollout(
                    d, st_tax, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    plastic=True, record_traces=True, return_state=True, backend="torch",
                )
                out3 = v2.run_v2_rollout(
                    d, st_dyadic, act_mode=act_mode, trace_mode=trace_mode, plast_mode=plast_mode,
                    plastic=True, record_traces=True, return_state=True, backend="torch",
                )
                tag = f"{act_mode}/{trace_mode}/{plast_mode}"
                assert float((out1["W"] - d["W0"]).abs().max().item()) > 1e-5, f"Non-vacuous check failed on {tag}"
                assert int((out1["rec_ht"] ^ out2["rec_ht"]).sum().item()) == 0, tag
                assert float((out1["u"] - out2["u"]).abs().max().item()) < 1e-5, tag
                assert float((out1["W"] - out2["W"]).abs().max().item()) < 1e-5, tag
                assert int((out1["rec_ht"] ^ out3["rec_ht"]).sum().item()) == 0, tag
                assert float((out1["u"] - out3["u"]).abs().max().item()) < 1e-5, tag
                assert float((out1["W"] - out3["W"]).abs().max().item()) < 1e-5, tag


# ---------------------------------------------------------------------------
# 14. All 9 Paired Causal Ablation Switches (Both `hand` & `mlp` Arms)
# ---------------------------------------------------------------------------

def test_v2_all_9_ablation_switches_hand_and_mlp() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    gs_h = _make_rich_v2_genomes(n=2, act_mode="postanh", plast_mode="hand", seed=9191)
    gs_m = _make_rich_v2_genomes(n=2, act_mode="postanh", plast_mode="mlp", seed=9192)
    d = _call_supported(
        v2.develop_v2_batch, gs_h, birth_seeds=[81, 82], n_mid=n_mid, act_mode="postanh", plast_mode="hand", device=dev
    )
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=36, port_mode="typed", device=dev)

    out_base = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        record_traces=True, return_state=True, backend="torch",
    )

    out_np = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=False, return_state=True, backend="torch"
    )
    assert float((out_np["W"] - d["W0"]).abs().max().item()) == 0.0
    assert float((out_base["W"] - d["W0"]).abs().max().item()) > 1e-4

    shuf_rew = -out_base["rec_rew"].clone()
    out_sr = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        shuffled_rewards=shuf_rew, return_state=True, backend="torch",
    )
    assert float((out_sr["W"] - out_base["W"]).abs().max().item()) > 1e-4

    out_os = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        omit_sensory=True, record_traces=True, return_state=True, backend="torch",
    )
    assert int(out_os["rec_ht"].sum().item()) == 0
    assert float(out_os["u"].abs().max().item()) == 0.0

    assert bool((st.phase_unit == v0.PHASE_CTX).any().item())
    out_oc = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        omit_ctx=True, return_state=True, backend="torch",
    )
    assert float((out_oc["u"] - out_base["u"]).abs().max().item()) > 1e-5

    assert bool((st.phase_unit == v0.PHASE_CUE1).any().item())
    out_oq = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        omit_cue1=True, return_state=True, backend="torch",
    )
    assert float((out_oq["u"] - out_base["u"]).abs().max().item()) > 1e-5

    gs_pert = gs_h.clone()
    gs_pert[:, 144:149] = gs_pert[:, 144:149] + 2.5
    d_w0 = _call_supported(
        v2.develop_v2_batch, gs_h, birth_seeds=[81, 82], n_mid=n_mid, act_mode="postanh", euclid_topo=False, device=dev
    )
    d_w1 = _call_supported(
        v2.develop_v2_batch, gs_pert, birth_seeds=[81, 82], n_mid=n_mid, act_mode="postanh", euclid_topo=False, device=dev
    )
    d_e0 = _call_supported(
        v2.develop_v2_batch, gs_h, birth_seeds=[81, 82], n_mid=n_mid, act_mode="postanh", euclid_topo=True, device=dev
    )
    d_e1 = _call_supported(
        v2.develop_v2_batch, gs_pert, birth_seeds=[81, 82], n_mid=n_mid, act_mode="postanh", euclid_topo=True, device=dev
    )
    assert int((d_w0["nb_pk"] != d_w1["nb_pk"]).sum().item()) > 0
    assert int((d_e0["nb_pk"] != d_e1["nb_pk"]).sum().item()) == 0

    out_fm = v2.run_v2_rollout(
        d, st, act_mode="postanh", trace_mode="diff", plast_mode="hand", plastic=True,
        freeze_mid_plast=True, return_state=True, backend="torch",
    )
    assert float((out_fm["W"][:, :n_mid, :] - d["W0"][:, :n_mid, :]).abs().max().item()) == 0.0
    assert float((out_fm["W"][:, n_mid:, :] - d["W0"][:, n_mid:, :]).abs().max().item()) > 1e-5

    d_sub = _clone_dev_bufs(d)
    _set_global_param(d_sub, "d_ticks", torch.full((2,), 3, dtype=torch.int32, device=dev))
    ek, src_idx = _unpack_nb_pk(d_sub["nb_pk"])
    w_sub = d_sub["W0"].clone()
    w_sub[src_idx < v2.V2_P_SENS] = w_sub[src_idx < v2.V2_P_SENS].abs() + 0.5
    w_sub[ek == v2.V2_TYPE_INHIB] = w_sub[ek == v2.V2_TYPE_INHIB].abs() + 0.5
    w_sub[src_idx >= v2.V2_P_SENS + n_mid] = 0.0
    d_sub["W0"] = w_sub.contiguous()
    st_pos = _make_custom_stream(torch.ones((1, 2, v2.V2_P_SENS), dtype=torch.float32, device=dev), input_mode="clamped")
    out_inh_on = v2.run_v2_rollout(
        d_sub, st_pos, act_mode="postanh", plast_mode="hand", plastic=False, ablate_inhib=False,
        input_mode="clamped", return_state=True, backend="torch",
    )
    out_inh_off = v2.run_v2_rollout(
        d_sub, st_pos, act_mode="postanh", plast_mode="hand", plastic=False, ablate_inhib=True,
        input_mode="clamped", return_state=True, backend="torch",
    )
    diff_u = out_inh_off["u"] - out_inh_on["u"]
    assert float(diff_u.min().item()) >= -1e-6 and float(diff_u.max().item()) > 1e-3

    expected_9 = (
        "no_plast", "shuf_rew", "omit_sens", "omit_ctx", "omit_cue1",
        "euclid_topo", "freeze_mid_plast", "ablate_inhib", "tax_neg005",
    )
    for arm_name, g_one in (("v2_postanh_diff_hand", gs_h[0]), ("v2_postanh_diff_mlp", gs_m[0])):
        ev = _call_supported(
            v2.evaluate_v2_full,
            genome=g_one,
            arm=arm_name,
            eval_seeds=[1001, 1002],
            eval_reps=1,
            abl_reps=1,
            n_mid=64,
            era_short=24,
            era_long=24,
            device=dev,
            backend="torch",
        )
        abl_key = "ablations_2400" if "ablations_2400" in ev else next(k for k in ev if "ablation" in k)
        abls = ev[abl_key]
        for ak in expected_9:
            assert ak in abls, f"{arm_name}: missing ablation {ak!r}"
        assert float(abls["omit_sens"].get("mix_exam_acc", abls["omit_sens"].get("acc", -1.0))) == 0.0
        assert float(abls["tax_neg005"]["delta"]) == 0.0


# ---------------------------------------------------------------------------
# 15. Dynamic Brain Scaling `N_mid in {192, 384, 768, 1152}` (`hand` & `mlp`)
# ---------------------------------------------------------------------------

def test_v2_dynamic_n_mid_scaling_192_to_1152_hand_and_mlp() -> None:
    dev = torch.device("cpu")
    st = _build_stream("ep3_a4", [5101], split="dev", era_len=12, port_mode="typed", device=dev)

    for plast_mode in ("hand", "mlp"):
        g = _make_rich_v2_genomes(n=1, act_mode="lif", plast_mode=plast_mode, seed=9090)
        g[:, 0] = math.log(2.0)
        for n_mid in (192, 384, 768, 1152):
            d = _call_supported(
                v2.develop_v2_batch, g, birth_seeds=[101], n_mid=n_mid,
                act_mode="lif", plast_mode=plast_mode, device=dev,
            )
            assert d["nb_pk"].shape == (1, n_mid + v2.V2_A_PORTS, v2.V2_K_IN)
            assert d["W0"].shape == (1, n_mid + v2.V2_A_PORTS, v2.V2_K_IN)
            assert d["n_p4"].shape == (1, n_mid + v2.V2_A_PORTS, 4)
            assert d["node_type"].shape == (1, n_mid + v2.V2_A_PORTS)
            inv = _graph_invariants(d["nb_pk"][0], n_mid=n_mid, a_ports=v2.V2_A_PORTS)
            assert inv["s_to_m_shortcuts"] == 0, (plast_mode, n_mid)
            assert inv["self_loops"] == 0, (plast_mode, n_mid)
            assert inv["s_out_min"] >= 1, (plast_mode, n_mid)

            out = v2.run_v2_rollout(
                d, st, act_mode="lif", trace_mode="diff", plast_mode=plast_mode,
                plastic=True, k_end=6, return_state=True, backend="torch",
            )
            assert out["u"].shape == (1, n_mid + v2.V2_A_PORTS)
            assert bool(torch.isfinite(out["u"]).all().item())
            assert bool(torch.isfinite(out["W"]).all().item())


# ---------------------------------------------------------------------------
# 16. `meta4i_v3` Affine Invariance (`1000*f + 500`) & Whole-Block `(1,2)/(1..5)`
# ---------------------------------------------------------------------------

def test_v2_meta4i_v3_affine_invariance_1000f_plus_500_and_whole_blocks() -> None:
    rng_w = torch.Generator(device="cpu").manual_seed(2026)

    for plast_mode, blocks, whole_blocks in (
        ("hand", v2.V2_HAND_BLOCKS, v2.V2_HAND_WHOLE_BLOCKS),
        ("mlp", v2.V2_MLP_BLOCKS, v2.V2_MLP_WHOLE_BLOCKS),
    ):
        lo, hi = v2.make_wide_v2_bounds(act_mode="bitanh", plast_mode=plast_mode)
        scale_std = v9_ga.make_bounds_scale(lo, hi)
        xs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng_w)
        p1, p2, r1, r2 = xs[0], xs[1], xs[2], xs[3]

        for trial in range(16):
            child_cx = v9_ga.ga_crossover_blocks(
                p1, p2, block_slices=blocks, whole_block_indices=whole_blocks, rng=rng_w
            )
            for bi in whole_blocks:
                sl = blocks[bi]
                eq1 = float((child_cx[sl] - p1[sl]).abs().max().item()) == 0.0
                eq2 = float((child_cx[sl] - p2[sl]).abs().max().item()) == 0.0
                assert eq1 or eq2, f"{plast_mode} whole block {bi} broken by crossover on trial {trial}"

        rng_a = torch.Generator(device="cpu").manual_seed(4242)
        rng_b = torch.Generator(device="cpu").manual_seed(4242)
        de_a = v9_ga.ga_de_step_v3(
            p1, p2, r1, r2, scale_std=scale_std, block_slices=blocks,
            whole_block_indices=whole_blocks, d_idx=0, rng=rng_a,
        )
        de_b = v9_ga.ga_de_step_v3(
            p1, p2, r1 + 100.0, r2 - 100.0, scale_std=scale_std, block_slices=blocks,
            whole_block_indices=whole_blocks, d_idx=0, rng=rng_b,
        )
        for bi in whole_blocks:
            sl = blocks[bi]
            assert float((de_a[sl] - de_b[sl]).abs().max().item()) == 0.0, (plast_mode, bi)

    # Exact affine invariance under 1000 * f + 500 on 216D mlp genome (with Blocks 1..5 whole-block protection!)
    lo_m, hi_m = v2.make_wide_v2_bounds(act_mode="lif", plast_mode="mlp")
    target_vec = _call_supported(_zero_degen_fn(), plast_mode="mlp")
    decode_fn = _decode_fn()

    def _run_synthetic(a_scale: float, b_shift: float) -> tuple[torch.Tensor, dict[str, Any]]:
        def _eval_fn(pop: torch.Tensor, _stream: Any, _bseeds: list[int], _gidx: int) -> torch.Tensor:
            raw = -((pop - target_vec[None, :]).pow(2).mean(dim=-1))
            return a_scale * raw + b_shift

        def _dec_sum(g_best: torch.Tensor, _sc: torch.Tensor) -> tuple[dict[str, Any], str]:
            return {"d_ticks": int(decode_fn(g_best)["d_ticks"].item())}, "ok"

        return v9_ga.run_meta4i_v3(
            arm_tag="v2_mlp_216d_affine_test",
            banner_title="Celltype V2 216D Affine Test",
            world_tag="ep3_a4",
            train_seed=7,
            evo_gens=3,
            n_pop=16,
            n_dev=2,
            n_islands=2,
            migrate_every=2,
            era_len=12,
            init_low=lo_m,
            init_high=hi_m,
            block_slices=v2.V2_MLP_BLOCKS,
            core_block_indices=(0, 1, 2, 3, 4, 5),
            whole_block_indices=v2.V2_MLP_WHOLE_BLOCKS,
            d_idx=0,
            device=torch.device("cpu"),
            state_out=None,
            log_every=10,
            val_dev_seeds=[5101, 5102],
            dynamic_dev_seeds_fn=lambda ts, g, nd: [5101 + (ts + g + i) % 8 for i in range(nd)],
            eval_batch_fn=_eval_fn,
            decode_summary_fn=_dec_sum,
        )

    g_raw, _ = _run_synthetic(1.0, 0.0)
    g_aff, _ = _run_synthetic(1000.0, 500.0)
    assert float((g_raw - g_aff).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 17. Live Diagnostics (`always_1_frac`), Gen=0 LIF Survival & 12-Arm Preset/Runner Helpers
# ---------------------------------------------------------------------------

def test_v2_live_diagnostics_always_1_frac_and_12arm_g4_helpers() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    st = _build_stream("ep3_a4", [5101], split="dev", era_len=24, port_mode="typed", device=dev)

    g_pos = _make_rich_v2_genomes(n=1, act_mode="postanh", plast_mode="mlp", seed=1212)
    d_pos = _call_supported(
        v2.develop_v2_batch, g_pos, birth_seeds=[101], n_mid=n_mid,
        act_mode="postanh", plast_mode="mlp", device=dev,
    )
    diag_pos = _call_supported(
        v2.measure_v2_live_diagnostics,
        dev_bufs=d_pos,
        stream=st,
        act_mode="postanh",
        trace_mode="diff",
        plast_mode="mlp",
        diag_ticks=18,
        diag_b=1,
        input_mode="pulse",
    )
    for rk in (
        "active_s2m_node_counts", "s2m_total_active", "alive_frac", "firing_density",
        "always_1_frac", "sat_frac", "neg_neg_frac", "dw_active_frac", "ctx_ready_rel_diff",
    ):
        assert rk in diag_pos, f"Missing {rk!r} in diagnostics: {sorted(diag_pos.keys())}"
    assert len(diag_pos["active_s2m_node_counts"]) == 2
    assert 0.0 <= float(diag_pos["firing_density"]) <= 1.0
    assert 0.0 <= float(diag_pos["always_1_frac"]) <= 1.0
    assert float(diag_pos["neg_neg_frac"]) == 0.0

    # Epileptic LIF lock-in explicitly detected by always_1_frac >= 0.24
    g_lif = _make_rich_v2_genomes(n=1, act_mode="lif", plast_mode="hand", seed=1213)
    d_epi = _call_supported(
        v2.develop_v2_batch, g_lif, birth_seeds=[102], n_mid=64, act_mode="lif", plast_mode="hand", device=dev
    )
    nb_epi = d_epi["nb_pk"].clone()
    w_epi = d_epi["W0"].clone()
    sm_hi = int(v2.V2_EDGE_SENSMOT) << 12
    for j in range(16):
        nb_epi[0, j, 0] = sm_hi | 0
        w_epi[0, j, :] = 0.0
        w_epi[0, j, 0] = 10.0
    d_epi["nb_pk"] = nb_epi.contiguous()
    d_epi["W0"] = w_epi.contiguous()
    _set_global_param(d_epi, "d_ticks", torch.tensor([1], dtype=torch.int32, device=dev))
    st_const = _make_custom_stream(torch.ones((12, 1, v2.V2_P_SENS), dtype=torch.float32, device=dev), input_mode="clamped")
    diag_epi = _call_supported(
        v2.measure_v2_live_diagnostics,
        dev_bufs=d_epi,
        stream=st_const,
        act_mode="lif",
        trace_mode="diff",
        plast_mode="hand",
        diag_ticks=12,
        diag_b=1,
        input_mode="clamped",
    )
    assert float(diag_epi["always_1_frac"]) >= 0.24

    surv = _call_supported(
        v2.measure_v2_gen0_lif_survival,
        n_pop=12,
        n_mid=64,
        era_len=16,
        k_ticks=16,
        seed=0,
        device=dev,
        backend="torch",
    )
    assert isinstance(surv, dict) and len(surv) > 0
    for sk, sv in surv.items():
        if isinstance(sv, (int, float)):
            assert math.isfinite(float(sv)), (sk, sv)

    all_12 = getattr(presets, "V2_ALL_12_ARMS", getattr(presets, "V2_ALL_ARMS", None))
    assert all_12 is not None and len(all_12) == 12
    assert set(all_12) == set(v2.ALL_V2_ARMS)

    parse_fn = presets.parse_v2_arms_spec
    assert parse_fn is not None
    assert len(parse_fn("all")) == 12
    assert len(parse_fn("12")) == 12
    assert len(parse_fn("hand")) == 6 and all(a.endswith("_hand") for a in parse_fn("hand"))
    assert len(parse_fn("mlp")) == 6 and all(a.endswith("_mlp") for a in parse_fn("mlp"))
    assert len(parse_fn("lif")) == 4 and all("_lif_" in a for a in parse_fn("lif"))
    assert len(parse_fn("diff")) == 6 and all("_diff_" in a for a in parse_fn("diff"))
    assert len(parse_fn("state")) == 6 and all("_state_" in a for a in parse_fn("state"))
    assert len(parse_fn("half1")) == 6 and len(parse_fn("half2")) == 6
    assert set(parse_fn("half1") + parse_fn("half2")) == set(all_12)
    assert parse_fn("v2_lif_diff_mlp,v2_bitanh_diff_hand") == [
        "v2_lif_diff_mlp",
        "v2_bitanh_diff_hand",
    ]
    assert presets.parse_arms_spec("v2", "mlp") == parse_fn("mlp")
    with pytest.raises(ValueError):
        parse_fn("nonexistent_v2_arm")

    repo_root = io_utils._resolve_repo_root(allow_extract=False)
    pack_files = runner.collect_minimal_evo_files("v2", repo_root)
    assert "experiments/evo/brains/celltype_v2.py" in pack_files
    assert "experiments/evo/brains/celltype_v2_kernel.py" in pack_files
    assert "experiments/evo/presets.py" in pack_files
    assert "experiments/evo/runner.py" in pack_files
    assert "experiments/genomic_agent/mac_ns_v9_ga.py" in pack_files
    assert all("test_" not in p and "/tests/" not in p and not p.endswith("_test.py") for p in pack_files)
    io_utils.assert_no_secrets_in_files(repo_root, pack_files)

    dummy_summary = {
        "leaderboard": [
            {
                "rank": 1,
                "arm": "v2_lif_diff_mlp",
                "mix_2400": 0.4250,
                "mix_1200": 0.3910,
                "ep_switch_2400": 0.3520,
                "ablate_inhib": 0.2980,
                "omit_ctx": 0.2510,
                "freeze_mid_plast": 0.3140,
                "firing_density": 0.1450,
                "always_1_frac": 0.0030,
                "active_s2m_node_counts": [420, 180],
                "ablations_summary": {
                    "omit_sens": {"mix_exam_acc": 0.0},
                    "no_plast": {"mix_exam_acc": 0.2500},
                    "ablate_inhib": {"mix_exam_acc": 0.2980},
                    "omit_ctx": {"mix_exam_acc": 0.2510},
                    "freeze_mid_plast": {"mix_exam_acc": 0.3140},
                },
            }
        ],
        "top3_extra_exams": {},
    }
    lb_text = "\n".join(runner._format_leaderboard_lines(dummy_summary, preset_id="v2"))
    assert "v2_lif_diff_mlp" in lb_text
    assert "0.2980" in lb_text
    assert "0.2510" in lb_text
    assert "0.3140" in lb_text
    assert "0.1450" in lb_text
    assert "0.0030" in lb_text
    assert "420/180" in lb_text


# ---------------------------------------------------------------------------
# 18. LPT Descending `D_b` Launch Sort Bit-Exactness & Default `420` Gens
# ---------------------------------------------------------------------------

def test_v2_lpt_dticks_sort_bit_exact_and_default_420_gens() -> None:
    """Verify heterogeneous-`D_b` LPT launch sorting inside `eval_v2_candidates` is 100% bit-exact
    across both `hand (156D)` and `mlp (216D)` genomes, and verify default `evo_gens == 420`.
    """
    v2.enforce_pure_fp32()
    dev = torch.device("cpu")

    # (A) Default evolution budget locked at 420 generations in both model & preset registry
    assert int(v2.V2_DEFAULT_EVO_GENS) == 420
    evo_sig = inspect.signature(v2.evolve_v2_arm)
    assert int(evo_sig.parameters["evo_gens"].default) == 420
    assert int(presets.V2_DEFAULT_EVO_GENS) == 420
    assert int(presets.get_preset("v2").evo_gens) == 420

    # (B) Heterogeneous D_b batch (`sort_lpt=True` vs `sort_lpt=False` vs scrambled perm vs B=1): exact 0.0 diff!
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=16, port_mode="typed", device=dev)
    sc_mask = torch.ones((int(st.total_ticks),), dtype=torch.bool, device=dev)
    b_seeds = [101, 102]
    d_seq = [2, 16, 1, 12, 4, 8]
    perm = [4, 1, 5, 0, 3, 2]

    for plast_mode in ("hand", "mlp"):
        gs = _make_rich_v2_genomes(n=len(d_seq), act_mode="lif", plast_mode=plast_mode, seed=1818)
        for i, dt in enumerate(d_seq):
            gs[i, 0] = math.log(float(dt))

        sc_lpt_on = v2.eval_v2_candidates(
            cand_vecs=gs,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sc_mask,
            act_mode="lif",
            trace_mode="diff",
            plast_mode=plast_mode,
            n_mid=64,
            sort_lpt=True,
            backend="torch",
            device=dev,
        )
        sc_lpt_off = v2.eval_v2_candidates(
            cand_vecs=gs,
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sc_mask,
            act_mode="lif",
            trace_mode="diff",
            plast_mode=plast_mode,
            n_mid=64,
            sort_lpt=False,
            backend="torch",
            device=dev,
        )
        sc_perm = v2.eval_v2_candidates(
            cand_vecs=gs[perm],
            birth_seeds_reps=b_seeds,
            stream_dev=st,
            score_mask=sc_mask,
            act_mode="lif",
            trace_mode="diff",
            plast_mode=plast_mode,
            n_mid=64,
            sort_lpt=True,
            backend="torch",
            device=dev,
        )
        sc_indiv = torch.cat(
            [
                v2.eval_v2_candidates(
                    cand_vecs=gs[i : i + 1],
                    birth_seeds_reps=b_seeds,
                    stream_dev=st,
                    score_mask=sc_mask,
                    act_mode="lif",
                    trace_mode="diff",
                    plast_mode=plast_mode,
                    n_mid=64,
                    sort_lpt=True,
                    backend="torch",
                    device=dev,
                )
                for i in range(len(d_seq))
            ],
            dim=0,
        )
        assert sc_lpt_on.shape == (len(d_seq),)
        assert bool(torch.isfinite(sc_lpt_on).all().item())
        assert float((sc_lpt_on - sc_lpt_off).abs().max().item()) == 0.0, f"sort_lpt=True vs False drift on {plast_mode}!"
        assert float((sc_lpt_on - sc_indiv).abs().max().item()) == 0.0, f"LPT batch vs B=1 drift on {plast_mode}!"
        assert float((sc_lpt_on[perm] - sc_perm).abs().max().item()) == 0.0, f"LPT perm drift on {plast_mode}!"

    # (C) Zero-rebuild stream adapter `_adapt_v9_stream_to_v2` bit-exact equivalence with `build_v10b_stream`
    for wtag in ("ep3_a4", "mirror_a4"):
        st_v9 = v9_ga.build_v9_stream(wtag, [5101, 5102], split="dev", era_len=24, device=dev)
        st_ad = v2._adapt_v9_stream_to_v2(
            st_v9, world_tag=wtag, port_mode="typed", input_mode="pulse", device=dev
        )
        st_ref = _build_stream(wtag, [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)
        assert st_ad is not None, f"_adapt_v9_stream_to_v2 returned None for {wtag}"
        assert torch.equal(st_ad.obs_unit, st_ref.obs_unit), f"obs_unit mismatch on {wtag}"
        assert torch.equal(st_ad.target_unit, st_ref.target_unit), f"target_unit mismatch on {wtag}"
        assert torch.equal(st_ad.ready_unit, st_ref.ready_unit), f"ready_unit mismatch on {wtag}"
        assert torch.equal(st_ad.phase_unit, st_ref.phase_unit), f"phase_unit mismatch on {wtag}"
