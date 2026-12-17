"""Offline CPU unit tests for Celltype Graph V1 (experiments.evo.brains.celltype_v1):
455D 7-block genome, per-type independent base params + mot6, strict Dale E/I sign separation,
unfrozen local Mod plasticity (zero W_mod_in), BiTanh / PosTanh / LIF dynamics & dark-room 0.0,
dual_perm == 0.0, tax_neg005, differential Hebbian trace, dynamic N_mid scaling, meta4i_v3 affine
invariance, live diagnostics, and 10-arm preset/runner helpers.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import pytest
import torch

from experiments.evo import io_utils, presets, runner
from experiments.evo.brains import celltype_v0 as v0
from experiments.evo.brains import celltype_v1 as v1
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
    fn = getattr(v1, "build_v10b_stream", v0.build_v10b_stream)
    return fn(world_tag, seeds, **kwargs)


def _call_supported(fn: Any, *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _graph_invariants(nb_pk_one: torch.Tensor, *, n_mid: int, a_ports: int = 4) -> dict[str, int]:
    """Compute exact incoming-graph invariants for a single developed individual `nb_pk[N_tis, K_IN]`."""
    n_tis = int(nb_pk_one.shape[0])
    assert n_tis == n_mid + a_ports
    _, src_idx = _unpack_nb_pk(nb_pk_one)

    motor_src = src_idx[n_mid:n_tis]
    s_to_m_shortcuts = int((motor_src < v1.P_DIM).sum().item())

    self_ids = torch.arange(v1.P_DIM, v1.P_DIM + n_tis, dtype=src_idx.dtype, device=src_idx.device)[:, None]
    self_loops = int((src_idx == self_ids).sum().item())

    mid_src = src_idx[:n_mid]
    s_out_counts = torch.bincount(
        mid_src[mid_src < v1.P_DIM].reshape(-1).to(torch.long),
        minlength=v1.P_DIM,
    )
    s_out_min = int(s_out_counts.min().item())
    m_to_i_edges = int((mid_src >= (v1.P_DIM + n_mid)).sum().item())
    return {
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "self_loops": self_loops,
        "s_out_min": s_out_min,
        "m_to_i_edges": m_to_i_edges,
    }


def _permute_v1_dev_bufs(
    dev_bufs: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> dict[str, Any]:
    """Permute sensory ports S and motor ports M identically across V1 developed buffers."""
    if hasattr(v1, "permute_v1_state_and_params"):
        res = v1.permute_v1_state_and_params(dev_bufs, port_perm=port_perm, action_perm=action_perm)
        return res[0] if isinstance(res, tuple) else res

    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    a_ports = int(dev_bufs.get("a_ports", v1.A_PORTS))
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    assert int(pp.numel()) == v1.P_DIM and int(ap.numel()) == a_ports

    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    tis_perm = torch.cat([mid_ar, n_mid + ap], dim=0)
    src_perm = torch.cat([pp, v1.P_DIM + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(torch.long)
    kind_old = nb_old & (~0xFFF)
    nb_new = (kind_old | inv_src[src_old])[:, tis_perm, :].contiguous()

    dev_p: dict[str, Any] = dict(dev_bufs)
    dev_p["nb_pk"] = nb_new
    dev_p["W0"] = dev_bufs["W0"][:, tis_perm, :].contiguous()
    for kn in ("pos_src", "cell_type_src"):
        if kn in dev_bufs and isinstance(dev_bufs[kn], torch.Tensor):
            dev_p[kn] = dev_bufs[kn][:, src_perm].contiguous()
    for kn in ("sigma_w0", "a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
        if kn in dev_bufs and isinstance(dev_bufs[kn], torch.Tensor):
            dev_p[kn] = dev_bufs[kn][:, tis_perm].contiguous()
    return dev_p


def _make_rich_5type_v1_genomes(n: int = 2, seed: int = 20261213) -> torch.Tensor:
    """Build non-chaotic 455D V1 genomes with active 3D wiring and all 5 cell types well represented."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    lo, hi = v1.make_wide_v1_bounds()
    g_lhs = v9_ga.sample_wide_lhs(n, lo, hi, rng=rng)
    g_base = v1.init_v1_genome()
    gs = g_base[None, :].repeat(n, 1)

    # Block 0 [0:42]: d_ticks, global scalars, type6[0..4], mot6
    gs[:, 0] = math.log(5.0)         # d_ticks = 5 (fast & multi-hop)
    gs[:, 1] = _logit(0.15)          # lam_r
    gs[:, 2] = math.log(1.2)         # kappa_delta
    gs[:, 3] = 1.0                   # beta_glob
    gs[:, 4] = math.log(1.0)         # gamma_d
    gs[:, 5] = _logit(0.35)          # lam_pre

    # Distinct healthy 6D base params per cell type: [log_sigma_w0, log_a_act, lam_u_logit, log_eta_w, logit_lam_e, logit_lam_w]
    # Keep edge-of-chaos a_act=1.30 for BiTanh/PosTanh (avoids chaotic Lyapunov blowup of 1-ULP FP32 differences).
    base6 = torch.tensor(
        [math.log(1.35), math.log(1.30), 0.6, math.log(0.18), _logit(0.25), _logit(0.02)],
        dtype=torch.float32,
    )
    for t in range(v1.N_CELL_TYPES):
        off = 6 + t * 6
        gs[:, off : off + 6] = base6[None, :] + 0.03 * float(t)
    gs[:, 36:42] = torch.tensor(
        [math.log(1.30), math.log(1.20), 0.6, math.log(0.20), _logit(0.25), _logit(0.02)],
        dtype=torch.float32,
    )[None, :]

    # Block 1 [42:86]: 4 nuclei with mild delta_nuc6 spatial modulation
    gs[:, v1.OFF_NUC : v1.OFF_CELL] = g_base[v1.OFF_NUC : v1.OFF_CELL]
    for k in range(4):
        off = v1.OFF_NUC + k * 11
        gs[:, off + 5 : off + 11] = 0.08 * torch.randn((n, 6), generator=rng)

    # Block 2 [86:187]: g_cell (63D) covering all z_cell octants + W_node (18D) + W_type/b_type (20D)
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

    p = v1.OFF_CELL
    gs[:, p : p + 36] = cell_w1.reshape(n, 36)
    gs[:, p + 36 : p + 42] = cell_b1
    gs[:, p + 42 : p + 60] = cell_w2.reshape(n, 18)
    gs[:, p + 60 : p + 63] = cell_b2

    gs[:, v1.OFF_WNODE : v1.OFF_WTYPE] = g_lhs[:, v1.OFF_WNODE : v1.OFF_WTYPE] * 0.2

    # Balanced 5-type readout head: ~45% Exc backbone + ~10-15% each of Inhib, Mul, Gate, Mod
    w_t = torch.tensor(
        [
            [ 0.0,  0.0,  0.0],   # Exc (0)
            [ 2.2,  0.0,  0.0],   # Inhib (1)
            [-2.2,  0.0,  0.0],   # Mul (2)
            [ 0.0,  2.6,  0.0],   # Gate (3)
            [ 0.0, -2.6,  0.0],   # Mod (4)
        ],
        dtype=torch.float32,
    )
    b_t = torch.tensor([1.95, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    gs[:, v1.OFF_WTYPE : v1.OFF_WTYPE + 15] = w_t.reshape(1, 15).expand(n, 15)
    gs[:, v1.OFF_WTYPE + 15 : v1.OFF_WIRE] = b_t[None, :].expand(n, 5)

    # Blocks 3..6 [187:455]: moderate wiring branches
    gs[:, v1.OFF_WIRE :] = g_lhs[:, v1.OFF_WIRE :] * 0.45
    return v1.canonicalize_nuclei_by_x(gs)


def _prep_dev_for_act_mode(dev_bufs: dict[str, Any], act_mode: str) -> dict[str, Any]:
    """Scale LIF gain (1/threshold) so LIF fires active multi-hop spikes without making BiTanh chaotic."""
    if act_mode != "lif":
        return dev_bufs
    d_lif = dict(dev_bufs)
    a = dev_bufs["a_act"].clone()
    n_mid = int(dev_bufs["n_mid"])
    a[:, :n_mid] = a[:, :n_mid] * 3.5
    d_lif["a_act"] = a.contiguous()
    return d_lif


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
    assert p_dim == v1.P_DIM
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
        a_ports=v1.A_PORTS,
        input_mode=input_mode,
        reward_offset=0.0,
        device=dev,
        unit_seeds=[5101 + i for i in range(b_unit)],
        b_unit=b_unit,
        world_ref=None,
        cfg=None,
        port_dim=v1.P_DIM,
        action_dim=v1.A_PORTS,
        total_ticks=k_ticks,
        r_hit=r_hit,
        r_miss=r_miss,
        r_off=r_off,
        obs_unit=obs_unit.contiguous(),
        target_unit=target_unit.contiguous(),
        ready_unit=ready_unit.contiguous(),
        phase_unit=phase_unit.contiguous(),
    )


# ---------------------------------------------------------------------------
# 1. Genome Dims, 7 Blocks, and Zero-Degeneracy
# ---------------------------------------------------------------------------

def test_v1_genome_dims_blocks_and_zero_degeneracy() -> None:
    dev = torch.device("cpu")
    assert v1.V1_DIM == 455
    assert v1.P_DIM == 16
    assert v1.A_PORTS == 4
    assert v1.K_IN == 12
    assert v1.K_CAND == 32
    assert v1.DEFAULT_N_MID == 768
    assert v1.MAX_D_TICKS == 48

    assert v1.OFF_BASE == 0
    assert v1.OFF_NUC == 42
    assert v1.OFF_CELL == 86
    assert v1.OFF_WNODE == 149
    assert v1.OFF_WTYPE == 167
    assert v1.OFF_WIRE == 187

    assert v1.TYPE_EXC == 0
    assert v1.TYPE_INHIB == 1
    assert v1.TYPE_MUL == 2
    assert v1.TYPE_GATE == 3
    assert v1.TYPE_MOD == 4
    assert v1.N_CELL_TYPES == 5
    assert v1.EDGE_KIND_SENS_MOT == 5

    assert v1.ACT_BITANH == 0
    assert v1.ACT_POSTANH == 1
    assert v1.ACT_LIF == 2
    assert v1.TRACE_STATE == 0
    assert v1.TRACE_DIFF == 1

    assert v1.V1_BLOCKS == (
        slice(0, 42),
        slice(42, 86),
        slice(86, 187),
        slice(187, 254),
        slice(254, 321),
        slice(321, 388),
        slice(388, 455),
    )
    assert v1.V1_CORE_BLOCKS == (0, 1, 2)
    assert v1.V1_WHOLE_BLOCKS == (2, 3, 4, 5, 6)
    covered: list[int] = []
    for sl in v1.V1_BLOCKS:
        covered.extend(range(*sl.indices(v1.V1_DIM)))
    assert covered == list(range(v1.V1_DIM))

    lo, hi = v1.make_wide_v1_bounds()
    assert lo.shape == (455,) and hi.shape == (455,)
    assert bool((hi > lo).all().item())

    g_init = v1.init_v1_genome()
    assert g_init.shape == (455,)
    assert bool(torch.isfinite(g_init).all().item())

    rng = torch.Generator(device="cpu").manual_seed(101)
    xs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng)
    dec = v1.decode_v1_genome(xs)
    assert bool(((dec["d_ticks"] >= 1) & (dec["d_ticks"] <= v1.MAX_D_TICKS)).all().item())
    assert bool(((dec["lam_r"] > 0.0) & (dec["lam_r"] < 1.0)).all().item())
    assert bool((dec["kappa_delta"] > 0.0).all().item())
    assert bool((dec["gamma_d"] > 0.0).all().item())
    assert bool(((dec["lam_pre"] > 0.0) & (dec["lam_pre"] < 1.0)).all().item())
    for k, val in dec.items():
        if isinstance(val, torch.Tensor):
            assert bool(torch.isfinite(val).all().item()), k

    # Zero-degenerate Euclidean 12-NN + type6 homogeneous degeneracy
    g_deg = v1.make_v1_zero_degenerate_genome()
    assert g_deg.shape == (455,)
    assert bool(torch.isfinite(g_deg).all().item())

    d_full = v1.develop_v1_batch(
        g_deg[None, :],
        birth_seeds=[123],
        n_mid=128,
        allowed_types=(0, 1, 2, 3, 4),
        euclid_topo=False,
        device=dev,
    )
    d_euc = v1.develop_v1_batch(
        g_deg[None, :],
        birth_seeds=[123],
        n_mid=128,
        allowed_types=(0,),
        euclid_topo=True,
        zero_birth_mu=True,
        device=dev,
    )
    assert int((d_full["cell_type_mid"] != v1.TYPE_EXC).sum().item()) == 0
    assert int((d_full["nb_pk"] != d_euc["nb_pk"]).sum().item()) == 0
    assert float((d_full["W0"] - d_euc["W0"]).abs().max().item()) == 0.0
    for kn in ("a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
        mid_vals = d_full[kn][0, :128]
        assert float((mid_vals.max() - mid_vals.min()).item()) == 0.0, kn
        assert float((d_full[kn] - d_euc[kn]).abs().max().item()) == 0.0, kn


# ---------------------------------------------------------------------------
# 2. Canonicalize Nuclei by X Exact Invariance
# ---------------------------------------------------------------------------

def test_v1_canonicalize_nuclei_by_x_exact_invariance() -> None:
    dev = torch.device("cpu")
    rng = torch.Generator(device="cpu").manual_seed(777)
    lo, hi = v1.make_wide_v1_bounds()
    g0 = v1.canonicalize_nuclei_by_x(v9_ga.sample_wide_lhs(1, lo, hi, rng=rng)[0])

    perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    g_perm = g0.clone()
    g_perm[v1.OFF_NUC : v1.OFF_CELL] = (
        g_perm[v1.OFF_NUC : v1.OFF_CELL].view(4, 11)[perm].reshape(-1)
    )
    w1 = g_perm[v1.OFF_CELL : v1.OFF_CELL + 36].view(6, 6).clone()
    w1[:, 1:5] = w1[:, 1:5][:, perm]
    g_perm[v1.OFF_CELL : v1.OFF_CELL + 36] = w1.reshape(-1)

    g_rec = v1.canonicalize_nuclei_by_x(g_perm)
    assert float((g0 - g_rec).abs().max().item()) == 0.0

    dev0 = v1.develop_v1_batch(g0[None, :], birth_seeds=[55], n_mid=128, device=dev)
    dev1 = v1.develop_v1_batch(g_perm[None, :], birth_seeds=[55], n_mid=128, device=dev)
    assert int((dev0["nb_pk"] != dev1["nb_pk"]).sum().item()) == 0
    assert int((dev0["cell_type_mid"] != dev1["cell_type_mid"]).sum().item()) == 0
    for kn in ("W0", "a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
        assert float((dev0[kn] - dev1[kn]).abs().max().item()) == 0.0, kn


# ---------------------------------------------------------------------------
# 3. Per-Type Independent Base Parameters (`type6[0..4]`) & Motor Base (`mot6`)
# ---------------------------------------------------------------------------

def test_v1_per_type_independent_base_params_and_mot6() -> None:
    dev = torch.device("cpu")
    g0 = _make_rich_5type_v1_genomes(n=1, seed=20261213)[0]
    n_mid = 192
    d0 = v1.develop_v1_batch(
        g0[None, :], birth_seeds=[77], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev
    )
    ct0 = d0["cell_type_mid"][0]
    for t in range(v1.N_CELL_TYPES):
        assert int((ct0 == t).sum().item()) >= 3, f"Expected cell type {t} present in rich genome"

    delta6 = torch.tensor([0.25, 0.35, 0.40, 0.30, 0.25, 0.25], dtype=torch.float32)

    # Perturbing type6[t] must ONLY affect middle nodes of type t (and ZERO other types or motor nodes)
    for t in range(v1.N_CELL_TYPES):
        g_t = g0.clone()
        off = 6 + 6 * t
        g_t[off : off + 6] = g_t[off : off + 6] + delta6
        d_t = v1.develop_v1_batch(
            g_t[None, :], birth_seeds=[77], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev
        )
        assert int((d_t["cell_type_mid"] != d0["cell_type_mid"]).sum().item()) == 0
        assert int((d_t["nb_pk"] != d0["nb_pk"]).sum().item()) == 0
        mask_t = ct0 == t
        for kn in ("a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
            diff_mid = (d_t[kn][0, :n_mid] - d0[kn][0, :n_mid]).abs()
            diff_mot = (d_t[kn][0, n_mid:] - d0[kn][0, n_mid:]).abs()
            assert float(diff_mid[mask_t].min().item()) > 1e-4, (t, kn)
            assert float(diff_mid[~mask_t].max().item()) == 0.0, (t, kn)
            assert float(diff_mot.max().item()) == 0.0, (t, kn)
        diff_w_mid = (d_t["W0"][0, :n_mid] - d0["W0"][0, :n_mid]).abs()
        diff_w_mot = (d_t["W0"][0, n_mid:] - d0["W0"][0, n_mid:]).abs()
        assert float(diff_w_mid[mask_t].max().item()) > 1e-5, t
        assert float(diff_w_mid[~mask_t].max().item()) == 0.0, t
        assert float(diff_w_mot.max().item()) == 0.0, t

    # Perturbing mot6 [36:42] must ONLY affect motor nodes (and ZERO middle nodes)
    g_m = g0.clone()
    g_m[36:42] = g_m[36:42] + delta6
    d_m = v1.develop_v1_batch(
        g_m[None, :], birth_seeds=[77], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev
    )
    assert int((d_m["nb_pk"] != d0["nb_pk"]).sum().item()) == 0
    for kn in ("a_act", "lam_u_logit", "eta_w", "lam_e_tick", "lam_w"):
        assert float((d_m[kn][0, :n_mid] - d0[kn][0, :n_mid]).abs().max().item()) == 0.0, kn
        assert float((d_m[kn][0, n_mid:] - d0[kn][0, n_mid:]).abs().min().item()) > 1e-4, kn
    assert float((d_m["W0"][0, :n_mid] - d0["W0"][0, :n_mid]).abs().max().item()) == 0.0
    assert float((d_m["W0"][0, n_mid:] - d0["W0"][0, n_mid:]).abs().max().item()) > 1e-5


# ---------------------------------------------------------------------------
# 4. Strict Dale Sign Invariant Across Plasticity & Subtractive Inhib Proof
# ---------------------------------------------------------------------------

def test_v1_strict_dale_sign_invariant_across_plasticity() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    gs = _make_rich_5type_v1_genomes(n=2, seed=31415)
    # High learning rate across all types & motor so plasticity strongly pushes signs
    for t in range(v1.N_CELL_TYPES):
        gs[:, 6 + t * 6 + 3] = math.log(0.45)
    gs[:, 36 + 3] = math.log(0.45)

    d = v1.develop_v1_batch(gs, birth_seeds=[11, 12], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)
    edge_kind, src_idx = _unpack_nb_pk(d["nb_pk"])

    is_sens_mot = (src_idx < v1.P_DIM) | (src_idx >= v1.P_DIM + n_mid)
    assert int((edge_kind[is_sens_mot] != v1.EDGE_KIND_SENS_MOT).sum().item()) == 0
    is_mid_src = ~is_sens_mot
    b_idx = torch.arange(2, dtype=torch.long)[:, None, None].expand_as(src_idx)
    mid_src_type = d["cell_type_mid"][b_idx[is_mid_src], (src_idx[is_mid_src] - v1.P_DIM).to(torch.long)]
    assert int((edge_kind[is_mid_src] != mid_src_type).sum().item()) == 0

    m_exc = edge_kind == v1.TYPE_EXC
    m_inh = edge_kind == v1.TYPE_INHIB
    m_signed = (
        (edge_kind == v1.EDGE_KIND_SENS_MOT)
        | (edge_kind == v1.TYPE_MUL)
        | (edge_kind == v1.TYPE_GATE)
        | (edge_kind == v1.TYPE_MOD)
    )
    assert bool(m_exc.any().item()) and bool(m_inh.any().item()) and bool(m_signed.any().item())

    # Birth Dale invariants: Exc >= 0, Inhib >= 0, while Sens/Mot/Mul/Gate/Mod remain signed
    assert float(d["W0"][m_exc].min().item()) >= 0.0
    assert float(d["W0"][m_inh].min().item()) >= 0.0
    assert float(d["W0"][m_signed].min().item()) < 0.0
    assert float(d["W0"][m_signed].max().item()) > 0.0

    # Plasticity Dale invariants across all 3 activation modes
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)
    for act_mode in ("bitanh", "postanh", "lif"):
        d_m = _prep_dev_for_act_mode(d, act_mode)
        out = v1.run_v1_rollout(
            d_m, st, act_mode=act_mode, trace_mode="state", plastic=True, return_state=True, backend="torch"
        )
        assert float((out["W"] - d_m["W0"]).abs().max().item()) > 1e-4, act_mode
        assert float(out["W"][m_exc].min().item()) >= 0.0, act_mode
        assert float(out["W"][m_inh].min().item()) >= 0.0, act_mode
        assert float(out["W"][m_signed].min().item()) < 0.0, act_mode

    # Direct subtractive Inhib proof: under PosTanh (h >= 0) with non-negative Sens/Exc and zero M->I,
    # enabling Inhib (-W_inh * h_inh) strictly reduces membrane potential u compared to ablate_inhib=True.
    d_sub = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    d_sub["d_ticks"] = torch.full_like(d_sub["d_ticks"], 3)
    w_sub = d_sub["W0"].clone()
    w_sub[src_idx < v1.P_DIM] = w_sub[src_idx < v1.P_DIM].abs() + 0.5
    w_sub[m_inh] = w_sub[m_inh].abs() + 0.5
    w_sub[src_idx >= v1.P_DIM + n_mid] = 0.0
    d_sub["W0"] = w_sub

    st_pos = _make_custom_stream(torch.ones((1, 2, v1.P_DIM), dtype=torch.float32, device=dev), input_mode="clamped")
    out_with_inh = v1.run_v1_rollout(
        d_sub, st_pos, act_mode="postanh", plastic=False,
        ablate_mul=True, ablate_gate=True, ablate_inhib=False,
        input_mode="clamped", return_state=True, backend="torch",
    )
    out_no_inh = v1.run_v1_rollout(
        d_sub, st_pos, act_mode="postanh", plastic=False,
        ablate_mul=True, ablate_gate=True, ablate_inhib=True,
        input_mode="clamped", return_state=True, backend="torch",
    )
    diff_u = out_no_inh["u"] - out_with_inh["u"]
    assert float(diff_u.min().item()) >= -1e-6, f"Inhib increased membrane potential: min diff={diff_u.min().item()}"
    assert float(diff_u.max().item()) > 1e-3, "Expected active subtractive Inhib to strictly lower u"


# ---------------------------------------------------------------------------
# 5. Unfrozen Local Mod Plasticity & Zero Global Shortcut (`W_mod_in` Removed)
# ---------------------------------------------------------------------------

def test_v1_unfrozen_local_mod_plasticity_and_zero_global_shortcut() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    gs = _make_rich_5type_v1_genomes(n=2, seed=4040)
    for t in range(v1.N_CELL_TYPES):
        gs[:, 6 + t * 6 + 3] = math.log(0.25)  # eta_w = 0.25
    gs[:, 3] = 0.6  # beta_glob

    d = v1.develop_v1_batch(gs, birth_seeds=[21, 22], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)
    assert "W_mod_in" not in d, "Global W_mod_in shortcut must be completely removed in V1!"

    edge_kind, _ = _unpack_nb_pk(d["nb_pk"])
    is_mod_node = d["cell_type_mid"] == v1.TYPE_MOD
    is_mod_out_edge = edge_kind == v1.TYPE_MOD
    assert bool(is_mod_node.any().item())
    assert bool(is_mod_out_edge.any().item())

    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)

    # Non-plastic check: Mod nodes participate in forward (nonzero u & h), while Mod outgoing edges do NOT leak into forward
    out_np = v1.run_v1_rollout(
        d, st, act_mode="postanh", plastic=False, ablate_mod=False, return_state=True, backend="torch"
    )
    out_np_abm = v1.run_v1_rollout(
        d, st, act_mode="postanh", plastic=False, ablate_mod=True, return_state=True, backend="torch"
    )
    assert float(out_np["u"][:, :n_mid][is_mod_node].abs().max().item()) > 1e-4
    assert float(out_np["h"][:, :n_mid][is_mod_node].abs().max().item()) > 1e-4
    assert float((out_np["u"] - out_np_abm["u"]).abs().max().item()) == 0.0
    assert float((out_np["h"] - out_np_abm["h"]).abs().max().item()) == 0.0

    # Plastic check: BOTH incoming edges into Mod nodes AND outgoing edges from Mod nodes update online!
    out_pl = v1.run_v1_rollout(
        d, st, act_mode="postanh", plastic=True, ablate_mod=False, return_state=True, backend="torch"
    )
    out_pl_abm = v1.run_v1_rollout(
        d, st, act_mode="postanh", plastic=True, ablate_mod=True, return_state=True, backend="torch"
    )
    dw_mod_in = (out_pl["W"][:, :n_mid, :] - d["W0"][:, :n_mid, :])[is_mod_node]
    dw_mod_out = (out_pl["W"] - d["W0"])[is_mod_out_edge]
    assert float(dw_mod_in.abs().max().item()) > 1e-5, "Mod incoming edges must be plastic!"
    assert float(dw_mod_out.abs().max().item()) > 1e-5, "Mod outgoing edges must be plastic (unfrozen)!"
    # ablate_mod cleanly isolates z_mod plasticity modulation
    assert float((out_pl_abm["W"] - out_pl["W"]).abs().max().item()) > 1e-6


# ---------------------------------------------------------------------------
# 6. Three Activation Modes, Dark Room Zero & LIF Hard Reset
# ---------------------------------------------------------------------------

def test_v1_three_act_modes_dark_room_zero_and_lif_hard_reset() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    gs = _make_rich_5type_v1_genomes(n=2, seed=5050)
    d = v1.develop_v1_batch(gs, birth_seeds=[31, 32], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)

    # Dark room exact 0.0 across BiTanh, PosTanh, LIF (and diff trace)
    for act_mode, trace_mode in (("bitanh", "state"), ("postanh", "state"), ("lif", "state"), ("postanh", "diff")):
        w0_ref = d["W0"].clone()
        out_dk = v1.run_v1_rollout(
            d, st, act_mode=act_mode, trace_mode=trace_mode,
            plastic=True, omit_sensory=True, record_traces=True, return_state=True, backend="torch",
        )
        assert int(out_dk["rec_ht"].sum().item()) == 0, (act_mode, trace_mode)
        assert float(out_dk["dead_cnt"].sum().item()) == float(out_dk["rec_cm"].sum().item()), (act_mode, trace_mode)
        assert float(out_dk["u"].abs().max().item()) == 0.0, (act_mode, trace_mode)
        assert float(out_dk["h"].abs().max().item()) == 0.0, (act_mode, trace_mode)
        assert float((out_dk["W"] - w0_ref).abs().max().item()) == 0.0, (act_mode, trace_mode)

    # Non-dark activation range invariants
    out_bi = v1.run_v1_rollout(d, st, act_mode="bitanh", plastic=True, return_state=True, backend="torch")
    assert float(out_bi["h"].min().item()) < -1e-4 and float(out_bi["h"].max().item()) > 1e-4

    out_pos = v1.run_v1_rollout(d, st, act_mode="postanh", plastic=True, return_state=True, backend="torch")
    assert float(out_pos["h"].min().item()) >= 0.0
    assert float(out_pos["h"].max().item()) > 1e-4

    out_lif = v1.run_v1_rollout(d, st, act_mode="lif", plastic=True, return_state=True, backend="torch")
    h_mid_lif = out_lif["h"][:, :n_mid]
    h_mot_lif = out_lif["h"][:, n_mid:]
    assert bool(((h_mid_lif == 0.0) | (h_mid_lif == 1.0)).all().item())
    assert float(h_mot_lif.min().item()) >= 0.0 and float(h_mot_lif.max().item()) <= 1.0

    # Exact LIF hard reset right after spike (u_mid == 0.0 wherever h_mid == 1.0 on a 1-microstep pulse)
    d_lif = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    d_lif["d_ticks"] = torch.ones_like(d_lif["d_ticks"])
    d_lif["a_act"] = torch.full_like(d_lif["a_act"], 2.0)
    d_lif["lam_u_logit"] = torch.full_like(d_lif["lam_u_logit"], 2.0)
    _, src_idx = _unpack_nb_pk(d_lif["nb_pk"])
    w_lif = d_lif["W0"].clone()
    w_lif[src_idx < v1.P_DIM] = 2.5
    d_lif["W0"] = w_lif

    st_one = _make_custom_stream(torch.ones((1, 2, v1.P_DIM), dtype=torch.float32, device=dev), input_mode="clamped")
    out_rst = v1.run_v1_rollout(
        d_lif, st_one, act_mode="lif", plastic=False, input_mode="clamped", return_state=True, backend="torch"
    )
    h_sp = out_rst["h"][:, :n_mid]
    u_sp = out_rst["u"][:, :n_mid]
    assert bool(((h_sp == 0.0) | (h_sp == 1.0)).all().item())
    assert bool((h_sp == 1.0).any().item()), "Expected suprathreshold LIF spikes to fire"
    assert float(u_sp[h_sp == 1.0].abs().max().item()) == 0.0, "LIF must hard-reset u to exact 0.0 right after spike"

    # Strict unique-max readout gate: tied max u_m (e.g., [-0.12, 0.0, 0.0, 0.0]) must be rejected as act=-1 (M_4 equivariant)
    d_tie = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
    d_tie["d_ticks"] = torch.ones_like(d_tie["d_ticks"])
    d_tie["lam_u_logit"] = torch.full_like(d_tie["lam_u_logit"], -15.0)
    d_tie["W0"] = torch.zeros_like(d_tie["W0"])
    sb_tie = v1.init_v1_state(d_tie, r_off=0.0)
    sb_tie["u"][:, n_mid : n_mid + 4] = torch.tensor([-0.12, 0.0, 0.0, 0.0], dtype=torch.float32)
    st_tie = _make_custom_stream(
        torch.zeros((1, 2, v1.P_DIM), dtype=torch.float32, device=dev),
        ready_unit=torch.ones((1, 2), dtype=torch.bool, device=dev),
        target_unit=torch.ones((1, 2), dtype=torch.int64, device=dev),
    )
    out_tie = v1.run_v1_rollout(
        d_tie, st_tie, act_mode="lif", plastic=False, state_bufs=sb_tie, record_traces=True, return_state=True, backend="torch"
    )
    assert int(out_tie["rec_ht"].sum().item()) == 0, "Tied 0.0 maxima in u_m must not break tie to port 1!"
    assert float(out_tie["dead_cnt"].sum().item()) == 2.0, "Tied 0.0 maxima must count as dead_motor"


# ---------------------------------------------------------------------------
# 7. Exact Dual-Perm Equivariance (`dual_perm == 0.0`) Across All Modes
# ---------------------------------------------------------------------------

def test_v1_dual_perm_exact_equivariance_all_modes() -> None:
    v1.enforce_pure_fp32()
    dev = torch.device("cpu")
    n_mid = 128
    rng = torch.Generator(device="cpu").manual_seed(6060)
    gs = _make_rich_5type_v1_genomes(n=2, seed=6060)
    k_run = 24
    st = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=18, port_mode="full_perm", device=dev)

    pp = torch.randperm(v1.P_DIM, generator=rng)
    ap = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_ap = torch.argsort(ap)
    st_b = v0.V10BStream(
        **{
            **st.__dict__,
            "obs_unit": st.obs_unit[:, :, pp].contiguous(),
            "target_unit": inv_ap[st.target_unit.to(torch.long)].contiguous(),
        }
    )

    db_a = v1.develop_v1_batch(gs, birth_seeds=[71, 72], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)
    db_b = _permute_v1_dev_bufs(db_a, port_perm=pp, action_perm=ap)
    mid_ar = torch.arange(n_mid, dtype=torch.long)
    tis_p = torch.cat([mid_ar, n_mid + ap], dim=0)

    for act_mode in ("bitanh", "postanh", "lif"):
        da_m = _prep_dev_for_act_mode(db_a, act_mode)
        db_m = _prep_dev_for_act_mode(db_b, act_mode)
        for trace_mode in ("state", "diff"):
            out_a = v1.run_v1_rollout(
                da_m, st, act_mode=act_mode, trace_mode=trace_mode,
                k_end=k_run, plastic=True, record_traces=True, return_state=True, backend="torch",
            )
            out_b = v1.run_v1_rollout(
                db_m, st_b, act_mode=act_mode, trace_mode=trace_mode,
                k_end=k_run, plastic=True, record_traces=True, return_state=True, backend="torch",
            )
            tag = f"{act_mode}/{trace_mode}"
            assert float((out_a["W"] - da_m["W0"]).abs().max().item()) > 1e-5, f"Non-vacuous plasticity check failed on {tag}"
            assert int((out_a["rec_ht"] ^ out_b["rec_ht"]).sum().item()) == 0, tag
            assert float((out_a["u"][:, tis_p] - out_b["u"]).abs().max().item()) == 0.0, tag
            assert float((out_a["h"][:, tis_p] - out_b["h"]).abs().max().item()) == 0.0, tag
            assert float((out_a["W"][:, tis_p, :] - out_b["W"]).abs().max().item()) == 0.0, tag


# ---------------------------------------------------------------------------
# 8. Exact `tax_neg005` Reward-Shift Invariance Across All Modes
# ---------------------------------------------------------------------------

def test_v1_tax_neg005_shift_invariance_all_modes() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    gs = _make_rich_5type_v1_genomes(n=2, seed=7070)
    st_base = _build_stream("ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", device=dev)
    st_tax = _build_stream(
        "ep3_a4", [5101, 5102], split="dev", era_len=24, port_mode="typed", reward_offset=-0.05, device=dev
    )
    d = v1.develop_v1_batch(gs, birth_seeds=[61, 62], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)

    for act_mode, trace_mode in (("bitanh", "state"), ("postanh", "state"), ("lif", "state"), ("postanh", "diff")):
        d_m = _prep_dev_for_act_mode(d, act_mode)
        out1 = v1.run_v1_rollout(
            d_m, st_base, act_mode=act_mode, trace_mode=trace_mode,
            plastic=True, record_traces=True, return_state=True, backend="torch",
        )
        out2 = v1.run_v1_rollout(
            d_m, st_tax, act_mode=act_mode, trace_mode=trace_mode,
            plastic=True, record_traces=True, return_state=True, backend="torch",
        )
        tag = f"{act_mode}/{trace_mode}"
        assert float((out1["W"] - d_m["W0"]).abs().max().item()) > 1e-5, f"Non-vacuous plasticity check failed on {tag}"
        assert int((out1["rec_ht"] ^ out2["rec_ht"]).sum().item()) == 0, tag
        assert float((out1["u"] - out2["u"]).abs().max().item()) < 1e-5, tag
        assert float((out1["W"] - out2["W"]).abs().max().item()) < 1e-5, tag

    # Paired regression check via evaluate_v1_full with abl_reps < eval_reps
    ev = _call_supported(
        v1.evaluate_v1_full,
        genome=gs[0],
        arm="v1_postanh_5type",
        eval_seeds=[1001, 1002],
        eval_reps=2,
        abl_reps=1,
        n_mid=64,
        era_short=24,
        era_long=24,
        device=dev,
        backend="torch",
    )
    tax_blk = ev["ablations_2400"]["tax_neg005"]
    if "max_world_abs_diff" in tax_blk:
        assert float(tax_blk["max_world_abs_diff"]) == 0.0
    assert float(tax_blk["delta"]) == 0.0


# ---------------------------------------------------------------------------
# 9. Differential Hebbian Trace (`diff`) Zero on Steady Plateau & Signed Transitions
# ---------------------------------------------------------------------------

def test_v1_diff_hebb_trace_zero_on_steady_plateau() -> None:
    dev = torch.device("cpu")
    n_mid = 64
    g = _make_rich_5type_v1_genomes(n=1, seed=8080)
    d = v1.develop_v1_batch(g, birth_seeds=[99], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)

    # Configure middle neuron j0 = 0 cleanly:
    # slot 0 <- sensory port 0 (W=+1.0, always obs[0]=+1.0 -> p_0 = +1.0)
    # slot 1 <- sensory port 1 (W=+3.0, obs[1] toggles -1 / +1 / +1 / -1)
    # slots 2..11 <- W=0.0
    nb_pk = d["nb_pk"].clone()
    w0 = d["W0"].clone()
    sens_kind = int(v1.EDGE_KIND_SENS_MOT) << 12
    nb_pk[0, 0, 0] = sens_kind | 0
    nb_pk[0, 0, 1] = sens_kind | 1
    w0[0, 0, :] = 0.0
    w0[0, 0, 0] = 1.0
    w0[0, 0, 1] = 3.0

    d_t = dict(d)
    d_t["nb_pk"] = nb_pk
    d_t["W0"] = w0
    d_t["d_ticks"] = torch.tensor([1], dtype=torch.int32, device=dev)
    d_t["a_act"] = torch.full_like(d["a_act"], 100.0)        # tanh(100 * u) == 1.0 bit-exact in FP32 for u >= 0.2
    d_t["lam_u_logit"] = torch.full_like(d["lam_u_logit"], 20.0)  # sigmoid(20) == 1.0 bit-exact -> u_pre = z_eff
    d_t["lam_e_tick"] = torch.ones_like(d["lam_e_tick"])     # (1 - lam_e_tick) == 0.0 -> fresh trace each outer tick

    # 4-tick sequence (ready=False so W never changes):
    # Tick 0 (warmup): obs0=+1, obs1=-1 -> z=-2, h=0.0 (primes p_0=+1)
    # Tick 1 (rising): obs0=+1, obs1=+1 -> z=+4, h: 0.0 -> 1.0 (psi=+1.0 -> e > 0)
    # Tick 2 (steady): obs0=+1, obs1=+1 -> z=+4, h: 1.0 -> 1.0 (psi= 0.0 -> e == 0.0!)
    # Tick 3 (falling): obs0=+1, obs1=-1 -> z=-2, h: 1.0 -> 0.0 (psi=-1.0 -> e < 0)
    obs = torch.zeros((4, 1, v1.P_DIM), dtype=torch.float32, device=dev)
    obs[:, 0, 0] = 1.0
    obs[0, 0, 1] = -1.0
    obs[1, 0, 1] = 1.0
    obs[2, 0, 1] = 1.0
    obs[3, 0, 1] = -1.0
    st = _make_custom_stream(obs, input_mode="clamped")

    out_rise = v1.run_v1_rollout(
        d_t, st, act_mode="postanh", trace_mode="diff", plastic=True,
        ablate_mul=True, ablate_gate=True, ablate_inhib=True,
        input_mode="clamped", k_end=2, return_state=True, backend="torch",
    )
    out_plat_diff = v1.run_v1_rollout(
        d_t, st, act_mode="postanh", trace_mode="diff", plastic=True,
        ablate_mul=True, ablate_gate=True, ablate_inhib=True,
        input_mode="clamped", k_end=3, return_state=True, backend="torch",
    )
    out_fall = v1.run_v1_rollout(
        d_t, st, act_mode="postanh", trace_mode="diff", plastic=True,
        ablate_mul=True, ablate_gate=True, ablate_inhib=True,
        input_mode="clamped", k_end=4, return_state=True, backend="torch",
    )
    out_plat_state = v1.run_v1_rollout(
        d_t, st, act_mode="postanh", trace_mode="state", plastic=True,
        ablate_mul=True, ablate_gate=True, ablate_inhib=True,
        input_mode="clamped", k_end=3, return_state=True, backend="torch",
    )

    e_rise = float(out_rise["e"][0, 0, 0].item())
    e_plat_diff = float(out_plat_diff["e"][0, 0, 0].item())
    e_fall = float(out_fall["e"][0, 0, 0].item())
    e_plat_state = float(out_plat_state["e"][0, 0, 0].item())

    assert e_rise > 0.99, f"Expected positive diff trace on rising edge, got {e_rise}"
    assert abs(e_plat_diff) < 1e-6, f"Expected zero diff trace on steady plateau, got {e_plat_diff}"
    assert e_fall < -0.99, f"Expected negative diff trace on falling edge, got {e_fall}"
    assert e_plat_state > 0.99, f"Expected positive state trace on steady plateau, got {e_plat_state}"


# ---------------------------------------------------------------------------
# 10. Dynamic `n_mid` Scaling & Strict `s_to_m_shortcuts == 0`, `s_out_min >= 1`
# ---------------------------------------------------------------------------

def test_v1_dynamic_n_mid_scaling_and_s_to_m_zero() -> None:
    dev = torch.device("cpu")
    g = _make_rich_5type_v1_genomes(n=1, seed=9090)
    st = _build_stream("ep3_a4", [5101], split="dev", era_len=12, port_mode="typed", device=dev)

    for n_mid in (192, 384, 768):
        d = v1.develop_v1_batch(g, birth_seeds=[101], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)
        assert d["nb_pk"].shape == (1, n_mid + v1.A_PORTS, v1.K_IN)
        inv = _graph_invariants(d["nb_pk"][0], n_mid=n_mid, a_ports=v1.A_PORTS)
        assert inv["s_to_m_shortcuts"] == 0, n_mid
        assert inv["self_loops"] == 0, n_mid
        assert inv["s_out_min"] >= 1, n_mid

        out = v1.run_v1_rollout(
            d, st, act_mode="postanh", trace_mode="state", plastic=True, k_end=10, return_state=True, backend="torch"
        )
        assert out["u"].shape == (1, n_mid + v1.A_PORTS)
        assert bool(torch.isfinite(out["u"]).all().item())
        assert bool(torch.isfinite(out["W"]).all().item())


# ---------------------------------------------------------------------------
# 11. `meta4i_v3` Whole-Block Protection & Exact Affine Invariance (455D)
# ---------------------------------------------------------------------------

def test_v1_meta4i_v3_whole_block_and_affine_invariance() -> None:
    lo, hi = v1.make_wide_v1_bounds()
    scale_std = v9_ga.make_bounds_scale(lo, hi)

    rng_w = torch.Generator(device="cpu").manual_seed(2026)
    xs = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng_w)
    p1, p2, r1, r2 = xs[0], xs[1], xs[2], xs[3]

    # Whole-block protection under crossover
    for trial in range(10):
        child_cx = v9_ga.ga_crossover_blocks(
            p1, p2,
            block_slices=v1.V1_BLOCKS,
            whole_block_indices=v1.V1_WHOLE_BLOCKS,
            rng=rng_w,
        )
        for bi in v1.V1_WHOLE_BLOCKS:
            sl = v1.V1_BLOCKS[bi]
            eq1 = float((child_cx[sl] - p1[sl]).abs().max().item()) == 0.0
            eq2 = float((child_cx[sl] - p2[sl]).abs().max().item()) == 0.0
            assert eq1 or eq2, f"Whole block {bi} broken by crossover on trial {trial}"

    # DE whole blocks must not depend on r1, r2
    rng_a = torch.Generator(device="cpu").manual_seed(4242)
    rng_b = torch.Generator(device="cpu").manual_seed(4242)
    de_a = v9_ga.ga_de_step_v3(
        p1, p2, r1, r2,
        scale_std=scale_std,
        block_slices=v1.V1_BLOCKS,
        whole_block_indices=v1.V1_WHOLE_BLOCKS,
        d_idx=0,
        rng=rng_a,
    )
    de_b = v9_ga.ga_de_step_v3(
        p1, p2, r1 + 100.0, r2 - 100.0,
        scale_std=scale_std,
        block_slices=v1.V1_BLOCKS,
        whole_block_indices=v1.V1_WHOLE_BLOCKS,
        d_idx=0,
        rng=rng_b,
    )
    for bi in v1.V1_WHOLE_BLOCKS:
        sl = v1.V1_BLOCKS[bi]
        assert float((de_a[sl] - de_b[sl]).abs().max().item()) == 0.0

    # Exact affine invariance under 3.5 * f + 12.7
    target_vec = v1.init_v1_genome()

    def _run_synthetic(a_scale: float, b_shift: float) -> tuple[torch.Tensor, dict[str, Any]]:
        def _eval_fn(pop: torch.Tensor, _stream: Any, _bseeds: list[int], _gidx: int) -> torch.Tensor:
            raw = -((pop - target_vec[None, :]).pow(2).mean(dim=-1))
            return a_scale * raw + b_shift

        def _dec_sum(g_best: torch.Tensor, _sc: torch.Tensor) -> tuple[dict[str, Any], str]:
            return {"d_ticks": int(v1.decode_v1_genome(g_best)["d_ticks"].item())}, "ok"

        return v9_ga.run_meta4i_v3(
            arm_tag="v1_affine_test",
            banner_title="Celltype V1 Affine Test",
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
            block_slices=v1.V1_BLOCKS,
            core_block_indices=(0, 1, 2, 3, 4, 5, 6),
            whole_block_indices=v1.V1_WHOLE_BLOCKS,
            d_idx=0,
            device=torch.device("cpu"),
            state_out=None,
            log_every=10,
            val_dev_seeds=[5101, 5102],
            dynamic_dev_seeds_fn=lambda ts, g, nd: [5101 + (ts + g + i) % 8 for i in range(nd)],
            eval_batch_fn=_eval_fn,
            decode_summary_fn=_dec_sum,
            canonicalize_fn=v1.canonicalize_nuclei_by_x,
        )

    g_raw, _ = _run_synthetic(1.0, 0.0)
    g_aff, _ = _run_synthetic(3.5, 12.7)
    assert float((g_raw - g_aff).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 12. Live Diagnostics & 10-Arm Preset/Runner Helpers
# ---------------------------------------------------------------------------

def _invoke_dev_and_live_diag(
    genome: torch.Tensor,
    dev_bufs: dict[str, Any],
    stream: Any,
    *,
    act_mode: str,
    trace_mode: str,
    device: torch.device,
) -> dict[str, Any]:
    fn = v1.compute_v1_dev_and_live_diagnostics
    sig = inspect.signature(fn)
    pnames = list(sig.parameters.keys())
    kw: dict[str, Any] = {
        "dev_bufs": dev_bufs,
        "genome": genome,
        "stream": stream,
        "act_mode": act_mode,
        "trace_mode": trace_mode,
        "allowed_types": (0, 1, 2, 3, 4),
        "n_mid": int(dev_bufs["n_mid"]),
        "k_probe": 18,
        "k_end": 18,
        "input_mode": "pulse",
        "backend": "torch",
        "device": device,
    }
    if any(k in pnames for k in ("rollout_out", "out", "live_out")):
        r_out = v1.run_v1_rollout(
            dev_bufs, stream, act_mode=act_mode, trace_mode=trace_mode,
            k_end=18, plastic=True, record_traces=True, return_state=True, backend="torch",
        )
        kw["rollout_out"] = r_out
        kw["out"] = r_out
        kw["live_out"] = r_out
    return _call_supported(fn, **kw)


def test_v1_live_diagnostics_and_g4_helpers() -> None:
    dev = torch.device("cpu")
    n_mid = 128
    gs = _make_rich_5type_v1_genomes(n=1, seed=1111)
    d = v1.develop_v1_batch(gs, birth_seeds=[101], n_mid=n_mid, allowed_types=(0, 1, 2, 3, 4), device=dev)
    st = _build_stream("ep3_a4", [5101], split="dev", era_len=24, port_mode="typed", device=dev)

    diag = _invoke_dev_and_live_diag(gs[0], d, st, act_mode="postanh", trace_mode="state", device=dev)
    s2m_counts = runner._extract_diag_field(diag, "active_s2m_node_counts")
    fd = runner._extract_diag_field(diag, "firing_density")
    nnf = runner._extract_diag_field(diag, "neg_neg_frac")

    assert s2m_counts is not None, f"Missing active_s2m_node_counts in diagnostics: {list(diag.keys())}"
    if isinstance(s2m_counts, dict):
        assert len(s2m_counts) == v1.N_CELL_TYPES
        assert all(float(val) >= 0.0 for val in s2m_counts.values())
    else:
        assert len(s2m_counts) == v1.N_CELL_TYPES
        assert all(float(val) >= 0.0 for val in s2m_counts)

    assert fd is not None and 0.0 <= float(fd) <= 1.0, f"Invalid firing_density={fd}"
    assert nnf is not None and 0.0 <= float(nnf) <= 1.0, f"Invalid neg_neg_frac={nnf}"
    # PosTanh middle activations are strictly >= 0, so middle-to-middle (-)*(-) fraction must be 0.0
    assert float(nnf) == 0.0, f"Expected PosTanh neg_neg_frac == 0.0, got {nnf}"

    # 10-arm registry alignment between presets and celltype_v1
    assert len(presets.V1_ALL_10_ARMS) == 10
    assert len(presets.V1_GROUP_G1_ARMS) == 3
    assert len(presets.V1_GROUP_G2_ARMS) == 3
    assert len(presets.V1_GROUP_G3_ARMS) == 4
    assert presets.V1_GROUP_G1_ARMS == ("v1_bitanh_ei", "v1_postanh_ei", "v1_lif_ei")
    assert presets.V1_GROUP_G2_ARMS == ("v1_bitanh_5type", "v1_postanh_5type", "v1_lif_5type")
    assert presets.V1_GROUP_G3_ARMS == (
        "v1_postanh_ei_diff",
        "v1_postanh_5type_diff",
        "v1_postanh_5type_perm",
        "v1_lif_5type_perm",
    )
    assert presets.V1_ALL_10_ARMS == v1.ALL_V1_ARMS
    assert presets.V1_ALL_10_ARMS == (
        presets.V1_GROUP_G1_ARMS + presets.V1_GROUP_G2_ARMS + presets.V1_GROUP_G3_ARMS
    )

    for arm in presets.V1_ALL_10_ARMS:
        assert arm in v1.V1_ARM_SPECS
        spec = presets._unpack_v1_arm(v1, arm)
        assert spec["port_mode"] in ("typed", "full_perm")
        assert len(spec["allowed_types"]) in (2, 5)

    assert presets.parse_v1_arms_spec("all") == list(presets.V1_ALL_10_ARMS)
    assert presets.parse_v1_arms_spec("half1") == list(presets.V1_ALL_10_ARMS[:5])
    assert presets.parse_v1_arms_spec("half2") == list(presets.V1_ALL_10_ARMS[5:])
    assert presets.parse_v1_arms_spec("g1") == list(presets.V1_GROUP_G1_ARMS)
    assert presets.parse_v1_arms_spec("g2") == list(presets.V1_GROUP_G2_ARMS)
    assert presets.parse_v1_arms_spec("g3") == list(presets.V1_GROUP_G3_ARMS)
    assert presets.parse_v1_arms_spec("v1_postanh_5type,v1_lif_5type_perm") == [
        "v1_postanh_5type",
        "v1_lif_5type_perm",
    ]
    assert presets.parse_arms_spec("v1", "g1") == list(presets.V1_GROUP_G1_ARMS)
    with pytest.raises(ValueError):
        presets.parse_v1_arms_spec("nonexistent_v1_arm")

    assert runner._resolve_backup_dir("none") is None

    # Minimal transitive closure packer includes V1 core/kernel + shared v0/presets/runner/v9 deps and zero test/secret files
    repo_root = io_utils._resolve_repo_root(allow_extract=False)
    pack_files = runner.collect_minimal_evo_files("v1", repo_root)
    assert "experiments/evo/brains/celltype_v1.py" in pack_files
    assert "experiments/evo/brains/celltype_v1_kernel.py" in pack_files
    assert "experiments/evo/brains/celltype_v0.py" in pack_files
    assert "experiments/evo/presets.py" in pack_files
    assert "experiments/evo/runner.py" in pack_files
    assert "experiments/genomic_agent/mac_ns_v9_ga.py" in pack_files
    assert all("test_" not in p and "/tests/" not in p and not p.endswith("_test.py") for p in pack_files)
    io_utils.assert_no_secrets_in_files(repo_root, pack_files)

    # Leaderboard formatting includes active_s2m_node_counts, firing_density, omit_ctx, freeze_mid_plast
    dummy_summary = {
        "leaderboard": [
            {
                "rank": 1,
                "arm": "v1_postanh_5type",
                "mix_2400": 0.4210,
                "mix_1200": 0.3890,
                "ep_switch_2400": 0.3510,
                "omit_ctx": 0.2510,
                "freeze_mid_plast": 0.3120,
                "firing_density": 0.1840,
                "active_s2m_node_counts": [310, 120, 80, 75, 65],
                "ablations_summary": {
                    "omit_sens": {"mix_exam_acc": 0.0},
                    "no_plast": {"mix_exam_acc": 0.2490},
                    "omit_ctx": {"mix_exam_acc": 0.2510},
                    "freeze_mid_plast": {"mix_exam_acc": 0.3120},
                },
            }
        ],
        "top3_extra_exams": {},
    }
    lb_text = "\n".join(runner._format_leaderboard_lines(dummy_summary, preset_id="v1"))
    assert "v1_postanh_5type" in lb_text
    assert "0.2510" in lb_text
    assert "0.3120" in lb_text
    assert "0.1840" in lb_text
    assert "310/120/80/75/65" in lb_text
