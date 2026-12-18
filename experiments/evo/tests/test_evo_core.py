"""Core unit tests for `experiments.evo` (registries, compatibility, ops, worlds, and legacy_fluid)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from experiments.evo.brains import (
    BRAIN_REGISTRY,
    get_brain,
    legacy_fluid,
    list_brain_ids,
    list_brain_specs,
    list_brains,
)
from experiments.evo.ops import (
    OP_REGISTRY,
    ga_natural,
    get_op,
    list_op_specs,
    list_ops,
    run_op,
)
from experiments.evo.spec import (
    BrainSpec,
    OpResult,
    OpSpec,
    RunConfig,
    WorldSpec,
    validate_compatibility,
)
from experiments.evo.worlds import (
    WORLD_REGISTRY,
    get_world,
    list_worlds,
    pond_homeostat,
    pond_v3,
    pond_v5,
    pulse_worlds,
)


# ---------------------------------------------------------------------------
# 1. Three-Layer Registry Completeness (13 Brains, 15 Worlds, 8 Ops)
# ---------------------------------------------------------------------------


def test_three_layer_registries_completeness() -> None:
    expected_brains = (
        "celltype_v0",
        "celltype_v1",
        "celltype_v2",
        "celltype_v3",
        "celltype_v4",
        "celltype_v5",
        "celltype_v6",
        "celltype_v61",
        "mac_ns_v10a",
        "mac_ns_v8",
        "laminar_fluid_18d",
        "readout_free",
        "minimal_compact",
    )
    brain_ids = list_brain_ids()
    assert len(brain_ids) == 13
    assert set(brain_ids) == set(expected_brains)
    assert len(BRAIN_REGISTRY) == 13
    assert len(list_brains()) == 13
    assert len(list_brain_specs()) == 13
    assert all(isinstance(sp, BrainSpec) for sp in list_brain_specs())

    # Alias and filter checks
    assert get_brain("v0").brain_id == "celltype_v0"
    assert get_brain("v51").brain_id == "celltype_v5"
    assert get_brain("celltype_v51_model").brain_id == "celltype_v5"
    assert get_brain("v6").brain_id == "celltype_v6"
    assert get_brain("celltype_v6_model").brain_id == "celltype_v6"
    assert get_brain("v61").brain_id == "celltype_v61"
    assert get_brain("v6.1").brain_id == "celltype_v61"
    assert get_brain("v6_1").brain_id == "celltype_v61"
    assert get_brain("celltype_v61_model").brain_id == "celltype_v61"
    assert len(list_brains(world_kind="pond")) == 5
    assert len(list_brains(world_kind="pulse")) == 8
    with pytest.raises(KeyError):
        get_brain("nonexistent_brain_xyz")

    expected_worlds = (
        "pond_v3",
        "pond_v5",
        "pond_homeostat",
        "pond_satiety",
        "pond_v6",
        "pond_v61",
        "ep3_a4",
        "mirror_a",
        "mirror_b",
        "mirror_s",
        "mirror_s_long",
        "mirror_b4",
        "temporal_xor",
        "subspace_drift",
        "compositional_causal",
    )
    all_worlds = list_worlds()
    assert len(all_worlds) == 15
    assert len(WORLD_REGISTRY) == 15
    assert {w.world_id for w in all_worlds} == set(expected_worlds)
    assert all(isinstance(w.spec, WorldSpec) for w in all_worlds)
    assert len(list_worlds(world_kind="pond")) == 6
    assert len(list_worlds(world_kind="pulse")) == 9
    for wid in expected_worlds:
        assert get_world(wid).world_id == wid
    with pytest.raises(KeyError):
        get_world("nonexistent_world_xyz")

    expected_ops = (
        "ga_natural",
        "ga_spatial",
        "ga_spatial_v6",
        "ga_spatial_v61",
        "meta4i_v3",
        "textbook_ga",
        "shade_speciated",
        "es_nes",
    )
    op_ids = list_ops()
    assert len(op_ids) == 8
    assert set(op_ids) == set(expected_ops)
    assert len(OP_REGISTRY) == 8
    assert len(list_op_specs()) == 8
    assert all(isinstance(sp, OpSpec) for sp in list_op_specs())
    assert get_op("shade").op_id == "shade_speciated"
    assert get_op("nes").op_id == "es_nes"
    assert get_op("es").op_id == "es_nes"
    with pytest.raises(KeyError):
        get_op("nonexistent_op_xyz")

    rc = RunConfig(brain_id="celltype_v5", world_id="pond_homeostat", op_id="ga_natural")
    assert rc.brain_id == "celltype_v5" and rc.world_id == "pond_homeostat" and rc.op_id == "ga_natural"
    rc_v52 = RunConfig(brain_id="celltype_v5", world_id="pond_satiety", op_id="ga_spatial")
    assert rc_v52.brain_id == "celltype_v5" and rc_v52.world_id == "pond_satiety" and rc_v52.op_id == "ga_spatial"
    rc_v6 = RunConfig(brain_id="celltype_v6", world_id="pond_v6", op_id="ga_spatial_v6")
    assert rc_v6.brain_id == "celltype_v6" and rc_v6.world_id == "pond_v6" and rc_v6.op_id == "ga_spatial_v6"
    rc_v61 = RunConfig(brain_id="celltype_v61", world_id="pond_v61", op_id="ga_spatial_v61")
    assert rc_v61.brain_id == "celltype_v61" and rc_v61.world_id == "pond_v61" and rc_v61.op_id == "ga_spatial_v61"


# ---------------------------------------------------------------------------
# 2. Compatibility Matrix (validate_compatibility)
# ---------------------------------------------------------------------------


def test_validate_compatibility_positive_and_negative_matrix() -> None:
    positive_cases: list[tuple[str, str, str | None]] = [
        ("celltype_v5", "pond_v5", "fish"),
        ("celltype_v5", "pond_v5", "jelly"),
        ("celltype_v5", "pond_homeostat", "fish"),
        ("celltype_v5", "pond_homeostat", None),
        ("celltype_v5", "pond_satiety", "fish"),
        ("celltype_v5", "pond_satiety", None),
        ("celltype_v6", "pond_v6", "fish"),
        ("celltype_v6", "pond_v6", None),
        ("celltype_v61", "pond_v61", "fish"),
        ("celltype_v61", "pond_v61", None),
        ("celltype_v3", "pond_v3", "fish"),
        ("celltype_v3", "pond_v3", "jelly"),
        ("celltype_v4", "pond_v3", "fish"),
        ("celltype_v4", "pond_v3", "jelly"),
        ("celltype_v0", "ep3_a4", "discrete"),
        ("celltype_v1", "ep3_a4", None),
        ("celltype_v2", "ep3_a4", "discrete"),
        ("mac_ns_v10a", "ep3_a4", "discrete"),
        ("mac_ns_v8", "mirror_s_long", "discrete"),
        ("laminar_fluid_18d", "mirror_b4", "discrete"),
        ("readout_free", "mirror_s", "discrete"),
        ("minimal_compact", "compositional_causal", "discrete"),
    ]
    for bid, wid, body in positive_cases:
        b_entry = get_brain(bid)
        w_entry = get_world(wid)
        validate_compatibility(b_entry.spec, w_entry.spec, body=body)
        b_entry.validate_world(w_entry.spec, body=body)

    # (celltype_v5, pond_v3): port 20 vs 16 & external r_env mismatch
    with pytest.raises(ValueError) as exc_v5_p3:
        validate_compatibility(get_brain("celltype_v5").spec, get_world("pond_v3").spec)
    msg_v5_p3 = str(exc_v5_p3.value)
    assert "port count mismatch" in msg_v5_p3
    assert "20" in msg_v5_p3 and "16" in msg_v5_p3
    assert "external reward channel mismatch" in msg_v5_p3

    # (celltype_v5, pond_homeostat/pond_satiety, body="jelly"): fish-only worlds reject jelly
    with pytest.raises(ValueError) as exc_jelly:
        validate_compatibility(get_brain("celltype_v5").spec, get_world("pond_homeostat").spec, body="jelly")
    assert "jelly" in str(exc_jelly.value)
    with pytest.raises(ValueError) as exc_jelly_v52:
        validate_compatibility(get_brain("celltype_v5").spec, get_world("pond_satiety").spec, body="jelly")
    assert "jelly" in str(exc_jelly_v52.value)

    # (celltype_v0, pond_v5): pulse vs pond, 16 vs 20 ports, external r_env mismatch
    with pytest.raises(ValueError) as exc_v0_p5:
        validate_compatibility(get_brain("celltype_v0").spec, get_world("pond_v5").spec)
    msg_v0_p5 = str(exc_v0_p5.value)
    assert "world_kind mismatch" in msg_v0_p5
    assert "pulse" in msg_v0_p5 and "pond" in msg_v0_p5

    # Additional incompatible cross-checks
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("celltype_v3").spec, get_world("pond_v5").spec)
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("laminar_fluid_18d").spec, get_world("subspace_drift").spec)
    with pytest.raises(ValueError) as exc_v6_jelly:
        validate_compatibility(get_brain("celltype_v6").spec, get_world("pond_v6").spec, body="jelly")
    assert "jelly" in str(exc_v6_jelly.value)
    with pytest.raises(ValueError) as exc_v61_jelly:
        validate_compatibility(get_brain("celltype_v61").spec, get_world("pond_v61").spec, body="jelly")
    assert "jelly" in str(exc_v61_jelly.value)
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("celltype_v6").spec, get_world("pond_satiety").spec)
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("celltype_v61").spec, get_world("pond_satiety").spec)
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("celltype_v61").spec, get_world("ep3_a4").spec)
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("celltype_v5").spec, get_world("pond_v6").spec, body="fish")
    with pytest.raises(ValueError):
        validate_compatibility(get_brain("celltype_v5").spec, get_world("pond_v61").spec, body="fish")


# ---------------------------------------------------------------------------
# 3. Five Black-Box Optimization Operators & ga_natural Invariants
# ---------------------------------------------------------------------------


def test_all_5_ops_converge_via_run_op_on_synthetic_sphere(tmp_path: Path) -> None:
    dim = 8
    low = torch.full((dim,), -2.0, dtype=torch.float32)
    high = torch.full((dim,), 2.0, dtype=torch.float32)
    target = torch.linspace(-0.8, 0.8, dim, dtype=torch.float32)

    def _sphere_neg_sq(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        _ = gen_idx
        return -((cand_x - target[None, :]) ** 2).sum(dim=-1)

    def _canon_sort_first2(g: torch.Tensor) -> torch.Tensor:
        if g.ndim == 1:
            out = g.clone()
            if out[0] > out[1]:
                out[0], out[1] = out[1].clone(), out[0].clone()
            return out
        out = g.clone()
        swap = out[:, 0] > out[:, 1]
        a = out[:, 0].clone()
        b = out[:, 1].clone()
        out[:, 0] = torch.where(swap, b, a)
        out[:, 1] = torch.where(swap, a, b)
        return out

    init_sc = float(_sphere_neg_sq(torch.zeros((1, dim), dtype=torch.float32), 0).item())
    legacy_5_ops = ("ga_natural", "meta4i_v3", "textbook_ga", "shade_speciated", "es_nes")
    assert set(list_ops()) == set(legacy_5_ops) | {"ga_spatial", "ga_spatial_v6", "ga_spatial_v61"}

    # Preserve strict n_gens=25 threshold (> -0.60) for the original 5 operators
    for oid in legacy_5_ops:
        hooks: list[int] = []
        ckpt_p = tmp_path / f"{oid}_ckpt.pt"
        res = run_op(
            oid,
            init_low=low,
            init_high=high,
            eval_batch_fn=_sphere_neg_sq,
            n_pop=24,
            n_gens=25,
            train_seed=7,
            canonicalize_fn=_canon_sort_first2,
            state_out=ckpt_p,
            checkpoint_gens=(10, 25),
            checkpoint_hook=lambda g, _x, _m, _h=hooks: _h.append(int(g)),
        )
        assert isinstance(res, OpResult)
        assert res.op_id == oid
        assert res.best_genome.shape == (dim,) and res.best_genome.device.type == "cpu"
        assert res.best_genome.dtype == torch.float32
        assert bool(torch.isfinite(res.best_genome).all().item())
        assert res.final_pop.ndim == 2 and res.final_pop.shape[1] == dim
        assert res.final_scores.shape == (res.final_pop.shape[0],)
        assert res.best_score > init_sc
        assert res.best_score > -0.60, f"{oid} failed to converge: best_score={res.best_score}"
        assert sorted(hooks) == [10, 25]
        assert ckpt_p.is_file()
        json.dumps(res.tlog)
        json.dumps(res.op_meta)

    # ga_spatial uses 412D-calibrated lambda_mut=0.025 (~75% K=0 at 8D) + 0.25*IQR margin -> verify at n_gens=50
    hooks_sp: list[int] = []
    ckpt_sp = tmp_path / "ga_spatial_ckpt.pt"
    res_sp = run_op(
        "ga_spatial",
        init_low=low,
        init_high=high,
        eval_batch_fn=_sphere_neg_sq,
        n_pop=24,
        n_gens=50,
        train_seed=7,
        canonicalize_fn=_canon_sort_first2,
        state_out=ckpt_sp,
        checkpoint_gens=(10, 50),
        checkpoint_hook=lambda g, _x, _m, _h=hooks_sp: _h.append(int(g)),
    )
    assert isinstance(res_sp, OpResult)
    assert res_sp.op_id == "ga_spatial"
    assert res_sp.best_genome.shape == (dim,) and res_sp.best_genome.device.type == "cpu"
    assert res_sp.best_genome.dtype == torch.float32
    assert bool(torch.isfinite(res_sp.best_genome).all().item())
    assert res_sp.final_pop.shape == (24, dim)
    assert res_sp.final_scores.shape == (24,)
    assert res_sp.best_score > init_sc
    assert res_sp.best_score > -0.60, f"ga_spatial failed to converge at n_gens=50: best_score={res_sp.best_score}"
    assert sorted(hooks_sp) == [10, 50]
    assert ckpt_sp.is_file()
    json.dumps(res_sp.tlog)
    json.dumps(res_sp.op_meta)

    # ga_spatial_v6 uses dimensionless [-1, 1]^dim domain (no init_low/init_high, canonicalize_fn ignored)
    hooks_v6: list[int] = []
    ckpt_v6 = tmp_path / "ga_spatial_v6_ckpt.pt"
    res_v6 = run_op(
        "ga_spatial_v6",
        dim=dim,
        eval_batch_fn=_sphere_neg_sq,
        n_pop=24,
        n_gens=25,
        train_seed=7,
        state_out=ckpt_v6,
        checkpoint_gens=(10, 25),
        checkpoint_hook=lambda g, _x, _m, _h=hooks_v6: _h.append(int(g)),
    )
    assert isinstance(res_v6, OpResult)
    assert res_v6.op_id == "ga_spatial_v6"
    assert res_v6.best_genome.shape == (dim,) and res_v6.best_genome.device.type == "cpu"
    assert res_v6.best_genome.dtype == torch.float32
    assert bool(torch.isfinite(res_v6.best_genome).all().item())
    assert res_v6.final_pop.shape == (24, dim)
    assert bool(torch.isfinite(res_v6.final_pop).all().item())
    assert res_v6.final_scores.shape == (24,)
    assert res_v6.best_score > init_sc
    assert res_v6.best_score > -0.60, f"ga_spatial_v6 failed to converge at n_gens=25: best_score={res_v6.best_score}"
    assert sorted(hooks_v6) == [10, 25]
    assert ckpt_v6.is_file()
    json.dumps(res_v6.tlog)
    json.dumps(res_v6.op_meta)

    # ga_spatial_v61 uses dimensionless [-1, 1]^dim domain, no-exempt Weibull, CRN majority, binomial p_mut
    hooks_v61: list[int] = []
    ckpt_v61 = tmp_path / "ga_spatial_v61_ckpt.pt"
    res_v61 = run_op(
        "ga_spatial_v61",
        dim=dim,
        eval_batch_fn=_sphere_neg_sq,
        n_pop=24,
        n_gens=25,
        train_seed=7,
        state_out=ckpt_v61,
        checkpoint_gens=(10, 25),
        checkpoint_hook=lambda g, _x, _m, _h=hooks_v61: _h.append(int(g)),
    )
    assert isinstance(res_v61, OpResult)
    assert res_v61.op_id == "ga_spatial_v61"
    assert res_v61.best_genome.shape == (dim,) and res_v61.best_genome.device.type == "cpu"
    assert res_v61.best_genome.dtype == torch.float32
    assert bool(torch.isfinite(res_v61.best_genome).all().item())
    assert res_v61.final_pop.shape == (24, dim)
    assert bool(torch.isfinite(res_v61.final_pop).all().item())
    assert res_v61.final_scores.shape == (24,)
    assert res_v61.best_score > init_sc
    assert res_v61.best_score > -0.60, f"ga_spatial_v61 failed to converge at n_gens=25: best_score={res_v61.best_score}"
    assert res_v61.op_meta["local_champ_exempt"] is False
    assert sorted(hooks_v61) == [10, 25]
    assert ckpt_v61.is_file()
    json.dumps(res_v61.tlog)
    json.dumps(res_v61.op_meta)


def test_ga_natural_wave0_golden_and_exact_run_op_resume(tmp_path: Path) -> None:
    # Wave-0 golden benchmark: dim=16, n_pop=16, n_gens=3, train_seed=42, [-2, 2], -sum(x^2)
    dim_w0 = 16
    low_w0 = torch.full((dim_w0,), -2.0, dtype=torch.float32)
    high_w0 = torch.full((dim_w0,), 2.0, dtype=torch.float32)

    def _sphere_w0(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        _ = gen_idx
        return -(cand_x ** 2).sum(dim=-1)

    res_w0 = run_op(
        "ga_natural",
        init_low=low_w0,
        init_high=high_w0,
        eval_batch_fn=_sphere_w0,
        n_pop=16,
        n_gens=3,
        train_seed=42,
    )
    assert math.isclose(res_w0.best_score, -9.47881031036377, abs_tol=1e-5)

    # Bit-exact resume through unified run_op("ga_natural", ...)
    target = torch.linspace(-0.7, 0.7, dim_w0, dtype=torch.float32)
    ckpt = tmp_path / "ga_nat_resume.pt"

    def _sphere_t(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        _ = gen_idx
        return 1.0 / (1.0 + torch.norm(cand_x - target[None, :], dim=1))

    res_straight = run_op(
        "ga_natural",
        init_low=low_w0,
        init_high=high_w0,
        eval_batch_fn=_sphere_t,
        n_pop=24,
        n_gens=8,
        train_seed=11,
        log_every=2,
    )
    run_op(
        "ga_natural",
        init_low=low_w0,
        init_high=high_w0,
        eval_batch_fn=_sphere_t,
        n_pop=24,
        n_gens=4,
        train_seed=11,
        log_every=2,
        state_out=ckpt,
    )
    assert ckpt.is_file()
    res_resumed = run_op(
        "ga_natural",
        init_low=low_w0,
        init_high=high_w0,
        eval_batch_fn=_sphere_t,
        n_pop=24,
        n_gens=8,
        train_seed=11,
        log_every=2,
        state_out=ckpt,
        resume_from=ckpt,
    )
    assert torch.equal(res_straight.best_genome, res_resumed.best_genome)
    assert torch.equal(res_straight.final_pop, res_resumed.final_pop)
    assert res_straight.tlog["dyn_dev_trace"] == res_resumed.tlog["dyn_dev_trace"]


def test_ga_natural_constants_torus_and_operators() -> None:
    assert ga_natural.V51_GA_VERSION == "ga_natural"
    assert ga_natural.V51_META_NAMES == ("l_geo", "l_gen", "p_mut", "sigma_mut", "nu_tail")
    assert ga_natural.V51_DEFAULT_GRID_SHAPE == (8, 24)
    assert math.isclose(ga_natural.V51_DEFAULT_TAU_LIFE, 25.0, abs_tol=1e-7)
    assert math.isclose(ga_natural.V51_DEFAULT_CROSS_MEAN, 3.0, abs_tol=1e-7)
    assert math.isclose(ga_natural.V51_DEFAULT_META_TAU, 0.15, abs_tol=1e-7)
    assert math.isclose(ga_natural.V51_DEFAULT_BETA_FIT, 2.5, abs_tol=1e-7)
    assert math.isclose(ga_natural.V51_DEFAULT_NEIGHBOR_REPL_R, 1.5, abs_tol=1e-7)

    assert ga_natural.resolve_torus_grid(192) == (8, 24)
    assert ga_natural.resolve_torus_grid(48) == (4, 12)
    assert ga_natural.resolve_torus_grid(24) == (3, 8)
    assert ga_natural.resolve_torus_grid(12) == (2, 6)
    assert ga_natural.resolve_torus_grid(1) == (1, 1)
    for bad_n in (0, -4):
        with pytest.raises(ValueError):
            ga_natural.resolve_torus_grid(bad_n)

    log_lo, log_hi, init_lo, init_hi = ga_natural.compute_meta_bounds(412, (8, 24))
    assert torch.all(log_lo <= init_lo) and torch.all(init_lo <= init_hi) and torch.all(init_hi <= log_hi)
    assert torch.allclose(torch.exp(log_lo), torch.tensor([0.8, 0.04, 1.0 / 412.0, 0.02, 1.5]), rtol=1e-5, atol=1e-6)
    assert torch.allclose(torch.exp(log_hi), torch.tensor([3.5, 0.80, 40.0 / 412.0, 2.00, 30.0]), rtol=1e-5, atol=1e-6)

    # Torus periodicity and 9-cell r=1.5 neighborhood
    with pytest.raises(ValueError):
        ga_natural.compute_torus_geo_dist(0, 24)
    d_geo = ga_natural.compute_torus_geo_dist(8, 24)
    assert d_geo.shape == (192, 192) and torch.all(torch.diag(d_geo) == 0.0)
    assert torch.allclose(d_geo, d_geo.T, atol=0.0)
    assert math.isclose(float(d_geo[0, 23].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(d_geo[0, 168].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(d_geo[0, 191].item()), math.sqrt(2.0), abs_tol=1e-6)
    assert math.isclose(float(d_geo[0, 4 * 24 + 12].item()), math.sqrt(160.0), abs_tol=1e-5)
    assert torch.all((d_geo <= (ga_natural.V51_DEFAULT_NEIGHBOR_REPL_R + 1e-6)).sum(dim=1) == 9)

    # Bounded tanh genetic distance immune to 1e6 outlier drift
    rng = torch.Generator(device="cpu").manual_seed(17)
    n, d = 16, 412
    base_scale = torch.ones((d,), dtype=torch.float32)
    pop_clean = 0.05 * torch.randn((n, d), generator=rng)
    pop_clean[8:, :20] += 0.6
    d_clean, s_clean = ga_natural.compute_robust_gen_dist(pop_clean, base_scale)
    assert float(d_clean.min().item()) >= 0.0 and float(d_clean.max().item()) < 1.0
    assert float(s_clean.min().item()) >= 0.05 - 1e-6

    pop_1out = pop_clean.clone()
    pop_1out[0, 411] = 1e6
    pop_1out[1, 411] = -1e6
    d_1out, _ = ga_natural.compute_robust_gen_dist(pop_1out, base_scale)
    assert float((d_1out - d_clean).abs().max().item()) <= (1.0 / float(d)) + 1e-6

    pop_blk = pop_clean.clone()
    pop_blk[0, 307:412] = 1e6
    pop_blk[1, 307:412] = -1e6
    d_blk, _ = ga_natural.compute_robust_gen_dist(pop_blk, base_scale)
    assert float(d_blk.max().item()) < 1.0
    assert float((d_blk - d_clean).abs().max().item()) <= (105.0 / float(d)) + 1e-6
    assert float(d_blk[2:8, 8:16].mean().item()) > float(d_blk[2:8, 2:8].mean().item()) + 0.02

    d_const, s_const = ga_natural.compute_robust_gen_dist(torch.zeros((8, 10)), torch.full((10,), 4.0))
    assert torch.all(d_const == 0.0) and torch.allclose(s_const, torch.full((10,), 0.20), atol=1e-6)

    # Mating probabilities: affine invariance, zero selfing, bilateral compatibility, fallbacks
    d_geo6 = ga_natural.compute_torus_geo_dist(2, 3)
    pop_x6 = torch.randn((6, 24), generator=rng)
    d_gen6, _ = ga_natural.compute_robust_gen_dist(pop_x6, torch.ones(24))
    scores = torch.tensor([0.8, 0.5, 0.2, 0.1, -0.1, 0.3], dtype=torch.float32)
    meta_t = torch.tensor(
        [
            [1.2, 0.30, 0.01, 0.2, 4.0],
            [1.2, 0.30, 0.01, 0.2, 4.0],
            [1.5, 0.35, 0.01, 0.2, 4.0],
            [1.0, 0.25, 0.01, 0.2, 4.0],
            [1.2, 0.30, 0.01, 0.2, 4.0],
            [1.2, 0.30, 0.01, 0.2, 4.0],
        ],
        dtype=torch.float32,
    )
    p1 = ga_natural.compute_mating_probs(scores, d_geo6, d_gen6, meta_t, beta_fit=2.5)
    p2 = ga_natural.compute_mating_probs(1000.0 * scores + 500.0, d_geo6, d_gen6, meta_t, beta_fit=2.5)
    assert torch.all(torch.diag(p1) == 0.0) and torch.allclose(p1.sum(dim=1), torch.ones(6), atol=1e-6)
    assert float((p1 - p2).abs().max().item()) < 1e-6

    uni_geo = torch.ones((4, 4), dtype=torch.float32) - torch.eye(4, dtype=torch.float32)
    uni_gen = 0.4 * (torch.ones((4, 4), dtype=torch.float32) - torch.eye(4, dtype=torch.float32))
    eq_sc = torch.ones((4,), dtype=torch.float32)
    meta_bi = torch.tensor(
        [
            [2.0, 0.80, 0.01, 0.1, 4.0],
            [2.0, 0.80, 0.01, 0.1, 4.0],
            [2.0, 0.05, 0.01, 0.1, 4.0],
            [2.0, 0.80, 0.01, 0.1, 4.0],
        ],
        dtype=torch.float32,
    )
    p_bi = ga_natural.compute_mating_probs(eq_sc, uni_geo, uni_gen, meta_bi, beta_fit=2.5)
    assert float(p_bi[0, 1].item()) > 10.0 * float(p_bi[0, 2].item())
    p_one = ga_natural.compute_mating_probs(torch.tensor([0.5, -1e6, float("nan"), float("inf")]), uni_geo, uni_gen, meta_bi)
    assert torch.allclose(p_one[1:, 0], torch.ones(3), atol=1e-6)
    p_none = ga_natural.compute_mating_probs(torch.full((4,), -1e6), uni_geo, uni_gen, meta_bi)
    assert torch.allclose(p_none, (1.0 - torch.eye(4)) / 3.0, atol=1e-6)

    # Pure ZERO-BLX homologous segment crossover
    rng_cx = torch.Generator(device="cpu").manual_seed(31415)
    pa = torch.arange(412, dtype=torch.float32) + 100.0
    pb = -(torch.arange(412, dtype=torch.float32) + 100.0)
    sw_tot = 0
    for _ in range(80):
        ch = ga_natural.homologous_segment_crossover(pa, pb, cross_mean=3.0, rng=rng_cx)
        assert torch.all((ch == pa) | (ch == pb)) and torch.all(~((ch == pa) & (ch == pb)))
        sw_tot += int(((ch == pb)[1:] != (ch == pb)[:-1]).sum().item())
    assert 1.5 <= float(sw_tot) / 80.0 <= 4.5
    assert ga_natural.homologous_segment_crossover(torch.empty(0), torch.empty(0), rng=rng_cx).numel() == 0

    # Meta-gene reflection + inheritance
    lo_r = torch.tensor([0.0, -1.0, 2.0], dtype=torch.float32)
    hi_r = torch.tensor([2.0, 1.0, 2.0], dtype=torch.float32)
    assert torch.allclose(ga_natural.reflect_log_bounds(torch.tensor([2.3, -1.4, -3.0]), lo_r, hi_r), torch.tensor([1.7, -0.6, 2.0]), atol=1e-6)
    assert torch.allclose(ga_natural.inherit_meta_genes(init_lo, init_hi, log_lo, log_hi, meta_tau=0.0), 0.5 * (init_lo + init_hi), atol=1e-6)

    # Student-t mutation + Weibull senescence
    x0 = torch.full((412,), 75.0, dtype=torch.float32)
    loc_sc = torch.linspace(0.5, 2.0, 412)
    assert torch.equal(ga_natural.mutate_student_t(x0, loc_sc, 0.0, 0.5, 3.0, np.random.default_rng(1), torch.Generator().manual_seed(1)), x0)
    m_all = ga_natural.mutate_student_t(x0, loc_sc, 1.0, 0.25, 1.5, np.random.default_rng(1), torch.Generator().manual_seed(1))
    assert float(((m_all - x0).abs() / (0.25 * loc_sc)).max().item()) <= 20.0 + 1e-4
    assert float(m_all.min().item()) > 50.0
    big_x, big_sc = torch.zeros((8000,)), torch.ones((8000,))
    d_heavy = ga_natural.mutate_student_t(big_x, big_sc, 1.0, 1.0, 1.5, np.random.default_rng(7), torch.Generator().manual_seed(7))
    d_gauss = ga_natural.mutate_student_t(big_x, big_sc, 1.0, 1.0, 30.0, np.random.default_rng(7), torch.Generator().manual_seed(7))
    assert float(d_heavy.abs().quantile(0.99).item()) > float(d_gauss.abs().quantile(0.99).item())
    assert ga_natural.senescence_mortality_prob(0, tau_life=25.0) == 0.0
    assert math.isclose(float(ga_natural.senescence_mortality_prob(25.0, tau_life=25.0)), 1.0 - math.exp(-1.0), abs_tol=1e-7)


def test_ga_natural_colonization_passive_observer_and_resume(tmp_path: Path) -> None:
    n_dim = 16
    low = torch.full((n_dim,), -1.5)
    high = torch.full((n_dim,), 1.5)
    target = torch.linspace(-0.8, 0.8, n_dim)

    def _dyn_seeds(ts: int, gen_i: int, nd: int) -> list[int]:
        return [1000 + ts * 50 + gen_i * 7 + k for k in range(nd)]

    def _sphere_eval(cand_x: torch.Tensor, pond_dev: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        _ = (pond_dev, b_seeds, gen_idx)
        return 1.0 / (1.0 + torch.norm(cand_x - target[None, :], dim=1))

    def _passive_obs(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        return {"obs_norm": round(float(rep_x.norm().item()), 4), "pop_n": int(pop_stack.shape[0])}, "obs"

    with pytest.raises(ValueError):
        ga_natural.run_ga_natural(
            arm_tag="bad_grid",
            train_seed=0,
            evo_gens=1,
            n_pop=16,
            grid_shape=(3, 5),
            init_low=low,
            init_high=high,
            val_dev_seeds=[10000],
            dynamic_dev_seeds_fn=_dyn_seeds,
            eval_batch_fn=_sphere_eval,
        )

    # Passive observer non-interference
    sel_no_obs, tlog_no_obs = ga_natural.run_ga_natural(
        arm_tag="obs_test",
        train_seed=0,
        evo_gens=5,
        n_pop=24,
        n_dev=2,
        total_ticks=120,
        init_low=low,
        init_high=high,
        log_every=1,
        val_dev_seeds=[10000, 10001],
        dynamic_dev_seeds_fn=_dyn_seeds,
        eval_batch_fn=_sphere_eval,
        decode_summary_fn=None,
    )
    sel_with_obs, tlog_with_obs = ga_natural.run_ga_natural(
        arm_tag="obs_test",
        train_seed=0,
        evo_gens=5,
        n_pop=24,
        n_dev=2,
        total_ticks=120,
        init_low=low,
        init_high=high,
        log_every=1,
        val_dev_seeds=[10000, 10001],
        dynamic_dev_seeds_fn=_dyn_seeds,
        eval_batch_fn=_sphere_eval,
        decode_summary_fn=_passive_obs,
    )
    assert torch.equal(sel_no_obs, sel_with_obs)
    assert tlog_no_obs["dyn_dev_trace"] == tlog_with_obs["dyn_dev_trace"]
    assert "obs_norm" in tlog_with_obs["gen_log"][-1] and "obs_norm" not in tlog_no_obs["gen_log"][-1]

    # Forced Weibull tau_life=0.1 senescence + local neighbor (d_geo <= 1.5) colonization
    state_col = tmp_path / "col_state.pt"

    def _col_eval(cand_x: torch.Tensor, pond_dev: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        _ = (pond_dev, b_seeds)
        n_c = int(cand_x.shape[0])
        if gen_idx != 1:
            return torch.ones((n_c,), dtype=torch.float32)
        half = n_c // 2
        sc = torch.empty((n_c,), dtype=torch.float32)
        sc[:half] = 1.0
        sc[half:] = 0.20
        sc[half + 1] = 0.80  # Neighbor of slot 0 on 2x6 torus
        sc[half + 9] = 0.99  # Far from slot 0 (d_geo(0,9) = sqrt(10) > 1.5)
        return sc

    _, tlog_col = ga_natural.run_ga_natural(
        arm_tag="col_test",
        train_seed=1,
        evo_gens=1,
        n_pop=12,
        n_dev=1,
        total_ticks=10,
        tau_life=0.1,
        neighbor_repl_r=1.5,
        init_low=low,
        init_high=high,
        state_out=state_col,
        log_every=1,
        val_dev_seeds=[10000],
        dynamic_dev_seeds_fn=_dyn_seeds,
        eval_batch_fn=_col_eval,
    )
    assert tlog_col["gen_log"][0]["mortality_cnt"] == 12
    assert tlog_col["gen_log"][0]["mean_age"] == 0.0
    saved_col = torch.load(state_col, map_location="cpu", weights_only=False)
    assert math.isclose(float(saved_col["pop_last"][0]), 0.80, abs_tol=1e-6)
    assert math.isclose(float(saved_col["pop_last"][9]), 0.99, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. Worlds Tests: pond_v3, pond_v5, pond_homeostat & 9 pulse_worlds
# ---------------------------------------------------------------------------


def _assert_cuda_world_snippet_contract(
    snippet: dict[str, Any],
    *,
    expected_world_id: str,
    expected_pose_dim: int,
    expected_traj_pack_dim: int,
    expected_n_acc: int,
    required_flags: tuple[str, ...],
) -> None:
    assert snippet["world_id"] == expected_world_id
    assert int(snippet["pose_dim"]) == expected_pose_dim
    assert int(snippet["traj_pack_dim"]) == expected_traj_pack_dim
    assert len(snippet["acc_keys"]) == expected_n_acc
    ab_flags = snippet["ablate_flags"]
    for rk in required_flags:
        assert rk in ab_flags and isinstance(ab_flags[rk], int)

    defs = snippet["defines_cu"]
    assert "#pragma" not in defs
    for macro in (
        "EVO_WORLD_RO_PARAMS_DECL",
        "EVO_WORLD_OUT_PARAMS_DECL",
        "EVO_WORLD_KERNEL_PARAMS_DECL",
        "EVO_WORLD_KERNEL_ARGS_PASS",
    ):
        assert macro in defs

    helpers = snippet["helpers_cu"]
    assert "struct PondSmem" in helpers
    for fn_name in (
        "evo_world_init_smem",
        "evo_world_zero_h_at_start",
        "evo_world_zero_h_at_tick",
        "evo_world_write_obs_warp",
        "evo_world_step_stage1_warp",
        "evo_world_step_stage2_warp",
        "evo_world_flush_smem",
    ):
        assert fn_name in helpers


def test_pond_v3_fp32_baselines_and_no_snippet() -> None:
    w3 = get_world("pond_v3")
    with pytest.raises(NotImplementedError):
        w3.get_cuda_world_snippet()

    pb = pond_v3.build_v3_pond_batch([5201, 5202], body_mode="fish", total_ticks=20, device="cpu")
    pw = pond_v3.PondWorld(pb)
    obs0 = pw.obs()
    assert obs0.shape == (2, 16) and bool(torch.isfinite(obs0).all().item())
    r0, info0 = pw.step(torch.zeros((2, 4), dtype=torch.float32))
    assert r0.shape == (2,) and {"r_field", "e_eff", "s_val", "u_season", "v_fog"} <= set(info0.keys())
    summ0 = pw.summary()
    assert "j_life" in summ0 and summ0["j_life"].shape == (2,)

    rep = pond_v3.verify_v3_pond_baselines(device="cpu")
    assert rep["passed"] is True


def test_pond_v5_fp32_baselines_and_cuda_snippet() -> None:
    w5 = get_world("pond_v5")
    snip = w5.get_cuda_world_snippet(body_mode="fish", act_mode="postanh", no_abl=False)
    _assert_cuda_world_snippet_contract(
        snip,
        expected_world_id="pond_v5",
        expected_pose_dim=8,
        expected_traj_pack_dim=28,
        expected_n_acc=21,
        required_flags=(
            "no_plast",
            "freeze_mid_plast",
            "omit_sens",
            "omit_ctx",
            "no_rewire",
            "ablate_inhib",
            "omit_intero",
            "zero_glob",
            "zero_semi",
            "no_fog",
            "zero_h_fog",
        ),
    )

    pb = pond_v5.build_v5_pond_batch([5201, 5202], body_mode="fish", total_ticks=16, device="cpu")
    b_sz = pb.batch_size
    pose_t = torch.zeros((b_sz, 8), dtype=torch.float32)
    blobs_t = torch.zeros((b_sz, 18), dtype=torch.float32)
    i32_t = torch.zeros((b_sz, 2), dtype=torch.int32)
    acc_t = torch.zeros((b_sz, 21), dtype=torch.float32)
    packed = snip["pack_cuda_args"](pb, pose_t, blobs_t, i32_t, acc_t)
    assert len(packed) == 14
    with pytest.raises(AssertionError):
        snip["pack_cuda_args"](pb, torch.zeros((b_sz, 7), dtype=torch.float32), blobs_t, i32_t, acc_t)

    # Fish mouth safety & raw Zone 4 (zero r_env leak)
    assert (pond_v5.V5_INIT_R_MIN - pond_v5.V5_R_MOUTH_FISH) > pond_v5.V5_R_EAT
    pb_z4 = pond_v5.build_v5_pond_batch([5201], body_mode="fish", total_ticks=16, polarities=[1.0], device="cpu")
    th0 = float(pb_z4.init_theta[0].item())
    pb_z4.init_cx[0, 0] = float(0.14 * math.cos(th0))
    pb_z4.init_cy[0, 0] = float(0.14 * math.sin(th0))
    pw = pond_v5.PondWorldV5(pb_z4)
    assert float(pw.obs()[0, 16:20].abs().max().item()) == 0.0
    r0, info0 = pw.step(torch.zeros((1, 4), dtype=torch.float32))
    gf, gp = float(info0["g_food"][0].item()), float(info0["g_poison"][0].item())
    assert gf > 0.0 and float(r0[0].item()) == pytest.approx(gf - gp, abs=1e-6)
    assert float((pw.obs()[0, 16:20] - torch.tensor([gf, gf, gp, gp])).abs().max().item()) < 1e-6

    rep = pond_v5.verify_v5_pond_baselines(device="cpu")
    assert rep["passed"] is True


def test_pond_homeostat_fp32_baselines_and_cuda_snippet() -> None:
    wh = get_world("pond_homeostat")
    with pytest.raises(ValueError):
        wh.get_cuda_world_snippet(body_mode="jelly", act_mode="postanh", no_abl=False)

    snip = wh.get_cuda_world_snippet(body_mode="fish", act_mode="lif", no_abl=False)
    _assert_cuda_world_snippet_contract(
        snip,
        expected_world_id="pond_homeostat",
        expected_pose_dim=6,
        expected_traj_pack_dim=30,
        expected_n_acc=26,
        required_flags=(
            "no_plast",
            "freeze_mid_plast",
            "omit_sens",
            "omit_ctx",
            "no_rewire",
            "ablate_inhib",
            "omit_intero",
            "zero_glob",
            "zero_semi",
            "zero_h_mid",
            "omit_body",
        ),
    )

    pb = pond_homeostat.build_v51_pond_batch([5201, 5202], total_ticks=16, device="cpu")
    b_sz = pb.batch_size
    pose_t = torch.zeros((b_sz, 6), dtype=torch.float32)
    blobs_t = torch.zeros((b_sz, 18), dtype=torch.float32)
    i32_t = torch.zeros((b_sz, 2), dtype=torch.int32)
    acc_t = torch.zeros((b_sz, 26), dtype=torch.float32)
    packed = snip["pack_cuda_args"](pb, pose_t, blobs_t, i32_t, acc_t)
    assert len(packed) == 8
    with pytest.raises(AssertionError):
        snip["pack_cuda_args"](pb, torch.zeros((b_sz, 8), dtype=torch.float32), blobs_t, i32_t, acc_t)

    # Fog removal + mid-life cosine flip @3600
    assert torch.all(pond_homeostat.v_fog_v51(torch.tensor([0, 120, 3600, 7199])) == 1.0)
    assert pond_homeostat.u_season_v51(3584) == 1.0
    assert math.isclose(pond_homeostat.u_season_v51(3600), 0.0, abs_tol=1e-6)
    assert pond_homeostat.u_season_v51(3615) == -1.0

    # No r_env or e_eff leak into Zone 3/4
    pb_z = pond_homeostat.build_v51_pond_batch([7001], total_ticks=16, device="cpu")
    th0 = float(pb_z.init_theta[0].item())
    pb_z.init_cx[0, 0] = float(pond_homeostat.V51_R_MOUTH_FISH * math.cos(th0))
    pb_z.init_cy[0, 0] = float(pond_homeostat.V51_R_MOUTH_FISH * math.sin(th0))
    w0 = pond_homeostat.PondWorldV51(pb_z)
    w1 = pond_homeostat.PondWorldV51(pb_z.clone())
    assert torch.allclose(w0.obs()[:, 12:16], torch.tensor([[0.65, 0.65, 0.25, 0.25]]), atol=1e-6)
    r0, _ = w0.step(torch.tensor([[0.0, 0.0, 0.0, 0.0]]))
    r1, _ = w1.step(torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    assert math.isclose(float((r0 - r1).item()), 2.0 * pond_homeostat.V51_C_EFFORT, abs_tol=1e-7)
    assert torch.allclose(w0.obs()[:, 16:20], w1.obs()[:, 16:20], atol=0.0)
    assert torch.all(w0.obs(omit_body=True)[:, 12:20] == 0.0)

    rep = pond_homeostat.verify_v51_pond_baselines(device="cpu")
    assert rep["passed"] is True
    assert rep["dual_perm_max_diff"] == 0.0
    for case_k in ("postanh_fish", "lif_fish"):
        c = rep["cases"][case_k]
        assert c["oracle_homeostat"] > c["oracle_slow120"] > c["chase_any"] > c["still"] > c["blind_sat"]
        assert c["oracle_homeostat"] > 2.0 * c["chase_any"]


def test_all_9_pulse_worlds_smoke() -> None:
    assert len(pulse_worlds.PULSE_WORLD_IDS) == 9
    for wid in pulse_worlds.PULSE_WORLD_IDS:
        entry = get_world(wid)
        assert entry.spec.world_kind == "pulse"
        assert entry.spec.provides_external_r_env is True
        assert entry.spec.supported_bodies == ("discrete",)

        batch = entry.build_batch([101, 102], split="dev", device="cpu")
        world = entry.world_cls(batch)
        obs0 = world.reset()
        assert obs0.shape == (2, entry.spec.n_sens_ports)
        assert bool(torch.isfinite(obs0).all().item())

        zero_act = torch.zeros((2,), dtype=torch.long)
        for _ in range(3):
            obs_n, r_t, info = world.step(zero_act)
            assert obs_n.shape == (2, entry.spec.n_sens_ports)
            assert r_t.shape == (2,)
            assert bool(torch.isfinite(obs_n).all().item()) and bool(torch.isfinite(r_t).all().item())
            assert isinstance(info, dict)

        res = entry.run_controller(
            [101, 102],
            lambda w, obs_t, t: torch.zeros((obs_t.shape[0],), dtype=torch.long),
            total_ticks=8,
            return_rew_trace=True,
            split="dev",
            device="cpu",
        )
        assert res["rew_trace"].shape == (2, 8)
        assert res["j_life"].shape == (2,) and bool(torch.isfinite(res["j_life"]).all().item())


# ---------------------------------------------------------------------------
# 5. Legacy Fluid 5 Historical Brain Adapters Smoke Tests
# ---------------------------------------------------------------------------


def test_legacy_fluid_5_adapters_init_bounds_decode_smoke() -> None:
    expected_legacy = ("mac_ns_v10a", "mac_ns_v8", "laminar_fluid_18d", "readout_free", "minimal_compact")
    legacy_specs = legacy_fluid.list_legacy_brains()
    assert tuple(sp.brain_id for sp in legacy_specs) == expected_legacy

    for bid in expected_legacy:
        entry_reg = get_brain(bid)
        entry_leg = legacy_fluid.get_legacy_brain(bid)
        assert entry_reg is entry_leg
        arms = entry_leg.list_arms()
        assert len(arms) >= 1

        for arm_name in arms:
            g = entry_leg.init_genome(arm=arm_name)
            lo, hi = entry_leg.make_bounds(arm=arm_name)
            dec = entry_leg.decode_genome(g, arm=arm_name)

            assert g.ndim == 1 and g.device.type == "cpu" and g.dtype == torch.float32
            assert lo.shape == g.shape and hi.shape == g.shape
            assert bool(torch.isfinite(g).all().item())
            assert bool(torch.isfinite(lo).all().item()) and bool(torch.isfinite(hi).all().item())
            assert bool((hi >= lo).all().item())
            assert isinstance(dec, dict) and len(dec) > 0
            for val in dec.values():
                if isinstance(val, torch.Tensor):
                    assert bool(torch.isfinite(val).all().item())

        # Extra canonicalize & zero-degen check on mac_ns_v10a
        if bid == "mac_ns_v10a":
            assert entry_leg.canonicalize_fn is not None and entry_leg.make_zero_degenerate_genome is not None
            g_raw = entry_leg.init_genome()
            g_can = entry_leg.canonicalize_fn(g_raw)
            assert torch.equal(g_can, entry_leg.canonicalize_fn(g_can))
            g_deg = entry_leg.make_zero_degenerate_genome()
            assert g_deg.shape == (entry_leg.genome_dim,)


# ---------------------------------------------------------------------------
# 6. Regression Tests: [P0-A1], [P1-A2], [P2-A8] Ops Resume, World Eval & NaN Safety
# ---------------------------------------------------------------------------


def test_call_world_eval_batch_dispatch_and_nan_sanitization() -> None:
    from experiments.evo.ops import base as ops_base

    x = torch.zeros((3, 4), dtype=torch.float32)

    def _fn1(cand: torch.Tensor) -> torch.Tensor:
        return torch.tensor([1.0, float("nan"), float("inf")], dtype=torch.float32)

    sc1 = ops_base.call_world_eval_batch(_fn1, x, "s", [10], 2)
    assert sc1.tolist() == pytest.approx([1.0, -1e6, -1e6])

    seen2: list[int] = []

    def _fn2(cand: torch.Tensor, gen_idx: int) -> dict[str, torch.Tensor]:
        seen2.append(int(gen_idx))
        return {"scores": torch.tensor([0.5, -float("inf"), 2.5], dtype=torch.float32)}

    sc2 = ops_base.call_world_eval_batch(_fn2, x, "s", [10], 5, total_ticks_override=99)
    assert seen2 == [5]
    assert sc2.tolist() == pytest.approx([0.5, -1e6, 2.5])

    seen4: list[tuple[Any, list[int], int]] = []

    def _fn4(cand: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> tuple[torch.Tensor, dict]:
        seen4.append((stream, list(b_seeds), int(gen_idx)))
        return torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32), {}

    sc4 = ops_base.call_world_eval_batch(_fn4, x, "st_tag", [6001, 6002], 7)
    assert seen4 == [("st_tag", [6001, 6002], 7)]
    assert sc4.tolist() == pytest.approx([0.1, 0.2, 0.3])

    seen5: list[tuple[Any, list[int], int, int | None]] = []

    def _fn5(
        cand: torch.Tensor,
        stream: Any,
        b_seeds: list[int],
        gen_idx: int,
        total_ticks_override: int | None = None,
    ) -> torch.Tensor:
        seen5.append((stream, list(b_seeds), int(gen_idx), total_ticks_override))
        return torch.tensor([0.4, float("nan"), 0.6], dtype=torch.float32)

    sc5 = ops_base.call_world_eval_batch(_fn5, x, "st5", [7001], 9, total_ticks_override=120)
    assert seen5 == [("st5", [7001], 9, 120)]
    assert sc5.tolist() == pytest.approx([0.4, -1e6, 0.6])


def test_all_5_ops_resume_false_ignores_stale_state_and_edge_resumes(tmp_path: Path) -> None:
    dim = 6
    low = torch.full((dim,), -2.0, dtype=torch.float32)
    high = torch.full((dim,), 2.0, dtype=torch.float32)
    target = torch.linspace(-0.5, 0.5, dim, dtype=torch.float32)

    # [P1-A2] Across all 5 ops, pre-existing state at last_gen == evo_gens is ignored when resume=False
    def _make_obj(seen_list: list[int]):
        def _obj(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
            seen_list.append(int(gen_idx))
            return -((cand_x - target[None, :]) ** 2).sum(dim=-1)

        return _obj

    for oid in list_ops():
        eval_gens: list[int] = []
        _obj = _make_obj(eval_gens)

        ckpt_p = tmp_path / f"{oid}_force_state.pt"
        n_pop_op = 16 if oid == "meta4i_v3" else 12
        run_op(
            oid,
            init_low=low,
            init_high=high,
            eval_batch_fn=_obj,
            n_pop=n_pop_op,
            n_gens=3,
            train_seed=3,
            state_out=ckpt_p,
            resume=False,
        )
        assert ckpt_p.is_file()

        eval_gens.clear()
        res_fresh = run_op(
            oid,
            init_low=low,
            init_high=high,
            eval_batch_fn=_obj,
            n_pop=n_pop_op,
            n_gens=3,
            train_seed=3,
            state_out=ckpt_p,
            resume_from=ckpt_p,
            resume=False,
        )
        assert any(1 <= g <= 3 for g in eval_gens), f"{oid} reloaded stale state with resume=False: eval_gens={eval_gens}"
        assert res_fresh.final_pop.ndim == 2 and res_fresh.final_pop.shape[1] == dim
        assert res_fresh.final_scores.shape == (res_fresh.final_pop.shape[0],)
        if oid != "es_nes":
            assert res_fresh.final_pop.shape == (n_pop_op, dim)
        else:
            assert res_fresh.final_pop.shape[0] >= 3

    # [P2-A8] ga_natural: resume at last_gen == evo_gens preserves prior train_sec & milestones,
    # while mismatching cfg_meta (tau_life / n_dev) triggers fresh start
    gan_ckpt = tmp_path / "gan_edge.pt"
    seen_ms: list[int] = []

    def _sphere_4(cand_x: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        _ = (stream, b_seeds, gen_idx)
        return 1.0 / (1.0 + torch.norm(cand_x - target[None, :], dim=1))

    res1 = run_op(
        "ga_natural",
        init_low=low,
        init_high=high,
        eval_batch_fn=_sphere_4,
        n_pop=12,
        n_gens=2,
        n_dev=2,
        tau_life=25.0,
        train_seed=5,
        log_every=1,
        state_out=gan_ckpt,
        checkpoint_gens=(2,),
        checkpoint_hook=lambda g, _x, _m: seen_ms.append(int(g)),
        resume=False,
    )
    assert seen_ms == [2]
    assert len(res1.tlog["milestones"]) == 1

    # Bump stored elapsed_sec in checkpoint to confirm resume preserves prior time
    st_saved = torch.load(gan_ckpt, map_location="cpu", weights_only=False)
    st_saved["elapsed_sec"] = 42.5
    torch.save(st_saved, gan_ckpt)

    seen_ms.clear()
    res_same = run_op(
        "ga_natural",
        init_low=low,
        init_high=high,
        eval_batch_fn=_sphere_4,
        n_pop=12,
        n_gens=2,
        n_dev=2,
        tau_life=25.0,
        train_seed=5,
        log_every=1,
        state_out=gan_ckpt,
        resume_from=gan_ckpt,
        checkpoint_gens=(2,),
        checkpoint_hook=lambda g, _x, _m: seen_ms.append(int(g)),
        resume=True,
    )
    assert seen_ms == []  # milestone 2 was already saved in checkpoint
    assert float(res_same.tlog["train_sec"]) >= 42.5
    assert len(res_same.tlog["milestones"]) == 1

    # Mismatch in optional cfg_meta (tau_life) rejects resume and re-runs gens 1..2
    seen_ms.clear()
    run_op(
        "ga_natural",
        init_low=low,
        init_high=high,
        eval_batch_fn=_sphere_4,
        n_pop=12,
        n_gens=2,
        n_dev=2,
        tau_life=10.0,
        train_seed=5,
        log_every=1,
        state_out=gan_ckpt,
        resume_from=gan_ckpt,
        checkpoint_gens=(2,),
        checkpoint_hook=lambda g, _x, _m: seen_ms.append(int(g)),
        resume=True,
    )
    assert seen_ms == [2]

    # [P2-A8] meta4i_v3: resume at last_gen == evo_gens keeps [n_pop, dim] final_pop and forwards b_seeds/stream
    m4_ckpt = tmp_path / "m4_edge.pt"
    seen_m4_calls: list[tuple[Any, list[int], int]] = []

    def _m4_eval(cand_x: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        seen_m4_calls.append((stream, list(b_seeds), int(gen_idx)))
        return -((cand_x - target[None, :]) ** 2).sum(dim=-1)

    run_op(
        "meta4i_v3",
        init_low=low,
        init_high=high,
        eval_batch_fn=_m4_eval,
        n_pop=16,
        n_gens=2,
        train_seed=4,
        state_out=m4_ckpt,
        build_stream_fn=lambda g, seeds, sp, el, dev: f"stream_{sp}_{len(seeds)}",
        val_dev_seeds=[101, 102, 103],
        resume=False,
    )
    assert any(g == 2 and bs != [42] for _, bs, g in seen_m4_calls)
    assert any(g == 3 and st == "stream_dev_3" and len(bs) == 8 for st, bs, g in seen_m4_calls)

    seen_m4_calls.clear()
    res_m4_edge = run_op(
        "meta4i_v3",
        init_low=low,
        init_high=high,
        eval_batch_fn=_m4_eval,
        n_pop=16,
        n_gens=2,
        train_seed=4,
        state_out=m4_ckpt,
        resume_from=m4_ckpt,
        build_stream_fn=lambda g, seeds, sp, el, dev: f"stream_{sp}_{len(seeds)}",
        val_dev_seeds=[101, 102, 103],
        resume=True,
    )
    assert res_m4_edge.final_pop.shape == (16, dim)
    assert res_m4_edge.final_scores.shape == (16,)
    assert any(g == 3 and st == "stream_dev_3" and len(bs) == 8 for st, bs, g in seen_m4_calls)


def test_v61_preset_pond_v61_ga_spatial_v61_and_celltype_v61_core_smoke() -> None:
    from experiments.evo import presets
    from experiments.evo.worlds import pond_v61

    p61 = presets.get_preset("v61")
    assert p61.preset_id == "v61"
    assert p61.brain_id == "celltype_v61"
    assert p61.world_id == "pond_v61"
    assert p61.op_id == "ga_spatial_v61"
    assert p61.arms == ("v61_fish_lif_4reg",)
    assert p61.n_pop == 512
    assert p61.evo_gens == 20480
    assert p61.milestone_gens == (640, 1280, 2560, 5120, 10240, 15360, 20480)
    assert presets.parse_v61_arms_spec("all") == ["v61_fish_lif_4reg"]
    assert presets.parse_v61_arm_body("v61_fish_lif_4reg") == "fish"

    w61 = get_world("pond_v61")
    assert w61.spec.n_sens_ports == 17
    assert w61.spec.n_out_ports == 2
    assert w61.spec.supported_bodies == ("fish",)
    with pytest.raises(ValueError):
        w61.get_cuda_world_snippet(body_mode="jelly", act_mode="lif", no_abl=False)

    snip = w61.get_cuda_world_snippet(body_mode="fish", act_mode="lif", no_abl=False)
    _assert_cuda_world_snippet_contract(
        snip,
        expected_world_id="pond_v61",
        expected_pose_dim=6,
        expected_traj_pack_dim=30,
        expected_n_acc=24,
        required_flags=(
            "no_plast",
            "freeze_mid_plast",
            "omit_sens",
            "omit_satiety",
            "zero_h_mid",
            "ablate_inhib",
            "shuf_intero",
            "zero_glob",
            "zero_loc",
            "zero_hidden_regions",
            "omit_shadow",
            "zero_inter_bus",
        ),
    )

    pb = pond_v61.build_v61_pond_batch([5201, 5202], total_ticks=16, device="cpu")
    b_sz = pb.batch_size
    pose_t = torch.zeros((b_sz, 6), dtype=torch.float32)
    blobs_t = torch.zeros((b_sz, 18), dtype=torch.float32)
    i32_t = torch.zeros((b_sz, 4), dtype=torch.int32)
    acc_t = torch.zeros((b_sz, 24), dtype=torch.float32)
    packed = snip["pack_cuda_args"](pb, pose_t, blobs_t, i32_t, acc_t)
    assert len(packed) == 9
    with pytest.raises(AssertionError):
        snip["pack_cuda_args"](pb, torch.zeros((b_sz, 8), dtype=torch.float32), blobs_t, i32_t, acc_t)

    b61 = get_brain("celltype_v61")
    assert b61.spec.genome_dim == 1633
    assert b61.spec.n_sens_ports == 17
    assert b61.spec.n_out_ports == 2
    assert b61.spec.supported_worlds == ("pond_v61",)
    g61 = b61.init_genome(arm="v61_fish_lif_4reg", seed=5)
    lo61, hi61 = b61.make_bounds(arm="v61_fish_lif_4reg")
    assert g61.shape == (1633,) and lo61.shape == (1633,) and hi61.shape == (1633,)
    dec61 = b61.decode_genome(g61)
    assert "port_dyn" in dec61 and len(dec61["regions"]) == 4
    dev61 = b61.develop_batch(g61.unsqueeze(0), birth_seeds=[42], n_mid=384, device="cpu", use_cuda_dev=False)
    assert dev61["n_tis"] == 388

    # CRN [M, 4] contract smoke through run_op("ga_spatial_v61")
    tgt61 = torch.linspace(-0.4, 0.4, 8)
    w_offs = torch.tensor([-0.03, -0.01, 0.01, 0.03], dtype=torch.float32)

    def _crn_eval(cand_x: torch.Tensor, _st: Any, _bs: list[int], _g: int, *, return_per_world: bool = False) -> torch.Tensor:
        base_s = -((cand_x - tgt61[None, :]) ** 2).sum(dim=-1)
        pw = base_s[:, None] + w_offs[None, :]
        return pw if return_per_world else pw.mean(dim=1)

    res_crn = run_op("ga_spatial_v61", dim=8, eval_batch_fn=_crn_eval, n_pop=12, n_dev=4, n_gens=6, train_seed=13)
    assert res_crn.op_meta["used_per_world_crn"] is True
    assert res_crn.op_meta["crn_world_cnt"] == 4


