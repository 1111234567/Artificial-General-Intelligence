"""Comprehensive offline CPU tests for T5 (`t5_pond_satiety`, `t5_spatial_ga`, `t5_chemfield_brain`, `build_t5_workbench`)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_LAB_DIR = Path(__file__).resolve().parents[1]
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import build_t5_workbench as wb_mod  # noqa: E402
import t5_chemfield_brain as brain  # noqa: E402
import t5_pond_satiety as pw  # noqa: E402
import t5_spatial_ga as sga  # noqa: E402


def test_pond_satiety_invariants_and_baselines() -> None:
    # Unimodal f_sat peaks cleanly at s=0.50
    s_grid = torch.linspace(0.0, 1.0, 101)
    vals = pw.f_sat_v52(s_grid, 0.0)
    assert int(torch.argmax(vals).item()) == 50
    assert abs(float(vals[50].item()) - 1.0) < 1e-6

    # u_flip_v52 flips at 1800, 3600, 5400
    assert float(pw.u_flip_v52(100)) == 1.0
    assert abs(float(pw.u_flip_v52(1800))) < 0.1
    assert float(pw.u_flip_v52(2000)) == -1.0
    assert float(pw.u_flip_v52(3800)) == 1.0
    assert float(pw.u_flip_v52(5600)) == -1.0

    # SplitMix32 deterministic
    assert pw.splitmix32_hash_u32(12345, 7) == pw.splitmix32_hash_u32(12345, 7)
    assert pw.splitmix32_hash_u32(12345, 7) != pw.splitmix32_hash_u32(12345, 8)

    # Baselines ordering & bloat honesty
    batch = pw.build_pond_satiety_batch([5201, 5202, 5203, 5204], total_ticks=600)
    r_still = pw.run_pond_reference_controller(batch, "still", actuator="postanh")
    r_chase = pw.run_pond_reference_controller(batch, "chase_food_no_stop", actuator="postanh")
    r_ora = pw.run_pond_reference_controller(batch, "oracle_satiety", actuator="postanh")
    assert float(r_ora["J_life"].mean().item()) > float(r_chase["J_life"].mean().item())
    assert float(r_ora["J_life"].mean().item()) > float(r_still["J_life"].mean().item())
    assert r_chase["bloat_honest_frac"] == 1.0

    # omit_sens strictly 0.0
    r_os = pw.run_pond_reference_controller(batch, "oracle_satiety", actuator="postanh", omit_sens=True)
    assert float(r_os["mean_speed"].abs().max().item()) == 0.0
    assert float(r_os["eff_mean"].abs().max().item()) == 0.0


def test_spatial_ga_primitives_and_resume(tmp_path: Path) -> None:
    assert sga.resolve_spatial_grid(192) == (4, 48)
    mask, lists = sga.build_torus_moore_neighbors(4, 8)
    assert mask.shape == (32, 32)
    assert all(len(nb) == 9 for nb in lists)

    p1 = torch.zeros((4, 20), dtype=torch.float32)
    p2 = torch.ones((4, 20), dtype=torch.float32)
    ch = sga.unified_heavy_tail_crossover(p1, p2, lambda_cx=0.1)
    assert ch.shape == (4, 20) and set(ch.unique().tolist()).issubset({0.0, 1.0})

    mut, cnt = sga.dual_dist_mutate(p1, torch.ones(20), return_counts=True)
    assert mut.shape == (4, 20) and cnt.shape == (4,)

    assert sga.senescence_mortality_prob(0.0) == 0.0
    assert 0.9 < sga.senescence_mortality_prob(30.0) < 1.0

    # Resume round-trip
    lo = torch.full((8,), -1.0)
    hi = torch.full((8,), 1.0)
    ckpt = tmp_path / "ga_state.pt"

    def _eval(pop_x: torch.Tensor, w_seeds: list[int], b_seeds: list[int], g: int) -> torch.Tensor:
        _ = (w_seeds, b_seeds, g)
        return -(pop_x ** 2).sum(dim=1)

    sga.run_t5_spatial_ga(
        arm_tag="t", world_tag="w", evo_gens=2, n_pop=8, n_dev=1, total_ticks=10,
        init_low=lo, init_high=hi, state_out=ckpt, resume=False, log_every=1, eval_batch_fn=_eval,
    )
    assert ckpt.is_file()
    best_g, tlog = sga.run_t5_spatial_ga(
        arm_tag="t", world_tag="w", evo_gens=3, n_pop=8, n_dev=1, total_ticks=10,
        init_low=lo, init_high=hi, state_out=ckpt, resume=True, log_every=1, eval_batch_fn=_eval,
    )
    assert best_g.shape == (8,)
    assert tlog["evo_gens"] == 3


def test_t5_codec_diffusion_conservation_and_smoke() -> None:
    assert sum(s.stop - s.start for s in brain.T5_BLOCKS) == brain.T5_DIM == 227

    # Exact Neumann reflecting diffusion conservation when gamma=1, q=0
    rng = torch.Generator(device="cpu").manual_seed(42)
    c0 = torch.rand((2, 8, 8, 8), generator=rng, dtype=torch.float32)
    s0 = torch.zeros_like(c0)
    gamma = torch.ones((2,), dtype=torch.float32)
    d_coef = torch.tensor([0.08, 0.15], dtype=torch.float32)
    c_diff = brain.step_reaction_diffusion_3d(c_grid=c0, s_grid=s0, gamma=gamma, d_coef=d_coef, n_diff_steps=5)
    assert float((c_diff.sum(dim=(1, 2, 3)) - c0.sum(dim=(1, 2, 3))).abs().max().item()) < 1e-4
    assert float(c_diff.std(dim=(1, 2, 3)).mean().item()) < float(c0.std(dim=(1, 2, 3)).mean().item())

    # global_mean_only produces exact zero spatial variance
    c_gm = brain.step_reaction_diffusion_3d(
        c_grid=c0, s_grid=s0, gamma=gamma, d_coef=d_coef, n_diff_steps=2, global_mean_only=True,
    )
    assert float(c_gm.std(dim=(1, 2, 3)).max().item()) < 1e-6

    # Smoke checks for both LIF & PosTanh (checks 16 LHS Goldilocks, zero-dark, dual_perm===0.0)
    for am in ("lif", "postanh"):
        sm = brain.run_t5_smoke_checks(act_mode=am, n_mid=192, device=torch.device("cpu"))
        assert sm["s_to_m_shortcuts"] == 0
        assert sm["omit_sens_abs"] == 0.0
        assert sm["dual_perm_diff"] == 0.0


def test_t5_causal_switches_scaling_and_fast_train(tmp_path: Path) -> None:
    lo, hi = brain.t5_init_bounds("lif")
    g = sga.sample_wide_lhs(2, lo, hi, rng=torch.Generator(device="cpu").manual_seed(99))
    wb = pw.build_pond_satiety_batch([5201, 5202], total_ticks=40)

    db_full = brain.develop_t5_batch(raw_genomes=g, birth_seeds=[5101, 5102], n_mid=192)
    r_full = brain.run_t5_rollout(dev_bufs=db_full, world_batch=wb, act_mode="lif", record_traces=True)
    r_frz = brain.run_t5_rollout(dev_bufs=db_full, world_batch=wb, act_mode="lif", frozen_field=True, record_traces=True)
    r_gm = brain.run_t5_rollout(dev_bufs=db_full, world_batch=wb, act_mode="lif", global_mean_only=True, record_traces=True)
    r_ch0 = brain.run_t5_rollout(dev_bufs=db_full, world_batch=wb, act_mode="lif", no_ch0=True, record_traces=True)

    assert r_full["diag"]["c0_spatial_std"] > 0.0
    assert r_frz["diag"]["c0_spatial_std"] == 0.0 and r_frz["diag"]["c1_spatial_std"] == 0.0
    assert float(r_gm["diag"]["c0_spatial_std"]) < 1e-6
    assert r_ch0["diag"]["c0_spatial_std"] == 0.0 and r_ch0["diag"]["c1_spatial_std"] > 0.0

    # Zero-shot scaling across N_mid in (192, 384, 768)
    for nm in (192, 384, 768):
        db_s = brain.develop_t5_batch(raw_genomes=g[:1], birth_seeds=[5101], n_mid=nm)
        assert db_s["s_to_m_shortcuts"] == 0
        r_s = brain.run_t5_rollout(dev_bufs=db_s, world_batch=pw.build_pond_satiety_batch([5201], total_ticks=20), act_mode="postanh")
        assert np.isfinite(float(r_s["summary"]["J_life"][0].item()))

    # Fast 2-gen train + 15-arm ablation pipeline + workbench build
    jpath, payload = brain.train_t5_arm(
        act_mode="lif", seed=0, gens=2, n_pop=8, n_dev=1, total_ticks=40, n_mid=192,
        milestones=(), out_dir=tmp_path, resume=False, log_every=1, device=torch.device("cpu"), eval_reps=1,
    )
    assert jpath.is_file()
    ab = payload["final"]["ablations"]
    for k in brain.T5_ABLATION_ORDER:
        assert k in ab

    html_out = wb_mod.build_t5_workbench_html(out_path=tmp_path / "t5_wb.html", smoke_preview=True, runs_dir=tmp_path)
    html_txt = html_out.read_text(encoding="utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt
    assert "PondWorld-V5.2" in html_txt
