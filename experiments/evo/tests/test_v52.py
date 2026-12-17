"""Comprehensive V5.2 verification suite covering all 4 pillars:

Pillar 1: `pond_satiety` world physics, continuous multi-flip waveform, zero-eat & bloat honesty,
          dual port-permutation equivariance, and 9-controller baseline ordering.
Pillar 2: `ga_spatial` 4x48 stretched-torus 3x3 Moore mating, heavy-tail crossover, zero-floor
          unclipped Student-t(1.5) mutation, Weibull senescence + strict > 0.25*IQR replacement,
          stratified 8-zone + top-8 final validation, and exact resume / edge lifecycle.
Pillar 3: `celltype_v5` + `celltype_v5_kernel` V5.2 wiring, 2-arm 412D specs, 13 `V52_ABLATIONS`
          (`omit_satiety`, no `omit_ctx`), `zero_h_mid` period 600, broadcast xcorr fields,
          32-variant 0B spill across `n_mid in {192,384,768,1152}`, CUDA/PyTorch parity < 1e-5,
          chunk==0.0, and dual_perm==0.0.
Pillar 4: `v52` runner 2-gen E2E (`train -> eval -> extra -> summary/v52_summary.{json,md}` < 250KB,
          `cross_body is None`), dashboard `load_version_dataset("v52")` + HTML render, and
          minimal `pack_bundle("v52")` isolated unpack `preflight --preset v52 --validate-only --json`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

import numpy as np
import pytest
import torch

from experiments.evo import presets, runner
from experiments.evo.brains import celltype_v5
from experiments.evo.brains import celltype_v5_kernel as k_v5
from experiments.evo.dashboard import builder
from experiments.evo.dashboard.interface import load_spec_catalogs, load_version_dataset
from experiments.evo.ops import get_op, list_ops, run_op
from experiments.evo.ops import ga_spatial
from experiments.evo.spec import OpResult, validate_compatibility
from experiments.evo.worlds import get_world, pond_satiety


# ---------------------------------------------------------------------------
# Pillar 1: PondWorld-V5.2 (`pond_satiety`)
# ---------------------------------------------------------------------------


def test_pillar1_pond_satiety_spec_waveform_zero_eat_bloat_and_perm() -> None:
    w_entry = get_world("pond_satiety")
    spec = w_entry.spec
    assert spec is pond_satiety.WORLD_SPEC
    assert spec.world_id == "pond_satiety"
    assert spec.world_kind == "pond"
    assert spec.n_sens_ports == 20
    assert spec.n_out_ports == 4
    assert spec.provides_external_r_env is False
    assert spec.supported_bodies == ("fish",)
    assert spec.horizon_ticks == 7200
    assert spec.has_cuda_snippet is True

    validate_compatibility(celltype_v5.BRAIN_SPEC, spec, body="fish")
    validate_compatibility(celltype_v5.BRAIN_SPEC, spec, body=None)
    with pytest.raises(ValueError):
        validate_compatibility(celltype_v5.BRAIN_SPEC, spec, body="jelly")
    with pytest.raises(ValueError):
        pond_satiety.normalize_body_mode("jelly")
    with pytest.raises(ValueError):
        pond_satiety.build_v52_pond_batch([5201], body_mode="jelly")

    # CUDA snippet contract
    snip = w_entry.get_cuda_world_snippet(body_mode="fish", act_mode="postanh", no_abl=False)
    assert snip["world_id"] == "pond_satiety"
    assert int(snip["pose_dim"]) == 6
    assert int(snip["traj_pack_dim"]) == 30
    assert len(snip["acc_keys"]) == 28
    assert snip["acc_defaults"] == {"s": 0.35}
    assert "omit_satiety" in snip["ablate_flags"]
    pb_s = pond_satiety.build_v52_pond_batch([5201, 5202], total_ticks=16, device="cpu")
    packed = snip["pack_cuda_args"](
        pb_s,
        torch.zeros((2, 6), dtype=torch.float32),
        torch.zeros((2, 18), dtype=torch.float32),
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros((2, 28), dtype=torch.float32),
    )
    assert len(packed) == 8

    # Continuous multi-flip waveform across t=7200 and t=14400 (zero discontinuities)
    t_idx = torch.arange(0, 14420, dtype=torch.int64)
    u_vec = pond_satiety.u_flip_v52(t_idx)
    assert isinstance(u_vec, torch.Tensor) and u_vec.dtype == torch.float32
    u_py = torch.tensor([float(pond_satiety.u_flip_v52(int(t))) for t in range(14420)], dtype=torch.float32)
    assert float((u_vec - u_py).abs().max().item()) < 1e-6
    assert bool(torch.all(u_vec[:15] == 1.0).item())
    max_step = float((u_vec[1:] - u_vec[:-1]).abs().max().item())
    assert max_step <= (math.pi / 30.0) + 1e-4

    # Symmetric zero-crossings and season-boundary continuity at t=7200 and t=14400
    for flip_t in (1800, 3600, 5400, 7200, 9000, 10800, 12600, 14400):
        assert abs(float(u_vec[flip_t - 1].item()) + float(u_vec[flip_t].item())) < 1e-6
        win_diffs = (u_vec[flip_t - 16 : flip_t + 17][1:] - u_vec[flip_t - 16 : flip_t + 17][:-1]).abs()
        assert float(win_diffs.max().item()) <= (math.pi / 30.0) + 1e-4
    assert float(pond_satiety.u_flip_v52(7184)) == -1.0
    assert float(pond_satiety.u_flip_v52(7215)) == 1.0
    assert float(pond_satiety.u_flip_v52(14384)) == -1.0
    assert float(pond_satiety.u_flip_v52(14415)) == 1.0
    assert bool(torch.all(pond_satiety.v_fog_v52(t_idx) == 1.0).item())

    # Zero-eating Zone-4 strictly 0.0 (even under max motor effort burn) + Zone-3 satiety ports
    pb_zero = pond_satiety.build_v52_pond_batch([5201, 5202], total_ticks=12, polarities=[1.0, -1.0], device="cpu")
    pw_z = pond_satiety.PondWorldV52(pb_zero)
    obs0 = pw_z.obs()
    assert obs0.shape == (2, 20)
    assert float(obs0[:, 16:20].abs().max().item()) == 0.0
    expected_z3_0 = torch.tensor([[0.35, 0.35, 0.65, 0.65], [0.35, 0.35, 0.65, 0.65]], dtype=torch.float32)
    assert float((obs0[:, 12:16] - expected_z3_0).abs().max().item()) < 1e-6

    for act_t in (torch.zeros((2, 4), dtype=torch.float32), torch.ones((2, 4), dtype=torch.float32)):
        _, info_z = pw_z.step(act_t)
        assert float(info_z["g_food"].abs().max().item()) == 0.0
        assert float(info_z["g_pois"].abs().max().item()) == 0.0
        assert float(info_z["g_good"].abs().max().item()) == 0.0
        assert float(info_z["g_bad"].abs().max().item()) == 0.0
        assert float(pw_z.obs()[:, 16:20].abs().max().item()) == 0.0
    assert float(pw_z.obs(omit_satiety=True)[:, 12:16].abs().max().item()) == 0.0
    assert float(pw_z.obs(omit_body=True)[:, 12:20].abs().max().item()) == 0.0
    assert float(pw_z.obs(omit_sens=True).abs().max().item()) == 0.0

    # Bloat honesty: eating while s_pre > 0.52 yields g_good==0, g_bad>0, d_eat<0; overflow clamps s=1 and penalizes dH
    pb_bloat = pond_satiety.build_v52_pond_batch([5201], total_ticks=16, polarities=[1.0], device="cpu")
    th0 = float(pb_bloat.init_theta[0].item())
    pb_bloat.init_cx[0, 0] = float(pond_satiety.V52_R_MOUTH_FISH * math.cos(th0))
    pb_bloat.init_cy[0, 0] = float(pond_satiety.V52_R_MOUTH_FISH * math.sin(th0))
    pw_b = pond_satiety.PondWorldV52(pb_bloat)
    pw_b.s.fill_(0.85)
    dH_b, info_b = pw_b.step(torch.zeros((1, 4), dtype=torch.float32))
    assert float(info_b["g_food"][0].item()) > 0.1
    assert float(info_b["s_pre"][0].item()) > 0.52
    assert float(info_b["d_eat"][0].item()) < 0.0
    assert float(info_b["g_good"][0].item()) == 0.0
    assert float(info_b["g_bad"][0].item()) > 0.0
    assert float(pw_b.obs()[0, 16:18].abs().max().item()) == 0.0
    assert float(pw_b.obs()[0, 18].item()) > 0.0
    assert float(dH_b[0].item()) < 0.10 * pond_satiety.f_sat_v52(0.85)

    # Overflow clamp s==1.0 and K_HI * ovf penalty
    pb_ovf = pond_satiety.build_v52_pond_batch([5201], total_ticks=16, polarities=[1.0], device="cpu")
    th_o = float(pb_ovf.init_theta[0].item())
    pb_ovf.init_cx[0, 0] = float(pond_satiety.V52_R_MOUTH_FISH * math.cos(th_o))
    pb_ovf.init_cy[0, 0] = float(pond_satiety.V52_R_MOUTH_FISH * math.sin(th_o))
    pw_o = pond_satiety.PondWorldV52(pb_ovf)
    pw_o.s.fill_(0.998)
    dH_o, info_o = pw_o.step(torch.zeros((1, 4), dtype=torch.float32))
    assert float(info_o["ovf"][0].item()) > 0.0
    assert float(info_o["s"][0].item()) == 1.0
    assert float(dH_o[0].item()) < pond_satiety.V52_H_SCALE * pond_satiety.f_sat_v52(1.0, 0.0)

    # Chunk get_state / load_state exact 0.0 diff & unpack_summary_from_acc parity
    pb_ck = pond_satiety.build_v52_pond_batch([5201, 5202], total_ticks=20, device="cpu")
    pw_full = pond_satiety.PondWorldV52(pb_ck)
    pw_half = pond_satiety.PondWorldV52(pb_ck)
    rng_act = torch.Generator(device="cpu").manual_seed(77)
    acts = torch.tanh(torch.randn((20, 2, 4), generator=rng_act))
    for t in range(20):
        pw_full.step(acts[t])
    for t in range(10):
        pw_half.step(acts[t])
    pw_resumed = pond_satiety.PondWorldV52(pb_ck, init_state=pw_half.get_state())
    for t in range(10, 20):
        pw_resumed.step(acts[t])
    s_full, s_res = pw_full.summary(), pw_resumed.summary()
    for k in s_full:
        assert float((s_full[k] - s_res[k]).abs().max().item()) == 0.0

    # Dual port-permutation equivariance (0.0 diff)
    rng_p = torch.Generator(device="cpu").manual_seed(99)
    tau_s = torch.randperm(20, generator=rng_p).tolist()
    tau_m = torch.randperm(4, generator=rng_p).tolist()
    pb_p0 = pond_satiety.build_v52_pond_batch([5201, 5202, 5203, 5204], total_ticks=120, device="cpu")
    pb_p1 = pond_satiety.permute_v52_pond_ports(pb_p0, tau_s, tau_m)
    res_p0 = pond_satiety.run_pond_v52_controller(pb_p0, "oracle_satiety", actuator="postanh", return_rew_trace=True)
    res_p1 = pond_satiety.run_pond_v52_controller(pb_p1, "oracle_satiety", actuator="postanh", return_rew_trace=True)
    assert float((res_p0["rew_trace"] - res_p1["rew_trace"]).abs().max().item()) == 0.0


def test_pillar1_verify_v52_pond_baselines_strict_ordering() -> None:
    rep = pond_satiety.verify_v52_pond_baselines(device="cpu")
    assert rep["passed"] is True
    assert rep["bloat_honest_frac"] == 1.0
    assert rep["dual_perm_max_diff"] == 0.0
    assert len(rep["seeds"]) == 20
    assert rep["polarities_pos"] == 10 and rep["polarities_neg"] == 10
    for case_k in ("postanh_fish", "lif_fish"):
        c = rep["cases"][case_k]
        assert c["bloat_honest_frac"] == 1.0
        assert c["bloat_eat_events"] > 0.0
        assert c["oracle_satiety"] > c["oracle_cap85"] > c["chase_food_no_stop"] > c["still"]
        assert c["oracle_satiety"] > c["chase_food_fixed"]
        assert c["oracle_satiety"] > c["chase_any"] > c["still"]


# ---------------------------------------------------------------------------
# Pillar 2: `ga_spatial` Operator
# ---------------------------------------------------------------------------


def test_pillar2_ga_spatial_grid_moore_mating_crossover_mutation_and_aging() -> None:
    assert "ga_spatial" in list_ops()
    assert get_op("ga_spatial").spec.default_n_pop == 192

    # Stretched torus grid resolution
    assert ga_spatial.resolve_spatial_grid(192) == (4, 48)
    assert ga_spatial.resolve_spatial_grid(48) == (2, 24)
    assert ga_spatial.resolve_spatial_grid(24) == (2, 12)
    assert ga_spatial.resolve_spatial_grid(16) == (2, 8)
    assert ga_spatial.resolve_spatial_grid(12) == (2, 6)
    assert ga_spatial.resolve_spatial_grid(8) == (2, 4)
    assert ga_spatial.resolve_spatial_grid(1) == (1, 1)
    for bad_n in (0, -5):
        with pytest.raises(ValueError):
            ga_spatial.resolve_spatial_grid(bad_n)

    # 3x3 Moore neighborhood deduplication & periodic wraparound on 4x48
    nb_mask, nb_lists = ga_spatial.build_torus_moore_neighbors(4, 48)
    assert nb_mask.shape == (192, 192)
    assert torch.equal(nb_mask, nb_mask.T)
    assert torch.all(nb_mask.sum(dim=1) == 9)
    assert all(len(lst) == 9 and len(set(lst)) == 9 and idx in lst for idx, lst in enumerate(nb_lists))
    assert set(nb_lists[0]) == {0, 1, 47, 48, 49, 95, 144, 145, 191}

    nb_2x2, lists_2x2 = ga_spatial.build_torus_moore_neighbors(2, 2)
    assert nb_2x2.shape == (4, 4)
    assert all(len(lst) == 4 and len(set(lst)) == 4 for lst in lists_2x2)

    # Local Moore mating: zero selfing, non-neighbors strictly 0, affine invariant, global uniform fallback
    rng_m = torch.Generator(device="cpu").manual_seed(11)
    sc_192 = torch.randn((192,), generator=rng_m, dtype=torch.float32)
    p_mate = ga_spatial.compute_local_mating_probs(sc_192, nb_mask, mate_beta=2.5)
    assert torch.all(torch.diag(p_mate) == 0.0)
    assert torch.allclose(p_mate.sum(dim=1), torch.ones(192), atol=1e-6)
    assert torch.all(p_mate[~nb_mask] == 0.0)
    p_mate_aff = ga_spatial.compute_local_mating_probs(1000.0 * sc_192 + 500.0, nb_mask, mate_beta=2.5)
    assert float((p_mate - p_mate_aff).abs().max().item()) < 1e-6

    sc_none = torch.full((8,), -1e6, dtype=torch.float32)
    nb_8, _ = ga_spatial.build_torus_moore_neighbors(2, 4)
    p_fb = ga_spatial.compute_local_mating_probs(sc_none, nb_8)
    assert torch.allclose(p_fb, (1.0 - torch.eye(8)) / 7.0, atol=1e-6)

    # Heavy-tail crossover p_cx in (0, 0.5): pure allele copy (zero BLX) with wide switching dispersion
    pa = torch.arange(412, dtype=torch.float32) + 10.0
    pb = -(torch.arange(412, dtype=torch.float32) + 10.0)
    np_rng_cx = np.random.default_rng(2026)
    t_rng_cx = torch.Generator(device="cpu").manual_seed(2026)
    ch_bat = ga_spatial.unified_heavy_tail_crossover(
        pa.unsqueeze(0).expand(256, 412),
        pb.unsqueeze(0).expand(256, 412),
        lambda_cx=0.04,
        np_rng=np_rng_cx,
        torch_rng=t_rng_cx,
    )
    assert ch_bat.shape == (256, 412)
    is_a = ch_bat == pa.unsqueeze(0)
    is_b = ch_bat == pb.unsqueeze(0)
    assert bool(torch.all(is_a | is_b).item()) and not bool(torch.any(is_a & is_b).item())
    switches = (is_b[:, 1:] != is_b[:, :-1]).sum(dim=1)
    assert int(switches.min().item()) <= 5 and int(switches.max().item()) >= 30

    # Zero-floor dual-distribution mutation (0..D allowing K=0) & unclipped Student-t(1.5) (>20*sigma)
    x_base = torch.zeros((1000, 412), dtype=torch.float32)
    b_scale = torch.ones((412,), dtype=torch.float32)
    np_rng_mu = np.random.default_rng(777)
    t_rng_mu = torch.Generator(device="cpu").manual_seed(777)
    x_mut, mut_cnt = ga_spatial.dual_dist_mutate(
        x_base,
        b_scale,
        lambda_mut=0.025,
        sigma_mut=0.10,
        nu_tail=1.5,
        np_rng=np_rng_mu,
        torch_rng=t_rng_mu,
        return_counts=True,
    )
    assert bool(torch.isfinite(x_mut).all().item())
    assert mut_cnt.shape == (1000,)
    assert int((mut_cnt == 0).sum().item()) > 15  # 0-count mutations must be possible (no floor)
    assert int(mut_cnt.max().item()) > 30  # heavy-tail multi-coordinate bursts
    nonzero_norm_steps = (x_mut[x_mut != 0.0].abs() / 0.10)
    assert float(nonzero_norm_steps.max().item()) > 20.0  # strictly unclipped Student-t(1.5)

    # Weibull senescence formula
    assert ga_spatial.senescence_mortality_prob(0, tau_life=15.0) == 0.0
    assert math.isclose(
        float(ga_spatial.senescence_mortality_prob(15.0, tau_life=15.0)),
        1.0 - math.exp(-1.0),
        abs_tol=1e-7,
    )


def test_pillar2_ga_spatial_iqr_margin_mortality_stratified_and_resume(tmp_path: Path) -> None:
    low = torch.full((8,), -2.0, dtype=torch.float32)
    high = torch.full((8,), 2.0, dtype=torch.float32)

    # 1) Strict > (fp + 0.25 * pop_iqr) margin check (equality / below margin does NOT replace)
    par_scores_8 = torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0], dtype=torch.float32)
    # q75=2.25, q25=0.75 -> pop_iqr=1.50 -> margin = 0.25 * 1.50 = 0.375
    expected_margin = 0.25 * (
        float(torch.quantile(par_scores_8, 0.75).item()) - float(torch.quantile(par_scores_8, 0.25).item())
    )

    def _make_iqr_eval(delta_over_margin: float):
        def _eval(cand_x: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
            _ = (stream, b_seeds)
            n = int(cand_x.shape[0])
            if gen_idx == 0:
                return par_scores_8.clone()
            if gen_idx == 1 and n == 16:
                fp = par_scores_8.clone()
                fc = fp + expected_margin + delta_over_margin
                return torch.cat([fp, fc], dim=0)
            return torch.ones((n,), dtype=torch.float32)

        return _eval

    _, tlog_eq = ga_spatial.run_ga_spatial(
        arm_tag="iqr_eq",
        train_seed=0,
        evo_gens=1,
        n_pop=8,
        tau_life=1e9,  # suppress mortality to isolate living replacement rule
        margin_k=0.25,
        init_low=low,
        init_high=high,
        log_every=1,
        eval_batch_fn=_make_iqr_eval(0.0),
    )
    assert tlog_eq["gen_log"][0]["beat_cnt"] == 0
    assert tlog_eq["gen_log"][0]["mortality_cnt"] == 0
    assert tlog_eq["gen_log"][0]["mean_age"] == 1.0

    _, tlog_gt = ga_spatial.run_ga_spatial(
        arm_tag="iqr_gt",
        train_seed=0,
        evo_gens=1,
        n_pop=8,
        tau_life=1e9,
        margin_k=0.25,
        init_low=low,
        init_high=high,
        log_every=1,
        eval_batch_fn=_make_iqr_eval(1e-3),
    )
    assert tlog_gt["gen_log"][0]["beat_cnt"] == 8
    assert tlog_gt["gen_log"][0]["mean_age"] == 0.0

    # 2) Forced Weibull senescence + local 3x3 Moore neighbor colonization (ignoring far global best)
    ckpt_col = tmp_path / "spatial_col.pt"

    def _col_eval(cand_x: torch.Tensor, stream: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        _ = (stream, b_seeds)
        n = int(cand_x.shape[0])
        if gen_idx != 1:
            return torch.ones((n,), dtype=torch.float32)
        fp = torch.full((16,), 1.0, dtype=torch.float32)  # 2x8 grid
        fc = torch.full((16,), 0.10, dtype=torch.float32)
        fc[1] = 0.80   # Moore neighbor of cell 0
        fc[4] = 0.99   # Distance 4 along width-8 -> NOT in 3x3 Moore neighborhood of cell 0
        return torch.cat([fp, fc], dim=0)

    _, tlog_col = ga_spatial.run_ga_spatial(
        arm_tag="spatial_col",
        train_seed=1,
        evo_gens=1,
        n_pop=16,
        grid_shape=(2, 8),
        tau_life=0.1,
        init_low=low,
        init_high=high,
        state_out=ckpt_col,
        log_every=1,
        eval_batch_fn=_col_eval,
        resume=False,
    )
    assert tlog_col["gen_log"][0]["mortality_cnt"] == 16
    assert tlog_col["gen_log"][0]["child_win_cnt"] == 16
    st_col = torch.load(ckpt_col, map_location="cpu", weights_only=False)
    assert math.isclose(float(st_col["pop_last"][0]), 0.80, abs_tol=1e-6)
    assert math.isclose(float(st_col["pop_last"][4]), 0.99, abs_tol=1e-6)

    # 3) 8-zone long-axis stratified + top-8 global seasoned-adult final selection (<=16 deduped)
    pop_x = torch.arange(192 * 4, dtype=torch.float32).reshape(192, 4)
    pop_age = [4 for _ in range(192)]
    pop_ema = [0.10 for _ in range(192)]
    pop_last = [0.10 for _ in range(192)]
    # Zone 0 (cols 0..5 across rows 0..3): place 9 seasoned high scorers + 1 newborn (age=0) in Zone 0
    zone0_elites = [0, 1, 2, 3, 4, 5, 48, 49, 50]
    for rank_i, cell_i in enumerate(zone0_elites):
        pop_ema[cell_i] = 10.0 - 0.1 * rank_i
    newborn_idx = 51  # row 1, col 3 (still inside Zone 0)
    pop_age[newborn_idx] = 0
    pop_ema[newborn_idx] = 999.0  # newborn must rank behind seasoned (age >= 3) adults
    # Zones 1..7 (cols 6..47): 1 seasoned champion per zone with lower scores than Zone 0's top 8
    zone_champs = []
    for z in range(1, 8):
        col = z * 6 + 2
        pop_ema[col] = 5.0 - 0.2 * z
        zone_champs.append(col)
    # Duplicate vector inside Zone 7 (col 47 is in Zone 7)
    pop_x[47] = pop_x[zone_champs[-1]].clone()
    pop_ema[47] = pop_ema[zone_champs[-1]] - 0.01

    cands = ga_spatial._select_stratified_candidates(
        pop_x, pop_age, pop_ema, pop_last, 4, 48, lambda t: t
    )
    assert 1 <= len(cands) <= 16
    selected_rows = {int(c[0].item()) // 4 for c in cands}
    # All 8 zones represented (Zone 0 + Zones 1..7) AND Zone-0 top-8 seasoned elites included; newborn excluded
    for cell_i in zone0_elites[:8]:
        assert cell_i in selected_rows
    for zc in zone_champs:
        assert zc in selected_rows
    assert newborn_idx not in selected_rows

    # 4) Bit-exact resume, resume=False, n_gens=0, and last_gen == evo_gens
    target = torch.linspace(-0.7, 0.7, 12, dtype=torch.float32)
    low12 = torch.full((12,), -1.5, dtype=torch.float32)
    high12 = torch.full((12,), 1.5, dtype=torch.float32)

    seen_evals: list[tuple[int, int]] = []

    def _sphere_sp(cand_x: torch.Tensor, gen_idx: int) -> torch.Tensor:
        seen_evals.append((int(gen_idx), int(cand_x.shape[0])))
        return 1.0 / (1.0 + torch.norm(cand_x - target[None, :], dim=1))

    res_full = run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=24,
        n_gens=6,
        train_seed=9,
        log_every=1,
    )
    assert 1 <= res_full.tlog["n_val_candidates"] <= 16
    assert seen_evals[-1] == (7, res_full.tlog["n_val_candidates"])

    ckpt_r = tmp_path / "ga_spatial_resume.pt"
    run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=24,
        n_gens=3,
        train_seed=9,
        log_every=1,
        state_out=ckpt_r,
        resume=False,
    )
    res_cont = run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=24,
        n_gens=6,
        train_seed=9,
        log_every=1,
        state_out=ckpt_r,
        resume_from=ckpt_r,
        resume=True,
    )
    assert torch.equal(res_full.best_genome, res_cont.best_genome)
    assert torch.equal(res_full.final_pop, res_cont.final_pop)
    assert torch.equal(res_full.final_scores, res_cont.final_scores)
    assert res_full.tlog["dyn_dev_trace"] == res_cont.tlog["dyn_dev_trace"]

    # n_gens=0 creates valid checkpoint at last_gen=0
    ckpt_0 = tmp_path / "ga_spatial_g0.pt"
    res_0 = run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=16,
        n_gens=0,
        train_seed=5,
        state_out=ckpt_0,
        resume=False,
    )
    assert isinstance(res_0, OpResult)
    assert res_0.final_pop.shape == (16, 12)
    assert ckpt_0.is_file()
    assert int(torch.load(ckpt_0, map_location="cpu", weights_only=False)["last_gen"]) == 0

    # last_gen == evo_gens + resume=True skips loop, preserves elapsed_sec & milestones
    ckpt_done = tmp_path / "ga_spatial_done.pt"
    ms_hits: list[int] = []
    res_d1 = run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=16,
        n_gens=2,
        train_seed=5,
        log_every=1,
        state_out=ckpt_done,
        checkpoint_gens=(2,),
        checkpoint_hook=lambda g, _x, _m: ms_hits.append(int(g)),
        resume=False,
    )
    assert ms_hits == [2] and len(res_d1.tlog["milestones"]) == 1
    st_done = torch.load(ckpt_done, map_location="cpu", weights_only=False)
    st_done["elapsed_sec"] = 33.25
    torch.save(st_done, ckpt_done)

    seen_evals.clear()
    ms_hits.clear()
    res_d2 = run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=16,
        n_gens=2,
        train_seed=5,
        log_every=1,
        state_out=ckpt_done,
        resume_from=ckpt_done,
        checkpoint_gens=(2,),
        checkpoint_hook=lambda g, _x, _m: ms_hits.append(int(g)),
        resume=True,
    )
    assert ms_hits == []
    assert [g for g, _ in seen_evals] == [3]  # only final val runs
    assert float(res_d2.tlog["train_sec"]) >= 33.25
    assert len(res_d2.tlog["milestones"]) == 1

    # resume=False ignores stale state at last_gen == evo_gens
    seen_evals.clear()
    run_op(
        "ga_spatial",
        init_low=low12,
        init_high=high12,
        eval_batch_fn=_sphere_sp,
        n_pop=16,
        n_gens=2,
        train_seed=5,
        log_every=1,
        state_out=ckpt_done,
        resume_from=ckpt_done,
        checkpoint_gens=(2,),
        checkpoint_hook=lambda g, _x, _m: ms_hits.append(int(g)),
        resume=False,
    )
    assert ms_hits == [2]
    assert any(g in (1, 2) for g, _ in seen_evals)


# ---------------------------------------------------------------------------
# Pillar 3: `celltype_v5` + CUDA Kernel V5.2
# ---------------------------------------------------------------------------


def test_pillar3_celltype_v5_v52_specs_ablations_zero_h_and_broadcast() -> None:
    assert celltype_v5.V5_DIM == 412
    assert set(celltype_v5.V52_ARM_SPECS.keys()) == {"v52_fish_postanh_rewire", "v52_fish_lif_rewire"}
    assert celltype_v5.ALL_V52_ARMS == ("v52_fish_postanh_rewire", "v52_fish_lif_rewire")
    for arm_id, sp in celltype_v5.V52_ARM_SPECS.items():
        assert sp.world_id == "pond_satiety"
        assert sp.op_id == "ga_spatial"
        assert sp.body_mode == "fish" and sp.wire_mode == "rewire" and sp.plast_mode == "glu4"
        assert celltype_v5.parse_v52_arm(arm_id) == sp

    # 13 V52_ABLATIONS with omit_satiety and without omit_ctx
    assert len(celltype_v5.V52_ABLATIONS) == 13
    assert len(set(celltype_v5.V52_ABLATIONS)) == 13
    assert "omit_satiety" in celltype_v5.V52_ABLATIONS
    assert "omit_ctx" not in celltype_v5.V52_ABLATIONS
    assert k_v5.V52_ZERO_H_PERIOD == 600
    assert pond_satiety.V52_ZERO_H_PERIOD == 600

    assert torch.cuda.is_available(), "RTX CUDA GPU required for Pillar 3 verification"
    dev_cu = torch.device("cuda")
    rng = torch.Generator(device="cpu").manual_seed(5252)
    g_raw = celltype_v5.canonicalize_v5_genome(celltype_v5.init_v5_genome("lif") + 0.15 * torch.randn((412,), generator=rng))

    # Full 13-ablation evaluation check on pond_satiety
    rep_abl = celltype_v5.evaluate_v52_full(
        g_raw,
        arm="v52_fish_lif_rewire",
        world_seeds=[5201, 5202],
        eval_reps=1,
        abl_reps=1,
        n_mid=192,
        total_ticks=24,
        diag_ticks=12,
        run_ablations=True,
        run_audits=False,
        traj_stride=0,
        backend="cuda",
        device=dev_cu,
    )
    assert set(rep_abl["ablations"].keys()) == set(celltype_v5.V52_ABLATIONS)
    assert "omit_satiety" in rep_abl["ablations"]
    assert "omit_ctx" not in rep_abl["ablations"]
    for abl_entry in rep_abl["ablations"].values():
        assert {"delta_j_life", "p_exact", "p_holm"} <= set(abl_entry.keys())

    # Broadcast audit fields for pond_satiety
    pb_aud = pond_satiety.build_v52_pond_batch([5201, 5202], total_ticks=32, device=dev_cu)
    b_aud = celltype_v5.compute_v5_broadcast_audit(
        g_raw,
        pond_batch=pb_aud,
        world_id="pond_satiety",
        body_mode="fish",
        act_mode="lif",
        wire_mode="rewire",
        n_mid=192,
        audit_ticks=32,
        backend="cuda",
        device=dev_cu,
    )
    xc = b_aud["xcorr_audit"]
    assert xc is not None
    expected_targets = {"r_env", "s", "1-s", "g_good", "g_bad", "u_season"}
    for gk in ("g0", "g1"):
        assert set(xc[gk].keys()) == expected_targets
        for tn in expected_targets:
            assert "lag0" in xc[gk][tn]
            assert "-10" in xc[gk][tn]["lags"] and "10" in xc[gk][tn]["lags"]

    # zero_h_mid period 600 boundary check: does NOT zero at t=599, strictly zeros mid/glob at t=600
    prob_z = k_v5._make_synthetic_v5_problem(
        world_id="pond_satiety", B=2, n_mid=192, T=610, body_mode=k_v5.BODY_FISH, act_mode=k_v5.ACT_POSTANH,
        rewire_mode=True, seed=600, device=dev_cu,
    )
    st_599 = k_v5.run_v5_rollout_cuda(**prob_z, world_id="pond_satiety", total_ticks=599, return_final_state=True)["final_state"]
    # Inject strong positive hidden activity so zeroing vs non-zeroing at t=600 is unmistakably separated
    st_599["u"][:, :192] = 1.25
    st_599["h"][:, :192] = 0.85
    # 1 tick (t=599 only): zero_h_mid=True does NOT reset before t=600
    r_599_z = k_v5.run_v5_rollout_cuda(**prob_z, world_id="pond_satiety", total_ticks=1, init_state=st_599, zero_h_mid=True, return_final_state=True)
    assert float(r_599_z["final_state"]["h"][:, :192].abs().max().item()) > 1e-2
    # 2 ticks (t=599, t=600): zero_h_mid=True zeros h[:, :n_mid] & u[:, :n_mid] at t=600 and matches PyTorch
    r_z_pt = k_v5.run_v5_rollout_torch(**prob_z, world_id="pond_satiety", total_ticks=2, init_state=st_599, zero_h_mid=True, return_final_state=True)
    r_z_cu = k_v5.run_v5_rollout_cuda(**prob_z, world_id="pond_satiety", total_ticks=2, init_state=st_599, zero_h_mid=True, return_final_state=True)
    r_nz_cu = k_v5.run_v5_rollout_cuda(**prob_z, world_id="pond_satiety", total_ticks=2, init_state=st_599, zero_h_mid=False, return_final_state=True)
    assert float(r_z_cu["final_state"]["h"][:, :192].abs().max().item()) == 0.0
    assert float(r_z_cu["final_state"]["u"][:, :192].abs().max().item()) == 0.0
    assert float((r_z_pt["final_state"]["h"] - r_z_cu["final_state"]["h"]).abs().max().item()) < 1e-5
    assert float(r_nz_cu["final_state"]["h"][:, :192].abs().max().item()) > 1e-2


def test_pillar3_v52_cuda_resources_zero_spill_and_parity() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for V5.2 kernel resources and parity tests"
    res_rep = k_v5.verify_v52_kernel_resources(
        n_mids=(192, 384, 768, 1152),
        device="cuda",
        verbose=False,
    )
    assert res_rep["passed"] is True
    assert res_rep["all_zero_spill"] is True
    assert res_rep["max_local_spill_bytes"] == 0
    assert res_rep["n_rollout_variants"] == 32
    assert res_rep["min_active_blks_per_sm"] >= 1

    par_rep = k_v5.verify_v52_cuda_parity(
        device="cuda",
        n_mid=192,
        n_ticks=48,
        verbose=False,
    )
    assert par_rep["passed"] is True
    assert par_rep["world_id"] == "pond_satiety"
    assert par_rep["max_diff"] < 1e-5
    assert par_rep["scale_max_diff"] < 1e-5
    assert par_rep["max_ablation_diff"] < 1e-5
    assert par_rep["chunk_state_diff"] == 0.0
    assert par_rep["dual_perm_max_diff"] == 0.0


# ---------------------------------------------------------------------------
# Pillar 4: V5.2 Runner E2E, Dashboard & Trimmed AutoDL Bundle
# ---------------------------------------------------------------------------


def test_pillar4_v52_2gen_e2e_dashboard_and_trimmed_pack(tmp_path: Path) -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for V5.2 2-gen E2E smoke test"

    # 1) 2-generation E2E pipeline: train -> eval -> extra -> summary/v52_summary.{json,md}
    e2e_dir = tmp_path / "v52_e2e_runs"
    e2e_arm = "v52_fish_lif_rewire"
    common_args = [
        "--preset", "v52",
        "--arms", e2e_arm,
        "--seeds", "0",
        "--runs-dir", str(e2e_dir),
        "--evo-gens", "2",
        "--n-pop", "8",
        "--n-dev", "1",
        "--n-mid", "192",
        "--total-ticks", "2400",
        "--eval-reps", "1",
        "--abl-reps", "1",
        "--extra-reps", "1",
        "--long-ticks", "4800",
        "--scale-mids", "192",
        "--milestone-gens", "2",
        "--eval-milestones", "2",
        "--gpus", "0",
        "--workers", "1",
    ]
    assert runner.main(["train", *common_args]) == 0
    assert runner.main(["eval", *common_args]) == 0
    assert runner.main(["extra", *common_args]) == 0

    assert (e2e_dir / "checkpoints" / f"{e2e_arm}_s0.pt").is_file()
    assert (e2e_dir / "checkpoints" / f"{e2e_arm}_s0_g2.pt").is_file()
    assert (e2e_dir / "train_logs" / f"{e2e_arm}_s0.json").is_file()
    assert (e2e_dir / "eval" / f"{e2e_arm}_s0_final.json").is_file()
    assert (e2e_dir / "eval" / f"{e2e_arm}_s0_g2.json").is_file()
    ex_path = e2e_dir / "extra" / f"{e2e_arm}_s0_extra.json"
    assert ex_path.is_file()
    ex_doc = json.loads(ex_path.read_text(encoding="utf-8"))
    assert ex_doc["cross_body"] is None
    assert "192" in ex_doc["brain_scaling"]
    assert "extended_life" in ex_doc and "lesion_25" in ex_doc

    sum_json_p = e2e_dir / "summary" / "v52_summary.json"
    sum_md_p = e2e_dir / "summary" / "v52_summary.md"
    assert sum_json_p.is_file() and sum_md_p.is_file()
    assert sum_json_p.stat().st_size < 250_000
    sum_doc = json.loads(sum_json_p.read_text(encoding="utf-8"))
    assert sum_doc["schema"] == "celltype_v52_g4_summary_v1"
    assert sum_doc["world_id"] == "pond_satiety"
    assert sum_doc["op_id"] == "ga_spatial"
    assert sum_doc["grid_shape"] == [2, 4]
    assert len(sum_doc["leaderboard"]) == 1
    assert sum_doc["leaderboard"][0]["arm"] == e2e_arm
    md_txt = sum_md_p.read_text(encoding="utf-8")
    for hdr in ("## Training Summary (`ga_spatial`)", "## Evaluation Leaderboard", "## Ablations (delta J_life)", "## Extra Exams"):
        assert hdr in md_txt

    # 2) Dashboard load_version_dataset("v52") + offline HTML rendering from E2E output
    ds_v52 = load_version_dataset("v52", runs_dir=e2e_dir, include_trajectories=True)
    assert ds_v52["overview"]["n_arms"] == 1
    for rec in ds_v52["arms"]:
        assert rec["world_id"] == "pond_satiety"
        assert rec["op_id"] == "ga_spatial"
        assert "omit_satiety" in rec["ablations"]
        assert rec["extra_summary"] is not None
    html_txt = builder.build_dashboard_html(
        {
            "schema": "celltype_graph_unified_v1",
            "version_order": ["v52"],
            "versions": {"v52": ds_v52},
            "catalogs": load_spec_catalogs(),
        }
    )
    assert "<!DOCTYPE html>" in html_txt
    assert "pond_satiety" in html_txt and "ga_spatial" in html_txt

    # 3) Trimmed V5.2 pack_bundle + isolated unpack preflight --preset v52 --validate-only --json
    repo_root = runner._resolve_repo_root(allow_extract=False)
    man = runner.pack_bundle(repo_root=repo_root, out_dir=tmp_path / "pack_v52", preset_id="v52")
    tar_p = Path(man["tar_path"])
    assert tar_p.is_file() and tar_p.parent.name == "pack" and tar_p.name == "celltype_v52_bundle.tar.gz"
    assert man["passed"] is True
    assert man["grid_shape"] == [4, 48]

    with tarfile.open(tar_p, "r:gz") as tf:
        names = tf.getnames()
        assert "run_v52_autodl.sh" in names and "pack_manifest.json" in names
        assert not any("dashboard" in n for n in names)
        for forbidden in (
            "pond_v5.py",
            "pond_homeostat.py",
            "ga_natural.py",
            "meta4i_v3.py",
            "textbook_ga.py",
            "shade.py",
            "es_nes.py",
            "pulse_worlds.py",
            "celltype_v1.py",
            "celltype_v4.py",
            "legacy_fluid.py",
        ):
            assert not any(n.endswith("/" + forbidden) or n == forbidden for n in names), f"Forbidden file {forbidden} in v52 pack"
        for required in (
            "experiments/evo/worlds/pond_satiety.py",
            "experiments/evo/ops/ga_spatial.py",
            "experiments/evo/brains/celltype_v5.py",
            "experiments/evo/brains/celltype_v5_kernel.py",
        ):
            assert required in names, f"Missing required file {required} in v52 pack"

        unpack_dir = tmp_path / "isolated_v52"
        unpack_dir.mkdir()
        tf.extractall(unpack_dir)

    iso_env = os.environ.copy()
    iso_env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "experiments.evo", "preflight", "--preset", "v52", "--validate-only", "--json"],
        cwd=str(unpack_dir),
        env=iso_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated v52 preflight failed: {proc.stderr}\n{proc.stdout}"
    pf_json = json.loads(proc.stdout)
    assert pf_json["passed"] is True
    assert pf_json["compatible"] is True
    assert pf_json["world_id"] == "pond_satiety"
    assert pf_json["op_id"] == "ga_spatial"
    assert pf_json["spatial_grid"] == [4, 48]
    assert pf_json["grid_shape"] == [4, 48]
