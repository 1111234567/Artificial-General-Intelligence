"""Offline CPU unit tests for T4 Vascular-Router Dual-Role Fluid & `ep3_a4` / `mirror_a4`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import t4_meta_ga  # noqa: E402
import t4_vascular_router as t4  # noqa: E402


def test_t4_genome_decode_and_option2_topology() -> None:
    cpu = torch.device("cpu")
    center = t4.make_t4_init_center()
    assert center.shape == (t4.T4_DIM,)
    assert t4.T4_DIM == 22

    lo, hi = t4_meta_ga.make_wide_t4_bounds(raw_bound=5.0, max_lsyn=0.25)
    assert lo.shape == (t4.T4_DIM,) and hi.shape == (t4.T4_DIM,)
    assert bool((lo >= -5.0).all().item()) and bool((hi <= 5.0).all().item())
    assert bool((hi > lo).all().item())

    raw = torch.stack([center, lo, hi], dim=0)
    dec = t4.decode_t4_genome(raw, max_d=24, max_lsyn=0.25)
    assert bool((dec["l_syn"] <= 0.25 + 1e-7).all().item())
    assert bool(((dec["mu_diff_c"] >= 0.002) & (dec["mu_diff_c"] < 1.0 / 6.0)).all().item())
    assert bool((dec["alpha_read"].abs() < 0.93).all().item())

    st, gm = t4.init_t4_batch(
        raw_genomes=raw, birth_seeds=[5101, 5102, 5103],
        n_mid=192, k_syn=16, max_d=24, max_lsyn=0.25, device=cpu,
    )
    assert gm["s_to_m_shortcuts"] == 0
    assert gm["syn_nb"].shape == (3, 196, 16)
    assert st["grid_c"].shape == (3, 8, 8, 8)
    assert st["c_rms"].shape == (3, 196)


def test_t4_ep3_and_mirror_a4_world_exact_invariants() -> None:
    cpu = torch.device("cpu")
    for s in t4.EVAL_WORLD_SEEDS[:3]:
        r0, r1, r2 = t4._sample_ep3_rules(s, "eval")
        for c in range(4):
            assert r0[c] != r1[c] and r0[c] != r2[c] and r1[c] != r2[c]

    st_ep3 = t4.build_t4_stream("ep3_a4", [5201, 5202], split="eval", era_len=120, device=cpu)
    assert st_ep3.total_ticks == 360
    assert st_ep3.split_tick == int(round(0.60 * 360))
    assert int((st_ep3.phase_unit == t4.PHASE_CTX).sum().item()) > 0
    assert st_ep3.ep_tick_unit is not None and st_ep3.ep_switch_unit is not None
    assert bool(st_ep3.ep_switch_unit[st_ep3.split_tick:].any().item())

    st_ma4 = t4.build_t4_stream("mirror_a4", [5201, 5202], split="eval", era_len=120, device=cpu)
    assert st_ma4.total_ticks == 360
    assert int((st_ma4.phase_unit == t4.PHASE_CTX).sum().item()) == 0
    assert int(st_ma4.ready_unit.sum().item()) > 0


def test_t4_modulator_neumann_conservation_and_stability() -> None:
    cpu = torch.device("cpu")
    g = t4.make_t4_init_center()
    dec = t4.decode_t4_genome(g[None, :])
    c0 = torch.zeros((1, 8, 8, 8), dtype=torch.float32, device=cpu)
    c0[:, 7, 3:5, 3:5] = 2.0
    mass0 = float(c0.sum().item())

    # Reflecting Neumann diffusion (`gamma_step=0, inj=None, advect=False`) preserves mass & max principle
    vx = torch.zeros_like(c0)
    vy = torch.zeros_like(c0)
    vz = torch.zeros_like(c0)
    c1 = c0.clone()
    for _ in range(10):
        c1 = t4.mac_box_modulator_step(
            c_grid=c1, bg_vx=vx, bg_vy=vy, bg_vz=vz,
            inj_grid=None, gamma_step=0.0,
            mu_diff_c=dec["mu_diff_c"], mu_adv=dec["mu_adv"], advect=False,
        )
    assert abs(float(c1.sum().item()) - mass0) < 1e-5
    assert float(c1.min().item()) >= float(c0.min().item()) - 1e-6
    assert float(c1.max().item()) <= float(c0.max().item()) + 1e-6

    # Negative x background flow advects right-wall concentration toward box core (`x < 0.5`)
    vx_left = torch.full_like(c0, -0.4)
    vx_left[:, 0, :, :] = 0.0
    c_adv = c0.clone()
    for _ in range(5):
        c_adv = t4.mac_box_modulator_step(
            c_grid=c_adv, bg_vx=vx_left, bg_vy=vy, bg_vz=vz,
            inj_grid=None, gamma_step=0.0,
            mu_diff_c=dec["mu_diff_c"], mu_adv=torch.tensor([1.0], device=cpu), advect=True,
        )
    assert float(c_adv[:, :4].sum().item()) > 0.01


def test_t4_zero_dark_self_excitation() -> None:
    cpu = torch.device("cpu")
    raw = t4.make_t4_init_center()[None, :]
    stream = t4.build_t4_stream("ep3_a4", [101], split="dev", era_len=24, device=cpu)
    for im in ("clamped", "pulse"):
        st, gm = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
        w0 = st["W"].clone()
        res = t4.run_t4_rollout(
            state=st, geom=gm, stream=stream, input_mode=im,
            omit_sensory=True, record_traces=True, backend="pytorch",
        )
        assert float(st["u"].abs().max().item()) == 0.0
        assert float(st["h"].abs().max().item()) == 0.0
        assert float(st["vel"].abs().max().item()) == 0.0
        assert float(st["grid_c"].abs().max().item()) == 0.0
        assert float((st["W"] - w0).abs().max().item()) == 0.0
        assert res["dead_motor_frac"] == 1.0
        assert float(res["rec_ht"].float().sum().item()) == 0.0


def test_t4_surgical_causal_switches() -> None:
    cpu = torch.device("cpu")
    raw = t4.make_t4_init_center()[None, :]
    stream = t4.build_t4_stream("ep3_a4", [101], split="dev", era_len=24, device=cpu)

    # 1. frozen_fluid keeps fluid, c_node, grid_c strictly zero
    st_f, gm_f = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    t4.run_t4_rollout(state=st_f, geom=gm_f, stream=stream, frozen_fluid=True, backend="pytorch")
    assert float(st_f["vel"].abs().max().item()) == 0.0
    assert float(st_f["grid_c"].abs().max().item()) == 0.0

    # 2. no_modulator with mid_glob_weight=0.0 yields zero mid-layer plasticity & zero grid_c
    st_nm, gm_nm = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    w_nm0 = st_nm["W"].clone()
    r_nm = t4.run_t4_rollout(state=st_nm, geom=gm_nm, stream=stream, no_modulator=True, mid_glob_weight=0.0, backend="pytorch")
    assert r_nm["flow_diag"]["c_rms_mean"] == 0.0
    assert float((st_nm["W"][:, :192] - w_nm0[:, :192]).abs().max().item()) == 0.0
    assert float((st_nm["W"][:, 192:] - w_nm0[:, 192:]).abs().max().item()) > 0.0

    # 3. no_write_gate vs active write-lock changes W when fluid flows
    st_wr, gm_wr = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    st_nwr, gm_nwr = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    r_wr = t4.run_t4_rollout(state=st_wr, geom=gm_wr, stream=stream, no_write_gate=False, backend="pytorch")
    r_nwr = t4.run_t4_rollout(state=st_nwr, geom=gm_nwr, stream=stream, no_write_gate=True, backend="pytorch")
    assert r_wr["flow_diag"]["g_write_std"] > 0.01
    assert r_nwr["flow_diag"]["g_write_std"] == 0.0
    assert float((st_wr["W"] - st_nwr["W"]).abs().max().item()) > 1e-4

    # 4. no_read_gate changes h when fluid flows
    st_rd, gm_rd = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    st_nrd, gm_nrd = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    r_rd = t4.run_t4_rollout(state=st_rd, geom=gm_rd, stream=stream, no_read_gate=False, backend="pytorch")
    r_nrd = t4.run_t4_rollout(state=st_nrd, geom=gm_nrd, stream=stream, no_read_gate=True, backend="pytorch")
    assert r_rd["flow_diag"]["g_read_std"] > 0.01
    assert r_nrd["flow_diag"]["g_read_std"] == 0.0
    assert float((st_rd["h"] - st_nrd["h"]).abs().max().item()) > 1e-4


def test_t4_equivariance_and_meta4i_v3_affine_invariance_and_resume(tmp_path: Path) -> None:
    cpu = torch.device("cpu")
    raw = t4.make_t4_init_center()[None, :]
    stream = t4.build_t4_stream("ep3_a4", [101], split="dev", era_len=24, device=cpu)

    # Exact 0.0 deterministic permutation equivariance at k_end=1 (frozen_fluid)
    st_f1, gm_f1 = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    perm_mid = torch.randperm(192, generator=torch.Generator(device="cpu").manual_seed(77))
    st_f2, gm_f2 = t4.permute_t4_state_and_geom(st_f1, gm_f1, perm_mid)
    t4.run_t4_rollout(state=st_f1, geom=gm_f1, stream=stream, k_end=1, frozen_fluid=True, use_gumbel=False, backend="pytorch")
    t4.run_t4_rollout(state=st_f2, geom=gm_f2, stream=stream, k_end=1, frozen_fluid=True, use_gumbel=False, backend="pytorch")
    assert float((st_f1["h"][:, perm_mid] - st_f2["h"][:, :192]).abs().max().item()) == 0.0

    # Active Role A + Role B equivariance across 16 ticks (bounded FP32 scatter_add_ rounding)
    st_a, gm_a = t4.init_t4_batch(raw_genomes=raw, birth_seeds=[5101], device=cpu)
    st_b, gm_b = t4.permute_t4_state_and_geom(st_a, gm_a, perm_mid)

    r_a = t4.run_t4_rollout(state=st_a, geom=gm_a, stream=stream, k_end=16, use_gumbel=False, record_traces=True, backend="pytorch")
    r_b = t4.run_t4_rollout(state=st_b, geom=gm_b, stream=stream, k_end=16, use_gumbel=False, record_traces=True, backend="pytorch")
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_c"] - st_b["grid_c"]).abs().max().item()) < 1e-5
    assert float((st_a["h"][:, perm_mid] - st_b["h"][:, :192]).abs().max().item()) < 1e-4

    # Exact positive affine invariance (`1000*f + 500`) + atomic `_state.pt` resume
    def _toy_score(x: torch.Tensor) -> torch.Tensor:
        return -(x * x).mean(dim=-1)

    res_a = t4_meta_ga.run_t4_meta4i_ga(
        train_seed=0, evo_gens=4, n_pop=8, n_dev=2, raw_bound=5.0, max_lsyn=0.25, max_d=24,
        eval_dev_fn=lambda x, g: _toy_score(x),
        eval_val_fn=lambda x: (_toy_score(x), {"curl_rms": 0.1, "v_norm_mean": 0.1, "c_rms_mean": 0.1, "g_read_std": 0.1, "g_write_std": 0.1}),
        format_decoded_fn=lambda g: t4.format_decoded_t4_genome(g),
        log_every=2, state_out=None,
    )
    res_b = t4_meta_ga.run_t4_meta4i_ga(
        train_seed=0, evo_gens=4, n_pop=8, n_dev=2, raw_bound=5.0, max_lsyn=0.25, max_d=24,
        eval_dev_fn=lambda x, g: 1000.0 * _toy_score(x) + 500.0,
        eval_val_fn=lambda x: (1000.0 * _toy_score(x) + 500.0, {"curl_rms": 0.1, "v_norm_mean": 0.1, "c_rms_mean": 0.1, "g_read_std": 0.1, "g_write_std": 0.1}),
        format_decoded_fn=lambda g: t4.format_decoded_t4_genome(g),
        log_every=2, state_out=None,
    )
    ga_t = torch.tensor(res_a["best_raw_genome"], dtype=torch.float32)
    gb_t = torch.tensor(res_b["best_raw_genome"], dtype=torch.float32)
    assert float((ga_t - gb_t).abs().max().item()) < 1e-6

    ckpt_p = tmp_path / "t4_ga_state.pt"
    t4_meta_ga.run_t4_meta4i_ga(
        train_seed=0, evo_gens=2, n_pop=8, n_dev=2, raw_bound=5.0, max_lsyn=0.25, max_d=24,
        eval_dev_fn=lambda x, g: _toy_score(x),
        eval_val_fn=lambda x: (_toy_score(x), {"curl_rms": 0.1, "v_norm_mean": 0.1, "c_rms_mean": 0.1, "g_read_std": 0.1, "g_write_std": 0.1}),
        format_decoded_fn=lambda g: t4.format_decoded_t4_genome(g),
        log_every=2, state_out=ckpt_p,
    )
    res_resumed = t4_meta_ga.run_t4_meta4i_ga(
        train_seed=0, evo_gens=4, n_pop=8, n_dev=2, raw_bound=5.0, max_lsyn=0.25, max_d=24,
        eval_dev_fn=lambda x, g: _toy_score(x),
        eval_val_fn=lambda x: (_toy_score(x), {"curl_rms": 0.1, "v_norm_mean": 0.1, "c_rms_mean": 0.1, "g_read_std": 0.1, "g_write_std": 0.1}),
        format_decoded_fn=lambda g: t4.format_decoded_t4_genome(g),
        log_every=2, state_out=ckpt_p,
    )
    gr_t = torch.tensor(res_resumed["best_raw_genome"], dtype=torch.float32)
    assert float((ga_t - gr_t).abs().max().item()) < 1e-5


def test_t4_ep3_ablation_runner_and_cli_smoke(tmp_path: Path) -> None:
    cpu = torch.device("cpu")
    raw = t4.make_t4_init_center()
    ab = t4.evaluate_t4_with_ablations(
        raw_genome=raw, world_tag="ep3_a4", era_len=60,
        eval_seeds=list(t4.EVAL_WORLD_SEEDS[:3]),
        n_mid=192, k_syn=16, max_d=12, max_lsyn=0.25,
        input_mode="clamped", fluid_substeps=1, mod_steps=3,
        mid_glob_weight=0.0, eval_reps=1, device=cpu, backend="pytorch",
    )
    for k in (
        "full", "frozen_fluid", "no_read_gate", "no_write_gate",
        "no_fwd_flow", "no_modulator", "no_advect_c", "zero_force",
        "omit_ctx", "omit_cue1", "no_plasticity", "shuffled_reward", "omit_sensory",
    ):
        assert k in ab
    assert ab["omit_sensory"]["mix_exam_acc"]["mean"] == 0.0

    for w in ("ep3_a4", "mirror_a4"):
        p = subprocess.run(
            [sys.executable, "-B", str(LAB_DIR / "t4_vascular_router.py"), "--mode", "smoke", "--world", w],
            check=True, capture_output=True, text=True,
        )
        assert "T4 SMOKE PASS:" in p.stdout
        payload = json.loads(p.stdout.split("T4 SMOKE PASS:")[1].strip())
        assert payload["s_to_m_shortcuts"] == 0 and payload["omit_sensory_max"] == 0.0
