"""CPU-only unit tests for the unified `06-celltype-graph` interface and dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import torch

from experiments.celltype_graph import (
    CELLTYPE_REGISTRY,
    analyze_evolution_trends,
    compute_v2_fplast_audit,
    decode_genome,
    develop_batch,
    export_frozen_summary,
    get_arm_spec,
    get_version_adapter,
    init_genome,
    list_arms,
    list_versions,
    load_all_versions,
    load_version_dataset,
    make_zero_degenerate_genome,
    resolve_version_for_arm,
)
from experiments.celltype_graph.celltype_dashboard import generate_dashboard_html
from experiments.celltype_graph.celltype_interface import DATA_ROOT


def test_registry_and_82_arms_completeness() -> None:
    versions = list_versions()
    assert versions == ("v0", "v1", "v2", "v3", "v4", "v5")
    expected_counts = {"v0": 12, "v1": 10, "v2": 12, "v3": 24, "v4": 12, "v5": 12}
    all_arms = list_arms()
    assert len(all_arms) == 82
    seen_ids: set[str] = set()
    for vid, cnt in expected_counts.items():
        adp = get_version_adapter(vid)
        v_arms = list_arms(vid)
        assert len(v_arms) == cnt
        assert len(CELLTYPE_REGISTRY[vid].arms) == cnt
        for sp in v_arms:
            assert sp.arm_id not in seen_ids
            seen_ids.add(sp.arm_id)
            assert resolve_version_for_arm(sp.arm_id) == vid
            assert get_arm_spec(sp.arm_id).genome_dim == sp.genome_dim
            assert adp.spec.version_id == vid


def test_unified_runtime_init_decode_develop_v0_to_v5() -> None:
    reps = [
        ("a2_5type_ro4", "v0", 425),
        ("v1_bitanh_ei", "v1", 455),
        ("v2_bitanh_diff_mlp", "v2", 216),
        ("v2_postanh_state_hand", "v2", 156),
        ("v3_jelly_bitanh_diff_mlp", "v3", 210),
        ("v3_fish_lif_state_hand", "v3", 150),
        ("v4_jelly_bitanh_diff_gru2d", "v4", 183),
        ("v4_fish_lif_state_gru2d", "v4", 183),
        ("v5_jelly_bitanh_rewire", "v5", 412),
        ("v5_fish_lif_static", "v5", 412),
    ]
    for arm_id, vid, dim in reps:
        g = init_genome(arm_id)
        assert tuple(g.shape) == (dim,)
        assert bool(torch.isfinite(g).all().item())
        z = make_zero_degenerate_genome(arm_id, g)
        assert tuple(z.shape) == (dim,)
        dec = decode_genome(arm_id, g)
        assert isinstance(dec, dict) and len(dec) > 0
        dev = develop_batch(
            arm_id,
            g.unsqueeze(0),
            birth_seeds=[77],
            n_mid=32,
            device="cpu",
        )
        assert int(dev["s_to_m_shortcuts"]) == 0
        assert "nb_pk" in dev or "nb_src" in dev or "edge_src" in dev

    # V2 f_plast origin Jacobian extractor sanity
    g_v2_mlp = init_genome("v2_bitanh_diff_mlp")
    fp2 = compute_v2_fplast_audit(g_v2_mlp)
    assert fp2["has_fplast"] is True
    assert set(fp2["origin_jacobian"].keys()) == {"exc", "inhib", "mot"}
    assert all(len(v) == 4 and all(math.isfinite(x) for x in v) for v in fp2["origin_jacobian"].values())


def test_evolution_trend_auditor_four_buckets_and_deneutralization() -> None:
    v3_spec = get_version_adapter("v3").spec
    arm_mlp = get_arm_spec("v3_jelly_lif_diff_mlp")
    arm_hand = get_arm_spec("v3_jelly_bitanh_diff_hand")
    gens = [i * 10 for i in range(1, 21)]  # 20 points, mid_idx = 9

    # 1. Climbing arm: score steadily rising + active param rising
    tr_climb = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.01 + 0.005 * i for i in range(20)],
            "mean_score": [0.005 + 0.004 * i for i in range(20)],
            "lam_pre": [0.9 - 0.02 * i for i in range(20)],
        },
        arm_spec=arm_mlp,
        spec=v3_spec,
        primary_score=0.08,
        final_inhib_frac=0.25,
    )
    assert tr_climb["status"] == "climbing"

    # 2. Fake plateau: flat score, strong drift on non-neutral exc_eta_w, neutral exc_lam_w ignored for MLP!
    tr_fake = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.07 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.05 + 0.0001 * ((-1) ** i) for i in range(20)],
            "exc_lam_w": [0.1 + 0.04 * i for i in range(20)],  # neutral for MLP -> must be filtered out!
            "exc_eta_w": [0.02 + 0.01 * i for i in range(20)],  # real active drift!
        },
        arm_spec=arm_mlp,
        spec=v3_spec,
        primary_score=0.07,
        final_inhib_frac=0.30,
    )
    assert tr_fake["status"] == "fake_plateau"
    drifting_names = [d["param"] for d in tr_fake["top_drifting_params"]]
    assert "exc_eta_w" in drifting_names
    assert "exc_lam_w" not in drifting_names

    # 3. True converged when ONLY neutral param drifts (non-LIF lam_pre or extinct inhib or extinct exc)
    tr_conv = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.08 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.06 + 0.0001 * ((-1) ** i) for i in range(20)],
            "lam_pre": [0.1 + 0.04 * i for i in range(20)],       # neutral for bitanh!
            "inh_sigma_w0": [1.0 - 0.04 * i for i in range(20)],  # neutral when inhib_frac == 0!
        },
        arm_spec=arm_hand,
        spec=v3_spec,
        primary_score=0.08,
        final_inhib_frac=0.0,
        final_exc_frac=1.0,
    )
    assert tr_conv["status"] == "converged"
    assert tr_conv["top_drifting_params"] == []

    # 3b. Extinct Exc (100% Inhib) must filter exc_* neutral drift
    arm_v4 = get_arm_spec("v4_jelly_bitanh_diff_gru2d")
    v4_spec = get_version_adapter("v4").spec
    tr_conv_exc0 = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.11 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.09 + 0.0001 * ((-1) ** i) for i in range(20)],
            "exc_s_W": [0.45 - 0.01 * i for i in range(20)],      # neutral when exc_frac == 0!
            "exc_b_zW": [-3.0 + 0.2 * i for i in range(20)],      # neutral when exc_frac == 0!
        },
        arm_spec=arm_v4,
        spec=v4_spec,
        primary_score=0.11,
        final_inhib_frac=1.0,
        final_exc_frac=0.0,
    )
    assert tr_conv_exc0["status"] == "converged"
    assert tr_conv_exc0["top_drifting_params"] == []

    # 3c. V5 extinct Inhib / Exc must filter neutral 4-GLU norms & total glu4_norm
    arm_v5 = get_arm_spec("v5_fish_lif_rewire")
    v5_spec = get_version_adapter("v5").spec
    tr_v5_inh0 = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.06 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.04 + 0.0001 * ((-1) ** i) for i in range(20)],
            "glu4_inhib_norm": [10.0 + 4.0 * i for i in range(20)],
            "glu4_norm": [12.0 + 3.5 * i for i in range(20)],
        },
        arm_spec=arm_v5,
        spec=v5_spec,
        primary_score=0.06,
        final_inhib_frac=0.0,
        final_exc_frac=1.0,
    )
    assert tr_v5_inh0["status"] == "converged"
    assert tr_v5_inh0["top_drifting_params"] == []

    tr_v5_exc0 = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.06 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.04 + 0.0001 * ((-1) ** i) for i in range(20)],
            "glu4_exc_norm": [10.0 + 4.0 * i for i in range(20)],
            "glu4_norm": [12.0 + 3.5 * i for i in range(20)],
        },
        arm_spec=arm_v5,
        spec=v5_spec,
        primary_score=0.06,
        final_inhib_frac=1.0,
        final_exc_frac=0.0,
    )
    assert tr_v5_exc0["status"] == "converged"
    assert tr_v5_exc0["top_drifting_params"] == []

    # 4. Stuck on baseline
    tr_stuck = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.002 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [-0.001 + 0.0001 * ((-1) ** i) for i in range(20)],
        },
        arm_spec=arm_hand,
        spec=v3_spec,
        primary_score=0.002,
        final_inhib_frac=0.5,
    )
    assert tr_stuck["status"] == "stuck"


def test_synthetic_loader_summary_and_dashboard_html(tmp_path: Path) -> None:
    runs = tmp_path / "v3_runs"
    runs.mkdir(parents=True)
    arm = "v3_jelly_bitanh_diff_mlp"
    gen_log = [
        {
            "gen": g,
            "sec_per_gen": 0.8,
            "mean_score": 0.01 * (g / 10.0),
            "elite_ema": 0.012 * (g / 10.0),
            "best_cur": 0.015 * (g / 10.0),
            "pop_abs_max": 12.0 + 0.2 * g,
            "global_std": 0.9,
            "exc_eta_w": 0.05 + 0.01 * g,
            "node_frac": [0.55, 0.45],
        }
        for g in (1, 5, 10, 15, 20, 25, 30, 35)
    ]
    res_payload = {
        "arm": arm,
        "train_seed": 0,
        "j_life": 0.115,
        "eval_7200": {
            "j_life": {"mean": 0.115, "std": 0.01},
            "s0_score": {"mean": 0.12, "std": 0.01},
            "s1_score": {"mean": 0.12, "std": 0.01},
            "s2_score": {"mean": 0.10, "std": 0.01},
            "min_season": {"mean": 0.09, "std": 0.01},
            "revisit_240": {"mean": 0.08, "std": 0.01},
            "clear_score": {"mean": 0.12, "std": 0.01},
            "fog_score": {"mean": 0.11, "std": 0.01},
        },
        "world_means": {"j_life": [0.11, 0.12]},
        "node_frac": [0.55, 0.45],
        "live_stats": {"alive_frac": 1.0, "firing_density": 0.98, "always_1_frac": 0.0},
        "adult_convergence": [
            {
                "seg": s,
                "t_start": s * 600,
                "t_end": (s + 1) * 600,
                "seg_score": 0.10,
                "w_mid_mean_abs": 0.40,
                "w_mid_max_abs": 2.0,
                "w_mot_mean_abs": 0.20,
                "w_mot_max_abs": 0.5,
                "dw_seg_mean_abs": 0.50,
                "dw_seg_max_abs": 1.2,
            }
            for s in range(12)
        ],
        "ablations": {
            "no_plast": {"j_life": -0.02, "delta": -0.135, "p_exact": 2e-6},
            "omit_ctx": {"j_life": 0.11, "delta": -0.005, "p_exact": 0.30},
        },
        "f_plast_audit": {
            "plast_mode": "mlp",
            "has_fplast": True,
            "base_norm": 6.0,
            "eff_type_diff_ratio": 0.20,
            "origin_jacobian": {"exc": [-3.0, 1.5, -2.0, -4.0], "inhib": [-3.0, 1.0, -2.0, -3.5]},
        },
        "train_log": {"gen_log": gen_log, "dyn_dev_trace": [0.02 * i for i in range(10)]},
    }
    (runs / f"{arm}_s0_results.json").write_text(json.dumps(res_payload), encoding="utf-8")
    traj_payload = {
        "schema": "v3_traj_v1",
        "world_seeds": [5201, 5202],
        "polarities": [1.0, -1.0],
        "stride": 12,
        "total_ticks": 120,
        "data": {
            "x": [[0.1 * i for i in range(10)], [0.0 for _ in range(10)]],
            "y": [[0.0 for _ in range(10)], [0.0 for _ in range(10)]],
            "th": [[0.0 for _ in range(10)], [0.0 for _ in range(10)]],
            "cx": [[[0.2, -0.2, 0.5, -0.5, 0.4, -0.4] for _ in range(10)] for _ in range(2)],
            "cy": [[[0.2, -0.2, -0.5, 0.5, 0.0, 0.0] for _ in range(10)] for _ in range(2)],
            "E": [[[0.9] * 6 for _ in range(10)] for _ in range(2)],
            "v_fog": [[1.0 for _ in range(10)] for _ in range(2)],
            "u_season": [[1.0 for _ in range(10)] for _ in range(2)],
            "r": [[0.05 for _ in range(10)] for _ in range(2)],
        },
    }
    (runs / f"{arm}_s0_traj.json").write_text(json.dumps(traj_payload), encoding="utf-8")

    ds_v3 = load_version_dataset("v3", runs_dir=runs, traj_stride_downsample=1)
    assert ds_v3["overview"]["n_arms"] == 1
    assert ds_v3["arms"][0]["adult_summary"]["regime"] == "healthy"
    assert ds_v3["arms"][0]["kinematics"] is not None

    bundle = {"schema": "celltype_graph_unified_v1", "version_order": ["v3"], "versions": {"v3": ds_v3}}
    html_out = generate_dashboard_html(bundle, tmp_path / "dash.html")
    sum_out = export_frozen_summary(bundle, tmp_path / "summary.json")
    html_txt = html_out.read_text(encoding="utf-8")
    assert len(re.findall(r"https?://", html_txt)) == 0
    assert "</script>" in html_txt
    assert 'version_id === "v3"' not in html_txt
    assert arm in html_txt
    sum_json = json.loads(sum_out.read_text(encoding="utf-8"))
    assert sum_json["versions"]["v3"]["arms"][0]["primary_score"] == 0.115
    assert "causal_counts" in ds_v3["overview"]
    assert ds_v3["arms"][0]["display_metrics"]["config_chips"][:2] == ["210D", "jelly"]

    # Synthetic V4 adapter & loader smoke + 2D GRU dashboard rendering check
    runs_v4 = tmp_path / "v4_runs"
    runs_v4.mkdir(parents=True)
    arm_v4 = "v4_jelly_bitanh_diff_gru2d"
    res_v4 = dict(res_payload)
    res_v4["arm"] = arm_v4
    res_v4["node_frac"] = [0.0, 1.0]
    res_v4["gru2d_audit"] = {
        "plast_mode": "gru2d",
        "gru_norm": 4.2,
        "dominant_type": "inhib",
        "quadrant_three_factor_score": 0.65,
        "e_channel_hebb_corr": 0.42,
        "reset_at_reward": {"z_e_idle_r0": 0.12, "z_e_reward_abs02": 0.68},
        "rollout_gate_quantiles": {
            "inhib": {
                g: {"p10": 0.1, "med": 0.5, "p90": 0.9}
                for g in ("z_e", "z_W", "r_e", "r_W")
            }
        },
    }
    res_v4["milestone_evals"] = {"1280": {"j_life": 0.108}}
    res_v4.pop("f_plast_audit", None)
    (runs_v4 / f"{arm_v4}_s0_results.json").write_text(json.dumps(res_v4), encoding="utf-8")
    ds_v4 = load_version_dataset("v4", runs_dir=runs_v4, include_trajectories=False)
    assert ds_v4["overview"]["n_arms"] == 1
    assert ds_v4["arms"][0]["display_metrics"]["config_chips"] == ["183D", "jelly", "bitanh", "diff", "gru2d"]
    assert ds_v4["arms"][0]["f_plast"]["gru_norm"] == 4.2
    assert ds_v4["arms"][0]["f_plast"]["dominant_type"] == "inhib"
    assert ds_v4["arms"][0]["submetrics"]["j_life_1280"] == 0.108

    bundle_v4 = {"schema": "celltype_graph_unified_v1", "version_order": ["v4"], "versions": {"v4": ds_v4}}
    html_v4_txt = generate_dashboard_html(bundle_v4, tmp_path / "dash_v4.html").read_text(encoding="utf-8")
    assert "原味 2D GRU 突触四门分位数与主导型机理审计" in html_v4_txt
    assert "e_mid_mean_abs" in html_v4_txt


    # Synthetic V5 adapter & loader smoke + 4-GLU / rewire dashboard rendering check
    runs_v5 = tmp_path / "v5_runs"
    runs_v5.mkdir(parents=True)
    arm_v5 = "v5_fish_bitanh_rewire"
    res_v5 = json.loads(json.dumps(res_payload))
    res_v5["arm"] = arm_v5
    res_v5["node_frac"] = [0.7, 0.3]
    res_v5["live_stats"] = {
        "alive_frac": 1.0,
        "firing_density": 0.91,
        "always_1_frac": 0.0,
        "rewire_cnt": 14.5,
        "rewire_to_active": 5.25,
        "rewire_to_active_rate": 0.362,
        "active_pos": 0.61,
        "silent_zero": 0.39,
    }
    for seg in res_v5["adult_convergence"]:
        seg["active_pos_frac"] = 0.62
        seg["silent_zero_frac"] = 0.38
        seg["rewire_cnt"] = 2.0
        seg["rewire_to_active"] = 1.0
        seg["g0_mean"] = 0.12
        seg["g1_mean"] = -0.09
    res_v5["glu4_audit"] = {
        "plast_mode": "glu4",
        "glu4_norm": 6.4,
        "film_norm": 1.8,
        "dominant_type": "exc",
        "quadrant_three_factor_score": 0.71,
        "e_channel_hebb_corr": 0.55,
        "reset_at_modulator": {"clear_trace_on_mod": 0.34},
        "rollout_gate_quantiles": {
            "exc": {g: {"p10": 0.15, "med": 0.55, "p90": 0.88} for g in ("f_e", "f_W", "i_e", "i_W")}
        },
        "rewire_live_summary": {"rewire_cnt": 14.5, "rewire_to_active_rate": 0.362},
    }
    res_v5["broadcast_audit"] = {
        "nuclei_audit": {"film_inter_nuc_std": 0.145},
        "xcorr_audit": {"g0_vs_r_env": {"lag0": 0.27}},
    }
    res_v5["milestone_evals"] = {"1280": {"j_life": 0.132}}
    res_v5.pop("f_plast_audit", None)
    (runs_v5 / f"{arm_v5}_s0_results.json").write_text(json.dumps(res_v5), encoding="utf-8")
    ds_v5 = load_version_dataset("v5", runs_dir=runs_v5, include_trajectories=False)
    assert ds_v5["overview"]["n_arms"] == 1
    assert ds_v5["arms"][0]["display_metrics"]["config_chips"] == ["412D", "fish", "bitanh", "state", "glu4", "rewire", "wall_2x4", "fixed"]
    assert ds_v5["arms"][0]["f_plast"]["glu4_norm"] == 6.4
    assert ds_v5["arms"][0]["live"]["rewire_cnt"] == 14.5
    assert ds_v5["arms"][0]["submetrics"]["j_life_1280"] == 0.132

    bundle_v5 = {"schema": "celltype_graph_unified_v1", "version_order": ["v5"], "versions": {"v5": ds_v5}}
    html_v5_txt = generate_dashboard_html(bundle_v5, tmp_path / "dash_v5.html").read_text(encoding="utf-8")
    assert "双型 4-GLU + u_rew 四门分位数与核团广播审计" in html_v5_txt
    assert "active_pos_frac" in html_v5_txt


def test_real_archive_v0_to_v4_if_present() -> None:
    if not (DATA_ROOT / "v3_g4_runs" / "celltype_v3_g4_summary.json").is_file():
        return
    ds = load_all_versions(include_trajectories=True, traj_stride_downsample=6)
    has_v4 = (DATA_ROOT / "v4_g4_runs" / "celltype_v4_g4_summary.json").is_file()
    has_v5 = (DATA_ROOT / "v5_g4_runs" / "celltype_v5_g4_summary.json").is_file()
    expected_order = ["v0", "v1", "v2", "v3"]
    if has_v4:
        expected_order.append("v4")
    if has_v5:
        expected_order.append("v5")
    assert ds["version_order"] == expected_order
    assert ds["versions"]["v0"]["overview"]["n_arms"] == 12
    assert ds["versions"]["v1"]["overview"]["n_arms"] == 10
    assert ds["versions"]["v2"]["overview"]["n_arms"] == 12
    assert ds["versions"]["v3"]["overview"]["n_arms"] == 24

    # Uniform schema checks across ALL present versions
    for vid in expected_order:
        vd = ds["versions"][vid]
        sp = vd["spec"]
        ov = vd["overview"]
        assert sp["world_kind"] in ("ep3", "pond")
        assert isinstance(sp["stage_labels"], list) and len(sp["stage_labels"]) == 3
        assert set(ov["causal_counts"].keys()) == {"no_plast_pass", "shuf_rew_pass", "omit_ctx_pass"}
        for a in vd["arms"]:
            dm = a["display_metrics"]
            assert isinstance(dm["config_chips"], list) and len(dm["config_chips"]) >= 4
            assert isinstance(dm["stages"], list) and len(dm["stages"]) == 3
            assert "aux_primary" in dm and "aux_secondary" in dm
            if a["extra_exams"] is not None:
                es = a["extra_summary"]
                assert es is not None
                assert set(es["brain_scaling"].keys()) == {"384", "768", "1152"}
                assert isinstance(es["extra_cols"], list) and len(es["extra_cols"]) == 3

    # V2 config chips must explicitly retain mlp / hand plasticity label
    v2_chips = ds["versions"]["v2"]["arms"][0]["display_metrics"]["config_chips"]
    assert "mlp" in v2_chips or "hand" in v2_chips

    # V0 never recorded firing_density or s2m_total_active -> must stay None (never fake 0)
    v0_arm0 = ds["versions"]["v0"]["arms"][0]
    assert v0_arm0["live"]["has_live_diag"] is False
    assert v0_arm0["live"]["firing_density"] is None
    assert v0_arm0["live"]["always_1_frac"] is None
    assert v0_arm0["live"]["s2m_total_active"] is None

    v3_top = ds["versions"]["v3"]["arms"][0]
    assert v3_top["arm"] == "v3_jelly_bitanh_diff_mlp"
    assert abs(v3_top["primary_score"] - 0.12037) < 1e-4
    assert v3_top["adult_summary"]["regime"] == "healthy"
    assert v3_top["kinematics"]["orthokinesis_ratio"] > 2.0

    if has_v4:
        v4_d = ds["versions"]["v4"]
        assert v4_d["overview"]["n_arms"] == 12
        assert v4_d["overview"]["causal_counts"]["no_plast_pass"] == 12
        assert v4_d["overview"]["causal_counts"]["shuf_rew_pass"] == 12
        v4_top = v4_d["arms"][0]
        assert v4_top["arm"] == "v4_jelly_bitanh_state_gru2d"
        assert abs(v4_top["primary_score"] - 0.15657) < 1e-4
        assert v4_top["f_plast"]["dominant_type"] == "inhib"
        assert v4_top["extra_summary"] is not None
        v4_2 = v4_d["arms"][1]
        assert v4_2["arm"] == "v4_jelly_bitanh_diff_gru2d"
        assert v4_2["live"]["exc_pct"] == 0.0
        assert v4_2["trend_audit"]["status"] == "converged"

    if has_v5:
        v5_d = ds["versions"]["v5"]
        assert v5_d["overview"]["n_arms"] == 12
        assert v5_d["overview"]["causal_counts"]["shuf_rew_pass"] >= 1
        v5_top = v5_d["arms"][0]
        assert v5_top["arm"] == "v5_fish_lif_rewire"
        assert abs(v5_top["primary_score"] - 0.05454) < 1e-4
        assert v5_top["trend_audit"]["status"] == "climbing"
        assert v5_top["adult_summary"]["regime"] == "healthy"
        assert v5_top["kinematics"]["orthokinesis_ratio"] > 2.0
        assert v5_top["extra_summary"] is not None
        drift_names = [d["param"] for d in v5_top["trend_audit"]["top_drifting_params"]]
        assert "glu4_norm" not in drift_names
        assert "glu4_inhib_norm" not in drift_names
