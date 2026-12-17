"""Offline CPU unit tests for `experiments.evo.dashboard` (`interface` and modular `builder`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil

import pytest
import torch

from experiments.evo.dashboard import builder
from experiments.evo.dashboard.interface import (
    CELLTYPE_REGISTRY,
    DATA_ROOT,
    FROZEN_SUMMARY_PATH,
    _classify_adult_regime,
    _spearman_rho,
    analyze_evolution_trends,
    canonical_82_sha256,
    compute_v2_fplast_audit,
    decode_genome,
    develop_batch,
    export_frozen_summary,
    extract_canonical_82_baseline,
    get_arm_spec,
    get_version_adapter,
    init_genome,
    list_arms,
    list_versions,
    load_all_versions,
    load_spec_catalogs,
    load_version_dataset,
    make_zero_degenerate_genome,
    resolve_version_for_arm,
)


def _extract_embedded_json(html_txt: str) -> dict:
    m = re.search(
        r'<script\s+id="unifiedData"\s+type="application/json">(.*?)</script>',
        html_txt,
        flags=re.DOTALL,
    )
    assert m is not None, "Missing embedded #unifiedData JSON script tag"
    raw_json = m.group(1).replace("<\\/", "</")
    return json.loads(raw_json)


def _assert_valid_modular_html(html_txt: str) -> dict:
    assert "<!DOCTYPE html>" in html_txt
    assert len(re.findall(r"https?://", html_txt)) == 0
    assert '<script src="http' not in html_txt
    assert '<link href="http' not in html_txt
    assert "</script>" in html_txt

    for container_id in (
        'id="page-overview"',
        'id="page-brain"',
        'id="page-ops"',
        'id="page-world"',
        'id="overviewKpiGrid"',
        'id="ovLbTable"',
        'id="brainSpecCard"',
        'id="opsSpecCard"',
        'id="opsGaNaturalCard"',
        'id="worldSpecCard"',
        'id="worldPondSection"',
    ):
        assert container_id in html_txt, f"Missing modular container node {container_id}"

    for fn_name in (
        "renderOverviewPage",
        "renderBrainPage",
        "renderOpsPage",
        "renderWorldPage",
        "initDashboard",
    ):
        assert fn_name in html_txt, f"Missing modular JS renderer {fn_name}"

    return _extract_embedded_json(html_txt)


def test_registry_82_arms_plus_v51_and_spec_catalogs() -> None:
    versions = list_versions()
    assert versions == ("v0", "v1", "v2", "v3", "v4", "v5", "v51", "v52")
    expected_counts = {"v0": 12, "v1": 10, "v2": 12, "v3": 24, "v4": 12, "v5": 12, "v51": 2, "v52": 2}
    all_arms = list_arms()
    assert len(all_arms) == 86

    v0_v5_arms = [a for a in all_arms if a.version_id not in ("v51", "v52")]
    assert len(v0_v5_arms) == 82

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
            assert sp.brain_id != ""
            assert sp.world_id != ""
            assert sp.op_id != ""

    cats = load_spec_catalogs()
    assert len(cats["brains"]) >= 11
    assert len(cats["worlds"]) >= 13
    assert len(cats["ops"]) >= 6
    for bid in ("celltype_v0", "celltype_v3", "celltype_v5", "mac_ns_v10a", "minimal_compact"):
        assert bid in cats["brains"]
    for wid in ("pond_v3", "pond_v5", "pond_homeostat", "pond_satiety", "ep3_a4", "compositional_causal"):
        assert wid in cats["worlds"]
    for oid in ("ga_natural", "ga_spatial", "meta4i_v3", "textbook_ga", "shade_speciated", "es_nes"):
        assert oid in cats["ops"]


def test_unified_runtime_init_decode_develop_v0_to_v51() -> None:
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
        ("v51_fish_postanh_rewire", "v51", 412),
        ("v51_fish_lif_rewire", "v51", 412),
        ("v52_fish_postanh_rewire", "v52", 412),
        ("v52_fish_lif_rewire", "v52", 412),
    ]
    for arm_id, vid, dim in reps:
        g = init_genome(arm_id, version=vid)
        assert tuple(g.shape) == (dim,)
        assert bool(torch.isfinite(g).all().item())
        z = make_zero_degenerate_genome(arm_id, g, version=vid)
        assert tuple(z.shape) == (dim,)
        dec = decode_genome(arm_id, g, version=vid)
        assert isinstance(dec, dict) and len(dec) > 0
        dev = develop_batch(
            arm_id,
            g.unsqueeze(0),
            birth_seeds=[77],
            n_mid=32,
            device="cpu",
            version=vid,
        )
        assert int(dev["s_to_m_shortcuts"]) == 0
        assert "nb_pk" in dev or "nb_src" in dev or "edge_src" in dev

    g_v2_mlp = init_genome("v2_bitanh_diff_mlp")
    fp2 = compute_v2_fplast_audit(g_v2_mlp)
    assert fp2["has_fplast"] is True
    assert set(fp2["origin_jacobian"].keys()) == {"exc", "inhib", "mot"}
    assert all(len(v) == 4 and all(math.isfinite(x) for x in v) for v in fp2["origin_jacobian"].values())

    g_v2_hand = init_genome("v2_postanh_state_hand")
    fp2_h = compute_v2_fplast_audit(g_v2_hand)
    assert fp2_h["has_fplast"] is False


def test_evolution_trend_auditor_deneutralization_and_adult_regimes() -> None:
    assert abs(_spearman_rho([1.0, 2.0, 3.0, 4.0, 5.0]) - 1.0) < 1e-6
    assert abs(_spearman_rho([5.0, 4.0, 3.0, 2.0, 1.0]) + 1.0) < 1e-6
    assert _spearman_rho([1.0, 1.0, 1.0, 1.0]) == 0.0
    assert _spearman_rho([1.0, 2.0, 3.0]) == 0.0

    v3_spec = get_version_adapter("v3").spec
    arm_mlp = get_arm_spec("v3_jelly_lif_diff_mlp")
    arm_hand = get_arm_spec("v3_jelly_bitanh_diff_hand")
    gens = [i * 10 for i in range(1, 21)]

    # 1. Climbing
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

    # 2. Fake plateau: neutral exc_lam_w ignored for MLP, active exc_eta_w kept
    tr_fake = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.07 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.05 + 0.0001 * ((-1) ** i) for i in range(20)],
            "exc_lam_w": [0.1 + 0.04 * i for i in range(20)],
            "exc_eta_w": [0.02 + 0.01 * i for i in range(20)],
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

    # 3. Converged when ONLY neutral params drift (non-LIF lam_pre or extinct Inhib)
    tr_conv = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.08 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.06 + 0.0001 * ((-1) ** i) for i in range(20)],
            "lam_pre": [0.1 + 0.04 * i for i in range(20)],
            "inh_sigma_w0": [1.0 - 0.04 * i for i in range(20)],
        },
        arm_spec=arm_hand,
        spec=v3_spec,
        primary_score=0.08,
        final_inhib_frac=0.0,
        final_exc_frac=1.0,
    )
    assert tr_conv["status"] == "converged"
    assert tr_conv["top_drifting_params"] == []

    # 3b. Extinct Exc (100% Inhib) filters exc_* neutral drift
    arm_v4 = get_arm_spec("v4_jelly_bitanh_diff_gru2d")
    v4_spec = get_version_adapter("v4").spec
    tr_conv_exc0 = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.11 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.09 + 0.0001 * ((-1) ** i) for i in range(20)],
            "exc_s_W": [0.45 - 0.01 * i for i in range(20)],
            "exc_b_zW": [-3.0 + 0.2 * i for i in range(20)],
        },
        arm_spec=arm_v4,
        spec=v4_spec,
        primary_score=0.11,
        final_inhib_frac=1.0,
        final_exc_frac=0.0,
    )
    assert tr_conv_exc0["status"] == "converged"
    assert tr_conv_exc0["top_drifting_params"] == []

    # 3c. V5 / V5.1 symmetric extinction filtering for 4-GLU norms & total glu4_norm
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

    # 3d. When both Exc and Inhib are alive on V5.1 LIF, active glu4_exc_norm + lam_pre drift triggers fake_plateau
    arm_v51_lif = get_arm_spec("v51_fish_lif_rewire")
    v51_spec = get_version_adapter("v51").spec
    tr_v51_alive = analyze_evolution_trends(
        gens,
        {
            "elite_ema": [0.07 + 0.0001 * ((-1) ** i) for i in range(20)],
            "mean_score": [0.05 + 0.0001 * ((-1) ** i) for i in range(20)],
            "glu4_exc_norm": [3.0 + 0.5 * i for i in range(20)],
            "lam_pre": [0.2 + 0.03 * i for i in range(20)],
        },
        arm_spec=arm_v51_lif,
        spec=v51_spec,
        primary_score=0.07,
        final_inhib_frac=0.25,
        final_exc_frac=0.75,
    )
    assert tr_v51_alive["status"] == "fake_plateau"
    alive_drifts = [d["param"] for d in tr_v51_alive["top_drifting_params"]]
    assert "glu4_exc_norm" in alive_drifts and "lam_pre" in alive_drifts

    # 4. Stuck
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

    # Adult state classification regimes
    assert _classify_adult_regime([])["regime"] == "none"
    assert _classify_adult_regime(
        [{"w_mid_mean_abs": 0.4, "w_mid_max_abs": 2.0, "w_mot_max_abs": 1.0, "dw_seg_mean_abs": 0.5}] * 4
    )["regime"] == "healthy"
    assert _classify_adult_regime(
        [{"w_mid_mean_abs": 12.0, "w_mid_max_abs": 20.0, "w_mot_max_abs": 1.0, "dw_seg_mean_abs": 0.5}]
    )["regime"] == "explosion"
    assert _classify_adult_regime(
        [
            {"w_mid_mean_abs": 0.2, "w_mid_max_abs": 0.5, "w_mot_max_abs": 0.4, "dw_seg_mean_abs": 0.5},
            {"w_mid_mean_abs": 0.2, "w_mid_max_abs": 0.5, "w_mot_max_abs": 0.4, "dw_seg_mean_abs": 1e-6},
        ]
    )["regime"] == "early_freeze"


def _make_base_pond_res(arm: str) -> dict:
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
    return {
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


def _assert_orthogonal_domain_split(rec: dict, *, brain_id: str, world_id: str, op_id: str) -> None:
    assert rec["brain_id"] == brain_id
    assert rec["world_id"] == world_id
    assert rec["op_id"] == op_id
    assert isinstance(rec.get("brain_data"), dict)
    assert isinstance(rec.get("ops_data"), dict)
    assert isinstance(rec.get("world_data"), dict)
    assert rec["brain_data"]["brain_id"] == brain_id
    assert rec["ops_data"]["op_id"] == op_id
    assert rec["world_data"]["world_id"] == world_id
    assert "ablations_brain" in rec["brain_data"]
    assert "trend_audit" in rec["ops_data"]
    assert "ga_natural" in rec["ops_data"]
    assert "ablations_world" in rec["world_data"]
    assert "submetrics" in rec["world_data"]


def test_synthetic_v3_v4_v5_loader_domain_split_and_modular_html(tmp_path: Path) -> None:
    runs = tmp_path / "v3_runs"
    runs.mkdir(parents=True)
    arm = "v3_jelly_bitanh_diff_mlp"
    res_payload = _make_base_pond_res(arm)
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
    rec_v3 = ds_v3["arms"][0]
    assert rec_v3["adult_summary"]["regime"] == "healthy"
    assert rec_v3["kinematics"] is not None
    assert "causal_counts" in ds_v3["overview"]
    assert rec_v3["display_metrics"]["config_chips"][:2] == ["210D", "jelly"]
    _assert_orthogonal_domain_split(rec_v3, brain_id="celltype_v3", world_id="pond_v3", op_id="meta4i_v3")
    assert "no_plast" in rec_v3["brain_data"]["ablations_brain"]
    assert "omit_ctx" in rec_v3["world_data"]["ablations_world"]

    bundle_v3 = {
        "schema": "celltype_graph_unified_v1",
        "version_order": ["v3"],
        "versions": {"v3": ds_v3},
        "catalogs": load_spec_catalogs(),
    }
    html_out = builder.generate_dashboard_html(bundle_v3, tmp_path / "dash.html")
    sum_out = export_frozen_summary(bundle_v3, tmp_path / "summary.json")
    html_txt = html_out.read_text(encoding="utf-8")
    embedded = _assert_valid_modular_html(html_txt)
    assert embedded["version_order"] == ["v3"]
    assert arm in html_txt
    assert 'version_id === "v3"' not in html_txt
    sum_json = json.loads(sum_out.read_text(encoding="utf-8"))
    assert sum_json["versions"]["v3"]["arms"][0]["primary_score"] == 0.115

    # Synthetic V4 + 2D GRU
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
            "inhib": {g: {"p10": 0.1, "med": 0.5, "p90": 0.9} for g in ("z_e", "z_W", "r_e", "r_W")}
        },
    }
    res_v4["milestone_evals"] = {"1280": {"j_life": 0.108}}
    res_v4.pop("f_plast_audit", None)
    (runs_v4 / f"{arm_v4}_s0_results.json").write_text(json.dumps(res_v4), encoding="utf-8")
    ds_v4 = load_version_dataset("v4", runs_dir=runs_v4, include_trajectories=False)
    assert ds_v4["overview"]["n_arms"] == 1
    rec_v4 = ds_v4["arms"][0]
    assert rec_v4["display_metrics"]["config_chips"] == ["183D", "jelly", "bitanh", "diff", "gru2d"]
    assert rec_v4["f_plast"]["gru_norm"] == 4.2
    assert rec_v4["f_plast"]["dominant_type"] == "inhib"
    assert rec_v4["submetrics"]["j_life_1280"] == 0.108
    _assert_orthogonal_domain_split(rec_v4, brain_id="celltype_v4", world_id="pond_v3", op_id="meta4i_v3")

    bundle_v4 = {"schema": "celltype_graph_unified_v1", "version_order": ["v4"], "versions": {"v4": ds_v4}, "catalogs": load_spec_catalogs()}
    html_v4_txt = builder.build_dashboard_html(bundle_v4)
    _assert_valid_modular_html(html_v4_txt)
    assert "V4 原味 2D GRU 四门分位数解析" in html_v4_txt
    assert "e_mid_mean_abs" in html_v4_txt

    # Synthetic V5 + 4-GLU / rewire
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
    rec_v5 = ds_v5["arms"][0]
    assert rec_v5["display_metrics"]["config_chips"] == ["412D", "fish", "bitanh", "state", "glu4", "rewire", "wall_2x4", "fixed"]
    assert rec_v5["f_plast"]["glu4_norm"] == 6.4
    assert rec_v5["live"]["rewire_cnt"] == 14.5
    assert rec_v5["submetrics"]["j_life_1280"] == 0.132
    _assert_orthogonal_domain_split(rec_v5, brain_id="celltype_v5", world_id="pond_v5", op_id="meta4i_v3")

    bundle_v5 = {"schema": "celltype_graph_unified_v1", "version_order": ["v5"], "versions": {"v5": ds_v5}, "catalogs": load_spec_catalogs()}
    html_v5_txt = builder.build_dashboard_html(bundle_v5)
    _assert_valid_modular_html(html_v5_txt)
    assert "V5/V5.1 双型 4-GLU + FiLM 分化与四门分位数" in html_v5_txt
    assert "active_pos_frac" in html_v5_txt


def test_synthetic_v51_homeostat_ga_natural_and_evo_custom_loader(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v51_runs"
    (v51_dir / "eval").mkdir(parents=True)
    (v51_dir / "train_logs").mkdir(parents=True)
    (v51_dir / "extra").mkdir(parents=True)

    arms_scores = [
        ("v51_fish_postanh_rewire", 0.058),
        ("v51_fish_lif_rewire", 0.084),
    ]
    for idx, (arm, j_val) in enumerate(arms_scores):
        tlog_payload = {
            "v51_arm": arm,
            "train_seed": 0,
            "ga_version": "ga_natural",
            "optimizer": "ga_natural",
            "grid_shape": [8, 24],
            "n_pop": 192,
            "evo_gens": 5120,
            "tau_life": 25.0,
            "cross_mean": 3.0,
            "meta_tau": 0.15,
            "beta_fit": 2.5,
            "neighbor_repl_r": 1.5,
            "train_sec": 987.6 + idx,
            "mean_sec_per_gen": 0.19,
            "init_best_dyn_dev": 0.004,
            "final_val_dev_score": j_val,
            "final_meta_means": {"l_geo": 1.45, "l_gen": 0.28, "p_mut": 0.015, "sigma_mut": 0.22, "nu_tail": 5.2},
            "final_meta_stds": {"l_geo": 0.18, "l_gen": 0.05, "p_mut": 0.004, "sigma_mut": 0.04, "nu_tail": 1.1},
            "dyn_dev_trace": [0.005 * (k + 1) for k in range(8)],
            "gen_log": [
                {
                    "gen": g,
                    "mean_score": 0.008 * (k + 1),
                    "elite_ema": 0.010 * (k + 1),
                    "best_cur": 0.012 * (k + 1),
                    "mean_age": 3.5 + 0.1 * k,
                    "mortality_cnt": 4 + (k % 3),
                    "child_win_cnt": 18 - k,
                    "nuc_ent": 0.82,
                    "meta_means": {
                        "l_geo": 1.40 + 0.01 * k,
                        "l_gen": 0.25 + 0.005 * k,
                        "p_mut": 0.015,
                        "sigma_mut": 0.22,
                        "nu_tail": 5.0 + 0.05 * k,
                    },
                    "meta_stds": {"l_geo": 0.2, "l_gen": 0.05, "p_mut": 0.004, "sigma_mut": 0.03, "nu_tail": 1.0},
                }
                for k, g in enumerate((1, 640, 1280, 1920, 2560, 3200, 3840, 5120))
            ],
        }
        (v51_dir / "train_logs" / f"{arm}_s0.json").write_text(json.dumps(tlog_payload), encoding="utf-8")

        eval_payload = {
            "arm": arm,
            "seed": 0,
            "eval_gen": 5120,
            "total_ticks": 7200,
            "baseline": {
                "J_life": j_val,
                "s0_score": j_val + 0.006,
                "s1_score": j_val - 0.004,
                "min_season_score": j_val - 0.004,
                "rev240_score": j_val - 0.009,
                "mean_min_reserve": 0.56 + 0.04 * idx,
                "mean_reserve_balance": 0.89 + 0.02 * idx,
                "bloat_total": 0.14 - 0.03 * idx,
                "need_switches": 18.0 + 2.0 * idx,
                "need_match_selectivity": 0.42 + 0.12 * idx,
                "patches_depleted": 14.0,
                "mean_speed": 0.021,
                "wall_frac": 0.03,
                "effort_mean": 0.0011,
                "mot_sat_frac": 0.05,
                "food_sum": 12.5,
                "pois_sum": 2.1,
            },
            "ablations": {
                "no_plast": {"abl_j_life": 0.01, "delta_j_life": j_val - 0.01, "p_exact": 1e-4, "p_holm": 1e-3},
                "omit_body": {"abl_j_life": 0.02, "delta_j_life": j_val - 0.02, "p_exact": 2e-4, "p_holm": 2e-3},
                "zero_h_mid": {"abl_j_life": 0.03, "delta_j_life": j_val - 0.03, "p_exact": 5e-4, "p_holm": 4e-3},
            },
            "live_diagnostics": {
                "node_frac": [0.72, 0.28],
                "s2m_total_active": 320,
                "live_stats": {"alive_frac": 1.0, "firing_density": 0.88, "always_1_frac": 0.01, "rewire_cnt": 16.0},
            },
            "glu4_audit": {
                "plast_mode": "glu4",
                "glu4_norm": 5.9,
                "film_norm": 1.6,
                "dominant_type": "exc",
                "quadrant_three_factor_score": 0.68,
                "e_channel_hebb_corr": 0.52,
            },
            "broadcast_audit": {"nuclei_audit": {"nuc_ent": 0.82, "film_inter_nuc_std": 0.13}},
            "adult_convergence": {
                "total_ticks": 7200,
                "n_worlds": 2,
                "final_dw_from_init": 0.08,
                "final_nb_changed_frac": 0.12,
                "checkpoints": [
                    {
                        "t_start": s * 600,
                        "t_end": (s + 1) * 600,
                        "dw_mean_step": 0.012,
                        "dw_mean_from_init": 0.05 + 0.002 * s,
                        "active_pos": 0.64,
                        "rewire_cnt_mean": 1.5,
                        "rewire_to_active_rate": 0.40,
                        "firing_density": 0.89,
                    }
                    for s in range(12)
                ],
            },
            "traj_sample": {
                "x": [0.05 * t for t in range(10)],
                "y": [0.0 for _ in range(10)],
                "th": [0.0 for _ in range(10)],
                "cx": [[0.2, -0.2, 0.4, -0.4, 0.5, -0.5] for _ in range(10)],
                "cy": [[0.1, -0.1, 0.3, -0.3, 0.0, 0.0] for _ in range(10)],
                "E": [[0.9] * 6 for _ in range(10)],
                "v_fog": [1.0 for _ in range(10)],
                "u_season": [1.0 if t < 5 else -1.0 for t in range(10)],
                "r": [0.04 for _ in range(10)],
                "s1": [0.35 + 0.02 * t for t in range(10)],
                "s2": [0.75 - 0.02 * t for t in range(10)],
            },
        }
        (v51_dir / "eval" / f"{arm}_s0_final.json").write_text(json.dumps(eval_payload), encoding="utf-8")
        (v51_dir / "eval" / f"{arm}_s0_g2560.json").write_text(
            json.dumps({"arm": arm, "seed": 0, "eval_gen": 2560, "baseline": {"J_life": j_val * 0.75}}),
            encoding="utf-8",
        )
        (v51_dir / "extra" / f"{arm}_s0_extra.json").write_text(
            json.dumps(
                {
                    "arm": arm,
                    "seed": 0,
                    "brain_scaling": {"384": {"J_life": j_val * 0.85}, "768": {"J_life": j_val}},
                    "extended_life": {"J_life": j_val * 0.92},
                    "lesion_25": {"J_life": j_val * 0.80},
                }
            ),
            encoding="utf-8",
        )

    ds_v51 = load_version_dataset("v51", runs_dir=v51_dir, include_trajectories=True)
    assert ds_v51["overview"]["n_arms"] == 2
    assert ds_v51["overview"]["best_arm"] == "v51_fish_lif_rewire"
    rec_top = ds_v51["arms"][0]
    _assert_orthogonal_domain_split(rec_top, brain_id="celltype_v5", world_id="pond_homeostat", op_id="ga_natural")
    assert rec_top["ops_data"]["ga_natural"]["has_meta_genes"] is True
    assert set(rec_top["ops_data"]["ga_natural"]["final_meta_means"].keys()) == {
        "l_geo",
        "l_gen",
        "p_mut",
        "sigma_mut",
        "nu_tail",
    }
    assert rec_top["ops_data"]["ga_natural"]["grid_shape"] == [8, 24]
    assert rec_top["ops_data"]["ga_natural"]["final_mortality_cnt"] is not None
    assert rec_top["submetrics"]["mean_min_reserve"] == 0.6
    assert rec_top["submetrics"]["bloat_total"] == 0.11
    assert rec_top["submetrics"]["need_switches"] == 20.0
    assert rec_top["ablations"]["no_plast"]["delta"] < 0.0
    assert rec_top["ablations"]["no_plast"]["p_holm"] == 0.001
    assert rec_top["adult_summary"]["regime"] == "healthy"
    assert rec_top["traj_compact"] is not None and rec_top["traj_compact"]["has_homeostasis"] is True
    assert rec_top["kinematics"] is not None

    bundle_v51 = {
        "schema": "celltype_graph_unified_v1",
        "version_order": ["v51"],
        "versions": {"v51": ds_v51},
        "catalogs": load_spec_catalogs(),
    }
    html_v51 = builder.build_dashboard_html(bundle_v51)
    emb_v51 = _assert_valid_modular_html(html_v51)
    assert emb_v51["versions"]["v51"]["arms"][0]["op_id"] == "ga_natural"
    assert "ga_natural" in html_v51 and "pond_homeostat" in html_v51

    # Also verify custom `data/evo/<subdir>` auto-discovery in load_all_versions
    fake_root = tmp_path / "evo_root"
    custom_sub = fake_root / "data" / "evo" / "homeostat_ga_nat"
    shutil.copytree(v51_dir, custom_sub)
    ds_evo = load_all_versions(
        repo_root=fake_root,
        include_frozen_fallback=False,
        include_evo_runs=True,
    )
    assert "evo_homeostat_ga_nat" in ds_evo["version_order"]
    assert ds_evo["versions"]["evo_homeostat_ga_nat"]["data_source"] == "evo_disk_runs"
    assert ds_evo["versions"]["evo_homeostat_ga_nat"]["overview"]["n_arms"] == 2


def test_frozen_fallback_and_real_82_arms_parity(tmp_path: Path) -> None:
    # 1) Empty root with no frozen summary -> graceful empty fallback
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir(parents=True)
    ds_empty = load_all_versions(repo_root=empty_root, include_frozen_fallback=True, include_evo_runs=False)
    assert ds_empty["version_order"] == []
    html_empty = builder.build_dashboard_html(ds_empty)
    emb_empty = _assert_valid_modular_html(html_empty)
    assert emb_empty["version_order"] == []

    # 2) Frozen summary fallback (zero disk runs) preserves exact 82-arm V0-V5 SHA-256 & orthogonal splits
    if FROZEN_SUMMARY_PATH.is_file():
        fb_root = tmp_path / "frozen_repo"
        fb_dst = fb_root / "docs" / "evidence" / "celltype-graph-v5" / FROZEN_SUMMARY_PATH.name
        fb_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FROZEN_SUMMARY_PATH, fb_dst)

        ds_fb = load_all_versions(
            versions=["v0", "v1", "v2", "v3", "v4", "v5"],
            repo_root=fb_root,
            include_frozen_fallback=True,
            include_evo_runs=False,
        )
        assert ds_fb["version_order"] == ["v0", "v1", "v2", "v3", "v4", "v5"]
        base_fb = extract_canonical_82_baseline(ds_fb)
        assert base_fb["total_arms"] == 82
        fb_sha = canonical_82_sha256(ds_fb)
        assert fb_sha == "bef7a7de1f508ab70c86ce0dff77508f4c6bf0692e6f295de3b6ca33bb98a8ca"
        for vid in ds_fb["version_order"]:
            assert ds_fb["versions"][vid]["data_source"] == "frozen_summary"
            for rec in ds_fb["versions"][vid]["arms"]:
                assert rec["brain_id"] and rec["world_id"] and rec["op_id"]
                assert "brain_data" in rec and "ops_data" in rec and "world_data" in rec

        html_fb = builder.build_dashboard_html(ds_fb)
        emb_fb = _assert_valid_modular_html(html_fb)
        assert emb_fb["version_order"] == ["v0", "v1", "v2", "v3", "v4", "v5"]

    # 3) Real on-disk archive V0-V5 checks when present
    if not (DATA_ROOT / "v3_g4_runs" / "celltype_v3_g4_summary.json").is_file():
        return
    ds = load_all_versions(
        versions=["v0", "v1", "v2", "v3", "v4", "v5"],
        include_trajectories=True,
        traj_stride_downsample=6,
        include_frozen_fallback=False,
        include_evo_runs=False,
    )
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

    if has_v4 and has_v5:
        assert extract_canonical_82_baseline(ds)["total_arms"] == 82
        assert canonical_82_sha256(ds) == "bef7a7de1f508ab70c86ce0dff77508f4c6bf0692e6f295de3b6ca33bb98a8ca"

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
            assert a["brain_id"] and a["world_id"] and a["op_id"]
            assert "brain_data" in a and "ops_data" in a and "world_data" in a
            if a["extra_exams"] is not None:
                es = a["extra_summary"]
                assert es is not None
                assert set(es["brain_scaling"].keys()) == {"384", "768", "1152"}
                assert isinstance(es["extra_cols"], list) and len(es["extra_cols"]) == 3

    v2_chips = ds["versions"]["v2"]["arms"][0]["display_metrics"]["config_chips"]
    assert "mlp" in v2_chips or "hand" in v2_chips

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

    html_real = builder.build_dashboard_html(ds)
    _assert_valid_modular_html(html_real)


def test_dashboard_builder_cli_offline_smoke(tmp_path: Path) -> None:
    runs = tmp_path / "v3_cli"
    runs.mkdir(parents=True)
    arm = "v3_jelly_bitanh_diff_mlp"
    (runs / f"{arm}_s0_results.json").write_text(json.dumps(_make_base_pond_res(arm)), encoding="utf-8")
    out_html = tmp_path / "cli_dash.html"
    out_sum = tmp_path / "cli_summary.json"
    rc = builder.main(
        [
            "--versions",
            "v3",
            "--extra-run",
            f"v3:{runs}",
            "--out",
            str(out_html),
            "--summary-out",
            str(out_sum),
            "--no-frozen-fallback",
            "--no-evo-runs",
        ]
    )
    assert rc == 0
    assert out_html.is_file() and out_sum.is_file()
    emb = _assert_valid_modular_html(out_html.read_text(encoding="utf-8"))
    assert emb["version_order"] == ["v3"]


def test_p1_a7_v51_dashboard_real_stats_std_fail_frac_preflight_and_pages_fallback(tmp_path: Path) -> None:
    # 1) Synthetic V5.1 fixture: 20-world ddof=1 primary_std, trial_std, fail_world_frac, j_life_2560, preflight & trained status
    syn_root = tmp_path / "syn_v51_repo"
    v51_dir = syn_root / "data" / "celltype-graph" / "v51_g4_runs"
    (v51_dir / "eval").mkdir(parents=True)
    (v51_dir / "train_logs").mkdir(parents=True)
    (v51_dir / "summary").mkdir(parents=True)
    (v51_dir / "preflight.json").write_text(
        json.dumps({"passed": True, "gpu_name": "Synthetic-RTX"}),
        encoding="utf-8",
    )
    world_vals = [-0.001 if i < 3 else 0.004 for i in range(20)]  # fail_world_frac = 3/20 = 0.15
    (v51_dir / "eval" / "v51_fish_lif_rewire_s0_final.json").write_text(
        json.dumps(
            {
                "arm": "v51_fish_lif_rewire",
                "seed": 0,
                "eval_gen": 5120,
                "j_life_mean": 0.00325,
                "j_life_std": 0.00747,
                "summary": {"j_life": {"mean": 0.00325, "std": 0.00253}},
                "world_means": {"j_life": world_vals},
                "baseline": {"J_life": 0.00325, "s0_score": 0.005, "s1_score": 0.0015, "min_season_score": 0.0015, "rev240_score": 0.001},
                "ablations": {},
            }
        ),
        encoding="utf-8",
    )
    (v51_dir / "eval" / "v51_fish_lif_rewire_s0_g2560.json").write_text(
        json.dumps({"arm": "v51_fish_lif_rewire", "seed": 0, "eval_gen": 2560, "baseline": {"J_life": 0.00365}}),
        encoding="utf-8",
    )
    (v51_dir / "summary" / "v51_summary.json").write_text(
        json.dumps({"schema": "celltype_v51_g4_summary_v1", "leaderboard": []}),
        encoding="utf-8",
    )

    ds_syn = load_version_dataset("v51", runs_dir=v51_dir, repo_root=syn_root, include_trajectories=False)
    assert ds_syn["stage0_preflight"]["status"] == "passed"
    assert ds_syn["stage0_preflight"]["gpu"] == "Synthetic-RTX"
    rec_syn = ds_syn["arms"][0]
    assert abs(rec_syn["primary_std"] - 0.00253) < 1e-6
    assert abs(rec_syn["submetrics"]["j_life_trial_std"] - 0.00747) < 1e-6
    assert abs(rec_syn["fail_world_frac"] - 0.15) < 1e-6
    assert abs(rec_syn["submetrics"]["j_life_2560"] - 0.00365) < 1e-6
    assert "2560" in rec_syn["milestone_evals"]

    cats_syn = load_spec_catalogs(repo_root=syn_root)
    assert cats_syn["pending_versions"]["v51"]["status"] == "trained"

    html_syn = builder.build_dashboard_html(
        {"schema": "celltype_graph_unified_v1", "version_order": ["v51"], "versions": {"v51": ds_syn}, "catalogs": cats_syn}
    )
    assert "qg[dom] || qg.overall || qg.all || {}" in html_syn
    assert 'v51Pend.status !== "trained"' in html_syn

    # 2) Real on-disk archive V5.1 checks + canonical_82_sha256 preservation when present
    if (DATA_ROOT / "v51_g4_runs" / "eval").is_dir():
        ds_v51 = load_version_dataset("v51", include_trajectories=False)
        assert ds_v51["stage0_preflight"]["status"] == "passed"
        assert str(ds_v51["stage0_preflight"].get("gpu", "")).strip() != ""
        by_arm = {a["arm"]: a for a in ds_v51["arms"]}
        r_lif = by_arm["v51_fish_lif_rewire"]
        r_pos = by_arm["v51_fish_postanh_rewire"]
        assert abs(r_lif["primary_std"] - 0.00253) < 1e-5
        assert abs(r_lif["fail_world_frac"] - 0.05) < 1e-6
        assert abs(r_lif["submetrics"]["j_life_2560"] - 0.00365) < 1e-5
        assert abs(r_lif["submetrics"]["j_life_trial_std"] - 0.00747) < 1e-5
        assert abs(r_pos["primary_std"] - 0.00120) < 1e-5
        assert abs(r_pos["fail_world_frac"] - 0.30) < 1e-6
        assert abs(r_pos["submetrics"]["j_life_2560"] - 0.00081) < 1e-5
        assert abs(r_pos["submetrics"]["j_life_trial_std"] - 0.00438) < 1e-5
        assert load_spec_catalogs()["pending_versions"]["v51"]["status"] == "trained"

    if (DATA_ROOT / "v5_g4_runs" / "celltype_v5_g4_summary.json").is_file():
        ds_v0_v5 = load_all_versions(
            versions=["v0", "v1", "v2", "v3", "v4", "v5"],
            include_trajectories=False,
            include_frozen_fallback=False,
            include_evo_runs=False,
        )
        assert canonical_82_sha256(ds_v0_v5) == "bef7a7de1f508ab70c86ce0dff77508f4c6bf0692e6f295de3b6ca33bb98a8ca"


def test_v52_dashboard_untrained_preflight_and_synthetic_dataset(tmp_path: Path) -> None:
    adp52 = get_version_adapter("v52")
    assert adp52.spec.version_id == "v52"
    assert adp52.spec.default_brain_id == "celltype_v5"
    assert adp52.spec.default_world_id == "pond_satiety"
    assert adp52.spec.default_op_id == "ga_spatial"
    assert adp52.spec.eval_milestones == (2560, 5120)
    assert tuple(adp52.arm_order) == ("v52_fish_postanh_rewire", "v52_fish_lif_rewire")

    # 1) Untrained V5.2 state with no runs directory -> FileNotFoundError on load_version_dataset, absent from pending_versions
    syn_root = tmp_path / "syn_v52_repo"
    syn_root.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        load_version_dataset("v52", repo_root=syn_root, include_trajectories=False)
    cats_none = load_spec_catalogs(repo_root=syn_root)
    assert "v52" not in cats_none["pending_versions"]

    # 2) Stage-0 preflight present (untrained): pending -> passed_untrained -> empty dataset + HTML render
    v52_dir = syn_root / "data" / "celltype-graph" / "v52_g4_runs"
    v52_dir.mkdir(parents=True)
    (v52_dir / "preflight.json").write_text(
        json.dumps({"passed": False, "spatial_grid": [4, 48]}),
        encoding="utf-8",
    )
    cats_pend = load_spec_catalogs(repo_root=syn_root)
    assert cats_pend["pending_versions"]["v52"]["status"] == "stage0_pending"
    assert cats_pend["pending_versions"]["v52"]["grid_shape"] == [4, 48]

    (v52_dir / "preflight.json").write_text(
        json.dumps(
            {
                "passed": True,
                "gpu_name": "Synthetic-RTX-V52",
                "spatial_grid": [4, 48],
                "details": {
                    "v52_cuda_parity": {
                        "passed": True,
                        "n_ablations": 13,
                        "max_pos_diff": 0.0,
                        "max_rew_diff": 0.0,
                        "max_W_diff": 0.0,
                        "chunk_state_diff": 0.0,
                        "dual_perm_max_diff": 0.0,
                    },
                    "v52_kernel_resources": {"max_local_spill_bytes": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    cats_pass = load_spec_catalogs(repo_root=syn_root)
    pv52 = cats_pass["pending_versions"]["v52"]
    assert pv52["status"] == "stage0_passed_untrained"
    assert pv52["grid_shape"] == [4, 48]
    assert pv52["cuda_parity"]["passed"] is True
    assert pv52["kernel_resources"]["max_local_spill_bytes"] == 0

    ds_untrained = load_version_dataset("v52", runs_dir=v52_dir, repo_root=syn_root, include_trajectories=False)
    assert ds_untrained["overview"]["n_arms"] == 0
    assert ds_untrained["stage0_preflight"]["status"] == "passed"
    html_untrained = builder.build_dashboard_html(
        {
            "schema": "celltype_graph_unified_v1",
            "version_order": ["v52"],
            "versions": {"v52": ds_untrained},
            "catalogs": cats_pass,
        }
    )
    emb_untrained = _assert_valid_modular_html(html_untrained)
    assert emb_untrained["catalogs"]["pending_versions"]["v52"]["status"] == "stage0_passed_untrained"

    # 3) Trained V5.2 synthetic dataset (20-world ddof=1 primary_std, fail_world_frac, satiety submetrics, omit_satiety)
    (v52_dir / "eval").mkdir(parents=True)
    (v52_dir / "train_logs").mkdir(parents=True)
    (v52_dir / "summary").mkdir(parents=True)
    (v52_dir / "train_logs" / "v52_fish_lif_rewire_s0.json").write_text(
        json.dumps(
            {
                "v52_arm": "v52_fish_lif_rewire",
                "train_seed": 0,
                "ga_version": "ga_spatial",
                "optimizer": "ga_spatial",
                "grid_shape": [4, 48],
                "n_pop": 192,
                "evo_gens": 5120,
                "final_val_dev_score": 0.088,
                "gen_log": [
                    {
                        "gen": g,
                        "mean_score": 0.01 * (k + 1),
                        "elite_ema": 0.012 * (k + 1),
                        "best_cur": 0.014 * (k + 1),
                        "mean_age": 2.9,
                        "mortality_cnt": 6,
                        "child_win_cnt": 14,
                        "beat_cnt": 8,
                        "k0_frac": 0.06,
                        "med_mut_k": 3.0,
                        "max_mut_k": 40,
                        "nuc_ent": 0.85,
                    }
                    for k, g in enumerate((1, 640, 1280, 2560, 3840, 5120))
                ],
            }
        ),
        encoding="utf-8",
    )
    world_vals = [-0.01 if i < 2 else 0.09 for i in range(20)]  # fail_world_frac = 2/20 = 0.10
    expected_std = math.sqrt(sum((x - (sum(world_vals) / 20.0)) ** 2 for x in world_vals) / 19.0)
    (v52_dir / "eval" / "v52_fish_lif_rewire_s0_final.json").write_text(
        json.dumps(
            {
                "arm": "v52_fish_lif_rewire",
                "seed": 0,
                "eval_gen": 5120,
                "j_life_mean": 0.08,
                "j_life_std": 0.031,
                "world_means": {"j_life": world_vals},
                "baseline": {
                    "J_life": 0.08,
                    "s0_score": 0.09,
                    "s1_score": 0.075,
                    "s2_score": 0.082,
                    "s3_score": 0.073,
                    "min_epoch_score": 0.073,
                    "flip_240": 0.065,
                    "rev240_score": 0.065,
                    "mean_s": 0.49,
                    "in_band_frac": 0.84,
                    "bloat_frac": 0.06,
                    "starve_frac": 0.10,
                    "satiety_selectivity": 0.72,
                },
                "ablations": {
                    "no_plast": {"abl_j_life": -0.02, "delta_j_life": 0.10, "p_exact": 1e-4, "p_holm": 1e-3},
                    "omit_satiety": {"abl_j_life": 0.01, "delta_j_life": 0.07, "p_exact": 2e-4, "p_holm": 2e-3},
                },
                "traj_sample": {
                    "x": [0.04 * t for t in range(8)],
                    "y": [0.0 for _ in range(8)],
                    "th": [0.0 for _ in range(8)],
                    "cx": [[0.2, -0.2, 0.4, -0.4, 0.5, -0.5] for _ in range(8)],
                    "cy": [[0.1, -0.1, 0.3, -0.3, 0.0, 0.0] for _ in range(8)],
                    "E": [[0.9] * 6 for _ in range(8)],
                    "v_fog": [1.0 for _ in range(8)],
                    "u_season": [1.0 if t < 4 else -1.0 for t in range(8)],
                    "r": [0.08 for _ in range(8)],
                    "s": [0.35 + 0.02 * t for t in range(8)],
                },
            }
        ),
        encoding="utf-8",
    )
    (v52_dir / "eval" / "v52_fish_lif_rewire_s0_g2560.json").write_text(
        json.dumps({"arm": "v52_fish_lif_rewire", "seed": 0, "eval_gen": 2560, "baseline": {"J_life": 0.062}}),
        encoding="utf-8",
    )
    (v52_dir / "summary" / "v52_summary.json").write_text(
        json.dumps({"schema": "celltype_v52_g4_summary_v1", "leaderboard": []}),
        encoding="utf-8",
    )

    cats_trained = load_spec_catalogs(repo_root=syn_root)
    assert "v52" not in cats_trained["pending_versions"]

    ds_v52 = load_version_dataset("v52", runs_dir=v52_dir, repo_root=syn_root, include_trajectories=True)
    assert ds_v52["overview"]["n_arms"] == 1
    rec52 = ds_v52["arms"][0]
    _assert_orthogonal_domain_split(rec52, brain_id="celltype_v5", world_id="pond_satiety", op_id="ga_spatial")
    assert abs(rec52["primary_std"] - expected_std) < 1e-6
    assert abs(rec52["fail_world_frac"] - 0.10) < 1e-6
    assert rec52["submetrics"]["mean_s"] == 0.49
    assert rec52["submetrics"]["in_band_frac"] == 0.84
    assert rec52["submetrics"]["bloat_frac"] == 0.06
    assert rec52["submetrics"]["starve_frac"] == 0.10
    assert rec52["submetrics"]["flip_240"] == 0.065
    assert rec52["submetrics"]["satiety_selectivity"] == 0.72
    assert rec52["submetrics"]["min_epoch_score"] == 0.073
    assert rec52["submetrics"]["j_life_2560"] == 0.062
    assert rec52["ops_data"]["ga_natural"]["grid_shape"] == [4, 48]
    assert rec52["ops_data"]["ga_natural"]["has_meta_genes"] is False
    assert "omit_satiety" in rec52["world_data"]["ablations_world"]
    assert rec52["traj_compact"] is not None and rec52["traj_compact"]["has_homeostasis"] is False

    html_v52 = builder.build_dashboard_html(
        {"schema": "celltype_graph_unified_v1", "version_order": ["v52"], "versions": {"v52": ds_v52}, "catalogs": cats_trained}
    )
    emb_v52 = _assert_valid_modular_html(html_v52)
    assert emb_v52["versions"]["v52"]["arms"][0]["op_id"] == "ga_spatial"
    assert "pond_satiety" in html_v52 and "ga_spatial" in html_v52

    # 4) Real repo check: if v52 not yet trained, pending_versions["v52"] absent or stage0_*, and canonical_82_sha256 intact
    if (DATA_ROOT / "v5_g4_runs" / "celltype_v5_g4_summary.json").is_file():
        ds_real_v0_v5 = load_all_versions(
            versions=["v0", "v1", "v2", "v3", "v4", "v5"],
            include_trajectories=False,
            include_frozen_fallback=False,
            include_evo_runs=False,
        )
        assert canonical_82_sha256(ds_real_v0_v5) == "bef7a7de1f508ab70c86ce0dff77508f4c6bf0692e6f295de3b6ca33bb98a8ca"


def _write_synthetic_v52_run(
    runs_dir: Path,
    *,
    evo_gens: int,
    milestones: tuple[int, ...],
    scores: dict[str, float],
) -> None:
    (runs_dir / "eval").mkdir(parents=True, exist_ok=True)
    (runs_dir / "train_logs").mkdir(parents=True, exist_ok=True)
    (runs_dir / "summary").mkdir(parents=True, exist_ok=True)
    (runs_dir / "stage0_preflight.json").write_text(
        json.dumps({"passed": True, "spatial_grid": [4, 48]}),
        encoding="utf-8",
    )
    for arm, j_final in scores.items():
        (runs_dir / "train_logs" / f"{arm}_s0.json").write_text(
            json.dumps(
                {
                    "v52_arm": arm,
                    "train_seed": 0,
                    "ga_version": "ga_spatial",
                    "optimizer": "ga_spatial",
                    "grid_shape": [4, 48],
                    "n_pop": 192,
                    "evo_gens": evo_gens,
                    "final_val_dev_score": j_final,
                    "gen_log": [
                        {
                            "gen": g,
                            "mean_score": j_final * (k + 1) / max(1, len(milestones) + 1),
                            "elite_ema": j_final * (k + 1) / max(1, len(milestones) + 1),
                            "best_cur": j_final * (k + 1) / max(1, len(milestones) + 1),
                        }
                        for k, g in enumerate((1, *milestones))
                    ],
                }
            ),
            encoding="utf-8",
        )
        for idx, mg in enumerate(milestones, 1):
            (runs_dir / "eval" / f"{arm}_s0_g{mg}.json").write_text(
                json.dumps(
                    {
                        "arm": arm,
                        "seed": 0,
                        "eval_gen": mg,
                        "baseline": {"J_life": round(j_final * (idx / len(milestones)), 6)},
                    }
                ),
                encoding="utf-8",
            )
        (runs_dir / "eval" / f"{arm}_s0_final.json").write_text(
            json.dumps(
                {
                    "arm": arm,
                    "seed": 0,
                    "eval_gen": evo_gens,
                    "j_life_mean": j_final,
                    "j_life_std": 0.015,
                    "world_means": {"j_life": [j_final] * 20},
                    "baseline": {
                        "J_life": j_final,
                        "s0_score": j_final,
                        "s1_score": j_final,
                        "s2_score": j_final,
                        "s3_score": j_final,
                        "min_epoch_score": j_final * 0.9,
                        "flip_240": j_final * 0.85,
                        "mean_s": 0.48,
                        "in_band_frac": 0.86,
                        "bloat_frac": 0.04,
                        "starve_frac": 0.10,
                        "satiety_selectivity": 0.70,
                    },
                    "ablations": {},
                }
            ),
            encoding="utf-8",
        )


def test_v52_10k_dynamic_spec_milestones_and_dir_preference(tmp_path: Path) -> None:
    adp52 = get_version_adapter("v52")
    orig_gens = adp52.spec.default_evo_gens
    orig_milestones = adp52.spec.eval_milestones
    orig_subtitle = adp52.spec.subtitle
    orig_hw = adp52.spec.hardware_summary
    assert orig_gens == 5120
    assert orig_milestones == (2560, 5120)

    syn_root = tmp_path / "syn_v52_10k_repo"
    r5k = syn_root / "data" / "celltype-graph" / "v52_g4_runs"
    r10k = syn_root / "data" / "celltype-graph" / "v52_10k_runs"
    _write_synthetic_v52_run(
        r5k,
        evo_gens=5120,
        milestones=(2560, 5120),
        scores={"v52_fish_lif_rewire": 0.03030, "v52_fish_postanh_rewire": 0.01342},
    )

    # 1) When only v52_g4_runs exists, load_all_versions falls back to 5120-gen runs
    ds_fallback = load_all_versions(
        versions=["v52"],
        repo_root=syn_root,
        include_trajectories=False,
        include_frozen_fallback=False,
        include_evo_runs=False,
    )
    sp_5k = ds_fallback["versions"]["v52"]["spec"]
    assert sp_5k["default_evo_gens"] == 5120
    assert sp_5k["eval_milestones"] == [2560, 5120]
    assert "5120 代" in sp_5k["subtitle"]
    assert "5120 代 (2×eval milestones: 2560, 5120)" in sp_5k["hardware_summary"]

    # 2) When v52_10k_runs has preflight only (untrained) while v52_g4_runs is trained,
    #    both load_all_versions and load_spec_catalogs still resolve trained v52_g4_runs
    r10k.mkdir(parents=True, exist_ok=True)
    (r10k / "stage0_preflight.json").write_text(json.dumps({"passed": True, "spatial_grid": [4, 48]}), encoding="utf-8")
    assert "v52" not in load_spec_catalogs(repo_root=syn_root)["pending_versions"]

    # 3) Populate trained 10,240-gen v52_10k_runs: load_all_versions prefers v52_10k_runs dynamically
    _write_synthetic_v52_run(
        r10k,
        evo_gens=10240,
        milestones=(2560, 5120, 7680, 10240),
        scores={"v52_fish_lif_rewire": 0.03980, "v52_fish_postanh_rewire": 0.02705},
    )
    ds_10k_auto = load_all_versions(
        versions=["v52"],
        repo_root=syn_root,
        include_trajectories=False,
        include_frozen_fallback=False,
        include_evo_runs=False,
    )
    sp_10k = ds_10k_auto["versions"]["v52"]["spec"]
    assert sp_10k["default_evo_gens"] == 10240
    assert sp_10k["eval_milestones"] == [2560, 5120, 7680, 10240]
    assert "10240 代" in sp_10k["subtitle"]
    assert "10240 代 (4×eval milestones: 2560, 5120, 7680, 10240)" in sp_10k["hardware_summary"]
    top_10k = ds_10k_auto["versions"]["v52"]["arms"][0]
    assert top_10k["arm"] == "v52_fish_lif_rewire"
    assert top_10k["ops_data"]["evo_gens"] == 10240
    for mg in (2560, 5120, 7680, 10240):
        assert f"j_life_{mg}" in top_10k["submetrics"]
        assert str(mg) in top_10k["milestone_evals"]

    # Shared module singleton must NEVER be mutated
    assert adp52.spec.default_evo_gens == orig_gens
    assert adp52.spec.eval_milestones == orig_milestones
    assert adp52.spec.subtitle == orig_subtitle
    assert adp52.spec.hardware_summary == orig_hw

    # 4) Explicit extra_runs["v52"] overrides the default preference cleanly
    ds_explicit_5k = load_all_versions(
        versions=["v52"],
        extra_runs={"v52": r5k},
        repo_root=syn_root,
        include_trajectories=False,
        include_frozen_fallback=False,
        include_evo_runs=False,
    )
    sp_exp_5k = ds_explicit_5k["versions"]["v52"]["spec"]
    assert sp_exp_5k["default_evo_gens"] == 5120
    assert sp_exp_5k["eval_milestones"] == [2560, 5120]
    assert ds_explicit_5k["versions"]["v52"]["arms"][0]["primary_score"] == 0.03030

    # 5) load_spec_catalogs prefers v52_10k_runs preflight when only untrained 10k dir exists
    untrained_root = tmp_path / "syn_v52_10k_untrained"
    untrained_10k = untrained_root / "data" / "celltype-graph" / "v52_10k_runs"
    untrained_10k.mkdir(parents=True)
    (untrained_10k / "stage0_preflight.json").write_text(
        json.dumps({"passed": True, "spatial_grid": [4, 48]}),
        encoding="utf-8",
    )
    cats_10k_pend = load_spec_catalogs(repo_root=untrained_root)
    assert cats_10k_pend["pending_versions"]["v52"]["status"] == "stage0_passed_untrained"

    # 6) Real on-disk v52_10k_runs & v52_g4_runs parity check when present
    if (DATA_ROOT / "v52_10k_runs" / "eval").is_dir():
        ds_real_10k = load_version_dataset("v52", include_trajectories=False)
        assert ds_real_10k["overview"]["n_arms"] == 2
        assert ds_real_10k["spec"]["default_evo_gens"] == 10240
        assert ds_real_10k["spec"]["eval_milestones"] == [2560, 5120, 7680, 10240]
        assert "10240 代" in ds_real_10k["spec"]["subtitle"]
        assert "4×eval milestones: 2560, 5120, 7680, 10240" in ds_real_10k["spec"]["hardware_summary"]
        by_arm_10k = {a["arm"]: a for a in ds_real_10k["arms"]}
        assert abs(by_arm_10k["v52_fish_lif_rewire"]["primary_score"] - 0.03980) < 1e-5
        assert abs(by_arm_10k["v52_fish_postanh_rewire"]["primary_score"] - 0.02705) < 1e-5
        assert "v52" not in load_spec_catalogs()["pending_versions"]

        if (DATA_ROOT / "v52_g4_runs" / "eval").is_dir():
            ds_real_5k = load_version_dataset("v52", runs_dir=DATA_ROOT / "v52_g4_runs", include_trajectories=False)
            assert ds_real_5k["spec"]["default_evo_gens"] == 5120
            assert ds_real_5k["spec"]["eval_milestones"] == [2560, 5120]
            assert "5120 代" in ds_real_5k["spec"]["subtitle"]
            assert "2×eval milestones: 2560, 5120" in ds_real_5k["spec"]["hardware_summary"]
            assert adp52.spec.default_evo_gens == 5120



