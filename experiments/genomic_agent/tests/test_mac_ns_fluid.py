"""Fast CPU-only offline unit tests for MAC Navier-Stokes V2/V3/V4/V6 kernels and `mac-ns-fluid-v1` evidence."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_dashboard as dash
from experiments.genomic_agent import mac_ns_interface as iface
from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v3_neuforce as v3
from experiments.genomic_agent import mac_ns_v4_box as v4
from experiments.genomic_agent import mac_ns_v6_grid16 as g16
from experiments.genomic_agent import mac_ns_v6_ioflow as v6
from experiments.genomic_agent import mac_ns_v7_pure as v7
from experiments.genomic_agent import mac_ns_v8_credit as v8
from experiments.genomic_agent.litmus_worlds import PHASE_CUE1, PHASE_READY
from experiments.genomic_agent.organism import sample_gumbel_stream

REPO_ROOT = Path(__file__).resolve().parents[3]
EV_DIR = REPO_ROOT / "docs" / "evidence" / "mac-ns-fluid-v1"


def _assert_all_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_mac_ns_evidence_jsons_and_html_dashboards_integrity() -> None:
    """Verify the 8 promoted evidence JSONs and 3 HTML dashboards exist, parse cleanly, and leak zero paths/secrets."""
    json_files = (
        "neg_weight_shade_ablation_results.json",
        "bipolar_tanh_shade_results.json",
        "ns_bleed_hbar_results.json",
        "ns_mac_hbar_results.json",
        "ns_mac_v2_abc_results.json",
        "ns_mac_v3_neuforce_results.json",
        "ns_mac_v4_box_results.json",
        "ns_mac_v6_box192_k32_results.json",
    )
    for fn in json_files:
        p = EV_DIR / fn
        assert p.is_file(), f"Missing promoted evidence JSON: {p}"
        payload = json.loads(p.read_text(encoding="utf-8"))
        _assert_all_finite(payload, fn)
        if "preflight" in payload and "dual_perm" in payload["preflight"]:
            for arm_k, dp in payload["preflight"]["dual_perm"].items():
                assert int(dp.get("hit_diff", 0)) == 0, (fn, arm_k, dp)
                for dk, dv in dp.items():
                    if dk != "hit_diff":
                        assert float(dv) == 0.0, (fn, arm_k, dk, dv)

    v2_data = json.loads((EV_DIR / "ns_mac_v2_abc_results.json").read_text(encoding="utf-8"))
    assert tuple(v2_data["arms"].keys()) == ("A", "B", "C")
    assert "paired_abc" in v2_data

    v3_data = json.loads((EV_DIR / "ns_mac_v3_neuforce_results.json").read_text(encoding="utf-8"))
    assert v3_data["config"]["arm_name"] == "mac_v3_neuforce"
    assert int(v3_data["config"]["dim"]) == 25
    assert "paired_vs_arm_a" in v3_data

    v4_data = json.loads((EV_DIR / "ns_mac_v4_box_results.json").read_text(encoding="utf-8"))
    assert v4_data["config"]["arm_name"] == "mac_v4_box"
    assert int(v4_data["config"]["dim"]) == 25
    assert "paired_vs_v3" in v4_data
    assert "paired_vs_arm_a" in v4_data

    v6_data = json.loads((EV_DIR / "ns_mac_v6_box192_k32_results.json").read_text(encoding="utf-8"))
    assert v6_data["config"]["arm_name"] == "mac_v6_ioflow"
    assert int(v6_data["config"]["dim"]) == 29
    assert v6_data["config"]["topo"] == "box192_k32"
    assert v6_data["config"]["seeds"] == [0, 1, 2]

    path_leak_pat = re.compile(r"(C:\\Users|Users[/\\]Jerry|f:\\agi|f:/agi|wxid_|192\.168\.0\.120)", re.IGNORECASE)
    for html_fn in ("convergence_curves.html", "flow_3d_unified.html", "v6_convergence_depth.html"):
        hp = EV_DIR / html_fn
        assert hp.is_file(), f"Missing promoted HTML dashboard: {hp}"
        txt = hp.read_text(encoding="utf-8")
        assert "<html" in txt.lower() and "<script" in txt.lower(), f"Malformed HTML dashboard: {html_fn}"
        assert not path_leak_pat.search(txt), f"Unexpected personal host path leak in {html_fn}"

    unified_txt = (EV_DIR / "flow_3d_unified.html").read_text(encoding="utf-8")
    tag = '<script id="flow3d-data" type="application/json">'
    s_idx = unified_txt.index(tag)
    e_idx = unified_txt.index("</script>", s_idx)
    u_payload = json.loads(unified_txt[s_idx + len(tag) : e_idx].replace("<\\/", "</"))
    assert u_payload["meta"]["schema_version"] == "mac_ns_flow_v2"
    assert len(u_payload["meta"]["model_order"]) == 23
    for expected_mid in ("V7_0", "V6G16_0", "V6A_0", "V6_2"):
        assert expected_mid in u_payload["models"], expected_mid
    assert u_payload["models"]["V7_0"]["grid_n"] == 16
    assert u_payload["models"]["V7_0"]["n_mid"] == 768
    assert u_payload["models"]["V7_0"]["world_tag"] == "mirror_a4"
    assert u_payload["models"]["V7_0"]["omit_sensory_acc"] == 0.0
    assert u_payload["models"]["V6G16_0"]["grid_n"] == 16
    assert u_payload["models"]["V6G16_0"]["world_tag"] == "mirror_a"
    assert u_payload["models"]["V6A_0"]["grid_n"] == 8
    assert u_payload["models"]["V6_2"]["grid_n"] == 8
    assert u_payload["models"]["V6_2"]["world_tag"] == "mirror_s_long"
    assert set(("mirror_s_long", "mirror_a", "mirror_a4")).issubset(set(u_payload.get("worlds", {}).keys()))
    assert int(u_payload["meta"]["n_frames"]) == 32
    for mid in u_payload["meta"]["model_order"]:
        m_obj = u_payload["models"][mid]
        raw_bin = base64.b64decode(m_obj["bin_b64"])
        assert len(raw_bin) == 32 * int(m_obj["stride"]), mid
        _assert_all_finite(m_obj["frames"], f"unified.{mid}.frames")


def test_v2_v3_v4_genome_decoders_and_unbounded_invariants() -> None:
    """Check init-center dimensions, stress-range finite decoding, and unbounded parameter domains for V2/V3/V4."""
    gen = torch.Generator(device="cpu").manual_seed(2026)

    for arm in ("A", "B", "C"):
        c = v2.make_v2_init_center(arm)
        dim = int(v2.ARM_SPECS[arm]["dim"])
        assert c.shape == (dim,)
        stress = torch.stack([c, c + 3.5, c - 3.5, torch.zeros_like(c)], dim=0)
        dec = v2.decode_v2_genome(stress, arm)
        assert all(torch.isfinite(t).all() for t in dec.values())
        assert bool((dec["d_ticks"] >= 1).all().item())
        assert bool((dec["w_scale"] > dec["sigma_w0"]).all().item())
        ph = v2.v2_genome_to_phenotype_vec(stress, arm)
        assert ph.shape == (4, dim) and torch.isfinite(ph).all()

    for label, mk_fn, dec_fn, ph_fn, exp_dim in (
        ("V3", v3.make_v3_init_center, v3.decode_v3_genome, v3.v3_genome_to_phenotype_vec, 25),
        ("V4", v4.make_v4_init_center, v4.decode_v4_genome, v4.v4_genome_to_phenotype_vec, 25),
    ):
        c = mk_fn()
        assert c.shape == (exp_dim,), label
        stress = torch.stack([c, c + 3.0 * torch.randn((exp_dim,), generator=gen), c - 3.5], dim=0)
        dec = dec_fn(stress)
        assert all(torch.isfinite(t).all() for t in dec.values()), label
        assert bool((dec["d_ticks"] >= 1).all().item())
        assert float(dec["c_f_pos"].min().item()) < 0.0 < float(dec["c_f_pos"].max().item()), label
        ph = ph_fn(stress)
        assert ph.shape == (3, exp_dim) and torch.isfinite(ph).all()


def test_v4_closed_box_euclidean_geometry_and_zero_shortcuts() -> None:
    """Verify V4 closed-box `K_SYN=32` topology has zero `S->M` shortcuts, unit directions, and no y/z wrap-around."""
    cpu = torch.device("cpu")
    p_dim, n_mid, a_dim = 16, 48, 4
    pos_s = v4.default_sensory_coords(p_dim, 3, cpu).unsqueeze(0)
    pos_m = v4.default_motor_coords(a_dim, 3, cpu).unsqueeze(0)

    # Place neuron 0 near y=0.02 and neuron 1..31 tightly near y=0.03, and neuron 32..47 near y=0.98
    pos_mid = torch.full((1, n_mid, 3), 0.50, dtype=torch.float32)
    pos_mid[0, 0, :] = torch.tensor([0.50, 0.02, 0.50])
    pos_mid[0, 1:35, 0] = 0.50
    pos_mid[0, 1:35, 1] = torch.linspace(0.03, 0.25, 34)
    pos_mid[0, 1:35, 2] = 0.50
    pos_mid[0, 35:, 0] = 0.50
    pos_mid[0, 35:, 1] = torch.linspace(0.95, 0.99, n_mid - 35)
    pos_mid[0, 35:, 2] = 0.50

    syn_nb, syn_d2, syn_u = v4._build_box_syn_geometry(
        pos_s_u=pos_s, pos_mid_u=pos_mid, pos_m_u=pos_m,
        port_dim=p_dim, n_mid=n_mid, action_dim=a_dim,
    )
    assert syn_nb.shape == (1, n_mid + a_dim, 32)
    assert int((syn_nb[0, n_mid:, :] < p_dim).sum().item()) == 0
    # Neuron 0 (at y=0.02) must select Euclidean neighbors at y in [0.03..0.25], NEVER wrap to y=0.95..0.99
    nb0_ids = set(int(x) for x in syn_nb[0, 0].tolist())
    wrapped_ids = {p_dim + idx for idx in range(35, n_mid)}
    assert len(nb0_ids.intersection(wrapped_ids)) == 0
    # Distance consistency & unit vector check
    assert bool((syn_d2 >= 0.0).all().item())
    u_norms = torch.linalg.vector_norm(syn_u[0], dim=-1)
    assert torch.allclose(u_norms, torch.ones_like(u_norms), atol=1e-5)


def test_v4_closed_box_wall_zero_and_zero_forcing_null() -> None:
    """Assert V4 closed box maintains zero wall-normal velocity under forcing and zero fluid under null forcing."""
    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(9001)
    p_dim, n_mid, a_dim, t_steps = 16, 192, 4, 4

    obs = (torch.randint(0, 2, (t_steps, 1, p_dim), generator=gen) * 2 - 1).to(torch.float32)
    tgt = torch.randint(0, a_dim, (t_steps, 1), generator=gen, dtype=torch.int32)
    rdy = torch.ones((t_steps, 1), dtype=torch.uint8)

    g_force = v4.make_v4_init_center()
    g_force[0] = math.log(2.0)  # d_ticks = 2
    g_force[18] = 2.0           # c_f_pos
    g_force[19] = -1.5          # c_f_neg
    sb_f, pb_f = v4.init_mac_v4_box_batch(
        raw_genomes=g_force.unsqueeze(0), birth_seeds=[5201],
        port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=cpu,
    )
    assert int(pb_f["s_to_m_shortcuts"]) == 0
    v4.run_mac_v4_rollout_torch(
        b_size=1, k_start=0, k_end=t_steps, plastic=True, omit_sensory=False, frozen_fluid=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy, score_mask=None, shuffled_rewards=None,
        state_bufs=sb_f, param_bufs=pb_f,
    )
    gvx = sb_f["grid_vx"].reshape(8, 8, 8)
    gvy = sb_f["grid_vy"].reshape(8, 8, 8)
    gvz = sb_f["grid_vz"].reshape(8, 8, 8)
    assert float(gvx[0, :, :].abs().max().item()) == 0.0
    assert float(gvy[:, 0, :].abs().max().item()) == 0.0
    assert float(gvz[:, :, 0].abs().max().item()) == 0.0
    ex, ey, ez, div_rms, curl_rms = v4._compute_box_vorticity_and_energy(gvx, gvy, gvz)
    assert all(math.isfinite(x) for x in (ex, ey, ez, div_rms, curl_rms))
    assert (ex + ey + ez) > 0.0

    # Zero-forcing null control
    g_null = g_force.clone()
    g_null[18] = 0.0
    g_null[19] = 0.0
    sb_n, pb_n = v4.init_mac_v4_box_batch(
        raw_genomes=g_null.unsqueeze(0), birth_seeds=[5201],
        port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=cpu,
    )
    v4.run_mac_v4_rollout_torch(
        b_size=1, k_start=0, k_end=t_steps, plastic=True, omit_sensory=False, frozen_fluid=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0,
        obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy, score_mask=None, shuffled_rewards=None,
        state_bufs=sb_n, param_bufs=pb_n,
    )
    for gk in ("grid_vx", "grid_vy", "grid_vz", "grid_p"):
        assert float(sb_n[gk].abs().max().item()) == 0.0


def test_dual_perm_cpu_equivariance_v2_v3_v4() -> None:
    """Assert pure-FP32 CPU simultaneous `(S + M)` permutation equivariance across V2 (A/B/C), V3, and V4."""
    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(7788)
    p_dim, n_mid, a_dim, b_size, t_steps = 16, 192, 4, 2, 6
    pp = torch.randperm(p_dim, generator=gen)
    ap = torch.randperm(a_dim, generator=gen)
    inv_ap = torch.argsort(ap)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long), n_mid + ap], dim=0)

    obs = (torch.randint(0, 2, (t_steps, b_size, p_dim), generator=gen) * 2 - 1).to(torch.float32)
    tgt = torch.randint(0, a_dim, (t_steps, b_size), generator=gen, dtype=torch.int32)
    # Match mirror_s_long cadence: sensory cues precede commit (`rdy=1`), avoiding t=0 all-zero logit ties
    rdy = torch.tensor([[0, 0], [0, 0], [1, 1], [0, 0], [1, 1], [1, 1]], dtype=torch.uint8)
    mask = torch.ones((t_steps,), dtype=torch.uint8)
    obs_perm = obs[:, :, pp].contiguous()
    tgt_perm = inv_ap[tgt.long()].to(torch.int32).contiguous()

    def _check_pair(init_fn, perm_fn, roll_fn, raw_g, label: str) -> None:
        sb_a, pb_a = init_fn(raw_g)
        sb_b, pb_b = perm_fn(sb_a, pb_a)
        ht_a = torch.zeros((t_steps, b_size), dtype=torch.uint8)
        ht_b = torch.zeros((t_steps, b_size), dtype=torch.uint8)
        roll_fn(obs, tgt, sb_a, pb_a, ht_a)
        roll_fn(obs_perm, tgt_perm, sb_b, pb_b, ht_b)
        v2.sync_W_T_from_L(sb_a, pb_a)
        v2.sync_W_T_from_L(sb_b, pb_b)
        assert int((ht_a != ht_b).sum().item()) == 0, label
        assert float((sb_a["W_T"][:, :, tis_perm] - sb_b["W_T"]).abs().max().item()) < 1e-5, label
        assert float((sb_a["h"][:, tis_perm] - sb_b["h"]).abs().max().item()) < 1e-5, label
        assert float((sb_a["vel_x"][:, tis_perm] - sb_b["vel_x"]).abs().max().item()) < 1e-5, label
        assert float((sb_a["grid_p"] - sb_b["grid_p"]).abs().max().item()) < 1e-5, label

    for arm in ("A", "B", "C"):
        raw = v2.make_v2_init_center(arm).unsqueeze(0).repeat(b_size, 1)
        raw[:, 0] = math.log(6.0)
        if arm == "B":
            raw[:, 23] = 1.25
        elif arm == "C":
            raw[:, 31] = 0.8
            raw[:, 34] = -0.6
        _check_pair(
            lambda rg, a=arm: v2.init_mac_v2_arm_batch(arm=a, raw_genomes=rg, birth_seeds=[5201, 5202], port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=cpu),
            lambda sa, pa: v2.permute_mac_v2_state_and_params(sa, pa, port_perm=pp, action_perm=ap),
            lambda ob, tg, sa, pa, ht, a=arm: v2.run_mac_v2_rollout_torch(
                arm=a, b_size=b_size, k_start=0, k_end=t_steps, plastic=True, omit_sensory=False, frozen_fluid=False,
                r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=ob, tgt_unit=tg, rdy_unit=rdy, score_mask=mask,
                shuffled_rewards=None, state_bufs=sa, param_bufs=pa, rec_ht=ht,
            ),
            raw,
            f"V2_Arm_{arm}",
        )

    for label, init_mod, perm_fn, roll_fn, mk_fn in (
        ("V3", v3.init_mac_v3_batch, v3.permute_mac_v3_state_and_params, v3.run_mac_v3_rollout_torch, v3.make_v3_init_center),
        ("V4", v4.init_mac_v4_box_batch, v4.permute_mac_v4_state_and_params, v4.run_mac_v4_rollout_torch, v4.make_v4_init_center),
    ):
        raw = mk_fn().unsqueeze(0).repeat(b_size, 1)
        raw[:, 0] = math.log(6.0)
        raw[:, 18] = 1.8
        raw[:, 19] = -0.9
        _check_pair(
            lambda rg, im=init_mod: im(raw_genomes=rg, birth_seeds=[5201, 5202], port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=cpu),
            lambda sa, pa, pf=perm_fn: pf(sa, pa, port_perm=pp, action_perm=ap),
            lambda ob, tg, sa, pa, ht, rf=roll_fn: rf(
                b_size=b_size, k_start=0, k_end=t_steps, plastic=True, omit_sensory=False, frozen_fluid=False,
                r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=ob, tgt_unit=tg, rdy_unit=rdy, score_mask=mask,
                shuffled_rewards=None, state_bufs=sa, param_bufs=pa, rec_ht=ht,
            ),
            raw,
            label,
        )


def test_v3_v4_causal_switches_no_plasticity_and_frozen_fluid() -> None:
    """Assert `plastic=False` keeps `W_T` invariant and `frozen_fluid=True` keeps grid/fluid state unchanged."""
    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(31415)
    p_dim, n_mid, a_dim, t_steps = 16, 192, 4, 4
    obs = (torch.randint(0, 2, (t_steps, 1, p_dim), generator=gen) * 2 - 1).to(torch.float32)
    tgt = torch.randint(0, a_dim, (t_steps, 1), generator=gen, dtype=torch.int32)
    rdy = torch.ones((t_steps, 1), dtype=torch.uint8)

    for label, init_fn, roll_fn, mk_fn in (
        ("V3", v3.init_mac_v3_batch, v3.run_mac_v3_rollout_torch, v3.make_v3_init_center),
        ("V4", v4.init_mac_v4_box_batch, v4.run_mac_v4_rollout_torch, v4.make_v4_init_center),
    ):
        raw = mk_fn().unsqueeze(0)
        raw[0, 0] = math.log(2.0)
        raw[0, 18] = 2.0

        sb_np, pb_np = init_fn(raw_genomes=raw, birth_seeds=[5201], port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=cpu)
        v2.sync_W_T_from_L(sb_np, pb_np)
        w0 = sb_np["W_T"].clone()
        roll_fn(
            b_size=1, k_start=0, k_end=t_steps, plastic=False, omit_sensory=False, frozen_fluid=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy,
            score_mask=None, shuffled_rewards=None, state_bufs=sb_np, param_bufs=pb_np,
        )
        v2.sync_W_T_from_L(sb_np, pb_np)
        assert float((sb_np["W_T"] - w0).abs().max().item()) == 0.0, label

        sb_ff, pb_ff = init_fn(raw_genomes=raw, birth_seeds=[5201], port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=cpu)
        roll_fn(
            b_size=1, k_start=0, k_end=t_steps, plastic=True, omit_sensory=False, frozen_fluid=True,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy,
            score_mask=None, shuffled_rewards=None, state_bufs=sb_ff, param_bufs=pb_ff,
        )
        for gk in ("grid_vx", "grid_vy", "grid_vz", "grid_p", "vel_x", "vel_y", "vel_z"):
            assert float(sb_ff[gk].abs().max().item()) == 0.0, (label, gk)


def test_mac_ns_unified_interface_and_dashboard_renderer() -> None:
    """Verify the unified adapter registry, uniform snapshots, dual-perm helper, and offline HTML renderer."""
    variants = iface.list_mac_ns_variants()
    assert [a.spec.variant_id for a in variants] == [
        "v2_arm_a",
        "v2_arm_b",
        "v2_arm_c",
        "v3_neuforce",
        "v4_box",
        "v6_ioflow_192",
        "v6_grid16_768",
        "v7_pure_768",
    ]

    cpu = torch.device("cpu")
    gen = torch.Generator(device="cpu").manual_seed(202612)
    p_dim, a_dim, t_steps = 16, 4, 4
    obs = (torch.randint(0, 2, (t_steps, 1, p_dim), generator=gen) * 2 - 1).to(torch.float32)
    tgt = torch.randint(0, a_dim, (t_steps, 1), generator=gen, dtype=torch.int32)
    rdy = torch.tensor([[0], [0], [1], [1]], dtype=torch.uint8)

    for adapter in variants:
        vid = adapter.spec.variant_id
        nx, ny, nz = adapter.spec.grid_shape
        n_cells = nx * ny * nz
        n_mid_cur = int(adapter.spec.default_n_mid)
        t_cur = 2 if nx >= 16 else t_steps
        raw = adapter.make_init_center().unsqueeze(0).clone()
        raw[0, 0] = math.log(4.0 if nx >= 16 else 2.0)
        if vid.startswith("v2_"):
            raw[0, 18] = 1.5
        elif vid in ("v6_ioflow_192", "v6_grid16_768"):
            raw[0, 18] = 1.8
            raw[0, 19] = -0.9
            raw[0, 25] = 2.0
            raw[0, 26] = -0.8
            raw[0, 27] = -1.5
            raw[0, 28] = 0.7
        elif vid == "v7_pure_768":
            pass
        else:
            raw[0, 18] = 2.0
            raw[0, 19] = -1.2
        dec = adapter.decode_genome(raw[0])
        sb, pb = adapter.init_batch(
            raw_genomes=raw, birth_seeds=[5201], port_dim=p_dim, n_mid=n_mid_cur, action_dim=a_dim, device=cpu
        )
        adapter.rollout(
            b_size=1, k_start=0, k_end=t_cur, plastic=True, omit_sensory=False, frozen_fluid=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs[:t_cur], tgt_unit=tgt[:t_cur], rdy_unit=rdy[:t_cur],
            score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, backend="torch",
        )
        snap = adapter.extract_field_snapshot(sb, pb, dec=dec, batch_idx=0)
        assert snap["ux_c"].shape == (n_cells,)
        assert snap["u_eff"].shape == (n_mid_cur + a_dim,)
        _assert_all_finite(snap["metrics"], f"snap.{vid}")
        if adapter.spec.boundary_mode == "closed_box":
            assert float(sb["grid_vx"].reshape(nx, ny, nz)[0].abs().max().item()) == 0.0
            assert float(sb["grid_vy"].reshape(nx, ny, nz)[:, 0].abs().max().item()) == 0.0
            assert float(sb["grid_vz"].reshape(nx, ny, nz)[:, :, 0].abs().max().item()) == 0.0
        if adapter.spec.has_dye:
            assert snap["dp_grid"] is not None and snap["dm_grid"] is not None
            assert "dp_sat" in snap["metrics"]
        else:
            assert snap["dp_grid"] is None and snap["dm_grid"] is None

        iface.assert_variant_dual_perm_equivariance(vid, device=cpu, seed=7788)

    # Pure-CPU offline HTML rendering check with synthetic 8^3 + 16^3 + periodic + closed_box + dye models
    n_mid_syn8 = 192
    n_mid_syn16 = 768
    stride_g16 = 4096 * 4 + (n_mid_syn16 + a_dim)
    zero_2244 = base64.b64encode(bytes([128] * 2244) * 2).decode("ascii")
    zero_3268 = base64.b64encode(bytes([128] * 3268) * 2).decode("ascii")
    zero_g16 = base64.b64encode(bytes([128] * stride_g16) * 2).decode("ascii")

    def _syn_frame(k_val: int, has_dye: bool) -> dict[str, object]:
        base_f: dict[str, object] = {
            "k": k_val, "era": 0, "s_vx": 0.1, "s_vy": 0.1, "s_vz": 0.1, "p_min": 0.0, "p_max": 0.1,
            "v_norm": 0.1, "vx_align": 0.5, "transv": 0.05, "vx_efrac": 0.5, "spatial_div": 0.3,
            "curl_rms": 0.1, "p_mean": 0.0, "p_abs_mean": 0.02, "div_rms": 0.0, "W_rms": 1.0,
            "acc": None if k_val == 0 else 0.5, "act": -1 if k_val == 0 else 1, "hit": -1 if k_val == 0 else 1,
        }
        if has_dye:
            base_f.update({"dp_max": 0.2, "dm_max": 0.1, "dp_sat": 0.2, "dm_sat": 0.1, "m_dye": 1.0, "m_std": 0.0, "u_bias": 0.0})
        return base_f

    def _syn_model(
        mid: str,
        bmode: str,
        fmode: str,
        has_dye: bool,
        grp: str,
        *,
        grid_n: int = 8,
        n_mid_m: int = n_mid_syn8,
        world_tag: str = "mirror_s_long",
        geom_id: str = "default",
    ) -> dict[str, object]:
        is_g16 = grid_n >= 16
        return {
            "id": mid, "variant_id": "v7_pure_768" if is_g16 else ("v4_box" if bmode == "closed_box" else "v3_neuforce"),
            "version_group": grp, "group": grp, "seed": 0, "label": mid, "short_label": mid,
            "boundary_mode": bmode, "forcing_mode": fmode, "has_dye": has_dye,
            "grid_n": grid_n, "n_mid": n_mid_m, "n_tis": n_mid_m + a_dim,
            "world_tag": world_tag, "geom_id": geom_id,
            "stride": stride_g16 if is_g16 else (3268 if has_dye else 2244), "eval_1200_late3": 0.5, "eval_2400_late3": 0.55,
            "frz_delta": -0.2, "zf_delta": None if fmode == "open_loop_sensory_wall" else -0.2,
            "extra_ablations": [], "dir_disp": 0.5, "vx_efrac": 0.5, "spatial_div": 0.4,
            "curl_rms": 0.1, "era_shift_01": 0.3, "diag_note": f"synthetic {mid}",
            "genome": {"d_ticks": 4}, "global_v_max": 0.2, "global_curl_max": 0.3,
            "global_p_min": -0.1, "global_p_max": 0.1,
            **({"global_dp_max": 0.2, "global_dm_max": 0.1} if has_dye else {}),
            "frames": [_syn_frame(0, has_dye), _syn_frame(1, has_dye)],
            "bin_b64": zero_g16 if is_g16 else (zero_3268 if has_dye else zero_2244),
        }

    syn_wframes = [
        {"k": 0, "era": 0, "obs": [0.0] * p_dim, "tgt": 0, "rdy": 1},
        {"k": 1, "era": 0, "obs": [1.0] * p_dim, "tgt": 1, "rdy": 1},
    ]
    syn_payload = {
        "meta": {
            "schema_version": "mac_ns_flow_v2",
            "title": "Synthetic Test Dashboard",
            "subtitle": "Offline renderer check",
            "default_model_id": "SYN_G16",
            "groups": [{"id": "V7", "label": "V7", "desc": "v7"}, {"id": "V4", "label": "V4", "desc": "box"}, {"id": "V2_C", "label": "V2_C", "desc": "dye"}],
            "model_order": ["SYN_G16", "SYN_BOX", "SYN_PER", "SYN_DYE"],
            "world_seed": 5201, "world_tag": "mirror_s_long", "gpu": "CPU",
            "k_frames": [0, 1], "n_frames": 2, "era_bounds": [0, 1200, 2400, 3600], "extract_sec": 0.01,
        },
        "world": {
            "pos_s": [[0.0, 0.5, 0.5]] * p_dim,
            "pos_mid": [[0.5, 0.5, 0.5]] * n_mid_syn8,
            "pos_mot": [[1.0, 0.5, 0.5]] * a_dim,
            "frames": syn_wframes,
        },
        "worlds": {"mirror_s_long": {"frames": syn_wframes}, "mirror_a4": {"frames": syn_wframes}},
        "geoms": {"g1": [[0.5, 0.5, 0.5]] * n_mid_syn16},
        "models": {
            "SYN_G16": _syn_model("SYN_G16", "closed_box", "closed_loop_io_source_sink", False, "V7", grid_n=16, n_mid_m=n_mid_syn16, world_tag="mirror_a4", geom_id="g1"),
            "SYN_BOX": _syn_model("SYN_BOX", "closed_box", "closed_loop_neuron_body_force", False, "V4"),
            "SYN_PER": _syn_model("SYN_PER", "periodic_yz", "closed_loop_neuron_body_force", False, "V4"),
            "SYN_DYE": _syn_model("SYN_DYE", "periodic_yz", "open_loop_sensory_wall", True, "V2_C"),
        },
    }
    html_out = dash.render_unified_flow_html(syn_payload)
    assert "<html" in html_out.lower() and '"schema_version":"mac_ns_flow_v2"' in html_out
    assert all(k in html_out for k in ("SYN_G16", "SYN_BOX", "SYN_PER", "SYN_DYE"))
    assert np.isfinite(float(len(html_out)))


def test_v6_mirror_a_stream_and_local_g16_resampling() -> None:
    """Verify CPU Mirror A sparse-ready stream and pure-local 16^3 K=8 reachability resampling."""
    cpu = torch.device("cpu")
    st = v6.build_v6_stream("mirror_a", [101, 202], split="dev", era_len=60, device=cpu)
    assert st.world_tag == "mirror_a"
    assert st.total_ticks == 180
    assert tuple(st.obs_unit.shape) == (180, 2, 16)
    assert torch.isfinite(st.obs_unit).all()
    ready_cnt = int(st.ready_unit.sum().item())
    assert 0 < ready_cnt < 180 * 2
    assert st.phase_unit is not None
    assert bool((st.phase_unit == PHASE_CUE1).any().item())
    assert bool((st.phase_unit == PHASE_READY).any().item())

    center = v6.make_v6_init_center("box768_k8_local")
    raw_genomes = center[None, :].repeat(2, 1)
    _, pb = g16.init_mac_v6_g16_batch(
        topo="box768_k8_local_g16",
        raw_genomes=raw_genomes,
        birth_seeds=[5201, 5202],
        port_dim=16,
        action_dim=4,
        device=cpu,
    )
    assert int(pb["k_syn"]) == 8
    assert int(pb["s_to_m_shortcuts"]) == 0
    assert tuple(pb["syn_nb_uT"].shape) == (2, 8, 772)
    for ui in range(2):
        gs = v6._compute_graph_stats(pb["syn_nb_uT"][ui].transpose(0, 1), 16, 768, 4)
        assert gs["s_to_m_shortcuts"] == 0
        assert gs["s_out_min"] >= 1
        assert gs["unreachable_pairs"] == 0
        assert gs["sm_hops_min"] >= 6


def test_v7_leaky_multinuclei_geometry_and_degeneracy() -> None:
    """Verify V7 51D multinuclei 6^3 lattice, reflection bounds, RBF trait modulation, and CPU dual_perm."""
    cpu = torch.device("cpu")
    try:
        v7._v7_dim("none", "multinuclei")
        raise AssertionError("Expected ValueError for mem_mode='none', spatial_mode='multinuclei'")
    except ValueError:
        pass

    rng = torch.Generator(device="cpu").manual_seed(20261208)
    pop = v7.sample_v7_init_population(8, mem_mode="leaky", spatial_mode="multinuclei", rng=rng)
    assert tuple(pop.shape) == (8, 51)
    dec = v7.decode_v7_genome(pop)
    assert dec["nuc_mu"].shape == (8, 3, 3)
    assert float(dec["nuc_mu"].min().item()) >= 0.099 and float(dec["nuc_mu"].max().item()) <= 0.901
    assert float((dec["nuc_mu"][0] - dec["nuc_mu"][1]).abs().max().item()) > 0.01

    # 1) Exact 0.0 degeneracy when nucleus traits match background traits
    c_deg = v7.make_v7_init_center("leaky", "multinuclei").clone()
    c_deg[15:18] = torch.tensor([-1.2, 0.8, -0.5])
    c_deg[27:30] = torch.tensor([1.1, -0.9, 0.7])
    c_deg[39:42] = torch.tensor([0.2, 0.4, -1.1])
    sb_deg, pb_deg = v7.init_mac_v7_batch(raw_genomes=c_deg[None, :], birth_seeds=[42], device=cpu)
    assert bool(pb_deg["per_neuron_params"]) and pb_deg["spatial_mode"] == "multinuclei"
    pos_mid = pb_deg["pos_src_u"][0, 16:784, :]
    assert float(pos_mid.min().item()) >= 0.0 and float(pos_mid.max().item()) <= 1.0
    bg_expected = v7._multinuclei_bg_coords(cpu)
    assert torch.allclose(pos_mid[:216], bg_expected, atol=1e-7)
    d_deg = v7.decode_v7_genome(c_deg)
    assert float((pb_deg["n_p4_b"][0, :, 0] - d_deg["a_act"]).abs().max().item()) == 0.0
    assert float((pb_deg["n_p4_b"][0, :, 1] - d_deg["c_f"]).abs().max().item()) == 0.0
    assert float((pb_deg["n_p4_b"][0, :, 2] - (1.0 - d_deg["lam_u"])).abs().max().item()) == 0.0
    assert float((pb_deg["n_p4_b"][0, :, 3] - d_deg["lam_e"]).abs().max().item()) == 0.0
    assert float((pb_deg["n_p2_b"][0, :, 0] - d_deg["eta_w"]).abs().max().item()) == 0.0
    assert float((pb_deg["n_p2_b"][0, :, 1] - (1.0 - d_deg["lam_w"])).abs().max().item()) == 0.0
    assert int(pb_deg["s_to_m_shortcuts"]) == 0
    gs = v6._compute_graph_stats(pb_deg["syn_nb_uT"][0].transpose(0, 1), 16, 768, 4)
    assert gs["s_to_m_shortcuts"] == 0 and gs["s_out_min"] >= 1 and gs["unreachable_pairs"] == 0

    # 2) Differentiated nuclei modulate per-neuron traits & preserve CPU dual_perm equivariance
    g_diff = pop[1].clone()
    g_diff[22] = 25.0  # nuc0 c_f != bg
    g_diff[35] = v2._logit(0.75)  # nuc1 lam_u != bg
    g_zero = v7._zero_v7_forcing_genes(g_diff, ("c_f",))
    for ci in (3, 22, 34, 46):
        assert float(g_zero[ci].item()) == 0.0

    sb_a, pb_a = v7.init_mac_v7_batch(raw_genomes=g_diff[None, :], birth_seeds=[77], device=cpu)
    assert float(pb_a["n_p4_b"][0, :, 1].std().item()) > 0.1
    assert float(pb_a["n_p4_b"][0, :, 2].std().item()) > 0.01

    pp = torch.tensor([15 - i for i in range(16)], dtype=torch.long)
    ap = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    sb_b, pb_b = v7.permute_mac_v7_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    st_small = v7.build_v7_stream("mirror_a4", [101], split="dev", era_len=4, device=cpu)
    k_t = 4
    v7.run_mac_v7_rollout_torch(
        b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, input_mode="pulse",
        r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
        obs_unit=st_small.obs_unit[:k_t], tgt_unit=st_small.target_unit[:k_t], rdy_unit=st_small.ready_unit[:k_t],
        score_mask=None, shuffled_rewards=None, state_bufs=sb_a, param_bufs=pb_a,
    )
    inv_ap = torch.argsort(ap)
    v7.run_mac_v7_rollout_torch(
        b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, input_mode="pulse",
        r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
        obs_unit=st_small.obs_unit[:k_t, :, pp].contiguous(),
        tgt_unit=inv_ap[st_small.target_unit[:k_t].long()].to(torch.int32).contiguous(),
        rdy_unit=st_small.ready_unit[:k_t], score_mask=None, shuffled_rewards=None,
        state_bufs=sb_b, param_bufs=pb_b,
    )
    tis_p = torch.cat([torch.arange(768, dtype=torch.long), 768 + ap], dim=0)
    assert float((sb_a["h"][:, tis_p] - sb_b["h"]).abs().max().item()) < 1e-6
    assert float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item()) < 1e-6


def test_v8_abc_genome_guard_degeneracy_and_cpu_invariants() -> None:
    """Verify V8 Arms A(54D)/B(56D)/C(56D) genome guards, Poisson zero-net-flux, omit_sensory, tax_neg005, dual_perm, and ablations on CPU."""
    cpu = torch.device("cpu")
    assert v8._v8_dim("a") == 54 and v8._v8_dim("b") == 56 and v8._v8_dim("c") == 56

    st_small = v7.build_v7_stream("mirror_a4", [101], split="dev", era_len=12, device=cpu)
    k_t = 12
    gumb = sample_gumbel_stream(k_t, 1, 4, seed=20261209, device=cpu)
    pp = torch.tensor([15 - i for i in range(16)], dtype=torch.long)
    ap = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    inv_ap = torch.argsort(ap)
    tis_p = torch.cat([torch.arange(768, dtype=torch.long), 768 + ap], dim=0)

    for arm, exp_dim in (("a", 54), ("b", 56), ("c", 56)):
        rng = torch.Generator(device="cpu").manual_seed(800 + exp_dim)
        pop = v8.sample_v8_init_population(4, arm=arm, rng=rng)
        assert tuple(pop.shape) == (4, exp_dim)
        extreme = pop.clone()
        extreme[0, 0] = 999.0
        extreme[0, 1] = -999.0
        extreme[0, 3] = float("nan")
        extreme[0, 15] = 200.0
        guarded = v8.guard_v8_raw_genome(extreme, arm)
        assert torch.isfinite(guarded).all()
        assert int(v8.decode_v8_genome(guarded[0], arm=arm)["d_ticks"].item()) <= 64
        assert float(guarded[0, 1].item()) >= -8.0 and float(guarded[0, 15].item()) <= 3.0

        # Exercise _apply_v8_shade_selection (with lethal respawn & guard enforcement)
        pop_sh = guarded.clone()
        off_sh = v8.sample_v8_init_population(4, arm=arm, rng=torch.Generator(device="cpu").manual_seed(900 + exp_dim))
        ph_sh = v8.v8_genome_to_phenotype_vec(pop_sh, arm=arm)
        ema_sh = torch.tensor([0.5, 0.2, 0.1, -1e6], dtype=torch.float32)
        p_sh = ema_sh.clone()
        o_sh = torch.tensor([0.6, 0.1, 0.2, -1e6], dtype=torch.float32)
        f_sh = torch.full((4,), 0.5, dtype=torch.float32)
        cr_sh = torch.full((4,), 0.7, dtype=torch.float32)
        sp_sh = [[0, 1, 2, 3]]
        mf_sh = torch.full((6,), 0.5, dtype=torch.float32)
        mcr_sh = torch.full((6,), 0.7, dtype=torch.float32)
        new_ph, sp_sh, _, _, _, _, _, hof_sh = v8._apply_v8_shade_selection(
            pop=pop_sh, offspring=off_sh, phenos=ph_sh, ema_scores=ema_sh,
            p_scores=p_sh, o_scores=o_sh, f_used=f_sh, cr_used=cr_sh,
            archive=[], mem_f=mf_sh, mem_cr=mcr_sh, mem_ptr=0,
            compat_thresh=1.5, hof=[(0.5, pop_sh[0].clone())], gen_idx=8,
            rng=torch.Generator(device="cpu").manual_seed(950 + exp_dim), arm=arm,
        )
        assert new_ph.shape == ph_sh.shape and torch.isfinite(new_ph).all()
        assert int(v8.decode_v8_genome(pop_sh[3], arm=arm)["d_ticks"].item()) <= 64
        assert len(hof_sh) >= 1 and sum(len(s) for s in sp_sh) == 4

        # Zero-dark & dual_perm & tax_neg005 on CPU
        g0 = v8.make_v8_init_center(arm).clone()
        g0[0] = math.log(2.0)
        sb_dk, pb_dk = v8.init_mac_v8_batch(raw_genomes=g0[None, :], birth_seeds=[55], arm=arm, r_bar_init=st_small.r_off, device=cpu)
        w0_dk = sb_dk["W_T"].clone()
        v8.run_mac_v8_rollout_torch(
            b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=True, input_mode="pulse",
            r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
            obs_unit=st_small.obs_unit[:k_t], tgt_unit=st_small.target_unit[:k_t], rdy_unit=st_small.ready_unit[:k_t],
            score_mask=None, gumbel_unit=gumb, shuffled_rewards=None, state_bufs=sb_dk, param_bufs=pb_dk,
        )
        assert float(sb_dk["h"].abs().max().item()) == 0.0 and float((sb_dk["W_T"] - w0_dk).abs().max().item()) == 0.0

        sb_a, pb_a = v8.init_mac_v8_batch(raw_genomes=g0[None, :], birth_seeds=[77], arm=arm, r_bar_init=st_small.r_off, device=cpu)
        sb_b, pb_b = v8.permute_mac_v8_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
        sb_tx, pb_tx = v8.init_mac_v8_batch(raw_genomes=g0[None, :], birth_seeds=[77], arm=arm, r_bar_init=st_small.r_off - 0.05, device=cpu)
        rh_a = torch.zeros((k_t, 1), dtype=torch.bool)
        rh_b = torch.zeros((k_t, 1), dtype=torch.bool)
        rh_tx = torch.zeros((k_t, 1), dtype=torch.bool)
        v8.run_mac_v8_rollout_torch(
            b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, input_mode="pulse",
            r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
            obs_unit=st_small.obs_unit[:k_t], tgt_unit=st_small.target_unit[:k_t], rdy_unit=st_small.ready_unit[:k_t],
            score_mask=None, gumbel_unit=gumb, shuffled_rewards=None, state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a,
        )
        v8.run_mac_v8_rollout_torch(
            b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, input_mode="pulse",
            r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
            obs_unit=st_small.obs_unit[:k_t, :, pp].contiguous(),
            tgt_unit=inv_ap[st_small.target_unit[:k_t].long()].to(torch.int32).contiguous(),
            rdy_unit=st_small.ready_unit[:k_t], score_mask=None, gumbel_unit=gumb[:, :, ap].contiguous(),
            shuffled_rewards=None, state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b,
        )
        v8.run_mac_v8_rollout_torch(
            b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, input_mode="pulse",
            r_hit=st_small.r_hit - 0.05, r_miss=st_small.r_miss - 0.05, r_off=st_small.r_off - 0.05,
            obs_unit=st_small.obs_unit[:k_t], tgt_unit=st_small.target_unit[:k_t], rdy_unit=st_small.ready_unit[:k_t],
            score_mask=None, gumbel_unit=gumb, shuffled_rewards=None, state_bufs=sb_tx, param_bufs=pb_tx, rec_ht=rh_tx,
        )
        assert not bool((rh_a ^ rh_b).any().item()), arm
        assert float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item()) < 1e-6, arm
        assert not bool((rh_a ^ rh_tx).any().item()), arm
        assert float((sb_a["W_T"] - sb_tx["W_T"]).abs().max().item()) < 1e-6, arm

        # Check Arm B/C zero_fb_flow and Arm C zero_nudge toggles exercise cleanly
        if arm in ("b", "c"):
            sb_zfb, pb_zfb = v8.init_mac_v8_batch(raw_genomes=g0[None, :], birth_seeds=[77], arm=arm, r_bar_init=st_small.r_off, device=cpu)
            v8.run_mac_v8_rollout_torch(
                b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, zero_fb_flow=True, input_mode="pulse",
                r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
                obs_unit=st_small.obs_unit[:k_t], tgt_unit=st_small.target_unit[:k_t], rdy_unit=st_small.ready_unit[:k_t],
                score_mask=None, gumbel_unit=gumb, shuffled_rewards=None, state_bufs=sb_zfb, param_bufs=pb_zfb,
            )
            assert torch.isfinite(sb_zfb["W_T"]).all()
        if arm == "c":
            g_zn = v8._zero_v8_genes(g0, ("kappa_nudge", "beta_nudge"), arm="c")
            assert float(v8.decode_v8_genome(g_zn, arm="c")["kappa_nudge"].item()) < 1e-9
            sb_zn, pb_zn = v8.init_mac_v8_batch(raw_genomes=g_zn[None, :], birth_seeds=[77], arm="c", r_bar_init=st_small.r_off, device=cpu)
            v8.run_mac_v8_rollout_torch(
                b_size=1, k_start=0, k_end=k_t, plastic=True, omit_sensory=False, input_mode="pulse",
                r_hit=st_small.r_hit, r_miss=st_small.r_miss, r_off=st_small.r_off,
                obs_unit=st_small.obs_unit[:k_t], tgt_unit=st_small.target_unit[:k_t], rdy_unit=st_small.ready_unit[:k_t],
                score_mask=None, gumbel_unit=gumb, shuffled_rewards=None, state_bufs=sb_zn, param_bufs=pb_zn,
            )
            assert torch.isfinite(sb_zn["W_T"]).all()

    # Exact 1-slice Poisson Green's function zero-net-flux & wall zero-normal-velocity check
    q15 = torch.zeros((2, 16, 16), dtype=torch.float32)
    q15[0, 2, 2] = +3.0
    q15[0, 13, 13] = -3.0
    q15[1, 4, 11] = +1.5
    q15[1, 11, 4] = -1.5
    pts = torch.rand((2, 16, 3), generator=torch.Generator(device="cpu").manual_seed(2026))
    vfb_pts, vx_fb, vy_fb, vz_fb = v8._solve_poisson_fb_torch(
        q_slice15_b=q15, px_t=pts[..., 0], py_t=pts[..., 1], pz_t=pts[..., 2],
    )
    assert torch.isfinite(vfb_pts).all()
    assert float(vx_fb[:, 0, :, :].abs().max().item()) == 0.0
    assert float(vy_fb[:, :, 0, :].abs().max().item()) == 0.0
    assert float(vz_fb[:, :, :, 0].abs().max().item()) == 0.0
    z1 = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    z2 = torch.zeros((2, 16, 1, 16), dtype=torch.float32)
    z3 = torch.zeros((2, 16, 16, 1), dtype=torch.float32)
    vx_e = torch.cat([vx_fb, z1], dim=1)
    vy_e = torch.cat([vy_fb, z2], dim=2)
    vz_e = torch.cat([vz_fb, z3], dim=3)
    div_fb = (vx_e[:, 1:] - vx_e[:, :-1] + vy_e[:, :, 1:] - vy_e[:, :, :-1] + vz_e[:, :, :, 1:] - vz_e[:, :, :, :-1]) * 16.0
    q_exp = torch.zeros((2, 16, 16, 16), dtype=torch.float32)
    q_exp[:, 15, :, :] = q15
    assert float((div_fb - q_exp).abs().max().item()) < 1e-5

    # Hardware-specific GPU profile dispatch, 34-SM 4060ti WDDM sizing, and 58-SM Linux L4 single-launch checks
    from types import SimpleNamespace
    from experiments.genomic_agent import (
        mac_ns_v8_kernel as k8,
        mac_ns_v8_kernel_4060ti as k4060,
        mac_ns_v8_kernel_l4 as kl4,
    )

    p_4060 = SimpleNamespace(major=8, minor=9, multi_processor_count=34, name="NVIDIA GeForce RTX 4060 Ti")
    p_l4 = SimpleNamespace(major=8, minor=9, multi_processor_count=58, name="NVIDIA L4")
    p_pro6000 = SimpleNamespace(major=12, minor=0, multi_processor_count=188, name="NVIDIA RTX PRO 6000 Blackwell")
    assert k8.resolve_v8_gpu_profile("auto", p_4060) == "4060ti"
    assert k8.resolve_v8_gpu_profile("auto", p_l4) == "l4"
    assert k8.resolve_v8_gpu_profile("auto", p_pro6000) == "sm120"

    assert k4060.suggest_4060ti_max_eval_b(16, n_dev=4, n_reps=1) == 136
    assert k4060.suggest_4060ti_max_eval_b(64, n_dev=4, n_reps=1) == 68
    assert k4060.suggest_4060ti_max_eval_b(64, n_dev=20, n_reps=4) == 80
    for arm_c in ("a", "b", "c"):
        for d_v in (1, 16, 32, 64):
            ch_w = k4060.suggest_4060ti_chunk_trials(d_v, arm=arm_c, b_size=136, platform="win32")
            assert 2 <= ch_w <= 3600
            assert ch_w * 4 * d_v <= (2800 if arm_c == "c" else 3600) + 4 * d_v
        assert k4060.suggest_4060ti_chunk_trials(64, arm=arm_c, b_size=136, platform="linux") == 3600

    assert kl4.suggest_l4_max_eval_b(64, n_dev=4, n_reps=1, platform="linux") == 768
    assert kl4.suggest_l4_chunk_trials(64, arm="c", b_size=768, platform="linux") == 3600
    assert kl4.suggest_l4_max_eval_b(64, n_dev=4, n_reps=1, platform="win32") == 68
    assert kl4.suggest_l4_chunk_trials(64, arm="c", b_size=68, platform="win32") == k4060.suggest_4060ti_chunk_trials(64, arm="c", b_size=68, platform="win32")

    # Fast-neural (768-thread) backend sizing
    assert k4060.suggest_4060ti_max_eval_b(64, n_dev=4, n_reps=1, fast_neural=True) == 768
    assert k4060.suggest_4060ti_chunk_trials(64, arm="c", b_size=768, platform="win32", fast_neural=True) >= 8
    assert kl4.suggest_l4_chunk_trials(64, arm="c", b_size=768, platform="win32", fast_neural=True) == k4060.suggest_4060ti_chunk_trials(64, arm="c", b_size=768, platform="win32", fast_neural=True)
    assert kl4.suggest_l4_chunk_trials(64, arm="c", b_size=768, platform="linux", fast_neural=True) == 3600


def test_v8_fast_spectral_butterflies_and_poisson_basis_cpu() -> None:
    """Verify exact radix-2 16-pt DCT-II/DST-I butterflies and 4-port Poisson basis superposition on CPU."""
    from experiments.genomic_agent import mac_ns_v6_grid16 as g16
    from experiments.genomic_agent import mac_ns_v8_credit as v8
    from experiments.genomic_agent import mac_ns_v8_kernel as k8

    # 1) Verify C macros generated by _spectral_butterfly_consts_cuda match _SPEC16_NP odd blocks
    src_g16 = k8.build_v8_g16_source(512)
    consts = {}
    for line in src_g16.splitlines():
        if line.startswith("#define ") and ("DCT4_" in line or "DST_" in line):
            _, name, val = line.split()
            consts[name] = float(val.rstrip("f"))
    isq8 = 1.0 / math.sqrt(8.0)

    def _py_dct4(d):
        u0r = d[0] * consts["DCT4_C0"] + d[7] * consts["DCT4_S0"]
        u0i = d[7] * consts["DCT4_C0"] - d[0] * consts["DCT4_S0"]
        u1r = d[2] * consts["DCT4_C1"] + d[5] * consts["DCT4_S1"]
        u1i = d[5] * consts["DCT4_C1"] - d[2] * consts["DCT4_S1"]
        u2r = d[4] * consts["DCT4_C2"] + d[3] * consts["DCT4_S2"]
        u2i = d[3] * consts["DCT4_C2"] - d[4] * consts["DCT4_S2"]
        u3r = d[6] * consts["DCT4_C3"] + d[1] * consts["DCT4_S3"]
        u3i = d[1] * consts["DCT4_C3"] - d[6] * consts["DCT4_S3"]
        ar0, ai0, ar2, ai2 = u0r + u2r, u0i + u2i, u0r - u2r, u0i - u2i
        ar1, ai1, ar3, ai3 = u1r + u3r, u1i + u3i, u1r - u3r, u1i - u3i
        v0r, v0i, v2r, v2i = ar0 + ar1, ai0 + ai1, ar0 - ar1, ai0 - ai1
        v1r, v1i, v3r, v3i = ar2 + ai3, ai2 - ar3, ar2 - ai3, ai2 + ar3
        inv_s2 = 1.0 / math.sqrt(2.0)
        return np.array([
            v0r,
            v3r * consts["DCT4_PC1"] - v3i * consts["DCT4_PS1"],
            v1r * consts["DCT4_PC1"] + v1i * consts["DCT4_PS1"],
            (v2r - v2i) * inv_s2,
            (v2r + v2i) * inv_s2,
            v1r * consts["DCT4_PS1"] - v1i * consts["DCT4_PC1"],
            v3r * consts["DCT4_PS1"] + v3i * consts["DCT4_PC1"],
            -v0i,
        ], dtype=np.float32)

    def _py_dst1_odd(s):
        t0, t4 = isq8 * s[0], 0.25 * s[4]
        a = consts["DST_D8S"] * s[2] + consts["DST_D8C"] * s[6]
        b = consts["DST_D8C"] * s[2] - consts["DST_D8S"] * s[6]
        e0, e1, e2, e3 = (t0 + t4) + a, (-t0 + t4) + b, (t0 - t4) + b, (-t0 - t4) + a
        o0 = consts["DST_S1"] * s[1] + consts["DST_S3"] * s[3] + consts["DST_S5"] * s[5] + consts["DST_S7"] * s[7]
        o1 = consts["DST_S3"] * s[1] + consts["DST_S7"] * s[3] + consts["DST_S1"] * s[5] - consts["DST_S5"] * s[7]
        o2 = consts["DST_S5"] * s[1] + consts["DST_S1"] * s[3] - consts["DST_S7"] * s[5] + consts["DST_S3"] * s[7]
        o3 = consts["DST_S7"] * s[1] - consts["DST_S5"] * s[3] + consts["DST_S3"] * s[5] - consts["DST_S1"] * s[7]
        return np.array([o0 + e0, o1 + e1, o2 + e2, o3 + e3, o3 - e3, o2 - e2, o1 - e1, o0 - e0], dtype=np.float32)

    rng_np = np.random.default_rng(123)
    for vec in rng_np.standard_normal((16, 8)).astype(np.float32):
        assert np.max(np.abs(_py_dct4(vec) - (g16._SPEC16_NP["dct2_odd16"] @ vec))) < 1e-6
        assert np.max(np.abs(_py_dst1_odd(vec) - (g16._SPEC16_NP["dst1_odd16"] @ vec))) < 1e-6

    # 2) Verify build_v8_fb_basis_u matches _solve_poisson_fb_torch superposition & motor permutation equivariance
    cpu = torch.device("cpu")
    raw_b = v8.make_v8_init_center("b").unsqueeze(0).repeat(2, 1)
    sb_full, pb_full = v8.init_mac_v8_batch(raw_genomes=raw_b, birth_seeds=[41, 42], arm="b", device=cpu, need_fluid_out=True)
    sb_fast, pb_fast = v8.init_mac_v8_batch(raw_genomes=raw_b, birth_seeds=[41, 42], arm="b", device=cpu, need_fluid_out=False)
    assert "grid_vx" not in sb_fast and "fb_basis_u" in pb_fast and "syn_nb_m_u32" in pb_fast
    assert float((sb_full["W_T"] - sb_fast["W_T"]).abs().max().item()) == 0.0

    dm_rand = torch.tensor([[0.8, -0.3, -0.2, -0.3], [-0.4, 0.9, -0.1, -0.4]], dtype=torch.float32)
    io_p15 = pb_full["io_cell_port_u"][:, 15 * 256 : 16 * 256]
    io_w15 = pb_full["io_cell_w_u"][:, 15 * 256 : 16 * 256]
    q15_ref = torch.where(io_p15 >= 16, io_w15 * dm_rand.gather(1, (io_p15 - 16).clamp_min(0).long()), 0.0).reshape(2, 16, 16)
    pos_mid = pb_full["pos_src_u"][:, 16 : 16 + v8.N_MID, :]
    vfb_ref, _, _, _ = v8._solve_poisson_fb_torch(q_slice15_b=q15_ref, px_t=pos_mid[..., 0], py_t=pos_mid[..., 1], pz_t=pos_mid[..., 2])
    vfb_basis = (dm_rand[:, None, :, None] * pb_fast["fb_basis_u"][..., :3]).sum(dim=2)
    assert float((vfb_ref - vfb_basis).abs().max().item()) < 1e-5

    pp = torch.randperm(16, generator=torch.Generator(device="cpu").manual_seed(99))
    ap = torch.randperm(4, generator=torch.Generator(device="cpu").manual_seed(100))
    _, pb_perm = v8.permute_mac_v8_state_and_params(sb_fast, pb_fast, port_perm=pp, action_perm=ap)
    assert float((pb_fast["fb_basis_u"][:, :, ap, :] - pb_perm["fb_basis_u"]).abs().max().item()) < 1e-6
