"""Fast CPU-only offline unit tests for MAC Navier-Stokes V2/V3/V4 kernels and `mac-ns-fluid-v1` evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v3_neuforce as v3
from experiments.genomic_agent import mac_ns_v4_box as v4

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
    """Verify the 6 promoted evidence JSONs and 3 HTML dashboards exist, parse cleanly, and leak zero paths/secrets."""
    json_files = (
        "neg_weight_shade_ablation_results.json",
        "bipolar_tanh_shade_results.json",
        "ns_bleed_hbar_results.json",
        "ns_mac_hbar_results.json",
        "ns_mac_v2_abc_results.json",
        "ns_mac_v3_neuforce_results.json",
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

    path_leak_pat = re.compile(r"(C:\\Users|Users[/\\]Jerry|f:\\agi|f:/agi|wxid_|192\.168\.0\.120)", re.IGNORECASE)
    for html_fn in ("convergence_curves.html", "flow_3d_viewer.html", "flow_3d_neuforce.html"):
        hp = EV_DIR / html_fn
        assert hp.is_file(), f"Missing promoted HTML dashboard: {hp}"
        txt = hp.read_text(encoding="utf-8")
        assert "<html" in txt.lower() and "<script" in txt.lower(), f"Malformed HTML dashboard: {html_fn}"
        assert not path_leak_pat.search(txt), f"Unexpected personal host path leak in {html_fn}"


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
