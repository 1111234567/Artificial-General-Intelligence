"""Unified variant specification, registry, and execution adapter for V2/V3/V4 MAC Navier-Stokes fluid models.

Provides a single version-agnostic code interface over:
- ``v2_arm_a`` / ``v2_arm_b`` / ``v2_arm_c`` (periodic ``y/z`` open-loop MAC NS in :mod:`mac_ns_v2_abc`)
- ``v3_neuforce`` (periodic ``y/z`` closed-loop neuron body forcing in :mod:`mac_ns_v3_neuforce`)
- ``v4_box`` (6-walled closed box ``[0, 1]^3`` in :mod:`mac_ns_v4_box`)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v3_neuforce as v3
from experiments.genomic_agent import mac_ns_v4_box as v4
from experiments.genomic_agent import mac_ns_v6_ioflow as v6
from experiments.genomic_agent import mac_ns_v6_grid16 as g16
from experiments.genomic_agent import mac_ns_v7_pure as v7

BOUNDARY_MODES: tuple[str, ...] = ("periodic_yz", "closed_box")
FORCING_MODES: tuple[str, ...] = ("open_loop_sensory_wall", "closed_loop_neuron_body_force", "closed_loop_io_source_sink")


def _finite_float(val: float, name: str = "") -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite scalar {name or 'value'}: {val}")
    return x


@dataclass(frozen=True)
class MacNSVariantSpec:
    """Declarative metadata describing one MAC Navier-Stokes fluid model family."""

    variant_id: str
    version_group: str
    display_name: str
    dim: int
    boundary_mode: str
    forcing_mode: str
    has_dye: bool
    grid_shape: tuple[int, int, int] = (8, 8, 8)
    default_n_mid: int = 192
    default_results_relpath: str = ""
    default_ckpt_dir_relpath: str = ""
    default_ckpt_pattern: str = ""
    genome_keys_show: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.boundary_mode not in BOUNDARY_MODES:
            raise ValueError(f"Unsupported boundary_mode={self.boundary_mode!r}; expected one of {BOUNDARY_MODES}")
        if self.forcing_mode not in FORCING_MODES:
            raise ValueError(f"Unsupported forcing_mode={self.forcing_mode!r}; expected one of {FORCING_MODES}")
        if len(self.grid_shape) != 3 or any(n <= 0 for n in self.grid_shape):
            raise ValueError(f"Invalid grid_shape={self.grid_shape!r}")


@dataclass
class MacNSAdapter:
    """Version-agnostic execution and snapshot interface for a registered MAC Navier-Stokes variant."""

    spec: MacNSVariantSpec
    _make_init_center: Callable[[], torch.Tensor]
    _decode_genome: Callable[[torch.Tensor], dict[str, torch.Tensor]]
    _genome_to_phenotype: Callable[[torch.Tensor], torch.Tensor]
    _init_batch: Callable[..., tuple[dict[str, Any], dict[str, Any]]]
    _permute_state_and_params: Callable[..., tuple[dict[str, Any], dict[str, Any]]]
    _rollout_cuda: Callable[..., None]
    _rollout_torch: Callable[..., None]
    _sync_W_T: Callable[[dict[str, Any], dict[str, Any]], None] = v2.sync_W_T_from_L
    _arm_key: str | None = None

    def sync_W_T(self, state_bufs: dict[str, Any], param_bufs: dict[str, Any]) -> None:
        """Synchronize packed/interleaved weights back into canonical ``W_T`` view."""
        self._sync_W_T(state_bufs, param_bufs)

    def make_init_center(self) -> torch.Tensor:
        """Return the unconstrained FP32 reference genome center of shape ``(spec.dim,)``."""
        return self._make_init_center()

    def decode_genome(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decode raw unconstrained genome ``(..., spec.dim)`` into physical parameters."""
        return self._decode_genome(raw)

    def genome_to_phenotype(self, raw: torch.Tensor) -> torch.Tensor:
        """Project raw genomes into phenotypic distance space for Speciated SHADE."""
        return self._genome_to_phenotype(raw)

    def init_batch(
        self,
        *,
        raw_genomes: torch.Tensor,
        birth_seeds: list[int],
        port_dim: int,
        n_mid: int,
        action_dim: int,
        device: torch.device,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Allocate and initialize batched tissue state and parameter buffers."""
        return self._init_batch(
            raw_genomes=raw_genomes,
            birth_seeds=birth_seeds,
            port_dim=port_dim,
            n_mid=n_mid,
            action_dim=action_dim,
            device=device,
        )

    def permute_state_and_params(
        self,
        state_bufs: dict[str, Any],
        param_bufs: dict[str, Any],
        *,
        port_perm: torch.Tensor,
        action_perm: torch.Tensor,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Apply simultaneous sensory + motor permutations to initialized buffers."""
        return self._permute_state_and_params(
            state_bufs,
            param_bufs,
            port_perm=port_perm,
            action_perm=action_perm,
        )

    def rollout(
        self,
        *,
        b_size: int,
        k_start: int,
        k_end: int,
        plastic: bool,
        omit_sensory: bool,
        frozen_fluid: bool = False,
        r_hit: float,
        r_miss: float,
        r_off: float,
        obs_unit: torch.Tensor,
        tgt_unit: torch.Tensor,
        rdy_unit: torch.Tensor,
        score_mask: torch.Tensor | None,
        shuffled_rewards: torch.Tensor | None,
        state_bufs: dict[str, Any],
        param_bufs: dict[str, Any],
        rec_rew: torch.Tensor | None = None,
        rec_cm: torch.Tensor | None = None,
        rec_ht: torch.Tensor | None = None,
        diag_acc: torch.Tensor | None = None,
        diag_max_w: torch.Tensor | None = None,
        chunk_trials: int = 1200,
        backend: str = "auto",
        quantize_u_s16: bool = True,
    ) -> None:
        """Advance batched rollout across ``[k_start, k_end)`` via CUDA or pure PyTorch backend."""
        if backend not in ("auto", "cuda", "torch"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'cuda', or 'torch'")
        use_cuda = (backend == "cuda") or (backend == "auto" and obs_unit.is_cuda)
        common_kwargs: dict[str, Any] = {
            "b_size": int(b_size),
            "k_start": int(k_start),
            "k_end": int(k_end),
            "plastic": bool(plastic),
            "omit_sensory": bool(omit_sensory),
            "frozen_fluid": bool(frozen_fluid),
            "r_hit": float(r_hit),
            "r_miss": float(r_miss),
            "r_off": float(r_off),
            "obs_unit": obs_unit,
            "tgt_unit": tgt_unit,
            "rdy_unit": rdy_unit,
            "score_mask": score_mask,
            "shuffled_rewards": shuffled_rewards,
            "state_bufs": state_bufs,
            "param_bufs": param_bufs,
            "rec_rew": rec_rew,
            "rec_cm": rec_cm,
            "rec_ht": rec_ht,
            "diag_acc": diag_acc,
            "diag_max_w": diag_max_w,
        }
        if use_cuda:
            self._rollout_cuda(**common_kwargs, chunk_trials=int(chunk_trials))
        else:
            self._rollout_torch(**common_kwargs, quantize_u_s16=bool(quantize_u_s16))

    def load_genome_checkpoint(self, ckpt_path: Path | str) -> torch.Tensor:
        """Load a 1D FP32 CPU genome tensor from a ``.pt`` checkpoint and verify dimension."""
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            raw = obj.get("genome", obj.get("best_genome"))
            if raw is None:
                raise KeyError(f"Checkpoint dict {p} contains neither 'genome' nor 'best_genome'")
        elif isinstance(obj, torch.Tensor):
            raw = obj
        else:
            raise TypeError(f"Unsupported checkpoint payload type {type(obj).__name__} in {p}")
        g = torch.as_tensor(raw, dtype=torch.float32, device="cpu").detach().reshape(-1).contiguous()
        if int(g.numel()) != int(self.spec.dim):
            raise ValueError(f"{self.spec.variant_id} expects dim={self.spec.dim}, got {g.numel()} in {p}")
        if not bool(torch.isfinite(g).all().item()):
            raise ValueError(f"Non-finite genome entries in {p}")
        return g

    def load_seed_result(self, results_json_path: Path | str, seed: int) -> dict[str, Any]:
        """Load one seed's evaluation block from V2 multi-arm or V3/V4 single-arm results JSON."""
        p = Path(results_json_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        s_key = str(seed)
        if self._arm_key is not None:
            arms = data.get("arms")
            if not isinstance(arms, dict) or self._arm_key not in arms:
                raise KeyError(f"Missing arms[{self._arm_key!r}] in {p}")
            per_seed = arms[self._arm_key]["per_seed"]
        else:
            per_seed = data["per_seed"]
        if s_key not in per_seed:
            raise KeyError(f"Seed {s_key!r} not found in {p}")
        return per_seed[s_key]

    def format_genome_summary(self, decoded_genome: dict[str, Any]) -> dict[str, int | float]:
        """Format curated ``spec.genome_keys_show`` parameters for display and JSON export."""
        out: dict[str, int | float] = {}
        for k in self.spec.genome_keys_show:
            if k not in decoded_genome:
                continue
            val = decoded_genome[k]
            if isinstance(val, torch.Tensor):
                val = val.item()
            if k == "d_ticks":
                out[k] = int(val)
            else:
                out[k] = float(f"{_finite_float(float(val), k):.5g}")
        return out

    @torch.no_grad()
    def extract_field_snapshot(
        self,
        state_bufs: dict[str, Any],
        param_bufs: dict[str, Any],
        *,
        dec: dict[str, Any] | None = None,
        batch_idx: int = 0,
    ) -> dict[str, Any]:
        """Sync packed synapses and extract cell-centered 3D fields and diagnostics for ``batch_idx``."""
        self.sync_W_T(state_bufs, param_bufs)
        nx, ny, nz = self.spec.grid_shape
        n_cells = nx * ny * nz
        if int(state_bufs["grid_vx"].shape[1]) != n_cells:
            raise ValueError(f"Expected {n_cells} cells, got {tuple(state_bufs['grid_vx'].shape)}")

        dev = state_bufs["grid_vx"].device
        gvx = state_bufs["grid_vx"][batch_idx].reshape(nx, ny, nz)
        gvy = state_bufs["grid_vy"][batch_idx].reshape(nx, ny, nz)
        gvz = state_bufs["grid_vz"][batch_idx].reshape(nx, ny, nz)
        gp = state_bufs["grid_p"][batch_idx].reshape(nx, ny, nz)

        gvx_pad = torch.cat([gvx, torch.zeros((1, ny, nz), dtype=gvx.dtype, device=dev)], dim=0)
        ux_c = 0.5 * (gvx_pad[:-1] + gvx_pad[1:])
        if self.spec.boundary_mode == "periodic_yz":
            uy_c = 0.5 * (gvy + torch.roll(gvy, shifts=-1, dims=1))
            uz_c = 0.5 * (gvz + torch.roll(gvz, shifts=-1, dims=2))
            div_g = (
                (gvx_pad[1:] - gvx_pad[:-1])
                + (torch.roll(gvy, -1, 1) - gvy)
                + (torch.roll(gvz, -1, 2) - gvz)
            ) * float(nx)
            ex = float(ux_c.pow(2).sum().item())
            ey = float(uy_c.pow(2).sum().item())
            ez = float(uz_c.pow(2).sum().item())
            etot = max(1e-30, ex + ey + ez)
            vx_efrac, vy_efrac, vz_efrac = ex / etot, ey / etot, ez / etot
            div_rms = float(div_g.pow(2).mean().sqrt().item())
            dw_dy = (torch.roll(uz_c, -1, 1)[1:-1] - torch.roll(uz_c, 1, 1)[1:-1]) * (0.5 * float(ny))
            dv_dz = (torch.roll(uy_c, -1, 2)[1:-1] - torch.roll(uy_c, 1, 2)[1:-1]) * (0.5 * float(nz))
            du_dz = (torch.roll(ux_c, -1, 2)[1:-1] - torch.roll(ux_c, 1, 2)[1:-1]) * (0.5 * float(nz))
            dw_dx = (uz_c[2:] - uz_c[:-2]) * (0.5 * float(nx))
            dv_dx = (uy_c[2:] - uy_c[:-2]) * (0.5 * float(nx))
            du_dy = (torch.roll(ux_c, -1, 1)[1:-1] - torch.roll(ux_c, 1, 1)[1:-1]) * (0.5 * float(ny))
            cx, cy, cz = dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy
            curl_rms = float((cx * cx + cy * cy + cz * cz).mean().sqrt().item())
        else:
            gvy_pad = torch.cat([gvy, torch.zeros((nx, 1, nz), dtype=gvy.dtype, device=dev)], dim=1)
            gvz_pad = torch.cat([gvz, torch.zeros((nx, ny, 1), dtype=gvz.dtype, device=dev)], dim=2)
            uy_c = 0.5 * (gvy_pad[:, :-1] + gvy_pad[:, 1:])
            uz_c = 0.5 * (gvz_pad[:, :, :-1] + gvz_pad[:, :, 1:])
            if (nx, ny, nz) == (16, 16, 16):
                vx_efrac, vy_efrac, vz_efrac, div_rms, curl_rms = g16._compute_box16_vorticity_and_energy(
                    gvx[None], gvy[None], gvz[None]
                )
            else:
                vx_efrac, vy_efrac, vz_efrac, div_rms, curl_rms = v4._compute_box_vorticity_and_energy(
                    gvx[None], gvy[None], gvz[None]
                )

        vx_n = state_bufs["vel_x"][batch_idx]
        vy_n = state_bufs["vel_y"][batch_idx]
        vz_n = state_bufs["vel_z"][batch_idx]
        vn = torch.sqrt(vx_n * vx_n + vy_n * vy_n + vz_n * vz_n)
        v_align = vx_n / vn.clamp_min(1e-8)
        transv = torch.sqrt(vy_n * vy_n + vz_n * vz_n)
        vel_neu = torch.stack([vx_n, vy_n, vz_n], dim=-1)
        sp_div = v4._compute_spatial_dir_diversity(vel_neu) if float(vn.max().item()) > 1e-12 else 0.0

        n_tis = int(param_bufs["n_tis"])
        p_node = state_bufs["p"][batch_idx]
        h_node = state_bufs["h"][batch_idx]
        if "u" in state_bufs and "theta" in state_bufs:
            u_eff_t = state_bufs["u"][batch_idx] + state_bufs["theta"][batch_idx]
        else:
            u_eff_t = h_node.clone()
            if "z_mot" in state_bufs:
                n_mid_cur = int(param_bufs["n_mid"])
                u_eff_t[n_mid_cur:] = state_bufs["z_mot"][batch_idx]
        w_t = state_bufs["W_T"][batch_idx]

        metrics: dict[str, float] = {
            "v_norm": _finite_float(float(vn.mean().item()), "v_norm"),
            "vx_align": _finite_float(float(v_align.mean().item()), "vx_align"),
            "transv": _finite_float(float(transv.mean().item()), "transv"),
            "vx_efrac": _finite_float(vx_efrac, "vx_efrac"),
            "vy_efrac": _finite_float(vy_efrac, "vy_efrac"),
            "vz_efrac": _finite_float(vz_efrac, "vz_efrac"),
            "spatial_div": _finite_float(sp_div, "spatial_div"),
            "curl_rms": _finite_float(curl_rms, "curl_rms"),
            "div_rms": _finite_float(div_rms, "div_rms"),
            "p_mean": _finite_float(float(p_node.mean().item()), "p_mean"),
            "p_abs_mean": _finite_float(float(gp.abs().mean().item()), "p_abs_mean"),
            "W_rms": _finite_float(float(w_t.to(torch.float64).pow(2).mean().sqrt().item()), "W_rms"),
        }

        u_bias = torch.zeros((n_tis,), dtype=u_eff_t.dtype, device=dev)
        dp_np: np.ndarray | None = None
        dm_np: np.ndarray | None = None
        if self.spec.has_dye and "grid_dp" in state_bufs and "grid_dm" in state_bufs:
            gdp = state_bufs["grid_dp"][batch_idx].reshape(nx, ny, nz).clamp_min(0.0)
            gdm = state_bufs["grid_dm"][batch_idx].reshape(nx, ny, nz).clamp_min(0.0)
            dp_np = gdp.detach().cpu().numpy().reshape(n_cells)
            dm_np = gdm.detach().cpu().numpy().reshape(n_cells)

            p_dim = int(param_bufs["port_dim"])
            geom_idx = int(param_bufs["geom_id_b"][batch_idx].item())
            pos_tis = param_bufs["pos_src_u"][geom_idx : geom_idx + 1, p_dim:, :]
            px, py, pz = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]
            dp_n = torch.clamp_min(v2._torch_sample_mac_center(gdp[None], px, py, pz, "p"), 0.0)
            dm_n = torch.clamp_min(v2._torch_sample_mac_center(gdm[None], px, py, pz, "p"), 0.0)
            dp_sat = dp_n / (dp_n + 1.0)
            dm_sat = dm_n / (dm_n + 1.0)

            def _scalar_param(key: str) -> float:
                if dec is not None and key in dec:
                    t = dec[key]
                    return float(t[batch_idx].item() if isinstance(t, torch.Tensor) and t.ndim >= 1 else t)
                b_key = f"{key}_b"
                return float(param_bufs[b_key][batch_idx].item())

            m_dye = 2.0 * torch.sigmoid(
                _scalar_param("w_pl_dp") * dp_sat + _scalar_param("w_pl_dm") * dm_sat + _scalar_param("b_pl_dye")
            )
            u_bias_t = _scalar_param("w_u_dp") * dp_sat + _scalar_param("w_u_dm") * dm_sat
            u_bias = u_bias_t[0]
            metrics.update(
                {
                    "dp_sat": _finite_float(float(dp_sat.mean().item()), "dp_sat"),
                    "dm_sat": _finite_float(float(dm_sat.mean().item()), "dm_sat"),
                    "m_dye": _finite_float(float(m_dye.mean().item()), "m_dye"),
                    "m_std": _finite_float(float(m_dye.std(dim=1).mean().item()), "m_std"),
                    "u_bias": _finite_float(float(u_bias.mean().item()), "u_bias"),
                }
            )

        return {
            "ux_c": ux_c.detach().cpu().numpy().reshape(n_cells),
            "uy_c": uy_c.detach().cpu().numpy().reshape(n_cells),
            "uz_c": uz_c.detach().cpu().numpy().reshape(n_cells),
            "p_grid": gp.detach().cpu().numpy().reshape(n_cells),
            "h_node": h_node.detach().cpu().numpy().reshape(n_tis),
            "dp_grid": dp_np,
            "dm_grid": dm_np,
            "u_eff": (u_eff_t + u_bias).detach().cpu().numpy().reshape(n_tis),
            "metrics": metrics,
        }


def _init_v6_192_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if int(n_mid) != 192:
        raise ValueError(f"v6_ioflow_192 requires n_mid=192, got {n_mid}")
    return v6.init_mac_v6_box_batch(
        topo="box192_k32",
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=port_dim,
        action_dim=action_dim,
        device=device,
    )


def _init_v6_g16_768_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if int(n_mid) != 768:
        raise ValueError(f"v6_grid16_768 requires n_mid=768, got {n_mid}")
    return g16.init_mac_v6_g16_batch(
        topo="box768_k32_local_g16",
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=port_dim,
        action_dim=action_dim,
        device=device,
    )


def _init_v7_pure_768_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if int(n_mid) != 768:
        raise ValueError(f"v7_pure_768 requires n_mid=768, got {n_mid}")
    return v7.init_mac_v7_batch(
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=port_dim,
        action_dim=action_dim,
        device=device,
    )


def _sync_v7_W_T(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    del pb
    v7.sync_v7_W_T_from_L(sb)


_REGISTRY: dict[str, MacNSAdapter] = {}


def register_mac_ns_variant(adapter: MacNSAdapter, *, overwrite: bool = False) -> MacNSAdapter:
    """Register a :class:`MacNSAdapter` in the global variant registry."""
    vid = adapter.spec.variant_id
    if not overwrite and vid in _REGISTRY:
        raise ValueError(f"Duplicate MAC NS variant registration: {vid!r}")
    _REGISTRY[vid] = adapter
    return adapter


def get_mac_ns_variant(variant_id: str) -> MacNSAdapter:
    """Look up a registered :class:`MacNSAdapter` by ``variant_id``."""
    if variant_id not in _REGISTRY:
        avail = ", ".join(_REGISTRY.keys())
        raise KeyError(f"Unknown MAC NS variant {variant_id!r}; available: {avail}")
    return _REGISTRY[variant_id]


def list_mac_ns_variants(*, version_group: str | None = None) -> list[MacNSAdapter]:
    """Return registered variants in registration order, optionally filtered by ``version_group``."""
    items = list(_REGISTRY.values())
    if version_group is not None:
        items = [a for a in items if a.spec.version_group == version_group]
    return items


def assert_variant_dual_perm_equivariance(
    variant_id: str,
    *,
    device: torch.device = torch.device("cpu"),
    seed: int = 7788,
    atol: float = 1e-5,
) -> None:
    """Assert pure-FP32 simultaneous ``(S + M)`` permutation equivariance for any registered variant."""
    adapter = get_mac_ns_variant(variant_id)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    p_dim = 16
    n_mid = int(adapter.spec.default_n_mid)
    a_dim = 4
    b_size = 2
    t_steps = 3 if adapter.spec.grid_shape[0] >= 16 else 6

    pp = torch.randperm(p_dim, generator=gen).to(device=device)
    ap = torch.randperm(a_dim, generator=gen).to(device=device)
    inv_ap = torch.argsort(ap.cpu()).to(device=device)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)

    obs = (torch.randint(0, 2, (t_steps, b_size, p_dim), generator=gen) * 2 - 1).to(device=device, dtype=torch.float32)
    tgt = torch.randint(0, a_dim, (t_steps, b_size), generator=gen, dtype=torch.int32).to(device=device)
    if t_steps == 3:
        rdy = torch.tensor([[0, 0], [1, 1], [1, 1]], dtype=torch.uint8, device=device)
    else:
        rdy = torch.tensor([[0, 0], [0, 0], [1, 1], [0, 0], [1, 1], [1, 1]], dtype=torch.uint8, device=device)
    mask = torch.ones((t_steps,), dtype=torch.uint8, device=device)

    obs_perm = obs[:, :, pp].contiguous()
    tgt_perm = inv_ap[tgt.long()].to(torch.int32).contiguous()

    raw = adapter.make_init_center().to(device=device, dtype=torch.float32).unsqueeze(0).repeat(b_size, 1)
    raw[:, 0] = math.log(6.0)
    if variant_id == "v2_arm_b":
        raw[:, 23] = 1.25
    elif variant_id == "v2_arm_c":
        raw[:, 31] = 0.8
        raw[:, 34] = -0.6
    elif variant_id in ("v3_neuforce", "v4_box"):
        raw[:, 18] = 1.8
        raw[:, 19] = -0.9
    elif variant_id in ("v6_ioflow_192", "v6_grid16_768"):
        raw[:, 18] = 1.8
        raw[:, 19] = -0.9
        raw[:, 25] = 2.0
        raw[:, 26] = -0.8
        raw[:, 27] = -1.5
        raw[:, 28] = 0.7
    elif variant_id == "v7_pure_768":
        raw[:, 0] = math.log(12.0)

    sb_a, pb_a = adapter.init_batch(
        raw_genomes=raw, birth_seeds=[5201, 5202], port_dim=p_dim, n_mid=n_mid, action_dim=a_dim, device=device
    )
    sb_b, pb_b = adapter.permute_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)

    ht_a = torch.zeros((t_steps, b_size), dtype=torch.uint8, device=device)
    ht_b = torch.zeros((t_steps, b_size), dtype=torch.uint8, device=device)

    roll_common = dict(
        b_size=b_size, k_start=0, k_end=t_steps, plastic=True, omit_sensory=False, frozen_fluid=False,
        r_hit=1.0, r_miss=-1.0, r_off=0.0, score_mask=mask, shuffled_rewards=None,
    )
    adapter.rollout(obs_unit=obs, tgt_unit=tgt, rdy_unit=rdy, state_bufs=sb_a, param_bufs=pb_a, rec_ht=ht_a, **roll_common)
    adapter.rollout(obs_unit=obs_perm, tgt_unit=tgt_perm, rdy_unit=rdy, state_bufs=sb_b, param_bufs=pb_b, rec_ht=ht_b, **roll_common)

    adapter.sync_W_T(sb_a, pb_a)
    adapter.sync_W_T(sb_b, pb_b)

    assert int((ht_a != ht_b).sum().item()) == 0, f"Action parity mismatch for {variant_id}"
    assert float((sb_a["W_T"][:, :, tis_perm] - sb_b["W_T"]).abs().max().item()) < atol, f"W_T drift in {variant_id}"
    assert float((sb_a["h"][:, tis_perm] - sb_b["h"]).abs().max().item()) < atol, f"h drift in {variant_id}"
    assert float((sb_a["vel_x"][:, tis_perm] - sb_b["vel_x"]).abs().max().item()) < atol, f"vel_x drift in {variant_id}"
    assert float((sb_a["grid_p"] - sb_b["grid_p"]).abs().max().item()) < atol, f"grid_p drift in {variant_id}"


def _register_builtin_variants() -> None:
    v2_base_keys = ("d_ticks", "h_target", "l_syn", "c_alpha", "nu", "gamma_p", "c_s", "mu_visc", "mu_adv", "c_in", "beta_flow_pl")
    v2_specs = (
        (
            "v2_arm_a", "A", "V2 Arm A (开环绝对基准)", 23,
            v2_base_keys,
        ),
        (
            "v2_arm_b", "B", "V2 Arm B (开环带符号)", 24,
            v2_base_keys + ("c_sgn",),
        ),
        (
            "v2_arm_c", "C", "V2 Arm C (双染色通道)", 36,
            v2_base_keys + ("gamma_dp", "gamma_dm", "c_in_dp", "c_in_dm", "w_pl_dp", "w_pl_dm", "b_pl_dye", "w_u_dp", "w_u_dm"),
        ),
    )
    for vid, arm, dname, dim, gkeys in v2_specs:
        register_mac_ns_variant(
            MacNSAdapter(
                spec=MacNSVariantSpec(
                    variant_id=vid,
                    version_group="V2",
                    display_name=dname,
                    dim=dim,
                    boundary_mode="periodic_yz",
                    forcing_mode="open_loop_sensory_wall",
                    has_dye=(arm == "C"),
                    default_results_relpath="ns_mac_v2_abc_results.json",
                    default_ckpt_dir_relpath="abc_v2_runs",
                    default_ckpt_pattern=f"{arm}_s{{seed}}.pt",
                    genome_keys_show=gkeys,
                ),
                _make_init_center=partial(v2.make_v2_init_center, arm),
                _decode_genome=partial(v2.decode_v2_genome, arm=arm),
                _genome_to_phenotype=partial(v2.v2_genome_to_phenotype_vec, arm=arm),
                _init_batch=partial(v2.init_mac_v2_arm_batch, arm=arm),
                _permute_state_and_params=v2.permute_mac_v2_state_and_params,
                _rollout_cuda=partial(v2.run_mac_v2_rollout_cuda, arm=arm),
                _rollout_torch=partial(v2.run_mac_v2_rollout_torch, arm=arm),
                _arm_key=arm,
            )
        )

    nf_keys = ("d_ticks", "h_target", "l_syn", "c_alpha", "nu", "gamma_p", "c_s", "mu_visc", "mu_adv", "c_f_pos", "c_f_neg", "j_sat", "beta_flow_pl", "v_sat_pl")
    register_mac_ns_variant(
        MacNSAdapter(
            spec=MacNSVariantSpec(
                variant_id="v3_neuforce",
                version_group="V3",
                display_name="V3 闭环神经体力 (Y/Z 周期)",
                dim=v3.V3_DIM,
                boundary_mode="periodic_yz",
                forcing_mode="closed_loop_neuron_body_force",
                has_dye=False,
                default_results_relpath="ns_mac_v3_neuforce_results.json",
                default_ckpt_dir_relpath="neuforce_v3_runs",
                default_ckpt_pattern="neuforce_s{seed}.pt",
                genome_keys_show=nf_keys,
            ),
            _make_init_center=v3.make_v3_init_center,
            _decode_genome=v3.decode_v3_genome,
            _genome_to_phenotype=v3.v3_genome_to_phenotype_vec,
            _init_batch=v3.init_mac_v3_batch,
            _permute_state_and_params=v3.permute_mac_v3_state_and_params,
            _rollout_cuda=v3.run_mac_v3_rollout_cuda,
            _rollout_torch=v3.run_mac_v3_rollout_torch,
        )
    )
    register_mac_ns_variant(
        MacNSAdapter(
            spec=MacNSVariantSpec(
                variant_id="v4_box",
                version_group="V4",
                display_name="V4 六壁刚性封闭盒 [0,1]^3",
                dim=v4.V4_DIM,
                boundary_mode="closed_box",
                forcing_mode="closed_loop_neuron_body_force",
                has_dye=False,
                default_results_relpath="ns_mac_v4_box_results.json",
                default_ckpt_dir_relpath="box_v4_runs",
                default_ckpt_pattern="box_s{seed}.pt",
                genome_keys_show=nf_keys,
            ),
            _make_init_center=v4.make_v4_init_center,
            _decode_genome=v4.decode_v4_genome,
            _genome_to_phenotype=v4.v4_genome_to_phenotype_vec,
            _init_batch=v4.init_mac_v4_box_batch,
            _permute_state_and_params=v4.permute_mac_v4_state_and_params,
            _rollout_cuda=v4.run_mac_v4_rollout_cuda,
            _rollout_torch=v4.run_mac_v4_rollout_torch,
        )
    )
    v6_keys = nf_keys + ("v_sat", "c_io_s_pos", "c_io_s_neg", "c_io_m_pos", "c_io_m_neg")
    register_mac_ns_variant(
        MacNSAdapter(
            spec=MacNSVariantSpec(
                variant_id="v6_ioflow_192",
                version_group="V6",
                display_name="V6 虚空源汇封闭盒 (192/K32)",
                dim=v6.V6_DIM,
                boundary_mode="closed_box",
                forcing_mode="closed_loop_io_source_sink",
                has_dye=False,
                default_results_relpath="ioflow_v6_runs/ns_mac_v6_box192_k32_results.json",
                default_ckpt_dir_relpath="ioflow_v6_runs",
                default_ckpt_pattern="ioflow_box192_k32_s{seed}.pt",
                genome_keys_show=v6_keys,
            ),
            _make_init_center=partial(v6.make_v6_init_center, "box192_k32"),
            _decode_genome=v6.decode_v6_genome,
            _genome_to_phenotype=v6.v6_genome_to_phenotype_vec,
            _init_batch=_init_v6_192_batch,
            _permute_state_and_params=v6.permute_mac_v6_state_and_params,
            _rollout_cuda=partial(v6.run_mac_v6_rollout_cuda, layout="v6_192_fast"),
            _rollout_torch=v6.run_mac_v6_rollout_torch,
            _sync_W_T=v6.sync_v6_W_T_from_L,
        )
    )
    register_mac_ns_variant(
        MacNSAdapter(
            spec=MacNSVariantSpec(
                variant_id="v6_grid16_768",
                version_group="V6",
                display_name="V6 高分辨 16³ 封闭盒 (768/K32)",
                dim=v6.V6_DIM,
                boundary_mode="closed_box",
                forcing_mode="closed_loop_io_source_sink",
                has_dye=False,
                grid_shape=(16, 16, 16),
                default_n_mid=768,
                default_results_relpath="ioflow_v6_runs/ns_mac_v6_box768_k32_local_g16_mirror_a_results.json",
                default_ckpt_dir_relpath="ioflow_v6_runs",
                default_ckpt_pattern="ioflow_box768_k32_local_g16_mirror_a_s{seed}.pt",
                genome_keys_show=v6_keys,
            ),
            _make_init_center=partial(v6.make_v6_init_center, "box768_k32_local"),
            _decode_genome=v6.decode_v6_genome,
            _genome_to_phenotype=v6.v6_genome_to_phenotype_vec,
            _init_batch=_init_v6_g16_768_batch,
            _permute_state_and_params=g16.permute_mac_v6_g16_state_and_params,
            _rollout_cuda=g16.run_mac_v6_g16_rollout_cuda,
            _rollout_torch=g16.run_mac_v6_g16_rollout_torch,
            _sync_W_T=g16.sync_v6_g16_W_T_from_L,
        )
    )
    v7_keys = ("d_ticks", "sigma_w0", "a_act", "c_f", "dt", "mu_visc", "nu", "c_io_s_pos", "c_io_s_neg", "c_io_m", "eta_w", "lam_e", "lam_r", "lam_w")
    register_mac_ns_variant(
        MacNSAdapter(
            spec=MacNSVariantSpec(
                variant_id="v7_pure_768",
                version_group="V7",
                display_name="V7 纯净不可压缩 NS (16³, 768/K8, 14D)",
                dim=v7.V7_DIM,
                boundary_mode="closed_box",
                forcing_mode="closed_loop_io_source_sink",
                has_dye=False,
                grid_shape=(16, 16, 16),
                default_n_mid=768,
                default_results_relpath="pure_v7_runs/ns_mac_v7_mirror_a4_results.json",
                default_ckpt_dir_relpath="pure_v7_runs",
                default_ckpt_pattern="v7_mirror_a4_s{seed}.pt",
                genome_keys_show=v7_keys,
            ),
            _make_init_center=v7.make_v7_init_center,
            _decode_genome=v7.decode_v7_genome,
            _genome_to_phenotype=v7.v7_genome_to_phenotype_vec,
            _init_batch=_init_v7_pure_768_batch,
            _permute_state_and_params=v7.permute_mac_v7_state_and_params,
            _rollout_cuda=v7.run_mac_v7_rollout_cuda,
            _rollout_torch=v7.run_mac_v7_rollout_torch,
            _sync_W_T=_sync_v7_W_T,
        )
    )


_register_builtin_variants()
