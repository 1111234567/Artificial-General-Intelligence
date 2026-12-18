"""Unified CLI and pipeline runner for ``experiments.evo``.

Supports:
  - ``list``      : List registered brains, worlds, ops, and presets.
  - ``inspect``   : Validate brain/world/op/body compatibility and inspect specs.
  - ``preflight`` : Kernel compile/parity/throughput smoke gate for presets or custom combos.
  - ``pack``      : Minimal transitive AST source bundle with secret & test-file blocking.
  - ``run``       : Full stage pipeline (preflight -> train -> eval -> extra -> summary).
  - ``train``     : Evolutionary optimization stage for preset or orthogonal combinations.
  - ``eval``      : Evaluation + ablation battery on trained checkpoints.
  - ``extra``     : Top-K scaling / cross-body / extended-life / lesion extended exams.
  - ``summary``   : Offline CPU summary & leaderboard rebuild from run artifacts.
  - ``dashboard`` : Modular offline HTML dashboard generation.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Sequence

from experiments.evo.io_utils import (
    _atomic_torch_save,
    _atomic_write_json,
    _atomic_write_text,
    _call_with_supported_kwargs,
    _env_bool,
    _env_float,
    _env_int,
    _env_str,
    _json_sanitize,
    _resolve_repo_root,
    assert_no_secrets_in_files,
)
from experiments.evo.presets import (
    DEFAULT_SCALE_MIDS,
    V51_ABLATION_KEYS,
    V52_ABLATION_KEYS,
    V6_ABLATION_KEYS,
    V61_ABLATION_KEYS,
    PresetSpec,
    get_preset,
    list_presets,
    normalize_preset_id,
    parse_arm_body,
    parse_arms_spec,
    parse_eval_milestones_spec,
    parse_int_csv,
)
from experiments.evo.spec import validate_compatibility

_assert_no_secrets_in_files = assert_no_secrets_in_files


# ---------------------------------------------------------------------------
# Scalar, Path & Diagnostics Helpers
# ---------------------------------------------------------------------------

def _resolve_backup_dir(raw: str | None) -> Path | None:
    """Parse backup directory option; return ``None`` for disabled sentinel strings."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("none", "off", "false", "disable", "disabled", "0"):
        return None
    if s.lower() == "auto":
        if sys.platform != "win32":
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.is_dir():
                return drive_root / "agi_evo_runs"
        return None
    return Path(s).expanduser()


def _backup_artifacts_to_dir(runs_dir: Path, backup_dir: Path | None) -> None:
    """Atomically mirror finished checkpoints, evals, extra exams, logs, and summaries to ``backup_dir``."""
    if backup_dir is None:
        return
    r_dir = Path(runs_dir)
    if not r_dir.is_dir():
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        keep_suffixes = {".pt", ".json", ".md", ".log", ".gz", ".sh"}
        for src in sorted(r_dir.rglob("*")):
            if not src.is_file() or src.name.startswith("."):
                continue
            if src.suffix.lower() not in keep_suffixes:
                continue
            rel = src.relative_to(r_dir)
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file():
                s_st, d_st = src.stat(), dst.stat()
                if s_st.st_size == d_st.st_size and s_st.st_mtime <= d_st.st_mtime + 1e-3:
                    continue
            tmp = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
    except OSError as exc:
        print(f"[BACKUP-WARN] Failed to mirror artifacts to {backup_dir}: {exc}", file=sys.stderr)


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _extract_metric_from_res(res_doc: Any, *keys: str) -> float | None:
    if not isinstance(res_doc, dict):
        return _as_finite_float(res_doc)
    for k in keys:
        if k in res_doc:
            v = res_doc[k]
            if isinstance(v, dict) and "mean" in v:
                v = v["mean"]
            f = _as_finite_float(v)
            if f is not None:
                return f
    for container_key in ("summary", "baseline", "metrics"):
        sub = res_doc.get(container_key)
        if isinstance(sub, dict):
            f = _extract_metric_from_res(sub, *keys)
            if f is not None:
                return f
    return None


def _extract_diag_field(rep_data: dict[str, Any], *fields: str, default: Any = None) -> Any:
    """Look up diagnostic field across top-level and nested ``live_diag/live_diagnostics/live_stats/dev_stats/summary`` containers."""
    if not isinstance(rep_data, dict):
        return default
    containers: list[dict[str, Any]] = [rep_data]
    for sub_key in (
        "live_diag",
        "live_diagnostics",
        "live_stats",
        "dev_stats",
        "anatomy",
        "diagnostics",
        "summary",
        "broadcast_audit",
        "nuclei_audit",
        "baseline",
    ):
        sub = rep_data.get(sub_key)
        if isinstance(sub, dict):
            containers.append(sub)
            if sub_key == "live_diagnostics" and isinstance(sub.get("live_stats"), dict):
                containers.append(sub["live_stats"])
            if sub_key == "broadcast_audit" and isinstance(sub.get("nuclei_audit"), dict):
                containers.append(sub["nuclei_audit"])
    alias_map = {
        "active_pos_frac": ("active_pos_frac", "active_pos"),
        "active_pos": ("active_pos", "active_pos_frac"),
        "silent_zero_frac": ("silent_zero_frac", "silent_zero"),
        "silent_zero": ("silent_zero", "silent_zero_frac"),
    }
    for field in fields:
        for cand_field in alias_map.get(field, (field,)):
            for box in containers:
                if cand_field in box and box[cand_field] is not None:
                    val = box[cand_field]
                    if isinstance(val, dict) and "mean" in val and len(val) <= 4:
                        return val["mean"]
                    return val
    return default


def _extract_ablation_scalar(abl_summary: Any, key: str) -> float | None:
    if not isinstance(abl_summary, dict) or key not in abl_summary:
        return None
    val = abl_summary[key]
    if isinstance(val, dict):
        for mk in ("j_life", "J_life", "mix_exam_acc", "mix_2400", "score", "abl_j_life", "mean"):
            if mk in val:
                f = _as_finite_float(val[mk])
                if f is not None:
                    return f
        return None
    return _as_finite_float(val)


def _format_s2m_counts(counts: Any) -> str:
    if isinstance(counts, dict):
        counts = list(counts.values())
    if isinstance(counts, (list, tuple)) and counts:
        return "/".join(str(int(round(float(x)))) for x in counts)
    return "n/a"


def arm_ckpt_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return Path(runs_dir) / f"{arm}_s{seed}.pt"


def arm_milestone_ckpt_path(runs_dir: Path, arm: str, seed: int, milestone_gen: int) -> Path:
    r_dir = Path(runs_dir)
    g_path = r_dir / f"{arm}_s{seed}_g{int(milestone_gen)}.pt"
    if g_path.is_file():
        return g_path
    m_path = r_dir / f"{arm}_s{seed}_m{int(milestone_gen)}.pt"
    if m_path.is_file():
        return m_path
    return g_path


def arm_state_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return Path(runs_dir) / f"{arm}_s{seed}_state.pt"


def arm_results_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return Path(runs_dir) / f"{arm}_s{seed}_results.json"


def arm_milestone_results_path(runs_dir: Path, arm: str, seed: int, milestone_gen: int) -> Path:
    r_dir = Path(runs_dir)
    g_path = r_dir / f"{arm}_s{seed}_g{int(milestone_gen)}_results.json"
    if g_path.is_file():
        return g_path
    return r_dir / f"{arm}_s{seed}_m{int(milestone_gen)}_results.json"


def arm_traj_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return Path(runs_dir) / f"{arm}_s{seed}_traj.json"


def arm_log_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return Path(runs_dir) / f"{arm}_s{seed}.log"


def arm_extra_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return Path(runs_dir) / f"{arm}_s{seed}_extra_exams.json"


def find_latest_resume_state(runs_dir: Path, arm: str, seed: int) -> Path | None:
    """Locate most advanced resume checkpoint (``*_state.pt`` or milestone/final ckpt)."""
    r_dir = Path(runs_dir)
    candidates = [arm_state_path(r_dir, arm, seed), arm_ckpt_path(r_dir, arm, seed)]
    ms_pat = re.compile(rf"^{re.escape(arm)}_s{int(seed)}_(g|m)(\d+)\.pt$")
    ms_scored: list[tuple[int, int, Path]] = []
    if r_dir.is_dir():
        for p in r_dir.glob(f"{arm}_s{seed}_*.pt"):
            m = ms_pat.match(p.name)
            if m is not None:
                ms_scored.append((int(m.group(2)), 1 if m.group(1) == "g" else 0, p))
    ms_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    candidates.extend(item[2] for item in ms_scored)
    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def resolve_gpu_slots(gpus_spec: str) -> list[int]:
    """Parse ``--gpus auto`` or comma-separated GPU indices into integer device slots."""
    raw = str(gpus_spec).strip().lower()
    if not raw or raw == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return list(range(int(torch.cuda.device_count())))
        except Exception:
            pass
        return [0]
    return parse_int_csv(raw)


# ---------------------------------------------------------------------------
# AST Transitive Closure & Minimal Self-Contained Pack Engine
# ---------------------------------------------------------------------------

def _is_excluded_pack_path(rel_posix: str) -> bool:
    low = rel_posix.replace("\\", "/").lower()
    parts = [p for p in low.split("/") if p]
    if any(p in ("tests", "test", "__pycache__", ".git", "data", ".venv", "venv", "dashboard") for p in parts):
        return True
    if low.startswith("experiments/celltype_graph"):
        return True
    name = parts[-1] if parts else ""
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return False


def _resolve_module_file(mod_name: str, repo_root: Path) -> list[Path]:
    parts = mod_name.split(".")
    if not parts or parts[0] != "experiments":
        return []
    found: list[Path] = []
    # Include ancestor __init__.py so package imports remain valid in the tar bundle.
    for depth in range(1, len(parts) + 1):
        sub_dir = repo_root.joinpath(*parts[:depth])
        init_p = sub_dir / "__init__.py"
        if init_p.is_file():
            found.append(init_p)
        mod_p = repo_root.joinpath(*parts[: depth - 1], f"{parts[depth - 1]}.py")
        if mod_p.is_file():
            found.append(mod_p)
    return found


def _parse_ast_experiment_imports(
    py_path: Path,
    repo_root: Path,
    *,
    top_level_only: bool = False,
) -> set[str]:
    try:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
    except Exception:
        return set()
    rel = py_path.relative_to(repo_root).as_posix()
    pkg_parts = rel[:-3].split("/")
    cur_pkg = pkg_parts[:-1]

    mods: set[str] = set()
    nodes = tree.body if top_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("experiments"):
                    mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            level = int(getattr(node, "level", 0) or 0)
            base_mod = node.module or ""
            if level > 0:
                if level - 1 <= len(cur_pkg):
                    anchor = cur_pkg[: len(cur_pkg) - (level - 1)]
                    full_base = ".".join(anchor + ([base_mod] if base_mod else []))
                else:
                    full_base = ""
            else:
                full_base = base_mod
            if not full_base.startswith("experiments"):
                continue
            mods.add(full_base)
            for alias in node.names:
                if alias.name != "*":
                    mods.add(f"{full_base}.{alias.name}")
    return mods


def _resolve_entry_module_rel(entry_obj: Any, repo_root: Path) -> list[str]:
    rels: list[str] = []
    candidates: list[str] = []
    mod = getattr(entry_obj, "__module__", None)
    if mod:
        candidates.append(str(mod))
    for attr in (
        "train_arm",
        "evaluate_full",
        "build_stream",
        "run_fn",
        "preflight_fn",
        "run_extra_exams",
        "summarize_fn",
    ):
        fn = getattr(entry_obj, attr, None)
        if fn is not None and getattr(fn, "__module__", None):
            candidates.append(str(fn.__module__))
    extra = getattr(entry_obj, "extra", None)
    if isinstance(extra, dict) and extra.get("source_module"):
        candidates.append(str(extra["source_module"]))

    pack_files = getattr(entry_obj, "pack_files", ()) or ()
    for pf in pack_files:
        pf_clean = str(pf).replace("\\", "/")
        if not pf_clean or _is_excluded_pack_path(pf_clean):
            continue
        if (repo_root / pf_clean).is_file():
            rels.append(pf_clean)

    for m_name in candidates:
        for p in _resolve_module_file(m_name, repo_root):
            rel = p.relative_to(repo_root).as_posix()
            if not _is_excluded_pack_path(rel):
                rels.append(rel)
            if p.stem and not p.stem.endswith("_kernel"):
                sib = p.parent / f"{p.stem}_kernel.py"
                if sib.is_file():
                    s_rel = sib.relative_to(repo_root).as_posix()
                    if not _is_excluded_pack_path(s_rel):
                        rels.append(s_rel)
    return rels


def collect_minimal_evo_files(
    preset_id: str | None = None,
    repo_root: Path | None = None,
    *,
    brain_id: str | None = None,
    world_id: str | None = None,
    op_id: str | None = None,
    extra_files: Sequence[str] = (),
) -> list[str]:
    """Compute sorted minimal transitive `.py` closure under `experiments/` excluding tests/data/legacy."""
    root = Path(repo_root) if repo_root is not None else _resolve_repo_root(allow_extract=False)
    seeds: list[str] = [
        "experiments/evo/__init__.py",
        "experiments/evo/__main__.py",
        "experiments/evo/spec.py",
        "experiments/evo/io_utils.py",
        "experiments/evo/nvrtc_utils.py",
        "experiments/evo/presets.py",
        "experiments/evo/runner.py",
        "experiments/evo/brains/__init__.py",
        "experiments/evo/brains/base.py",
        "experiments/evo/worlds/__init__.py",
        "experiments/evo/worlds/base.py",
        "experiments/evo/ops/__init__.py",
        "experiments/evo/ops/base.py",
    ]
    if preset_id is not None:
        preset = get_preset(preset_id)
        seeds.extend(preset.pack_include_files)
        brain_id = brain_id or preset.brain_id
        world_id = world_id or preset.world_id
        op_id = op_id or preset.op_id

    if brain_id:
        from experiments.evo.brains import get_brain

        seeds.extend(_resolve_entry_module_rel(get_brain(brain_id), root))
    if world_id:
        from experiments.evo.worlds import get_world

        seeds.extend(_resolve_entry_module_rel(get_world(world_id), root))
    if op_id:
        from experiments.evo.ops import get_op

        seeds.extend(_resolve_entry_module_rel(get_op(op_id), root))
    seeds.extend(str(f).replace("\\", "/") for f in extra_files)

    has_target = bool(preset_id or brain_id or world_id or op_id)
    skip_pkg_inits = (
        {
            "experiments/evo/brains/__init__.py",
            "experiments/evo/worlds/__init__.py",
            "experiments/evo/ops/__init__.py",
        }
        if has_target
        else set()
    )

    visited: set[Path] = set()
    queue: list[Path] = []
    for rel in seeds:
        rel_clean = rel.replace("\\", "/")
        if _is_excluded_pack_path(rel_clean):
            continue
        p = root / rel_clean
        if p.is_file() and p not in visited:
            visited.add(p)
            queue.append(p)
            # Ensure package __init__.py files up to experiments/ are tracked
            for parent in p.parents:
                if parent == root or not str(parent).startswith(str(root / "experiments")):
                    break
                init_p = parent / "__init__.py"
                if init_p.is_file() and init_p not in visited:
                    i_rel = init_p.relative_to(root).as_posix()
                    if not _is_excluded_pack_path(i_rel):
                        visited.add(init_p)
                        queue.append(init_p)

    while queue:
        cur = queue.pop(0)
        cur_rel = cur.relative_to(root).as_posix()
        if cur_rel in skip_pkg_inits:
            continue
        top_only = has_target and cur_rel == "experiments/evo/runner.py"
        for mod_name in _parse_ast_experiment_imports(cur, root, top_level_only=top_only):
            for cand in _resolve_module_file(mod_name, root):
                if cand in visited:
                    continue
                c_rel = cand.relative_to(root).as_posix()
                if not _is_excluded_pack_path(c_rel):
                    visited.add(cand)
                    queue.append(cand)

    rel_list = sorted(p.relative_to(root).as_posix() for p in visited)
    return rel_list


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    import io

    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    info.mode = 0o755 if arcname.endswith(".sh") else 0o644
    tf.addfile(info, io.BytesIO(data))


def _render_autodl_sh(
    *,
    preset_id: str = "v51",
    tar_name: str = "celltype_v51_bundle.tar.gz",
    arms: Sequence[str],
    seeds: Sequence[int],
    evo_gens: int,
    eval_milestones: Sequence[int],
    n_pop: int,
    n_dev: int,
    n_mid: int,
    total_ticks: int,
    gpu_profile: str,
) -> str:
    _ = tar_name
    arms_csv = ",".join(arms)
    seeds_csv = ",".join(str(s) for s in seeds)
    ms_csv = ",".join(str(m) for m in eval_milestones)
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            'ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
            'cd "$ROOT_DIR"',
            "export PYTHONUNBUFFERED=1",
            "export PYTHONDONTWRITEBYTECODE=1",
            "python3 -uB -m experiments.evo run \\",
            f"  --preset {preset_id} \\",
            f'  --arms "{arms_csv}" \\',
            f'  --seeds "{seeds_csv}" \\',
            f"  --evo-gens {int(evo_gens)} \\",
            f'  --eval-milestones "{ms_csv}" \\',
            f"  --n-pop {int(n_pop)} \\",
            f"  --n-dev {int(n_dev)} \\",
            f"  --n-mid {int(n_mid)} \\",
            f"  --total-ticks {int(total_ticks)} \\",
            f'  --gpu-profile "{gpu_profile}" \\',
            '  "$@"',
            "",
        ]
    )


def _render_v51_autodl_sh(
    *,
    tar_name: str = "celltype_v51_bundle.tar.gz",
    arms: Sequence[str],
    seeds: Sequence[int],
    evo_gens: int,
    eval_milestones: Sequence[int],
    n_pop: int,
    n_dev: int,
    n_mid: int,
    total_ticks: int,
    gpu_profile: str,
) -> str:
    return _render_autodl_sh(
        preset_id="v51",
        tar_name=tar_name,
        arms=arms,
        seeds=seeds,
        evo_gens=evo_gens,
        eval_milestones=eval_milestones,
        n_pop=n_pop,
        n_dev=n_dev,
        n_mid=n_mid,
        total_ticks=total_ticks,
        gpu_profile=gpu_profile,
    )


def _render_generic_launch_guide(
    *,
    preset_id: str | None,
    brain_id: str,
    world_id: str,
    op_id: str,
    tar_out: Path,
    n_files: int,
    arms: Sequence[str],
    evo_gens: int,
    n_bytes: int | None,
    sha256_hex: str | None,
) -> str:
    selector = f"--preset {preset_id}" if preset_id else f"--brain {brain_id} --world {world_id} --op {op_id}"
    lines = [
        f"# Launch Guide ({preset_id or f'{brain_id}/{world_id}/{op_id}'})",
        "",
        f"- Bundle: `{tar_out.name}` ({n_files} Python files"
        + (f", {n_bytes:,} bytes, sha256=`{sha256_hex}`" if n_bytes is not None and sha256_hex else "")
        + ")",
        f"- Combo: brain=`{brain_id}`, world=`{world_id}`, op=`{op_id}`, evo_gens={int(evo_gens)}",
        f"- Arms ({len(arms)}): {', '.join(arms)}",
        "",
        "## Remote Commands",
        "```bash",
        "mkdir -p /content/agi && cd /content/agi",
        f"tar -xzf /content/{tar_out.name} -C /content/agi",
        f"python3 -m experiments.evo preflight {selector}",
        f"python3 -m experiments.evo run {selector} --gpus 0,1,2,3 --evo-gens {int(evo_gens)}",
        f"python3 -m experiments.evo summary {selector}",
        "```",
        "",
    ]
    return "\n".join(lines)


def pack_bundle(
    repo_root: Path | None = None,
    out_dir: Path | None = None,
    *,
    preset_id: str | None = None,
    brain_id: str | None = None,
    world_id: str | None = None,
    op_id: str | None = None,
    tar_out: Path | None = None,
    arms: Sequence[str] | None = None,
    seeds: Sequence[int] = (0,),
    evo_gens: int | None = None,
    eval_milestones: Sequence[int] | None = None,
    n_pop: int | None = None,
    n_dev: int | None = None,
    n_mid: int | None = None,
    total_ticks: int | None = None,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Create a minimal secret-free, test-free self-contained `.tar.gz` bundle cleanly under ``out_dir``."""
    root = Path(repo_root) if repo_root is not None else _resolve_repo_root(allow_extract=False)
    preset = get_preset(preset_id) if preset_id else None

    eff_brain = brain_id or (preset.brain_id if preset else "celltype_v5")
    eff_world = world_id or (preset.world_id if preset else "pond_homeostat")
    eff_op = op_id or (preset.op_id if preset else "ga_natural")

    from experiments.evo.brains import get_brain
    from experiments.evo.worlds import get_world
    from experiments.evo.ops import get_op

    b_ent = get_brain(eff_brain)
    w_ent = get_world(eff_world)
    get_op(eff_op)
    validate_compatibility(b_ent.spec, w_ent.spec)

    is_v51 = (preset is not None and preset.preset_id == "v51") or (
        eff_brain == "celltype_v5" and eff_world == "pond_homeostat" and eff_op == "ga_natural"
    )
    is_v52 = (preset is not None and preset.preset_id == "v52") or (
        eff_brain == "celltype_v5" and eff_world == "pond_satiety" and eff_op == "ga_spatial"
    )
    is_v6 = (preset is not None and preset.preset_id == "v6") or (
        eff_brain == "celltype_v6" or eff_world == "pond_v6" or eff_op == "ga_spatial_v6"
    )
    is_v61 = (preset is not None and preset.preset_id == "v61") or (
        eff_brain == "celltype_v61" or eff_world == "pond_v61" or eff_op == "ga_spatial_v61"
    )
    uses_pack_subdir = (
        is_v51
        or is_v52
        or is_v6
        or is_v61
        or (preset is not None and getattr(preset, "eval_layout", "flat") == "subdir")
        or bool(getattr(b_ent, "pack_files", ()))
    )
    eff_arms = list(arms) if arms is not None else (list(preset.default_arms) if preset else [b_ent.default_arm])
    eff_evo_gens = int(evo_gens if evo_gens is not None else (preset.evo_gens if preset else 360))
    eff_n_pop = int(n_pop if n_pop is not None else (preset.n_pop if preset else 192))
    eff_n_dev = int(n_dev if n_dev is not None else (preset.n_dev if preset else 4))
    eff_n_mid = int(n_mid if n_mid is not None else (preset.n_mid if preset else 768))
    eff_total_ticks = int(total_ticks if total_ticks is not None else (preset.total_ticks if preset else 7200))
    eff_milestones = (
        [int(m) for m in eval_milestones]
        if eval_milestones is not None
        else (list(preset.eval_milestones) if preset and preset.eval_milestones else [eff_evo_gens])
    )
    eff_seeds = [int(s) for s in seeds] if seeds else [0]

    all_rel = collect_minimal_evo_files(
        preset_id=preset.preset_id if preset else None,
        repo_root=root,
        brain_id=eff_brain,
        world_id=eff_world,
        op_id=eff_op,
        extra_files=tuple(getattr(b_ent, "pack_files", ()) or ()),
    )
    assert_no_secrets_in_files(root, all_rel)

    if tar_out is None:
        base_out = (
            Path(out_dir)
            if out_dir is not None
            else (
                root
                / "data"
                / "celltype-graph"
                / (preset.default_runs_subdir if preset else f"evo_{eff_brain}_{eff_world}")
            )
        )
        if uses_pack_subdir:
            pack_dir = base_out / "pack"
            if is_v52:
                default_tar = "celltype_v52_bundle.tar.gz"
            elif is_v61:
                default_tar = "celltype_v61_bundle.tar.gz"
            elif is_v6:
                default_tar = "celltype_v6_bundle.tar.gz"
            elif is_v51:
                default_tar = "celltype_v51_bundle.tar.gz"
            else:
                default_tar = f"evo_{eff_brain}_{eff_world}_bundle.tar.gz"
            tar_name = preset.pack_tar_name if preset else default_tar
            tar_out = pack_dir / tar_name
        else:
            tar_name = preset.pack_tar_name if preset else f"evo_{eff_brain}_{eff_world}_pack.tar.gz"
            tar_out = base_out / tar_name
    else:
        tar_out = Path(tar_out)
        pack_dir = tar_out.parent

    tar_out.parent.mkdir(parents=True, exist_ok=True)
    created_at = time.strftime("%Y-%m-%d %H:%M:%S")

    if uses_pack_subdir:
        if is_v52:
            from experiments.evo.ops.ga_spatial import resolve_spatial_grid

            r_g, c_g = resolve_spatial_grid(eff_n_pop)
            bundle_pid = preset.preset_id if preset else "v52"
            bundle_schema = "celltype_v52_g4_pack_manifest_v1"
            sh_filename = "run_v52_autodl.sh"
        elif is_v61:
            try:
                from experiments.evo.ops.ga_spatial_v61 import resolve_v61_spatial_grid

                r_g, c_g = resolve_v61_spatial_grid(eff_n_pop)
            except (ModuleNotFoundError, ImportError):
                r_g, c_g = (6, max(1, int(eff_n_pop) // 6)) if int(eff_n_pop) % 6 == 0 else (1, int(eff_n_pop))
            bundle_pid = preset.preset_id if preset else "v61"
            bundle_schema = "celltype_v61_pack_manifest_v1"
            sh_filename = "run_v61_autodl.sh"
        elif is_v6:
            try:
                from experiments.evo.ops.ga_spatial_v6 import resolve_v6_spatial_grid

                r_g, c_g = resolve_v6_spatial_grid(eff_n_pop)
            except (ModuleNotFoundError, ImportError):
                r_g, c_g = 16, max(1, int(eff_n_pop) // 16)
            bundle_pid = preset.preset_id if preset else "v6"
            bundle_schema = "celltype_v6_pack_manifest_v1"
            sh_filename = "run_v6_autodl.sh"
        elif is_v51:
            from experiments.evo.ops.ga_natural import resolve_torus_grid

            r_g, c_g = resolve_torus_grid(eff_n_pop)
            bundle_pid = preset.preset_id if preset else "v51"
            bundle_schema = "celltype_v51_g4_pack_manifest_v1"
            sh_filename = "run_v51_autodl.sh"
        else:
            bundle_pid = preset.preset_id if preset else eff_brain
            bundle_schema = f"{bundle_pid}_pack_manifest_v1"
            sh_filename = f"run_{bundle_pid}_autodl.sh"
            r_g, c_g = 1, int(eff_n_pop)

        sh_text = _render_autodl_sh(
            preset_id=bundle_pid,
            tar_name=tar_out.name,
            arms=eff_arms,
            seeds=eff_seeds,
            evo_gens=eff_evo_gens,
            eval_milestones=eff_milestones,
            n_pop=eff_n_pop,
            n_dev=eff_n_dev,
            n_mid=eff_n_mid,
            total_ticks=eff_total_ticks,
            gpu_profile=gpu_profile,
        )
        inner_manifest = {
            "schema": bundle_schema,
            "passed": True,
            "preset_id": bundle_pid,
            "brain_id": eff_brain,
            "world_id": eff_world,
            "op_id": eff_op,
            "ga_version": eff_op,
            "grid_shape": [int(r_g), int(c_g)],
            "default_arms": eff_arms,
            "default_seeds": eff_seeds,
            "evo_gens": eff_evo_gens,
            "eval_milestones": eff_milestones,
            "n_pop": eff_n_pop,
            "n_dev": eff_n_dev,
            "n_mid": eff_n_mid,
            "total_ticks": eff_total_ticks,
            "n_files": len(all_rel),
            "files": all_rel,
            "created_at": created_at,
        }
        tmp_tar = tar_out.parent / f".{tar_out.name}.{os.getpid()}.tmp"
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for rel in all_rel:
                tf.add(root / rel, arcname=rel)
            _add_bytes_to_tar(tf, sh_filename, sh_text.encode("utf-8"))
            _add_bytes_to_tar(
                tf,
                "pack_manifest.json",
                json.dumps(_json_sanitize(inner_manifest), indent=2, ensure_ascii=False).encode("utf-8"),
            )
        os.replace(tmp_tar, tar_out)

        h = hashlib.sha256()
        with tar_out.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        n_bytes = int(tar_out.stat().st_size)

        sh_path = tar_out.parent / sh_filename
        manifest_path = tar_out.parent / "pack_manifest.json"
        _atomic_write_text(sh_path, sh_text)
        manifest = {
            **inner_manifest,
            "bundle_tar_gz": str(tar_out),
            "tar_path": str(tar_out),
            "manifest_path": str(manifest_path),
            "launch_script": str(sh_path),
            "sha256": sha,
            "size_bytes": n_bytes,
        }
        _atomic_write_json(manifest_path, manifest)
        return manifest

    guide_inner = _render_generic_launch_guide(
        preset_id=preset.preset_id if preset else None,
        brain_id=eff_brain,
        world_id=eff_world,
        op_id=eff_op,
        tar_out=tar_out,
        n_files=len(all_rel),
        arms=eff_arms,
        evo_gens=eff_evo_gens,
        n_bytes=None,
        sha256_hex=None,
    )
    inner_manifest = {
        "schema": preset.summary_schema.replace("summary", "pack_manifest") if preset else "evo_pack_manifest_v1",
        "passed": True,
        "preset_id": preset.preset_id if preset else None,
        "brain_id": eff_brain,
        "world_id": eff_world,
        "op_id": eff_op,
        "default_evo_gens": eff_evo_gens,
        "default_milestones": list(preset.milestone_gens) if preset else [],
        "default_total_ticks": eff_total_ticks,
        "arms": eff_arms,
        "n_files": len(all_rel),
        "files": all_rel,
        "included_meta": ["AUTODL_4090_LAUNCH_COMMANDS.md", "manifest.json"],
        "created_at": created_at,
    }
    tmp_tar = tar_out.parent / f".{tar_out.name}.{os.getpid()}.tmp"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for rel in all_rel:
            tf.add(root / rel, arcname=rel)
        _add_bytes_to_tar(tf, "AUTODL_4090_LAUNCH_COMMANDS.md", guide_inner.encode("utf-8"))
        _add_bytes_to_tar(
            tf,
            "manifest.json",
            json.dumps(_json_sanitize(inner_manifest), indent=2, ensure_ascii=False).encode("utf-8"),
        )
    os.replace(tmp_tar, tar_out)

    h = hashlib.sha256()
    with tar_out.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    n_bytes = int(tar_out.stat().st_size)

    guide_path = tar_out.parent / "AUTODL_4090_LAUNCH_COMMANDS.md"
    manifest_path = tar_out.parent / "manifest.json"
    guide_text = _render_generic_launch_guide(
        preset_id=preset.preset_id if preset else None,
        brain_id=eff_brain,
        world_id=eff_world,
        op_id=eff_op,
        tar_out=tar_out,
        n_files=len(all_rel),
        arms=eff_arms,
        evo_gens=eff_evo_gens,
        n_bytes=n_bytes,
        sha256_hex=sha,
    )
    _atomic_write_text(guide_path, guide_text)
    manifest = {
        **inner_manifest,
        "tar_path": str(tar_out),
        "bundle_tar_gz": str(tar_out),
        "launch_guide": str(guide_path),
        "manifest_path": str(manifest_path),
        "size_bytes": n_bytes,
        "sha256": sha,
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _pack_g4_bundle(repo_root: Path, tar_out: Path, *, preset_id: str = "v4") -> dict[str, Any]:
    """Compatibility helper matching legacy ``_pack_g4_bundle(repo_root, tar_out)`` calls."""
    return pack_bundle(repo_root=repo_root, tar_out=tar_out, preset_id=preset_id)


def run_pack_mode(args: Any) -> dict[str, Any]:
    """Programmatic entrypoint matching legacy ``v51_g4.run_pack_mode(args)``."""
    preset_id = getattr(args, "preset", None) or "v51"
    preset = get_preset(preset_id)
    arms_raw = getattr(args, "arms", None)
    arms = parse_arms_spec(preset.preset_id, arms_raw) if arms_raw else list(preset.default_arms)
    seeds_raw = getattr(args, "seeds", None)
    seeds = parse_int_csv(str(seeds_raw)) if seeds_raw else list(preset.default_seeds)
    evo_gens = int(getattr(args, "evo_gens", None) or preset.evo_gens)
    ms_raw = getattr(args, "eval_milestones", None)
    eval_ms = (
        parse_eval_milestones_spec(str(ms_raw), evo_gens, preset.eval_milestones or (evo_gens,))
        if ms_raw is not None
        else list(preset.eval_milestones or (evo_gens,))
    )
    out_dir_raw = getattr(args, "out_dir", None) or getattr(args, "runs_dir", None)
    out_dir = Path(out_dir_raw) if out_dir_raw else None
    tar_out_raw = getattr(args, "tar_out", None)
    tar_out = Path(tar_out_raw) if tar_out_raw else None
    return pack_bundle(
        repo_root=_resolve_repo_root(allow_extract=False),
        out_dir=out_dir,
        tar_out=tar_out,
        preset_id=preset.preset_id,
        brain_id=getattr(args, "brain", None),
        world_id=getattr(args, "world", None),
        op_id=getattr(args, "op", None),
        arms=arms,
        seeds=seeds,
        evo_gens=evo_gens,
        eval_milestones=eval_ms,
        n_pop=getattr(args, "n_pop", None),
        n_dev=getattr(args, "n_dev", None),
        n_mid=getattr(args, "n_mid", None),
        total_ticks=getattr(args, "total_ticks", None),
        gpu_profile=str(getattr(args, "gpu_profile", "auto") or "auto"),
    )


# ---------------------------------------------------------------------------
# Target Resolution, Inspect & Preflight
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResolvedTarget:
    preset: PresetSpec | None
    preset_id: str | None
    brain_id: str
    world_id: str
    op_id: str
    brain_entry: Any
    world_entry: Any
    op_entry: Any
    body: str | None
    compatible_bodies: tuple[str, ...]
    arms: list[str]
    seeds: list[int]
    evo_gens: int
    n_pop: int
    n_dev: int
    n_mid: int
    total_ticks: int
    era_len: int
    eval_reps: int
    abl_reps: int
    extra_reps: int
    long_ticks: int
    lesion_frac: float
    scale_mids: list[int]
    milestone_gens: list[int]
    eval_milestones: list[int]
    top_k_extra: int
    top_k_per_body: int
    summary_filename: str
    summary_schema: str
    runs_dir: Path


def resolve_target(
    *,
    preset_id: str | None = None,
    brain_id: str | None = None,
    world_id: str | None = None,
    op_id: str | None = None,
    body: str | None = None,
    arms_spec: str | None = None,
    seeds_spec: str | None = None,
    runs_dir: str | Path | None = None,
    evo_gens: int | None = None,
    n_pop: int | None = None,
    n_dev: int | None = None,
    n_mid: int | None = None,
    total_ticks: int | None = None,
    era_len: int | None = None,
    eval_reps: int | None = None,
    abl_reps: int | None = None,
    extra_reps: int | None = None,
    long_ticks: int | None = None,
    lesion_frac: float | None = None,
    scale_mids: str | Sequence[int] | None = None,
    milestone_gens: str | Sequence[int] | None = None,
    eval_milestones: str | Sequence[int] | None = None,
    top_k_extra: int | None = None,
    top_k_per_body: int | None = None,
) -> ResolvedTarget:
    """Resolve and validate `(preset | brain, world, op, body)` against registries."""
    from experiments.evo.brains import get_brain
    from experiments.evo.ops import get_op
    from experiments.evo.worlds import get_world

    preset = get_preset(preset_id) if preset_id else None
    eff_brain_id = str(brain_id or (preset.brain_id if preset else "")).strip()
    eff_world_id = str(world_id or (preset.world_id if preset else "")).strip()
    eff_op_id = str(op_id or (preset.op_id if preset else "meta4i_v3")).strip()

    if not eff_brain_id or not eff_world_id:
        raise ValueError("Must specify either `--preset <id>` or both `--brain <id>` and `--world <id>`")

    b_ent = get_brain(eff_brain_id)
    w_ent = get_world(eff_world_id)
    o_ent = get_op(eff_op_id)

    validate_compatibility(b_ent.spec, w_ent.spec, body=body)
    compat_bodies = tuple(sorted(set(b_ent.spec.supports_bodies) & set(w_ent.spec.supported_bodies)))
    if not compat_bodies:
        raise ValueError(
            f"Brain {eff_brain_id!r} bodies {b_ent.spec.supports_bodies} have empty intersection "
            f"with world {eff_world_id!r} bodies {w_ent.spec.supported_bodies}"
        )

    eff_arms: list[str]
    if arms_spec:
        if preset is not None and eff_brain_id == preset.brain_id:
            eff_arms = parse_arms_spec(preset.preset_id, arms_spec)
        else:
            raw_a = str(arms_spec).strip()
            all_b_arms = b_ent.list_arms()
            if raw_a.lower() in ("all", "default"):
                eff_arms = list(all_b_arms) if raw_a.lower() == "all" else [b_ent.default_arm]
            else:
                eff_arms = []
                valid_set = set(all_b_arms)
                for tok in (t.strip() for t in raw_a.split(",")):
                    if not tok:
                        continue
                    if tok not in valid_set:
                        raise ValueError(f"Unknown arm {tok!r} for brain {eff_brain_id!r}; valid={all_b_arms}")
                    if tok not in eff_arms:
                        eff_arms.append(tok)
    elif preset is not None and eff_brain_id == preset.brain_id:
        eff_arms = list(preset.default_arms)
    else:
        eff_arms = [b_ent.default_arm]

    if body and preset is not None and preset.preset_id in ("v3", "v4", "v5", "v51", "v52", "v6", "v61") and eff_brain_id == preset.brain_id:
        for arm in eff_arms:
            if arm in preset.arms and parse_arm_body(preset.preset_id, arm) != body:
                raise ValueError(
                    f"Arm {arm!r} uses body={parse_arm_body(preset.preset_id, arm)!r}, incompatible with --body {body!r}"
                )

    eff_seeds = parse_int_csv(seeds_spec) if seeds_spec else (list(preset.default_seeds) if preset else [0])
    eff_evo_gens = int(evo_gens if evo_gens is not None else (preset.evo_gens if preset else 360))
    eff_n_pop = int(n_pop if n_pop is not None else (preset.n_pop if preset else 192))
    eff_n_dev = int(n_dev if n_dev is not None else (preset.n_dev if preset else 4))
    eff_n_mid = int(n_mid if n_mid is not None else (preset.n_mid if preset else 768))
    eff_total_ticks = int(
        total_ticks
        if total_ticks is not None
        else (preset.total_ticks if preset else (7200 if b_ent.spec.world_kind == "pond" else 2400))
    )
    eff_era_len = int(era_len if era_len is not None else (preset.era_len if preset else 2400))
    eff_eval_reps = int(eval_reps if eval_reps is not None else (preset.eval_reps if preset else 4))
    eff_abl_reps = int(abl_reps if abl_reps is not None else (preset.abl_reps if preset else 2))
    eff_extra_reps = int(extra_reps if extra_reps is not None else (preset.extra_reps if preset else 2))
    eff_long_ticks = int(long_ticks if long_ticks is not None else (preset.long_ticks if preset else 14400))
    eff_lesion_frac = float(lesion_frac if lesion_frac is not None else (preset.lesion_frac if preset else 0.25))

    if isinstance(scale_mids, str):
        eff_scale = parse_int_csv(scale_mids)
    elif scale_mids is not None:
        eff_scale = [int(x) for x in scale_mids]
    else:
        eff_scale = list(preset.scale_mids if preset else DEFAULT_SCALE_MIDS)

    if isinstance(milestone_gens, str):
        eff_ms = parse_eval_milestones_spec(milestone_gens, eff_evo_gens, (preset.milestone_gens if preset else ()))
    elif milestone_gens is not None:
        eff_ms = [int(x) for x in milestone_gens]
    else:
        eff_ms = list(preset.milestone_gens if preset else ())

    if isinstance(eval_milestones, str):
        eff_eval_ms = parse_eval_milestones_spec(
            eval_milestones,
            eff_evo_gens,
            (preset.eval_milestones if preset and preset.eval_milestones else (eff_evo_gens,)),
        )
    elif eval_milestones is not None:
        eff_eval_ms = [int(x) for x in eval_milestones]
    else:
        eff_eval_ms = list(preset.eval_milestones if preset else ())

    eff_top_k_extra = int(top_k_extra if top_k_extra is not None else (preset.top_k_extra if preset else 2))
    eff_top_k_per_body = int(top_k_per_body if top_k_per_body is not None else (preset.top_k_per_body if preset else 0))

    if preset is not None and eff_brain_id == preset.brain_id and eff_world_id == preset.world_id and eff_op_id == preset.op_id:
        sum_file = preset.summary_filename
        sum_schema = preset.summary_schema
        default_sub = preset.default_runs_subdir
    else:
        sum_file = "evo_summary.json"
        sum_schema = "evo_orthogonal_summary_v1"
        default_sub = f"{eff_brain_id}__{eff_world_id}__{eff_op_id}"

    repo_root = _resolve_repo_root(allow_extract=False)
    if runs_dir is not None:
        eff_runs_dir = Path(runs_dir)
    elif preset is not None and eff_brain_id == preset.brain_id and eff_world_id == preset.world_id and eff_op_id == preset.op_id:
        eff_runs_dir = repo_root / "data" / "celltype-graph" / default_sub
    else:
        eff_runs_dir = repo_root / "data" / "evo" / default_sub

    return ResolvedTarget(
        preset=preset,
        preset_id=preset.preset_id if preset else None,
        brain_id=eff_brain_id,
        world_id=eff_world_id,
        op_id=eff_op_id,
        brain_entry=b_ent,
        world_entry=w_ent,
        op_entry=o_ent,
        body=body,
        compatible_bodies=compat_bodies,
        arms=eff_arms,
        seeds=eff_seeds,
        evo_gens=eff_evo_gens,
        n_pop=eff_n_pop,
        n_dev=eff_n_dev,
        n_mid=eff_n_mid,
        total_ticks=eff_total_ticks,
        era_len=eff_era_len,
        eval_reps=eff_eval_reps,
        abl_reps=eff_abl_reps,
        extra_reps=eff_extra_reps,
        long_ticks=eff_long_ticks,
        lesion_frac=eff_lesion_frac,
        scale_mids=eff_scale,
        milestone_gens=eff_ms,
        eval_milestones=eff_eval_ms,
        top_k_extra=eff_top_k_extra,
        top_k_per_body=eff_top_k_per_body,
        summary_filename=sum_file,
        summary_schema=sum_schema,
        runs_dir=eff_runs_dir,
    )


def cmd_list(args: argparse.Namespace) -> int:
    from experiments.evo.brains import list_brains
    from experiments.evo.ops import list_op_specs
    from experiments.evo.worlds import list_worlds

    kind = str(getattr(args, "kind", "all") or "all").lower()
    as_json = bool(getattr(args, "json", False))

    brains = list_brains()
    worlds = list_worlds()
    ops = list_op_specs()
    presets = list_presets()

    if as_json:
        payload: dict[str, Any] = {}
        if kind in ("all", "brains"):
            payload["brains"] = [
                {
                    "brain_id": b.brain_id,
                    "world_kind": b.spec.world_kind,
                    "genome_dim": b.spec.genome_dim,
                    "n_sens_ports": b.spec.n_sens_ports,
                    "n_out_ports": b.spec.n_out_ports,
                    "expects_external_r_env": b.spec.expects_external_r_env,
                    "supports_bodies": list(b.spec.supports_bodies),
                    "default_arm": b.default_arm,
                    "arms": b.list_arms(),
                }
                for b in brains
            ]
        if kind in ("all", "worlds"):
            payload["worlds"] = [
                {
                    "world_id": w.world_id,
                    "world_kind": w.spec.world_kind,
                    "n_sens_ports": w.spec.n_sens_ports,
                    "n_out_ports": w.spec.n_out_ports,
                    "provides_external_r_env": w.spec.provides_external_r_env,
                    "supported_bodies": list(w.spec.supported_bodies),
                    "horizon_ticks": w.spec.horizon_ticks,
                    "has_cuda_snippet": w.spec.has_cuda_snippet,
                }
                for w in worlds
            ]
        if kind in ("all", "ops"):
            payload["ops"] = [
                {
                    "op_id": o.op_id,
                    "display_name": o.display_name,
                    "category": o.category,
                    "supports_canonicalize": o.supports_canonicalize,
                    "supports_resume": o.supports_resume,
                    "default_n_pop": o.default_n_pop,
                }
                for o in ops
            ]
        if kind in ("all", "presets"):
            payload["presets"] = [
                {
                    "preset_id": p.preset_id,
                    "brain_id": p.brain_id,
                    "world_id": p.world_id,
                    "op_id": p.op_id,
                    "n_arms": len(p.arms),
                    "evo_gens": p.evo_gens,
                    "summary_filename": p.summary_filename,
                }
                for p in presets
            ]
        print(json.dumps(_json_sanitize(payload), indent=2, ensure_ascii=False))
        return 0

    if kind in ("all", "brains"):
        print(f"=== BRAINS ({len(brains)}) ===")
        for b in brains:
            print(
                f"  {b.brain_id:<18} kind={b.spec.world_kind:<5} dim={b.spec.genome_dim:<4} "
                f"ports={b.spec.n_sens_ports}->{b.spec.n_out_ports} ext_r={int(b.spec.expects_external_r_env)} "
                f"bodies={list(b.spec.supports_bodies)} arms={len(b.list_arms())}"
            )
    if kind in ("all", "worlds"):
        print(f"=== WORLDS ({len(worlds)}) ===")
        for w in worlds:
            print(
                f"  {w.world_id:<16} kind={w.spec.world_kind:<5} "
                f"ports={w.spec.n_sens_ports}->{w.spec.n_out_ports} ext_r={int(w.spec.provides_external_r_env)} "
                f"ticks={w.spec.horizon_ticks} bodies={list(w.spec.supported_bodies)}"
            )
    if kind in ("all", "ops"):
        print(f"=== OPS ({len(ops)}) ===")
        for o in ops:
            print(
                f"  {o.op_id:<16} name={o.display_name} "
                f"category={o.category} canon={o.supports_canonicalize} "
                f"resume={o.supports_resume}"
            )
    if kind in ("all", "presets"):
        print(f"=== PRESETS ({len(presets)}) ===")
        for p in presets:
            print(
                f"  {p.preset_id:<6} -> ({p.brain_id}, {p.world_id}, {p.op_id}) "
                f"arms={len(p.arms)} gens={p.evo_gens}"
            )
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    as_json = bool(getattr(args, "json", False))
    try:
        t = resolve_target(
            preset_id=getattr(args, "preset", None),
            brain_id=getattr(args, "brain", None),
            world_id=getattr(args, "world", None),
            op_id=getattr(args, "op", None),
            body=getattr(args, "body", None),
            arms_spec=getattr(args, "arms", None),
        )
    except (KeyError, ValueError) as exc:
        if as_json:
            print(json.dumps({"compatible": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"[INCOMPATIBLE] {exc}", file=sys.stderr)
        return 1

    payload = {
        "compatible": True,
        "preset_id": t.preset_id,
        "brain": {
            "brain_id": t.brain_id,
            "display_name": t.brain_entry.spec.display_name,
            "world_kind": t.brain_entry.spec.world_kind,
            "genome_dim": t.brain_entry.spec.genome_dim,
            "n_sens_ports": t.brain_entry.spec.n_sens_ports,
            "n_out_ports": t.brain_entry.spec.n_out_ports,
            "expects_external_r_env": t.brain_entry.spec.expects_external_r_env,
            "supports_bodies": list(t.brain_entry.spec.supports_bodies),
            "supported_worlds": list(t.brain_entry.spec.supported_worlds) if t.brain_entry.spec.supported_worlds else None,
            "n_arms": len(t.brain_entry.list_arms()),
            "arms": t.arms,
        },
        "world": {
            "world_id": t.world_id,
            "display_name": t.world_entry.spec.display_name,
            "world_kind": t.world_entry.spec.world_kind,
            "n_sens_ports": t.world_entry.spec.n_sens_ports,
            "n_out_ports": t.world_entry.spec.n_out_ports,
            "provides_external_r_env": t.world_entry.spec.provides_external_r_env,
            "supported_bodies": list(t.world_entry.spec.supported_bodies),
            "horizon_ticks": t.world_entry.spec.horizon_ticks,
            "has_cuda_snippet": t.world_entry.spec.has_cuda_snippet,
        },
        "op": {
            "op_id": t.op_id,
            "display_name": t.op_entry.spec.display_name,
            "category": t.op_entry.spec.category,
            "supports_canonicalize": t.op_entry.spec.supports_canonicalize,
            "supports_resume": t.op_entry.spec.supports_resume,
            "default_n_pop": t.op_entry.spec.default_n_pop,
        },
        "body": t.body,
        "compatible_bodies": list(t.compatible_bodies),
    }
    if as_json:
        print(json.dumps(_json_sanitize(payload), indent=2, ensure_ascii=False))
    else:
        print(
            f"[COMPATIBLE] brain={t.brain_id} + world={t.world_id} + op={t.op_id}"
            + (f" (body={t.body})" if t.body else f" (bodies={list(t.compatible_bodies)})")
        )
        print(
            f"  Brain : dim={t.brain_entry.spec.genome_dim} kind={t.brain_entry.spec.world_kind} "
            f"ports={t.brain_entry.spec.n_sens_ports}->{t.brain_entry.spec.n_out_ports} "
            f"ext_r={t.brain_entry.spec.expects_external_r_env}"
        )
        print(
            f"  World : kind={t.world_entry.spec.world_kind} "
            f"ports={t.world_entry.spec.n_sens_ports}->{t.world_entry.spec.n_out_ports} "
            f"ext_r={t.world_entry.spec.provides_external_r_env} "
            f"ticks={t.world_entry.spec.horizon_ticks}"
        )
        print(f"  Op    : {t.op_entry.spec.display_name}")
        print(f"  Arms  : {len(t.arms)} selected -> {t.arms}")
    return 0


def run_preflight(
    target: ResolvedTarget,
    *,
    gpu_profile: str = "auto",
    n_mid: int = 192,
    n_ticks: int = 96,
    runs_dir: Path | None = None,
    validate_only: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run compatibility + NVRTC kernel / parity / invariant preflight checks."""
    result: dict[str, Any] = {
        "schema": "evo_preflight_v1",
        "preset_id": target.preset_id,
        "brain_id": target.brain_id,
        "world_id": target.world_id,
        "op_id": target.op_id,
        "compatible": True,
        "validate_only": bool(validate_only),
    }
    if target.op_id == "ga_natural":
        from experiments.evo.ops.ga_natural import resolve_torus_grid

        r_g, c_g = resolve_torus_grid(target.n_pop)
        result["torus_grid"] = [int(r_g), int(c_g)]
    elif target.op_id == "ga_spatial":
        from experiments.evo.ops.ga_spatial import resolve_spatial_grid

        r_g, c_g = resolve_spatial_grid(target.n_pop)
        result["spatial_grid"] = [int(r_g), int(c_g)]
        result["grid_shape"] = [int(r_g), int(c_g)]
    elif target.op_id == "ga_spatial_v6":
        try:
            from experiments.evo.ops.ga_spatial_v6 import resolve_v6_spatial_grid

            r_g, c_g = resolve_v6_spatial_grid(target.n_pop)
            result["spatial_grid"] = [int(r_g), int(c_g)]
            result["grid_shape"] = [int(r_g), int(c_g)]
        except (ModuleNotFoundError, ImportError) as exc:
            result["spatial_grid_skipped"] = f"ga_spatial_v6 unavailable: {exc}"
    elif target.op_id == "ga_spatial_v61":
        try:
            from experiments.evo.ops.ga_spatial_v61 import resolve_v61_spatial_grid

            r_g, c_g = resolve_v61_spatial_grid(target.n_pop)
            result["spatial_grid"] = [int(r_g), int(c_g)]
            result["grid_shape"] = [int(r_g), int(c_g)]
        except (ModuleNotFoundError, ImportError) as exc:
            result["spatial_grid_skipped"] = f"ga_spatial_v61 unavailable: {exc}"

    if validate_only:
        result["passed"] = True
        return result

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for kernel/parity preflight (use --validate-only on CPU)")

    device = torch.device("cuda")
    preflight_fn = getattr(target.brain_entry, "preflight_fn", None)
    if preflight_fn is not None:
        pf_out = _call_with_supported_kwargs(
            preflight_fn,
            target=target,
            world_id=target.world_id,
            world_entry=target.world_entry,
            op_id=target.op_id,
            arm=target.arms[0] if target.arms else None,
            n_pop=target.n_pop,
            n_mid=n_mid,
            n_ticks=n_ticks,
            gpu_profile=gpu_profile,
            device=device,
            verbose=verbose,
        )
        if isinstance(pf_out, dict):
            for top_k in ("pond_baselines", "world_baselines", "gen0_lif_survival", "benchmark"):
                if top_k in pf_out:
                    result[top_k] = pf_out[top_k]
            if target.brain_id == "celltype_v61":
                for v61_k in (
                    "gates",
                    "diamond_topology",
                    "world_sens_diff",
                    "all_zero_spill",
                    "all_parity_ok",
                    "all_wddm_under_1s",
                    "cand_multi_gpu_max_diff",
                ):
                    if v61_k in pf_out:
                        result[v61_k] = pf_out[v61_k]
            result["details"] = pf_out.get("details", pf_out)
        else:
            result["details"] = pf_out
    elif target.brain_id == "celltype_v0":
        from experiments.evo.brains import celltype_v0, celltype_v0_kernel

        pf = _call_with_supported_kwargs(
            celltype_v0.preflight_verify_v10b,
            device=device,
            n_mid=n_mid,
            n_ticks=n_ticks,
            gpu_profile=gpu_profile,
            verbose=verbose,
        )
        par = _call_with_supported_kwargs(
            celltype_v0_kernel.verify_v10b_cuda_parity,
            device=device,
            gpu_profile=gpu_profile,
        )
        result["details"] = {"model_preflight": pf, "cuda_parity": par}
    elif target.brain_id == "celltype_v1":
        from experiments.evo.brains import celltype_v1, celltype_v1_kernel

        fn = getattr(celltype_v1, "run_v1_preflight", None) or getattr(celltype_v1, "preflight_verify_v1")
        pf = _call_with_supported_kwargs(
            fn, device=device, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        attrs = _call_with_supported_kwargs(celltype_v1_kernel.probe_v1_kernel_attrs, gpu_profile=gpu_profile)
        result["details"] = {"model_preflight": pf, "kernel_attrs": attrs}
    elif target.brain_id == "celltype_v2":
        from experiments.evo.brains import celltype_v2

        fn = getattr(celltype_v2, "run_v2_preflight", None) or getattr(celltype_v2, "preflight_verify_v2")
        pf = _call_with_supported_kwargs(
            fn, device=device, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        result["details"] = pf
    elif target.brain_id == "celltype_v3":
        from experiments.evo.brains import celltype_v3, celltype_v3_kernel

        fn = getattr(celltype_v3, "run_v3_preflight", None) or getattr(celltype_v3, "preflight_verify_v3")
        pf = _call_with_supported_kwargs(
            fn, device=device, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        attrs = _call_with_supported_kwargs(celltype_v3_kernel.probe_all_v3_kernels, gpu_profile=gpu_profile)
        result["details"] = {"model_preflight": pf, "kernel_attrs": attrs}
    elif target.brain_id == "celltype_v4":
        from experiments.evo.brains import celltype_v4, celltype_v4_kernel

        fn = getattr(celltype_v4, "run_v4_preflight", None) or getattr(celltype_v4, "preflight_verify_v4")
        pf = _call_with_supported_kwargs(
            fn, device=device, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        attrs = _call_with_supported_kwargs(celltype_v4_kernel.probe_all_v4_kernels, gpu_profile=gpu_profile)
        result["details"] = {"model_preflight": pf, "kernel_attrs": attrs}
    elif target.brain_id == "celltype_v5":
        from experiments.evo.brains import celltype_v5, celltype_v5_kernel

        pf = _call_with_supported_kwargs(
            celltype_v5.preflight_verify_v5,
            world_id=target.world_id,
            device=device,
            n_mid=n_mid,
            n_ticks=n_ticks,
            gpu_profile=gpu_profile,
            verbose=verbose,
        )
        details: dict[str, Any] = {"model_preflight": pf}
        if target.world_id == "pond_satiety" or target.op_id == "ga_spatial":
            if hasattr(celltype_v5_kernel, "verify_v52_kernel_resources"):
                details["v52_kernel_resources"] = _call_with_supported_kwargs(
                    celltype_v5_kernel.verify_v52_kernel_resources, gpu_profile=gpu_profile
                )
            if hasattr(celltype_v5_kernel, "verify_v52_cuda_parity"):
                details["v52_cuda_parity"] = _call_with_supported_kwargs(
                    celltype_v5_kernel.verify_v52_cuda_parity,
                    device=device,
                    n_mid=n_mid,
                    n_ticks=n_ticks,
                    gpu_profile=gpu_profile,
                )
            if target.world_id == "pond_satiety":
                from experiments.evo.worlds import pond_satiety

                result["pond_baselines"] = _call_with_supported_kwargs(
                    pond_satiety.verify_v52_pond_baselines,
                    device="cpu",
                )
                result["gen0_lif_survival"] = _run_v52_gen0_lif_survival_smoke(
                    celltype_v5=celltype_v5,
                    pond_satiety=pond_satiety,
                    n_pop=target.n_pop,
                    n_mid=n_mid,
                    n_ticks=n_ticks,
                    gpu_profile=gpu_profile,
                    device=device,
                )
        elif target.world_id == "pond_homeostat" or target.op_id == "ga_natural":
            if hasattr(celltype_v5_kernel, "verify_v51_kernel_resources"):
                details["v51_kernel_resources"] = _call_with_supported_kwargs(
                    celltype_v5_kernel.verify_v51_kernel_resources, gpu_profile=gpu_profile
                )
            if hasattr(celltype_v5_kernel, "verify_v51_cuda_parity"):
                details["v51_cuda_parity"] = _call_with_supported_kwargs(
                    celltype_v5_kernel.verify_v51_cuda_parity,
                    device=device,
                    n_mid=n_mid,
                    n_ticks=n_ticks,
                    gpu_profile=gpu_profile,
                )
            if target.world_id == "pond_homeostat":
                from experiments.evo.worlds import pond_homeostat

                result["pond_baselines"] = _call_with_supported_kwargs(
                    pond_homeostat.verify_v51_pond_baselines,
                    device="cpu",
                )
                result["gen0_lif_survival"] = _run_v51_gen0_lif_survival_smoke(
                    celltype_v5=celltype_v5,
                    pond_homeostat=pond_homeostat,
                    n_pop=target.n_pop,
                    n_mid=n_mid,
                    n_ticks=n_ticks,
                    gpu_profile=gpu_profile,
                    device=device,
                )
        result["details"] = details
    else:
        g = target.brain_entry.init_genome(n=2, seed=0, arm=target.arms[0], device=device)
        if target.world_entry.verify_baselines is not None:
            result["world_baselines"] = _call_with_supported_kwargs(
                target.world_entry.verify_baselines, device=device
            )
        if target.brain_entry.eval_candidates is not None:
            sc = _call_with_supported_kwargs(
                target.brain_entry.eval_candidates,
                cand_vecs=g,
                arm=target.arms[0],
                world_id=target.world_id,
                world_tag=target.world_id,
                device=device,
                gpu_profile=gpu_profile,
            )
            result["smoke_scores"] = _json_sanitize(sc)

    result["passed"] = True
    out_dir = runs_dir if runs_dir is not None else target.runs_dir
    if runs_dir is not None:
        _atomic_write_json(Path(out_dir) / "stage0_preflight.json", result)
    return result


def cmd_preflight(args: argparse.Namespace) -> int:
    try:
        t = resolve_target(
            preset_id=getattr(args, "preset", None),
            brain_id=getattr(args, "brain", None),
            world_id=getattr(args, "world", None),
            op_id=getattr(args, "op", None),
            body=getattr(args, "body", None),
            arms_spec=getattr(args, "arms", None),
            runs_dir=getattr(args, "runs_dir", None) or getattr(args, "out_dir", None),
            n_pop=getattr(args, "n_pop", None),
        )
    except (KeyError, ValueError) as exc:
        print(f"[PREFLIGHT-ERROR] {exc}", file=sys.stderr)
        return 1

    try:
        res = run_preflight(
            t,
            gpu_profile=str(getattr(args, "gpu_profile", "auto") or "auto"),
            n_mid=int(getattr(args, "n_mid", None) or 192),
            n_ticks=int(getattr(args, "n_ticks", None) or 96),
            runs_dir=Path(args.runs_dir) if getattr(args, "runs_dir", None) else (Path(args.out_dir) if getattr(args, "out_dir", None) else None),
            validate_only=bool(getattr(args, "validate_only", False)),
            verbose=not bool(getattr(args, "quiet", False)),
        )
    except Exception as exc:
        print(f"[PREFLIGHT-FAILED] {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        print(json.dumps(_json_sanitize(res), indent=2, ensure_ascii=False))
    else:
        print(
            f"[PREFLIGHT-OK] brain={t.brain_id} world={t.world_id} op={t.op_id} "
            f"(validate_only={res['validate_only']})"
        )
    return 0


# ---------------------------------------------------------------------------
# Train / Eval / Extra Pipeline Execution
# ---------------------------------------------------------------------------

def _is_v51_target(target: ResolvedTarget) -> bool:
    return target.preset_id == "v51" or (target.brain_id == "celltype_v5" and target.world_id == "pond_homeostat")


def _is_v52_target(target: ResolvedTarget) -> bool:
    return target.preset_id == "v52" or (target.brain_id == "celltype_v5" and target.world_id == "pond_satiety")


def _uses_subdir_eval_layout(target: ResolvedTarget) -> bool:
    if target.preset is not None and getattr(target.preset, "eval_layout", "") == "subdir":
        return True
    if _is_v51_target(target) or _is_v52_target(target):
        return True
    return target.preset_id in ("v6", "v61") or target.world_id in ("pond_homeostat", "pond_satiety", "pond_v6", "pond_v61")


def _compact_milestone_item(item: Any) -> Any:
    if not isinstance(item, dict):
        return _json_sanitize(item)
    out: dict[str, Any] = {}
    for k, v in item.items():
        if k in ("hof_ver", "pop_x", "z_meta"):
            continue
        if isinstance(v, (list, tuple)) and len(v) > 32:
            continue
        out[str(k)] = _json_sanitize(v)
    return out


def _flatten_train_log_dict(tlog: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested ``meta['tlog']`` / ``meta['op_meta']`` wrappers (e.g. ``train_v6_arm``) safely."""
    inner_tlog = tlog.get("tlog") if isinstance(tlog.get("tlog"), dict) else None
    op_meta = tlog.get("op_meta") if isinstance(tlog.get("op_meta"), dict) else None
    if inner_tlog is None and op_meta is None:
        return tlog
    flat: dict[str, Any] = {}
    if op_meta is not None:
        flat.update(op_meta)
    if inner_tlog is not None:
        flat.update(inner_tlog)
    for k, v in tlog.items():
        if k in ("tlog", "op_meta", "final_pop", "final_scores"):
            continue
        if v is not None or k not in flat:
            flat[k] = v
    if flat.get("train_sec") is None and tlog.get("train_wall_sec") is not None:
        flat["train_sec"] = tlog["train_wall_sec"]
    if flat.get("mean_sec_per_gen") is None and flat.get("train_sec") is not None:
        gens_v = flat.get("evo_gens")
        if gens_v is not None and int(gens_v) > 0:
            flat["mean_sec_per_gen"] = float(flat["train_sec"]) / float(int(gens_v))
    if flat.get("final_val_dev_score") is None and tlog.get("best_val_dev_score") is not None:
        flat["final_val_dev_score"] = tlog["best_val_dev_score"]
    return flat


def _compact_train_log_summary(tlog: Any) -> dict[str, Any]:
    """Strip giant trajectory/per-gen arrays from a train log while preserving key scalar diagnostics."""
    if not isinstance(tlog, dict):
        return {"log": _json_sanitize(tlog)}
    tlog = _flatten_train_log_dict(tlog)
    gl = tlog.get("gen_log") if isinstance(tlog.get("gen_log"), list) else []
    last_g = gl[-1] if gl and isinstance(gl[-1], dict) else {}

    def _pick(*vals: Any) -> Any:
        for v in vals:
            if v is not None:
                return v
        return None

    nuc_ent_val = _pick(
        tlog.get("nuc_ent"),
        tlog.get("final_nuc_ent"),
        last_g.get("nuc_ent"),
        (
            tlog.get("broadcast_audit", {}).get("nuclei_audit", {}).get("nuc_ent")
            if isinstance(tlog.get("broadcast_audit"), dict)
            and isinstance(tlog["broadcast_audit"].get("nuclei_audit"), dict)
            else None
        ),
    )
    elite_ema_val = _pick(tlog.get("elite_ema"), tlog.get("final_elite_ema"), last_g.get("elite_ema"))
    mean_age_val = _pick(tlog.get("mean_age"), tlog.get("final_mean_age"), last_g.get("mean_age"))
    mort_cnt_val = _pick(tlog.get("mortality_cnt"), tlog.get("final_mortality_cnt"), last_g.get("mortality_cnt"))
    chd_win_val = _pick(tlog.get("child_win_cnt"), tlog.get("final_child_win_cnt"), last_g.get("child_win_cnt"))

    raw_ms = tlog.get("milestones")
    if isinstance(raw_ms, list):
        compact_ms: Any = [_compact_milestone_item(m) for m in raw_ms]
    elif isinstance(raw_ms, dict):
        compact_ms = {str(k): _compact_milestone_item(v) for k, v in raw_ms.items()}
    else:
        compact_ms = []

    arm_name = str(tlog.get("v61_arm") or tlog.get("v6_arm") or tlog.get("v52_arm") or tlog.get("v51_arm") or tlog.get("v5_arm") or tlog.get("arm") or "unknown")
    pop_mean_val = _pick(tlog.get("pop_mean"), tlog.get("final_pop_mean"), last_g.get("pop_mean"))
    beat_cnt_val = _pick(tlog.get("beat_cnt"), tlog.get("final_beat_cnt"), last_g.get("beat_cnt"))
    max_age_val = _pick(tlog.get("max_age"), tlog.get("final_max_age"), last_g.get("max_age"))
    k0_frac_val = _pick(tlog.get("k0_frac"), tlog.get("final_k0_frac"), last_g.get("k0_frac"))
    med_mut_k_val = _pick(tlog.get("med_mut_k"), tlog.get("final_med_mut_k"), last_g.get("med_mut_k"))
    compact: dict[str, Any] = {
        "arm": arm_name,
        "train_seed": int(tlog.get("train_seed", tlog.get("seed", 0))),
        "ga_version": tlog.get("ga_version", tlog.get("op_id")),
        "optimizer": tlog.get("optimizer"),
        "world_id": tlog.get("world_id", tlog.get("world_tag")),
        "op_id": tlog.get("op_id"),
        "n_pop": tlog.get("n_pop"),
        "n_dev": tlog.get("n_dev"),
        "n_mid": tlog.get("n_mid"),
        "total_ticks": tlog.get("total_ticks"),
        "evo_gens": tlog.get("evo_gens"),
        "grid_shape": _json_sanitize(tlog.get("grid_shape")),
        "init_best_dyn_dev": _as_finite_float(tlog.get("init_best_dyn_dev")),
        "final_val_dev_score": _as_finite_float(tlog.get("final_val_dev_score")),
        "mean_sec_per_gen": _as_finite_float(tlog.get("mean_sec_per_gen")),
        "train_sec": _as_finite_float(tlog.get("train_sec")),
        "best_score": _as_finite_float(tlog.get("best_score")),
        "pop_mean": _as_finite_float(pop_mean_val),
        "elite_ema": _as_finite_float(elite_ema_val),
        "final_elite_ema": _as_finite_float(elite_ema_val),
        "mean_age": _as_finite_float(mean_age_val),
        "final_mean_age": _as_finite_float(mean_age_val),
        "max_age": _as_finite_float(max_age_val),
        "nuc_ent": _as_finite_float(nuc_ent_val),
        "final_nuc_ent": _as_finite_float(nuc_ent_val),
        "mortality_cnt": _as_finite_float(mort_cnt_val),
        "child_win_cnt": _as_finite_float(chd_win_val),
        "beat_cnt": _as_finite_float(beat_cnt_val),
        "k0_frac": _as_finite_float(k0_frac_val),
        "med_mut_k": _as_finite_float(med_mut_k_val),
        "final_meta_means": _json_sanitize(tlog.get("final_meta_means")),
        "final_meta_stds": _json_sanitize(tlog.get("final_meta_stds")),
        "milestone_gens": _json_sanitize(tlog.get("milestone_gens")),
        "milestones": compact_ms,
    }
    return compact


def _run_pond_gen0_lif_survival_smoke(
    *,
    celltype_v5: Any,
    pond_mod: Any,
    world_id: str,
    build_batch_fn: str,
    repeat_batch_fn_candidates: Sequence[str],
    world_seed: int,
    require_mobility: bool,
    n_pop: int,
    n_mid: int,
    n_ticks: int,
    gpu_profile: str,
    device: Any,
) -> dict[str, Any]:
    """Shared Stage-0 gen=0 LIF survival smoke check for pond worlds."""
    import torch
    from experiments.evo.ops.base import sample_wide_lhs

    n_pop_s = max(16, int(n_pop))
    k_eval = max(40, int(n_ticks))
    lo, hi = celltype_v5.make_wide_v5_bounds("lif")
    rng = torch.Generator(device="cpu").manual_seed(20261217)
    pop = sample_wide_lhs(n_pop_s, lo, hi, rng=rng)
    build_fn = getattr(pond_mod, build_batch_fn)
    pb_single = build_fn([int(world_seed)], total_ticks=k_eval, polarities=[1.0], device=device)

    repeat_fn = None
    for cand_name in repeat_batch_fn_candidates:
        repeat_fn = getattr(pond_mod, cand_name, None)
        if repeat_fn is not None:
            break
    if repeat_fn is None:
        raise AttributeError(f"Missing batch repeat helper {repeat_batch_fn_candidates} on {pond_mod}")

    mid_alive_all: list[torch.Tensor] = []
    mid_rate_all: list[torch.Tensor] = []
    mid_a1_all: list[torch.Tensor] = []
    mot_alive_all: list[torch.Tensor] = []
    mot_rate_all: list[torch.Tensor] = []
    mot_a1_all: list[torch.Tensor] = []
    mean_speed_all: list[torch.Tensor] = []
    max_abs_p_all: list[torch.Tensor] = []
    fire_all: list[torch.Tensor] = []

    chunk_b = 64 if device.type == "cuda" else 16
    with torch.no_grad():
        for s0 in range(0, n_pop_s, chunk_b):
            e0 = min(n_pop_s, s0 + chunk_b)
            sub_g = pop[s0:e0]
            b_seeds = [70_000 + i for i in range(s0, e0)]
            db = celltype_v5.develop_v5_batch(
                sub_g,
                birth_seeds=b_seeds,
                n_mid=int(n_mid),
                body_mode="fish",
                act_mode="lif",
                wire_mode="rewire",
                device=device,
            )
            pb_c = repeat_fn(pb_single, e0 - s0)
            res = celltype_v5.run_v5_rollout(
                db,
                pb_c,
                world_id=world_id,
                body_mode="fish",
                act_mode="lif",
                wire_mode="rewire",
                plastic=True,
                total_ticks=k_eval,
                return_final_state=True,
                return_live_stats=True,
                gpu_profile=gpu_profile,
            )
            p_all = res["final_state"]["p"].detach().cpu()
            p_mid = p_all[:, 20 : 20 + int(n_mid)]
            p_mot = p_all[:, 20 + int(n_mid) : 20 + int(n_mid) + 4]
            ls = res["live_stats"]
            mid_alive_all.append(ls["alive_frac"].detach().cpu() > 0.01)
            mid_rate_all.append(p_mid.mean(dim=-1))
            mid_a1_all.append((p_mid > 0.95).to(torch.float32).mean(dim=-1))
            mot_alive_all.append(ls["mot_alive_frac"].detach().cpu() > 0.5)
            mot_rate_all.append(p_mot.mean(dim=-1))
            mot_a1_all.append((p_mot > 0.95).to(torch.float32).mean(dim=-1))
            mean_speed_all.append(res["mean_speed"].detach().cpu())
            max_abs_p_all.append(res["max_abs_p"].detach().cpu())
            fire_all.append(ls["firing_density"].detach().cpu())

    mid_alive_m = torch.cat(mid_alive_all, dim=0)
    mid_rate_v = torch.cat(mid_rate_all, dim=0)
    mid_a1_v = torch.cat(mid_a1_all, dim=0)
    mot_alive_m = torch.cat(mot_alive_all, dim=0)
    mot_rate_v = torch.cat(mot_rate_all, dim=0)
    mot_a1_v = torch.cat(mot_a1_all, dim=0)
    mean_speed_v = torch.cat(mean_speed_all, dim=0)
    max_abs_p_v = torch.cat(max_abs_p_all, dim=0)
    fire_v = torch.cat(fire_all, dim=0)

    mid_gold_m = mid_alive_m & ~((mid_a1_v > 0.50) | (mid_rate_v > 0.85))
    mot_epil_m = (mot_a1_v > 0.50) | (mot_rate_v > 0.85)
    mobile_m = (mean_speed_v > 0.002) & (max_abs_p_v > 0.02)
    gold_mob_m = mid_gold_m & mot_alive_m & (~mot_epil_m) & mobile_m

    mid_alive = round(float(mid_alive_m.to(torch.float32).mean().item()), 4)
    mid_gold = round(float(mid_gold_m.to(torch.float32).mean().item()), 4)
    mot_alive = round(float(mot_alive_m.to(torch.float32).mean().item()), 4)
    mobile_frac = round(float(mobile_m.to(torch.float32).mean().item()), 4)
    gold_mob = round(float(gold_mob_m.to(torch.float32).mean().item()), 4)
    mean_fd = round(float(fire_v.mean().item()), 5)
    mean_speed_pop = round(float(mean_speed_v.mean().item()), 5)
    assert all(math.isfinite(x) for x in (mid_alive, mid_gold, mot_alive, gold_mob, mean_fd, mean_speed_pop))
    assert mid_alive > 0.0, f"gen0_lif_survival mid_alive={mid_alive} <= 0"
    if require_mobility:
        assert mobile_frac > 0.0 and mean_speed_pop > 0.0, (
            f"gen0_lif_survival non-zero mobility check failed: mobile_frac={mobile_frac}, mean_speed={mean_speed_pop}"
        )
    out = {
        "n_pop": int(n_pop_s),
        "n_mid": int(n_mid),
        "eval_ticks": int(k_eval),
        "mid_alive": mid_alive,
        "mid_gold": mid_gold,
        "mot_alive": mot_alive,
        "gold_mob": gold_mob,
        "mean_firing_density": mean_fd,
    }
    if require_mobility:
        out["mobile_frac"] = mobile_frac
        out["mean_speed"] = mean_speed_pop
    return out


def _run_v51_gen0_lif_survival_smoke(
    *,
    celltype_v5: Any,
    pond_homeostat: Any,
    n_pop: int,
    n_mid: int,
    n_ticks: int,
    gpu_profile: str,
    device: Any,
) -> dict[str, Any]:
    """Lightweight Stage-0 gen=0 LIF survival smoke check on ``pond_homeostat``."""
    return _run_pond_gen0_lif_survival_smoke(
        celltype_v5=celltype_v5,
        pond_mod=pond_homeostat,
        world_id="pond_homeostat",
        build_batch_fn="build_v51_pond_batch",
        repeat_batch_fn_candidates=("repeat_pond_v51_batch",),
        world_seed=5101,
        require_mobility=False,
        n_pop=n_pop,
        n_mid=n_mid,
        n_ticks=n_ticks,
        gpu_profile=gpu_profile,
        device=device,
    )


def _run_v52_gen0_lif_survival_smoke(
    *,
    celltype_v5: Any,
    pond_satiety: Any,
    n_pop: int,
    n_mid: int,
    n_ticks: int,
    gpu_profile: str,
    device: Any,
) -> dict[str, Any]:
    """Lightweight Stage-0 gen=0 LIF survival + mobility smoke check on ``pond_satiety``."""
    return _run_pond_gen0_lif_survival_smoke(
        celltype_v5=celltype_v5,
        pond_mod=pond_satiety,
        world_id="pond_satiety",
        build_batch_fn="build_v52_pond_batch",
        repeat_batch_fn_candidates=("repeat_v52_pond_batch", "repeat_pond_v52_batch"),
        world_seed=5201,
        require_mobility=True,
        n_pop=n_pop,
        n_mid=n_mid,
        n_ticks=n_ticks,
        gpu_profile=gpu_profile,
        device=device,
    )


def _resolve_eval_devices_kw(
    args: argparse.Namespace,
    eval_devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    raw = eval_devices if eval_devices is not None else getattr(args, "eval_devices", None)
    if raw is None:
        return {}
    devs = [str(d) for d in raw if str(d)]
    return {"eval_devices": devs} if devs else {}


def _run_train_task(
    target: ResolvedTarget,
    arm: str,
    seed: int,
    gpu_idx: int,
    args: argparse.Namespace,
    *,
    eval_devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    import torch

    device = torch.device(f"cuda:{gpu_idx}") if torch.cuda.is_available() else torch.device("cpu")
    force = bool(getattr(args, "force", False))
    chunk_raw = getattr(args, "chunk_trials", None)
    eff_chunk = int(chunk_raw) if chunk_raw is not None and int(chunk_raw) > 0 else None
    gpu_profile = str(getattr(args, "gpu_profile", "auto") or "auto")
    dev_kw = _resolve_eval_devices_kw(args, eval_devices)

    if _uses_subdir_eval_layout(target):
        ckpt_p = target.runs_dir / "checkpoints" / f"{arm}_s{seed}.pt"
        log_p = target.runs_dir / "train_logs" / f"{arm}_s{seed}.json"
        if not force and ckpt_p.is_file() and log_p.is_file():
            return {"arm": arm, "seed": seed, "status": "skipped", "ckpt": str(ckpt_p)}
        state_p = target.runs_dir / "checkpoints" / f"{arm}_s{seed}_state.pt"
        if force and state_p.is_file():
            state_p.unlink(missing_ok=True)
        resume_p = None if force else state_p
        genome, tlog = _call_with_supported_kwargs(
            target.brain_entry.train_arm,
            arm=arm,
            world_id=target.world_id,
            op_id=target.op_id,
            train_seed=int(seed),
            evo_gens=target.evo_gens,
            n_pop=target.n_pop,
            n_dev=target.n_dev,
            n_mid=target.n_mid,
            total_ticks=target.total_ticks,
            chunk_trials=eff_chunk,
            milestone_gens=tuple(target.milestone_gens),
            milestone_dir=target.runs_dir / "checkpoints",
            checkpoint_dir=target.runs_dir / "checkpoints",
            state_out=state_p,
            resume_from=resume_p,
            resume=not force,
            gpu_profile=gpu_profile,
            device=device,
            **dev_kw,
        )
        g_cpu = genome.detach().cpu()
        raw_tlog_d = tlog if isinstance(tlog, dict) else {"log": tlog}
        tlog_d = _flatten_train_log_dict(raw_tlog_d)
        ckpt_meta = {
            "arm": arm,
            "train_seed": int(seed),
            "genome": g_cpu,
            "raw_genome": g_cpu,
            "world_id": target.world_id,
            "op_id": target.op_id,
            "ga_version": tlog_d.get("ga_version", target.op_id),
            "evo_gens": int(tlog_d.get("evo_gens", target.evo_gens)),
            "grid_shape": _json_sanitize(tlog_d.get("grid_shape")),
            "train_log": _json_sanitize(_compact_train_log_summary(tlog_d)),
        }
        _atomic_torch_save(ckpt_p, ckpt_meta)
        _atomic_write_json(log_p, {"arm": arm, "train_seed": int(seed), **tlog_d})
        return {"arm": arm, "seed": seed, "status": "trained", "ckpt": str(ckpt_p)}

    ckpt_p = arm_ckpt_path(target.runs_dir, arm, seed)
    if not force and ckpt_p.is_file():
        return {"arm": arm, "seed": seed, "status": "skipped", "ckpt": str(ckpt_p)}

    state_p = arm_state_path(target.runs_dir, arm, seed)
    if force and state_p.is_file():
        state_p.unlink(missing_ok=True)
    resume_p = None if force else find_latest_resume_state(target.runs_dir, arm, seed)
    genome, tlog = _call_with_supported_kwargs(
        target.brain_entry.train_arm,
        arm=arm,
        world_id=target.world_id,
        world_tag=target.world_id,
        op_id=target.op_id,
        train_seed=int(seed),
        evo_gens=target.evo_gens,
        n_pop=target.n_pop,
        n_dev=target.n_dev,
        n_mid=target.n_mid,
        total_ticks=target.total_ticks,
        era_len=target.era_len,
        chunk_trials=eff_chunk,
        milestone_gens=tuple(target.milestone_gens),
        milestone_dir=target.runs_dir,
        gpu_profile=gpu_profile,
        device=device,
        state_out=state_p,
        resume_from=resume_p,
        resume=not force,
        **dev_kw,
    )
    g_cpu = genome.detach().cpu()
    _atomic_torch_save(
        ckpt_p,
        {
            "arm": arm,
            "train_seed": int(seed),
            "genome": g_cpu,
            "raw_genome": g_cpu,
            "world_id": target.world_id,
            "op_id": target.op_id,
            "evo_gens": int(target.evo_gens),
            "train_log": _json_sanitize(tlog),
        },
    )
    _atomic_write_json(
        target.runs_dir / f"{arm}_s{seed}_meta.json",
        {
            "preset_id": target.preset_id,
            "brain_id": target.brain_id,
            "world_id": target.world_id,
            "op_id": target.op_id,
            "arm": arm,
            "train_seed": int(seed),
            "evo_gens": target.evo_gens,
            "train_log": tlog,
        },
    )
    return {"arm": arm, "seed": seed, "status": "trained", "ckpt": str(ckpt_p)}


def _load_ckpt_genome(ck: Any, ckpt_p: Path) -> Any:
    raw_g = ck.get("genome", ck.get("raw_genome")) if isinstance(ck, dict) else ck
    if raw_g is None:
        raise KeyError(f"Checkpoint {ckpt_p} missing 'genome' and 'raw_genome'")
    return raw_g


def _run_eval_task(
    target: ResolvedTarget,
    arm: str,
    seed: int,
    gpu_idx: int,
    args: argparse.Namespace,
    *,
    eval_devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    import torch

    device = torch.device(f"cuda:{gpu_idx}") if torch.cuda.is_available() else torch.device("cpu")
    force = bool(getattr(args, "force", False))
    chunk_raw = getattr(args, "chunk_trials", None)
    eff_chunk = int(chunk_raw) if chunk_raw is not None and int(chunk_raw) > 0 else None
    gpu_profile = str(getattr(args, "gpu_profile", "auto") or "auto")
    dev_kw = _resolve_eval_devices_kw(args, eval_devices)

    if _uses_subdir_eval_layout(target):
        ckpt_dir = target.runs_dir / "checkpoints"
        eval_dir = target.runs_dir / "eval"
        did_any_eval = False

        for m in sorted({int(x) for x in target.eval_milestones if 0 < int(x) <= int(target.evo_gens)}):
            ms_ckpt = arm_milestone_ckpt_path(ckpt_dir, arm, seed, m)
            if not ms_ckpt.is_file():
                alt_ms = arm_milestone_ckpt_path(target.runs_dir / "milestones", arm, seed, m)
                if alt_ms.is_file():
                    ms_ckpt = alt_ms
            ms_out = eval_dir / f"{arm}_s{seed}_g{m}.json"
            if ms_ckpt.is_file() and (force or not ms_out.is_file()):
                ck_ms = torch.load(ms_ckpt, map_location="cpu", weights_only=False)
                raw_ms = _load_ckpt_genome(ck_ms, ms_ckpt)
                res_ms = _call_with_supported_kwargs(
                    target.brain_entry.evaluate_full,
                    genome=raw_ms.to(dtype=torch.float32),
                    arm=arm,
                    world_id=target.world_id,
                    eval_reps=target.eval_reps,
                    abl_reps=target.abl_reps,
                    n_mid=target.n_mid,
                    total_ticks=target.total_ticks,
                    chunk_trials=eff_chunk,
                    gpu_profile=gpu_profile,
                    verify_world_baselines=False,
                    device=device,
                    **dev_kw,
                )
                _atomic_write_json(
                    ms_out,
                    {
                        "arm": arm,
                        "seed": int(seed),
                        "eval_gen": int(m),
                        "ckpt_path": str(ms_ckpt),
                        **dict(res_ms),
                    },
                )
                did_any_eval = True

        ckpt_p = ckpt_dir / f"{arm}_s{seed}.pt"
        out_p = eval_dir / f"{arm}_s{seed}_final.json"
        if force or not out_p.is_file():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            raw_g = _load_ckpt_genome(ck, ckpt_p)
            genome = raw_g.to(dtype=torch.float32)
            res = _call_with_supported_kwargs(
                target.brain_entry.evaluate_full,
                genome=genome,
                arm=arm,
                world_id=target.world_id,
                eval_reps=target.eval_reps,
                abl_reps=target.abl_reps,
                n_mid=target.n_mid,
                total_ticks=target.total_ticks,
                chunk_trials=eff_chunk,
                gpu_profile=gpu_profile,
                verify_world_baselines=True,
                device=device,
                **dev_kw,
            )
            payload: dict[str, Any] = {
                "arm": arm,
                "seed": int(seed),
                "eval_gen": int(target.evo_gens),
                "ckpt_path": str(ckpt_p),
                **dict(res),
            }
            if isinstance(ck, dict) and isinstance(ck.get("train_log"), dict):
                tl = ck["train_log"]
                for k in ("ga_version", "grid_shape", "train_sec", "final_val_dev_score", "final_meta_means"):
                    if k in tl and tl[k] is not None and k not in payload:
                        payload[k] = tl[k]
            _atomic_write_json(out_p, payload)
            did_any_eval = True

        return {
            "arm": arm,
            "seed": seed,
            "status": ("evaluated" if did_any_eval else "skipped"),
            "path": str(out_p),
        }

    res_p = arm_results_path(target.runs_dir, arm, seed)
    ms_gens = sorted({int(x) for x in target.eval_milestones if 0 < int(x) <= int(target.evo_gens)})
    existing_doc: dict[str, Any] | None = None
    if not force and res_p.is_file():
        try:
            loaded = json.loads(res_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_doc = loaded
        except Exception:
            existing_doc = None

    existing_ms = (
        dict(existing_doc.get("milestone_evals", {}))
        if isinstance(existing_doc, dict) and isinstance(existing_doc.get("milestone_evals"), dict)
        else {}
    )
    pending_ms = [
        mg
        for mg in ms_gens
        if arm_milestone_ckpt_path(target.runs_dir, arm, seed, mg).is_file()
        and (force or str(mg) not in existing_ms)
    ]

    if existing_doc is not None and not pending_ms:
        return {"arm": arm, "seed": seed, "status": "skipped", "path": str(res_p)}

    did_eval = False
    if existing_doc is None or force:
        ckpt_p = arm_ckpt_path(target.runs_dir, arm, seed)
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        genome = _load_ckpt_genome(ck, ckpt_p).to(dtype=torch.float32)

        eval_kwargs: dict[str, Any] = {
            "genome": genome,
            "arm": arm,
            "world_id": target.world_id,
            "world_tag": target.world_id,
            "train_seed": int(seed),
            "n_mid": target.n_mid,
            "era_len": target.era_len,
            "total_ticks": target.total_ticks,
            "eval_reps": target.eval_reps,
            "n_reps": target.eval_reps,
            "abl_reps": target.abl_reps,
            "chunk_trials": eff_chunk,
            "gpu_profile": gpu_profile,
            "device": device,
            **dev_kw,
        }
        res = _call_with_supported_kwargs(target.brain_entry.evaluate_full, **eval_kwargs)
        doc: dict[str, Any] = {
            "arm": arm,
            "train_seed": int(seed),
            "brain_id": target.brain_id,
            "world_id": target.world_id,
            "op_id": target.op_id,
            "ckpt_path": str(ckpt_p),
            **dict(res),
        }
        if isinstance(ck, dict) and "train_log" not in doc:
            tl = ck.get("train_log", ck.get("tlog"))
            if tl is not None:
                doc["train_log"] = tl
        ms_evals: dict[str, Any] = dict(doc.get("milestone_evals", {})) if isinstance(doc.get("milestone_evals"), dict) else {}
        did_eval = True
    else:
        doc = dict(existing_doc)
        ms_evals = dict(existing_ms)

    for mg in pending_ms:
        ms_ckpt = arm_milestone_ckpt_path(target.runs_dir, arm, seed, mg)
        if not ms_ckpt.is_file():
            continue
        ck_ms = torch.load(ms_ckpt, map_location="cpu", weights_only=False)
        ms_genome = _load_ckpt_genome(ck_ms, ms_ckpt).to(dtype=torch.float32)
        ms_reps = max(1, min(2, int(target.eval_reps)))
        ms_res = _call_with_supported_kwargs(
            target.brain_entry.evaluate_full,
            genome=ms_genome,
            arm=arm,
            world_id=target.world_id,
            world_tag=target.world_id,
            train_seed=int(seed),
            n_mid=target.n_mid,
            era_len=target.era_len,
            total_ticks=target.total_ticks,
            eval_reps=ms_reps,
            n_reps=ms_reps,
            abl_reps=max(1, min(2, int(target.abl_reps))),
            run_ablations=False,
            run_adult_conv=False,
            run_broadcast_audit=False,
            traj_stride=0,
            traj_worlds=0,
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            device=device,
            **dev_kw,
        )
        ms_res_d = dict(ms_res) if isinstance(ms_res, dict) else {}
        ms_entry: dict[str, Any] = {
            "gen": int(mg),
            "arm": arm,
            "ckpt_path": str(ms_ckpt),
            "eval_reps": ms_reps,
            **ms_res_d,
        }
        for mk in ("j_life", "s0_score", "s1_score", "s2_score", "revisit_240", "fog_score", "clear_score"):
            if mk not in ms_entry or ms_entry.get(mk) is None:
                mv = _extract_metric_from_res(ms_res_d, mk)
                if mv is not None:
                    ms_entry[mk] = mv
        ms_evals[str(int(mg))] = ms_entry
        _atomic_write_json(arm_milestone_results_path(target.runs_dir, arm, seed, mg), ms_entry)
        did_eval = True

    if ms_evals or "milestone_evals" not in doc:
        doc["milestone_evals"] = ms_evals
    if did_eval:
        _atomic_write_json(res_p, doc)
    return {"arm": arm, "seed": seed, "status": ("evaluated" if did_eval else "skipped"), "path": str(res_p)}


def _run_extra_task(
    target: ResolvedTarget,
    arm: str,
    seed: int,
    gpu_idx: int,
    args: argparse.Namespace,
    *,
    eval_devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    import torch

    device = torch.device(f"cuda:{gpu_idx}") if torch.cuda.is_available() else torch.device("cpu")
    force = bool(getattr(args, "force", False))
    chunk_raw = getattr(args, "chunk_trials", None)
    eff_chunk = int(chunk_raw) if chunk_raw is not None and int(chunk_raw) > 0 else None
    gpu_profile = str(getattr(args, "gpu_profile", "auto") or "auto")
    dev_kw = _resolve_eval_devices_kw(args, eval_devices)

    if _uses_subdir_eval_layout(target):
        ckpt_p = target.runs_dir / "checkpoints" / f"{arm}_s{seed}.pt"
        out_p = target.runs_dir / "extra" / f"{arm}_s{seed}_extra.json"
    else:
        ckpt_p = arm_ckpt_path(target.runs_dir, arm, seed)
        out_p = arm_extra_path(target.runs_dir, arm, seed)
    if not force and out_p.is_file():
        return {"arm": arm, "seed": seed, "status": "skipped", "path": str(out_p)}

    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    genome = _load_ckpt_genome(ck, ckpt_p).to(dtype=torch.float32)
    eff_extra_reps = max(1, min(int(target.eval_reps), int(target.extra_reps)))

    extra_fn_map = {
        "celltype_v2": ("experiments.evo.brains.celltype_v2", "run_v2_extra_exams"),
        "celltype_v3": ("experiments.evo.brains.celltype_v3", "run_v3_extra_exams"),
        "celltype_v4": ("experiments.evo.brains.celltype_v4", "run_v4_extra_exams"),
        "celltype_v5": ("experiments.evo.brains.celltype_v5", "run_v5_extra_exams"),
        "celltype_v61": ("experiments.evo.brains.celltype_v61", "run_v61_extra_exams"),
    }
    extra_fn = getattr(target.brain_entry, "run_extra_exams", None)
    if extra_fn is None:
        mod_spec = extra_fn_map.get(target.brain_id)
        if mod_spec is not None:
            mod = importlib.import_module(mod_spec[0])
            extra_fn = getattr(mod, mod_spec[1], None)
    if extra_fn is not None:
        ex = _call_with_supported_kwargs(
            extra_fn,
            genome=genome,
            arm=arm,
            world_id=target.world_id,
            world_tag=target.world_id,
            seed_tag=int(seed),
            eval_reps=eff_extra_reps,
            n_mid=target.n_mid,
            era_len=target.era_len,
            total_ticks=target.total_ticks,
            long_ticks=target.long_ticks,
            lesion_frac=target.lesion_frac,
            scale_mids=tuple(target.scale_mids),
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            device=device,
            **dev_kw,
        )
        payload = {"arm": arm, "seed": int(seed), "ckpt_path": str(ckpt_p), **dict(ex)}
        _atomic_write_json(out_p, payload)
        return {"arm": arm, "seed": seed, "status": "extra_done", "path": str(out_p)}

    scaling: dict[str, Any] = {}
    for sm in target.scale_mids:
        sc = _call_with_supported_kwargs(
            target.brain_entry.evaluate_full,
            genome=genome,
            arm=arm,
            world_id=target.world_id,
            world_tag=target.world_id,
            n_mid=int(sm),
            eval_reps=eff_extra_reps,
            n_reps=eff_extra_reps,
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            device=device,
            **dev_kw,
        )
        scaling[str(sm)] = sc
    payload = {"arm": arm, "seed": int(seed), "ckpt_path": str(ckpt_p), "brain_scaling": scaling}
    _atomic_write_json(out_p, payload)
    return {"arm": arm, "seed": seed, "status": "extra_done", "path": str(out_p)}


def _dispatch_gpu_tasks(
    jobs: Sequence[tuple[str, int]],
    worker_fn: Any,
    gpu_slots: Sequence[int],
    workers: int | None = None,
) -> list[dict[str, Any]]:
    if not jobs:
        return []
    slots = list(gpu_slots) if gpu_slots else [0]
    n_workers = max(1, int(workers) if workers else len(slots))
    if n_workers == 1 or len(jobs) == 1:
        return [worker_fn(arm, seed, slots[0]) for arm, seed in jobs]

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {
            ex.submit(worker_fn, arm, seed, slots[idx % len(slots)]): (arm, seed)
            for idx, (arm, seed) in enumerate(jobs)
        }
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


# ---------------------------------------------------------------------------
# Offline Summary Rebuild & Leaderboard Formatting
# ---------------------------------------------------------------------------

def _infer_row_body(arm: str, row_doc: dict[str, Any] | None, preset_id: str | None) -> str | None:
    if isinstance(row_doc, dict) and row_doc.get("body"):
        return str(row_doc["body"])
    if preset_id in ("v3", "v4", "v5", "v51", "v52", "v6", "v61"):
        try:
            return parse_arm_body(preset_id, arm)
        except ValueError:
            pass
    if "_jelly_" in arm:
        return "jelly"
    if "_fish_" in arm:
        return "fish"
    return None


def _select_top_k_extra_winners(
    leaderboard: list[dict[str, Any]],
    *,
    top_k_per_body: int = 2,
    top_k_extra: int | None = None,
    preset_id: str | None = None,
) -> list[dict[str, Any]]:
    """Select Top-K winners per present body (``jelly`` + ``fish``), or overall Top-K for pulse presets."""
    k = max(0, int(top_k_per_body))
    if top_k_extra is not None and k == 0:
        k = max(0, int(top_k_extra))
    if k == 0:
        return []

    def _row_score(r: dict[str, Any]) -> float:
        for mk in ("j_life", "J_life", "mix_2400", "score"):
            v = _as_finite_float(r.get(mk))
            if v is not None:
                return v
        return -1e9

    has_bodies = any(_infer_row_body(str(r.get("arm", "")), r, preset_id) in ("jelly", "fish") for r in leaderboard)
    if not has_bodies:
        eligible = [r for r in leaderboard if r.get("best_seed") is not None]
        eligible.sort(key=_row_score, reverse=True)
        lim = int(top_k_extra) if top_k_extra is not None else k
        return eligible[:lim]

    by_body: dict[str, list[dict[str, Any]]] = {"jelly": [], "fish": []}
    for row in leaderboard:
        if row.get("best_seed") is None:
            continue
        if all(_as_finite_float(row.get(mk)) is None for mk in ("j_life", "J_life", "mix_2400", "score")):
            continue
        body = _infer_row_body(str(row.get("arm", "")), row, preset_id) or "unknown"
        by_body.setdefault(body, []).append(row)

    selected: list[dict[str, Any]] = []
    for body_name in ("jelly", "fish"):
        rows = sorted(by_body.get(body_name, []), key=_row_score, reverse=True)
        selected.extend(rows[:k])
    return selected


def _resolve_summary_metric_mode(preset_id: str | None, rep_docs: Sequence[dict[str, Any]]) -> str:
    if preset_id in ("v0", "v1", "v2"):
        return "pulse"
    if preset_id in ("v3", "v4", "v5", "v51", "v52", "v6", "v61"):
        return "pond"
    for d in rep_docs:
        if _extract_metric_from_res(d, "mix_2400", "mix_exam_acc") is not None:
            return "pulse"
        if _extract_metric_from_res(d, "j_life", "J_life") is not None:
            return "pond"
    return "pond"


def build_unified_summary(
    *,
    preset_id: str | None = None,
    runs_dir: Path | str,
    arms: Sequence[str] | None = None,
    seeds: Sequence[int] = (0,),
    gpu_banner: str = "cpu-offline",
    gpu_profile: str = "auto",
    evo_gens: int | None = None,
    n_pop: int | None = None,
    n_dev: int | None = None,
    n_mid: int | None = None,
    total_ticks: int | None = None,
    era_len: int | None = None,
    long_ticks: int | None = None,
    lesion_frac: float | None = None,
    scale_mids: Sequence[int] = DEFAULT_SCALE_MIDS,
    top_k_extra: int | None = None,
    top_k_per_body: int | None = None,
    milestone_gens: Sequence[int] = (),
    summary_filename: str | None = None,
    summary_schema: str | None = None,
    brain_id: str | None = None,
    world_id: str | None = None,
    op_id: str | None = None,
    wall_sec: float = 0.0,
) -> dict[str, Any]:
    """Pure-CPU offline aggregator rebuilding unified summary JSON & leaderboard from run outputs."""
    r_dir = Path(runs_dir)
    preset = get_preset(preset_id) if preset_id else None
    eff_preset_id = preset.preset_id if preset else None
    eff_arms = list(arms) if arms is not None else (list(preset.arms) if preset else [])
    if not eff_arms:
        discovered = sorted(
            {
                p.name[: p.name.rfind("_s")]
                for p in r_dir.glob("*_s*_results.json")
                if "_s" in p.name
            }
        )
        eff_arms = discovered
    eff_seeds = [int(s) for s in seeds] if seeds else [0]

    preflight_p = r_dir / "stage0_preflight.json"
    preflight_data = (
        json.loads(preflight_p.read_text(encoding="utf-8"))
        if preflight_p.is_file()
        else {"status": "unknown"}
    )

    all_rep_docs: list[dict[str, Any]] = []
    per_arm_seed_docs: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for arm in eff_arms:
        s_docs: list[tuple[int, dict[str, Any]]] = []
        for seed in eff_seeds:
            p = arm_results_path(r_dir, arm, seed)
            if p.is_file():
                doc = json.loads(p.read_text(encoding="utf-8"))
                s_docs.append((seed, doc))
                all_rep_docs.append(doc)
        if s_docs:
            per_arm_seed_docs[arm] = s_docs

    mode = _resolve_summary_metric_mode(eff_preset_id, all_rep_docs)
    primary_keys = ("mix_2400", "mix_exam_acc", "score") if mode == "pulse" else ("j_life", "J_life", "score")
    ablation_keys = list(preset.ablation_keys) if preset and preset.ablation_keys else (
        [
            "no_plast",
            "shuf_rew",
            "omit_sens",
            "omit_ctx",
            "zero_h_fog",
            "freeze_mid_plast",
            "ablate_inhib",
            "tax_neg005",
            "omit_intero",
            "shuf_intero",
            "zero_glob",
            "zero_semi",
            "no_rewire",
            "no_fog",
            "euclid_topo",
        ]
    )

    leaderboard: list[dict[str, Any]] = []
    per_arm: dict[str, Any] = {}
    for arm in eff_arms:
        s_docs = per_arm_seed_docs.get(arm, [])
        if not s_docs:
            continue
        best_seed, best_doc = max(
            s_docs,
            key=lambda kv: (v if (v := _extract_metric_from_res(kv[1], *primary_keys)) is not None else -1e9),
        )
        primary_vals = [v for _, d in s_docs if (v := _extract_metric_from_res(d, *primary_keys)) is not None]
        mean_primary = sum(primary_vals) / len(primary_vals) if primary_vals else None

        body = _infer_row_body(arm, best_doc, eff_preset_id)
        abl_raw = best_doc.get("ablations", best_doc.get("ablations_summary", {}))
        row: dict[str, Any] = {
            "arm": arm,
            "best_seed": int(best_seed),
            "n_seeds": len(s_docs),
            "seeds": [int(s) for s, _ in s_docs],
            "ablations_summary": abl_raw if isinstance(abl_raw, dict) else {},
        }
        if body is not None:
            row["body"] = body

        if mode == "pulse":
            row["mix_2400"] = mean_primary if mean_primary is not None else _extract_metric_from_res(best_doc, "mix_2400", "mix_exam_acc")
            row["mix_1200"] = _extract_metric_from_res(best_doc, "mix_1200")
            row["ep_switch_2400"] = _extract_metric_from_res(best_doc, "ep_switch_2400", "switch_2400")
            row["active_s2m_node_counts"] = _extract_diag_field(best_doc, "active_s2m_node_counts")
        else:
            row["j_life"] = mean_primary if mean_primary is not None else _extract_metric_from_res(best_doc, "j_life", "J_life")
            row["s0_score"] = _extract_metric_from_res(best_doc, "s0_score")
            row["s1_score"] = _extract_metric_from_res(best_doc, "s1_score")
            row["s2_score"] = _extract_metric_from_res(best_doc, "s2_score")
            row["revisit_240"] = _extract_metric_from_res(best_doc, "revisit_240", "rev240_score")
            row["fog_score"] = _extract_metric_from_res(best_doc, "fog_score")
            row["clear_score"] = _extract_metric_from_res(best_doc, "clear_score")
            m1280_p = arm_milestone_results_path(r_dir, arm, best_seed, 1280)
            if m1280_p.is_file():
                m1280_doc = json.loads(m1280_p.read_text(encoding="utf-8"))
                row["j_life_1280"] = _extract_metric_from_res(m1280_doc, "j_life", "J_life")
            elif (v1280 := _as_finite_float(best_doc.get("j_life_1280"))) is not None:
                row["j_life_1280"] = v1280
            else:
                mevals = best_doc.get("milestone_evals")
                if isinstance(mevals, dict) and isinstance(mevals.get("1280"), dict):
                    row["j_life_1280"] = _extract_metric_from_res(mevals["1280"], "j_life", "J_life")

        for diag_k in ("firing_density", "always_1_frac", "mot_dead_port_frac", "rewire_cnt", "active_pos_frac"):
            dv = _extract_diag_field(best_doc, diag_k)
            if dv is not None:
                row[diag_k] = dv
        for ak in ablation_keys:
            av = _extract_ablation_scalar(row["ablations_summary"], ak)
            if av is not None:
                row[ak] = av

        per_arm[arm] = {"best_seed": int(best_seed), "runs": {str(s): d for s, d in s_docs}, "summary_row": row}
        leaderboard.append(row)

    sort_key = "mix_2400" if mode == "pulse" else "j_life"
    leaderboard.sort(
        key=lambda r: _as_finite_float(r.get(sort_key)) if _as_finite_float(r.get(sort_key)) is not None else -1e9,
        reverse=True,
    )
    for idx, row in enumerate(leaderboard, 1):
        row["rank"] = idx

    leaderboard_by_body: dict[str, list[dict[str, Any]]] = {}
    for row in leaderboard:
        b = row.get("body")
        if b in ("jelly", "fish"):
            leaderboard_by_body.setdefault(str(b), []).append(row)

    eff_k_body = top_k_per_body if top_k_per_body is not None else (preset.top_k_per_body if preset else 0)
    eff_k_extra = top_k_extra if top_k_extra is not None else (preset.top_k_extra if preset else 3)
    winners = _select_top_k_extra_winners(
        leaderboard,
        top_k_per_body=eff_k_body if mode == "pond" else 0,
        top_k_extra=eff_k_extra,
        preset_id=eff_preset_id,
    )

    top_extra: dict[str, Any] = {}
    for w in winners:
        arm = str(w["arm"])
        bs = int(w["best_seed"])
        for cand_p in (
            r_dir / f"{arm}_s{bs}_extra_exams.json",
            r_dir / f"{arm}_s{bs}_extra.json",
        ):
            if cand_p.is_file():
                top_extra[f"{arm}_s{bs}"] = json.loads(cand_p.read_text(encoding="utf-8"))
                break
    # Also pick up any extra_exams files written cleanly under runs_dir if winners didn't cover them
    if not top_extra:
        for row in leaderboard:
            arm = str(row["arm"])
            bs = int(row["best_seed"])
            for cand_p in (r_dir / f"{arm}_s{bs}_extra_exams.json", r_dir / f"{arm}_s{bs}_extra.json"):
                if cand_p.is_file():
                    top_extra[f"{arm}_s{bs}"] = json.loads(cand_p.read_text(encoding="utf-8"))
                    break

    eff_schema = summary_schema or (preset.summary_schema if preset else "evo_orthogonal_summary_v1")
    eff_filename = summary_filename or (preset.summary_filename if preset else "evo_summary.json")
    summary: dict[str, Any] = {
        "schema": eff_schema,
        "preset_id": eff_preset_id,
        "brain_id": brain_id or (preset.brain_id if preset else None),
        "world_id": world_id or (preset.world_id if preset else None),
        "op_id": op_id or (preset.op_id if preset else None),
        "gpu_banner": gpu_banner,
        "gpu_profile": gpu_profile,
        "evo_gens": int(evo_gens if evo_gens is not None else (preset.evo_gens if preset else 360)),
        "n_pop": int(n_pop if n_pop is not None else (preset.n_pop if preset else 192)),
        "n_dev": int(n_dev if n_dev is not None else (preset.n_dev if preset else 4)),
        "n_mid": int(n_mid if n_mid is not None else (preset.n_mid if preset else 768)),
        "total_ticks": int(total_ticks if total_ticks is not None else (preset.total_ticks if preset else 7200)),
        "era_len": int(era_len if era_len is not None else (preset.era_len if preset else 2400)),
        "long_ticks": int(long_ticks if long_ticks is not None else (preset.long_ticks if preset else 14400)),
        "lesion_frac": float(lesion_frac if lesion_frac is not None else (preset.lesion_frac if preset else 0.25)),
        "scale_mids": [int(x) for x in scale_mids],
        "milestone_gens": [int(x) for x in milestone_gens],
        "wall_sec": round(float(wall_sec), 2),
        "preflight": preflight_data,
        "leaderboard": leaderboard,
        "per_arm": per_arm,
    }
    if leaderboard_by_body:
        summary["leaderboard_by_body"] = leaderboard_by_body
    if mode == "pulse":
        summary["top3_extra_exams"] = top_extra
    else:
        summary["top_k_extra_exams"] = top_extra

    _atomic_write_json(r_dir / eff_filename, summary)
    return summary


def _build_subdir_summary(
    out_dir: Path | str,
    *,
    variant: str = "v51",
    verbose: bool = True,
) -> dict[str, Any]:
    """Rebuild offline V5.1, V5.2, V6, or V6.1 summary JSON and Markdown report from ``out_dir`` artifacts."""
    is_v61 = variant == "v61"
    is_v6 = variant == "v6"
    is_v6_any = is_v6 or is_v61
    is_v52 = variant == "v52"
    root = Path(out_dir)
    eval_dir = root / "eval"
    extra_dir = root / "extra"
    tlog_dir = root / "train_logs"
    sum_dir = root / "summary"

    def _load_json_safe(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _compact_extra_obj(val: Any) -> Any:
        drop_blob_keys = {
            "traj",
            "traj_sample",
            "trace",
            "gen_log",
            "dyn_dev_trace",
            "history",
            "tick_trace",
            "world_means",
        }
        if isinstance(val, dict):
            out_d: dict[str, Any] = {}
            for k, v in val.items():
                ks = str(k)
                if ks in drop_blob_keys and isinstance(v, (list, dict)):
                    continue
                out_d[ks] = _compact_extra_obj(v)
            return out_d
        if isinstance(val, list):
            if len(val) > 64:
                return val[:16]
            return [_compact_extra_obj(x) for x in val]
        return _json_sanitize(val)

    def _compact_abls(abls: Any) -> tuple[dict[str, dict[str, float | None]], dict[str, float | None]]:
        compact: dict[str, dict[str, float | None]] = {}
        deltas: dict[str, float | None] = {}
        if not isinstance(abls, dict):
            return compact, deltas
        for k, v in abls.items():
            ks = str(k)
            if isinstance(v, dict):
                abl_j = _as_finite_float(v.get("abl_j_life", v.get("J_life", v.get("j_life", v.get("score")))))
                delta_j = _as_finite_float(v.get("delta_j_life", v.get("delta")))
                ent: dict[str, float | None] = {}
                if abl_j is not None:
                    ent["j_life"] = abl_j
                    ent["abl_j_life"] = abl_j
                if delta_j is not None:
                    ent["delta_j_life"] = delta_j
                for pk in ("p_exact", "p_holm"):
                    pv = _as_finite_float(v.get(pk))
                    if pv is not None:
                        ent[pk] = pv
                compact[ks] = ent
                deltas[ks] = delta_j
            else:
                fv = _as_finite_float(v)
                compact[ks] = {"delta_j_life": fv} if fv is not None else {}
                deltas[ks] = fv
        return compact, deltas

    v51_extra_keys = (
        "s0_score",
        "s1_score",
        "rev240_score",
        "min_season_score",
        "mean_min_reserve",
        "mean_reserve_balance",
        "bloat_total",
        "need_match_selectivity",
    )
    v52_extra_keys = (
        "s0_score",
        "s1_score",
        "s2_score",
        "s3_score",
        "min_epoch_score",
        "min_season_score",
        "flip_240",
        "rev240_score",
        "revisit_240",
        "mean_s",
        "in_band_frac",
        "bloat_frac",
        "starve_frac",
        "food_eat_sum",
        "poison_eat_sum",
        "satiety_selectivity",
        "patches_depleted",
        "mean_speed",
        "wall_frac",
        "eff_mean",
        "max_abs_p",
        "mot_sat_frac",
    )
    v6_extra_keys = (
        *v52_extra_keys,
        "u_rot_sum",
        "bite_sum",
        "mot_rate",
        "glob_rate",
        "s1_in_band_frac",
        "s2_in_band_frac",
        "bloat_honest_frac",
    )
    v61_extra_keys = (
        *v6_extra_keys,
        "world_sens_diff_mean_abs",
        "world_sens_diff_tick_frac",
    )
    scalar_export_keys = (
        v61_extra_keys
        if is_v61
        else (v6_extra_keys if is_v6 else (v52_extra_keys if is_v52 else v51_extra_keys))
    )

    def _extract_eval_scalars(doc: dict[str, Any], t_doc: dict[str, Any] | None = None) -> dict[str, Any]:
        base = doc.get("baseline", {})
        if not isinstance(base, dict):
            base = {}

        def _base_f(*keys: str) -> float | None:
            for k in keys:
                if k in base:
                    fv = _as_finite_float(base[k])
                    if fv is not None:
                        return fv
            for k in keys:
                if k in doc:
                    fv = _as_finite_float(doc[k])
                    if fv is not None:
                        return fv
            return None

        sc: dict[str, Any] = {
            "j_life": _base_f("J_life", "j_life"),
            "s0_score": _base_f("s0_score"),
            "s1_score": _base_f("s1_score"),
            "s2_score": _base_f("s2_score"),
            "s3_score": _base_f("s3_score"),
            "rev240_score": _base_f("rev240_score", "revisit_240"),
            "revisit_240": _base_f("rev240_score", "revisit_240"),
            "flip_240": _base_f("flip_240"),
            "min_epoch_score": _base_f("min_epoch_score", "min_season_score"),
            "min_season_score": _base_f("min_season_score", "min_epoch_score"),
            "mean_s": _base_f("mean_s"),
            "in_band_frac": _base_f("in_band_frac"),
            "bloat_frac": _base_f("bloat_frac"),
            "starve_frac": _base_f("starve_frac"),
            "food_eat_sum": _base_f("food_eat_sum"),
            "poison_eat_sum": _base_f("poison_eat_sum"),
            "satiety_selectivity": _base_f("satiety_selectivity"),
            "patches_depleted": _base_f("patches_depleted"),
            "mean_speed": _base_f("mean_speed"),
            "wall_frac": _base_f("wall_frac"),
            "eff_mean": _base_f("eff_mean"),
            "max_abs_p": _base_f("max_abs_p"),
            "mot_sat_frac": _base_f("mot_sat_frac"),
            "mean_min_reserve": _base_f("mean_min_reserve"),
            "mean_reserve_balance": _base_f("mean_reserve_balance"),
            "bloat_total": _base_f("bloat_total"),
            "need_match_selectivity": _base_f("need_match_selectivity"),
            "clear_score": _base_f("clear_score"),
            "fog_score": _base_f("fog_score"),
            "u_rot_sum": _base_f("u_rot_sum"),
            "bite_sum": _base_f("bite_sum"),
            "mot_rate": _base_f("mot_rate", "mot_fire_rate"),
            "glob_rate": _base_f("glob_rate", "glob_fire_rate"),
            "mot_fire_rate": _base_f("mot_fire_rate", "mot_rate"),
            "glob_fire_rate": _base_f("glob_fire_rate", "glob_rate"),
            "s1_in_band_frac": _base_f("s1_in_band_frac"),
            "s2_in_band_frac": _base_f("s2_in_band_frac"),
            "bloat_honest_frac": _base_f("bloat_honest_frac"),
            "world_sens_diff_mean_abs": _base_f("world_sens_diff_mean_abs"),
            "world_sens_diff_tick_frac": _base_f("world_sens_diff_tick_frac"),
        }
        if sc["world_sens_diff_mean_abs"] is None:
            sc["world_sens_diff_mean_abs"] = _as_finite_float(
                _extract_diag_field(doc, "world_sens_diff_mean_abs", "mean_abs_m_diff")
            )
            if sc["world_sens_diff_mean_abs"] is None:
                ws_blk = doc.get("world_sens_diff") if isinstance(doc.get("world_sens_diff"), dict) else (
                    doc.get("live_diagnostics", {}).get("world_sens_diff")
                    if isinstance(doc.get("live_diagnostics"), dict)
                    and isinstance(doc["live_diagnostics"].get("world_sens_diff"), dict)
                    else None
                )
                if isinstance(ws_blk, dict):
                    sc["world_sens_diff_mean_abs"] = _as_finite_float(ws_blk.get("mean_abs_m_diff", ws_blk.get("world_sens_diff")))
        if sc["world_sens_diff_tick_frac"] is None:
            sc["world_sens_diff_tick_frac"] = _as_finite_float(
                _extract_diag_field(doc, "world_sens_diff_tick_frac", "diff_tick_frac")
            )
            if sc["world_sens_diff_tick_frac"] is None:
                ws_blk = doc.get("world_sens_diff") if isinstance(doc.get("world_sens_diff"), dict) else (
                    doc.get("live_diagnostics", {}).get("world_sens_diff")
                    if isinstance(doc.get("live_diagnostics"), dict)
                    and isinstance(doc["live_diagnostics"].get("world_sens_diff"), dict)
                    else None
                )
                if isinstance(ws_blk, dict):
                    sc["world_sens_diff_tick_frac"] = _as_finite_float(ws_blk.get("diff_tick_frac"))
        for dk in ("nuc_ent", "rewire_cnt", "mot_dead_port_frac", "firing_density", "always_1_frac", "active_pos_frac"):
            dv = _as_finite_float(_extract_diag_field(doc, dk))
            if dv is None and dk == "nuc_ent":
                dv = _as_finite_float(doc.get("final_nuc_ent"))
            if dv is None and t_doc is not None:
                dv = _as_finite_float(_extract_diag_field(t_doc, dk))
                if dv is None:
                    dv = _as_finite_float(t_doc.get(dk))
            sc[dk] = dv
        for arr_k, aliases in (("inhib_rates", ("inhib_rates", "inhib_fire_rates")), ("inhib_rates_int", ("inhib_rates_int",))):
            raw_arr = None
            for ak in aliases:
                raw_arr = _extract_diag_field(doc, ak)
                if raw_arr is None and isinstance(base, dict):
                    raw_arr = base.get(ak)
                if raw_arr is None and t_doc is not None:
                    raw_arr = _extract_diag_field(t_doc, ak)
                    if raw_arr is None:
                        raw_arr = t_doc.get(ak)
                if raw_arr is not None:
                    break
            if isinstance(raw_arr, (list, tuple)):
                vals = [_as_finite_float(x) for x in raw_arr]
                sc[arr_k] = [x for x in vals if x is not None] if any(x is not None for x in vals) else None
            else:
                sc[arr_k] = _as_finite_float(raw_arr)
        nf_raw = _extract_diag_field(doc, "node_frac")
        if nf_raw is None and t_doc is not None:
            nf_raw = _extract_diag_field(t_doc, "node_frac")
            if nf_raw is None:
                nf_raw = t_doc.get("node_frac")
        if isinstance(nf_raw, (list, tuple)):
            nf_vals = [_as_finite_float(x) for x in nf_raw]
            sc["node_frac"] = [x for x in nf_vals if x is not None] if any(x is not None for x in nf_vals) else None
        else:
            sc["node_frac"] = _as_finite_float(nf_raw)
        return sc

    stage0_preflight: dict[str, Any] = {"status": "unknown"}
    for pf_cand in (
        root / "preflight.json",
        root / "stage0_preflight.json",
        root / "logs" / "autodl_stage0_preflight.json",
    ):
        if pf_cand.is_file():
            loaded_pf = _load_json_safe(pf_cand)
            if isinstance(loaded_pf, dict):
                stage0_preflight = _json_sanitize(loaded_pf)
                break

    train_runs: list[dict[str, Any]] = []
    train_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if tlog_dir.is_dir():
        for p in sorted(tlog_dir.glob("*.json")):
            raw_td = _load_json_safe(p)
            if not isinstance(raw_td, dict):
                continue
            compact_td = _compact_train_log_summary(raw_td)
            train_runs.append(compact_td)
            train_by_key[(str(compact_td["arm"]), int(compact_td["train_seed"]))] = compact_td

    re_final = re.compile(r"^(?P<arm>.+)_s(?P<seed>-?\d+)_final$")
    re_ms = re.compile(r"^(?P<arm>.+)_s(?P<seed>-?\d+)_g(?P<gen>\d+)$")
    final_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    milestones_by_key: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    total_ms_evals = 0

    if eval_dir.is_dir():
        for p in sorted(eval_dir.glob("*.json")):
            doc = _load_json_safe(p)
            if not isinstance(doc, dict):
                continue
            m_f = re_final.match(p.stem)
            if m_f:
                arm = str(doc.get("arm") or m_f.group("arm"))
                seed = int(doc.get("seed", doc.get("train_seed", int(m_f.group("seed")))))
                final_by_key[(arm, seed)] = doc
                continue
            m_g = re_ms.match(p.stem)
            if m_g:
                arm = str(doc.get("arm") or m_g.group("arm"))
                seed = int(doc.get("seed", doc.get("train_seed", int(m_g.group("seed")))))
                gen = int(doc.get("eval_gen", int(m_g.group("gen"))))
                milestones_by_key.setdefault((arm, seed), {})[gen] = doc
                total_ms_evals += 1
                continue
            if p.stem.endswith("_final"):
                arm = str(doc.get("arm", "unknown"))
                seed = int(doc.get("seed", doc.get("train_seed", 0)))
                final_by_key[(arm, seed)] = doc

    all_keys = sorted(set(final_by_key.keys()) | set(milestones_by_key.keys()))
    per_arm_docs: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    n_eval_runs = 0
    for arm, seed in all_keys:
        if (arm, seed) in final_by_key:
            primary_doc = final_by_key[(arm, seed)]
        else:
            ms_map = milestones_by_key[(arm, seed)]
            top_gen = max(ms_map.keys())
            primary_doc = ms_map[top_gen]
        per_arm_docs.setdefault(arm, []).append((seed, primary_doc))
        n_eval_runs += 1

    inferred_grid_shape: list[int] = [6, 64] if is_v6_any else ([4, 48] if is_v52 else [8, 24])
    for cand_doc in (*train_runs, *(d for s_list in per_arm_docs.values() for _, d in s_list)):
        gs = cand_doc.get("grid_shape")
        if isinstance(gs, (list, tuple)) and len(gs) >= 2:
            try:
                inferred_grid_shape = [int(x) for x in gs]
                break
            except (TypeError, ValueError):
                pass

    extra_docs: dict[str, Any] = {}
    if extra_dir.is_dir():
        extra_paths = sorted(extra_dir.glob("*_extra*.json"))
        if not extra_paths:
            extra_paths = sorted(extra_dir.glob("*.json"))
        for p in extra_paths:
            doc = _load_json_safe(p)
            if isinstance(doc, dict):
                extra_docs[p.stem] = _compact_extra_obj(doc)

    default_abl_keys = (
        V61_ABLATION_KEYS
        if is_v61
        else (V6_ABLATION_KEYS if is_v6 else (V52_ABLATION_KEYS if is_v52 else V51_ABLATION_KEYS))
    )
    leaderboard: list[dict[str, Any]] = []
    per_arm: dict[str, Any] = {}
    for arm, s_docs in per_arm_docs.items():
        seed_runs_compact: dict[str, dict[str, Any]] = {}
        for seed, doc in s_docs:
            t_doc = train_by_key.get((arm, int(seed)))
            sc = _extract_eval_scalars(doc, t_doc)
            ms_raw = milestones_by_key.get((arm, int(seed)), {})
            ms_compact: dict[str, dict[str, Any]] = {}
            for mg in sorted(ms_raw.keys()):
                msc = _extract_eval_scalars(ms_raw[mg], t_doc)
                ms_compact[str(mg)] = {"eval_gen": int(mg), **{k: v for k, v in msc.items() if v is not None}}
            if isinstance(doc.get("milestone_evals"), dict):
                for mk, mv in doc["milestone_evals"].items():
                    if str(mk) not in ms_compact and isinstance(mv, dict):
                        msc = _extract_eval_scalars(mv, t_doc)
                        ms_compact[str(mk)] = {
                            "eval_gen": int(mv.get("eval_gen", mk)),
                            **{k: v for k, v in msc.items() if v is not None},
                        }
            compact_abls, abl_deltas = _compact_abls(doc.get("ablations", doc.get("ablations_summary")))
            raw_base = doc.get("baseline", {})
            compact_base: dict[str, Any] = {}
            if isinstance(raw_base, dict):
                for bk, bv in raw_base.items():
                    fv = _as_finite_float(bv)
                    if fv is not None:
                        compact_base[str(bk)] = fv
            for sk in scalar_export_keys:
                if sc.get(sk) is not None and sk not in compact_base:
                    compact_base[sk] = sc[sk]
            if sc.get("j_life") is not None:
                compact_base.setdefault("J_life", sc["j_life"])
                compact_base.setdefault("j_life", sc["j_life"])
            live_diag = {
                dk: sc[dk]
                for dk in (
                    "nuc_ent",
                    "rewire_cnt",
                    "mot_dead_port_frac",
                    "node_frac",
                    "firing_density",
                    "always_1_frac",
                    "active_pos_frac",
                    "inhib_rates",
                    "inhib_rates_int",
                    "world_sens_diff_mean_abs",
                    "world_sens_diff_tick_frac",
                )
                if sc.get(dk) is not None
            }
            default_eval_gen = (
                t_doc.get("evo_gens")
                if isinstance(t_doc, dict) and t_doc.get("evo_gens") is not None
                else doc.get("evo_gens", 5120)
            )
            eff_eval_gen = int(doc["eval_gen"]) if doc.get("eval_gen") is not None else int(default_eval_gen)
            seed_runs_compact[str(int(seed))] = {
                "arm": arm,
                "seed": int(seed),
                "eval_gen": eff_eval_gen,
                "ckpt_path": doc.get("ckpt_path"),
                "baseline": compact_base,
                "live_diagnostics": live_diag,
                "ablations": compact_abls,
                "ablation_deltas": abl_deltas,
                "milestone_evals": ms_compact,
            }

        best_seed, best_doc = max(
            s_docs,
            key=lambda kv: (v if (v := _extract_eval_scalars(kv[1]).get("j_life")) is not None else -1e9),
        )
        j_vals = [v for _, d in s_docs if (v := _extract_eval_scalars(d).get("j_life")) is not None]
        mean_j = sum(j_vals) / len(j_vals) if j_vals else None
        best_sc = _extract_eval_scalars(best_doc, train_by_key.get((arm, int(best_seed))))
        best_compact = seed_runs_compact[str(int(best_seed))]
        best_abls = best_compact["ablations"]
        best_deltas = best_compact["ablation_deltas"]
        eff_j = mean_j if mean_j is not None else best_sc.get("j_life")

        row: dict[str, Any] = {
            "arm": arm,
            "seed": int(best_seed),
            "best_seed": int(best_seed),
            "n_seeds": len(s_docs),
            "seeds": [int(s) for s, _ in s_docs],
            "eval_gen": int(
                best_doc["eval_gen"] if best_doc.get("eval_gen") is not None else best_compact.get("eval_gen", 5120)
            ),
            "J_life": eff_j,
            "j_life": eff_j,
        }
        for sk in scalar_export_keys:
            row[sk] = best_sc.get(sk)
        for dk in ("nuc_ent", "rewire_cnt", "mot_dead_port_frac", "node_frac", "firing_density", "always_1_frac", "active_pos_frac", "inhib_rates", "inhib_rates_int"):
            row[dk] = best_sc.get(dk)
        row["live_diagnostics"] = dict(best_compact["live_diagnostics"])
        row["milestone_evals"] = dict(best_compact["milestone_evals"])
        row["ablation_deltas"] = dict(best_deltas)
        row["ablations_summary"] = dict(best_abls)
        for ms_k, ms_v in best_compact["milestone_evals"].items():
            if isinstance(ms_v, dict) and _as_finite_float(ms_v.get("j_life")) is not None:
                row[f"j_life_{ms_k}"] = _as_finite_float(ms_v["j_life"])
        for ak in tuple(dict.fromkeys([*default_abl_keys, *best_abls.keys()])):
            av = _extract_ablation_scalar(best_abls, ak)
            if av is not None:
                row[ak] = av

        per_arm[arm] = {
            "best_seed": int(best_seed),
            "runs": seed_runs_compact,
            "summary_row": row,
        }
        leaderboard.append(row)

    leaderboard.sort(
        key=lambda r: float(r["J_life"]) if _as_finite_float(r.get("J_life")) is not None else -1e9,
        reverse=True,
    )
    for idx, row in enumerate(leaderboard, 1):
        row["rank"] = idx

    def _f4(x: Any) -> str:
        v = _as_finite_float(x)
        return f"{v:.4f}" if v is not None else "n/a"

    if is_v6_any or is_v52:
        title_line = (
            "# Celltype V6.1 Summary (`pond_v61` + `ga_spatial_v61`)"
            if is_v61
            else (
                "# Celltype V6 Summary (`pond_v6` + `ga_spatial_v6`)"
                if is_v6
                else "# Celltype V5.2 Summary (`pond_satiety` + `ga_spatial`)"
            )
        )
        train_hdr = (
            "## Training Summary (`ga_spatial_v61`)"
            if is_v61
            else ("## Training Summary (`ga_spatial_v6`)" if is_v6 else "## Training Summary (`ga_spatial`)")
        )
        md_lines = [
            title_line,
            "",
            train_hdr,
            "",
            "| Arm | Seed | Pop | Gens | Final Val Score | PopMean | EliteEMA | MeanAge | BeatCnt | NucEnt | Mean s/gen | Train Sec |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for td in train_runs:
            md_lines.append(
                f"| `{td.get('arm', '?')}` | {td.get('train_seed', 0)} | {td.get('n_pop', '?')} | "
                f"{td.get('evo_gens', '?')} | {_f4(td.get('final_val_dev_score'))} | "
                f"{_f4(td.get('pop_mean'))} | {_f4(td.get('elite_ema'))} | {_f4(td.get('mean_age'))} | "
                f"{_f4(td.get('beat_cnt'))} | {_f4(td.get('nuc_ent'))} | "
                f"{_f4(td.get('mean_sec_per_gen'))} | {_f4(td.get('train_sec'))} |"
            )
        md_lines.extend(
            [
                "",
                "## Evaluation Leaderboard",
                "",
                "| Rank | Arm | BestSeed | EvalGen | J_life | S0 | S1 | S2 | S3 | MinEpoch | Flip240 | Rev240 | MeanS | InBand | Bloat | Starve | SatSel | NucEnt |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in leaderboard:
            md_lines.append(
                f"| #{row['rank']} | `{row['arm']}` | {row.get('best_seed', 0)} | {row.get('eval_gen', '?')} | "
                f"{_f4(row.get('J_life'))} | {_f4(row.get('s0_score'))} | {_f4(row.get('s1_score'))} | "
                f"{_f4(row.get('s2_score'))} | {_f4(row.get('s3_score'))} | {_f4(row.get('min_epoch_score'))} | "
                f"{_f4(row.get('flip_240'))} | {_f4(row.get('rev240_score'))} | {_f4(row.get('mean_s'))} | "
                f"{_f4(row.get('in_band_frac'))} | {_f4(row.get('bloat_frac'))} | {_f4(row.get('starve_frac'))} | "
                f"{_f4(row.get('satiety_selectivity'))} | {_f4(row.get('nuc_ent'))} |"
            )
    else:
        md_lines = [
            "# Celltype V5.1 Summary (`pond_homeostat` + `ga_natural`)",
            "",
            "## Training Summary (`ga_natural`)",
            "",
            "| Arm | Seed | Pop | Gens | Final Val Score | EliteEMA | MeanAge | NucEnt | Mean s/gen | Train Sec |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for td in train_runs:
            md_lines.append(
                f"| `{td.get('arm', '?')}` | {td.get('train_seed', 0)} | {td.get('n_pop', '?')} | "
                f"{td.get('evo_gens', '?')} | {_f4(td.get('final_val_dev_score'))} | "
                f"{_f4(td.get('elite_ema'))} | {_f4(td.get('mean_age'))} | {_f4(td.get('nuc_ent'))} | "
                f"{_f4(td.get('mean_sec_per_gen'))} | {_f4(td.get('train_sec'))} |"
            )
        md_lines.extend(
            [
                "",
                "## Evaluation Leaderboard",
                "",
                "| Rank | Arm | BestSeed | EvalGen | J_life | S0 | S1 | Rev240 | MinSeason | MinReserve | Balance | Bloat | NeedSel | NucEnt |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in leaderboard:
            md_lines.append(
                f"| #{row['rank']} | `{row['arm']}` | {row.get('best_seed', 0)} | {row.get('eval_gen', '?')} | "
                f"{_f4(row.get('J_life'))} | {_f4(row.get('s0_score'))} | {_f4(row.get('s1_score'))} | "
                f"{_f4(row.get('rev240_score'))} | {_f4(row.get('min_season_score'))} | "
                f"{_f4(row.get('mean_min_reserve'))} | {_f4(row.get('mean_reserve_balance'))} | "
                f"{_f4(row.get('bloat_total'))} | {_f4(row.get('need_match_selectivity'))} | {_f4(row.get('nuc_ent'))} |"
            )

    seen_abl_keys = [
        k for k in default_abl_keys if any(k in (r.get("ablation_deltas") or {}) or k in (r.get("ablations_summary") or {}) for r in leaderboard)
    ]
    if not seen_abl_keys:
        seen_abl_keys = list(default_abl_keys)
    if leaderboard:
        md_lines.extend(
            [
                "",
                "## Ablations (delta J_life)",
                "",
                "| Arm | " + " | ".join(seen_abl_keys) + " |",
                "| --- | " + " | ".join("---:" for _ in seen_abl_keys) + " |",
            ]
        )
        for row in leaderboard:
            deltas = row.get("ablation_deltas") or {}
            vals = [_f4(deltas.get(k)) if deltas.get(k) is not None else _f4(row.get(k)) for k in seen_abl_keys]
            md_lines.append(f"| `{row['arm']}` | " + " | ".join(vals) + " |")

    if extra_docs:
        md_lines.extend(["", "## Extra Exams", ""])
        for key, ex in extra_docs.items():
            if not isinstance(ex, dict):
                continue
            parts: list[str] = []
            sc_map = ex.get("brain_scaling") or ex.get("scaling")
            if isinstance(sc_map, dict) and sc_map:
                def _scale_sort_key(item: tuple[str, Any]) -> tuple[int, str]:
                    try:
                        return (int(item[0]), str(item[0]))
                    except (TypeError, ValueError):
                        return (10**9, str(item[0]))

                sc_items = []
                for sk, sv in sorted(sc_map.items(), key=_scale_sort_key):
                    jv = _extract_metric_from_res(sv, "j_life", "J_life") if isinstance(sv, dict) else _as_finite_float(sv)
                    sc_items.append(f"N={sk}: {_f4(jv)}")
                parts.append("scaling=[" + ", ".join(sc_items) + "]")
            ext = ex.get("extended_life")
            if isinstance(ext, dict):
                ext_j = _extract_metric_from_res(ext, "j_life", "J_life")
                ext_ret = _as_finite_float(ext.get("retention_vs_7200", ext.get("retention_ratio")))
                ret_sfx = f" (ret={_f4(ext_ret)})" if ext_ret is not None else ""
                parts.append(f"extended_life={_f4(ext_j)}{ret_sfx}")
            les = ex.get("lesion_25")
            if isinstance(les, dict):
                les_j = _extract_metric_from_res(les, "j_life", "J_life")
                les_ret = _as_finite_float(les.get("retention_ratio"))
                ret_sfx = f" (ret={_f4(les_ret)})" if les_ret is not None else ""
                parts.append(f"lesion_25={_f4(les_j)}{ret_sfx}")
            detail = " | ".join(parts) if parts else "recorded"
            md_lines.append(f"- **{key}**: {detail}")

    md_text = "\n".join(md_lines) + "\n"

    summary_doc = {
        "schema": (
            "celltype_v61_summary_v1"
            if is_v61
            else (
                "celltype_v6_summary_v1"
                if is_v6
                else ("celltype_v52_g4_summary_v1" if is_v52 else "celltype_v51_g4_summary_v1")
            )
        ),
        "preset_id": ("v61" if is_v61 else ("v6" if is_v6 else ("v52" if is_v52 else "v51"))),
        "brain_id": ("celltype_v61" if is_v61 else ("celltype_v6" if is_v6 else "celltype_v5")),
        "world_id": ("pond_v61" if is_v61 else ("pond_v6" if is_v6 else ("pond_satiety" if is_v52 else "pond_homeostat"))),
        "op_id": ("ga_spatial_v61" if is_v61 else ("ga_spatial_v6" if is_v6 else ("ga_spatial" if is_v52 else "ga_natural"))),
        "ga_version": ("ga_spatial_v61" if is_v61 else ("ga_spatial_v6" if is_v6 else ("ga_spatial" if is_v52 else "ga_natural"))),
        "grid_shape": inferred_grid_shape,
        "n_eval_runs": n_eval_runs,
        "n_milestone_evals": total_ms_evals,
        "n_extra_runs": len(extra_docs),
        "n_train_runs": len(train_runs),
        "stage0_preflight": stage0_preflight,
        "leaderboard": leaderboard,
        "per_arm": per_arm,
        "train_runs": train_runs,
        "extra_exams": extra_docs,
        "summary_md": md_text,
    }
    json_name = (
        "v61_summary.json"
        if is_v61
        else ("v6_summary.json" if is_v6 else ("v52_summary.json" if is_v52 else "v51_summary.json"))
    )
    md_name = (
        "v61_summary.md"
        if is_v61
        else ("v6_summary.md" if is_v6 else ("v52_summary.md" if is_v52 else "v51_summary.md"))
    )
    _atomic_write_json(sum_dir / json_name, summary_doc)
    _atomic_write_text(sum_dir / md_name, md_text)
    if verbose:
        for line in md_lines:
            print(line, flush=True)
    return summary_doc


def build_v51_summary(out_dir: Path | str, *, verbose: bool = True) -> dict[str, Any]:
    """Rebuild offline V5.1 summary JSON and Markdown report from ``out_dir`` artifacts."""
    return _build_subdir_summary(out_dir, variant="v51", verbose=verbose)


def build_v52_summary(out_dir: Path | str, *, verbose: bool = True) -> dict[str, Any]:
    """Rebuild offline V5.2 summary JSON and Markdown report from ``out_dir`` artifacts."""
    return _build_subdir_summary(out_dir, variant="v52", verbose=verbose)


def build_v6_summary(out_dir: Path | str, *, verbose: bool = True) -> dict[str, Any]:
    """Rebuild offline V6 summary JSON and Markdown report from ``out_dir`` artifacts."""
    return _build_subdir_summary(out_dir, variant="v6", verbose=verbose)


def build_v61_summary(out_dir: Path | str, *, verbose: bool = True) -> dict[str, Any]:
    """Rebuild offline V6.1 summary JSON and Markdown report from ``out_dir`` artifacts."""
    return _build_subdir_summary(out_dir, variant="v61", verbose=verbose)


def _format_leaderboard_lines(summary: dict[str, Any], preset_id: str | None = None) -> list[str]:
    """Render concise human-readable leaderboard lines matching V0–V5.1 schemas."""
    schema = str(summary.get("schema", "")).lower()
    pid = normalize_preset_id(preset_id) if preset_id else (
        normalize_preset_id(str(summary["preset_id"])) if summary.get("preset_id") else None
    )
    rows = list(summary.get("leaderboard", []))

    def _fmt(x: Any, width: int = 7) -> str:
        v = _as_finite_float(x)
        return f"{v:>{width}.4f}" if v is not None else f"{'n/a':>{width}}"

    def _fmt_cnt(x: Any, width: int = 7) -> str:
        v = _as_finite_float(x)
        if v is None:
            return f"{'n/a':>{width}}"
        return f"{v:>{width}.1f}" if abs(v) >= 10.0 else f"{v:>{width}.2f}"

    is_pulse = (
        pid in ("v0", "v1", "v2")
        or "v10b" in schema
        or "v1_g4" in schema
        or "v2_g4" in schema
        or any("mix_2400" in r for r in rows)
    )
    if is_pulse:
        has_inh = any(
            (r.get("ablate_inhib") is not None or "ablate_inhib" in r.get("ablations_summary", {}))
            for r in rows
        )
        title = "=== PULSE ARM LEADERBOARD (sorted by MIX-2400) ==="
        hdr = (
            f"{'Rank':<5} {'Arm':<24} {'MIX-2400':>8} {'MIX-1200':>8} {'Switch24':>8} "
            f"{'OmitSens':>8} {'NoPlast':>8} "
            + (f"{'AblInh':>8} " if has_inh else "")
            + f"{'OmitCtx':>8} {'FrzMid':>8} {'FireDns':>7} {'Alw1':>7} {'ActiveS2M':<18}"
        )
        lines = [title, hdr, "-" * len(hdr)]
        for r in rows:
            abl = r.get("ablations_summary", {})
            os_v = r.get("omit_sens") if r.get("omit_sens") is not None else _extract_ablation_scalar(abl, "omit_sens")
            np_v = r.get("no_plast") if r.get("no_plast") is not None else _extract_ablation_scalar(abl, "no_plast")
            ai_v = r.get("ablate_inhib") if r.get("ablate_inhib") is not None else _extract_ablation_scalar(abl, "ablate_inhib")
            oc_v = r.get("omit_ctx") if r.get("omit_ctx") is not None else _extract_ablation_scalar(abl, "omit_ctx")
            fm_v = r.get("freeze_mid_plast") if r.get("freeze_mid_plast") is not None else _extract_ablation_scalar(abl, "freeze_mid_plast")
            fd_v = r.get("firing_density") if r.get("firing_density") is not None else _extract_diag_field(r, "firing_density")
            a1_v = r.get("always_1_frac") if r.get("always_1_frac") is not None else _extract_diag_field(r, "always_1_frac")
            s2m_raw = r.get("active_s2m_node_counts") if r.get("active_s2m_node_counts") is not None else _extract_diag_field(r, "active_s2m_node_counts")
            inh_col = f"{_fmt(ai_v, 8)} " if has_inh else ""
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<24} {_fmt(r.get('mix_2400'), 8)} {_fmt(r.get('mix_1200'), 8)} "
                f"{_fmt(r.get('ep_switch_2400'), 8)} {_fmt(os_v, 8)} {_fmt(np_v, 8)} {inh_col}"
                f"{_fmt(oc_v, 8)} {_fmt(fm_v, 8)} {_fmt(fd_v, 7)} {_fmt(a1_v, 7)} {_format_s2m_counts(s2m_raw):<18}"
            )
        extra = summary.get("top3_extra_exams", {})
        if extra:
            lines.append("=== TOP-3 EXTRA EXAMS ===")
            for key, ex in extra.items():
                ma4 = ex.get("mirror_a4", {})
                mb4 = ex.get("mirror_b4", {})
                ma4_acc = _as_finite_float(ma4.get("acc_2400", ma4.get("commit_acc")))
                mb4_acc = _as_finite_float(mb4.get("acc_2400", mb4.get("commit_acc")))
                snr_v = _as_finite_float(mb4.get("internal_snr"))
                lines.append(
                    f"  {key}: mirror_a4={_fmt(ma4_acc, 7).strip()} | "
                    f"mirror_b4={_fmt(mb4_acc, 7).strip()} (SNR={_fmt(snr_v, 6).strip()})"
                )
        return lines

    is_v61 = (
        pid == "v61"
        or "celltype_v61" in schema
        or str(summary.get("world_id", "")).lower() == "pond_v61"
        or str(summary.get("op_id", "")).lower() == "ga_spatial_v61"
    )
    is_v6 = (not is_v61) and (
        pid == "v6"
        or "celltype_v6" in schema
        or str(summary.get("world_id", "")).lower() == "pond_v6"
        or str(summary.get("op_id", "")).lower() == "ga_spatial_v6"
    )
    is_v52 = (not is_v6) and (not is_v61) and (
        pid == "v52"
        or "v52_g4" in schema
        or str(summary.get("world_id", "")).lower() == "pond_satiety"
        or str(summary.get("op_id", "")).lower() == "ga_spatial"
        or any(
            "in_band_frac" in r
            or "bloat_frac" in r
            or "starve_frac" in r
            or "omit_satiety" in r
            or "omit_satiety" in (r.get("ablation_deltas") or {})
            or "omit_satiety" in (r.get("ablations_summary") or {})
            for r in rows
        )
    )
    is_v51 = (not is_v52) and (
        pid == "v51"
        or "v51_g4" in schema
        or str(summary.get("world_id", "")).lower() == "pond_homeostat"
        or any(
            "omit_body" in r
            or "zero_h_mid" in r
            or "need_match_selectivity" in r
            or "omit_body" in (r.get("ablations_summary") or {})
            or "zero_h_mid" in (r.get("ablations_summary") or {})
            for r in rows
        )
    )
    is_v5 = (
        pid == "v5"
        or "v5_g4" in schema
        or any("no_rewire" in r or "omit_intero" in r or "rewire_cnt" in r for r in rows)
    )
    has_1280 = any(_as_finite_float(r.get("j_life_1280")) is not None for r in rows)
    has_2560 = any(_as_finite_float(r.get("j_life_2560")) is not None for r in rows)
    hdr_ms = (f" {'@1280':>7}" if has_1280 else "") + (f" {'@2560':>7}" if has_2560 else "")
    hdr_1280 = f" {'@1280':>7}" if has_1280 else ""

    def _abl_val(row_d: dict[str, Any], ak: str) -> Any:
        deltas = row_d.get("ablation_deltas") or {}
        if ak in deltas and deltas.get(ak) is not None:
            return deltas.get(ak)
        if row_d.get(ak) is not None:
            return row_d.get(ak)
        return _extract_ablation_scalar(row_d.get("ablations_summary", {}), ak)

    if is_v61:
        lines = [
            "=== CELLTYPE V6.1 LEADERBOARD (`pond_v61` + `ga_spatial_v61` | sorted by J_life) ===",
            (
                f"{'Rank':<5} {'Arm':<26} {'J_life':>8}{hdr_ms} {'MeanS':>7} {'InBand':>7} {'Bloat':>7} {'Starve':>7} "
                f"{'URot':>7} {'Bite':>7} {'NoPl':>7} {'FrzM':>7} {'Euc':>7} {'AblI':>7} {'ZeroG':>7} {'ZeroL':>7} "
                f"{'ZeroH':>7} {'ZeroHM':>7} {'ShufI':>7} {'OmitS':>7} {'OmitSh':>7} {'MotRt':>6} {'GlobRt':>6} {'WSDiff':>7}"
            ),
        ]
        lines.append("-" * len(lines[1]))
        for r in rows:
            c_ms = (f" {_fmt(r.get('j_life_1280'), 7)}" if has_1280 else "") + (
                f" {_fmt(r.get('j_life_2560'), 7)}" if has_2560 else ""
            )
            ws_val = r.get("world_sens_diff_mean_abs")
            if ws_val is None and isinstance(r.get("live_diagnostics"), dict):
                ws_val = r["live_diagnostics"].get("world_sens_diff_mean_abs")
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<26} {_fmt(r.get('j_life', r.get('J_life')), 8)}{c_ms} "
                f"{_fmt(r.get('mean_s'))} {_fmt(r.get('in_band_frac'))} "
                f"{_fmt(r.get('bloat_frac'))} {_fmt(r.get('starve_frac'))} "
                f"{_fmt(r.get('u_rot_sum'))} {_fmt(r.get('bite_sum'))} "
                f"{_fmt(_abl_val(r, 'no_plast'))} {_fmt(_abl_val(r, 'freeze_mid_plast'))} "
                f"{_fmt(_abl_val(r, 'euclid_topo'))} {_fmt(_abl_val(r, 'ablate_inhib'))} "
                f"{_fmt(_abl_val(r, 'zero_glob'))} {_fmt(_abl_val(r, 'zero_loc'))} "
                f"{_fmt(_abl_val(r, 'zero_hidden_regions'))} {_fmt(_abl_val(r, 'zero_h_mid'))} "
                f"{_fmt(_abl_val(r, 'shuf_intero'))} {_fmt(_abl_val(r, 'omit_satiety'))} "
                f"{_fmt(_abl_val(r, 'omit_shadow'))} "
                f"{_fmt(r.get('mot_rate', r.get('mot_fire_rate')), 6)} {_fmt(r.get('glob_rate', r.get('glob_fire_rate')), 6)} "
                f"{_fmt(ws_val, 7)}"
            )
    elif is_v6:
        lines = [
            "=== CELLTYPE V6 LEADERBOARD (`pond_v6` + `ga_spatial_v6` | sorted by J_life) ===",
            (
                f"{'Rank':<5} {'Arm':<26} {'J_life':>8}{hdr_ms} {'MeanS':>7} {'InBand':>7} {'Bloat':>7} {'Starve':>7} "
                f"{'URot':>7} {'Bite':>7} {'NoPl':>7} {'FrzM':>7} {'Euc':>7} {'AblI':>7} {'ZeroG':>7} {'ZeroL':>7} "
                f"{'ZeroH':>7} {'ZeroHM':>7} {'ShufI':>7} {'OmitS':>7} {'OmitSh':>7} {'MotRt':>6} {'GlobRt':>6}"
            ),
        ]
        lines.append("-" * len(lines[1]))
        for r in rows:
            c_ms = (f" {_fmt(r.get('j_life_1280'), 7)}" if has_1280 else "") + (
                f" {_fmt(r.get('j_life_2560'), 7)}" if has_2560 else ""
            )
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<26} {_fmt(r.get('j_life', r.get('J_life')), 8)}{c_ms} "
                f"{_fmt(r.get('mean_s'))} {_fmt(r.get('in_band_frac'))} "
                f"{_fmt(r.get('bloat_frac'))} {_fmt(r.get('starve_frac'))} "
                f"{_fmt(r.get('u_rot_sum'))} {_fmt(r.get('bite_sum'))} "
                f"{_fmt(_abl_val(r, 'no_plast'))} {_fmt(_abl_val(r, 'freeze_mid_plast'))} "
                f"{_fmt(_abl_val(r, 'euclid_topo'))} {_fmt(_abl_val(r, 'ablate_inhib'))} "
                f"{_fmt(_abl_val(r, 'zero_glob'))} {_fmt(_abl_val(r, 'zero_loc'))} "
                f"{_fmt(_abl_val(r, 'zero_hidden_regions'))} {_fmt(_abl_val(r, 'zero_h_mid'))} "
                f"{_fmt(_abl_val(r, 'shuf_intero'))} {_fmt(_abl_val(r, 'omit_satiety'))} "
                f"{_fmt(_abl_val(r, 'omit_shadow'))} "
                f"{_fmt(r.get('mot_rate', r.get('mot_fire_rate')), 6)} {_fmt(r.get('glob_rate', r.get('glob_fire_rate')), 6)}"
            )
    elif is_v52:
        lines = [
            "=== CELLTYPE V5.2 LEADERBOARD (`pond_satiety` + `ga_spatial` | sorted by J_life) ===",
            (
                f"{'Rank':<5} {'Arm':<26} {'J_life':>8}{hdr_ms} {'MeanS':>7} {'InBand':>7} {'Bloat':>7} {'Starve':>7} "
                f"{'SatSel':>7} {'Flip240':>7} {'MinEp':>7} {'OmitSat':>7} {'OmitI':>7} {'ShufI':>7} {'NoPl':>7} "
                f"{'OmitB':>7} {'ZeroG':>7} {'ZeroS':>7} {'NoRew':>7} {'ZeroH':>7} {'NucEnt':>6} {'RewCnt':>7} {'MDead':>6}"
            ),
        ]
        lines.append("-" * len(lines[1]))
        for r in rows:
            c_ms = (f" {_fmt(r.get('j_life_1280'), 7)}" if has_1280 else "") + (
                f" {_fmt(r.get('j_life_2560'), 7)}" if has_2560 else ""
            )
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<26} {_fmt(r.get('j_life', r.get('J_life')), 8)}{c_ms} "
                f"{_fmt(r.get('mean_s'))} {_fmt(r.get('in_band_frac'))} "
                f"{_fmt(r.get('bloat_frac'))} {_fmt(r.get('starve_frac'))} "
                f"{_fmt(r.get('satiety_selectivity'))} {_fmt(r.get('flip_240'))} "
                f"{_fmt(r.get('min_epoch_score', r.get('min_season_score')))} "
                f"{_fmt(_abl_val(r, 'omit_satiety'))} {_fmt(_abl_val(r, 'omit_intero'))} "
                f"{_fmt(_abl_val(r, 'shuf_intero'))} {_fmt(_abl_val(r, 'no_plast'))} "
                f"{_fmt(_abl_val(r, 'omit_body'))} {_fmt(_abl_val(r, 'zero_glob'))} "
                f"{_fmt(_abl_val(r, 'zero_semi'))} {_fmt(_abl_val(r, 'no_rewire'))} "
                f"{_fmt(_abl_val(r, 'zero_h_mid'))} "
                f"{_fmt(r.get('nuc_ent'), 6)} {_fmt_cnt(r.get('rewire_cnt'), 7)} {_fmt(r.get('mot_dead_port_frac'), 6)}"
            )
    elif is_v51:
        lines = [
            "=== CELLTYPE V5.1 LEADERBOARD (`pond_homeostat` + `ga_natural` | sorted by J_life) ===",
            (
                f"{'Rank':<5} {'Arm':<26} {'J_life':>8}{hdr_ms} {'S0':>7} {'S1':>7} {'Rev240':>7} "
                f"{'MinRes':>7} {'NeedSel':>7} {'OmitI':>7} {'ShufI':>7} {'NoPl':>7} {'OmitC':>7} "
                f"{'OmitB':>7} {'ZeroG':>7} {'ZeroS':>7} {'NoRew':>7} {'ZeroH':>7} {'NucEnt':>6} {'RewCnt':>7} {'MDead':>6}"
            ),
        ]
        lines.append("-" * len(lines[1]))
        for r in rows:
            abl = r.get("ablations_summary", {})
            c_ms = (f" {_fmt(r.get('j_life_1280'), 7)}" if has_1280 else "") + (
                f" {_fmt(r.get('j_life_2560'), 7)}" if has_2560 else ""
            )
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<26} {_fmt(r.get('j_life', r.get('J_life')), 8)}{c_ms} "
                f"{_fmt(r.get('s0_score'))} {_fmt(r.get('s1_score'))} "
                f"{_fmt(r.get('rev240_score', r.get('revisit_240')))} "
                f"{_fmt(r.get('mean_min_reserve'))} {_fmt(r.get('need_match_selectivity'))} "
                f"{_fmt(r.get('omit_intero') if r.get('omit_intero') is not None else _extract_ablation_scalar(abl, 'omit_intero'))} "
                f"{_fmt(r.get('shuf_intero') if r.get('shuf_intero') is not None else _extract_ablation_scalar(abl, 'shuf_intero'))} "
                f"{_fmt(r.get('no_plast') if r.get('no_plast') is not None else _extract_ablation_scalar(abl, 'no_plast'))} "
                f"{_fmt(r.get('omit_ctx') if r.get('omit_ctx') is not None else _extract_ablation_scalar(abl, 'omit_ctx'))} "
                f"{_fmt(r.get('omit_body') if r.get('omit_body') is not None else _extract_ablation_scalar(abl, 'omit_body'))} "
                f"{_fmt(r.get('zero_glob') if r.get('zero_glob') is not None else _extract_ablation_scalar(abl, 'zero_glob'))} "
                f"{_fmt(r.get('zero_semi') if r.get('zero_semi') is not None else _extract_ablation_scalar(abl, 'zero_semi'))} "
                f"{_fmt(r.get('no_rewire') if r.get('no_rewire') is not None else _extract_ablation_scalar(abl, 'no_rewire'))} "
                f"{_fmt(r.get('zero_h_mid') if r.get('zero_h_mid') is not None else _extract_ablation_scalar(abl, 'zero_h_mid'))} "
                f"{_fmt(r.get('nuc_ent'), 6)} {_fmt_cnt(r.get('rewire_cnt'), 7)} {_fmt(r.get('mot_dead_port_frac'), 6)}"
            )
    elif is_v5:
        lines = [
            "=== CELLTYPE V5 LEADERBOARD (412D 4-GLU | sorted by J_life) ===",
            (
                f"{'Rank':<5} {'Arm':<26} {'J_life':>8}{hdr_1280} {'S0':>7} {'S1':>7} {'S2':>7} "
                f"{'Rev240':>7} {'Fog':>7} {'OmitI':>7} {'ShufI':>7} {'NoPl':>7} {'OmitC':>7} "
                f"{'ZeroG':>7} {'ZeroS':>7} {'NoRew':>7} {'ZeroH':>7} {'Fire':>6} {'RewCnt':>7} {'ActPos':>6}"
            ),
        ]
        lines.append("-" * len(lines[1]))
        for r in rows:
            abl = r.get("ablations_summary", {})
            c1280 = f" {_fmt(r.get('j_life_1280'), 7)}" if has_1280 else ""
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<26} {_fmt(r.get('j_life', r.get('J_life')), 8)}{c1280} "
                f"{_fmt(r.get('s0_score'))} {_fmt(r.get('s1_score'))} {_fmt(r.get('s2_score'))} "
                f"{_fmt(r.get('revisit_240', r.get('rev240_score')))} {_fmt(r.get('fog_score'))} "
                f"{_fmt(r.get('omit_intero') if r.get('omit_intero') is not None else _extract_ablation_scalar(abl, 'omit_intero'))} "
                f"{_fmt(r.get('shuf_intero') if r.get('shuf_intero') is not None else _extract_ablation_scalar(abl, 'shuf_intero'))} "
                f"{_fmt(r.get('no_plast') if r.get('no_plast') is not None else _extract_ablation_scalar(abl, 'no_plast'))} "
                f"{_fmt(r.get('omit_ctx') if r.get('omit_ctx') is not None else _extract_ablation_scalar(abl, 'omit_ctx'))} "
                f"{_fmt(r.get('zero_glob') if r.get('zero_glob') is not None else _extract_ablation_scalar(abl, 'zero_glob'))} "
                f"{_fmt(r.get('zero_semi') if r.get('zero_semi') is not None else _extract_ablation_scalar(abl, 'zero_semi'))} "
                f"{_fmt(r.get('no_rewire') if r.get('no_rewire') is not None else _extract_ablation_scalar(abl, 'no_rewire'))} "
                f"{_fmt(r.get('zero_h_fog') if r.get('zero_h_fog') is not None else _extract_ablation_scalar(abl, 'zero_h_fog'))} "
                f"{_fmt(r.get('firing_density'), 6)} {_fmt_cnt(r.get('rewire_cnt'), 7)} {_fmt(r.get('active_pos_frac'), 6)}"
            )
    else:
        lines = [
            "=== POND LEADERBOARD (sorted by J_life) ===",
            (
                f"{'Rank':<5} {'Arm':<29} {'J_life':>8}{hdr_1280} {'S0':>7} {'S1':>7} {'S2':>7} "
                f"{'Rev240':>7} {'Fog':>7} {'NoPl':>7} {'ShufR':>7} {'OmitC':>7} {'ZeroH':>7} {'AblI':>7} "
                f"{'Fire':>6} {'Alw1':>6} {'MDead':>6}"
            ),
        ]
        lines.append("-" * len(lines[1]))
        for r in rows:
            abl = r.get("ablations_summary", {})
            c1280 = f" {_fmt(r.get('j_life_1280'), 7)}" if has_1280 else ""
            lines.append(
                f"#{r.get('rank', 0):<4} {r['arm']:<29} {_fmt(r.get('j_life'), 8)}{c1280} "
                f"{_fmt(r.get('s0_score'))} {_fmt(r.get('s1_score'))} {_fmt(r.get('s2_score'))} "
                f"{_fmt(r.get('revisit_240'))} {_fmt(r.get('fog_score'))} "
                f"{_fmt(r.get('no_plast') if r.get('no_plast') is not None else _extract_ablation_scalar(abl, 'no_plast'))} "
                f"{_fmt(r.get('shuf_rew') if r.get('shuf_rew') is not None else _extract_ablation_scalar(abl, 'shuf_rew'))} "
                f"{_fmt(r.get('omit_ctx') if r.get('omit_ctx') is not None else _extract_ablation_scalar(abl, 'omit_ctx'))} "
                f"{_fmt(r.get('zero_h_fog') if r.get('zero_h_fog') is not None else _extract_ablation_scalar(abl, 'zero_h_fog'))} "
                f"{_fmt(r.get('ablate_inhib') if r.get('ablate_inhib') is not None else _extract_ablation_scalar(abl, 'ablate_inhib'))} "
                f"{_fmt(r.get('firing_density'), 6)} {_fmt(r.get('always_1_frac'), 6)} {_fmt(r.get('mot_dead_port_frac'), 6)}"
            )

    extra = summary.get("top_k_extra_exams") or summary.get("extra_exams") or {}
    if extra:
        lines.append("=== TOP-K EXTRA EXAMS ===")
        for key, ex in extra.items():
            sc = ex.get("brain_scaling", ex.get("scaling", {}))
            sc_str = ", ".join(
                f"N={k}:{_fmt(v.get('j_life', v.get('J_life', v)) if isinstance(v, dict) else v, 6).strip()}"
                for k, v in sc.items()
            )
            cb = ex.get("cross_body", {})
            cb_val = _extract_metric_from_res(cb, "j_life", "J_life") if isinstance(cb, dict) else _as_finite_float(cb)
            el = ex.get("extended_life", ex.get("long_life", ex.get("life_2x", {})))
            el_val = _extract_metric_from_res(el, "j_life", "J_life") if isinstance(el, dict) else _as_finite_float(el)
            ls = ex.get("lesion_25", ex.get("lesion", {}))
            ls_val = _extract_metric_from_res(ls, "j_life", "J_life") if isinstance(ls, dict) else _as_finite_float(ls)
            lines.append(
                f"  {key}: scale=[{sc_str}] | cross_body={_fmt(cb_val, 7).strip()} | "
                f"2x_life={_fmt(el_val, 7).strip()} | lesion25={_fmt(ls_val, 7).strip()}"
            )
    return lines


# ---------------------------------------------------------------------------
# Subcommand Handlers: pack, run/train/eval/extra/summary, dashboard
# ---------------------------------------------------------------------------

def cmd_pack(args: argparse.Namespace) -> int:
    try:
        manifest = run_pack_mode(args)
    except Exception as exc:
        print(f"[PACK-FAILED] {exc}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps(_json_sanitize(manifest), indent=2, ensure_ascii=False))
    else:
        print(
            f"[PACK-OK] preset={manifest.get('preset_id')} files={manifest['n_files']} "
            f"bytes={manifest['size_bytes']} tar={manifest['bundle_tar_gz']}"
        )
    return 0


def _build_target_from_args(args: argparse.Namespace) -> ResolvedTarget:
    return resolve_target(
        preset_id=getattr(args, "preset", None),
        brain_id=getattr(args, "brain", None),
        world_id=getattr(args, "world", None),
        op_id=getattr(args, "op", None),
        body=getattr(args, "body", None),
        arms_spec=getattr(args, "arms", None),
        seeds_spec=getattr(args, "seeds", None),
        runs_dir=getattr(args, "runs_dir", None) or getattr(args, "out_dir", None),
        evo_gens=getattr(args, "evo_gens", None),
        n_pop=getattr(args, "n_pop", None),
        n_dev=getattr(args, "n_dev", None),
        n_mid=getattr(args, "n_mid", None),
        total_ticks=getattr(args, "total_ticks", None),
        era_len=getattr(args, "era_len", None),
        eval_reps=getattr(args, "eval_reps", None),
        abl_reps=getattr(args, "abl_reps", None),
        extra_reps=getattr(args, "extra_reps", None),
        long_ticks=getattr(args, "long_ticks", None),
        lesion_frac=getattr(args, "lesion_frac", None),
        scale_mids=getattr(args, "scale_mids", None),
        milestone_gens=getattr(args, "milestone_gens", None),
        eval_milestones=getattr(args, "eval_milestones", None),
        top_k_extra=getattr(args, "top_k_extra", None),
        top_k_per_body=getattr(args, "top_k_per_body", None),
    )


def _run_target_summary(
    t: ResolvedTarget,
    args: argparse.Namespace,
    *,
    verbose: bool,
    wall_sec: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run brain hook / subdir / unified summary for ``t``, returning ``(doc, is_subdir_like)``."""
    summarize_fn = getattr(t.brain_entry, "summarize_fn", None)
    if summarize_fn is not None:
        doc = _call_with_supported_kwargs(
            summarize_fn,
            target=t,
            runs_dir=t.runs_dir,
            out_dir=t.runs_dir,
            preset_id=t.preset_id,
            brain_id=t.brain_id,
            world_id=t.world_id,
            op_id=t.op_id,
            arms=t.arms,
            seeds=t.seeds,
            gpu_profile=str(getattr(args, "gpu_profile", "auto") or "auto"),
            verbose=verbose,
            wall_sec=wall_sec,
        )
        return dict(doc), True
    if _is_v52_target(t):
        return build_v52_summary(t.runs_dir, verbose=verbose), True
    if _is_v51_target(t):
        return build_v51_summary(t.runs_dir, verbose=verbose), True
    if t.preset_id == "v61" or t.brain_id == "celltype_v61" or t.world_id == "pond_v61":
        return build_v61_summary(t.runs_dir, verbose=verbose), True
    if t.preset_id == "v6" or t.brain_id == "celltype_v6" or t.world_id == "pond_v6":
        return build_v6_summary(t.runs_dir, verbose=verbose), True
    doc = build_unified_summary(
        preset_id=t.preset_id,
        runs_dir=t.runs_dir,
        arms=t.arms,
        seeds=t.seeds,
        gpu_profile=str(getattr(args, "gpu_profile", "auto") or "auto"),
        evo_gens=t.evo_gens,
        n_pop=t.n_pop,
        n_dev=t.n_dev,
        n_mid=t.n_mid,
        total_ticks=t.total_ticks,
        era_len=t.era_len,
        long_ticks=t.long_ticks,
        lesion_frac=t.lesion_frac,
        scale_mids=t.scale_mids,
        top_k_extra=t.top_k_extra,
        top_k_per_body=t.top_k_per_body,
        milestone_gens=t.milestone_gens,
        summary_filename=t.summary_filename,
        summary_schema=t.summary_schema,
        brain_id=t.brain_id,
        world_id=t.world_id,
        op_id=t.op_id,
        wall_sec=(0.0 if wall_sec is None else float(wall_sec)),
    )
    return doc, False


def cmd_summary(args: argparse.Namespace) -> int:
    try:
        t = _build_target_from_args(args)
    except (KeyError, ValueError) as exc:
        print(f"[SUMMARY-ERROR] {exc}", file=sys.stderr)
        return 1

    backup_dir = _resolve_backup_dir(getattr(args, "backup_dir", None))
    is_json = bool(getattr(args, "json", False))
    doc, is_subdir_summary = _run_target_summary(t, args, verbose=not is_json)
    _backup_artifacts_to_dir(t.runs_dir, backup_dir)
    if is_json:
        print(json.dumps(_json_sanitize(doc), indent=2, ensure_ascii=False))
    elif not is_subdir_summary:
        for line in _format_leaderboard_lines(doc, preset_id=t.preset_id):
            print(line)
    return 0


def _build_worker_subcmd(
    stage: str,
    target: ResolvedTarget,
    arm: str,
    seed: int,
    args: argparse.Namespace,
    *,
    gpus_arg: str = "0",
    workers_arg: int = 1,
) -> list[str]:
    cmd: list[str] = [sys.executable, "-uB", "-m", "experiments.evo", stage]
    if target.preset_id:
        cmd.extend(["--preset", target.preset_id])
        if getattr(args, "brain", None):
            cmd.extend(["--brain", target.brain_id])
        if getattr(args, "world", None):
            cmd.extend(["--world", target.world_id])
        if getattr(args, "op", None):
            cmd.extend(["--op", target.op_id])
    else:
        cmd.extend(["--brain", target.brain_id, "--world", target.world_id, "--op", target.op_id])
    if getattr(args, "body", None):
        cmd.extend(["--body", str(args.body)])
    cmd.extend(
        [
            "--arms", arm,
            "--seeds", str(int(seed)),
            "--runs-dir", str(Path(target.runs_dir).resolve()),
            "--evo-gens", str(int(target.evo_gens)),
            "--n-pop", str(int(target.n_pop)),
            "--n-dev", str(int(target.n_dev)),
            "--n-mid", str(int(target.n_mid)),
            "--total-ticks", str(int(target.total_ticks)),
            "--era-len", str(int(target.era_len)),
            "--eval-reps", str(int(target.eval_reps)),
            "--abl-reps", str(int(target.abl_reps)),
            "--extra-reps", str(int(target.extra_reps)),
            "--long-ticks", str(int(target.long_ticks)),
            "--lesion-frac", str(float(target.lesion_frac)),
            "--top-k-extra", str(int(target.top_k_extra)),
            "--top-k-per-body", str(int(target.top_k_per_body)),
            "--gpu-profile", str(getattr(args, "gpu_profile", "auto") or "auto"),
            "--gpus", str(gpus_arg),
            "--workers", str(int(workers_arg)),
        ]
    )
    if target.scale_mids:
        cmd.extend(["--scale-mids", ",".join(str(int(x)) for x in target.scale_mids)])
    if target.milestone_gens:
        cmd.extend(["--milestone-gens", ",".join(str(int(x)) for x in target.milestone_gens)])
    if target.eval_milestones:
        cmd.extend(["--eval-milestones", ",".join(str(int(x)) for x in target.eval_milestones)])
    chunk_raw = getattr(args, "chunk_trials", None)
    if chunk_raw is not None and int(chunk_raw) > 0:
        cmd.extend(["--chunk-trials", str(int(chunk_raw))])
    if bool(getattr(args, "force", False)):
        cmd.append("--force")
    return cmd


def _dispatch_subprocess_stage(
    stage: str,
    target: ResolvedTarget,
    stage_jobs: Sequence[tuple[str, int]],
    gpu_slots: Sequence[int],
    workers: int | None,
    args: argparse.Namespace,
    *,
    multi_gpu_single_arm: bool = False,
) -> list[dict[str, Any]]:
    repo_root = str(_resolve_repo_root(allow_extract=False))
    log_dir = Path(target.runs_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def _exec_sub(cmd: list[str], visible_gpus: str, arm: str, seed: int) -> Path:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = visible_gpus
        env["PYTHONUNBUFFERED"] = "1"
        existing_pp = env.get("PYTHONPATH", "")
        if repo_root not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        log_p = log_dir / f"{stage}_{arm}_s{int(seed)}.log"
        with log_p.open("w", encoding="utf-8") as fh:
            fh.write(
                f"[SUBPROC] stage={stage} arm={arm} seed={int(seed)} "
                f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} cmd={' '.join(cmd)}\n"
            )
            fh.flush()
            proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            try:
                tail_lines = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                tail = "\n".join(tail_lines)
            except OSError:
                tail = ""
            raise RuntimeError(
                f"{stage} subprocess failed for arm={arm} seed={seed} on gpu={visible_gpus} "
                f"(rc={proc.returncode}); log={log_p}\n{tail}"
            )
        return log_p

    if multi_gpu_single_arm and len(stage_jobs) == 1 and len(gpu_slots) > 1:
        arm, seed = stage_jobs[0]
        visible_gpus = ",".join(str(int(s)) for s in gpu_slots)
        local_gpus = ",".join(str(i) for i in range(len(gpu_slots)))
        cmd = _build_worker_subcmd(stage, target, arm, seed, args, gpus_arg=local_gpus, workers_arg=1)
        log_p = _exec_sub(cmd, visible_gpus, arm, seed)
        return [
            {
                "arm": arm,
                "seed": int(seed),
                "gpu": int(gpu_slots[0]),
                "gpus": [int(s) for s in gpu_slots],
                "status": "subproc_done",
                "log": str(log_p),
            }
        ]

    def _run_sub(arm: str, seed: int, slot: int) -> dict[str, Any]:
        cmd = _build_worker_subcmd(stage, target, arm, seed, args)
        log_p = _exec_sub(cmd, str(int(slot)), arm, seed)
        return {"arm": arm, "seed": int(seed), "gpu": int(slot), "status": "subproc_done", "log": str(log_p)}

    return _dispatch_gpu_tasks(stage_jobs, _run_sub, gpu_slots, workers=workers)


def cmd_pipeline(args: argparse.Namespace) -> int:
    sub = str(args.command)
    try:
        t = _build_target_from_args(args)
    except (KeyError, ValueError) as exc:
        print(f"[{sub.upper()}-ERROR] {exc}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    gpu_slots = resolve_gpu_slots(str(getattr(args, "gpus", "auto") or "auto"))
    workers = getattr(args, "workers", None)
    n_workers = max(1, int(workers) if workers else len(gpu_slots))
    use_subproc = len(gpu_slots) > 1 and n_workers > 1
    backup_dir = _resolve_backup_dir(getattr(args, "backup_dir", None))
    jobs = [(arm, seed) for arm in t.arms for seed in t.seeds]
    supports_multi_gpu = bool(t.brain_entry.extra.get("supports_multi_gpu_sharding"))

    def _run_stage(stage_name: str, stage_jobs: Sequence[tuple[str, int]], inproc_fn: Any) -> list[dict[str, Any]]:
        multi_gpu_single = len(stage_jobs) == 1 and len(gpu_slots) > 1 and supports_multi_gpu
        if use_subproc and (len(stage_jobs) > 1 or multi_gpu_single):
            return _dispatch_subprocess_stage(
                stage_name,
                t,
                stage_jobs,
                gpu_slots,
                workers,
                args,
                multi_gpu_single_arm=multi_gpu_single,
            )
        stage_eval_devices = [f"cuda:{int(s)}" for s in gpu_slots] if multi_gpu_single else None
        prev_has_devs = hasattr(args, "eval_devices")
        prev_devs = getattr(args, "eval_devices", None)
        if stage_eval_devices is not None:
            args.eval_devices = stage_eval_devices
        try:
            return _dispatch_gpu_tasks(
                stage_jobs,
                lambda a, s, g: inproc_fn(a, s, g, stage_eval_devices),
                gpu_slots,
                workers=workers,
            )
        finally:
            if stage_eval_devices is not None:
                if prev_has_devs:
                    args.eval_devices = prev_devs
                elif hasattr(args, "eval_devices"):
                    delattr(args, "eval_devices")

    try:
        if sub == "run" and not bool(getattr(args, "skip_preflight", False)):
            run_preflight(
                t,
                gpu_profile=str(getattr(args, "gpu_profile", "auto") or "auto"),
                runs_dir=t.runs_dir,
                validate_only=bool(getattr(args, "validate_only", False)),
                verbose=True,
            )

        if sub in ("run", "train"):
            _run_stage("train", jobs, lambda a, s, g, devs=None: _run_train_task(t, a, s, g, args, eval_devices=devs))
            _backup_artifacts_to_dir(t.runs_dir, backup_dir)

        if sub == "eval" or (sub == "run" and not bool(getattr(args, "skip_eval", False))):
            _run_stage("eval", jobs, lambda a, s, g, devs=None: _run_eval_task(t, a, s, g, args, eval_devices=devs))

        doc: dict[str, Any] = {}
        if sub in ("eval", "run", "summary"):
            doc, _ = _run_target_summary(t, args, verbose=(sub == "summary"), wall_sec=time.perf_counter() - t0)
            _backup_artifacts_to_dir(t.runs_dir, backup_dir)

        if sub == "extra" or (sub == "run" and not bool(getattr(args, "skip_extra", False))):
            extra_jobs = list(jobs)
            if sub == "run" and not _uses_subdir_eval_layout(t):
                winners = _select_top_k_extra_winners(
                    doc.get("leaderboard", []),
                    top_k_per_body=t.top_k_per_body,
                    top_k_extra=t.top_k_extra,
                    preset_id=t.preset_id,
                )
                if winners:
                    extra_jobs = [(str(w["arm"]), int(w["best_seed"])) for w in winners]
            _run_stage("extra", extra_jobs, lambda a, s, g, devs=None: _run_extra_task(t, a, s, g, args, eval_devices=devs))
            doc, _ = _run_target_summary(t, args, verbose=False, wall_sec=time.perf_counter() - t0)
            _backup_artifacts_to_dir(t.runs_dir, backup_dir)

        if sub in ("run", "eval") and not _uses_subdir_eval_layout(t):
            for line in _format_leaderboard_lines(doc, preset_id=t.preset_id):
                print(line)
    except Exception as exc:
        print(f"[{sub.upper()}-FAILED] {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    from experiments.evo.dashboard import builder as dash_builder

    root = _resolve_repo_root(allow_extract=False)
    out_path = str(getattr(args, "out", None) or (root / "data" / "celltype-graph" / "evo_dashboard.html"))
    fwd: list[str] = ["--versions", str(getattr(args, "versions", "all") or "all"), "--out", out_path]
    for er in (getattr(args, "extra_run", None) or []):
        fwd.extend(["--extra-run", str(er)])
    if getattr(args, "summary_out", None):
        fwd.extend(["--summary-out", str(args.summary_out)])
    if getattr(args, "traj_stride", None) is not None:
        fwd.extend(["--traj-stride", str(int(args.traj_stride))])
    if getattr(args, "no_frozen_fallback", False):
        fwd.append("--no-frozen-fallback")
    if getattr(args, "no_evo_runs", False):
        fwd.append("--no-evo-runs")
    rc = dash_builder.main(fwd)
    return int(rc or 0)


# ---------------------------------------------------------------------------
# Argument Parser & Main Dispatch
# ---------------------------------------------------------------------------

def _add_combo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", type=str, default=None, help="Preset id: v0, v1, v2, v3, v4, v5, v51, v52, v6, v61")
    p.add_argument("--brain", type=str, default=None, help="Registered brain id (overrides preset)")
    p.add_argument("--world", type=str, default=None, help="Registered world id (overrides preset)")
    p.add_argument("--op", type=str, default=None, help="Registered op id (overrides preset)")
    p.add_argument("--body", type=str, default=None, help="Embodied body constraint ('discrete', 'jelly', 'fish')")
    p.add_argument("--arms", type=str, default=None, help="Arm alias or comma-separated arms")


def _add_exec_args(p: argparse.ArgumentParser) -> None:
    _add_combo_args(p)
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated random seeds (default: 0)")
    p.add_argument("--runs-dir", "--out-dir", dest="runs_dir", type=str, default=None, help="Artifact output directory")
    p.add_argument("--evo-gens", type=int, default=None)
    p.add_argument("--n-pop", type=int, default=None)
    p.add_argument("--n-dev", type=int, default=None)
    p.add_argument("--n-mid", type=int, default=None)
    p.add_argument("--total-ticks", type=int, default=None)
    p.add_argument("--era-len", type=int, default=None)
    p.add_argument("--eval-reps", type=int, default=None)
    p.add_argument("--abl-reps", type=int, default=None)
    p.add_argument("--extra-reps", type=int, default=None)
    p.add_argument("--long-ticks", type=int, default=None)
    p.add_argument("--lesion-frac", type=float, default=None)
    p.add_argument("--scale-mids", type=str, default=None)
    p.add_argument("--milestone-gens", type=str, default=None)
    p.add_argument("--eval-milestones", type=str, default=None)
    p.add_argument("--top-k-extra", type=int, default=None)
    p.add_argument("--top-k-per-body", type=int, default=None)
    p.add_argument("--gpu-profile", type=str, default="auto")
    p.add_argument("--gpus", type=str, default="auto")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--chunk-trials", type=int, default=None)
    p.add_argument("--backup-dir", type=str, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-extra", action="store_true")
    p.add_argument("--json", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experiments.evo",
        description="Unified orthogonal evolution & evaluation CLI for brains x worlds x ops.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered brains, worlds, ops, and presets")
    p_list.add_argument("--kind", choices=("all", "brains", "worlds", "ops", "presets"), default="all")
    p_list.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="Check compatibility and print brain/world/op spec details")
    _add_combo_args(p_insp)
    p_insp.add_argument("--json", action="store_true")

    p_pre = sub.add_parser("preflight", help="Run NVRTC kernel / parity / throughput preflight gate")
    _add_combo_args(p_pre)
    p_pre.add_argument("--runs-dir", "--out-dir", dest="runs_dir", type=str, default=None)
    p_pre.add_argument("--gpu-profile", type=str, default="auto")
    p_pre.add_argument("--n-pop", type=int, default=None)
    p_pre.add_argument("--n-mid", type=int, default=192)
    p_pre.add_argument("--n-ticks", type=int, default=96)
    p_pre.add_argument("--validate-only", action="store_true")
    p_pre.add_argument("--quiet", action="store_true")
    p_pre.add_argument("--json", action="store_true")

    p_pack = sub.add_parser("pack", help="Build minimal secret-free & test-free tar.gz deployment bundle")
    _add_combo_args(p_pack)
    p_pack.add_argument("--out-dir", "--runs-dir", dest="out_dir", type=str, default=None)
    p_pack.add_argument("--tar-out", type=str, default=None)
    p_pack.add_argument("--seeds", type=str, default=None)
    p_pack.add_argument("--evo-gens", type=int, default=None)
    p_pack.add_argument("--eval-milestones", type=str, default=None)
    p_pack.add_argument("--n-pop", type=int, default=None)
    p_pack.add_argument("--n-dev", type=int, default=None)
    p_pack.add_argument("--n-mid", type=int, default=None)
    p_pack.add_argument("--total-ticks", type=int, default=None)
    p_pack.add_argument("--gpu-profile", type=str, default="auto")
    p_pack.add_argument("--json", action="store_true")

    for name, help_text in (
        ("run", "Execute full pipeline (preflight -> train -> eval -> extra -> summary)"),
        ("train", "Run training / evolution stage only"),
        ("eval", "Run checkpoint evaluation + ablations + summary"),
        ("extra", "Run Top-K extra generalization exams"),
        ("summary", "Rebuild offline summary JSON & leaderboard from run artifacts"),
    ):
        sp = sub.add_parser(name, help=help_text)
        _add_exec_args(sp)

    p_dash = sub.add_parser("dashboard", help="Build offline modular multi-page HTML dashboard")
    p_dash.add_argument("--versions", type=str, default="all")
    p_dash.add_argument("--extra-run", action="append", default=[])
    p_dash.add_argument("--out", type=str, default=None)
    p_dash.add_argument("--summary-out", type=str, default=None)
    p_dash.add_argument("--traj-stride", type=int, default=None)
    p_dash.add_argument("--no-frozen-fallback", action="store_true")
    p_dash.add_argument("--no-evo-runs", action="store_true")

    return parser


def _normalize_legacy_mode_argv(argv: Sequence[str]) -> list[str]:
    """Allow legacy ``--mode <subcmd> ...`` invocations to map seamlessly onto modern subcommands."""
    raw = list(argv)
    known = {"list", "inspect", "preflight", "pack", "run", "train", "eval", "extra", "summary", "dashboard"}
    if raw and raw[0] in known:
        return raw
    mode_val: str | None = None
    cleaned: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "--mode" and i + 1 < len(raw):
            mode_val = raw[i + 1]
            i += 2
            continue
        if tok.startswith("--mode="):
            mode_val = tok.split("=", 1)[1]
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    if mode_val is None:
        return raw
    mapped = {"all": "run"}.get(mode_val, mode_val)
    return [mapped, *cleaned]


def main(argv: Sequence[str] | None = None) -> int:
    norm_argv = _normalize_legacy_mode_argv(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(norm_argv)

    dispatch = {
        "list": cmd_list,
        "inspect": cmd_inspect,
        "preflight": cmd_preflight,
        "pack": cmd_pack,
        "summary": cmd_summary,
        "run": cmd_pipeline,
        "train": cmd_pipeline,
        "eval": cmd_pipeline,
        "extra": cmd_pipeline,
        "dashboard": cmd_dashboard,
    }
    handler = dispatch[str(args.command)]
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "_assert_no_secrets_in_files",
    "_atomic_torch_save",
    "_atomic_write_json",
    "_atomic_write_text",
    "_call_with_supported_kwargs",
    "_extract_ablation_scalar",
    "_extract_diag_field",
    "_extract_metric_from_res",
    "_format_leaderboard_lines",
    "_json_sanitize",
    "_pack_g4_bundle",
    "_resolve_backup_dir",
    "_resolve_repo_root",
    "_select_top_k_extra_winners",
    "ResolvedTarget",
    "arm_ckpt_path",
    "arm_extra_path",
    "arm_log_path",
    "arm_milestone_ckpt_path",
    "arm_milestone_results_path",
    "arm_results_path",
    "arm_state_path",
    "arm_traj_path",
    "build_parser",
    "build_unified_summary",
    "build_v51_summary",
    "build_v52_summary",
    "build_v6_summary",
    "build_v61_summary",
    "cmd_dashboard",
    "cmd_inspect",
    "cmd_list",
    "cmd_pack",
    "cmd_pipeline",
    "cmd_preflight",
    "cmd_summary",
    "collect_minimal_evo_files",
    "find_latest_resume_state",
    "main",
    "pack_bundle",
    "resolve_gpu_slots",
    "resolve_target",
    "run_pack_mode",
    "run_preflight",
]
