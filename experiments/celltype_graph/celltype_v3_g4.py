"""Dedicated Colab RTX PRO 6000 Blackwell (`gpu-g4`, `sm_120`, 188 SMs, 95+ GB VRAM) pack, preflight, 24-arm orchestrator & offline summary tool for Celltype Graph V3 (06-celltype-graph).

Provides:
1. `--mode pack`:
   Bundles `celltype_v3_pond.py`, `celltype_v3_model.py`, `celltype_v3_kernel.py`, `celltype_v3_g4.py`
   and the exact minimal intra-repo Python transitive closure under `experiments/`
   (including `celltype_v2_kernel.py`, `mac_ns_v9_ga.py`, etc., zero tests, zero secrets) together with
   `G4_LAUNCH_COMMANDS.md` and `manifest.json` into a clean self-contained
   `data/celltype-graph/v3_g4_pack/celltype_v3_g4_pack.tar.gz` (and writes sibling `G4_LAUNCH_COMMANDS.md`
   and `manifest.json` with exact SHA-256 beside the archive).
2. `--mode preflight`:
   Executes Stage 0 hard gates covering the full 24-arm matrix (`2 bodies x 3 act x 2 trace x 2 plast`):
   - Gate 1 (Zero-spill gate): probes ALL `N_mid in {192, 384, 768, 1152} x 2 bodies (jelly/fish) x
     3 act (bitanh/postanh/lif) x 2 trace (state/diff) x 2 plast (hand/mlp) x plastic (0/1) x
     no_abl (0/1)` (384 rollout variants) plus 4 `dev_wire_fused` (388 kernels total) and asserts
     `local_spill_bytes == 0`, `0 < num_regs <= 255`, and `active_blks_per_sm >= 1`.
   - Gate 2 (PyTorch vs CUDA parity): `verify_v3_cuda_parity` across all 24 arms.
   - Gate 3 (Core V3 invariants): `preflight_verify_v3` (150D/210D double zero-degeneracy, unified
     privilege-free motor neurons, 24-arm dark room `omit_sens == 0.0`, strict `dual_perm == 0.0`,
     inversion-twin zero-field expectation, `tax_neg005`, Dale signs, scaling).
   - Gate 4 (PondWorld 3-actuator baselines): `verify_v3_pond_baselines` confirming `still == 0.0`,
     `blind_sat == -0.040`, `edge_camper <= 0.0`, `oracle_mem >= +0.25`, `max|p| <= 1.0` across
     `bitanh`, `postanh`, and `lif` on both `jelly` and `fish`.
   - Gate 5 (`gen = 0` unified LIF survival & mobility): `measure_v3_gen0_lif_survival` confirming
     `mid_alive >= 0.40`, `mid_gold >= 0.15`, `mot_alive >= 0.30`, `gold_mob >= 0.08`.
   Writes `data/celltype-graph/v3_g4_runs/stage0_preflight.json` atomically and aborts immediately on any failure.
3. `--mode run` (full 24-arm V3 battle queue, splittable via `V3_G4_ARMS="jelly" | "fish" | "hand" | "mlp" | "all"`):
   - Runs Stage 0 preflight hard gate first.
   - Trains & evaluates every requested `(arm, seed)` (`evo_gens=1280, n_pop=192, n_dev=4, n_mid=768,
     total_ticks=7200, seed=0`) into `data/celltype-graph/v3_g4_runs/` with atomic checkpointing,
     automatic `SKIP` on completed artifacts, `_gen<G>_state.pt` resume support, per-arm logs (`_s0.log`),
     compact representative holdout-world downsampled trajectory snapshots (`_s0_traj.json`), heartbeat thread,
     and periodic `results.tar.gz` + Google Drive auto-backup.
   - Automatically picks Top-K winners per body (`jelly` Top-2 + `fish` Top-2 when running all; Top-2 when
     running a single body) and runs extended extra exams: zero-shot brain scaling `N in {384, 768, 1152}`,
     cross-body `jelly <-> fish` transfer, `2x` extended lifetime `T=14400`, and `25%` random middle-layer lesion.
   - Writes unified `celltype_v3_g4_summary.json` and prints a formatted 24-arm leaderboard.
4. `--mode summary`:
   Pure CPU offline aggregator that scans `runs_dir`, rebuilds `celltype_v3_g4_summary.json`,
   and prints the unified 24-arm leaderboard.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

CONTENT_AGI_DIR: Path = Path("/content/agi")
CONTENT_TAR_CANDIDATES: tuple[Path, ...] = (
    Path("/content/celltype_v3_g4_pack.tar.gz"),
)

V3_POND_SCRIPT: str = "experiments/celltype_graph/celltype_v3_pond.py"
V3_CORE_SCRIPT: str = "experiments/celltype_graph/celltype_v3_model.py"
V3_KERNEL_SCRIPT: str = "experiments/celltype_graph/celltype_v3_kernel.py"
V3_G4_SCRIPT: str = "experiments/celltype_graph/celltype_v3_g4.py"

V3_REQUIRED_FILES: tuple[str, ...] = (
    V3_POND_SCRIPT,
    V3_CORE_SCRIPT,
    V3_KERNEL_SCRIPT,
    V3_G4_SCRIPT,
)

V3_PACK_SEEDS: tuple[str, ...] = (
    V3_POND_SCRIPT,
    V3_CORE_SCRIPT,
    V3_KERNEL_SCRIPT,
    V3_G4_SCRIPT,
)

# 24-Arm V3 Battle Queue (2 bodies x 3 activations x 2 traces x 2 plasticity modes)
V3_JELLY_HAND_6_ARMS: tuple[str, ...] = (
    "v3_jelly_bitanh_diff_hand",
    "v3_jelly_bitanh_state_hand",
    "v3_jelly_postanh_diff_hand",
    "v3_jelly_postanh_state_hand",
    "v3_jelly_lif_diff_hand",
    "v3_jelly_lif_state_hand",
)
V3_JELLY_MLP_6_ARMS: tuple[str, ...] = (
    "v3_jelly_bitanh_diff_mlp",
    "v3_jelly_bitanh_state_mlp",
    "v3_jelly_postanh_diff_mlp",
    "v3_jelly_postanh_state_mlp",
    "v3_jelly_lif_diff_mlp",
    "v3_jelly_lif_state_mlp",
)
V3_FISH_HAND_6_ARMS: tuple[str, ...] = (
    "v3_fish_bitanh_diff_hand",
    "v3_fish_bitanh_state_hand",
    "v3_fish_postanh_diff_hand",
    "v3_fish_postanh_state_hand",
    "v3_fish_lif_diff_hand",
    "v3_fish_lif_state_hand",
)
V3_FISH_MLP_6_ARMS: tuple[str, ...] = (
    "v3_fish_bitanh_diff_mlp",
    "v3_fish_bitanh_state_mlp",
    "v3_fish_postanh_diff_mlp",
    "v3_fish_postanh_state_mlp",
    "v3_fish_lif_diff_mlp",
    "v3_fish_lif_state_mlp",
)

V3_JELLY_12_ARMS: tuple[str, ...] = V3_JELLY_HAND_6_ARMS + V3_JELLY_MLP_6_ARMS
V3_FISH_12_ARMS: tuple[str, ...] = V3_FISH_HAND_6_ARMS + V3_FISH_MLP_6_ARMS
V3_HAND_12_ARMS: tuple[str, ...] = V3_JELLY_HAND_6_ARMS + V3_FISH_HAND_6_ARMS
V3_MLP_12_ARMS: tuple[str, ...] = V3_JELLY_MLP_6_ARMS + V3_FISH_MLP_6_ARMS
V3_ALL_24_ARMS: tuple[str, ...] = V3_JELLY_12_ARMS + V3_FISH_12_ARMS
V3_ALL_ARMS: tuple[str, ...] = V3_ALL_24_ARMS

V3_BITANH_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_bitanh_" in a)
V3_POSTANH_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_postanh_" in a)
V3_LIF_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_lif_" in a)
V3_DIFF_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_diff_" in a)
V3_STATE_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_state_" in a)

V3_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V3_ALL_24_ARMS,
    "24": V3_ALL_24_ARMS,
    "jelly": V3_JELLY_12_ARMS,
    "fish": V3_FISH_12_ARMS,
    "half1": V3_JELLY_12_ARMS,
    "g4_1": V3_JELLY_12_ARMS,
    "half2": V3_FISH_12_ARMS,
    "g4_2": V3_FISH_12_ARMS,
    "hand": V3_HAND_12_ARMS,
    "mlp": V3_MLP_12_ARMS,
    "jelly_hand": V3_JELLY_HAND_6_ARMS,
    "jelly_mlp": V3_JELLY_MLP_6_ARMS,
    "fish_hand": V3_FISH_HAND_6_ARMS,
    "fish_mlp": V3_FISH_MLP_6_ARMS,
    "bitanh": V3_BITANH_ARMS,
    "postanh": V3_POSTANH_ARMS,
    "lif": V3_LIF_ARMS,
    "diff": V3_DIFF_ARMS,
    "state": V3_STATE_ARMS,
}

DEFAULT_EVO_GENS: int = 1280
DEFAULT_N_POP: int = 192
DEFAULT_N_DEV: int = 4
DEFAULT_N_MID: int = 768
DEFAULT_TOTAL_TICKS: int = 7200
DEFAULT_LONG_TICKS: int = 14400
DEFAULT_LESION_FRAC: float = 0.25
DEFAULT_SCALE_MIDS: tuple[int, ...] = (384, 768, 1152)
DEFAULT_TOP_K_PER_BODY: int = 2
DEFAULT_TRAJ_STRIDE: int = 12
DEFAULT_TRAJ_WORLDS: int = 2

BODY_MODE_PROBE_NAMES: dict[int, str] = {0: "jelly", 1: "fish"}
ACT_MODE_PROBE_NAMES: dict[int, str] = {0: "bitanh", 1: "postanh", 2: "lif"}
TRACE_MODE_PROBE_NAMES: dict[int, str] = {0: "state", 1: "diff"}
PLAST_MODE_PROBE_NAMES: dict[int, str] = {0: "hand", 1: "mlp"}

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


# ---------------------------------------------------------------------------
# Path Resolution, Safe Extraction, Atomic I/O & Contract Adapters
# ---------------------------------------------------------------------------

def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dst_dir, filter="data")
        else:
            tf.extractall(dst_dir)


def _find_content_tar() -> Path | None:
    for cand in CONTENT_TAR_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _resolve_repo_root(*, allow_extract: bool) -> Path:
    env_root = os.environ.get("AGI_REPO_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).resolve()
        if (cand / V3_G4_SCRIPT).is_file():
            return cand

    if "__file__" in globals():
        here_root = Path(__file__).resolve().parents[2]
        if (here_root / V3_G4_SCRIPT).is_file():
            return here_root
    else:
        here_root = Path.cwd().resolve()
        if (here_root / V3_G4_SCRIPT).is_file():
            return here_root

    if CONTENT_AGI_DIR.is_dir() and (CONTENT_AGI_DIR / V3_CORE_SCRIPT).is_file() and not allow_extract:
        return CONTENT_AGI_DIR

    tar_p = _find_content_tar()
    if allow_extract and tar_p is not None:
        _safe_extract_tar(tar_p, CONTENT_AGI_DIR)
        if (CONTENT_AGI_DIR / V3_CORE_SCRIPT).is_file():
            return CONTENT_AGI_DIR

    return here_root


def _sync_tar_before_g4_run() -> Path:
    here = _resolve_repo_root(allow_extract=False)
    if sys.platform != "win32":
        tar_p = _find_content_tar()
        if tar_p is not None and (here == CONTENT_AGI_DIR or not (here / V3_CORE_SCRIPT).is_file()):
            _safe_extract_tar(tar_p, CONTENT_AGI_DIR)
            return CONTENT_AGI_DIR
    return _resolve_repo_root(allow_extract=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def _atomic_torch_save(path: Path, obj: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f".{path.name}.{os.getpid()}.tmp"
    torch.save(obj, tmp_p)
    os.replace(tmp_p, path)


def _env_str(key: str, default: str) -> str:
    val = os.environ.get(key, "").strip()
    return val if val else default


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key, "").strip()
    return int(val) if val else default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key, "").strip()
    return float(val) if val else default


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "y", "on")


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` passing only keyword arguments accepted by its signature (unless `**kwargs` is present)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def parse_v3_arm_body(arm: str) -> str:
    """Return canonical body tag (`'jelly'` or `'fish'`) for a V3 arm name."""
    low = str(arm).strip().lower()
    if "_jelly_" in low or low.startswith("v3_jelly_"):
        return "jelly"
    if "_fish_" in low or low.startswith("v3_fish_"):
        return "fish"
    raise ValueError(f"Cannot infer body mode from V3 arm name {arm!r}")


def _parse_v3_arm_local(arm: str) -> dict[str, Any]:
    """Parse canonical V3 arm name `v3_{jelly,fish}_{bitanh,postanh,lif}_{diff,state}_{hand,mlp}` without importing torch."""
    low = str(arm).strip().lower()
    if low not in set(V3_ALL_24_ARMS):
        raise ValueError(f"Unknown Celltype V3 arm {arm!r}. Valid 24 arms: {list(V3_ALL_24_ARMS)}")
    _, body_s, act_s, trace_s, plast_s = low.split("_")
    body_id = 0 if body_s == "jelly" else 1
    act_id = {"bitanh": 0, "postanh": 1, "lif": 2}[act_s]
    trace_id = {"state": 0, "diff": 1}[trace_s]
    plast_id = {"hand": 0, "mlp": 1}[plast_s]
    return {
        "arm": low,
        "body": body_s,
        "body_mode": body_id,
        "act": act_s,
        "act_mode": act_id,
        "trace": trace_s,
        "trace_mode": trace_id,
        "plast": plast_s,
        "plast_mode": plast_id,
        "allowed_types": (0, 1),
    }


def _unpack_v3_arm(v3_mod: Any, arm: str) -> dict[str, Any]:
    """Normalize `v3.parse_v3_arm(arm)` (falling back to local parser) into a canonical dict."""
    base = _parse_v3_arm_local(arm)
    raw: Any = None
    if v3_mod is not None and hasattr(v3_mod, "parse_v3_arm"):
        raw = v3_mod.parse_v3_arm(arm)
    elif v3_mod is not None and hasattr(v3_mod, "V3_ARM_SPECS") and arm in v3_mod.V3_ARM_SPECS:
        raw = v3_mod.V3_ARM_SPECS[arm]

    if hasattr(raw, "body_mode") and hasattr(raw, "act_mode"):
        raw = {
            "body_mode": getattr(raw, "body_mode"),
            "act_mode": getattr(raw, "act_mode"),
            "trace_mode": getattr(raw, "trace_mode"),
            "plast_mode": getattr(raw, "plast_mode"),
        }

    if isinstance(raw, dict):
        merged = dict(base)
        merged.update(raw)
        if isinstance(merged.get("body_mode"), str):
            merged["body"] = str(merged["body_mode"]).lower()
            merged["body_mode"] = 0 if merged["body"] == "jelly" else 1
        if isinstance(merged.get("act_mode"), str):
            merged["act"] = str(merged["act_mode"]).lower()
            merged["act_mode"] = {"bitanh": 0, "postanh": 1, "lif": 2}[merged["act"]]
        if isinstance(merged.get("trace_mode"), str):
            merged["trace"] = str(merged["trace_mode"]).lower()
            merged["trace_mode"] = {"state": 0, "diff": 1}[merged["trace"]]
        if isinstance(merged.get("plast_mode"), str):
            merged["plast"] = str(merged["plast_mode"]).lower()
            merged["plast_mode"] = {"hand": 0, "mlp": 1}[merged["plast"]]
        return merged
    return base


def _get_eval_world_seeds(v3_mod: Any) -> tuple[int, ...]:
    if hasattr(v3_mod, "EVAL_WORLD_SEEDS"):
        return tuple(int(s) for s in getattr(v3_mod, "EVAL_WORLD_SEEDS"))
    return tuple(range(5201, 5221))


# ---------------------------------------------------------------------------
# Arm Queue Parsing & Artifact Naming Helpers
# ---------------------------------------------------------------------------

def parse_v3_arms_spec(raw: str) -> list[str]:
    """Parse comma-separated V3 arm names or aliases into deduplicated canonical 24-arm order."""
    tokens = [t.strip().lower() for t in str(raw).split(",") if t.strip()]
    if not tokens:
        return list(V3_ALL_24_ARMS)
    out: list[str] = []
    seen: set[str] = set()
    valid = set(V3_ALL_24_ARMS)
    for tok in tokens:
        expanded = V3_ARM_ALIASES.get(tok)
        if expanded is not None:
            for a in expanded:
                if a not in seen:
                    seen.add(a)
                    out.append(a)
        elif tok in valid:
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
        else:
            raise ValueError(
                f"Unknown Celltype V3 arm {tok!r}. Valid 24 arms: {list(V3_ALL_24_ARMS)}; "
                f"aliases: {sorted(V3_ARM_ALIASES.keys())}"
            )
    return out


def parse_int_csv(raw: str, default: tuple[int, ...] = (0,)) -> list[int]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    return vals if vals else list(default)


def arm_ckpt_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return runs_dir / f"{arm}_s{seed}.pt"


def arm_state_path(runs_dir: Path, arm: str, seed: int, evo_gens: int) -> Path:
    return runs_dir / f"{arm}_s{seed}_gen{evo_gens}_state.pt"


def arm_results_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return runs_dir / f"{arm}_s{seed}_results.json"


def arm_traj_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return runs_dir / f"{arm}_s{seed}_traj.json"


def arm_log_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return runs_dir / f"{arm}_s{seed}.log"


def arm_extra_path(runs_dir: Path, arm: str, seed: int) -> Path:
    return runs_dir / f"{arm}_s{seed}_extra_exams.json"


def find_latest_resume_state(runs_dir: Path, arm: str, seed: int, evo_gens: int) -> Path | None:
    """Locate exact `_gen<G>_state.pt` or latest existing `_gen*_state.pt` for atomic resume."""
    exact = arm_state_path(runs_dir, arm, seed, evo_gens)
    if exact.is_file() and exact.stat().st_size > 0:
        return exact
    pat = re.compile(rf"^{re.escape(arm)}_s{seed}_gen(\d+)_state\.pt$")
    best_gen = -1
    best_path: Path | None = None
    if runs_dir.is_dir():
        for fp in runs_dir.glob(f"{arm}_s{seed}_gen*_state.pt"):
            if not fp.is_file() or fp.stat().st_size <= 0:
                continue
            m = pat.match(fp.name)
            g_num = int(m.group(1)) if m else 0
            if g_num >= best_gen:
                best_gen = g_num
                best_path = fp
    return best_path


def _is_valid_ckpt(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        import torch

        ck = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(ck, dict) and ("genome" in ck)
    except Exception:
        return False


def _is_valid_results_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and (
            ("j_life" in data)
            or ("J_life" in data)
            or ("eval" in data)
            or ("eval_7200" in data)
            or ("summary" in data)
            or ("ablations" in data)
        )
    except Exception:
        return False


def _is_valid_traj_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and (
            ("data" in data and isinstance(data["data"], dict) and len(data["data"]) > 0)
            or ("traj" in data and isinstance(data["traj"], dict) and len(data["traj"]) > 0)
            or ("frames" in data)
            or ("worlds" in data)
        )
    except Exception:
        return False


def _is_valid_extra_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (
            isinstance(data, dict)
            and (("brain_scaling" in data) or ("scaling" in data))
            and ("cross_body" in data)
            and (("extended_life" in data) or ("long_life" in data) or ("life_2x" in data))
            and (("lesion_25" in data) or ("lesion" in data))
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Minimal Self-Contained G4 Bundle Packer (`--mode pack`)
# ---------------------------------------------------------------------------

def _collect_minimal_v3_files(repo_root: Path) -> list[str]:
    """Compute exact minimal intra-repo Python transitive closure under `experiments/` starting from V3 modules."""
    missing_req = [
        p
        for p in V3_REQUIRED_FILES
        if not (repo_root / p).is_file() or (repo_root / p).stat().st_size == 0
    ]
    if missing_req:
        raise FileNotFoundError(
            f"Cannot pack Celltype V3 bundle; missing or empty required files: {missing_req}"
        )

    def _allowed_rel(rel: str) -> bool:
        rel_n = rel.replace("\\", "/")
        if not rel_n.startswith("experiments/") or not rel_n.endswith(".py"):
            return False
        parts = PurePosixPath(rel_n).parts
        if "tests" in parts or "__pycache__" in parts:
            return False
        fname = parts[-1]
        if fname.startswith("test_") or fname.endswith("_test.py"):
            return False
        return (repo_root / rel_n).is_file()

    def _queue_pkg_inits(rel: str, queue: list[str], seen: set[str]) -> None:
        parts = PurePosixPath(rel).parts[:-1]
        for i in range(1, len(parts) + 1):
            init_rel = "/".join(parts[:i]) + "/__init__.py"
            if _allowed_rel(init_rel) and init_rel not in seen:
                queue.append(init_rel)

    seen: set[str] = set()
    queue: list[str] = [p for p in V3_PACK_SEEDS if _allowed_rel(p)]
    for seed_rel in list(queue):
        _queue_pkg_inits(seed_rel, queue, seen)

    while queue:
        rel = queue.pop(0)
        if rel in seen or not _allowed_rel(rel):
            continue
        seen.add(rel)
        _queue_pkg_inits(rel, queue, seen)
        src_text = (repo_root / rel).read_text(encoding="utf-8-sig")
        tree = ast.parse(src_text, filename=rel)
        pkg_parts = list(PurePosixPath(rel).parts[:-1])
        for node in ast.walk(tree):
            cands: list[str] = []
            if isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    cut = max(0, len(pkg_parts) - (node.level - 1))
                    base_parts = pkg_parts[:cut]
                    if node.module:
                        base_parts = base_parts + node.module.split(".")
                elif node.module:
                    base_parts = node.module.split(".")
                else:
                    continue
                base = "/".join(base_parts)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    cands.append(f"{base}/{alias.name}.py")
                    cands.append(f"{base}/{alias.name}/__init__.py")
                cands.append(f"{base}.py")
                cands.append(f"{base}/__init__.py")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    base = alias.name.replace(".", "/")
                    cands.append(f"{base}.py")
                    cands.append(f"{base}/__init__.py")
            for cand in cands:
                if _allowed_rel(cand) and cand not in seen:
                    queue.append(cand)

    return sorted(seen)


def _assert_no_secrets_in_files(repo_root: Path, rel_files: list[str]) -> None:
    for rel in rel_files:
        text = (repo_root / rel).read_text(encoding="utf-8-sig")
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                raise ValueError(f"Secret-like pattern matched in {rel}; aborting pack!")


def _render_g4_launch_guide(*, tar_out: Path, n_files: int, n_bytes: int | None, sha256_hex: str | None) -> str:
    tar_name = tar_out.name
    size_line = (
        f"- **体积 / SHA-256**：`{n_bytes:,} B` / `{sha256_hex}`\n"
        if (n_bytes is not None and sha256_hex is not None)
        else "- **体积 / SHA-256**：见同目录 `manifest.json`\n"
    )
    return f"""# Celltype Graph V3 (`150D hand / 210D mlp`, `PondWorld` 24 臂) Colab G4 (RTX PRO 6000 Blackwell, `sm_120`) 一键启动说明

- **压缩包路径**：`{tar_out}`
- **包含文件数**：`{n_files}` 个最小自包含 `.py` 模块 + `G4_LAUNCH_COMMANDS.md` + `manifest.json`（零测试/零密钥）
{size_line}
---

## 1. 单卡 G4 满血 24 臂一键启动（上传 `{tar_name}` 到 `/content/` 后直接运行）

```bash
mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
cd /content/agi
python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode run
```

或在 Colab Notebook Cell 中直接运行：

```python
!mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
%cd /content/agi
!python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode run
```

---

## 2. 双卡 G4 `12 + 12` 并行切分（推荐：按机身拆分 `jelly` / `fish`！）

**G4 #1（12 支全向水母 `jelly` 臂，`V3_G4_ARMS="jelly"` 或 `"half1"`）：**
```bash
mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
cd /content/agi
V3_G4_ARMS="jelly" python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode run
```

**G4 #2（12 支第一视角差速游鱼 `fish` 臂，`V3_G4_ARMS="fish"` 或 `"half2"`）：**
```bash
mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
cd /content/agi
V3_G4_ARMS="fish" python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode run
```

> 全部快捷别名均可用：`all` / `24`（全部 24 臂）、`jelly` / `half1` / `g4_1`（12 支水母臂）、`fish` / `half2` / `g4_2`（12 支游鱼臂）、`hand`（12 支 `150D` 解析律臂）、`mlp`（12 支 `210D` 共享基底 + 2 类残差臂）、`jelly_hand` / `jelly_mlp` / `fish_hand` / `fish_mlp`、`bitanh` / `postanh` / `lif`、`diff` / `state`。

---

## 3. 默认满血环境变量（均可按需覆盖）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `V3_G4_ARMS` | 全部 24 臂 | `v3_{{jelly,fish}}_{{bitanh,postanh,lif}}_{{diff,state}}_{{hand,mlp}}` 或上述别名 |
| `V3_G4_EVO_GENS` | `{DEFAULT_EVO_GENS}` | 进化代数（每臂自动保存 `_gen{DEFAULT_EVO_GENS}_state.pt` / `_gen<G>_state.pt` 断点续跑） |
| `V3_G4_N_POP` | `{DEFAULT_N_POP}` | 种群大小（4-Island `meta4i_v3`, `d_idx=None`, `BLX-0.30` + 整块保护） |
| `V3_G4_N_DEV` | `{DEFAULT_N_DEV}` | 每代开发世界数（严格对半极性配平 `2+2`） |
| `V3_G4_N_MID` | `{DEFAULT_N_MID}` | 中层神经元规模（`N_tis = N_mid + 4`，全脑零 `j >= N_mid` 特权） |
| `V3_G4_TOTAL_TICKS` | `{DEFAULT_TOTAL_TICKS}` | 全寿命真拍数（`3 x 2,400` 宏观季，$D_b \\equiv 1$） |
| `V3_G4_LONG_TICKS` | `{DEFAULT_LONG_TICKS}` | Top-K 扩展加试 `2x` 延寿真拍数 |
| `V3_G4_LESION_FRAC` | `{DEFAULT_LESION_FRAC}` | Top-K 扩展加试随机中层永久失活比例 |
| `V3_G4_SEEDS` | `0` | 逗号分隔训练种子，例如 `0` 或 `0,1` |
| `V3_G4_GPU_PROFILE` | `auto` | `auto / sm89 / sm120` |
| `V3_G4_TOP_K_PER_BODY` | `{DEFAULT_TOP_K_PER_BODY}` | 每个机身自动挑选 Top-K 冠军（全 24 臂即 `jelly` Top-2 + `fish` Top-2 = Top-4） |
| `V3_G4_SCALE_MIDS` | `384,768,1152` | Top-K 零样本扩脑规模清单 |
| `V3_G4_TRAJ_STRIDE` | `{DEFAULT_TRAJ_STRIDE}` | 轨迹快照降采样步长（每臂仅存代表性留出世界紧凑 JSON） |
| `V3_G4_BACKUP_DIR` | `auto` | 挂载 Google Drive 时自动原子备份至 `/content/drive/MyDrive/agi_celltype_v3_runs` |

---

## 4. 仅跑 Stage 0 硬门禁预检 / 断点续跑 / 离线重算 24 臂主榜

- 仅跑 Stage 0 预检（全 `388` 核 `0 B` spill + 24 臂 CUDA/PyTorch 等价 + 核心不变量 + 三类执行器参考刻度 + `gen=0` LIF 健康度）：
  ```bash
  python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode preflight
  ```
- 断线重连后原地续跑（自动跳过已完成的 `<arm>_s<seed>.pt` / `<arm>_s<seed>_results.json`，未完成臂自动从 `_gen*_state.pt` 续训）：
  ```bash
  python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode run
  ```
- 合并双卡结果后离线重算统一 24 臂主榜（纯 CPU，不启动训练）：
  ```bash
  python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode summary
  ```

---

## 5. 产出文件清单（默认落盘于 `/content/agi/data/celltype-graph/v3_g4_runs`）

- 每臂：`<arm>_s<seed>.pt`、`<arm>_s<seed>_gen{DEFAULT_EVO_GENS}_state.pt`、`<arm>_s<seed>_results.json`、`<arm>_s<seed>_traj.json`、`<arm>_s<seed>.log`
- Top-K 扩展加试：`<arm>_s<seed>_extra_exams.json`（含 `N in {{384, 768, 1152}}` 扩脑、`jelly <-> fish` 跨机身、`T=14400` 2x 延寿与 `25%` 随机中层损伤）
- 统一总账：`celltype_v3_g4_summary.json`、`stage0_preflight.json`、`/content/celltype_v3_g4_results.tar.gz`、`/content/celltype_v3_g4_status.json`
"""


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def _pack_g4_bundle(repo_root: Path, tar_out: Path) -> dict[str, Any]:
    all_rel = _collect_minimal_v3_files(repo_root)
    _assert_no_secrets_in_files(repo_root, all_rel)

    created_at = time.strftime("%Y-%m-%d %H:%M:%S")
    tar_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_out.parent / f".{tar_out.name}.{os.getpid()}.tmp"

    inner_guide = _render_g4_launch_guide(
        tar_out=tar_out,
        n_files=len(all_rel),
        n_bytes=None,
        sha256_hex=None,
    )
    inner_manifest = {
        "schema": "celltype_v3_g4_pack_manifest_v1",
        "default_evo_gens": int(DEFAULT_EVO_GENS),
        "default_total_ticks": int(DEFAULT_TOTAL_TICKS),
        "arms": list(V3_ALL_24_ARMS),
        "n_files": len(all_rel),
        "files": all_rel,
        "included_meta": ["G4_LAUNCH_COMMANDS.md", "manifest.json"],
        "created_at": created_at,
    }

    with tarfile.open(tmp_tar, "w:gz") as tf:
        for rel in all_rel:
            src = repo_root / rel
            if src.is_file():
                tf.add(src, arcname=rel)
        _add_bytes_to_tar(tf, "G4_LAUNCH_COMMANDS.md", inner_guide.encode("utf-8"))
        _add_bytes_to_tar(
            tf,
            "manifest.json",
            json.dumps(inner_manifest, indent=2, ensure_ascii=False).encode("utf-8"),
        )
    os.replace(tmp_tar, tar_out)

    h = hashlib.sha256()
    with tar_out.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    n_bytes = int(tar_out.stat().st_size)

    guide_path = tar_out.parent / "G4_LAUNCH_COMMANDS.md"
    guide_text = _render_g4_launch_guide(
        tar_out=tar_out,
        n_files=len(all_rel),
        n_bytes=n_bytes,
        sha256_hex=sha,
    )
    _atomic_write_text(guide_path, guide_text)

    manifest_path = tar_out.parent / "manifest.json"
    manifest = {
        "schema": "celltype_v3_g4_pack_manifest_v1",
        "default_evo_gens": int(DEFAULT_EVO_GENS),
        "default_total_ticks": int(DEFAULT_TOTAL_TICKS),
        "tar_path": str(tar_out),
        "launch_guide": str(guide_path),
        "manifest_path": str(manifest_path),
        "arms": list(V3_ALL_24_ARMS),
        "n_files": len(all_rel),
        "size_bytes": n_bytes,
        "sha256": sha,
        "files": all_rel,
        "included_meta": ["G4_LAUNCH_COMMANDS.md", "manifest.json"],
        "created_at": created_at,
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Artifacts Tar, Backup, Logging & Subprocess Runner
# ---------------------------------------------------------------------------

def _pack_results_tar(runs_dir: Path, master_log: Path, summary_json: Path, results_tar: Path) -> None:
    results_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = results_tar.parent / f".{results_tar.name}.{os.getpid()}.tmp"
    added: set[str] = set()
    with tarfile.open(tmp_p, "w:gz") as tf:
        for pat in ("*.pt", "*.json", "*.log"):
            for fp in sorted(runs_dir.glob(pat)):
                if fp.name.startswith("."):
                    continue
                try:
                    if fp.is_file() and fp.name not in added:
                        tf.add(fp, arcname=fp.name)
                        added.add(fp.name)
                except FileNotFoundError:
                    continue
        logs_dir = runs_dir / "logs"
        if logs_dir.is_dir():
            for fp in sorted(logs_dir.glob("*.log")):
                arc = f"logs/{fp.name}"
                try:
                    if fp.is_file() and arc not in added:
                        tf.add(fp, arcname=arc)
                        added.add(arc)
                except FileNotFoundError:
                    continue
        for extra_p in (master_log, summary_json):
            try:
                if extra_p.is_file() and extra_p.name not in added:
                    tf.add(extra_p, arcname=extra_p.name)
                    added.add(extra_p.name)
            except FileNotFoundError:
                continue
    os.replace(tmp_p, results_tar)


def _resolve_backup_dir(backup_arg: str) -> Path | None:
    raw = str(backup_arg).strip()
    if not raw or raw.lower() in ("none", "off", "false", "0"):
        return None
    if raw.lower() == "auto":
        if sys.platform != "win32":
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.is_dir():
                return drive_root / "agi_celltype_v3_runs"
        return None
    return Path(raw)


def _backup_artifacts_to_dir(
    runs_dir: Path,
    master_log: Path,
    results_tar: Path,
    status_json: Path,
    summary_json: Path,
    backup_dir: Path | None,
) -> None:
    if backup_dir is None:
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        files_to_copy: list[Path] = []
        for pat in ("*.pt", "*.json", "*.log"):
            for fp in sorted(runs_dir.glob(pat)):
                if not fp.name.startswith("."):
                    files_to_copy.append(fp)
        for p in (master_log, results_tar, status_json, summary_json):
            if p.is_file():
                files_to_copy.append(p)
        seen_names: set[str] = set()
        for src in files_to_copy:
            if not src.is_file() or src.name in seen_names:
                continue
            seen_names.add(src.name)
            dst = backup_dir / src.name
            tmp = backup_dir / f".{src.name}.{os.getpid()}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
    except OSError:
        pass


def _log(msg: str, log_fp: Any, lock: threading.Lock) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with lock:
        print(line, flush=True)
        log_fp.write(line + "\n")
        log_fp.flush()


def _run_cmd_logged(
    *,
    label: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    job_log_path: Path | None,
    master_log_fp: Any,
    lock: threading.Lock,
    stream_to_stdout: bool,
    hb_state: dict[str, Any],
) -> None:
    _log(f"START {label}: {' '.join(cmd)}", master_log_fp, lock)
    t0 = time.perf_counter()
    if job_log_path is not None:
        job_log_path.parent.mkdir(parents=True, exist_ok=True)
    jfp = job_log_path.open("a", encoding="utf-8") if job_log_path is not None else None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            hb_state["last_io_t"] = time.perf_counter()
            if jfp is not None:
                jfp.write(line)
                jfp.flush()
            with lock:
                if (
                    stream_to_stdout
                    or ("gen=" in line)
                    or ("J_life" in line)
                    or ("j_life" in line)
                    or ("fog=" in line)
                    or ("firing_density" in line)
                    or ("always_1" in line)
                    or ("mot_dead" in line)
                    or ("Saved " in line)
                    or ("PASS" in line)
                    or ("FAIL" in line)
                    or ("STAGE0" in line)
                    or ("===" in line)
                ):
                    sys.stdout.write(line)
                    sys.stdout.flush()
                master_log_fp.write(line)
                master_log_fp.flush()
        rc = proc.wait()
    finally:
        if jfp is not None:
            jfp.close()
    dt = time.perf_counter() - t0
    _log(f"END {label}: rc={rc} elapsed={dt:.1f}s", master_log_fp, lock)
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")


# ---------------------------------------------------------------------------
# Compact Downsampled Trajectory Snapshot Serialization
# ---------------------------------------------------------------------------

def _round_nested(obj: Any, ndigits: int = 4) -> Any:
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().tolist()
    if isinstance(obj, float):
        return round(obj, ndigits) if math.isfinite(obj) else None
    if isinstance(obj, (int, bool, str)) or obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        return [_round_nested(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _round_nested(v, ndigits) for k, v in obj.items()}
    return obj


def _compact_traj_snapshot(
    raw_traj: dict[str, Any],
    *,
    arm: str,
    seed: int,
    world_seeds: list[int],
    polarities: list[float],
    stride: int,
    total_ticks: int,
    ndigits: int = 4,
) -> dict[str, Any]:
    """Serialize representative holdout-world trajectory snapshot compactly without bloating disk size."""
    keep_keys = ("x", "y", "th", "cx", "cy", "E", "v_fog", "u_season", "m_log", "r")
    packed: dict[str, Any] = {}
    n_worlds = len(world_seeds)
    for k in keep_keys:
        if k not in raw_traj or raw_traj[k] is None:
            continue
        val = raw_traj[k]
        if hasattr(val, "detach"):
            val = val.detach().cpu()
            if val.ndim >= 1 and int(val.shape[0]) > n_worlds:
                val = val[:n_worlds]
            val = val.tolist()
        elif isinstance(val, list) and len(val) > n_worlds:
            val = val[:n_worlds]
        packed[k] = _round_nested(val, ndigits=ndigits)
    n_frames = 0
    if "x" in packed and isinstance(packed["x"], list) and packed["x"]:
        first_w = packed["x"][0]
        n_frames = len(first_w) if isinstance(first_w, list) else len(packed["x"])
    return {
        "schema": "celltype_v3_traj_snapshot_v1",
        "arm": arm,
        "train_seed": int(seed),
        "body": parse_v3_arm_body(arm),
        "world_seeds": [int(s) for s in world_seeds],
        "polarities": [float(p) for p in polarities],
        "total_ticks": int(total_ticks),
        "stride": int(stride),
        "n_frames": int(n_frames),
        "data": packed,
    }


def _capture_arm_traj_snapshot(
    *,
    v3_mod: Any,
    pond_mod: Any,
    genome: Any,
    arm: str,
    seed: int,
    eval_seeds: tuple[int, ...],
    n_mid: int,
    total_ticks: int,
    traj_stride: int,
    traj_worlds: int,
    chunk_trials: int | None,
    device: Any,
) -> dict[str, Any]:
    """Run a lightweight rollout on representative holdout worlds (1+1 polarities) to capture compact trajectory."""
    import torch

    spec = _unpack_v3_arm(v3_mod, arm)
    n_w = max(1, min(int(traj_worlds), len(eval_seeds)))
    w_seeds = [int(s) for s in eval_seeds[:n_w]]
    pols = [1.0 if (i % 2 == 0) else -1.0 for i in range(n_w)]
    stride = max(1, int(traj_stride))

    pond_b = _call_with_supported_kwargs(
        pond_mod.build_v3_pond_batch,
        w_seeds,
        body_mode=int(spec["body_mode"]),
        total_ticks=int(total_ticks),
        polarities=pols,
        device=device,
    )
    g_1d = genome.to(device=device, dtype=torch.float32).reshape(-1)
    g_bat = g_1d[None, :].expand(n_w, int(g_1d.numel())).contiguous()
    b_seeds = [91_000 + i for i in range(n_w)]
    dev_b = _call_with_supported_kwargs(
        v3_mod.develop_v3_batch,
        g_bat,
        birth_seeds=b_seeds,
        n_mid=int(n_mid),
        act_mode=spec["act_mode"],
        plast_mode=spec["plast_mode"],
        allowed_types=spec["allowed_types"],
        device=device,
    )
    rollout_fn = getattr(v3_mod, "run_v3_rollout", None) or getattr(v3_mod, "rollout_v3_pytorch", None)
    assert rollout_fn is not None, "celltype_v3_model missing run_v3_rollout / rollout_v3_pytorch"
    out = _call_with_supported_kwargs(
        rollout_fn,
        dev_b,
        pond_b,
        body_mode=int(spec["body_mode"]),
        act_mode=int(spec["act_mode"]),
        trace_mode=int(spec["trace_mode"]),
        plast_mode=int(spec["plast_mode"]),
        plastic=True,
        total_ticks=int(total_ticks),
        chunk_trials=chunk_trials,
        return_traj_stride=stride,
        backend="auto",
    )
    raw_traj = out.get("traj", {}) if isinstance(out, dict) else {}
    return _compact_traj_snapshot(
        raw_traj if isinstance(raw_traj, dict) else {},
        arm=arm,
        seed=seed,
        world_seeds=w_seeds,
        polarities=pols,
        stride=stride,
        total_ticks=int(total_ticks),
    )


# ---------------------------------------------------------------------------
# Metric Extraction, Per-Body Top-K Selection & Unified Summary Helpers
# ---------------------------------------------------------------------------

def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, dict) and "mean" in val:
        val = val["mean"]
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return float(val)
    return None


def _extract_primary_score(res: dict[str, Any]) -> float:
    """Extract canonical `j_life` scalar from an arm results dict."""
    for k_direct in ("j_life", "J_life", "j_life_mean"):
        v = _as_finite_float(res.get(k_direct))
        if v is not None:
            return v
    for blk_name in ("eval_7200", "eval", "summary", "metrics", "eval_full"):
        blk = res.get(blk_name)
        if isinstance(blk, dict):
            if "summary" in blk and isinstance(blk["summary"], dict):
                blk = blk["summary"]
            for mk in ("j_life", "J_life", "mean_r", "score"):
                v = _as_finite_float(blk.get(mk))
                if v is not None:
                    return v
    return float("-inf")


def _extract_metric_from_res(res: dict[str, Any], *metric_names: str) -> float | None:
    for m in metric_names:
        v = _as_finite_float(res.get(m))
        if v is not None:
            return v
    for blk_name in ("eval_7200", "eval", "summary", "metrics", "eco", "eco_diag", "live_diag", "diagnostics"):
        blk = res.get(blk_name)
        if not isinstance(blk, dict):
            continue
        if "summary" in blk and isinstance(blk["summary"], dict):
            sub = blk["summary"]
            for m in metric_names:
                v = _as_finite_float(sub.get(m))
                if v is not None:
                    return v
        for m in metric_names:
            v = _as_finite_float(blk.get(m))
            if v is not None:
                return v
    return None


def _extract_diag_field(rep_data: dict[str, Any], field: str, default: Any = None) -> Any:
    if field in rep_data and rep_data[field] is not None:
        return rep_data[field]
    containers = (
        "diagnostics",
        "live_stats",
        "live_diag",
        "dev_live_diag",
        "eco_diag",
        "anatomy",
        "eval_7200",
        "eval",
        "summary",
    )
    for cname in containers:
        blk = rep_data.get(cname)
        if isinstance(blk, dict):
            if field in blk and blk[field] is not None:
                return blk[field]
            for sub_name in ("live", "live_stats", "dev", "eco", "graph", "dynamics", "summary"):
                sub = blk.get(sub_name)
                if isinstance(sub, dict) and field in sub and sub[field] is not None:
                    return sub[field]
    return default


def _extract_ablation_scalar(abl: dict[str, Any], name: str) -> float | None:
    blk = abl.get(name)
    if isinstance(blk, dict):
        for k in ("j_life", "J_life", "score", "mean", "val"):
            v = _as_finite_float(blk.get(k))
            if v is not None:
                return v
        return None
    return _as_finite_float(blk)


def _select_top_k_extra_winners(
    leaderboard: list[dict[str, Any]],
    *,
    top_k_per_body: int = DEFAULT_TOP_K_PER_BODY,
) -> list[dict[str, Any]]:
    """Select Top-K winners per present body (`jelly` Top-K + `fish` Top-K; Top-K when single-body)."""
    k = max(0, int(top_k_per_body))
    if k == 0:
        return []
    by_body: dict[str, list[dict[str, Any]]] = {"jelly": [], "fish": []}
    for row in leaderboard:
        if row.get("best_seed") is None or row.get("j_life") is None:
            continue
        body = str(row.get("body") or parse_v3_arm_body(str(row["arm"])))
        if body not in by_body:
            by_body[body] = []
        by_body[body].append(row)

    selected: list[dict[str, Any]] = []
    for body in ("jelly", "fish"):
        rows = sorted(
            by_body.get(body, []),
            key=lambda r: float(r["j_life"]) if r.get("j_life") is not None else -1e9,
            reverse=True,
        )
        selected.extend(rows[:k])
    return selected


def _build_unified_summary(
    *,
    runs_dir: Path,
    arms: list[str],
    seeds: list[int],
    gpu_banner: str,
    gpu_profile: str,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    n_mid: int,
    total_ticks: int,
    long_ticks: int,
    lesion_frac: float,
    scale_mids: list[int],
    top_k_per_body: int,
    wall_sec: float,
) -> dict[str, Any]:
    preflight_p = runs_dir / "stage0_preflight.json"
    preflight_data = (
        json.loads(preflight_p.read_text(encoding="utf-8"))
        if preflight_p.is_file()
        else {"status": "unknown"}
    )

    per_arm: dict[str, Any] = {}
    leaderboard: list[dict[str, Any]] = []
    top_k_extra_exams: dict[str, Any] = {}

    for arm in arms:
        spec = _parse_v3_arm_local(arm)
        seed_entries: dict[str, Any] = {}
        jl_vals: list[float] = []
        s0_vals: list[float] = []
        s1_vals: list[float] = []
        s2_vals: list[float] = []
        rev_vals: list[float] = []
        fog_vals: list[float] = []
        clr_vals: list[float] = []
        best_seed: int | None = None
        best_jl = float("-inf")

        for s in seeds:
            rp = arm_results_path(runs_dir, arm, s)
            if not rp.is_file():
                continue
            rdata = json.loads(rp.read_text(encoding="utf-8"))
            jl = _extract_primary_score(rdata)
            s0 = _extract_metric_from_res(rdata, "s0_score", "S0")
            s1 = _extract_metric_from_res(rdata, "s1_score", "S1")
            s2 = _extract_metric_from_res(rdata, "s2_score", "S2")
            rev = _extract_metric_from_res(rdata, "revisit_240", "rev240")
            fog = _extract_metric_from_res(rdata, "fog_score", "fog")
            clr = _extract_metric_from_res(rdata, "clear_score", "clear")
            if math.isfinite(jl):
                jl_vals.append(jl)
                if jl > best_jl:
                    best_jl = jl
                    best_seed = s
            if s0 is not None:
                s0_vals.append(s0)
            if s1 is not None:
                s1_vals.append(s1)
            if s2 is not None:
                s2_vals.append(s2)
            if rev is not None:
                rev_vals.append(rev)
            if fog is not None:
                fog_vals.append(fog)
            if clr is not None:
                clr_vals.append(clr)

            seed_entries[str(s)] = rdata
            ep = arm_extra_path(runs_dir, arm, s)
            if ep.is_file():
                top_k_extra_exams[f"{arm}_s{s}"] = json.loads(ep.read_text(encoding="utf-8"))

        if not seed_entries:
            continue

        def _mean_or_none(vals: list[float]) -> float | None:
            return round(sum(vals) / len(vals), 5) if vals else None

        mean_jl = _mean_or_none(jl_vals)
        mean_s0 = _mean_or_none(s0_vals)
        mean_s1 = _mean_or_none(s1_vals)
        mean_s2 = _mean_or_none(s2_vals)
        mean_rev = _mean_or_none(rev_vals)
        mean_fog = _mean_or_none(fog_vals)
        mean_clr = _mean_or_none(clr_vals)
        rep_data = seed_entries[str(best_seed if best_seed is not None else seeds[0])]
        abl = rep_data.get("ablations") or rep_data.get("ablations_7200") or {}

        firing_density = _extract_diag_field(rep_data, "firing_density")
        always_1_frac = _extract_diag_field(rep_data, "always_1_frac")
        mot_dead = _extract_diag_field(rep_data, "mot_dead_port_frac")
        mot_types = _extract_diag_field(rep_data, "mot_types")
        active_s2m = _extract_diag_field(rep_data, "active_s2m_node_counts")

        per_arm[arm] = {
            "body": spec["body"],
            "act": spec["act"],
            "trace": spec["trace"],
            "plast": spec["plast"],
            "best_seed": best_seed,
            "j_life_mean": mean_jl,
            "s0_mean": mean_s0,
            "s1_mean": mean_s1,
            "s2_mean": mean_s2,
            "revisit_240_mean": mean_rev,
            "fog_mean": mean_fog,
            "clear_mean": mean_clr,
            "per_seed": seed_entries,
        }
        leaderboard.append(
            {
                "arm": arm,
                "body": spec["body"],
                "act": spec["act"],
                "trace": spec["trace"],
                "plast": spec["plast"],
                "best_seed": best_seed,
                "j_life": mean_jl,
                "s0_score": mean_s0,
                "s1_score": mean_s1,
                "s2_score": mean_s2,
                "revisit_240": mean_rev,
                "fog_score": mean_fog,
                "clear_score": mean_clr,
                "no_plast": _extract_ablation_scalar(abl, "no_plast"),
                "shuf_rew": _extract_ablation_scalar(abl, "shuf_rew"),
                "omit_sens": _extract_ablation_scalar(abl, "omit_sens"),
                "omit_ctx": _extract_ablation_scalar(abl, "omit_ctx"),
                "no_fog": _extract_ablation_scalar(abl, "no_fog"),
                "zero_h_fog": _extract_ablation_scalar(abl, "zero_h_fog"),
                "freeze_mid_plast": _extract_ablation_scalar(abl, "freeze_mid_plast"),
                "euclid_topo": _extract_ablation_scalar(abl, "euclid_topo"),
                "ablate_inhib": _extract_ablation_scalar(abl, "ablate_inhib"),
                "tax_neg005": _extract_ablation_scalar(abl, "tax_neg005"),
                "firing_density": _as_finite_float(firing_density),
                "always_1_frac": _as_finite_float(always_1_frac),
                "mot_dead_port_frac": _as_finite_float(mot_dead),
                "mot_types": mot_types,
                "active_s2m_node_counts": active_s2m,
                "ablations_summary": {
                    k: (
                        {
                            kk: vv
                            for kk, vv in v.items()
                            if kk in ("j_life", "delta", "p_exact", "p_holm", "fog_score", "revisit_240")
                        }
                        if isinstance(v, dict)
                        else v
                    )
                    for k, v in abl.items()
                },
            }
        )

    leaderboard.sort(
        key=lambda row: (
            row["j_life"] if row["j_life"] is not None else -1e9,
            row["s2_score"] if row["s2_score"] is not None else -1e9,
        ),
        reverse=True,
    )
    for rank_i, row in enumerate(leaderboard, start=1):
        row["rank"] = rank_i

    leaderboard_by_body: dict[str, list[dict[str, Any]]] = {"jelly": [], "fish": []}
    for body in ("jelly", "fish"):
        sub = [dict(r) for r in leaderboard if r.get("body") == body]
        for brank, r in enumerate(sub, start=1):
            r["body_rank"] = brank
        leaderboard_by_body[body] = sub

    return {
        "schema": "celltype_v3_g4_summary_v1",
        "config": {
            "gpu": gpu_banner,
            "gpu_profile": gpu_profile,
            "arms": arms,
            "seeds": seeds,
            "evo_gens": int(evo_gens),
            "n_pop": int(n_pop),
            "n_dev": int(n_dev),
            "n_mid": int(n_mid),
            "total_ticks": int(total_ticks),
            "long_ticks": int(long_ticks),
            "lesion_frac": float(lesion_frac),
            "scale_mids": list(scale_mids),
            "top_k_per_body": int(top_k_per_body),
            "total_wall_sec": round(float(wall_sec), 2),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "stage0_preflight": preflight_data,
        "leaderboard": leaderboard,
        "leaderboard_by_body": leaderboard_by_body,
        "top_k_extra_exams": top_k_extra_exams,
        "per_arm": per_arm,
    }


def _format_leaderboard_lines(summary: dict[str, Any]) -> list[str]:
    lines = [
        "=== CELLTYPE V3 G4 24-ARM LEADERBOARD (sorted by J_life) ===",
        (
            f"{'Rank':<5} {'Arm':<29} {'J_life':>8} {'S0':>7} {'S1':>7} {'S2':>7} {'Rev240':>7} "
            f"{'Fog':>7} {'NoPl':>7} {'OmitC':>7} {'ZeroH':>7} {'FrzM':>7} {'AblI':>7} "
            f"{'Fire':>6} {'Alw1':>6} {'MDead':>6}"
        ),
        "-" * 149,
    ]

    def _fmt(x: Any, width: int = 7) -> str:
        v = _as_finite_float(x)
        return f"{v:>{width}.4f}" if v is not None else f"{'n/a':>{width}}"

    for row in summary.get("leaderboard", []):
        abl = row.get("ablations_summary", {})
        no_pl = row.get("no_plast") if row.get("no_plast") is not None else _extract_ablation_scalar(abl, "no_plast")
        o_ctx = row.get("omit_ctx") if row.get("omit_ctx") is not None else _extract_ablation_scalar(abl, "omit_ctx")
        zh_fog = row.get("zero_h_fog") if row.get("zero_h_fog") is not None else _extract_ablation_scalar(abl, "zero_h_fog")
        frz_m = (
            row.get("freeze_mid_plast")
            if row.get("freeze_mid_plast") is not None
            else _extract_ablation_scalar(abl, "freeze_mid_plast")
        )
        abl_i = (
            row.get("ablate_inhib")
            if row.get("ablate_inhib") is not None
            else _extract_ablation_scalar(abl, "ablate_inhib")
        )
        lines.append(
            f"#{row.get('rank', 0):<4} {row['arm']:<29} {_fmt(row.get('j_life'), 8)} "
            f"{_fmt(row.get('s0_score'))} {_fmt(row.get('s1_score'))} {_fmt(row.get('s2_score'))} "
            f"{_fmt(row.get('revisit_240'))} {_fmt(row.get('fog_score'))} "
            f"{_fmt(no_pl)} {_fmt(o_ctx)} {_fmt(zh_fog)} {_fmt(frz_m)} {_fmt(abl_i)} "
            f"{_fmt(row.get('firing_density'), 6)} {_fmt(row.get('always_1_frac'), 6)} "
            f"{_fmt(row.get('mot_dead_port_frac'), 6)}"
        )

    extra = summary.get("top_k_extra_exams", {})
    if extra:
        lines.append("=== TOP-K EXTRA EXAMS (N={384,768,1152} / cross-body / 2x life / 25% lesion) ===")
        for key, ex in extra.items():
            sc = ex.get("brain_scaling", ex.get("scaling", {}))
            sc_str = ", ".join(
                f"N={k}:{_fmt(v.get('j_life', v) if isinstance(v, dict) else v, 6).strip()}"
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
# Fallback Extended Extra Exams (alongside `v3.run_v3_extra_exams`)
# ---------------------------------------------------------------------------

def _run_extra_exams_fallback(
    *,
    genome: Any,
    arm: str,
    seed: int,
    gpu_profile: str,
    total_ticks: int,
    long_ticks: int,
    lesion_frac: float,
    n_mid: int,
    eval_reps: int,
    chunk_trials: int | None,
    scale_mids: list[int],
    device: Any,
) -> dict[str, Any]:
    import torch
    from experiments.celltype_graph import celltype_v3_model as v3
    from experiments.celltype_graph import celltype_v3_pond as pond

    spec = _unpack_v3_arm(v3, arm)
    body_id = int(spec["body_mode"])
    other_body_id = 1 - body_id
    other_body_name = BODY_MODE_PROBE_NAMES[other_body_id]
    eval_seeds = _get_eval_world_seeds(v3)
    pols = pond.balanced_polarities(len(eval_seeds))
    t0 = time.perf_counter()

    def _eval_once(
        *,
        eval_body_mode: int,
        eval_n_mid: int,
        eval_ticks: int,
        eval_lesion_frac: float = 0.0,
        reps: int = 2,
    ) -> dict[str, Any]:
        pb_unit = _call_with_supported_kwargs(
            pond.build_v3_pond_batch,
            list(eval_seeds),
            body_mode=int(eval_body_mode),
            total_ticks=int(eval_ticks),
            polarities=pols,
            device=device,
        )
        pb = pond.repeat_pond_batch(pb_unit, int(reps))
        n_tot = len(eval_seeds) * int(reps)
        g_1d = genome.to(device=device, dtype=torch.float32).reshape(-1)
        g_bat = g_1d[None, :].expand(n_tot, int(g_1d.numel())).contiguous()
        b_seeds = [92_000 + i for i in range(n_tot)]
        dev_b = _call_with_supported_kwargs(
            v3.develop_v3_batch,
            g_bat,
            birth_seeds=b_seeds,
            n_mid=int(eval_n_mid),
            act_mode=spec["act_mode"],
            plast_mode=spec["plast_mode"],
            allowed_types=spec["allowed_types"],
            device=device,
        )
        lesion_mask = None
        if eval_lesion_frac > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(777_000 + int(seed) * 97 + int(eval_n_mid))
            n_lesion = max(1, int(round(float(eval_lesion_frac) * int(eval_n_mid))))
            lm = torch.zeros((n_tot, int(eval_n_mid)), dtype=torch.bool)
            for bi in range(n_tot):
                perm = torch.randperm(int(eval_n_mid), generator=gen)[:n_lesion]
                lm[bi, perm] = True
            lesion_mask = lm.to(device=device)

        rollout_fn = getattr(v3, "run_v3_rollout", None) or getattr(v3, "rollout_v3_pytorch", None)
        out = _call_with_supported_kwargs(
            rollout_fn,
            dev_b,
            pb,
            body_mode=int(eval_body_mode),
            act_mode=int(spec["act_mode"]),
            trace_mode=int(spec["trace_mode"]),
            plast_mode=int(spec["plast_mode"]),
            plastic=True,
            lesion_mask=lesion_mask,
            total_ticks=int(eval_ticks),
            chunk_trials=chunk_trials,
            return_live_stats=True,
            gpu_profile=gpu_profile,
            backend="auto",
        )
        summary_out: dict[str, Any] = {}
        for mk in (
            "j_life",
            "s0_score",
            "s1_score",
            "s2_score",
            "revisit_240",
            "fog_score",
            "clear_score",
            "eff_mean",
            "wall_frac",
            "patches_depleted",
            "mean_speed",
            "max_abs_p",
            "mot_sat_frac",
        ):
            if mk in out and hasattr(out[mk], "mean"):
                summary_out[mk] = round(float(out[mk].float().mean().item()), 5)
        if isinstance(out.get("live_stats"), dict):
            summary_out["live_stats"] = {
                k: round(float(v.float().mean().item()), 5)
                for k, v in out["live_stats"].items()
                if hasattr(v, "mean")
            }
        return summary_out

    # 1) Brain scaling N in {384, 768, 1152}
    scale_res: dict[str, Any] = {}
    base_768: float | None = None
    for nm in scale_mids:
        e_nm = _eval_once(eval_body_mode=body_id, eval_n_mid=int(nm), eval_ticks=int(total_ticks), reps=int(eval_reps))
        e_nm["n_mid"] = int(nm)
        if int(nm) == 768:
            base_768 = e_nm.get("j_life")
        scale_res[str(int(nm))] = e_nm
    if base_768 is not None:
        for blk in scale_res.values():
            if blk.get("j_life") is not None:
                blk["delta_vs_768"] = round(float(blk["j_life"]) - float(base_768), 5)

    # 2) Zero-shot cross-body transfer jelly <-> fish
    cross_res = _eval_once(
        eval_body_mode=other_body_id,
        eval_n_mid=int(n_mid),
        eval_ticks=int(total_ticks),
        reps=int(eval_reps),
    )
    cross_res["source_body"] = spec["body"]
    cross_res["target_body"] = other_body_name

    # 3) 2x extended lifetime T = 14400
    long_res = _eval_once(
        eval_body_mode=body_id,
        eval_n_mid=int(n_mid),
        eval_ticks=int(long_ticks),
        reps=min(2, int(eval_reps)),
    )
    long_res["total_ticks"] = int(long_ticks)

    # 4) 25% random middle-layer lesion
    lesion_res = _eval_once(
        eval_body_mode=body_id,
        eval_n_mid=int(n_mid),
        eval_ticks=int(total_ticks),
        eval_lesion_frac=float(lesion_frac),
        reps=int(eval_reps),
    )
    lesion_res["lesion_frac"] = float(lesion_frac)

    return {
        "arm": arm,
        "train_seed": int(seed),
        "body": spec["body"],
        "act": spec["act"],
        "trace": spec["trace"],
        "plast": spec["plast"],
        "brain_scaling": scale_res,
        "cross_body": cross_res,
        "extended_life": long_res,
        "lesion_25": lesion_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Worker Subprocess Entrypoints (Stage 0 Preflight, Train, Eval, Extra Exams)
# ---------------------------------------------------------------------------

def _run_stage0_preflight_worker(
    *,
    gpu_profile: str,
    scale_mids: list[int],
    out_json: Path,
) -> dict[str, Any]:
    """Run all 5 Stage 0 hard gates for Celltype Graph V3 and abort immediately on any violation."""
    import torch
    from experiments.celltype_graph import celltype_v3_kernel as k3
    from experiments.celltype_graph import celltype_v3_model as v3
    from experiments.celltype_graph import celltype_v3_pond as pond

    assert torch.cuda.is_available(), "Stage 0 preflight requires a CUDA GPU"
    device = torch.device("cuda")
    if hasattr(v3, "enforce_pure_fp32"):
        v3.enforce_pure_fp32()
    props = torch.cuda.get_device_properties(0)
    t0 = time.perf_counter()

    print(
        f"[STAGE0 V3] GPU={props.name} sm_{props.major}{props.minor} "
        f"SMs={props.multi_processor_count} VRAM={props.total_memory / (1024**3):.1f}GB "
        f"profile={gpu_profile}",
        flush=True,
    )

    report: dict[str, Any] = {
        "status": "running",
        "schema": "celltype_v3_stage0_preflight_v1",
        "gpu": f"{props.name} (sm_{props.major}{props.minor})",
        "sm": f"sm_{props.major}{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": round(float(props.total_memory) / (1024.0**3), 2),
        "gpu_profile": gpu_profile,
        "gates": {},
    }

    body_ids = (
        int(getattr(pond, "V3_BODY_JELLY", 0)),
        int(getattr(pond, "V3_BODY_FISH", 1)),
    )
    act_ids = (
        int(getattr(v3, "V3_ACT_BITANH", 0)),
        int(getattr(v3, "V3_ACT_POSTANH", 1)),
        int(getattr(v3, "V3_ACT_LIF", 2)),
    )
    tr_ids = (
        int(getattr(v3, "V3_TRACE_STATE", 0)),
        int(getattr(v3, "V3_TRACE_DIFF", 1)),
    )
    pl_ids = (
        int(getattr(v3, "V3_PLAST_HAND", 0)),
        int(getattr(v3, "V3_PLAST_MLP", 1)),
    )

    # Gate 1: Exhaustive 388-kernel zero-spill probe:
    #   N in {192, 384, 768, 1152} x 2 bodies x 3 act x 2 trace x 2 plast x pl (0/1) x no_abl (0/1) = 384
    #   + 4 dev_wire_fused = 388 kernels total, all strictly 0 B local spill.
    probe_mids: list[int] = sorted({192, *(int(x) for x in scale_mids)})
    probe_specs: list[tuple[int, int, int, int, int, bool, bool]] = [
        (int(nm), int(bm), int(am), int(tm), int(pm), bool(pl), bool(no_abl))
        for nm in probe_mids
        for bm in body_ids
        for am in act_ids
        for tm in tr_ids
        for pm in pl_ids
        for pl in (True, False)
        for no_abl in (False, True)
    ]

    kernel_attrs: dict[str, Any] = {}
    max_regs = 0
    max_smem = 0
    for nm, bm, am, tm, pm, pl, no_abl in probe_specs:
        attrs = _call_with_supported_kwargs(
            k3.probe_v3_kernel_attrs,
            n_mid=int(nm),
            body_mode=int(bm),
            act_mode=int(am),
            trace_mode=int(tm),
            plast_mode=int(pm),
            plastic=bool(pl),
            no_abl=bool(no_abl),
            gpu_profile=gpu_profile,
            device=device,
        )
        spill = int(attrs.get("local_spill_bytes", -1))
        regs = int(attrs.get("num_regs", -1))
        smem = int(attrs.get("shared_bytes", attrs.get("shared_size_bytes", attrs.get("dyn_smem_bytes", -1))))
        occ = int(attrs.get("active_blks_per_sm", 0))
        bm_name = BODY_MODE_PROBE_NAMES.get(bm, str(bm))
        am_name = ACT_MODE_PROBE_NAMES.get(am, str(am))
        tm_name = TRACE_MODE_PROBE_NAMES.get(tm, str(tm))
        pm_name = PLAST_MODE_PROBE_NAMES.get(pm, str(pm))
        key = f"n{nm}_{bm_name}_{am_name}_{tm_name}_{pm_name}_pl{int(pl)}_noabl{int(no_abl)}"
        kernel_attrs[key] = {
            "n_mid": nm,
            "body_mode": bm_name,
            "act_mode": am_name,
            "trace_mode": tm_name,
            "plast_mode": pm_name,
            "plastic": pl,
            "no_abl": no_abl,
            "num_regs": regs,
            "shared_bytes": smem,
            "local_spill_bytes": spill,
            "active_blks_per_sm": occ,
        }
        max_regs = max(max_regs, regs)
        max_smem = max(max_smem, smem)
        assert spill == 0, f"Stage 0 FAIL: non-zero local spill ({spill} B) for {key}!"
        assert 0 < regs <= 255, f"Stage 0 FAIL: invalid reg count ({regs}) for {key}!"
        assert occ >= 1, f"Stage 0 FAIL: zero active blocks/SM for {key}!"

    dw_fn = getattr(k3, "get_v2_dev_wire_attrs", None) or getattr(k3, "probe_v3_dev_wire_attrs", None)
    if dw_fn is None:
        from experiments.celltype_graph import celltype_v2_kernel as k2

        dw_fn = getattr(k2, "get_v2_dev_wire_attrs", None)
    assert dw_fn is not None, "Stage 0 FAIL: missing get_v2_dev_wire_attrs"
    for nm in probe_mids:
        dw_attrs = _call_with_supported_kwargs(dw_fn, n_mid=int(nm), device=device)
        dw_spill = int(dw_attrs.get("local_spill_bytes", -1))
        dw_regs = int(dw_attrs.get("num_regs", -1))
        dw_occ = int(
            dw_attrs.get(
                "active_blks_per_sm",
                dw_attrs.get(f"active_blks_per_sm_n{int(nm)}", dw_attrs.get("active_blks_per_sm_n768", 0)),
            )
        )
        dw_smem = int(
            dw_attrs.get(
                "dyn_smem_bytes",
                dw_attrs.get("ref_n768_dyn_smem_bytes", dw_attrs.get("shared_bytes", -1)),
            )
        )
        dw_key = f"dev_wire_fused_n{int(nm)}"
        kernel_attrs[dw_key] = {
            "n_mid": int(nm),
            "num_regs": dw_regs,
            "shared_bytes": dw_smem,
            "local_spill_bytes": dw_spill,
            "active_blks_per_sm": dw_occ,
        }
        assert dw_spill == 0, f"Stage 0 FAIL: non-zero local spill ({dw_spill} B) for {dw_key}!"
        assert 0 < dw_regs <= 255, f"Stage 0 FAIL: invalid reg count ({dw_regs}) for {dw_key}!"
        assert dw_occ >= 1, f"Stage 0 FAIL: zero active blocks/SM for {dw_key}!"

    n_probed = len(kernel_attrs)
    assert n_probed == len(probe_specs) + len(probe_mids), f"Unexpected probed count {n_probed}"
    print(
        f"[STAGE0 V3] zero-spill gate PASS: {n_probed}/{n_probed} kernels "
        f"(rollout={len(probe_specs)} across jelly+fish x 3act x 2trace x 2plast + dev_wire={len(probe_mids)}), "
        f"all spill=0B, max_regs={max_regs}, max_smem={max_smem}B",
        flush=True,
    )
    report["gates"]["cuda_zero_spill"] = {
        "pass": True,
        "n_probed": n_probed,
        "n_rollout": len(probe_specs),
        "n_dev_wire": len(probe_mids),
        "max_regs": max_regs,
        "max_smem_bytes": max_smem,
        "kernels": kernel_attrs,
    }

    # Gate 2: Full 24-arm PyTorch vs On-Chip CUDA parity
    parity_fn = getattr(v3, "verify_v3_cuda_parity", None) or getattr(k3, "verify_v3_cuda_parity", None)
    assert parity_fn is not None, "Stage 0 FAIL: missing verify_v3_cuda_parity"
    parity_res = _call_with_supported_kwargs(
        parity_fn,
        gpu_profile=gpu_profile,
        verbose=True,
        device=device,
    )
    if isinstance(parity_res, dict):
        if "passed" in parity_res:
            assert bool(parity_res["passed"]), f"Stage 0 FAIL: verify_v3_cuda_parity failed: {parity_res}"
        if "ok" in parity_res:
            assert bool(parity_res["ok"]), f"Stage 0 FAIL: verify_v3_cuda_parity failed: {parity_res}"
        for k_err in ("max_pos_diff", "max_rew_diff", "max_W_diff", "max_w_diff", "max_diff"):
            if k_err in parity_res and parity_res[k_err] is not None:
                assert float(parity_res[k_err]) < 2e-5, f"Stage 0 FAIL: CUDA parity {k_err}={parity_res[k_err]}"
        if "chunk_state_diff" in parity_res and parity_res["chunk_state_diff"] is not None:
            assert float(parity_res["chunk_state_diff"]) == 0.0, (
                f"Stage 0 FAIL: CUDA chunk_state_diff={parity_res['chunk_state_diff']}"
            )
        report["gates"]["pytorch_cuda_parity"] = {"pass": True, **parity_res}
    else:
        assert bool(parity_res), f"Stage 0 FAIL: verify_v3_cuda_parity returned {parity_res!r}"
        report["gates"]["pytorch_cuda_parity"] = {"pass": True, "result": parity_res}

    # Gate 3: Core V3 invariants (`preflight_verify_v3`)
    pf_fn = getattr(v3, "preflight_verify_v3", None) or getattr(v3, "run_v3_preflight", None)
    assert pf_fn is not None, "Stage 0 FAIL: celltype_v3_model missing preflight_verify_v3"
    core_pf = _call_with_supported_kwargs(
        pf_fn,
        device=device,
        gpu_profile=gpu_profile,
        scale_mids=tuple(int(x) for x in scale_mids),
        check_cuda_parity=False,  # already verified exhaustively in Gate 2
        check_pond_baselines=False,  # verified explicitly in Gate 4
        check_lif_gen0_survival=False,  # verified explicitly in Gate 5
    )
    if isinstance(core_pf, dict):
        if "passed" in core_pf:
            assert bool(core_pf["passed"]), f"Stage 0 FAIL: preflight_verify_v3 failed: {core_pf}"
        if "ok" in core_pf:
            assert bool(core_pf["ok"]), f"Stage 0 FAIL: preflight_verify_v3 failed: {core_pf}"
    report["gates"]["core_invariants"] = core_pf

    # Gate 4: PondWorld 3-actuator reference baselines & anti-cheat (`verify_v3_pond_baselines`)
    base_fn = getattr(pond, "verify_v3_pond_baselines", None)
    assert base_fn is not None, "Stage 0 FAIL: celltype_v3_pond missing verify_v3_pond_baselines"
    pond_base = _call_with_supported_kwargs(base_fn, device="cpu")
    if isinstance(pond_base, dict):
        if "passed" in pond_base:
            assert bool(pond_base["passed"]), f"Stage 0 FAIL: verify_v3_pond_baselines failed: {pond_base}"
        if "ok" in pond_base:
            assert bool(pond_base["ok"]), f"Stage 0 FAIL: verify_v3_pond_baselines failed: {pond_base}"
    print(f"[STAGE0 V3] PondWorld 3-actuator baselines PASS", flush=True)
    report["gates"]["pond_baselines"] = {"pass": True, **(pond_base if isinstance(pond_base, dict) else {"result": pond_base})}

    # Gate 5: Unified gen=0 LIF survival & mobility health gate
    lif_fn = getattr(v3, "measure_v3_gen0_lif_survival", None)
    assert lif_fn is not None, "Stage 0 FAIL: celltype_v3_model missing measure_v3_gen0_lif_survival"
    lif_surv = _call_with_supported_kwargs(
        lif_fn,
        n_pop=192,
        n_mid=768,
        gpu_profile=gpu_profile,
        device=device,
        backend="auto",
    )
    assert isinstance(lif_surv, dict), "Stage 0 FAIL: missing gen=0 LIF survival measurement!"

    def _pick_metric(d: dict[str, Any], *keys: str) -> float:
        for k in keys:
            if k in d and d[k] is not None:
                return float(d[k])
        raise KeyError(f"None of {keys} found in gen0_lif_survival keys={sorted(d.keys())}")

    mid_alive = _pick_metric(lif_surv, "mid_alive", "mid_alive_frac")
    mid_gold = _pick_metric(lif_surv, "mid_gold", "mid_gold_frac", "mid_goldilocks_frac")
    mot_alive = _pick_metric(lif_surv, "mot_alive", "mot_alive_frac")
    gold_mob = _pick_metric(lif_surv, "gold_mob", "gold_mob_frac", "goldilocks_mobile_frac")

    print(
        f"[STAGE0 V3] gen=0 LIF survival gate: mid_alive={mid_alive:.3f} mid_gold={mid_gold:.3f} "
        f"mot_alive={mot_alive:.3f} gold_mob={gold_mob:.3f}",
        flush=True,
    )
    assert mid_alive >= 0.40, f"Stage 0 FAIL: gen=0 LIF mid_alive={mid_alive:.3f} < 0.40!"
    assert mid_gold >= 0.15, f"Stage 0 FAIL: gen=0 LIF mid_gold={mid_gold:.3f} < 0.15!"
    assert mot_alive >= 0.30, f"Stage 0 FAIL: gen=0 LIF mot_alive={mot_alive:.3f} < 0.30!"
    assert gold_mob >= 0.08, f"Stage 0 FAIL: gen=0 LIF gold_mob={gold_mob:.3f} < 0.08!"
    report["gates"]["gen0_lif_survival"] = {"pass": True, **lif_surv}

    report["status"] = "passed"
    report["wall_sec"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(out_json, report)
    print(f"[STAGE0 V3] ALL 5 HARD GATES PASSED in {report['wall_sec']:.1f}s -> {out_json}", flush=True)
    return report


def _run_train_one_worker(
    *,
    arm: str,
    seed: int,
    gpu_profile: str,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    n_mid: int,
    total_ticks: int,
    chunk_trials: int,
    log_every: int,
    runs_dir: Path,
    force: bool,
) -> None:
    import torch
    from experiments.celltype_graph import celltype_v3_model as v3

    assert torch.cuda.is_available(), "Training requires CUDA GPU"
    device = torch.device("cuda")
    if hasattr(v3, "enforce_pure_fp32"):
        v3.enforce_pure_fp32()
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = arm_ckpt_path(runs_dir, arm, seed)
    state_p = arm_state_path(runs_dir, arm, seed, evo_gens)

    if not force and _is_valid_ckpt(ckpt_p):
        print(f"[SKIP] Existing completed checkpoint {ckpt_p}", flush=True)
        return

    if not force:
        existing_state = find_latest_resume_state(runs_dir, arm, seed, evo_gens)
        if existing_state is not None:
            if existing_state != state_p and not state_p.is_file():
                shutil.copy2(existing_state, state_p)
            print(f"[RESUME] Resuming {arm}_s{seed} from {state_p}", flush=True)

    train_fn = getattr(v3, "train_v3_arm", None) or getattr(v3, "evolve_v3_arm", None)
    assert train_fn is not None, "celltype_v3_model missing train_v3_arm / evolve_v3_arm"

    g_champ, tlog = _call_with_supported_kwargs(
        train_fn,
        arm=arm,
        train_seed=int(seed),
        evo_gens=int(evo_gens),
        n_pop=int(n_pop),
        n_dev=int(n_dev),
        n_mid=int(n_mid),
        total_ticks=int(total_ticks),
        chunk_trials=(int(chunk_trials) if int(chunk_trials) > 0 else None),
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
        state_out=state_p,
        resume=(not force),
        log_every=int(log_every),
    )
    spec = _unpack_v3_arm(v3, arm)
    payload = {
        "arm": arm,
        "body": spec["body"],
        "act": spec["act"],
        "trace": spec["trace"],
        "plast": spec["plast"],
        "train_seed": int(seed),
        "evo_gens": int(evo_gens),
        "n_pop": int(n_pop),
        "n_dev": int(n_dev),
        "n_mid": int(n_mid),
        "total_ticks": int(total_ticks),
        "genome": g_champ.detach().cpu() if hasattr(g_champ, "detach") else g_champ,
        "tlog": tlog,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _atomic_torch_save(ckpt_p, payload)
    print(f"Saved {arm}_s{seed} checkpoint to {ckpt_p}", flush=True)


def _run_eval_one_worker(
    *,
    arm: str,
    seed: int,
    gpu_profile: str,
    n_mid: int,
    total_ticks: int,
    eval_reps: int,
    abl_reps: int,
    chunk_trials: int,
    traj_stride: int,
    traj_worlds: int,
    runs_dir: Path,
    force: bool,
) -> None:
    import torch
    from experiments.celltype_graph import celltype_v3_model as v3
    from experiments.celltype_graph import celltype_v3_pond as pond

    assert torch.cuda.is_available(), "Evaluation requires CUDA GPU"
    device = torch.device("cuda")
    if hasattr(v3, "enforce_pure_fp32"):
        v3.enforce_pure_fp32()
    ckpt_p = arm_ckpt_path(runs_dir, arm, seed)
    res_p = arm_results_path(runs_dir, arm, seed)
    traj_p = arm_traj_path(runs_dir, arm, seed)

    if not force and _is_valid_results_json(res_p) and _is_valid_traj_json(traj_p):
        print(f"[SKIP] Existing completed results {res_p} & traj {traj_p}", flush=True)
        return
    assert ckpt_p.is_file(), f"Missing checkpoint for evaluation: {ckpt_p}"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    genome = ck["genome"].to(dtype=torch.float32)

    eval_seeds = _get_eval_world_seeds(v3)
    eff_chunk = int(chunk_trials) if int(chunk_trials) > 0 else None

    if force or not _is_valid_results_json(res_p):
        eval_fn = getattr(v3, "evaluate_v3_full", None) or getattr(v3, "evaluate_v3_arm", None)
        assert eval_fn is not None, "celltype_v3_model missing evaluate_v3_full / evaluate_v3_arm"
        res = _call_with_supported_kwargs(
            eval_fn,
            genome=genome,
            arm=arm,
            eval_seeds=list(eval_seeds),
            eval_reps=int(eval_reps),
            abl_reps=int(abl_reps),
            n_mid=int(n_mid),
            total_ticks=int(total_ticks),
            seed_tag=int(seed),
            chunk_trials=eff_chunk,
            traj_stride=int(traj_stride),
            traj_worlds=int(traj_worlds),
            gpu_profile=gpu_profile,
            backend="auto",
            device=device,
        )
        spec = _unpack_v3_arm(v3, arm)
        res = dict(res)
        res["arm"] = arm
        res.setdefault("body", spec["body"])
        res.setdefault("act", spec["act"])
        res.setdefault("trace", spec["trace"])
        res.setdefault("plast", spec["plast"])
        res["train_seed"] = int(seed)
        res["ckpt_path"] = str(ckpt_p)
        res["traj_path"] = str(traj_p)
        res["train_log"] = ck.get("tlog", {})

        # Extract embedded trajectory snapshot if present so `_results.json` stays compact
        embedded_traj = res.pop("traj_snapshot", None)
        if embedded_traj is None:
            embedded_traj = res.pop("traj", None)
        if embedded_traj is not None and (force or not _is_valid_traj_json(traj_p)):
            if isinstance(embedded_traj, dict) and "schema" in embedded_traj:
                snap = dict(embedded_traj)
                snap.setdefault("arm", arm)
                snap.setdefault("train_seed", int(seed))
                snap.setdefault("body", spec["body"])
                _atomic_write_json(traj_p, _round_nested(snap, ndigits=4))
            elif isinstance(embedded_traj, dict):
                n_w = max(1, min(int(traj_worlds), len(eval_seeds)))
                w_seeds = [int(s) for s in eval_seeds[:n_w]]
                pols = [1.0 if (i % 2 == 0) else -1.0 for i in range(n_w)]
                snap = _compact_traj_snapshot(
                    embedded_traj,
                    arm=arm,
                    seed=seed,
                    world_seeds=w_seeds,
                    polarities=pols,
                    stride=int(traj_stride),
                    total_ticks=int(total_ticks),
                )
                _atomic_write_json(traj_p, snap)

        _atomic_write_json(res_p, res)
    else:
        res = json.loads(res_p.read_text(encoding="utf-8"))

    if force or not _is_valid_traj_json(traj_p):
        snap = _capture_arm_traj_snapshot(
            v3_mod=v3,
            pond_mod=pond,
            genome=genome,
            arm=arm,
            seed=int(seed),
            eval_seeds=eval_seeds,
            n_mid=int(n_mid),
            total_ticks=int(total_ticks),
            traj_stride=int(traj_stride),
            traj_worlds=int(traj_worlds),
            chunk_trials=eff_chunk,
            device=device,
        )
        _atomic_write_json(traj_p, snap)

    jl = _extract_primary_score(res)
    fog = _extract_metric_from_res(res, "fog_score", "fog")
    rev = _extract_metric_from_res(res, "revisit_240", "rev240")
    fd = _extract_diag_field(res, "firing_density")
    a1 = _extract_diag_field(res, "always_1_frac")
    md = _extract_diag_field(res, "mot_dead_port_frac")
    print(
        f"Saved {arm}_s{seed} results to {res_p} & traj to {traj_p} "
        f"(J_life={jl:.4f}, rev240={rev if rev is not None else float('nan'):.4f}, "
        f"fog={fog if fog is not None else float('nan'):.4f}, "
        f"firing_density={_as_finite_float(fd) if _as_finite_float(fd) is not None else float('nan'):.4f}, "
        f"always_1={_as_finite_float(a1) if _as_finite_float(a1) is not None else float('nan'):.4f}, "
        f"mot_dead={_as_finite_float(md) if _as_finite_float(md) is not None else float('nan'):.4f})",
        flush=True,
    )


def _run_extra_one_worker(
    *,
    arm: str,
    seed: int,
    gpu_profile: str,
    n_mid: int,
    total_ticks: int,
    long_ticks: int,
    lesion_frac: float,
    eval_reps: int,
    chunk_trials: int,
    scale_mids: list[int],
    runs_dir: Path,
    force: bool,
) -> None:
    """Run Top-K extra exams: N={384,768,1152} scaling, cross-body jelly<->fish, 2x life T=14400, 25% lesion."""
    import torch
    from experiments.celltype_graph import celltype_v3_model as v3

    assert torch.cuda.is_available(), "Extra exams require CUDA GPU"
    device = torch.device("cuda")
    if hasattr(v3, "enforce_pure_fp32"):
        v3.enforce_pure_fp32()
    ckpt_p = arm_ckpt_path(runs_dir, arm, seed)
    extra_p = arm_extra_path(runs_dir, arm, seed)
    if not force and _is_valid_extra_json(extra_p):
        print(f"[SKIP] Existing extra exams {extra_p}", flush=True)
        return
    assert ckpt_p.is_file(), f"Missing checkpoint for extra exams: {ckpt_p}"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    genome = ck["genome"].to(dtype=torch.float32)

    spec = _unpack_v3_arm(v3, arm)
    eff_chunk = int(chunk_trials) if int(chunk_trials) > 0 else None
    eval_seeds = _get_eval_world_seeds(v3)
    t0 = time.perf_counter()

    print(
        f"\n=== V3 EXTRA EXAMS [{arm}_s{seed}] (body={spec['body']} | act={spec['act']} | "
        f"trace={spec['trace']} | plast={spec['plast']}) "
        f"scale={scale_mids} / cross-body / T={long_ticks} / lesion={lesion_frac:.0%} ===",
        flush=True,
    )

    extra: dict[str, Any] | None = None
    extra_fn = getattr(v3, "run_v3_extra_exams", None) or getattr(v3, "eval_v3_extra_exams", None)
    if extra_fn is not None:
        try:
            cand = _call_with_supported_kwargs(
                extra_fn,
                genome=genome,
                arm=arm,
                eval_seeds=list(eval_seeds),
                eval_reps=int(eval_reps),
                n_mid=int(n_mid),
                total_ticks=int(total_ticks),
                long_ticks=int(long_ticks),
                lesion_frac=float(lesion_frac),
                scale_mids=tuple(int(x) for x in scale_mids),
                chunk_trials=eff_chunk,
                gpu_profile=gpu_profile,
                backend="auto",
                device=device,
            )
            if (
                isinstance(cand, dict)
                and (("brain_scaling" in cand) or ("scaling" in cand))
                and ("cross_body" in cand)
                and (("extended_life" in cand) or ("long_life" in cand) or ("life_2x" in cand))
                and (("lesion_25" in cand) or ("lesion" in cand))
            ):
                extra = dict(cand)
                if "brain_scaling" not in extra and "scaling" in extra:
                    extra["brain_scaling"] = extra["scaling"]
                if "extended_life" not in extra:
                    extra["extended_life"] = extra.get("long_life", extra.get("life_2x"))
                if "lesion_25" not in extra and "lesion" in extra:
                    extra["lesion_25"] = extra["lesion"]
                extra.setdefault("arm", arm)
                extra.setdefault("body", spec["body"])
                extra.setdefault("act", spec["act"])
                extra.setdefault("trace", spec["trace"])
                extra.setdefault("plast", spec["plast"])
                extra.setdefault("train_seed", int(seed))
                extra.setdefault("wall_sec", round(time.perf_counter() - t0, 2))
        except NotImplementedError:
            extra = None

    if extra is None:
        extra = _run_extra_exams_fallback(
            genome=genome,
            arm=arm,
            seed=int(seed),
            gpu_profile=gpu_profile,
            total_ticks=int(total_ticks),
            long_ticks=int(long_ticks),
            lesion_frac=float(lesion_frac),
            n_mid=int(n_mid),
            eval_reps=int(eval_reps),
            chunk_trials=eff_chunk,
            scale_mids=scale_mids,
            device=device,
        )

    _atomic_write_json(extra_p, extra)
    print(f"Saved {arm}_s{seed} extra exams to {extra_p} (wall={extra.get('wall_sec', 0.0)}s)", flush=True)


# ---------------------------------------------------------------------------
# Argument Parsing & Main Orchestrator
# ---------------------------------------------------------------------------

def _build_main_argv() -> list[str] | None:
    is_ipykernel = any("ipykernel" in a for a in sys.argv[:1]) or (
        len(sys.argv) >= 3 and sys.argv[1] == "-f" and "kernel-" in sys.argv[2]
    )
    if not is_ipykernel:
        return None
    return ["--mode", _env_str("V3_G4_MODE", "run")]


def main(argv: list[str] | None = None) -> None:
    repo_root_hint = _resolve_repo_root(allow_extract=False)
    is_colab = sys.platform != "win32" and Path("/content").is_dir()

    default_runs = (
        "/content/agi/data/celltype-graph/v3_g4_runs"
        if is_colab
        else str(repo_root_hint / "data" / "celltype-graph" / "v3_g4_runs")
    )
    default_tar_out = str(
        repo_root_hint / "data" / "celltype-graph" / "v3_g4_pack" / "celltype_v3_g4_pack.tar.gz"
    )
    default_results_tar = (
        "/content/celltype_v3_g4_results.tar.gz"
        if is_colab
        else str(Path(default_runs) / "celltype_v3_g4_results.tar.gz")
    )
    default_status_json = (
        "/content/celltype_v3_g4_status.json"
        if is_colab
        else str(Path(default_runs) / "celltype_v3_g4_status.json")
    )

    parser = argparse.ArgumentParser(
        description="Colab RTX PRO 6000 Blackwell (gpu-g4) pack, preflight & 24-arm orchestrator for Celltype Graph V3."
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "pack",
            "preflight",
            "run",
            "summary",
            "train",
            "eval",
            "extra",
            "_worker_train",
            "_worker_eval",
            "_worker_extra",
        ],
    )
    parser.add_argument("--arms", type=str, default=_env_str("V3_G4_ARMS", "all"))
    parser.add_argument("--arm", type=str, default="", help="Single arm for internal worker modes.")
    parser.add_argument("--seed", type=int, default=0, help="Single seed for internal worker modes.")
    parser.add_argument("--seeds", type=str, default=_env_str("V3_G4_SEEDS", "0"))
    parser.add_argument("--gpu-profile", type=str, default=_env_str("V3_G4_GPU_PROFILE", "auto"), choices=["auto", "sm89", "sm120"])
    parser.add_argument("--workers", type=int, default=_env_int("V3_G4_WORKERS", 1))
    parser.add_argument("--evo-gens", type=int, default=_env_int("V3_G4_EVO_GENS", DEFAULT_EVO_GENS))
    parser.add_argument("--n-pop", type=int, default=_env_int("V3_G4_N_POP", DEFAULT_N_POP))
    parser.add_argument("--n-dev", type=int, default=_env_int("V3_G4_N_DEV", DEFAULT_N_DEV))
    parser.add_argument("--n-mid", type=int, default=_env_int("V3_G4_N_MID", DEFAULT_N_MID))
    parser.add_argument("--total-ticks", type=int, default=_env_int("V3_G4_TOTAL_TICKS", DEFAULT_TOTAL_TICKS))
    parser.add_argument("--long-ticks", type=int, default=_env_int("V3_G4_LONG_TICKS", DEFAULT_LONG_TICKS))
    parser.add_argument("--lesion-frac", type=float, default=_env_float("V3_G4_LESION_FRAC", DEFAULT_LESION_FRAC))
    parser.add_argument("--chunk-trials", type=int, default=_env_int("V3_G4_CHUNK_TRIALS", 0))
    parser.add_argument("--eval-reps", type=int, default=_env_int("V3_G4_EVAL_REPS", 4))
    parser.add_argument("--abl-reps", type=int, default=_env_int("V3_G4_ABL_REPS", 2))
    parser.add_argument("--log-every", type=int, default=_env_int("V3_G4_LOG_EVERY", 5))
    parser.add_argument("--top-k-per-body", type=int, default=_env_int("V3_G4_TOP_K_PER_BODY", DEFAULT_TOP_K_PER_BODY))
    parser.add_argument("--scale-mids", type=str, default=_env_str("V3_G4_SCALE_MIDS", "384,768,1152"))
    parser.add_argument("--traj-stride", type=int, default=_env_int("V3_G4_TRAJ_STRIDE", DEFAULT_TRAJ_STRIDE))
    parser.add_argument("--traj-worlds", type=int, default=_env_int("V3_G4_TRAJ_WORLDS", DEFAULT_TRAJ_WORLDS))
    parser.add_argument("--runs-dir", type=str, default=_env_str("V3_G4_RUNS_DIR", default_runs))
    parser.add_argument("--tar-out", type=str, default=_env_str("V3_G4_TAR_OUT", default_tar_out))
    parser.add_argument("--results-tar", type=str, default=_env_str("V3_G4_RESULTS_TAR", default_results_tar))
    parser.add_argument("--status-json", type=str, default=_env_str("V3_G4_STATUS_JSON", default_status_json))
    parser.add_argument("--summary-json", type=str, default=_env_str("V3_G4_SUMMARY_JSON", ""))
    parser.add_argument("--heartbeat-sec", type=int, default=_env_int("V3_G4_HEARTBEAT_SEC", 15))
    parser.add_argument("--backup-dir", type=str, default=_env_str("V3_G4_BACKUP_DIR", "auto"))
    parser.add_argument("--force", action="store_true", default=_env_bool("V3_G4_FORCE", False))
    args = parser.parse_args(argv if argv is not None else _build_main_argv())

    # ------------------------------------------------------------------
    # Mode: pack (CPU-only, clean self-contained minimal tar.gz)
    # ------------------------------------------------------------------
    if args.mode == "pack":
        repo_root = _resolve_repo_root(allow_extract=False)
        tar_out = Path(args.tar_out)
        manifest = _pack_g4_bundle(repo_root, tar_out)
        print(
            f"Packed Celltype V3 G4 bundle: {manifest['tar_path']} "
            f"({manifest['n_files']} .py files, {manifest['size_bytes']:,} B, "
            f"sha256={manifest['sha256']})",
            flush=True,
        )
        print(f"Launch guide written to: {manifest['launch_guide']}", flush=True)
        print(f"Manifest written to:     {manifest['manifest_path']}", flush=True)
        print(
            "\nOne-click G4 start (24 arms):\n"
            f"  mkdir -p /content/agi && tar -xzf /content/{tar_out.name} -C /content/agi && "
            "cd /content/agi && python3 -uB -m experiments.celltype_graph.celltype_v3_g4 --mode run",
            flush=True,
        )
        return

    # ------------------------------------------------------------------
    # Mode: summary (CPU-only offline rebuild of unified 24-arm summary)
    # ------------------------------------------------------------------
    if args.mode == "summary":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        arms = parse_v3_arms_spec(args.arms)
        seeds = parse_int_csv(args.seeds, default=(0,))
        scale_mids = parse_int_csv(args.scale_mids, default=DEFAULT_SCALE_MIDS)
        summary_json = Path(args.summary_json) if args.summary_json else (runs_dir / "celltype_v3_g4_summary.json")
        summary = _build_unified_summary(
            runs_dir=runs_dir,
            arms=arms,
            seeds=seeds,
            gpu_banner="summary_offline",
            gpu_profile=args.gpu_profile,
            evo_gens=int(args.evo_gens),
            n_pop=int(args.n_pop),
            n_dev=int(args.n_dev),
            n_mid=int(args.n_mid),
            total_ticks=int(args.total_ticks),
            long_ticks=int(args.long_ticks),
            lesion_frac=float(args.lesion_frac),
            scale_mids=scale_mids,
            top_k_per_body=int(args.top_k_per_body),
            wall_sec=0.0,
        )
        _atomic_write_json(runs_dir / "celltype_v3_g4_summary.json", summary)
        if summary_json.resolve() != (runs_dir / "celltype_v3_g4_summary.json").resolve():
            _atomic_write_json(summary_json, summary)
        for line in _format_leaderboard_lines(summary):
            print(line, flush=True)
        print(f"Summary written to: {summary_json}", flush=True)
        return

    repo_root = _sync_tar_before_g4_run()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    scale_mids = parse_int_csv(args.scale_mids, default=DEFAULT_SCALE_MIDS)

    # ------------------------------------------------------------------
    # Internal single-job subprocess workers
    # ------------------------------------------------------------------
    if args.mode == "preflight":
        _run_stage0_preflight_worker(
            gpu_profile=args.gpu_profile,
            scale_mids=scale_mids,
            out_json=runs_dir / "stage0_preflight.json",
        )
        return

    if args.mode == "_worker_train":
        _run_train_one_worker(
            arm=args.arm,
            seed=int(args.seed),
            gpu_profile=args.gpu_profile,
            evo_gens=int(args.evo_gens),
            n_pop=int(args.n_pop),
            n_dev=int(args.n_dev),
            n_mid=int(args.n_mid),
            total_ticks=int(args.total_ticks),
            chunk_trials=int(args.chunk_trials),
            log_every=int(args.log_every),
            runs_dir=runs_dir,
            force=bool(args.force),
        )
        return

    if args.mode == "_worker_eval":
        _run_eval_one_worker(
            arm=args.arm,
            seed=int(args.seed),
            gpu_profile=args.gpu_profile,
            n_mid=int(args.n_mid),
            total_ticks=int(args.total_ticks),
            eval_reps=int(args.eval_reps),
            abl_reps=int(args.abl_reps),
            chunk_trials=int(args.chunk_trials),
            traj_stride=int(args.traj_stride),
            traj_worlds=int(args.traj_worlds),
            runs_dir=runs_dir,
            force=bool(args.force),
        )
        return

    if args.mode == "_worker_extra":
        _run_extra_one_worker(
            arm=args.arm,
            seed=int(args.seed),
            gpu_profile=args.gpu_profile,
            n_mid=int(args.n_mid),
            total_ticks=int(args.total_ticks),
            long_ticks=int(args.long_ticks),
            lesion_frac=float(args.lesion_frac),
            eval_reps=int(args.eval_reps),
            chunk_trials=int(args.chunk_trials),
            scale_mids=scale_mids,
            runs_dir=runs_dir,
            force=bool(args.force),
        )
        return

    # ------------------------------------------------------------------
    # Top-level Orchestrator (`run`, `train`, `eval`, `extra`)
    # ------------------------------------------------------------------
    arms = parse_v3_arms_spec(args.arms)
    seeds = parse_int_csv(args.seeds, default=(0,))
    logs_dir = runs_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    master_log = runs_dir / "colab_celltype_v3_g4.log"
    results_tar = Path(args.results_tar)
    status_json = Path(args.status_json)
    summary_json = Path(args.summary_json) if args.summary_json else (runs_dir / "celltype_v3_g4_summary.json")
    backup_dir = _resolve_backup_dir(args.backup_dir)

    env = os.environ.copy()
    env["AGI_REPO_ROOT"] = str(repo_root)
    env["PYTHONPATH"] = str(repo_root)
    env["PYTHONUNBUFFERED"] = "1"

    t_start = time.perf_counter()
    io_lock = threading.Lock()
    pack_lock = threading.Lock()
    stop_evt = threading.Event()
    hb_state: dict[str, Any] = {
        "active": "init",
        "last_io_t": time.perf_counter(),
        "last_pack_t": time.perf_counter(),
    }

    status_payload: dict[str, Any] = {
        "status": "running",
        "mode": args.mode,
        "arms": arms,
        "seeds": seeds,
        "workers": int(args.workers),
        "gpu_profile": args.gpu_profile,
        "evo_gens": int(args.evo_gens),
        "n_pop": int(args.n_pop),
        "n_dev": int(args.n_dev),
        "n_mid": int(args.n_mid),
        "total_ticks": int(args.total_ticks),
        "long_ticks": int(args.long_ticks),
        "lesion_frac": float(args.lesion_frac),
        "top_k_per_body": int(args.top_k_per_body),
        "scale_mids": scale_mids,
        "preflight": "pending",
        "running_jobs": [],
        "completed": [],
        "extra_completed": [],
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def _snapshot_artifacts(*, pack_tar: bool) -> None:
        with pack_lock:
            status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            _atomic_write_json(status_json, status_payload)
            if sys.platform != "win32":
                if pack_tar:
                    _pack_results_tar(runs_dir, master_log, summary_json, results_tar)
                    _backup_artifacts_to_dir(
                        runs_dir, master_log, results_tar, status_json, summary_json, backup_dir
                    )
            hb_state["last_pack_t"] = time.perf_counter()

    def _hb_loop() -> None:
        sec = max(5, int(args.heartbeat_sec))
        pack_every_sec = 300.0
        while not stop_evt.wait(sec):
            now = time.perf_counter()
            if (now - float(hb_state["last_io_t"])) >= float(sec) * 0.85:
                with io_lock:
                    print(
                        f"[G4 Celltype V3 heartbeat] elapsed={now - t_start:.0f}s active={hb_state['active']}",
                        flush=True,
                    )
                hb_state["last_io_t"] = now
            if (now - float(hb_state["last_pack_t"])) >= pack_every_sec:
                try:
                    _snapshot_artifacts(pack_tar=True)
                except Exception:
                    pass

    hb_thread: threading.Thread | None = None
    if int(args.heartbeat_sec) > 0:
        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()

    try:
        gpu_banner = "gpu=cpu"
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_banner = (
                    f"gpu={props.name} sm_{props.major}{props.minor} "
                    f"SMs={props.multi_processor_count} vram={props.total_memory / (1024**3):.1f}GB"
                )
        except Exception:
            pass

        with master_log.open("a", encoding="utf-8") as mfp:
            _log(
                f"Colab G4 Celltype V3 24-Arm Orchestrator | mode={args.mode} | ({gpu_banner}) | workers={args.workers} | "
                f"profile={args.gpu_profile} | gens={args.evo_gens} | pop={args.n_pop} | ticks={args.total_ticks} | "
                f"n_mid={args.n_mid} | arms={len(arms)} {arms} | seeds={seeds}",
                mfp,
                io_lock,
            )
            _snapshot_artifacts(pack_tar=False)

            # 1. Stage 0 Hard Gate Preflight (mandatory before training in `--mode run`)
            if args.mode == "run":
                with pack_lock:
                    status_payload["preflight"] = "running"
                _snapshot_artifacts(pack_tar=False)
                hb_state["active"] = "stage0_preflight"
                cmd_pf = [
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v3_g4",
                    "--mode", "preflight",
                    "--gpu-profile", args.gpu_profile,
                    "--scale-mids", args.scale_mids,
                    "--runs-dir", str(runs_dir),
                ]
                _run_cmd_logged(
                    label="stage0_preflight",
                    cmd=cmd_pf,
                    cwd=repo_root,
                    env=env,
                    job_log_path=logs_dir / "stage0_preflight.log",
                    master_log_fp=mfp,
                    lock=io_lock,
                    stream_to_stdout=True,
                    hb_state=hb_state,
                )
                with pack_lock:
                    status_payload["preflight"] = "passed"
                _snapshot_artifacts(pack_tar=False)

            def _train_one(arm: str, seed: int) -> tuple[str, int]:
                ckpt = arm_ckpt_path(runs_dir, arm, seed)
                job_id = f"train_{arm}_s{seed}"
                if not args.force and _is_valid_ckpt(ckpt):
                    _log(f"SKIP {job_id}: existing valid checkpoint {ckpt}", mfp, io_lock)
                    return (arm, seed)
                cmd = [
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v3_g4",
                    "--mode", "_worker_train",
                    "--arm", arm,
                    "--seed", str(seed),
                    "--gpu-profile", args.gpu_profile,
                    "--evo-gens", str(args.evo_gens),
                    "--n-pop", str(args.n_pop),
                    "--n-dev", str(args.n_dev),
                    "--n-mid", str(args.n_mid),
                    "--total-ticks", str(args.total_ticks),
                    "--chunk-trials", str(args.chunk_trials),
                    "--log-every", str(args.log_every),
                    "--runs-dir", str(runs_dir),
                ]
                if args.force:
                    cmd.append("--force")
                _run_cmd_logged(
                    label=job_id,
                    cmd=cmd,
                    cwd=repo_root,
                    env=env,
                    job_log_path=arm_log_path(runs_dir, arm, seed),
                    master_log_fp=mfp,
                    lock=io_lock,
                    stream_to_stdout=False,
                    hb_state=hb_state,
                )
                return (arm, seed)

            def _eval_one(arm: str, seed: int) -> None:
                res_p = arm_results_path(runs_dir, arm, seed)
                traj_p = arm_traj_path(runs_dir, arm, seed)
                job_id = f"eval_{arm}_s{seed}"
                if not args.force and _is_valid_results_json(res_p) and _is_valid_traj_json(traj_p):
                    _log(f"SKIP {job_id}: existing valid results {res_p} & traj {traj_p}", mfp, io_lock)
                    return
                cmd = [
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v3_g4",
                    "--mode", "_worker_eval",
                    "--arm", arm,
                    "--seed", str(seed),
                    "--gpu-profile", args.gpu_profile,
                    "--n-mid", str(args.n_mid),
                    "--total-ticks", str(args.total_ticks),
                    "--eval-reps", str(args.eval_reps),
                    "--abl-reps", str(args.abl_reps),
                    "--chunk-trials", str(args.chunk_trials),
                    "--traj-stride", str(args.traj_stride),
                    "--traj-worlds", str(args.traj_worlds),
                    "--runs-dir", str(runs_dir),
                ]
                if args.force:
                    cmd.append("--force")
                _run_cmd_logged(
                    label=job_id,
                    cmd=cmd,
                    cwd=repo_root,
                    env=env,
                    job_log_path=arm_log_path(runs_dir, arm, seed),
                    master_log_fp=mfp,
                    lock=io_lock,
                    stream_to_stdout=True,
                    hb_state=hb_state,
                )

            def _extra_one(arm: str, seed: int) -> None:
                extra_p = arm_extra_path(runs_dir, arm, seed)
                job_id = f"extra_{arm}_s{seed}"
                if not args.force and _is_valid_extra_json(extra_p):
                    _log(f"SKIP {job_id}: existing valid extra exams {extra_p}", mfp, io_lock)
                    return
                cmd = [
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v3_g4",
                    "--mode", "_worker_extra",
                    "--arm", arm,
                    "--seed", str(seed),
                    "--gpu-profile", args.gpu_profile,
                    "--n-mid", str(args.n_mid),
                    "--total-ticks", str(args.total_ticks),
                    "--long-ticks", str(args.long_ticks),
                    "--lesion-frac", str(args.lesion_frac),
                    "--eval-reps", str(args.eval_reps),
                    "--chunk-trials", str(args.chunk_trials),
                    "--scale-mids", args.scale_mids,
                    "--runs-dir", str(runs_dir),
                ]
                if args.force:
                    cmd.append("--force")
                _run_cmd_logged(
                    label=job_id,
                    cmd=cmd,
                    cwd=repo_root,
                    env=env,
                    job_log_path=arm_log_path(runs_dir, arm, seed),
                    master_log_fp=mfp,
                    lock=io_lock,
                    stream_to_stdout=True,
                    hb_state=hb_state,
                )

            # 2. Main Queue: Train (+ Immediate Full Eval + Traj Snapshot in `--mode run`)
            if args.mode in ("run", "train"):
                queue = [(a, s) for s in seeds for a in arms]
                max_w = max(1, int(args.workers))
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    in_flight: dict[Any, str] = {}
                    q_iter = iter(queue)
                    while len(in_flight) < max_w:
                        try:
                            a_i, s_i = next(q_iter)
                        except StopIteration:
                            break
                        jname = f"train_{a_i}_s{s_i}"
                        in_flight[pool.submit(_train_one, a_i, s_i)] = jname
                        with pack_lock:
                            status_payload["running_jobs"].append(jname)
                    hb_state["active"] = ",".join(status_payload["running_jobs"])
                    _snapshot_artifacts(pack_tar=False)

                    while in_flight:
                        done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        for fut in done_futs:
                            jname = in_flight.pop(fut)
                            with pack_lock:
                                if jname in status_payload["running_jobs"]:
                                    status_payload["running_jobs"].remove(jname)
                            a_done, s_done = fut.result()
                            with pack_lock:
                                if jname not in status_payload["completed"]:
                                    status_payload["completed"].append(jname)
                            if args.mode == "run":
                                hb_state["active"] = f"eval_{a_done}_s{s_done}"
                                _eval_one(a_done, s_done)
                                ej_id = f"eval_{a_done}_s{s_done}"
                                with pack_lock:
                                    if ej_id not in status_payload["completed"]:
                                        status_payload["completed"].append(ej_id)
                            try:
                                a_n, s_n = next(q_iter)
                                jnext = f"train_{a_n}_s{s_n}"
                                in_flight[pool.submit(_train_one, a_n, s_n)] = jnext
                                with pack_lock:
                                    status_payload["running_jobs"].append(jnext)
                            except StopIteration:
                                pass
                            hb_state["active"] = ",".join(status_payload["running_jobs"]) or "post_eval"
                            _snapshot_artifacts(pack_tar=True)

            if args.mode == "eval":
                for s in seeds:
                    for a in arms:
                        hb_state["active"] = f"eval_{a}_s{s}"
                        _eval_one(a, s)
                        _snapshot_artifacts(pack_tar=True)

            # 3. Top-K per-body Extra Exams (jelly Top-2 + fish Top-2; Top-2 when single body)
            if args.mode in ("run", "extra") and int(args.top_k_per_body) > 0:
                prelim = _build_unified_summary(
                    runs_dir=runs_dir,
                    arms=arms,
                    seeds=seeds,
                    gpu_banner=gpu_banner,
                    gpu_profile=args.gpu_profile,
                    evo_gens=int(args.evo_gens),
                    n_pop=int(args.n_pop),
                    n_dev=int(args.n_dev),
                    n_mid=int(args.n_mid),
                    total_ticks=int(args.total_ticks),
                    long_ticks=int(args.long_ticks),
                    lesion_frac=float(args.lesion_frac),
                    scale_mids=scale_mids,
                    top_k_per_body=int(args.top_k_per_body),
                    wall_sec=time.perf_counter() - t_start,
                )
                winners = _select_top_k_extra_winners(
                    prelim["leaderboard"],
                    top_k_per_body=int(args.top_k_per_body),
                )
                _log(
                    "TOP-K PER-BODY WINNERS FOR EXTRA EXAMS: "
                    + ", ".join(
                        f"#{w['rank']} [{w['body']}] {w['arm']}_s{w['best_seed']} (J_life={w['j_life']:.4f})"
                        for w in winners
                    ),
                    mfp,
                    io_lock,
                )
                for w in winners:
                    w_arm = str(w["arm"])
                    w_seed = int(w["best_seed"])
                    hb_state["active"] = f"extra_{w_arm}_s{w_seed}"
                    _extra_one(w_arm, w_seed)
                    ex_id = f"extra_{w_arm}_s{w_seed}"
                    with pack_lock:
                        if ex_id not in status_payload["extra_completed"]:
                            status_payload["extra_completed"].append(ex_id)
                    _snapshot_artifacts(pack_tar=True)

            # 4. Write Final Unified Summary (`celltype_v3_g4_summary.json`)
            final_summary = _build_unified_summary(
                runs_dir=runs_dir,
                arms=arms,
                seeds=seeds,
                gpu_banner=gpu_banner,
                gpu_profile=args.gpu_profile,
                evo_gens=int(args.evo_gens),
                n_pop=int(args.n_pop),
                n_dev=int(args.n_dev),
                n_mid=int(args.n_mid),
                total_ticks=int(args.total_ticks),
                long_ticks=int(args.long_ticks),
                lesion_frac=float(args.lesion_frac),
                scale_mids=scale_mids,
                top_k_per_body=int(args.top_k_per_body),
                wall_sec=time.perf_counter() - t_start,
            )
            _atomic_write_json(runs_dir / "celltype_v3_g4_summary.json", final_summary)
            if summary_json.resolve() != (runs_dir / "celltype_v3_g4_summary.json").resolve():
                _atomic_write_json(summary_json, final_summary)

            for line in _format_leaderboard_lines(final_summary):
                _log(line, mfp, io_lock)

            with pack_lock:
                status_payload["status"] = "done"
                status_payload["running_jobs"] = []
                status_payload["summary_json"] = str(runs_dir / "celltype_v3_g4_summary.json")
            _snapshot_artifacts(pack_tar=True)
            _log(f"ALL_G4_V3_JOBS_DONE | summary={runs_dir / 'celltype_v3_g4_summary.json'}", mfp, io_lock)
    except Exception as exc:
        with pack_lock:
            status_payload["status"] = f"error: {exc!r}"
        _snapshot_artifacts(pack_tar=False)
        raise
    finally:
        stop_evt.set()
        if hb_thread is not None:
            hb_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
