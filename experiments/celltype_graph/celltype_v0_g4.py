"""Dedicated Colab RTX PRO 6000 Blackwell (`gpu-g4`, `sm_120`, 188 SMs, 95+ GB VRAM) pack & 12-arm orchestrator for Celltype Graph V0 (06-celltype-graph).

Provides:
1. `--mode pack`:
   Bundles `celltype_v0_model.py`, `celltype_v0_kernel.py`, `celltype_v0_g4.py`
   and the exact minimal intra-repo Python transitive closure (under `experiments/`)
   into a clean self-contained `celltype_v0_g4_pack.tar.gz`, plus generates a G4 one-click
   launch guide (`G4_LAUNCH_COMMANDS.md`).
2. `--mode preflight`:
   Executes Stage 0 hard gates (`sm_120`/`sm_89` 0 B local spill, PyTorch vs CUDA
   exact parity across all 3 readouts & ablations, dark-room `omit_sens == 0.0`,
   `tax_neg005` exact shift invariance, `dual_perm == 0.0`, and zero-shot brain
   scaling smoke across `N in {384, 768, 1152}`). Aborts immediately on any failure.
3. `--mode run` (full 12-arm G4 battle queue, splittable via `V10B_G4_ARMS` / `--arms`):
   - Runs Stage 0 preflight hard gate first.
   - Trains & fully evaluates every requested `(arm, seed)` with atomic checkpointing,
     `_gen<G>_state.pt` resume support, overwrite protection, per-arm `<arm>_s<seed>.log`,
     and periodic `results.tar.gz` + Google Drive backup snapshots.
   - Automatically picks Top-3 winning arms by `MIX-2400` and runs additional exams:
     `mirror_a4` (single-episode), `mirror_b4` (13/16 noise-sea + internal SNR),
     and zero-shot brain scaling `N in {384, 768, 1152}`.
   - Writes unified `celltype_v0_g4_summary.json` and prints a concise leaderboard.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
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
    Path("/content/celltype_v0_g4_pack.tar.gz"),
    Path("/content/agi_v10b_g4.tar.gz"),
)
DEFAULT_WIN_PACK_DIR: Path = Path(
    r"C:\Users\Jerry\.gemini\antigravity\brain\46551f2e-7eba-48d6-a93a-e6a9c3b167b2\scratch\g4_v10b_pack"
)
DEFAULT_WIN_TAR_OUT: Path = DEFAULT_WIN_PACK_DIR / "celltype_v0_g4_pack.tar.gz"

V10B_CORE_SCRIPT: str = "experiments/celltype_graph/celltype_v0_model.py"
V10B_KERNEL_SCRIPT: str = "experiments/celltype_graph/celltype_v0_kernel.py"
V10B_G4_SCRIPT: str = "experiments/celltype_graph/celltype_v0_g4.py"

V10B_REQUIRED_FILES: tuple[str, ...] = (
    V10B_CORE_SCRIPT,
    V10B_KERNEL_SCRIPT,
    V10B_G4_SCRIPT,
)

V10B_PACK_SEEDS: tuple[str, ...] = (
    V10B_CORE_SCRIPT,
    V10B_KERNEL_SCRIPT,
    V10B_G4_SCRIPT,
    "experiments/genomic_agent/mac_ns_v9_ga.py",
    "experiments/genomic_agent/mac_ns_v7_pure.py",
    "experiments/genomic_agent/mac_ns_v6_ioflow.py",
    "experiments/genomic_agent/mac_ns_v6_grid16.py",
    "experiments/continual_benchmark/stats.py",
)

# 12-Arm G4 Battle Queue (ordered A -> B -> C)
V10B_GROUP_A_ARMS: tuple[str, ...] = (
    "a1_drive_ro4",
    "a2_5type_ro4",
    "a3_drive_ro2",
    "a4_5type_ro2",
    "a5_drive_wta",
    "a6_5type_wta",
)
V10B_GROUP_B_ARMS: tuple[str, ...] = (
    "b1_inhib_ro4",
    "b2_gate_ro4",
    "b3_mul_ro4",
    "b4_mod_ro4",
)
V10B_GROUP_C_ARMS: tuple[str, ...] = (
    "c1_5type_ro4_perm",
    "c2_5type_wta_perm",
)
V10B_ALL_12_ARMS: tuple[str, ...] = V10B_GROUP_A_ARMS + V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS

V10B_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V10B_ALL_12_ARMS,
    "12": V10B_ALL_12_ARMS,
    "group_a": V10B_GROUP_A_ARMS,
    "a": V10B_GROUP_A_ARMS,
    "group_b": V10B_GROUP_B_ARMS,
    "b": V10B_GROUP_B_ARMS,
    "group_c": V10B_GROUP_C_ARMS,
    "c": V10B_GROUP_C_ARMS,
    "half1": V10B_GROUP_A_ARMS,
    "g4_1": V10B_GROUP_A_ARMS,
    "half2": V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS,
    "g4_2": V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS,
}

DEFAULT_SCALE_MIDS: tuple[int, ...] = (384, 768, 1152)


# ---------------------------------------------------------------------------
# Path Resolution, Safe Extraction & Atomic I/O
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
        if (cand / V10B_G4_SCRIPT).is_file():
            return cand

    if "__file__" in globals():
        here_root = Path(__file__).resolve().parents[2]
        if (here_root / V10B_G4_SCRIPT).is_file():
            return here_root
    else:
        here_root = Path.cwd().resolve()
        if (here_root / V10B_G4_SCRIPT).is_file():
            return here_root

    if CONTENT_AGI_DIR.is_dir() and (CONTENT_AGI_DIR / V10B_CORE_SCRIPT).is_file() and not allow_extract:
        return CONTENT_AGI_DIR

    tar_p = _find_content_tar()
    if allow_extract and tar_p is not None:
        _safe_extract_tar(tar_p, CONTENT_AGI_DIR)
        if (CONTENT_AGI_DIR / V10B_CORE_SCRIPT).is_file():
            return CONTENT_AGI_DIR

    return here_root


def _sync_tar_before_g4_run() -> Path:
    here = _resolve_repo_root(allow_extract=False)
    if sys.platform != "win32":
        tar_p = _find_content_tar()
        if tar_p is not None and (here == CONTENT_AGI_DIR or not (here / V10B_CORE_SCRIPT).is_file()):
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


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "y", "on")


# ---------------------------------------------------------------------------
# Arm Queue Parsing & Artifact Naming Helpers
# ---------------------------------------------------------------------------

def parse_v10b_arms_spec(raw: str) -> list[str]:
    """Parse comma-separated arm names or group aliases into deduplicated canonical 12-arm order."""
    tokens = [t.strip().lower() for t in str(raw).split(",") if t.strip()]
    if not tokens:
        return list(V10B_ALL_12_ARMS)
    out: list[str] = []
    seen: set[str] = set()
    valid = set(V10B_ALL_12_ARMS)
    for tok in tokens:
        expanded = V10B_ARM_ALIASES.get(tok)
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
                f"Unknown V10-B arm {tok!r}. Valid 12 arms: {list(V10B_ALL_12_ARMS)}; "
                f"aliases: {sorted(V10B_ARM_ALIASES.keys())}"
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
            ("eval_2400" in data) or ("mix_2400" in data) or ("summary_2400" in data)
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
            and ("mirror_a4" in data)
            and ("mirror_b4" in data)
            and ("brain_scaling" in data)
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Minimal Self-Contained G4 Bundle Packer (`--mode pack`)
# ---------------------------------------------------------------------------

def _collect_minimal_v10b_files(repo_root: Path) -> list[str]:
    """Compute exact minimal intra-repo Python transitive closure under `experiments/`."""
    missing_req = [p for p in V10B_REQUIRED_FILES if not (repo_root / p).is_file() or (repo_root / p).stat().st_size == 0]
    if missing_req:
        raise FileNotFoundError(
            f"Cannot pack V10-B bundle; missing or empty required files: {missing_req}"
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
    queue: list[str] = [p for p in V10B_PACK_SEEDS if _allowed_rel(p)]
    for seed_rel in list(queue):
        _queue_pkg_inits(seed_rel, queue, seen)

    while queue:
        rel = queue.pop(0)
        if rel in seen or not _allowed_rel(rel):
            continue
        seen.add(rel)
        _queue_pkg_inits(rel, queue, seen)
        src_text = (repo_root / rel).read_text(encoding="utf-8")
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


def _render_g4_launch_guide(*, tar_out: Path, n_files: int, n_bytes: int, sha256_hex: str) -> str:
    group_a_csv = ",".join(V10B_GROUP_A_ARMS)
    group_bc_csv = ",".join(V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS)
    tar_name = tar_out.name
    return f"""# V10-B Colab G4 (RTX PRO 6000 Blackwell, `sm_120`) 一键启动说明

- **压缩包路径**：`{tar_out}`
- **包含文件数**：`{n_files}` 个最小自包含 `.py` 模块（零测试/零外部脚本/零密钥）
- **体积 / SHA-256**：`{n_bytes:,} B` / `{sha256_hex}`

---

## 1. 单卡 G4 满血 12 臂一键启动（上传 `{tar_name}` 到 `/content/` 后直接运行）

```bash
mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
cd /content/agi
python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode run
```

或在 Colab Notebook Cell 中直接运行：

```python
!mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
%cd /content/agi
!python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode run
```

---

## 2. 双卡 G4 `6 + 6` 并行切分（推荐：若抓到 2 台 G4 同时跑！）

**G4 #1（A 组 6 臂，`typed` 主战表）：**
```bash
mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
cd /content/agi
V10B_G4_ARMS="{group_a_csv}" python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode run
```

**G4 #2（B 组 4 臂单类增量 + C 组 2 臂 `full_perm`）：**
```bash
mkdir -p /content/agi && tar -xzf /content/{tar_name} -C /content/agi
cd /content/agi
V10B_G4_ARMS="{group_bc_csv}" python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode run
```

> 快捷别名同样可用：`V10B_G4_ARMS="half1"`（等价 A 组 6 臂）、`V10B_G4_ARMS="half2"`（等价 B+C 组 6 臂）。

---

## 3. 默认满血环境变量（均可按需覆盖）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `V10B_G4_ARMS` | 全部 12 臂 | 逗号分隔臂名或 `all / half1 / half2 / group_a / group_b / group_c` |
| `V10B_G4_EVO_GENS` | `360` | 进化代数（每臂自动保存 `_gen<G>_state.pt` 断点续跑） |
| `V10B_G4_N_POP` | `192` | 种群大小（4-Island `meta4i_v3`） |
| `V10B_G4_ERA_LEN` | `2400` | 训练视界长度 |
| `V10B_G4_SEEDS` | `0` | 逗号分隔训练种子，例如 `0` 或 `0,1` |
| `V10B_G4_WORLD` | `ep3_a4` | 训练主世界 |
| `V10B_G4_GPU_PROFILE` | `auto` | `auto / sm89 / sm120` |
| `V10B_G4_TOP_K_EXTRA` | `3` | 自动挑选 `MIX-2400` 前 K 名补跑 `mirror_a4` / `mirror_b4` / `384,768,1152` 扩脑 |
| `V10B_G4_BACKUP_DIR` | `auto` | 挂载 Google Drive 时自动原子备份至 `/content/drive/MyDrive/agi_v10b_runs` |

---

## 4. 仅跑 Stage 0 硬门禁预检 / 断点续跑

- 仅跑 Stage 0 预检：
  ```bash
  python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode preflight
  ```
- 断线重连后原地续跑（自动跳过已完成的 `<arm>_s<seed>.pt` / `<arm>_s<seed>_results.json`，未完成臂自动从 `<arm>_s<seed>_gen*_state.pt` 续训）：
  ```bash
  python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode run
  ```

---

## 5. 产出文件清单（默认落盘于 `/content/agi/data/celltype-graph/v0_g4_runs`）

- 每臂：`<arm>_s<seed>.pt`、`<arm>_s<seed>_gen<G>_state.pt`、`<arm>_s<seed>_results.json`、`<arm>_s<seed>.log`
- Top-3 附加考场：`<arm>_s<seed>_extra_exams.json`（含 `mirror_a4`、`mirror_b4` 内部 SNR、`N in {{384, 768, 1152}}` 扩脑）
- 统一总账：`celltype_v0_g4_summary.json`、`stage0_preflight.json`、`/content/celltype_v0_g4_results.tar.gz`、`/content/celltype_v0_g4_status.json`
"""


def _pack_g4_bundle(repo_root: Path, tar_out: Path) -> dict[str, Any]:
    all_rel = _collect_minimal_v10b_files(repo_root)
    tar_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_out.parent / f".{tar_out.name}.{os.getpid()}.tmp"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for rel in all_rel:
            src = repo_root / rel
            if src.is_file():
                tf.add(src, arcname=rel)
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

    manifest_path = tar_out.parent / "celltype_v0_g4_pack_manifest.json"
    manifest = {
        "tar_path": str(tar_out),
        "launch_guide": str(guide_path),
        "n_files": len(all_rel),
        "size_bytes": n_bytes,
        "sha256": sha,
        "files": all_rel,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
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
                return drive_root / "agi_v10b_runs"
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
                    or ("MIX-" in line)
                    or ("node_frac" in line)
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
# Metric Extraction & Unified Summary Helpers
# ---------------------------------------------------------------------------

def _extract_primary_score(res: dict[str, Any], world_tag: str = "ep3_a4") -> float:
    """Extract canonical MIX-2400 (or commit_acc) scalar from an arm results dict."""
    primary_key = "mix_exam_acc" if str(world_tag) == "ep3_a4" else "commit_acc"
    for k_direct in ("mix_2400", "MIX_2400", primary_key):
        v = res.get(k_direct)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            return float(v)
    for blk_name in ("eval_2400", "summary_2400", "eval2400"):
        blk = res.get(blk_name)
        if isinstance(blk, dict):
            if "summary" in blk and isinstance(blk["summary"], dict):
                blk = blk["summary"]
            for mk in (primary_key, "mix_exam_acc", "commit_acc", "overall_acc"):
                mv = blk.get(mk)
                if isinstance(mv, dict) and "mean" in mv:
                    return float(mv["mean"])
                if isinstance(mv, (int, float)) and math.isfinite(float(mv)):
                    return float(mv)
    return float("-inf")


def _extract_metric_from_summary(blk: Any, metric: str, default: float | None = None) -> float | None:
    if not isinstance(blk, dict):
        return default
    if "summary" in blk and isinstance(blk["summary"], dict):
        blk = blk["summary"]
    val = blk.get(metric)
    if isinstance(val, dict) and "mean" in val:
        return float(val["mean"])
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return float(val)
    return default


def _build_unified_summary(
    *,
    runs_dir: Path,
    arms: list[str],
    seeds: list[int],
    world_tag: str,
    input_mode: str,
    gpu_banner: str,
    gpu_profile: str,
    evo_gens: int,
    n_pop: int,
    era_len: int,
    n_mid: int,
    scale_mids: list[int],
    top_k_extra: int,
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
    top3_extra_exams: dict[str, Any] = {}

    for arm in arms:
        seed_entries: dict[str, Any] = {}
        m24_vals: list[float] = []
        m12_vals: list[float] = []
        sw24_vals: list[float] = []
        best_seed: int | None = None
        best_m24 = float("-inf")

        for s in seeds:
            rp = arm_results_path(runs_dir, arm, s)
            if not rp.is_file():
                continue
            rdata = json.loads(rp.read_text(encoding="utf-8"))
            m24 = _extract_primary_score(rdata, world_tag=world_tag)
            m12 = _extract_metric_from_summary(
                rdata.get("eval_1200") or rdata.get("summary_1200"),
                "mix_exam_acc" if world_tag == "ep3_a4" else "commit_acc",
            )
            sw24 = _extract_metric_from_summary(
                rdata.get("eval_2400") or rdata.get("summary_2400"),
                "ep_switch_acc",
            )
            if math.isfinite(m24):
                m24_vals.append(m24)
                if m24 > best_m24:
                    best_m24 = m24
                    best_seed = s
            if m12 is not None:
                m12_vals.append(m12)
            if sw24 is not None:
                sw24_vals.append(sw24)

            seed_entries[str(s)] = rdata
            ep = arm_extra_path(runs_dir, arm, s)
            if ep.is_file():
                top3_extra_exams[f"{arm}_s{s}"] = json.loads(ep.read_text(encoding="utf-8"))

        if not seed_entries:
            continue

        mean_m24 = sum(m24_vals) / len(m24_vals) if m24_vals else float("nan")
        mean_m12 = sum(m12_vals) / len(m12_vals) if m12_vals else None
        mean_sw24 = sum(sw24_vals) / len(sw24_vals) if sw24_vals else None
        rep_data = seed_entries[str(best_seed if best_seed is not None else seeds[0])]
        abl = rep_data.get("ablations_2400") or rep_data.get("ablations") or {}
        dev_stats = rep_data.get("dev_stats") or {}
        anatomy = {
            "node_frac": rep_data.get("node_frac", dev_stats.get("node_frac")),
            "edge_frac": rep_data.get("edge_frac", dev_stats.get("edge_frac")),
            "ctx_zone_types": rep_data.get("ctx_zone_types", dev_stats.get("ctx_zone_types")),
            "obs_zone_types": rep_data.get("obs_zone_types", dev_stats.get("obs_zone_types")),
        }

        per_arm[arm] = {
            "best_seed": best_seed,
            "mix_2400_mean": round(mean_m24, 5) if math.isfinite(mean_m24) else None,
            "mix_1200_mean": round(mean_m12, 5) if mean_m12 is not None else None,
            "ep_switch_2400_mean": round(mean_sw24, 5) if mean_sw24 is not None else None,
            "per_seed": seed_entries,
        }
        leaderboard.append(
            {
                "arm": arm,
                "best_seed": best_seed,
                "mix_2400": round(mean_m24, 5) if math.isfinite(mean_m24) else None,
                "mix_1200": round(mean_m12, 5) if mean_m12 is not None else None,
                "ep_switch_2400": round(mean_sw24, 5) if mean_sw24 is not None else None,
                "ablations_summary": {
                    k: (
                        {kk: vv for kk, vv in v.items() if kk in ("mix_exam_acc", "commit_acc", "delta", "p_exact", "dead_motor_frac")}
                        if isinstance(v, dict)
                        else v
                    )
                    for k, v in abl.items()
                },
                "anatomy": anatomy,
            }
        )

    leaderboard.sort(
        key=lambda row: (
            row["mix_2400"] if row["mix_2400"] is not None else -1e9,
            row["mix_1200"] if row["mix_1200"] is not None else -1e9,
        ),
        reverse=True,
    )
    for rank_i, row in enumerate(leaderboard, start=1):
        row["rank"] = rank_i

    return {
        "schema": "v10b_g4_summary_v1",
        "config": {
            "gpu": gpu_banner,
            "gpu_profile": gpu_profile,
            "world": world_tag,
            "input_mode": input_mode,
            "arms": arms,
            "seeds": seeds,
            "evo_gens": int(evo_gens),
            "n_pop": int(n_pop),
            "era_len": int(era_len),
            "n_mid": int(n_mid),
            "scale_mids": list(scale_mids),
            "top_k_extra": int(top_k_extra),
            "total_wall_sec": round(float(wall_sec), 2),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "stage0_preflight": preflight_data,
        "leaderboard": leaderboard,
        "top3_extra_exams": top3_extra_exams,
        "per_arm": per_arm,
    }


def _format_leaderboard_lines(summary: dict[str, Any]) -> list[str]:
    lines = [
        "=== V10-B G4 LEADERBOARD (sorted by MIX-2400) ===",
        f"{'Rank':<5} {'Arm':<20} {'MIX-2400':>9} {'MIX-1200':>9} {'Switch24':>9} {'OmitSens':>9} {'NoPlast':>9}",
        "-" * 76,
    ]
    for row in summary.get("leaderboard", []):
        m24 = row.get("mix_2400")
        m12 = row.get("mix_1200")
        sw = row.get("ep_switch_2400")
        abl = row.get("ablations_summary", {})
        os_blk = abl.get("omit_sens", {})
        np_blk = abl.get("no_plast", {})
        os_v = os_blk.get("mix_exam_acc", os_blk.get("commit_acc")) if isinstance(os_blk, dict) else os_blk
        np_v = np_blk.get("mix_exam_acc", np_blk.get("commit_acc")) if isinstance(np_blk, dict) else np_blk

        def _fmt(x: Any) -> str:
            return f"{float(x):.4f}" if isinstance(x, (int, float)) and math.isfinite(float(x)) else "   n/a "

        lines.append(
            f"#{row.get('rank', 0):<4} {row['arm']:<20} {_fmt(m24):>9} {_fmt(m12):>9} {_fmt(sw):>9} {_fmt(os_v):>9} {_fmt(np_v):>9}"
        )
    extra = summary.get("top3_extra_exams", {})
    if extra:
        lines.append("=== TOP-3 EXTRA EXAMS (mirror_a4 / mirror_b4 SNR / N={384,768,1152}) ===")
        for key, ex in extra.items():
            ma4 = ex.get("mirror_a4", {})
            mb4 = ex.get("mirror_b4", {})
            sc = ex.get("brain_scaling", {})
            sc_str = ", ".join(f"N={k}:{v.get('mix_2400', float('nan')):.4f}" for k, v in sc.items() if isinstance(v, dict))
            lines.append(
                f"  {key}: mirror_a4={ma4.get('acc_2400', float('nan')):.4f} | "
                f"mirror_b4={mb4.get('acc_2400', float('nan')):.4f} (SNR={mb4.get('internal_snr', float('nan')):.3f}) | "
                f"scale=[{sc_str}]"
            )
    return lines


# ---------------------------------------------------------------------------
# Worker Subprocess Entrypoints (Stage 0 Preflight, Train+Eval One Arm, Extra Exams)
# ---------------------------------------------------------------------------

def _measure_mirror_b4_internal_snr(
    *,
    genome: Any,
    stream: Any,
    readout: str,
    allowed_types: tuple[int, ...],
    n_mid: int,
    input_mode: str,
    chunk_trials: int | None,
    gpu_profile: str,
    device: Any,
) -> dict[str, Any]:
    """Measure synaptic & functional internal SNR on `mirror_b4` (3 active signal ports vs 13 noise-sea ports)."""
    import torch
    from experiments.celltype_graph import celltype_v0_model as v10b

    n_w = int(stream.b_unit)
    g_can = v10b.canonicalize_nuclei_by_x(genome.to(device=device, dtype=torch.float32))
    g_bat = g_can[None, :].expand(n_w, v10b.V10B_DIM).contiguous()
    b_seeds = [90_000 + w for w in range(n_w)]

    dev_b = v10b.develop_v10b_batch(
        g_bat,
        birth_seeds=b_seeds,
        n_mid=int(n_mid),
        readout=readout,
        allowed_types=allowed_types,
        device=device,
    )
    out_full = v10b.run_v10b_rollout(
        dev_b,
        stream,
        plastic=True,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend="auto",
    )

    # Identify exact 3 active physical sensory ports per world in final era (era 2)
    w_ref = stream.world_ref
    port_perm = w_ref.port_perm.to(device=device, dtype=torch.long)     # (n_w, 16)
    ports_tbl = w_ref._ports_tbl.to(device=device, dtype=torch.long)    # (n_w, 3, 3)
    inv_perm = torch.argsort(port_perm, dim=1)                          # (n_w, 16)
    active_phys = torch.gather(inv_perm, 1, ports_tbl[:, 2, :])         # (n_w, 3)
    sig_port_mask = torch.zeros((n_w, v10b.P_DIM), dtype=torch.bool, device=device)
    sig_port_mask.scatter_(1, active_phys, True)

    # (1) Synaptic / Weight internal SNR on sensory -> middle incoming synapses
    nb_mid = dev_b["nb_pk"][:, :n_mid, :]                               # (n_w, n_mid, 12)
    src_idx = nb_mid & 0xFFF
    is_sens = src_idx < v10b.P_DIM
    src_safe = src_idx.clamp(0, v10b.P_DIM - 1).reshape(n_w, -1)
    is_sig_edge = is_sens & sig_port_mask.gather(1, src_safe).reshape(n_w, n_mid, v10b.K_IN)
    is_noise_edge = is_sens & (~is_sig_edge)

    w0_mid = dev_b["W0"][:, :n_mid, :]
    wa_mid = out_full["W"][:, :n_mid, :]
    w0_sq = w0_mid * w0_mid
    wa_sq = wa_mid * wa_mid
    dw_sq = (wa_mid - w0_mid) ** 2

    def _edge_ratio(sq_t: Any) -> float:
        sig_cnt = int(is_sig_edge.sum().item())
        noi_cnt = int(is_noise_edge.sum().item())
        if sig_cnt == 0 or noi_cnt == 0:
            return float("nan")
        e_sig = float(sq_t[is_sig_edge].mean().item())
        e_noi = float(sq_t[is_noise_edge].mean().item())
        return e_sig / max(1e-12, e_noi)

    w_snr_lin = _edge_ratio(wa_sq)
    dw_snr_lin = _edge_ratio(dw_sq)
    w0_snr_lin = _edge_ratio(w0_sq)

    # (2) Functional internal activity SNR: frozen adult brain probed with signal-only vs noise-only sensory input
    k_probe = min(64, int(stream.total_ticks))
    ks = int(stream.total_ticks) - k_probe
    obs_slice = stream.obs_unit[ks:]
    tgt_slice = stream.target_unit[ks:]
    rdy_slice = stream.ready_unit[ks:]
    ph_slice = stream.phase_unit[ks:]

    sig_f = sig_port_mask.to(dtype=obs_slice.dtype)[None, :, :]
    noi_f = (~sig_port_mask).to(dtype=obs_slice.dtype)[None, :, :]

    st_sig = v10b.V10BStream(
        **{
            **stream.__dict__,
            "total_ticks": k_probe,
            "obs_unit": (obs_slice * sig_f).contiguous(),
            "target_unit": tgt_slice.contiguous(),
            "ready_unit": rdy_slice.contiguous(),
            "phase_unit": ph_slice.contiguous(),
        }
    )
    st_noi = v10b.V10BStream(
        **{
            **stream.__dict__,
            "total_ticks": k_probe,
            "obs_unit": (obs_slice * noi_f).contiguous(),
            "target_unit": tgt_slice.contiguous(),
            "ready_unit": rdy_slice.contiguous(),
            "phase_unit": ph_slice.contiguous(),
        }
    )
    dev_adult = dict(dev_b)
    dev_adult["W0"] = out_full["W"].detach().contiguous()

    r_sig = v10b.run_v10b_rollout(
        dev_adult,
        st_sig,
        plastic=False,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend="auto",
    )
    r_noi = v10b.run_v10b_rollout(
        dev_adult,
        st_noi,
        plastic=False,
        input_mode=input_mode,
        record_traces=False,
        return_state=True,
        chunk_trials=chunk_trials,
        gpu_profile=gpu_profile,
        backend="auto",
    )
    h_sig_e = float((r_sig["h"][:, :n_mid] ** 2).mean().item())
    h_noi_e = float((r_noi["h"][:, :n_mid] ** 2).mean().item())
    u_sig_e = float((r_sig["u"][:, :n_mid] ** 2).mean().item())
    u_noi_e = float((r_noi["u"][:, :n_mid] ** 2).mean().item())

    act_raw_lin = h_sig_e / max(1e-12, h_noi_e)
    act_pp_lin = (h_sig_e / 3.0) / max(1e-12, h_noi_e / 13.0)
    u_pp_lin = (u_sig_e / 3.0) / max(1e-12, u_noi_e / 13.0)

    def _to_db(x: float) -> float:
        return round(10.0 * math.log10(max(1e-12, x)), 4) if math.isfinite(x) else float("nan")

    return {
        "internal_snr": round(act_pp_lin, 5),
        "internal_snr_db": _to_db(act_pp_lin),
        "activity_snr_raw": round(act_raw_lin, 5),
        "activity_snr_raw_db": _to_db(act_raw_lin),
        "u_snr_per_port": round(u_pp_lin, 5),
        "u_snr_per_port_db": _to_db(u_pp_lin),
        "weight_snr_linear": round(w_snr_lin, 5),
        "weight_snr_db": _to_db(w_snr_lin),
        "delta_w_snr_linear": round(dw_snr_lin, 5),
        "delta_w_snr_db": _to_db(dw_snr_lin),
        "birth_w_snr_linear": round(w0_snr_lin, 5),
        "h_sig_energy": round(h_sig_e, 6),
        "h_noise_energy": round(h_noi_e, 6),
    }


def _run_stage0_preflight_worker(
    *,
    world_tag: str,
    input_mode: str,
    gpu_profile: str,
    max_d_ticks: int,
    scale_mids: list[int],
    out_json: Path,
) -> dict[str, Any]:
    """Run all 6 Stage 0 hard gates and fail fast on any violation."""
    import torch
    from experiments.celltype_graph import celltype_v0_model as v10b
    from experiments.celltype_graph import celltype_v0_kernel as k10b

    assert torch.cuda.is_available(), "Stage 0 preflight requires a CUDA GPU"
    device = torch.device("cuda")
    k10b.enforce_pure_fp32()
    props = torch.cuda.get_device_properties(0)
    t0 = time.perf_counter()

    print(
        f"[STAGE0] GPU={props.name} sm_{props.major}{props.minor} "
        f"SMs={props.multi_processor_count} VRAM={props.total_memory / (1024**3):.1f}GB "
        f"profile={gpu_profile} max_d_ticks={max_d_ticks}",
        flush=True,
    )

    report: dict[str, Any] = {
        "status": "running",
        "gpu": f"{props.name} (sm_{props.major}{props.minor})",
        "sm": f"sm_{props.major}{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": round(float(props.total_memory) / (1024.0**3), 2),
        "gpu_profile": gpu_profile,
        "gates": {},
    }

    # Gate 1: Explicit CUDA zero-spill & register/SMEM audit across all scale_mids x 3 readouts x plastic
    kernel_attrs: dict[str, Any] = {}
    for n_mid in scale_mids:
        for ro_name, ro_id in v10b.READOUT_MAP.items():
            for pl in (True, False):
                attrs = k10b.get_v10b_kernel_attrs(
                    n_mid=int(n_mid),
                    readout_mode=int(ro_id),
                    plastic=pl,
                    device=device,
                )
                spill = int(attrs.get("local_spill_bytes", -1))
                regs = int(attrs.get("num_regs", -1))
                smem = int(attrs.get("shared_bytes", attrs.get("shared_size_bytes", -1)))
                occ = int(attrs.get("active_blks_per_sm", 0))
                key = f"n{n_mid}_{ro_name}_pl{int(pl)}"
                kernel_attrs[key] = {
                    "num_regs": regs,
                    "shared_bytes": smem,
                    "local_spill_bytes": spill,
                    "active_blks_per_sm": occ,
                }
                print(
                    f"[STAGE0] kernel {key}: regs={regs} smem={smem}B spill={spill}B occ={occ}blk/SM",
                    flush=True,
                )
                assert spill == 0, f"Stage 0 FAIL: non-zero local spill ({spill} B) for {key}!"
                assert 0 < regs <= 255, f"Stage 0 FAIL: invalid reg count ({regs}) for {key}!"
                assert occ >= 1, f"Stage 0 FAIL: zero active blocks/SM for {key}!"
    report["gates"]["cuda_zero_spill"] = {"pass": True, "kernels": kernel_attrs}

    # Gate 2: Full PyTorch vs CUDA parity across all 3 readouts x all ablations + chunk + scale_mids
    parity_res = k10b.verify_v10b_cuda_parity(
        device=device,
        n_mids=tuple(int(x) for x in scale_mids),
        verbose=True,
    )
    assert int(parity_res.get("max_hit_diff", 1)) == 0, f"Stage 0 FAIL: CUDA parity hit_diff={parity_res}"
    assert float(parity_res.get("max_diff", 1.0)) < 2e-5, f"Stage 0 FAIL: CUDA parity max_diff={parity_res}"
    report["gates"]["pytorch_cuda_parity"] = {
        "pass": True,
        "max_hit_diff": int(parity_res["max_hit_diff"]),
        "max_diff": float(parity_res["max_diff"]),
        "n_cases": len(parity_res.get("cases", [])),
    }

    # Gate 3..6: Core preflight (zero-degeneracy, canonicalize, dark=0.0, tax_neg005, dual_perm==0.0, scale 384/768/1152)
    core_pf = v10b.preflight_verify_v10b(
        device=device,
        world_tag=world_tag,
        input_mode=input_mode,
        gpu_profile=gpu_profile,
        check_cuda_parity=True,
    )
    for ro_name, pinfo in core_pf.get("readouts", {}).items():
        assert int(pinfo["dp_hit"]) == 0, f"Stage 0 FAIL: dual_perm hit_diff != 0 on {ro_name}: {pinfo}"
        assert float(pinfo["dp_h"]) == 0.0 and float(pinfo["dp_w"]) == 0.0, (
            f"Stage 0 FAIL: dual_perm drift != 0.0 on {ro_name}: {pinfo}"
        )
    report["gates"]["core_invariants"] = core_pf

    report["status"] = "passed"
    report["wall_sec"] = round(time.perf_counter() - t0, 2)
    _atomic_write_json(out_json, report)
    print(f"[STAGE0] ALL 6 HARD GATES PASSED in {report['wall_sec']:.1f}s -> {out_json}", flush=True)
    return report


def _run_train_one_worker(
    *,
    arm: str,
    seed: int,
    world_tag: str,
    input_mode: str,
    gpu_profile: str,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    era_len: int,
    n_mid: int,
    max_d_ticks: int,
    chunk_trials: int,
    log_every: int,
    runs_dir: Path,
    force: bool,
) -> None:
    import torch
    from experiments.celltype_graph import celltype_v0_model as v10b

    assert torch.cuda.is_available(), "Training requires CUDA GPU"
    device = torch.device("cuda")
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = arm_ckpt_path(runs_dir, arm, seed)
    state_p = arm_state_path(runs_dir, arm, seed, evo_gens)

    if not force and _is_valid_ckpt(ckpt_p):
        print(f"[SKIP] Existing completed checkpoint {ckpt_p}", flush=True)
        return

    if not force and state_p.is_file() and state_p.stat().st_size > 0:
        print(f"[RESUME] Resuming {arm}_s{seed} from {state_p}", flush=True)

    g_champ, tlog = v10b.train_v10b_arm(
        arm=arm,
        world_tag=world_tag,
        train_seed=int(seed),
        evo_gens=int(evo_gens),
        n_pop=int(n_pop),
        n_dev=int(n_dev),
        n_mid=int(n_mid),
        era_len=int(era_len),
        max_d_ticks=int(max_d_ticks),
        input_mode=input_mode,
        chunk_trials=(int(chunk_trials) if int(chunk_trials) > 0 else None),
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
        state_out=state_p,
        resume=(not force),
        log_every=int(log_every),
    )
    payload = {
        "arm": arm,
        "world_tag": world_tag,
        "input_mode": input_mode,
        "train_seed": int(seed),
        "evo_gens": int(evo_gens),
        "n_pop": int(n_pop),
        "era_len": int(era_len),
        "n_mid": int(n_mid),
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
    world_tag: str,
    input_mode: str,
    gpu_profile: str,
    era_len: int,
    n_mid: int,
    eval_reps: int,
    chunk_trials: int,
    runs_dir: Path,
    force: bool,
) -> None:
    import torch
    from experiments.celltype_graph import celltype_v0_model as v10b

    assert torch.cuda.is_available(), "Evaluation requires CUDA GPU"
    device = torch.device("cuda")
    ckpt_p = arm_ckpt_path(runs_dir, arm, seed)
    res_p = arm_results_path(runs_dir, arm, seed)
    if not force and _is_valid_results_json(res_p):
        print(f"[SKIP] Existing completed results {res_p}", flush=True)
        return
    assert ckpt_p.is_file(), f"Missing checkpoint for evaluation: {ckpt_p}"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    genome = ck["genome"].to(dtype=torch.float32)

    era_long = int(era_len)
    era_short = min(1200, era_long)
    res = v10b.evaluate_v10b_full(
        genome=genome,
        arm=arm,
        world_tag=world_tag,
        eval_seeds=v10b.EVAL_WORLD_SEEDS,
        eval_reps=int(eval_reps),
        n_mid=int(n_mid),
        era_short=era_short,
        era_long=era_long,
        input_mode=input_mode,
        seed_tag=int(seed),
        chunk_trials=(int(chunk_trials) if int(chunk_trials) > 0 else None),
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
    )
    res["arm"] = arm
    res["train_seed"] = int(seed)
    res["ckpt_path"] = str(ckpt_p)
    res["train_log"] = ck.get("tlog", {})
    _atomic_write_json(res_p, res)
    m24 = _extract_primary_score(res, world_tag=world_tag)
    m12 = _extract_metric_from_summary(
        res.get("eval_1200"),
        "mix_exam_acc" if world_tag == "ep3_a4" else "commit_acc",
    )
    print(
        f"Saved {arm}_s{seed} results to {res_p} "
        f"(MIX-1200={m12 if m12 is not None else float('nan'):.4f}, MIX-2400={m24:.4f})",
        flush=True,
    )


def _run_extra_one_worker(
    *,
    arm: str,
    seed: int,
    world_tag: str,
    input_mode: str,
    gpu_profile: str,
    era_len: int,
    n_mid: int,
    eval_reps: int,
    chunk_trials: int,
    scale_mids: list[int],
    runs_dir: Path,
    force: bool,
) -> None:
    """Run Top-3 extra exams: `mirror_a4`, `mirror_b4` (with internal SNR), and `N in {384,768,1152}` scaling."""
    import torch
    from experiments.celltype_graph import celltype_v0_model as v10b

    assert torch.cuda.is_available(), "Extra exams require CUDA GPU"
    device = torch.device("cuda")
    ckpt_p = arm_ckpt_path(runs_dir, arm, seed)
    extra_p = arm_extra_path(runs_dir, arm, seed)
    if not force and _is_valid_extra_json(extra_p):
        print(f"[SKIP] Existing extra exams {extra_p}", flush=True)
        return
    assert ckpt_p.is_file(), f"Missing checkpoint for extra exams: {ckpt_p}"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    genome = ck["genome"].to(dtype=torch.float32)

    cell_mode, readout, port_mode, allowed_types = v10b.parse_v10b_arm(arm)
    ro_name, _, a_ports = v10b.normalize_readout(readout)
    eff_chunk = int(chunk_trials) if int(chunk_trials) > 0 else None
    t0 = time.perf_counter()

    print(
        f"\n=== EXTRA EXAMS [{arm}_s{seed}] ({cell_mode} | {ro_name} | {port_mode}) "
        f"mirror_a4 / mirror_b4 SNR / N={scale_mids} ===",
        flush=True,
    )

    # 1) mirror_a4 (single-episode 20-world blind exam)
    st_ma4 = v10b.build_v10b_stream(
        "mirror_a4",
        v10b.EVAL_WORLD_SEEDS,
        era_len=int(era_len),
        port_mode=port_mode,
        a_ports=a_ports,
        input_mode=input_mode,
        device=device,
    )
    e_ma4 = v10b.eval_v10b_on_stream(
        genome=genome,
        stream=st_ma4,
        readout=ro_name,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        eval_reps=int(eval_reps),
        input_mode=input_mode,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
    )
    e_ma4_np = v10b.eval_v10b_on_stream(
        genome=genome,
        stream=st_ma4,
        readout=ro_name,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        eval_reps=min(2, int(eval_reps)),
        plastic=False,
        input_mode=input_mode,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
    )
    e_ma4_dk = v10b.eval_v10b_on_stream(
        genome=genome,
        stream=st_ma4,
        readout=ro_name,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        eval_reps=1,
        omit_sensory=True,
        input_mode=input_mode,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
    )
    ma4_acc = float(e_ma4["summary"]["commit_acc"]["mean"])
    ma4_res = {
        "era_len": int(era_len),
        "acc_2400": round(ma4_acc, 5),
        "summary": e_ma4["summary"],
        "dead_motor_frac": e_ma4["dead_motor_frac"],
        "no_plast_acc": float(e_ma4_np["summary"]["commit_acc"]["mean"]),
        "omit_sens_acc": float(e_ma4_dk["summary"]["commit_acc"]["mean"]),
    }
    print(
        f"  [mirror_a4] commit_acc={ma4_acc:.4f} | no_plast={ma4_res['no_plast_acc']:.4f} | "
        f"omit_sens={ma4_res['omit_sens_acc']:.4f}",
        flush=True,
    )

    # 2) mirror_b4 (13/16 noise-sea 20-world blind exam + internal SNR)
    st_mb4 = v10b.build_v10b_stream(
        "mirror_b4",
        v10b.EVAL_WORLD_SEEDS,
        era_len=int(era_len),
        port_mode=port_mode,
        a_ports=a_ports,
        input_mode=input_mode,
        device=device,
    )
    e_mb4 = v10b.eval_v10b_on_stream(
        genome=genome,
        stream=st_mb4,
        readout=ro_name,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        eval_reps=int(eval_reps),
        input_mode=input_mode,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
    )
    e_mb4_np = v10b.eval_v10b_on_stream(
        genome=genome,
        stream=st_mb4,
        readout=ro_name,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        eval_reps=min(2, int(eval_reps)),
        plastic=False,
        input_mode=input_mode,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        backend="auto",
        device=device,
    )
    snr_info = _measure_mirror_b4_internal_snr(
        genome=genome,
        stream=st_mb4,
        readout=ro_name,
        allowed_types=allowed_types,
        n_mid=int(n_mid),
        input_mode=input_mode,
        chunk_trials=eff_chunk,
        gpu_profile=gpu_profile,
        device=device,
    )
    mb4_acc = float(e_mb4["summary"]["commit_acc"]["mean"])
    mb4_res = {
        "era_len": int(era_len),
        "acc_2400": round(mb4_acc, 5),
        "summary": e_mb4["summary"],
        "dead_motor_frac": e_mb4["dead_motor_frac"],
        "no_plast_acc": float(e_mb4_np["summary"]["commit_acc"]["mean"]),
        **snr_info,
    }
    print(
        f"  [mirror_b4] commit_acc={mb4_acc:.4f} | no_plast={mb4_res['no_plast_acc']:.4f} | "
        f"internal_SNR={mb4_res['internal_snr']:.3f} ({mb4_res['internal_snr_db']:+.2f} dB) | "
        f"W_SNR={mb4_res['weight_snr_linear']:.3f} | dW_SNR={mb4_res['delta_w_snr_linear']:.3f}",
        flush=True,
    )

    # 3) Zero-shot brain scaling N in {384, 768, 1152} on main world (2400 horizon)
    st_scale = v10b.build_v10b_stream(
        world_tag,
        v10b.EVAL_WORLD_SEEDS,
        era_len=int(era_len),
        port_mode=port_mode,
        a_ports=a_ports,
        input_mode=input_mode,
        device=device,
    )
    primary_m = "mix_exam_acc" if str(world_tag) == "ep3_a4" else "commit_acc"
    scale_res: dict[str, Any] = {}
    base_768: float | None = None
    for nm in scale_mids:
        e_nm = v10b.eval_v10b_on_stream(
            genome=genome,
            stream=st_scale,
            readout=ro_name,
            allowed_types=allowed_types,
            n_mid=int(nm),
            eval_reps=int(eval_reps),
            input_mode=input_mode,
            chunk_trials=eff_chunk,
            gpu_profile=gpu_profile,
            backend="auto",
            device=device,
        )
        m_val = float(e_nm["summary"][primary_m]["mean"])
        sw_val = _extract_metric_from_summary(e_nm["summary"], "ep_switch_acc")
        if int(nm) == 768:
            base_768 = m_val
        scale_res[str(int(nm))] = {
            "n_mid": int(nm),
            "mix_2400": round(m_val, 5),
            "ep_switch_2400": round(sw_val, 5) if sw_val is not None else None,
            "dead_motor_frac": e_nm["dead_motor_frac"],
            "node_frac": e_nm["dev_stats"]["node_frac"],
            "edge_frac": e_nm["dev_stats"]["edge_frac"],
            "s_out_min": e_nm["dev_stats"]["s_out_min"],
            "s_to_m_shortcuts": e_nm["dev_stats"]["s_to_m_shortcuts"],
            "summary": e_nm["summary"],
        }
        print(
            f"  [scale N={int(nm):4d}] {primary_m}={m_val:.4f} | dead={e_nm['dead_motor_frac']:.4f} | "
            f"nf={e_nm['dev_stats']['node_frac']}",
            flush=True,
        )
    if base_768 is not None:
        for k_nm, blk in scale_res.items():
            blk["delta_vs_768"] = round(float(blk["mix_2400"]) - base_768, 5)

    extra = {
        "arm": arm,
        "train_seed": int(seed),
        "world_tag": world_tag,
        "readout": ro_name,
        "port_mode": port_mode,
        "mirror_a4": ma4_res,
        "mirror_b4": mb4_res,
        "brain_scaling": scale_res,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(extra_p, extra)
    print(f"Saved {arm}_s{seed} extra exams to {extra_p} (wall={extra['wall_sec']}s)", flush=True)


# ---------------------------------------------------------------------------
# Argument Parsing & Main Orchestrator
# ---------------------------------------------------------------------------

def _build_main_argv() -> list[str] | None:
    is_ipykernel = any("ipykernel" in a for a in sys.argv[:1]) or (
        len(sys.argv) >= 3 and sys.argv[1] == "-f" and "kernel-" in sys.argv[2]
    )
    if not is_ipykernel:
        return None
    return ["--mode", _env_str("V10B_G4_MODE", "run")]


def main() -> None:
    default_runs = (
        "/content/agi/data/celltype-graph/v0_g4_runs"
        if sys.platform != "win32" and Path("/content").is_dir()
        else str(_resolve_repo_root(allow_extract=False) / "data" / "celltype-graph" / "v0_g4_runs")
    )
    default_tar_out = (
        str(DEFAULT_WIN_TAR_OUT)
        if sys.platform == "win32"
        else str(_resolve_repo_root(allow_extract=False) / "data" / "celltype-graph" / "celltype_v0_g4_pack.tar.gz")
    )
    default_results_tar = (
        "/content/celltype_v0_g4_results.tar.gz"
        if sys.platform != "win32" and Path("/content").is_dir()
        else str(Path(default_runs) / "celltype_v0_g4_results.tar.gz")
    )
    default_status_json = (
        "/content/celltype_v0_g4_status.json"
        if sys.platform != "win32" and Path("/content").is_dir()
        else str(Path(default_runs) / "celltype_v0_g4_status.json")
    )

    parser = argparse.ArgumentParser(
        description="Colab RTX PRO 6000 Blackwell (gpu-g4) pack & 12-arm orchestrator for V10-B."
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "pack",
            "preflight",
            "run",
            "train",
            "eval",
            "extra",
            "_worker_train",
            "_worker_eval",
            "_worker_extra",
        ],
    )
    parser.add_argument("--arms", type=str, default=_env_str("V10B_G4_ARMS", ",".join(V10B_ALL_12_ARMS)))
    parser.add_argument("--arm", type=str, default="", help="Single arm for internal worker modes.")
    parser.add_argument("--seed", type=int, default=0, help="Single seed for internal worker modes.")
    parser.add_argument("--seeds", type=str, default=_env_str("V10B_G4_SEEDS", "0"))
    parser.add_argument("--world", type=str, default=_env_str("V10B_G4_WORLD", "ep3_a4"), choices=["ep3_a4", "mirror_a4", "mirror_b4"])
    parser.add_argument("--input-mode", type=str, default=_env_str("V10B_G4_INPUT_MODE", "pulse"), choices=["clamped", "pulse"])
    parser.add_argument("--gpu-profile", type=str, default=_env_str("V10B_G4_GPU_PROFILE", "auto"), choices=["auto", "sm89", "sm120"])
    parser.add_argument("--workers", type=int, default=_env_int("V10B_G4_WORKERS", 1))
    parser.add_argument("--evo-gens", type=int, default=_env_int("V10B_G4_EVO_GENS", 360))
    parser.add_argument("--n-pop", type=int, default=_env_int("V10B_G4_N_POP", 192))
    parser.add_argument("--n-dev", type=int, default=_env_int("V10B_G4_N_DEV", 4))
    parser.add_argument("--era-len", type=int, default=_env_int("V10B_G4_ERA_LEN", 2400))
    parser.add_argument("--n-mid", type=int, default=_env_int("V10B_G4_N_MID", 768))
    parser.add_argument("--max-d-ticks", type=int, default=_env_int("V10B_G4_MAX_D_TICKS", 48))
    parser.add_argument("--chunk-trials", type=int, default=_env_int("V10B_G4_CHUNK_TRIALS", 0))
    parser.add_argument("--eval-reps", type=int, default=_env_int("V10B_G4_EVAL_REPS", 4))
    parser.add_argument("--log-every", type=int, default=_env_int("V10B_G4_LOG_EVERY", 5))
    parser.add_argument("--top-k-extra", type=int, default=_env_int("V10B_G4_TOP_K_EXTRA", 3))
    parser.add_argument("--scale-mids", type=str, default=_env_str("V10B_G4_SCALE_MIDS", "384,768,1152"))
    parser.add_argument("--runs-dir", type=str, default=_env_str("V10B_G4_RUNS_DIR", default_runs))
    parser.add_argument("--tar-out", type=str, default=_env_str("V10B_G4_TAR_OUT", default_tar_out))
    parser.add_argument("--results-tar", type=str, default=_env_str("V10B_G4_RESULTS_TAR", default_results_tar))
    parser.add_argument("--status-json", type=str, default=_env_str("V10B_G4_STATUS_JSON", default_status_json))
    parser.add_argument("--summary-json", type=str, default=_env_str("V10B_G4_SUMMARY_JSON", ""))
    parser.add_argument("--heartbeat-sec", type=int, default=_env_int("V10B_G4_HEARTBEAT_SEC", 15))
    parser.add_argument("--backup-dir", type=str, default=_env_str("V10B_G4_BACKUP_DIR", "auto"))
    parser.add_argument("--force", action="store_true", default=_env_bool("V10B_G4_FORCE", False))
    args = parser.parse_args(_build_main_argv())

    # ------------------------------------------------------------------
    # Mode: pack (CPU-only, clean self-contained minimal tar.gz)
    # ------------------------------------------------------------------
    if args.mode == "pack":
        repo_root = _resolve_repo_root(allow_extract=False)
        tar_out = Path(args.tar_out)
        manifest = _pack_g4_bundle(repo_root, tar_out)
        print(
            f"Packed V10-B G4 bundle: {manifest['tar_path']} "
            f"({manifest['n_files']} .py files, {manifest['size_bytes']:,} B, "
            f"sha256={manifest['sha256'][:16]}...)",
            flush=True,
        )
        print(f"Launch guide written to: {manifest['launch_guide']}", flush=True)
        print(
            "\nOne-click G4 start:\n"
            f"  mkdir -p /content/agi && tar -xzf /content/{tar_out.name} -C /content/agi && "
            "cd /content/agi && python3 -uB -m experiments.celltype_graph.celltype_v0_g4 --mode run",
            flush=True,
        )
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
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            max_d_ticks=args.max_d_ticks,
            scale_mids=scale_mids,
            out_json=runs_dir / "stage0_preflight.json",
        )
        return

    if args.mode == "_worker_train":
        _run_train_one_worker(
            arm=args.arm,
            seed=int(args.seed),
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            evo_gens=int(args.evo_gens),
            n_pop=int(args.n_pop),
            n_dev=int(args.n_dev),
            era_len=int(args.era_len),
            n_mid=int(args.n_mid),
            max_d_ticks=int(args.max_d_ticks),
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
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            era_len=int(args.era_len),
            n_mid=int(args.n_mid),
            eval_reps=int(args.eval_reps),
            chunk_trials=int(args.chunk_trials),
            runs_dir=runs_dir,
            force=bool(args.force),
        )
        return

    if args.mode == "_worker_extra":
        _run_extra_one_worker(
            arm=args.arm,
            seed=int(args.seed),
            world_tag=args.world,
            input_mode=args.input_mode,
            gpu_profile=args.gpu_profile,
            era_len=int(args.era_len),
            n_mid=int(args.n_mid),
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
    arms = parse_v10b_arms_spec(args.arms)
    seeds = parse_int_csv(args.seeds, default=(0,))
    logs_dir = runs_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    master_log = runs_dir / "colab_v10b_g4.log"
    results_tar = Path(args.results_tar)
    status_json = Path(args.status_json)
    summary_json = Path(args.summary_json) if args.summary_json else (runs_dir / "celltype_v0_g4_summary.json")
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
        "world": args.world,
        "input_mode": args.input_mode,
        "gpu_profile": args.gpu_profile,
        "evo_gens": int(args.evo_gens),
        "n_pop": int(args.n_pop),
        "era_len": int(args.era_len),
        "n_mid": int(args.n_mid),
        "top_k_extra": int(args.top_k_extra),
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
                        f"[G4 V10-B heartbeat] elapsed={now - t_start:.0f}s active={hb_state['active']}",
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
                f"Colab G4 V10-B Orchestrator | mode={args.mode} | ({gpu_banner}) | workers={args.workers} | "
                f"profile={args.gpu_profile} | gens={args.evo_gens} | pop={args.n_pop} | era={args.era_len} | "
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
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v0_g4",
                    "--mode", "preflight",
                    "--world", args.world,
                    "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--max-d-ticks", str(args.max_d_ticks),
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
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v0_g4",
                    "--mode", "_worker_train",
                    "--arm", arm,
                    "--seed", str(seed),
                    "--world", args.world,
                    "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--evo-gens", str(args.evo_gens),
                    "--n-pop", str(args.n_pop),
                    "--n-dev", str(args.n_dev),
                    "--era-len", str(args.era_len),
                    "--n-mid", str(args.n_mid),
                    "--max-d-ticks", str(args.max_d_ticks),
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
                job_id = f"eval_{arm}_s{seed}"
                if not args.force and _is_valid_results_json(res_p):
                    _log(f"SKIP {job_id}: existing valid results {res_p}", mfp, io_lock)
                    return
                cmd = [
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v0_g4",
                    "--mode", "_worker_eval",
                    "--arm", arm,
                    "--seed", str(seed),
                    "--world", args.world,
                    "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--era-len", str(args.era_len),
                    "--n-mid", str(args.n_mid),
                    "--eval-reps", str(args.eval_reps),
                    "--chunk-trials", str(args.chunk_trials),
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
                    sys.executable, "-uB", "-m", "experiments.celltype_graph.celltype_v0_g4",
                    "--mode", "_worker_extra",
                    "--arm", arm,
                    "--seed", str(seed),
                    "--world", args.world,
                    "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--era-len", str(args.era_len),
                    "--n-mid", str(args.n_mid),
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

            # 2. Main Queue: Train (+ Immediate Full Eval in `--mode run`)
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

            # 3. Top-3 Extra Exams (`mirror_a4`, `mirror_b4` SNR, `N in {384,768,1152}`)
            if args.mode in ("run", "extra") and int(args.top_k_extra) > 0:
                prelim = _build_unified_summary(
                    runs_dir=runs_dir,
                    arms=arms,
                    seeds=seeds,
                    world_tag=args.world,
                    input_mode=args.input_mode,
                    gpu_banner=gpu_banner,
                    gpu_profile=args.gpu_profile,
                    evo_gens=int(args.evo_gens),
                    n_pop=int(args.n_pop),
                    era_len=int(args.era_len),
                    n_mid=int(args.n_mid),
                    scale_mids=scale_mids,
                    top_k_extra=int(args.top_k_extra),
                    wall_sec=time.perf_counter() - t_start,
                )
                ranked = [
                    r for r in prelim["leaderboard"]
                    if r.get("best_seed") is not None and r.get("mix_2400") is not None
                ]
                winners = ranked[: int(args.top_k_extra)]
                _log(
                    "TOP-K WINNERS FOR EXTRA EXAMS: "
                    + ", ".join(f"#{w['rank']} {w['arm']}_s{w['best_seed']} (MIX-2400={w['mix_2400']:.4f})" for w in winners),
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

            # 4. Write Final Unified Summary (`celltype_v0_g4_summary.json`)
            final_summary = _build_unified_summary(
                runs_dir=runs_dir,
                arms=arms,
                seeds=seeds,
                world_tag=args.world,
                input_mode=args.input_mode,
                gpu_banner=gpu_banner,
                gpu_profile=args.gpu_profile,
                evo_gens=int(args.evo_gens),
                n_pop=int(args.n_pop),
                era_len=int(args.era_len),
                n_mid=int(args.n_mid),
                scale_mids=scale_mids,
                top_k_extra=int(args.top_k_extra),
                wall_sec=time.perf_counter() - t_start,
            )
            _atomic_write_json(runs_dir / "celltype_v0_g4_summary.json", final_summary)
            if summary_json.resolve() != (runs_dir / "celltype_v0_g4_summary.json").resolve():
                _atomic_write_json(summary_json, final_summary)

            for line in _format_leaderboard_lines(final_summary):
                _log(line, mfp, io_lock)

            with pack_lock:
                status_payload["status"] = "done"
                status_payload["running_jobs"] = []
                status_payload["summary_json"] = str(runs_dir / "celltype_v0_g4_summary.json")
            _snapshot_artifacts(pack_tar=True)
            _log(f"ALL_G4_V10B_JOBS_DONE | summary={runs_dir / 'celltype_v0_g4_summary.json'}", mfp, io_lock)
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
