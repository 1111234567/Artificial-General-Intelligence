"""Multi-GPU / multi-arm concurrent T5 suite runner (AutoDL 2x4090 / SM120 / L4 / 4060 Ti).

Features:
  - Runs Stage 0 pure-FP32 CUDA parity & 0B-spill check (`stage0_preflight.json`), warming `.cubin` cache.
  - Defaults to `--arms lif,postanh --seeds 0 --gens 5120 --n-pop 192 --n-mid 384 --milestones 640,1280,2560,5120`.
  - Dispatches jobs across multiple GPUs cleanly via a thread-safe `CUDA_VISIBLE_DEVICES` slot queue.
  - Aggregates `t5_suite_summary.json` and `README.md` with head-to-head Jerry V5.2 (`+0.0303 @ 5k`, `+0.0398 @ 10k`) comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue as queue_mod
import subprocess
import sys
import threading
import time
from typing import Any

import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t5_nvrtc_kernel as t5_cuda  # noqa: E402


V52_BENCHMARKS: dict[str, str] = {
    "V5.2 LIF @5k": "+0.03030 (in_band=83.97%, 25% lesion=48.5%)",
    "V5.2 PosTanh @5k": "+0.01342",
    "V5.2 LIF @10k": "+0.03980 (in_band=87.82%, 25% lesion=94.26%)",
    "V5.2 PosTanh @10k": "+0.02668",
}


@dataclass(frozen=True)
class T5SuiteJob:
    act: str
    seed: int
    mode: str
    tag: str
    cmd: list[str]
    log_path: Path
    json_path: Path


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_t5_suite_jobs(
    *,
    mode: str,
    arms: list[str],
    seeds: list[int],
    out_dir: Path,
    backend: str = "auto",
    gpu_profile: str = "auto",
    device: str = "auto",
    gens: int = 5120,
    n_pop: int = 192,
    n_dev: int = 4,
    total_ticks: int = 7200,
    n_mid: int = 384,
    milestones: str = "640,1280,2560,5120",
    eval_reps: int = 2,
    log_every: int = 10,
    resume: bool = True,
    python_exe: str | None = None,
) -> list[T5SuiteJob]:
    """Build deterministic `(act, seed)` subprocess commands for T5."""
    py = python_exe or sys.executable
    t5_script = str(_LAB_DIR / "t5_chemfield_brain.py")
    jobs: list[T5SuiteJob] = []
    for act in arms:
        am = str(act).strip().lower()
        for seed in seeds:
            tag = f"t5_fish_{am}_chem3d_s{seed}"
            cmd = [
                py, "-B", t5_script,
                "--mode", mode,
                "--act", am,
                "--seed", str(seed),
                "--gens", str(gens),
                "--n-pop", str(n_pop),
                "--n-dev", str(n_dev),
                "--total-ticks", str(total_ticks),
                "--n-mid", str(n_mid),
                "--milestones", str(milestones),
                "--eval-reps", str(eval_reps),
                "--log-every", str(log_every),
                "--backend", backend,
                "--gpu-profile", gpu_profile,
                "--device", device,
                "--out-dir", str(out_dir),
            ]
            if resume:
                cmd.append("--resume")
            jobs.append(
                T5SuiteJob(
                    act=am,
                    seed=int(seed),
                    mode=mode,
                    tag=tag,
                    cmd=cmd,
                    log_path=out_dir / f"{tag}.log",
                    json_path=out_dir / f"{tag}.json",
                )
            )
    return jobs


def format_t5_suite_markdown(records: list[dict[str, Any]]) -> str:
    """Format completed T5 JSON records into a comparative Markdown report."""
    lines = [
        "# T5 (3D Dual-Channel Chemical Field x 227D 4-GLU) Suite Summary",
        "",
        "## Main Scoreboard (`pond_satiety`, 20 blind seeds `5201..5220`)",
        "",
        "| Arm | Seed | `best_val` | `J_life` | `minEp` | `Flip240` | `InBand%` | `Sel` | `frozen` | `no_diff` | `glob_only` | `no_ch0` | `no_ch1` | `omit_sat` | `omit_int` | `no_plast` | `ab_inh` | `euclid` | `wall_s` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _d(ab: dict[str, Any], k: str) -> str:
        if k not in ab:
            return "—"
        dv = ab[k]["delta_vs_full"]
        return f"{dv['diff_mean']:+.4f} (p={dv['p_exact']:.2g})"

    for rec in records:
        cfg = rec.get("config", {})
        tr = rec.get("train", {})
        ab = (rec.get("final") or {}).get("ablations") or {}
        if not ab or "full" not in ab:
            continue
        f = ab["full"]
        lines.append(
            f"| `{cfg.get('arm', '?')}` | {cfg.get('seed', 0)} "
            f"| {float(tr.get('best_val_score') or 0.0):+.5f} "
            f"| **{f['J_life']['mean']:+.5f}** "
            f"| {f['min_epoch_score']['mean']:+.4f} "
            f"| {f['flip_240']['mean']:+.4f} "
            f"| {100.0 * f['in_band_frac']['mean']:.1f}% "
            f"| {f['satiety_selectivity']['mean']:+.3f} "
            f"| {_d(ab, 'frozen_field')} "
            f"| {_d(ab, 'no_diffusion')} "
            f"| {_d(ab, 'global_mean_only')} "
            f"| {_d(ab, 'no_ch0')} "
            f"| {_d(ab, 'no_ch1')} "
            f"| {_d(ab, 'omit_satiety')} "
            f"| {_d(ab, 'omit_intero')} "
            f"| {_d(ab, 'no_plast')} "
            f"| {_d(ab, 'ablate_inhib')} "
            f"| {_d(ab, 'euclid_topo')} "
            f"| {float(tr.get('train_wall_sec') or 0.0):.1f} |"
        )

    lines.extend([
        "",
        "## Robustness & Reference Baselines (vs Jerry V5.2 `412D`)",
        "",
        "| Arm | Scaling (`N192 / N384 / N768`) | `2x_lifetime` | `25%_lesion` (`ret%`) | Reference Baselines |",
        "|---|---|---|---|---|",
    ])
    for rec in records:
        cfg = rec.get("config", {})
        ext = (rec.get("final") or {}).get("extended") or {}
        sc = ext.get("brain_scaling") or {}
        sc_str = " / ".join(
            f"{sc[k]['J_life']['mean']:+.4f}" if k in sc else "—" for k in ("N192", "N384", "N768")
        )
        lt = ext.get("lifetime_2x") or {}
        lt_str = f"{lt['J_life']['mean']:+.5f}" if "J_life" in lt else "—"
        ls = ext.get("lesion_25pct") or {}
        ls_str = (
            f"{ls['summary']['J_life']['mean']:+.5f} ({ls.get('retention_pct', 0.0):.1f}%)"
            if "summary" in ls
            else "—"
        )
        lines.append(f"| `{cfg.get('arm', '?')}` | {sc_str} | {lt_str} | {ls_str} | V5.2 5k: LIF `+0.03030` / PosTanh `+0.01342` |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="T5 Concurrent Multi-GPU Suite Runner")
    parser.add_argument("--mode", choices=["fast", "train"], default="train")
    parser.add_argument("--arms", type=str, default="lif,postanh")
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--gens", type=int, default=5120)
    parser.add_argument("--n-pop", type=int, default=192)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--total-ticks", type=int, default=7200)
    parser.add_argument("--n-mid", type=int, default=384)
    parser.add_argument("--milestones", type=str, default="640,1280,2560,5120")
    parser.add_argument("--eval-reps", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--jobs", type=str, default="auto")
    parser.add_argument("--gpus", type=str, default="auto")
    parser.add_argument("--backend", choices=["auto", "cuda", "pytorch"], default="auto")
    parser.add_argument("--gpu-profile", type=str, default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs_t5"))
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    arms = _parse_csv(args.arms)
    seeds = [int(s) for s in _parse_csv(args.seeds)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if args.gpus == "auto":
        gpu_ids = [str(i) for i in range(max(1, n_gpus))]
    else:
        gpu_ids = _parse_csv(args.gpus)

    if args.jobs in ("auto", "0"):
        per_gpu = t5_cuda.recommended_parallel_seeds(gpu_profile=args.gpu_profile) if n_gpus > 0 else 1
        n_jobs = max(1, len(gpu_ids) * min(2, per_gpu))
    else:
        n_jobs = max(1, int(args.jobs))

    jobs = build_t5_suite_jobs(
        mode=args.mode,
        arms=arms,
        seeds=seeds,
        out_dir=out_dir,
        backend=args.backend,
        gpu_profile=args.gpu_profile,
        device=args.device,
        gens=args.gens,
        n_pop=args.n_pop,
        n_dev=args.n_dev,
        total_ticks=args.total_ticks,
        n_mid=args.n_mid,
        milestones=args.milestones,
        eval_reps=args.eval_reps,
        log_every=args.log_every,
        resume=bool(args.resume),
    )

    gpu_label = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if n_gpus > 0 else "CPU"
    print(f"=== T5 SUITE ({args.mode.upper()}) | HW={gpu_label} | jobs={n_jobs} | total_runs={len(jobs)} ===", flush=True)
    if args.dry_run:
        for i, j in enumerate(jobs, 1):
            print(f"[DRY-RUN {i}/{len(jobs)}] {j.tag}: {' '.join(j.cmd)}", flush=True)
        return

    if (not args.skip_parity) and n_gpus > 0 and args.backend in ("auto", "cuda"):
        print("=== Stage 0: T5 Pure-FP32 Parity & 0B-Spill Preflight ===", flush=True)
        rep = t5_cuda.verify_t5_cuda_parity(n_mid=args.n_mid, gpu_profile=args.gpu_profile)
        bench = t5_cuda.bench_t5_cuda_gen(act_mode=arms[0], n_mid=args.n_mid, n_pop=args.n_pop, n_dev=args.n_dev, total_ticks=args.total_ticks, gpu_profile=args.gpu_profile)
        pf = {"schema": "thetrybe_t5_stage0_preflight_v1", "status": "passed", "parity": rep, "bench": bench}
        (out_dir / "stage0_preflight.json").write_text(json.dumps(pf, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Parity PASS | gen_sec={bench['gen_sec']}s | est_5120g={bench['est_5120g_min']} min", flush=True)

    pending: list[T5SuiteJob] = []
    for j in jobs:
        if args.resume and j.json_path.is_file():
            try:
                d = json.loads(j.json_path.read_text(encoding="utf-8"))
                if (d.get("final") or {}).get("ablations"):
                    print(f"[SKIP] {j.tag} (completed)", flush=True)
                    continue
            except Exception:
                pass
        pending.append(j)

    slot_q: queue_mod.Queue[str] = queue_mod.Queue()
    for si in range(n_jobs):
        slot_q.put(gpu_ids[si % len(gpu_ids)])

    print_lock = threading.Lock()
    failed: list[tuple[str, int]] = []

    def _run_one(job: T5SuiteJob) -> None:
        gpu_slot = slot_q.get()
        t0 = time.perf_counter()
        env = dict(os.environ)
        if n_gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = gpu_slot
        env["PYTHONUNBUFFERED"] = "1"
        try:
            with print_lock:
                print(f"[LAUNCH GPU={gpu_slot}] {job.tag} -> {job.log_path}", flush=True)
            with job.log_path.open("wb") as lf:
                proc = subprocess.run(job.cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.perf_counter() - t0
            with print_lock:
                if proc.returncode == 0:
                    print(f"[DONE] {job.tag} in {dt:.1f}s", flush=True)
                else:
                    print(f"[FAIL rc={proc.returncode}] {job.tag} ({job.log_path})", flush=True)
                    failed.append((job.tag, proc.returncode))
        finally:
            slot_q.put(gpu_slot)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        list(ex.map(_run_one, pending))

    records: list[dict[str, Any]] = []
    for j in jobs:
        if j.json_path.is_file():
            records.append(json.loads(j.json_path.read_text(encoding="utf-8")))
    md = format_t5_suite_markdown(records)
    (out_dir / "README.md").write_text(md, encoding="utf-8")
    (out_dir / "t5_suite_summary.json").write_text(json.dumps({"records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md, flush=True)
    if failed:
        raise SystemExit(f"T5 suite had failures: {failed}")


if __name__ == "__main__":
    main()
