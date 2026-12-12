"""Multi-seed concurrent T3 suite runner (Colab G4 RTX PRO 6000 188-SM optimized).

Features:
  - Auto-detects recommended seed concurrency (`3` on RTX PRO 6000 sm_120, `2` on A100/L4, `1` on 4060 Ti/T4).
  - Runs 15-variant pure-FP32 NVRTC CUDA parity check & warms shared `.cubin` cache before spawning workers.
  - Schedules `(world, seed)` subprocesses with bounded concurrency and per-job log files.
  - Prints a unified Markdown ablation table matching `runs/README.md` and saves `t3_suite_summary.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t3_nvrtc_kernel as t3_cuda  # noqa: E402


@dataclass(frozen=True)
class SuiteJob:
    world: str
    seed: int
    mode: str
    tag: str
    cmd: list[str]
    log_path: Path
    json_path: Path


def _parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def resolve_jobs_count(jobs_arg: str, *, gpu_profile: str = "auto") -> int:
    """Resolve `--jobs auto|0|<N>` into concrete worker count."""
    s = str(jobs_arg).strip().lower()
    if s in ("", "auto", "0"):
        return int(t3_cuda.recommended_parallel_seeds(gpu_profile=gpu_profile))
    val = int(s)
    if val < 1:
        raise ValueError(f"--jobs must be >= 1 or 'auto', got {jobs_arg!r}")
    return val


def build_suite_jobs(
    *,
    preset: str = "standard",
    optimizer: str = "shade",
    mode: str,
    worlds: list[str],
    seeds: list[int],
    out_dir: Path,
    backend: str,
    gpu_profile: str,
    device: str,
    gens: int,
    n_pop: int,
    era_len: int,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float = -1.0,
    echo_steps: int,
    mid_glob_weight: float,
    raw_bound: float = 0.0,
    val_n: int = 0,
    log_every: int = 0,
    tag_prefix: str = "",
    python_exe: str | None = None,
) -> list[SuiteJob]:
    """Build deterministic list of `(world, seed)` subprocess commands."""
    py = python_exe or sys.executable
    t3_script = str(_LAB_DIR / "t3_slow_vortex.py")
    is_local = preset == "local"
    eff_ksyn = int(k_syn) if int(k_syn) > 0 else (8 if is_local else 32)
    eff_lsyn = float(max_lsyn) if float(max_lsyn) >= 0.0 else (0.15 if is_local else 0.0)
    eff_echo = int(echo_steps) if int(echo_steps) > 0 else (3 if is_local else 2)
    eff_rbound = float(raw_bound) if float(raw_bound) > 0.0 else (5.0 if is_local else 12.0)
    eff_valn = int(val_n) if int(val_n) > 0 else (16 if is_local else 0)
    prefix = tag_prefix.strip() or ("t3_local" if is_local else "t3")

    jobs: list[SuiteJob] = []
    for world in worlds:
        for seed in seeds:
            tag = f"{prefix}_{mode}_{world}_s{seed}"
            cmd = [
                py,
                "-B",
                t3_script,
                "--preset", preset,
                "--optimizer", optimizer,
                "--mode", mode,
                "--world", world,
                "--seed", str(seed),
                "--n-mid", str(n_mid),
                "--k-syn", str(eff_ksyn),
                "--max-d", str(max_d),
                "--max-lsyn", str(eff_lsyn),
                "--echo-steps", str(eff_echo),
                "--mid-glob-weight", str(mid_glob_weight),
                "--raw-bound", str(eff_rbound),
                "--val-n", str(eff_valn),
                "--tag-prefix", prefix,
                "--backend", backend,
                "--gpu-profile", gpu_profile,
                "--device", device,
                "--out-dir", str(out_dir),
            ]
            if gens > 0:
                cmd.extend(["--gens", str(gens)])
            if n_pop > 0:
                cmd.extend(["--n-pop", str(n_pop)])
            if era_len > 0:
                cmd.extend(["--era-len", str(era_len)])
            if log_every > 0:
                cmd.extend(["--log-every", str(log_every)])
            jobs.append(
                SuiteJob(
                    world=world,
                    seed=int(seed),
                    mode=mode,
                    tag=tag,
                    cmd=cmd,
                    log_path=out_dir / f"{tag}.log",
                    json_path=out_dir / f"{tag}.json",
                )
            )
    return jobs


def format_suite_markdown(records: list[dict[str, Any]]) -> str:
    """Format completed T3 JSON checkpoints into a concise Markdown ablation table."""
    header = (
        "| World | Seed | `best_val` | `full_late3` | `frozen` | `no_fwd` | `no_echo` "
        "| `zero_force` | `omit_cue1` | `no_plast` | `shuf_rew` | `curl_rms` | `echo_v_rms` | `wall_sec` |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]

    def _d(ab: dict[str, Any], key: str) -> str:
        if key not in ab:
            return "—"
        dv = ab[key]["delta_vs_full"]
        return f"{dv['diff_mean']:+.4f} (p={dv['p_exact']:.4g})"

    for rec in records:
        cfg = rec.get("config", {})
        tr = rec.get("train", {})
        ab = rec.get("ablations") or {}
        if not ab:
            lines.append(
                f"| `{cfg.get('world', '?')}` | {cfg.get('seed', '?')} | {tr.get('best_val_score', 0.0):.5f} "
                f"| — | — | — | — | — | — | — | — | — | — | {tr.get('train_wall_sec', 0.0):.1f} |"
            )
            continue
        fl = ab["full"]["flow_diag"]
        lines.append(
            f"| `{cfg.get('world', '?')}` | {cfg.get('seed', '?')} "
            f"| {tr.get('best_val_score', 0.0):.5f} "
            f"| {ab['full']['late3_mean_acc']['mean']:.4f} "
            f"| {_d(ab, 'frozen_fluid')} "
            f"| {_d(ab, 'no_fwd_flow')} "
            f"| {_d(ab, 'no_echo')} "
            f"| {_d(ab, 'zero_force')} "
            f"| {_d(ab, 'omit_cue1')} "
            f"| {ab['no_plasticity']['commit_acc']['mean']:.4f} "
            f"| {ab['shuffled_reward']['commit_acc']['mean']:.4f} "
            f"| {fl.get('curl_rms', 0.0):.4f} "
            f"| {fl.get('echo_v_rms', 0.0):.4f} "
            f"| {tr.get('train_wall_sec', 0.0):.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="T3 Concurrent Multi-Seed Suite Runner (Colab G4 / RTX PRO 6000)")
    parser.add_argument("--preset", choices=["standard", "local"], default="standard",
                        help="'standard' or 'local' (Direction 1 anti-shortcut: K=8, max_lsyn=0.15, echo=3, raw_bound=5, val_n=16)")
    parser.add_argument("--optimizer", choices=["shade", "ga"], default="shade",
                        help="Evolution optimizer: 'shade' or 'ga' (Zero-SA, Zero-Score-Prior 4-Island meta4i_v3 GA)")
    parser.add_argument("--mode", choices=["fast", "train"], default="train")
    parser.add_argument("--worlds", type=str, default="mirror_a,mirror_s_long")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--jobs", type=str, default="auto", help="Concurrent seeds ('auto' or '0' = GPU heuristic, or >=1)")
    parser.add_argument("--backend", choices=["auto", "cuda", "pytorch"], default="auto")
    parser.add_argument("--gpu-profile", choices=list(t3_cuda.ALL_T3_GPU_PROFILES), default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs"))
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed jobs whose JSON already contains ablations")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gens", type=int, default=0)
    parser.add_argument("--n-pop", type=int, default=0)
    parser.add_argument("--era-len", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--k-syn", type=int, default=0)
    parser.add_argument("--max-d", type=int, default=24)
    parser.add_argument("--max-lsyn", type=float, default=-1.0)
    parser.add_argument("--echo-steps", type=int, default=0)
    parser.add_argument("--mid-glob-weight", type=float, default=0.0)
    parser.add_argument("--raw-bound", type=float, default=0.0)
    parser.add_argument("--val-n", type=int, default=0)
    parser.add_argument("--tag-prefix", type=str, default="")
    args = parser.parse_args()

    is_local = args.preset == "local"
    eff_ksyn = int(args.k_syn) if int(args.k_syn) > 0 else (8 if is_local else 32)
    eff_lsyn = float(args.max_lsyn) if float(args.max_lsyn) >= 0.0 else (0.15 if is_local else 0.0)
    eff_echo = int(args.echo_steps) if int(args.echo_steps) > 0 else (3 if is_local else 2)
    eff_rbound = float(args.raw_bound) if float(args.raw_bound) > 0.0 else (5.0 if is_local else 12.0)
    eff_valn = int(args.val_n) if int(args.val_n) > 0 else (16 if is_local else 0)
    prefix = args.tag_prefix.strip() or ("t3_local" if is_local else "t3")

    worlds = _parse_csv(args.worlds)
    seeds = [int(s) for s in _parse_csv(args.seeds)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = resolve_jobs_count(args.jobs, gpu_profile=args.gpu_profile)

    jobs = build_suite_jobs(
        preset=args.preset,
        optimizer=args.optimizer,
        mode=args.mode,
        worlds=worlds,
        seeds=seeds,
        out_dir=out_dir,
        backend=args.backend,
        gpu_profile=args.gpu_profile,
        device=args.device,
        gens=args.gens,
        n_pop=args.n_pop,
        era_len=args.era_len,
        n_mid=args.n_mid,
        k_syn=eff_ksyn,
        max_d=args.max_d,
        max_lsyn=eff_lsyn,
        echo_steps=eff_echo,
        mid_glob_weight=args.mid_glob_weight,
        raw_bound=eff_rbound,
        val_n=eff_valn,
        log_every=args.log_every,
        tag_prefix=prefix,
    )

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"=== T3 SUITE ({args.preset.upper()} / {args.optimizer.upper()} / {args.mode.upper()}) | GPU={gpu_label} | jobs={n_jobs} | total_runs={len(jobs)} "
        f"| backend={args.backend} profile={args.gpu_profile} k_syn={eff_ksyn} max_lsyn={eff_lsyn} echo_steps={eff_echo} ===",
        flush=True,
    )

    if args.dry_run:
        for idx, j in enumerate(jobs, 1):
            print(f"[DRY-RUN {idx}/{len(jobs)}] {j.tag}: {' '.join(j.cmd)}", flush=True)
        return

    if (not args.skip_parity) and torch.cuda.is_available() and args.backend in ("auto", "cuda"):
        print("=== Step 1: Running 15-Variant Pure-FP32 Parity Check & Warming Shared NVRTC Cache ===", flush=True)
        p_cmd = [
            sys.executable,
            "-B",
            str(_LAB_DIR / "t3_slow_vortex.py"),
            "--preset", args.preset,
            "--mode", "parity",
            "--n-mid", str(args.n_mid),
            "--k-syn", str(eff_ksyn),
            "--max-d", str(args.max_d),
            "--echo-steps", str(eff_echo),
            "--gpu-profile", args.gpu_profile,
        ]
        subprocess.run(p_cmd, check=True)

    t0 = time.perf_counter()
    pending: list[SuiteJob] = []
    for job in jobs:
        if args.resume and job.json_path.is_file():
            try:
                ex = json.loads(job.json_path.read_text(encoding="utf-8"))
                if ex.get("ablations") is not None:
                    print(f"[SKIP] {job.tag} (completed JSON with ablations already exists)", flush=True)
                    continue
            except Exception:
                pass
        pending.append(job)
    running: list[tuple[SuiteJob, subprocess.Popen[bytes], Any, float]] = []
    failed: list[tuple[str, int]] = []

    while pending or running:
        while pending and len(running) < n_jobs:
            job = pending.pop(0)
            f_log = job.log_path.open("wb")
            proc = subprocess.Popen(job.cmd, stdout=f_log, stderr=subprocess.STDOUT)
            running.append((job, proc, f_log, time.perf_counter()))
            print(f"[LAUNCH] {job.tag} (pid={proc.pid}, active={len(running)}/{n_jobs}) -> {job.log_path}", flush=True)

        time.sleep(1.0)
        still_running: list[tuple[SuiteJob, subprocess.Popen[bytes], Any, float]] = []
        for job, proc, f_log, jt0 in running:
            rc = proc.poll()
            if rc is None:
                still_running.append((job, proc, f_log, jt0))
            else:
                f_log.close()
                dt = time.perf_counter() - jt0
                status = "DONE" if rc == 0 else f"FAIL(rc={rc})"
                print(f"[{status}] {job.tag} in {dt:.1f}s", flush=True)
                if rc != 0:
                    failed.append((job.tag, rc))
        running = still_running

    wall_sec = time.perf_counter() - t0
    if failed:
        raise RuntimeError(f"T3 suite had failed jobs: {failed}")

    records = [json.loads(j.json_path.read_text(encoding="utf-8")) for j in jobs if j.json_path.is_file()]
    md = format_suite_markdown(records)
    print(f"\n=== T3 Suite Summary ({len(records)}/{len(jobs)} jobs, total wall={wall_sec:.1f}s) ===", flush=True)
    print(md, flush=True)

    summary_name = f"{prefix}_suite_summary.json"
    summary_path = out_dir / summary_name
    summary_path.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "jobs": n_jobs,
                "wall_sec": round(wall_sec, 2),
                "markdown": md,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved suite summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
