"""Multi-seed concurrent T4 suite runner (PRO 6000 / L4 / 4060 Ti optimized).

Features:
  - Auto-detects recommended seed concurrency (`3` on RTX PRO 6000 sm_120, `2` on A100/L4, `1` on 4060 Ti/T4).
  - Runs 20-variant pure-FP32 NVRTC CUDA parity check & warms shared `.cubin` cache before spawning workers.
  - Defaults to `ep3_a4`, Option 2 (`k_syn=16, max_lsyn=0.25, mod_steps=3`), `meta4i_v3` GA (`360` gens, `era_len=2400`).
  - Generates `t4_suite_summary.json` and `README.md` inside `--out-dir` cleanly.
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

import t4_nvrtc_kernel as t4_cuda  # noqa: E402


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
        return int(t4_cuda.recommended_parallel_seeds(gpu_profile=gpu_profile))
    val = int(s)
    if val < 1:
        raise ValueError(f"--jobs must be >= 1 or 'auto', got {jobs_arg!r}")
    return val


def build_t4_suite_jobs(
    *,
    mode: str,
    worlds: list[str],
    seeds: list[int],
    input_mode: str = "clamped",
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
    max_lsyn: float,
    mod_steps: int,
    mid_glob_weight: float,
    raw_bound: float,
    val_n: int,
    eval_reps: int = 4,
    eval_2400: bool = True,
    log_every: int = 5,
    tag_prefix: str = "t4",
    python_exe: str | None = None,
) -> list[SuiteJob]:
    """Build deterministic `(world, seed)` subprocess commands for T4."""
    py = python_exe or sys.executable
    t4_script = str(_LAB_DIR / "t4_vascular_router.py")
    jobs: list[SuiteJob] = []
    for world in worlds:
        for seed in seeds:
            tag = f"{tag_prefix}_{mode}_{world}_s{seed}"
            cmd = [
                py,
                "-B",
                t4_script,
                "--mode", mode,
                "--world", world,
                "--input-mode", input_mode,
                "--seed", str(seed),
                "--n-mid", str(n_mid),
                "--k-syn", str(k_syn),
                "--max-d", str(max_d),
                "--max-lsyn", str(max_lsyn),
                "--mod-steps", str(mod_steps),
                "--mid-glob-weight", str(mid_glob_weight),
                "--raw-bound", str(raw_bound),
                "--val-n", str(val_n),
                "--eval-reps", str(eval_reps),
                "--tag-prefix", tag_prefix,
                "--backend", backend,
                "--gpu-profile", gpu_profile,
                "--device", device,
                "--out-dir", str(out_dir),
            ]
            if eval_2400 and mode == "train":
                cmd.append("--eval-2400")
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


def format_t4_suite_markdown(records: list[dict[str, Any]]) -> str:
    """Format completed T4 JSON checkpoints into a Markdown ablation summary table."""
    header = (
        "| World | Seed | `best_val` | `full` | `minEp` | `sw` | `frozen` | `no_rd` "
        "| `no_wr` | `no_mod` | `no_adv` | `omit_ctx` | `omit_cue1` | `no_plast` | `omit_sens` | `wall_sec` |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]

    def _d(ab: dict[str, Any], key: str) -> str:
        if key not in ab:
            return "—"
        dv = ab[key]["delta_vs_full"]
        return f"{dv['diff_mean']:+.4f} (p={dv['p_exact']:.3g})"

    for rec in records:
        cfg = rec.get("config", {})
        tr = rec.get("train", {})
        wtag = str(cfg.get("world", "?"))
        pkey = "mix_exam_acc" if wtag == "ep3_a4" else "late3_mean_acc"
        ab = rec.get("ablations_2400") or rec.get("ablations_1200") or {}
        if not ab:
            lines.append(
                f"| `{wtag}` | {cfg.get('seed', '?')} | {tr.get('best_val_score', 0.0):.5f} "
                f"| — | — | — | — | — | — | — | — | — | — | — | — | {tr.get('train_wall_sec', 0.0):.1f} |"
            )
            continue
        full = ab["full"]
        min_ep = f"{full['mix_exam_min_ep_acc']['mean']:.4f}" if "mix_exam_min_ep_acc" in full else "—"
        sw = f"{full['ep_switch_acc']['mean']:.4f}" if "ep_switch_acc" in full else "—"
        lines.append(
            f"| `{wtag}` | {cfg.get('seed', '?')} "
            f"| {tr.get('best_val_score', 0.0):.5f} "
            f"| {full[pkey]['mean']:.4f} "
            f"| {min_ep} "
            f"| {sw} "
            f"| {_d(ab, 'frozen_fluid')} "
            f"| {_d(ab, 'no_read_gate')} "
            f"| {_d(ab, 'no_write_gate')} "
            f"| {_d(ab, 'no_modulator')} "
            f"| {_d(ab, 'no_advect_c')} "
            f"| {_d(ab, 'omit_ctx')} "
            f"| {_d(ab, 'omit_cue1')} "
            f"| {ab['no_plasticity'][pkey]['mean']:.4f} "
            f"| {ab['omit_sensory'][pkey]['mean']:.4f} "
            f"| {tr.get('train_wall_sec', 0.0):.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="T4 Vascular-Router Concurrent Multi-Seed Suite Runner")
    parser.add_argument("--mode", choices=["fast", "train"], default="train")
    parser.add_argument("--worlds", type=str, default="ep3_a4")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--input-mode", choices=["clamped", "pulse"], default="clamped")
    parser.add_argument("--jobs", type=str, default="auto")
    parser.add_argument("--backend", choices=["auto", "cuda", "pytorch"], default="auto")
    parser.add_argument("--gpu-profile", choices=list(t4_cuda.ALL_T4_GPU_PROFILES), default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs_t4"))
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed jobs whose final JSON already exists")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gens", type=int, default=0)
    parser.add_argument("--n-pop", type=int, default=0)
    parser.add_argument("--era-len", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--k-syn", type=int, default=16)
    parser.add_argument("--max-d", type=int, default=24)
    parser.add_argument("--max-lsyn", type=float, default=0.25)
    parser.add_argument("--mod-steps", type=int, default=3)
    parser.add_argument("--mid-glob-weight", type=float, default=0.0)
    parser.add_argument("--raw-bound", type=float, default=5.0)
    parser.add_argument("--val-n", type=int, default=16)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--no-eval-2400", action="store_true")
    parser.add_argument("--tag-prefix", type=str, default="t4")
    args = parser.parse_args()

    worlds = _parse_csv(args.worlds)
    seeds = [int(s) for s in _parse_csv(args.seeds)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = resolve_jobs_count(args.jobs, gpu_profile=args.gpu_profile)

    jobs = build_t4_suite_jobs(
        mode=args.mode,
        worlds=worlds,
        seeds=seeds,
        input_mode=args.input_mode,
        out_dir=out_dir,
        backend=args.backend,
        gpu_profile=args.gpu_profile,
        device=args.device,
        gens=args.gens,
        n_pop=args.n_pop,
        era_len=args.era_len,
        n_mid=args.n_mid,
        k_syn=args.k_syn,
        max_d=args.max_d,
        max_lsyn=args.max_lsyn,
        mod_steps=args.mod_steps,
        mid_glob_weight=args.mid_glob_weight,
        raw_bound=args.raw_bound,
        val_n=args.val_n,
        eval_reps=args.eval_reps,
        eval_2400=(not args.no_eval_2400),
        log_every=args.log_every,
        tag_prefix=args.tag_prefix,
    )

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"=== T4 SUITE ({args.mode.upper()}) | GPU={gpu_label} | jobs={n_jobs} | total_runs={len(jobs)} "
        f"| worlds={worlds} k_syn={args.k_syn} max_lsyn={args.max_lsyn} mod_steps={args.mod_steps} ===",
        flush=True,
    )

    if args.dry_run:
        for idx, j in enumerate(jobs, 1):
            print(f"[DRY-RUN {idx}/{len(jobs)}] {j.tag}: {' '.join(j.cmd)}", flush=True)
        return

    if (not args.skip_parity) and torch.cuda.is_available() and args.backend in ("auto", "cuda"):
        print("=== Step 1: Running T4 Pure-FP32 Parity Check & Warming Shared NVRTC Cache ===", flush=True)
        p_cmd = [
            sys.executable, "-B", str(_LAB_DIR / "t4_vascular_router.py"),
            "--mode", "parity",
            "--world", worlds[0],
            "--n-mid", str(args.n_mid),
            "--k-syn", str(args.k_syn),
            "--max-d", str(args.max_d),
            "--mod-steps", str(args.mod_steps),
            "--gpu-profile", args.gpu_profile,
        ]
        subprocess.run(p_cmd, check=True)

    t0 = time.perf_counter()
    pending: list[SuiteJob] = []
    for job in jobs:
        if args.resume and job.json_path.is_file():
            try:
                ex = json.loads(job.json_path.read_text(encoding="utf-8"))
                if ex.get("ablations_1200") is not None:
                    print(f"[SKIP] {job.tag} (completed JSON already exists)", flush=True)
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

    total_wall = time.perf_counter() - t0
    records = [json.loads(j.json_path.read_text(encoding="utf-8")) for j in jobs if j.json_path.is_file()]
    md = format_t4_suite_markdown(records)
    summary_payload = {
        "suite": f"t4_{args.mode}",
        "total_wall_sec": round(total_wall, 2),
        "failed": failed,
        "runs": records,
        "markdown_table": md,
    }
    sum_path = out_dir / f"{args.tag_prefix}_suite_summary.json"
    sum_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "README.md").write_text(f"# T4 Vascular-Router Suite Summary\n\n{md}\n", encoding="utf-8")

    print("\n" + md, flush=True)
    print(f"\n=== T4 SUITE FINISHED in {total_wall:.1f}s | failures={len(failed)} | summary={sum_path} ===", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
