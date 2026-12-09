"""Dedicated Windows RTX 4060 Ti (34 SMs, WDDM) runner for V8 MAC-NS Arms A/B/C."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT: Path = (
    Path(os.environ.get("AGI_REPO_ROOT", "")).resolve()
    if os.environ.get("AGI_REPO_ROOT", "").strip()
    else Path(__file__).resolve().parents[2]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.genomic_agent import mac_ns_v8_kernel as k8  # noqa: E402
from experiments.genomic_agent import mac_ns_v8_kernel_4060ti as k4060  # noqa: E402

CREDIT_SCRIPT: str = "experiments/genomic_agent/mac_ns_v8_credit.py"


def _parse_csv_arms(raw: str) -> list[str]:
    return [k8.normalize_v8_arm(x) for x in raw.split(",") if x.strip()]


def _parse_csv_ints(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _log(msg: str, log_fp) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_fp.write(line + "\n")
    log_fp.flush()


def _stream_cmd(label: str, cmd: list[str], cwd: Path, env: dict[str, str], log_fp) -> None:
    _log(f"START {label}: {' '.join(cmd)}", log_fp)
    t0 = time.perf_counter()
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
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fp.write(line)
        log_fp.flush()
    rc = proc.wait()
    dt = time.perf_counter() - t0
    _log(f"END {label}: rc={rc} elapsed={dt:.1f}s", log_fp)
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dedicated RTX 4060 Ti (4060ti profile, 34 SMs, Windows WDDM) runner for V8."
    )
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "run", "train", "eval"])
    parser.add_argument("--schedule", type=str, default="by_arm", choices=["by_arm", "round_robin"])
    parser.add_argument("--arms", type=str, default="a,b,c")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--world", type=str, default="mirror_a4", choices=["mirror_a4", "mirror_s_long"])
    parser.add_argument("--input-mode", type=str, default="pulse", choices=["clamped", "pulse"])
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=str(REPO_ROOT / "data" / "mac-ns-fluid" / "v8_runs"))
    parser.add_argument(
        "--log-path",
        type=str,
        default=str(REPO_ROOT / "data" / "mac-ns-fluid" / "v8_runs" / "local_v8_4060ti.log"),
    )
    args = parser.parse_args()

    arms = _parse_csv_arms(args.arms)
    seeds = _parse_csv_ints(args.seeds)
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["AGI_REPO_ROOT"] = str(REPO_ROOT)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONUNBUFFERED"] = "1"

    im_suf = "" if args.input_mode == "clamped" else f"_{args.input_mode}"

    with log_path.open("a", encoding="utf-8") as log_fp:
        _log(
            f"RTX 4060 Ti V8 Runner | mode={args.mode} | profile={k4060.GPU_PROFILE} "
            f"(SMs={k4060.SM_COUNT}) | arms={arms} | seeds={seeds}",
            log_fp,
        )
        if args.mode == "preflight":
            for arm in arms:
                cmd = [
                    sys.executable, "-uB", CREDIT_SCRIPT,
                    "--mode", "preflight", "--arm", arm,
                    "--world", args.world, "--input-mode", args.input_mode,
                    "--gpu-profile", k4060.GPU_PROFILE,
                ]
                if args.no_bench:
                    cmd.append("--no-bench")
                _stream_cmd(f"4060ti_preflight_arm_{arm}", cmd, REPO_ROOT, env, log_fp)
            _log("ALL_4060TI_PREFLIGHTS_DONE", log_fp)
            return

        def _run_train_seed(arm: str, seed: int) -> None:
            ckpt = runs_dir / f"v8_arm_{arm}_{args.world}{im_suf}_s{seed}.pt"
            if ckpt.is_file() and ckpt.stat().st_size > 0:
                _log(f"SKIP arm={arm} s{seed}: existing checkpoint {ckpt}", log_fp)
                return
            cmd = [
                sys.executable, "-uB", CREDIT_SCRIPT,
                "--mode", "train", "--arm", arm,
                "--world", args.world, "--input-mode", args.input_mode,
                "--gpu-profile", k4060.GPU_PROFILE,
                "--train-seed", str(seed), "--evo-gens", str(args.evo_gens),
                "--chunk-trials", str(args.chunk_trials), "--log-every", str(args.log_every),
                "--runs-dir", str(runs_dir),
            ]
            _stream_cmd(f"4060ti_train_arm_{arm}_s{seed}", cmd, REPO_ROOT, env, log_fp)

        def _run_eval_seeds(arm: str, arm_seeds: list[int]) -> None:
            if not arm_seeds:
                return
            seeds_csv = ",".join(str(s) for s in arm_seeds)
            cmd = [
                sys.executable, "-uB", CREDIT_SCRIPT,
                "--mode", "eval", "--arm", arm,
                "--world", args.world, "--input-mode", args.input_mode,
                "--gpu-profile", k4060.GPU_PROFILE,
                "--eval-seeds", seeds_csv, "--eval-reps", str(args.eval_reps),
                "--chunk-trials", str(args.chunk_trials),
                "--runs-dir", str(runs_dir),
            ]
            _stream_cmd(f"4060ti_eval_arm_{arm}", cmd, REPO_ROOT, env, log_fp)

        if args.schedule == "round_robin":
            if args.mode in ("run", "train"):
                for seed in seeds:
                    for arm in arms:
                        _run_train_seed(arm, seed)
                        if args.mode == "run":
                            done_seeds = sorted(
                                s for s in seeds
                                if (runs_dir / f"v8_arm_{arm}_{args.world}{im_suf}_s{s}.pt").is_file()
                                and (runs_dir / f"v8_arm_{arm}_{args.world}{im_suf}_s{s}.pt").stat().st_size > 0
                            )
                            _run_eval_seeds(arm, done_seeds)
            elif args.mode == "eval":
                for arm in arms:
                    _run_eval_seeds(arm, seeds)
        else:
            for arm in arms:
                if args.mode in ("run", "train"):
                    for seed in seeds:
                        _run_train_seed(arm, seed)
                if args.mode in ("run", "eval"):
                    _run_eval_seeds(arm, seeds)

        _log("ALL_4060TI_V8_JOBS_DONE", log_fp)


if __name__ == "__main__":
    main()
