"""Dedicated Colab Linux NVIDIA L4 (58 SMs, 24 GB VRAM) pack & runner for V8 MAC-NS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

CONTENT_AGI_DIR: Path = Path("/content/agi")
CONTENT_TAR_PATH: Path = Path("/content/agi_v8_l4.tar.gz")
V8_FILES_EXPLICIT: tuple[str, ...] = (
    "experiments/genomic_agent/mac_ns_v8_kernel.py",
    "experiments/genomic_agent/mac_ns_v8_kernel_4060ti.py",
    "experiments/genomic_agent/mac_ns_v8_kernel_l4.py",
    "experiments/genomic_agent/mac_ns_v8_credit.py",
    "experiments/genomic_agent/mac_ns_v8_4060ti.py",
    "experiments/genomic_agent/mac_ns_v8_l4.py",
)
CREDIT_SCRIPT: str = "experiments/genomic_agent/mac_ns_v8_credit.py"


def _resolve_repo_root(*, allow_extract: bool) -> Path:
    env_root = os.environ.get("AGI_REPO_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).resolve()
        if (cand / CREDIT_SCRIPT).is_file():
            return cand

    if "__file__" in globals():
        here_root = Path(__file__).resolve().parents[2]
        if (here_root / CREDIT_SCRIPT).is_file():
            return here_root
    else:
        here_root = Path.cwd().resolve()
        if (here_root / CREDIT_SCRIPT).is_file():
            return here_root

    if CONTENT_AGI_DIR.is_dir() and (CONTENT_AGI_DIR / CREDIT_SCRIPT).is_file() and not allow_extract:
        return CONTENT_AGI_DIR

    if allow_extract and CONTENT_TAR_PATH.is_file():
        CONTENT_AGI_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(CONTENT_TAR_PATH, "r:gz") as tf:
            tf.extractall(CONTENT_AGI_DIR)
        if (CONTENT_AGI_DIR / CREDIT_SCRIPT).is_file():
            return CONTENT_AGI_DIR

    return here_root


def _sync_tar_before_l4_run() -> Path:
    if sys.platform != "win32" and CONTENT_TAR_PATH.is_file():
        CONTENT_AGI_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(CONTENT_TAR_PATH, "r:gz") as tf:
            tf.extractall(CONTENT_AGI_DIR)
        return CONTENT_AGI_DIR
    return _resolve_repo_root(allow_extract=True)


def _pack_l4_bundle(repo_root: Path, tar_out: Path) -> tuple[int, int, str]:
    raw_z = subprocess.check_output(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"],
        cwd=str(repo_root),
    )
    tracked_py = [
        p.decode("utf-8")
        for p in raw_z.split(b"\x00")
        if p and p.decode("utf-8").endswith(".py")
    ]
    all_rel = sorted(set(tracked_py) | {p for p in V8_FILES_EXPLICIT if (repo_root / p).is_file()})
    tar_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_out.with_suffix(".tmp")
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
    return len(all_rel), int(tar_out.stat().st_size), h.hexdigest()


def _pack_results_tar(runs_dir: Path, log_path: Path, results_tar: Path) -> None:
    results_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = results_tar.with_suffix(".tmp")
    with tarfile.open(tmp_p, "w:gz") as tf:
        for pat in ("*.pt", "*results*.json"):
            for fp in sorted(runs_dir.glob(pat)):
                if fp.is_file():
                    tf.add(fp, arcname=fp.name)
        if log_path.is_file():
            tf.add(log_path, arcname=log_path.name)
    os.replace(tmp_p, results_tar)


def _write_status(status_path: Path, payload: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = status_path.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, status_path)


def _log(msg: str, log_fp) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_fp.write(line + "\n")
    log_fp.flush()


def _stream_cmd(
    label: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_fp,
    state: dict[str, Any],
) -> None:
    state["job"] = label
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
        state["last_io_t"] = time.perf_counter()
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fp.write(line)
        log_fp.flush()
    rc = proc.wait()
    dt = time.perf_counter() - t0
    _log(f"END {label}: rc={rc} elapsed={dt:.1f}s", log_fp)
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")


def _build_main_argv() -> list[str] | None:
    is_ipykernel = any("ipykernel" in a for a in sys.argv[:1]) or (
        len(sys.argv) >= 3 and sys.argv[1] == "-f" and "kernel-" in sys.argv[2]
    )
    if not is_ipykernel:
        return None
    argv = ["--mode", os.environ.get("V8_L4_MODE", "run")]
    if os.environ.get("V8_L4_SCHEDULE"):
        argv.extend(["--schedule", os.environ["V8_L4_SCHEDULE"]])
    if os.environ.get("V8_L4_ARMS"):
        argv.extend(["--arms", os.environ["V8_L4_ARMS"]])
    if os.environ.get("V8_L4_SEEDS"):
        argv.extend(["--seeds", os.environ["V8_L4_SEEDS"]])
    if os.environ.get("V8_L4_GPU_PROFILE"):
        argv.extend(["--gpu-profile", os.environ["V8_L4_GPU_PROFILE"]])
    return argv


def main() -> None:
    default_runs = (
        "/content/agi/data/mac-ns-fluid/v8_runs"
        if sys.platform != "win32" and Path("/content").is_dir()
        else str(_resolve_repo_root(allow_extract=False) / "data" / "mac-ns-fluid" / "v8_runs")
    )
    parser = argparse.ArgumentParser(
        description="Dedicated Colab Linux NVIDIA L4 (l4 profile, 58 SMs, 24 GB) pack & runner for V8."
    )
    parser.add_argument("--mode", type=str, required=True, choices=["pack", "preflight", "run", "train", "eval"])
    parser.add_argument("--schedule", type=str, default="round_robin", choices=["round_robin", "by_arm"])
    parser.add_argument("--arms", type=str, default="a,b,c")
    parser.add_argument(
        "--gpu-profile",
        type=str,
        default="auto",
        choices=["auto", "sm89", "sm120", "4060ti", "l4"],
    )
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--world", type=str, default="mirror_a4", choices=["mirror_a4", "mirror_s_long"])
    parser.add_argument("--input-mode", type=str, default="pulse", choices=["clamped", "pulse"])
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=default_runs)
    parser.add_argument("--tar-out", type=str, default="")
    parser.add_argument("--results-tar", type=str, default="/content/v8_l4_results.tar.gz")
    parser.add_argument("--status-json", type=str, default="/content/v8_l4_status.json")
    parser.add_argument("--heartbeat-sec", type=int, default=15)
    args = parser.parse_args(_build_main_argv())

    if args.mode == "pack":
        repo_root = _resolve_repo_root(allow_extract=False)
        tar_out = Path(args.tar_out) if args.tar_out else (repo_root / "data" / "mac-ns-fluid" / "v8_runs" / "agi_v8_l4.tar.gz")
        n_files, n_bytes, sha = _pack_l4_bundle(repo_root, tar_out)
        print(f"Packed V8 L4 bundle: {tar_out} ({n_files} .py files, {n_bytes:,} B, sha256={sha[:16]}...)", flush=True)
        print("Upload & run on Colab L4 (example):", flush=True)
        print(f"  colab upload -s gpu-l4 {tar_out} /content/agi_v8_l4.tar.gz", flush=True)
        print(f"  colab exec -s gpu-l4 --env V8_L4_ARMS={args.arms} --env V8_L4_SEEDS={args.seeds} -f experiments/genomic_agent/mac_ns_v8_l4.py", flush=True)
        return

    repo_root = _sync_tar_before_l4_run()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from experiments.genomic_agent import mac_ns_v8_kernel as k8  # noqa: E402
    from experiments.genomic_agent import mac_ns_v8_kernel_l4 as kl4  # noqa: E402

    arms = [k8.normalize_v8_arm(x) for x in args.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / "colab_v8_l4.log"
    results_tar = Path(args.results_tar)
    status_json = Path(args.status_json)

    env = os.environ.copy()
    env["AGI_REPO_ROOT"] = str(repo_root)
    env["PYTHONPATH"] = str(repo_root)
    env["PYTHONUNBUFFERED"] = "1"
    im_suf = "" if args.input_mode == "clamped" else f"_{args.input_mode}"

    t_start = time.perf_counter()
    stop_evt = threading.Event()
    hb_state: dict[str, Any] = {"job": "init", "last_io_t": time.perf_counter()}

    def _hb_loop() -> None:
        sec = max(5, int(args.heartbeat_sec))
        while not stop_evt.wait(sec):
            now = time.perf_counter()
            if (now - float(hb_state["last_io_t"])) >= float(sec) * 0.85:
                print(
                    f"[L4 heartbeat] elapsed={now - t_start:.0f}s job={hb_state['job']}",
                    flush=True,
                )
                hb_state["last_io_t"] = now

    hb_thread: threading.Thread | None = None
    if int(args.heartbeat_sec) > 0 and args.mode in ("run", "train", "eval"):
        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()

    status_payload: dict[str, Any] = {
        "status": "running",
        "profile": args.gpu_profile,
        "arms": arms,
        "seeds": seeds,
        "world": args.world,
        "input_mode": args.input_mode,
        "current_job": "init",
        "completed": [],
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        gpu_banner = "gpu=cpu"
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = float(props.total_memory) / float(1024 ** 3)
                gpu_banner = f"gpu={props.name} SMs={props.multi_processor_count} vram={vram_gb:.1f}GB"
        except Exception:
            pass

        with log_path.open("a", encoding="utf-8") as log_fp:
            _log(
                f"Colab L4 V8 Runner | mode={args.mode} | schedule={args.schedule} | profile={args.gpu_profile} "
                f"({gpu_banner}) | repo={repo_root} | arms={arms} | seeds={seeds}",
                log_fp,
            )
            if args.mode == "preflight":
                for arm in arms:
                    cmd = [
                        sys.executable, "-uB", CREDIT_SCRIPT,
                        "--mode", "preflight", "--arm", arm,
                        "--world", args.world, "--input-mode", args.input_mode,
                        "--gpu-profile", args.gpu_profile,
                    ]
                    if args.no_bench:
                        cmd.append("--no-bench")
                    _stream_cmd(f"l4_preflight_arm_{arm}", cmd, repo_root, env, log_fp, hb_state)
                _log("ALL_L4_PREFLIGHTS_DONE", log_fp)
                return

            if sys.platform != "win32" and status_json.parent.is_dir():
                _write_status(status_json, status_payload)

            def _run_train_seed(arm: str, seed: int) -> None:
                ckpt = runs_dir / f"v8_arm_{arm}_{args.world}{im_suf}_s{seed}.pt"
                job_id = f"train_arm_{arm}_s{seed}"
                if ckpt.is_file() and ckpt.stat().st_size > 0:
                    _log(f"SKIP {job_id}: existing {ckpt}", log_fp)
                    if job_id not in status_payload["completed"]:
                        status_payload["completed"].append(job_id)
                    return
                status_payload["current_job"] = job_id
                status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if sys.platform != "win32":
                    _write_status(status_json, status_payload)
                cmd = [
                    sys.executable, "-uB", CREDIT_SCRIPT,
                    "--mode", "train", "--arm", arm,
                    "--world", args.world, "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--train-seed", str(seed), "--evo-gens", str(args.evo_gens),
                    "--chunk-trials", str(args.chunk_trials), "--log-every", str(args.log_every),
                    "--runs-dir", str(runs_dir),
                ]
                _stream_cmd(f"l4_{job_id}", cmd, repo_root, env, log_fp, hb_state)
                if job_id not in status_payload["completed"]:
                    status_payload["completed"].append(job_id)
                status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if sys.platform != "win32":
                    _pack_results_tar(runs_dir, log_path, results_tar)
                    _write_status(status_json, status_payload)

            def _run_eval_seeds(arm: str, eval_seeds: list[int], job_id: str) -> None:
                seeds_csv = ",".join(str(s) for s in eval_seeds)
                status_payload["current_job"] = job_id
                status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if sys.platform != "win32":
                    _write_status(status_json, status_payload)
                cmd = [
                    sys.executable, "-uB", CREDIT_SCRIPT,
                    "--mode", "eval", "--arm", arm,
                    "--world", args.world, "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--eval-seeds", seeds_csv, "--eval-reps", str(args.eval_reps),
                    "--chunk-trials", str(args.chunk_trials),
                    "--runs-dir", str(runs_dir),
                ]
                _stream_cmd(f"l4_{job_id}", cmd, repo_root, env, log_fp, hb_state)
                if job_id not in status_payload["completed"]:
                    status_payload["completed"].append(job_id)
                status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if sys.platform != "win32":
                    _pack_results_tar(runs_dir, log_path, results_tar)
                    _write_status(status_json, status_payload)

            if args.mode == "run" and args.schedule == "round_robin":
                for seed in seeds:
                    for arm in arms:
                        _run_train_seed(arm, seed)
                        done_seeds = [
                            s for s in seeds
                            if (runs_dir / f"v8_arm_{arm}_{args.world}{im_suf}_s{s}.pt").is_file()
                        ]
                        if done_seeds:
                            _run_eval_seeds(arm, done_seeds, job_id=f"eval_arm_{arm}_upto_s{seed}")
            else:
                for arm in arms:
                    if args.mode in ("run", "train"):
                        for seed in seeds:
                            _run_train_seed(arm, seed)
                    if args.mode in ("run", "eval"):
                        _run_eval_seeds(arm, seeds, job_id=f"eval_arm_{arm}")

            status_payload["status"] = "done"
            status_payload["current_job"] = "done"
            status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if sys.platform != "win32":
                _pack_results_tar(runs_dir, log_path, results_tar)
                _write_status(status_json, status_payload)
            _log("ALL_L4_V8_JOBS_DONE", log_fp)
    except Exception as exc:
        status_payload["status"] = f"error: {exc!r}"
        status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if sys.platform != "win32":
            _write_status(status_json, status_payload)
        raise
    finally:
        stop_evt.set()
        if hb_thread is not None:
            hb_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
