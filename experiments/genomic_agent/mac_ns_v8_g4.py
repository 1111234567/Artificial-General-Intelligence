"""Dedicated Colab RTX PRO 6000 Blackwell (`gpu-g4`, `sm_120`, 188 SMs, 95 GB VRAM) pack & concurrent orchestrator for V8."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

CONTENT_AGI_DIR: Path = Path("/content/agi")
CONTENT_TAR_PATH: Path = Path("/content/agi_v8_g4.tar.gz")
V8_G4_FILES_EXPLICIT: tuple[str, ...] = (
    "experiments/genomic_agent/mac_ns_v8_kernel.py",
    "experiments/genomic_agent/mac_ns_v8_kernel_4060ti.py",
    "experiments/genomic_agent/mac_ns_v8_kernel_l4.py",
    "experiments/genomic_agent/mac_ns_v8_kernel_g4.py",
    "experiments/genomic_agent/mac_ns_v8_credit.py",
    "experiments/genomic_agent/mac_ns_v8_4060ti.py",
    "experiments/genomic_agent/mac_ns_v8_l4.py",
    "experiments/genomic_agent/mac_ns_v8_g4.py",
    "experiments/genomic_agent/mac_ns_v9_ga.py",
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


def _sync_tar_before_g4_run() -> Path:
    if sys.platform != "win32" and CONTENT_TAR_PATH.is_file():
        CONTENT_AGI_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(CONTENT_TAR_PATH, "r:gz") as tf:
            tf.extractall(CONTENT_AGI_DIR)
        return CONTENT_AGI_DIR
    return _resolve_repo_root(allow_extract=True)


def _pack_g4_bundle(repo_root: Path, tar_out: Path) -> tuple[int, int, str]:
    raw_z = subprocess.check_output(
        ["git", "-c", "core.quotePath=false", "ls-files", "-z"],
        cwd=str(repo_root),
    )
    tracked_py = [
        p.decode("utf-8")
        for p in raw_z.split(b"\x00")
        if p and p.decode("utf-8").endswith(".py")
    ]
    all_rel = sorted(set(tracked_py) | {p for p in V8_G4_FILES_EXPLICIT if (repo_root / p).is_file()})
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
                try:
                    if fp.is_file():
                        tf.add(fp, arcname=fp.name)
                except FileNotFoundError:
                    continue
        logs_dir = runs_dir / "logs"
        if logs_dir.is_dir():
            for fp in sorted(logs_dir.glob("*.log")):
                try:
                    if fp.is_file():
                        tf.add(fp, arcname=f"logs/{fp.name}")
                except FileNotFoundError:
                    continue
        try:
            if log_path.is_file():
                tf.add(log_path, arcname=log_path.name)
        except FileNotFoundError:
            pass
    os.replace(tmp_p, results_tar)


def _write_status(status_path: Path, payload: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = status_path.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, status_path)


def _resolve_backup_dir(backup_arg: str) -> Path | None:
    raw = str(backup_arg).strip()
    if not raw or raw.lower() in ("none", "off", "false", "0"):
        return None
    if raw.lower() == "auto":
        if sys.platform != "win32":
            drive_root = Path("/content/drive/MyDrive")
            if drive_root.is_dir():
                return drive_root / "agi_v8_runs"
        return None
    return Path(raw)


def _backup_artifacts_to_dir(
    runs_dir: Path,
    log_path: Path,
    results_tar: Path,
    status_json: Path,
    backup_dir: Path | None,
) -> None:
    if backup_dir is None:
        return
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        files_to_copy: list[Path] = []
        for pat in ("*.pt", "*results*.json"):
            files_to_copy.extend(sorted(runs_dir.glob(pat)))
        for p in (log_path, results_tar, status_json):
            if p.is_file():
                files_to_copy.append(p)
        for src in files_to_copy:
            if not src.is_file():
                continue
            dst = backup_dir / src.name
            tmp = backup_dir / f".{src.name}.tmp"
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
                    or ("EVAL-" in line)
                    or ("Saved " in line)
                    or ("PASS" in line)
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


def _build_g4_queue(arms: list[str], seeds: list[int], schedule: str) -> list[tuple[str, int]]:
    sched = str(schedule).strip().lower()
    if sched == "fast_first":
        fast_arms = [a for a in arms if a != "a"]
        slow_arms = [a for a in arms if a == "a"]
        return [(a, s) for s in seeds for a in fast_arms] + [(a, s) for s in seeds for a in slow_arms]
    if sched == "round_robin":
        return [(a, s) for s in seeds for a in arms]
    if sched == "by_arm":
        return [(a, s) for a in arms for s in seeds]
    raise ValueError(f"Unsupported G4 schedule {schedule!r}")


def _build_main_argv() -> list[str] | None:
    is_ipykernel = any("ipykernel" in a for a in sys.argv[:1]) or (
        len(sys.argv) >= 3 and sys.argv[1] == "-f" and "kernel-" in sys.argv[2]
    )
    if not is_ipykernel:
        return None
    argv = ["--mode", os.environ.get("V8_G4_MODE", "run")]
    for env_k, flag in (
        ("V8_G4_ARMS", "--arms"),
        ("V8_G4_SEEDS", "--seeds"),
        ("V8_G4_WORLD", "--world"),
        ("V8_G4_OPTIMIZER", "--optimizer"),
        ("V8_G4_INPUT_MODE", "--input-mode"),
        ("V8_G4_GPU_PROFILE", "--gpu-profile"),
        ("V8_G4_WORKERS", "--workers"),
        ("V8_G4_SCHEDULE", "--schedule"),
        ("V8_G4_EVO_GENS", "--evo-gens"),
        ("V8_G4_N_POP", "--n-pop"),
        ("V8_G4_ERA_LEN", "--era-len"),
        ("V8_G4_CHUNK_TRIALS", "--chunk-trials"),
        ("V8_G4_EVAL_REPS", "--eval-reps"),
        ("V8_G4_LOG_EVERY", "--log-every"),
        ("V8_G4_RUNS_DIR", "--runs-dir"),
        ("V8_G4_RESULTS_TAR", "--results-tar"),
        ("V8_G4_STATUS_JSON", "--status-json"),
        ("V8_G4_BACKUP_DIR", "--backup-dir"),
    ):
        if os.environ.get(env_k):
            argv.extend([flag, os.environ[env_k]])
    if os.environ.get("V8_G4_NO_BENCH", "").strip().lower() in ("1", "true", "yes"):
        argv.append("--no-bench")
    return argv


def main() -> None:
    default_runs = (
        "/content/agi/data/mac-ns-fluid/v8_runs"
        if sys.platform != "win32" and Path("/content").is_dir()
        else str(_resolve_repo_root(allow_extract=False) / "data" / "mac-ns-fluid" / "v8_runs")
    )
    parser = argparse.ArgumentParser(description="Colab RTX PRO 6000 Blackwell (gpu-g4) pack & concurrent runner for V8.")
    parser.add_argument("--mode", type=str, required=True, choices=["pack", "preflight", "run", "train", "eval"])
    parser.add_argument("--arms", type=str, default="a,b,c")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--world", type=str, default="ep3_a4", choices=["mirror_a4", "mirror_s_long", "ep3_a4"])
    parser.add_argument("--optimizer", type=str, default="ga", choices=["ga", "shade"])
    parser.add_argument("--input-mode", type=str, default="pulse", choices=["clamped", "pulse"])
    parser.add_argument("--gpu-profile", type=str, default="g4", choices=["auto", "g4", "sm120", "l4", "4060ti", "sm89", "local"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--schedule", type=str, default="fast_first", choices=["fast_first", "round_robin", "by_arm"])
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=default_runs)
    parser.add_argument("--tar-out", type=str, default="")
    parser.add_argument("--results-tar", type=str, default="/content/v8_g4_results.tar.gz")
    parser.add_argument("--status-json", type=str, default="/content/v8_g4_status.json")
    parser.add_argument("--heartbeat-sec", type=int, default=15)
    parser.add_argument("--backup-dir", type=str, default="auto")
    args = parser.parse_args(_build_main_argv())

    if args.mode == "pack":
        repo_root = _resolve_repo_root(allow_extract=False)
        tar_out = Path(args.tar_out) if args.tar_out else (repo_root / "data" / "mac-ns-fluid" / "v8_runs" / "agi_v8_g4.tar.gz")
        n_files, n_bytes, sha = _pack_g4_bundle(repo_root, tar_out)
        print(f"Packed V8 G4 bundle: {tar_out} ({n_files} .py files, {n_bytes:,} B, sha256={sha[:16]}...)", flush=True)
        return

    repo_root = _sync_tar_before_g4_run()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from experiments.genomic_agent import mac_ns_v8_credit as v8  # noqa: E402
    from experiments.genomic_agent import mac_ns_v8_kernel as k8  # noqa: E402

    arms = [k8.normalize_v8_arm(x) for x in args.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    runs_dir = Path(args.runs_dir)
    logs_dir = runs_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    master_log = runs_dir / "colab_v8_g4.log"
    results_tar = Path(args.results_tar)
    status_json = Path(args.status_json)
    backup_dir = _resolve_backup_dir(args.backup_dir)

    env = os.environ.copy()
    env["AGI_REPO_ROOT"] = str(repo_root)
    env["PYTHONPATH"] = str(repo_root)
    env["PYTHONUNBUFFERED"] = "1"
    im_suf = "" if args.input_mode == "clamped" else f"_{args.input_mode}"
    opt_n = str(args.optimizer).strip().lower()
    opt_suf = "" if opt_n == "shade" else f"_{opt_n}"

    t_start = time.perf_counter()
    io_lock = threading.Lock()
    pack_lock = threading.Lock()
    stop_evt = threading.Event()
    hb_state: dict[str, Any] = {"active": "init", "last_io_t": time.perf_counter(), "last_pack_t": time.perf_counter()}

    status_payload: dict[str, Any] = {
        "status": "running",
        "arms": arms,
        "seeds": seeds,
        "workers": int(args.workers),
        "schedule": args.schedule,
        "world": args.world,
        "optimizer": opt_n,
        "input_mode": args.input_mode,
        "gpu_profile": args.gpu_profile,
        "evo_gens": int(args.evo_gens),
        "n_pop": int(args.n_pop),
        "era_len": int(args.era_len),
        "preflight": "pending",
        "running_jobs": [],
        "completed": [],
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    def _snapshot_artifacts(*, pack_tar: bool) -> None:
        if sys.platform == "win32":
            return
        with pack_lock:
            status_payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if pack_tar:
                _pack_results_tar(runs_dir, master_log, results_tar)
            _write_status(status_json, status_payload)
            if pack_tar:
                _backup_artifacts_to_dir(runs_dir, master_log, results_tar, status_json, backup_dir)
            hb_state["last_pack_t"] = time.perf_counter()

    def _hb_loop() -> None:
        sec = max(5, int(args.heartbeat_sec))
        pack_every_sec = 300.0
        while not stop_evt.wait(sec):
            now = time.perf_counter()
            if (now - float(hb_state["last_io_t"])) >= float(sec) * 0.85:
                with io_lock:
                    print(f"[V8 G4 heartbeat] elapsed={now - t_start:.0f}s active={hb_state['active']}", flush=True)
                hb_state["last_io_t"] = now
            if args.mode in ("run", "train", "eval") and (now - float(hb_state["last_pack_t"])) >= pack_every_sec:
                try:
                    _snapshot_artifacts(pack_tar=True)
                except Exception:
                    pass

    hb_thread: threading.Thread | None = None
    if int(args.heartbeat_sec) > 0 and args.mode in ("run", "train", "eval"):
        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()

    try:
        gpu_banner = "gpu=cpu"
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_banner = f"gpu={props.name} sm_{props.major}{props.minor} SMs={props.multi_processor_count} vram={props.total_memory / (1024**3):.1f}GB"
        except Exception:
            pass

        with master_log.open("a", encoding="utf-8") as mfp:
            _log(
                f"Colab G4 V8 Orchestrator | mode={args.mode} | ({gpu_banner}) | schedule={args.schedule} | "
                f"workers={args.workers} | profile={args.gpu_profile} | arms={arms} | seeds={seeds} | "
                f"world={args.world} | opt={opt_n} | input={args.input_mode}",
                mfp,
                io_lock,
            )
            _snapshot_artifacts(pack_tar=False)

            # Preflight gate on G4 before running any training seeds
            if args.mode in ("preflight", "run"):
                with pack_lock:
                    status_payload["preflight"] = "running"
                _snapshot_artifacts(pack_tar=False)
                for arm in arms:
                    hb_state["active"] = f"preflight_arm_{arm}"
                    cmd = [
                        sys.executable, "-uB", CREDIT_SCRIPT,
                        "--mode", "preflight",
                        "--arm", arm,
                        "--world", args.world,
                        "--input-mode", args.input_mode,
                        "--gpu-profile", args.gpu_profile,
                    ]
                    if args.no_bench:
                        cmd.append("--no-bench")
                    _run_cmd_logged(
                        label=f"g4_preflight_v8_arm_{arm}",
                        cmd=cmd,
                        cwd=repo_root,
                        env=env,
                        job_log_path=logs_dir / f"preflight_v8_arm_{arm}.log",
                        master_log_fp=mfp,
                        lock=io_lock,
                        stream_to_stdout=True,
                        hb_state=hb_state,
                    )
                with pack_lock:
                    status_payload["preflight"] = "passed"
                _snapshot_artifacts(pack_tar=False)
                if args.mode == "preflight":
                    with pack_lock:
                        status_payload["status"] = "done"
                    _snapshot_artifacts(pack_tar=False)
                    _log("ALL_G4_V8_PREFLIGHTS_DONE", mfp, io_lock)
                    return

            def _train_one(arm: str, seed: int) -> tuple[str, int]:
                prefix = v8._v8_ckpt_prefix(arm)
                ckpt = runs_dir / f"{prefix}_{args.world}{im_suf}{opt_suf}_s{seed}.pt"
                job_id = f"train_v8_arm_{arm}_s{seed}"
                if ckpt.is_file() and ckpt.stat().st_size > 0:
                    _log(f"SKIP {job_id}: existing {ckpt}", mfp, io_lock)
                    return (arm, seed)
                cmd = [
                    sys.executable, "-uB", CREDIT_SCRIPT,
                    "--mode", "train",
                    "--arm", arm,
                    "--world", args.world,
                    "--optimizer", opt_n,
                    "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--train-seed", str(seed),
                    "--evo-gens", str(args.evo_gens),
                    "--n-pop", str(args.n_pop),
                    "--era-len", str(args.era_len),
                    "--chunk-trials", str(args.chunk_trials),
                    "--log-every", str(args.log_every),
                    "--runs-dir", str(runs_dir),
                ]
                _run_cmd_logged(
                    label=job_id,
                    cmd=cmd,
                    cwd=repo_root,
                    env=env,
                    job_log_path=logs_dir / f"{job_id}.log",
                    master_log_fp=mfp,
                    lock=io_lock,
                    stream_to_stdout=False,
                    hb_state=hb_state,
                )
                return (arm, seed)

            def _eval_arm(arm: str) -> None:
                seeds_csv = ",".join(str(s) for s in seeds)
                job_id = f"eval_v8_arm_{arm}"
                cmd = [
                    sys.executable, "-uB", CREDIT_SCRIPT,
                    "--mode", "eval",
                    "--arm", arm,
                    "--world", args.world,
                    "--optimizer", opt_n,
                    "--input-mode", args.input_mode,
                    "--gpu-profile", args.gpu_profile,
                    "--eval-seeds", seeds_csv,
                    "--eval-reps", str(args.eval_reps),
                    "--chunk-trials", str(args.chunk_trials),
                    "--runs-dir", str(runs_dir),
                ]
                _run_cmd_logged(
                    label=job_id,
                    cmd=cmd,
                    cwd=repo_root,
                    env=env,
                    job_log_path=logs_dir / f"{job_id}.log",
                    master_log_fp=mfp,
                    lock=io_lock,
                    stream_to_stdout=True,
                    hb_state=hb_state,
                )

            if args.mode in ("run", "train"):
                queue = _build_g4_queue(arms, seeds, args.schedule)
                done_by_arm: dict[str, set[int]] = {a: set() for a in arms}
                evaluated_arms: set[str] = set()
                max_w = max(1, int(args.workers))
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    in_flight: dict[Any, str] = {}
                    q_iter = iter(queue)
                    while len(in_flight) < max_w:
                        try:
                            a_i, s_i = next(q_iter)
                        except StopIteration:
                            break
                        jname = f"train_v8_arm_{a_i}_s{s_i}"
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
                            done_by_arm[a_done].add(s_done)
                            with pack_lock:
                                if jname not in status_payload["completed"]:
                                    status_payload["completed"].append(jname)
                            if args.mode == "run" and len(done_by_arm[a_done]) == len(seeds) and a_done not in evaluated_arms:
                                evaluated_arms.add(a_done)
                                ej_id = f"eval_v8_arm_{a_done}"
                                hb_state["active"] = ej_id
                                _eval_arm(a_done)
                                with pack_lock:
                                    if ej_id not in status_payload["completed"]:
                                        status_payload["completed"].append(ej_id)
                            try:
                                a_n, s_n = next(q_iter)
                                jnext = f"train_v8_arm_{a_n}_s{s_n}"
                                in_flight[pool.submit(_train_one, a_n, s_n)] = jnext
                                with pack_lock:
                                    status_payload["running_jobs"].append(jnext)
                            except StopIteration:
                                pass
                            hb_state["active"] = ",".join(status_payload["running_jobs"]) or "eval"
                            _snapshot_artifacts(pack_tar=True)

            if args.mode == "eval":
                for a in arms:
                    hb_state["active"] = f"eval_v8_arm_{a}"
                    _eval_arm(a)
                    ej_id = f"eval_v8_arm_{a}"
                    with pack_lock:
                        if ej_id not in status_payload["completed"]:
                            status_payload["completed"].append(ej_id)

            with pack_lock:
                status_payload["status"] = "done"
                status_payload["running_jobs"] = []
            _snapshot_artifacts(pack_tar=True)
            _log("ALL_G4_V8_JOBS_DONE", mfp, io_lock)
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
