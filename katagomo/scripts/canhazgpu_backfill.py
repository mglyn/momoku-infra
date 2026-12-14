#!/usr/bin/env python3
"""Preemptible backfill controller for `canhazgpu` (`gpu`).

Runs a low-priority background GPU command (e.g. KataGomo selfplay) whenever
the GPU is completely idle and nobody is waiting in the `canhazgpu` queue.
The moment another user/job enters `gpu queue` (or a pause file is created,
or the child process exceeds `--max-rss-gb`), this controller gracefully
signals the child with SIGINT so it flushes buffers cleanly, lets `gpu run`
release the reservation so the queued job takes over immediately, and waits
until the GPU is idle again for `--resume-idle-seconds` before resuming.
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] [backfill] {msg}", flush=True)


def run_json(cmd):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=10)
        return json.loads(out)
    except Exception as e:
        log(f"WARN: failed running {' '.join(cmd)}: {e}")
        return None


def get_queue_waiting(gpu_bin: str) -> int:
    data = run_json([gpu_bin, "queue", "--json"])
    if not isinstance(data, dict):
        return 0
    return int(data.get("total_waiting") or 0)


def get_gpu_status(gpu_bin: str, min_available: int):
    data = run_json([gpu_bin, "status", "--json"])
    if not isinstance(data, list):
        return False, "status_error"
    avail = 0
    for g in data:
        st = str(g.get("status", "")).upper()
        if st == "AVAILABLE":
            avail += 1
    return (avail >= min_available), f"avail={avail}/{len(data)}"


def get_nvidia_used_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return max(vals) if vals else 0
    except Exception:
        return 0


def find_descendants(root_pid: int):
    """Return all descendant PIDs of root_pid (deepest children first)."""
    children_map = {}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as f:
                    raw = f.read()
                rparen = raw.rfind(")")
                fields = raw[rparen + 2 :].split()
                ppid = int(fields[1])
                children_map.setdefault(ppid, []).append(pid)
            except OSError:
                continue
    except OSError:
        return []

    order = []

    def dfs(p):
        for c in children_map.get(p, []):
            dfs(c)
            order.append(c)

    dfs(root_pid)
    return order


def get_proc_comm(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm", "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except OSError:
        return ""


def get_tree_rss_gb(root_pid: int) -> float:
    pids = [root_pid] + find_descendants(root_pid)
    total_kb = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total_kb += int(line.split()[1])
                        break
        except OSError:
            continue
    return total_kb / (1024.0 * 1024.0)


def graceful_stop(proc: subprocess.Popen, target_comm: str, grace_sec: int, reason: str) -> None:
    if proc.poll() is not None:
        return
    log(f"Stopping backfill job (pid={proc.pid}, reason={reason})...")

    # Signal the actual workload child (e.g. katago) first so it flushes cleanly
    # while `canhazgpu` supervisor keeps GPU reserved until VRAM is actually freed.
    desc = find_descendants(proc.pid)
    signaled = []
    for p in desc:
        comm = get_proc_comm(p)
        if target_comm and target_comm in comm:
            try:
                os.kill(p, signal.SIGINT)
                signaled.append((p, comm))
            except OSError:
                pass
    if signaled:
        log(f"Sent SIGINT to workload child(ren): {signaled}")
    else:
        try:
            os.kill(proc.pid, signal.SIGINT)
            log(f"Sent SIGINT to wrapper pid={proc.pid}")
        except OSError:
            pass

    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log(f"Backfill job exited cleanly (rc={proc.returncode}).")
            return
        time.sleep(0.5)

    # Escalate to SIGTERM across descendants + wrapper
    log(f"WARN: still alive after {grace_sec}s; escalating to SIGTERM...")
    for p in find_descendants(proc.pid) + [proc.pid]:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log(f"Backfill job terminated after SIGTERM (rc={proc.returncode}).")
            return
        time.sleep(0.5)

    log("WARN: force-killing remaining backfill process group with SIGKILL.")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Preemptible idle-GPU backfill controller for canhazgpu")
    ap.add_argument("--gpu-bin", default="/usr/local/bin/gpu")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--note", default="backfill-job")
    ap.add_argument("--user", default="", help="Optional -u user tag passed to gpu run")
    ap.add_argument("--poll-interval", type=float, default=3.0, help="Seconds between queue/status polls")
    ap.add_argument("--resume-idle-seconds", type=float, default=20.0, help="Continuous idle seconds before resuming")
    ap.add_argument("--graceful-timeout", type=int, default=45, help="Seconds to wait after SIGINT before SIGTERM")
    ap.add_argument("--max-rss-gb", type=float, default=0.0, help="Auto-restart cleanly if RSS exceeds this GB (0=off)")
    ap.add_argument("--target-comm", default="katago", help="Child process name to receive graceful SIGINT")
    ap.add_argument("--pause-file", default="/tmp/canhazgpu_backfill.pause", help="Create this file to pause backfill")
    ap.add_argument("--lock-file", default="/tmp/canhazgpu_backfill.lock")
    ap.add_argument("--vram-idle-mb", type=int, default=150, help="Require VRAM below this MB before resuming")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="Command to run (prefix with --)")
    args = ap.parse_args()

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Missing command after --")

    # Single-instance lock
    lock_fd = open(args.lock_file, "w")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"Another backfill controller already holds {args.lock_file}; exiting.")
        sys.exit(0)
    lock_fd.write(str(os.getpid()) + "\n")
    lock_fd.flush()

    stop_requested = {"flag": False}

    def handle_exit(signum, _frame):
        log(f"Received signal {signum}; shutting down controller gracefully...")
        stop_requested["flag"] = True

    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    gpu_cmd = [
        args.gpu_bin,
        "run",
        "--nonblock",
        "-g",
        str(args.gpus),
        "--idle-timeout",
        "0",
        "-n",
        args.note,
    ]
    if args.user:
        gpu_cmd += ["-u", args.user]
    gpu_cmd += ["--"] + cmd

    log(
        f"Controller started (pid={os.getpid()}): poll={args.poll_interval}s, "
        f"resume_idle={args.resume_idle_seconds}s, max_rss_gb={args.max_rss_gb}, "
        f"pause_file={args.pause_file}"
    )

    proc = None
    idle_since = None
    last_state = None
    last_rss_check = 0.0

    try:
        while not stop_requested["flag"]:
            paused = os.path.exists(args.pause_file)

            if proc is not None:
                rc = proc.poll()
                if rc is not None:
                    log(f"Backfill job ended on its own (rc={rc}); returning to idle watch.")
                    proc = None
                    idle_since = None
                    last_state = None
                    time.sleep(args.poll_interval)
                    continue

                # 1. Manual pause file check
                if paused:
                    graceful_stop(proc, args.target_comm, args.graceful_timeout, f"pause_file={args.pause_file}")
                    proc = None
                    idle_since = None
                    last_state = "PAUSED"
                    continue

                # 2. Preempt immediately if ANYONE enters the canhazgpu queue
                waiting = get_queue_waiting(args.gpu_bin)
                if waiting > 0:
                    graceful_stop(proc, args.target_comm, args.graceful_timeout, f"queue_waiting={waiting}")
                    proc = None
                    idle_since = None
                    last_state = "YIELDED"
                    # Give queued job a brief moment to claim the freshly freed GPU
                    time.sleep(max(args.poll_interval, 5.0))
                    continue

                # 3. Periodic RSS watchdog (prevents long-run memory creep / OOM)
                now = time.monotonic()
                if args.max_rss_gb > 0 and (now - last_rss_check) >= 60.0:
                    last_rss_check = now
                    rss_gb = get_tree_rss_gb(proc.pid)
                    if rss_gb >= args.max_rss_gb:
                        graceful_stop(
                            proc,
                            args.target_comm,
                            args.graceful_timeout,
                            f"rss={rss_gb:.1f}GB >= {args.max_rss_gb:.1f}GB (preventive restart)",
                        )
                        proc = None
                        idle_since = None
                        last_state = "RSS_RECYCLED"
                        continue

                time.sleep(args.poll_interval)
                continue

            # Not running: check if we should stay paused/waiting or resume
            if paused:
                if last_state != "PAUSED":
                    log(f"Paused due to {args.pause_file}; waiting for removal.")
                    last_state = "PAUSED"
                idle_since = None
                time.sleep(args.poll_interval)
                continue

            waiting = get_queue_waiting(args.gpu_bin)
            avail_ok, avail_desc = get_gpu_status(args.gpu_bin, args.gpus)
            vram_mb = get_nvidia_used_mb() if (waiting == 0 and avail_ok) else 999999

            if waiting == 0 and avail_ok and vram_mb < args.vram_idle_mb:
                now = time.monotonic()
                if idle_since is None:
                    idle_since = now
                    if last_state != "COOLING":
                        log(
                            f"GPU idle ({avail_desc}, vram={vram_mb}MB, queue=0); "
                            f"waiting {args.resume_idle_seconds:.0f}s before starting..."
                        )
                        last_state = "COOLING"
                elif (now - idle_since) >= args.resume_idle_seconds:
                    log(f"Launching backfill via: {' '.join(gpu_cmd[:10])} ...")
                    proc = subprocess.Popen(gpu_cmd, start_new_session=True)
                    idle_since = None
                    last_state = "RUNNING"
                    last_rss_check = time.monotonic()
                    time.sleep(max(args.poll_interval, 3.0))
                    continue
            else:
                idle_since = None
                state_desc = f"BUSY(queue={waiting},{avail_desc},vram={vram_mb}MB)"
                if last_state != state_desc:
                    log(f"Standing by: {state_desc}")
                    last_state = state_desc

            time.sleep(args.poll_interval)
    finally:
        if proc is not None and proc.poll() is None:
            graceful_stop(proc, args.target_comm, args.graceful_timeout, "controller_shutdown")
        log("Controller exited cleanly.")


if __name__ == "__main__":
    main()
