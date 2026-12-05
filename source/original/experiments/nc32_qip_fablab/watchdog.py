"""Linux supervisor; only terminates the child it spawned. No GPU allocation."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=36)
    parser.add_argument("--stall-minutes", type=float, default=45)
    args, rest = parser.parse_known_args()
    if args.stall_minutes <= 0 or not 0 < args.hours <= 36:
        parser.error("invalid watchdog budget")
    worker = Path(__file__).with_name("campaign.py")
    spec = args.out / "campaign.json"
    # Persist the clock before worker import or CUDA setup, including first-launch failures.
    clock = args.out / "campaign-clock.json"
    if not clock.exists():
        started = json.loads(spec.read_text())["started"] if spec.exists() else time.time()
        tmp = clock.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(started=started, hours=args.hours)))
        os.replace(tmp, clock)
    budget = json.loads(clock.read_text())
    if budget["hours"] != args.hours:
        parser.error("Resume must keep the original campaign duration")
    started = budget["started"]
    end = started + 3600 * args.hours
    retries = 0
    status = args.out / "status.json"

    def report(state, reason, **extra):
        path = args.out / "watchdog-status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(dict(state=state, reason=reason, time=time.time(), **extra)) + "\n"
        )
        os.replace(tmp, path)

    def export_checkpoints():
        if spec.exists():
            subprocess.run([sys.executable, str(worker.with_name("export_tables.py")),
                            str(args.out), str(args.out / "manuscript"), "--allow-partial"], check=True)

    while time.time() < end and not (args.out / "STOP").exists():
        start = time.time()
        p = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(worker),
                "--out",
                str(args.out),
                "--hours",
                str(args.hours),
                *rest,
            ]
        )
        reason = None
        report("running", "worker started", pid=p.pid, retries=retries)
        try:
            while p.poll() is None:
                try:
                    # Do not start a long wait close to a hard budget boundary.
                    state = json.loads(status.read_text()) if status.exists() else {}
                    expiry = state.get("expire", end) if state.get("worker") == p.pid else end
                    p.wait(timeout=max(0.05, min(5.0, end - time.time(), expiry - time.time())))
                except subprocess.TimeoutExpired:
                    now = time.time()
                    last = max(start, status.stat().st_mtime if status.exists() else start)
                    if now >= end or (args.out / "STOP").exists():
                        reason = "deadline or STOP"
                    elif now >= expiry:
                        reason = "experiment budget"
                    elif now - last >= 60 * args.stall_minutes:
                        reason = "no unit progress"
                    print(
                        json.dumps(
                            dict(
                                event="watchdog",
                                pid=p.pid,
                                seconds_since_progress=now - last,
                                reason=reason,
                            )
                        ),
                        flush=True,
                    )
                    if reason:
                        break
        finally:
            if p.poll() is None:
                if reason in ("experiment budget", "deadline or STOP"):
                    p.kill()
                else:
                    p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        if reason == "deadline or STOP":
            break
        if reason == "experiment budget" or p.returncode == -getattr(signal, "SIGALRM", 14):
            continue  # next worker skips this family's uncompleted jobs
        if not reason and p.returncode == 0:
            export_checkpoints()
            outcome = json.loads(status.read_text())
            report(outcome["status"], outcome["reason"])
            return 0
        if not reason and p.returncode == 75:
            continue
        if not reason and p.returncode not in (-9, -15, 137, 143):
            report("failed", "worker error", exit_code=p.returncode)
            print(f"Worker failed (exit={p.returncode}); inspect errors.jsonl and log.", flush=True)
            return 1
        retries += 1
        if retries > 2:
            report("failed", "watchdog restart limit reached")
            print("Watchdog restart limit reached.", flush=True)
            return 1
    export_checkpoints()
    report("paused", "campaign deadline or STOP")
    print("Budget elapsed or STOP present; verified checkpoints retained.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
