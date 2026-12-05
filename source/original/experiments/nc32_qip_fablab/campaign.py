"""Sequential checkpointed QIP campaign. Use run_fablab.sh on the lab machine."""

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from qhsi.utils.io import file_sha256, save_json, write_manifest
from qhsi.utils.runtime import JsonlLogger, apply_resource_caps, gpu_snapshot, write_status

STAGES = ("noise", "memory", "extension", "memory_rank")


def digest(data):
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def worklist(profile):
    tasks = []
    for name in STAGES:
        module = importlib.import_module(name)
        for tier in ["pilot"] if profile == "pilot" else ["pilot", "full"]:
            tasks.extend((name, job) for job in module.jobs(tier))
    # Full stages may deliberately include their pilot jobs as well.
    unique = {}
    for stage, job in tasks:
        name = job["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid job name {name!r}")
        unit = json.loads(json.dumps([stage, job]))
        if name in unique and unique[name] != unit:
            raise ValueError(f"Conflicting jobs: {name}")
        unique[name] = unit
    return list(unique.values())


def provenance():
    files = [
        *HERE.glob("*.py"),
        *HERE.glob("*.sh"),
        ROOT / "src/qhsi/utils/io.py",
        ROOT / "src/qhsi/utils/runtime.py",
        ROOT / "src/qhsi/paths.py",
        ROOT / "experiments/nc32_journal/check_paired_transfer.py",
    ]
    return {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(files)}


def load_result(path, key, job):
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record["campaign"] != key
        or record["job"] != job
        or record["sha256"] != digest(record["payload"])
    ):
        raise ValueError(f"Checkpoint mismatch: {path}")
    return record["payload"]


@contextlib.contextmanager
def worker_lock(out):
    with (out / ".worker.lock").open("a+b") as handle:
        if os.name == "posix":
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def worker(args):
    import numpy as np
    import scipy
    import torch

    out = args.out
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    caps = apply_resource_caps(
        num_threads=2, gpu_mem_fraction=0.20 if args.device == "cuda" else None, device=args.device
    )
    tasks = worklist(args.profile)
    identity = dict(
        profile=args.profile,
        seed=args.seed,
        source=provenance(),
        jobs=digest(tasks),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        scipy=scipy.__version__,
        device=args.device,
        hours=args.hours,
        experiment_hours=args.experiment_hours,
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    )
    key = digest(identity)
    spec = out / "campaign.json"
    if spec.exists():
        run = json.loads(spec.read_text(encoding="utf-8"))
        if run["identity"] != identity or run["key"] != key:
            raise ValueError("Resume identity changed. Use a separate output directory.")
    else:
        if any((out / "units").glob("*.json")):
            raise ValueError("Missing identity for existing checkpoints")
        clock = out / "campaign-clock.json"
        started = json.loads(clock.read_text())["started"] if clock.exists() else time.time()
        run = dict(key=key, identity=identity, started=started, count=len(tasks))
        save_json(run, spec)
    if not list(out.glob("manifest_*.json")):
        write_manifest(
            out,
            campaign=key,
            environment="FabLab" if args.device == "cuda" else "CPU check",
            dataset="synthetic; no external dataset",
            seed=args.seed,
            limits=caps,
            hardware=gpu_snapshot() if args.device == "cuda" else {},
            source_sha256=identity["source"],
            **{"torch_version": str(torch.__version__)},
        )
    deadline = run["started"] + 3600 * args.hours
    session_start = time.monotonic()
    logger = JsonlLogger(out / "events.jsonl")
    (out / "units").mkdir(exist_ok=True)
    (out / "budgets").mkdir(exist_ok=True)
    skipped = {}
    completed = 0
    for index, (stage, job) in enumerate(tasks):
        name = job["name"]
        path = out / "units" / f"{name}.json"
        if path.exists():
            load_result(path, key, job)
            completed += 1
            continue
        if time.time() >= deadline or (out / "STOP").exists():
            write_status(out / "status.json", "paused", reason="deadline or STOP", next_job=name)
            return 0
        if time.monotonic() - session_start >= 9 * 3600:
            write_status(out / "status.json", "paused", reason="session rollover", next_job=name)
            return 75
        # The family's first start (including its pilot) is immutable across
        # interruptions. Downtime is charged conservatively. Families are contiguous.
        budget_path = out / "budgets" / f"{stage}.json"
        if not budget_path.exists():
            save_json(
                dict(
                    campaign=key, deadline=min(deadline, time.time() + 3600 * args.experiment_hours)
                ),
                budget_path,
            )
        budget = json.loads(budget_path.read_text())
        if budget["campaign"] != key:
            raise ValueError(f"Budget identity mismatch for {stage}")
        if time.time() >= budget["deadline"]:
            skipped[stage] = skipped.get(stage, 0) + 1
            continue
        seed = int(digest([args.seed, name])[:8], 16)
        write_status(
            out / "status.json",
            "running",
            job=name,
            stage=stage,
            worker=os.getpid(),
            expire=budget["deadline"],
            completed=completed,
            total=len(tasks),
        )
        logger.log(event="start", job=name, index=index, seed=seed)
        start = time.monotonic()
        if os.name == "posix":
            # Default SIGALRM terminates even during a blocking native CUDA call.
            # The supervisor resumes at the next unexpired family.
            signal.setitimer(signal.ITIMER_REAL, max(0.001, budget["deadline"] - time.time()))
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        payload = importlib.import_module(stage).run(job, args.device, seed)
        if args.device == "cuda":
            torch.cuda.synchronize()
        # Disallow NaN/non-JSON payloads rather than writing an unusable result.
        record = dict(
            campaign=key,
            job=job,
            payload=payload,
            sha256=digest(payload),
            seed=seed,
            seconds=time.monotonic() - start,
            gpu=gpu_snapshot() if args.device == "cuda" else {},
        )
        save_json(record, path)
        if os.name == "posix":
            signal.setitimer(signal.ITIMER_REAL, 0)
        completed += 1
        logger.log(event="checkpoint", job=name, seconds=record["seconds"], sha256=record["sha256"])
    write_status(
        out / "status.json",
        "paused" if skipped else "completed",
        reason="experiment_budget" if skipped else "all checkpoints verified",
        completed=completed,
        total=len(tasks),
        missing_after_deadline=skipped,
        campaign=key,
    )
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=("pilot", "full"), default="full")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--hours", type=float, default=36.0)
    ap.add_argument("--experiment-hours", type=float, default=9.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if not (0 < args.hours <= 36 and 0 < args.experiment_hours <= 9):
        ap.error("Expected hours in (0,36] and experiment-hours in (0,9]")
    args.out.mkdir(parents=True, exist_ok=True)
    with worker_lock(args.out):
        try:
            return worker(args)
        except Exception as exc:
            # Never mark a different run failed on identity conflict.
            JsonlLogger(args.out / "errors.jsonl").log(event="worker_error", error=repr(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
