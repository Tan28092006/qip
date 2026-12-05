"""Run every manuscript numerical replay on a CPU from this public checkout."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from reproduction.verify_campaigns import check_campaign

ROOT = Path(__file__).resolve().parent


def verify_files(root):
    hashes = json.loads((root / "reproduction/checksums.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        data = (root / name).read_bytes()
        # Text files outside source/original follow Git's checkout line endings.
        if name.endswith((".py", ".md", ".txt", ".json")) and not name.startswith("source/original/"):
            data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    return len(hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduction-report.json"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O: the numerical checks require assertions.")
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
                   "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
    report = {"all_ok": False, "python": platform.python_version(), "platform": platform.platform(),
              "packages": {name: importlib.metadata.version(name)
                           for name in ("numpy", "scipy", "sympy", "mpmath", "torch", "pytest")},
              "verified_files": verify_files(ROOT), "stages": []}
    frontier = ROOT / "frontier-v2.4.41"
    older = ROOT / "fablab-v2.4.40"

    def run(name, command, cwd=ROOT, expected_json=None):
        print(json.dumps({"event": "started", "stage": name}), flush=True)
        start = time.perf_counter()
        completed = subprocess.run([sys.executable, "-B", *map(str, command)], cwd=cwd,
                                   env=environment, text=True, encoding="utf-8", capture_output=True,
                                   check=False)
        item = {"stage": name, "command": list(map(str, command)), "returncode": completed.returncode,
                "wall_s": time.perf_counter() - start, "stdout": completed.stdout,
                "stderr": completed.stderr}
        report["stages"].append(item)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"{name} failed:\n{completed.stdout}\n{completed.stderr}")
        if expected_json:
            parsed = json.loads(completed.stdout)
            assert parsed["all_ok"] and parsed["checked"] == expected_json
        print(json.dumps({"event": "passed", "stage": name}), flush=True)

    with tempfile.TemporaryDirectory(prefix="qip-replay-") as tmp:
        scratch = Path(tmp)
        for stem, kind, count in [("hard", "hard_points", 56), ("noise", "noise", 1080)]:
            archive = frontier / f"qip-{stem}-v2441-results.tar.gz"
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    parts = Path(member.name).parts
                    assert parts and parts[0] == f"results-{stem}-v2441" and ".." not in parts
                    assert member.isfile() or member.isdir()
                tar.extractall(scratch, filter="data")
            path = scratch / f"results-{stem}-v2441"
            report[stem + "_provenance"] = check_campaign(ROOT, path, kind)
            flags = ["--hard-points-only"] if stem == "hard" else []
            run(kind, [frontier / "verify_protocols.py", path, *flags], expected_json=count)
        run("new_tests", ["-m", "unittest", "discover", "-s", ROOT / "tests", "-v"])
        run("exact_basis_family", ["-m", "pytest", "-q", ROOT / "test_qip_classical_basis.py"])
        run("classical_lower_endpoint", [ROOT / "c_q1a_basis.py"])
        run("classical_level_7", [ROOT / "c_q1a_extension.py", 7, "--load", ROOT / "level7.npz"])
        run("classical_level_13", [older / "verify_dps.py", older / "classical-dps-13.npz"])
        run("exact_rank_witnesses", [ROOT / "c_q1b_exact.py", "witness"])
        run("two_qubit_instrument", [older / "verify_fablab_witness.py"], cwd=older)
        run("row_2_grid", [older / "verify_row2_grid.py"], cwd=older)
        run("table_1_and_full_binomial_scans", [ROOT / "reproduction/verify_missing.py"])
        run("fixed_receiver_binomial", [older / "verify_fablab_sample_sizes.py"], cwd=older)
        run("memory_gap_certificate", [frontier / "verify_memory_gap.py"])
        run("sixteen_copy_helstrom", [frontier / "verify_sixteen_copies.py"])
        run("earlier_simulations_and_kernel_regeneration", [ROOT / "reproduction/verify_original.py"])
        run("rank_threshold_scan", [ROOT / "reproduction/verify_rank_scan.py"])
    report["all_ok"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": True, "stages": len(report["stages"]),
                      "report": str(args.output.resolve())}), flush=True)


if __name__ == "__main__":
    main()
