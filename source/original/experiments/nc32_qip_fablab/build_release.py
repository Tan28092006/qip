"""Package only QIP campaign sources. No datasets, credentials or live run state."""

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def package(out):
    paper = ROOT / "docs/reports/nc32-redesign-2026-11-25/QIP/v2.4.31"
    files = [
        ROOT / "pyproject.toml",
        ROOT / "experiments/nc32_journal/check_paired_transfer.py",
        ROOT / "src/qhsi/__init__.py",
        ROOT / "src/qhsi/paths.py",
        ROOT / "src/qhsi/utils/__init__.py",
        ROOT / "src/qhsi/utils/io.py",
        ROOT / "src/qhsi/utils/runtime.py",
        ROOT / "tests/test_b_qip_two_copy.py",
        ROOT / "tests/test_qip_phase_witness.py",
        paper / "QIP-verification.zip",
        paper / "QIP.pdf",
        paper / "QIP-HotCRP.md",
        *sorted(paper.glob("*.tex")),
        *sorted((ROOT / "tests").glob("test_qip_fablab_*.py")),
        *sorted(p for p in HERE.iterdir() if p.suffix in {".sh", ".py", ".md"}),
    ]
    commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("GIT_SHA.txt", commit + "\n")
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    print(hashlib.sha256(out.read_bytes()).hexdigest(), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    package(ap.parse_args().out)
