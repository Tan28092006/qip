"""Recompute the numerical rank scan, retaining its stated tolerance caveat."""

import json
import sys
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/original"))
from experiments.nc32_qip_fablab import memory_rank


def main():
    torch.set_num_threads(2)
    with zipfile.ZipFile(ROOT / "frontier-v2.4.41/simulation-results.zip") as z:
        records = json.loads(z.read("verified-results.json"))
    entries = [(k, v) for k, v in records.items() if k.startswith("memory-rank-")]
    assert len(entries) == 64
    sensitive = [k for k, v in entries if not v["tolerance_stable"]]
    assert len(sensitive) == 4
    actual_sensitive = []
    for name, saved in entries:
        actual = memory_rank.run({"sines": saved["sines"]}, "cpu", saved["seed"])
        assert abs(actual["joint"] - saved["joint"]) < 1e-12
        if not saved["tolerance_stable"]:
            assert abs(saved["weak_condition_margin"]) < 1e-10
        else:
            assert actual["constraint_rank"] == saved["constraint_rank"], name
        if not actual["tolerance_stable"]:
            actual_sensitive.append(name)
    print(json.dumps({"all_ok": True, "checked": 64, "original_sensitive": sensitive,
                      "cpu_sensitive": actual_sensitive,
                      "claim": "Numerical scan only; exact rank witnesses are separate."}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O: the numerical checks require assertions.")
    main()
