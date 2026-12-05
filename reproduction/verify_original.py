"""Regenerate the earlier manuscript simulations from the recorded source and seeds."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/original"))
from experiments.nc32_qip_fablab import extension, memory, noise


def close(actual, expected, label, atol=1e-11):
    if not np.allclose(actual, expected, atol=atol, rtol=0):
        raise AssertionError(f"{label}: {actual} != {expected}")


def main():
    torch.set_num_threads(2)
    with zipfile.ZipFile(ROOT / "frontier-v2.4.41/simulation-results.zip") as z:
        stored = json.loads(z.read("verified-results.json"))
        manifest = json.loads(z.read("manifest_4d01df5.json"))
        for relative, digest in manifest["source_sha256"].items():
            data = (ROOT / "source/original" / relative).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest, relative
        report = {"original_source_hashes": len(manifest["source_sha256"])}

        # Regenerate count laws, rather than treating rounded scores as an oracle.
        counts = noise.run({"kind": "z-count", "copies_per_input": 16, "phi_over_pi": .75},
                           "cpu", 42)
        for key in ("success", "a_count_success", "count_given_class"):
            close(counts[key], stored["noise-z-16"][key], key)
        report["sixteen_copy_counts"] = {key: counts[key] for key in ("success", "a_count_success")}

        witness = memory.run({"kind": "control"}, "cpu", 42)
        for key, value in witness.items():
            close(value, stored["memory-control"][key], key)
        report["weak_and_strong_witnesses"] = witness
        # Re-evaluate all saved bases of the earlier 16-group projector search.
        delta = memory._delta([[1., .5, 2**-.5]], "cpu").to(torch.complex128)
        for i in range(16):
            item = stored[f"memory-search-{i:02}"]
            basis = torch.tensor(np.array(item["basis_real"]) + 1j*np.array(item["basis_imag"]))
            close(basis.mH @ basis, np.eye(8), "projector basis")
            close(memory._score(delta, basis[None]).item(), item["best"], "projector score")
            assert abs(item["best"] - witness["strong_full_parity"]) < 1e-11
        report["saved_projector_search_bases"] = 16

        grids = {}
        for sites in (3, 4):
            rows = [row for key, item in stored.items() if key.startswith(f"memory-map-{sites}-")
                    for row in item["rows"]]
            size = 80 if sites == 3 else 32
            assert len(rows) == size * (size + 1) // 2
            errors = []
            for start in range(0, len(rows), 4):
                part = rows[start:start + 4]
                actual = memory._map([(p["s"], p["t"]) for p in part], sites, "cpu")
                for a, b in zip(actual, part, strict=True):
                    for key in ("joint", "achieved", "full_parity"):
                        close(a[key], b[key], f"r={sites} {key}")
                        errors.append(abs(a[key] - b[key]))
            region = [p for p in rows
                      if p["s"]**2 + p["t"]**2 + 3*p["s"]*p["t"]/np.sqrt(2) < 1]
            grids[str(sites)] = {"points": len(rows), "in_sufficient_region": len(region),
                                "largest_shortfall": max(p["best_parity_loss_upper"] for p in rows),
                                "maximum_cpu_score_difference": max(errors)}
        assert [grids[str(r)]["in_sufficient_region"] for r in (3, 4)] == [1583, 256]
        report["original_parity_grids"] = grids

        # Seeded rank scan statistics are evidence, not a new rank certificate.
        rank_records = [v for k, v in stored.items() if k.startswith("memory-rank-")]
        assert len(rank_records) == 64
        report["rank_scan_records"] = len(rank_records)

        control = extension.run({"name": "extension-control", "kind": "control"}, "cpu", 42)
        close(control["rzz_point7"], .6231812162485575, "non-Clifford control")
        assert control["paired_reference_max_abs"] < 1e-12
        assert control["depth4_reference_max_abs"] < 1e-12
        close(control["omitted_layer3_readout_contrast"],
              stored["extension-control"]["omitted_layer3_readout_contrast"], "missing boundary edge")
        report["six_site_transfer_controls"] = control
        rzz = [v for k, v in stored.items() if k.startswith("extension-rzz-")]
        for item in rzz:
            result = extension.run(item["job"], "cpu", item["seed"])
            close([result["p1"], result["p2"]], [item["p1"], item["p2"]], item["job"]["name"])
        report["non_clifford_scan_points"] = len(rzz)

        # Regenerate each of the six Table 6 Monte Carlo experiments, including
        # statevectors and finite shots, from its recorded seed.
        table_six = []
        for sites in (8, 10, 12):
            for layers in (2, 4):
                name = f"extension-transfer-{sites}-{layers}-euler-1"
                item = stored[name]
                result = extension.run(item["job"], "cpu", item["seed"])
                close(result["kernel"], item["kernel"], name + " transfer")
                for scheme in ("shared_seed", "finite_shot", "independent_seeds"):
                    observed, expected = result["sampling"][scheme], item["sampling"][scheme]
                    assert observed["count"] == expected["count"]
                    close([observed["mean"], observed["se"]],
                          [expected["mean"], expected["se"]], name + " " + scheme)
                table_six.append({"sites": sites, "layers": layers, "seed": item["seed"],
                                  "kernel": result["kernel"], "sampling": result["sampling"]})
                print(json.dumps({"event": "kernel_regenerated", "sites": sites, "layers": layers}),
                      flush=True)
        report["table_6_regenerated"] = table_six

        # Regenerate the 4096-triple experiment and both arms of the later fixed design.
        original = noise.run({"kind": "three-copies", "shot_seed": 20261203}, "cpu", 42)
        assert original["shots"]["shared"]["correct"] == 2108
        assert original["shots"]["redrawn"]["correct"] == 2089
        report["original_three_copy_shots"] = original["shots"]
        with tempfile.TemporaryDirectory() as tmp:
            for name in z.namelist():
                if name.startswith("three-copy-followup/"):
                    target = Path(tmp) / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(name))
            follow = Path(tmp) / "three-copy-followup"
            expected = json.loads((follow / "observed/result.json").read_bytes())
            output = subprocess.check_output([sys.executable, "-B", str(follow / "run.py"),
                                              str(follow / "regenerated")], cwd=follow)
            regenerated = json.loads(output)
            for arm, count in (("shared", 17155), ("redrawn", 16389)):
                assert regenerated["arms"][arm]["correct"] == expected["arms"][arm]["correct"] == count
            with (np.load(follow / "regenerated/shots.npz") as actual,
                  np.load(io.BytesIO(z.read("three-copy-followup/observed/shots.npz"))) as saved):
                for key in actual.files:
                    assert np.array_equal(actual[key], saved[key])
            report["followup_three_copy_shots"] = regenerated

    print(json.dumps({"all_ok": True, **report}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O: the numerical checks require assertions.")
    main()
