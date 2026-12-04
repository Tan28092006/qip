"""Recompute the three-site grid scores in Appendix E on a CPU."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from verify_protocols import instrument_score, physical_delta


def replay(path):
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    x_basis = np.kron(np.kron(hadamard, hadamard), hadamard).T
    # Group X-basis rows by parity on the two oblique sites or on all sites.
    parity_instruments = [
        x_basis[sorted(range(8), key=lambda bits: (bits & mask).bit_count() % 2)]
        for mask in (0b011, 0b111)
    ]
    parity_gaps, best_gaps = {}, {}
    searched = 0
    with ZipFile(path) as archive:
        campaign = json.loads(archive.read("campaign.json"))["key"]
        for chunk in range(405):
            stem = f"units/three-map-{chunk:04d}"
            record = json.loads(archive.read(f"{stem}.json"))
            payload = record["payload"]
            artifact = archive.read(f"{stem}.npz")
            if (
                record["campaign"] != campaign
                or sha256(artifact).hexdigest() != payload["artifact_sha256"]
            ):
                raise ValueError(f"{stem}: checkpoint identity or artifact digest mismatch")
            with np.load(BytesIO(artifact), allow_pickle=False) as data:
                isometries = data["isometries"]
            rows = payload["result"]["rows"]
            indices = sorted(row["artifact_row"] for row in rows if "artifact_row" in row)
            if (
                isometries.shape != (len(indices), 64, 8)
                or indices != list(range(len(indices)))
            ):
                raise ValueError(f"{stem}: invalid index or instrument shape")
            for row in rows:
                point = (row["i"], row["j"])
                if point in best_gaps:
                    raise ValueError(f"Duplicate grid point: {point}")
                i, j = point
                delta = physical_delta([1.0, i / 81, j / 81])
                joint = 0.5 + np.abs(np.linalg.eigvalsh(delta)).sum() / 4
                pair, full = (instrument_score(delta, v, 4) for v in parity_instruments)
                parity = best = max(pair, full)
                actual = [joint, pair, full]
                expected = [row["joint"], row["pair_parity"], row["full_parity"]]
                if "artifact_row" in row:
                    v = isometries[row["artifact_row"]]
                    if not np.linalg.norm(v.conj().T @ v - np.eye(8), ord=2) < 1e-12:
                        raise ValueError(f"{point}: not an isometry to numerical tolerance")
                    score = instrument_score(delta, v, 4)
                    best = max(parity, score)
                    actual.append(score)
                    expected.append(row["search_best"])
                    searched += 1
                if not np.allclose(actual, expected, atol=1e-12, rtol=0):
                    raise ValueError(f"{point}: CPU scores {actual} differ from {expected}")
                parity_gaps[point] = joint - parity
                best_gaps[point] = joint - best

    expected_points = {(i, j) for i in range(1, 81) for j in range(i, 81)}
    if best_gaps.keys() != expected_points or searched != 1657:
        raise ValueError("Incomplete grid or unexpected count of searched instruments")
    parity_worst = max(parity_gaps, key=parity_gaps.get)
    best_worst = max(best_gaps, key=best_gaps.get)
    return {
        "grid_points": len(best_gaps),
        "searched_instruments": searched,
        "largest_parity_shortfall": parity_gaps[parity_worst],
        "largest_parity_shortfall_point": parity_worst,
        "largest_best_shortfall": best_gaps[best_worst],
        "largest_best_shortfall_point": best_worst,
    }


if __name__ == "__main__":
    print(json.dumps(replay(Path(__file__).with_name("row2-grid.zip")), indent=2))
