"""CPU checks for manuscript calculations not covered by the earlier release."""

import json
import math
import sys
from functools import reduce
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL_UPPER = 0.626305
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])


def kron(*matrices):
    return reduce(np.kron, matrices)


def rotation(axis, angle):
    return np.cos(angle / 2) * I - 1j * np.sin(angle / 2) * axis


def table_one():
    """Literal output-state quadrature, independent of the stored table."""
    bits = np.array(list(product((0, 1), repeat=3)))
    ring = np.diag((-1.0) ** (bits[:, 0] * bits[:, 1]
                           + bits[:, 1] * bits[:, 2] + bits[:, 2] * bits[:, 0]))
    tail = ring @ kron(rotation(Y, -np.pi / 2) @ rotation(Z, -np.pi / 4), I, I)
    observable = tail @ ring @ kron((X - Y) / np.sqrt(2), I, I) @ ring.conj().T @ tail.conj().T
    grid = 2 * np.pi * np.arange(3) / 3
    rows = []
    for alpha, beta in [(0.0, 0.0), (np.pi / 12, 0.0), (np.pi / 12, -np.pi / 8)]:
        local = [rotation(Z, 3 * np.pi / 4), rotation(X, alpha), rotation(X, beta)]
        preparations = np.column_stack([
            kron(*(gate @ rotation(Y, u)[:, 0] for gate, u in zip(local, angles)))
            for angles in product(grid, repeat=3)
        ])
        moments = []
        for label_angle in (0, np.pi):
            states = tail @ kron(rotation(Y, label_angle), I, I) @ ring @ preparations
            np.testing.assert_allclose(states @ states.conj().T / 27, np.eye(8) / 8,
                                       atol=1e-13, rtol=0)
            copies = np.column_stack([np.kron(v, v) for v in states.T])
            moments.append(copies @ copies.conj().T / 27)
        delta = moments[0] - moments[1]
        parity = lambda a, difference=delta: float(0.5 + abs(np.trace(np.kron(a, a) @ difference)) / 4)
        values = [parity(kron(Z, I, I)), parity(observable),
                  float(0.5 + np.abs(np.linalg.eigvalsh(delta)).sum() / 4),
                  min(1.0, 0.5 + np.abs(np.sin(2 * np.array([3 * np.pi / 4, alpha, beta]))).sum() / 8)]
        rows.append({"alpha": alpha, "beta": beta, "values": values,
                     "rounded": [round(value, 6) for value in values]})
    return rows


def binomial_scan(success, limit=400_000):
    """Scan every n, not a window, and check the exact one-sided rejection rule."""
    if not math.isfinite(success) or not CLASSICAL_UPPER < success <= 1 or limit < 1:
        raise ValueError("Require p0 < success <= 1 and a positive scan limit")
    n = np.arange(1, limit + 1)
    results = []
    for sigma in (3, 5):
        alpha = norm.sf(sigma)
        critical = binom.isf(alpha, n, CLASSICAL_UPPER).astype(np.int64) + 1
        critical += binom.sf(critical - 1, n, CLASSICAL_UPPER) > alpha
        critical -= binom.sf(critical - 2, n, CLASSICAL_UPPER) <= alpha
        assert np.all(binom.sf(critical - 1, n, CLASSICAL_UPPER) <= alpha)
        assert np.all(binom.sf(critical - 2, n, CLASSICAL_UPPER) > alpha)
        power = binom.sf(critical - 1, n, success)
        hits = np.flatnonzero(power >= 0.9)
        if not len(hits):
            results.append({"sigma": sigma, "first_n": None, "scan_limit": limit})
            continue
        first = hits[0]
        results.append({"sigma": sigma, "first_n": int(n[first]),
                        "critical": int(critical[first]), "power": float(power[first]),
                        "scan_limit": limit, "exact_scan": True})
    return results


def main():
    table = table_one()
    expected = [[.531250, .625000, .625000, .625000],
                [.529157, .625000, .640625, .687500],
                [.524887, .625000, .657726, .775888]]
    assert [row["rounded"] for row in table] == expected
    report = json.loads((ROOT / "frontier-v2.4.41/verify-row4.json").read_text(encoding="utf-8"))
    reference = report["reference"]
    designs = {}
    for key, counts in [("fixed_receiver_success", [111_696, 240_468]),
                        ("success", [49_487, 106_566])]:
        designs[key] = binomial_scan(reference[key])
        assert [row["first_n"] for row in designs[key]] == counts
    print(json.dumps({"table_1": table, "reference_noise_full_scans": designs}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O: the numerical checks require assertions.")
    main()
