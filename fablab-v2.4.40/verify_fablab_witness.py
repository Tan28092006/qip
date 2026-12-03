"""Replay the exported FabLab two-qubit witness by independent quadrature."""

from pathlib import Path

import numpy as np

from verify_protocols import instrument_score, physical_delta


def main():
    with np.load(Path(__file__).with_name("three-witness-0556.npz"), allow_pickle=False) as archive:
        isometry = archive["isometry"]
    assert isometry.shape == (64, 8)
    left, singular, right = np.linalg.svd(isometry, full_matrices=False)
    assert np.max(np.abs(singular - 1)) < 1e-13
    isometry = left @ right
    assert np.linalg.norm(isometry.conj().T @ isometry - np.eye(8), ord=2) < 1e-13

    delta = physical_delta([1.0, 0.5, 2**-0.5])
    joint = 0.5 + np.linalg.norm(delta, ord="nuc") / 4
    score = instrument_score(delta, isometry, memory=4)
    assert abs(score - 0.6577088819576076) < 1e-12
    assert 0 < joint - score < 1.666e-5
    print(f"two-qubit score={score:.12f}; joint={joint:.12f}; gap={joint - score:.10g}")


if __name__ == "__main__":
    main()
