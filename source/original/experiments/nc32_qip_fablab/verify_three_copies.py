"""Local audit of shared-draw experiments. Run: python -B verify_three_copies.py"""

from functools import reduce
from itertools import product

import numpy as np
from scipy.stats import binom, binomtest


I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
BIAS, VISIBILITY = 1 / 8, 3 / 4


def check_moments(name, weights, classes, axis, expected_third):
    """Compare trace norms and one fixed product measurement, using equal priors."""
    success = []
    for copies in (1, 2, 3):
        moments = []
        for states in classes:
            moments.append(sum(
                weight * reduce(np.kron, [state] * copies)
                for weight, state in zip(weights, states, strict=True)
            ))
        difference = moments[0] - moments[1]
        joint = 0.5 + np.abs(np.linalg.eigvalsh(difference)).sum() / 4
        observable = reduce(np.kron, [axis] * copies)
        parity = 0.5 + abs(np.trace(observable @ difference)) / 4
        np.testing.assert_allclose(joint, parity, atol=1e-13, rtol=0)
        success.append(joint)
    np.testing.assert_allclose(success, [0.5, 0.5, expected_third], atol=1e-13, rtol=0)
    return {"model": name, "p_shared": [float(p) for p in success]}


def one_site(nodes, harmonic, channel, expected):
    theta = 2 * np.pi * np.arange(nodes) / nodes
    weights = (1 + harmonic * np.cos(3 * theta)) / nodes
    classes = []
    for label in (1, -1):
        if channel:
            states = [(I + (BIAS + label * VISIBILITY * np.cos(t)) * Z) / 2 for t in theta]
        else:
            states = [(I + label * (np.cos(t) * X + np.sin(t) * Y)) / 2 for t in theta]
        classes.append(states)
    name = f"one site: nodes={nodes}, harmonic={harmonic}, channel={channel}"
    return check_moments(name, weights, classes, Z if channel else X, expected)


def two_uniform_sites():
    nodes = 32
    coords = np.cos(2 * np.pi * np.arange(nodes) / nodes)
    f = np.array([(x + u + x * u) / 3 for x, u in product(coords, repeat=2)])
    classes = [[(I + (BIAS + sign * VISIBILITY * value) * Z) / 2 for value in f]
               for sign in (1, -1)]
    return check_moments("two uniform sites, channel", np.full(len(f), 1 / len(f)),
                         classes, Z, 0.5 + VISIBILITY**3 / 36)


def draw_angles(rng, count):
    """Rejection sample the continuous density (1 + cos(3 theta)) / (2 pi)."""
    accepted = []
    remaining = count
    while remaining > 0:
        candidates = rng.uniform(0, 2 * np.pi, 2 * remaining)
        angles = candidates[rng.random(len(candidates)) < (1 + np.cos(3 * candidates)) / 2]
        accepted.append(angles)
        remaining -= len(angles)
    return np.concatenate(accepted)[:count]


def shot_check(seed):
    n = 4096
    rng = np.random.default_rng(seed)
    p = 0.5 + VISIBILITY**3 / 16
    critical = int(binom.isf(0.01, n, 0.5)) + 1
    counts = {"seed": seed, "triples": n, "alpha": .01, "critical": critical,
              "power": float(binom.sf(critical - 1, n, p))}
    for mode in ("shared", "redrawn"):
        labels = rng.choice([-1, 1], n)
        theta = draw_angles(rng, n if mode == "shared" else 3 * n).reshape(n, -1)
        probability_x = (1 + np.cos(theta)) / 2
        x = np.where(rng.random((n, 3)) < probability_x, 1, -1)
        probability_z = (1 + BIAS + labels[:, None] * VISIBILITY * x) / 2
        z = np.where(rng.random((n, 3)) < probability_z, 1, -1)
        count = int(np.count_nonzero(z.prod(axis=1) == labels))
        result = binomtest(count, n, 0.5, alternative="greater")
        counts[mode] = {"correct": count, "p_value": float(result.pvalue)}
    return counts


def evaluate(seed=20261203):
    controls = [one_site(32, 0, False, .5), one_site(3, 0, False, 5/8), two_uniform_sites()]
    sweep = []
    for a in (-1., -.5, 0., .5, 1.):
        sweep.append({
            "a": a,
            "unitary": one_site(32, a, False, .5 + abs(a)/16),
            "measure_prepare": one_site(32, a, True, .5 + abs(a)*VISIBILITY**3/16),
        })
    return {"backend": "cpu", "controls": controls, "sweep": sweep, "shots": shot_check(seed)}


if __name__ == "__main__":
    import json
    print(json.dumps(evaluate(), indent=2))
