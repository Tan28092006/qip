"""Exact binomial pair counts for 90% power of the noisy adaptive receiver (Section 3).

Success p1 of the fixed receiver at the stated noise point (site-1 report flips 1%,
target flips 0.5%, wait 0.02 T1 with T2 = 0.8 T1, then 1% depolarization) follows from
the branch table of the timing figure. The one-sided test rejects p <= p0 = 0.626862
when the number of correct pairs K satisfies K >= c(n), with c(n) the smallest integer
such that P(K >= c(n) | p0) <= alpha, alpha the normal tail at 3 or 5 standard
deviations. Power P(K >= c(n) | p1) is a sawtooth in n, so every n up to 400,000 is
scanned and the smallest n with power >= 0.9 is reported.
"""

from math import exp

import numpy as np
from scipy.stats import binom, norm

P0 = 313431 / 500000


def noisy_success(branch=0.01, target=0.005, depolarize=0.01, wait=0.02, t2=0.8):
    vb, vt = (1 - 2 * branch) ** 2, (1 - 2 * target) ** 2
    gain = (1 - depolarize) * exp(-wait / t2)  # both target axes are transverse
    table = []
    for positive, mean in ((True, 3 / 8), (False, 1 / 8)):
        even = (1 + vb * mean) / 2
        a = vt * gain / 2 if positive else 0.0
        b = 0.0 if positive else vt * gain / 2
        table.append(
            [
                even * (1 + a) / 2,
                even * (1 - a) / 2,
                (1 - even) * (1 + b) / 2,
                (1 - even) * (1 - b) / 2,
            ]
        )
    return (table[0][0] + table[0][3] + table[1][1] + table[1][2]) / 2


def critical(n, alpha):
    c = binom.isf(alpha, n, P0).astype(np.int64) + 1
    c += binom.sf(c - 1, n, P0) > alpha
    c -= binom.sf(c - 2, n, P0) <= alpha
    assert np.all(binom.sf(c - 1, n, P0) <= alpha) and np.all(binom.sf(c - 2, n, P0) > alpha)
    return c


def main():
    p1 = noisy_success()
    assert abs(p1 - 0.6324938271653171) < 1e-15 and noisy_success(0, 0, 0, 0) == 41 / 64
    n = np.arange(1, 400_001)
    for sigma, expected in ((3, 134_832), (5, 290_285)):
        alpha = norm.sf(sigma)
        c = critical(n, alpha)
        power = binom.sf(c - 1, n, p1)
        first = int(np.argmax(power >= 0.9))
        settled = int(np.flatnonzero(power < 0.9)[-1]) + 1
        print(
            f"{sigma} sigma: smallest n={n[first]} (critical {c[first]}, power "
            f"{power[first]:.6f}); power >= 0.9 for every scanned n >= {n[settled]}"
        )
        assert n[first] == expected
    print(f"p1={p1:.10f}")


if __name__ == "__main__":
    main()
