"""Replay the Section 3 binomial design against the rounded level-13 bound."""

import numpy as np
from scipy.stats import binom, norm

import verify_sample_sizes as previous


def main():
    previous.P0 = 125261 / 200000
    p_noisy = previous.noisy_success()
    assert abs(p_noisy - 0.6324938271653171) < 1e-15
    threshold = int(previous.critical(np.array([50_000]), norm.sf(5))[0])
    ideal, noisy = binom.sf(threshold - 1, 50_000, [41 / 64, p_noisy])
    assert threshold == 31_856
    assert round(ideal, 4) == 0.9492 and round(noisy, 5) == 0.01608
    print(f"n=50000: critical={threshold}, power={ideal:.8f} (ideal), {noisy:.8f} (noisy)")

    n = np.arange(1, 400_001)
    for sigma, expected in ((3, (111_696, 111_993)), (5, (240_468, 240_776))):
        threshold = previous.critical(n, norm.sf(sigma))
        good = binom.sf(threshold - 1, n, p_noisy) >= 0.9
        first = n[np.flatnonzero(good)[0]]
        settled = n[np.flatnonzero(~good)[-1] + 1]
        assert (first, settled) == expected
        print(f"{sigma} sigma: smallest n={first}; power >= 0.9 for all scanned n >= {settled}")


if __name__ == "__main__":
    main()
