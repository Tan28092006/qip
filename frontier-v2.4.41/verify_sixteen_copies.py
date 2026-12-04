"""Exact k-copy Helstrom optimum for the one-changed-site ring at phi = 3*pi/4.

The two classes differ only at site 0, whose circle normals are perpendicular there
(sin(theta_0) = |sin 2phi| = 1). The neighbors' circles are unchanged and the angles are
independent, so their k-copy moments are a common tensor factor and drop out of the
trace norm. For site 0, k copies of a pure circle state lie in the symmetric subspace
(dimension k+1). With normal z the uniform circle average is diag(C(k,j))/2^k in the
Dicke basis; normal x is its image under H^(k) (exact rational/sqrt entries via
Krawtchouk polynomials). Helstrom success = 1/2 + ||rho_+ - rho_-||_1 / 4.

An independent check builds the 2^k-dimensional physical states for k <= 10 with
(k+1)-node quadrature, exact for this degree-k trigonometric average.
"""

from math import comb

import mpmath as mp
import numpy as np

mp.mp.dps = 50


def krawtchouk(j, i, k):
    return sum((-1) ** m * comb(i, m) * comb(k - i, j - m) for m in range(j + 1))


def symmetric_helstrom(k):
    plus = mp.diag([mp.mpf(comb(k, j)) / 2**k for j in range(k + 1)])
    rotate = mp.matrix(k + 1, k + 1)
    for i in range(k + 1):
        for j in range(k + 1):
            rotate[i, j] = (
                mp.sqrt(mp.mpf(comb(k, i)) / comb(k, j)) * krawtchouk(j, i, k) / mp.sqrt(2) ** k
            )
    minus = rotate * plus * rotate.T
    values = mp.eigsy(plus - minus, eigvals_only=True)
    return mp.mpf(1) / 2 + sum(abs(v) for v in values) / 4


def physical_helstrom(k):
    nodes = 2 * np.pi * np.arange(k + 1) / (k + 1)
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    plus = minus = 0
    for u in nodes:
        psi = np.array([1, np.exp(1j * u)]) / np.sqrt(2)  # circle with normal z
        chi = hadamard @ psi  # circle with normal x
        a = b = np.ones(1)
        for _ in range(k):
            a, b = np.kron(a, psi), np.kron(b, chi)
        plus = plus + np.outer(a, a.conj()) / (k + 1)
        minus = minus + np.outer(b, b.conj()) / (k + 1)
    return 0.5 + np.abs(np.linalg.eigvalsh(plus - minus)).sum() / 4


def main():
    assert symmetric_helstrom(1) == mp.mpf(1) / 2
    assert abs(symmetric_helstrom(2) - mp.mpf(5) / 8) < mp.mpf(10) ** -45
    for k in range(1, 11):
        gap = abs(float(symmetric_helstrom(k)) - physical_helstrom(k))
        assert gap < 1e-13, (k, gap)
        print(f"k={k:2d} Helstrom={mp.nstr(symmetric_helstrom(k), 16)} physical check {gap:.1e}")
    value = symmetric_helstrom(16)
    print(f"k=16 Helstrom={mp.nstr(value, 25)} (rounded {mp.nstr(value, 6)})")
    assert mp.nstr(value, 6) == "0.878208"
    # The count rules reported in Table 2 cannot exceed this optimum.
    assert 0.822322 < value and 0.622938 < value


if __name__ == "__main__":
    main()
