"""Rigorous check of an exported level-ℓ DPS dual for the QIP middle row (CPU, NumPy).

Input: an ``.npz`` with ``level``, the upper triangle of Y (float64, row-major) and the
dyadic numerators of ε (denominator 2^50) and t (denominator 2^40). The claim is

    Y + εI ⪰ 0,   Y + εI − K_ℓ ⪰ 0,   tI − Tr_B(Y + εI) ⪰ 0,

so f(ψ) ≤ t for every ray and p_cl ≤ 1/2 + 2t (Appendix B). K_ℓ is rebuilt here from
the circle moments with exact rational/√3 coefficients, independently of the GPU code.

Positive definiteness of each exact matrix M is shown from its floating-point image M̃
and an entrywise bound |M − M̃| ≤ E: ‖M − M̃‖₂ ≤ max_i Σ_j E_ij. If floating-point
Cholesky of B = fl(M̃ − sI) runs to completion (IEEE binary64, round to nearest, no
underflow), then B ⪰ −α tr(B) I with α = γ_{n+1}/(1 − γ_{n+1}), γ_k = ku/(1 − ku)
(Demmel 1989; Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Thm 10.3;
Rump, BIT 46 (2006) 433–452, which treats arbitrary symmetric input and any order of
evaluation). The diagonal subtraction adds at most u·max|B_ii|. Hence M ≻ 0 whenever
s > 2(α tr B + u max|B_ii| + ‖E‖ + tiny), where the factor two is a safety margin.
"""

import argparse
import itertools
import json
import math
import sys
from fractions import Fraction

import numpy as np

U = 2.0**-53
TINY = 2.0**-1000


def circle_terms(s, sign, cosine_is_root3_half):
    """Two-copy circle moment as rational (P) and √3 (Q) coefficient matrices, 4x4.

    Normal in the real XZ plane with xx, zz products (1∓s)/2 and xz product c/2.
    """
    eye = np.eye(2, dtype=object)
    x = np.array([[0, 1], [1, 0]], dtype=object)
    y0 = np.array([[0, -1], [1, 0]], dtype=object)
    z = np.array([[1, 0], [0, -1]], dtype=object)
    k = np.kron
    rational = (
        2 * k(eye, eye)
        - k(y0, y0)
        + Fraction(1 - sign * s, 2) * k(x, x)
        + Fraction(1 + sign * s, 2) * k(z, z)
    ) * Fraction(1, 8)
    root = np.zeros((4, 4), dtype=object)
    if cosine_is_root3_half:  # c = √3/2 enters as −c(XZ+ZX)/16
        root = -(k(x, z) + k(z, x)) * Fraction(1, 32)
    return rational, root


def exact_delta():
    """Δ = P + √3 Q (each 4x4x4x4, axes i,a,j,b) with Fraction entries."""
    p = np.zeros((16, 16), dtype=object)
    q = np.zeros((16, 16), dtype=object)
    for sign in (1, -1):
        p0, q0 = circle_terms(1, sign, False)
        p1, q1 = circle_terms(Fraction(1, 2), sign, True)
        assert not np.any(q0)
        p = p + sign * np.kron(p0, p1)
        q = q + sign * np.kron(p0, q1)
    order = (0, 2, 1, 3, 4, 6, 5, 7)
    p = p.reshape([2] * 8).transpose(order).reshape(4, 4, 4, 4)
    q = q.reshape([2] * 8).transpose(order).reshape(4, 4, 4, 4)
    return p, q


def lifted(level):
    """Floating K_ℓ and an entrywise bound on its error, built entry by entry."""
    p, q = exact_delta()
    root3 = math.sqrt(3)
    pf = np.vectorize(float)(p)
    qf = np.vectorize(float)(q)
    df = pf + qf * root3
    # |fl(P) + fl(Q)·fl(√3) − (P + √3Q)| ≤ 4u(|P| + 2|Q|) for these dyadic rationals.
    derr = 4 * U * (np.abs(pf) + 2 * np.abs(qf))
    occ = [v for v in itertools.product(range(level + 1), repeat=4) if sum(v) == level]
    index = {v: i for i, v in enumerate(occ)}
    m = len(occ)
    k = np.zeros((m, 4, m, 4))
    err = np.zeros((m, 4, m, 4))
    for col, counts in enumerate(occ):
        for j in range(4):
            if not counts[j]:
                continue
            for i in range(4):
                target = list(counts)
                target[j] -= 1
                target[i] += 1
                row = index[tuple(target)]
                factor = math.sqrt(target[i] * counts[j]) / level
                term = factor * df[i, :, j, :]
                k[row, :, col, :] += term
                # factor has relative error ≤ 2u; product ≤ u; accumulation ≤ 4u.
                err[row, :, col, :] += factor * derr[i, :, j, :] + 8 * U * np.abs(term)
    return k.reshape(4 * m, 4 * m), err.reshape(4 * m, 4 * m)


def cholesky_ok(matrix):
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def certify_pd(approx, row_error):
    """True if every symmetric M with ‖M − approx‖₂ ≤ row_error is positive definite."""
    n = approx.shape[0]
    gamma = (n + 1) * U / (1 - (n + 1) * U)
    alpha = gamma / (1 - gamma)
    diag = np.diag(approx)
    if not np.all(np.isfinite(approx)) or np.any(diag <= 0):
        return False, None
    trace = math.fsum(diag) * (1 + 1e-12)
    shift = 2 * (alpha * trace + U * float(np.max(np.abs(diag))) + row_error) + n * TINY
    shifted = approx - shift * np.eye(n)
    needed = (
        alpha * math.fsum(np.diag(shifted)) * (1 + 1e-12)
        + U * float(np.max(np.abs(np.diag(shifted))))
        + row_error
        + n * TINY
    )
    if not (shift > needed and np.all(np.diag(shifted) > 0)):
        return False, shift
    return cholesky_ok(shifted), shift


def check(path):
    data = np.load(path, allow_pickle=False)
    level = int(data["level"])
    eps = Fraction(int(data["eps_numerator"]), 2**50)
    t = Fraction(int(data["t_numerator"]), 2**40)
    k, kerr = lifted(level)
    n = k.shape[0]
    upper = data["y_upper"]
    if upper.dtype != np.float64 or upper.shape != (n * (n + 1) // 2,):
        raise ValueError("Unexpected Y encoding")
    y = np.zeros((n, n))
    y[np.triu_indices(n)] = upper
    y = y + np.triu(y, 1).T
    eps_f, t_f = float(eps), float(t)
    assert Fraction(eps_f) == eps and Fraction(t_f) == t, "ε and t must be dyadic floats"
    # M1 = Y + εI: only diagonal entries are rounded.
    m1 = y + eps_f * np.eye(n)
    e1 = U * float(np.max(np.abs(np.diag(m1))))
    ok1, _ = certify_pd(m1, e1 * (1 + 1e-9))
    # M2 = M1 − K: rounding of M1's diagonal, of K, and of the subtraction.
    m2 = m1 - k
    rows2 = (kerr.sum(1) + U * np.abs(m2).sum(1)) * (1 + 1e-9) + e1
    ok2, _ = certify_pd(m2, float(np.max(rows2)))
    # M3 = tI − Tr_B Y − 4εI; Tr_B sums four entries.
    m = n // 4
    blocks = y.reshape(m, 4, m, 4)
    partial = np.einsum("ibjb->ij", blocks)
    absolute = np.einsum("ibjb->ij", np.abs(blocks))
    m3 = (t_f - 4 * eps_f) * np.eye(m) - partial
    rows3 = (4 * U * absolute.sum(1) + 3 * U * np.abs(m3).sum(1)) * (1 + 1e-9)
    rows3 += 2 * U * (t_f + 4 * eps_f)
    ok3, _ = certify_pd(m3, float(np.max(rows3)))
    bound = Fraction(1, 2) + 2 * t
    rounded = Fraction(math.ceil(bound * 10**6), 10**6)
    return dict(
        level=level,
        dimension=n,
        y_plus_eps_pd=bool(ok1),
        y_minus_k_pd=bool(ok2),
        partial_trace_pd=bool(ok3),
        certified=bool(ok1 and ok2 and ok3),
        t=str(t),
        p_upper_exact=str(bound),
        p_upper_6dp=str(rounded),
        p_upper_float=float(bound),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    results = [dict(file=f, **check(f)) for f in args.files]
    print(json.dumps(results, indent=1))
    return 0 if all(r["certified"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
