"""Bosonic extension upper certificate for the middle row. Run with k (default 2).

The solver only proposes a dual matrix. Certify both PSD inequalities by
exact integer congruence and strict diagonal dominance, enclosing the
irrational entries of the compressed Delta.
"""
import argparse
import itertools
from fractions import Fraction as F
from math import isqrt

import numpy as np


def kron(*terms):
    out = np.ones((1, 1), dtype=object)
    for term in terms:
        out = np.kron(out, term)
    return out


PREC = 2**48


def root(n):
    return F(isqrt(n * PREC**2), PREC)


def circle(s, c, sign):
    # normal in real XZ plane; xx, zz products of its components (1±s)/2
    I, X, Y0, Z = (np.array(a, dtype=object) for a in
                   ([[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1], [1, 0]], [[1, 0], [0, -1]]))
    return (2*kron(I, I) - kron(Y0, Y0) + (1-sign*s)*kron(X, X)/F(2)
            + (1+sign*s)*kron(Z, Z)/F(2) - c*(kron(X, Z)+kron(Z, X))/F(2))/F(8)


def lifted(k):
    delta = sum(sign*kron(circle(1, 0, sign), circle(F(1, 2), root(3)/2, sign))
                for sign in [1, -1])
    delta = delta.reshape([2]*8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(4, 4, 4, 4)
    occ = [v for v in itertools.product(range(k+1), repeat=4) if sum(v) == k]
    mat = np.zeros((len(occ), 4, len(occ), 4), dtype=object)
    for l, counts in enumerate(occ):
        for j, count in enumerate(counts):
            if not count:
                continue
            for i in range(4):
                v = list(counts)
                v[j] -= 1
                v[i] += 1
                factor = root(v[i]*count)/k
                mat[occ.index(tuple(v)), :, l, :] += factor*delta[i, :, j, :]
    return mat.reshape(4*len(occ), -1)


def propose(K):
    import cvxpy as cp

    n = K.shape[0]
    Y = cp.Variable((n, n), symmetric=True)
    t = cp.Variable()
    partial = sum(Y[b::4, b::4] for b in range(4))
    constraints = [Y >> 0, Y - np.array(K, dtype=float) >> 0, t*np.eye(n//4) >> partial]
    problem = cp.Problem(cp.Minimize(t), constraints)
    problem.solve(solver="SCS", eps=2e-7, max_iters=12000)
    print(f"dimension={n} solver={problem.status} t={t.value:.10f}", flush=True)
    return np.rint(Y.value*10**8).astype(np.int64), int(np.ceil(t.value*10**6))


def main(k, load=None, save=None):
    K = lifted(k)
    n = K.shape[0]
    if load is None:
        numerators, t_units = propose(K)
    else:
        with np.load(load, allow_pickle=False) as data:
            numerators = data["numerators"]
            if (int(data["level"]) != k or numerators.shape != K.shape
                    or numerators.dtype != np.int64 or data["t_units"].dtype != np.int64):
                raise ValueError("incompatible certificate level, dimensions or integer encoding")
            t_units = int(data["t_units"])
    # Round then add slack. Even if SCS fails to converge precisely, no
    # numerical solver residual is used as a rigorous inequality.
    den = 10**8
    yr = np.array([[F(int(v), den) for v in row] for row in numerators])
    eye = np.eye(n, dtype=object)
    for units in [1, 10, 100, 1000]:
        shift = F(units, 10**6)
        yr0 = yr + shift*eye
        # K error per entry < 16/PREC: each of <=4 diagonal terms has
        # |coefficient error|<=1/PREC, |Delta entry|<=1, Delta error<=1/PREC.
        err = F(16*n, PREC)
        t0 = F(t_units, 10**6) + 5*shift
        part = sum(yr0[b::4, b::4] for b in range(4))
        # Strict diagonal dominance is an exact sufficient PD test.
        def pd(a):
            assert np.array_equal(a, a.T)
            if all(a[i, i] > sum(abs(v) for v in a[i]) - abs(a[i, i]) for i in range(len(a))):
                return True
            # Exact certificate via a rational approximate inverse Cholesky:
            # congruence preserves inertia, then Gershgorin on the residual.
            try:
                L = np.linalg.cholesky(np.array(a, dtype=float))
            except np.linalg.LinAlgError:
                return False
            B = np.round(np.linalg.inv(L)*1e8).astype(np.int64).astype(object)
            # Scale to integer once, avoiding O(n^3) Fraction multiplications.
            import math
            scale = math.lcm(*(F(x).denominator for x in a.flat))
            ar = np.array([int(x*scale) for x in a.flat], dtype=object).reshape(a.shape)
            g = B @ ar @ B.T
            return all(2*g[i, i] > sum(abs(v) for v in g[i]) for i in range(len(a)))
        if pd(yr0) and pd(yr0 - K - err*eye) and pd(t0*np.eye(n//4, dtype=int)-part):
            if save:
                np.savez_compressed(save, level=k, numerators=numerators, t_units=np.int64(t_units))
            print(f"exact PD checks passed; f <= {t0}; p_cl <= {F(1,2)+2*t0} = {float(F(1,2)+2*t0):.9f}")
            return
    raise ArithmeticError("no certificate with tested slacks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int, nargs="?", default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--load", help="verify a stored integer matrix without calling SCS")
    mode.add_argument("--save", help="save the rounded proposal after the exact checks pass")
    args = parser.parse_args()
    main(args.k, args.load, args.save)
