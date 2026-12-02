"""Independent real-Pauli constraint matrix and integer rank witnesses.

eigh/QR choose test vectors and rows only. A posteriori rational residual
bounds certify that injectivity survives projection onto the true eigenspaces.
Pass 'scan' for the separate floating-point stress tests.
"""
import itertools
import math
import sys
from fractions import Fraction as F
from functools import reduce

import numpy as np
from scipy.linalg import qr


def tensor(ms):
    return reduce(np.kron, ms)


def delta(sites):
    def local(s, c, sign):
        return np.array([[3-sign*s, c, 0], [c, 3+sign*s, 0], [0, 0, 2]]) / F(2)
    return (tensor([local(s, c, 1) for s, c in sites])
            - tensor([local(s, c, -1) for s, c in sites]))


AXES = np.eye(3, dtype=int)
SPIN = dict(zip("Iabn", [AXES, *(np.cross(v, AXES).T for v in AXES)]))


def words(r):
    return ["".join(w) for w in itertools.product("Iabn", repeat=r)]


def entries(word, neg, pos):
    operator = tensor([SPIN[x] for x in word])
    row, col = np.nonzero(operator)
    # Integer matrix with at most one nonzero per row and per column.
    return ((neg[row].T * operator[row, col]) @ pos[col]).ravel()


def constraints(names, neg, pos):
    columns = np.stack([entries(w, neg, pos) for w in names], axis=1)
    # i^weight: global real column signs can be dropped for a rank check.
    odd = np.array([(len(w)-w.count("I")) % 2 for w in names])
    return np.concatenate([columns*(1-odd), columns*odd])


def perpendicular(r):
    score = np.array([x.count(1)-x.count(0) for x in itertools.product(range(3), repeat=r)])
    # An ordered coordinate pair fixes the local word at EVERY site:
    # same coordinate => I, different => the third axis. No cancellation.
    kept = [w for w in words(r)
            if not tensor([SPIN[x] for x in w])[np.ix_(score < 0, score > 0)].any()]
    print(f"diagonal exact r={r} dim={len(kept)} {' '.join(kept)}")


def expected_kernel(sites):
    r = len(sites)
    oblique = [i for i, (_, c) in enumerate(sites) if c]
    keep = {"I"*r}
    if r == 2 or len(oblique) <= 1:
        keep.update(["a"*r, "b"*r])
    for i in range(r):
        if all(j == i for j in oblique):
            for axis in "ab":
                w = list("I"*r)
                w[i] = axis
                keep.add("".join(w))
    return keep


def integer_matrix(a):
    den = math.lcm(*(F(x).denominator for x in a.flat))
    return np.array([int(x*den) for x in a.flat], dtype=object).reshape(a.shape), den


def rounded(a, scale):
    return np.rint(a*scale).astype(np.int64).astype(object)


def certify(label, sites, model_error=F(0), pair_ratios=None):
    r = len(sites)
    D = delta(sites)
    d = len(D)
    dd, den = integer_matrix(D)
    ev, vectors = np.linalg.eigh(np.array(D, float))
    nonzero = np.abs(ev) > 1e-8
    ev, vectors = ev[nonzero], vectors[:, nonzero]
    scale = 2**40
    V = rounded(vectors, scale)
    lam = rounded(ev, scale)
    assert max(np.sum(V*V, axis=0)) < (2*scale)**2
    residual = dd @ V * scale - den*V*lam
    # column l1 upper bounds its l2. Error of the true algebraic Delta acts
    # on a column of norm <2. Spectral theorem bounds wrong-sign projection.
    eta = max((F(sum(abs(residual[:, j])), den*scale**2)+2*model_error)
              * scale/abs(lam[j]) for j in range(len(lam)))
    assert eta < F(1, 10**6)
    pos, neg = V[:, ev > 0], V[:, ev < 0]
    keep = expected_kernel(sites)
    if pair_ratios:
        assert all(s == 1 for s, _ in sites[:-2])
        for (s, _), ratio in zip(sites[-2:], pair_ratios, strict=True):
            assert ratio > 1 and ratio + 1/ratio > 2+s*s/2
        assert math.prod(pair_ratios) < 2
        keep.update("I"*(r-2) + w for w in ("aa", "bb"))
    names = sorted(set(words(r))-keep)
    A = constraints(names, neg, pos)
    Af = np.array(A, float)/scale**2
    _, _, perm = qr(Af.T, pivoting=True, mode="economic")
    h = len(names)
    rows = perm[:h]
    B = rounded(np.linalg.inv(Af[rows]), scale)
    residual = B @ A[rows] - (scale**3)*np.eye(h, dtype=int).astype(object)
    norm = lambda x: max(sum(abs(v) for v in row) for row in x)
    # Each exact projected entry is within 4 eta of its rational test
    # entry: norms of both unprojected columns <2; ||Gamma_word||<=1.
    defect = F(norm(residual), scale**3) + F(norm(B), scale)*h*4*eta
    assert defect < 1, (label, defect)
    print(f"{label}: exact dim={len(keep)} rank={h} kept={' '.join(sorted(keep))} "
          f"sign counts sampled={len(pos.T)}/{len(neg.T)} gap~{min(abs(ev))/4**r:.8g} "
          f"s_min~{np.linalg.svd(Af,compute_uv=False)[-1]:.8g} "
          f"projection_err<={float(eta):.2e} inverse_defect<={float(defect):.2e}")


def scans():
    R = math.pi/2
    grid = [.05, .26, .63, 1.1, R-.01, R]
    cases = list(itertools.combinations_with_replacement(grid, 2))
    for r in [3, 4]:
        cases += [(R,)*(r-2)+x for x in [(R, R-.01), (.05, .05), (R-.01, R-.01), (.05, R-.01)]]
        cases += [(.05,)*r, (.73,)*r, tuple(np.linspace(.05, R-.01, r))]
    for ts in cases:
        sites = [(math.sin(t), math.cos(t) if t != R else 0.) for t in ts]
        D = np.array(delta(sites), float)
        e, u = np.linalg.eigh(D)
        ns = constraints(words(len(ts)), u[:, e < -1e-10], u[:, e > 1e-10])
        sv = np.linalg.svd(ns, compute_uv=False)
        rk = sum(sv > 1e-9)
        print(f"angles={','.join(f'{t:.5f}' for t in ts)} zero_D={sum(abs(e)<=1e-10)} "
              f"dim@1e-9={4**len(ts)-rk} predicted={len(expected_kernel(sites))} "
              f"smallest kept sv={sv[rk-1]:.3e}")


if __name__ == "__main__":
    if sys.argv[1:] == ["scan"]:
        scans()
    else:
        extra_only = sys.argv[1:] == ["witness"]
        P = (F(1), F(0))
        A, B, C, E = [(F(a, h), F(b, h)) for a, b, h in
                      [(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13)]]
        if not extra_only:
            for r in (2, 3, 4):
                perpendicular(r)
            for name, sites in [("P,A", [P,A]), ("A,B", [A,B]), ("C,C", [C,C]),
                                ("E,C", [E,C]), ("P,P,E", [P,P,E]), ("P,A,A", [P,A,A]),
                                ("A,C,E", [A,C,E])]:
                certify(name, sites)
        certify("P,C,C", [P,C,C], pair_ratios=[F(4,3), F(4,3)])
        certify("P,P,A,C", [P,P,A,C], pair_ratios=[F(381,250), F(164,125)])
        # Enclose radicals by exact integer square roots. Per-site operator
        # error <= 1/2^48; products telescope (factor norms <=3).
        big = 2**48
        root = lambda n: F(math.isqrt(n*big**2), big)
        certify("paper pi/2,pi/6,pi/4", [P,(F(1,2),root(3)/2),(root(2)/2,root(2)/2)],
                F(2*3*3**2, big))
