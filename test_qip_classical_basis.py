"""Exact polynomial check for the one-parameter measurement in Appendix E."""

import sympy as sp


def test_all_four_branch_characteristic_polynomials():
    root = sp.sqrt(3)
    kron = sp.kronecker_product
    paulis = (sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.diag(1, -1))

    def circle(projector):
        return sp.eye(4) / 4 + sum(
            ((int(i == j) - projector[i, j]) * kron(p, q) / 8
             for i, p in enumerate(paulis) for j, q in enumerate(paulis)),
            sp.zeros(4),
        )

    def moment(sign):
        target = sp.Matrix([[1, sign, 0], [sign, 1, 0], [0, 0, 0]]) / 2
        neighbor = sp.Matrix([[0, 0, 0], [0, 2 + root, sign], [0, sign, 2 - root]]) / 4
        return kron(circle(target), circle(neighbor))

    # The local moments group sites; the contraction groups copies.
    order = [8*a + 4*b + 2*c + d for a in range(2) for c in range(2)
             for b in range(2) for d in range(2)]
    delta = (moment(1) - moment(-1)).extract(order, order)
    zz = sp.diag(1, -1, -1, 1)
    for neighbor_y in (-1, 1):
        target_phase = 1 if neighbor_y == -1 else sp.I
        for outcome in (-1, 1):
            base = kron(sp.Matrix([1, outcome * target_phase]), sp.Matrix([1, neighbor_y * sp.I])) / 2
            # After clearing (1+t²)^4 each coefficient identity has degree
            # at most eight. Nine distinct exact evaluations prove it for all t.
            for t in range(-4, 5):
                z = sp.Rational(2 * t, 1 + t*t)
                branch = kron((sp.eye(4) + sp.I*t*zz) * base, sp.eye(4))
                matrix = ((branch.H * delta * branch) / (1 + t*t)).applyfunc(sp.expand)
                u = (root - 18)*z*z + 2*z + 22 - root
                w = (2 - 7*root)*z*z + 2*z + 2 + 7*root
                expected = (1, 0, -u / 8192, 0, 3*w*w / 2**30)
                for actual, wanted in zip(matrix.charpoly().all_coeffs(), expected, strict=True):
                    assert sp.expand(actual - wanted) == 0
