r"""Reproduce the v2.4.28 strong-witness lower bound; local CPU, no input files.

From the directory containing this file (no -O, -OO or PYTHONOPTIMIZE):
  python -B verify_memory_gap.py
Dependencies used: CPython 3.13.0, numpy==2.3.1, scipy==1.16.3; otherwise
standard library. No seed, solver, archive, external service or stored matrix.
Require exit 0 AND the last line reporting 105099/317173960000. Printed
decimals are diagnostics. Assertions on integers and fractions decide bounds.

Input and directions:
  Delta = rho_plus - rho_minus (no prior in Delta). At each site rotate
  the first normal to z and the other to (sin(theta),0,cos(theta)), with
  theta = (pi/2,pi/6,pi/4) in site order. For one site, 8 B(theta) =
  2 I4 + Y tensor Y + (cos(theta) X - sin(theta) Z) tensor itself.
  The reference moment is scaled by 8. The three tilted moments are scaled
  by 8, 32 and 16; only the second contains a sqrt(3) coefficient.
  Hence Delta = (R + sqrt(3)*S)/4096. Both row and column axes go from
  A1 B1 A2 B2 A3 B3 to A1 A2 A3 B1 B2 B3 (standard binary basis).
  K and each Pauli word act on A; trace out B, not A, for C.
  All 63 nonidentity physical Pauli words H=P/sqrt(8) parameterize the
  REAL traceless Hermitian space with Euclidean coefficient norm. Identity
  is the excluded control direction: sqrt(Delta_-) sqrt(Delta_+) = 0.
  Y=iJ: the phase i**(#Y) puts each signed permutation in its real or
  imaginary Gram block. Taking their REAL inner product keeps both blocks.

What the exact checks certify, and why:
  q=2**56, w0=isqrt(3*q*q), so 0 <= sqrt(3)-w0/q < 1/q. Replacing
  sqrt(3) by w0/q gives the dyadic approximation D0. V and l denote
  the rounded eigenvectors and eigenvalues with denominator q; L=diag(l).
  Bound ||Delta-D0||_F
  < 1e-15, ||D0-V L V^T||_F < 9e-15, ||V^T V-I||_F < e=2e-14,
  ||L||_F < 1/4. The floating |w|>1e-12 cutoff only proposes columns;
  the FULL 64-by-64 reconstruction check covers every discarded direction.
  In the polar factorization of V, its isometry Q has ||V-Q||_op <= e,
  ||V||_op <= 1+e. Set L_+=max(L,0), L_-=max(-L,0) entrywise on the
  diagonal. The true sign parts of Q L Q^T are Q L_+ Q^T and Q L_- Q^T.
  Projection onto the PSD cone is nonexpansive in Frobenius norm (apply
  also to -Delta). Replacing V by Q before projection and Q by V after
  projection gives, for M_+/-=V L_+/- V^T, the error per part
    ||Delta_+/- - M_+/-||_F < eps = 1e-14 + 2*(2+e)*e/4 < 4e-14.
  Here Delta_- is PSD. The absolute-value surrogate is M_+ + M_- =
  V |L| V^T (PSD); the checker does NOT assume it equals |V L V^T|.

  For any real unit coefficient vector, X=(sum_j x_j H_j) tensor I8
  has ||X||_op <= 1. Its Gram form is Tr(Delta_- X Delta_+ X).
  In the surrogate the weights (-l_i)*l_j are positive for negative i,
  positive j. Divide by 8*q**6: 8 from the two sqrt(8) normalizations,
  q**4 from four vector entries and q**2 from two eigenvalue weights.
  ||Delta_+||_F <= Tr(Delta_+) <= 1 for a density difference; also
  ||M_-||_F <= (1+e)**2/4 < 1. Subtracting the two quadratic forms,
  one factor at a time, bounds ||G_true-G0||_op by 2*eps.
  C0=Tr_B(M_+ + M_-). The partial trace on an 8-dimensional subsystem
  costs at most 8 in operator norm, so ||Tr_B|Delta|-C0||_op < 16*eps.

  Control inequalities have opposite directions: certify G0-lo*I > 0
  (lo=5.25496e-8) and hi*I-C0 > 0 (hi=0.079293489). Positive minimum
  diagonal-minus-off-diagonal-sum after integer congruence implies
  strict positive definiteness, including nonsingularity of the congruence
  factor. Its floating Cholesky proposal is not used as evidence.
  Subtract 2*eps from lo; ADD 16*eps to hi. The final fractions round
  outward: sigma**2 > 5.25495e-8, C < 0.07929349. For d=8,m=4 the gap
  exceeds lower/(2*upper), not a ratio with a lower bound for C.

  The checker verifies the numerical premises and threshold arithmetic.
  The identification with the physical witness, the polar/projection and
  norm inequalities above, and the Kraus-refinement/Helstrom loss lemma
  are mathematical arguments, not formal proof-assistant checks. With
  equal priors the lemma gives gap >= (d/m-1)*sigma**2/(2*C); this
  script neither solves for the optimal memory-limited POVM nor claims
  that the lower bound is attained.
"""

if not __debug__:
    raise SystemExit("Assertions are required: remove -O/-OO and unset PYTHONOPTIMIZE.")

import sys
from fractions import Fraction
from functools import reduce
from itertools import product
from math import isqrt

import numpy as np
import scipy
from scipy.linalg import solve_triangular


Q = 2**56  # Common denominator for the dyadic eigenvectors and eigenvalues.
I2 = np.eye(2, dtype=int)
X = np.array([[0, 1], [1, 0]])
J = np.array([[0, -1], [1, 0]])  # Y = i J
Z = np.diag([1, -1])


def tensor_product(*factors):
    return reduce(np.kron, factors)


def in_copy_order(site_ordered_matrix):
    """Regroup the six qubits by copy on rows and columns."""
    row_axes = [0, 2, 4, 1, 3, 5]
    column_axes = [axis + 6 for axis in row_axes]
    tensor = site_ordered_matrix.reshape([2] * 12)
    return tensor.transpose(row_axes + column_axes).reshape(64, 64).astype(object)


def check_frobenius_bound(name, numerator, denominator, upper_bound):
    """Prove ||numerator / denominator||_F < upper_bound by squaring."""
    sum_of_squares = int((numerator * numerator).sum())
    assert (
        sum_of_squares * upper_bound.denominator**2
        < (denominator * upper_bound.numerator) ** 2
    ), name
    measured = sum_of_squares**0.5 / denominator
    print(name, "<", str(upper_bound), f"(measured {measured:.4g})")


def build_witness_approximation():
    """Return the numerator and denominator of D0 after enclosing sqrt(3)."""
    identity = tensor_product(I2, I2)
    xx = tensor_product(X, X)
    yy = -tensor_product(J, J)
    zz = tensor_product(Z, Z)
    xz_plus_zx = tensor_product(X, Z) + tensor_product(Z, X)

    reference = 2 * identity + yy + xx                       # 8 B(0)
    first = 2 * identity + yy + zz                           # 8 B(pi/2)
    second_rational = 8 * identity + 4 * yy + 3 * xx + zz   # 32 B(pi/6) + sqrt(3)(XZ+ZX)
    third = 4 * identity + 2 * yy + xx + zz - xz_plus_zx    # 16 B(pi/4)

    # Delta = (rational_part + sqrt(3) * radical_part) / 4096.
    rational_part = in_copy_order(
        8 * tensor_product(reference, reference, reference)
        - tensor_product(first, second_rational, third)
    )
    radical_part = in_copy_order(tensor_product(first, xz_plus_zx, third))
    sqrt3_floor = isqrt(3 * Q**2)
    numerator = Q * rational_part + sqrt3_floor * radical_part
    denominator = 4096 * Q
    check_frobenius_bound("input sqrt(3) error", radical_part, denominator, Fraction(1, 10**15))
    return numerator, denominator


def dyadic_numerators(values, denominator):
    """Round a floating proposal; use Python integers for subsequent arithmetic."""
    return np.rint(values * denominator).astype(np.int64).astype(object)


def verify_spectral_approximation(delta_numerator, delta_denominator):
    """Check all 64 dimensions; return dyadic numerators and the error per sign part."""
    delta_proposal = np.array(delta_numerator, dtype=float) / float(delta_denominator)
    eigenvalues, eigenvectors = np.linalg.eigh(delta_proposal)
    keep = abs(eigenvalues) > 1e-12
    values = dyadic_numerators(eigenvalues[keep], Q)
    vectors = dyadic_numerators(eigenvectors[:, keep], Q)

    orthogonality_bound = Fraction(2, 10**14)
    eigenvalue_norm_bound = Fraction(1, 4)
    identity = np.eye(len(values), dtype=int).astype(object)
    check_frobenius_bound(
        "V.T V-I", vectors.T @ vectors - Q**2 * identity, Q**2, orthogonality_bound
    )

    # V L V^T has denominator Q^3. Convert D0 to this same denominator.
    reconstructed = (vectors * values) @ vectors.T
    residual = delta_numerator * (Q**3 // delta_denominator) - reconstructed
    check_frobenius_bound("D0-V diag(l) V.T", residual, Q**3, Fraction(9, 10**15))
    check_frobenius_bound("diag(l)", values, Q, eigenvalue_norm_bound)

    # Input and reconstruction errors sum to < 1e-14. Account for replacing
    # V by its polar isometry before PSD projection and replacing it back after.
    e = orthogonality_bound
    sign_part_error = Fraction(1, 10**14) + 2 * (2 + e) * e * eigenvalue_norm_bound
    assert sign_part_error < Fraction(4, 10**14)
    print("D+ or D- Frobenius error <", float(sign_part_error))
    return values, vectors, sign_part_error


def build_real_gram_matrix(values, vectors):
    """Return G0 as an integer numerator and a positive denominator."""
    # Every retained |eigenvalue| > 1e-12 exceeds half a dyadic unit.
    # Thus the rounded numerators retain the signs of the proposed eigenvalues.
    positive = values > 0
    negative = values < 0
    positive_vectors = vectors[:, positive]
    negative_vectors = vectors[:, negative]
    pair_weights = np.outer(-values[negative], values[positive]).ravel()

    # Lexicographic order (I,X,Y,Z) on three sites, omitting only (I,I,I).
    letters = [I2, X, J, Z]
    words = list(product(range(4), repeat=3))[1:]
    real_columns = np.zeros((len(pair_weights), len(words)), dtype=object)
    imaginary_columns = np.zeros_like(real_columns)
    second_copy_identity = np.eye(8, dtype=int)
    rows = np.arange(64)

    for column, word in enumerate(words):
        factors = [letters[index] for index in word]
        permutation = tensor_product(*factors, second_copy_identity)
        # Each row has one nonzero (+1 or -1): apply it to all positive vectors.
        source_rows = np.argmax(abs(permutation), axis=1)
        signs = permutation[rows, source_rows]
        transformed = signs[:, None] * positive_vectors[source_rows]
        matrix_elements = (negative_vectors.T @ transformed).ravel()

        # Restore i**(#Y), omitted by using J in the signed permutation.
        phase_power = word.count(2) % 4
        if phase_power in (2, 3):
            matrix_elements = -matrix_elements
        if phase_power in (0, 2):
            real_columns[:, column] = matrix_elements
        else:
            imaginary_columns[:, column] = matrix_elements

    weights = pair_weights[:, None]
    gram_numerator = (
        real_columns.T @ (weights * real_columns)
        + imaginary_columns.T @ (weights * imaginary_columns)
    )
    return gram_numerator, 8 * Q**6


def build_absolute_partial_trace(values, vectors):
    """Return C0 = Tr_B(V |L| V^T); the four axes are A, B, A', B'."""
    absolute_numerator = (vectors * abs(values)) @ vectors.T
    partial_trace = absolute_numerator.reshape(8, 8, 8, 8).trace(axis1=1, axis2=3)
    return partial_trace, Q**3


def verify_positive_definite(name, numerator, denominator):
    """Prove strict diagonal dominance after an integer congruence."""
    assert np.array_equal(numerator, numerator.T), name

    # Floating arithmetic only proposes an inverse Cholesky factor.
    proposal = np.array(numerator, dtype=float) / float(denominator)
    cholesky = np.linalg.cholesky(proposal)
    inverse = solve_triangular(cholesky, np.eye(len(numerator)), lower=True)
    scale = 2**30
    assert np.max(abs(inverse)) * scale < 2**62
    factor = dyadic_numerators(inverse, scale)

    transformed = (factor @ numerator) @ factor.T
    # diagonal - sum(abs(off-diagonal)); 2*diagonal - row sum also
    # rejects a nonpositive diagonal.
    margins = 2 * transformed.diagonal() - abs(transformed).sum(axis=1)
    minimum_margin = int(min(margins))
    assert minimum_margin > 0, name
    print(
        name, "positive integer congruence; minimum scaled Gershgorin margin",
        minimum_margin / (denominator * scale**2),
    )


def main():
    print("environment", sys.version.split()[0], np.__version__, scipy.__version__)
    delta_numerator, delta_denominator = build_witness_approximation()
    values, vectors, sign_part_error = verify_spectral_approximation(
        delta_numerator, delta_denominator
    )

    gram, gram_denominator = build_real_gram_matrix(values, vectors)
    gram_lower = Fraction(525496, 10**13)
    identity_63 = np.eye(63, dtype=int).astype(object)
    verify_positive_definite(
        "G0 - lo I",
        gram * gram_lower.denominator - gram_denominator * gram_lower.numerator * identity_63,
        gram_denominator * gram_lower.denominator,
    )

    partial_trace, trace_denominator = build_absolute_partial_trace(values, vectors)
    trace_upper = Fraction(79293489, 10**9)
    identity_8 = np.eye(8, dtype=int).astype(object)
    verify_positive_definite(
        "hi I - C0",
        trace_upper.numerator * trace_denominator * identity_8
        - trace_upper.denominator * partial_trace,
        trace_upper.denominator * trace_denominator,
    )

    # Round outwards after propagating the sign-part error in each direction.
    sigma_squared_lower = Fraction(525495, 10**13)
    c_upper = Fraction(7929349, 10**8)
    assert sigma_squared_lower < gram_lower - 2 * sign_part_error
    assert c_upper > trace_upper + 16 * sign_part_error
    gap_lower = sigma_squared_lower / (2 * c_upper)
    assert gap_lower > Fraction(33136, 10**11)
    print(
        "certified sigma^2 >", sigma_squared_lower, "C <", c_upper,
        "gap >", gap_lower, "=", float(gap_lower),
    )
    return dict(backend="integer-cpu", first_copy_dimension=8, memory_dimension=4,
                sigma_sq_lower=str(sigma_squared_lower), c_upper=str(c_upper),
                gap_strict_lower=str(gap_lower))


if __name__ == "__main__":
    main()
