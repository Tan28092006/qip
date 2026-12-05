"""Check Sect. 4 on two three-site rings, without data, a simulator package, or MC.

Run from the checkout: python experiments/nc32_journal/check_paired_transfer.py

One calculation uses the *stated* diagonal Pauli transfer. The independent
calculation integrates psi[i] psi[j]* psi'[k] psi'[l]* in the computational
basis. It keeps all four amplitude indices, not just equal Pauli labels.
Three equally spaced angles integrate each uniform variable exactly: each
gate occurs once per statevector, so its four factors have integer Fourier
frequencies -2,...,2. A single boundary gate in layer 1 is the only coupling
between the rings; conditioning on its endpoint indices avoids a 16**6 array.
A small explicit grid of full 64-amplitude statevectors checks that cut.
These are small-instance identities checked in complex128, not a proof for
arbitrary depth, topology or seed laws.
"""

import argparse
import json
import sys
import time
from functools import reduce
from itertools import product
from pathlib import Path

import numpy as np

ORDER = "IXZY"
SHAPE = (4,) * 6
RING = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3))
BOUNDARY = (2, 3)
WORDS = tuple("".join(s if i == q else "I" for i in range(6)) for q in range(6) for s in "XZY")
WORDS += tuple("".join("Z" if i in edge else "I" for i in range(6)) for edge in (*RING, BOUNDARY))
GRID = np.arange(3) * (2 * np.pi / 3)
SHIFTS = (0.0, np.pi / 6, np.pi / 2, np.pi)
ATOL = 2e-12


def angle_pair():
    """Fixed, distinct (RY,RZ) inputs and a nonconstant common shift, in radians."""
    j = np.arange(24).reshape(2, 6, 2)
    return (
        1.3 * np.sin(0.71 * j + 0.2),
        0.9 * np.cos(0.47 * j - 0.3) - 0.25,
        0.8 * np.cos(0.43 * j + 0.1),
    )


def _index(word):
    return tuple(ORDER.index(c) for c in word)


def readouts(table):
    return np.array([table[_index(word)] for word in WORDS])


def _apply(tensor, matrix, site):
    """Apply matrix[out,in] on just one tensor axis (may be rectangular)."""
    out = np.einsum("ab,b...->a...", matrix, np.moveaxis(tensor, site, 0))
    return np.moveaxis(out, 0, site)


# Pauli calculation. No statevectors or numerical integration on this side.
M = {
    "euler": np.array([[3, 2, 3], [2, 4, 2], [3, 2, 3]]) / 8,
    "zxy": np.array([[3, 3, 2], [2, 2, 4], [3, 3, 2]]) / 8,
    "haar": np.full((3, 3), 1 / 3),
}


def _transfer_site(a, b, family, offsets):
    u, z = a
    up, zp = b
    if offsets:
        cc = ss = np.cos(u - up) / 2
    else:
        cc, ss = np.cos(u) * np.cos(up), np.sin(u) * np.sin(up)
    c, s = np.cos(z) * np.cos(zp), np.sin(z) * np.sin(zp)
    # Entry products of the adjoints of RZ(z) RY(u+delta), in order X,Z,Y.
    h = np.array([[c * cc, c * ss, s], [ss, cc, 0], [s * cc, s * ss, c]])
    t = np.eye(4)
    t[1:, 1:] = M[family] @ h
    return t


def _entangle(v, rings, active):
    # IXZY digits are x + 2*z. Both unsigned permutations are involutions.
    labels = np.indices(SHAPE).reshape(6, -1)
    flat = v.ravel()
    if rings:
        after = labels.copy()
        for p, q in RING:
            after[p] ^= 2 * (labels[q] & 1)
            after[q] ^= 2 * (labels[p] & 1)
        flat = flat[np.ravel_multi_index(after, SHAPE)]
    if active:
        p, q = BOUNDARY
        partner = labels.copy()
        partner[[p, q]] ^= 2 * ((labels[p] ^ labels[q]) & 1)
        flat = (flat + flat[np.ravel_multi_index(partner, SHAPE)]) / 2
    return flat.reshape(SHAPE)


def paired_transfer(a, b, family, offsets, *, rings=True, boundary_layers=None):
    """All equal-label paired coefficients, including the identity."""
    v = reduce(np.kron, [np.array([1.0, 0.0, 1.0, 0.0])] * 6).reshape(SHAPE)
    for layer in range(len(a)):
        for q in range(6):
            v = _apply(v, _transfer_site(a[layer, q], b[layer, q], family, offsets), q)
        active = layer % 2 == 0 if boundary_layers is None else boundary_layers[layer]
        v = _entangle(v, rings, active)
    return v


# Schrödinger calculation. Only computational-basis gates are used below;
# Pauli matrices enter as rotation generators and at final measurement.
PAULIS = np.array([np.eye(2), [[0, 1], [1, 0]], np.diag([1, -1]), [[0, -1j], [1j, 0]]])
I, X, Z, Y = PAULIS
# Each site's 16 choices of (ket, bra, primed ket, primed bra) bits.
LEGS = np.array(list(product(range(2), repeat=4)))


def _rot(p, angle):
    half = np.asarray(angle)[..., None, None] / 2
    return np.cos(half) * I - 1j * np.sin(half) * p


def _gate(a, params, family):
    t1, t2, t3, offset = np.asarray(params).T
    axis1, axis2 = {"euler": (Z, Y), "haar": (Z, Y), "zxy": (Y, X)}[family]
    w = _rot(Z, t3) @ _rot(axis2, t2) @ _rot(axis1, t1)
    return w @ _rot(Z, a[1]) @ _rot(Y, a[0] + offset)


def _site_grid(family, offsets):
    # Haar ZYZ: cos(t2) is uniform on [-1,1]. After both azimuthal
    # integrals the surviving four-factor terms have even powers of both
    # sin(t2/2) and cos(t2/2), hence degree <= 2 in cos(t2). Gauss-2 is exact.
    middle = np.arccos(np.array([-1, 1]) / np.sqrt(3)) if family == "haar" else GRID
    return np.array(list(product(GRID, middle, GRID, GRID if offsets else [0.0])))


def _amplitude_gate(a, b, params, family):
    # Sum over the SAME row of params for both inputs. Different gates are
    # integrated independently. No one- or two-copy moment identity is used.
    u, up = _gate(a, params, family), _gate(b, params, family)
    amplitudes = np.einsum("nia,njb,nkc,nld->ijklabcd", u, u.conj(), up, up.conj())
    return amplitudes.reshape(16, 16) / len(params)


def _four_phases(diagonal):
    # Four statevector factors of a diagonal two-qubit gate, for each
    # endpoint's 16 choices. Bra legs take the complex conjugate.
    factors = diagonal.reshape(2, 2)[LEGS[:, None, :], LEGS[None, :, :]]
    return factors[..., 0] * factors[..., 1].conj() * factors[..., 2] * factors[..., 3].conj()


def integrated_statevectors(a, b, family, offsets, *, site_nodes=None, phi_nodes=GRID):
    """Exact cubature of the paired circuit, one or two layers, two triangles."""
    if a.shape != b.shape or a.shape not in ((1, 6, 2), (2, 6, 2)):
        raise ValueError("expected two equal-shaped inputs, one or two layers of six angle pairs")
    if site_nodes is None:
        nodes = _site_grid(family, offsets)
        site_nodes = [[nodes] * 6 for _ in a]
    gates = [
        [_amplitude_gate(a[l, q], b[l, q], site_nodes[l][q], family) for q in range(6)]
        for l in range(len(a))
    ]
    cz = _four_phases(np.array([1, 1, 1, -1]))
    triangle = cz[:, :, None] * cz[None, :, :] * cz[:, None, :]
    zz = np.array([1, -1, -1, 1])
    boundary = np.mean([_four_phases(np.exp(-0.5j * phi * zz)) for phi in phi_nodes], axis=0)
    measure = PAULIS[:, LEGS[:, 1], LEGS[:, 0]] * PAULIS[:, LEGS[:, 3], LEGS[:, 2]]

    def ring_response(start, endpoint):
        # Acting on |000> after layer-1 local gates and all three CZs.
        c, d, e = [mat[:, 0] for mat in gates[0][start : start + 3]]
        v = np.einsum("i,j,k->ijk", c, d, e) * triangle
        # Preserve the four bits at the crossed endpoint on a free axis.
        shape = [1, 1, 1, 16]
        shape[endpoint] = 16
        v = v[..., None] * np.eye(16).reshape(shape)
        if len(gates) == 2:
            for q in range(3):
                v = _apply(v, gates[1][start + q], q)
            v *= triangle[..., None]  # no layer-2 boundary gate
        for q in range(3):
            v = _apply(v, measure, q)
        return v.reshape(4**3, 16)

    # Sum both free endpoint indices against the actual RZZ phase products.
    table = ring_response(0, 2) @ boundary @ ring_response(3, 0).T
    np.testing.assert_allclose(table.imag, 0, atol=ATOL, rtol=0)
    return table.real.reshape(SHAPE)


def _matrix(word):
    return reduce(np.kron, PAULIS[list(_index(word))])


def _diagonal(phi):
    bits = np.array(list(product(range(2), repeat=6)))
    cz = (-1) ** sum(bits[:, i] * bits[:, j] for i, j in RING)
    zz = (-1) ** (bits[:, 2] + bits[:, 3])
    return cz * np.exp(-0.5j * phi * zz)


def _direct_features(a, params, family, phi, operators):
    """Literal six-qubit forward circuit, without a ring cut or Pauli transfer."""
    psi = np.zeros(64, dtype=complex)
    psi[0] = 1
    for layer in range(len(a)):
        gates = [_gate(a[layer, q], params[layer, q], family) for q in range(6)]
        psi = _diagonal(phi if layer == 0 else 0) * (reduce(np.kron, gates) @ psi)
    values = np.einsum("i,oij,j->o", psi.conj(), operators, psi)
    np.testing.assert_allclose(values.imag, 0, atol=ATOL, rtol=0)
    return values.real


def direct_grid_error():
    """Check the contraction on an explicit 3x3x3 grid of full statevectors."""
    a, b, _ = angle_pair()
    fixed = 1.1 * np.sin(0.37 * np.arange(48).reshape(2, 6, 4) + 0.25)
    nodes = [[row[None, :].copy() for row in layer] for layer in fixed]
    # Independently vary an offset at site 3 in layer 1, the middle block
    # angle at site 4 in layer 2, and the active boundary angle (one-based sites).
    for l, q, k in [(0, 2, 3), (1, 3, 1)]:
        nodes[l][q] = np.repeat(nodes[l][q], 3, axis=0)
        nodes[l][q][:, k] = GRID
    cut = integrated_statevectors(a, b, "zxy", True, site_nodes=nodes)
    operators = np.array([_matrix(word) for word in WORDS])
    direct = []
    for delta, t2, phi in product(GRID, repeat=3):
        params = fixed.copy()
        params[0, 2, 3], params[1, 3, 1] = delta, t2
        direct.append(
            _direct_features(a, params, "zxy", phi, operators)
            * _direct_features(b, params, "zxy", phi, operators)
        )
    return float(np.max(np.abs(readouts(cut) - np.mean(direct, axis=0))))


def six_qubit_example():
    """Unsigned transfer masses, plus the sign before pairing checked with actual gates."""
    q, qp = _matrix("ZZXIII"), _matrix("ZZYZII")
    np.testing.assert_array_equal(1j * _matrix("IIZZII") @ q, -qp)
    x3 = _matrix("IIXIII")

    def evolved(phi):
        diag = _diagonal(phi)
        return diag[:, None] * x3 * diag.conj()

    phi = 0.37
    np.testing.assert_allclose(evolved(phi), np.cos(phi) * q + np.sin(phi) * qp, atol=ATOL, rtol=0)
    coeffs = np.array([[np.vdot(op, evolved(t)).real / 64 for op in (q, qp)] for t in GRID])
    np.testing.assert_allclose(coeffs.T @ coeffs / len(GRID), np.eye(2) / 2, atol=ATOL, rtol=0)

    def masses(word, active):
        v = np.zeros(SHAPE)
        v[_index(word)] = 1
        out = _entangle(v, True, active)
        return {"".join(ORDER[i] for i in ix): float(out[tuple(ix)]) for ix in np.argwhere(out)}

    return {
        "inactive": masses("IIXIII", False),
        "active": masses("IIXIII", True),
        "commuting": masses("IIZIII", True),
    }


def control_gaps(a, b, reference):
    """Bad transfer updates, compared to the same 25 circuit readout products."""
    cases = {
        "omit_ring_CZ": {"rings": False},
        "omit_active_boundary": {"boundary_layers": (False, False)},
        "activate_inactive_boundary": {"boundary_layers": (True, True)},
    }
    gaps = {}
    for name, kw in cases.items():
        wrong = readouts(paired_transfer(a, b, "euler", True, **kw))
        gaps[name] = float(np.max(np.abs(wrong - reference)))
    return gaps


def counterexample():
    """Literal-statevector Z_3 kernel and squared feature distance at common RY shifts."""
    result = {}
    operator = _matrix("IIZIII")[None, :, :]
    for family, offsets in [("euler", False), ("haar", False), ("euler", True)]:
        row = {"paired_Z3": [], "Z3_squared_distance": []}
        for t in SHIFTS:
            a = np.zeros((1, 6, 2))
            a[0, 2, 0] = t
            b = a.copy()
            b[0, 2, 1] = np.pi
            # Final entanglers commute with Z_3; the other five local blocks
            # drop out of this readout, so their parameters and phi may be fixed.
            params = np.zeros((1, 6, 4))
            direct = []
            for node in _site_grid(family, offsets):
                params[0, 2] = node
                fa = _direct_features(a, params, family, 0.37, operator)[0]
                fb = _direct_features(b, params, family, 0.37, operator)[0]
                direct.append((fa, fb))
            fa, fb = np.array(direct).T
            ref = np.mean(fa * fb)
            predicted = paired_transfer(a, b, family, offsets)[_index("IIZIII")]
            np.testing.assert_allclose(predicted, ref, atol=ATOL, rtol=0)
            row["paired_Z3"].append(float(ref))
            row["Z3_squared_distance"].append(float(np.mean((fa - fb) ** 2)))
        result[f"{family}_{'shared_offset' if offsets else 'no_offset'}"] = row
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="optional new directory for report and manifest")
    ap.add_argument("--seed", type=int, choices=[42], default=42,
                    help="run label only: this check uses deterministic quadrature")
    args = ap.parse_args()
    if args.out and args.out.exists():
        ap.error("--out must not exist")
    start = time.perf_counter()
    a, b, shift = angle_pair()
    report = {
        "word_order": ORDER,
        "layers": 2,
        "qubits": 6,
        "n_readouts": len(WORDS),
        "abs_tolerance": ATOL,
        "six_qubit_example": six_qubit_example(),
        "direct_27_pair_grid_max_readout_error": direct_grid_error(),
        "cases": {},
    }
    np.testing.assert_allclose(report["direct_27_pair_grid_max_readout_error"], 0, atol=ATOL)
    for family, offsets in product(("euler", "zxy"), (False, True)):
        v = paired_transfer(a, b, family, offsets)
        ref = integrated_statevectors(a, b, family, offsets)
        np.testing.assert_allclose(v, ref, atol=ATOL, rtol=0)
        np.testing.assert_allclose(ref[(0,) * 6], 1, atol=ATOL, rtol=0)
        report["cases"][f"{family}_{'shared_offset' if offsets else 'no_offset'}"] = {
            "kernel_transfer": float(readouts(v).sum()),
            "kernel_circuit": float(readouts(ref).sum()),
            "max_abs_4096_entries": float(np.max(np.abs(v - ref))),
            "max_abs_25_readouts": float(np.max(np.abs(readouts(v) - readouts(ref)))),
        }
        if family == "euler" and offsets:
            gaps = control_gaps(a, b, readouts(ref))
            if min(gaps.values()) <= 1e-6:
                raise AssertionError(f"insensitive readout control: {gaps}")
            report["control_max_readout_differences"] = gaps
            shifted = integrated_statevectors(a + shift, b + shift, family, offsets)
            diff = float(np.max(np.abs(readouts(shifted) - readouts(ref))))
            np.testing.assert_allclose(diff, 0, atol=ATOL)
            report["euler_offset_common_shift_max_readout_difference"] = diff
    report["Z3_counterexample_shifts_radians"] = SHIFTS
    report["Z3_counterexample"] = counterexample()
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.out:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from qhsi.utils.io import file_sha256, save_json, write_manifest

        path = save_json(report, args.out / "summary.json")
        write_manifest(args.out, seed=args.seed, dataset="deterministic six-site angle pair; no sampling",
                       script_sha256=file_sha256(__file__), summary_sha256=file_sha256(path),
                       seconds_before_manifest=round(time.perf_counter() - start, 3))


if __name__ == "__main__":
    main()
