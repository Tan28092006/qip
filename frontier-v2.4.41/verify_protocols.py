"""Recompute every exported best protocol of the v2.4.36 campaign on the CPU.

No campaign or ``qhsi`` code is imported: states are rebuilt from pure circle states
(exact quadrature per site), and scores are recomputed with NumPy or mpmath. Run from
the package root after downloading ``results/``:

    python experiments/nc32_qip_frontier/verify_protocols.py results [--skip-r6]

Prints one JSON report; exit status 1 if any recomputed value differs from the stored
value by more than the stated tolerance or any DPS dual fails ``verify_dps.py``.
"""

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_dps  # noqa: E402

PAULI = [
    np.array([[0, 1], [1, 0]], complex),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1.0, -1.0]).astype(complex),
]
TOL = 1e-10


def load(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    return record["payload"]["result"]


def circle_moment(normal, nodes=4):
    """E[ρ⊗ρ] over pure states with Bloch vectors on the great circle ⊥ normal."""
    normal = np.asarray(normal, float)
    normal = normal / np.linalg.norm(normal)
    helper = np.eye(3)[np.argmin(np.abs(normal))]
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    out = np.zeros((4, 4), complex)
    for phi in 2 * np.pi * np.arange(nodes) / nodes:
        n = math.cos(phi) * e1 + math.sin(phi) * e2
        rho = (np.eye(2) + sum(c * p for c, p in zip(n, PAULI))) / 2
        out += np.kron(rho, rho) / nodes
    return out


def physical_delta(sines):
    """Δ on (first copy) ⊗ (second copy), site 0 most significant, as a d²×d² matrix."""
    r = len(sines)
    parts = []
    for sign in (1, -1):
        total = np.ones((1, 1), complex)
        for s in sines:
            a, b = math.sqrt((1 - s) / 2), math.sqrt((1 + s) / 2)
            total = np.kron(total, circle_moment((a, 0, b) if sign == 1 else (b, 0, a)))
        parts.append(total)
    delta = (parts[0] - parts[1]).reshape([2] * (4 * r))
    order = [2 * q for q in range(r)] + [2 * q + 1 for q in range(r)]
    order = order + [4 * r // 2 + o for o in order]
    d = 2**r
    return delta.transpose(order).reshape(d * d, d * d)


def instrument_score(delta, isometry, memory):
    d = isometry.shape[1]
    total = 0.5
    for start in range(0, isometry.shape[0], memory):
        kraus = np.kron(isometry[start : start + memory], np.eye(d))
        branch = kraus @ delta @ kraus.conj().T
        total += np.abs(np.linalg.eigvalsh((branch + branch.conj().T) / 2)).sum() / 4
    return total


def check_hard_point(path, point, campaign_key):
    """Check provenance, completeness, and the joint and restricted scores for one point."""
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    payload = record["payload"]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    stored = payload["result"]
    r = point["r"]
    d, memory = 2**r, 2 ** (r - 1)
    outcomes = {4: 8, 5: 4, 6: 2}[r]
    if (
        record["campaign"] != campaign_key
        or record["job"] != {"name": path.stem}
        or record["sha256"] != hashlib.sha256(encoded.encode()).hexdigest()
        or payload["artifact"] != path.name
        or payload["artifact_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        or (stored["label"], stored["r"], stored["memory"], stored["outcomes"])
        != (point["label"], r, memory, outcomes)
    ):
        raise ValueError(f"Checkpoint mismatch: {path}")
    with np.load(path) as data:
        isometry = data["isometry"]
    if isometry.shape != (outcomes * memory, d) or not np.isfinite(isometry).all():
        raise ValueError(f"Invalid isometry: {path}")
    completeness = np.max(np.abs(isometry.conj().T @ isometry - np.eye(d)))

    # Use independent circle quadrature, then compress to the symmetric support.
    # QR of the filtered support gives the nonzero branch spectrum in a smaller basis.
    triplet = np.array([[1, 0, 0], [0, 2**-0.5, 0], [0, 2**-0.5, 0], [0, 0, 1]])
    plus = minus = basis = np.ones((1, 1))
    for s in [1.0] * point["perpendicular"] + point["sines"]:
        a, b = math.sqrt((1 - s) / 2), math.sqrt((1 + s) / 2)
        plus = np.kron(plus, triplet.T @ circle_moment((a, 0, b)) @ triplet)
        minus = np.kron(minus, triplet.T @ circle_moment((b, 0, a)) @ triplet)
        basis = np.kron(basis, triplet)
    order = list(range(0, 2 * r, 2)) + list(range(1, 2 * r, 2)) + [2 * r]
    basis = basis.reshape([2] * (2 * r) + [3**r]).transpose(order).reshape(d, d, 3**r)
    delta = plus - minus
    joint = 0.5 + np.abs(np.linalg.eigvalsh(delta)).sum() / 4
    score = 0.5
    for kraus in isometry.reshape(outcomes, memory, d):
        filtered = (kraus @ basis.reshape(d, -1)).reshape(memory * d, 3**r)
        reduced = np.linalg.qr(filtered, mode="r")
        branch = reduced @ delta @ reduced.conj().T
        score += np.abs(np.linalg.eigvalsh((branch + branch.conj().T) / 2)).sum() / 4

    anchor = point["stored_best"]
    return dict(
        unit=path.stem,
        r=r,
        stored=stored["best"],
        recomputed=score,
        joint=joint,
        remaining_gap=joint - score,
        gain_over_anchor=score - anchor,
        completeness_error=completeness,
        ok=bool(
            completeness < TOL
            and abs(score - stored["best"]) < TOL
            and abs(joint - stored["joint"]) < TOL
            and abs(joint - point["stored_joint"]) < TOL
            and abs(anchor - stored["anchor_score"]) < TOL
            and abs(score - anchor - stored["gain_over_stored"]) < TOL
            and abs(joint - score - stored["remaining_gap"]) < TOL
            and anchor - TOL <= score <= joint + TOL
        ),
    )


def check_rays(units):
    import mpmath as mp

    mp.mp.dps = 50
    best = None
    for path in sorted(units.glob("classical-rays-*.json")):
        result = load(path)
        if best is None or result["best"] > best["best"]:
            best = result
    if best is None:
        return None
    psi = mp.matrix(
        [mp.mpc(x, y) for x, y in zip(best["best_psi"]["real"], best["best_psi"]["imag"])]
    )
    psi = psi / mp.norm(psi)
    sq = mp.sqrt(3)
    paulis = [
        mp.matrix([[0, 1], [1, 0]]),
        mp.matrix([[0, -1j], [1j, 0]]),
        mp.matrix([[1, 0], [0, -1]]),
    ]

    def kron(a, b):
        out = mp.matrix(a.rows * b.rows, a.cols * b.cols)
        for i in range(a.rows):
            for j in range(a.cols):
                for k in range(b.rows):
                    for m in range(b.cols):
                        out[i * b.rows + k, j * b.cols + m] = a[i, j] * b[k, m]
        return out

    def circle(normal):
        out = mp.eye(4) / 4
        for i in range(3):
            for j in range(3):
                out += (int(i == j) - normal[i] * normal[j]) * kron(paulis[i], paulis[j]) / 8
        return out

    c, s = mp.cos(mp.pi / 12), mp.sin(mp.pi / 12)
    states = {}
    for sign in (1, -1):
        m0 = [1 / mp.sqrt(2), sign / mp.sqrt(2), 0]
        m1 = [0, c, sign * s]
        rho = kron(circle(m0), circle(m1))  # (A0, B0, A1, B1)
        order = [8 * (i // 8) + 2 * ((i // 4) % 2) + 4 * ((i // 2) % 2) + i % 2 for i in range(16)]
        states[sign] = mp.matrix([[rho[i, j] for j in order] for i in order])
    delta = states[1] - states[-1]
    eye = mp.eye(2)
    h = (paulis[0] + paulis[1]) / mp.sqrt(2)
    bis1 = paulis[1]
    generators = [kron(paulis[2], eye), kron(eye, paulis[0]), kron(h, eye), kron(paulis[0], bis1)]
    expected = [1, 1, 1, -1]
    symmetry = []
    for g, sign in zip(generators, expected):
        both = kron(g, g)  # acts on (A0, A1, B0, B1) as g on each copy
        moved = both * delta * both.H
        symmetry.append(float(mp.mnorm(moved - sign * delta, 1)))
    orbit = []
    for bits in itertools.product((0, 1), repeat=4):
        u = mp.eye(4)
        for g, bit in zip(generators, bits):
            if bit:
                u = g * u
        orbit.append(u * psi)
    frame = sum((v * v.H for v in orbit), mp.matrix(4, 4)) / 4
    completeness = float(mp.mnorm(frame - mp.eye(4), 1))
    success = mp.mpf(1) / 2
    for v in orbit:
        branch = mp.matrix(4, 4)
        for a in range(4):
            for b in range(4):
                branch[a, b] = sum(
                    mp.conj(v[i]) * delta[4 * i + a, 4 * j + b] * v[j]
                    for i in range(4)
                    for j in range(4)
                )
        values = mp.eighe((branch + branch.H) / 2, eigvals_only=True)
        success += sum(abs(x) for x in values) / 16
    ok = max(symmetry) < 1e-40 and completeness < 1e-40 and abs(success - best["best"]) < TOL
    return dict(
        stored=best["best"],
        recomputed=mp.nstr(success, 25),
        symmetry=symmetry,
        completeness=completeness,
        ok=bool(ok),
        povm_outcomes=16,
        sqrt3=float(sq),
    )


def check_dps(units):
    out = []
    for path in sorted(units.glob("classical-dps-*.npz")):
        result = verify_dps.check(str(path))
        stored = load(path.with_suffix(".json"))["check"]
        result["matches_campaign"] = result["p_upper_exact"] == stored["p_upper_exact"]
        result["ok"] = result["certified"] and result["matches_campaign"]
        out.append(result)
    return out


def check_instruments(units, points, skip_r6):
    out = []
    strong = physical_delta([1.0, 0.5, 2**-0.5])
    for path in sorted(units.glob("three-witness-*.npz")):
        stored = load(path.with_suffix(".json"))
        score = instrument_score(strong, np.load(path)["isometry"], 4)
        out.append(
            dict(
                unit=path.stem,
                stored=stored["best"],
                recomputed=score,
                ok=bool(abs(score - stored["best"]) < TOL),
            )
        )
    for path in sorted(units.glob("three-map-*.npz")):
        rows = load(path.with_suffix(".json"))["rows"]
        data = np.load(path)
        for row in rows:
            if "artifact_row" not in row:
                continue
            delta = physical_delta([1.0, row["s"], row["t"]])
            score = instrument_score(delta, data["isometries"][row["artifact_row"]], 4)
            out.append(
                dict(
                    unit=path.stem,
                    point=[row["i"], row["j"]],
                    stored=row["search_best"],
                    recomputed=score,
                    ok=bool(abs(score - row["search_best"]) < TOL),
                )
            )
    hard, _ = check_hard_points(units, points, skip_r6)
    out.extend(hard)
    return out


def check_hard_points(units, points, skip_r6):
    by_name = {f"hard-{p['label']}": p for p in points}
    paths = sorted(units.glob("hard-*.npz"))
    if not paths:
        return [], sorted(by_name)
    campaign_key = json.loads((units.parent / "campaign.json").read_text(encoding="utf-8"))["key"]
    checked = [
        check_hard_point(path, by_name[path.stem], campaign_key)
        for path in paths
        if not (skip_r6 and by_name[path.stem]["r"] == 6)
    ]
    missing = sorted(by_name.keys() - {item["unit"] for item in checked})
    return checked, missing


def middle_row_states():
    def circle(normal):
        out = np.eye(4, dtype=complex) / 4
        for i in range(3):
            for j in range(3):
                out += (float(i == j) - normal[i] * normal[j]) * np.kron(PAULI[i], PAULI[j]) / 8
        return out

    c, s = math.cos(math.pi / 12), math.sin(math.pi / 12)
    order = [8 * (i // 8) + 2 * ((i // 4) % 2) + 4 * ((i // 2) % 2) + i % 2 for i in range(16)]
    out = []
    for sign in (1, -1):
        rho = np.kron(circle([2**-0.5, sign * 2**-0.5, 0]), circle([0, c, sign * s]))
        out.append(rho[np.ix_(order, order)])
    return out


def receiver_success(states, u1, u2, u3, noise):
    """Explicit Kraus/projector evaluation of the ML success of one receiver."""
    eb, et, wait, ratio, depol = noise
    gamma = 1 - math.exp(-wait)
    extra = math.exp(-wait / ratio + wait / 2)  # pure dephasing beyond amplitude damping
    damp = [
        np.array([[1, 0], [0, math.sqrt(1 - gamma)]]),
        np.array([[0, math.sqrt(gamma)], [0, 0]]),
    ]
    deph = [np.sqrt((1 + extra) / 2) * np.eye(2), np.sqrt((1 - extra) / 2) * PAULI[2]]
    depo = [math.sqrt(1 - 3 * depol / 4) * np.eye(2)] + [math.sqrt(depol / 4) * p for p in PAULI]
    kraus = [c @ b @ a for a in damp for b in deph for c in depo]
    ket = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    eye2, eye4 = np.eye(2), np.eye(4)
    law = np.zeros((2, 16))
    for cls, rho in enumerate(states):
        rho = np.kron(u1, eye4) @ rho @ np.kron(u1, eye4).conj().T
        for y in (0, 1):
            proj = np.kron(np.kron(eye2, np.outer(ket[y], ket[y])), eye4)
            sigma = proj @ rho @ proj
            sigma = sum(
                np.kron(np.kron(k, eye2), eye4) @ sigma @ np.kron(np.kron(k, eye2), eye4).conj().T
                for k in kraus
            )
            for yr in (0, 1):
                py = 1 - eb if yr == y else eb
                v2 = np.kron(np.kron(eye2, eye2), u2[yr])
                tau = v2 @ sigma @ v2.conj().T
                for z in (0, 1):
                    proj = np.kron(np.kron(eye2, eye2), np.kron(eye2, np.outer(ket[z], ket[z])))
                    part = proj @ tau @ proj
                    for zr in (0, 1):
                        pz = 1 - eb if zr == z else eb
                        # Order (A0, A1, B0, B1): memory A0 and B0 receive U3.
                        full = np.zeros((16, 16), complex)
                        for a0, a1, b0, b1 in itertools.product((0, 1), repeat=4):
                            for c0, c1 in itertools.product((0, 1), repeat=2):
                                full[
                                    8 * c0 + 4 * a1 + 2 * c1 + b1, 8 * a0 + 4 * a1 + 2 * b0 + b1
                                ] = u3[yr, zr][2 * c0 + c1, 2 * a0 + b0]
                        final = full @ part @ full.conj().T
                        diag = np.real(np.diag(final)).reshape(2, 2, 2, 2)
                        probs = diag.sum(axis=(1, 3))  # (memory, B0)
                        for t1, t2, s1, s2 in itertools.product((0, 1), repeat=4):
                            flip = (1 - et if s1 == t1 else et) * (1 - et if s2 == t2 else et)
                            law[cls, 8 * yr + 4 * zr + 2 * s1 + s2] += (
                                py * pz * flip * probs[t1, t2]
                            )
    return law.max(axis=0).sum() / 2


def check_noise(units):
    states = middle_row_states()
    out = []
    for path in sorted(units.glob("noise-grid-*.npz")):
        rows = load(path.with_suffix(".json"))["rows"]
        data = np.load(path)
        for p, row in enumerate(rows):
            score = receiver_success(
                states, data["u1"][p], data["u2"][p], data["u3"][p], data["noise"][p]
            )
            out.append(
                dict(
                    unit=path.stem,
                    point=p,
                    stored=row["success"],
                    recomputed=score,
                    ok=bool(abs(score - row["success"]) < TOL),
                )
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--skip-r6", action="store_true", help="skip 4096-dimensional checks")
    parser.add_argument(
        "--hard-points-only", action="store_true", help="verify row 3 and require all 56 points"
    )
    args = parser.parse_args()
    units = args.results / "units"
    points = json.loads((HERE / "hard_points.json").read_text(encoding="utf-8"))["points"]
    if args.hard_points_only:
        checked, missing = check_hard_points(units, points, args.skip_r6)
        ok = not missing and all(item["ok"] for item in checked)
        print(json.dumps(dict(all_ok=ok, checked=len(checked), missing=missing, points=checked),
                         indent=1))
        return 0 if ok else 1
    report = dict(
        rays=check_rays(units),
        dps=check_dps(units),
        instruments=check_instruments(units, points, args.skip_r6),
        noise=check_noise(units),
    )
    flat = (
        ([report["rays"]] if report["rays"] else [])
        + report["dps"]
        + report["instruments"]
        + report["noise"]
    )
    report["all_ok"] = all(item["ok"] for item in flat)
    report["checked"] = len(flat)
    print(json.dumps(report, indent=1, default=str))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
