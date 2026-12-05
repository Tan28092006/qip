"""Noise-free circuit checks for QIP v2.4.28 §2 and Appendix C."""

from functools import reduce
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

import numpy as np
import torch

_ref_path = Path(__file__).resolve().parents[1] / "nc32_journal/check_paired_transfer.py"
_spec = spec_from_file_location("qip_six_site_reference", _ref_path)
reference = module_from_spec(_spec)
_spec.loader.exec_module(reference)

CAP_MIB = 768
MC_BATCH = 16


def jobs(profile):
    units = [{"name": "extension-control", "kind": "control"}]
    if profile == "pilot":
        return units
    if profile != "full":
        raise ValueError(f"unknown extension profile: {profile!r}")
    for placement in ("incident-before", "spectator-before", "incident-after"):
        angles = [0., .7, np.pi / 2]
        if placement == "incident-before":
            angles = sorted({i * np.pi / 8 for i in range(-8, 9)} | {-.7, .001, .01, .05, .1, .35, .7})
        for i, angle in enumerate(angles):
            units.append(dict(name=f"extension-rzz-{placement}-{i:02d}", kind="rzz",
                              placement=placement, angle_rad=angle))
    for gate in ("ry", "rz", "swap-matched", "swap-mismatched", "cz"):
        units.append(dict(name=f"extension-relative-{gate}", kind="relative", gate=gate))
    for n, layers, (family, offsets) in product(
        (8, 10, 12), (2, 4), (("euler", True), ("euler", False), ("zxy", True))
    ):
        sampled = family == "euler" and offsets
        units.append(dict(name=f"extension-transfer-{n}-{layers}-{family}-{int(offsets)}",
                          kind="transfer", n=n, layers=layers, family=family, offsets=offsets,
                          mc_seeds=512 if sampled else 0, shots=128 if sampled else 0,
                          memory_cap_mib=CAP_MIB))
    return units


def _moments(vplus, vminus, device):
    """Uniform Ry circle inputs; each two-copy ket uses the same quadrature row twice."""
    n = vplus.shape[0].bit_length() - 1
    grid = reference._rot(reference.Y, reference.GRID)[:, :, 0]
    kets = np.stack([reduce(np.kron, local) for local in product(grid, repeat=n)])
    kets = torch.as_tensor(kets, device=device)
    one, two = [], []
    for gates in (vplus, vminus):
        states = kets @ torch.as_tensor(gates, dtype=kets.dtype, device=device).T
        pairs = (states[:, :, None] * states[:, None, :]).flatten(1)
        one.append(states.T @ states.conj() / len(states))
        two.append(pairs.T @ pairs.conj() / len(states))
    identity = torch.eye(2**n, device=device, dtype=kets.dtype) / 2**n
    err = max((rho - identity).abs().max().item() for rho in one)
    if err > 1e-12:
        raise ArithmeticError(f"one-copy circle average error: {err}")
    return {k: .5 + torch.linalg.eigvalsh(pos - neg).abs().sum().item() / 4
            for k, (pos, neg) in (("p1", one), ("p2", two))} | {
                "nodes": len(states), "one_copy_max_mixed_error": err}


def _rzz(angle, placement, device):
    bits = np.array(list(product((0, 1), repeat=3)))
    path = np.diag((-1.) ** (bits[:, 0] * bits[:, 1] + bits[:, 1] * bits[:, 2]))
    p, q = (1, 2) if placement == "spectator-before" else (0, 2)
    zz = (1 - 2 * bits[:, p]) * (1 - 2 * bits[:, q])
    edge = np.diag(np.exp(-.5j * angle * zz))
    label = np.kron(reference._rot(reference.Y, np.pi), np.eye(4))
    if placement == "incident-after":
        negative = edge @ label @ path
    elif placement in ("incident-before", "spectator-before"):
        negative = label @ edge @ path
    else:
        raise ValueError(f"unknown placement: {placement}")
    return _moments(edge @ path, negative, device) | {"edge": [p, q], "label_site": 0}


def _relative(gate, device):
    eye = np.eye(4)
    prepare = eye
    if gate in ("ry", "rz"):
        axis = reference.Y if gate == "ry" else reference.Z
        unitary = np.kron(reference._rot(axis, .7), np.eye(2))
    elif gate in ("swap-matched", "swap-mismatched"):
        unitary = eye[[0, 2, 1, 3]]
        if gate == "swap-mismatched":
            prepare = np.kron(np.eye(2), reference._rot(reference.Z, .7))
    elif gate == "cz":
        unitary = np.diag([1, 1, 1, -1])
    else:
        raise ValueError(f"unknown relative gate: {gate}")
    return _moments(prepare, unitary @ prepare, device) | {
        "local_gate_angle_rad": .7 if gate in ("ry", "rz") else None,
        "site1_preparation_rz_rad": .7 if gate == "swap-mismatched" else 0.,
    }


def _angles(n, layers):
    """Extend the six-site fixture's two distinct inputs and common shift in radians."""
    j = np.arange(2 * n * layers).reshape(layers, n, 2)
    return (1.3 * np.sin(.71 * j + .2), .9 * np.cos(.47 * j - .3) - .25,
            .8 * np.cos(.43 * j + .1))


def _edges(n):
    m = n // 2
    rings = [(start + i, start + (i + 1) % m) for start in (0, m) for i in range(m)]
    return rings, (m - 1, m)


def _transfer_table(a, b, family, offsets, device):
    """Both rings have m sites; index one ring at a time, never by 4**n full labels."""
    layers, n, _ = a.shape
    m = n // 2
    # IXZY digits are x+2z, with site 0 the most significant digit.
    words = np.arange(4**m)
    x = [(words >> (2 * (m - 1 - q))) & 1 for q in range(m)]
    cz = words.copy()
    for q in range(m):
        neighbor_x = x[q - 1] ^ x[(q + 1) % m]
        cz ^= neighbor_x << (1 + 2 * (m - 1 - q))
    cz = torch.as_tensor(cz, dtype=torch.long, device=device)
    pair = np.arange(16)
    # For the two adjacent endpoint digits, toggle both z bits iff their x bits differ.
    partner = torch.as_tensor(pair ^ (10 * (((pair >> 2) ^ pair) & 1)),
                              dtype=torch.long, device=device)
    site0 = torch.tensor([1., 0., 1., 0.], dtype=torch.float64, device=device)
    v = reduce(torch.kron, [site0] * n)
    for l in range(layers):
        sites = np.stack([reference._transfer_site(a[l, q], b[l, q], family, offsets)
                          for q in range(n)])
        sites = torch.as_tensor(sites, device=device)
        # Consume the first site's digit and append its output digit at the end.
        for t in sites:
            v = v.reshape(4, -1).T @ t.T
        v = v.reshape(4**m, 4**m).index_select(0, cz).index_select(1, cz)
        if l % 2 == 0:
            v = v.reshape(4**(m - 1), 16, -1)
            v.add_(v.index_select(1, partner)).mul_(.5)
    return v.reshape((4,) * n)


def _words(n):
    rings, boundary = _edges(n)
    words = ["".join(s if i == q else "I" for i in range(n)) for q in range(n) for s in "XZY"]
    return words + ["".join("Z" if i in edge else "I" for i in range(n))
                    for edge in (*rings, boundary)]


def _readouts(table, words):
    indices = [int("".join(str(reference.ORDER.index(c)) for c in w), 4) for w in words]
    return table.flatten()[indices].cpu().numpy()


def _direct_features(a, params, phi, family, cz, edge_zz, device):
    """Batch of literal statevectors; no Pauli-moment updates."""
    layers, n, _ = a.shape
    batch = len(params)
    psi = torch.zeros((batch, 2**n), dtype=torch.complex128, device=device)
    psi[:, 0] = 1
    for l in range(layers):
        for q in range(n):
            g = reference._gate(a[l, q], params[:, l, q], family)
            psi = torch.bmm(torch.as_tensor(g, device=device), psi.reshape(batch, 2, -1))
            psi = psi.transpose(1, 2).contiguous()
        psi = psi.reshape(batch, -1) * cz
        if l % 2 == 0:
            angle = torch.as_tensor(phi[:, l, None], device=device)
            psi *= torch.exp(-.5j * angle * edge_zz[-1])
    features = []
    for q in range(n):
        zero, one = psi.reshape(batch, 2**q, 2, -1).unbind(2)
        cross = (zero.conj() * one).sum((1, 2))
        z = (zero.abs().square() - one.abs().square()).sum((1, 2))
        features.extend((2 * cross.real, z, 2 * cross.imag))
    zz = psi.abs().square() @ edge_zz.T
    return torch.cat((torch.stack(features, dim=1), zz), dim=1).cpu().numpy()


def _sample(a, b, job, seed, device):
    """One independent observation per seed (per disjoint pair for the seed null)."""
    layers, n, _ = a.shape
    count, shots = job["mc_seeds"], job["shots"]
    rings, boundary = _edges(n)
    bits = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    cz = torch.as_tensor((-1.) ** sum(bits[:, i] * bits[:, j] for i, j in rings), device=device)
    signs = 1. - 2 * bits
    zz = np.stack([signs[:, i] * signs[:, j] for i, j in (*rings, boundary)])
    edge_zz = torch.as_tensor(zz, device=device)
    streams = np.random.SeedSequence(seed).spawn(3)
    gate_rng, phi_rng, shot_rng = map(np.random.default_rng, streams)
    values = {"shared_seed": [], "independent_seeds": [], "finite_shot": []}
    for start in range(0, count, MC_BATCH):
        batch = min(MC_BATCH, count - start)
        params = gate_rng.uniform(0, 2 * np.pi, size=(batch, layers, n, 4))
        if not job["offsets"]:
            params[..., 3] = 0
        phi = phi_rng.uniform(0, 2 * np.pi, size=(batch, layers))
        fa, fb = [_direct_features(x, params, phi, job["family"], cz, edge_zz, device)
                  for x in (a, b)]
        values["shared_seed"].extend((fa * fb).sum(axis=1))
        values["independent_seeds"].extend((fa[::2] * fb[1::2]).sum(axis=1))
        # Each Pauli on each input is measured on a separate set of fresh preparations.
        ma, mb = [2 * shot_rng.binomial(shots, np.clip((1 + f) / 2, 0, 1)) / shots - 1
                  for f in (fa, fb)]
        values["finite_shot"].extend((ma * mb).sum(axis=1))
    return {key: dict(count=len(v), mean=float(np.mean(v)),
                      se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
            for key, v in values.items()}


def _transfer(job, device, seed):
    n, layers, cap = job["n"], job["layers"], job["memory_cap_mib"]
    if n not in (8, 10, 12):
        raise ValueError("transfer supports 8, 10 or 12 qubits")
    if layers not in (2, 4) or job["mc_seeds"] not in (0, 512):
        raise ValueError("unsupported depth or MC sample count")
    if job["mc_seeds"] and job["shots"] != 128:
        raise ValueError("sampled units require 128 shots per input and observable")
    # Five float64 tables plus 64 MiB for the bounded statevector batch and small tensors.
    estimate = 5 * 8 * 4**n + (64 << 20)
    if not 0 < cap <= CAP_MIB or estimate > cap * 2**20:
        raise ValueError(f"transfer workspace exceeds memory cap ({cap} MiB)")
    if torch.device(device).type == "cuda" and torch.cuda.mem_get_info(device)[0] < estimate:
        raise MemoryError(f"less than {estimate} free CUDA bytes for transfer")
    a, b, shift = _angles(n, layers)
    words = _words(n)
    table = _transfer_table(a, b, job["family"], job["offsets"], device)
    identity = table[(0,) * n].item()
    readouts = _readouts(table, words)
    del table
    shifted = _transfer_table(a + shift, b + shift, job["family"], job["offsets"], device)
    shift_err = float(np.max(np.abs(_readouts(shifted, words) - readouts)))
    del shifted
    if abs(identity - 1) > 2e-12 or (job["family"] == "euler" and job["offsets"] and shift_err > 2e-12):
        raise ArithmeticError(f"transfer control failed: identity={identity}, common shift={shift_err}")
    result = dict(identity=identity, paired_readouts=dict(zip(words, readouts.tolist())),
                  kernel=float(readouts.sum()), common_shift_max_abs=shift_err,
                  workspace_budget_estimate_bytes=estimate)
    if job["mc_seeds"]:
        result["sampling"] = _sample(a, b, job, seed, device)
        for scheme, estimate in result["sampling"].items():
            target = 0. if scheme == "independent_seeds" else result["kernel"]
            if abs(estimate["mean"] - target) > 6 * estimate["se"] + 2e-12:
                raise ArithmeticError(f"{scheme} disagrees with target: {estimate}, {target=}")
    return result


@torch.no_grad()
def run(job, device, seed):
    kind = job["kind"]
    if kind == "rzz":
        result = _rzz(job["angle_rad"], job["placement"], device)
    elif kind == "relative":
        result = _relative(job["gate"], device)
    elif kind == "transfer":
        result = _transfer(job, device, seed)
    elif kind == "control":
        zero, point7 = [_rzz(t, "incident-before", device)["p2"] for t in (0., .7)]
        a, b, _ = reference.angle_pair()
        table = _transfer_table(a, b, "euler", True, device).cpu().numpy()
        exact = reference.integrated_statevectors(a, b, "euler", True)
        err = float(np.max(np.abs(exact - table)))
        # Separate NumPy implementation indexes every Pauli word on six sites;
        # toggling the third-layer edge is a deterministic negative control.
        a4, b4, _ = _angles(6, 4)
        expected4 = reference.paired_transfer(a4, b4, "euler", True,
                                              boundary_layers=(True, False, True, False))
        missing_edge = reference.paired_transfer(a4, b4, "euler", True,
                                                 boundary_layers=(True, False, False, False))
        observed4 = _transfer_table(a4, b4, "euler", True, device).cpu().numpy()
        err4 = float(np.max(np.abs(expected4-observed4)))
        contrast = float(np.max(np.abs(reference.readouts(expected4-missing_edge))))
        if err4 > reference.ATOL or contrast <= 1e-6:
            raise ArithmeticError(f"four-layer edge check failed: {err4=}, {contrast=}")
        if abs(zero - .5) > 1e-12 or abs(point7 - .623181) > 5e-7 or err > reference.ATOL:
            raise ArithmeticError(f"extension controls failed: {zero=}, {point7=}, {err=}")
        result = dict(rzz_zero=zero, rzz_point7=point7, depth4_reference_max_abs=err4,
                      omitted_layer3_readout_contrast=contrast, paired_reference_entries=exact.size,
                      paired_reference_max_abs=err,
                      paired_reference_kernel=float(reference.readouts(exact).sum()))
    else:
        raise ValueError(f"unknown extension kind: {kind}")
    return {"manuscript": "QIP/v2.4.31", "job": dict(job), "device": str(device), "seed": int(seed), **result}
