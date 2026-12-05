"""Two-outcome, rank-half instruments. All scores are for feasible protocols."""

import math
from itertools import combinations_with_replacement

import torch


def jobs(profile):
    if profile == "pilot":
        return [{"name": "memory-control", "kind": "control"},
                {"name": "memory-gap-certificate", "kind": "certificate"}]
    result = []
    for j in range(16):
        result.append(dict(name=f"memory-search-{j:02d}", kind="search", starts=12, rounds=48))
    for r, size in ((3, 80), (4, 32)):
        grid = list(combinations_with_replacement(range(1, size + 1), 2))
        width = 16 if r == 3 else 4
        for first in range(0, len(grid), width):
            result.append(
                dict(
                    name=f"memory-map-{r}-{first:04d}",
                    kind="map",
                    r=r,
                    size=size,
                    points=grid[first : first + width],
                )
            )
    return result


def _kron(batch, other):
    return torch.einsum("bij,bkl->bikjl", batch, other).flatten(1, 2).flatten(2, 3)


def _delta(sines, device):
    """Triplet moments embedded in physical local pairs, then grouped by copy."""
    sines = torch.as_tensor(sines, dtype=torch.float64, device=device)
    batch, r = sines.shape
    tx, tz = torch.tensor(
        [[-1, 0, 0, 1], [0, 1, 1, 0]], dtype=torch.float64, device=device
    ) / math.sqrt(2)
    sym = torch.diag(tx.abs() * math.sqrt(2)) + torch.outer(tz, tz)
    a, b = ((1 - sines) / 2).sqrt(), ((1 + sines) / 2).sqrt()
    products = []
    for u, v in [(a, b), (b, a)]:
        ray = u[..., None] * tx + v[..., None] * tz
        local = (sym + ray[..., :, None] * ray[..., None, :]) / 4
        product = local[:, 0]
        for q in range(1, r):
            product = _kron(product, local[:, q])
        products.append(product)
    order = [0]
    for offset in (1, 1 + 2 * r):
        order.extend(range(offset, offset + 2 * r, 2))
        order.extend(range(offset + 1, offset + 2 * r, 2))
    return (
        (products[0] - products[1])
        .reshape(batch, *([2] * (4 * r)))
        .permute(order)
        .reshape(batch, 4**r, 4**r)
    )


def _basis(r, device, full=False):
    identity = torch.eye(2 ** (r - 2), dtype=torch.float64, device=device)
    x = torch.eye(2, dtype=torch.float64, device=device).flip([1])
    word = torch.kron(identity, torch.kron(x, x))
    if full:
        word = x
        for _ in range(r - 1):
            word = torch.kron(word, x)
    return torch.linalg.eigh(word)[1]


def _score(delta, basis):
    dim = basis.shape[-1]
    branches = basis.split(dim // 2, dim=-1)
    identity = torch.eye(dim, dtype=basis.dtype, device=basis.device)
    score = 0.5
    for branch in branches:
        v = _kron(branch.contiguous(), identity.expand(branch.shape[0], -1, -1))
        score = score + torch.linalg.eigvalsh(v.mH @ delta @ v).abs().sum(-1) / 4
    return score


def _map(points, r, device):
    delta = _delta([[1.0] * (r - 2) + list(st) for st in points], device)
    joint = 0.5 + torch.linalg.eigvalsh(delta).abs().sum(-1) / 4
    achieved = _score(delta, _basis(r, device)[None])
    all_sites = _score(delta, _basis(r, device, full=True)[None])
    if (torch.maximum(achieved, all_sites) > joint + 1e-11).any():
        raise ValueError("Attained score above Helstrom")
    return [
        dict(s=s, t=t, joint=p, achieved=q, pair_parity_loss=p-q,
             full_parity=f, full_parity_loss=p-f, best_parity=max(q, f),
             best_parity_loss_upper=p-max(q, f), qubits_kept=r-1)
        for (s, t), p, q, f in zip(points, joint.tolist(), achieved.tolist(), all_sites.tolist())
    ]


def run(job, device, seed):
    if job["kind"] == "certificate":
        from experiments.nc32_qip_fablab.verify_memory_gap import main
        return main()
    if job["kind"] == "control":
        mid, weak, strong = _map([(0.5, 0.0), (5 / 13, 5 / 13), (0.5, 2**-0.5)], 3, device)
        values = [
            mid["joint"],
            weak["pair_parity_loss"],
            strong["joint"],
            strong["achieved"],
            strong["full_parity"],
        ]
        expected = [41 / 64, 0.0, 0.6577255392486459, 0.6544787296944128, 0.6576902227202394]
        if max(abs(x - y) for x, y in zip(values, expected)) > 1e-11:
            raise ValueError(f"Memory controls failed: {values}")
        return dict(
            weak_joint=weak["joint"],
            weak_achieved=weak["achieved"],
            strong_joint=strong["joint"],
            strong_achieved=strong["achieved"],
            strong_full_parity=strong["full_parity"],
        )
    if job["kind"] == "map":
        points = [(i / (job["size"] + 1), j / (job["size"] + 1)) for i, j in job["points"]]
        rows = _map(points, job["r"], device)
        for row in rows:
            s, t = row["s"], row["t"]
            if s * s + t * t + 3 * s * t / math.sqrt(2) < 1 and abs(row["pair_parity_loss"]) > 1e-11:
                raise ValueError("Failure within proved compression region")
        return {"rows": rows}
    # Seeded complex unitary perturbations of two complementary projectors.
    # Independent starts, retaining the best feasible score per start.
    gen = torch.Generator(device=device).manual_seed(seed)
    delta = _delta([[1.0, 0.5, 2**-0.5]], device).to(torch.complex128)
    joint = (0.5 + torch.linalg.eigvalsh(delta).abs().sum() / 4).item()
    pair_basis = _basis(3, device).to(delta.dtype)
    full_basis = _basis(3, device, full=True).to(delta.dtype)
    initial = torch.randn((job["starts"], 8, 8), dtype=delta.dtype, device=device, generator=gen)
    # Two exact anchors; remaining projectors start near each anchor or broadly
    # across the Grassmannian. Rotations within a branch alone do not change G.
    initial[2::3] = pair_basis + 0.12 * initial[2::3]
    initial[3::3] = full_basis + 0.12 * initial[3::3]
    current = torch.linalg.qr(initial)[0]
    current[0] = pair_basis
    current[1] = full_basis
    scores = _score(delta, current)
    starts = scores.tolist()
    for k in range(job["rounds"]):
        scale = 0.14 * (0.015 / 0.14) ** (k / max(1, job["rounds"] - 1))
        noise = torch.randn(current.shape, dtype=current.dtype, device=device, generator=gen)
        trial = torch.linalg.qr(current + scale * noise)[0]
        candidate = _score(delta, trial)
        accept = candidate > scores
        current = torch.where(accept[:, None, None], trial, current)
        scores = torch.maximum(scores, candidate)
    best = current[scores.argmax()]
    if (best.mH @ best - torch.eye(8, device=device)).abs().max() > 1e-11:
        raise ValueError("Nonunitary candidate")
    if not (0.6576902227202394 - 1e-11 <= scores.max().item() <= joint + 1e-11):
        raise ValueError("Invalid search score")
    return dict(
        joint=joint,
        initial_scores=starts,
        scores=scores.tolist(),
        best=scores.max().item(),
        basis_real=best.real.tolist(),
        basis_imag=best.imag.tolist(),
    )
