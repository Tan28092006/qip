"""Numerical rank of the first-copy effect constraints, QIP v2.4.28 Appendix F.

The columns are physical Hermitian Pauli words on A. Only their matrix
elements between strict sign spaces of Delta are needed. Working on the
triplets reduces each word from a two-copy matrix of order 4**r to 3**r.
Rank at a floating-point tolerance is not an exact rank certificate or a
quantitative bound on the loss of a memory-limited protocol.
"""
import math
from itertools import combinations_with_replacement, product

import torch

SIGN_TOL = 1e-12  # on Delta itself, not 4**r Delta
RANK_TOL = 1e-10  # absolute, for unnormalized Hermitian Pauli-word columns


def jobs(profile):
    if profile not in ("pilot", "full"):
        raise ValueError("profile must be pilot or full")
    result = []
    boundary = 1 / math.sqrt(2 + 3 / math.sqrt(2))
    for r in ((3,) if profile == "pilot" else (3, 4)):
        cases = [("weak", (5 / 13, 5 / 13)), ("strong", (.5, 2**-.5))]
        if profile == "full":
            # Symmetric triangle of interior sines, plus a normal cut across Prop. 3.
            for i, j in combinations_with_replacement(range(1, 7), 2):
                cases.append((f"grid-{i}-{j}", (i / 7, j / 7)))
            for k, direction in enumerate((-1, 0, 1)):
                cases.append((f"boundary-{k}", (boundary + direction * 1e-4,) * 2))
            for label, offset in (("below", -1e-12), ("above", 1e-12)):
                cases.append((f"close-{label}", (boundary + offset,) * 2))
            mixed = tuple(i / (r + 1) for i in range(1, r + 1))
            cases.extend([("perpendicular", (1., 1.)), ("one-oblique", (1., .5)),
                          ("all-oblique", (.5,) * r), ("mixed", mixed)])
        for label, tail in cases:
            result.append({"name": f"memory-rank-r{r}-{label}", "kind": "rank",
                           "sines": [1.] * (r - len(tail)) + list(tail)})
    return result


def _triplet_delta(sines, device):
    products = []
    for sign in (1, -1):
        moment = torch.ones((1, 1), dtype=torch.float64, device=device)
        for sine in sines:
            cosine = math.sqrt((1 - sine) * (1 + sine))
            local = torch.tensor([[3 - sign * sine, cosine, 0],
                                  [cosine, 3 + sign * sine, 0], [0, 0, 2]],
                                 dtype=torch.float64, device=device)
            moment = torch.kron(moment, local / 8)
        products.append(moment)
    return products[0] - products[1]


def _physical_words(r, device):
    identity = torch.eye(3, dtype=torch.float64, device=device)
    # N_u v = u cross v. We restore the signs of i**weight before the real SVD.
    axes = torch.linalg.cross(identity[:, None, :], identity[None, :, :], dim=-1).mT
    local = torch.cat((identity[None], axes))
    words = local
    for _ in range(1, r):
        dim = words.shape[-1] * 3
        words = torch.einsum("pij,qkl->pqikjl", words, local).reshape(-1, dim, dim)
    return words


def _constraint_svd(cross, odd, cutoffs, *, directions):
    shapes, spectra, null, nearby = [], [], [], []
    for mask in (~odd, odd):
        block = cross[mask].T.contiguous()
        shapes.append(list(block.shape))
        driver = "gesvd" if block.is_cuda else None
        if directions:
            _, values, vh = torch.linalg.svd(block, full_matrices=block.shape[0] < block.shape[1],
                                             driver=driver)
            rank = int((values > RANK_TOL).sum())
            # Embed even/odd directions back into one ordered physical Pauli basis.
            for i in range(max(0, rank-1), vh.shape[0]):
                coefficients = torch.zeros_like(cross[:, 0])
                coefficients[mask] = vh[i]
                if i >= rank:
                    null.append(coefficients.tolist())
                else:
                    nearby.append(dict(singular_value=values[i].item(), coefficients=coefficients.tolist()))
        else:
            values = torch.linalg.svdvals(block, driver=driver)
        spectra.append(values)
    sv = torch.cat(spectra).sort(descending=True).values
    return [int((sv > tol).sum()) for tol in cutoffs], sv, shapes, null, nearby


def run(job, device, seed):
    """One deterministic spectrum; the campaign records the unit seed, time and device."""
    sines = job["sines"]
    r = len(sines)
    if r not in (3, 4) or not all(0 < x <= 1 for x in sines):
        raise ValueError("expected 3 or 4 changed sites with sines in (0,1]")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    eig, vectors = torch.linalg.eigh(_triplet_delta(sines, device))
    neg, pos = vectors[:, eig < -SIGN_TOL], vectors[:, eig > SIGN_TOL]
    if not neg.shape[1] or not pos.shape[1]:
        raise ValueError("Cannot resolve both strict sign spaces at the FP64 sign tolerance")
    names = ["".join(w) for w in product("Iabn", repeat=r)]
    weight = torch.tensor([r-w.count("I") for w in names], device=device)
    odd = weight % 2 == 1
    words = _physical_words(r, device) * (1 - 2*((weight//2) % 2))[:, None, None]
    cross = (neg.T @ words @ pos).flatten(1)
    cutoffs = [RANK_TOL/100, RANK_TOL, RANK_TOL*100]
    ranks, sv, shapes, null, nearby = _constraint_svd(cross, odd, cutoffs, directions=True)
    sign_tolerances = [1e-15, SIGN_TOL/10, SIGN_TOL, SIGN_TOL*10]
    sign_counts = [[int((eig < -tol).sum()), int((eig > tol).sum())]
                   for tol in sign_tolerances]
    by_counts = {(neg.shape[1], pos.shape[1]): ranks}
    for tol, counts in zip(sign_tolerances, sign_counts):
        key = tuple(counts)
        if key not in by_counts:
            alternative = (vectors[:, eig < -tol].T @ words @ vectors[:, eig > tol]).flatten(1)
            by_counts[key] = (_constraint_svd(alternative, odd, cutoffs, directions=False)[0]
                              if all(counts) else [0]*len(cutoffs))
    ranks_by_sign_cut = [by_counts[tuple(key)] for key in sign_counts]
    dimension = 4**r - ranks[1]
    stable = len(by_counts) == 1 and len(set(ranks)) == 1
    label = "numerically scalar only" if dimension == 1 else "numerical non-scalar directions"
    residuals = torch.linalg.vector_norm(cross, dim=1)
    if residuals[0] > SIGN_TOL:
        raise ArithmeticError("Identity couples opposite sign spaces")
    strict = eig.abs() > SIGN_TOL
    discarded = eig[~strict].abs()
    oblique = [x for x in sines if x < 1.]
    weak_margin = None
    if len(oblique) == 2:
        s, t = oblique
        weak_margin = 1 - (s*s + t*t + 3*s*t/math.sqrt(2))

    return dict(r=r, sines=sines, device=device, seed=seed, dtype="float64", shots=0,
                joint=.5 + eig.abs().sum().item() / 4,
                first_copy_dimension=2**r, triplet_dimension=3**r,
                word_batch_shape=list(words.shape), word_tensor_bytes=words.numel()*8,
                constraint_block_shapes=shapes, constraint_rank=ranks[1],
                admissible_dimension=dimension, classification=label if stable else "threshold-sensitive",
                 tolerance_stable=stable, rank_tolerances=cutoffs,
                 ranks=ranks, singular_values=sv.tolist(),
                 sign_tolerances=sign_tolerances, sign_counts=sign_counts,
                 ranks_by_sign_cut=ranks_by_sign_cut, pauli_column_order=names,
                 null_directions=null, smallest_resolved_directions=nearby,
                smallest_strict_abs_eigenvalue=eig[strict].abs().min().item(),
                largest_discarded_abs_eigenvalue=discarded.max().item() if discarded.numel() else 0.,
                residual_I=residuals[0].item(),
                residual_pair_aa=residuals[names.index("I"*(r-2) + "aa")].item(),
                residual_pair_bb=residuals[names.index("I"*(r-2) + "bb")].item(),
                weak_condition_margin=weak_margin,
                claim="Numerical linear-constraint rank; no certified memory dimension or loss bound.")
