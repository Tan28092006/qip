"""QIP v2.4.28: fixed receiver noise and finite-shot operating probabilities."""

from math import comb, cos, exp, isfinite, pi, sin, sqrt

import numpy as np
from scipy.stats import binom, norm

# The level-seven certificate concerns only Table 1's middle-row ensemble.
CLASSICAL_UPPER = 313431 / 500000
ALPHA = float(norm.sf(5))
IDEAL = dict(branch_flip=0., target_flip=0., depolarize=0., wait_over_t1=0.,
             t2_over_t1=.8, storage_z="z", n_pairs=50_000)
NOISY = dict(branch_flip=.01, target_flip=.005, depolarize=.01, wait_over_t1=.02)


def jobs(profile):
    if profile not in ("pilot", "full"):
        raise ValueError(f"unknown profile: {profile}")

    def middle(name, **params):
        return {"name": f"noise-{name}", "kind": "middle-row", **IDEAL, **params}

    def ring(name, copies, phase=.75):
        return dict(name=f"noise-z-{name}", kind="z-count", copies_per_input=copies,
                    phi_over_pi=phase)

    result = [
        middle("control"),
        middle("branch-2pct", branch_flip=.02), middle("target-2pct", target_flip=.02),
        middle("wait-z-008", wait_over_t1=.08),
        middle("wait-a0-008", wait_over_t1=.08, storage_z="a0"),
        middle("depol-10pct", depolarize=.1),
        middle("budget-noisy-50000", **NOISY),
        ring("2", 2), ring("8", 8),
        dict(name="noise-three-copies", kind="three-copies", shot_seed=20261203),
    ]
    if profile == "full":
        result += [
            middle("branch-random", branch_flip=.5), middle("target-random", target_flip=.5),
            middle("target-3pct", target_flip=.03), middle("depol-9pct", depolarize=.09),
            middle("depol-reset", depolarize=1.), middle("wait-z-009", wait_over_t1=.09),
            middle("wait-a0-009", wait_over_t1=.09, storage_z="a0"),
            ring("1", 1), ring("4", 4), ring("16", 16), ring("equal-law", 8, 0.),
            ring("opposite-parity", 2, .25),
        ]
        for n in (10_000, 100_000):
            result += [middle(f"budget-ideal-{n}", n_pairs=n),
                       middle(f"budget-noisy-{n}", n_pairs=n, **NOISY)]
    return result


def _timing_table(job, same_draw):
    """Rows = true +/−; columns = recorded (x1,x0) in ++,+−,−+,−− order."""
    branch_visibility = (1 - 2 * job["branch_flip"])**2
    target_visibility = (1 - 2 * job["target_flip"])**2
    longitudinal = exp(-job["wait_over_t1"])
    transverse = exp(-job["wait_over_t1"] / job["t2_over_t1"])
    # a0,b0 are transverse to native Z. Optionally rotate a0 to lab Z for storage.
    decay_a = longitudinal if job["storage_z"] == "a0" else transverse
    gain_a = (1 - job["depolarize"]) * decay_a
    gain_b = (1 - job["depolarize"]) * transverse
    table = []
    for positive, neighbor_mean in ((True, 3/8), (False, 1/8)):
        p_even = (1 + branch_visibility * neighbor_mean * same_draw) / 2
        # The recorded parity chooses BOTH target axes. A T1 shift multiplies
        # the fresh target's zero first moment and drops out of its parity.
        target_a = target_visibility * gain_a * same_draw / 2 if positive else 0.
        target_b = 0. if positive else target_visibility * gain_b * same_draw / 2
        table.append([p_even*(1 + target_a)/2, p_even*(1 - target_a)/2,
                      (1 - p_even)*(1 + target_b)/2, (1 - p_even)*(1 - target_b)/2])
    return np.array(table)


def _timing_success(table):
    return float((table[0, 0] + table[0, 3] + table[1, 1] + table[1, 2])/2)


def _classical_protocol(job):
    """First measure X0,Y1; on copy two measure Z1 then -(Y+r*s*X)/sqrt(1+s²)."""
    s = 1/8
    branch_visibility = (1 - 2*job["branch_flip"])**2
    target_visibility = (1 - 2*job["target_flip"])**2
    # E[XY|+] = -1/4, E[XY|-] = 1/4; E[XX] = 1/4; E[r|+/-] = -/+s.
    contrast = target_visibility*(1 + branch_visibility*s*s)/(2*sqrt(1 + s*s))
    return .5 + contrast/4


def _middle_row(job):
    for key in ("branch_flip", "target_flip", "depolarize"):
        if not 0 <= job[key] <= 1:
            raise ValueError(f"{key} must be a probability")
    if not isfinite(job["wait_over_t1"]) or job["wait_over_t1"] < 0:
        raise ValueError("wait_over_t1 must be finite and nonnegative")
    if not 0 < job["t2_over_t1"] <= 2 or job["storage_z"] not in ("z", "a0"):
        raise ValueError("require 0 < T2 <= 2*T1 and storage_z in {z, a0}")
    n = job["n_pairs"]
    if type(n) is not int or n < 1:
        raise ValueError("n_pairs must be a positive integer")

    table = _timing_table(job, same_draw=True)
    success = _timing_success(table)
    independent = _timing_success(_timing_table(job, same_draw=False))
    ideal = _timing_success(_timing_table(IDEAL, same_draw=True))
    critical = int(binom.isf(ALPHA, n, CLASSICAL_UPPER)) + 1
    size = float(binom.sf(critical-1, n, CLASSICAL_UPPER))
    power = float(binom.sf(critical-1, n, success))
    assert size <= ALPHA < binom.sf(critical-2, n, CLASSICAL_UPPER)
    assert np.allclose(table.sum(axis=1), 1, atol=1e-14, rtol=0) and np.all(table >= 0)
    assert ideal == 41/64 and independent == .5
    if all(job[key] == value for key, value in IDEAL.items()):
        assert critical == 31884 and abs(power - .91569980937) < 1e-10
    h = sqrt(3)
    return dict(
        kind=job["kind"], backend="analytic-cpu", success=success, ideal=ideal,
        best_decoder_same_reports=float(table.max(axis=0).sum()/2),
        independent=independent, joint_given_class=table.tolist(),
        classical_protocol=_classical_protocol(job),
        basis_family_ideal=.5 + sqrt(65 + (2+h)**2/(57-4*h))/64,
        classical_upper=CLASSICAL_UPPER, gap_to_upper=success-CLASSICAL_UPPER,
        n_pairs=n, n_copies=2*n, critical=critical, alpha=ALPHA, size_at_bound=size,
        power=power, power_underflow=(power == 0 and critical <= n),
    )


def _z_count(job):
    m = job["copies_per_input"]
    if type(m) is not int or not 1 <= m <= 16:
        raise ValueError("copies_per_input must be an integer from 1 to 16")
    if not isfinite(job["phi_over_pi"]):
        raise ValueError("phi_over_pi must be finite")
    phi = pi*job["phi_over_pi"]
    nodes = np.arange(m+1)*2*pi/(m+1)
    g = np.sin(nodes)[:, None, None] * np.cos(nodes)[None, :, None] * np.cos(nodes)[None, None, :]
    count, redrawn = [], []
    for label in (1, -1):
        amplitude = (sin(phi) + label*cos(phi))/sqrt(2)
        p = np.clip((1 + amplitude*g)/2, 0, 1)
        # A degree-m polynomial per uniform angle integrates exactly on m+1 nodes.
        count.append([comb(m, k) * np.mean(p**k * (1-p)**(m-k)) for k in range(m+1)])
        redrawn.append(binom.pmf(np.arange(m+1), m, p.mean()))
    assert np.allclose(np.sum(count, axis=1), 1, atol=1e-13, rtol=0)
    contrast = abs(sin(2*phi))
    # In the positive eigenaxis of m'm'^T-mm^T the two projections of a
    # uniform local circle have amplitudes sqrt((1 +/- sin(theta))/2).
    # At coincident planes take the continuous limit of this axis choice.
    amplitudes = (sqrt((1 + contrast)/2), sqrt((1 - contrast)/2))
    a_counts = []
    for amplitude in amplitudes:
        p_axis = (1 + amplitude*np.cos(nodes))/2
        a_counts.append([comb(m,k)*np.mean(p_axis**k*(1-p_axis)**(m-k)) for k in range(m+1)])
    return dict(
        kind=job["kind"], backend="quadrature-cpu", copies_per_input=m,
        phi_over_pi=job["phi_over_pi"], nodes_per_angle=m+1,
        count_given_class=np.array(count).tolist(), success=float(np.max(count, axis=0).sum()/2),
        a_count_success=float(np.max(a_counts, axis=0).sum()/2),
        independent=.5 + float(np.abs(redrawn[0] - redrawn[1]).sum())/4,
        z_two_copy=.5 + contrast/32, optimal_two_copy=.5 + contrast/8,
        # Conditional success of the same two-shot parity rule at g=0 and g=1.
        fixed_angle_pair_success=[.5, .5 + contrast/4],
    )


def run(job, device, seed):
    """Both device selectors use the same small host-side deterministic calculation."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unknown device: {device}")
    if job["kind"] == "middle-row":
        return _middle_row(job)
    if job["kind"] == "z-count":
        return _z_count(job)
    if job["kind"] == "three-copies":
        from experiments.nc32_qip_fablab.verify_three_copies import evaluate
        return evaluate(job["shot_seed"])
    raise ValueError(f"unknown noise job kind: {job['kind']}")
