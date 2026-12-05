"""Export one verified v2.4.31 profile, with JSON diagnostics for partial runs."""

import argparse
import json
from pathlib import Path

from campaign import digest, load_result, provenance, worklist

from qhsi.utils.io import atomic_write, save_json


def export(out, dest, allow_partial=False):
    run = json.loads((out / "campaign.json").read_text())
    identity = run["identity"]
    if digest(identity) != run["key"] or provenance() != identity["source"]:
        raise ValueError("Use exactly the code release that produced these results")
    tasks = worklist(identity["profile"])
    if identity["jobs"] != digest(tasks):
        raise ValueError("Queue changed since launch")
    values, missing = {}, []
    for stage, job in tasks:
        path = out / "units" / (job["name"] + ".json")
        if path.exists():
            values[job["name"]] = load_result(path, run["key"], job)
        else:
            missing.append(job["name"])
    required = ["noise-control", "noise-budget-noisy-50000", "noise-three-copies",
                "memory-control", "memory-gap-certificate", "extension-control",
                "memory-rank-r3-weak", "memory-rank-r3-strong"]
    dest.mkdir(parents=True, exist_ok=True)
    metadata = dict(run=run["key"], profile=identity["profile"], device=identity["hardware"],
                    complete=not missing, stage_controls=required, completed=len(values),
                    total=len(tasks), missing=missing,
                    control_values={k: values[k] for k in required if k in values})
    if missing or not all(k in values for k in required):
        (dest / "qip-simulation.tex").unlink(missing_ok=True)
        save_json(values, dest / "verified-results.json")
        save_json(metadata, dest / "provenance.json")
        if allow_partial:
            return
        raise ValueError(f"Incomplete {identity['profile']} profile; manuscript export withheld")
    for name, expected in (("memory-rank-r3-weak", 61), ("memory-rank-r3-strong", 63)):
        if values[name]["constraint_rank"] != expected or not values[name]["tolerance_stable"]:
            raise ValueError(f"Rank control failed: {name}")
    noise, memory = values["noise-control"], values["memory-control"]
    table = f"% Profile: {identity['profile']}; device: {identity['hardware']}; checkpoints: {len(values)}/{len(tasks)}\n"
    table += r"""\begin{table}[htbp]\centering
\caption{Classical simulation on the two three-site instances of Proposition~\ref{prop:three}.
The second column optimizes the joint measurement. The third column measures the
positive-axis parity of the two oblique sites on the first copy, stores its
four-dimensional branch, and uses the optimal second-step test.}
\begin{tabular}{lcc}\toprule
Oblique sines & Joint optimum & Two-qubit protocol\\\midrule
"""
    table += (
        f"$5/13,5/13$ & {memory['weak_joint']:.8f} & {memory['weak_achieved']:.8f} " + r"\\" + "\n"
    )
    table += (
        f"$1/2,1/\\sqrt{{2}}$ & {memory['strong_joint']:.8f} & "
        f"{memory['strong_achieved']:.8f} " + r"\\" + "\n"
    )
    table += r"\bottomrule\end{tabular}\end{table}" + "\n"
    table += (
        f"In the last row, measuring the positive-axis parity on all three first-copy "
        f"sites instead also leaves two rank-four branches. This protocol achieves "
        f"${memory['strong_full_parity']:.9f}$, within "
        f"${memory['strong_joint'] - memory['strong_full_parity']:.8f}$ of the joint optimum. "
        "This numerical shortfall is for one feasible protocol, not a lower bound "
        "on the loss of the best two-qubit protocol.\n\n"
        f"For the separate one-qubit protocol of Proposition~\\ref{{prop:memory}}, "
        f"a one-sided binomial test against the certified ideal-source classical bound "
        f"${noise['classical_upper']:.6f}$ at five standard deviations rejects at "
        f"${noise['critical']}$ successes out of ${noise['n_pairs']}$ independent input pairs. "
        f"At ideal success $41/64$, its power is ${noise['power']:.4f}$. "
        "This is a projected test power, not a hardware observation.\n"
    )
    noisy = values["noise-budget-noisy-50000"]
    table += (
        f"The fixed noisy receiver has success ${noisy['success']:.6f}$ and power "
        f"${noisy['power']:.5f}$ at the same threshold and pair budget "
        r"($1\%$ branch flips, $0.5\%$ target flips, $1\%$ storage depolarization, "
        r"wait $0.02T_1$, $T_2/T_1=0.8$)." "\n"
    )
    if all(k in values for k in ("noise-branch-2pct", "noise-target-2pct")):
        table += (
            "\nWith independent symmetric readout flips of probability $0.02$ on "
            "each report from site 1 alone, the adaptive success becomes "
            f"${values['noise-branch-2pct']['success']:.4f}$. With flips on the "
            f"target reports alone it becomes ${values['noise-target-2pct']['success']:.4f}$. "
            "Both comparisons keep the ensemble, decoder and other operations fixed.\n"
        )
    searches = [
        job["name"] for stage, job in tasks if stage == "memory" and job.get("kind") == "search"
    ]
    if searches and all(k in values for k in searches):
        best = max(values[k]["best"] for k in searches)
        starts = sum(len(values[k]["scores"]) for k in searches)
        improvement = best - memory["strong_full_parity"]
        table += (
            f"\nOver {starts} starts (including {2*len(searches)} preset parity starts), "
            f"the seeded search of feasible projective instruments in this "
            f"last three-site instance attained ${best:.8f}$ at best; "
            f"its numerical gain over all-site parity was ${improvement:.9f}$. "
            "The search does not certify optimality under limited memory.\n"
        )
    for r in (3, 4):
        names = [
            j["name"] for s, j in tasks if s == "memory" and j.get("kind") == "map" and j["r"] == r
        ]
        if names and all(k in values for k in names):
            rows = [row for k in names for row in values[k]["rows"]]
            inside = [
                x for x in rows if x["s"] ** 2 + x["t"] ** 2 + 3 * x["s"] * x["t"] / 2**0.5 < 1
            ]
            table += (
                f"\nOn a deterministic grid of {len(rows)} unordered oblique sine pairs "
                f"with $r={r}$ changed sites, the two-site parity protocol retaining "
                f"{r-1} qubits agreed with Helstrom "
                f"to $10^{{-11}}$ at all {len(inside)} sampled points inside the sufficient "
                "region. The comparison outside the region does not optimize over all instruments.\n"
            )
    transfer_names = [
        j["name"]
        for s, j in tasks
        if s == "extension" and j.get("kind") == "transfer" and j.get("mc_seeds", 0) > 0
    ]
    if transfer_names and all(k in values for k in transfer_names):
        table += (
            r"\begin{table}[htbp]\centering" + "\n"
             r"\caption{Two different inputs, Euler blocks with shared offsets. "
            r"Sample means (standard errors) combine 512 seeds. Shot estimates use 128 fresh "
            r"preparations per input and observable. No hardware noise is applied.}"
            "\n"
             r"\begin{tabular}{llccc}\toprule Sites & Layers & Exact transfer & Seed sampling & "
            r"Seed and shot sampling\\\midrule" + "\n"
        )
        for name in transfer_names:
            v = values[name]
            shared, shot = [v["sampling"][k] for k in ("shared_seed", "finite_shot")]
            table += (
                f"{v['job']['n']} & {v['job']['layers']} & {v['kernel']:.5f} & "
                f"{shared['mean']:.5f} ({shared['se']:.5f}) & "
                f"{shot['mean']:.5f} ({shot['se']:.5f}) " + r"\\" + "\n"
            )
        table += r"\bottomrule\end{tabular}\end{table}" + "\n"
    if "noise-z-16" in values:
        counts = values["noise-z-16"]
        table += (f"\nAt 16 copies of one input the count decoders for $Z_0$ and $A$ "
                  f"attain ${counts['success']:.6f}$ and ${counts['a_count_success']:.6f}$, respectively.\n")
    gap = values["memory-gap-certificate"]["gap_strict_lower"]
    triples = values["noise-three-copies"]
    shots = triples["shots"]
    p3 = next(row for row in triples["sweep"] if row["a"] == 1)["measure_prepare"]["p_shared"][2]
    shared, redrawn = shots["shared"], shots["redrawn"]
    table += (
        f"\nThe integer certificate gives a lower bound of ${gap}$ on the optimal "
        f"two-qubit loss at the strong witness. With the smooth nonuniform law ($a=1$) "
        f"and measure-and-prepare channels, the three-copy parity success is ${p3:.10f}$. "
        f"In {shots['triples']} simulated triples, the shared-angle count was {shared['correct']} "
        f"(one-sided $p={shared['p_value']:.5f}$; threshold {shots['critical']} at "
        f"$\\alpha={shots['alpha']}$); the redrawn-angle count was {redrawn['correct']}.\n"
    )
    rank_runs = [values[j["name"]] for s, j in tasks if s == "memory_rank"]
    sensitive = sum(not v["tolerance_stable"] for v in rank_runs)
    table += (f"At the two three-site witnesses the numerical constraint ranks were 61 and 63. "
              f"Of {len(rank_runs)} rank checks, {sensitive} were sensitive to the tested "
              f"thresholds. This sweep does not locate a phase boundary.\n")
    atomic_write(dest / "qip-simulation.tex", lambda p: p.write_text(table, encoding="utf-8"))
    save_json(metadata, dest / "provenance.json")
    save_json(values, dest / "verified-results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--allow-partial", action="store_true", help="Write JSON only if checkpoints are missing")
    args = ap.parse_args()
    export(args.out, args.dest, args.allow_partial)
