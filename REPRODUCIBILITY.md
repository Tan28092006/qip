# What the CPU replay checks

The reference environment is Python 3.13.0, NumPy 2.3.1, SciPy 1.16.3, SymPy 1.14.0, mpmath 1.3.0, PyTorch 2.11.0 on a CPU, and pytest 8.3.5. Install `requirements-reproduce.txt` in a virtual environment, then run `python reproduce.py` from this checkout.

The runner limits subprocesses to two CPU threads. After installing dependencies, it makes no network requests. It uses a disposable extraction directory and writes `reproduction-report.json`. A missing file, altered input, failed check, missing point, or nonzero subprocess exit prevents the final `all_ok: true`.

## Claim-to-check map

Page numbers refer to the 28-page technical manuscript with the title above.

| Manuscript location | Numbers or claim checked | Replay |
|---|---|---|
| Table 1, page 6 | All four score columns in all three rows, including `0.529157` and `0.524887` | `reproduction/verify_missing.py`, literal 27-node output-state quadrature |
| Section 2, page 5 | Non-Clifford control `0.623181` and the placement scan | `reproduction/verify_original.py`, recorded source in `source/original/` |
| Section 3, page 8 | Fixed-receiver cutoff, power and pair counts | `fablab-v2.4.40/verify_fablab_sample_sizes.py` |
| Section 3 and Table 5 | Optimized pair counts `49,487` and `106,566` | `reproduction/verify_missing.py`, every integer sample size from 1 to 400,000 |
| Section 3 and Appendix B | Classical lower endpoint and basis-family optimum | `c_q1a_basis.py`, `test_qip_classical_basis.py` |
| Appendix B | Level-seven and level-thirteen classical upper certificates | `c_q1a_extension.py 7 --load level7.npz`, `fablab-v2.4.40/verify_dps.py` |
| Section 3 and Appendix C | Rank witnesses and certified two-qubit loss | `c_q1b_exact.py witness`, `frontier-v2.4.41/verify_memory_gap.py` |
| Section 5 | Saved two-qubit instrument score `0.657708882` | `fablab-v2.4.40/verify_fablab_witness.py` |
| Section 3, page 9 | Weak/strong parity witnesses | `reproduction/verify_original.py` |
| Section 4, page 10 | Sixteen-copy count scores `0.622938`, `0.822322`, Helstrom `0.878208` | `reproduction/verify_original.py`, `frontier-v2.4.41/verify_sixteen_copies.py` |
| Appendix D, page 17 | Moment examples and original 4,096-triple experiment | `reproduction/verify_original.py`, source `verify_three_copies.py` |
| Appendix D, page 17 | Later 32,768-triple design, counts `17,155` and `16,389` | `reproduction/verify_original.py` reruns the saved design and compares every shot row |
| Table 3, page 18 | 3,240 and 528 original parity-grid points | `reproduction/verify_original.py` |
| Appendix E, page 18 | Complete three-site search, 1,657 saved instruments | `fablab-v2.4.40/verify_row2_grid.py` |
| Table 4, page 19 | All 56 selected instruments, scores and completeness | `frontier-v2.4.41/verify_protocols.py --hard-points-only`, campaign/source checks |
| Table 5, page 19 | All 1,080 noisy receivers and 364/610 settings above the classical ceiling | `frontier-v2.4.41/verify_protocols.py`, campaign/source checks |
| Table 6, supplementary analysis | All six kernel values, seeded statevector/finite-shot means and standard errors | `reproduction/verify_original.py` regenerates 512 circuit seeds per configuration |
| Supplementary analysis | Six-site depth-two/depth-four transfer controls and omitted-edge counterexample | `reproduction/verify_original.py`, recorded independent computational-basis reference |

Exact rational identities in the proofs are mathematical derivations, not stochastic data. A successful numerical replay does not replace the proofs. Small floating-point residuals can differ across BLAS versions and devices. The runner compares physical results within the stated tolerances rather than requiring the original GPU's last bits.

## Historical baseline: do not mix releases

The unchanged `frontier-v2.4.41/simulation-results.zip` contains the original run. Its middle-row statistical calculations used the older level-seven ceiling `0.626862`, cutoff `31,884`, and ideal power approximately `0.9157`. Those are historical values, not the current manuscript's binomial design.

The current design uses the level-thirteen ceiling rounded up to `0.626305`, cutoff `31,856`, ideal power `0.9492`, and fixed-receiver noisy power `0.01608`. The one-command replay explicitly runs the updated checks. It does not treat the archived old cutoff or power as current results. The older matrix certificate and numerical records remain available unchanged.

## Search regeneration versus verification of saved protocols

`reproduce.py` rebuilds states and scores for every saved protocol. It regenerates the seeded kernel experiments and both three-copy shot experiments. It does not repeat the multi-hour A100 optimization of instruments or regenerate every SDP proposal.

The exact source packages for those searches are public:

- `source/qip-v2436-fablab-luna.zip` contains the original frontier campaign.
- `source/qip-hard-code-v2441.zip` contains the resumed 56-point campaign.
- `source/qip-noise-code-v2441.zip` contains the 1,080-point noise sweep.
- `source/original/` contains the earlier simulation sources, checked byte-for-byte against their manifest.
- `source/recovered-hard-origin.zip` provides the original fifteen instruments for the recovery comparison.

Each source ZIP preserves the experiment directory layout. Extract into a separate directory. On an allocated A100 with PyTorch 2.5.1+cu121, NumPy 2.4.6 and SciPy 1.17.1, set `PYTHONPATH=src` and use the supplied launcher. The noise sweep was:

```sh
QIP_SEED=42 QIP_HOURS=9 QIP_ROW_HOURS=9 bash experiments/nc32_qip_frontier/run_fablab.sh /absolute/new-results full noise noise
```

For the resumed hard-point search, extract `source/qip-hard-code-v2441.zip` into a new directory and extract `source/recovered-hard-origin.zip` into `origin-recovered` inside it. From that new source directory:

```sh
python -c "import json,os; from pathlib import Path; p=Path('origin-recovered'); t=json.loads((p/'origin-metadata.json').read_text())['status_mtime']; os.utime(p/'status.json',(t,t))"
python experiments/nc32_qip_frontier/recover_hard_points.py origin-recovered resumed-results
QIP_SEED=42 QIP_HOURS=36 QIP_ROW_HOURS=9 bash experiments/nc32_qip_frontier/run_fablab.sh "$PWD/resumed-results" full hard_points hard_points
```

The restored timestamp is part of the original failure-budget check, not a modification of its payload. The recovery script requires the recorded software environment and an A100, verifies all copied checkpoints, and restores the remaining row budget.

Campaign identities and complete numerical options are in each result archive's `campaign.json`. Changing the runtime or restarting an optimizer can change the winning protocol; the CPU score replay checks the actual published protocols.
