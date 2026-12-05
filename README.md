# Two-copy discrimination: verification files

These checks accompany *When do two copies suffice to distinguish qubit circle ensembles, and how much memory do they need?*

## Reproduce the complete manuscript

Use Python 3.13 on a CPU. Clone the repository and, for the exact release, check out the commit linked in the PDF. Install the recorded dependencies, then run:

```sh
python -m pip install -r requirements-reproduce.txt
python reproduce.py
```

The final line must report `"all_ok": true`. `reproduction-report.json` records the commands, exit statuses and complete outputs. The runner checks file hashes before computation, requires all 56 selected instruments and all 1,080 noise settings, and regenerates the six kernel experiments from their saved seeds. It needs neither a GPU nor the private research repository.

See [the claim-to-check map and historical-data warning](REPRODUCIBILITY.md). Run without `python -O`, since the exact certificates use assertions.

- [Level-13 certificate, two-qubit instrument, sample-size calculation, and three-site grid](fablab-v2.4.40/).
- [Appendix E four- to six-site results, earlier manuscript simulations, and the follow-up noise sweep](frontier-v2.4.41/).

## Original checks

Clone this repository or extract the manuscript's ZIP attachment. Run the commands below in that directory with Python 3.12 (tested on 3.12.13). No dataset, network service, random seed or quantum hardware is used. The reference logs are for comparison; none is read by a checker. Use Python normally, **without `-O`**, since some exact checks use assertions.

```sh
python -m pip install -r requirements.txt
python c_q1a_basis.py
python c_q1a_extension.py 7 --load level7.npz
python c_q1b_exact.py witness
```

| Check | Expected result |
|---|---|
| Feasible classical measurement | `exact feasible p exceeds` the full threshold `0.6262420370305086838146523773434898447`. The stationary-point output alone is not the certificate. |
| Classical upper bound | `exact PD checks passed; f <= 63431/1000000; p_cl <= 313431/500000 = 0.626862000` |
| Rank | `paper pi/2,pi/6,pi/4: exact dim=1 rank=63 kept=III`. The two comparison cases have ranks 61 and 253. Approximate eigenvalues and residuals may vary. |

`level7.npz` stores the symmetric **integer numerators** of the rounded proposal (common denominator `10^8`), the extension level, and the rounded scalar proposal in millionths. The replay command reconstructs the lifted operator from the circle parameters, adds rational slack and checks all three inequalities. Floating-point Cholesky proposes a congruence; the acceptance test uses integer arithmetic. The lower-bound and rank scripts regenerate their witnesses and check them rather than accepting a logged value.

To check the exact optimum **within the one-parameter basis family**, run `python -m pytest -q test_qip_classical_basis.py` with pytest installed. It evaluates the four characteristic polynomials at nine exact nodes, enough for the degree-eight identities. It does not establish a global optimum over classical measurements.

To regenerate an SDP proposal instead of replaying the supplied one:

```sh
python -m pip install cvxpy==1.9.4 scs==3.3.2
python c_q1a_extension.py 6
python c_q1a_extension.py 7 --save new-level7.npz
```

The reference run used `OPENBLAS_NUM_THREADS=1`. The level-six reference bound is `15679/25000 = 0.627160`. Regenerating a proposal can depend on solver and linear-algebra versions; loading `level7.npz` skips optimization.
