# QIP v2.4.41 numerical results

For all manuscript checks, including the optimized-receiver full binomial scans,
use [`python reproduce.py` from the repository root](../REPRODUCIBILITY.md).
The commands below remain available for individual earlier checks.

## Appendix E: 56 selected points

The search retained one fewer qubit than the site count. CPU replay verified all 56 saved instruments, including the 15 carried over with unchanged payloads and arrays. The table gives the values in Appendix E. All score differences are in units of \(10^{-6}\).

| Sites | Points | Maximum starting shortfall | Largest gain | Maximum shortfall after search |
|---:|---:|---:|---:|---:|
| 4 | 8 | 27.91 | 14.34 | 14.47 |
| 5 | 24 | 19.97 | 11.31 | 10.34 |
| 6 | 24 | 5.86 | 1.16 | 4.98 |

Shortfall means the joint Helstrom score minus the protocol score. The maxima in each column can occur at different points. The numerical scores apply to the saved instruments at the selected points.

## Follow-up: 1,080 noise settings

The fixed receiver exceeded the ideal one-way classical ceiling of `0.626305` at 364 settings. The optimized one-qubit-memory receiver exceeded it at 610 settings. This is a classical simulation of the stated noise model, reported in Section 3 and Table 5 of the updated QIP v2.4.41 manuscript.

At the manuscript's reference setting, site-1 and target readout flips were 1% and 0.5%, respectively. The memory waited \(0.02T_1\), with \(T_2=0.8T_1\) and 1% depolarization.

| Receiver | Success | Pairs for 90% power at 3 sigma | Pairs for 90% power at 5 sigma |
|---|---:|---:|---:|
| Fixed | 0.632493827165 | 111,696 | 240,468 |
| Optimized at the setting | 0.635595979436 | 49,487 | 106,566 |

The sample sizes at this setting are the first to reach 90% power in a scan from 1 to 400,000 pairs using a one-sided binomial test. `reproduction/verify_missing.py` in the repository root checks all four sample sizes. The raw checkpoints report windowed searches around the normal approximation across the grid.

## Replay on a CPU

Run these commands from this directory. The replays used Python 3.13 with assertions enabled. The searches ran separately on an NVIDIA A100 with base seed 42 and synthetic inputs.

```sh
python -m pip install numpy==2.3.1 scipy==1.16.3
tar -xzf qip-hard-v2441-results.tar.gz
tar -xzf qip-noise-v2441-results.tar.gz
OPENBLAS_NUM_THREADS=2 python verify_protocols.py results-hard-v2441 --hard-points-only
OPENBLAS_NUM_THREADS=2 python verify_protocols.py results-noise-v2441
python verify_sample_sizes.py
```

The first replay reports `all_ok: true`, `checked: 56`, and no missing points. The second reports `all_ok: true` and `checked: 1080`. The sample-size checker reproduces the fixed-receiver values.

| Archive | SHA-256 |
|---|---|
| [Four- to six-site run](qip-hard-v2441-results.tar.gz) | `1a82bcdd211c9ab62cdb587a7fa05fcd909fdc048302c55dadd374c89d352426` |
| [Noise sweep](qip-noise-v2441-results.tar.gz) | `a46dcfa90c3a57d39695d864328b4d35ffee63c03d5f81b0d61ac7044dbe6c76` |

The archives contain the original checkpoints, run manifests, and summaries. See the CPU reports for the [56-point search](verify-row3.json) and the [noise sweep](verify-row4.json).

## Earlier results in the manuscript

[Simulation results](simulation-results.zip) is a byte-for-byte copy of the PDF attachment. It holds the earlier full-precision results, including the parity grids, and the separate three-copy CPU simulation with its shot records. The manuscript's level-13 certificate, three-site grid search, two-qubit witness, and fixed-receiver binomial checks are in the [earlier verification release](../fablab-v2.4.40/).

That unchanged archive also preserves statistical results using the older
`0.626862` baseline. Those historical powers and cutoffs are not the current
manuscript values. See the [baseline warning](../REPRODUCIBILITY.md#historical-baseline-do-not-mix-releases).

The standalone [memory-gap checker](verify_memory_gap.py) and [sixteen-copy checker](verify_sixteen_copies.py) are copies of the corresponding scripts from the PDF verification attachment. The latter also needs `mpmath`.
