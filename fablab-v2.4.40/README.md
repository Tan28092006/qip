# Check the FabLab results in QIP

Run these commands from this directory on a CPU. The replay was tested with Python 3.13, NumPy 2.3.1, and SciPy 1.16.3. Leave Python assertions enabled.

```sh
python -m pip install numpy==2.3.1 scipy==1.16.3
python verify_dps.py classical-dps-13.npz
python verify_fablab_witness.py
python verify_fablab_sample_sizes.py
```

| Replay | Expected result |
|---|---|
| Level-13 DPS dual | All three positivity checks pass. The exact classical upper bound is `344314543349/549755813888`, approximately `0.626304506`. The manuscript reports `0.626305` rounded up. |
| Two-qubit instrument | The 16-branch instrument scores `0.657708881958`, compared with the joint Helstrom value `0.657725539249`. The feasible score is numerical; it does not establish the two-qubit optimum or exact attainment. |
| Binomial design | At 50,000 pairs, the 5-sigma cutoff is 31,856 correct decisions. For 90% power with the stated noise model, the smallest sample sizes are 111,696 pairs at 3 sigma and 240,468 at 5 sigma. |

The dual and instrument were computed on a FabLab NVIDIA A100 GPU using synthetic inputs. The replay checks the stored dual and reconstructs the instrument score by independent circle quadrature. It does not rerun the GPU search or require quantum hardware.

The `fablab/` directory contains the two run manifests and the checkpoint records for `classical-dps-13` and `three-witness-0556`, including the SHA-256 digests of both `.npz` files. The full source archive was `qip-results-20261203.tar.gz`, SHA-256 `0f49269c224a68f6d3f75d0d213d9ef35884878aff800bc69d84221a242dfb58`.

## Completed three-site grid in QIP v2.4.41

Download or clone this repository with `row2-grid.zip` next to the checker.
With the same Python dependencies as above, run:

```sh
python verify_row2_grid.py
```

The checker independently recomputes the joint Helstrom value and both parity scores at all 3,240 points. It also checks and scores the saved two-qubit instruments at the 1,657 points outside the sufficient region. The largest shortfall is approximately `7.04239375e-05` for the better parity protocol, and `3.18879948e-05` for the best evaluated protocol, at grid indices `(39, 42)` and `(36, 44)`, respectively. The scores concern the sampled points and do not certify exact attainment.

`row2-grid.zip` contains all 405 grid checkpoints and their original instrument files, plus the run manifest, campaign identity and recovery record from the FabLab run. The search ran on an NVIDIA A100 with synthetic inputs and base seed 42. The files are a subset of `qip-results-recovered-20261204.tar.gz`, SHA-256 `62a9925605715880609e472d75f6135a5da739ee08229a77b0d20856063b0491`.
