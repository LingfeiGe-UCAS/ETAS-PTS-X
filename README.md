# ETAS-PTS-X 1.0.0

Research release 路 20 December 2026

An ETAS-guided neural spatiotemporal point process for earthquake catalogs. This snapshot includes the five California benchmark configurations, two background options and five trained seeds (7, 42, 54, 314 and 2026) per configuration. KDE is the default. The source code is licensed under [GPL-3.0-only](LICENSE). Authorship metadata is provisional.

## Quick start

Tested on Windows, Python 3.11, PyTorch 2.6.0+cu118, NVIDIA RTX 4080. The CUDA reductions use the Windows NVRTC library from this PyTorch build and compile for compute_89. Use an environment with this GPU stack and the packages in requirements.txt. The geometry step may run in a separate Python environment with NumPy and Numba (tested with Numba 0.57.1). Provide its absolute executable path via --geometry-python if needed. Run from the repository root.

    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
    python -m pip install -r requirements.txt
    python -B verify.py

The verification command checks release integrity, all ten weight bundles and a tied-time feedback example. It does not require catalog files. The five benchmark CSVs are included in [data](data/README.md). Preserve original bytes and line endings. Third-party checkpoints are excluded. Each catalog config supplies the exact file checksum and split dates. Paths in the commands below are examples. The output parent must have room for several GB of temporary arrays. Choose a fresh output directory for each run.

    python -B run.py replay SanJac data/SanJac_catalog.csv --output runs/replay
    python -B verify.py runs/replay/SanJac
    python -B run.py fit SanJac data/SanJac_catalog.csv --background uniform --output runs/fit
    python -B verify.py runs/fit/SanJac

Other area names are WHITE, SCEDC, SaltonSea and ComCat. The interface targets these fixed catalogs. The input columns are time, magnitude, x and y (projected km). An arbitrary new catalog requires its own configuration and validation. Do not disable Python assertions. Replay uses archived ETAS iterations and neural weights and recomputes all history features. Fit estimates the components sequentially from the training segment. Each output folder contains scores.json with training, validation and test NLL per event, model parameters and local caches. Keep generated output private.

## Model and evaluation

1. Fit the full-history ETAS triggering model with a training-only spatial KDE or uniform background. The KDE uses four fit cycles, leave-one-out corrections for training targets and a 1% uniform floor.
2. Fit the C1 productivity network. Update the leading 24 source rates using a residual productivity correction, temporal attention on the residual Omori distribution and a spatial density mixture (PTS). Retain remaining sources in the likelihood.
3. Fit the extended spatial mixture (PTS-X) with eight additional components and strictly lagged spatial feedback. Spatial corrections conserve the temporal rate. The likelihood uses a full-plane spatial convention. The source code separates history features from evaluation at target locations.
4. Use successive-event intervals. At tied timestamps, only earlier events can trigger a target. Past test events become available as history. Sum marginal time and conditional space log likelihood to get joint log likelihood. No magnitude likelihood is added. Average log scores across the five paired seeds and then weight catalog means by scored events.

The historical nominal count is 779 neural coefficients plus eight ETAS parameters per catalog and seed. Array storage includes padding and masks. Nonparametric KDE complexity is excluded.

## Reference results

Gains in nat per event, weighted by 46,984 test scores across five overlapping catalogs. Positive values indicate lower negative log likelihood. These retrospective comparisons used previously examined data.

**U** denotes a uniform background and **KDE** a kernel density background. **Benchmark U-ETAS** is the archived uniform baseline. U-ETAS and KDE-ETAS are fitted by this repository. The same KDE-ETAS fit is used in both tables.

### Relative to Benchmark U-ETAS

| Model | Time | Space | Joint |
|---|---:|---:|---:|
| Benchmark U-ETAS | 0 | 0 | 0 |
| U-ETAS | -0.00175 | +0.00178 | +0.00002 |
| KDE-ETAS | -0.00323 | +0.04606 | +0.04283 |
| U-PTS-X | +0.05002 | +0.10267 | +0.15269 |
| KDE-PTS-X | +0.05116 | +0.13504 | +0.18621 |

Source: [archived comparisons](benchmarks/five_weighted.csv). U-ETAS gains are derived by subtracting the matched uniform gain below from the U-PTS-X gain above, before rounding. The archived baseline may differ in fitting period and implementation.

### Triggering corrections with the background held fixed

| Comparison | Time | Space | Joint |
|---|---:|---:|---:|
| U-PTS-X vs U-ETAS | +0.05177 | +0.10089 | +0.15266 |
| KDE-PTS-X vs KDE-ETAS | +0.05439 | +0.08899 | +0.14338 |

The CLI reports these same-background gains. See [per-catalog scores](benchmarks/local_reference.csv). Components are rounded independently.

SanJac was run end to end on 4,398 test events for this release. KDE replay yielded +0.165396 and uniform retraining +0.176597 against their respective local baselines. The other four catalogs were checked against saved weights and archived score arrays, without a fresh full training run. Hardware and solver differences can affect reproduction.

## Contents

- model/ contains the staged CUDA, PyTorch and geometry code.
- configs/ defines input signatures, data splits, feature masks and fixed hyperparameters.
- weights/ includes ETAS fit records, C1, PTS and extension tensors only.
- benchmarks/ contains aggregated reference metrics. Individual earthquake records are in data/.
- data/regional/ provides four separate research catalogues with split boundaries. The current CLI supports only the five California benchmarks.
- SHA256SUMS covers the release files except the manifest itself.

## License

The original software in `model/`, `run.py` and `verify.py` is licensed under the [GNU General Public License, version 3 only](LICENSE) (SPDX: GPL-3.0-only).

This grant covers source code only. It does not grant rights to redistribute the catalogues, trained weights or benchmark outputs. See [data sources and terms](data/README.md) for the catalogue licences and attribution. Third-party dependencies retain their own licences.
