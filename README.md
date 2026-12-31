# SpatialResolutionBench

Evaluate the spatial detail of gene expression maps predicted from tissue images. Measure how well a map captures broad patterns, follows changes between neighbouring sites and locates the steepest molecular change on a known tissue crossing.

SpatialResolutionBench works with held-out predictions or precomputed image features. It runs on a CPU with Python 3.10 or newer and NumPy. The examples use only synthetic data. No checkpoint, credentials, network service or patient records are required to run them.

## Install

From the repository root, install the package in a Python environment.

```sh
python -m pip install .
spatialresbench --help
```

## Try three analyses

### Locate a change on a four-spot path

```sh
spatialresbench paths --input examples/spots.tsv --out out/paths
```

The example has two eligible paths across three slides. In the first path the measured change peaks on the stromal side. The section model matches that edge. The adjacent model calls the opposite side and misses by two spacings. The fixed middle rule misses by one. Read `out/paths/paths.tsv` to inspect each call and `out/paths/cohorts.tsv` to compare the patient means.

### Test smoothing and displacement

```sh
python examples/maps.py
spatialresbench maps --input out/maps.npz --grid square --shifts 1 2 --out out/scores.json
```

The output compares five smoothing weights. For each shift distance it also compares the aligned map, a single displaced prediction per endpoint and the mean of predictions displaced in all grid directions. These three conditions use identical sites and pairs within each distance.

### Select a predictor on training patients

```sh
python examples/nested.py
```

This standalone example generates five patients and seven sections. It holds out each patient in turn, tests four ridge penalties and five smoothing weights within the remaining patients, refits the selected models and prints held-out scores as CSV. The selection rules maximise whole-section or adjacent agreement.

## Compare selection objectives and window positions

- [Select models using marker expression or peak distance](docs/objectives.md). Evaluate five validation objectives for each candidate, average within patients and keep outer test patients separate.
- [Move the annotated edge away from the midpoint](docs/windows.md). Compare the midpoint, the annotated edge and predictions in three overlapping four-spot windows on each six-spot path.

Both tutorials include runnable examples with synthetic data. Each analysis uses patients as the resampling unit where uncertainty is reported.

## Use your own data

The [user guide](docs/guide.md) describes table columns, coordinate conventions, model fitting, tie handling, reference rules, uncertainty estimates and validation checks. Use one section per map file. A path table may contain multiple cohorts, patients and sections.

| Analysis | Entry point |
|---|---|
| Section correlation, adjacent correlation and ordering | `scores` |
| Grid neighbours, smoothing and matched translations | `edges`, `smooth`, `displacement` |
| Tissue marker contrast and crossing direction | `marker_contrast`, `interface_scores` |
| Measured and predicted peak positions | `evaluate_spots`, `summarize`, `random_pairing` |
| Ridge, standardised ridge, principal component and cosine regression | `spatialresbench.models` |
| Patient-weighted validation | `spatialresbench.models.select_model` |

## Run the tests

```sh
python -m unittest discover -s tests -v
```

The tests check grid geometry, agreement under ties, patient weights, validation isolation, regression against independent calculations and the two command line workflows.

## Interpretation

A section score reflects all pairs of sites. An adjacent score reflects signed differences over nearby pairs. Neither identifies the edge of greatest change on a particular path. A known crossing provides a useful fixed reference for that task. Ranking models by small differences in correlation alone gives little information about the location or direction of a transition.
