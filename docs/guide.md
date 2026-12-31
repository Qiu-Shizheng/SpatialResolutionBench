# User guide

## Prepare a spot table

Use a tab-separated file with one row per observed site. A minimal example is in [spots.tsv](../examples/spots.tsv). Preserve excluded labels in the input to avoid joining sites across gaps.

| Field | Meaning |
|---|---|
| cohort | Study identifier |
| patient | Identifier shared by all sections of the same donor within the cohort |
| slide | Section identifier within a patient |
| grid | `square` or `hex` |
| row, col | Integer array indices, one column each |
| label | -1 for stroma, 1 for tumour-containing tissue, 0 for any other class |
| rna | Measured scalar expression or marker contrast |
| section | Held-out prediction selected by the section score |
| local | Held-out prediction selected by the adjacent score |

Coordinates must be unique within each section. Use array coordinates from the assay. Pixel positions have different units. A square grid uses steps (0, 1) and (1, 0) in both directions. A hexagonal grid uses Visium steps (0, 2), (1, 1) and (1, -1) in both directions. For other layouts, supply your own pair indices to the scoring functions. The path finder supports only these two lattices.

Prepare observed and predicted contrasts with the same marker sets, scale and normalisation. For multiple genes, use the average of one panel minus the average of the other.

```python
from spatialresbench import marker_contrast

contrast = marker_contrast([[1, 2], [4, 6]], [[1, 1], [2, 1]])
# The two contrasts are 0.5 and 3.5.
```

## Evaluate path positions

```sh
spatialresbench paths --input examples/spots.tsv --out out/paths
spatialresbench paths --input examples/spots.tsv --weighting sections --out out/sections
```

Use a separate output directory for each run. Existing output files with the same names are replaced. A straight path starts with two stromal spots and ends with two tumour spots. Each edge is counted in the direction towards tumour. The candidate peak positions are -1 within stroma, 0 at the annotated interface and +1 on the tumour side. The largest absolute difference between consecutive values defines a peak. A constant map gives a three-way tie. Tied peaks receive equal probability and independent ties are averaged over all combinations.

The primary reference for molecular localisation is the measured peak. The pathology reference is the annotated middle edge. The fixed `centre` rule uses the given annotation and always has zero pathology error. This experiment assumes the crossing is already known. Exact agreement is a fraction from 0 to 1. Distance is the mean absolute difference in edge positions, from 0 to 2 grid spacings. A middle call misses by at most one spacing. Report both metrics.

| Output | Contents |
|---|---|
| audit.tsv | Input slides and path counts including zero-path slides |
| paths.tsv | Site coordinates and values, peak sets, exact match and distance for each reference |
| patients.tsv | One row per patient, reference and metric |
| cohorts.tsv | Equal-patient means, paired differences and interval bounds |
| pairing_patients.tsv | Observed and expected agreement and distance by patient |
| pairing_cohorts.tsv | Patient means and paired intervals for observed minus expected values |

The default pools eligible paths within each patient. The `sections` option first averages within each eligible section and then across sections of that patient. Both weight patients equally within each cohort. A patient without an eligible path contributes to the audit only. If all slides have zero paths, the command writes the audit and exits with an error.

`random_pairing` takes the product of measured and predicted peak frequencies within each section. This gives the expected agreement and distance if predictions were randomly reassigned to the paths of that section. It controls for a general tendency to call a particular edge. It does not estimate the performance of a refitted model.

Intervals use the 2.5th and 97.5th percentiles of paired patient bootstrap means. Up to seven patients, the code enumerates all ordered resamples. For larger cohorts it draws 10,000 resamples with seed 17. A single patient has blank interval fields. Nearby paths may share spots. The resampling unit is the patient and estimates are conditional on the fitted maps.

## Score a held-out map

Use a NumPy archive with three arrays in identical site order. `coords` has two columns, row then column. `observed` and `predicted` are site by gene matrices with matched columns. A single gene may be a vector. Filter missing values jointly before building the archive. Use a new file for each slide. The [synthetic generator](../examples/maps.py) illustrates the format.

```python
import numpy as np
from spatialresbench import edges, scores, smooth, displacement

with np.load("out/maps.npz") as data:
    coords = data["coords"]
    y = data["observed"]
    p = data["predicted"]
pairs = edges(coords, grid="square")
print(scores(y, smooth(p, pairs, 0.5), pairs))
print(displacement(y, p, coords, grid="square", distance=1))
```

Each pair contains two distinct zero-based row indices. Supply each unordered pair once. `section_r` is Pearson correlation across sites. `adjacent_r` is Pearson correlation of signed differences when both orientations of each pair are included. These scores average valid gene correlations equally. A gene with zero denominator drops out of the affected metric. `ordering` measures agreement of the signs of changes. Measured ties are excluded and predicted ties earn half credit. An undefined metric returns NaN in Python and null in JSON.

Smoothing mixes each original prediction with the mean of the site and all available first neighbours. Weight 0 preserves the original values and weight 1 uses the full mean. The default weights are 0, 0.25, 0.5, 0.75 and 1. An isolated site retains its prediction. Use `--weights 0 0.3 1` to supply another range. An entirely disconnected grid has no adjacent score.

The translation control uses first-neighbour pairs whose two endpoints admit all axial shifts at the specified distance. It translates the prediction sources together, keeping RNA fixed. The single-source result averages separate directional scores. The averaged result combines directional predictions before scoring. Section scores use each retained endpoint once. Compare aligned and displaced scores on that common support. A shift leaving no eligible pair raises an error. Omit `--shifts` to run only smoothing.

## Fit and select models

Start with aligned image features and log-expression matrices. Use only training rows for feature transformation, gene selection and fitting. The package accepts features from any image encoder. Supply precomputed features and preserve a consistent gene order.

```python
from spatialresbench.models import fit_ridge, fit_pcr, fit_knn, select_model

# x_train and y_train contain training spots, x_test contains held-out spots.
ridge = fit_ridge(x_train, y_train, penalty=0.1)
scaled = fit_ridge(x_train, y_train, penalty=0.1, standardize=True)
pcr = fit_pcr(x_train, y_train, components=64)
retrieval = fit_knn(x_train, y_train, k=32, batch_size=128)
predicted = ridge.predict(x_test)
```

Ridge multiplies its penalty by the mean diagonal of the centred feature cross-product. Standardisation uses training statistics. Principal component regression uses the specified number of positive training components. The cosine regressor averages targets for the closest training tiles, with equal similarities resolved by training row order. Choose a valid component count and a neighbour count no larger than the training set.

```python
rows = [
    dict(model="a", group="P1", adjacent_r=0.03),
    dict(model="b", group="P1", adjacent_r=0.02),
    dict(model="a", group="P2", adjacent_r=0.04),
    dict(model="b", group="P2", adjacent_r=0.06),
]
winner, means = select_model(rows, metric="adjacent_r", held_out_groups=["P3"])
```

Use a distinct model identifier for every combination of features, penalty and weight. Include a `slide` field for repeated sections. All candidates must cover the same validation slides. The selector averages sections within patients and then patients within the validation set. The highest mean wins, with exact ties resolved by alphabetical model name. Declare outer test patients in `held_out_groups` to catch validation overlap. Refit the winner on all outer training patients. See [the nested example](../examples/nested.py) for a full run.

## Evaluate known crossings

`interface_scores(observed, predicted, labels, pairs, quantile=0.9)` accepts one contrast per spot, labels as above and first-neighbour pairs. It reports accuracy towards tumour, recall for rises and falls, balanced accuracy, and the accuracy of always predicting a rise. The threshold for a large change is the chosen quantile of all absolute predicted differences on the slide. Sensitivity is the fraction of annotated crossings at or above that threshold. The internal rate uses pairs within either labelled tissue class. Internal changes may reflect real biology. The function returns NaN for empty denominators.

## Additional analyses

Use the [model selection tutorial](objectives.md) to compare gene-wise, marker-contrast and peak-distance objectives on the same candidate set. Use the [sliding window tutorial](windows.md) to separate a midpoint preference from agreement with an annotated crossing. The two modules accept arbitrary study identifiers and require no network access.
