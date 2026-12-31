# Does the position of the annotated edge affect localisation?

The analysis moves a four-spot window along one straight six-spot path. Three
stromal spots (S) precede three tumour-containing spots (T). The model and
measured values stay fixed. Each window asks which of its three edges has the
largest absolute change in measured RNA contrast.

| Window | Sites on parent | Centre edge | Annotated edge |
| --- | --- | --- | --- |
| SSST | 1 to 4 | 2 | 3 |
| SSTT | 2 to 5 | 2 | 2 |
| STTT | 3 to 6 | 2 | 1 |

Edge 1 joins the first two sites **within the window**. The edge with the
largest measured change can vary across windows. The centre rule uses the
middle edge regardless of the labels. The annotation rule follows the
observed transition. Both rules are evaluated on paths identified using
tissue labels. Neither measures the ability to find an interface on a
previously unlabelled section.

## Synthetic example

Run this example after installing the package. The measured peak lies on the
annotated edge, and the increasing slopes of the second prediction place its
peak on the last edge of every window.

```python
from spatialresbench.windows import evaluate_windows, summarize_windows

rows = []
for patient in ("A", "B"):
    for col, value in enumerate([0, 1, 4, 12, 15, 16]):
        rows.append(dict(cohort="demo", patient=patient, slide="one",
                         grid="square", row=0, col=col,
                         label=-1 if col < 3 else 1, rna=value,
                         fitted=value, increasing=col ** 2))

windows, audit = evaluate_windows(rows, predictions=["fitted", "increasing"])
people, cohorts, comparisons = summarize_windows(windows)
assert [w["annotation_edge"] for w in windows[:3]] == ["3", "2", "1"]
assert [w["increasing_distance"] for w in windows[:3]] == [0, 1, 2]

for row in cohorts:
    if row["window"] == "offcentre" and row["metric"] == "distance":
        assert row["n"] == 2 and row["parents"] == 2 and row["windows"] == 4
        print(row["centre"], row["annotation"], row["fitted"], row["increasing"])
        # 1.0 0.0 0.0 1.0
```

## Input

Supply an iterable of records, one per spot. Each record contains the
following fields.

- `cohort`, `patient` and `slide` together identify a section.
- `grid` is `square` or `hex`. Integer `row` and `col` are array coordinates.
  Square grids use the horizontal and vertical axes. Hexagonal grids use
  steps (0, 2), (1, 1) and (1, -1). Both orientations are searched.
- `label` takes values -1 for S, 1 for T and 0 for unclassified tissue.
  Missing and unclassified spots break paths.
- `rna` gives the measured contrast. Supply one named column per held-out
  prediction. The default columns are `section` and `local`. All contrasts
  must be finite. Use a sequence such as `["model"]` for a single prediction.

For a fair comparison, fit and select each model using training patients
only. Keep every section from a test patient out of that fit. Prediction
columns must refer to the same sites and contrast as the measurement.

## Output and uncertainty

`evaluate_windows` returns lists of window records and per-section counts.
The audit includes sections without eligible paths. Each parent is identified
by its section, starting coordinates (`start_row`, `start_col`) and signed
step (`dr`, `dc`). A field ending in `_edge` contains one-based peak positions
as a comma-separated string. This convention differs from the centred indices
used by the four-site `peak` function. Tied peaks receive equal weight. Exact
agreement (`_match`) and absolute error in grid spacings (`_distance`) average
over independent choices from the measured and predicted peak sets.

Pass all complete records together to `summarize_windows`. It reports each
window, both outer windows combined (`offcentre`) and all three (`all`).
Repeated or missing windows on a parent raise an error. Windows are averaged
within each parent, then parents within each patient across sections. Cohort
means give each eligible patient equal weight. With no eligible paths the
three result lists are empty.

Each row of the paired comparison table reports `comparison` minus `baseline`.
Negative distance changes and positive agreement changes favour the
comparison. The two fixed rules precede the user-specified prediction columns
in pair order. The interval from `p025` to `p975` resamples patients with
replacement while holding predictions fixed. For two to seven patients the
calculation covers all ordered draws. Larger cohorts use 10,000 draws with
seed 17 by default. Set `draws` and `seed` in `summarize_windows` to change
these values. For one patient both interval limits are `None`. Overlapping
paths and windows remain together throughout.
