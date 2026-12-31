# Selecting a map for a measured expression change

The five objectives compare the same fitted candidates on validation sections. The unit of selection is the patient. A group can contain several sections.

| Objective | Validation measure | Direction |
| --- | --- | --- |
| `section` | Mean gene-wise Pearson correlation across spots | Maximise |
| `local` | Mean gene-wise cosine of signed adjacent differences | Maximise |
| `contrast_section` | Pearson correlation of the marker contrast across spots | Maximise |
| `contrast_local` | Cosine of signed adjacent differences in the contrast | Maximise |
| `peak` | Absolute distance between observed and predicted peak edges | Minimise |

## Inputs

Use one `ValidationSection` per validation slide. Supply a spot-by-gene array of measured expression, integer row and column coordinates and one tissue label per spot. Every prediction must follow the same spot and gene order. The gene-wise scores use all columns. The contrast subtracts mean stromal expression from mean epithelial expression, using disjoint panels of zero-based column indices. Specify `grid="square"` for unit horizontal and vertical neighbours or `grid="hex"` for horizontal steps of two columns and diagonal steps of one row and one column.

Use -1 for stroma, +1 for tumour and 0 for unclassified or other tissue. A path has four consecutive spots in a straight line with labels -1, -1, +1, +1. Within each path, the peak is the edge with the largest absolute change in contrast. A distance of zero denotes agreement. Distances of one and two denote errors of one and two grid spacings. When peaks tie, the loss averages all pairs of tied locations with equal weights.

`ValidationSection.scores(predicted)` returns the five measures and the number of paths. The four map scores include unclassified sites. A section with no eligible paths returns `paths=0` and `peak=None`. Each gene and each contrast must vary on at least one neighbouring pair to give all candidates the same correlation support.

## Selection within an outer fold

Use `select_objectives(rows, groups=..., held_out=...)` once per outer fold. Supply all patient identifiers in `groups`, including the test patient in `held_out`. For each validation patient, fit each candidate on every patient outside the test and validation groups. Attach the following fields to the score record for each validation slide and candidate.

| Field | Meaning |
| --- | --- |
| `outer` | Test patient identifier |
| `group`, `slide` | Validation patient and slide identifiers |
| `training` | Patient identifiers used to fit this candidate |
| `tile`, `penalty`, `alpha` | Positive image width, positive ridge multiplier and smoothing weight in [0, 1] |

The selector checks the declared training and validation groups, duplicate rows and common slide and path counts across candidates. Callers control which arrays enter each fit. Keep sections from the same patient together and estimate all training transformations inside the fold.

The four correlation rules average sections equally within each patient. The peak rule pools all paths within each patient and uses only patients with eligible paths. Each rule then gives equal weight to the contributing patients. Only the peak rule needs tissue annotations in validation. The four correlation rules can run with every label set to zero.

The function returns `winners, means`. The first dictionary maps each objective to the selected `(tile, penalty, alpha)`. Scores within 1e-12 of the optimum favour the smallest width, then the smallest penalty, then the weakest smoothing. The second dictionary maps each candidate to its five mean scores, the number of validation patients (`n_validation`) and the number with paths (`n_peak`). If the whole validation fold has no paths, the peak winner and its score are both `None`. After selection, refit the selected candidates on all patients except the test patient.

## Runnable synthetic example

The example holds one patient out, compares two ridge penalties at five smoothing weights and measures the selected predictions on the held-out patient. It uses one tile width and one section per patient. The input is simulated.

```python
import numpy as np

from spatialresbench.maps import edges, smooth
from spatialresbench.models import fit_ridge
from spatialresbench.objectives import ValidationSection, select_objectives

rng = np.random.default_rng(23)
groups = range(5)
test = 4
xy = np.indices((3, 4)).reshape(2, -1).T
labels = np.where(xy[:, 1] < 2, -1, 1)
pairs = edges(xy, "square")
features = {g: rng.normal(size=(12, 3)) for g in groups}
beta = rng.normal(size=(3, 4))
expression = {g: features[g] @ beta + rng.normal(size=(12, 4)) for g in groups}


def predict(training, target, penalty):
    x = np.vstack([features[g] for g in training])
    y = np.vstack([expression[g] for g in training])
    return fit_ridge(x, y, penalty).predict(features[target])


def section(group):
    return ValidationSection(expression[group], xy, labels, grid="square",
                             epithelial=[0, 1], stromal=[2, 3])


rows = []
remaining = sorted(set(groups) - {test})
for group in remaining:
    training = sorted(set(remaining) - {group})
    validation = section(group)
    for penalty in (0.1, 1.0):
        raw = predict(training, group, penalty)
        for alpha in (0, 0.25, 0.50, 0.75, 1):
            measures = validation.scores(smooth(raw, pairs, alpha))
            rows.append(dict(outer=test, group=group, slide=0, training=training,
                             tile=1, penalty=penalty, alpha=alpha, **measures))

winners, means = select_objectives(rows, groups=groups, held_out=test)
evaluation = section(test)
for objective, choice in winners.items():
    if choice is None:
        continue
    tile, penalty, alpha = choice
    prediction = smooth(predict(remaining, test, penalty), pairs, alpha)
    print(objective, choice, means[choice][objective], evaluation.scores(prediction))
```

Repeat with each patient held out. Report validation scores and test outcomes separately. A small validation peak distance can coexist with a larger distance on new patients.
