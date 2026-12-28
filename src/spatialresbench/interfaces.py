"""Directional and internal calls on known interfaces of a single section."""

import numpy as np
from .maps import _matrix, _pairs


def marker_contrast(epithelial, stromal):
    """Mean epithelial abundance minus mean stromal abundance at each spot."""
    e, s = _matrix(epithelial), _matrix(stromal)
    if len(e) != len(s):
        raise ValueError("Marker panels must have the same number of sites.")
    return e.mean(axis=1) - s.mean(axis=1)


def interface_scores(observed, predicted, labels, pairs, quantile=0.9):
    """Orient annotated edges towards tumour. Absent denominators return NaN."""
    y, p = _matrix(observed), _matrix(predicted)
    labels = np.asarray(labels)
    if y.shape != p.shape or y.shape[1] != 1 or labels.shape != (len(y),):
        raise ValueError("Supply one contrast and label per spot.")
    if not np.isin(labels, [-1, 0, 1]).all() or not 0 <= quantile <= 1:
        raise ValueError("Check tissue labels and quantile.")
    i, j = _pairs(pairs, len(y))
    orientation = np.sign(labels[j].astype(float) - labels[i])
    dy = (y[j, 0] - y[i, 0]) * orientation
    dp = (p[j, 0] - p[i, 0]) * orientation
    cross = (labels[i] * labels[j]) == -1
    inside = (labels[i] * labels[j]) == 1
    eligible = cross & (dy != 0)
    change = np.abs(p[j, 0] - p[i, 0])
    threshold = float(np.quantile(change, quantile))
    detected = change >= threshold

    def mean(values, mask):
        return float(np.mean(values[mask])) if np.any(mask) else float("nan")

    correct = 0.5 + 0.5 * np.sign(dy) * np.sign(dp)
    rise = mean(correct, cross & (dy > 0))
    fall = mean(correct, cross & (dy < 0))
    return dict(crossings=int(cross.sum()), eligible=int(eligible.sum()), internal=int(inside.sum()),
                always_rise=mean(dy > 0, eligible), accuracy=mean(correct, eligible),
                recall_rise=rise, recall_fall=fall, balanced=(rise + fall) / 2,
                threshold=threshold, sensitivity=mean(detected, cross),
                internal_rate=mean(detected, inside))
