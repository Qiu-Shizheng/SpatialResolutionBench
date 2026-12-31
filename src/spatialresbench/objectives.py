"""Validation objectives for image-based prediction of molecular maps."""

from collections import defaultdict
from math import isfinite
from numbers import Integral, Real
from statistics import fmean

import numpy as np

from .interfaces import marker_contrast
from .maps import _matrix, edges, scores
from .models import _identifier
from .paths import compare, peak

OBJECTIVES = ("section", "local", "contrast_section", "contrast_local", "peak")
__all__ = ["OBJECTIVES", "ValidationSection", "select_objectives"]


def _panel(indices, width):
    index = np.asarray(indices)
    if (index.ndim != 1 or not index.size or index.dtype.kind not in "iu"
            or np.any(index >= width) or np.any(index < 0)
            or len(set(index)) != len(index)):
        raise ValueError("A panel requires distinct, valid gene indices.")
    return index.copy()


def _profiles(coords, labels, pairs):
    """Extend each crossing by one spot on both sides along its axis."""
    index = {tuple(x): i for i, x in enumerate(coords.tolist())}
    result = []
    for i, j in pairs:
        if labels[i] * labels[j] != -1:
            continue
        if labels[i] == 1:
            i, j = j, i
        a, b = coords[i].tolist(), coords[j].tolist()
        start = index.get(tuple(2 * u - v for u, v in zip(a, b)))
        end = index.get(tuple(2 * v - u for u, v in zip(a, b)))
        if start is not None and end is not None and labels[start] == -1 and labels[end] == 1:
            result.append((start, i, j, end))
    return np.asarray(result, dtype=int).reshape((-1, 4))


class ValidationSection:
    """Reuse a validation section and its annotated paths across candidates.

    Rows in observed, coords, labels and each prediction must refer to the
    same spots. Columns are genes. Marker panels are disjoint zero-based
    column indices. Labels are -1 for stroma, +1 for tumour and 0 for other
    locations. A section without paths still supplies all four correlations.
    """

    def __init__(self, observed, coords, labels, *, epithelial, stromal, grid="hex"):
        self._y = _matrix(observed).copy()
        xy, tissue = np.asarray(coords), np.asarray(labels)
        n, width = self._y.shape
        if xy.shape != (n, 2) or xy.dtype.kind not in "iu":
            raise ValueError("Provide an integer coordinate pair for each spot.")
        if tissue.shape != (n,) or tissue.dtype.kind not in "iuf" or not np.isin(tissue, [-1, 0, 1]).all():
            raise ValueError("Supply one tissue label per spot, coded -1, 0 or +1.")
        self._epi = _panel(epithelial, width)
        self._stroma = _panel(stromal, width)
        if set(self._epi) & set(self._stroma):
            raise ValueError("The marker panels overlap.")
        self._pairs = edges(xy, grid)
        if not len(self._pairs):
            raise ValueError("At least one adjacent pair is required.")
        self._paths = _profiles(xy, tissue, self._pairs)
        self._rna = self._contrast(self._y)
        self._peaks = [peak(t) for t in self._rna[self._paths]]

    def _contrast(self, matrix):
        return marker_contrast(matrix[:, self._epi], matrix[:, self._stroma])

    def scores(self, predicted):
        """Compute four correlations and mean peak distance in grid spacings."""
        p = _matrix(predicted)
        if p.shape != self._y.shape:
            raise ValueError("The predicted and observed matrices must have the same shape.")
        v = self._contrast(p)
        # Require common gene support for every candidate in a validation fold.
        i, j = self._pairs.T
        for x in (self._y, p):
            if np.any(np.all(x[i] == x[j], axis=0)):
                raise ValueError("Every gene must vary over at least one adjacent pair.")
        genes = scores(self._y, p, self._pairs)
        marker = scores(self._rna, v, self._pairs)
        result = dict(section=genes["section_r"], local=genes["adjacent_r"],
                      contrast_section=marker["section_r"], contrast_local=marker["adjacent_r"])
        if not all(map(isfinite, result.values())):
            raise ValueError("A validation correlation is undefined.")
        distances = [compare(peak(t), ref)[1] for t, ref in zip(v[self._paths], self._peaks)]
        return dict(**result, paths=len(distances), peak=fmean(distances) if distances else None)


def _groups(ids):
    if isinstance(ids, (str, bytes)):
        raise ValueError("Provide a collection of group identifiers.")
    try:
        names = [_identifier(x) for x in ids]
    except TypeError as exc:
        raise ValueError("Invalid group collection.") from exc
    if len(set(names)) != len(names):
        raise ValueError("Repeated group identifier.")
    return set(names)


def _candidate(row):
    x = tuple(row[k] for k in ("tile", "penalty", "alpha"))
    if (any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in x)
            or x[0] <= 0 or x[1] <= 0 or not 0 <= x[2] <= 1):
        raise ValueError("Use a positive tile width and penalty, with alpha in [0, 1].")
    return tuple(map(float, x))


def _measurements(row):
    count = row["paths"]
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError("The path count must be a nonnegative integer.")
    values = {k: float(row[k]) for k in OBJECTIVES[:-1]}
    if not all(abs(v) <= 1 + 1e-12 for v in values.values()):
        raise ValueError("Invalid validation correlation.")
    distance = row["peak"]
    if count:
        distance = float(distance)
        if not 0 <= distance <= 2:
            raise ValueError("Expected a finite distance between zero and two.")
    elif distance is not None:
        raise ValueError("A section without paths must have peak=None.")
    return dict(**values, paths=int(count), peak=distance)


def _means(by_group):
    per_group = []
    for records in by_group.values():
        values = {k: fmean(r[k] for r in records) for k in OBJECTIVES[:-1]}
        n = sum(r["paths"] for r in records)
        loss = sum(r["paths"] * r["peak"] for r in records if r["paths"])
        per_group.append(dict(**values, peak=loss / n if n else None))
    result = {k: fmean(g[k] for g in per_group) for k in OBJECTIVES[:-1]}
    losses = [g["peak"] for g in per_group if g["peak"] is not None]
    return dict(**result, peak=fmean(losses) if losses else None,
                n_validation=len(per_group), n_peak=len(losses))


def select_objectives(rows, *, groups, held_out):
    """Choose five candidates for a single outer leave-one-group-out fold.

    Each record combines ValidationSection.scores with outer, group, slide,
    training, tile, penalty and alpha. Supply every group in the cohort via
    groups. The training IDs must exclude both held_out and the validation
    group and contain every other group. All candidates must cover exactly
    the same sections with the same path counts.

    Return (winners, means). Each winner is a (tile, penalty, alpha) tuple.
    means maps each tuple to its group-averaged scores and group counts.
    Without any eligible validation paths the peak choice and score are None.
    """
    cohort, held = _groups(groups), _identifier(held_out)
    if held not in cohort or len(cohort) < 3:
        raise ValueError("Specify a held-out group in a cohort of at least three groups.")
    expected = cohort - {held}
    records = defaultdict(dict)
    for row in rows:
        try:
            group, slide = _identifier(row["group"]), _identifier(row["slide"])
            if _identifier(row["outer"]) != held or group not in expected:
                raise ValueError("Invalid outer or validation group.")
            if _groups(row["training"]) != expected - {group}:
                raise ValueError("Training groups differ from the inner fold.")
            table = records[_candidate(row)]
            if (group, slide) in table:
                raise ValueError("Duplicate candidate and validation section.")
            table[group, slide] = _measurements(row)
        except (KeyError, TypeError) as exc:
            raise ValueError("Incomplete validation record.") from exc
    if not records:
        raise ValueError("No validation records.")
    support = None
    means = {}
    for candidate, table in records.items():
        counts = {key: item["paths"] for key, item in table.items()}
        if support is not None and counts != support:
            raise ValueError("Validation section or path coverage differs across candidates.")
        support = counts
        by_group = defaultdict(list)
        for (group, _), item in table.items():
            by_group[group].append(item)
        if set(by_group) != expected:
            raise ValueError("Incomplete validation group coverage.")
        means[candidate] = _means(by_group)

    winners = {}
    for name in OBJECTIVES:
        sign = 1 if name == "peak" else -1
        losses = {k: sign * v[name] for k, v in means.items() if v[name] is not None}
        if losses:
            best = min(losses.values())
            winners[name] = min(k for k, value in losses.items() if value <= best + 1e-12)
        else:
            winners[name] = None
    return winners, means
