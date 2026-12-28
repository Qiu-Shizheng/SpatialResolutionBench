"""Distance-specific scores and controls for a single held-out section."""

import numpy as np
from .paths import AXES


def _matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a finite, nonempty spot by gene matrix.")
    return a


def _geometry(coords, grid, distance):
    a = np.asarray(coords)
    if grid not in AXES or not isinstance(distance, (int, np.integer)) or distance < 1:
        raise ValueError("Use a known grid and a positive integer distance.")
    if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.array_equal(a, a.astype(int)):
        raise ValueError("Expected integer row and column coordinates.")
    index = {tuple(x): i for i, x in enumerate(a)}
    if len(index) != len(a):
        raise ValueError("Duplicate coordinates.")
    return np.array([[index.get((r + sign * distance * u, c + sign * distance * v), -1)
                      for r, c in a] for sign in (1, -1) for u, v in AXES[grid]])


def edges(coords, grid="hex", distance=1):
    """One entry per unordered pair along the lattice axes."""
    g = _geometry(coords, grid, distance)
    axis, i = np.nonzero(g[:len(g) // 2] >= 0)
    return np.column_stack([i, g[axis, i]])


def _pairs(pairs, n):
    p = np.asarray(pairs)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or p.dtype.kind not in "iu":
        raise ValueError("Pairs must be a nonempty integer array with two columns.")
    if p.min() < 0 or p.max() >= n or (p[:, 0] == p[:, 1]).any():
        raise ValueError("Invalid endpoint.")
    if len(np.unique(np.sort(p, axis=1), axis=0)) != len(p):
        raise ValueError("Repeated undirected pair.")
    return p.T


def smooth(predicted, pairs, weight):
    """Mix a map with the mean over each site and its available neighbours."""
    p = _matrix(predicted)
    if not 0 <= weight <= 1:
        raise ValueError("Weight must lie in [0, 1].")
    i, j = _pairs(pairs, len(p))
    # Canonical summation makes identical neighbourhoods exactly equal.
    index = np.arange(len(p))
    dest, src = np.r_[i, j, index], np.r_[j, i, index]
    order = np.lexsort((src, dest))
    count = np.bincount(dest, minlength=len(p))
    totals = np.zeros_like(p)
    np.add.at(totals, dest[order], p[src[order]] * (1.0 / count[dest[order]])[:, None])
    return (1 - weight) * p + weight * totals


def _ratio(a, b, valid):
    keep = valid & (b > 0)
    return float(np.mean(a[keep] / b[keep])) if keep.any() else float("nan")


def _corr(x, y, centre):
    valid = (np.ptp(x, axis=0) > 0) & (np.ptp(y, axis=0) > 0) if centre else True
    if centre:
        x, y = x - x.mean(0), y - y.mean(0)
    return _ratio((x * y).sum(0), np.sqrt((x*x).sum(0) * (y*y).sum(0)), valid)


def scores(observed, predicted, pairs):
    """Mean gene-wise section correlation, pair correlation and ordering accuracy."""
    y, p = _matrix(observed), _matrix(predicted)
    if y.shape != p.shape:
        raise ValueError("Shapes differ.")
    i, j = _pairs(pairs, len(p))
    dy, dp = y[j] - y[i], p[j] - p[i]
    order = _ratio((np.sign(dp) * np.sign(dy)).sum(0), (dy != 0).sum(0), True)
    return {"section_r": _corr(p, y, True), "adjacent_r": _corr(dp, dy, False),
            "ordering": 0.5 + 0.5 * order}


def displacement(observed, predicted, coords, grid="hex", distance=1):
    """Move both ends together. Retain the same pairs and sites in all conditions."""
    y, p = _matrix(observed), _matrix(predicted)
    if y.shape != p.shape or len(y) != len(coords):
        raise ValueError("Incompatible dimensions.")
    shifts = _geometry(coords, grid, distance)
    ij = edges(coords, grid)
    ij = ij[(shifts[:, ij] >= 0).all(axis=(0, 2))]
    if not len(ij):
        raise ValueError("No pairs with complete displacement support.")
    ix = np.unique(ij)
    pairs = np.searchsorted(ix, ij)
    individual = [scores(y[ix], p[v[ix]], pairs) for v in shifts]
    aligned = scores(y[ix], p[ix], pairs)
    averaged = scores(y[ix], p[shifts[:, ix]].mean(0), pairs)
    single = {k: float(np.mean([m[k] for m in individual])) for k in aligned}
    return dict(spots=len(ix), pairs=len(ij), aligned=aligned, single=single, averaged=averaged)
