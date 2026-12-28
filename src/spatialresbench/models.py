"""Multi-output expression readouts and selection from grouped validation scores."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from statistics import fmean

import numpy as np

__all__ = ["fit_ridge", "fit_pcr", "fit_knn", "select_model"]


def _features(x, width=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Features must be a nonempty finite spot by feature matrix.")
    if width is not None and x.shape[1] != width:
        raise ValueError("Feature count differs from training.")
    return x


def _training(x, y):
    x = _features(x)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or not y.size or len(x) != len(y) or not np.isfinite(y).all():
        raise ValueError("Provide finite targets with one row per training spot.")
    return x, y


def _positive_int(x, name):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(x)


@dataclass(frozen=True, eq=False)
class _Linear:
    feature_mean: np.ndarray
    target_mean: np.ndarray
    coefficients: np.ndarray

    def predict(self, x):
        """Predict a spot by gene matrix using the training means."""
        x = _features(x, len(self.feature_mean))
        return (x - self.feature_mean) @ self.coefficients + self.target_mean


def _centred_products(x, y):
    x, y = _training(x, y)
    mu, offset = x.mean(0), y.mean(0)
    xc = x - mu
    xc[:, np.ptp(x, axis=0) == 0] = 0.0
    return mu, offset, xc.T @ xc, xc.T @ (y - offset)


def fit_ridge(x, y, penalty=0.1, *, standardize=False):
    """Fit centred ridge regression with an unpenalised intercept.

    The penalty multiplier scales the mean diagonal of the training feature
    cross-product. Standardisation uses training population standard deviations
    before computing that diagonal. A vector of targets represents one gene.
    The returned model's predict method always gives a two-dimensional array.
    """
    if isinstance(penalty, bool) or not isinstance(penalty, Real) or not isfinite(penalty) or penalty <= 0:
        raise ValueError("The penalty multiplier must be finite and positive.")
    mu, offset, gram, rhs = _centred_products(x, y)
    if standardize:
        scale = np.sqrt(gram.diagonal() / len(x))
        if np.any(scale == 0):
            raise ValueError("Standardisation requires variation in every feature.")
        gram /= np.outer(scale, scale)
        rhs /= scale[:, None]
    strength = float(penalty) * np.trace(gram) / len(gram)
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("The feature matrix must have finite, positive total variation.")
    gram.flat[::len(gram) + 1] += strength
    weights = np.linalg.solve(gram, rhs)
    if standardize:
        weights /= scale[:, None]
    return _Linear(mu, offset, weights)


def fit_pcr(x, y, components=64):
    """Regress targets on the leading principal components of centred training features.

    The fit uses ordinary least squares in the retained subspace. The component
    count must be at most the numerical rank of the centred training matrix.
    """
    components = _positive_int(components, "components")
    mu, offset, gram, rhs = _centred_products(x, y)
    if components > min(len(x) - 1, len(gram)):
        raise ValueError("Too many components for the centred training matrix.")
    values, vectors = np.linalg.eigh(gram)
    values, vectors = values[-components:], vectors[:, -components:]
    tolerance = np.finfo(float).eps * max(len(x), len(gram)) * values[-1]
    if values[0] <= tolerance:
        raise ValueError("The requested components exceed the numerical rank.")
    weights = vectors @ ((vectors.T @ rhs) / values[:, None])
    return _Linear(mu, offset, weights)


def _normalise(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Cosine retrieval requires finite nonzero vector lengths.")
    return x / lengths


@dataclass(frozen=True, eq=False)
class _CosineNeighbours:
    features: np.ndarray
    targets: np.ndarray
    k: int
    batch_size: int

    def predict(self, x):
        """Average the targets of the k most similar training spots per query."""
        queries = _normalise(_features(x, self.features.shape[1]))
        out = np.empty((len(queries), self.targets.shape[1]))
        if self.k == len(self.features):
            out[:] = self.targets.mean(0)
            return out
        for start in range(0, len(queries), self.batch_size):
            query = queries[start:start + self.batch_size]
            distances = -(query @ self.features.T)
            # Keep one extra neighbour to detect ties spanning the cutoff.
            subset = np.argpartition(distances, self.k, axis=1)[:, :self.k + 1]
            values = np.take_along_axis(distances, subset, axis=1)
            order = np.lexsort((subset, values), axis=1)
            ranked = np.take_along_axis(subset, order, axis=1)
            top = ranked[:, :self.k]
            ordered_values = np.take_along_axis(values, order, axis=1)
            for i in np.flatnonzero(ordered_values[:, -2] == ordered_values[:, -1]):
                top[i] = np.argsort(distances[i], kind="stable")[:self.k]
            # A common summation order preserves equality for identical sets.
            out[start:start + len(query)] = self.targets[np.sort(top, axis=1)].mean(axis=1)
        return out


def fit_knn(x, y, k=32, *, batch_size=128):
    """Store training data for exhaustive cosine nearest-neighbour regression.

    Vectors are normalised to unit length without centring. Ties favour earlier
    training rows. The batch size limits the number of simultaneous queries.
    """
    x, y = _training(x, y)
    k = _positive_int(k, "k")
    batch_size = _positive_int(batch_size, "batch_size")
    if k > len(x):
        raise ValueError("k exceeds the number of training spots.")
    return _CosineNeighbours(_normalise(x), y.copy(), k, batch_size)


def _identifier(value):
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise ValueError("Group and slide identifiers must be nonempty strings or integers.")


def select_model(rows, metric="adjacent_r", *, held_out_groups=()):
    """Choose a candidate by its equally weighted validation group means.

    Supply one mapping per candidate and validation slide. Each mapping has a
    nonempty string 'model' naming the full candidate, a 'group' identifier,
    and a finite value under the requested metric. Include 'slide' when a
    group has multiple sections. Candidates must cover the same group and
    slide pairs. Optional held_out_groups identifies test groups that must
    never appear in validation. The caller fits candidates on separate data.

    Return (winner, means), where means maps model names to scores. The highest
    score wins and an exact tie favours the lexicographically first name.
    """
    if isinstance(held_out_groups, (str, Integral)):
        held_out_groups = (held_out_groups,)
    excluded = {_identifier(g) for g in held_out_groups}
    table = defaultdict(dict)
    for row in rows:
        try:
            name = row["model"]
            group = _identifier(row["group"])
            slide = _identifier(row["slide"]) if "slide" in row else None
            score = float(row[metric])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid validation row or missing metric.") from exc
        if not isinstance(name, str) or not name.strip() or not isfinite(score):
            raise ValueError("Each candidate requires a name and a finite score.")
        if group in excluded:
            raise ValueError("A held-out group appears in validation.")
        if (group, slide) in table[name]:
            raise ValueError("Repeated validation entry. Identify each slide within a group.")
        table[name][group, slide] = score
    if not table:
        raise ValueError("No validation scores.")
    support = next(iter(table.values())).keys()
    means = {}
    for name, scores in table.items():
        if scores.keys() != support:
            raise ValueError("Candidates must cover identical validation slides.")
        groups = defaultdict(list)
        for (group, slide), score in scores.items():
            groups[group].append(score)
        if any(len(values) > 1 and (group, None) in scores for group, values in groups.items()):
            raise ValueError("Provide slide identifiers for every section in repeated groups.")
        means[name] = fmean(fmean(values) for values in groups.values())
    return min(means, key=lambda name: (-means[name], name)), means
