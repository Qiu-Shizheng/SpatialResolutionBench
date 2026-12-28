"""Path-level evaluation of held-out predictions on annotated tissue grids."""

from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import fmean
import numpy as np

AXES = {"square": ((0, 1), (1, 0)), "hex": ((0, 2), (1, -1), (1, 1))}
NODES = ("s2", "s1", "t1", "t2")
PREDICTORS = ("centre", "section", "local")
FIELDS = ("cohort", "patient", "slide", "grid", "row", "col", "label", "rna", "section", "local")


def peak(values):
    """Return every index of maximum absolute change, numbered -1, 0, +1."""
    x = tuple(map(float, values))
    if len(x) != 4 or not all(map(isfinite, x)):
        raise ValueError("A path requires four finite values.")
    slopes = [abs(b - a) for a, b in zip(x, x[1:])]
    if not all(map(isfinite, slopes)):
        raise ValueError("Non-finite difference.")
    return tuple(i - 1 for i, slope in enumerate(slopes) if slope == max(slopes))


def compare(called, observed):
    """Expected exact agreement and distance under uniform independent ties."""
    if not called or not observed:
        raise ValueError("Both sets of peak locations must be nonempty.")
    distances = [abs(i - j) for i, j in product(called, observed)]
    return distances.count(0) / len(distances), fmean(distances)


def _slides(rows):
    slides = defaultdict(dict)
    grids = {}
    for i, raw in enumerate(rows, 2):
        if any(raw.get(f) is None or not str(raw[f]).strip() for f in FIELDS):
            raise ValueError(f"Missing required field at row {i}.")
        key = tuple(str(raw[f]) for f in FIELDS[:3])
        grid = raw["grid"]
        if grid not in AXES or grids.setdefault(key, grid) != grid:
            raise ValueError(f"Unknown or inconsistent grid at row {i}.")
        rc = (int(str(raw["row"])), int(str(raw["col"])))
        if rc in slides[key]:
            raise ValueError(f"Repeated coordinate at row {i}.")
        point = {f: float(raw[f]) for f in FIELDS[-3:]}
        if not all(map(isfinite, point.values())):
            raise ValueError(f"Non-finite measurement at row {i}.")
        label = int(str(raw["label"]))
        if label not in {-1, 0, 1}:
            raise ValueError(f"Unknown tissue label at row {i}.")
        point["label"] = label
        slides[key][rc] = point
    return [(key, grids[key], slides[key]) for key in sorted(slides)]


def evaluate_spots(rows):
    """Return per-path records and an audit of all slides, including empty ones."""
    paths, audit = [], []
    for key, grid, sites in _slides(rows):
        ids = dict(zip(FIELDS[:3], key))
        start = len(paths)
        # Enumerate both orientations starting at the distal stromal site.
        for (r, c), first in sorted(sites.items()):
            if first["label"] != -1:
                continue
            for (dr, dc), sign in product(AXES[grid], (-1, 1)):
                coords = [(r + k * sign * dr, c + k * sign * dc) for k in range(4)]
                if not all(x in sites for x in coords):
                    continue
                track = [sites[x] for x in coords]
                if [s["label"] for s in track] != [-1, -1, 1, 1]:
                    continue
                record = dict(ids)
                peaks = {"centre": (0,)}
                for name, (y, x) in zip(NODES, coords):
                    record[name + "_row"], record[name + "_col"] = y, x
                for field in FIELDS[-3:]:
                    values = [point[field] for point in track]
                    record.update({field + "_" + n: v for n, v in zip(NODES, values)})
                    peaks[field] = peak(values)
                for name, locations in peaks.items():
                    record[name + "_peak"] = ",".join(map(str, locations))
                for rule in PREDICTORS:
                    for ref, target in (("rna", peaks["rna"]), ("pathology", (0,))):
                        hit, error = compare(peaks[rule], target)
                        record[f"{rule}_{ref}_match"] = hit
                        record[f"{rule}_{ref}_distance"] = error
                paths.append(record)
        audit.append(dict(ids, spots=len(sites), paths=len(paths) - start))
    if not audit:
        raise ValueError("No input rows.")
    return paths, audit


def _group(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def paired_interval(values, seed=17, draws=10000):
    """Percentile interval over paired patient differences with fixed predictions."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if x.ndim != 1 or not n or not np.isfinite(x).all() or draws < 1:
        raise ValueError("Expected finite patient differences and a positive draw count.")
    if n == 1:
        return None, None
    if n <= 7:
        means = np.zeros((n,) * n)
        for axis in range(n):
            shape = [1] * n
            shape[axis] = n
            means += x.reshape(shape)
        means /= n
    else:
        rng = np.random.default_rng(seed)
        means = np.array([rng.choice(x, n).mean() for _ in range(draws)])
    return tuple(map(float, np.quantile(means, [0.025, 0.975])))


def summarize(paths, weighting="paths"):
    """Average within patient first, then give every eligible patient equal weight."""
    if weighting not in {"paths", "sections"}:
        raise ValueError("Choose paths or sections.")
    patients, cohorts = [], []
    groups = _group(paths, ("cohort", "patient"))
    for (cohort, patient), group in sorted(groups.items()):
        sections = _group(group, ("slide",))
        units = list(sections.values()) if weighting == "sections" else [group]
        for ref, metric in product(("rna", "pathology"), ("match", "distance")):
            row = dict(cohort=cohort, patient=patient, slides=len(sections), paths=len(group),
                       weighting=weighting, reference=ref, metric=metric)
            for rule in PREDICTORS:
                name = f"{rule}_{ref}_{metric}"
                row[rule] = fmean(fmean(p[name] for p in unit) for unit in units)
            patients.append(row)
    for (cohort, ref, metric), people in _group(patients, ("cohort", "reference", "metric")).items():
        row = dict(cohort=cohort, n=len(people), paths=sum(p["paths"] for p in people),
                   weighting=weighting, reference=ref, metric=metric)
        for rule in PREDICTORS:
            row[rule] = fmean(p[rule] for p in people)
        for rule, base in (("local", "section"), ("local", "centre"), ("section", "centre")):
            key = rule + "_minus_" + base
            delta = [p[rule] - p[base] for p in people]
            row[key] = fmean(delta)
            row[key + "_low"], row[key + "_high"] = paired_interval(delta)
        cohorts.append(row)
    return patients, cohorts


def random_pairing(paths, weighting="paths"):
    """Compare exact agreement and distance to independent pairing within each slide."""
    if weighting not in {"paths", "sections"}:
        raise ValueError("Choose paths or sections.")
    slides = []
    for (cohort, patient, slide), part in _group(paths, FIELDS[:3]).items():
        distributions = {}
        for name in ("rna", *PREDICTORS):
            counts = defaultdict(float)
            for row in part:
                calls = row[name + "_peak"].split(",")
                for pos in calls:
                    counts[int(pos)] += 1 / (len(calls) * len(part))
            distributions[name] = counts
        for rule in PREDICTORS:
            for idx, metric in enumerate(("match", "distance")):
                expected = sum(px * py * compare((x,), (y,))[idx]
                               for x, px in distributions[rule].items()
                               for y, py in distributions["rna"].items())
                observed = fmean(row[f"{rule}_rna_{metric}"] for row in part)
                slides.append(dict(cohort=cohort, patient=patient, slide=slide, rule=rule,
                                   metric=metric, paths=len(part), expected=expected, observed=observed))
    patients, cohorts = [], []
    for (cohort, patient, rule, metric), part in _group(
            slides, ("cohort", "patient", "rule", "metric")).items():
        weights = [x["paths"] if weighting == "paths" else 1 for x in part]
        row = dict(cohort=cohort, patient=patient, rule=rule, metric=metric, weighting=weighting)
        for col in ("observed", "expected"):
            row[col] = float(np.average([s[col] for s in part], weights=weights))
        row["delta"] = row["observed"] - row["expected"]
        patients.append(row)
    for (cohort, rule, metric), part in _group(patients, ("cohort", "rule", "metric")).items():
        row = dict(cohort=cohort, rule=rule, metric=metric, weighting=weighting, n=len(part))
        for col in ("observed", "expected", "delta"):
            row[col] = fmean(s[col] for s in part)
        row["low"], row["high"] = paired_interval([s["delta"] for s in part])
        cohorts.append(row)
    return patients, cohorts
