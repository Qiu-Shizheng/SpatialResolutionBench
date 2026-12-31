"""Localise the largest measured change in overlapping windows on tissue grids."""

from collections import defaultdict
from itertools import combinations, product
from math import isfinite
from statistics import fmean

from .paths import AXES, compare, paired_interval, peak

_IDS = ("cohort", "patient", "slide")
_FIELDS = _IDS + ("grid", "row", "col", "label", "rna")
_GEOMETRY = ("centre", "annotation")
_WINDOWS = ("SSST", "SSTT", "STTT")
_POOLS = {name: (name,) for name in _WINDOWS}
_POOLS.update(offcentre=("SSST", "STTT"), all=_WINDOWS)


def _grids(rows, columns):
    grids = {}
    slides = defaultdict(dict)
    for i, row in enumerate(rows, 1):
        if any(row.get(f) is None or not str(row[f]).strip() for f in _FIELDS + columns):
            raise ValueError(f"Missing required field in record {i}.")
        key = tuple(str(row[f]) for f in _IDS)
        grid = row["grid"]
        if grid not in AXES or grids.setdefault(key, grid) != grid:
            raise ValueError(f"Unknown or inconsistent grid in record {i}.")
        position = int(str(row["row"])), int(str(row["col"]))
        if position in slides[key]:
            raise ValueError(f"Duplicate coordinate in record {i}.")
        label = int(str(row["label"]))
        if label not in (-1, 0, 1):
            raise ValueError(f"Invalid label in record {i}.")
        values = {f: float(row[f]) for f in ("rna",) + columns}
        if not all(map(isfinite, values.values())):
            raise ValueError(f"Non-finite contrast in record {i}.")
        slides[key][position] = dict(label=label, **values)
    if not slides:
        raise ValueError("Expected at least one spot.")
    for key in sorted(slides):
        yield dict(zip(_IDS, key)), grids[key], slides[key]


def _parents(grid, sites):
    for (row, col), site in sorted(sites.items()):
        if site["label"] != -1:
            continue
        for (dy, dx), sign in product(AXES[grid], (-1, 1)):
            dr, dc = sign * dy, sign * dx
            track = [sites.get((row + k * dr, col + k * dc)) for k in range(6)]
            if all(track) and [v["label"] for v in track] == [-1] * 3 + [1] * 3:
                yield dict(start_row=row, start_col=col, dr=dr, dc=dc), track


def evaluate_windows(rows, predictions=("section", "local")):
    """Return three scored windows per parent and a per-slide eligibility audit.

    Each input row gives cohort, patient, slide, grid, row, col, label, rna
    and one finite value per prediction column. Edges are one-based within
    a four-spot window. Multiple peak indices are separated by commas.
    """
    if isinstance(predictions, str):
        raise ValueError("Pass a sequence of column names, even for one predictor.")
    columns = tuple(predictions)
    reserved = set(_FIELDS + _GEOMETRY + ("window", "n", "parents", "windows", "metric"))
    if not columns or any(not isinstance(f, str) or not f.strip() for f in columns):
        raise ValueError("Expected nonempty prediction column names.")
    if len(set(columns)) != len(columns) or reserved.intersection(columns):
        raise ValueError("Prediction names must be distinct and cannot be reserved fields.")

    windows, audit = [], []
    for ids, grid, sites in _grids(rows, columns):
        n = 0
        for geometry, track in _parents(grid, sites):
            n += 1
            for start, window in enumerate(_WINDOWS):
                block = track[start:start + 4]
                out = dict(ids, **geometry, window=window)
                calls = {"centre": (2,), "annotation": (3 - start,)}
                for name in ("rna",) + columns:
                    indices = peak(v[name] for v in block)
                    calls[name] = tuple(i + 2 for i in indices)
                for name, indices in calls.items():
                    out[name + "_edge"] = ",".join(map(str, indices))
                    if name != "rna":
                        hit, error = compare(indices, calls["rna"])
                        out[name + "_match"] = hit
                        out[name + "_distance"] = error
                windows.append(out)
        audit.append(dict(ids, spots=len(sites), parents=n, windows=3 * n))
    return windows, audit


def _collect(windows):
    groups = defaultdict(lambda: defaultdict(dict))
    rules = None
    for row in windows:
        names = tuple(k.removesuffix("_distance") for k in row if k.endswith("_distance"))
        if rules is None:
            rules = names
        if set(names) != set(rules) or not set(_GEOMETRY).issubset(names):
            raise ValueError("Inconsistent prediction fields across windows.")
        key = row["cohort"], row["patient"]
        parent = tuple(row[k] for k in ("slide", "start_row", "start_col", "dr", "dc"))
        window = row["window"]
        track = groups[key][parent]
        if window not in _WINDOWS or window in track:
            raise ValueError("Unknown or repeated window on a parent path.")
        track[window] = row
    if any(len(track) != 3 for group in groups.values() for track in group.values()):
        raise ValueError("Every parent requires its three windows.")
    return groups, rules


def summarize_windows(windows, *, seed=17, draws=10000):
    """Return patient means, cohort means and paired patient bootstrap intervals.

    Use complete window records from evaluate_windows. Within a patient, each
    six-spot parent has equal weight across all their sections. Each cohort
    gives equal weight to its eligible patients. The sign is comparison minus
    baseline, with pair order following the prediction columns.
    """
    groups, rules = _collect(windows)
    patients, cohorts, comparisons = [], [], []
    by_cohort = defaultdict(list)
    for (cohort, patient), parents in sorted(groups.items()):
        for pool, names in _POOLS.items():
            for metric in ("distance", "match"):
                row = dict(cohort=cohort, patient=patient, window=pool, metric=metric,
                           parents=len(parents), windows=len(names) * len(parents))
                for rule in rules:
                    field = f"{rule}_{metric}"
                    row[rule] = fmean(
                        fmean(float(track[name][field]) for name in names)
                        for track in parents.values()
                    )
                patients.append(row)
                by_cohort[cohort, pool, metric].append(row)

    for (cohort, pool, metric), people in by_cohort.items():
        meta = dict(cohort=cohort, window=pool, metric=metric, n=len(people),
                    parents=sum(p["parents"] for p in people),
                    windows=sum(p["windows"] for p in people))
        means = {rule: fmean(p[rule] for p in people) for rule in rules}
        cohorts.append(dict(meta, **means))
        for baseline, comparison in combinations(rules, 2):
            diffs = [p[comparison] - p[baseline] for p in people]
            lo, hi = paired_interval(diffs, seed=seed, draws=draws)
            comparisons.append(dict(meta, baseline=baseline, comparison=comparison,
                                    delta=fmean(diffs), p025=lo, p975=hi))
    return patients, cohorts, comparisons
