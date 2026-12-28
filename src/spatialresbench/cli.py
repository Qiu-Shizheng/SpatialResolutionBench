"""Command line entry point."""

import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

from . import displacement, edges, evaluate_spots, random_pairing, scores, smooth, summarize


def _table(directory, name, rows):
    with (directory / (name + ".tsv")).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _paths(args):
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        records, audit = evaluate_spots(csv.DictReader(stream, delimiter="\t"))
    args.out.mkdir(parents=True, exist_ok=True)
    _table(args.out, "audit", audit)
    if not records:
        raise ValueError("No four-spot paths. Check audit.tsv, labels and coordinates.")
    _table(args.out, "paths", records)
    for prefix, fn in (("", summarize), ("pairing_", random_pairing)):
        for level, rows in zip(("patients", "cohorts"), fn(records, args.weighting)):
            _table(args.out, prefix + level, rows)
    print(f"Scored {len(records)} paths across {len(audit)} input slides.")


def _finite(obj):
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _maps(args):
    with np.load(args.input, allow_pickle=False) as data:
        xy, y, p = (data[k] for k in ("coords", "observed", "predicted"))
    ij = edges(xy, args.grid)
    if len(y) != len(xy):
        raise ValueError("Coordinates and observations have different row counts.")
    result = dict(spots=len(xy), pairs=len(ij), grid=args.grid)
    result["smoothing"] = [dict(weight=w, **scores(y, smooth(p, ij, w), ij))
                           for w in args.weights]
    result["shifts"] = {str(d): displacement(y, p, xy, args.grid, d) for d in args.shifts}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_finite(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command, fn, help_text in [("paths", _paths, "Find four-spot tissue paths in a TSV."),
                                    ("maps", _maps, "Score a held-out section in NPZ format.")]:
        arg = sub.add_parser(command, help=help_text)
        arg.add_argument("--input", type=Path, required=True)
        arg.add_argument("--out", type=Path, required=True)
        arg.set_defaults(run=fn)
        if command == "paths":
            arg.add_argument("--weighting", choices=["paths", "sections"], default="paths")
        else:
            arg.add_argument("--grid", choices=["hex", "square"], default="hex")
            arg.add_argument("--weights", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
            arg.add_argument("--shifts", type=int, nargs="+", default=[])
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError, KeyError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
