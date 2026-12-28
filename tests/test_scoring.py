"""Geometry, pairing, scoring and CLI checks using synthetic inputs."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from spatialresbench import (compare, displacement, edges, evaluate_spots, paired_interval,
                             peak, random_pairing, scores, smooth, summarize)
from spatialresbench.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "spots.tsv"


def demo():
    with EXAMPLE.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class PathTests(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(peak([1, -1, -1, 1]), (-1, 1))
        self.assertEqual(peak([2]*4), (-1, 0, 1))
        self.assertEqual(compare((-1, 1), (1,)), (0.5, 1))
        self.assertEqual(compare((0,), (-1, 0, 1)), (1/3, 2/3))
        with self.assertRaises(ValueError):
            peak([1, 1, 2, np.nan])

    def test_boundaries(self):
        data = demo()
        paths, audit = evaluate_spots(data)
        self.assertEqual([a["paths"] for a in audit], [1, 1, 0])
        self.assertEqual(paths[0]["local_rna_distance"], 2)
        self.assertEqual(paths[0]["section_rna_match"], 1)
        self.assertEqual(paths[1]["centre_rna_match"], 1)
        for row in data:
            row["col"] = -int(row["col"])
        self.assertEqual([r["rna_peak"] for r in evaluate_spots(data)[0]], ["-1", "0"])
        with self.assertRaises(ValueError):
            evaluate_spots(data + data[:1])

    def test_weighting(self):
        paths, _ = evaluate_spots(demo())
        a, b = paths
        mixed = [a, a, dict(b, patient=a["patient"])]
        self.assertEqual(summarize(mixed)[1][0]["centre"], 1/3)
        self.assertEqual(summarize(mixed, "sections")[1][0]["centre"], 1/2)
        self.assertEqual(summarize(paths)[1][0]["local"], .5)
        self.assertEqual(paired_interval([1.0]), (None, None))
        self.assertEqual(paired_interval([1, 1]), (1, 1))

    def test_pairing(self):
        (a, b), _ = evaluate_spots(demo())
        grouped = [a, dict(b, patient=a["patient"], slide=a["slide"])]
        _, co = random_pairing(grouped)
        m = next(x for x in co if x["metric"] == "match" and x["rule"] == "local")
        self.assertEqual((m["observed"], m["expected"]), (.5, .25))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            main(["paths", "--input", str(EXAMPLE), "--out", folder])
            self.assertEqual(len(list(Path(folder).glob("*.tsv"))), 6)
            self.assertEqual(len((Path(folder) / "paths.tsv").read_text().splitlines()), 3)


class MapTests(unittest.TestCase):
    def test_geometry(self):
        rc = [[0, 0], [0, 2], [1, 1], [-1, 1]]
        self.assertEqual(len(edges(rc)), 5)
        self.assertEqual(len(edges(rc, distance=2)), 0)
        with self.assertRaises(ValueError):
            edges(rc * 2)
        with self.assertRaises(ValueError):
            scores([1, 2], [0, 1], [[0, 1], [1, 0]])

    def test_section_identity_and_ties(self):
        y = np.array([5., 3., 3., 2.])
        p = np.array([1., 2., 3., 3.])
        pairs = np.column_stack(np.triu_indices(len(y), 1))
        out = scores(y, p, pairs)
        self.assertAlmostEqual(out["section_r"], np.corrcoef(y, p)[0, 1])
        self.assertAlmostEqual(out["adjacent_r"], out["section_r"])
        self.assertAlmostEqual(out["ordering"], .1)
        self.assertEqual(out, scores(y, p, pairs[:, ::-1]))

    def test_smoothing(self):
        ij = np.array([[1, 0], [1, 2], [0, 2]])
        sm = smooth([1e8, -1e8, .1, 4], ij, 1).ravel()
        self.assertEqual(len(set(sm[:3])), 1)
        self.assertEqual(sm[3], 4)
        np.testing.assert_allclose(smooth([0, 2], [[0, 1]], .5).ravel(), [.5, 1.5])

    def test_translation(self):
        xy = np.indices((7, 7)).reshape(2, -1).T
        z = xy @ [3., 1.]
        d = displacement(z, z, xy, "square", 2)
        self.assertEqual((d["spots"], d["pairs"]), (9, 12))
        for method in ["aligned", "single", "averaged"]:
            self.assertAlmostEqual(d[method]["adjacent_r"], 1)
        with tempfile.TemporaryDirectory() as folder:
            src, out = Path(folder) / "a.npz", Path(folder) / "r.json"
            np.savez(src, coords=xy, observed=z, predicted=z)
            main(["maps", "--input", str(src), "--grid", "square",
                  "--shifts", "1", "2", "--out", str(out)])
            self.assertEqual(json.loads(out.read_text())["shifts"]["2"]["pairs"], 12)


class InterfaceTests(unittest.TestCase):
    def test_crossing_orientation(self):
        from spatialresbench import interface_scores, marker_contrast
        y = marker_contrast([[0, 0], [3, 1], [2, 2], [1, 1]], [0, 0, 0, 0])
        p = np.array([0, 4, 4, 4])
        label = [-1, 1, -1, 1]
        ij = np.array([[1, 0], [1, 2], [2, 3], [1, 3]])
        a = interface_scores(y, p, label, ij)
        self.assertEqual(a, interface_scores(y, p, label, ij[:, ::-1]))
        self.assertEqual((a["eligible"], a["crossings"], a["internal"]), (2, 3, 1))
        self.assertEqual((a["accuracy"], a["always_rise"], a["recall_fall"]), (.75, .5, .5))
        self.assertEqual(a["internal_rate"], 0.)
        self.assertAlmostEqual(a["sensitivity"], 1/3)
