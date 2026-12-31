"""Synthetic checks for marker contrasts and nested model selection."""

from itertools import product
from statistics import fmean
import unittest

import numpy as np

from spatialresbench.maps import edges, scores, smooth
from spatialresbench.models import fit_ridge
from spatialresbench.objectives import OBJECTIVES, ValidationSection, select_objectives


def expression(contrast):
    stromal = np.array([1., 2., 3., 4.])
    return np.column_stack([stromal + contrast, stromal])


def section(contrast, labels=(-1, -1, 1, 1), jump=(0, 1), grid="square"):
    xy = np.arange(4)[:, None] * jump
    return ValidationSection(expression(contrast), xy, labels, grid=grid, epithelial=[0], stromal=[1])


class ValidationSectionTests(unittest.TestCase):
    def test_gene_and_marker_correlations(self):
        truth, pred = [0, 3, 4, 5], [1, 2, 2, 8]
        result = section(truth).scores(expression(pred))
        pairs = [[0, 1], [1, 2], [2, 3]]
        a = scores(expression(truth), expression(pred), pairs)
        b = scores(truth, pred, pairs)
        for key, field in (("section", "section_r"), ("local", "adjacent_r")):
            self.assertAlmostEqual(result[key], a[field])
            self.assertAlmostEqual(result["contrast_" + key], b[field])
            self.assertNotAlmostEqual(result[key], result["contrast_" + key])
        self.assertEqual(result["paths"], 1)
        self.assertEqual(result["peak"], 2.)

    def test_axes_and_tissue_orientation(self):
        axes = {"square": ((0, 1), (1, 0)), "hex": ((1, 1), (1, -1), (0, 2))}
        for grid, jumps in axes.items():
            for jump, sign in product(jumps, (-1, 1)):
                with self.subTest(grid=grid, jump=jump, sign=sign):
                    val = section([0, 4, 4, 5], [-sign, -sign, sign, sign], jump, grid)
                    result = val.scores(expression([0, 1, 4, 5]))
                    self.assertEqual(result["paths"], 1)
                    self.assertEqual(result["peak"], 1.)

    def test_independent_peak_ties(self):
        # Reference peaks are left and centre, predictions centre and right.
        result = section([0, 2, 4, 4]).scores(expression([0, 0, 3, 6]))
        self.assertEqual(result["peak"], fmean([1., 2., 0., 1.]))

    def test_unknown_label_retains_map_support(self):
        val = section([0, 1, 4, 5], (-1, 0, 1, 1))
        result = val.scores(expression([0, 1, 4, 5]))
        self.assertEqual(result["paths"], 0)
        self.assertIsNone(result["peak"])
        for key in OBJECTIVES[:-1]:
            self.assertAlmostEqual(result[key], 1.)

    def test_invalid_sections_and_predictions(self):
        y = expression([0, 1, 4, 5])
        valid = dict(observed=y, coords=[[0, i] for i in range(4)], grid="square",
                     labels=[-1, -1, 1, 1], epithelial=[0], stromal=[1])
        for change in (dict(labels=[-1, 0, 2, 1]), dict(labels=[-1]),
                       dict(coords=[[0, i] for i in (1, 1, 2, 3)]),
                       dict(coords=[[0, i] for i in (1, 3, 5, 7)]),
                       dict(coords=[[0, 0]]), dict(epithelial=[1]), dict(epithelial=[0, 0]),
                       dict(stromal=[]), dict(stromal=[2]), dict(stromal=[-1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ValidationSection(**(valid | change))
        val = ValidationSection(**valid)
        for pred in (y[:-1], y[:, 0], y * np.nan, np.ones_like(y), expression([1, 1, 1, 1])):
            with self.assertRaises(ValueError):
                val.scores(pred)


class SelectionTests(unittest.TestCase):
    groups = ("A", "B", "C", "D")

    def setUp(self):
        self.rows = []
        # A contributes two sections. C has a map and no eligible paths.
        for alpha in (0., 0.25):
            for i, group in enumerate("AABC"):
                section_r = [1., 1., 0., .2][i] if alpha == 0. else [.5, .5, .5, .45][i]
                loss = ([0., 2., 0., None] if alpha == 0. else [.83, .83, .83, None])[i]
                self.rows.append(dict(outer="D", group=group, slide=i,
                                      training=set(self.groups) - {group, "D"},
                                      tile=1., penalty=.1, alpha=alpha,
                                      section=section_r, local=-section_r,
                                      contrast_section=alpha, contrast_local=-alpha,
                                      paths=[1, 3, 2, 0][i], peak=loss))

    def choose(self, rows):
        return select_objectives(rows, groups=self.groups, held_out="D")

    def test_averaging_and_optimization(self):
        winners, means = self.choose(self.rows)
        low, high = (1., .1, 0.), (1., .1, .25)
        self.assertEqual(winners, dict(section=high, local=low, contrast_section=high,
                                       contrast_local=low, peak=low))
        self.assertAlmostEqual(means[low]["section"], .4)
        self.assertAlmostEqual(means[low]["peak"], .75)
        self.assertEqual(means[low]["n_peak"], 2)
        self.assertEqual(means[low]["n_validation"], 3)

    def test_no_path_in_entire_fold(self):
        winners, means = self.choose([dict(r, paths=0, peak=None) for r in self.rows])
        self.assertIsNone(winners["peak"])
        self.assertTrue(all(winners[k] is not None for k in OBJECTIVES[:-1]))
        for row in means.values():
            self.assertEqual(row["n_peak"], 0)
            self.assertIsNone(row["peak"])

    def test_tie_order_and_tolerance(self):
        options = [(1., .1, 0.), (.5, 1., 0.), (.5, .1, .5), (.5, .1, .25)]
        rows = [dict(r, tile=t, penalty=p, alpha=a, section=.5 - i * 1e-13)
                for i, (t, p, a) in enumerate(options) for r in self.rows[:4]]
        for records in (rows, list(reversed(rows))):
            winners, _ = self.choose(records)
            self.assertEqual(set(winners.values()), {min(options)})

    def test_invalid_training_validation_or_support(self):
        for change in (dict(group="D"), dict(outer="A"), dict(training=["A", "B", "C"]),
                       dict(training=["B", "C", "D"]), dict(training=["B"]),
                       dict(training=["B", "B", "C"]), dict(paths=2), dict(peak=2.1),
                       dict(paths=0), dict(paths=-1), dict(local=np.nan), dict(peak=None),
                       dict(penalty=0), dict(alpha=1.5), dict(tile=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.choose([dict(self.rows[0], **change)] + self.rows[1:])
        for subset in ([], self.rows[1:], self.rows + self.rows[:1],
                       [r for r in self.rows if r["group"] != "C"]):
            with self.assertRaises(ValueError):
                self.choose(subset)

    def test_predictions_depend_only_on_training_groups(self):
        rng = np.random.default_rng(7)
        xy = np.indices((3, 4)).reshape(2, -1).T
        labels = np.where(xy[:, 1] < 2, -1, 1)
        ij = edges(xy, "square")
        x = {g: rng.normal(size=(len(xy), 4)) for g in self.groups}
        y = {g: rng.normal(size=(len(xy), 2)) for g in self.groups}

        def run():
            rows = []
            for g in self.groups[:-1]:
                train = sorted(set(self.groups) - {"D", g})
                fit = fit_ridge(np.vstack([x[p] for p in train]), np.vstack([y[p] for p in train]))
                val = ValidationSection(y[g], xy, labels, grid="square", epithelial=[0], stromal=[1])
                for a in (0, .25, .5, .75, 1):
                    prediction = smooth(fit.predict(x[g]), ij, a)
                    rows.append(dict(outer="D", training=train, group=g, slide=0,
                                     tile=1., penalty=.1, alpha=a, **val.scores(prediction)))
            return self.choose(rows)

        result = run()
        x["D"] *= -1
        y["D"] *= -1
        self.assertEqual(result, run())
        self.assertEqual(len(result[1]), 5)


if __name__ == "__main__":
    unittest.main()
