"""Numerical and grouping checks for the public readout functions."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from spatialresbench.models import fit_knn, fit_pcr, fit_ridge, select_model


class LinearTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(312)
        self.x = rng.normal(size=(24, 5)) * np.arange(1, 6) + 3
        self.y = rng.normal(size=(24, 3)) + np.array([10., 8., 12.])
        self.query = rng.normal(size=(7, 5))

    def test_ridge_matches_augmented_least_squares(self):
        x, y = self.x, self.y
        for standardize in (False, True):
            with self.subTest(standardize=standardize):
                scale = x.std(0) if standardize else 1.
                a = (x - x.mean(0)) / scale
                lam = .3 * np.sum(a * a) / a.shape[1]
                aug = np.vstack([a, np.sqrt(lam) * np.eye(a.shape[1])])
                target = np.vstack([y - y.mean(0), np.zeros((5, 3))])
                coef = np.linalg.lstsq(aug, target, rcond=None)[0]
                expected = (self.query - x.mean(0)) / scale @ coef + y.mean(0)
                model = fit_ridge(x, y, .3, standardize=standardize)
                assert_allclose(model.predict(self.query), expected, atol=1e-12)
                assert_allclose(model.predict(x.mean(0, keepdims=True)), y.mean(0, keepdims=True))

    def test_pcr_matches_singular_value_decomposition(self):
        x, y = self.x, self.y
        u, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
        for k in (1, 3, 5):
            with self.subTest(components=k):
                beta = (vt[:k].T / s[:k]) @ u[:, :k].T @ y
                expected = (self.query - x.mean(0)) @ beta + y.mean(0)
                assert_allclose(fit_pcr(x, y, k).predict(self.query), expected, atol=1e-12)

    def test_training_inputs_are_preserved_and_query_groups_are_independent(self):
        initial_x, initial_y = self.x.copy(), self.y.copy()
        for model in (fit_ridge(self.x, self.y[:, 0]), fit_pcr(self.x, self.y[:, 0], 2)):
            one = model.predict(self.query[:1])
            self.assertEqual(one.shape, (1, 1))
            assert_allclose(one, model.predict(self.query)[:1])
            with self.assertRaises(ValueError):
                model.predict(self.query[:, 1:])
        assert_array_equal(self.x, initial_x)
        assert_array_equal(self.y, initial_y)

    def test_degenerate_features_and_invalid_parameters(self):
        x = np.column_stack([self.x[:, 0], self.x[:, 0], np.full(len(self.x), .1)])
        self.assertTrue(np.isfinite(fit_ridge(x, self.y).predict(x)).all())
        with self.assertRaises(ValueError):
            fit_ridge(x, self.y, standardize=True)
        for penalty in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                fit_ridge(self.x, self.y, penalty)
        for k in (0, 2, 4, 1.3, True):
            with self.assertRaises(ValueError):
                fit_pcr(x, self.y, k)
        with self.assertRaises(ValueError):
            fit_ridge(self.x, self.y[1:])
        with self.assertRaises(ValueError):
            fit_pcr(self.x, np.full(len(self.x), np.nan), 1)


class NeighbourTests(unittest.TestCase):
    def test_exhaustive_cosine_with_multiple_batches(self):
        rng = np.random.default_rng(521)
        x = rng.normal(size=(140, 8))
        y = rng.normal(size=(140, 2))
        q = rng.normal(size=(9, 8))
        similarity = (q @ x.T) / np.outer(np.linalg.norm(q, axis=1), np.linalg.norm(x, axis=1))
        order = np.argsort(-similarity, axis=1, kind="stable")
        for k in (1, 32, 128, len(x)):
            with self.subTest(k=k):
                expected = y[np.sort(order[:, :k], axis=1)].mean(axis=1)
                for size in (1, 3, 128):
                    pred = fit_knn(x, y, k, batch_size=size).predict(q)
                    assert_allclose(pred, expected, atol=1e-14)

    def test_cutoff_ties_prefer_earlier_training_rows(self):
        x = np.array([[1., 0], [3., 0], [0., 1], [2., 0], [4., 0]])
        y = np.array([2., 6., 100., 20., 50.])
        model = fit_knn(x, y, k=2)
        x[:] = 0
        y[:] = 0
        assert_array_equal(model.predict([[7., 0], [0., 1]]), [[4.], [51.]])

    def test_invalid_neighbour_inputs(self):
        x, y = np.eye(3), np.ones(3)
        for k in (0, 4, 1.5, True):
            with self.assertRaises(ValueError):
                fit_knn(x, y, k)
        with self.assertRaises(ValueError):
            fit_knn(x, y, 1, batch_size=0)
        with self.assertRaises(ValueError):
            fit_knn(np.zeros_like(x), y, 1)
        with self.assertRaises(ValueError):
            fit_knn(x, y, 1).predict([[0, 0, 0]])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(model=name, group=g, slide=s, section_r=whole, adjacent_r=adj)
            for name, whole, values in (("A", .9, [1., 1., 0.]), ("B", .5, [.6, .6, .6]))
            for (g, s), adj in zip([("P1", 1), ("P1", 2), ("P2", 1)], values)
        ]

    def test_equal_patient_weighting_changes_the_winner(self):
        winner, means = select_model(iter(self.rows), held_out_groups=["P3"])
        self.assertEqual(winner, "B")
        self.assertEqual(means, {"A": .5, "B": .6})
        self.assertEqual(select_model(self.rows, "section_r")[0], "A")

    def test_exact_tie_uses_candidate_name(self):
        rows = [dict(model=k, group=1, adjacent_r="0.75") for k in ("z", "a")]
        self.assertEqual(select_model(rows)[0], "a")

    def test_forbidden_groups_and_unmatched_support(self):
        with self.assertRaises(ValueError):
            select_model(self.rows, held_out_groups="P1")
        for rows in ([], self.rows[:-1], self.rows + self.rows[:1],
                     [dict(model="A", group=0, adjacent_r=float("nan"))],
                     [dict(model="A", group=0, adjacent_r=.1),
                      dict(model="A", group=0, slide=2, adjacent_r=.2)]):
            with self.assertRaises(ValueError):
                select_model(rows)
        with self.assertRaises(ValueError):
            select_model(self.rows, metric="missing")


if __name__ == "__main__":
    unittest.main()
