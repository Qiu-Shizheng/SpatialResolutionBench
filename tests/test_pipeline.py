"""Integration tests for the synthetic patient-held-out example."""

import csv
import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean
import unittest
from unittest.mock import patch

import numpy as np

from spatialresbench.maps import scores, smooth
from spatialresbench.models import fit_ridge

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "nested.py"
SPEC = importlib.util.spec_from_file_location("nested", EXAMPLE)
nested = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nested)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.patients = nested.simulate()

    def test_group_isolation_and_full_inner_grid(self):
        training = {p: s for p, s in self.patients.items() if p != "P1"}
        with patch.object(nested, "fit", wraps=nested.fit) as fit:
            rows = nested.validation_scores(training)
        self.assertEqual(len(rows), 20 * sum(map(len, training.values())))
        self.assertEqual(len(fit.call_args_list), 4 * len(training))
        for i, patient in enumerate(training):
            for call in fit.call_args_list[4*i:4*i+4]:
                self.assertEqual(set(call.args[0]), set(training) - {patient})
            for slide in range(len(training[patient])):
                models = [r["model"] for r in rows
                          if r["group"] == patient and r["slide"] == slide]
                self.assertCountEqual(models, list(nested.CANDIDATES))
        self.assertEqual(set(nested.WEIGHTS), {0, .25, .5, .75, 1})

    def test_reversing_test_targets_preserves_both_choices(self):
        original = nested.evaluate_fold(self.patients, "P2")
        changed = dict(self.patients)
        changed["P2"] = [s._replace(expression=-s.expression) for s in changed["P2"]]
        flipped = nested.evaluate_fold(changed, "P2")
        for a, b in zip(original, flipped):
            for key in ("criterion", "penalty", "weight", "validation_score"):
                self.assertEqual(a[key], b[key])
            self.assertAlmostEqual(a["section_r"], -b["section_r"])
            self.assertAlmostEqual(a["adjacent_r"], -b["adjacent_r"])
            self.assertAlmostEqual(a["ordering"] + b["ordering"], 1.)

    def test_inner_means_and_outer_refit(self):
        training = {p: s for p, s in self.patients.items() if p != "P4"}
        validation = nested.validation_scores(training)
        slides = [s for group in training.values() for s in group]
        x = np.vstack([s.features for s in slides])
        y = np.vstack([s.expression for s in slides])
        for result in nested.evaluate_fold(self.patients, "P4"):
            metric = result["criterion"]
            means = {
                candidate: fmean(fmean(r[metric] for r in validation
                                       if r["group"] == p and r["model"] == candidate)
                                 for p in training)
                for candidate in nested.CANDIDATES
            }
            best = min(means, key=lambda key: (-means[key], key))
            self.assertEqual(nested.CANDIDATES[best], (result["penalty"], result["weight"]))
            self.assertAlmostEqual(result["validation_score"], means[best])
            model = fit_ridge(x, y, result["penalty"])
            expected = []
            for slide in self.patients["P4"]:
                raw = model.predict(slide.features)
                pred = smooth(raw, slide.pairs, result["weight"])
                expected.append(scores(slide.expression, pred, slide.pairs))
            for name in ("section_r", "adjacent_r", "ordering"):
                self.assertAlmostEqual(result[name], fmean(r[name] for r in expected))

    def test_csv_has_two_complete_rows_per_patient(self):
        out = io.StringIO()
        with redirect_stdout(out):
            nested.main()
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 2 * len(self.patients))
        for patient, slides in self.patients.items():
            pair = [r for r in rows if r["patient"] == patient]
            self.assertCountEqual([r["criterion"] for r in pair], ["section_r", "adjacent_r"])
            for r in pair:
                self.assertEqual(int(r["sections"]), len(slides))
                self.assertIn(float(r["penalty"]), nested.PENALTIES)
                self.assertIn(float(r["weight"]), nested.WEIGHTS)
                for score in ("validation_score", "section_r", "adjacent_r"):
                    self.assertTrue(-1 <= float(r[score]) <= 1)
                self.assertTrue(0 <= float(r["ordering"]) <= 1)


if __name__ == "__main__":
    unittest.main()
