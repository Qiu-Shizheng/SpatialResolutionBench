"""Synthetic checks of sliding windows, orientation and patient resampling."""

import unittest

from spatialresbench.windows import evaluate_windows, summarize_windows


def path(patient="P", slide="A", step=(0, 1), grid="square", reverse=False):
    measured = [0, 1, 4, 12, 15, 16]
    if reverse:
        measured.reverse()
    return [
        dict(cohort="demo", patient=patient, slide=slide, grid=grid,
             row=i * step[0], col=i * step[1], label=-1 if i < 3 else 1,
             rna=measured[i], section=measured[i], local=0.0, extra=i * i)
        for i in range(6)
    ]


def first(rows, **conditions):
    return next(r for r in rows if all(r[k] == v for k, v in conditions.items()))


class WindowTests(unittest.TestCase):
    def test_three_windows_and_two_references(self):
        records, audit = evaluate_windows(path(), ["section", "extra"])
        self.assertEqual((audit[0]["parents"], audit[0]["windows"]), (1, 3))
        self.assertEqual([r["window"] for r in records], ["SSST", "SSTT", "STTT"])
        self.assertEqual([r["annotation_edge"] for r in records], ["3", "2", "1"])
        self.assertEqual([r["centre_edge"] for r in records], ["2"] * 3)
        self.assertEqual([r["rna_edge"] for r in records], ["3", "2", "1"])
        self.assertEqual([r["extra_distance"] for r in records], [0, 1, 2])
        self.assertTrue(all(r["section_match"] == 1 for r in records))
        self.assertNotIn("local_match", records[0])

    def test_held_out_target_can_move(self):
        rows = path()
        for i, row in enumerate(rows):
            row["rna"] = i * i
        records, _ = evaluate_windows(rows)
        self.assertEqual([r["rna_edge"] for r in records], ["3", "3", "3"])
        self.assertEqual([r["annotation_distance"] for r in records], [0, 1, 2])

    def test_orientations_and_repeated_slide_names(self):
        for step, grid in [((0, -1), "square"), ((1, 0), "square"), ((1, -1), "hex"),
                           ((0, 2), "hex"), ((-1, -1), "hex")]:
            with self.subTest(step=step):
                rows = path(step=step, grid=grid) + path("Q", step=step, grid=grid)
                records, audit = evaluate_windows(reversed(rows))
                self.assertEqual(len(records), 6)
                self.assertEqual([a["parents"] for a in audit], [1, 1])
                self.assertEqual((records[0]["dr"], records[0]["dc"]), step)

    def test_missing_site_and_ambiguity(self):
        rows = path()
        rows[1]["label"] = 0
        records, audit = evaluate_windows(rows + path("Q")[1:])
        self.assertFalse(records)
        self.assertEqual([a["parents"] for a in audit], [0, 0])
        self.assertEqual(summarize_windows(records), ([], [], []))

    def test_ties_and_single_patient(self):
        rows = path()
        for row in rows:
            row["rna"] = 0
        records, _ = evaluate_windows(rows)
        self.assertEqual(records[0]["rna_edge"], "1,2,3")
        self.assertAlmostEqual(records[0]["local_match"], 1 / 3)
        self.assertAlmostEqual(records[0]["local_distance"], 8 / 9)
        patients, cohorts, diffs = summarize_windows(records)
        self.assertEqual((len(patients), len(cohorts), len(diffs)), (10, 10, 60))
        self.assertTrue(all(d["p025"] is None and d["p975"] is None for d in diffs))

    def test_paired_intervals_use_patients(self):
        rows = path() + path(slide="B") + path("Q")
        for row in rows:
            if row["patient"] == "Q":
                row["section"] = row["col"] ** 2
        records, _ = evaluate_windows(rows, ["section"])
        patients, cohorts, diffs = summarize_windows(records)
        target = dict(window="offcentre", metric="distance")
        self.assertEqual(first(patients, patient="P", **target)["section"], 0)
        self.assertEqual(first(patients, patient="Q", **target)["section"], 1)
        avg = first(cohorts, **target)
        self.assertEqual((avg["n"], avg["parents"], avg["windows"]), (2, 3, 6))
        self.assertEqual(avg["section"], 0.5)
        effect = first(diffs, baseline="annotation", comparison="section", **target)
        self.assertEqual(effect["delta"], 0.5)
        self.assertAlmostEqual(effect["p025"], 0.0375)
        self.assertAlmostEqual(effect["p975"], 0.9625)

    def test_invalid_rows(self):
        for change in [dict(grid="hex"), dict(row=1.5), dict(label=3),
                       dict(rna=float("nan")), dict(local=float("inf")), dict(local=None)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rows = path()
                rows[2].update(change)
                evaluate_windows(rows)
        with self.assertRaises(ValueError):
            evaluate_windows(path() * 2)
        for names in ["local", [], ["annotation"], ["section", "section"], ["unknown"]]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                evaluate_windows(path(), names)

    def test_repeated_and_missing_windows(self):
        records, _ = evaluate_windows(path())
        for broken in [records + records, records[1:]]:
            with self.assertRaises(ValueError):
                summarize_windows(broken)


if __name__ == "__main__":
    unittest.main()
