import ast
import unittest

from pr_audit import ROOT, area, audit, read


class CurveAudit(unittest.TestCase):
    def setUp(self):
        self.saved = read("pr_areas.json")
        self.metrics = read("metrics.json")

    def test_mapping_matches_original_checkpoint(self):
        tree = ast.parse((ROOT / "experiment.py").read_text(encoding="utf-8"))
        constants = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("LABELS", "ORIGINAL")
        }
        self.assertEqual(tuple(self.metrics["labels"]), constants["LABELS"])
        self.assertEqual(audit(self.saved, self.metrics), constants["ORIGINAL"])

    def test_support(self):
        self.assertEqual(self.saved["test_images"], 2572)
        self.assertEqual(self.saved["no_positive_warnings"], 10)
        self.assertEqual(
            sum(c["support"] for c in self.saved["classes"].values()), 2572
        )

    def test_rounded_ones_have_errors(self):
        for label in ("eosinophil", "platelet"):
            item = self.saved["classes"][label]
            self.assertEqual(item["pr_auc"], 1.0)
            i = self.metrics["labels"].index(label)
            self.assertLess(self.metrics["test"]["matrix"][i][i], item["support"])

    def test_reject_duplicate(self):
        self.saved["classes"]["ig"]["column"] = 1
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(self.saved, self.metrics)

    def test_reject_missing_support(self):
        self.saved["classes"]["ig"]["support"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            audit(self.saved, self.metrics)

    def test_reject_wrong_split(self):
        self.metrics["test"] = self.metrics["distinct_test"]
        with self.assertRaisesRegex(ValueError, "test split"):
            audit(self.saved, self.metrics)

    def test_undefined_curve(self):
        with self.assertRaisesRegex(ValueError, "support"):
            area([False, True], [0, 1], [2572, 0])

    def test_integration_on_grouped_decisions(self):
        # Exercise the integration formula on actual hard-decision counts.
        # These two-level decisions cannot recover the original score curves.
        matrix = self.metrics["test"]["matrix"]
        for i, row in enumerate(matrix):
            tp = row[i]
            fp = sum(r[i] for r in matrix) - tp
            fn = sum(row) - tp
            n = self.metrics["test"]["n"]
            tn = n - tp - fp - fn
            p, r, base = tp / (tp + fp), tp / (tp + fn), (tp + fn) / n
            expected = ((1 - r) * (base + p) + r * (p + 1)) / 2
            self.assertAlmostEqual(
                area([True, False, True, False], [1, 1, 0, 0], [tp, fp, fn, tn]),
                expected,
            )
