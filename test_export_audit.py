import unittest

from export_audit import SIGNATURE, output_width, read, review


class ExportAudit(unittest.TestCase):
    def setUp(self):
        self.text = SIGNATURE.read_text(encoding="utf-8")
        self.metrics = read("metrics.json")
        self.curves = read("pr_areas.json")

    def rows(self):
        return review(self.text, self.metrics, self.curves)

    def test_signature(self):
        self.assertEqual(output_width(self.text), 18)

    def test_total(self):
        rows = self.rows()
        self.assertEqual(sum(r["winners"] for r in rows), 2572)
        self.assertEqual(sum(r["correct"] for r in rows), 2363)

    def test_omitted_winners(self):
        missing = [r for r in self.rows() if r["omitted"]]
        self.assertEqual([r["index"] for r in missing], [9, 10, 11, 12])
        self.assertEqual(sum(r["winners"] for r in missing), 1239)
        self.assertEqual(sum(r["correct"] for r in missing), 1151)

    def test_reject_mismatched_inputs(self):
        for before, after in [
            ("224", "18"),
            ("float32", "float16"),
            ("None, 18", "None, 8"),
            ("serve", "serving_default"),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                review(self.text.replace(before, after), self.metrics, self.curves)

    def test_reject_multiple_exports(self):
        with self.assertRaises(ValueError):
            output_width(self.text * 2)

    def test_reject_permuted_labels(self):
        a, b = self.curves["classes"]["basophil"], self.curves["classes"]["platelet"]
        a["column"], b["column"] = b["column"], a["column"]
        with self.assertRaisesRegex(ValueError, "indices"):
            self.rows()

    def test_reject_unmapped_winners(self):
        row = self.metrics["test"]["matrix"][0]
        row[1], row[-1] = row[-1], row[1]
        with self.assertRaisesRegex(ValueError, "unmapped"):
            self.rows()

    def test_reject_inconsistent_total(self):
        self.metrics["test"]["correct"] -= 1
        with self.assertRaisesRegex(ValueError, "diagonal"):
            self.rows()
