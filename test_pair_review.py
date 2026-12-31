"""Checks against the four archived classification matrices."""

import json
import unittest

from pair_review import METRICS, audit


class PairTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(METRICS.read_text(encoding="utf-8"))
        self.result = audit(self.data)

    def test_all_pairs(self):
        rows = self.result["ranking"]
        self.assertEqual(len({frozenset(row["labels"]) for row in rows}), 28)
        for key in ("validation", "test"):
            report = self.data[key]
            self.assertEqual(
                sum(row[key] for row in rows), report["n"] - report["correct"]
            )

    def test_leading_pair(self):
        row = self.result["ranking"][0]
        self.assertEqual(row["labels"], ("ig", "monocyte"))
        self.assertEqual((row["validation"], row["test"]), (23 + 22, 25 + 29))

    def test_four_pairs(self):
        self.assertEqual(
            self.result["cumulative"][3], {"pairs": 4, "validation": 113, "test": 115}
        )
        self.assertTrue(all("ig" in r["labels"] for r in self.result["ranking"][:4]))

    def test_test_order_is_not_used(self):
        rows = self.result["ranking"]
        self.assertEqual(rows[2]["test"], 13)
        self.assertEqual(rows[3]["test"], 19)
        self.data["test"] = self.data["validation"]
        self.assertEqual(
            [r["labels"] for r in rows],
            [r["labels"] for r in audit(self.data)["ranking"]],
        )

    def test_tied_counts(self):
        sizes = [g["pairs"] for g in self.result["cumulative"]]
        self.assertNotIn(7, sizes)
        self.assertIn(8, sizes)
        self.assertEqual(sizes[-1], 28)

    def test_repeated_pixels_excluded(self):
        self.assertEqual(self.result, audit(self.data, True))

    def test_rejected_output(self):
        self.data["test"]["matrix"][0][-1] += 1
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            audit(self.data)

    def test_bad_shape(self):
        self.data["test"]["matrix"][0].pop()
        with self.assertRaisesRegex(ValueError, "columns"):
            audit(self.data)

    def test_bad_counts(self):
        for value in (True, -1, 1.5):
            self.data["validation"]["matrix"][0][0] = value
            with self.assertRaisesRegex(ValueError, "Invalid"):
                audit(self.data)

    def test_swapped_labels(self):
        self.data["labels"].reverse()
        with self.assertRaisesRegex(ValueError, "label order"):
            audit(self.data)


if __name__ == "__main__":
    unittest.main()
