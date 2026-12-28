from pathlib import Path
import json
import unittest
import numpy as np
from experiment import (ARCHIVE, LABELS, ORIGINAL, WEIGHTS, ZipFile, batches,
                        decode, get_data, load_model, split_data)

ROOT = Path(__file__).parent
REPORT = json.loads((ROOT / "metrics.json").read_text())


class ReportTests(unittest.TestCase):
    def test_counts(self):
        sizes = [sum(REPORT["counts"][s].values()) for s in ("train", "validation", "test")]
        self.assertEqual(sizes, [11959, 2561, 2572])
        self.assertEqual(tuple(REPORT["labels"]), LABELS)
        self.assertEqual(sum(REPORT["distinct_counts"].values()), 17075)

    def test_scores_from_counts(self):
        for key in ("validation", "test", "distinct_test", "distinct_validation"):
            r = REPORT[key]
            cm = np.asarray(r["matrix"])
            self.assertEqual(cm.shape, (8, 9))
            self.assertEqual(cm.sum(), r["n"])
            self.assertEqual(np.trace(cm), r["correct"])
            self.assertEqual(cm[:, -1].sum(), r["rejected"])
            self.assertAlmostEqual(np.trace(cm) / cm.sum(), r["accuracy"])
            f1 = 2 * cm.diagonal() / (cm.sum(axis=1) + cm[:, :8].sum(axis=0))
            self.assertAlmostEqual(f1.mean(), r["macro_f1"])

    def test_colab_validation(self):
        log = json.loads((ROOT / "colab_history.json").read_text())
        self.assertEqual(len(log), 10)
        self.assertEqual(round(REPORT["validation"]["accuracy"], 4), log[-1]["val_accuracy"])

    def test_original_order(self):
        self.assertEqual(dict(zip(LABELS, ORIGINAL)),
                         {"basophil": 1, "eosinophil": 5, "erythroblast": 6, "ig": 7,
                          "lymphocyte": 9, "monocyte": 10, "neutrophil": 11, "platelet": 12})

    def test_no_saved_outputs(self):
        nb = json.loads((ROOT / "experiment.ipynb").read_text())
        self.assertFalse(any(c.get("outputs") or c.get("attachments") for c in nb["cells"]))


@unittest.skipUnless(ARCHIVE.exists(), "Download the public archive first")
class ImageTests(unittest.TestCase):
    def test_split_counts_and_names(self):
        with ZipFile(get_data()) as z:
            parts = split_data(z)
            names = []
            for part, rows in parts.items():
                names.extend(n for n, _ in rows)
                counts = np.bincount([i for _, i in rows])
                self.assertEqual(dict(zip(LABELS, counts)), REPORT["counts"][part])
            self.assertEqual(len(set(names)), 17092)

    def test_final_batch(self):
        with ZipFile(ARCHIVE) as z:
            rows = split_data(z)["test"][-33:]
            self.assertEqual([len(x) for x, _ in batches(z, rows)], [32, 1])

    @unittest.skipUnless(WEIGHTS.exists(), "Requires original checkpoint")
    def test_original_scores_are_preserved(self):
        model = load_model(True, WEIGHTS)
        with ZipFile(ARCHIVE) as z:
            rows = split_data(z)["test"]
            selected = [next(r for r in rows if r[1] == k) for k in range(8)]
            x, _ = next(batches(z, selected))
            scores = model(x, training=False).numpy()
            winner, cells = decode(scores)
            np.testing.assert_array_equal(cells, scores[:, ORIGINAL])
            for i, col in enumerate(scores.argmax(axis=1)):
                self.assertEqual(winner[i], ORIGINAL.index(col) if col in ORIGINAL else 8)


if __name__ == "__main__":
    unittest.main()
