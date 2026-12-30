"""Check the saved blood cell precision–recall areas or recompute them privately."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def audit(saved, metrics):
    labels = metrics["labels"]
    classes = saved["classes"]
    n, width = saved["test_images"], saved["output_width"]
    if width != metrics["outputs"] or n != metrics["test"]["n"]:
        raise ValueError("Unexpected checkpoint dimensions or test split")
    if len(labels) != 8 or len(set(labels)) != 8 or set(labels) != set(classes):
        raise ValueError("Expected the eight supported cell labels")
    columns = [classes[label]["column"] for label in labels]
    if any(type(c) is not int or not 0 <= c < width for c in columns):
        raise ValueError("Invalid output column")
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate output column")
    if width - len(columns) != saved["no_positive_warnings"]:
        raise ValueError("Unexpected warning count")
    if saved["display_decimals"] != 2:
        raise ValueError("The figures only display two decimals")
    for i, label in enumerate(labels):
        item = classes[label]
        support = item["support"]
        if type(support) is not int or not 0 < support < n:
            raise ValueError("A PR curve requires both positive and negative examples")
        if support != metrics["counts"]["test"][label] or support != sum(
            metrics["test"]["matrix"][i]
        ):
            raise ValueError("Class support differs from the repository test set")
        area = item["pr_auc"]
        if (
            type(area) not in (float, int)
            or not 0 <= area <= 1
            or area != round(area, 2)
        ):
            raise ValueError("Invalid displayed area")
    if sum(item["support"] for item in classes.values()) != n:
        raise ValueError("Inconsistent support total")
    return tuple(columns)


def area(positive, scores, weights=None):
    """Trapezoidal area under a one-vs-rest precision–recall curve."""
    import numpy as np
    from sklearn.metrics import auc, precision_recall_curve

    truth = np.asarray(positive)
    values = np.asarray(scores)
    if truth.ndim != 1 or truth.shape != values.shape or truth.dtype.kind != "b":
        raise ValueError("Expected aligned boolean labels and scores")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid class scores")
    w = np.ones(len(truth)) if weights is None else np.asarray(weights)
    if w.shape != truth.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid weights")
    if not w[truth].sum() or not w[~truth].sum():
        raise ValueError("Each class needs positive and negative support")
    precision, recall, _ = precision_recall_curve(truth, values, sample_weight=w)
    return float(auc(recall, precision))


def recompute(archive_path, weights_path, saved, metrics):
    """Use the repository's original split, checkpoint and preprocessing locally."""
    import numpy as np

    import experiment as ex

    columns = audit(saved, metrics)
    if tuple(metrics["labels"]) != ex.LABELS or columns != ex.ORIGINAL:
        raise ValueError("Checkpoint mapping changed")
    ex.verify(archive_path, ex.ARCHIVE_HASH)
    model = ex.load_model(True, weights_path)
    with ZipFile(archive_path) as z:
        rows = ex.split_data(z)["test"]
        truth = np.array([label for _, label in rows])
        for i, label in enumerate(ex.LABELS):
            if np.count_nonzero(truth == i) != saved["classes"][label]["support"]:
                raise ValueError("Test set differs from the saved reference")
        raw = np.concatenate(
            [model(x, training=False).numpy() for x, _ in ex.batches(z, rows)]
        )
    if raw.shape != (len(rows), saved["output_width"]):
        raise ValueError("Unexpected score shape")
    _, cell_scores = ex.decode(raw)
    report = {}
    for i, label in enumerate(ex.LABELS):
        value = area(truth == i, cell_scores[:, i])
        report[label] = {
            "computed_pr_auc": value,
            "matches_display": round(value, 2) == saved["classes"][label]["pr_auc"],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if bool(args.archive) != bool(args.weights):
        parser.error("Provide both local files or neither")
    saved, metrics = read("pr_areas.json"), read("metrics.json")
    audit(saved, metrics)
    if args.archive:
        result = recompute(args.archive, args.weights, saved, metrics)
    else:
        result = {"source": "rounded notebook legend", "classes": saved["classes"]}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
