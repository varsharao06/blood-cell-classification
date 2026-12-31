"""Compare label-pair error counts using validation order, without image access."""

import json
from itertools import combinations, groupby
from pathlib import Path

METRICS = Path(__file__).with_name("metrics.json")
LABELS = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "ig",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)


def counts(data, split):
    report = data[split]
    m = report["matrix"]
    n = len(LABELS)
    if len(m) != n or any(len(row) != n + 1 for row in m):
        raise ValueError("Expected eight label columns plus the reject column")
    if any(type(x) is not int or x < 0 for row in m for x in row):
        raise ValueError("Invalid count")
    if sum(row[-1] for row in m) or report["rejected"] != 0:
        raise ValueError("Unmapped outputs require separate accounting")
    if (
        sum(map(sum, m)) != report["n"]
        or sum(m[i][i] for i in range(n)) != report["correct"]
    ):
        raise ValueError("Inconsistent totals")
    for label, row in zip(LABELS, m):
        if sum(row) != report["per_class"][label]["support"]:
            raise ValueError("Inconsistent class support")
    return {
        (LABELS[i], LABELS[j]): m[i][j] + m[j][i] for i, j in combinations(range(n), 2)
    }


def audit(data, distinct=False):
    if tuple(data["labels"]) != LABELS:
        raise ValueError("Check the saved label order")
    prefix = "distinct_" if distinct else ""
    val = counts(data, prefix + "validation")
    test = counts(data, prefix + "test")
    ordered = sorted(val, key=lambda p: (-val[p], p))
    groups = []
    selected = []
    for _, group in groupby(ordered, key=val.get):
        # Keep a tie together. Test counts never determine inclusion.
        selected.extend(group)
        groups.append(
            {
                "pairs": len(selected),
                "validation": sum(val[p] for p in selected),
                "test": sum(test[p] for p in selected),
            }
        )
    return {
        "validation_errors": sum(val.values()),
        "test_errors": sum(test.values()),
        "ranking": [
            {"labels": p, "validation": val[p], "test": test[p]} for p in ordered
        ],
        "cumulative": groups,
    }


if __name__ == "__main__":
    record = json.loads(METRICS.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {"original": audit(record), "distinct": audit(record, True)}, indent=2
        )
    )
