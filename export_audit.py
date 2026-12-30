"""Check a Keras export summary against the original blood cell output map."""

import argparse
import ast
import re
from pathlib import Path

from pr_audit import ROOT, audit, read

SIGNATURE = ROOT / "export_signature.txt"
# Restrict the parser to the one-input, one-output endpoint logged in Colab.
FORMAT = re.compile(
    r"\* Endpoint 'serve'\s+args_0 \(POSITIONAL_ONLY\):\s*"
    r"TensorSpec\(shape=\(None, 224, 224, 3\), dtype=tf.float32, name=(?:'[^']*'|None)\)"
    r"\s+Output Type:\s+TensorSpec\(shape=\(None, (\d+)\), dtype=tf.float32, name=None\)"
)


def output_width(text):
    """Accept the four-line endpoint excerpt or a single complete export log."""
    if text.count("* Endpoint") != 1:
        raise ValueError("Expected a single logged endpoint")
    excerpt = text[text.index("* Endpoint") :].split("Captures:", 1)[0].strip()
    match = FORMAT.fullmatch(excerpt)
    if not match:
        raise ValueError("Unexpected serve input, output or log format")
    return int(match[1])


def repository_map():
    """Read the declared label order without loading TensorFlow or any model."""
    tree = ast.parse((ROOT / "experiment.py").read_text(encoding="utf-8"))
    data = {
        s.targets[0].id: ast.literal_eval(s.value)
        for s in tree.body
        if isinstance(s, ast.Assign)
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id in {"LABELS", "ORIGINAL"}
    }
    return data["LABELS"], data["ORIGINAL"]


def review(text, metrics, curves):
    width = output_width(text)
    columns = audit(curves, metrics)
    labels, expected = repository_map()
    if width != metrics["outputs"] or width != 18:
        raise ValueError("Expected the original 18-output model")
    if tuple(metrics["labels"]) != labels or tuple(columns) != expected:
        raise ValueError("Label order or output indices differ from the reference")
    test = metrics["test"]
    matrix = test["matrix"]
    size = len(columns)
    if len(matrix) != size or any(len(row) != size + 1 for row in matrix):
        raise ValueError("Expected eight cell columns and one unmapped column")
    if any(type(n) is not int or n < 0 for row in matrix for n in row):
        raise ValueError("Invalid count")
    if sum(row[-1] for row in matrix) or test["rejected"]:
        raise ValueError("Cannot assign unmapped winners to original indices")
    if sum(matrix[i][i] for i in range(size)) != test["correct"]:
        raise ValueError("Inconsistent diagonal total")
    result = []
    for i, (label, index) in enumerate(zip(labels, columns)):
        result.append(
            {
                "label": label,
                "index": index,
                "winners": sum(row[i] for row in matrix),
                "correct": matrix[i][i],
                "omitted": index >= size,
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, default=SIGNATURE)
    args = parser.parse_args()
    try:
        rows = review(
            args.log.read_text(encoding="utf-8"),
            read("metrics.json"),
            read("pr_areas.json"),
        )
    except OSError:
        parser.error("Could not read local audit inputs")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print("Label           Index  Winners  Correct  First eight")
    for r in rows:
        state = "omitted" if r["omitted"] else "kept"
        print(
            f"{r['label']:15} {r['index']:5} {r['winners']:8} {r['correct']:8}  {state}"
        )
    for key in ("winners", "correct"):
        lost = sum(r[key] for r in rows if r["omitted"])
        total = sum(r[key] for r in rows)
        print(
            f"Original {key} outside columns 0-7: {lost:,} of {total:,} ({lost / total:.2%})"
        )


if __name__ == "__main__":
    main()
