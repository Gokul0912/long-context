"""Re-score saved retrieval answers without re-running the model.

Reads answers.csv (rotated study) or retrieval.csv (context study) in each result
directory and writes rescored.csv and rescored-summary.csv beside it. The original
files are left unchanged.
"""
import argparse
import ast
import csv
import json
from collections import defaultdict
from pathlib import Path

from context_study import score

POSITION = {"0.1": "start", "0.5": "middle", "0.9": "end"}


def parse_gold(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)  # older retrieval.csv files wrote a Python list


def rescore(directory):
    source = next((directory / n for n in ("answers.csv", "retrieval.csv")
                   if (directory / n).exists()), None)
    if source is None:
        raise SystemExit(f"{directory}: no answers.csv or retrieval.csv")
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output = []
    for row in rows:
        original = row.pop("correct", None)
        row = {key: value for key, value in row.items()
               if key not in ("exact", "contains", "f1", "answer_words")}
        row.setdefault("position", POSITION.get(row.get("evidence_fraction", ""), ""))
        row.update(score(row["answer"], parse_gold(row["gold"])))
        if original is not None:
            row["original_correct"] = original
        output.append(row)

    groups = defaultdict(list)
    for row in output:
        groups[(row["kv"], int(row["context"]), row["position"])].append(row)
    summary = [{"kv": kv, "context": context, "position": position, "questions": len(group),
                "original_correct": sum(r.get("original_correct") == "True" for r in group),
                "exact": sum(r["exact"] for r in group),
                "contains": sum(r["contains"] for r in group),
                "mean_f1": round(sum(r["f1"] for r in group) / len(group), 3)}
               for (kv, context, position), group in sorted(groups.items())]

    for name, data in (("rescored.csv", output), ("rescored-summary.csv", summary)):
        with (directory / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    for directory in parser.parse_args().directories:
        print(f"== {directory}")
        for row in rescore(directory):
            print("  {kv:5} {context:>6} {position:6}  n={questions}  old={original_correct}"
                  "  exact={exact}  contains={contains}  F1={mean_f1}".format(**row))


if __name__ == "__main__":
    main()
