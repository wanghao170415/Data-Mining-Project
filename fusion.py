"""Combine two evidence views with equal-weight probability averaging."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from evaluate import SEED, classification_metrics, indexed, paired_intervals
from prepare import write_rows


BRANCHES = ("bm25_20", "monot5_20")
LABEL_ORDER = ("NOT_ACCURATE", "IRRELEVANT", "ACCURATE")


def fuse(predictions, split):
    left, right = [indexed(predictions / f"{split}_{name}.jsonl") for name in BRANCHES]
    if left.keys() != right.keys():
        raise ValueError("Branch predictions cover different sample IDs")
    rows = []
    for key, bm in left.items():
        mono = right[key]
        if bm["reference"] != mono["reference"]:
            raise ValueError(f"Mismatched reference for {key}")
        for name, branch in zip(BRANCHES, (bm, mono)):
            probs = branch["probabilities"]
            if (branch["condition"] != name or set(probs) != set(LABEL_ORDER)
                    or not all(0 <= p <= 1 for p in probs.values())
                    or not math.isclose(sum(probs.values()), 1, abs_tol=1e-5)):
                raise ValueError(f"Invalid probabilities or condition for {key}/{name}")
        probs = {label: (bm["probabilities"][label] + mono["probabilities"][label]) / 2
                 for label in LABEL_ORDER}
        rows.append({
            "id": key, "reference": bm["reference"], "condition": "fusion",
            "label": max(LABEL_ORDER, key=probs.get), "probabilities": probs,
            "branch_labels": {name: row["label"] for name, row in zip(BRANCHES, (bm, mono))},
            "branch_sids": {name: [s["sid"] for s in row["evidence"]]
                            for name, row in zip(BRANCHES, (bm, mono))},
            "estimated_seconds": (mono["retrieval_seconds"] + mono["classification_seconds"]
                                  + bm["classification_seconds"]),
        })
    return rows


def score(rows, gold):
    if {r["id"] for r in rows} != gold.keys():
        raise ValueError("Gold and predictions must have identical IDs")
    summary, comparisons = {}, {}
    paired = {}
    for name in (*BRANCHES, "fusion"):
        paired[name] = [
            {"id": r["id"], "reference": r["reference"], "gold": gold[r["id"]]["label"],
             "pred": r["label"] if name == "fusion" else r["branch_labels"][name],
             "retrieval": None} for r in rows
        ]
        summary[name] = classification_metrics(Counter((s["gold"], s["pred"]) for s in paired[name]))
    for branch in BRANCHES:
        pairs = list(zip(paired[branch], paired["fusion"]))
        comparisons[branch] = {
            "delta_macro_f1": summary["fusion"]["macro_f1"] - summary[branch]["macro_f1"],
            "delta_micro_f1": summary["fusion"]["micro_f1"] - summary[branch]["micro_f1"],
            "ci95": paired_intervals(paired[branch], paired["fusion"]),
            "corrected": sum(a["pred"] != a["gold"] == b["pred"] for a, b in pairs),
            "regressed": sum(a["pred"] == a["gold"] != b["pred"] for a, b in pairs),
        }
    return {"conditions": summary, "fusion_minus_branch": comparisons,
            "branch_disagreements": sum(len(set(r["branch_labels"].values())) > 1 for r in rows),
            "mean_estimated_seconds": mean(r["estimated_seconds"] for r in rows),
            "bootstrap_seed": SEED, "bootstrap_repetitions": 2000}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    for name in ("predictions", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = fuse(args.predictions, args.split)
    write_rows(args.output / f"{args.split}_fusion_predictions.jsonl", predictions)
    metrics = score(predictions, indexed(args.prepared / f"{args.split}_gold.jsonl"))
    report = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / f"{args.split}_fusion_metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)
