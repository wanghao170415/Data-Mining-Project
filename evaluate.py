"""Select retrieval parameters on Dev and evaluate frozen conditions on Test."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from conditions import BASELINE, condition_hits
from prepare import jsonl, write_rows


CLASSES = ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT")
KS = (1, 5, 10, 20)
SEED = 20261201


def ratio(num, den):
    return num / den if den else 0.0


def evidence_sample(sids, gold):
    positions = set(gold["gold_sids"])
    if not positions:
        return None
    hits = [len(positions.intersection(sids[:k])) for k in KS]
    rank = next((i for i, sid in enumerate(sids[:20], 1) if sid in positions), None)
    return {"size": len(positions), "hits": hits, "reciprocal_rank": 1 / rank if rank else 0.0}


def retrieval_metrics(samples):
    valid = [sample for sample in samples if sample is not None]
    if not valid:
        return {"annotated_samples": 0}
    output = {"annotated_samples": len(valid), "evidence_sentences": sum(r["size"] for r in valid)}
    for col, k in enumerate(KS):
        output[f"recall_at_{k}"] = mean(r["hits"][col] / r["size"] for r in valid)
        output[f"pooled_recall_at_{k}"] = ratio(sum(r["hits"][col] for r in valid),
                                                output["evidence_sentences"])
    output["mrr_at_20"] = mean(r["reciprocal_rank"] for r in valid)
    output["hit_at_20"] = mean(r["hits"][-1] > 0 for r in valid)
    return output


def classification_metrics(confusion):
    class_metrics = {}
    for label in CLASSES:
        tp = confusion[label, label]
        actual = sum(confusion[label, pred] for pred in (*CLASSES, "ABSTAIN"))
        predicted = sum(confusion[gold, label] for gold in CLASSES)
        class_metrics[label] = {
            "support": actual, "predicted": predicted,
            "precision": ratio(tp, predicted), "recall": ratio(tp, actual),
            "f1": ratio(2 * tp, actual + predicted),
        }
    total = sum(confusion.values())
    abstentions = sum(confusion[label, "ABSTAIN"] for label in CLASSES)
    correct = sum(confusion[label, label] for label in CLASSES)
    # In single-label classification over a closed label set, micro-F1 is accuracy.
    # Abstentions, if any, count as an incorrect output under both aggregations.
    return {
        "samples": total,
        "micro_f1": ratio(correct, total),
        "macro_f1": mean(r["f1"] for r in class_metrics.values()),
        "coverage": ratio(total - abstentions, total), "abstentions": abstentions,
        "per_class": class_metrics,
        "confusion": {gold: {pred: confusion[gold, pred] for pred in (*CLASSES, "ABSTAIN")}
                      for gold in CLASSES},
    }


def indexed(path):
    rows = jsonl(path)
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate case ID in {path}")
    return by_id


def dev_select(args):
    split = "dev"
    retrieval = indexed(args.retrieval / f"{split}_retrieval.jsonl")
    inputs = indexed(args.prepared / f"{split}_inputs.jsonl")
    gold = indexed(args.prepared / f"{split}_gold.jsonl")
    docs = {r["reference"]: r["sentences"] for r in jsonl(args.prepared / f"{split}_docs.jsonl")}
    if not (retrieval.keys() == inputs.keys() == gold.keys()):
        raise ValueError("Development inputs, retrieval results and gold must have identical IDs")
    choices = (2, 4, 6)
    conditions = (BASELINE, *(f"neighbor_{k}" for k in choices))
    per_condition = defaultdict(list)
    for key, row in inputs.items():
        for cond, hits, additions, _ in condition_hits(
            row, retrieval[key], docs[row["reference"]], conditions
        ):
            sids = [hit["sid"] for hit in hits]
            per_condition[cond].append(evidence_sample(sids, gold[key]))
    metrics = {cond: retrieval_metrics(items) for cond, items in per_condition.items()}
    selected = max(choices, key=lambda k: (metrics[f"neighbor_{k}"]["recall_at_20"], -k))
    return {"split": split, "conditions": metrics, "selected": f"neighbor_{selected}"}


def paired_intervals(first, second, repetitions=2000):
    # Resample reference articles, keeping all paired citations of a sampled article.
    data = defaultdict(lambda: [Counter(), Counter(), [], []])
    for a, b in zip(first, second):
        assert a["id"] == b["id"]
        stat = data[a["reference"]]
        stat[0][a["gold"], a["pred"]] += 1
        stat[1][b["gold"], b["pred"]] += 1
        if a["retrieval"] is not None:
            if b["retrieval"] is None:
                raise ValueError("Paired settings must share gold evidence")
            for container, row in zip(stat[2:4], (a, b)):
                sample = row["retrieval"]
                container.append(sample["hits"][-1] / sample["size"])
    keys = sorted(data)
    rng = random.Random(SEED)
    draws = defaultdict(list)
    for _ in range(repetitions):
        selected = rng.choices(keys, k=len(keys))
        confusion = [Counter(), Counter()]
        recalls = [[], []]
        for key in selected:
            a, b, ar, br = data[key]
            confusion[0].update(a)
            confusion[1].update(b)
            recalls[0].extend(ar)
            recalls[1].extend(br)
        am, bm = (classification_metrics(c) for c in confusion)
        draws["micro_f1"].append(bm["micro_f1"] - am["micro_f1"])
        draws["macro_f1"].append(bm["macro_f1"] - am["macro_f1"])
        if recalls[0]:
            draws["recall_at_20"].append(mean(recalls[1]) - mean(recalls[0]))
    return {metric: [sorted(values)[int(0.025 * len(values))],
                     sorted(values)[int(0.975 * len(values)) - 1]]
            for metric, values in draws.items()}


def evaluate(args):
    split = "test"
    gold = indexed(args.prepared / f"{split}_gold.jsonl")
    summary, rows_by_condition = {}, {}
    for cond in args.conditions:
        predictions = indexed(args.predictions / f"{split}_{cond}.jsonl")
        if predictions.keys() != gold.keys():
            raise ValueError(f"{cond}: predictions and gold IDs must match")
        rows = []
        for key in sorted(gold):
            outcome = predictions[key]
            target = gold[key]
            ids = [item["sid"] for item in outcome["evidence"]]
            rows.append({
                "id": key, "reference": outcome["reference"], "gold": target["label"],
                "fine_label": target["fine_label"], "pred": outcome.get("label", "ABSTAIN"),
                "gold_sids": target["gold_sids"], "retrieved_sids": ids,
                "matched_sids": sorted(set(ids) & set(target["gold_sids"])),
                "retrieval": evidence_sample(ids, target) if cond != "majority" else None,
            })
        rows_by_condition[cond] = rows
        summary[cond] = {
            "classification": classification_metrics(Counter((r["gold"], r["pred"]) for r in rows)),
            "retrieval": retrieval_metrics([r["retrieval"] for r in rows]),
            "mean_retrieval_seconds": mean(r["retrieval_seconds"] for r in predictions.values()),
            "mean_classification_seconds": mean(r["classification_seconds"] for r in predictions.values()),
            "mean_evidence_count": mean(len(r["evidence"]) for r in predictions.values()),
            "truncated_samples": sum(r.get("truncated", False) for r in predictions.values()),
            "mean_neighbor_allocations": mean(len(r["neighbors"]) for r in predictions.values()),
            "fine_label_accuracy": {
                label: ratio(sum(r["gold"] == r["pred"] for r in rows if r["fine_label"] == label), n)
                for label, n in sorted(Counter(r["fine_label"] for r in rows).items())
            },
        }
        write_rows(args.output / f"test_scored_{cond}.jsonl", rows)

    comparisons = {}
    a = rows_by_condition[BASELINE]
    for cond, rows in rows_by_condition.items():
        if cond in {BASELINE, "majority"}:
            continue
        paired_recall = "recall_at_20" if cond.endswith("_20") or cond.startswith("neighbor_") else None
        metrics = paired_intervals(a, rows)
        if paired_recall is None:
            metrics.pop("recall_at_20", None)
        comparisons[cond] = {
            "baseline": BASELINE, "ci95": metrics,
            "corrected": sum(x["gold"] != x["pred"] and y["gold"] == y["pred"]
                             for x, y in zip(a, rows)),
            "regressed": sum(x["gold"] == x["pred"] and y["gold"] != y["pred"]
                             for x, y in zip(a, rows)),
        }
    return {"split": split, "conditions": summary, "paired": comparisons,
            "bootstrap_seed": SEED, "bootstrap_repetitions": 2000}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    is_dev = args.stage == "select"
    result = dev_select(args) if is_dev else evaluate(args)
    formatted = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (args.output / ("dev_selection.json" if is_dev else "metrics.json")).write_text(
        formatted, encoding="utf-8"
    )
    print(formatted)
