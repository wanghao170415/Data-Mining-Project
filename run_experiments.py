"""Run the Citation-Integrity course experiments with separately supplied assets."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


CODE = Path(__file__).resolve().parent


def run(script, log, *arguments):
    command = [sys.executable, "-u", str(CODE / script), *(str(value) for value in arguments)]
    print(f"Running {script}. Log: {log}", flush=True)
    with log.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(command, ensure_ascii=False) + "\n")
        stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "PYTHONUTF8": "1"})


def main(args):
    output = args.output
    prepared, retrieval = output / "prepared", output / "retrieval"
    predictions, scores, logs = output / "predictions", output / "scores", output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    precision = ["--fp16"] if args.fp16 else []
    run("prepare.py", logs / "prepare.log", "--data", args.official / "Data",
        "--output", prepared)
    for split in ("dev", "test"):
        run("retrieve.py", logs / f"{split}_retrieval.log", "--prepared", prepared,
            "--split", split, "--java", args.java, "--lucene", args.lucene, "--monot5",
            args.monot5, "--output", retrieval, "--device", args.device,
            "--batch-size", args.rerank_batch_size, *precision)
        if split == "dev":
            run("evaluate.py", logs / "dev_selection.log", "select", "--prepared",
                prepared, "--retrieval", retrieval, "--output", scores)
    selection = json.loads((scores / "dev_selection.json").read_text(encoding="utf-8"))["selected"]
    conditions = ("majority", "monot5_20", selection, "bm25_20", "monot5_5", "monot5_10")
    run("classify.py", logs / "test_classification.log", "--prepared", prepared, "--split",
        "test", "--retrieval", retrieval, "--official", args.official, "--longformer",
        args.longformer, "--checkpoint", args.checkpoint, "--output", predictions, "--device",
        args.device, "--batch-size", args.classifier_batch_size, *precision,
        "--conditions", *conditions)
    run("evaluate.py", logs / "test_evaluation.log", "evaluate", "--prepared",
        prepared, "--predictions", predictions, "--output", scores, "--conditions", *conditions)
    run("classify.py", logs / "dev_fusion_branches.log", "--prepared", prepared, "--split",
        "dev", "--retrieval", retrieval, "--official", args.official, "--longformer",
        args.longformer, "--checkpoint", args.checkpoint, "--output", predictions, "--device",
        args.device, "--batch-size", args.classifier_batch_size, *precision,
        "--conditions", "bm25_20", "monot5_20")
    for split in ("dev", "test"):
        run("fusion.py", logs / f"{split}_fusion.log", "--split", split,
            "--predictions", predictions, "--prepared", prepared, "--output", scores)
    print(f"Results: {scores / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("official", "java", "lucene", "monot5", "longformer", "checkpoint", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rerank-batch-size", type=int, default=48)
    parser.add_argument("--classifier-batch-size", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    main(parser.parse_args())
