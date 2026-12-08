"""Rebuild Lucene candidates and rerank them with the authors' MonoT5 checkpoint."""

import argparse
import base64
import json
import os
import subprocess
from itertools import groupby
from pathlib import Path
from time import perf_counter

from prepare import TAG, jsonl, write_rows


def query_text(citance):
    return TAG.sub(" ", citance).strip()


def b64(text):
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def run_bm25(inputs, docs, args):
    sentence_path = args.output / (args.split + "_sentences.tsv")
    claim_path = args.output / (args.split + "_queries.tsv")
    hit_path = args.output / (args.split + "_bm25.tsv")
    with sentence_path.open("w", encoding="utf-8", newline="\n") as stream:
        for ref, sentences in docs.items():
            for row in sentences:
                stream.write(f"{ref}\t{row['sid']}\t{b64(row['text'])}\n")
    with claim_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in inputs:
            stream.write(f"{row['id']}\t{row['reference']}\t{b64(query_text(row['citance']))}\n")
    classpath = os.pathsep.join(str(path) for path in sorted(args.lucene.glob("*.jar")))
    if not classpath:
        raise FileNotFoundError(f"No Lucene JARs in {args.lucene}")
    start = perf_counter()
    subprocess.run([
        str(args.java), "-cp", classpath, str(Path(__file__).with_name("LuceneSentences.java")),
        str(sentence_path), str(claim_path), str(hit_path),
    ], check=True)
    print(f"Lucene WCT {perf_counter() - start:.3f}s", flush=True)
    result = {}
    with hit_path.open(encoding="utf-8") as stream:
        for line in stream:
            sample_id, elapsed, *hits = line.rstrip("\r\n").split("\t")
            result[sample_id] = {
                "bm25_seconds": int(elapsed) / 1e9,
                "bm25": [
                    {"sid": int(sid), "score": float(score)}
                    for sid, score in (hit.split(":") for hit in hits)
                ],
            }
    return result


def run_monot5(inputs, docs, result, args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device(args.device)
    torch.manual_seed(20261201)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"GPU {torch.cuda.get_device_name(device)} | torch {torch.__version__}", flush=True)
    torch.set_num_threads(8)
    dtype = torch.float16 if args.fp16 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.monot5, use_fast=False, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.monot5, local_files_only=True, torch_dtype=dtype
    ).to(device).eval()
    vocab = tokenizer.get_vocab()
    choice_ids = [vocab["▁false"], vocab["▁true"]]
    print(f"MonoT5 IDs {choice_ids} dtype {dtype}", flush=True)
    prompts = []
    for row in inputs:
        sample = row["id"]
        result[sample]["monot5"] = []
        result[sample]["monot5_seconds"] = 0.0
        query = query_text(row["citance"])
        for item in result[sample]["bm25"]:
            sid = item["sid"]
            sentence = docs[row["reference"]][sid]["text"]
            prompts.append((sample, sid, f"Query: {query} Document: {sentence} Relevant:"))
    start = perf_counter()
    tokens = tokenizer([item[2] for item in prompts], padding=False, truncation=True,
                       max_length=512)["input_ids"]
    encoded_pairs = [(sample, sid, ids) for (sample, sid, _), ids in zip(prompts, tokens)]
    width_for = lambda entry: (len(entry[2]) + 31) // 32 * 32
    encoded_pairs.sort(key=width_for)
    processed = 0
    next_report = 0
    with torch.inference_mode():
        for width, group in groupby(encoded_pairs, key=width_for):
            pairs = list(group)
            batch_size = min(args.batch_size, 8192 // width, 1_000_000 // (width * width))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for offset in range(0, len(pairs), batch_size):
                batch = pairs[offset:offset + batch_size]
                batch_start = perf_counter()
                encoded = tokenizer.pad(
                    [{"input_ids": item[2]} for item in batch], padding=True,
                    pad_to_multiple_of=32, return_tensors="pt",
                ).to(device)
                decoder_ids = torch.full(
                    (len(batch), 1), model.config.decoder_start_token_id, device=device
                )
                logits = model(**encoded, decoder_input_ids=decoder_ids, use_cache=False).logits
                scores = torch.log_softmax(logits[:, 0, choice_ids].float(), dim=1)[:, 1].tolist()
                if device.type == "cuda" and processed == 0:
                    # Check the original single-step decoder with its cache enabled.
                    cached = model(**encoded, decoder_input_ids=decoder_ids, use_cache=True).logits
                    delta = (logits[:, 0, choice_ids].float() - cached[:, 0, choice_ids].float()).abs()
                    print(f"Cache path max logit difference {delta.max().item():.8g}", flush=True)
                elapsed = (perf_counter() - batch_start) / len(batch)
                for (sample, sid, _), score in zip(batch, scores):
                    result[sample]["monot5"].append({"sid": sid, "score": score})
                    result[sample]["monot5_seconds"] += elapsed
                processed += len(batch)
                if processed >= next_report or processed == len(encoded_pairs):
                    print(f"MonoT5 {processed}/{len(encoded_pairs)} width {width} after "
                          f"{perf_counter() - start:.1f}s", flush=True)
                    next_report = processed + 2500
    for row in result.values():
        tie_breaker = {item["sid"]: i for i, item in enumerate(row["bm25"])}
        row["monot5"].sort(key=lambda item: (-item["score"], tie_breaker[item["sid"]]))
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    print(f"MonoT5 WCT {perf_counter() - start:.3f}s | peak allocated {peak}", flush=True)


def main(args):
    inputs = jsonl(args.prepared / (args.split + "_inputs.jsonl"))
    if args.debug_limit:
        inputs = inputs[:args.debug_limit]
    docs = {row["reference"]: row["sentences"]
            for row in jsonl(args.prepared / (args.split + "_docs.jsonl"))}
    args.output.mkdir(parents=True, exist_ok=True)
    results = run_bm25(inputs, docs, args)
    if args.monot5:
        run_monot5(inputs, docs, results, args)
    write_rows(args.output / (args.split + "_retrieval.jsonl"), [
        {"id": row["id"], "reference": row["reference"], **results[row["id"]]} for row in inputs
    ])
    print(f"{args.split}: {len(inputs)} query results", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--java", type=Path, required=True)
    parser.add_argument("--lucene", type=Path, required=True)
    parser.add_argument("--monot5", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--debug-limit", type=int, default=0)
    main(parser.parse_args())
