"""Run the released MultiVerS label head on the same cases and evidence conditions."""

import argparse
import json
import sys
from itertools import groupby
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from transformers import AutoTokenizer, LongformerConfig, LongformerModel

from conditions import condition_hits
from prepare import jsonl, write_rows


LABEL_ORDER = ("NOT_ACCURATE", "IRRELEVANT", "ACCURATE")
ADDED_TOKENS = (
    "<|sec|>", "</|sec|>", "<|sec-title|>", "</|sec-title|>", "<|abs|>",
    "</|abs|>", "<|title|>", "</|title|>", "<|sent|>", "<|par|>", "<|cit|>",
    "<|multi_cit|>", "<|other_cit|>",
)


class CheckpointCallback:
    """Placeholder for unused Lightning callback metadata."""


def checkpoint_default_gpu():
    return None


def load_classifier(args):
    sys.path.insert(0, str(args.official / "CitationAccuracyClassificationCode" / "multivers"))
    from allennlp_feedforward import FeedForward
    from data import MultiVerSDataset

    # The released state dict lives in a Lightning checkpoint with optimizer
    # tensors and metadata. Only permit the inspected serialization names.
    allowed = [
        argparse.Namespace,
        (CheckpointCallback, "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint"),
        (checkpoint_default_gpu, "pytorch_lightning.utilities.argparse._gpus_arg_default"),
    ]
    start = perf_counter()
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    original = payload["state_dict"]
    parameters = payload["hyper_parameters"]["hparams"]
    config = LongformerConfig.from_pretrained(args.longformer, local_files_only=True)
    config.vocab_size = original["encoder.embeddings.word_embeddings.weight"].shape[0]
    config.output_attentions = False
    encoder_weights = {
        key.removeprefix("encoder."): value for key, value in original.items()
        if key.startswith("encoder.") and key != "encoder.embeddings.position_ids"
    }
    head_weights = {
        key.removeprefix("label_classifier."): value
        for key, value in original.items() if key.startswith("label_classifier.")
    }
    tokenizer = AutoTokenizer.from_pretrained(args.longformer, local_files_only=True)
    tokenizer.add_tokens(list(ADDED_TOKENS))
    if len(tokenizer) != config.vocab_size or parameters.num_labels != len(LABEL_ORDER):
        raise ValueError("Checkpoint and tokenizer/class order do not match")
    encoder = LongformerModel(config)
    encoder.load_state_dict(encoder_weights, strict=True)
    head = FeedForward(config.hidden_size, 2, [config.hidden_size, parameters.num_labels],
                       [nn.GELU(), nn.Identity()], [config.hidden_dropout_prob, 0.0])
    head.load_state_dict(head_weights, strict=True)
    device = torch.device(args.device)
    dtype = torch.float16 if args.fp16 else torch.float32
    encoder = encoder.to(device=device, dtype=dtype).eval()
    head = head.to(device=device, dtype=dtype).eval()
    print(f"Checkpoint ready in {perf_counter() - start:.2f}s | dtype {dtype} | "
          f"threshold {parameters.label_threshold} | tokenizer {len(tokenizer)}", flush=True)
    return encoder, head, tokenizer, MultiVerSDataset([], tokenizer), parameters.label_threshold


def build_input(tokenizer, upstream_dataset, citance, sentences):
    eos = tokenizer.eos_token
    # The distributed MultiVerS corpus stores title as an empty string.
    joined = citance + eos + eos + eos.join(sentences)
    # The two EOS delimit the claim and the empty title field respectively.
    full = tokenizer(joined, verbose=False)
    length = len(full["input_ids"])
    if length > 4096:
        full = tokenizer(joined, truncation=True, max_length=4096)
    full["global_attention_mask"] = upstream_dataset._get_global_attention_mask(full)
    return dict(full), length


def inference(model, tokenizer, head, threshold, batch_rows, device):
    global_masks = [entry["global_attention_mask"] for entry in batch_rows]
    tensors = tokenizer.pad(
        [{k: v for k, v in entry.items() if k != "global_attention_mask"}
         for entry in batch_rows], padding=True, return_tensors="pt"
    ).to(device)
    width = tensors["input_ids"].shape[1]
    masks = torch.tensor(
        [row + [0] * (width - len(row)) for row in global_masks], device=device
    )
    encoded = model(**tensors, global_attention_mask=masks)
    scores = head(encoded.pooler_output).float().softmax(dim=-1)
    decision = scores.clone()
    if threshold is not None:
        decision[:, 1] = threshold
    return list(zip(decision.argmax(dim=-1).tolist(), scores.tolist()))


def main(args):
    torch.manual_seed(20261201)
    torch.set_num_threads(8)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print(f"GPU {torch.cuda.get_device_name(device)} | torch {torch.__version__}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = jsonl(args.prepared / (args.split + "_inputs.jsonl"))
    if args.debug_limit:
        inputs = inputs[:args.debug_limit]
    retrieval = {row["id"]: row for row in jsonl(
        args.retrieval / (args.split + "_retrieval.jsonl")
    )}
    docs = {row["reference"]: row["sentences"] for row in jsonl(
        args.prepared / (args.split + "_docs.jsonl")
    )}
    model, head, tokenizer, upstream_dataset, threshold = load_classifier(args)
    output = {name: [] for name in args.conditions}
    tasks_by_condition = {name: [] for name in args.conditions}
    for row in inputs:
        sentences = docs[row["reference"]]
        case = retrieval[row["id"]]
        for cond, hits, additions, retrieve_time in condition_hits(row, case, sentences, args.conditions):
            evidence = [
                {**hit, "paragraph": sentences[hit["sid"]]["paragraph"]} for hit in hits
            ]
            texts = [sentences[hit["sid"]]["text"] for hit in evidence]
            result = {
                "id": row["id"], "reference": row["reference"], "condition": cond,
                "citance_source": row["citance_source"], "evidence": evidence,
                "neighbors": additions, "retrieval_seconds": retrieve_time,
            }
            output[cond].append(result)
            if cond == "majority":
                result.update(label="ACCURATE", classification_seconds=0.0)
                continue
            tokenized, length = build_input(tokenizer, upstream_dataset, row["citance"], texts)
            result["tokens_before_truncation"] = length
            result["tokens"] = len(tokenized["input_ids"])
            result["truncated"] = length > result["tokens"]
            tasks_by_condition[cond].append((result, tokenized))

    with torch.inference_mode():
        for cond, tasks in tasks_by_condition.items():
            width_for = lambda item: (item[0]["tokens"] + 511) // 512 * 512
            tasks.sort(key=width_for)
            start = perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            processed, next_report = 0, 0
            for width, group in groupby(tasks, key=width_for):
                entries = list(group)
                batch_size = max(1, min(args.batch_size, 4096 // width))
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                for offset in range(0, len(entries), batch_size):
                    batch = entries[offset:offset + batch_size]
                    batch_start = perf_counter()
                    decisions = inference(model, tokenizer, head, threshold,
                                          [t[1] for t in batch], device)
                    elapsed = (perf_counter() - batch_start) / len(batch)
                    for (row, _), (decision, scores) in zip(batch, decisions):
                        row["label"] = LABEL_ORDER[decision]
                        row["probabilities"] = dict(zip(LABEL_ORDER, scores))
                        row["classification_seconds"] = elapsed
                    processed += len(batch)
                    if processed >= next_report or processed == len(tasks):
                        print(f"{args.split} {cond} {processed}/{len(tasks)} "
                              f"width {width} after {perf_counter() - start:.1f}s", flush=True)
                        next_report = processed + 120
            mib = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
            print(json.dumps({"split": args.split, "condition": cond, "samples": len(output[cond]),
                              "infer_seconds": perf_counter() - start, "peak_mib": mib}),
                  flush=True)
            write_rows(args.output / (args.split + "_" + cond + ".jsonl"), output[cond])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--longformer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--debug-limit", type=int, default=0)
    main(parser.parse_args())
