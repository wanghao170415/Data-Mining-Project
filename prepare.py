"""Read the authors' public annotations and build separate input and gold files."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile


MARKER = re.compile(r"<CITATION_MARKER>(.*?)</CITATION_MARKER>")
TARGET = re.compile(r"<\|(?:multi_)?cit\|>")
TAG = re.compile(r"<\|[^>]+\|>")
LABELS = {
    "ACCURATE": "ACCURATE",
    "INDIRECT": "ACCURATE",
    "INDIRECT_NOT_REVIEW": "ACCURATE",
    "IRRELEVANT": "IRRELEVANT",
    "CONTRADICT": "NOT_ACCURATE",
    "NOT_SUBSTANTIATE": "NOT_ACCURATE",
    "OVERSIMPLIFY": "NOT_ACCURATE",
    "MISQUOTE": "NOT_ACCURATE",
    "ETIQUETTE": "NOT_ACCURATE",
}


def canonical(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def letters(text):
    return "".join(c for c in TAG.sub("", text).casefold() if c.isalpha())


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def archive_rows(archive, name):
    return [json.loads(line) for line in archive.read(name).decode("utf-8").split("\n") if line.strip()]


def marker_index(data_path):
    result = defaultdict(list)
    for row in jsonl(data_path):
        for sentence in row["sentences"]:
            match = MARKER.search(sentence)
            if match:
                left, right = sentence[:match.start()], sentence[match.end():]
                result[canonical(match[1])].append((sentence, letters(left), letters(right)))
    return result


def edge_agreement(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def extract_citance(record, candidates):
    paragraph = record["citing_paragraph"]
    marker = TARGET.search(paragraph)
    marker_text = record["marker_span"]["text"]
    if marker:
        before, after = letters(paragraph[:marker.start()]), letters(paragraph[marker.end():])
        choices = []
        for sentence, left, right in candidates.get(canonical(marker_text), []):
            matched = edge_agreement(reversed(before), reversed(left))
            matched += edge_agreement(after, right)
            length = len(left) + len(right)
            if length and matched >= min(22, length):
                choices.append((matched, matched / length, sentence))
        if choices:
            matched, fraction, sentence = max(choices)
            if fraction >= 0.55 or matched >= 55:
                return MARKER.sub(lambda _: marker[0], sentence).strip(), "official_sentence"

    # Find the sentence around the citation anchor directly in the public paragraph.
    # The citation marker sometimes follows the preceding period.
    anchor = marker.start() if marker else record["marker_span"]["start"]
    boundary = re.compile(r"[.!?](?=\s+(?:[A-Z(]|$))")
    prefix = paragraph[:anchor].rstrip()
    delimiters = list(boundary.finditer(prefix.rstrip(".!?")))
    start = delimiters[-1].end() if delimiters else 0
    marker_end = marker.end() if marker else anchor + len(marker_text)
    delimiter = boundary.search(paragraph, marker_end)
    if prefix.endswith((".", "!", "?")):
        end = marker_end
    else:
        end = delimiter.end() if delimiter else len(paragraph)
    sentence = paragraph[start:end].strip()
    if not marker:
        sentence = paragraph[start:anchor] + "<|cit|>" + paragraph[marker_end:end]
        sentence = sentence.strip()
    if not letters(sentence):
        # Citation-only sentence fragments in the release still carry a marker.
        return sentence, "marker_only"
    return sentence, "paragraph_sentence"


def locate(needle, text, hint):
    if not needle:
        return None
    if text.startswith(needle, hint):
        return hint
    matches = [m.start() for m in re.finditer(re.escape(needle), text)]
    return min(matches, key=lambda start: abs(start - hint)) if matches else None


def read_documents(archive, prefix):
    docs = {}
    reference_texts = {}
    for name in sorted(archive.namelist()):
        if not name.startswith(prefix + "references_sentence/") or not name.endswith(".json"):
            continue
        ref_id = Path(name).stem
        raw = archive.read(prefix + "references/" + ref_id + ".txt").decode("utf-8")
        normalized = canonical(raw)
        sentences = []
        cursor = 0
        for paragraph in archive_rows(archive, name):
            for text in paragraph["sentences"]:
                key = canonical(text)
                start = normalized.find(key, cursor) if key else -1
                if start == -1:
                    start = locate(key, normalized, cursor)
                if start is not None and start >= 0:
                    end = start + len(key)
                    cursor = max(cursor, end)
                    span = [start, end]
                else:
                    span = None
                sentences.append({
                    "sid": len(sentences),
                    "paragraph": paragraph["par_id"],
                    "text": text,
                    "canonical_span": span,
                })
        docs[ref_id] = sentences
        reference_texts[ref_id] = (raw, normalized)
    return docs, reference_texts


def evidence_locations(segments, sentences, raw, normalized):
    matches = set()
    failures = []
    for segment in segments:
        key = canonical(segment["text"])
        hint = len(canonical(raw[:segment["start"]]))
        start = locate(key, normalized, hint)
        if start is None:
            failures.append(segment)
            continue
        end = start + len(key)
        covered = [
            s["sid"] for s in sentences
            if s["canonical_span"] and s["canonical_span"][0] < end and s["canonical_span"][1] > start
        ]
        if not covered:
            failures.append(segment)
        matches.update(covered)
    return sorted(matches), failures


def prepare(data, out):
    out.mkdir(parents=True, exist_ok=True)
    audit = {}
    with ZipFile(data / "annotations.zip") as archive:
        for split, expected in (("dev", 10), ("test", 20)):
            prefix = "annotations/" + split.title() + "/"
            docs, reference_texts = read_documents(archive, prefix)
            assert len(docs) == expected
            sources = marker_index(data / (split + ".jsonl"))
            inputs, gold = [], []
            for member in sorted(archive.namelist()):
                if not member.startswith(prefix + "citations/") or not member.endswith(".json"):
                    continue
                record = json.loads(archive.read(member))
                ref_id, name = member.split("/")[-2:]
                sample_id = ref_id + "/" + name.removesuffix(".json")
                claim, method = extract_citance(record, sources)
                ids, unmatched = evidence_locations(
                    record["evidence_segments"], docs[ref_id], *reference_texts[ref_id]
                )
                inputs.append({"id": sample_id, "reference": ref_id, "citance": claim,
                               "citance_source": method})
                gold.append({"id": sample_id, "label": LABELS[record["label"]],
                             "fine_label": record["label"], "gold_sids": ids,
                             "annotated_segments": record["evidence_segments"],
                             "unmatched_segments": unmatched})
            assert len(inputs) == len({r["id"] for r in inputs})
            write_rows(out / (split + "_inputs.jsonl"), inputs)
            write_rows(out / (split + "_gold.jsonl"), gold)
            write_rows(out / (split + "_docs.jsonl"), [
                {"reference": ref, "sentences": [
                    {k: v for k, v in sent.items() if k != "canonical_span"} for sent in sentences
                ]} for ref, sentences in docs.items()
            ])
            audit[split] = {
                "samples": len(inputs), "documents": list(docs),
                "labels": dict(Counter(g["label"] for g in gold)),
                "fine_labels": dict(Counter(g["fine_label"] for g in gold)),
                "citance_sources": dict(Counter(e["citance_source"] for e in inputs)),
                "gold_queries": sum(bool(g["gold_sids"]) for g in gold),
                "some_unmatched_segments": sum(bool(g["unmatched_segments"]) for g in gold),
                "annotated_without_mapped_evidence": sum(
                    bool(g["annotated_segments"]) and not g["gold_sids"] for g in gold
                ),
                "without_annotated_evidence": sum(not g["annotated_segments"] for g in gold),
                "unmapped_reference_sentences": sum(
                    s["canonical_span"] is None for doc in docs.values() for s in doc
                ),
            }
        assert not set(audit["dev"]["documents"]) & set(audit["test"]["documents"])
    audit["sha256"] = {
        name: hashlib.sha256((data / name).read_bytes()).hexdigest()
        for name in ("annotations.zip", "dev.jsonl", "test.jsonl")
    }
    report = json.dumps(audit, indent=2, ensure_ascii=False)
    (out / "data_audit.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.output)
