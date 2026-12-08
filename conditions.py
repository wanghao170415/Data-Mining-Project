"""Controlled evidence settings and a fixed-budget paragraph expansion method."""

import re
from time import perf_counter

from prepare import TAG


BASELINE = "monot5_20"
WORD = re.compile(r"[a-z0-9]+")
COMMON = set("a an and are as at be been being by for from had has have in into is it its may of on or that the their these this those to was were which with would".split())


def keywords(text):
    return set(WORD.findall(TAG.sub(" ", text).lower())) - COMMON


def expanded_hits(mono, claim, sentences, slots):
    if len(mono) < 20:
        return mono[:20], []
    sids = [hit["sid"] for hit in mono]
    kept = sids[:20 - slots]
    already = set(kept)
    covered = set().union(*(keywords(sentences[sid]["text"]) for sid in kept))
    query_words = keywords(claim)
    neighbors = {}
    for rank, sid in enumerate(sids[:5]):
        for neighbor in (sid - 1, sid + 1):
            if not 0 <= neighbor < len(sentences) or neighbor in already:
                continue
            sentence = sentences[neighbor]
            if sentence["paragraph"] == sentences[sid]["paragraph"]:
                neighbors.setdefault(neighbor, (rank, sid, keywords(sentence["text"])))
    additions = []
    for _ in range(min(slots, len(neighbors))):
        neighbor = min(neighbors, key=lambda sid: (
            -len(neighbors[sid][2] & (query_words - covered)), neighbors[sid][0], sid
        ))
        rank, anchor, words = neighbors.pop(neighbor)
        covered.update(words)
        additions.append({"sid": neighbor, "anchor_sid": anchor, "anchor_rank": rank + 1})
    used = {item["sid"] for item in additions}
    fillers = [hit for hit in mono[20 - slots:] if hit["sid"] not in used]
    chosen = mono[:20 - slots] + additions + fillers[:slots - len(additions)]
    assert len(chosen) == 20 and len({r["sid"] for r in chosen}) == 20
    return chosen, additions


def condition_hits(row, retrieval, sentences, conditions):
    for name in conditions:
        if name == "majority":
            yield name, [], [], 0.0
            continue
        family, count = name.rsplit("_", 1)
        count = int(count)
        seconds = retrieval["bm25_seconds"]
        if family == "bm25":
            yield name, retrieval["bm25"][:count], [], seconds
        elif family == "monot5":
            yield name, retrieval["monot5"][:count], [], seconds + retrieval["monot5_seconds"]
        elif family == "neighbor":
            seconds += retrieval["monot5_seconds"]
            start = perf_counter()
            hits, additions = expanded_hits(
                retrieval["monot5"], row["citance"], sentences, count
            )
            yield name, hits, additions, seconds + perf_counter() - start
        else:
            raise ValueError(f"Unknown condition {name}")
