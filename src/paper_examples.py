#!/usr/bin/env python3
"""
Generate retrieval examples for the paper.

Produces:
  - Mode 1 (verse anchor): Vism. verse → most similar + most distant
  - Mode 1 (verse anchor): Desert Fathers verse → most similar + most distant
  - Mode 2 (free-text) Most Distant: existing query, bottom-5 results

Run:
  .venv/Scripts/python src/paper_examples.py
Output saved to: results/paper_examples.txt
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT    = Path(__file__).parent.parent
EMB_DIR = ROOT / "embeddings"
RAW_IDX = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"
OUT     = ROOT / "results" / "paper_examples.txt"

out_file = open(OUT, "w", encoding="utf-8")

def pr(s=""):
    print(s)
    out_file.write(s + "\n")

pr("Loading index...")
rows = [json.loads(l) for l in RAW_IDX.read_text(encoding="utf-8").splitlines() if l.strip()]
pr(f"  {len(rows)} passages")

pr("Loading MiniLM embeddings...")
emb = np.load(EMB_DIR / "minilm" / "embeddings.npy")

pr("Loading MiniLM model for free-text encoding...")
encoder = SentenceTransformer("paraphrase-MiniLM-L6-v2")


def find_verse(query: str):
    """Find a verse by partial reference or text."""
    q = query.strip().lower()
    pat = re.compile(re.escape(q), re.IGNORECASE)
    for i, r in enumerate(rows):
        if pat.search(r["ref"]) or pat.search(r["text"]):
            return i, r
    return None, None


def top_and_bottom(q_vec, k=5, exclude_idx=None):
    scores = emb @ q_vec
    if exclude_idx is not None:
        scores[exclude_idx] = -999
    top_idx = np.argsort(scores)[::-1][:k]
    bot_idx = np.argsort(scores)[:k][::-1]
    return top_idx, bot_idx, scores


def print_results(label, indices, scores, rows):
    pr(label)
    pr("-" * 60)
    for rank, i in enumerate(indices, 1):
        r = rows[i]
        text = r["text"][:150].replace("\n", " ")
        pr(f"  {rank}. [{r['ref']}] {r['source']} ({r['tradition']}) score={scores[i]:.4f}")
        pr(f"     {text}...")
    pr()


# ─────────────────────────────────────────────────────────────────────────────
# MODE 2 — Most Distant for all 3 existing paper queries
# ─────────────────────────────────────────────────────────────────────────────

mode2_queries = [
    "the soul returns to its origin after death",
    "caring for the poor and the orphan",
    "discipline of the mind and mastery over desires",
]

for q in mode2_queries:
    pr("\n" + "=" * 60)
    pr(f"MODE 2 — Query: '{q}'")
    pr("=" * 60)
    q_vec = encoder.encode([q], normalize_embeddings=True)[0]
    top_idx, bot_idx, scores = top_and_bottom(q_vec, k=5)
    print_results("TOP-5 MOST SIMILAR:", top_idx[:5], scores, rows)
    print_results("TOP-5 MOST DISTANT:", bot_idx[:5], scores, rows)


# ─────────────────────────────────────────────────────────────────────────────
# MODE 1 — Three verse anchors chosen for cross-tradition interest
#   Anchor 1: Quran 29:57  — top result for "soul returns" query
#   Anchor 2: Psalms 82:3  — top result for "caring for the poor" query
#   Anchor 3: Vism. 1550   — appeared in "discipline of mind" query
# ─────────────────────────────────────────────────────────────────────────────

mode1_anchors = [
    ("Quran 29:57",      lambda r: r["source"] == "Quran"          and "29:57" in r["ref"]),
    ("Psalms 82:3",      lambda r: r["source"] == "Tanakh"         and "82:3"  in r["ref"]),
    ("Vism. para.1550",  lambda r: r["source"] == "Visuddhimagga"  and "1550"  in r["ref"]),
]

for label, predicate in mode1_anchors:
    pr("\n" + "=" * 60)
    pr(f"MODE 1 — Anchor: {label}")
    pr("=" * 60)

    anchor_idx, anchor_row = None, None
    for i, r in enumerate(rows):
        if predicate(r):
            anchor_idx, anchor_row = i, r
            break

    if anchor_idx is None:
        pr(f"  [NOT FOUND — skipping]")
        continue

    pr(f"\nAnchor: [{anchor_row['ref']}] {anchor_row['source']} ({anchor_row['tradition']})")
    pr(f"  {anchor_row['text'][:300]}\n")

    q_vec = emb[anchor_idx]
    top_idx, bot_idx, scores = top_and_bottom(q_vec, k=6, exclude_idx=anchor_idx)

    print_results("TOP-5 MOST SIMILAR (anchor excluded):", top_idx[1:6], scores, rows)
    print_results("TOP-5 MOST DISTANT:", bot_idx[:5], scores, rows)


pr("=" * 60)
pr(f"Saved -> {OUT}")
out_file.close()
