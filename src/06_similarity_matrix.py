#!/usr/bin/env python3
"""
Stage 6 - Inter-text Centroid Similarity Matrix

For each source text, computes the L2-normalized centroid of its passage
embeddings, then reports pairwise cosine similarity between all centroids.
Also reports within-tradition primary-vs-secondary mean similarity.

Output: results/06_similarity_matrix.txt
Run:
  .venv/Scripts/python src/06_similarity_matrix.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT    = Path(__file__).parent.parent
EMB_DIR = ROOT / "embeddings"
RAW_IDX = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"
OUT     = ROOT / "results" / "06_similarity_matrix.txt"

MODEL_KEYS = ["minilm", "mpnet"]

# Category for each source
CATEGORY = {
    "Bible":                    "primary",
    "Tanakh":                   "primary",
    "Quran":                    "primary",
    "Bhagavad Gita":            "primary",
    "Dhammapada":               "primary",
    "Mishnah":                  "secondary",
    "Apostolic Constitutions":  "secondary",
    "Desert Fathers":           "secondary",
    "Sahih al-Bukhari":         "secondary",
    "Kitab al-Kafi":            "secondary",
    "Yoga Sutras":              "secondary",
    "Visuddhimagga":            "secondary",
    "Udana":                    "secondary",
}

TRADITION = {
    "Bible":                    "Christianity",
    "Tanakh":                   "Judaism",
    "Quran":                    "Islam",
    "Bhagavad Gita":            "Hinduism",
    "Dhammapada":               "Buddhism",
    "Mishnah":                  "Judaism",
    "Apostolic Constitutions":  "Christianity",
    "Desert Fathers":           "Christianity",
    "Sahih al-Bukhari":         "Islam",
    "Kitab al-Kafi":            "Islam",
    "Yoga Sutras":              "Hinduism",
    "Visuddhimagga":            "Buddhism",
    "Udana":                    "Buddhism",
}

# Pairs: (primary, secondary) within same tradition
PRIMARY_SECONDARY_PAIRS = [
    ("Bible",         "Apostolic Constitutions",  "Christianity"),
    ("Bible",         "Desert Fathers",            "Christianity"),
    ("Tanakh",        "Mishnah",                   "Judaism"),
    ("Quran",         "Sahih al-Bukhari",           "Islam"),
    ("Quran",         "Kitab al-Kafi",              "Islam"),
    ("Bhagavad Gita", "Yoga Sutras",               "Hinduism"),
    ("Dhammapada",    "Visuddhimagga",              "Buddhism"),
    ("Dhammapada",    "Udana",                      "Buddhism"),
]


def compute_centroids(rows, emb):
    by_source = defaultdict(list)
    for i, r in enumerate(rows):
        by_source[r["source"]].append(i)

    centroids = {}
    for src, idxs in by_source.items():
        c = emb[np.array(idxs)].mean(axis=0)
        norm = np.linalg.norm(c)
        if norm > 0:
            c = c / norm
        centroids[src] = c
    return centroids


def main():
    print(f"Loading index from {RAW_IDX} ...")
    rows = [json.loads(l) for l in RAW_IDX.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"  {len(rows)} passages")

    out = open(OUT, "w", encoding="utf-8")

    def pr(s=""):
        print(s)
        out.write(s + "\n")

    for model_key in MODEL_KEYS:
        emb_path = EMB_DIR / model_key / "embeddings.npy"
        if not emb_path.exists():
            pr(f"[{model_key}] embeddings not found, skipping.")
            continue

        pr("\n" + "=" * 70)
        pr(f"Model: {model_key.upper()}")
        pr("=" * 70)

        emb = np.load(emb_path)
        centroids = compute_centroids(rows, emb)
        sources = sorted(centroids.keys())

        # ── Full pairwise matrix ────────────────────────────────────────────
        pr("\nPairwise centroid cosine similarity (all sources):")
        pr(f"{'':30s}" + "".join(f"{s[:8]:>10}" for s in sources))
        for s1 in sources:
            row_str = f"{s1[:30]:<30}"
            for s2 in sources:
                sim = float(centroids[s1] @ centroids[s2])
                row_str += f"{sim:>10.4f}"
            pr(row_str)

        # ── Primary vs Primary ──────────────────────────────────────────────
        primaries = [s for s in sources if CATEGORY.get(s) == "primary"]
        pr("\nPrimary-to-primary centroid similarity:")
        pr(f"  {'Text 1':<25} {'Text 2':<25} {'Tradition 1':<15} {'Tradition 2':<15} {'Cosine':>8}")
        pr("  " + "-" * 95)
        for i, s1 in enumerate(primaries):
            for s2 in primaries[i+1:]:
                sim = float(centroids[s1] @ centroids[s2])
                t1 = TRADITION.get(s1, "")
                t2 = TRADITION.get(s2, "")
                pr(f"  {s1:<25} {s2:<25} {t1:<15} {t2:<15} {sim:>8.4f}")

        # ── Primary vs Secondary (within tradition) ─────────────────────────
        pr("\nPrimary-vs-secondary (within same tradition):")
        pr(f"  {'Primary':<25} {'Secondary':<30} {'Tradition':<15} {'Cosine':>8}")
        pr("  " + "-" * 85)
        for prim, sec, trad in PRIMARY_SECONDARY_PAIRS:
            if prim not in centroids or sec not in centroids:
                continue
            sim = float(centroids[prim] @ centroids[sec])
            pr(f"  {prim:<25} {sec:<30} {trad:<15} {sim:>8.4f}")

        # ── Secondary vs Secondary ──────────────────────────────────────────
        secondaries = [s for s in sources if CATEGORY.get(s) == "secondary"]
        pr("\nSecondary-to-secondary centroid similarity:")
        pr(f"  {'Text 1':<30} {'Text 2':<30} {'Same trad?':>12} {'Cosine':>8}")
        pr("  " + "-" * 85)
        for i, s1 in enumerate(secondaries):
            for s2 in secondaries[i+1:]:
                sim   = float(centroids[s1] @ centroids[s2])
                same  = "Yes" if TRADITION.get(s1) == TRADITION.get(s2) else "No"
                pr(f"  {s1:<30} {s2:<30} {same:>12} {sim:>8.4f}")

    pr("\n" + "=" * 70)
    pr(f"Saved -> {OUT}")
    out.close()


if __name__ == "__main__":
    main()
