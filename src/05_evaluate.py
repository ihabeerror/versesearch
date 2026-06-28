#!/usr/bin/env python3
"""
Stage 5 - Evaluation & Report

Compares MiniLM vs MPNet embedding models across three analyses:
  A2 - Source / tradition classification  (LogReg macro-F1, 5-fold CV)
  A3 - Semantic clustering                (KMeans silhouette, ARI vs tradition)
  A5 - Intra-text anomaly detection       (ISO∩LOF agreement rate per source)

Also runs 10 representative retrieval queries (2 per tradition) and
reports the top-5 results for each embedding model side-by-side.

Output: results/05_evaluation_report.txt

Run:
  .venv/Scripts/python src/05_evaluate.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT    = Path(__file__).parent.parent
RES     = ROOT / "results"
EMB_DIR = ROOT / "embeddings"
RAW_IDX = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"
REPORT  = RES / "05_evaluation_report.txt"

MODEL_IDS = {
    "minilm": "paraphrase-MiniLM-L6-v2",
    "mpnet":  "all-mpnet-base-v2",
}

# 10 representative queries — 2 per tradition
QUERIES = [
    ("Christianity", "love your neighbor as yourself"),
    ("Christianity", "forgiveness of sins and redemption"),
    ("Islam",        "the mercy and compassion of God"),
    ("Islam",        "justice and righteous deeds"),
    ("Judaism",      "the covenant between God and Israel"),
    ("Judaism",      "wisdom and understanding of the law"),
    ("Hinduism",     "the eternal soul and its duties"),
    ("Hinduism",     "liberation through selfless action"),
    ("Buddhism",     "the path to liberation from suffering"),
    ("Buddhism",     "mindfulness and compassion for all beings"),
]

TOP_K = 5


# ---------------------------------------------------------------------------
# Parsing helpers (read Stage 3 result files)
# ---------------------------------------------------------------------------

def parse_classification():
    """Extract LogReg macro-F1 per embedding model and per target."""
    path = RES / "classification" / "results.txt"
    if not path.exists():
        return None
    results = {}
    target  = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "--- Source" in line:
            target = "Source"
        elif "--- Tradition" in line:
            target = "Tradition"
        if target and "LogReg" in line:
            m = re.search(r"LogReg \((\w+)\s*\).*macro-F1 = ([0-9.]+)", line)
            if m:
                results.setdefault(target, {})[m.group(1)] = float(m.group(2))
    return results or None


def parse_clustering():
    """Extract KMeans rows (silhouette, ARI-trad, ARI-src) for each model."""
    out = {}
    for key in MODEL_IDS:
        path = RES / "clustering" / f"{key}_clustering.txt"
        if not path.exists():
            continue
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(
                r"\s*(KMeans|Agglomerative\*?)\s+(\d+)\s+"
                r"(-?[0-9.]+)\s+(-?[0-9.]+)\s+(-?[0-9.]+)",
                line,
            )
            if m:
                rows.append({
                    "algo":       m.group(1),
                    "k":          int(m.group(2)),
                    "silhouette": float(m.group(3)),
                    "ari_trad":   float(m.group(4)),
                    "ari_src":    float(m.group(5)),
                })
        out[key] = rows
    return out or None


def parse_anomaly():
    """
    Extract per-source agreement counts and passage totals from anomaly summaries.
    Returns per-model list of (source, n, agreement, agreement_rate).
    """
    out = {}
    for key in MODEL_IDS:
        path = RES / "anomaly" / key / "summary.txt"
        if not path.exists():
            continue
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.search(r"^(.+?)\s+\(n=(\d+)\)\s+agreement=(\d+)", line)
            if m:
                n    = int(m.group(2))
                agr  = int(m.group(3))
                rate = agr / max(1, round(n * 0.05))  # agreement / expected_flagged
                rows.append({
                    "source":    m.group(1).strip(),
                    "n":         n,
                    "agreement": agr,
                    "rate":      rate,
                })
        out[key] = rows
    return out or None


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def load_index():
    if not RAW_IDX.exists():
        return []
    return [json.loads(l) for l in RAW_IDX.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_embeddings(key):
    path = EMB_DIR / key / "embeddings.npy"
    return np.load(path) if path.exists() else None


def top_k_results(q_vec, emb, index, k=TOP_K):
    scores = emb @ q_vec
    for pos in np.argsort(scores)[::-1][:k]:
        r = index[pos]
        yield float(scores[pos]), r["ref"], r["source"], r.get("tradition", ""), r["text"]


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def main():
    out = open(REPORT, "w", encoding="utf-8")

    def pr(s=""):
        print(s)
        out.write(s + "\n")

    pr("=" * 70)
    pr("Stage 5 — Evaluation & Model Comparison Report")
    pr("=" * 70)

    # ── A2 comparison ───────────────────────────────────────────────────────
    pr("\n" + "─" * 70)
    pr("A2 — Classification (LogReg macro-F1, 5-fold CV)")
    pr("─" * 70)
    clf = parse_classification()
    if clf:
        pr(f"  {'Target':<15} {'MiniLM':>10} {'MPNet':>10}  {'Winner':>8}")
        pr("  " + "-" * 48)
        for target in ["Source", "Tradition"]:
            mini   = clf.get(target, {}).get("minilm", float("nan"))
            mp     = clf.get(target, {}).get("mpnet",  float("nan"))
            winner = "MPNet" if mp > mini else ("MiniLM" if mini > mp else "Tie")
            pr(f"  {target:<15} {mini:>10.4f} {mp:>10.4f}  {winner:>8}")
    else:
        pr("  Not available — run 03_analysis.py first.")

    # ── A3 comparison ───────────────────────────────────────────────────────
    pr("\n" + "─" * 70)
    pr("A3 — Clustering (KMeans: silhouette & ARI vs tradition)")
    pr("─" * 70)
    clust = parse_clustering()
    if clust:
        mini_km = {r["k"]: r for r in clust.get("minilm", []) if r["algo"] == "KMeans"}
        mp_km   = {r["k"]: r for r in clust.get("mpnet",  []) if r["algo"] == "KMeans"}
        pr(f"  {'k':>4}  {'Mini sil':>10} {'MP sil':>8}  {'Mini ARI-t':>11} {'MP ARI-t':>10}  {'Sil winner':>12}")
        pr("  " + "-" * 65)
        for k in sorted(set(mini_km) | set(mp_km)):
            ms = mini_km[k]["silhouette"] if k in mini_km else float("nan")
            ps = mp_km[k]["silhouette"]   if k in mp_km   else float("nan")
            ma = mini_km[k]["ari_trad"]   if k in mini_km else float("nan")
            pa = mp_km[k]["ari_trad"]     if k in mp_km   else float("nan")
            sw = "MPNet" if ps > ms else ("MiniLM" if ms > ps else "Tie")
            pr(f"  {k:>4}  {ms:>10.4f} {ps:>8.4f}  {ma:>11.4f} {pa:>10.4f}  {sw:>12}")
    else:
        pr("  Not available — run 03_analysis.py first.")

    # ── A5 comparison ───────────────────────────────────────────────────────
    pr("\n" + "─" * 70)
    pr("A5 — Anomaly Detection (ISO∩LOF agreement rate per source)")
    pr("  Rate = agreed_count / expected_flagged  (expected = n × 0.05)")
    pr("─" * 70)
    anom = parse_anomaly()
    if anom:
        mini_rows = {r["source"]: r for r in anom.get("minilm", [])}
        mp_rows   = {r["source"]: r for r in anom.get("mpnet",  [])}
        all_src   = sorted(set(mini_rows) | set(mp_rows))
        pr(f"  {'Source':<35} {'Mini rate':>10} {'MP rate':>10}  {'Winner':>8}")
        pr("  " + "-" * 70)
        mini_rates, mp_rates = [], []
        for src in all_src:
            mr = mini_rows[src]["rate"] if src in mini_rows else float("nan")
            pr_ = mp_rows[src]["rate"] if src in mp_rows   else float("nan")
            winner = "MPNet" if pr_ > mr else ("MiniLM" if mr > pr_ else "Tie")
            pr(f"  {src:<35} {mr:>10.3f} {pr_:>10.3f}  {winner:>8}")
            if not (mr != mr):  # not nan
                mini_rates.append(mr)
            if not (pr_ != pr_):
                mp_rates.append(pr_)
        pr(f"\n  {'Mean':<35} {np.mean(mini_rates):>10.3f} {np.mean(mp_rates):>10.3f}")
    else:
        pr("  Not available — run 03_analysis.py first.")

    # ── Retrieval evaluation ────────────────────────────────────────────────
    pr("\n" + "─" * 70)
    pr(f"Retrieval — {len(QUERIES)} queries × top-{TOP_K} × 2 models")
    pr("─" * 70)

    index = load_index()
    if not index:
        pr("  corpus_all_raw.jsonl not found.")
        out.close()
        return

    emb_cache = {k: load_embeddings(k) for k in MODEL_IDS}
    enc_cache = {}
    for key, mid in MODEL_IDS.items():
        if emb_cache[key] is not None:
            print(f"  Loading encoder: {mid}")
            enc_cache[key] = SentenceTransformer(mid)

    for tradition, query in QUERIES:
        pr(f"\n{'─'*60}")
        pr(f"[{tradition}]  \"{query}\"")
        pr(f"{'─'*60}")

        for key in ["minilm", "mpnet"]:
            emb = emb_cache.get(key)
            enc = enc_cache.get(key)
            if emb is None or enc is None:
                pr(f"  {key.upper()}: embeddings not available")
                continue

            q_vec = enc.encode([query], normalize_embeddings=True)[0]
            pr(f"\n  {key.upper()}:")
            for rank, (score, ref, source, trad, text) in enumerate(
                top_k_results(q_vec, emb, index), 1
            ):
                snippet = text[:160].replace("\n", " ")
                pr(f"    {rank}. [{ref}]  {source}  ({trad})  score={score:.4f}")
                pr(f"       {snippet}{'...' if len(text) > 160 else ''}")

    pr("\n" + "=" * 70)
    pr(f"Report saved → {REPORT}")
    pr("=" * 70)
    out.close()


if __name__ == "__main__":
    main()
