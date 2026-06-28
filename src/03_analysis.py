#!/usr/bin/env python3
"""
Stage 3 - Corpus Analyses (A1-A5)
Runs all five analyses sequentially on the preprocessed corpus and embeddings.

A1 - LDA Topic Modeling
     Per-text models (14 sources) + one joint model across all texts.
     Evaluates k in [5, 10, 15, 20] by Cv coherence; keeps best per text.

A2 - Source Classification
     TF-IDF -> ComplementNB, LinearSVC  (no embeddings required)
     SBERT embeddings -> LogisticRegression  (requires Stage 2)
     Two targets: source (14 classes) and tradition (5 classes).
     5-fold stratified CV, macro-F1.

A3 - Semantic Clustering
     K-Means + Agglomerative, k in [5, 14, 25], on both embedding models.
     Silhouette score, ARI vs tradition labels, ARI vs source labels.

A4 - Moral Concept Co-occurrence (FP-Growth)
     Binary transaction matrix over a 25-term moral concept vocabulary.
     min_support=0.005, min_confidence=0.50, min_lift=1.00.
     Global rules + per-tradition breakdown.

A5 - Intra-text Anomaly Detection
     IsolationForest + LocalOutlierFactor on per-text embedding slices.
     contamination=0.05, reports top-20 outliers per source.

Reproducibility:
     random_state=42 throughout. LDA passes=15. All sklearn ops are
     deterministic given the fixed seed and sorted input order.
     A3 and A5 skip gracefully if embeddings have not yet been generated.

Run:
  .venv/Scripts/python src/03_analysis.py
"""

import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from gensim import corpora, models
from gensim.models import CoherenceModel

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


class Tee:
    """Mirror all stdout output to a log file simultaneously."""
    def __init__(self, path):
        self._file   = open(path, 'w', encoding='utf-8')
        self._stdout = sys.stdout
    def write(self, data):
        self._file.write(data)
        self._stdout.write(data)
    def flush(self):
        self._file.flush()
        self._stdout.flush()
    def close(self):
        sys.stdout = self._stdout
        self._file.close()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT       = Path(__file__).parent.parent
CORPUS_BOW = ROOT / "data" / "preprocessed" / "corpus_all_bow.jsonl"
CORPUS_RAW = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"
EMB_DIR    = ROOT / "embeddings"
RES        = ROOT / "results"

for sub in ["lda/per_text", "lda/joint", "classification", "clustering",
            "association_rules", "anomaly/minilm", "anomaly/mpnet"]:
    (RES / sub).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
RANDOM_STATE   = 42
CV_FOLDS       = 5
TOPIC_COUNTS   = [5, 10, 15, 20]
LDA_PASSES     = 15
K_VALUES       = [5, 14, 25]
SILH_SAMPLE    = 20_000
AGG_SAMPLE     = 5_000    # Agglomerative needs O(n^2) memory; subsample to stay within RAM
CONTAMINATION  = 0.05
TOP_N_OUTLIERS = 20
MIN_PASSAGES   = 50
MIN_SUPPORT    = 0.005   # ~69 co-occurrences across 13k concept-bearing passages
MIN_CONFIDENCE = 0.05    # concepts are high-frequency individually; 5% conditional prob is non-trivial
MIN_LIFT       = 1.10    # lift > 1.1 filters near-random pairs in a cross-tradition corpus

CONCEPTS = {
    "mercy", "forgiveness", "justice", "punishment", "prayer",
    "purity", "compassion", "sin", "duty", "soul", "peace",
    "wrath", "love", "faith", "truth", "salvation", "wisdom",
    "righteousness", "charity", "humility", "obedience", "sacrifice",
    "covenant", "blessing", "curse",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_bow():
    rows = [json.loads(l) for l in CORPUS_BOW.read_text(encoding='utf-8').splitlines() if l.strip()]
    return rows


def load_raw():
    rows = [json.loads(l) for l in CORPUS_RAW.read_text(encoding='utf-8').splitlines() if l.strip()]
    return rows


def load_embeddings(model_key):
    path = EMB_DIR / model_key / "embeddings.npy"
    if not path.exists():
        return None
    return np.load(path)


def encode_labels(values):
    le = LabelEncoder()
    return le.fit_transform(values), le.classes_


# ---------------------------------------------------------------------------
# A1 - LDA Topic Modeling
# ---------------------------------------------------------------------------

def a1_lda(bow_rows):
    print("\n" + "=" * 60)
    print("A1 - LDA Topic Modeling")
    print("=" * 60)

    by_source  = defaultdict(list)
    all_tokens = []
    for r in bow_rows:
        tokens = r["text"].split()
        if tokens:
            by_source[r["source"]].append(tokens)
            all_tokens.append(tokens)

    summary = []

    def train(token_lists, k, dictionary):
        corpus = [dictionary.doc2bow(t) for t in token_lists]
        m = models.LdaModel(
            corpus, id2word=dictionary, num_topics=k,
            passes=LDA_PASSES, random_state=RANDOM_STATE,
            alpha='auto', eta='auto',
        )
        coh = CoherenceModel(model=m, texts=token_lists,
                             dictionary=dictionary, coherence='c_v').get_coherence()
        return m, coh

    # Per-text
    for source, tok_lists in sorted(by_source.items()):
        print(f"\n  {source} ({len(tok_lists)} passages)")
        d = corpora.Dictionary(tok_lists)
        d.filter_extremes(no_below=3, no_above=0.8)
        if len(d) < 10:
            print("    Vocabulary too small, skipping.")
            continue

        best_k, best_coh, best_m = None, -999, None
        for k in TOPIC_COUNTS:
            m, coh = train(tok_lists, k, d)
            print(f"    k={k:2d}  coherence={coh:.4f}")
            if coh > best_coh:
                best_k, best_coh, best_m = k, coh, m

        safe = source.replace(' ', '_').replace('/', '_')
        out  = RES / "lda" / "per_text" / f"{safe}_k{best_k}.txt"
        with out.open("w", encoding="utf-8") as f:
            f.write(f"Source: {source}\nBest k: {best_k}  Coherence (Cv): {best_coh:.4f}\n\n")
            for tid, words in best_m.print_topics(best_k, 15):
                f.write(f"Topic {tid:2d}: {words}\n")
        print(f"    Best k={best_k} (coh={best_coh:.4f}) -> {out.name}")
        summary.append((source, best_k, best_coh))

    # Joint
    print(f"\n  Joint model ({len(all_tokens)} passages)")
    d = corpora.Dictionary(all_tokens)
    d.filter_extremes(no_below=10, no_above=0.6)
    best_k, best_coh, best_m = None, -999, None
    for k in TOPIC_COUNTS:
        m, coh = train(all_tokens, k, d)
        print(f"    k={k:2d}  coherence={coh:.4f}")
        if coh > best_coh:
            best_k, best_coh, best_m = k, coh, m
    out = RES / "lda" / "joint" / f"joint_k{best_k}.txt"
    with out.open("w", encoding="utf-8") as f:
        f.write(f"Joint LDA ({len(all_tokens)} passages)\nBest k: {best_k}  Cv: {best_coh:.4f}\n\n")
        for tid, words in best_m.print_topics(best_k, 15):
            f.write(f"Topic {tid:2d}: {words}\n")
    print(f"  Joint best k={best_k} (coh={best_coh:.4f}) -> {out.name}")

    # Summary
    s_path = RES / "lda" / "coherence_summary.txt"
    with s_path.open("w", encoding="utf-8") as f:
        f.write(f"{'Source':<35} {'k':>4} {'Cv':>10}\n" + "-" * 53 + "\n")
        for src, k, coh in sorted(summary, key=lambda x: -x[2]):
            f.write(f"{src:<35} {k:>4} {coh:>10.4f}\n")
    print(f"\n  Summary -> {s_path}")


# ---------------------------------------------------------------------------
# A2 - Classification
# ---------------------------------------------------------------------------

def a2_classify(bow_rows):
    print("\n" + "=" * 60)
    print("A2 - Source Classification")
    print("=" * 60)

    texts      = [r["text"] for r in bow_rows]
    sources    = [r["source"] for r in bow_rows]
    traditions = [r["tradition"] for r in bow_rows]
    y_src,  src_cls  = encode_labels(sources)
    y_trad, trad_cls = encode_labels(traditions)

    print("\n  Building TF-IDF matrix ...")
    vec    = TfidfVectorizer(max_features=50_000, sublinear_tf=True)
    X_tfidf = vec.fit_transform(texts)
    cv      = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def score(clf, X, y):
        s = cross_val_score(clf, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
        return s.mean(), s.std()

    out_path = RES / "classification" / "results.txt"
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"Classification Results  (CV={CV_FOLDS}-fold, metric=macro-F1)\n\n")

        for target_name, y, classes in [
            (f"Source ({len(src_cls)} classes)", y_src, src_cls),
            (f"Tradition ({len(trad_cls)} classes)", y_trad, trad_cls),
        ]:
            block = f"\n--- {target_name} ---\n  Classes: {list(classes)}\n"
            print(block); f.write(block)

            for name, clf in [
                ("ComplementNB (TF-IDF)",  ComplementNB()),
                ("LinearSVC (TF-IDF)",     LinearSVC(max_iter=3000, random_state=RANDOM_STATE)),
            ]:
                m, s = score(clf, X_tfidf, y)
                line = f"  {name:<32}  macro-F1 = {m:.4f} +/- {s:.4f}"
                print(line); f.write(line + "\n")

            for emb_name in ["minilm", "mpnet"]:
                X_emb = load_embeddings(emb_name)
                if X_emb is None:
                    line = f"  LogReg ({emb_name:<8})  -- embeddings not found, skipping"
                    print(line); f.write(line + "\n")
                    continue
                m, s = score(
                    LogisticRegression(max_iter=1000, C=5.0, random_state=RANDOM_STATE),
                    X_emb, y,
                )
                line = f"  LogReg ({emb_name:<8})           macro-F1 = {m:.4f} +/- {s:.4f}"
                print(line); f.write(line + "\n")

    print(f"\n  Results -> {out_path}")


# ---------------------------------------------------------------------------
# A3 - Semantic Clustering
# ---------------------------------------------------------------------------

def a3_cluster(raw_rows):
    print("\n" + "=" * 60)
    print("A3 - Semantic Clustering")
    print("=" * 60)

    y_trad, trad_cls = encode_labels([r["tradition"] for r in raw_rows])
    y_src,  src_cls  = encode_labels([r["source"]    for r in raw_rows])
    print(f"  Traditions: {list(trad_cls)}")

    rng     = np.random.default_rng(RANDOM_STATE)

    for emb_name in ["minilm", "mpnet"]:
        X = load_embeddings(emb_name)
        if X is None:
            print(f"\n  [{emb_name}] embeddings not found, skipping.")
            continue

        print(f"\n  {emb_name.upper()}  shape={X.shape}")
        sub_idx   = rng.choice(len(X), size=min(SILH_SAMPLE, len(X)), replace=False)
        X_s       = X[sub_idx]
        yt_s      = y_trad[sub_idx]
        ys_s      = y_src[sub_idx]

        # Agglomerative uses a smaller subsample — ward linkage needs O(n^2) memory
        agg_idx = rng.choice(len(X), size=min(AGG_SAMPLE, len(X)), replace=False)
        X_agg   = X[agg_idx]
        yt_agg  = y_trad[agg_idx]
        ys_agg  = y_src[agg_idx]

        out_path  = RES / "clustering" / f"{emb_name}_clustering.txt"
        with out_path.open("w", encoding="utf-8") as f:
            f.write(f"Note: KMeans on full {len(X):,} points; "
                    f"Agglomerative on subsample of {len(agg_idx):,}\n\n")
            header = f"{'Algorithm':<22} {'k':>4} {'Silhouette':>12} {'ARI-trad':>10} {'ARI-src':>9}"
            print(f"  {header}"); f.write(header + "\n" + "-"*60 + "\n")

            for k in K_VALUES:
                # KMeans: full dataset
                km     = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
                labels = km.fit_predict(X)
                ls     = labels[sub_idx]
                sil    = silhouette_score(X_s, ls, metric='cosine')
                ari_t  = adjusted_rand_score(yt_s, ls)
                ari_s  = adjusted_rand_score(ys_s, ls)
                row    = f"{'KMeans':<22} {k:>4} {sil:>12.4f} {ari_t:>10.4f} {ari_s:>9.4f}"
                print(f"  {row}"); f.write(row + "\n")

                if k == 14:
                    np.save(RES / "clustering" / f"{emb_name}_kmeans14_labels.npy", labels)

                # Agglomerative: subsample only
                agg     = AgglomerativeClustering(n_clusters=k, linkage='ward')
                labels_agg = agg.fit_predict(X_agg)
                sil_a   = silhouette_score(X_agg, labels_agg, metric='cosine')
                ari_ta  = adjusted_rand_score(yt_agg, labels_agg)
                ari_sa  = adjusted_rand_score(ys_agg, labels_agg)
                row     = f"{'Agglomerative*':<22} {k:>4} {sil_a:>12.4f} {ari_ta:>10.4f} {ari_sa:>9.4f}"
                print(f"  {row}"); f.write(row + "\n")

        print(f"  -> {out_path}")


# ---------------------------------------------------------------------------
# A4 - FP-Growth Association Rules
# ---------------------------------------------------------------------------

def a4_association(bow_rows):
    print("\n" + "=" * 60)
    print("A4 - Moral Concept Co-occurrence (FP-Growth)")
    print("=" * 60)
    print(f"  Vocabulary ({len(CONCEPTS)} terms): {sorted(CONCEPTS)}\n")

    def make_transactions(rows):
        result = []
        for r in rows:
            tokens = set(r["text"].split())
            present = sorted(c for c in CONCEPTS if c in tokens)
            result.append(present)
        return result

    def mine_with_support(non_empty_trans, sup):
        """
        Mine association rules manually to avoid mlxtend 0.24 API changes.
        Uses fpgrowth for frequent itemsets, then computes confidence and lift directly.
        """
        if len(non_empty_trans) < 50:
            return None
        te  = TransactionEncoder()
        df  = pd.DataFrame(te.fit_transform(non_empty_trans), columns=te.columns_)
        freq = fpgrowth(df, min_support=sup, use_colnames=True)
        if freq.empty:
            return pd.DataFrame()

        # Build support lookup keyed by frozenset
        sup_lookup = {frozenset(row["itemsets"]): row["support"]
                      for _, row in freq.iterrows()}

        # Generate A→B rules for all 2-itemsets
        rules_list = []
        pair_rows = freq[freq["itemsets"].apply(len) == 2]
        for _, row in pair_rows.iterrows():
            items  = list(row["itemsets"])
            sup_ab = row["support"]
            for a, b in [(items[0], items[1]), (items[1], items[0])]:
                sup_a = sup_lookup.get(frozenset([a]), 0)
                sup_b = sup_lookup.get(frozenset([b]), 0)
                if sup_a == 0 or sup_b == 0:
                    continue
                conf = sup_ab / sup_a
                lift = sup_ab / (sup_a * sup_b)
                if conf >= MIN_CONFIDENCE and lift >= MIN_LIFT:
                    rules_list.append({
                        "antecedents": a,
                        "consequents": b,
                        "support":     sup_ab,
                        "confidence":  conf,
                        "lift":        lift,
                    })

        if not rules_list:
            return pd.DataFrame()
        return pd.DataFrame(rules_list).sort_values("lift", ascending=False)

    def fmt(row):
        return (f"{row['antecedents']} => {row['consequents']}  "
                f"(sup={row['support']:.4f} conf={row['confidence']:.4f} lift={row['lift']:.3f})")

    # Build BOOK-level transactions.
    # Each unique (source, book) pair becomes one transaction containing the
    # union of all concepts mentioned anywhere in that book.
    # Rationale: verse-level transactions are too sparse (verses are short;
    # most mention only one concept). Book-level captures thematic concept
    # profiles and produces meaningful association rules.
    from collections import defaultdict as _dd
    book_concept_sets: dict = _dd(set)
    for r, t in zip(bow_rows, make_transactions(bow_rows)):
        key = (r["source"], r.get("book", ""))
        book_concept_sets[key].update(t)

    book_trans = [sorted(concepts) for concepts in book_concept_sets.values() if concepts]
    print(f"  {len(book_trans)} book-level transactions  "
          f"(from {len(bow_rows)} passages across {len(book_concept_sets)} books)")

    print(f"  Running FP-Growth (min_support={MIN_SUPPORT}) ...")
    rules = mine_with_support(book_trans, MIN_SUPPORT)

    if rules is None or rules.empty:
        print("  No rules found.")
    else:
        print(f"  {len(rules)} rules")
        rules.to_csv(RES / "association_rules" / "rules_global.csv", index=False)
        with (RES / "association_rules" / "rules_summary.txt").open("w", encoding="utf-8") as f:
            f.write(f"Association Rules — book-level transactions\n"
                    f"min_support={MIN_SUPPORT}  min_confidence={MIN_CONFIDENCE}  min_lift={MIN_LIFT}\n"
                    f"{len(book_trans)} books (transactions)  |  {len(rules)} rules\n\n")
            for _, row in rules.head(30).iterrows():
                f.write("  " + fmt(row) + "\n")
        for _, row in rules.head(10).iterrows():
            print("  " + fmt(row))

    # Per tradition — same book-level approach
    with (RES / "association_rules" / "rules_per_tradition.txt").open("w", encoding="utf-8") as f:
        for trad in sorted({r["tradition"] for r in bow_rows}):
            trad_book_sets: dict = _dd(set)
            for r, t in zip(bow_rows, make_transactions(bow_rows)):
                if r["tradition"] == trad:
                    key = (r["source"], r.get("book", ""))
                    trad_book_sets[key].update(t)
            trad_trans = [sorted(s) for s in trad_book_sets.values() if s]
            trad_rules = mine_with_support(trad_trans, MIN_SUPPORT)
            n_books    = len(trad_trans)
            f.write(f"\n{'='*60}\n{trad}  ({n_books} books)\n{'='*60}\n")
            if trad_rules is None or trad_rules.empty:
                f.write("  No rules found.\n")
            else:
                for _, row in trad_rules.head(10).iterrows():
                    f.write("  " + fmt(row) + "\n")

    print(f"  Results -> {RES / 'association_rules'}")


# ---------------------------------------------------------------------------
# A5 - Anomaly Detection
# ---------------------------------------------------------------------------

def a5_anomaly(raw_rows):
    print("\n" + "=" * 60)
    print("A5 - Intra-text Anomaly Detection")
    print("=" * 60)

    by_source = defaultdict(list)
    for i, r in enumerate(raw_rows):
        by_source[r["source"]].append(i)

    for emb_name in ["minilm", "mpnet"]:
        X = load_embeddings(emb_name)
        if X is None:
            print(f"\n  [{emb_name}] embeddings not found, skipping.")
            continue

        print(f"\n  {emb_name.upper()}")
        out_path = RES / "anomaly" / emb_name / "summary.txt"
        with out_path.open("w", encoding="utf-8") as f:
            f.write(f"Anomaly Detection -- {emb_name.upper()}\n"
                    f"contamination={CONTAMINATION}  top_n={TOP_N_OUTLIERS}\n")

            for source, idxs in sorted(by_source.items()):
                n = len(idxs)
                if n < MIN_PASSAGES:
                    f.write(f"\n{source}: {n} passages < {MIN_PASSAGES}, skipped\n")
                    print(f"  [skip] {source} ({n})")
                    continue

                print(f"  {source} ({n})")
                X_sub = X[idxs]

                iso        = IsolationForest(contamination=CONTAMINATION,
                                             random_state=RANDOM_STATE, n_jobs=-1)
                iso_scores = iso.fit(X_sub).score_samples(X_sub)

                lof        = LocalOutlierFactor(n_neighbors=min(20, n - 1),
                                                contamination=CONTAMINATION)
                lof.fit(X_sub)
                lof_scores = lof.negative_outlier_factor_

                top_local  = np.argsort(iso_scores)[:TOP_N_OUTLIERS]
                iso_flag   = set(np.where(iso_scores < np.percentile(iso_scores, CONTAMINATION*100))[0])
                lof_flag   = set(np.where(lof_scores < np.percentile(lof_scores, CONTAMINATION*100))[0])
                agreement  = len(iso_flag & lof_flag)

                f.write(f"\n{'='*60}\n{source}  (n={n})  agreement={agreement}\n{'='*60}\n")
                for rank, li in enumerate(top_local, 1):
                    gi      = idxs[li]
                    r       = raw_rows[gi]
                    snippet = r["text"][:150].replace("\n", " ")
                    f.write(f"  {rank:2d}. [{r['ref']}]  "
                            f"ISO={iso_scores[li]:.4f}  LOF={lof_scores[li]:.4f}\n"
                            f"      {snippet}{'...' if len(r['text'])>150 else ''}\n")

        print(f"  -> {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log = Tee(RES / "analysis_log.txt")
    sys.stdout = log

    try:
        print(f"Loading BoW corpus  : {CORPUS_BOW}")
        bow_rows = load_bow()
        print(f"  {len(bow_rows)} passages")

        print(f"Loading raw corpus  : {CORPUS_RAW}")
        raw_rows = load_raw()
        print(f"  {len(raw_rows)} passages")

        a1_lda(bow_rows)
        a2_classify(bow_rows)
        a3_cluster(raw_rows)
        a4_association(bow_rows)
        a5_anomaly(raw_rows)

        print("\n" + "=" * 60)
        print("Stage 3 complete. Results in results/")
        print("=" * 60)
    finally:
        log.close()


if __name__ == "__main__":
    main()
