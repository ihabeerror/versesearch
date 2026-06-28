#!/usr/bin/env python3
"""
Stage 1 - Preprocessing
Reads all 14 parsed JSONL files from data/parsed/, applies a two-track NLP
pipeline, and writes per-text and merged corpus files.

Track 1 - raw  (data/preprocessed/raw/<name>.jsonl)
  Unicode NFC normalization + whitespace collapse only.
  Preserves original casing and punctuation -- used as SBERT input.

Track 2 - bow  (data/preprocessed/bow/<name>.jsonl)
  Unicode NFC -> lowercase -> spaCy tokenize -> remove extended stop words
  -> lemmatize -> alpha-only tokens of length > 1.
  Used by LDA, classification, and FP-Growth analyses.

Merged corpora:
  data/preprocessed/corpus_all_raw.jsonl
  data/preprocessed/corpus_all_bow.jsonl

Reproducibility notes
  - spaCy en_core_web_sm lemmatizer is deterministic (no random component).
  - Processing order follows sorted() on filenames for a stable row sequence.
  - The extended stop-word list below is the only subjective choice; all words
    are common function / reporting verbs or archaic pronouns that carry no
    thematic signal across this multi-tradition corpus.

Run:
  .venv/Scripts/python src/01_preprocess.py
"""

import sys
import re
import unicodedata
import json
from pathlib import Path

import spacy

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).parent.parent
PARSED  = ROOT / "data" / "parsed"
BOW_DIR = ROOT / "data" / "preprocessed" / "bow"
RAW_DIR = ROOT / "data" / "preprocessed" / "raw"
BOW_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Extended stop-word list
# Rationale: archaic pronouns (thou/thee/thy/ye), universal reporting verbs
# (said/saith/sayeth), and ubiquitous nouns (lord/god) appear in every text
# and add noise to BoW-based topic / classification models without conveying
# tradition-specific signal.
# ---------------------------------------------------------------------------
EXTRA_STOPS = {
    # archaic pronouns / determiners
    "thou", "thee", "thy", "ye", "thine",
    # archaic verbs
    "hath", "doth", "shalt", "wilt", "wouldst", "canst", "art",
    # reporting / filler verbs (very high frequency, low discrimination)
    "said", "say", "sayeth", "saith", "spake", "spoke",
    # near-universal religious nouns (every text has its own word for these)
    "lord", "god",
    # archaic adverbs / discourse markers
    "unto", "yea", "nay", "verily", "lo", "behold", "thus",
    "whereby", "wherefore", "therefore", "thereof", "therein",
    # extremely common action / motion verbs
    "come", "go", "make", "know", "give", "take", "bring",
    "pass", "set", "put", "turn", "let", "keep",
    # generic high-frequency nouns
    "man", "men", "day", "time", "way", "thing", "people",
    "son", "father", "mother", "hand", "eye", "heart",
    # structural labels that leak into text
    "chapter", "verse", "book",
}


# ---------------------------------------------------------------------------
# NLP helpers
# ---------------------------------------------------------------------------

def load_nlp() -> spacy.language.Language:
    """Load en_core_web_sm with parser and NER disabled (only need tagger + lemmatizer)."""
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    nlp.max_length = 5_000_000
    for word in EXTRA_STOPS:
        nlp.vocab[word].is_stop = True
    return nlp


def clean_raw(text: str) -> str:
    """Unicode NFC + collapse whitespace. No other changes -- preserves SBERT-friendliness."""
    return re.sub(r'\s+', ' ', unicodedata.normalize("NFC", text)).strip()


def make_bow(doc: spacy.tokens.Doc) -> str:
    """
    Return bag-of-words string from a spaCy Doc:
      - alpha tokens only (no digits, punctuation)
      - length > 1 (filters lone letters)
      - not a stop word (spaCy defaults + EXTRA_STOPS)
      - lemmatized and lowercased
    """
    tokens = [
        t.lemma_.lower()
        for t in doc
        if t.is_alpha and not t.is_stop and len(t.text) > 1
    ]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------

def process_file(jsonl_path: Path, nlp: spacy.language.Language):
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    bow_rows: list[dict] = []
    raw_rows: list[dict] = []

    # Run spaCy in batch for efficiency
    nfc_texts = [unicodedata.normalize("NFC", r["text"]) for r in rows]
    for doc, row in zip(nlp.pipe(nfc_texts, batch_size=512), rows):
        meta = {k: v for k, v in row.items() if k != "text"}
        raw_rows.append({"text": clean_raw(row["text"]), **meta})
        bow_rows.append({"text": make_bow(doc), **meta})

    name = jsonl_path.name
    (BOW_DIR / name).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in bow_rows),
        encoding="utf-8",
    )
    (RAW_DIR / name).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows),
        encoding="utf-8",
    )
    return bow_rows, raw_rows, len(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    nlp = load_nlp()
    all_bow: list[dict] = []
    all_raw: list[dict] = []

    parsed_files = sorted(PARSED.glob("*.jsonl"))
    if not parsed_files:
        print("No parsed files found in data/parsed/. Run 00_parse.py first.")
        sys.exit(1)

    print(f"Found {len(parsed_files)} parsed files.\n")

    for path in parsed_files:
        print(f"  {path.name:<45}", end=" ", flush=True)
        bow_rows, raw_rows, n = process_file(path, nlp)
        all_bow.extend(bow_rows)
        all_raw.extend(raw_rows)
        print(f"{n:>6} passages")

    # Write merged corpora (row order = sorted file order, stable across runs)
    out_bow = ROOT / "data" / "preprocessed" / "corpus_all_bow.jsonl"
    out_raw = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"
    out_bow.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_bow),
        encoding="utf-8",
    )
    out_raw.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_raw),
        encoding="utf-8",
    )

    print(f"\nTotal passages : {len(all_bow)}")
    print(f"Output dirs    : data/preprocessed/bow/  and  data/preprocessed/raw/")
    print(f"Merged corpora : corpus_all_bow.jsonl  and  corpus_all_raw.jsonl")


if __name__ == "__main__":
    main()
