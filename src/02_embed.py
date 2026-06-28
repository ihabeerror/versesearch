#!/usr/bin/env python3
"""
Stage 2 - Dual SBERT Embedding
Encodes the full merged raw corpus with both sentence-transformer models sequentially.

Output per model:
  embeddings/minilm/embeddings.npy       -- float32, shape (N, 384), L2-normalised
  embeddings/minilm/passage_index.jsonl  -- row i metadata + text
  embeddings/mpnet/embeddings.npy        -- float32, shape (N, 768), L2-normalised
  embeddings/mpnet/passage_index.jsonl   -- same rows, same order

L2-normalised embeddings: cosine similarity = dot product (faster at retrieval time).
Row i in embeddings.npy always corresponds to line i in passage_index.jsonl.

Run:
  .venv/Scripts/python src/02_embed.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT       = Path(__file__).parent.parent
CORPUS_RAW = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"

# ---------------------------------------------------------------------------
# Model configuration
# Both jobs read the same input and write to separate output directories.
# Batch size: smaller = less VRAM. Reduce if you get CUDA out-of-memory.
# ---------------------------------------------------------------------------
JOBS = [
    {
        "model":      "paraphrase-MiniLM-L6-v2",
        "out":        ROOT / "embeddings" / "minilm",
        "batch_size": 256,
    },
    {
        "model":      "all-mpnet-base-v2",
        "out":        ROOT / "embeddings" / "mpnet",
        "batch_size": 64,
    },
]


def run_job(job: dict, texts: list[str], rows: list[dict]) -> None:
    model_name = job["model"]
    out_dir    = job["out"]
    batch_size = job["batch_size"]

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Model : {model_name}")
    print(f"Output: {out_dir}")
    print(f"{'='*60}")

    model = SentenceTransformer(model_name)

    print(f"Encoding {len(texts):,} passages (batch_size={batch_size}) ...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    emb_path = out_dir / "embeddings.npy"
    idx_path = out_dir / "passage_index.jsonl"

    np.save(emb_path, embeddings.astype(np.float32))
    print(f"Saved: {emb_path}  shape={embeddings.shape} dtype=float32")

    with idx_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved: {idx_path}  ({len(rows):,} rows)")

    # Free GPU memory before next job
    del model


def main():
    if not CORPUS_RAW.exists():
        print(f"ERROR: {CORPUS_RAW} not found. Run 01_preprocess.py first.")
        sys.exit(1)

    print(f"Loading corpus: {CORPUS_RAW}")
    rows = [
        json.loads(line)
        for line in CORPUS_RAW.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [r["text"] for r in rows]
    print(f"  {len(texts):,} passages")

    for job in JOBS:
        run_job(job, texts, rows)

    print(f"\n{'='*60}")
    print("Stage 2 complete. Both models embedded.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
