#!/usr/bin/env python3
"""
Stage 4 - Semantic Verse Retrieval System (Gradio UI)

Two query modes:
  Mode 1 - Select a verse from the corpus (precomputed embedding, no re-encoding)
  Mode 2 - Free-text query (encoded on the fly)

Hierarchical filter (tree structure):
  Tradition (top node) → Specific text / branch (child node)
  Selecting a tradition scopes the child dropdown to that tradition's texts.
  For Christianity the child dropdown includes denomination-aware Bible options.

Run:
  .venv/Scripts/python src/04_retrieval.py
  Opens at http://127.0.0.1:7860
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import gradio as gr
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT    = Path(__file__).parent.parent
EMB_DIR = ROOT / "embeddings"
RAW_IDX = ROOT / "data" / "preprocessed" / "corpus_all_raw.jsonl"

MODEL_IDS = {
    "minilm": "paraphrase-MiniLM-L6-v2",
    "mpnet":  "all-mpnet-base-v2",
}

SOURCE_DISPLAY = {
    "Tanakh": "Tanakh / Old Testament",
}

CATHOLIC_DEUT = {
    "Tobit", "Judith", "Maccabees I", "Maccabees II",
    "Wisdom", "Wisdom of Solomon",
    "Sirach", "Wisdom Of Jesus The Son Of Sirach (Ecclesiasticus)",
    "Baruch",
}

# ---------------------------------------------------------------------------
# Hierarchical scope options
# Top key = tradition label shown in first dropdown
# Value = ordered list of child scope labels shown in second dropdown
# ---------------------------------------------------------------------------
SCOPE_TREE = {
    "Christianity": [
        "All Christian texts",
        "Bible — Protestant  (NT only)",
        "Bible — Catholic  (NT + Deuterocanon)",
        "Bible — Orthodox  (NT + full Deuterocanon)",
        "Apostolic Constitutions",
        "Desert Fathers",
    ],
    "Islam": [
        "All Islamic texts",
        "Quran",
        "Sahih al-Bukhari  (Sunni)",
        "Kitab al-Kafi  (Shia)",
    ],
    "Judaism": [
        "All Jewish texts",
        "Tanakh / Old Testament",
        "Mishnah",
    ],
    "Hinduism": [
        "All Hindu texts",
        "Bhagavad Gita",
        "Yoga Sutras",
    ],
    "Buddhism": [
        "All Buddhist texts",
        "Dhammapada",
        "Udana",
        "Visuddhimagga",
    ],
}

ALL_TRADITIONS = ["All traditions"] + list(SCOPE_TREE.keys())


def passage_allowed(r, tradition: str, scope: str) -> bool:
    """Return True if passage r passes the hierarchical tradition/scope filter."""
    trad   = r.get("tradition", "")
    source = r.get("source", "")
    sub    = r.get("sub_tag", "")
    book   = r.get("book", "")

    # Top-level tradition filter
    if tradition != "All traditions" and trad != tradition:
        return False

    # Scope filter (child level)
    if scope in ("", None) or scope.startswith("All "):
        return True

    match scope:
        # Christianity
        case "Bible — Protestant  (NT only)":
            return source == "Bible" and sub == "nt"
        case "Bible — Catholic  (NT + Deuterocanon)":
            return source == "Bible" and (sub == "nt" or book in CATHOLIC_DEUT)
        case "Bible — Orthodox  (NT + full Deuterocanon)":
            return source == "Bible"
        case "Apostolic Constitutions":
            return source == "Apostolic Constitutions"
        case "Desert Fathers":
            return source == "Desert Fathers"
        # Islam
        case "Quran":
            return source == "Quran"
        case "Sahih al-Bukhari  (Sunni)":
            return source == "Sahih al-Bukhari"
        case "Kitab al-Kafi  (Shia)":
            return source == "Kitab al-Kafi"
        # Judaism
        case "Tanakh / Old Testament":
            return source == "Tanakh"
        case "Mishnah":
            return source == "Mishnah"
        # Hinduism
        case "Bhagavad Gita":
            return source == "Bhagavad Gita"
        case "Yoga Sutras":
            return source == "Yoga Sutras"
        # Buddhism
        case "Dhammapada":
            return source == "Dhammapada"
        case "Udana":
            return source == "Udana"
        case "Visuddhimagga":
            return source == "Visuddhimagga"

    return True


def build_mask(tradition: str, scope: str) -> np.ndarray:
    return np.array([passage_allowed(r, tradition, scope) for r in INDEX], dtype=bool)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_index():
    if not RAW_IDX.exists():
        return []
    return [json.loads(l) for l in RAW_IDX.read_text(encoding='utf-8').splitlines() if l.strip()]


def load_embeddings(key):
    path = EMB_DIR / key / "embeddings.npy"
    return np.load(path) if path.exists() else None


INDEX     = load_index()
EMB_CACHE = {k: load_embeddings(k) for k in MODEL_IDS}
ENC_CACHE = {}


def get_encoder(key):
    if key not in ENC_CACHE:
        ENC_CACHE[key] = SentenceTransformer(MODEL_IDS[key])
    return ENC_CACHE[key]


# ---------------------------------------------------------------------------
# Verse search (Mode 1)
# ---------------------------------------------------------------------------

def search_verses(query: str, max_results: int = 25):
    q = query.strip().lower()
    if not q or not INDEX:
        return []
    # For ref matching: don't allow a digit immediately after the query string,
    # so "genesis 1:2" won't match "genesis 1:20".
    ref_pat = re.compile(re.escape(q) + r"(?!\d)", re.IGNORECASE)
    results = []
    for i, r in enumerate(INDEX):
        if ref_pat.search(r["ref"]) or q in r["text"].lower():
            snippet = r["text"][:80].replace("\n", " ")
            label   = f"{r['ref']}  |  {r['source']}  |  {snippet}..."
            results.append((label, i))
        if len(results) >= max_results:
            break
    return results


# ---------------------------------------------------------------------------
# Retrieval core
# ---------------------------------------------------------------------------

def _retrieve(q_vec, tradition, scope, top_k, model_key):
    emb = EMB_CACHE.get(model_key)
    if emb is None:
        return "Embeddings not found. Run `02_embed.py` first.", ""

    mask    = build_mask(tradition, scope)
    allowed = np.where(mask)[0]
    if len(allowed) == 0:
        return "No passages match the selected filters.", ""

    scores     = emb[allowed] @ q_vec
    sorted_pos = np.argsort(scores)[::-1]

    def render(positions):
        lines = []
        for p in positions:
            gi   = allowed[p]
            r    = INDEX[gi]
            sc   = scores[p]
            tag  = r.get("tradition", "")
            br   = r.get("branch", "")
            if br:
                tag += f" / {br}"
            text    = r["text"]
            preview = text[:300]
            rest    = text[300:]
            if rest:
                body = (
                    f"{preview}"
                    f"<details><summary><em>Show full text…</em></summary>"
                    f"<p>{rest}</p></details>"
                )
            else:
                body = preview
            src = SOURCE_DISPLAY.get(r["source"], r["source"])
            lines.append(
                f"**{r['ref']}** &nbsp; `{src}` &nbsp; *{tag}*"
                f" &nbsp; score: `{sc:.4f}`\n\n{body}"
            )
        return "\n\n---\n\n".join(lines)

    return render(sorted_pos[:top_k]), render(sorted_pos[-top_k:][::-1])


def retrieve_from_index(global_idx, model_key, tradition, scope, top_k):
    emb = EMB_CACHE.get(model_key)
    if emb is None:
        return "Embeddings not found. Run `02_embed.py` first.", ""
    if global_idx is None:
        return "Select a verse from the search results first.", ""
    q_vec = emb[int(global_idx)]
    return _retrieve(q_vec, tradition, scope, top_k, model_key)


def retrieve_from_text(query, model_key, tradition, scope, top_k):
    if not query.strip():
        return "Enter a query above.", ""
    encoder = get_encoder(model_key)
    q_vec   = encoder.encode([query.strip()], normalize_embeddings=True)[0]
    return _retrieve(q_vec, tradition, scope, top_k, model_key)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

EMB_STATUS = {k: "ready" if EMB_CACHE[k] is not None else "not generated" for k in MODEL_IDS}


def build_ui():
    with gr.Blocks(title="Sacred Texts Retrieval", theme=gr.themes.Soft()) as demo:

        gr.Markdown(
            "# Sacred Texts Semantic Retrieval\n"
            "Find the most **similar** and most **different** passages across "
            "14 religious texts from 5 traditions.\n\n"
            + "  |  ".join(f"`{k}`: {v}" for k, v in EMB_STATUS.items())
        )

        # ── Filter row ────────────────────────────────────────────────────
        with gr.Row():
            model_dd = gr.Dropdown(
                choices=list(MODEL_IDS.keys()), value="minilm",
                label="Embedding model",
                info="MiniLM = faster  |  MPNet = higher quality",
                scale=1,
            )
            tradition_dd = gr.Dropdown(
                choices=ALL_TRADITIONS, value="All traditions",
                label="Tradition",
                scale=1,
            )
            scope_dd = gr.Dropdown(
                choices=[], value=None,
                label="Specific text / branch",
                info="Select a tradition first",
                interactive=True, visible=False,
                scale=2,
            )
            topk_sl = gr.Slider(minimum=3, maximum=20, value=10, step=1,
                                label="k (results per side)", scale=1)

        # Cascade: tradition → scope options
        def on_tradition_change(tradition):
            if tradition == "All traditions" or tradition not in SCOPE_TREE:
                return gr.Dropdown(choices=[], value=None, visible=False)
            choices = SCOPE_TREE[tradition]
            return gr.Dropdown(choices=choices, value=choices[0], visible=True)

        tradition_dd.change(
            fn=on_tradition_change,
            inputs=[tradition_dd],
            outputs=[scope_dd],
        )

        # ── Query modes ───────────────────────────────────────────────────
        with gr.Tabs():

            with gr.Tab("Mode 1 — Select a verse from corpus"):
                gr.Markdown(
                    "Search by **reference** (e.g. `John 3`, `Surah 2`, `Psalm 23`) "
                    "or **keyword** (e.g. `forgiveness`). Select a verse, then click **Find**."
                )
                with gr.Row():
                    verse_search     = gr.Textbox(
                        label="Search reference or keyword",
                        placeholder="e.g.  John 3  or  compassion",
                        scale=4,
                    )
                    verse_search_btn = gr.Button("Search", scale=1)

                verse_radio   = gr.Radio(label="Select a verse", choices=[],
                                         interactive=True, visible=False)
                selected_idx  = gr.State(value=None)
                idx_map       = gr.State(value={})
                selected_info = gr.Markdown(visible=False)
                find_btn      = gr.Button("Find Similar & Opposing Passages", variant="primary")

            with gr.Tab("Mode 2 — Free-text query"):
                gr.Markdown(
                    "Type any phrase, concept, or question and hit **Search**."
                )
                with gr.Row():
                    query_box  = gr.Textbox(
                        label="Query",
                        placeholder="e.g.  love your enemies  or  the soul after death",
                        lines=3, scale=4,
                    )
                    search_btn = gr.Button("Search", variant="primary", scale=1)

        # ── Results ───────────────────────────────────────────────────────
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Most Similar (supporting)")
                top_out = gr.Markdown(value="*Results will appear here.*")
            with gr.Column():
                gr.Markdown("### Most Distant")
                bot_out = gr.Markdown(value="*Results will appear here.*")

        # ── Callbacks ─────────────────────────────────────────────────────

        def on_verse_search(query):
            results = search_verses(query)
            if not results:
                return (
                    gr.Radio(choices=[], visible=False),
                    gr.Markdown(value="No results found.", visible=True),
                    {},
                )
            labels        = [label for label, _ in results]
            label_to_idx  = {label: idx for label, idx in results}
            return (
                gr.Radio(choices=labels, value=None, visible=True),
                gr.Markdown(value=f"*{len(results)} verses found — select one.*", visible=True),
                label_to_idx,
            )

        verse_search_btn.click(
            fn=on_verse_search,
            inputs=[verse_search],
            outputs=[verse_radio, selected_info, idx_map],
        )
        verse_search.submit(
            fn=on_verse_search,
            inputs=[verse_search],
            outputs=[verse_radio, selected_info, idx_map],
        )

        def on_verse_select(label, label_map):
            if not label or not label_map:
                return None, gr.Markdown(visible=False)
            idx = label_map.get(label)
            if idx is None:
                return None, gr.Markdown(visible=False)
            r    = INDEX[idx]
            src  = SOURCE_DISPLAY.get(r["source"], r["source"])
            info = (f"**Selected:** {r['ref']}  |  {src}  |  "
                    f"{r.get('tradition', '')}\n\n"
                    + r["text"][:300] + ("..." if len(r["text"]) > 300 else ""))
            return idx, gr.Markdown(value=info, visible=True)

        verse_radio.change(
            fn=on_verse_select,
            inputs=[verse_radio, idx_map],
            outputs=[selected_idx, selected_info],
        )

        find_btn.click(
            fn=retrieve_from_index,
            inputs=[selected_idx, model_dd, tradition_dd, scope_dd, topk_sl],
            outputs=[top_out, bot_out],
        )

        search_btn.click(
            fn=retrieve_from_text,
            inputs=[query_box, model_dd, tradition_dd, scope_dd, topk_sl],
            outputs=[top_out, bot_out],
        )
        query_box.submit(
            fn=retrieve_from_text,
            inputs=[query_box, model_dd, tradition_dd, scope_dd, topk_sl],
            outputs=[top_out, bot_out],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
