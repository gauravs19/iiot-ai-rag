"""The RAG pipeline, assembled from the pieces — built from scratch so each step is visible.

RAG = Retrieval-Augmented Generation. Three steps:
  1. **Retrieve** — find the documents most relevant to the question (vector search).
  2. **Augment** — paste those documents into the prompt as context.
  3. **Generate** — ask the LLM to answer using that context.

This module wires together the knowledge base, embedder, vector store and LLM.
"""
from __future__ import annotations

from pathlib import Path

from . import llm
from .embeddings import Embedder
from .vectorstore import SimpleVectorStore


# --------------------------------------------------------------------------- #
# Step 1 — chunking: break documents into bite-sized passages
# --------------------------------------------------------------------------- #
def chunk_documents(kb_dir: Path | str, min_len: int = 40) -> list[dict]:
    """Split every .md file into paragraph chunks.

    Why chunk? Retrieval works best on small, focused passages — pasting a whole
    manual into the prompt would be wasteful and dilute relevance. We split on blank
    lines and keep chunks above a minimum length.
    """
    kb_dir = Path(kb_dir)
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, para in enumerate(p.strip() for p in text.split("\n\n")):
            if len(para) >= min_len:
                chunks.append({"id": f"{path.stem}#{i}", "text": para,
                               "source": path.name})
    return chunks


# --------------------------------------------------------------------------- #
# Step 2 — build the searchable index
# --------------------------------------------------------------------------- #
def build_index(chunks: list[dict], embedder: Embedder) -> SimpleVectorStore:
    """Embed every chunk and load it into the vector store."""
    texts = [c["text"] for c in chunks]
    embedder.fit(texts)                       # needed only for the TF-IDF backend
    vectors = embedder.encode(texts)
    store = SimpleVectorStore()
    store.add(ids=[c["id"] for c in chunks], vectors=vectors,
              metadata=[{"text": c["text"], "source": c["source"]} for c in chunks])
    return store


def retrieve(query: str, store: SimpleVectorStore, embedder: Embedder, k: int = 3) -> list[dict]:
    """Embed the query and return the ``k`` most similar chunks."""
    q_vec = embedder.encode([query])[0]
    return store.search(q_vec, k=k)


# --------------------------------------------------------------------------- #
# Step 3 — the full answer: retrieve -> augment -> generate
# --------------------------------------------------------------------------- #
def answer(query: str, store: SimpleVectorStore, embedder: Embedder,
           k: int = 3, model: str = llm.DEFAULT_MODEL) -> dict:
    """Run the complete RAG flow and return the answer plus its sources."""
    hits = retrieve(query, store, embedder, k=k)
    contexts = [f"[{h['source']}] {h['text']}" for h in hits]
    response = llm.generate_answer(query, contexts, model=model)
    return {"answer": response, "hits": hits}
