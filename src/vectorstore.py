"""A tiny vector database, built from scratch so you can see exactly how one works.

A **vector database** stores vectors (embeddings) plus some metadata, and answers
one core question fast: *"which stored vectors are most similar to this query
vector?"* Production stores (Chroma, Supabase/pgvector, Pinecone, FAISS) add
persistence, scaling and filtering — but the heart of all of them is the cosine
similarity search below.

**Cosine similarity** measures the angle between two vectors: 1.0 = identical
direction (very similar), 0 = unrelated, -1 = opposite. Because our embeddings are
length-1, cosine similarity is just their dot product.
"""
from __future__ import annotations

import numpy as np


class SimpleVectorStore:
    """In-memory store: add vectors with metadata, then search by similarity."""

    def __init__(self):
        self._vectors: np.ndarray | None = None   # shape (n, dim)
        self._ids: list[str] = []
        self._metadata: list[dict] = []

    def add(self, ids: list[str], vectors: np.ndarray, metadata: list[dict]) -> None:
        """Store a batch of vectors. ``metadata[i]`` travels with ``vectors[i]``."""
        vectors = np.asarray(vectors, dtype="float32")
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
        self._ids.extend(ids)
        self._metadata.extend(metadata)

    def __len__(self) -> int:
        return len(self._ids)

    def search(self, query: np.ndarray, k: int = 3) -> list[dict]:
        """Return the ``k`` most similar items as dicts with id, score, metadata.

        ``query`` is one embedding vector. We compute cosine similarity against every
        stored vector and keep the top ``k``. (Fine for thousands of items; large
        production sets use an approximate index for speed.)
        """
        if self._vectors is None:
            return []
        q = np.asarray(query, dtype="float32").reshape(-1)
        sims = self._vectors @ q            # dot product = cosine (vectors are unit length)
        top = np.argsort(-sims)[:k]         # indices of the highest similarities
        return [
            {"id": self._ids[i], "score": float(sims[i]), **self._metadata[i]}
            for i in top
        ]


# --------------------------------------------------------------------------- #
# Optional production backends — shown for reference, not required to run.
# --------------------------------------------------------------------------- #
CHROMA_EXAMPLE = '''
# Chroma (local, persistent) — a drop-in upgrade from SimpleVectorStore:
import chromadb
client = chromadb.PersistentClient(path="chroma_db")
col = client.get_or_create_collection("maintenance_docs")
col.add(ids=ids, embeddings=vectors.tolist(), metadatas=metadata, documents=texts)
hits = col.query(query_embeddings=[query.tolist()], n_results=3)
'''

SUPABASE_EXAMPLE = '''
-- Supabase / pgvector (hosted) — vectors live next to relational data.
-- pgvector is pre-installed on Supabase; enable once:
create extension if not exists vector;
create table incident_signatures (
    id text primary key,
    failure_mode text,
    resolution text,
    embedding vector(384)               -- match your embedder's dim
);
create index on incident_signatures using hnsw (embedding vector_cosine_ops);
-- then query nearest neighbours with:  order by embedding <=> :query_vec limit 3;
'''
