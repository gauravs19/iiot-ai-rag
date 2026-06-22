"""Turn text into vectors ("embeddings").

An **embedding** is a list of numbers that captures the *meaning* of a piece of
text, so that similar meanings end up as nearby vectors. We use a small, free,
local model (sentence-transformers / MiniLM). If that model can't be loaded
(offline, or not installed), we automatically fall back to a classic **TF-IDF**
vectoriser so the notebooks still run.

TF-IDF = Term Frequency–Inverse Document Frequency: a simple, word-counting way to
turn text into vectors (no neural network needed).
"""
from __future__ import annotations

import numpy as np


def _l2_normalise(mat: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product equals cosine similarity."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


class Embedder:
    """Encodes text -> unit vectors. Picks the best available backend."""

    def __init__(self, backend: str = "auto", model_name: str = "all-MiniLM-L6-v2"):
        self.backend = backend
        self.model_name = model_name
        self._model = None
        self._tfidf = None
        if backend in ("auto", "sbert"):
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(model_name)
                self.backend = "sbert"
            except Exception as exc:
                if backend == "sbert":
                    raise
                print(f"[embeddings] sentence-transformers unavailable ({exc}); "
                      "falling back to TF-IDF.")
                self.backend = "tfidf"
        else:
            self.backend = "tfidf"

    def fit(self, corpus: list[str]) -> "Embedder":
        """Only needed for TF-IDF, which learns its vocabulary from the corpus."""
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(stop_words="english")
            self._tfidf.fit(corpus)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, dim) array of unit-length embedding vectors."""
        if isinstance(texts, str):
            texts = [texts]
        if self.backend == "sbert":
            vecs = np.asarray(self._model.encode(texts, show_progress_bar=False),
                              dtype="float32")
        else:
            if self._tfidf is None:
                raise RuntimeError("TF-IDF backend must be .fit(corpus) before encode().")
            vecs = self._tfidf.transform(texts).toarray().astype("float32")
        return _l2_normalise(vecs)

    @property
    def dim(self) -> int:
        if self.backend == "sbert":
            return int(self._model.get_sentence_embedding_dimension())
        return len(self._tfidf.vocabulary_) if self._tfidf else -1
