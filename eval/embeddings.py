"""Embedding-based matching, to compare against TF-IDF.

Texts are embedded with nomic-embed-text through Ollama and cached on disk, so repeat runs
only embed what is new. Needs Ollama running with nomic-embed-text pulled.
"""

import hashlib
import json

import numpy as np

from common import EVAL_DIR

MODEL = "nomic-embed-text"
CACHE_FILE = EVAL_DIR / "embeddings_cache.json"

# nomic-embed-text expects a task prefix on every input.
QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "


class Embedder:
    def __init__(self, embed=None):
        if embed is None:
            import ollama

            embed = lambda text: ollama.embeddings(model=MODEL, prompt=text)["embedding"]
        self._embed = embed
        self._cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}

    def vector(self, text):
        key = hashlib.sha256(f"{MODEL}:{text}".encode()).hexdigest()
        if key not in self._cache:
            self._cache[key] = self._embed(text)
        return np.array(self._cache[key])

    def save(self):
        CACHE_FILE.write_text(json.dumps(self._cache))


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def embedding_score(embedder, jd_text, cv_text):
    """Cosine similarity of the two embeddings, as a percentage like the TF-IDF score."""
    jd = embedder.vector(QUERY_PREFIX + jd_text)
    cv = embedder.vector(DOCUMENT_PREFIX + cv_text)
    return cosine(jd, cv) * 100
