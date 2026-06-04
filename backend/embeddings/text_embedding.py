from __future__ import annotations

import hashlib
import numpy as np

from backend.utils.config import TEXT_EMBEDDING_BACKEND, TEXT_EMBEDDING_MODEL, get_device


class TextEmbedding:
    """Text embedding adapter.

    默认 hash embedding，零依赖、能跑通流程。
    设置 TEXT_EMBEDDING_BACKEND=sentence_transformer 后，使用 sentence-transformers。
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.backend = TEXT_EMBEDDING_BACKEND
        self.model = None

        if self.backend == "sentence_transformer":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(TEXT_EMBEDDING_MODEL, device=get_device())
                self.dim = self.model.get_sentence_embedding_dimension()
            except Exception as e:
                print(f"[TextEmbedding] sentence-transformer load failed, fallback to hash: {e}")
                self.backend = "hash"

    def embed(self, text: str) -> list[float]:
        if self.backend == "sentence_transformer" and self.model is not None:
            vec = self.model.encode(text, normalize_embeddings=True)
            return vec.astype("float32").tolist()

        return self._hash_embed(text)

    def _hash_embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split()
        if not tokens:
            return vec.tolist()

        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()
