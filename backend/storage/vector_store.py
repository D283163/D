from __future__ import annotations

import uuid
import numpy as np

from backend.utils.config import VECTOR_BACKEND, QDRANT_URL, QDRANT_COLLECTION_PREFIX


class InMemoryVectorStore:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, item_id: str, embedding: list[float], payload: dict):
        self.items.append({
            "id": item_id,
            "embedding": np.array(embedding, dtype=np.float32),
            "payload": payload,
        })

    def search(self, query_embedding: list[float], top_k: int = 5, modality: str | None = None) -> list[dict]:
        if not self.items:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        scored = []
        for item in self.items:
            payload = item["payload"]
            if modality and payload.get("modality") != modality:
                continue
            v = item["embedding"]
            # skip mismatched dimensions
            if v.shape[0] != q.shape[0]:
                continue
            v_norm = np.linalg.norm(v)
            if v_norm > 0:
                v = v / v_norm
            score = float(np.dot(q, v))
            scored.append({"id": item["id"], "score": score, "payload": payload})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


class QdrantVectorStore:
    """Qdrant backend with one collection per modality+dimension.

    Example collection names:
    - omni_text_384
    - omni_image_512
    """

    def __init__(self):
        try:
            from qdrant_client import QdrantClient
            self.client = QdrantClient(url=QDRANT_URL)
        except Exception as e:
            raise RuntimeError(f"Qdrant client init failed: {e}")

        self.prefix = QDRANT_COLLECTION_PREFIX

    def _collection_name(self, modality: str, dim: int) -> str:
        safe_modality = modality or "mixed"
        return f"{self.prefix}_{safe_modality}_{dim}"

    def _ensure_collection(self, collection_name: str, dim: int):
        from qdrant_client.models import Distance, VectorParams

        collections = self.client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        if not exists:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def _safe_point_id(self, item_id: str) -> str:
        # Qdrant point IDs accept integers or UUIDs. Convert arbitrary chunk_id to deterministic UUID.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, item_id))

    def add(self, item_id: str, embedding: list[float], payload: dict):
        from qdrant_client.models import PointStruct

        modality = payload.get("modality", "mixed")
        dim = len(embedding)
        collection_name = self._collection_name(modality, dim)
        self._ensure_collection(collection_name, dim)

        payload = dict(payload)
        payload["original_id"] = item_id

        self.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=self._safe_point_id(item_id),
                    vector=embedding,
                    payload=payload,
                )
            ],
        )

    def search(self, query_embedding: list[float], top_k: int = 5, modality: str | None = None) -> list[dict]:
        dim = len(query_embedding)
        modality = modality or "mixed"
        collection_name = self._collection_name(modality, dim)

        try:
            # Qdrant >= 1.10 query API
            response = self.client.query_points(
                collection_name=collection_name,
                query=query_embedding,
                limit=top_k,
                with_payload=True,
            )
            points = response.points
        except Exception:
            try:
                # Older qdrant-client fallback
                points = self.client.search(
                    collection_name=collection_name,
                    query_vector=query_embedding,
                    limit=top_k,
                    with_payload=True,
                )
            except Exception:
                return []

        results = []
        for p in points:
            payload = p.payload or {}
            results.append({
                "id": payload.get("original_id", str(p.id)),
                "score": float(p.score),
                "payload": payload,
            })
        return results


def create_vector_store():
    if VECTOR_BACKEND == "qdrant":
        try:
            return QdrantVectorStore()
        except Exception as e:
            print(f"[VectorStore] Qdrant unavailable, fallback to memory: {e}")
    return InMemoryVectorStore()


GLOBAL_VECTOR_STORE = create_vector_store()
