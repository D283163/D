from pathlib import Path

from backend.embeddings.multimodal_embedding import MultiModalEmbedding
from backend.storage.vector_store import GLOBAL_VECTOR_STORE


class ImageRetriever:
    def __init__(self):
        self.embedder = MultiModalEmbedding()

    def search_by_text(self, query: str, top_k: int = 5):
        emb = self.embedder.embed_text_for_image_search(query)
        return GLOBAL_VECTOR_STORE.search(emb, top_k=top_k, modality="image")

    def search_by_image(self, image_path: str | Path, top_k: int = 5):
        emb = self.embedder.embed_image(image_path)
        return GLOBAL_VECTOR_STORE.search(emb, top_k=top_k, modality="image")
