from backend.embeddings.text_embedding import TextEmbedding
from backend.storage.vector_store import GLOBAL_VECTOR_STORE


class TextRetriever:
    def __init__(self):
        self.embedder = TextEmbedding()

    def search(self, query: str, top_k: int = 5):
        emb = self.embedder.embed(query)
        return GLOBAL_VECTOR_STORE.search(emb, top_k=top_k, modality="text")
