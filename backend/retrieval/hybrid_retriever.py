from backend.retrieval.text_retriever import TextRetriever
from backend.retrieval.image_retriever import ImageRetriever


class HybridRetriever:
    def __init__(self):
        self.text = TextRetriever()
        self.image = ImageRetriever()

    def search(self, query: str, top_k: int = 5) -> dict:
        return {
            "text_results": self.text.search(query, top_k=top_k),
            "image_results": self.image.search_by_text(query, top_k=top_k),
        }
