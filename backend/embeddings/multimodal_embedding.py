from pathlib import Path

from backend.embeddings.text_embedding import TextEmbedding
from backend.embeddings.image_embedding import ImageEmbedding


class MultiModalEmbedding:
    def __init__(self):
        self.text = TextEmbedding()
        self.image = ImageEmbedding()

    def embed_text(self, text: str) -> list[float]:
        return self.text.embed(text)

    def embed_image(self, path: str | Path) -> list[float]:
        return self.image.embed_image(path)

    def embed_text_for_image_search(self, text: str) -> list[float]:
        return self.image.embed_text_for_image_search(text)
