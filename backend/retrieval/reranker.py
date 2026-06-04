class Reranker:
    """Simple placeholder reranker.

    Replace with:
    - bge-reranker
    - cross encoder
    - LLM rerank
    - VLM rerank for image evidence
    """

    def rerank(self, query: str, results: list[dict]) -> list[dict]:
        return sorted(results, key=lambda x: x.get("score", 0), reverse=True)
