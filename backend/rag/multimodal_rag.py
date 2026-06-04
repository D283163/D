from backend.embeddings.multimodal_embedding import MultiModalEmbedding
from backend.storage.vector_store import GLOBAL_VECTOR_STORE
from backend.storage.metadata_db import GLOBAL_METADATA_DB
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.rag.context_builder import build_context
from backend.rag.citation_generator import make_citations
from backend.models.llm_client import LLMClient


class MultiModalRAGEngine:
    def __init__(self):
        self.embedder = MultiModalEmbedding()
        self.retriever = HybridRetriever()
        self.llm = LLMClient()

    def ingest_parsed_document(self, parsed):
        GLOBAL_METADATA_DB.add_file(parsed.file_id, parsed.metadata)

        for chunk in parsed.text_chunks:
            emb = self.embedder.embed_text(chunk["content"])
            GLOBAL_VECTOR_STORE.add(
                item_id=chunk["chunk_id"],
                embedding=emb,
                payload={
                    **chunk,
                    "file_id": parsed.file_id,
                    "file_type": parsed.file_type,
                },
            )

        for img in parsed.images:
            emb = self.embedder.embed_image(img["path"])
            GLOBAL_VECTOR_STORE.add(
                item_id=img.get("image_id", img["path"]),
                embedding=emb,
                payload={
                    **img,
                    "file_id": parsed.file_id,
                    "file_type": parsed.file_type,
                    "modality": "image",
                },
            )

        for table in parsed.tables:
            emb = self.embedder.embed_text(table.get("content", ""))
            GLOBAL_VECTOR_STORE.add(
                item_id=table["table_id"],
                embedding=emb,
                payload={
                    **table,
                    "file_id": parsed.file_id,
                    "file_type": parsed.file_type,
                    "modality": "text",
                },
            )

    def answer(self, question: str, top_k: int = 5) -> dict:
        results = self.retriever.search(question, top_k=top_k)
        context = build_context(results)

        prompt = f"""
你是一个多模态工程助手。请基于给定上下文回答用户问题。
如果上下文不足，请明确说明不足，不要编造。

用户问题：
{question}

检索上下文：
{context}
"""

        answer = self.llm.generate(prompt)
        return {
            "question": question,
            "answer": answer,
            "retrieved": results,
            "citations": make_citations(results),
        }


GLOBAL_RAG_ENGINE = MultiModalRAGEngine()
