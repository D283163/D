from fastapi import APIRouter
from pydantic import BaseModel

from backend.rag.multimodal_rag import GLOBAL_RAG_ENGINE

router = APIRouter()


class RagRequest(BaseModel):
    question: str
    top_k: int = 5


@router.post("/ask")
def ask_rag(req: RagRequest):
    return GLOBAL_RAG_ENGINE.answer(req.question, top_k=req.top_k)
