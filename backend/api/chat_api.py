from fastapi import APIRouter
from pydantic import BaseModel

from backend.models.llm_client import LLMClient

router = APIRouter()
llm = LLMClient()


class ChatRequest(BaseModel):
    message: str


@router.post("/")
def chat(req: ChatRequest):
    answer = llm.generate(req.message)
    return {"answer": answer}
