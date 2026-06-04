from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.upload_api import router as upload_router
from backend.api.chat_api import router as chat_router
from backend.api.vision_api import router as vision_router
from backend.api.rag_api import router as rag_router
from backend.api.agent_api import router as agent_router

app = FastAPI(
    title="OmniEngineer Copilot",
    description="Multimodal RAG + Vision + Agent engineering scaffold",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router, prefix="/api/upload", tags=["upload"])
app.include_router(chat_router, prefix="/api/chat", tags=["chat"])
app.include_router(vision_router, prefix="/api/vision", tags=["vision"])
app.include_router(rag_router, prefix="/api/rag", tags=["rag"])
app.include_router(agent_router, prefix="/api/agent", tags=["agent"])


@app.get("/")
def root():
    return {
        "name": "OmniEngineer Copilot",
        "status": "running",
        "docs": "/docs",
        "modules": [
            "document-rag",
            "opencv",
            "yolo",
            "clip",
            "grounding-dino",
            "sam",
            "vlm",
            "agent",
            "code-search",
        ],
    }
