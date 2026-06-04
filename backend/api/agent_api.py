from fastapi import APIRouter, UploadFile, File, Form
from pydantic import BaseModel

from backend.agents.executor import AgentExecutor
from backend.utils.file_utils import save_upload_file

router = APIRouter()
agent = AgentExecutor()


class AgentRequest(BaseModel):
    task: str
    repo_path: str | None = None


@router.post("/run")
def run_agent(req: AgentRequest):
    return agent.run(task=req.task, repo_path=req.repo_path)


@router.post("/run-with-image")
def run_agent_with_image(
    file: UploadFile = File(...),
    task: str = Form(...),
    repo_path: str | None = Form(None),
):
    path = save_upload_file(file)
    return agent.run(task=task, repo_path=repo_path, image_path=str(path))
