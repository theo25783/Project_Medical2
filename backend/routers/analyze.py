from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.pipeline import run_pipeline, get_task

router = APIRouter()


class AnalyzeRequest(BaseModel):
    chief_complaint: str
    present_illness: str
    past_history: str
    current_medications: list[str]
    allergies: list[str] = []


@router.post("/analyze")
async def start_analysis(request: AnalyzeRequest):
    task_id = await run_pipeline(request.model_dump())
    return {"task_id": task_id, "status": "processing"}


@router.get("/analyze/{task_id}/status")
def get_analysis_status(task_id: str):
    task = get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, **task}
