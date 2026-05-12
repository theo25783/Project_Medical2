import json
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from services.pipeline import run_pipeline, get_task

router = APIRouter()


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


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
    data = {"task_id": task_id, **task}
    return JSONResponse(content=json.loads(json.dumps(data, cls=NumpyEncoder)))
