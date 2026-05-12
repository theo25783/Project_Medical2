from fastapi import APIRouter, HTTPException
import json
import os

router = APIRouter()


def _load_cases():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "cases.json")
    with open(path, "r") as f:
        return json.load(f)


@router.get("/cases")
def list_cases():
    data = _load_cases()
    return [{"id": c["id"], "title": c["title"]} for c in data["cases"]]


@router.get("/cases/{case_id}")
def get_case(case_id: str):
    data = _load_cases()
    for case in data["cases"]:
        if case["id"] == case_id:
            return case
    raise HTTPException(status_code=404, detail="Case not found")
