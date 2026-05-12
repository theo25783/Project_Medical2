import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import asyncio
from services.pipeline import run_pipeline, get_task


def test_pipeline_end_to_end():
    case_data = {
        "chief_complaint": "Persistent headache and dizziness for 3 days",
        "present_illness": "62-year-old male with hypertension, reports headache and dizziness.",
        "past_history": "Hypertension diagnosed 10 years ago.",
        "current_medications": ["Nifedipine", "Aspirin"],
        "allergies": ["Penicillin"],
    }

    async def run_and_wait():
        task_id = await run_pipeline(case_data)

        # Wait for completion using asyncio.sleep so the event loop
        # can progress the background _execute_pipeline coroutine
        for _ in range(60):
            task = get_task(task_id)
            if task and task["status"] != "processing":
                return task
            await asyncio.sleep(2)

        return get_task(task_id)

    loop = asyncio.new_event_loop()
    task = loop.run_until_complete(run_and_wait())
    loop.close()

    assert task is not None
    assert task["status"] == "completed"
    assert "ner" in task["steps"]
    assert "standardization" in task["steps"]
    assert "reasoning" in task["steps"]
    assert "retrieval" in task["steps"]
    assert "graph_check" in task["steps"]
    assert "compliance" in task["steps"]
    assert task["final_decision"] is not None
