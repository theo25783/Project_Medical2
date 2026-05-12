import uuid
import asyncio
from services.ner_service import extract_entities
from services.standardizer import standardize_entities
from services.reasoning import generate_hypotheses
from services.retriever import retrieve_evidence
from services.graph_service import load_graph, check_drug_conflicts
from services.compliance import check_compliance

_tasks: dict[str, dict] = {}


def get_task(task_id: str) -> dict | None:
    return _tasks.get(task_id)


async def run_pipeline(case_data: dict) -> str:
    task_id = str(uuid.uuid4())[:8]
    _tasks[task_id] = {"status": "processing", "steps": {}, "final_decision": None}

    asyncio.create_task(_execute_pipeline(task_id, case_data))
    return task_id


async def _execute_pipeline(task_id: str, case_data: dict):
    task = _tasks[task_id]
    try:
        # Step 1: NER
        task["steps"]["ner"] = {"status": "processing", "result": None}
        full_text = f"{case_data['chief_complaint']}. {case_data['present_illness']}"
        entities = extract_entities(full_text)
        task["steps"]["ner"] = {"status": "done", "result": {"entities": entities}}

        # Step 2: Standardization
        task["steps"]["standardization"] = {"status": "processing", "result": None}
        standardized = standardize_entities(entities)
        task["steps"]["standardization"] = {"status": "done", "result": {"entities": standardized}}

        # Step 3: CoT Reasoning
        task["steps"]["reasoning"] = {"status": "processing", "result": None}
        hypotheses = await generate_hypotheses(
            standardized,
            case_data["present_illness"],
            case_data["past_history"],
            case_data["current_medications"],
            case_data.get("allergies", []),
        )
        task["steps"]["reasoning"] = {"status": "done", "result": {"hypotheses": hypotheses}}

        # Step 4: Vector Retrieval
        task["steps"]["retrieval"] = {"status": "processing", "result": None}
        all_evidence = []
        for h in hypotheses:
            evidence = retrieve_evidence(h["hypothesis"])
            all_evidence.append({"hypothesis": h["hypothesis"], "evidence": evidence})
        task["steps"]["retrieval"] = {"status": "done", "result": {"evidence": all_evidence}}

        # Step 5: Knowledge Graph Check
        task["steps"]["graph_check"] = {"status": "processing", "result": None}
        G = load_graph()
        conflicts = check_drug_conflicts(G, case_data["current_medications"], case_data.get("allergies", []))
        task["steps"]["graph_check"] = {"status": "done", "result": {"conflicts": conflicts}}

        # Step 6: Compliance Filtering
        task["steps"]["compliance"] = {"status": "processing", "result": None}
        compliance_results = check_compliance(
            case_data["current_medications"],
            case_data.get("allergies", []),
            case_data.get("allergies", []),
        )
        task["steps"]["compliance"] = {"status": "done", "result": {"checks": compliance_results}}

        # Final Decision
        task["final_decision"] = {
            "hypotheses": hypotheses,
            "drug_conflicts": conflicts,
            "compliance_issues": compliance_results,
            "evidence_summary": all_evidence,
        }
        task["status"] = "completed"

    except Exception as e:
        task["status"] = "error"
        task["error"] = str(e)
