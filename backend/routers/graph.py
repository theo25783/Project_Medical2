from fastapi import APIRouter
from services.graph_service import get_graph_data, load_graph, check_drug_conflicts

router = APIRouter()


@router.get("/graph")
def get_graph():
    return get_graph_data()


@router.get("/graph/drug-check")
def drug_check():
    G = load_graph()
    data = get_graph_data()
    drug_nodes = [n["id"] for n in data["nodes"] if n["type"] == "drug"]
    conflicts = check_drug_conflicts(G, drug_nodes, [])
    return {"conflicts": conflicts}
