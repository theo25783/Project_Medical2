import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.graph_service import load_graph, check_drug_conflicts, get_graph_data


def test_load_graph():
    G = load_graph()
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0


def test_check_drug_conflicts_no_conflict():
    G = load_graph()
    conflicts = check_drug_conflicts(G, ["metformin"], [])
    assert isinstance(conflicts, list)


def test_check_drug_conflicts_finds_interaction():
    G = load_graph()
    conflicts = check_drug_conflicts(G, ["furosemide", "digoxin"], [])
    assert len(conflicts) > 0


def test_check_drug_conflicts_allergy():
    G = load_graph()
    conflicts = check_drug_conflicts(G, ["aspirin"], ["aspirin"])
    assert len(conflicts) > 0


def test_get_graph_data():
    data = get_graph_data()
    assert "nodes" in data
    assert "edges" in data
    assert len(data["nodes"]) > 0
