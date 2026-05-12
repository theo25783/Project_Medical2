import json
import os
import networkx as nx

_GRAPH = None
_RAW_DATA = None


def _load_raw_data():
    global _RAW_DATA
    if _RAW_DATA is None:
        path = os.path.join(os.path.dirname(__file__), "..", "data", "graph_data.json")
        with open(path, "r") as f:
            _RAW_DATA = json.load(f)
    return _RAW_DATA


def load_graph() -> nx.DiGraph:
    global _GRAPH
    if _GRAPH is None:
        data = _load_raw_data()
        _GRAPH = nx.DiGraph()
        for node in data["nodes"]:
            _GRAPH.add_node(node["id"], label=node["label"], type=node["type"])
        for edge in data["edges"]:
            attrs = {"relation": edge["relation"]}
            if "description" in edge:
                attrs["description"] = edge["description"]
            _GRAPH.add_edge(edge["source"], edge["target"], **attrs)
    return _GRAPH


def check_drug_conflicts(G: nx.DiGraph, current_medications: list[str], allergies: list[str]) -> list[dict]:
    conflicts = []
    drug_ids = [m.lower().replace(" ", "_") for m in current_medications]
    allergy_ids = [a.lower().replace(" ", "_") for a in allergies]

    for drug_id in drug_ids:
        if drug_id in allergy_ids:
            node_label = G.nodes[drug_id].get("label", drug_id) if drug_id in G.nodes else drug_id
            conflicts.append({
                "type": "allergy",
                "drug": node_label,
                "description": f"Patient has documented allergy to {node_label}",
                "severity": "critical",
            })

    for i, drug1 in enumerate(drug_ids):
        for drug2 in drug_ids[i + 1:]:
            if G.has_edge(drug1, drug2):
                edge_data = G.edges[drug1, drug2]
                label1 = G.nodes[drug1].get("label", drug1) if drug1 in G.nodes else drug1
                label2 = G.nodes[drug2].get("label", drug2) if drug2 in G.nodes else drug2
                conflicts.append({
                    "type": "interaction",
                    "drugs": [label1, label2],
                    "relation": edge_data.get("relation", "unknown"),
                    "description": edge_data.get("description", f"Interaction between {label1} and {label2}"),
                    "severity": "high",
                })
            elif G.has_edge(drug2, drug1):
                edge_data = G.edges[drug2, drug1]
                label1 = G.nodes[drug1].get("label", drug1) if drug1 in G.nodes else drug1
                label2 = G.nodes[drug2].get("label", drug2) if drug2 in G.nodes else drug2
                conflicts.append({
                    "type": "interaction",
                    "drugs": [label1, label2],
                    "relation": edge_data.get("relation", "unknown"),
                    "description": edge_data.get("description", f"Interaction between {label1} and {label2}"),
                    "severity": "high",
                })

    for drug_id in drug_ids:
        if drug_id in G.nodes:
            for neighbor in G.neighbors(drug_id):
                edge_data = G.edges[drug_id, neighbor]
                if edge_data.get("relation") == "adverse_effect":
                    label = G.nodes[neighbor].get("label", neighbor)
                    drug_label = G.nodes[drug_id].get("label", drug_id)
                    conflicts.append({
                        "type": "adverse_effect",
                        "drug": drug_label,
                        "effect": label,
                        "description": f"{drug_label} may cause {label}",
                        "severity": "medium",
                    })

    return conflicts


def get_graph_data() -> dict:
    return _load_raw_data()
