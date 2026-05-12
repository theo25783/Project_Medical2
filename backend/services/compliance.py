import json
import os

_RULES = None


def _load_rules():
    global _RULES
    if _RULES is None:
        path = os.path.join(os.path.dirname(__file__), "..", "data", "compliance_rules.json")
        with open(path, "r") as f:
            _RULES = json.load(f)
    return _RULES


def check_compliance(
    recommended_drugs: list[str],
    conditions: list[str],
    allergies: list[str],
) -> list[dict]:
    rules = _load_rules()
    results = []
    drug_set = set(d.lower() for d in recommended_drugs)
    allergy_set = set(a.lower() for a in allergies)
    condition_set = set(c.lower() for c in conditions)

    for rule in rules["rules"]:
        if rule["id"] == "allergy_check":
            for drug in recommended_drugs:
                if drug.lower() in allergy_set:
                    results.append({
                        "rule_id": rule["id"],
                        "rule_name": rule["name"],
                        "action": "block",
                        "severity": rule["severity"],
                        "message": rule["message"],
                        "drug": drug,
                    })
            continue

        if rule["type"] == "drug_combination":
            rule_drugs = set(d.lower() for d in rule["drugs"])
            if rule_drugs.issubset(drug_set):
                action = "block" if rule["severity"] == "critical" else "warn"
                results.append({
                    "rule_id": rule["id"],
                    "rule_name": rule["name"],
                    "action": action,
                    "severity": rule["severity"],
                    "message": rule["message"],
                })
            continue

        if rule["type"] == "drug_interaction":
            trigger = rule["trigger_drug"].lower()
            affected = rule["affected_drug"].lower()
            if trigger in drug_set and affected in drug_set:
                results.append({
                    "rule_id": rule["id"],
                    "rule_name": rule["name"],
                    "action": "warn",
                    "severity": rule["severity"],
                    "message": rule["message"],
                })
            continue

        if rule["type"] == "contraindication":
            if rule.get("condition") in condition_set:
                for drug in rule["drugs"]:
                    if drug.lower() in drug_set:
                        results.append({
                            "rule_id": rule["id"],
                            "rule_name": rule["name"],
                            "action": "block",
                            "severity": rule["severity"],
                            "message": rule["message"],
                            "drug": drug,
                        })
            continue

    return results
