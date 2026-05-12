import json
import os
from rapidfuzz import fuzz, process

_TERMINOLOGY = None


def _load_terminology():
    global _TERMINOLOGY
    if _TERMINOLOGY is None:
        path = os.path.join(os.path.dirname(__file__), "..", "data", "terminology.json")
        with open(path, "r") as f:
            _TERMINOLOGY = json.load(f)
    return _TERMINOLOGY


def standardize_term(term: str, threshold: int = 70) -> dict | None:
    terminology = _load_terminology()
    term_lower = term.lower().strip()

    if term_lower in terminology:
        return terminology[term_lower]

    match = process.extractOne(term_lower, terminology.keys(), scorer=fuzz.WRatio)
    if match and match[1] >= threshold:
        return terminology[match[0]]

    return None


def standardize_entities(entities: list[dict]) -> list[dict]:
    results = []
    for entity in entities:
        standardized = standardize_term(entity["text"])
        results.append({
            **entity,
            "standardized": standardized,
        })
    return results
