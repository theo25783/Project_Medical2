import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.standardizer import standardize_term, standardize_entities


def test_standardize_exact_match():
    result = standardize_term("headache")
    assert result is not None
    assert result["standard_name"] == "Headache"
    assert result["code"] == "25064002"


def test_standardize_fuzzy_match():
    result = standardize_term("head hurts")
    assert result is not None
    assert result["standard_name"] == "Headache"


def test_standardize_unknown_term():
    result = standardize_term("xyznotathing")
    assert result is None


def test_standardize_entities():
    entities = [
        {"text": "dizzy", "entity_type": "Sign_symptom", "score": 0.95},
        {"text": "nifedipine", "entity_type": "Drug", "score": 0.98},
    ]
    result = standardize_entities(entities)
    assert len(result) == 2
    assert result[0]["standardized"] is not None
    assert result[0]["standardized"]["standard_name"] == "Dizziness"
