import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.ner_service import extract_entities


def test_extract_entities_returns_list():
    text = "Patient presents with headache and dizziness."
    result = extract_entities(text)
    assert isinstance(result, list)


def test_extract_entities_finds_symptoms():
    text = "Patient presents with headache and dizziness."
    result = extract_entities(text)
    types = [e["entity_type"] for e in result]
    assert "symptom" in types or "Sign_symptom" in types


def test_extract_entities_finds_drugs():
    text = "Patient is taking nifedipine and aspirin."
    result = extract_entities(text)
    labels = [e["text"].lower() for e in result]
    assert any("nifedipine" in l for l in labels)


def test_extract_entities_empty_text():
    result = extract_entities("")
    assert result == []
