from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


_model = None


def _get_pipeline():
    global _model
    if _model is None:
        model_name = "d4data/biomedical-ner-all"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(model_name)
        _model = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="first")
    return _model


def extract_entities(text: str) -> list[dict]:
    if not text or not text.strip():
        return []

    ner = _get_pipeline()
    results = ner(text)

    entities = []
    for r in results:
        entities.append({
            "text": r["word"],
            "entity_type": r["entity_group"],
            "start": r["start"],
            "end": r["end"],
            "score": round(r["score"], 4),
        })

    return entities
