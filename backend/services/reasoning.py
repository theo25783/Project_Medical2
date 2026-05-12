import httpx
import json
import os

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


def build_reasoning_prompt(
    entities: list[dict],
    present_illness: str,
    past_history: str,
    current_medications: list[str],
    allergies: list[str],
) -> str:
    symptoms = [e["text"] for e in entities if e.get("entity_type") in ("Sign_symptom", "symptom")]
    diseases = [e["text"] for e in entities if e.get("entity_type") in ("Disease_disorder", "disease")]
    drugs = [e["text"] for e in entities if e.get("entity_type") in ("Medication", "drug")]

    prompt = f"""You are an experienced clinical decision support system. Analyze the following patient case and generate differential diagnosis hypotheses.

## Patient Information
- Extracted Symptoms: {', '.join(symptoms) if symptoms else 'None identified'}
- Extracted Diseases: {', '.join(diseases) if diseases else 'None identified'}
- Extracted Medications: {', '.join(drugs) if drugs else 'None identified'}

## Clinical Context
- Present Illness: {present_illness}
- Past History: {past_history}
- Current Medications: {', '.join(current_medications)}
- Known Allergies: {', '.join(allergies) if allergies else 'None'}

## Instructions
Generate 3-5 differential diagnosis hypotheses. For each hypothesis, provide:
1. The diagnosis name
2. Supporting evidence from the patient data
3. Potential underlying mechanism
4. Confidence level (low/medium/high)

Consider:
- Drug-related causes (side effects, interactions, non-adherence)
- Disease progression or complications
- Comorbidity interactions
- Age-related factors

Output as JSON array:
[
  {{
    "hypothesis": "Diagnosis name",
    "evidence": "Supporting evidence",
    "mechanism": "Underlying mechanism",
    "confidence": "high|medium|low"
  }}
]

Output ONLY the JSON array, no other text."""

    return prompt


async def generate_hypotheses(
    entities: list[dict],
    present_illness: str,
    past_history: str,
    current_medications: list[str],
    allergies: list[str],
) -> list[dict]:
    prompt = build_reasoning_prompt(entities, present_illness, past_history, current_medications, allergies)

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            DASHSCOPE_BASE_URL,
            headers={
                "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "qwen-plus",
                "messages": [
                    {"role": "system", "content": "You are a medical reasoning assistant. Always respond with valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.3,
            },
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]

    try:
        hypotheses = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("[")
        end = content.rfind("]") + 1
        if start >= 0 and end > start:
            hypotheses = json.loads(content[start:end])
        else:
            hypotheses = [{"hypothesis": "Unable to parse", "evidence": "", "mechanism": "", "confidence": "low"}]

    return hypotheses
