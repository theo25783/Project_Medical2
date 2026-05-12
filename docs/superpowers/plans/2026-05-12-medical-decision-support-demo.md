# Medical Decision Support System Demo - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a full-pipeline medical decision support demo with visual step-by-step output, from NER extraction through knowledge graph drug safety checks.

**Architecture:** FastAPI backend handles all ML/NLP processing (NER, terminology standardization, LLM reasoning, vector retrieval, graph queries, compliance filtering). Next.js frontend provides an interactive timeline visualization showing each pipeline step's intermediate results. Communication via REST API with polling-based progress tracking.

**Tech Stack:** Next.js 14 (App Router, TailwindCSS, react-force-graph-2d, Framer Motion), FastAPI, Python 3.11, HuggingFace transformers, Tongyi Qianwen API, ChromaDB, NetworkX

---

## File Structure

### Backend (`backend/`)

| File | Responsibility |
|------|---------------|
| `main.py` | FastAPI app entry point, CORS, router registration |
| `routers/cases.py` | GET /api/cases, GET /api/cases/{case_id} |
| `routers/analyze.py` | POST /api/analyze, GET /api/analyze/{task_id}/status |
| `routers/graph.py` | GET /api/graph, GET /api/graph/drug-check |
| `services/ner_service.py` | BioBERT NER inference |
| `services/standardizer.py` | SNOMED CT fuzzy matching |
| `services/reasoning.py` | Tongyi Qianwen CoT reasoning |
| `services/retriever.py` | ChromaDB vector retrieval |
| `services/graph_service.py` | NetworkX graph building and path queries |
| `services/compliance.py` | Rule-based compliance filtering |
| `services/pipeline.py` | Orchestrates all services into full pipeline |
| `data/cases.json` | 5 preset clinical cases |
| `data/terminology.json` | SNOMED CT subset mapping (~500 terms) |
| `data/graph_data.json` | Drug/disease nodes and relationships |
| `data/compliance_rules.json` | Hard compliance rules |
| `data/guidelines/*.txt` | Clinical guideline excerpts for vector store |
| `requirements.txt` | Python dependencies |
| `tests/test_standardizer.py` | Tests for terminology standardization |
| `tests/test_compliance.py` | Tests for compliance filtering |
| `tests/test_graph_service.py` | Tests for knowledge graph queries |
| `tests/test_pipeline.py` | Integration test for full pipeline |

### Frontend (`frontend/`)

| File | Responsibility |
|------|---------------|
| `src/app/page.tsx` | Main page layout, state management |
| `src/app/layout.tsx` | Root layout with global styles |
| `src/components/CaseInput.tsx` | Case input form + preset case selector |
| `src/components/PipelineTimeline.tsx` | Step-by-step timeline with status indicators |
| `src/components/StepDetail.tsx` | Expandable detail panel for each step |
| `src/components/GraphViewer.tsx` | Knowledge graph visualization (react-force-graph-2d) |
| `src/components/DecisionPanel.tsx` | Final decision output with risk highlights |
| `src/lib/api.ts` | Backend API client functions |
| `src/lib/types.ts` | TypeScript type definitions |
| `package.json` | Node dependencies |
| `tailwind.config.js` | TailwindCSS configuration |

---

## Task 1: Backend Project Setup

**Files:**
- Create: `backend/main.py`
- Create: `backend/requirements.txt`
- Create: `backend/tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.5.2
transformers==4.36.0
torch==2.1.1
chromadb==0.4.18
networkx==3.2.1
rapidfuzz==3.5.2
httpx==0.25.2
python-dotenv==1.0.0
pytest==7.4.3
pytest-asyncio==0.23.2
```

- [ ] **Step 2: Create main.py**

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import cases, analyze, graph

app = FastAPI(title="Medical Decision Support System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cases.router, prefix="/api")
app.include_router(analyze.router, prefix="/api")
app.include_router(graph.router, prefix="/api")

@app.get("/health")
def health_check():
    return {"status": "ok"}
```

- [ ] **Step 3: Create empty router and service files**

Create `backend/routers/__init__.py`, `backend/services/__init__.py`, `backend/tests/__init__.py` as empty files.

Create `backend/routers/cases.py`:
```python
from fastapi import APIRouter
router = APIRouter()
```

Create `backend/routers/analyze.py`:
```python
from fastapi import APIRouter
router = APIRouter()
```

Create `backend/routers/graph.py`:
```python
from fastapi import APIRouter
router = APIRouter()
```

- [ ] **Step 4: Verify backend starts**

Run: `cd backend && uvicorn main:app --reload --port 8000`
Expected: Server starts on http://localhost:8000, health check returns `{"status":"ok"}`

- [ ] **Step 5: Commit**

```bash
git add backend/
git commit -m "feat: initialize FastAPI backend with router structure"
```

---

## Task 2: Data Files - Clinical Cases

**Files:**
- Create: `backend/data/cases.json`

- [ ] **Step 1: Create cases.json with 5 preset cases**

```json
{
  "cases": [
    {
      "id": "case_001",
      "title": "Hypertension with Poor Control",
      "chief_complaint": "Persistent headache and dizziness for 3 days",
      "present_illness": "62-year-old male with a 10-year history of hypertension. Reports inconsistent medication adherence over the past month due to feeling well. Blood pressure measured at 178/105 mmHg today. Experiences throbbing headache predominantly in the occipital region, occasional dizziness upon standing, and mild blurred vision.",
      "past_history": "Hypertension diagnosed 10 years ago. Type 2 diabetes mellitus diagnosed 5 years ago. No known surgical history.",
      "current_medications": ["Nifedipine 30mg QD", "Metformin 500mg BID", "Aspirin 100mg QD"],
      "allergies": ["Penicillin"]
    },
    {
      "id": "case_002",
      "title": "Diabetes with Dizziness",
      "chief_complaint": "Recurrent episodes of dizziness and fatigue for 1 week",
      "present_illness": "55-year-old female with type 2 diabetes for 8 years. Reports multiple episodes of dizziness, sweating, and fatigue, typically occurring before lunch. Recent HbA1c is 6.2%. She recently increased her glibenclamide dose on her own. Blood pressure 145/92 mmHg.",
      "past_history": "Type 2 diabetes mellitus. Hypertension diagnosed 3 years ago. Dyslipidemia.",
      "current_medications": ["Glibenclamide 5mg BID", "Amlodipine 5mg QD", "Atorvastatin 20mg QN"],
      "allergies": []
    },
    {
      "id": "case_003",
      "title": "Elderly Polypharmacy",
      "chief_complaint": "Nausea, muscle weakness, and irregular heartbeat for 5 days",
      "present_illness": "78-year-old male with multiple chronic conditions. Reports progressive nausea, muscle weakness, and feeling his heart skipping beats. Recent blood work shows elevated creatinine and low potassium. He has been taking 8 different medications daily.",
      "past_history": "Congestive heart failure. Chronic kidney disease stage 3. Atrial fibrillation. Osteoarthritis. Depression.",
      "current_medications": ["Furosemide 40mg BID", "Digoxin 0.125mg QD", "Warfarin 3mg QD", "Lisinopril 10mg QD", "Metoprolol 50mg BID", "Omeprazole 20mg QD", "Sertraline 50mg QD", "Acetaminophen 500mg PRN"],
      "allergies": ["Sulfonamides"]
    },
    {
      "id": "case_004",
      "title": "Fever and Cough Differential",
      "chief_complaint": "Fever and productive cough for 5 days",
      "present_illness": "45-year-old female presents with 5 days of progressive fever (max 39.2°C), productive cough with yellowish sputum, and right-sided chest pain worsened by breathing. She reports night sweats and mild shortness of breath. No recent travel or known TB exposure.",
      "past_history": "Asthma diagnosed in childhood, well-controlled with inhaler. No other significant history.",
      "current_medications": ["Salbutamol inhaler PRN"],
      "allergies": ["Aspirin"]
    },
    {
      "id": "case_005",
      "title": "Chest Pain Emergency Triage",
      "chief_complaint": "Sudden onset chest pain for 2 hours",
      "present_illness": "58-year-old male presents to emergency with sudden onset severe crushing chest pain radiating to the left arm and jaw, associated with profuse sweating and nausea. Pain started 2 hours ago while at rest. He rates pain 8/10. Vital signs: BP 160/95, HR 110, RR 22, SpO2 94%.",
      "past_history": "Hyperlipidemia for 10 years. Smoker (1 pack/day for 30 years). Father had MI at age 60.",
      "current_medications": ["Rosuvastatin 10mg QN"],
      "allergies": []
    }
  ]
}
```

- [ ] **Step 2: Commit**

```bash
git add backend/data/cases.json
git commit -m "feat: add 5 preset clinical cases"
```

---

## Task 3: Data Files - Terminology, Graph, Compliance Rules, Guidelines

**Files:**
- Create: `backend/data/terminology.json`
- Create: `backend/data/graph_data.json`
- Create: `backend/data/compliance_rules.json`
- Create: `backend/data/guidelines/hypertension.txt`
- Create: `backend/data/guidelines/diabetes.txt`
- Create: `backend/data/guidelines/chest_pain.txt`

- [ ] **Step 1: Create terminology.json (subset of ~100 common terms for demo)**

```json
{
  "high blood pressure": {"code": "38341003", "standard_name": "Hypertensive disorder"},
  "bp high": {"code": "38341003", "standard_name": "Hypertensive disorder"},
  "high bp": {"code": "38341003", "standard_name": "Hypertensive disorder"},
  "dizzy": {"code": "404640003", "standard_name": "Dizziness"},
  "dizziness": {"code": "404640003", "standard_name": "Dizziness"},
  "lightheaded": {"code": "404640003", "standard_name": "Dizziness"},
  "headache": {"code": "25064002", "standard_name": "Headache"},
  "head hurts": {"code": "25064002", "standard_name": "Headache"},
  "chest pain": {"code": "29857009", "standard_name": "Chest pain"},
  "chest hurts": {"code": "29857009", "standard_name": "Chest pain"},
  "shortness of breath": {"code": "267036007", "standard_name": "Dyspnea"},
  "difficulty breathing": {"code": "267036007", "standard_name": "Dyspnea"},
  "breathless": {"code": "267036007", "standard_name": "Dyspnea"},
  "fever": {"code": "386661006", "standard_name": "Fever"},
  "high temperature": {"code": "386661006", "standard_name": "Fever"},
  "cough": {"code": "49727002", "standard_name": "Cough"},
  "coughing": {"code": "49727002", "standard_name": "Cough"},
  "fatigue": {"code": "84229001", "standard_name": "Fatigue"},
  "tired": {"code": "84229001", "standard_name": "Fatigue"},
  "exhausted": {"code": "84229001", "standard_name": "Fatigue"},
  "nausea": {"code": "422587007", "standard_name": "Nausea"},
  "feeling sick": {"code": "422587007", "standard_name": "Nausea"},
  "vomiting": {"code": "422400008", "standard_name": "Vomiting"],
  "blurred vision": {"code": "111516008", "standard_name": "Visual disturbance"},
  "vision problems": {"code": "111516008", "standard_name": "Visual disturbance"},
  "sweating": {"code": "415690000", "standard_name": "Perspiration"},
  "night sweats": {"code": "398060003", "standard_name": "Night sweats"},
  "muscle weakness": {"code": "26544005", "standard_name": "Muscle weakness"],
  "weakness": {"code": "26544005", "standard_name": "Muscle weakness"),
  "irregular heartbeat": {"code": "698247007", "standard_name": "Cardiac arrhythmia"),
  "heart skipping": {"code": "698247007", "standard_name": "Cardiac arrhythmia"),
  "palpitations": {"code": "80313002", "standard_name": "Palpitations"),
  "swelling": {"code": "65124004", "standard_name": "Edema"),
  "edema": {"code": "65124004", "standard_name": "Edema"),
  "blood sugar high": {"code": "80394007", "standard_name": "Hyperglycemia"),
  "blood sugar low": {"code": "302866003", "standard_name": "Hypoglycemia"),
  "hypoglycemia": {"code": "302866003", "standard_name": "Hypoglycemia"),
  "hyperglycemia": {"code": "80394007", "standard_name": "Hyperglycemia"),
  "diabetes": {"code": "73211009", "standard_name": "Diabetes mellitus"),
  "sugar disease": {"code": "73211009", "standard_name": "Diabetes mellitus"),
  "heart failure": {"code": "84114007", "standard_name": "Heart failure"),
  "kidney disease": {"code": "90708001", "standard_name": "Kidney disease"),
  "atrial fibrillation": {"code": "49436004", "standard_name": "Atrial fibrillation"),
  "afib": {"code": "49436004", "standard_name": "Atrial fibrillation"),
  "pneumonia": {"code": "233604007", "standard_name": "Pneumonia"),
  "asthma": {"code": "195967001", "standard_name": "Asthma"),
  "copd": {"code": "13645005", "standard_name": "Chronic obstructive pulmonary disease"),
  "heart attack": {"code": "22298006", "standard_name": "Myocardial infarction"),
  "mi": {"code": "22298006", "standard_name": "Myocardial infarction"),
  "stroke": {"code": "230690007", "standard_name": "Cerebrovascular accident"),
  "nifedipine": {"code": "372775004", "standard_name": "Nifedipine"},
  "metformin": {"code": "372567003", "standard_name": "Metformin"],
  "aspirin": {"code": "387458008", "standard_name": "Aspirin"),
  "glibenclamide": {"code": "372683002", "standard_name": "Glibenclamide"),
  "amlodipine": {"code": "372829003", "standard_name": "Amlodipine"),
  "atorvastatin": {"code": "372913009", "standard_name": "Atorvastatin"),
  "furosemide": {"code": "372833005", "standard_name": "Furosemide"),
  "digoxin": {"code": "372765009", "standard_name": "Digoxin"),
  "warfarin": {"code": "372891005", "standard_name": "Warfarin"),
  "lisinopril": {"code": "372952007", "standard_name": "Lisinopril"),
  "metoprolol": {"code": "372817007", "standard_name": "Metoprolol"),
  "omeprazole": {"code": "372981003", "standard_name": "Omeprazole"),
  "sertraline": {"code": "373295009", "standard_name": "Sertraline"),
  "rosuvastatin": {"code": "373262000", "standard_name": "Rosuvastatin"),
  "penicillin": {"code": "373270005", "standard_name": "Penicillin"],
  "sulfonamides": {"code": "373335005", "standard_name": "Sulfonamide")
}
```

- [ ] **Step 2: Create graph_data.json**

```json
{
  "nodes": [
    {"id": "nifedipine", "label": "Nifedipine", "type": "drug"},
    {"id": "metformin", "label": "Metformin", "type": "drug"},
    {"id": "aspirin", "label": "Aspirin", "type": "drug"},
    {"id": "glibenclamide", "label": "Glibenclamide", "type": "drug"},
    {"id": "amlodipine", "label": "Amlodipine", "type": "drug"},
    {"id": "atorvastatin", "label": "Atorvastatin", "type": "drug"},
    {"id": "furosemide", "label": "Furosemide", "type": "drug"},
    {"id": "digoxin", "label": "Digoxin", "type": "drug"},
    {"id": "warfarin", "label": "Warfarin", "type": "drug"},
    {"id": "lisinopril", "label": "Lisinopril", "type": "drug"},
    {"id": "metoprolol", "label": "Metoprolol", "type": "drug"},
    {"id": "omeprazole", "label": "Omeprazole", "type": "drug"},
    {"id": "sertraline", "label": "Sertraline", "type": "drug"},
    {"id": "rosuvastatin", "label": "Rosuvastatin", "type": "drug"},
    {"id": "salbutamol", "label": "Salbutamol", "type": "drug"},
    {"id": "hypertension", "label": "Hypertension", "type": "disease"},
    {"id": "diabetes", "label": "Diabetes Mellitus", "type": "disease"},
    {"id": "heart_failure", "label": "Heart Failure", "type": "disease"},
    {"id": "ckd", "label": "Chronic Kidney Disease", "type": "disease"},
    {"id": "atrial_fib", "label": "Atrial Fibrillation", "type": "disease"},
    {"id": "pneumonia", "label": "Pneumonia", "type": "disease"},
    {"id": "asthma", "label": "Asthma", "type": "disease"},
    {"id": "hyperlipidemia", "label": "Hyperlipidemia", "type": "disease"},
    {"id": "depression", "label": "Depression", "type": "disease"},
    {"id": "mi", "label": "Myocardial Infarction", "type": "disease"},
    {"id": "hypokalemia", "label": "Hypokalemia", "type": "condition"},
    {"id": "hypoglycemia", "label": "Hypoglycemia", "type": "condition"},
    {"id": "gi_bleeding", "label": "GI Bleeding", "type": "condition"},
    {"id": "hyperkalemia", "label": "Hyperkalemia", "type": "condition"}
  ],
  "edges": [
    {"source": "nifedipine", "target": "hypertension", "relation": "indication"},
    {"source": "amlodipine", "target": "hypertension", "relation": "indication"},
    {"source": "lisinopril", "target": "hypertension", "relation": "indication"},
    {"source": "metoprolol", "target": "hypertension", "relation": "indication"},
    {"source": "metformin", "target": "diabetes", "relation": "indication"},
    {"source": "glibenclamide", "target": "diabetes", "relation": "indication"},
    {"source": "furosemide", "target": "heart_failure", "relation": "indication"},
    {"source": "lisinopril", "target": "heart_failure", "relation": "indication"},
    {"source": "digoxin", "target": "heart_failure", "relation": "indication"},
    {"source": "metoprolol", "target": "heart_failure", "relation": "indication"},
    {"source": "warfarin", "target": "atrial_fib", "relation": "indication"},
    {"source": "atorvastatin", "target": "hyperlipidemia", "relation": "indication"},
    {"source": "rosuvastatin", "target": "hyperlipidemia", "relation": "indication"},
    {"source": "salbutamol", "target": "asthma", "relation": "indication"},
    {"source": "sertraline", "target": "depression", "relation": "indication"},
    {"source": "aspirin", "target": "mi", "relation": "indication"},
    {"source": "furosemide", "target": "hypokalemia", "relation": "adverse_effect"},
    {"source": "digoxin", "target": "hypokalemia", "relation": "interaction", "description": "Hypokalemia increases digoxin toxicity risk"},
    {"source": "furosemide", "target": "digoxin", "relation": "interaction", "description": "Furosemide-induced hypokalemia potentiates digoxin toxicity"},
    {"source": "warfarin", "target": "aspirin", "relation": "interaction", "description": "Increased bleeding risk when combined"},
    {"source": "aspirin", "target": "gi_bleeding", "relation": "adverse_effect"},
    {"source": "warfarin", "target": "gi_bleeding", "relation": "adverse_effect"},
    {"source": "lisinopril", "target": "hyperkalemia", "relation": "adverse_effect"},
    {"source": "glibenclamide", "target": "hypoglycemia", "relation": "adverse_effect"},
    {"source": "omeprazole", "target": "warfarin", "relation": "interaction", "description": "Omeprazole may increase warfarin effect via CYP2C19 inhibition"},
    {"source": "sertraline", "target": "warfarin", "relation": "interaction", "description": "SSRIs may increase bleeding risk with anticoagulants"},
    {"source": "sertraline", "target": "aspirin", "relation": "interaction", "description": "SSRIs combined with aspirin increase GI bleeding risk"}
  ]
}
```

- [ ] **Step 3: Create compliance_rules.json**

```json
{
  "rules": [
    {
      "id": "pregnancy_contraindication",
      "name": "Pregnancy Contraindication",
      "description": "Block drugs contraindicated in pregnancy",
      "type": "contraindication",
      "drugs": ["warfarin", "atorvastatin", "rosuvastatin", "lisinopril", "amlodipine"],
      "condition": "pregnancy",
      "severity": "critical",
      "message": "This drug is contraindicated during pregnancy."
    },
    {
      "id": "allergy_check",
      "name": "Allergy Cross-Check",
      "description": "Block drugs matching patient allergy list",
      "type": "allergy",
      "severity": "critical",
      "message": "Patient has documented allergy to this drug class."
    },
    {
      "id": "anticoagulant_combination",
      "name": "Anticoagulant Combination Warning",
      "description": "Warn when multiple anticoagulants/antiplatelets are combined",
      "type": "drug_combination",
      "drugs": ["warfarin", "aspirin"],
      "severity": "high",
      "message": "Combined anticoagulant and antiplatelet therapy increases bleeding risk."
    },
    {
      "id": "digoxin_hypokalemia",
      "name": "Digoxin-Hypokalemia Risk",
      "description": "Flag digoxin use with potassium-depleting drugs",
      "type": "drug_interaction",
      "trigger_drug": "furosemide",
      "affected_drug": "digoxin",
      "severity": "high",
      "message": "Furosemide may cause hypokalemia, increasing digoxin toxicity risk."
    },
    {
      "id": "max_dose_nifedipine",
      "name": "Nifedipine Max Dose",
      "description": "Nifedipine should not exceed 120mg/day",
      "type": "dosage_limit",
      "drug": "nifedipine",
      "max_daily_mg": 120,
      "severity": "medium",
      "message": "Nifedipine dose exceeds recommended maximum of 120mg/day."
    }
  ]
}
```

- [ ] **Step 4: Create guideline excerpts**

Create `backend/data/guidelines/hypertension.txt`:
```
ACC/AHA 2017 Hypertension Guidelines Key Recommendations:
- Stage 2 hypertension (>=140/90): Initiate pharmacotherapy with two first-line agents.
- First-line agents: ACE inhibitors, ARBs, calcium channel blockers, thiazide diuretics.
- Blood pressure target: <130/80 mmHg for most adults.
- Non-adherence to medication is a common cause of resistant hypertension.
- Lifestyle modifications: sodium restriction, DASH diet, weight loss, physical activity.
- In patients with diabetes and hypertension, ACE inhibitors or ARBs are preferred.
- Combination therapy is recommended when single agent fails to achieve target.
```

Create `backend/data/guidelines/diabetes.txt`:
```
ADA Standards of Care in Diabetes 2024 Key Recommendations:
- Metformin is first-line therapy for type 2 diabetes.
- HbA1c target: <7% for most adults, individualized for elderly.
- Sulfonylureas (e.g., glibenclamide) carry risk of hypoglycemia, especially in elderly.
- Hypoglycemia symptoms: sweating, tremor, confusion, dizziness, fatigue.
- When HbA1c drops below 6.5% on sulfonylureas, consider dose reduction.
- GLP-1 receptor agonists or SGLT2 inhibitors preferred for patients with cardiovascular disease.
- Regular monitoring of renal function in patients on metformin.
```

Create `backend/data/guidelines/chest_pain.txt`:
```
AHA/ACC Chest Pain Evaluation Guidelines:
- Acute chest pain with radiation to arm/jaw, diaphoresis, and nausea is high-risk for ACS.
- Obtain 12-lead ECG within 10 minutes of presentation.
- STEMI criteria: ST elevation in >=2 contiguous leads requires emergent reperfusion.
- Initial treatment: aspirin 325mg, nitroglycerin, morphine if pain persists.
- Troponin levels should be obtained at presentation and 3-6 hours after symptom onset.
- Risk factors: smoking, hyperlipidemia, family history of premature CAD, hypertension.
- HEART score helps stratify chest pain risk in emergency department.
- Low-risk chest pain: non-exertional, pleuritic, positional, reproducible with palpation.
```

- [ ] **Step 5: Commit**

```bash
git add backend/data/
git commit -m "feat: add terminology, graph, compliance rules, and guideline data"
```

---

## Task 4: NER Service

**Files:**
- Create: `backend/services/ner_service.py`
- Create: `backend/tests/test_ner_service.py`

- [ ] **Step 1: Write the failing test**

```python
# backend/tests/test_ner_service.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_ner_service.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'services.ner_service'"

- [ ] **Step 3: Implement ner_service.py**

```python
# backend/services/ner_service.py
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


_model = None


def _get_pipeline():
    global _model
    if _model is None:
        model_name = "d4data/biomedical-ner-all"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(model_name)
        _model = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd backend && python -m pytest tests/test_ner_service.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add backend/services/ner_service.py backend/tests/test_ner_service.py
git commit -m "feat: implement NER service with BioBERT"
```

---

## Task 5: Terminology Standardizer

**Files:**
- Create: `backend/services/standardizer.py`
- Create: `backend/tests/test_standardizer.py`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_standardizer.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_standardizer.py -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement standardizer.py**

```python
# backend/services/standardizer.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd backend && python -m pytest tests/test_standardizer.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add backend/services/standardizer.py backend/tests/test_standardizer.py
git commit -m "feat: implement terminology standardizer with fuzzy matching"
```

---

## Task 6: Chain-of-Thought Reasoning Service

**Files:**
- Create: `backend/services/reasoning.py`

- [ ] **Step 1: Create reasoning.py**

```python
# backend/services/reasoning.py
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
```

- [ ] **Step 2: Commit**

```bash
git add backend/services/reasoning.py
git commit -m "feat: implement CoT reasoning service with Tongyi Qianwen"
```

---

## Task 7: Vector Retrieval Service

**Files:**
- Create: `backend/services/retriever.py`

- [ ] **Step 1: Create retriever.py**

```python
# backend/services/retriever.py
import chromadb
import os
import glob

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.Client()
        _collection = _client.create_collection(name="clinical_guidelines", get_or_create=True)
        _load_guidelines()
    return _collection


def _load_guidelines():
    guidelines_dir = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
    files = glob.glob(os.path.join(guidelines_dir, "*.txt"))

    documents = []
    metadatas = []
    ids = []

    for i, filepath in enumerate(files):
        with open(filepath, "r") as f:
            content = f.read()

        chunks = _chunk_text(content, max_chars=500)
        source = os.path.basename(filepath).replace(".txt", "")

        for j, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({"source": source, "chunk_index": j})
            ids.append(f"{source}_{j}")

    if documents:
        _collection.add(documents=documents, metadatas=metadatas, ids=ids)


def _chunk_text(text: str, max_chars: int = 500) -> list[str]:
    lines = text.strip().split("\n")
    chunks = []
    current = ""
    for line in lines:
        if len(current) + len(line) + 1 > max_chars and current:
            chunks.append(current.strip())
            current = line
        else:
            current = current + "\n" + line if current else line
    if current.strip():
        chunks.append(current.strip())
    return chunks


def retrieve_evidence(query: str, top_k: int = 3) -> list[dict]:
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    evidence = []
    for i in range(len(results["documents"][0])):
        evidence.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "distance": round(results["distances"][0][i], 4) if results.get("distances") else None,
        })

    return evidence
```

- [ ] **Step 2: Commit**

```bash
git add backend/services/retriever.py
git commit -m "feat: implement ChromaDB vector retrieval service"
```

---

## Task 8: Knowledge Graph Service

**Files:**
- Create: `backend/services/graph_service.py`
- Create: `backend/tests/test_graph_service.py`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_graph_service.py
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
    assert any("digoxin" in c.get("description", "").lower() or "digoxin" in str(c) for c in conflicts)


def test_check_drug_conflicts_allergy():
    G = load_graph()
    conflicts = check_drug_conflicts(G, ["aspirin"], ["aspirin"])
    assert len(conflicts) > 0


def test_get_graph_data():
    data = get_graph_data()
    assert "nodes" in data
    assert "edges" in data
    assert len(data["nodes"]) > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_graph_service.py -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement graph_service.py**

```python
# backend/services/graph_service.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd backend && python -m pytest tests/test_graph_service.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add backend/services/graph_service.py backend/tests/test_graph_service.py
git commit -m "feat: implement NetworkX knowledge graph service"
```

---

## Task 9: Compliance Service

**Files:**
- Create: `backend/services/compliance.py`
- Create: `backend/tests/test_compliance.py`

- [ ] **Step 1: Write the failing tests**

```python
# backend/tests/test_compliance.py
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from services.compliance import check_compliance


def test_allergy_block():
    result = check_compliance(["aspirin"], [], ["aspirin"])
    blocked = [r for r in result if r["action"] == "block"]
    assert len(blocked) > 0


def test_no_issues():
    result = check_compliance(["metformin"], [], [])
    blocked = [r for r in result if r["action"] == "block"]
    assert len(blocked) == 0


def test_anticoagulant_combination_warning():
    result = check_compliance(["warfarin", "aspirin"], [], [])
    warnings = [r for r in result if r["rule_id"] == "anticoagulant_combination"]
    assert len(warnings) > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest tests/test_compliance.py -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement compliance.py**

```python
# backend/services/compliance.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd backend && python -m pytest tests/test_compliance.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add backend/services/compliance.py backend/tests/test_compliance.py
git commit -m "feat: implement compliance filtering service"
```

---

## Task 10: Pipeline Orchestrator and API Routers

**Files:**
- Create: `backend/services/pipeline.py`
- Modify: `backend/routers/cases.py`
- Modify: `backend/routers/analyze.py`
- Modify: `backend/routers/graph.py`

- [ ] **Step 1: Create pipeline.py**

```python
# backend/services/pipeline.py
import uuid
import asyncio
from services.ner_service import extract_entities
from services.standardizer import standardize_entities
from services.reasoning import generate_hypotheses
from services.retriever import retrieve_evidence
from services.graph_service import load_graph, check_drug_conflicts, get_graph_data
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
        recommended = [h["hypothesis"] for h in hypotheses]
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
```

- [ ] **Step 2: Implement cases.py router**

```python
# backend/routers/cases.py
from fastapi import APIRouter, HTTPException
import json
import os

router = APIRouter()

def _load_cases():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "cases.json")
    with open(path, "r") as f:
        return json.load(f)


@router.get("/cases")
def list_cases():
    data = _load_cases()
    return [{"id": c["id"], "title": c["title"]} for c in data["cases"]]


@router.get("/cases/{case_id}")
def get_case(case_id: str):
    data = _load_cases()
    for case in data["cases"]:
        if case["id"] == case_id:
            return case
    raise HTTPException(status_code=404, detail="Case not found")
```

- [ ] **Step 3: Implement analyze.py router**

```python
# backend/routers/analyze.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services.pipeline import run_pipeline, get_task

router = APIRouter()


class AnalyzeRequest(BaseModel):
    chief_complaint: str
    present_illness: str
    past_history: str
    current_medications: list[str]
    allergies: list[str] = []


@router.post("/analyze")
async def start_analysis(request: AnalyzeRequest):
    task_id = await run_pipeline(request.model_dump())
    return {"task_id": task_id, "status": "processing"}


@router.get("/analyze/{task_id}/status")
def get_analysis_status(task_id: str):
    task = get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, **task}
```

- [ ] **Step 4: Implement graph.py router**

```python
# backend/routers/graph.py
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
```

- [ ] **Step 5: Commit**

```bash
git add backend/services/pipeline.py backend/routers/
git commit -m "feat: implement pipeline orchestrator and API routers"
```

---

## Task 11: Frontend Project Setup

**Files:**
- Create: `frontend/` (Next.js project)

- [ ] **Step 1: Create Next.js project**

Run: `npx create-next-app@latest frontend --typescript --tailwind --eslint --app --src-dir --import-alias "@/*" --no-git`
Expected: Next.js project created in `frontend/`

- [ ] **Step 2: Install additional dependencies**

Run: `cd frontend && npm install react-force-graph-2d framer-motion`
Expected: Packages installed

- [ ] **Step 3: Create TypeScript types**

```typescript
// frontend/src/lib/types.ts
export interface CaseSummary {
  id: string;
  title: string;
}

export interface CaseDetail {
  id: string;
  title: string;
  chief_complaint: string;
  present_illness: string;
  past_history: string;
  current_medications: string[];
  allergies: string[];
}

export interface NEREntity {
  text: string;
  entity_type: string;
  start: number;
  end: number;
  score: number;
  standardized?: {
    code: string;
    standard_name: string;
  } | null;
}

export interface Hypothesis {
  hypothesis: string;
  evidence: string;
  mechanism: string;
  confidence: "high" | "medium" | "low";
}

export interface Evidence {
  text: string;
  source: string;
  distance: number | null;
}

export interface DrugConflict {
  type: string;
  drug?: string;
  drugs?: string[];
  description: string;
  severity: string;
}

export interface ComplianceCheck {
  rule_id: string;
  rule_name: string;
  action: "block" | "warn";
  severity: string;
  message: string;
  drug?: string;
}

export interface PipelineStep {
  status: "pending" | "processing" | "done";
  result: Record<string, unknown> | null;
}

export interface AnalysisStatus {
  task_id: string;
  status: "processing" | "completed" | "error";
  steps: {
    ner?: PipelineStep;
    standardization?: PipelineStep;
    reasoning?: PipelineStep;
    retrieval?: PipelineStep;
    graph_check?: PipelineStep;
    compliance?: PipelineStep;
  };
  final_decision?: {
    hypotheses: Hypothesis[];
    drug_conflicts: DrugConflict[];
    compliance_issues: ComplianceCheck[];
    evidence_summary: { hypothesis: string; evidence: Evidence[] }[];
  };
}

export interface GraphNode {
  id: string;
  label: string;
  type: "drug" | "disease" | "condition";
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
  description?: string;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}
```

- [ ] **Step 4: Create API client**

```typescript
// frontend/src/lib/api.ts
import type { CaseSummary, CaseDetail, AnalysisStatus, GraphData } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function fetchCases(): Promise<CaseSummary[]> {
  const res = await fetch(`${API_BASE}/api/cases`);
  return res.json();
}

export async function fetchCase(caseId: string): Promise<CaseDetail> {
  const res = await fetch(`${API_BASE}/api/cases/${caseId}`);
  return res.json();
}

export async function startAnalysis(caseData: {
  chief_complaint: string;
  present_illness: string;
  past_history: string;
  current_medications: string[];
  allergies: string[];
}): Promise<{ task_id: string }> {
  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(caseData),
  });
  return res.json();
}

export async function pollStatus(taskId: string): Promise<AnalysisStatus> {
  const res = await fetch(`${API_BASE}/api/analyze/${taskId}/status`);
  return res.json();
}

export async function fetchGraph(): Promise<GraphData> {
  const res = await fetch(`${API_BASE}/api/graph`);
  return res.json();
}
```

- [ ] **Step 5: Commit**

```bash
git add frontend/
git commit -m "feat: initialize Next.js frontend with types and API client"
```

---

## Task 12: Frontend - CaseInput Component

**Files:**
- Create: `frontend/src/components/CaseInput.tsx`

- [ ] **Step 1: Create CaseInput.tsx**

```tsx
// frontend/src/components/CaseInput.tsx
"use client";

import { useState, useEffect } from "react";
import type { CaseSummary, CaseDetail } from "@/lib/types";
import { fetchCases, fetchCase } from "@/lib/api";

interface Props {
  onAnalyze: (data: CaseDetail) => void;
  isLoading: boolean;
}

export default function CaseInput({ onAnalyze, isLoading }: Props) {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [selectedCase, setSelectedCase] = useState<string>("");
  const [form, setForm] = useState({
    chief_complaint: "",
    present_illness: "",
    past_history: "",
    current_medications: "",
    allergies: "",
  });

  useEffect(() => {
    fetchCases().then(setCases);
  }, []);

  const handleCaseSelect = async (caseId: string) => {
    setSelectedCase(caseId);
    if (!caseId) return;
    const detail = await fetchCase(caseId);
    setForm({
      chief_complaint: detail.chief_complaint,
      present_illness: detail.present_illness,
      past_history: detail.past_history,
      current_medications: detail.current_medications.join(", "),
      allergies: detail.allergies.join(", "),
    });
  };

  const handleSubmit = () => {
    onAnalyze({
      id: selectedCase || "custom",
      title: "Custom Case",
      chief_complaint: form.chief_complaint,
      present_illness: form.present_illness,
      past_history: form.past_history,
      current_medications: form.current_medications.split(",").map((s) => s.trim()).filter(Boolean),
      allergies: form.allergies
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
    });
  };

  return (
    <div className="bg-white rounded-lg shadow p-6 space-y-4">
      <h2 className="text-lg font-semibold text-gray-800">Patient Case Input</h2>

      <select
        value={selectedCase}
        onChange={(e) => handleCaseSelect(e.target.value)}
        className="w-full border rounded px-3 py-2 text-sm"
      >
        <option value="">-- Select a preset case --</option>
        {cases.map((c) => (
          <option key={c.id} value={c.id}>
            {c.title}
          </option>
        ))}
      </select>

      <div className="space-y-3">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Chief Complaint</label>
          <textarea
            value={form.chief_complaint}
            onChange={(e) => setForm({ ...form, chief_complaint: e.target.value })}
            rows={2}
            className="w-full border rounded px-3 py-2 text-sm"
            placeholder="e.g., Persistent headache for 3 days"
          />
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Present Illness</label>
          <textarea
            value={form.present_illness}
            onChange={(e) => setForm({ ...form, present_illness: e.target.value })}
            rows={4}
            className="w-full border rounded px-3 py-2 text-sm"
          />
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Past History</label>
          <textarea
            value={form.past_history}
            onChange={(e) => setForm({ ...form, past_history: e.target.value })}
            rows={2}
            className="w-full border rounded px-3 py-2 text-sm"
          />
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Current Medications (comma-separated)</label>
          <input
            value={form.current_medications}
            onChange={(e) => setForm({ ...form, current_medications: e.target.value })}
            className="w-full border rounded px-3 py-2 text-sm"
          />
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Allergies (comma-separated)</label>
          <input
            value={form.allergies}
            onChange={(e) => setForm({ ...form, allergies: e.target.value })}
            className="w-full border rounded px-3 py-2 text-sm"
          />
        </div>
      </div>

      <button
        onClick={handleSubmit}
        disabled={isLoading || !form.chief_complaint}
        className="w-full bg-blue-600 text-white py-2 rounded hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed"
      >
        {isLoading ? "Analyzing..." : "Start Analysis"}
      </button>
    </div>
  );
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/components/CaseInput.tsx
git commit -m "feat: implement CaseInput component"
```

---

## Task 13: Frontend - PipelineTimeline Component

**Files:**
- Create: `frontend/src/components/PipelineTimeline.tsx`

- [ ] **Step 1: Create PipelineTimeline.tsx**

```tsx
// frontend/src/components/PipelineTimeline.tsx
"use client";

import { motion } from "framer-motion";

const STEPS = [
  { key: "ner", label: "NER Extraction", icon: " " },
  { key: "standardization", label: "Standardization", icon: " " },
  { key: "reasoning", label: "CoT Reasoning", icon: " " },
  { key: "retrieval", label: "RAG Retrieval", icon: " " },
  { key: "graph_check", label: "Drug Safety", icon: " " },
  { key: "compliance", label: "Compliance", icon: " " },
] as const;

interface Props {
  steps: Record<string, { status: string; result: unknown } | undefined>;
  activeStep: string | null;
  onStepClick: (stepKey: string) => void;
}

export default function PipelineTimeline({ steps, activeStep, onStepClick }: Props) {
  const getStepStatus = (key: string) => {
    const step = steps[key];
    if (!step) return "pending";
    return step.status;
  };

  const statusColors: Record<string, string> = {
    pending: "bg-gray-200 text-gray-500",
    processing: "bg-yellow-100 text-yellow-700 border-yellow-400",
    done: "bg-green-100 text-green-700 border-green-400",
  };

  return (
    <div className="flex items-center justify-between gap-2 py-4">
      {STEPS.map((step, i) => {
        const status = getStepStatus(step.key);
        const isActive = activeStep === step.key;

        return (
          <div key={step.key} className="flex items-center flex-1">
            <motion.button
              onClick={() => onStepClick(step.key)}
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              className={`
                flex flex-col items-center p-3 rounded-lg border-2 cursor-pointer
                transition-all min-w-[100px]
                ${statusColors[status]}
                ${isActive ? "ring-2 ring-blue-400" : ""}
              `}
            >
              <span className="text-xl mb-1">{step.icon}</span>
              <span className="text-xs font-medium text-center">{step.label}</span>
              {status === "processing" && (
                <motion.div
                  className="w-4 h-4 border-2 border-yellow-500 border-t-transparent rounded-full mt-1"
                  animate={{ rotate: 360 }}
                  transition={{ duration: 1, repeat: Infinity, ease: "linear" }}
                />
              )}
            </motion.button>

            {i < STEPS.length - 1 && (
              <div className={`flex-1 h-0.5 mx-1 ${status === "done" ? "bg-green-400" : "bg-gray-300"}`} />
            )}
          </div>
        );
      })}
    </div>
  );
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/components/PipelineTimeline.tsx
git commit -m "feat: implement PipelineTimeline component"
```

---

## Task 14: Frontend - StepDetail and DecisionPanel

**Files:**
- Create: `frontend/src/components/StepDetail.tsx`
- Create: `frontend/src/components/DecisionPanel.tsx`

- [ ] **Step 1: Create StepDetail.tsx**

```tsx
// frontend/src/components/StepDetail.tsx
"use client";

import { motion } from "framer-motion";

interface Props {
  stepKey: string;
  result: Record<string, unknown> | null;
}

export default function StepDetail({ stepKey, result }: Props) {
  if (!result) return null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="bg-gray-50 rounded-lg p-4 mt-2"
    >
      <h3 className="font-semibold text-gray-800 mb-3 capitalize">{stepKey.replace("_", " ")} Results</h3>

      {stepKey === "ner" && result.entities && (
        <div className="flex flex-wrap gap-2">
          {(result.entities as { text: string; entity_type: string; score: number }[]).map((e, i) => (
            <span
              key={i}
              className="px-2 py-1 bg-blue-100 text-blue-800 rounded text-sm"
              title={`${e.entity_type} (${(e.score * 100).toFixed(1)}%)`}
            >
              {e.text}
              <span className="text-xs ml-1 opacity-70">{e.entity_type}</span>
            </span>
          ))}
        </div>
      )}

      {stepKey === "standardization" && result.entities && (
        <div className="space-y-1">
          {(result.entities as { text: string; standardized?: { standard_name: string; code: string } | null }[]).map(
            (e, i) => (
              <div key={i} className="text-sm">
                <span className="text-gray-600">{e.text}</span>
                {e.standardized ? (
                  <span className="text-green-600 ml-2">
                    → {e.standardized.standard_name} ({e.standardized.code})
                  </span>
                ) : (
                  <span className="text-gray-400 ml-2">→ unmapped</span>
                )}
              </div>
            )
          )}
        </div>
      )}

      {stepKey === "reasoning" && result.hypotheses && (
        <div className="space-y-3">
          {(result.hypotheses as { hypothesis: string; evidence: string; mechanism: string; confidence: string }[]).map(
            (h, i) => (
              <div key={i} className="border-l-4 border-blue-400 pl-3">
                <div className="font-medium text-sm">{h.hypothesis}</div>
                <div className="text-xs text-gray-600 mt-1">{h.evidence}</div>
                <span
                  className={`text-xs px-1.5 py-0.5 rounded mt-1 inline-block ${
                    h.confidence === "high"
                      ? "bg-green-100 text-green-700"
                      : h.confidence === "medium"
                        ? "bg-yellow-100 text-yellow-700"
                        : "bg-gray-100 text-gray-600"
                  }`}
                >
                  {h.confidence}
                </span>
              </div>
            )
          )}
        </div>
      )}

      {stepKey === "retrieval" && result.evidence && (
        <div className="space-y-3">
          {(result.evidence as { hypothesis: string; evidence: { text: string; source: string }[] }[]).map((item, i) => (
            <div key={i}>
              <div className="font-medium text-sm mb-1">{item.hypothesis}</div>
              {item.evidence.map((ev, j) => (
                <div key={j} className="text-xs text-gray-600 bg-white p-2 rounded border mb-1">
                  {ev.text}
                  <span className="text-gray-400 ml-2">— {ev.source}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      )}

      {stepKey === "graph_check" && result.conflicts && (
        <div className="space-y-2">
          {(result.conflicts as { type: string; description: string; severity: string }[]).map((c, i) => (
            <div
              key={i}
              className={`p-2 rounded text-sm ${
                c.severity === "critical"
                  ? "bg-red-100 text-red-800"
                  : c.severity === "high"
                    ? "bg-orange-100 text-orange-800"
                    : "bg-yellow-100 text-yellow-800"
              }`}
            >
              <span className="font-medium">[{c.type.toUpperCase()}]</span> {c.description}
            </div>
          ))}
          {(result.conflicts as unknown[]).length === 0 && (
            <div className="text-green-600 text-sm">No drug conflicts detected.</div>
          )}
        </div>
      )}

      {stepKey === "compliance" && result.checks && (
        <div className="space-y-2">
          {(result.checks as { action: string; rule_name: string; message: string }[]).map((c, i) => (
            <div
              key={i}
              className={`p-2 rounded text-sm ${
                c.action === "block" ? "bg-red-100 text-red-800" : "bg-yellow-100 text-yellow-800"
              }`}
            >
              <span className="font-medium">[{c.action.toUpperCase()}]</span> {c.rule_name}: {c.message}
            </div>
          ))}
          {(result.checks as unknown[]).length === 0 && (
            <div className="text-green-600 text-sm">All compliance checks passed.</div>
          )}
        </div>
      )}
    </motion.div>
  );
}
```

- [ ] **Step 2: Create DecisionPanel.tsx**

```tsx
// frontend/src/components/DecisionPanel.tsx
"use client";

import { motion } from "framer-motion";
import type { AnalysisStatus } from "@/lib/types";

interface Props {
  decision: NonNullable<AnalysisStatus["final_decision"]>;
}

export default function DecisionPanel({ decision }: Props) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="bg-white rounded-lg shadow p-6"
    >
      <h2 className="text-xl font-bold text-gray-800 mb-4">Clinical Decision Summary</h2>

      <div className="space-y-6">
        {/* Hypotheses */}
        <div>
          <h3 className="font-semibold text-gray-700 mb-2">Differential Diagnoses</h3>
          <div className="space-y-2">
            {decision.hypotheses.map((h, i) => (
              <div key={i} className="border rounded p-3">
                <div className="flex items-center justify-between">
                  <span className="font-medium">{h.hypothesis}</span>
                  <span
                    className={`text-xs px-2 py-0.5 rounded ${
                      h.confidence === "high"
                        ? "bg-green-100 text-green-700"
                        : h.confidence === "medium"
                          ? "bg-yellow-100 text-yellow-700"
                          : "bg-gray-100 text-gray-600"
                    }`}
                  >
                    {h.confidence} confidence
                  </span>
                </div>
                <p className="text-sm text-gray-600 mt-1">{h.evidence}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Drug Conflicts */}
        {decision.drug_conflicts.length > 0 && (
          <div>
            <h3 className="font-semibold text-red-700 mb-2">Drug Safety Alerts</h3>
            <div className="space-y-2">
              {decision.drug_conflicts.map((c, i) => (
                <div
                  key={i}
                  className={`p-3 rounded border-l-4 ${
                    c.severity === "critical"
                      ? "border-red-500 bg-red-50"
                      : c.severity === "high"
                        ? "border-orange-500 bg-orange-50"
                        : "border-yellow-500 bg-yellow-50"
                  }`}
                >
                  <span className="font-medium text-sm">{c.type.toUpperCase()}</span>
                  <p className="text-sm text-gray-700 mt-1">{c.description}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Compliance */}
        {decision.compliance_issues.length > 0 && (
          <div>
            <h3 className="font-semibold text-gray-700 mb-2">Compliance Checks</h3>
            <div className="space-y-2">
              {decision.compliance_issues.map((c, i) => (
                <div
                  key={i}
                  className={`p-3 rounded ${
                    c.action === "block" ? "bg-red-50 border border-red-200" : "bg-yellow-50 border border-yellow-200"
                  }`}
                >
                  <span className="font-medium text-sm">{c.rule_name}</span>
                  <p className="text-sm text-gray-700 mt-1">{c.message}</p>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </motion.div>
  );
}
```

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/StepDetail.tsx frontend/src/components/DecisionPanel.tsx
git commit -m "feat: implement StepDetail and DecisionPanel components"
```

---

## Task 15: Frontend - GraphViewer Component

**Files:**
- Create: `frontend/src/components/GraphViewer.tsx`

- [ ] **Step 1: Create GraphViewer.tsx**

```tsx
// frontend/src/components/GraphViewer.tsx
"use client";

import { useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import type { GraphData } from "@/lib/types";
import { fetchGraph } from "@/lib/api";

const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), { ssr: false });

interface Props {
  highlightDrugs?: string[];
}

export default function GraphViewer({ highlightDrugs = [] }: Props) {
  const [graph, setGraph] = useState<GraphData | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchGraph().then(setGraph);
  }, []);

  if (!graph) return null;

  const fgData = {
    nodes: graph.nodes.map((n) => ({
      id: n.id,
      label: n.label,
      type: n.type,
      color: highlightDrugs.includes(n.id)
        ? "#ef4444"
        : n.type === "drug"
          ? "#3b82f6"
          : n.type === "disease"
            ? "#10b981"
            : "#f59e0b",
    })),
    links: graph.edges.map((e) => ({
      source: e.source,
      target: e.target,
      relation: e.relation,
      color: e.relation === "interaction" ? "#ef4444" : e.relation === "adverse_effect" ? "#f59e0b" : "#d1d5db",
    })),
  };

  return (
    <div className="bg-white rounded-lg shadow" ref={containerRef}>
      <button
        onClick={() => setCollapsed(!collapsed)}
        className="w-full p-4 text-left font-semibold text-gray-800 flex items-center justify-between"
      >
        Knowledge Graph
        <span>{collapsed ? "▼" : "▲"}</span>
      </button>

      {!collapsed && (
        <div className="h-[400px] border-t">
          <ForceGraph2D
            graphData={fgData}
            nodeLabel={(node: { label: string }) => node.label}
            nodeColor={(node: { color: string }) => node.color}
            linkColor={(link: { color: string }) => link.color}
            linkDirectionalArrowLength={4}
            linkDirectionalArrowRelPos={1}
            nodeCanvasObject={(node: { x: number; y: number; label: string; color: string }, ctx: CanvasRenderingContext2D) => {
              ctx.fillStyle = node.color;
              ctx.beginPath();
              ctx.arc(node.x, node.y, 6, 0, 2 * Math.PI);
              ctx.fill();
              ctx.fillStyle = "#1f2937";
              ctx.font = "10px sans-serif";
              ctx.textAlign = "center";
              ctx.fillText(node.label, node.x, node.y + 14);
            }}
            width={containerRef.current?.offsetWidth || 800}
            height={380}
          />
        </div>
      )}
    </div>
  );
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/components/GraphViewer.tsx
git commit -m "feat: implement GraphViewer component with force-directed layout"
```

---

## Task 16: Frontend - Main Page Integration

**Files:**
- Modify: `frontend/src/app/page.tsx`

- [ ] **Step 1: Create main page**

```tsx
// frontend/src/app/page.tsx
"use client";

import { useState, useCallback, useRef } from "react";
import CaseInput from "@/components/CaseInput";
import PipelineTimeline from "@/components/PipelineTimeline";
import StepDetail from "@/components/StepDetail";
import DecisionPanel from "@/components/DecisionPanel";
import GraphViewer from "@/components/GraphViewer";
import type { CaseDetail, AnalysisStatus } from "@/lib/types";
import { startAnalysis, pollStatus } from "@/lib/api";

export default function Home() {
  const [isLoading, setIsLoading] = useState(false);
  const [analysis, setAnalysis] = useState<AnalysisStatus | null>(null);
  const [activeStep, setActiveStep] = useState<string | null>(null);
  const pollingRef = useRef<NodeJS.Timeout | null>(null);

  const handleAnalyze = useCallback(async (caseData: CaseDetail) => {
    setIsLoading(true);
    setAnalysis(null);
    setActiveStep(null);

    try {
      const { task_id } = await startAnalysis(caseData);

      const poll = async () => {
        const status = await pollStatus(task_id);
        setAnalysis(status);

        // Find the latest completed step
        const stepOrder = ["ner", "standardization", "reasoning", "retrieval", "graph_check", "compliance"];
        for (const step of stepOrder.reverse()) {
          if (status.steps[step]?.status === "done") {
            setActiveStep(step);
            break;
          }
        }

        if (status.status === "processing") {
          pollingRef.current = setTimeout(poll, 500);
        } else {
          setIsLoading(false);
        }
      };

      poll();
    } catch (err) {
      console.error("Analysis failed:", err);
      setIsLoading(false);
    }
  }, []);

  const highlightDrugs =
    analysis?.final_decision?.drug_conflicts
      .filter((c) => c.type === "allergy" || c.type === "interaction")
      .flatMap((c) => c.drugs || (c.drug ? [c.drug] : []))
      .map((d) => d.toLowerCase().replace(" ", "_")) || [];

  return (
    <div className="min-h-screen bg-gray-100">
      <header className="bg-white shadow-sm">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <h1 className="text-2xl font-bold text-gray-900">Medical Decision Support System</h1>
          <p className="text-sm text-gray-500">Clinical Decision Support with Multi-Modal AI Pipeline</p>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left: Input */}
          <div className="lg:col-span-1">
            <CaseInput onAnalyze={handleAnalyze} isLoading={isLoading} />
          </div>

          {/* Right: Pipeline & Results */}
          <div className="lg:col-span-2 space-y-4">
            {analysis && (
              <>
                <PipelineTimeline
                  steps={analysis.steps}
                  activeStep={activeStep}
                  onStepClick={setActiveStep}
                />

                {activeStep && analysis.steps[activeStep] && (
                  <StepDetail
                    stepKey={activeStep}
                    result={analysis.steps[activeStep]?.result ?? null}
                  />
                )}

                {analysis.final_decision && <DecisionPanel decision={analysis.final_decision} />}

                <GraphViewer highlightDrugs={highlightDrugs} />
              </>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
```

- [ ] **Step 2: Commit**

```bash
git add frontend/src/app/page.tsx
git commit -m "feat: integrate all components into main page"
```

---

## Task 17: Integration Test and Final Verification

**Files:**
- Create: `backend/tests/test_pipeline.py`

- [ ] **Step 1: Write integration test**

```python
# backend/tests/test_pipeline.py
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import asyncio
from services.pipeline import run_pipeline, get_task


def test_pipeline_end_to_end():
    case_data = {
        "chief_complaint": "Persistent headache and dizziness for 3 days",
        "present_illness": "62-year-old male with hypertension, reports headache and dizziness.",
        "past_history": "Hypertension diagnosed 10 years ago.",
        "current_medications": ["Nifedipine", "Aspirin"],
        "allergies": ["Penicillin"],
    }

    task_id = asyncio.get_event_loop().run_until_complete(run_pipeline(case_data))

    # Wait for completion
    import time
    for _ in range(30):
        task = get_task(task_id)
        if task and task["status"] != "processing":
            break
        time.sleep(1)

    task = get_task(task_id)
    assert task is not None
    assert task["status"] == "completed"
    assert "ner" in task["steps"]
    assert "standardization" in task["steps"]
    assert "reasoning" in task["steps"]
    assert "retrieval" in task["steps"]
    assert "graph_check" in task["steps"]
    assert "compliance" in task["steps"]
    assert task["final_decision"] is not None
```

- [ ] **Step 2: Run all backend tests**

Run: `cd backend && python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 3: Start backend and test API manually**

Run: `cd backend && uvicorn main:app --port 8000`
Then in another terminal:
```bash
curl http://localhost:8000/api/cases
curl http://localhost:8000/health
```
Expected: JSON responses

- [ ] **Step 4: Start frontend and verify UI**

Run: `cd frontend && npm run dev`
Open http://localhost:3000 in browser. Verify:
- Preset cases load in dropdown
- Selecting a case fills the form
- Clicking "Start Analysis" triggers the pipeline
- Timeline steps animate from pending → processing → done
- Clicking each step shows detail panel
- Final decision panel renders
- Knowledge graph renders at bottom

- [ ] **Step 5: Commit**

```bash
git add backend/tests/test_pipeline.py
git commit -m "feat: add integration test for full pipeline"
```

---

## Task 18: Environment Configuration

**Files:**
- Create: `backend/.env.example`
- Modify: `backend/main.py` (add dotenv loading)

- [ ] **Step 1: Create .env.example**

```
DASHSCOPE_API_KEY=your_api_key_here
```

- [ ] **Step 2: Add dotenv loading to main.py**

Add at the top of `backend/main.py`:
```python
from dotenv import load_dotenv
load_dotenv()
```

- [ ] **Step 3: Create frontend .env.local**

```
NEXT_PUBLIC_API_URL=http://localhost:8000
```

- [ ] **Step 4: Commit**

```bash
git add backend/.env.example backend/main.py frontend/.env.local
git commit -m "feat: add environment configuration"
```

---

## Self-Review Checklist

- [x] All 6 backend modules have corresponding tasks (NER, Standardizer, Reasoning, Retriever, Graph, Compliance)
- [x] Pipeline orchestrator connects all modules
- [x] All 5 preset cases defined
- [x] Knowledge graph data includes drugs, diseases, and relationships
- [x] Compliance rules cover allergy, drug combination, interaction, and dosage
- [x] Frontend components: CaseInput, PipelineTimeline, StepDetail, GraphViewer, DecisionPanel
- [x] API endpoints: cases, analyze, status, graph
- [x] Types consistent between frontend and backend
- [x] No TBD/TODO/placeholder content
- [x] Complete code in every step
