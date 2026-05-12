# Medical Decision Support System - Demo Version Design Spec

## Overview

A demonstrable visual version of an intelligent clinical decision support platform. The system integrates unstructured EHR text with historical medication records, using NLP and knowledge graph technology to provide full-pipeline auxiliary decision support: from data extraction, initial reasoning, evidence-based verification, to drug safety review.

**Target audience:** Coursework / graduation project evaluation
**Goal:** Demonstrate technical depth and full functional coverage with an interactive end-to-end pipeline

## Architecture

### High-Level Architecture

```
Next.js Frontend ←→ FastAPI Backend ←→ Tongyi Qianwen API
                         ↓
              ChromaDB / NetworkX / NER Model
```

### Approach

Single Python backend (FastAPI) + React frontend (Next.js). Frontend-backend separation via REST API. Backend handles all ML/NLP logic; frontend handles visualization and interaction.

## Backend Modules

### 1. NER Engine

- Model: `d4data/biomedical-ner-all` from HuggingFace (English biomedical NER)
- Entity types: symptoms, diseases, drugs, anatomical locations
- Output: entity list with type and position information

### 2. Terminology Standardization

- Local SNOMED CT subset mapping table (JSON file, ~500 common terms)
- Maps non-standard descriptions to standard medical terms (e.g., "high blood pressure" → "Hypertension", "dizzy" → "Dizziness")
- Fuzzy matching with similarity ranking
- Output: standardized term + SNOMED code

### 3. Chain-of-Thought Reasoning

- API: Tongyi Qianwen
- Structured prompt template combining standardized symptoms, past history, and current medications
- Output: 3-5 differential diagnosis hypotheses, each with reasoning process

### 4. Vector Retrieval

- ChromaDB storing pre-built clinical guideline knowledge base (~50-100 guideline excerpts)
- Query generation for each hypothesis, returning Top-3 relevant evidence
- Output: evidence snippets + source + similarity score

### 5. Knowledge Graph

- NetworkX drug relationship graph (~200 nodes: drugs, diseases, ingredients)
- Relationship types: indications, contraindications, interactions, allergies
- Path queries to detect drug conflicts
- Visualization via react-force-graph-2d on frontend

### 6. Compliance Filtering

- Built-in hard rules (JSON config): pregnancy contraindications, allergy interception, dosage limits
- Output: pass/block + reason

## Data Design

### Sample Cases (5 preset)

| # | Scenario | Core Conflict |
|---|----------|---------------|
| 1 | Poor blood pressure control in hypertension patient | Medication compliance vs drug side effects |
| 2 | Dizziness in diabetes patient | Hypoglycemia vs hypertension comorbidity |
| 3 | Elderly patient with polypharmacy discomfort | Drug-drug interactions |
| 4 | Differential diagnosis of fever and cough | Infectious vs non-infectious etiology |
| 5 | Emergency triage of chest pain | Cardiac vs non-cardiac origin |

Each case includes: chief complaint, present illness history, past history, current medication list, allergies.

### Knowledge Base

- **ChromaDB vector store:** 50-100 key recommendation excerpts from public clinical guidelines (e.g., AHA Hypertension Guidelines, ADA Diabetes Guidelines, GOLD COPD Guidelines), with pre-computed embeddings
- **NetworkX graph:** JSON file defining nodes (drugs, diseases) and edges (indications, contraindications, interactions), loaded at startup
- **Terminology mapping:** JSON file format: `{"non_standard_term": {"code": "SNOMED_code", "standard_name": "Standard Name"}}`, covering ~500 common medical terms

## API Design

### Endpoints

```
GET  /api/cases                    # List preset cases
GET  /api/cases/{case_id}          # Get single case detail
POST /api/analyze                  # Submit case, start full pipeline analysis
GET  /api/analyze/{task_id}/status # Poll analysis progress
GET  /api/graph                    # Get knowledge graph data (nodes + edges)
GET  /api/graph/drug-check         # Drug safety check details
```

### POST /api/analyze Request Body

```json
{
  "chief_complaint": "Headache and dizziness for 3 days",
  "present_illness": "...",
  "past_history": "...",
  "current_medications": ["Nifedipine", "Aspirin"],
  "allergies": ["Penicillin"]
}
```

### /api/analyze/{task_id}/status Response

```json
{
  "task_id": "abc123",
  "status": "completed",
  "steps": {
    "ner": { "status": "done", "result": {...} },
    "standardization": { "status": "done", "result": {...} },
    "reasoning": { "status": "done", "result": {...} },
    "retrieval": { "status": "done", "result": {...} },
    "graph_check": { "status": "done", "result": {...} },
    "compliance": { "status": "done", "result": {...} }
  },
  "final_decision": {...}
}
```

Frontend polls status endpoint every 500ms, rendering completed steps progressively.

## Frontend Design

### Page Layout

```
┌─────────────────────────────────────────────────────────────┐
│  Top nav: system name + preset case dropdown                │
├───────────────┬─────────────────────────────────────────────┤
│               │                                             │
│  Case input   │          Pipeline timeline                  │
│  ┌──────────┐ │  ┌───┐   ┌───┐   ┌───┐   ┌───┐   ┌───┐   │
│  │ Chief    │ │  │NER│──→│LLM│──→│RAG│──→│KG │──→│Cmp│   │
│  │ Complaint│ │  └───┘   └───┘   └───┘   └───┘   └───┘   │
│  │ HPI      │ │   click any step to expand detail panel    │
│  │ PMH      │ │                                             │
│  │ Meds     │ │  ┌─────────────────────────────────────┐   │
│  └──────────┐ │  │         Current step detail          │   │
│               │  │  NER results / hypotheses / evidence  │   │
│  [Analyze]   │  └─────────────────────────────────────┘   │
│               │                                             │
│               │  ┌─────────────────────────────────────┐   │
│               │  │         Final decision output        │   │
│               │  │  Diagnosis + risk alerts + Rx recs   │   │
│               │  └─────────────────────────────────────┘   │
├───────────────┴─────────────────────────────────────────────┤
│  Bottom: knowledge graph visualization (collapsible)        │
└─────────────────────────────────────────────────────────────┘
```

### Key Interactions

- Select preset case auto-fills input area
- Click "Analyze" triggers step-by-step timeline animation with loading states
- Each completed step is clickable to view detailed intermediate results
- Knowledge graph rendered with react-force-graph-2d, supports drag and zoom
- Final result displayed as cards, risk items highlighted in red

### Frontend Tech Stack

- Next.js 14 (App Router)
- TailwindCSS for styling
- react-force-graph-2d for knowledge graph visualization
- Framer Motion for step animations

## Project Structure

```
Project_Medical2/
├── frontend/                        # Next.js frontend
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx             # Main page
│   │   │   └── layout.tsx
│   │   ├── components/
│   │   │   ├── CaseInput.tsx        # Case input panel
│   │   │   ├── PipelineTimeline.tsx # Pipeline timeline
│   │   │   ├── StepDetail.tsx       # Step detail expand
│   │   │   ├── GraphViewer.tsx      # Knowledge graph viz
│   │   │   └── DecisionPanel.tsx    # Final decision panel
│   │   └── lib/
│   │       └── api.ts               # Backend API calls
│   ├── package.json
│   └── tailwind.config.js
│
├── backend/                         # FastAPI backend
│   ├── main.py                      # FastAPI entry point
│   ├── routers/
│   │   ├── cases.py                 # Case endpoints
│   │   ├── analyze.py               # Analysis endpoints
│   │   └── graph.py                 # Graph endpoints
│   ├── services/
│   │   ├── ner_service.py           # NER engine
│   │   ├── standardizer.py          # Terminology standardization
│   │   ├── reasoning.py             # CoT reasoning (Tongyi Qianwen)
│   │   ├── retriever.py             # ChromaDB vector retrieval
│   │   ├── graph_service.py         # NetworkX knowledge graph
│   │   └── compliance.py            # Compliance filtering
│   ├── data/
│   │   ├── cases.json               # 5 preset cases
│   │   ├── terminology.json         # Terminology mapping table
│   │   ├── guidelines/              # Clinical guideline texts
│   │   ├── graph_data.json          # Graph nodes and edges
│   │   └── compliance_rules.json    # Compliance rules
│   └── requirements.txt
│
└── docs/                            # Documentation
```

## Tech Stack Summary

| Layer | Technology |
|-------|-----------|
| Frontend | Next.js 14 + TailwindCSS + react-force-graph-2d + Framer Motion |
| Backend | FastAPI + Python 3.11 |
| NER | HuggingFace transformers (d4data/biomedical-ner-all) |
| LLM | Tongyi Qianwen API |
| Vector Store | ChromaDB |
| Knowledge Graph | NetworkX |
| Data Format | JSON |
