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
