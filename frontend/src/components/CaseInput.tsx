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
