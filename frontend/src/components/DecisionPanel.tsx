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
