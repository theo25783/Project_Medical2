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
