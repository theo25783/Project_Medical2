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
