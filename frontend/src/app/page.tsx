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
        for (const step of [...stepOrder].reverse()) {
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
