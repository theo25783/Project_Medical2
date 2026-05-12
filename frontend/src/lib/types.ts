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
