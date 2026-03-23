const ML_BACKEND_BASE = "/ml/api";

export interface RiskScoreEntry {
  account: string;
  risk_score: number;
  is_suspicious: boolean;
}

export interface ImportantNode {
  account: string;
  combined_score: number;
  degree: number;
  risk_score: number;
}

export interface TrainingStep {
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface DetectionResult {
  status: string;
  suspicious_accounts: string[];
  total_suspicious: number;
  total_accounts: number;
  total_transactions: number;
  accuracy: number;
  confusion_matrix: number[][];
  risk_scores: RiskScoreEntry[];
  important_nodes: ImportantNode[];
  training_log: TrainingStep[];
  threshold: number;
  model_info: string;
}

export interface StatusResult {
  status: string;
  message: string;
  ready: boolean;
}

export async function fetchStatus(): Promise<StatusResult> {
  const res = await fetch(`${ML_BACKEND_BASE}/status`);
  if (!res.ok) throw new Error(`Status fetch failed: ${res.status}`);
  return res.json();
}

export async function fetchDetection(threshold = 0.3): Promise<DetectionResult> {
  const res = await fetch(`${ML_BACKEND_BASE}/detect?threshold=${threshold}`);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Detection failed (${res.status}): ${text}`);
  }
  return res.json();
}
