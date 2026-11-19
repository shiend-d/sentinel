export type Verdict = "BERBAHAYA" | "TIDAK TERINDIKASI";
export type ReasonTone = "danger" | "warn" | "ok";

export interface FeatureVector {
  url_length: number;
  hostname_length: number;
  path_length: number;
  count_dots: number;
  count_hyphens: number;
  count_at: number;
  count_question: number;
  count_percent: number;
  count_equal: number;
  count_digits: number;
  count_subdirs: number;
  has_ip_address: number;
  is_shortened: number;
  suspicious_keywords_count: number;
  shannon_entropy: number;
}

export interface ShapContribution {
  feature: string;
  value: number;
  shap: number;
  share: number;
}

export interface Reason {
  tone: ReasonTone;
  text: string;
  feature: string | null;
  shap: number | null;
}

export interface Explanation {
  method: string;
  base_value_logit: number;
  contributions: ShapContribution[];
  top_reasons: Reason[];
  note: string;
}

export interface ScanContext {
  insecure_protocol: boolean;
  is_shortened: boolean;
  has_ip_address: boolean;
  keywords: string[];
  notes: string[];
}

export interface Timing {
  decode: number;
  features: number;
  inference: number;
  explain: number;
  total: number;
}

export interface ModelInfo {
  name: string;
  feature_count: number;
  threshold: number;
  trained_at: string | null;
}

export interface ScanResponse {
  url: string;
  normalized_url: string;
  verdict: Verdict;
  probability: number;
  threshold: number;
  model: ModelInfo;
  features: FeatureVector;
  explanation: Explanation;
  context: ScanContext;
  timing_ms: Timing;
  annotated_image_b64?: string | null;
  image_mime?: string | null;
  corners?: number[][] | null;
  image_width?: number | null;
  image_height?: number | null;
  qr_count?: number | null;
}

export interface Health {
  status: "ok" | "degraded";
  model_loaded: boolean;
  model_name?: string | null;
  feature_count?: number | null;
  threshold?: number | null;
  trained_at?: string | null;
  message?: string | null;
}

export interface MetricsBlock {
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  support: { benign: number; malicious: number };
}

export interface ModelMetrics {
  validation: MetricsBlock;
  test: MetricsBlock;
  training_seconds?: number;
  threshold_selection?: string;
}

export interface FeatureImportance {
  feature: string;
  gain: number;
  gain_normalized: number;
  mean_abs_shap: number;
  mean_abs_shap_normalized: number;
}

export interface TestCaseResult {
  code: string;
  file: string;
  url: string;
  expected: 0 | 1;
  purpose: string;
  predicted: 0 | 1;
  probability: number;
  outcome: "TN" | "FP" | "FN" | "TP";
}

export interface StaticTestCase {
  code: string;
  file: string;
  url: string;
  expected: 0 | 1;
  purpose: string;
}

export interface DatasetStats {
  input: { path: string; sha256: string };
  config: {
    sample_per_class: number;
    train_per_class: number;
    test_per_class: number;
    seed: number;
    label_map: Record<string, number>;
  };
  raw: { rows: number; label_counts: Record<string, number> };
  after_label_filter: {
    rows: number;
    label_counts: { benign: number; malicious: number };
    source_type_counts: Record<string, number>;
  };
  after_invalid_filter: {
    rows: number;
    dropped_invalid: number;
    label_counts: { benign: number; malicious: number };
  };
  after_conflict_and_dedup: {
    rows: number;
    conflict_groups: number;
    conflict_rows_dropped: number;
    duplicate_rows_collapsed: number;
    label_counts: { benign: number; malicious: number };
  };
  sample: { rows: number; label_counts: { benign: number; malicious: number } };
  split: {
    train_rows: number;
    test_rows: number;
    train_label_counts: { benign: number; malicious: number };
    test_label_counts: { benign: number; malicious: number };
    normalized_url_overlap: number;
  };
}

export interface Metrics {
  dataset: DatasetStats;
  main_model: string;
  models: {
    xgboost: ModelMetrics;
    random_forest: ModelMetrics;
    baseline_rule: { test: MetricsBlock; description: string };
  };
  feature_importance: FeatureImportance[];
  shap: {
    method: string;
    base_value_logit: number;
    additivity_max_abs_error: number;
    computed_seconds: number;
  };
  timing: {
    inference_features_model_shap_ms_mean: number;
    inference_features_model_shap_ms_p95: number;
    inference_sample_count: number;
    target_ms: number;
  };
  test_cases: TestCaseResult[];
}

export interface LogEntry {
  id: number;
  time: Date;
  source: string;
  url: string;
  verdict: Verdict;
  risk: number;
}
