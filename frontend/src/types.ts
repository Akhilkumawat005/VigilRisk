export type DatasetProfile = "ops_telemetry" | "credit_risk";
export type ScenarioName = "drift_and_burst" | "flash_saturation" | "clean_baseline" | "regime_shock";

export interface BenchmarkRow {
  name: string;
  role: string;
  pr_auc: number;
  roc_auc: number;
  brier_score: number;
  ece_score: number;
  recall_at_5pct_fpr: number;
  fpr_at_80pct_recall: number;
  raw_alert_count: number;
  actionable_alert_count: number;
  noise_reduction_pct: number;
}

export interface PrPoint {
  recall: number;
  precision: number;
}

export interface CalibrationPoint {
  mean_pred: number;
  frac_pos: number;
}

export interface TimelinePoint {
  step: number;
  timestamp: string;
  entity_hash: string;
  calibrated_prob: number;
  prob_lower: number;
  prob_upper: number;
  static_z_prob: number;
  iforest_prob: number;
  severity_pred: number;
  severity_lower: number;
  severity_upper: number;
  severity_actual: number;
  actual_label: number;
  alert_emitted: boolean;
  suppressed: boolean;
}

export interface DriftSnapshot {
  feature_name: string;
  ks_stat: number;
  ks_pvalue: number;
  psi_score: number;
  wasserstein_dist: number;
  drift_severity: "none" | "moderate" | "severe";
  ref_mean: number;
  cur_mean: number;
}

export interface QuarantineEntry {
  quarantine_id: number;
  row_index: number;
  column_name: string;
  violation_type: string;
  detail: string;
  raw_snippet_redacted: string;
  created_at: string;
}

export interface FeatureContributor {
  feature: string;
  value: number;
  ref_median: number;
  z_deviation: number;
  impact_score: number;
  is_drifted: boolean;
}

export interface RiskAlert {
  alert_id: string;
  entity_hash: string;
  event_step: number;
  event_timestamp: string;
  calibrated_prob: number;
  risk_lower: number;
  risk_upper: number;
  raw_anomaly_score: number;
  drift_context_flag: boolean;
  suppressed_by_policy: boolean;
  suppressed_reason: string | null;
  actual_label: number;
  top_contributors: FeatureContributor[];
  status: "open" | "suppressed" | "confirmed_anomaly" | "false_positive" | "benign_drift";
}

export interface RunSummaryItem {
  run_id: string;
  batch_id: string;
  dataset_profile: DatasetProfile;
  scenario_name: string;
  target_alpha: number;
  train_rows: number;
  calib_rows: number;
  test_rows: number;
  total_rows: number;
  accepted_rows: number;
  quarantined_rows: number;
  source_name: string;
  created_at: string;
  metrics: {
    benchmarks: BenchmarkRow[];
    conformal_coverage_prob: number;
    conformal_coverage_severity: number;
    leaked_kfold_pr_auc: number;
    temporal_cv_pr_auc: number;
    leakage_inflation_delta: number;
  };
}

export interface RunDetail {
  run_id: string;
  batch_id: string;
  dataset_profile: DatasetProfile;
  scenario_name: string;
  source_name: string;
  schema_hash: string;
  target_alpha: number;
  total_rows: number;
  accepted_rows: number;
  quarantined_rows: number;
  train_rows: number;
  calib_rows: number;
  test_rows: number;
  created_at: string;
  summary: {
    calibration_method: string;
    operating_threshold: number;
    drifted_feature_count: number;
    severe_drift_features: string[];
    vigil_pr_auc: number;
    vigil_brier: number;
    vigil_ece: number;
    noise_reduction_pct: number;
    conformal_coverage_prob: number;
    conformal_coverage_severity: number;
    leakage_inflation_delta: number;
  };
  metrics: {
    sql_elapsed_ms: number;
    model_elapsed_ms: number;
    base_features: string[];
    engineered_features: string[];
    conformal_coverage_prob: number;
    conformal_coverage_severity: number;
    conformal_severity_halfwidth: number;
    conformal_prob_halfwidth: number;
    leaked_kfold_pr_auc: number;
    temporal_cv_pr_auc: number;
    leakage_inflation_delta: number;
    benchmarks: BenchmarkRow[];
    pr_curves: {
      static_z: PrPoint[];
      isolation_forest: PrPoint[];
      vigilrisk: PrPoint[];
    };
    calibration_curves: {
      isolation_forest: CalibrationPoint[];
      uncalibrated_tree: CalibrationPoint[];
      vigilrisk: CalibrationPoint[];
    };
    timeline_points: TimelinePoint[];
  };
  drift: DriftSnapshot[];
  quarantine: QuarantineEntry[];
  alerts: RiskAlert[];
}

export interface RiskBrief {
  provider: string;
  model: string;
  headline: string;
  calibration_verdict: string;
  drift_diagnosis: string;
  recommended_actions: string[];
  privacy_notice: string;
}

export interface DispositionResponse {
  alert_id: string;
  run_id: string;
  status: string;
  note_redacted: string;
  reviewed_count: number;
  counts: Record<string, number>;
  empirical_precision: number | null;
  updated_at: string;
}
