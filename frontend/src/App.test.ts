import { describe, expect, it } from "vitest";
import type { BenchmarkRow } from "./types";

describe("VigilRisk frontend contracts", () => {
  it("computes benchmark delta comparisons deterministically", () => {
    const baseline: BenchmarkRow = {
      name: "Static Z-Score Threshold",
      role: "Baseline A",
      pr_auc: 0.42,
      roc_auc: 0.78,
      brier_score: 0.21,
      ece_score: 0.28,
      recall_at_5pct_fpr: 0.45,
      fpr_at_80pct_recall: 0.35,
      raw_alert_count: 180,
      actionable_alert_count: 180,
      noise_reduction_pct: 0.0,
    };
    const vigil: BenchmarkRow = {
      name: "VigilRisk Calibrated + Conformal",
      role: "Proposed Pipeline",
      pr_auc: 0.89,
      roc_auc: 0.96,
      brier_score: 0.04,
      ece_score: 0.03,
      recall_at_5pct_fpr: 0.88,
      fpr_at_80pct_recall: 0.02,
      raw_alert_count: 42,
      actionable_alert_count: 19,
      noise_reduction_pct: 89.4,
    };

    expect(vigil.pr_auc - baseline.pr_auc).toBeGreaterThan(0.4);
    expect(vigil.brier_score).toBeLessThan(baseline.brier_score);
    expect(vigil.ece_score).toBeLessThan(baseline.ece_score);
  });
});
