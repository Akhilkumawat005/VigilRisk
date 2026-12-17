import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Database,
  Download,
  FileWarning,
  Moon,
  Play,
  ShieldCheck,
  Sparkles,
  Sun,
  Upload,
} from "lucide-react";
import {
  executeRun,
  fetchRiskBrief,
  fetchRunDetail,
  fetchRuns,
  uploadDatasetRun,
} from "./api";
import {
  CalibrationReliabilityChart,
  ConformalTimelineChart,
  PrecisionRecallChart,
} from "./components/Charts";
import {
  BenchmarkTable,
  DriftAndQuarantineView,
  TriageWorkbench,
  UploadDatasetModal,
} from "./components/Panels";
import type {
  DatasetProfile,
  RiskAlert,
  RiskBrief,
  RunDetail,
  RunSummaryItem,
  ScenarioName,
} from "./types";

type ActiveTab = "benchmarks" | "conformal" | "drift" | "triage";

export default function App() {
  const [runs, setRuns] = useState<RunSummaryItem[]>([]);
  const [activeRun, setActiveRun] = useState<RunDetail | null>(null);
  const [brief, setBrief] = useState<RiskBrief | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("benchmarks");

  const [profile, setProfile] = useState<DatasetProfile>("ops_telemetry");
  const [scenario, setScenario] = useState<ScenarioName>("drift_and_burst");
  const [alpha, setAlpha] = useState<number>(0.10);

  const [timelineMode, setTimelineMode] = useState<"probability" | "severity">("probability");
  const [showStaticOverlay, setShowStaticOverlay] = useState<boolean>(true);
  const [thresholdOffset, setThresholdOffset] = useState<number>(0);

  const [loading, setLoading] = useState<boolean>(true);
  const [executing, setExecuting] = useState<boolean>(false);
  const [briefLoading, setBriefLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [uploadOpen, setUploadOpen] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [empiricalPrecision, setEmpiricalPrecision] = useState<number | null>(null);

  useEffect(() => {
    const html = document.documentElement;
    if (theme === "light") {
      html.classList.remove("dark");
      html.classList.add("light");
    } else {
      html.classList.remove("light");
      html.classList.add("dark");
    }
  }, [theme]);

  async function loadInitialRuns(preferredRunId?: string) {
    setLoading(true);
    setErrorMsg(null);
    try {
      const list = await fetchRuns();
      setRuns(list);
      const targetId = preferredRunId ?? list[0]?.run_id;
      if (targetId) {
        const detail = await fetchRunDetail(targetId);
        setActiveRun(detail);
        setProfile(detail.dataset_profile);
        if (
          detail.scenario_name === "drift_and_burst" ||
          detail.scenario_name === "flash_saturation" ||
          detail.scenario_name === "clean_baseline" ||
          detail.scenario_name === "regime_shock"
        ) {
          setScenario(detail.scenario_name);
        }
        setBrief(null);
        setEmpiricalPrecision(null);
        setThresholdOffset(0);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load pipeline runs");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadInitialRuns();
  }, []);

  async function handleSelectRun(runId: string) {
    setLoading(true);
    setErrorMsg(null);
    try {
      const detail = await fetchRunDetail(runId);
      setActiveRun(detail);
      setProfile(detail.dataset_profile);
      if (
        detail.scenario_name === "drift_and_burst" ||
        detail.scenario_name === "flash_saturation" ||
        detail.scenario_name === "clean_baseline" ||
        detail.scenario_name === "regime_shock"
      ) {
        setScenario(detail.scenario_name);
      }
      setBrief(null);
      setEmpiricalPrecision(null);
      setThresholdOffset(0);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load run details");
    } finally {
      setLoading(false);
    }
  }

  async function handleExecutePipeline() {
    setExecuting(true);
    setErrorMsg(null);
    try {
      const created = await executeRun({
        profile,
        scenario,
        n_rows: 3600,
        target_alpha: alpha,
        seed: 42,
      });
      setActiveRun(created);
      setBrief(null);
      setEmpiricalPrecision(null);
      setThresholdOffset(0);
      const updatedList = await fetchRuns();
      setRuns(updatedList);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Pipeline execution failed");
    } finally {
      setExecuting(false);
    }
  }

  async function handleUploadSubmit(file: File, uploadProf: DatasetProfile) {
    setExecuting(true);
    setUploadError(null);
    try {
      const created = await uploadDatasetRun(file, uploadProf, alpha);
      setActiveRun(created);
      setBrief(null);
      setUploadOpen(false);
      const updatedList = await fetchRuns();
      setRuns(updatedList);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setExecuting(false);
    }
  }

  async function handleGenerateBrief() {
    if (!activeRun) return;
    setBriefLoading(true);
    try {
      const res = await fetchRiskBrief(activeRun.run_id);
      setBrief(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to generate brief");
    } finally {
      setBriefLoading(false);
    }
  }

  function handleAlertUpdated(
    alertId: string,
    newStatus: RiskAlert["status"],
    newPrecision: number | null
  ) {
    setEmpiricalPrecision(newPrecision);
    setActiveRun((prev) =>
      prev
        ? {
            ...prev,
            alerts: prev.alerts.map((a) =>
              a.alert_id === alertId ? { ...a, status: newStatus } : a
            ),
          }
        : null
    );
  }

  const vigilRow = useMemo(
    () => activeRun?.metrics.benchmarks[activeRun.metrics.benchmarks.length - 1] ?? null,
    [activeRun]
  );
  const staticRow = useMemo(() => activeRun?.metrics.benchmarks[0] ?? null, [activeRun]);
  const iforestRow = useMemo(() => activeRun?.metrics.benchmarks[1] ?? null, [activeRun]);

  const effectiveThreshold = activeRun
    ? Math.min(0.95, Math.max(0.05, activeRun.summary.operating_threshold + thresholdOffset))
    : 0.45;

  const scenariosForProfile: ScenarioName[] =
    profile === "ops_telemetry"
      ? ["drift_and_burst", "flash_saturation", "clean_baseline"]
      : ["regime_shock", "drift_and_burst", "clean_baseline"];

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-sky-500/40 bg-sky-500/10 text-sky-400">
              <ShieldCheck className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-semibold tracking-tight">VigilRisk</h1>
                <span className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                  DuckDB • Polars • Scikit-learn
                </span>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)]">
                Drift-Aware Quantitative Risk &amp; Operational Anomaly Workbench
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              aria-label="Select persisted run"
              value={activeRun?.run_id ?? ""}
              onChange={(e) => void handleSelectRun(e.target.value)}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 font-mono text-xs text-[var(--text-primary)]"
            >
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} ({r.dataset_profile} • {r.scenario_name})
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium hover:bg-[var(--bg-hover)]"
            >
              <Upload className="h-3.5 w-3.5" /> Ingest CSV
            </button>

            {activeRun && (
              <a
                href={`/api/runs/${encodeURIComponent(activeRun.run_id)}/report.md`}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium hover:bg-[var(--bg-hover)]"
              >
                <Download className="h-3.5 w-3.5" /> Report .md
              </a>
            )}

            <button
              type="button"
              aria-label="Toggle color theme"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1.5 hover:bg-[var(--bg-hover)]"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Execution Controls Bar */}
        <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-2 sm:px-6 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <label className="text-[var(--text-secondary)]" htmlFor="ctrl-profile">
                Profile
              </label>
              <select
                id="ctrl-profile"
                value={profile}
                onChange={(e) => {
                  const next = e.target.value as DatasetProfile;
                  setProfile(next);
                  setScenario(next === "ops_telemetry" ? "drift_and_burst" : "regime_shock");
                }}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
              >
                <option value="ops_telemetry">Operational Telemetry</option>
                <option value="credit_risk">Credit Loss (PD × LGD × EAD)</option>
              </select>

              <label className="ml-1 text-[var(--text-secondary)]" htmlFor="ctrl-scenario">
                Scenario
              </label>
              <select
                id="ctrl-scenario"
                value={scenario}
                onChange={(e) => setScenario(e.target.value as ScenarioName)}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 text-xs"
              >
                {scenariosForProfile.map((sc) => (
                  <option key={sc} value={sc}>
                    {sc}
                  </option>
                ))}
              </select>

              <label className="ml-1 text-[var(--text-secondary)]" htmlFor="ctrl-alpha">
                Conformal
              </label>
              <select
                id="ctrl-alpha"
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2 py-1 text-xs tabular-nums"
              >
                <option value={0.10}>90% (α=0.10)</option>
                <option value={0.05}>95% (α=0.05)</option>
              </select>

              <button
                type="button"
                disabled={executing}
                onClick={() => void handleExecutePipeline()}
                className="ml-1 inline-flex items-center gap-1.5 rounded-md bg-sky-500 px-3 py-1 text-xs font-medium text-slate-950 hover:bg-sky-400 disabled:opacity-50"
              >
                <Play className="h-3 w-3 fill-current" />
                {executing ? "Running SQL + ML..." : "Run Pipeline"}
              </button>
            </div>

            {activeRun && (
              <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[var(--text-secondary)] tabular-nums">
                <span>
                  SQL {activeRun.metrics.sql_elapsed_ms}ms • ML {activeRun.metrics.model_elapsed_ms}ms
                </span>
                <span>
                  Split {activeRun.train_rows}/{activeRun.calib_rows}/{activeRun.test_rows}
                </span>
                <span className="text-amber-400">
                  Quarantined: {activeRun.quarantined_rows}
                </span>
              </div>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 py-5 sm:px-6">
        {errorMsg && (
          <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300">
            {errorMsg}
          </div>
        )}

        {loading || !activeRun || !vigilRow ? (
          <div className="flex h-64 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-xs text-[var(--text-secondary)]">
            Loading quantitative risk benchmarks and DuckDB collation telemetry...
          </div>
        ) : (
          <>
            {/* KPI Strip */}
            <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5">
                <div className="text-[11px] text-[var(--text-secondary)]">VigilRisk PR-AUC</div>
                <div className="mt-1 flex items-baseline justify-between tabular-nums">
                  <span className="font-mono text-2xl font-semibold text-sky-400">
                    {vigilRow.pr_auc.toFixed(4)}
                  </span>
                  {staticRow && (
                    <span className="text-[11px] text-emerald-400">
                      {vigilRow.pr_auc - staticRow.pr_auc >= 0 ? "+" : ""}
                      {(vigilRow.pr_auc - staticRow.pr_auc).toFixed(3)} vs Static Z
                    </span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
                  Recall@5%FPR: {(vigilRow.recall_at_5pct_fpr * 100).toFixed(1)}%
                </div>
              </div>

              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5">
                <div className="text-[11px] text-[var(--text-secondary)]">
                  Calibration (ECE / Brier)
                </div>
                <div className="mt-1 flex items-baseline justify-between tabular-nums">
                  <span className="font-mono text-2xl font-semibold text-emerald-400">
                    {vigilRow.ece_score.toFixed(4)}
                  </span>
                  {iforestRow && (
                    <span className="text-[11px] text-[var(--text-secondary)]">
                      IF ECE {iforestRow.ece_score.toFixed(3)}
                    </span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
                  Brier {vigilRow.brier_score.toFixed(4)} • Leakage Gap{" "}
                  <span className="text-amber-400">
                    {activeRun.metrics.leakage_inflation_delta >= 0 ? "+" : ""}
                    {activeRun.metrics.leakage_inflation_delta.toFixed(3)}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5">
                <div className="text-[11px] text-[var(--text-secondary)]">
                  Conformal Coverage (Target {((1 - activeRun.target_alpha) * 100).toFixed(0)}%)
                </div>
                <div className="mt-1 flex items-baseline justify-between tabular-nums">
                  <span className="font-mono text-2xl font-semibold text-[var(--text-primary)]">
                    {(activeRun.metrics.conformal_coverage_severity * 100).toFixed(1)}%
                  </span>
                  <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                    ±{activeRun.metrics.conformal_severity_halfwidth.toFixed(1)}
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
                  Prob Coverage: {(activeRun.metrics.conformal_coverage_prob * 100).toFixed(1)}%
                </div>
              </div>

              <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5">
                <div className="text-[11px] text-[var(--text-secondary)]">Alert Noise Reduction</div>
                <div className="mt-1 flex items-baseline justify-between tabular-nums">
                  <span className="font-mono text-2xl font-semibold text-emerald-400">
                    {vigilRow.noise_reduction_pct.toFixed(1)}%
                  </span>
                  <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                    {vigilRow.actionable_alert_count} / {vigilRow.raw_alert_count} alerts
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-muted)] tabular-nums">
                  Drifted Features: {activeRun.summary.drifted_feature_count}
                  {empiricalPrecision !== null
                    ? ` • Live Precision ${(empiricalPrecision * 100).toFixed(0)}%`
                    : ""}
                </div>
              </div>
            </section>

            {/* Navigation Tabs */}
            <nav
              aria-label="Workbench sections"
              className="flex flex-wrap items-center gap-1 border-b border-[var(--border-subtle)] pb-2"
            >
              {[
                { id: "benchmarks", label: "Model Benchmarks & Brief", icon: Activity },
                { id: "conformal", label: "Conformal Risk Timeline", icon: ShieldCheck },
                {
                  id: "drift",
                  label: `Drift & Quarantine (${activeRun.quarantined_rows})`,
                  icon: FileWarning,
                },
                {
                  id: "triage",
                  label: `Triage Queue (${activeRun.alerts.filter((a) => !a.suppressed_by_policy).length})`,
                  icon: Database,
                },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id as ActiveTab)}
                    className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? "bg-[var(--accent-muted)] text-sky-400 border border-sky-500/30"
                        : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {tab.label}
                  </button>
                );
              })}
            </nav>

            {activeTab === "benchmarks" && (
              <div className="space-y-4">
                <BenchmarkTable rows={activeRun.metrics.benchmarks} />

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <PrecisionRecallChart curves={activeRun.metrics.pr_curves} />
                  <CalibrationReliabilityChart curves={activeRun.metrics.calibration_curves} />
                </div>

                {/* Leakage Audit + Executive Briefing */}
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                  <div className="lg:col-span-5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                    <h3 className="text-sm font-medium text-[var(--text-primary)]">
                      Temporal Data-Leakage Audit
                    </h3>
                    <p className="mt-1 text-xs text-[var(--text-secondary)]">
                      Quantifies artificial offline score inflation when random shuffled KFold + global scaling leaks future operational regimes.
                    </p>
                    <div className="mt-4 space-y-2 text-xs tabular-nums">
                      <div className="flex justify-between rounded bg-[var(--bg-elevated)] px-3 py-2">
                        <span className="text-[var(--text-secondary)]">Naive Shuffled KFold (Leaked)</span>
                        <span className="font-mono font-semibold text-amber-400">
                          {activeRun.metrics.leaked_kfold_pr_auc.toFixed(4)}
                        </span>
                      </div>
                      <div className="flex justify-between rounded bg-[var(--bg-elevated)] px-3 py-2">
                        <span className="text-[var(--text-secondary)]">Purged TimeSeriesSplit CV</span>
                        <span className="font-mono font-semibold text-sky-400">
                          {activeRun.metrics.temporal_cv_pr_auc.toFixed(4)}
                        </span>
                      </div>
                      <div className="flex justify-between rounded border border-amber-500/30 bg-amber-500/10 px-3 py-2">
                        <span className="text-amber-300">Leakage Inflation Delta</span>
                        <span className="font-mono font-semibold text-amber-300">
                          {activeRun.metrics.leakage_inflation_delta >= 0 ? "+" : ""}
                          {activeRun.metrics.leakage_inflation_delta.toFixed(4)} PR-AUC
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="lg:col-span-7 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-medium text-[var(--text-primary)]">
                          Structured Engineering &amp; Risk Briefing
                        </h3>
                        <p className="text-xs text-[var(--text-secondary)]">
                          Uses PII-redacted aggregate metrics only (Gemini API when configured, deterministic engine locally).
                        </p>
                      </div>
                      <button
                        type="button"
                        disabled={briefLoading}
                        onClick={() => void handleGenerateBrief()}
                        className="inline-flex items-center gap-1.5 rounded-md border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-50"
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        {briefLoading ? "Synthesizing..." : "Generate Brief"}
                      </button>
                    </div>

                    {brief ? (
                      <div className="mt-3 space-y-2.5 text-xs">
                        <div className="flex items-center justify-between rounded bg-[var(--bg-elevated)] px-2.5 py-1.5 text-[11px] text-[var(--text-secondary)]">
                          <span>
                            Provider: <strong className="text-[var(--text-primary)]">{brief.provider}</strong> ({brief.model})
                          </span>
                          <span>{brief.privacy_notice}</span>
                        </div>
                        <p className="font-medium text-[var(--text-primary)]">{brief.headline}</p>
                        <p className="text-[var(--text-secondary)]">{brief.calibration_verdict}</p>
                        <p className="text-[var(--text-secondary)]">{brief.drift_diagnosis}</p>
                        <ul className="list-disc space-y-1 pl-4 text-[var(--text-secondary)]">
                          {brief.recommended_actions.map((act, idx) => (
                            <li key={idx}>{act}</li>
                          ))}
                        </ul>
                      </div>
                    ) : (
                      <div className="mt-4 rounded-md border border-dashed border-[var(--border-subtle)] p-6 text-center text-xs text-[var(--text-muted)]">
                        Click <strong>Generate Brief</strong> to synthesize calibration gains, drift root-cause summary, and operator actions.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {activeTab === "conformal" && (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="text-[var(--text-secondary)]">Display Metric:</span>
                    <button
                      type="button"
                      onClick={() => setTimelineMode("probability")}
                      className={`rounded px-2.5 py-1 ${
                        timelineMode === "probability"
                          ? "bg-sky-500 text-slate-950 font-medium"
                          : "bg-[var(--bg-elevated)] text-[var(--text-secondary)]"
                      }`}
                    >
                      Calibrated Risk Probability
                    </button>
                    <button
                      type="button"
                      onClick={() => setTimelineMode("severity")}
                      className={`rounded px-2.5 py-1 ${
                        timelineMode === "severity"
                          ? "bg-sky-500 text-slate-950 font-medium"
                          : "bg-[var(--bg-elevated)] text-[var(--text-secondary)]"
                      }`}
                    >
                      Quantitative Loss Severity
                    </button>
                  </div>

                  {timelineMode === "probability" && (
                    <div className="flex flex-wrap items-center gap-4">
                      <label className="flex items-center gap-1.5 text-[var(--text-secondary)]">
                        <input
                          type="checkbox"
                          checked={showStaticOverlay}
                          onChange={(e) => setShowStaticOverlay(e.target.checked)}
                        />
                        Overlay Static Z-Score Baseline
                      </label>
                      <label className="flex items-center gap-2 tabular-nums text-[var(--text-secondary)]">
                        Threshold ({(effectiveThreshold * 100).toFixed(0)}%)
                        <input
                          type="range"
                          min={-0.25}
                          max={0.25}
                          step={0.02}
                          value={thresholdOffset}
                          onChange={(e) => setThresholdOffset(Number(e.target.value))}
                        />
                      </label>
                    </div>
                  )}
                </div>

                <ConformalTimelineChart
                  points={activeRun.metrics.timeline_points}
                  operatingThreshold={effectiveThreshold}
                  mode={timelineMode}
                  showStaticBaseline={showStaticOverlay}
                />
              </div>
            )}

            {activeTab === "drift" && (
              <DriftAndQuarantineView
                drift={activeRun.drift}
                quarantine={activeRun.quarantine}
              />
            )}

            {activeTab === "triage" && (
              <TriageWorkbench alerts={activeRun.alerts} onAlertUpdated={handleAlertUpdated} />
            )}
          </>
        )}
      </main>

      <UploadDatasetModal
        open={uploadOpen}
        profile={profile}
        targetAlpha={alpha}
        onClose={() => {
          setUploadOpen(false);
          setUploadError(null);
        }}
        onSubmit={(file, prof) => void handleUploadSubmit(file, prof)}
        busy={executing}
        error={uploadError}
      />
    </div>
  );
}
