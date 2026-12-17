import { useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Filter, Search, ShieldAlert, Upload } from "lucide-react";
import { submitAlertDisposition } from "../api";
import type {
  BenchmarkRow,
  DatasetProfile,
  DriftSnapshot,
  QuarantineEntry,
  RiskAlert,
} from "../types";

export function BenchmarkTable({ rows }: { rows: BenchmarkRow[] }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]">
          <tr>
            <th className="px-4 py-2.5 font-medium">Model / Strategy</th>
            <th className="px-3 py-2.5 font-medium">Role</th>
            <th className="px-3 py-2.5 text-right font-medium">PR-AUC</th>
            <th className="px-3 py-2.5 text-right font-medium">ROC-AUC</th>
            <th className="px-3 py-2.5 text-right font-medium">Brier ↓</th>
            <th className="px-3 py-2.5 text-right font-medium">ECE ↓</th>
            <th className="px-3 py-2.5 text-right font-medium">Recall@5%FPR</th>
            <th className="px-3 py-2.5 text-right font-medium">Actionable / Raw Alerts</th>
            <th className="px-4 py-2.5 text-right font-medium">Noise Reduction</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">
          {rows.map((row) => {
            const isProposed = row.role.toLowerCase().includes("proposed");
            return (
              <tr
                key={row.name}
                className={
                  isProposed
                    ? "bg-[var(--accent-muted)]/60 font-medium text-[var(--text-primary)]"
                    : "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]/40"
                }
              >
                <td className="px-4 py-2.5 text-[var(--text-primary)]">{row.name}</td>
                <td className="px-3 py-2.5">{row.role}</td>
                <td className="px-3 py-2.5 text-right font-mono">{row.pr_auc.toFixed(4)}</td>
                <td className="px-3 py-2.5 text-right font-mono">{row.roc_auc.toFixed(4)}</td>
                <td className="px-3 py-2.5 text-right font-mono">{row.brier_score.toFixed(4)}</td>
                <td className="px-3 py-2.5 text-right font-mono">{row.ece_score.toFixed(4)}</td>
                <td className="px-3 py-2.5 text-right font-mono">
                  {(row.recall_at_5pct_fpr * 100).toFixed(1)}%
                </td>
                <td className="px-3 py-2.5 text-right font-mono">
                  {row.actionable_alert_count} / {row.raw_alert_count}
                </td>
                <td className="px-4 py-2.5 text-right font-mono text-emerald-400">
                  {row.noise_reduction_pct.toFixed(1)}%
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function DriftAndQuarantineView({
  drift,
  quarantine,
}: {
  drift: DriftSnapshot[];
  quarantine: QuarantineEntry[];
}) {
  const maxPsi = Math.max(0.35, ...drift.map((d) => d.psi_score));

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        <div className="mb-3">
          <h3 className="text-sm font-medium text-[var(--text-primary)]">
            Covariate Drift Matrix (Train Reference vs. Evaluation)
          </h3>
          <p className="text-xs text-[var(--text-secondary)]">
            PSI ≥ 0.25 or normalized Wasserstein ≥ 0.75 triggers severe shift context
          </p>
        </div>
        <div className="space-y-2.5 max-h-[380px] overflow-y-auto pr-1">
          {drift.map((d) => {
            const widthPct = Math.min(100, (d.psi_score / maxPsi) * 100);
            const badgeCls =
              d.drift_severity === "severe"
                ? "border-rose-500/40 bg-rose-500/10 text-rose-400"
                : d.drift_severity === "moderate"
                  ? "border-amber-500/40 bg-amber-500/10 text-amber-400"
                  : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)]";
            const barColor =
              d.drift_severity === "severe"
                ? "bg-rose-400"
                : d.drift_severity === "moderate"
                  ? "bg-amber-400"
                  : "bg-sky-400";

            return (
              <div
                key={d.feature_name}
                className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-2.5 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[var(--text-primary)]">{d.feature_name}</span>
                  <span className={`rounded border px-1.5 py-0.5 text-[10px] uppercase ${badgeCls}`}>
                    {d.drift_severity}
                  </span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-canvas)]">
                  <div className={`h-full ${barColor}`} style={{ width: `${widthPct}%` }} />
                </div>
                <div className="mt-1.5 flex flex-wrap justify-between gap-2 text-[11px] text-[var(--text-secondary)] tabular-nums">
                  <span>
                    PSI {d.psi_score.toFixed(3)} • KS {d.ks_stat.toFixed(3)} • W {d.wasserstein_dist.toFixed(2)}
                  </span>
                  <span>
                    Mean {d.ref_mean.toFixed(2)} → {d.cur_mean.toFixed(2)}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-medium text-[var(--text-primary)]">
              Schema Quarantine Dead-Letter Ledger
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">
              Malformed rows isolated prior to SQL windowing with PII automatically redacted
            </p>
          </div>
          <span className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-xs tabular-nums">
            {quarantine.length} record(s)
          </span>
        </div>

        {quarantine.length === 0 ? (
          <div className="flex h-48 flex-col items-center justify-center rounded-md border border-dashed border-[var(--border-subtle)] text-xs text-[var(--text-muted)]">
            <CheckCircle2 className="mb-2 h-5 w-5 text-emerald-400" />
            All ingested records passed strict schema contracts.
          </div>
        ) : (
          <div className="space-y-2 max-h-[380px] overflow-y-auto pr-1">
            {quarantine.map((q) => (
              <div
                key={q.quarantine_id}
                className="rounded-md border border-rose-500/25 bg-[var(--bg-elevated)]/70 p-2.5 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-medium text-rose-400">
                    Row #{q.row_index} • {q.violation_type}
                  </span>
                  <span className="font-mono text-[11px] text-[var(--text-muted)]">
                    col: {q.column_name}
                  </span>
                </div>
                <p className="mt-1 text-[var(--text-secondary)]">{q.detail}</p>
                <pre className="mt-1.5 whitespace-pre-wrap break-all rounded bg-[var(--bg-canvas)] p-2 font-mono text-[11px] text-[var(--text-muted)]">
                  {q.raw_snippet_redacted}
                </pre>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function TriageWorkbench({
  alerts,
  onAlertUpdated,
}: {
  alerts: RiskAlert[];
  onAlertUpdated: (alertId: string, newStatus: RiskAlert["status"], empiricalPrecision: number | null) => void;
}) {
  const [filterStatus, setFilterStatus] = useState<string>("actionable");
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(alerts[0]?.alert_id ?? null);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [feedbackMsg, setFeedbackMsg] = useState<string | null>(null);

  const filtered = useMemo(() => {
    return alerts.filter((a) => {
      if (filterStatus === "actionable" && a.suppressed_by_policy) return false;
      if (filterStatus === "suppressed" && !a.suppressed_by_policy) return false;
      if (
        filterStatus !== "all" &&
        filterStatus !== "actionable" &&
        filterStatus !== "suppressed" &&
        a.status !== filterStatus
      ) {
        return false;
      }
      if (!searchTerm.trim()) return true;
      const q = searchTerm.toLowerCase();
      return (
        a.entity_hash.toLowerCase().includes(q) ||
        a.alert_id.toLowerCase().includes(q) ||
        a.top_contributors.some((c) => c.feature.toLowerCase().includes(q))
      );
    });
  }, [alerts, filterStatus, searchTerm]);

  const selected = filtered.find((a) => a.alert_id === selectedId) ?? filtered[0] ?? null;

  async function handleDisposition(label: "confirmed_anomaly" | "false_positive" | "benign_drift") {
    if (!selected) return;
    setSaving(true);
    setFeedbackMsg(null);
    try {
      const res = await submitAlertDisposition(selected.alert_id, label, note);
      onAlertUpdated(selected.alert_id, label, res.empirical_precision);
      setNote("");
      setFeedbackMsg(
        `Saved disposition (${label}). Empirical reviewed precision: ${
          res.empirical_precision !== null ? `${(res.empirical_precision * 100).toFixed(1)}%` : "N/A"
        }`
      );
    } catch (err) {
      setFeedbackMsg(err instanceof Error ? err.message : "Failed to save disposition");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className="lg:col-span-7 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="relative flex-1 min-w-[200px]">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Search entity hash or contributing feature..."
              aria-label="Search risk alerts"
              className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-1.5 pl-8 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none"
            />
          </div>
          <div className="flex items-center gap-1.5">
            <Filter className="h-3.5 w-3.5 text-[var(--text-muted)]" />
            <select
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
              aria-label="Filter alert queue"
              className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
            >
              <option value="actionable">Actionable Queue</option>
              <option value="all">All Candidate Events</option>
              <option value="suppressed">Suppressed Noise</option>
              <option value="confirmed_anomaly">Confirmed Anomalies</option>
              <option value="false_positive">False Positives</option>
              <option value="benign_drift">Benign Drift</option>
            </select>
          </div>
        </div>

        <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1">
          {filtered.length === 0 ? (
            <div className="py-12 text-center text-xs text-[var(--text-muted)]">
              No events match the active filter.
            </div>
          ) : (
            filtered.map((a) => {
              const isSelected = selected?.alert_id === a.alert_id;
              return (
                <button
                  key={a.alert_id}
                  type="button"
                  onClick={() => {
                    setSelectedId(a.alert_id);
                    setFeedbackMsg(null);
                  }}
                  className={`w-full rounded-md border p-2.5 text-left text-xs transition-colors ${
                    isSelected
                      ? "border-[var(--accent)] bg-[var(--accent-muted)]"
                      : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 tabular-nums">
                    <span className="font-mono font-medium text-[var(--text-primary)]">
                      Step {a.event_step} • {a.entity_hash}
                    </span>
                    <div className="flex items-center gap-2">
                      {a.suppressed_by_policy && (
                        <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-400">
                          SUPPRESSED
                        </span>
                      )}
                      <span className="rounded bg-[var(--bg-canvas)] px-1.5 py-0.5 font-mono text-[11px] text-sky-400">
                        p={(a.calibrated_prob * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                    <span>
                      Top driver: <code className="font-mono">{a.top_contributors[0]?.feature ?? "N/A"}</code>
                    </span>
                    <span className="capitalize">{a.status.replace("_", " ")}</span>
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>

      <div className="lg:col-span-5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
        {!selected ? (
          <div className="flex h-full items-center justify-center text-xs text-[var(--text-muted)]">
            Select an event from the queue to inspect attribution and record analyst feedback.
          </div>
        ) : (
          <div className="space-y-4">
            <div>
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-medium text-[var(--text-primary)]">
                  Incident Attribution & Feedback
                </h3>
                <span className="font-mono text-[11px] text-[var(--text-muted)]">
                  {selected.alert_id}
                </span>
              </div>
              <p className="mt-1 text-xs text-[var(--text-secondary)] tabular-nums">
                {selected.event_timestamp} • Entity {selected.entity_hash}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs tabular-nums">
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
                <div className="text-[11px] text-[var(--text-muted)]">Calibrated Risk Prob</div>
                <div className="mt-0.5 font-mono text-base font-semibold text-sky-400">
                  {(selected.calibrated_prob * 100).toFixed(2)}%
                </div>
              </div>
              <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-2.5">
                <div className="text-[11px] text-[var(--text-muted)]">Conformal Loss Interval</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[var(--text-primary)]">
                  [{selected.risk_lower.toFixed(1)}, {selected.risk_upper.toFixed(1)}]
                </div>
              </div>
            </div>

            {selected.suppressed_by_policy && (
              <div className="flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-300">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <div>
                  <div className="font-medium">Policy Suppressed: {selected.suppressed_reason}</div>
                  <div className="text-[11px] opacity-90">
                    Filtered automatically by persistence / cooldown deduplication.
                  </div>
                </div>
              </div>
            )}

            <div>
              <h4 className="mb-2 text-xs font-medium text-[var(--text-primary)]">
                Top Feature Attribution Drivers
              </h4>
              <div className="space-y-2">
                {selected.top_contributors.map((c) => (
                  <div
                    key={c.feature}
                    className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-2 text-xs tabular-nums"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[var(--text-primary)]">{c.feature}</span>
                      <div className="flex items-center gap-1.5">
                        {c.is_drifted && (
                          <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-400">
                            DRIFTED
                          </span>
                        )}
                        <span className="font-mono text-[var(--text-secondary)]">
                          z={c.z_deviation.toFixed(2)}
                        </span>
                      </div>
                    </div>
                    <div className="mt-1 text-[11px] text-[var(--text-muted)]">
                      Observed {c.value.toFixed(3)} vs. Train Median {c.ref_median.toFixed(3)} (impact {c.impact_score.toFixed(3)})
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="border-t border-[var(--border-subtle)] pt-3">
              <label className="block text-xs font-medium text-[var(--text-primary)]" htmlFor="disp-note">
                Closed-Loop Analyst Disposition (SQLite Persisted)
              </label>
              <input
                id="disp-note"
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Optional root-cause note (PII auto-redacted)..."
                className="mt-1.5 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
              />
              <div className="mt-2.5 grid grid-cols-3 gap-2">
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => handleDisposition("confirmed_anomaly")}
                  className="rounded-md border border-rose-500/40 bg-rose-500/15 px-2 py-1.5 text-[11px] font-medium text-rose-300 hover:bg-rose-500/25 disabled:opacity-50"
                >
                  Confirmed Fault
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => handleDisposition("false_positive")}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-2 py-1.5 text-[11px] font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50"
                >
                  False Positive
                </button>
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => handleDisposition("benign_drift")}
                  className="rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-1.5 text-[11px] font-medium text-amber-300 hover:bg-amber-500/25 disabled:opacity-50"
                >
                  Benign Drift
                </button>
              </div>
              {feedbackMsg && (
                <p className="mt-2 flex items-center gap-1.5 text-[11px] text-emerald-400">
                  <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                  {feedbackMsg}
                </p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export function UploadDatasetModal({
  open,
  profile,
  targetAlpha,
  onClose,
  onSubmit,
  busy,
  error,
}: {
  open: boolean;
  profile: DatasetProfile;
  targetAlpha: number;
  onClose: () => void;
  onSubmit: (file: File, profile: DatasetProfile) => void;
  busy: boolean;
  error: string | null;
}) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadProfile, setUploadProfile] = useState<DatasetProfile>(profile);

  if (!open) return null;

  function downloadSampleCsv() {
    const header =
      uploadProfile === "ops_telemetry"
        ? "entity_id,event_timestamp,cpu_util,mem_pressure,io_wait_ms,net_drop_rate,p99_latency_ms,queue_depth,error_rate,is_anomaly,severity_loss"
        : "entity_id,event_timestamp,income_k,loan_amount_k,interest_rate,dti_ratio,revolving_util,delinquency_24m,ead_amount,is_anomaly,severity_loss";
    const rows = [header];
    const base = new Date("2026-03-01T00:00:00Z").getTime();
    for (let i = 0; i < 160; i++) {
      const ts = new Date(base + i * 300_000).toISOString();
      const anom = i % 37 === 12 || i % 37 === 13 ? 1 : 0;
      if (uploadProfile === "ops_telemetry") {
        const cpu = i === 18 ? -42.0 : anom ? 86.4 : 38.2 + (i % 7);
        const lat = i === 55 ? "BAD_STRING" : anom ? 295.0 : 41.5 + (i % 5);
        rows.push(`srv-upload-${i % 3},${ts},${cpu},46.0,15.2,0.002,${lat},${anom ? 110 : 16},${anom ? 0.09 : 0.003},${anom},${anom ? 420 : 12}`);
      } else {
        const dti = i === 18 ? -12 : anom ? 48.0 : 19.5 + (i % 6);
        const rate = i === 55 ? "BAD_RATE" : anom ? 24.5 : 10.2;
        rows.push(`cohort-up-${i % 3},${ts},72.0,22.0,${rate},${dti},${anom ? 88 : 34},${anom ? 2 : 0},18500,${anom},${anom ? 8900 : 18}`);
      }
    }
    const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `vigilrisk-${uploadProfile}-sample.csv`;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Ingest custom dataset"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
    >
      <div className="w-full max-w-md rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 shadow-2xl">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-[var(--text-primary)]">
            Ingest Custom CSV / JSONL Batch
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)]"
          >
            Close
          </button>
        </div>
        <p className="mt-1.5 text-xs text-[var(--text-secondary)]">
          Files pass through the Schema Quarantine Gate (min 120 valid rows; α={targetAlpha}). Malformed rows are quarantined without crashing SQL collation.
        </p>

        <div className="mt-4 space-y-3 text-xs">
          <div>
            <label className="block font-medium text-[var(--text-primary)]" htmlFor="up-prof">
              Schema Contract Profile
            </label>
            <select
              id="up-prof"
              value={uploadProfile}
              onChange={(e) => setUploadProfile(e.target.value as DatasetProfile)}
              className="mt-1 w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-[var(--text-primary)]"
            >
              <option value="ops_telemetry">ops_telemetry (Server / API Metrics)</option>
              <option value="credit_risk">credit_risk (PD × LGD × EAD)</option>
            </select>
          </div>

          <div className="rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-elevated)]/60 p-4 text-center">
            <Upload className="mx-auto mb-2 h-5 w-5 text-sky-400" />
            <input
              type="file"
              accept=".csv,.jsonl,.ndjson,.json"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              className="block w-full text-xs text-[var(--text-secondary)] file:mr-3 file:rounded file:border-0 file:bg-sky-500/20 file:px-2.5 file:py-1 file:text-xs file:text-sky-300"
            />
            <button
              type="button"
              onClick={downloadSampleCsv}
              className="mt-2.5 text-[11px] text-sky-400 underline hover:text-sky-300"
            >
              Download sample CSV (includes 2 schema violations to test quarantine)
            </button>
          </div>

          {error && <p className="text-xs text-rose-400">{error}</p>}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-md border border-[var(--border-subtle)] px-3 py-1.5 text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={!selectedFile || busy}
              onClick={() => selectedFile && onSubmit(selectedFile, uploadProfile)}
              className="rounded-md bg-sky-500 px-3 py-1.5 text-xs font-medium text-slate-950 hover:bg-sky-400 disabled:opacity-50"
            >
              {busy ? "Ingesting & Scoring..." : "Ingest & Benchmark"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
