import type {
  DatasetProfile,
  DispositionResponse,
  RiskBrief,
  RunDetail,
  RunSummaryItem,
  ScenarioName,
} from "./types";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-json errors
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchRuns(): Promise<RunSummaryItem[]> {
  const data = await parseJson<{ runs: RunSummaryItem[] }>(await fetch("/api/runs"));
  return data.runs;
}

export async function fetchRunDetail(runId: string): Promise<RunDetail> {
  return parseJson<RunDetail>(await fetch(`/api/runs/${encodeURIComponent(runId)}`));
}

export async function executeRun(params: {
  profile: DatasetProfile;
  scenario: ScenarioName;
  n_rows: number;
  target_alpha: number;
  seed: number;
}): Promise<RunDetail> {
  const res = await fetch("/api/runs/execute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJson<RunDetail>(res);
}

export async function uploadDatasetRun(
  file: File,
  profile: DatasetProfile,
  targetAlpha: number
): Promise<RunDetail> {
  const form = new FormData();
  form.append("file", file);
  form.append("profile", profile);
  form.append("target_alpha", String(targetAlpha));
  const res = await fetch("/api/runs/upload", { method: "POST", body: form });
  return parseJson<RunDetail>(res);
}

export async function fetchRiskBrief(runId: string): Promise<RiskBrief> {
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/brief`, {
    method: "POST",
  });
  return parseJson<RiskBrief>(res);
}

export async function submitAlertDisposition(
  alertId: string,
  dispositionLabel: "confirmed_anomaly" | "false_positive" | "benign_drift",
  note: string
): Promise<DispositionResponse> {
  const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/disposition`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ disposition_label: dispositionLabel, note }),
  });
  return parseJson<DispositionResponse>(res);
}
