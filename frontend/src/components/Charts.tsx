import { useMemo, useState } from "react";
import type { CalibrationPoint, PrPoint, TimelinePoint } from "../types";

function buildPolylinePath(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return "";
  return points.map((p, idx) => `${idx === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
}

export function PrecisionRecallChart({
  curves,
}: {
  curves: {
    static_z: PrPoint[];
    isolation_forest: PrPoint[];
    vigilrisk: PrPoint[];
  };
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 440;
  const h = 244;
  const pad = { top: 14, right: 16, bottom: 42, left: 42 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const toCoords = (pts: PrPoint[]) =>
    pts.map((p) => ({
      x: pad.left + p.recall * plotW,
      y: pad.top + (1 - p.precision) * plotH,
      raw: p,
    }));

  const vigilCoords = useMemo(() => toCoords(curves.vigilrisk), [curves.vigilrisk]);
  const ifCoords = useMemo(() => toCoords(curves.isolation_forest), [curves.isolation_forest]);
  const zCoords = useMemo(() => toCoords(curves.static_z), [curves.static_z]);

  const activePoint =
    hoverIdx !== null && vigilCoords[hoverIdx] ? vigilCoords[hoverIdx] : null;

  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-medium text-[var(--text-primary)]">
            Precision–Recall Curve (Out-of-Time Evaluation)
          </h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Evaluates rare-event precision under class imbalance and post-drift regimes
          </p>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-[var(--text-secondary)]">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" /> VigilRisk
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> IsolationForest
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-slate-500" /> Static Z
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label="Precision Recall curve comparing VigilRisk against baselines"
        className="w-full overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * w;
          let best = 0;
          let bestDist = Infinity;
          vigilCoords.forEach((pt, i) => {
            const d = Math.abs(pt.x - relX);
            if (d < bestDist) {
              bestDist = d;
              best = i;
            }
          });
          setHoverIdx(best);
        }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = pad.top + (1 - tick) * plotH;
          const x = pad.left + tick * plotW;
          return (
            <g key={tick}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={y}
                y2={y}
                stroke="var(--border-subtle)"
                strokeDasharray="2 3"
              />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-[var(--text-muted)] text-[10px] tabular-nums"
              >
                {tick.toFixed(2)}
              </text>
              <text
                x={x}
                y={h - 20}
                textAnchor="middle"
                className="fill-[var(--text-muted)] text-[10px] tabular-nums"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        <path
          d={buildPolylinePath(zCoords)}
          fill="none"
          stroke="#64748b"
          strokeWidth={1.6}
          strokeDasharray="4 3"
        />
        <path d={buildPolylinePath(ifCoords)} fill="none" stroke="#fbbf24" strokeWidth={1.8} />
        <path d={buildPolylinePath(vigilCoords)} fill="none" stroke="#38bdf8" strokeWidth={2.4} />

        {activePoint && (
          <g>
            <line
              x1={activePoint.x}
              x2={activePoint.x}
              y1={pad.top}
              y2={h - pad.bottom}
              stroke="var(--border-strong)"
              strokeDasharray="2 2"
            />
            <circle cx={activePoint.x} cy={activePoint.y} r={4} fill="#38bdf8" />
          </g>
        )}

        <text
          x={pad.left + plotW / 2}
          y={h - 3}
          textAnchor="middle"
          className="fill-[var(--text-muted)] text-[10px]"
        >
          Recall
        </text>
      </svg>

      <div className="mt-2 h-4 text-[11px] text-[var(--text-secondary)] tabular-nums">
        {activePoint
          ? `VigilRisk @ Recall ${(activePoint.raw.recall * 100).toFixed(1)}% → Precision ${(activePoint.raw.precision * 100).toFixed(1)}%`
          : "Hover chart to inspect VigilRisk recall/precision operating points"}
      </div>
    </div>
  );
}

export function CalibrationReliabilityChart({
  curves,
}: {
  curves: {
    isolation_forest: CalibrationPoint[];
    uncalibrated_tree: CalibrationPoint[];
    vigilrisk: CalibrationPoint[];
  };
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 440;
  const h = 244;
  const pad = { top: 14, right: 16, bottom: 42, left: 42 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const toCoords = (pts: CalibrationPoint[]) =>
    pts.map((p) => ({
      x: pad.left + p.mean_pred * plotW,
      y: pad.top + (1 - p.frac_pos) * plotH,
      raw: p,
    }));

  const vigilCoords = useMemo(() => toCoords(curves.vigilrisk), [curves.vigilrisk]);
  const uncalCoords = useMemo(() => toCoords(curves.uncalibrated_tree), [curves.uncalibrated_tree]);
  const ifCoords = useMemo(() => toCoords(curves.isolation_forest), [curves.isolation_forest]);

  const activePoint = hoverIdx !== null && vigilCoords[hoverIdx] ? vigilCoords[hoverIdx] : null;

  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-medium text-[var(--text-primary)]">
            Calibration Reliability Diagram
          </h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Closer to the diagonal y = x means predicted probabilities reflect true empirical risk
          </p>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-[var(--text-secondary)]">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> VigilRisk
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-violet-400" /> Uncal. Tree
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> IsolationForest
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label="Calibration reliability curve"
        className="w-full overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * w;
          let best = 0;
          let bestDist = Infinity;
          vigilCoords.forEach((pt, i) => {
            const d = Math.abs(pt.x - relX);
            if (d < bestDist) {
              bestDist = d;
              best = i;
            }
          });
          setHoverIdx(best);
        }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = pad.top + (1 - tick) * plotH;
          const x = pad.left + tick * plotW;
          return (
            <g key={tick}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={y}
                y2={y}
                stroke="var(--border-subtle)"
                strokeDasharray="2 3"
              />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-[var(--text-muted)] text-[10px] tabular-nums"
              >
                {tick.toFixed(2)}
              </text>
              <text
                x={x}
                y={h - 20}
                textAnchor="middle"
                className="fill-[var(--text-muted)] text-[10px] tabular-nums"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Perfect calibration diagonal */}
        <line
          x1={pad.left}
          y1={pad.top + plotH}
          x2={pad.left + plotW}
          y2={pad.top}
          stroke="var(--border-strong)"
          strokeDasharray="4 4"
        />

        <path d={buildPolylinePath(ifCoords)} fill="none" stroke="#fbbf24" strokeWidth={1.6} />
        <path d={buildPolylinePath(uncalCoords)} fill="none" stroke="#a78bfa" strokeWidth={1.8} />
        <path d={buildPolylinePath(vigilCoords)} fill="none" stroke="#34d399" strokeWidth={2.4} />

        {vigilCoords.map((p, idx) => (
          <circle key={idx} cx={p.x} cy={p.y} r={hoverIdx === idx ? 4.5 : 2.8} fill="#34d399" />
        ))}

        <text
          x={pad.left + plotW / 2}
          y={h - 3}
          textAnchor="middle"
          className="fill-[var(--text-muted)] text-[10px]"
        >
          Mean Predicted Probability
        </text>
      </svg>

      <div className="mt-2 h-4 text-[11px] text-[var(--text-secondary)] tabular-nums">
        {activePoint
          ? `Bin Pred ${(activePoint.raw.mean_pred * 100).toFixed(1)}% vs Observed Rate ${(activePoint.raw.frac_pos * 100).toFixed(1)}%`
          : "Hover quantile bins to verify calibration alignment"}
      </div>
    </div>
  );
}

export function ConformalTimelineChart({
  points,
  operatingThreshold,
  mode,
  showStaticBaseline,
}: {
  points: TimelinePoint[];
  operatingThreshold: number;
  mode: "probability" | "severity";
  showStaticBaseline: boolean;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 920;
  const h = 270;
  const pad = { top: 18, right: 20, bottom: 32, left: 52 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const yMax = useMemo(() => {
    if (mode === "probability") return 1.0;
    const peak = Math.max(
      10,
      ...points.map((p) => Math.max(p.severity_upper, p.severity_actual))
    );
    return peak * 1.08;
  }, [points, mode]);

  const coords = useMemo(() => {
    const denom = Math.max(1, points.length - 1);
    return points.map((pt, i) => {
      const x = pad.left + (i / denom) * plotW;
      const val = mode === "probability" ? pt.calibrated_prob : pt.severity_pred;
      const lo = mode === "probability" ? pt.prob_lower : pt.severity_lower;
      const hi = mode === "probability" ? pt.prob_upper : pt.severity_upper;
      const base = pt.static_z_prob;
      return {
        x,
        y: pad.top + (1 - Math.min(val, yMax) / yMax) * plotH,
        yLo: pad.top + (1 - Math.min(lo, yMax) / yMax) * plotH,
        yHi: pad.top + (1 - Math.min(hi, yMax) / yMax) * plotH,
        yActual: pad.top + (1 - Math.min(pt.severity_actual, yMax) / yMax) * plotH,
        yBase: pad.top + (1 - Math.min(base, 1) / 1) * plotH,
        raw: pt,
      };
    });
  }, [points, mode, yMax]);

  const bandPolygon = useMemo(() => {
    if (coords.length === 0) return "";
    const topPts = coords.map((c) => `${c.x.toFixed(1)},${c.yHi.toFixed(1)}`).join(" ");
    const botPts = [...coords]
      .reverse()
      .map((c) => `${c.x.toFixed(1)},${c.yLo.toFixed(1)}`)
      .join(" ");
    return `${topPts} ${botPts}`;
  }, [coords]);

  const active = hoverIdx !== null && coords[hoverIdx] ? coords[hoverIdx] : null;
  const threshY = pad.top + (1 - operatingThreshold) * plotH;

  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label="Conformal prediction interval and operational risk timeline"
        className="w-full overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          if (coords.length === 0) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * w;
          const frac = Math.min(1, Math.max(0, (relX - pad.left) / plotW));
          setHoverIdx(Math.round(frac * (coords.length - 1)));
        }}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = pad.top + (1 - frac) * plotH;
          const label = mode === "probability" ? `${(frac * 100).toFixed(0)}%` : `${Math.round(frac * yMax)}`;
          return (
            <g key={frac}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={y}
                y2={y}
                stroke="var(--border-subtle)"
                strokeDasharray="2 3"
              />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-[var(--text-muted)] text-[10px] tabular-nums"
              >
                {label}
              </text>
            </g>
          );
        })}

        {/* True Fault Highlight Columns */}
        {coords.map((c, idx) =>
          c.raw.actual_label === 1 ? (
            <rect
              key={`fault-${idx}`}
              x={c.x - 2.5}
              y={pad.top}
              width={5}
              height={plotH}
              fill="rgba(248, 113, 113, 0.14)"
            />
          ) : null
        )}

        {/* Conformal Prediction Interval Band */}
        {bandPolygon && (
          <polygon points={bandPolygon} fill="rgba(56, 189, 248, 0.16)" stroke="none" />
        )}

        {/* Optional Static Z Baseline */}
        {mode === "probability" && showStaticBaseline && (
          <path
            d={buildPolylinePath(coords.map((c) => ({ x: c.x, y: c.yBase })))}
            fill="none"
            stroke="#94a3b8"
            strokeWidth={1.3}
            strokeDasharray="3 3"
          />
        )}

        {/* Operating Threshold Line */}
        {mode === "probability" && (
          <line
            x1={pad.left}
            x2={w - pad.right}
            y1={threshY}
            y2={threshY}
            stroke="#fbbf24"
            strokeWidth={1.2}
            strokeDasharray="5 3"
          />
        )}

        {/* Main VigilRisk Trajectory */}
        <path
          d={buildPolylinePath(coords.map((c) => ({ x: c.x, y: c.y })))}
          fill="none"
          stroke="#38bdf8"
          strokeWidth={2.2}
        />

        {/* Actual Severity dots in severity mode */}
        {mode === "severity" &&
          coords.map((c, idx) => (
            <circle key={`act-${idx}`} cx={c.x} cy={c.yActual} r={1.8} fill="#f87171" opacity={0.7} />
          ))}

        {/* Emitted vs Suppressed markers */}
        {coords.map((c, idx) => {
          if (c.raw.alert_emitted) {
            return <circle key={`em-${idx}`} cx={c.x} cy={c.y} r={3.5} fill="#f87171" />;
          }
          if (c.raw.suppressed) {
            return <circle key={`sup-${idx}`} cx={c.x} cy={c.y} r={3.0} fill="#fbbf24" />;
          }
          return null;
        })}

        {active && (
          <g>
            <line
              x1={active.x}
              x2={active.x}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="var(--border-strong)"
            />
            <circle cx={active.x} cy={active.y} r={4.5} fill="#38bdf8" />
          </g>
        )}
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-secondary)] tabular-nums">
        {active ? (
          <span>
            Step <strong>{active.raw.step}</strong> ({active.raw.entity_hash}) •{" "}
            {mode === "probability"
              ? `Calibrated Prob ${(active.raw.calibrated_prob * 100).toFixed(1)}% [${(active.raw.prob_lower * 100).toFixed(1)}%, ${(active.raw.prob_upper * 100).toFixed(1)}%]`
              : `Pred Loss ${active.raw.severity_pred.toFixed(1)} [${active.raw.severity_lower.toFixed(1)}, ${active.raw.severity_upper.toFixed(1)}] • Actual ${active.raw.severity_actual.toFixed(1)}`}{" "}
            • Ground Truth: {active.raw.actual_label === 1 ? "Incident" : "Nominal"}
          </span>
        ) : (
          <span>Hover across chronological evaluation window to inspect conformal intervals</span>
        )}

        <div className="flex items-center gap-3 text-[11px]">
          <span className="flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-sky-400/30 border border-sky-400" /> Conformal Band
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-rose-400" /> Actionable Alert
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> Suppressed Jitter
          </span>
        </div>
      </div>
    </div>
  );
}
