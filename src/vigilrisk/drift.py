"""Multivariate covariate drift detection (KS, PSI, Normalized Wasserstein)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import ks_2samp, wasserstein_distance


@dataclass(frozen=True)
class FeatureDriftMetric:
    """Distribution shift statistics comparing reference (Train) vs evaluation window."""

    feature_name: str
    ks_stat: float
    ks_pvalue: float
    psi_score: float
    wasserstein_dist: float
    drift_severity: str
    ref_mean: float
    cur_mean: float


def compute_psi(
    ref: NDArray[np.float64], cur: NDArray[np.float64], n_bins: int = 10
) -> float:
    """Compute Population Stability Index using reference quantile bin edges."""
    if len(ref) < 20 or len(cur) < 20:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(1, len(ref)), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(1, len(cur)), eps, 1.0)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, round(psi, 5))


def evaluate_feature_drift(
    X_ref: NDArray[np.float64],
    X_cur: NDArray[np.float64],
    feature_names: Iterable[str],
) -> list[FeatureDriftMetric]:
    """Evaluate KS test, PSI, and std-normalized Wasserstein distance per feature."""
    results: list[FeatureDriftMetric] = []
    for col_idx, name in enumerate(feature_names):
        ref_col = X_ref[:, col_idx]
        cur_col = X_cur[:, col_idx]
        ref_clean = ref_col[np.isfinite(ref_col)]
        cur_clean = cur_col[np.isfinite(cur_col)]

        if len(ref_clean) < 5 or len(cur_clean) < 5:
            results.append(
                FeatureDriftMetric(
                    feature_name=name,
                    ks_stat=0.0,
                    ks_pvalue=1.0,
                    psi_score=0.0,
                    wasserstein_dist=0.0,
                    drift_severity="none",
                    ref_mean=0.0,
                    cur_mean=0.0,
                )
            )
            continue

        ks_res = ks_2samp(ref_clean, cur_clean)
        psi = compute_psi(ref_clean, cur_clean)
        ref_std = float(np.std(ref_clean))
        w_raw = float(wasserstein_distance(ref_clean, cur_clean))
        w_norm = round(w_raw / max(ref_std, 1e-6), 4)

        if psi >= 0.25 or w_norm >= 0.75:
            severity = "severe"
        elif psi >= 0.10 or (ks_res.pvalue < 0.01 and w_norm >= 0.30):
            severity = "moderate"
        else:
            severity = "none"

        results.append(
            FeatureDriftMetric(
                feature_name=name,
                ks_stat=round(float(ks_res.statistic), 4),
                ks_pvalue=round(float(ks_res.pvalue), 6),
                psi_score=psi,
                wasserstein_dist=w_norm,
                drift_severity=severity,
                ref_mean=round(float(np.mean(ref_clean)), 4),
                cur_mean=round(float(np.mean(cur_clean)), 4),
            )
        )

    results.sort(key=lambda item: item.psi_score, reverse=True)
    return results
