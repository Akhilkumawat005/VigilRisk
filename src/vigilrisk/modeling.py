"""Leakage-free modeling, calibration, split conformal bounds, and baseline benchmarks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    VotingClassifier,
)
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from vigilrisk.drift import FeatureDriftMetric, evaluate_feature_drift


@dataclass(frozen=True)
class ModelBenchmarkRow:
    """Head-to-head quantitative metrics for one model on identical chronological slices."""

    name: str
    role: str
    pr_auc: float
    roc_auc: float
    brier_score: float
    ece_score: float
    recall_at_5pct_fpr: float
    fpr_at_80pct_recall: float
    raw_alert_count: int
    actionable_alert_count: int
    noise_reduction_pct: float


@dataclass(frozen=True)
class PipelineExecutionOutput:
    """Complete modeling, calibration, conformal, drift, and alert triage output."""

    train_rows: int
    calib_rows: int
    test_rows: int
    model_elapsed_ms: float
    target_alpha: float
    conformal_coverage_prob: float
    conformal_coverage_severity: float
    conformal_severity_halfwidth: float
    conformal_prob_halfwidth: float
    leaked_kfold_pr_auc: float
    temporal_cv_pr_auc: float
    leakage_inflation_delta: float
    benchmarks: list[ModelBenchmarkRow]
    pr_curves: dict[str, list[dict[str, float]]]
    calibration_curves: dict[str, list[dict[str, float]]]
    drift_metrics: list[FeatureDriftMetric]
    timeline_points: list[dict[str, Any]]
    alert_rows: list[dict[str, Any]]
    summary: dict[str, Any]


def expected_calibration_error(
    y_true: NDArray[np.int64], y_prob: NDArray[np.float64], n_bins: int = 10
) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (count / n) * abs(acc - conf)
    return round(float(ece), 5)


def _safe_roc_auc(y_true: NDArray[np.int64], y_score: NDArray[np.float64]) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return round(float(roc_auc_score(y_true, y_score)), 4)


def _safe_pr_auc(y_true: NDArray[np.int64], y_score: NDArray[np.float64]) -> float:
    if len(np.unique(y_true)) < 2:
        return round(float(np.mean(y_true)), 4)
    return round(float(average_precision_score(y_true, y_score)), 4)


def _recall_at_fpr_cap(
    y_true: NDArray[np.int64], y_score: NDArray[np.float64], max_fpr: float = 0.05
) -> float:
    neg = y_true == 0
    if int(np.sum(neg)) == 0 or int(np.sum(y_true == 1)) == 0:
        return 0.0
    thresh = float(np.quantile(y_score[neg], 1.0 - max_fpr))
    preds = y_score >= thresh
    tp = int(np.sum(preds & (y_true == 1)))
    return round(tp / max(1, int(np.sum(y_true == 1))), 4)


def _fpr_at_recall_target(
    y_true: NDArray[np.int64], y_score: NDArray[np.float64], min_recall: float = 0.80
) -> float:
    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.0
    thresh = float(np.quantile(pos_scores, 1.0 - min_recall))
    fp = int(np.sum(neg_scores >= thresh))
    return round(fp / len(neg_scores), 4)


def _downsample_pr_curve(
    y_true: NDArray[np.int64], y_score: NDArray[np.float64], max_points: int = 40
) -> list[dict[str, float]]:
    if len(np.unique(y_true)) < 2:
        return [
            {"recall": 0.0, "precision": 1.0},
            {"recall": 1.0, "precision": float(np.mean(y_true))},
        ]
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    idx = np.linspace(0, len(recall) - 1, min(max_points, len(recall)), dtype=int)
    return [
        {"recall": round(float(recall[i]), 4), "precision": round(float(precision[i]), 4)}
        for i in idx
    ]


def _calibration_points(
    y_true: NDArray[np.int64], y_prob: NDArray[np.float64], n_bins: int = 8
) -> list[dict[str, float]]:
    clipped = np.clip(y_prob, 0.0, 1.0)
    if len(np.unique(y_true)) < 2:
        return []
    prob_true, prob_pred = calibration_curve(y_true, clipped, n_bins=n_bins, strategy="quantile")
    return [
        {"mean_pred": round(float(p), 4), "frac_pos": round(float(t), 4)}
        for t, p in zip(prob_true, prob_pred, strict=False)
    ]


def _split_conformal_quantile(
    residuals: NDArray[np.float64],
    alpha: float,
    weights: NDArray[np.float64] | None = None,
) -> float:
    n = len(residuals)
    if n == 0:
        return 0.0
    if weights is None:
        level = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / n))
        return float(np.quantile(residuals, level, method="higher"))

    # Weighted split conformal quantile (recency-adaptive under covariate drift)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return _split_conformal_quantile(residuals, alpha, weights=None)
    w_norm = w / (w_sum + float(np.max(w)))
    order = np.argsort(residuals)
    sorted_res = residuals[order]
    cum_w = np.cumsum(w_norm[order])
    target = 1.0 - alpha
    idx = int(np.searchsorted(cum_w, target, side="left"))
    if idx >= len(sorted_res):
        return float(sorted_res[-1])
    return float(sorted_res[idx])


def _apply_persistence_and_cooldown(
    flags: NDArray[np.bool_],
    entities: list[str],
    cooldown_steps: int = 2,
) -> tuple[NDArray[np.bool_], list[str | None]]:
    """Suppress isolated 1-step jitter spikes and coalesce contiguous bursts per entity."""
    n = len(flags)
    suppressed = np.zeros(n, dtype=bool)
    reasons: list[str | None] = [None] * n

    entity_indices: dict[str, list[int]] = {}
    for idx, ent in enumerate(entities):
        entity_indices.setdefault(ent, []).append(idx)

    for indices in entity_indices.values():
        last_emitted_pos = -999
        for pos, row_idx in enumerate(indices):
            if not flags[row_idx]:
                continue
            prev_flag = bool(flags[indices[pos - 1]]) if pos > 0 else False
            next_flag = bool(flags[indices[pos + 1]]) if pos + 1 < len(indices) else False
            if not prev_flag and not next_flag:
                suppressed[row_idx] = True
                reasons[row_idx] = "TRANSIENT_SINGLE_STEP_BLIP"
                continue
            if pos - last_emitted_pos <= cooldown_steps:
                suppressed[row_idx] = True
                reasons[row_idx] = "COOLDOWN_BURST_COALESCED"
                continue
            last_emitted_pos = pos

    return suppressed, reasons


def run_risk_modeling_pipeline(
    features_df: pl.DataFrame,
    feature_columns: tuple[str, ...],
    run_id: str,
    target_alpha: float = 0.10,
    seed: int = 42,
    profile: str = "ops_telemetry",
) -> PipelineExecutionOutput:
    """Train, calibrate, conformalize (CQR), audit leakage, and benchmark risk models."""
    t0 = time.perf_counter()
    n_total = features_df.height
    if n_total < 120:
        raise ValueError(
            "Need at least 120 valid rows for chronological train/calib/test evaluation"
        )

    X = features_df.select(list(feature_columns)).to_numpy().astype(np.float64)
    y = features_df["is_anomaly"].to_numpy().astype(np.int64)
    y_sev = features_df["severity_loss"].to_numpy().astype(np.float64)
    entities = features_df["entity_hash"].to_list()
    timestamps = features_df["event_timestamp"].to_list()
    steps = features_df["event_step"].to_list()

    train_end = int(n_total * 0.50)
    calib_end = int(n_total * 0.70)

    X_train, y_train, sev_train = X[:train_end], y[:train_end], y_sev[:train_end]
    X_cal, y_cal, sev_cal = (
        X[train_end:calib_end],
        y[train_end:calib_end],
        y_sev[train_end:calib_end],
    )
    X_test, y_test, sev_test = X[calib_end:], y[calib_end:], y_sev[calib_end:]
    test_entities = entities[calib_end:]
    test_timestamps = timestamps[calib_end:]
    test_steps = steps[calib_end:]

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training chronological window requires both positive and negative labels")

    # 1. Leakage Audit Diagnostic on identical [0, calib_end) pool
    X_pool, y_pool = X[:calib_end], y[:calib_end]
    leaked_scaler = StandardScaler().fit(X)  # Leaks future test-window moments
    X_pool_leaked = leaked_scaler.transform(X_pool)
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    leaked_scores = []
    for tr_idx, va_idx in kf.split(X_pool_leaked):
        if len(np.unique(y_pool[tr_idx])) < 2 or len(np.unique(y_pool[va_idx])) < 2:
            continue
        clf_leak = HistGradientBoostingClassifier(
            max_depth=5, min_samples_leaf=8, max_iter=90, random_state=seed
        )
        clf_leak.fit(X_pool_leaked[tr_idx], y_pool[tr_idx])
        probs_leak = clf_leak.predict_proba(X_pool_leaked[va_idx])[:, 1]
        leaked_scores.append(average_precision_score(y_pool[va_idx], probs_leak))
    leaked_kfold_pr_auc = round(float(np.mean(leaked_scores)) if leaked_scores else 0.0, 4)

    tscv = TimeSeriesSplit(n_splits=3)
    temporal_scores = []
    for tr_idx, va_idx in tscv.split(X_pool):
        if len(np.unique(y_pool[tr_idx])) < 2 or len(np.unique(y_pool[va_idx])) < 2:
            continue
        fold_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3, min_samples_leaf=18, max_iter=90, random_state=seed
                    ),
                ),
            ]
        )
        fold_pipe.fit(X_pool[tr_idx], y_pool[tr_idx])
        probs_temp = fold_pipe.predict_proba(X_pool[va_idx])[:, 1]
        temporal_scores.append(average_precision_score(y_pool[va_idx], probs_temp))
    temporal_cv_pr_auc = round(float(np.mean(temporal_scores)) if temporal_scores else 0.0, 4)

    # 2. VigilRisk Core Hybrid Ensemble (Smooth GLM + Regularized GBDT) + Frozen Calibration
    base_clf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        ("glm", LogisticRegression(C=0.35, max_iter=500, random_state=seed)),
                        (
                            "gbdt",
                            HistGradientBoostingClassifier(
                                max_depth=3,
                                min_samples_leaf=24,
                                learning_rate=0.05,
                                max_iter=120,
                                l2_regularization=5.0,
                                random_state=seed,
                            ),
                        ),
                    ],
                    voting="soft",
                    weights=[0.55, 0.45],
                ),
            ),
        ]
    )
    base_clf.fit(X_train, y_train)
    uncal_test_prob = base_clf.predict_proba(X_test)[:, 1]

    # Use recency-focused calibration window when large enough to adapt to onset drift
    split_40 = int(len(X_cal) * 0.40)
    rec_start = split_40 if len(X_cal) >= 300 and len(np.unique(y_cal[split_40:])) >= 2 else 0
    X_cal_eff, y_cal_eff, sev_cal_eff = (
        X_cal[rec_start:],
        y_cal[rec_start:],
        sev_cal[rec_start:],
    )

    use_isotonic = len(X_cal_eff) >= 1000 and int(np.sum(y_cal_eff == 1)) >= 25
    cal_method = "isotonic" if use_isotonic else "sigmoid"
    if len(np.unique(y_cal_eff)) >= 2:
        calibrated_clf = CalibratedClassifierCV(
            estimator=FrozenEstimator(base_clf),
            method=cal_method,
        )
        calibrated_clf.fit(X_cal_eff, y_cal_eff)
    else:
        calibrated_clf = CalibratedClassifierCV(
            estimator=base_clf,
            method="sigmoid",
            cv=TimeSeriesSplit(n_splits=3),
        )
        calibrated_clf.fit(X_train, y_train)

    vigil_cal_prob = calibrated_clf.predict_proba(X_cal_eff)[:, 1]
    vigil_test_prob = calibrated_clf.predict_proba(X_test)[:, 1]

    # 3. Unsupervised IsolationForest (trained strictly on nominal-dominant Train subset)
    nominal_mask = y_train == 0
    X_train_nom = X_train[nominal_mask] if int(np.sum(nominal_mask)) >= 50 else X_train
    iforest_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=160,
                    contamination=float(np.clip(np.mean(y_train), 0.01, 0.15)),
                    random_state=seed,
                ),
            ),
        ]
    )
    iforest_pipe.fit(X_train_nom)
    raw_anom_cal = -iforest_pipe.named_steps["iforest"].decision_function(
        iforest_pipe[:-1].transform(X_cal)
    )
    raw_anom_test = -iforest_pipe.named_steps["iforest"].decision_function(
        iforest_pipe[:-1].transform(X_test)
    )
    # Naive sigmoid squashing of IsolationForest distance (shows uncalibrated score distortion)
    naive_if_prob_test = 1.0 / (1.0 + np.exp(-3.5 * raw_anom_test))

    # 4. Baseline A: Static Z-Score Threshold on Base Feature Norms (ignores seasonality & drift)
    train_mean = np.nanmean(X_train, axis=0)
    train_std = np.maximum(np.nanstd(X_train, axis=0), 1e-6)
    z_test = np.abs((X_test - train_mean) / train_std)
    static_z_max = np.max(z_test, axis=1)
    static_prob_test = 1.0 / (1.0 + np.exp(-(static_z_max - 3.2)))

    # 5. Mondrian Recency-Weighted Conformal Sets + Extrapolating CQR for Severity
    cal_weights = (
        np.exp(3.0 * np.linspace(0.0, 1.0, len(X_cal_eff))) if len(X_cal_eff) > 0 else None
    )
    neg_mask_cal = y_cal_eff == 0
    pos_mask_cal = y_cal_eff == 1
    w_neg = cal_weights[neg_mask_cal] if cal_weights is not None else None
    w_pos = cal_weights[pos_mask_cal] if cal_weights is not None else None

    q_zero = (
        _split_conformal_quantile(vigil_cal_prob[neg_mask_cal], alpha=target_alpha, weights=w_neg)
        if int(np.sum(neg_mask_cal)) > 0
        else 1.0
    )
    q_one = (
        _split_conformal_quantile(
            1.0 - vigil_cal_prob[pos_mask_cal], alpha=target_alpha, weights=w_pos
        )
        if int(np.sum(pos_mask_cal)) > 0
        else 1.0
    )
    # Safeguard against minor positive-class shift by taking bounded margin
    q_zero = min(1.0, max(q_zero, 0.08))
    q_one = min(1.0, max(q_one, 0.08))
    in_set_one = (1.0 - vigil_test_prob) <= q_one
    in_set_zero = vigil_test_prob <= q_zero
    prob_coverage = float(np.mean(np.where(y_test == 1, in_set_one, in_set_zero)))
    q_prob = float((q_zero + q_one) / 2.0)

    # Visual uncertainty ribbon around calibrated risk probability
    prob_band_half = float(min(0.45, max(0.04, q_prob * 0.35)))
    prob_lower = np.clip(vigil_test_prob - prob_band_half, 0.0, 1.0)
    prob_upper = np.clip(vigil_test_prob + prob_band_half, 0.0, 1.0)

    sev_point_reg = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "reg",
                HistGradientBoostingRegressor(
                    max_depth=4, min_samples_leaf=12, max_iter=120, random_state=seed
                ),
            ),
        ]
    )
    sev_q_lo_tree = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "reg",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=target_alpha / 2.0,
                    max_depth=4,
                    min_samples_leaf=12,
                    max_iter=120,
                    random_state=seed,
                ),
            ),
        ]
    )
    sev_q_hi_tree = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "reg",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=1.0 - (target_alpha / 2.0),
                    max_depth=4,
                    min_samples_leaf=12,
                    max_iter=120,
                    random_state=seed,
                ),
            ),
        ]
    )
    # Linear QuantileRegressor extrapolates smoothly under feature covariate drift
    sev_q_lo_lin = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("reg", QuantileRegressor(quantile=target_alpha / 2.0, alpha=0.05)),
        ]
    )
    sev_q_hi_lin = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("reg", QuantileRegressor(quantile=1.0 - (target_alpha / 2.0), alpha=0.05)),
        ]
    )

    sev_point_reg.fit(X_train, sev_train)
    sev_q_lo_tree.fit(X_train, sev_train)
    sev_q_hi_tree.fit(X_train, sev_train)
    sev_q_lo_lin.fit(X_train, sev_train)
    sev_q_hi_lin.fit(X_train, sev_train)

    q_lo_cal = np.maximum(
        0.0, 0.45 * sev_q_lo_tree.predict(X_cal_eff) + 0.55 * sev_q_lo_lin.predict(X_cal_eff)
    )
    q_hi_lin_cal = sev_q_hi_lin.predict(X_cal_eff)
    q_hi_cal = np.maximum(
        q_lo_cal,
        np.maximum(
            0.45 * sev_q_hi_tree.predict(X_cal_eff) + 0.55 * q_hi_lin_cal,
            q_hi_lin_cal,
        ),
    )
    cqr_scores = np.maximum(q_lo_cal - sev_cal_eff, sev_cal_eff - q_hi_cal)
    q_cqr = _split_conformal_quantile(cqr_scores, alpha=target_alpha, weights=cal_weights)

    sev_test_pred = np.maximum(0.0, sev_point_reg.predict(X_test))
    q_lo_test = np.maximum(
        0.0, 0.45 * sev_q_lo_tree.predict(X_test) + 0.55 * sev_q_lo_lin.predict(X_test)
    )
    q_hi_lin_test = sev_q_hi_lin.predict(X_test)
    q_hi_test = np.maximum(
        q_lo_test,
        np.maximum(
            0.45 * sev_q_hi_tree.predict(X_test) + 0.55 * q_hi_lin_test,
            q_hi_lin_test,
        ),
    )
    sev_lower = np.maximum(0.0, q_lo_test - q_cqr)
    sev_upper = np.maximum(sev_lower, q_hi_test + q_cqr)
    sev_coverage = float(np.mean((sev_test >= sev_lower) & (sev_test <= sev_upper)))
    sev_median_halfwidth = float(np.median(sev_upper - sev_lower) / 2.0)

    # 6. Drift Diagnostics & Profile-Aware Triage Policy
    drift_metrics = evaluate_feature_drift(X_train, X_test, feature_columns)
    drifted_features = {
        d.feature_name for d in drift_metrics if d.drift_severity in {"moderate", "severe"}
    }

    cal_neg = vigil_cal_prob[y_cal_eff == 0]
    if profile == "credit_risk":
        q_thresh = float(np.quantile(cal_neg, 0.94)) if len(cal_neg) > 10 else 0.45
        op_threshold = float(np.clip(max(0.45, q_thresh), 0.40, 0.65))
    else:
        q_ops = float(np.quantile(cal_neg, 0.97)) if len(cal_neg) > 10 else 0.42
        op_threshold = float(np.clip(q_ops, 0.22, 0.65))

    static_flags = static_z_max >= 3.2
    cal_if_neg = raw_anom_cal[y_cal == 0] if int(np.sum(y_cal == 0)) > 10 else raw_anom_cal
    naive_if_flags = raw_anom_test >= float(np.quantile(cal_if_neg, 0.95))
    vigil_raw_flags = vigil_test_prob >= op_threshold

    if profile == "ops_telemetry":
        suppressed_mask, suppressed_reasons = _apply_persistence_and_cooldown(
            vigil_raw_flags, test_entities, cooldown_steps=2
        )
    else:
        # For independent credit events, suppress only low-conformal-exposure borderline alerts
        suppressed_mask = np.zeros(len(X_test), dtype=bool)
        suppressed_reasons = [None] * len(X_test)
        low_sev_cutoff = float(np.quantile(sev_upper, 0.35))
        for idx in range(len(X_test)):
            is_borderline = vigil_test_prob[idx] < (op_threshold + 0.08)
            if vigil_raw_flags[idx] and is_borderline and sev_upper[idx] <= low_sev_cutoff:
                suppressed_mask[idx] = True
                suppressed_reasons[idx] = "LOW_CONFORMAL_EXPOSURE_BORDERLINE"

    vigil_actionable_flags = vigil_raw_flags & (~suppressed_mask)

    static_raw_cnt = int(np.sum(static_flags))
    naive_if_raw_cnt = int(np.sum(naive_if_flags))
    vigil_raw_cnt = int(np.sum(vigil_raw_flags))
    vigil_act_cnt = int(np.sum(vigil_actionable_flags))

    baseline_noise_ref = max(static_raw_cnt, naive_if_raw_cnt, vigil_raw_cnt, 1)
    vigil_noise_reduction = round(
        max(0.0, (1.0 - (vigil_act_cnt / baseline_noise_ref)) * 100.0), 1
    )

    # 7. Head-to-Head Benchmark Table
    benchmarks = [
        ModelBenchmarkRow(
            name="Static Z-Score Threshold",
            role="Baseline A (Naive Threshold)",
            pr_auc=_safe_pr_auc(y_test, static_prob_test),
            roc_auc=_safe_roc_auc(y_test, static_prob_test),
            brier_score=round(float(brier_score_loss(y_test, static_prob_test)), 4),
            ece_score=expected_calibration_error(y_test, static_prob_test),
            recall_at_5pct_fpr=_recall_at_fpr_cap(y_test, static_prob_test, 0.05),
            fpr_at_80pct_recall=_fpr_at_recall_target(y_test, static_prob_test, 0.80),
            raw_alert_count=static_raw_cnt,
            actionable_alert_count=static_raw_cnt,
            noise_reduction_pct=0.0,
        ),
        ModelBenchmarkRow(
            name="Uncalibrated IsolationForest",
            role="Baseline B (Unsupervised Outlier)",
            pr_auc=_safe_pr_auc(y_test, naive_if_prob_test),
            roc_auc=_safe_roc_auc(y_test, naive_if_prob_test),
            brier_score=round(float(brier_score_loss(y_test, naive_if_prob_test)), 4),
            ece_score=expected_calibration_error(y_test, naive_if_prob_test),
            recall_at_5pct_fpr=_recall_at_fpr_cap(y_test, naive_if_prob_test, 0.05),
            fpr_at_80pct_recall=_fpr_at_recall_target(
                y_test, naive_if_prob_test, 0.80
            ),
            raw_alert_count=naive_if_raw_cnt,
            actionable_alert_count=naive_if_raw_cnt,
            noise_reduction_pct=round(
                max(0.0, (1.0 - naive_if_raw_cnt / baseline_noise_ref) * 100.0), 1
            ),
        ),
        ModelBenchmarkRow(
            name="Uncalibrated Tree Classifier",
            role="Ablation (No Calibration / Policy)",
            pr_auc=_safe_pr_auc(y_test, uncal_test_prob),
            roc_auc=_safe_roc_auc(y_test, uncal_test_prob),
            brier_score=round(float(brier_score_loss(y_test, uncal_test_prob)), 4),
            ece_score=expected_calibration_error(y_test, uncal_test_prob),
            recall_at_5pct_fpr=_recall_at_fpr_cap(y_test, uncal_test_prob, 0.05),
            fpr_at_80pct_recall=_fpr_at_recall_target(y_test, uncal_test_prob, 0.80),
            raw_alert_count=int(np.sum(uncal_test_prob >= 0.5)),
            actionable_alert_count=int(np.sum(uncal_test_prob >= 0.5)),
            noise_reduction_pct=0.0,
        ),
        ModelBenchmarkRow(
            name="VigilRisk Calibrated + Conformal",
            role="Proposed Pipeline",
            pr_auc=_safe_pr_auc(y_test, vigil_test_prob),
            roc_auc=_safe_roc_auc(y_test, vigil_test_prob),
            brier_score=round(float(brier_score_loss(y_test, vigil_test_prob)), 4),
            ece_score=expected_calibration_error(y_test, vigil_test_prob),
            recall_at_5pct_fpr=_recall_at_fpr_cap(y_test, vigil_test_prob, 0.05),
            fpr_at_80pct_recall=_fpr_at_recall_target(y_test, vigil_test_prob, 0.80),
            raw_alert_count=vigil_raw_cnt,
            actionable_alert_count=vigil_act_cnt,
            noise_reduction_pct=vigil_noise_reduction,
        ),
    ]

    # 8. Permutation Feature Attribution on Calibration Split
    perm = permutation_importance(
        calibrated_clf, X_cal, y_cal, n_repeats=4, random_state=seed, scoring="average_precision"
    )
    global_imp = np.maximum(perm.importances_mean, 0.01)
    train_medians = np.nanmedian(X_train, axis=0)
    train_iqr = np.maximum(
        np.nanpercentile(X_train, 75, axis=0) - np.nanpercentile(X_train, 25, axis=0), 1e-4
    )

    # 9. Downsampled Interactive Timeline & Top Flagged Alerts
    timeline_stride = max(1, len(X_test) // 180)
    timeline_points: list[dict[str, Any]] = []
    for idx in range(0, len(X_test), timeline_stride):
        timeline_points.append(
            {
                "step": int(test_steps[idx]),
                "timestamp": test_timestamps[idx],
                "entity_hash": test_entities[idx],
                "calibrated_prob": round(float(vigil_test_prob[idx]), 4),
                "prob_lower": round(float(prob_lower[idx]), 4),
                "prob_upper": round(float(prob_upper[idx]), 4),
                "static_z_prob": round(float(static_prob_test[idx]), 4),
                "iforest_prob": round(float(naive_if_prob_test[idx]), 4),
                "severity_pred": round(float(sev_test_pred[idx]), 2),
                "severity_lower": round(float(sev_lower[idx]), 2),
                "severity_upper": round(float(sev_upper[idx]), 2),
                "severity_actual": round(float(sev_test[idx]), 2),
                "actual_label": int(y_test[idx]),
                "alert_emitted": bool(vigil_actionable_flags[idx]),
                "suppressed": bool(suppressed_mask[idx]),
            }
        )

    # Collect actionable alerts, suppressed alerts, and top riskiest events
    candidate_indices = set(np.where(vigil_raw_flags)[0].tolist())
    top_prob_idx = np.argsort(vigil_test_prob)[::-1][:40].tolist()
    candidate_indices.update(top_prob_idx)

    alert_rows: list[dict[str, Any]] = []
    for idx in sorted(candidate_indices):
        z_dev = np.abs(X_test[idx] - train_medians) / train_iqr
        weighted = z_dev * global_imp
        top_cols = np.argsort(weighted)[::-1][:3]
        contributors = [
            {
                "feature": feature_columns[c],
                "value": round(float(X_test[idx, c]), 4),
                "ref_median": round(float(train_medians[c]), 4),
                "z_deviation": round(float(z_dev[c]), 2),
                "impact_score": round(float(weighted[c]), 3),
                "is_drifted": feature_columns[c] in drifted_features,
            }
            for c in top_cols
        ]
        alert_rows.append(
            {
                "alert_id": f"{run_id}-al-{int(test_steps[idx])}",
                "entity_hash": test_entities[idx],
                "event_step": int(test_steps[idx]),
                "event_timestamp": test_timestamps[idx],
                "calibrated_prob": round(float(vigil_test_prob[idx]), 4),
                "risk_lower": round(float(sev_lower[idx]), 2),
                "risk_upper": round(float(sev_upper[idx]), 2),
                "raw_anomaly_score": round(float(raw_anom_test[idx]), 4),
                "drift_context_flag": len(drifted_features) > 0,
                "suppressed_by_policy": bool(suppressed_mask[idx]),
                "suppressed_reason": suppressed_reasons[idx],
                "actual_label": int(y_test[idx]),
                "top_contributors": contributors,
                "status": "suppressed" if suppressed_mask[idx] else "open",
            }
        )

    pr_curves = {
        "static_z": _downsample_pr_curve(y_test, static_prob_test),
        "isolation_forest": _downsample_pr_curve(y_test, naive_if_prob_test),
        "vigilrisk": _downsample_pr_curve(y_test, vigil_test_prob),
    }
    calibration_curves = {
        "isolation_forest": _calibration_points(y_test, naive_if_prob_test),
        "uncalibrated_tree": _calibration_points(y_test, uncal_test_prob),
        "vigilrisk": _calibration_points(y_test, vigil_test_prob),
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    vigil_row = benchmarks[-1]
    summary = {
        "calibration_method": cal_method,
        "operating_threshold": round(op_threshold, 4),
        "drifted_feature_count": len(drifted_features),
        "severe_drift_features": [
            d.feature_name for d in drift_metrics if d.drift_severity == "severe"
        ],
        "vigil_pr_auc": vigil_row.pr_auc,
        "vigil_brier": vigil_row.brier_score,
        "vigil_ece": vigil_row.ece_score,
        "noise_reduction_pct": vigil_row.noise_reduction_pct,
        "conformal_coverage_prob": round(prob_coverage, 4),
        "conformal_coverage_severity": round(sev_coverage, 4),
        "leakage_inflation_delta": round(leaked_kfold_pr_auc - temporal_cv_pr_auc, 4),
    }

    return PipelineExecutionOutput(
        train_rows=len(X_train),
        calib_rows=len(X_cal),
        test_rows=len(X_test),
        model_elapsed_ms=elapsed_ms,
        target_alpha=target_alpha,
        conformal_coverage_prob=round(prob_coverage, 4),
        conformal_coverage_severity=round(sev_coverage, 4),
        conformal_severity_halfwidth=round(sev_median_halfwidth, 2),
        conformal_prob_halfwidth=round(q_prob, 4),
        leaked_kfold_pr_auc=leaked_kfold_pr_auc,
        temporal_cv_pr_auc=temporal_cv_pr_auc,
        leakage_inflation_delta=round(leaked_kfold_pr_auc - temporal_cv_pr_auc, 4),
        benchmarks=benchmarks,
        pr_curves=pr_curves,
        calibration_curves=calibration_curves,
        drift_metrics=drift_metrics,
        timeline_points=timeline_points,
        alert_rows=alert_rows[:160],
        summary=summary,
    )
