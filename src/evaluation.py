"""Shared evaluation, cross-validation, pruning, and feature-importance utilities.

Designed jointly for Member 3 (Baseline ZeroR, Decision Tree Pruning, Naive Bayes,
Random Forest) and Member 4 (Logistic Regression, k-NN, Boosting, Calibration,
Net Benefit / Decision Curve, and single locked hold-out test evaluation) under
the SE309-06 Project Handbook v2.3 Final contract.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def _get_final_estimator(estimator: Any) -> Any:
    """Return the final classifier step if estimator is a Pipeline, else itself."""
    if hasattr(estimator, "steps") and estimator.steps:
        return estimator.steps[-1][1]
    return estimator


def _predict_positive_proba(estimator: Any, X: Any) -> np.ndarray | None:
    """Extract positive-class probability scores if available."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return np.asarray(proba[:, 1], dtype=float)
    return None


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary classification metrics required by SE309-06 v2.3.

    Includes Accuracy (to expose the accuracy paradox under imbalance),
    Sensitivity (Recall), Specificity, Precision (PPV), NNE (1 / PPV),
    F1-score, ROC-AUC, PR-AUC (Average Precision), Brier score, and
    O/E (Observed / Expected) calibration ratio.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    n = int(len(y_true_arr))

    accuracy = (tp + tn) / n if n > 0 else np.nan
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    nne = (1.0 / precision) if precision > 0.0 else np.inf
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    metrics: dict[str, float] = {
        "n_samples": float(n),
        "prevalence": float(np.mean(y_true_arr)) if n > 0 else np.nan,
        "predicted_pos_rate": float(np.mean(y_pred_arr)) if n > 0 else np.nan,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "nne": float(nne),
        "f1": float(f1),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "brier": np.nan,
        "oe_ratio": np.nan,
    }

    if y_proba is not None:
        y_proba_arr = np.asarray(y_proba, dtype=float)
        if len(np.unique(y_true_arr)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_proba_arr))
            metrics["pr_auc"] = float(average_precision_score(y_true_arr, y_proba_arr))
        metrics["brier"] = float(brier_score_loss(y_true_arr, y_proba_arr))
        expected_events = float(np.sum(y_proba_arr))
        observed_events = float(np.sum(y_true_arr))
        metrics["oe_ratio"] = (
            observed_events / expected_events if expected_events > 0.0 else np.nan
        )

    return metrics


def compute_net_benefit(
    y_true: Sequence[int] | np.ndarray,
    y_proba: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Compute clinical Net Benefit at probability threshold p_t (Week 13 B.1-B.4).

    NB = (TP / n) - (FP / n) * (p_t / (1 - p_t))
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be strictly between 0 and 1.")
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = (np.asarray(y_proba, dtype=float) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    n = len(y_true_arr)
    weight = threshold / (1.0 - threshold)
    return float((tp / n) - (fp / n) * weight)


def evaluate_estimator_cv(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    cv_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    model_name: str,
    groups: pd.Series | np.ndarray | None = None,
    threshold: float | None = None,
    return_fitted_estimators: bool = False,
) -> dict[str, Any]:
    """Evaluate an unfitted sklearn Pipeline/estimator on explicit CV splits.

    Fits a fresh clone inside every fold so preprocessing and modeling remain
    strictly leak-free. Computes both Train and Validation (CV) metrics per fold
    plus Overfit Gap (Train - CV) and out-of-fold probability predictions.

    Parameters
    ----------
    estimator : sklearn estimator or Pipeline
        Unfitted pipeline or classifier.
    X : pd.DataFrame
        Training/development feature matrix (80% split; never pass locked test set).
    y : pd.Series or np.ndarray
        Binary target aligned with X (1 = readmitted <30 days, 0 = otherwise).
    cv_splits : sequence of (train_idx, val_idx)
        Precomputed patient-grouped stratified CV folds (remaining 4 folds).
    model_name : str
        Human-readable label for summary tables and plots.
    groups : pd.Series or np.ndarray, optional
        Patient IDs (`patient_nbr`) aligned with X. If provided, every fold is
        asserted to have zero patient overlap between train and validation.
    threshold : float, optional
        If provided and `predict_proba` is available, class predictions are made
        via `y_proba >= threshold`. Otherwise `estimator.predict(X)` is used.
    return_fitted_estimators : bool, default=False
        If True, stores the fitted fold estimators (useful for feature importance).
    """
    y_arr = np.asarray(y, dtype=int)
    groups_arr = np.asarray(groups) if groups is not None else None

    oof_proba = np.full(len(y_arr), np.nan, dtype=float)
    oof_pred = np.full(len(y_arr), -1, dtype=int)

    train_records: list[dict[str, float]] = []
    val_records: list[dict[str, float]] = []
    leaves_per_fold: list[int] = []
    fitted_estimators: list[Any] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        if groups_arr is not None:
            overlap = set(groups_arr[tr_idx]).intersection(set(groups_arr[va_idx]))
            if overlap:
                raise ValueError(
                    f"Data leakage detected in fold {fold_idx}: "
                    f"{len(overlap)} overlapping patients."
                )

        X_tr, y_tr = X.iloc[tr_idx], y_arr[tr_idx]
        X_va, y_va = X.iloc[va_idx], y_arr[va_idx]

        fold_est = clone(estimator)
        if hasattr(fold_est, "steps") and len(fold_est.steps) > 1:
            # Transform X_tr and X_va once per fold (strictly fit on X_tr only)
            # to avoid repeating OneHotEncoder/scaling across predict & predict_proba.
            pre_pipe = fold_est[:-1]
            final_clf = fold_est.steps[-1][1]
            X_tr_eval = pre_pipe.fit_transform(X_tr, y_tr)
            X_va_eval = pre_pipe.transform(X_va)
            final_clf.fit(X_tr_eval, y_tr)
            pred_target = final_clf
        else:
            fold_est.fit(X_tr, y_tr)
            X_tr_eval, X_va_eval = X_tr, X_va
            pred_target = fold_est
            final_clf = _get_final_estimator(fold_est)

        tr_proba = _predict_positive_proba(pred_target, X_tr_eval)
        va_proba = _predict_positive_proba(pred_target, X_va_eval)

        if threshold is not None and tr_proba is not None and va_proba is not None:
            tr_pred = (tr_proba >= threshold).astype(int)
            va_pred = (va_proba >= threshold).astype(int)
        else:
            tr_pred = np.asarray(pred_target.predict(X_tr_eval), dtype=int)
            va_pred = np.asarray(pred_target.predict(X_va_eval), dtype=int)

        if va_proba is not None:
            oof_proba[va_idx] = va_proba
        oof_pred[va_idx] = va_pred

        tr_metrics = compute_classification_metrics(y_tr, tr_pred, tr_proba)
        va_metrics = compute_classification_metrics(y_va, va_pred, va_proba)
        tr_metrics["fold"] = float(fold_idx)
        va_metrics["fold"] = float(fold_idx)

        if hasattr(final_clf, "get_n_leaves"):
            n_leaves = int(final_clf.get_n_leaves())
            leaves_per_fold.append(n_leaves)
            tr_metrics["n_leaves"] = float(n_leaves)
            va_metrics["n_leaves"] = float(n_leaves)

        train_records.append(tr_metrics)
        val_records.append(va_metrics)

        if return_fitted_estimators:
            fitted_estimators.append(fold_est)

    fold_train_df = pd.DataFrame(train_records)
    fold_val_df = pd.DataFrame(val_records)

    has_oof_proba = not np.isnan(oof_proba).any()
    oof_metrics = compute_classification_metrics(
        y_arr, oof_pred, oof_proba if has_oof_proba else None
    )

    def _safe_mean(series: pd.Series) -> float:
        vals = series.to_numpy(dtype=float)
        if np.all(np.isinf(vals)):
            return float(np.inf)
        finite = vals[np.isfinite(vals)]
        return float(np.mean(finite)) if len(finite) > 0 else np.nan

    def _safe_std(series: pd.Series) -> float:
        vals = series.to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        return float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0

    mean_ppv = _safe_mean(fold_val_df["precision"])
    cv_nne = (1.0 / mean_ppv) if (np.isfinite(mean_ppv) and mean_ppv > 0.0) else float(np.inf)

    summary_row: dict[str, Any] = {
        "Model": model_name,
        "CV Accuracy": _safe_mean(fold_val_df["accuracy"]),
        "CV Sensitivity (Recall)": _safe_mean(fold_val_df["sensitivity"]),
        "CV Specificity": _safe_mean(fold_val_df["specificity"]),
        "CV Precision (PPV)": mean_ppv,
        "CV NNE (1/PPV)": cv_nne,
        "CV F1": _safe_mean(fold_val_df["f1"]),
        "CV ROC-AUC": _safe_mean(fold_val_df["roc_auc"]),
        "CV ROC-AUC Std": _safe_std(fold_val_df["roc_auc"]),
        "CV PR-AUC": _safe_mean(fold_val_df["pr_auc"]),
        "CV PR-AUC Std": _safe_std(fold_val_df["pr_auc"]),
        "CV Brier": _safe_mean(fold_val_df["brier"]),
        "CV O/E Ratio": _safe_mean(fold_val_df["oe_ratio"]),
        "Train Accuracy": _safe_mean(fold_train_df["accuracy"]),
        "Train F1": _safe_mean(fold_train_df["f1"]),
        "Train ROC-AUC": _safe_mean(fold_train_df["roc_auc"]),
        "Train PR-AUC": _safe_mean(fold_train_df["pr_auc"]),
        "Overfit Gap (ROC-AUC)": _safe_mean(fold_train_df["roc_auc"])
        - _safe_mean(fold_val_df["roc_auc"]),
        "Overfit Gap (PR-AUC)": _safe_mean(fold_train_df["pr_auc"])
        - _safe_mean(fold_val_df["pr_auc"]),
        "Overfit Gap (F1)": _safe_mean(fold_train_df["f1"])
        - _safe_mean(fold_val_df["f1"]),
        "Avg Leaves": float(np.mean(leaves_per_fold)) if leaves_per_fold else np.nan,
        "Leaves Std": (
            float(np.std(leaves_per_fold, ddof=1)) if len(leaves_per_fold) > 1 else np.nan
        ),
    }

    return {
        "model_name": model_name,
        "summary_row": summary_row,
        "fold_train_df": fold_train_df,
        "fold_val_df": fold_val_df,
        "oof_proba": oof_proba if has_oof_proba else None,
        "oof_pred": oof_pred,
        "oof_metrics": oof_metrics,
        "leaves_per_fold": leaves_per_fold,
        "fitted_estimators": fitted_estimators if return_fitted_estimators else None,
    }


def build_cv_comparison_table(results: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Build a unified CV model comparison table from evaluate_estimator_cv outputs."""
    rows = [res["summary_row"] for res in results]
    cols = [
        "Model",
        "CV Accuracy",
        "CV Sensitivity (Recall)",
        "CV Specificity",
        "CV Precision (PPV)",
        "CV NNE (1/PPV)",
        "CV F1",
        "CV ROC-AUC",
        "CV PR-AUC",
        "CV Brier",
        "CV O/E Ratio",
        "Train ROC-AUC",
        "Overfit Gap (ROC-AUC)",
    ]
    df = pd.DataFrame(rows)
    return df[cols]


def build_pruning_table(pruning_results: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Build the Decision Tree pruning proof table (leaves + Train vs CV Overfit Gap)."""
    rows = [res["summary_row"] for res in pruning_results]
    cols = [
        "Model",
        "Avg Leaves",
        "Train ROC-AUC",
        "CV ROC-AUC",
        "Overfit Gap (ROC-AUC)",
        "Train PR-AUC",
        "CV PR-AUC",
        "Overfit Gap (PR-AUC)",
        "Train F1",
        "CV F1",
        "Overfit Gap (F1)",
        "CV Sensitivity (Recall)",
        "CV Precision (PPV)",
        "CV NNE (1/PPV)",
    ]
    df = pd.DataFrame(rows)
    return df[cols]


def extract_rf_feature_importance(
    fitted_pipelines: Sequence[Any],
    raw_feature_names: Sequence[str],
    top_n: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate Random Forest feature importances across CV folds.

    Returns both:
    1. Encoded feature-level importance DataFrame (top_n rows)
    2. Original clinical column-level aggregated importance DataFrame (top_n rows)
    """
    if not fitted_pipelines:
        raise ValueError("fitted_pipelines must contain at least one fitted Pipeline.")

    encoded_records: list[pd.Series] = []
    grouped_records: list[pd.Series] = []
    sorted_raw = sorted(raw_feature_names, key=len, reverse=True)

    for pipe in fitted_pipelines:
        preprocessor = pipe.named_steps.get("preprocessor")
        clf = _get_final_estimator(pipe)
        if preprocessor is None or not hasattr(clf, "feature_importances_"):
            raise ValueError(
                "Each pipeline must have a 'preprocessor' step and a classifier "
                "exposing 'feature_importances_'."
            )

        feat_names = list(preprocessor.get_feature_names_out())
        importances = np.asarray(clf.feature_importances_, dtype=float)
        encoded_series = pd.Series(importances, index=feat_names)
        encoded_records.append(encoded_series)

        # Map transformed feature names back to their source clinical column
        grouped: dict[str, float] = {col: 0.0 for col in raw_feature_names}
        for fname, imp in zip(feat_names, importances):
            stripped = fname.split("__", 1)[-1]
            matched_col = None
            for col in sorted_raw:
                if stripped == col or stripped.startswith(f"{col}_"):
                    matched_col = col
                    break
            if matched_col is None:
                grouped[stripped] = grouped.get(stripped, 0.0) + float(imp)
            else:
                grouped[matched_col] += float(imp)
        grouped_records.append(pd.Series(grouped))

    encoded_df = pd.concat(encoded_records, axis=1).fillna(0.0)
    encoded_summary = pd.DataFrame(
        {
            "Feature (Encoded)": encoded_df.index,
            "Importance Mean": encoded_df.mean(axis=1).values,
            "Importance Std": (
                encoded_df.std(axis=1, ddof=1).values
                if encoded_df.shape[1] > 1
                else np.zeros(len(encoded_df))
            ),
        }
    ).sort_values("Importance Mean", ascending=False)

    grouped_df = pd.concat(grouped_records, axis=1).fillna(0.0)
    grouped_summary = pd.DataFrame(
        {
            "Clinical Feature": grouped_df.index,
            "Aggregated Importance Mean": grouped_df.mean(axis=1).values,
            "Aggregated Importance Std": (
                grouped_df.std(axis=1, ddof=1).values
                if grouped_df.shape[1] > 1
                else np.zeros(len(grouped_df))
            ),
        }
    ).sort_values("Aggregated Importance Mean", ascending=False)

    return (
        encoded_summary.head(top_n).reset_index(drop=True),
        grouped_summary.head(top_n).reset_index(drop=True),
    )
