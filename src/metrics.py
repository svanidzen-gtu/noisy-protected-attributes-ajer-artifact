"""Metric computation for overall and subgroup fairness evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
except Exception:  # pragma: no cover - only used if Fairlearn import is unavailable
    demographic_parity_difference = None
    equalized_odds_difference = None


REQUIRED_METRIC_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "selection_rate",
    "demographic_parity_difference",
    "equalized_odds_difference",
]


def _safe_divide(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def _group_rates(y_true, y_pred, sensitive_features) -> dict[str, dict[str, float]]:
    df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true).astype(int),
            "y_pred": np.asarray(y_pred).astype(int),
            "group": pd.Series(sensitive_features).astype("string").fillna("Unknown").to_numpy(),
        }
    )
    rates = {}
    for group, part in df.groupby("group", dropna=False):
        tn, fp, fn, tp = confusion_matrix(part["y_true"], part["y_pred"], labels=[0, 1]).ravel()
        rates[str(group)] = {
            "selection_rate": float(part["y_pred"].mean()),
            "true_positive_rate": _safe_divide(tp, tp + fn),
            "false_positive_rate": _safe_divide(fp, fp + tn),
            "false_negative_rate": _safe_divide(fn, fn + tp),
            "accuracy": float(accuracy_score(part["y_true"], part["y_pred"])),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "n": int(len(part)),
        }
    return rates


def _difference_from_group_rates(rates: dict[str, dict[str, float]], key: str) -> float:
    values = [group_rates[key] for group_rates in rates.values()]
    return 0.0 if len(values) <= 1 else float(max(values) - min(values))


def compute_metrics(y_true, y_pred, sensitive_features) -> dict[str, float]:
    """Compute overall performance and fairness metrics using clean groups."""

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    sensitive = pd.Series(sensitive_features).astype("string").fillna("Unknown")

    rates = _group_rates(y_true, y_pred, sensitive)
    if demographic_parity_difference is not None:
        dp_diff = float(
            demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
        )
    else:
        dp_diff = _difference_from_group_rates(rates, "selection_rate")

    if equalized_odds_difference is not None:
        eo_diff = float(
            equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
        )
    else:
        eo_diff = max(
            _difference_from_group_rates(rates, "true_positive_rate"),
            _difference_from_group_rates(rates, "false_positive_rate"),
        )

    values = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "selection_rate": float(np.mean(y_pred)),
        "demographic_parity_difference": dp_diff,
        "equalized_odds_difference": eo_diff,
    }
    for key in REQUIRED_METRIC_KEYS:
        if not np.isfinite(values[key]):
            values[key] = 0.0
    return values


def compute_subgroup_metrics(y_true, y_pred, sensitive_features) -> list[dict]:
    """Compute subgroup confusion matrices and rates."""

    rates = _group_rates(y_true, y_pred, sensitive_features)
    rows = []
    for group, group_rates in rates.items():
        row = {"group": group}
        row.update(group_rates)
        rows.append(row)
    return rows
