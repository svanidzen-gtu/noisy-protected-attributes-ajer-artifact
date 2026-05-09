import numpy as np
import pandas as pd

from src.metrics import REQUIRED_METRIC_KEYS, compute_metrics


def test_metrics_returns_required_keys():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 1, 0])
    sensitive = pd.Series(["Female", "Male", "Female", "Male", "Female", "Male"])
    metrics = compute_metrics(y_true, y_pred, sensitive)
    assert set(REQUIRED_METRIC_KEYS).issubset(metrics.keys())


def test_metrics_no_nan_for_common_case():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 1, 0])
    sensitive = pd.Series(["Female", "Male", "Female", "Male", "Female", "Male"])
    metrics = compute_metrics(y_true, y_pred, sensitive)
    assert all(np.isfinite(metrics[key]) for key in REQUIRED_METRIC_KEYS)
