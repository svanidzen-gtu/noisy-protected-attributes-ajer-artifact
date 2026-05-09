"""Fairlearn threshold optimization helpers."""

from __future__ import annotations

import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer


def fit_threshold_optimizer(
    estimator,
    X_cal,
    y_cal,
    sensitive_cal: pd.Series,
    constraint: str,
    grid_size: int = 100,
) -> ThresholdOptimizer:
    """Fit Fairlearn ThresholdOptimizer using a prefit base estimator."""

    optimizer = ThresholdOptimizer(
        estimator=estimator,
        constraints=constraint,
        objective="accuracy_score",
        prefit=True,
        predict_method="predict_proba",
        grid_size=grid_size,
    )
    optimizer.fit(X_cal, y_cal, sensitive_features=sensitive_cal)
    return optimizer


def predict_threshold_optimizer(optimizer: ThresholdOptimizer, X, sensitive_features: pd.Series):
    """Predict binary labels with a fitted ThresholdOptimizer."""

    return optimizer.predict(X, sensitive_features=sensitive_features).astype(int)
