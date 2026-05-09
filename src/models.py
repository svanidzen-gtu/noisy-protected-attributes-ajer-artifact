"""Model factories for the base classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Pipeline


def build_model(model_name: str, X: pd.DataFrame, random_state: int) -> ModelSpec:
    """Build one of the supported base models."""

    if model_name == "logistic_regression":
        estimator = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X, scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, solver="lbfgs", random_state=random_state),
                ),
            ]
        )
    elif model_name == "random_forest":
        estimator = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X, scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    return ModelSpec(name=model_name, estimator=estimator)
