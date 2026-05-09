"""Experiment runner and summarization."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from src.data import split_features_target
from src.fairness import fit_threshold_optimizer, predict_threshold_optimizer
from src.metrics import compute_metrics, compute_subgroup_metrics
from src.models import build_model
from src.noise import corrupt_binary_protected_attribute, introduce_missingness_as_unknown

LOGGER = logging.getLogger(__name__)

METRIC_COLUMNS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "selection_rate",
    "demographic_parity_difference",
    "equalized_odds_difference",
]


def default_config(fast: bool = False) -> dict:
    """Return the reproducible experiment configuration."""

    if fast:
        return {
            "seeds": [0],
            "models": ["logistic_regression"],
            "constraints": ["demographic_parity"],
            "noise_rates": [0.0, 0.2],
            "missing_rates": [0.0, 0.2],
            "noise_settings": ["calibration_and_deployment_noise"],
            "missing_settings": ["calibration_and_deployment_missing"],
            "threshold_grid_size": 25,
        }

    return {
        "seeds": [0, 1, 2, 3, 4],
        "models": ["logistic_regression", "random_forest"],
        "constraints": ["demographic_parity", "equalized_odds"],
        "noise_rates": [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50],
        "missing_rates": [0.0, 0.10, 0.20, 0.30],
        "noise_settings": [
            "calibration_noise_only",
            "deployment_noise_only",
            "calibration_and_deployment_noise",
        ],
        "missing_settings": ["calibration_and_deployment_missing"],
        "threshold_grid_size": 100,
    }


def stable_seed(*items) -> int:
    """Create a deterministic NumPy seed from experiment identifiers."""

    payload = json.dumps(items, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:8], 16)


def split_train_calibration_test(X, y, sensitive, seed: int):
    """Create the 60/20/20 stratified train/calibration/test split."""

    X_train, X_temp, y_train, y_temp, s_train, s_temp = train_test_split(
        X,
        y,
        sensitive,
        test_size=0.40,
        random_state=seed,
        stratify=y,
    )
    X_cal, X_test, y_cal, y_test, s_cal, s_test = train_test_split(
        X_temp,
        y_temp,
        s_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp,
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test, s_train, s_cal, s_test


def _apply_noise(setting: str, rate: float, clean_cal, clean_test, seed: int, model_name: str):
    cal = clean_cal
    test = clean_test
    if setting in {"calibration_noise_only", "calibration_and_deployment_noise"}:
        cal = corrupt_binary_protected_attribute(
            clean_cal,
            rate,
            random_state=stable_seed(seed, model_name, setting, "calibration", rate),
        )
    if setting in {"deployment_noise_only", "calibration_and_deployment_noise"}:
        test = corrupt_binary_protected_attribute(
            clean_test,
            rate,
            random_state=stable_seed(seed, model_name, setting, "deployment", rate),
        )
    return cal, test


def _apply_missingness(setting: str, rate: float, clean_cal, clean_test, seed: int, model_name: str):
    cal = clean_cal
    test = clean_test
    if setting == "calibration_and_deployment_missing":
        cal = introduce_missingness_as_unknown(
            clean_cal,
            rate,
            random_state=stable_seed(seed, model_name, setting, "calibration", rate),
        )
        test = introduce_missingness_as_unknown(
            clean_test,
            rate,
            random_state=stable_seed(seed, model_name, setting, "deployment", rate),
        )
    else:
        raise ValueError(f"Unsupported missingness setting: {setting}")
    return cal, test


def _make_row(
    seed: int,
    model_name: str,
    fairness_method: str,
    constraint: str,
    noise_setting: str,
    noise_rate: float,
    missing_rate: float,
    metrics: dict,
    runtime_seconds: float,
    status: str = "completed",
    error_message: str = "",
) -> dict:
    row = {
        "seed": seed,
        "model_name": model_name,
        "fairness_method": fairness_method,
        "constraint": constraint,
        "noise_setting": noise_setting,
        "noise_rate": noise_rate,
        "missing_rate": missing_rate,
        "runtime_seconds": runtime_seconds,
        "status": status,
        "error_message": error_message,
    }
    row.update(metrics)
    return row


def _empty_metrics() -> dict[str, float]:
    return {key: np.nan for key in METRIC_COLUMNS}


def _add_subgroup_rows(base_row: dict, subgroup_metrics: list[dict], subgroup_rows: list[dict]) -> None:
    metadata = {
        key: base_row[key]
        for key in [
            "seed",
            "model_name",
            "fairness_method",
            "constraint",
            "noise_setting",
            "noise_rate",
            "missing_rate",
            "status",
        ]
    }
    for subgroup in subgroup_metrics:
        row = dict(metadata)
        row.update(subgroup)
        subgroup_rows.append(row)


def run_experiments(
    frame: pd.DataFrame,
    results_dir: Path = Path("results"),
    config: dict | None = None,
    dataset_metadata: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all configured experiments and save raw outputs."""

    config = config or default_config()
    results_dir.mkdir(parents=True, exist_ok=True)
    X, y, sensitive = split_features_target(frame)

    raw_rows: list[dict] = []
    subgroup_rows: list[dict] = []

    LOGGER.info("Experiment matrix: %s", json.dumps(config, sort_keys=True))
    for seed in config["seeds"]:
        split = split_train_calibration_test(X, y, sensitive, seed)
        X_train, X_cal, X_test, y_train, y_cal, y_test, _, s_cal, s_test = split
        LOGGER.info("Seed %s split sizes: train=%s calibration=%s test=%s", seed, len(X_train), len(X_cal), len(X_test))

        for model_name in config["models"]:
            LOGGER.info("Training %s for seed %s", model_name, seed)
            model_spec = build_model(model_name, X_train, random_state=seed)
            train_start = time.perf_counter()
            model_spec.estimator.fit(X_train, y_train)
            y_pred = model_spec.estimator.predict(X_test).astype(int)
            runtime = time.perf_counter() - train_start
            metrics = compute_metrics(y_test, y_pred, s_test)
            base_row = _make_row(
                seed,
                model_name,
                fairness_method="none",
                constraint="none",
                noise_setting="none",
                noise_rate=0.0,
                missing_rate=0.0,
                metrics=metrics,
                runtime_seconds=runtime,
            )
            raw_rows.append(base_row)
            _add_subgroup_rows(base_row, compute_subgroup_metrics(y_test, y_pred, s_test), subgroup_rows)

            threshold_cache = {}
            for constraint in config["constraints"]:
                for setting in config["noise_settings"]:
                    for rate in config["noise_rates"]:
                        LOGGER.info(
                            "ThresholdOptimizer seed=%s model=%s constraint=%s setting=%s noise_rate=%.2f",
                            seed,
                            model_name,
                            constraint,
                            setting,
                            rate,
                        )
                        start = time.perf_counter()
                        try:
                            s_cal_used, s_test_used = _apply_noise(setting, rate, s_cal, s_test, seed, model_name)
                            cal_key = ("flip", constraint, float(rate) if "calibration" in setting else 0.0)
                            if cal_key not in threshold_cache:
                                threshold_cache[cal_key] = fit_threshold_optimizer(
                                    model_spec.estimator,
                                    X_cal,
                                    y_cal,
                                    s_cal_used,
                                    constraint=constraint,
                                    grid_size=config["threshold_grid_size"],
                                )
                            y_fair = predict_threshold_optimizer(threshold_cache[cal_key], X_test, s_test_used)
                            metrics = compute_metrics(y_test, y_fair, s_test)
                            status = "completed"
                            error_message = ""
                        except Exception as exc:
                            LOGGER.exception("Threshold experiment failed")
                            y_fair = None
                            metrics = _empty_metrics()
                            status = "not completed"
                            error_message = str(exc)
                        runtime = time.perf_counter() - start
                        row = _make_row(
                            seed,
                            model_name,
                            "threshold_optimizer",
                            constraint,
                            setting,
                            float(rate),
                            0.0,
                            metrics,
                            runtime,
                            status=status,
                            error_message=error_message,
                        )
                        raw_rows.append(row)
                        if y_fair is not None:
                            _add_subgroup_rows(
                                row,
                                compute_subgroup_metrics(y_test, y_fair, s_test),
                                subgroup_rows,
                            )

                for setting in config["missing_settings"]:
                    for rate in config["missing_rates"]:
                        LOGGER.info(
                            "ThresholdOptimizer seed=%s model=%s constraint=%s setting=%s missing_rate=%.2f",
                            seed,
                            model_name,
                            constraint,
                            setting,
                            rate,
                        )
                        start = time.perf_counter()
                        try:
                            s_cal_used, s_test_used = _apply_missingness(setting, rate, s_cal, s_test, seed, model_name)
                            cal_key = ("missing", constraint, float(rate))
                            if cal_key not in threshold_cache:
                                threshold_cache[cal_key] = fit_threshold_optimizer(
                                    model_spec.estimator,
                                    X_cal,
                                    y_cal,
                                    s_cal_used,
                                    constraint=constraint,
                                    grid_size=config["threshold_grid_size"],
                                )
                            y_fair = predict_threshold_optimizer(threshold_cache[cal_key], X_test, s_test_used)
                            metrics = compute_metrics(y_test, y_fair, s_test)
                            status = "completed"
                            error_message = ""
                        except Exception as exc:
                            LOGGER.exception("Missingness experiment failed")
                            y_fair = None
                            metrics = _empty_metrics()
                            status = "not completed"
                            error_message = str(exc)
                        runtime = time.perf_counter() - start
                        row = _make_row(
                            seed,
                            model_name,
                            "threshold_optimizer",
                            constraint,
                            setting,
                            0.0,
                            float(rate),
                            metrics,
                            runtime,
                            status=status,
                            error_message=error_message,
                        )
                        raw_rows.append(row)
                        if y_fair is not None:
                            _add_subgroup_rows(
                                row,
                                compute_subgroup_metrics(y_test, y_fair, s_test),
                                subgroup_rows,
                            )

    raw = pd.DataFrame(raw_rows)
    subgroup = pd.DataFrame(subgroup_rows)
    raw.to_csv(results_dir / "metrics_raw.csv", index=False)
    subgroup.to_csv(results_dir / "subgroup_metrics.csv", index=False)

    summary = summarize_metrics(raw, results_dir / "metrics_summary.csv")
    experiment_config = {
        "config": config,
        "dataset_metadata": dataset_metadata or {},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
    }
    try:
        import fairlearn

        experiment_config["fairlearn"] = fairlearn.__version__
    except Exception:
        experiment_config["fairlearn"] = "unknown"
    (results_dir / "experiment_config.json").write_text(json.dumps(experiment_config, indent=2, sort_keys=True))
    return raw, summary


def summarize_metrics(raw: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Aggregate completed raw metrics by the requested experiment dimensions."""

    group_cols = [
        "model_name",
        "fairness_method",
        "constraint",
        "noise_setting",
        "noise_rate",
        "missing_rate",
    ]
    completed = raw[raw["status"] == "completed"].copy()
    if completed.empty:
        summary = pd.DataFrame(columns=group_cols)
    else:
        summary = completed.groupby(group_cols, dropna=False)[METRIC_COLUMNS].agg(["mean", "std"]).reset_index()
        summary.columns = [
            "_".join([str(part) for part in col if part])
            if isinstance(col, tuple)
            else str(col)
            for col in summary.columns
        ]
        std_cols = [col for col in summary.columns if col.endswith("_std")]
        summary[std_cols] = summary[std_cols].fillna(0.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False)
    return summary
