"""Dataset loading and leakage-safe feature preparation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

TARGET_COLUMN = "income_gt_50k"
PRIMARY_PROTECTED_ATTRIBUTE = "sex"
DEFAULT_PROTECTED_ATTRIBUTES = ("sex", "race")

ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]


@dataclass(frozen=True)
class DatasetBundle:
    """Clean Adult dataset and metadata about how it was loaded."""

    frame: pd.DataFrame
    metadata: dict


def normalize_column_name(name: str) -> str:
    """Normalize UCI/OpenML column names to a stable snake_case form."""

    return (
        str(name)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace(".", "")
    )


def clean_adult_dataframe(
    raw_frame: pd.DataFrame,
    target_col: str,
    loading_method: str,
) -> DatasetBundle:
    """Clean Adult data and create a binary target column."""

    df = raw_frame.copy()
    rename_map = {col: normalize_column_name(col) for col in df.columns}
    df = df.rename(columns=rename_map)
    target_col = rename_map[target_col]

    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype("string").str.strip()

    df = df.replace(r"^\?$", np.nan, regex=True)
    df = df.replace(r"^\s*$", np.nan, regex=True)

    target = df[target_col].astype("string").str.strip().str.replace(".", "", regex=False)
    y = target.str.contains(">50K", regex=False).astype(int)
    df = df.drop(columns=[target_col])
    df[TARGET_COLUMN] = y

    protected_counts = {}
    for attr in DEFAULT_PROTECTED_ATTRIBUTES:
        if attr in df.columns:
            protected_counts[attr] = df[attr].value_counts(dropna=False).to_dict()

    metadata = {
        "loading_method": loading_method,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "feature_columns_before_protected_removal": [
            col for col in df.columns if col != TARGET_COLUMN
        ],
        "target_column": TARGET_COLUMN,
        "primary_protected_attribute": PRIMARY_PROTECTED_ATTRIBUTE,
        "protected_attributes_removed_from_X": list(DEFAULT_PROTECTED_ATTRIBUTES),
        "target_positive_label": "income >50K",
        "target_negative_label": "income <=50K",
        "protected_value_counts": protected_counts,
    }
    return DatasetBundle(frame=df, metadata=metadata)


def _load_with_ucimlrepo() -> DatasetBundle:
    from ucimlrepo import fetch_ucirepo

    adult = fetch_ucirepo(id=2)
    features = adult.data.features.copy()
    targets = adult.data.targets.copy()
    target_col = targets.columns[0]
    raw = pd.concat([features, targets], axis=1)
    return clean_adult_dataframe(raw, target_col=target_col, loading_method="ucimlrepo.fetch_ucirepo(id=2)")


def _load_with_openml(raw_dir: Path = Path("data/raw")) -> DatasetBundle:
    from sklearn.datasets import fetch_openml

    data_home = raw_dir / "openml_cache"
    data_home.mkdir(parents=True, exist_ok=True)
    adult = fetch_openml("adult", version=2, as_frame=True, data_home=str(data_home))
    raw = adult.frame.copy()
    target_candidates = ["class", "income", "target"]
    target_col = next((c for c in target_candidates if c in raw.columns), None)
    if target_col is None:
        target = adult.target.rename("income")
        raw = pd.concat([adult.data, target], axis=1)
        target_col = "income"
    return clean_adult_dataframe(
        raw,
        target_col=target_col,
        loading_method='sklearn.datasets.fetch_openml("adult", version=2)',
    )


def _load_with_uci_urls(raw_dir: Path) -> DatasetBundle:
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    test_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
    train = pd.read_csv(data_url, header=None, names=ADULT_COLUMNS, skipinitialspace=True)
    test = pd.read_csv(
        test_url,
        header=None,
        names=ADULT_COLUMNS,
        skiprows=1,
        skipinitialspace=True,
    )
    raw = pd.concat([train, test], ignore_index=True)
    raw.to_csv(raw_dir / "adult_raw_uci_urls.csv", index=False)
    return clean_adult_dataframe(raw, target_col="income", loading_method="UCI public adult.data/adult.test URLs")


def load_adult_dataset(raw_dir: Path = Path("data/raw")) -> DatasetBundle:
    """Load the Adult dataset using ucimlrepo, OpenML, then UCI URLs."""

    loaders = (_load_with_ucimlrepo, lambda: _load_with_openml(raw_dir=raw_dir))
    errors = []
    for loader in loaders:
        try:
            bundle = loader()
            LOGGER.info("Loaded Adult dataset with %s", bundle.metadata["loading_method"])
            return bundle
        except Exception as exc:  # pragma: no cover - exercised only when source unavailable
            errors.append(f"{loader.__name__}: {exc}")
            LOGGER.warning("Adult loader failed: %s", errors[-1])

    try:
        bundle = _load_with_uci_urls(raw_dir)
        LOGGER.info("Loaded Adult dataset with %s", bundle.metadata["loading_method"])
        return bundle
    except Exception as exc:  # pragma: no cover - network/source dependent
        errors.append(f"_load_with_uci_urls: {exc}")
        message = "All Adult dataset loaders failed:\n" + "\n".join(errors)
        raise RuntimeError(message) from exc


def load_or_create_processed_data(
    processed_path: Path = Path("data/processed/adult_clean.csv"),
    metadata_path: Path = Path("data/processed/dataset_metadata.json"),
    raw_dir: Path = Path("data/raw"),
    force_reload: bool = False,
) -> DatasetBundle:
    """Load processed data from disk or create it from a public Adult source."""

    if processed_path.exists() and metadata_path.exists() and not force_reload:
        frame = pd.read_csv(processed_path)
        metadata = json.loads(metadata_path.read_text())
        metadata["loaded_from_processed_cache"] = True
        return DatasetBundle(frame=frame, metadata=metadata)

    bundle = load_adult_dataset(raw_dir=raw_dir)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    bundle.frame.to_csv(processed_path, index=False)
    metadata_path.write_text(json.dumps(bundle.metadata, indent=2, sort_keys=True))
    return bundle


def split_features_target(
    frame: pd.DataFrame,
    protected_attributes: Iterable[str] = DEFAULT_PROTECTED_ATTRIBUTES,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return X, y, and clean sex sensitive features without feature leakage."""

    missing = [col for col in (TARGET_COLUMN, PRIMARY_PROTECTED_ATTRIBUTE) if col not in frame.columns]
    if missing:
        raise ValueError(f"Required columns missing from dataset: {missing}")

    y = frame[TARGET_COLUMN].astype(int)
    sensitive = frame[PRIMARY_PROTECTED_ATTRIBUTE].astype("string").fillna("Unknown").str.strip()
    drop_columns = [TARGET_COLUMN]
    drop_columns.extend([attr for attr in protected_attributes if attr in frame.columns])
    X = frame.drop(columns=drop_columns)
    if TARGET_COLUMN in X.columns or PRIMARY_PROTECTED_ATTRIBUTE in X.columns:
        raise AssertionError("Target or primary protected attribute leaked into X.")
    return X, y, sensitive
