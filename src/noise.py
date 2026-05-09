"""Protected-attribute corruption utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_series(values: pd.Series | np.ndarray | list, name: str = "sensitive") -> pd.Series:
    if isinstance(values, pd.Series):
        return values.copy()
    return pd.Series(values, name=name)


def corrupt_binary_protected_attribute(
    sensitive_features: pd.Series | np.ndarray | list,
    noise_rate: float,
    random_state: int | None = None,
) -> pd.Series:
    """Flip an exact fraction of binary protected-attribute labels."""

    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError("noise_rate must be between 0 and 1.")

    sensitive = _as_series(sensitive_features)
    corrupted = sensitive.astype("string").copy()
    if noise_rate == 0 or len(corrupted) == 0:
        return corrupted

    categories = sorted([val for val in corrupted.dropna().unique().tolist()])
    if len(categories) != 2:
        raise ValueError(f"Binary corruption requires exactly two labels; got {categories}.")

    n_to_flip = int(round(noise_rate * len(corrupted)))
    if n_to_flip == 0:
        return corrupted

    rng = np.random.default_rng(random_state)
    flip_positions = rng.choice(len(corrupted), size=n_to_flip, replace=False)
    mapping = {categories[0]: categories[1], categories[1]: categories[0]}
    values = corrupted.to_numpy(copy=True)
    for pos in flip_positions:
        values[pos] = mapping.get(values[pos], values[pos])
    return pd.Series(values, index=sensitive.index, name=sensitive.name, dtype="string")


def introduce_missingness_as_unknown(
    sensitive_features: pd.Series | np.ndarray | list,
    missing_rate: float,
    random_state: int | None = None,
    unknown_label: str = "Unknown",
) -> pd.Series:
    """Replace an exact fraction of protected-attribute labels with Unknown."""

    if not 0.0 <= missing_rate <= 1.0:
        raise ValueError("missing_rate must be between 0 and 1.")

    sensitive = _as_series(sensitive_features)
    corrupted = sensitive.astype("string").copy()
    if missing_rate == 0 or len(corrupted) == 0:
        return corrupted

    n_to_replace = int(round(missing_rate * len(corrupted)))
    if n_to_replace == 0:
        return corrupted

    rng = np.random.default_rng(random_state)
    missing_positions = rng.choice(len(corrupted), size=n_to_replace, replace=False)
    values = corrupted.to_numpy(copy=True)
    values[missing_positions] = unknown_label
    return pd.Series(values, index=sensitive.index, name=sensitive.name, dtype="string")
