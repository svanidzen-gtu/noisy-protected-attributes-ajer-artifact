import numpy as np
import pandas as pd

from src.noise import corrupt_binary_protected_attribute, introduce_missingness_as_unknown


def test_zero_noise_changes_no_labels():
    labels = pd.Series(["Female", "Male", "Female", "Male"])
    corrupted = corrupt_binary_protected_attribute(labels, 0.0, random_state=1)
    assert corrupted.tolist() == labels.tolist()


def test_binary_flipping_changes_expected_proportion():
    labels = pd.Series(np.repeat(["Female", "Male"], 500))
    corrupted = corrupt_binary_protected_attribute(labels, 0.20, random_state=1)
    changed_rate = (corrupted != labels).mean()
    assert abs(changed_rate - 0.20) <= 0.01


def test_missingness_introduces_unknown_at_expected_rate():
    labels = pd.Series(np.repeat(["Female", "Male"], 500))
    corrupted = introduce_missingness_as_unknown(labels, 0.30, random_state=1)
    unknown_rate = (corrupted == "Unknown").mean()
    assert abs(unknown_rate - 0.30) <= 0.01
