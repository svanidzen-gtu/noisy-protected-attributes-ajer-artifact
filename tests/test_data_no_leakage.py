import pandas as pd

from src.data import split_features_target


def test_target_and_protected_attribute_not_in_X():
    frame = pd.DataFrame(
        {
            "age": [25, 45, 37],
            "education": ["Bachelors", "HS-grad", "Masters"],
            "sex": ["Female", "Male", "Female"],
            "race": ["White", "Black", "Asian-Pac-Islander"],
            "income_gt_50k": [0, 1, 1],
        }
    )
    X, y, sensitive = split_features_target(frame)
    assert "income_gt_50k" not in X.columns
    assert "sex" not in X.columns
    assert "race" not in X.columns
    assert y.tolist() == [0, 1, 1]
    assert sensitive.tolist() == ["Female", "Male", "Female"]
