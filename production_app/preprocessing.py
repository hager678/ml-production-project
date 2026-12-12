"""Reusable preprocessing steps (fitted later inside the Pipeline)."""

from sklearn.preprocessing import StandardScaler


def build_preprocessor() -> StandardScaler:
    """Return an unfitted scaler.

    It is placed inside the sklearn Pipeline, so it learns its mean/std from
    the training data only, which prevents data leakage.
    """
    return StandardScaler()
