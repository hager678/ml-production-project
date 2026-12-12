"""Dataset loading and train/test splitting."""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load Breast Cancer Wisconsin and return (features, labels)."""
    logger.info("Loading Breast Cancer Wisconsin dataset")
    bunch = load_breast_cancer(as_frame=True)
    features, labels = bunch.data, bunch.target
    logger.info(
        "Dataset loaded: %d rows, %d features", features.shape[0], features.shape[1]
    )
    return features, labels


def get_class_names() -> list[str]:
    """Return class names indexed by label (0 = malignant, 1 = benign)."""
    return [str(name) for name in load_breast_cancer().target_names]


def split_data(
    features: pd.DataFrame,
    labels: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    logger.info("Split data: %d train rows, %d test rows", len(x_train), len(x_test))
    return x_train, x_test, y_train, y_test
