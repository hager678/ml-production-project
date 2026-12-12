"""Classification metrics."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def evaluate_model(
    model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, object]:
    """Compute and log metrics on the held-out test set."""
    predictions = model.predict(x_test)
    metrics: dict[str, object] = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    for name, value in metrics.items():
        if name == "confusion_matrix":
            logger.info("confusion_matrix: %s", value)
        else:
            logger.info("%s: %.4f", name, value)
    return metrics
