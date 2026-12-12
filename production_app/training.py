"""Model construction and fitting."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import build_preprocessor

logger = get_logger(__name__)


def build_pipeline(random_state: int) -> Pipeline:
    """Combine preprocessing and Logistic Regression into one pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=random_state),
            ),
        ]
    )


def train_model(
    pipeline: Pipeline, x_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Fit the pipeline on training data only."""
    logger.info("Training started")
    pipeline.fit(x_train, y_train)
    logger.info("Training finished")
    return pipeline
