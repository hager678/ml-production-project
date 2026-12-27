"""Save/load the fitted pipeline and run predictions."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the saved model artifact does not exist."""


class InvalidInputError(ValueError):
    """Raised when prediction input is invalid."""


def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def save_feature_names(names: list[str], model_path: Path) -> None:
    """Record the selected features, in order, next to the model."""
    path = model_path.with_name("selected_features.json")
    path.write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")
    logger.info("Feature list saved to %s", path)


def load_model(path: Path) -> Pipeline:
    if not path.exists():
        raise ModelNotFoundError(
            f"No saved model at {path}. Run `uv run python run.py train` first."
        )
    model = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return model


def predict(model: Pipeline, values: list[float]) -> int:
    """Predict the class label for one sample of raw feature values."""
    expected = list(model.feature_names_in_)
    if len(values) != len(expected):
        raise InvalidInputError(
            f"Expected {len(expected)} feature values, got {len(values)}"
        )
    sample = pd.DataFrame([values], columns=expected)
    label = int(model.predict(sample)[0])
    logger.info("Prediction made: label=%d", label)
    return label


def predict_from_features(model: Pipeline, features: dict[str, float]) -> int:
    """Predict from named features, ordered as they were during training."""
    values = [features[name] for name in model.feature_names_in_]
    return predict(model, values)
