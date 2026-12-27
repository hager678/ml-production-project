"""Shared fixtures: train a temporary model so tests need no local artifact."""

from pathlib import Path

import pytest

from production_app.data import load_dataset, split_data
from production_app.feature_selection import select_features
from production_app.model_service import save_model
from production_app.training import build_pipeline, train_model


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    features, labels = load_dataset()
    x_train, _, y_train, _ = split_data(features, labels, 0.2, 42)
    selected = select_features(x_train, y_train, 42)
    model = train_model(build_pipeline(42), x_train[selected], y_train)
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    save_model(model, path)
    return path


@pytest.fixture
def sample() -> dict[str, float]:
    """First dataset row, limited to the fields the API accepts."""
    from production_app.schemas import PredictionRequest

    features, _ = load_dataset()
    names = [field.alias for field in PredictionRequest.model_fields.values()]
    return {name: float(features.iloc[0][name]) for name in names}
