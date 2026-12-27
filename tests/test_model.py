"""Model workflow checks."""

from pathlib import Path

import pytest

from production_app.feature_selection import N_FEATURES
from production_app.model_service import (
    ModelNotFoundError,
    load_model,
    predict_from_features,
)


def test_saved_model_predicts_without_retraining(
    model_path: Path, sample: dict[str, float]
) -> None:
    model = load_model(model_path)

    assert len(model.feature_names_in_) == N_FEATURES
    assert list(model.feature_names_in_) == list(sample)
    assert predict_from_features(model, sample) == 0


def test_loading_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelNotFoundError):
        load_model(tmp_path / "missing.joblib")
