"""API success and error cases."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from production_app import api


def make_client(monkeypatch: pytest.MonkeyPatch, path: Path) -> TestClient:
    monkeypatch.setattr(api, "settings", replace(api.settings, model_path=path))
    return TestClient(api.app)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> Iterator[TestClient]:
    with make_client(monkeypatch, model_path) as test_client:
        yield test_client


def test_health_when_model_is_loaded(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_predict_valid_input(client: TestClient, sample: dict[str, float]) -> None:
    response = client.post("/predict", json=sample)

    assert response.status_code == 200
    assert response.json() == {"predicted_class": 0, "class_label": "malignant"}


@pytest.mark.parametrize(
    "change",
    [
        {"mean radius": None},
        {"mean radius": "abc"},
        {"mean radius": -1},
        {"unknown feature": 1},
    ],
)
def test_predict_rejects_bad_values(
    client: TestClient, sample: dict[str, float], change: dict
) -> None:
    response = client.post("/predict", json=sample | change)

    assert response.status_code == 422


def test_predict_rejects_missing_feature(
    client: TestClient, sample: dict[str, float]
) -> None:
    del sample["mean radius"]

    assert client.post("/predict", json=sample).status_code == 422


def test_missing_model_returns_503(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sample: dict[str, float]
) -> None:
    with make_client(monkeypatch, tmp_path / "missing.joblib") as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=sample).status_code == 503
