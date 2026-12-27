"""Pydantic request and response models for the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def _to_feature_name(field_name: str) -> str:
    """Map a Python field name to the dataset column name."""
    return field_name.replace("_", " ")


class PredictionRequest(BaseModel):
    """One observation with the selected features used in training."""

    model_config = ConfigDict(
        alias_generator=_to_feature_name,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    mean_radius: float = Field(gt=0)
    mean_texture: float = Field(ge=0)
    mean_area: float = Field(gt=0)
    mean_concave_points: float = Field(ge=0)
    radius_error: float = Field(ge=0)
    area_error: float = Field(ge=0)
    compactness_error: float = Field(ge=0)
    worst_radius: float = Field(gt=0)
    worst_texture: float = Field(ge=0)
    worst_perimeter: float = Field(gt=0)
    worst_area: float = Field(gt=0)
    worst_smoothness: float = Field(ge=0)
    worst_concavity: float = Field(ge=0)
    worst_concave_points: float = Field(ge=0)
    worst_symmetry: float = Field(ge=0)


class PredictionResponse(BaseModel):
    predicted_class: Literal[0, 1]
    class_label: str


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
