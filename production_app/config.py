"""Application settings loaded from environment variables (.env supported)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    environment: str
    model_path: Path
    log_level: str
    test_size: float
    random_state: int


def load_settings() -> Settings:
    """Read settings from the environment, falling back to safe defaults."""
    load_dotenv(PROJECT_ROOT / ".env")

    model_path = Path(os.getenv("MODEL_PATH", "models/breast_cancer_model.joblib"))
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    if not 0 < test_size < 1:
        raise ValueError(f"TEST_SIZE must be between 0 and 1, got {test_size}")

    return Settings(
        environment=os.getenv("ENVIRONMENT", "development"),
        model_path=model_path,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        test_size=test_size,
        random_state=int(os.getenv("RANDOM_STATE", "42")),
    )


settings = load_settings()
