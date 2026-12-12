"""Application entry point: ``train`` or ``predict`` the breast cancer model."""

import argparse
import sys

from production_app.logging_config import get_logger, setup_logging
from production_app.main import run_prediction_pipeline, run_training_pipeline
from production_app.model_service import InvalidInputError, ModelNotFoundError

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Breast cancer classifier")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Train, evaluate and save the model")

    predict = subparsers.add_parser("predict", help="Predict with the saved model")
    predict.add_argument(
        "--values",
        type=str,
        default=None,
        help="30 comma-separated feature values. Omit to use a built-in sample.",
    )
    return parser


def parse_values(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    try:
        return [float(item) for item in raw.split(",")]
    except ValueError as exc:
        raise InvalidInputError("--values must be comma-separated numbers") from exc


def main() -> int:
    args = build_parser().parse_args()
    setup_logging()

    try:
        if args.command == "train":
            run_training_pipeline()
        else:
            run_prediction_pipeline(parse_values(args.values))
    except (ModelNotFoundError, InvalidInputError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.exception("Unexpected failure")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
