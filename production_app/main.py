"""Workflow orchestration: calls the other modules, holds no ML details."""

from production_app.config import settings
from production_app.data import get_class_names, load_dataset, split_data
from production_app.evaluation import evaluate_model
from production_app.feature_selection import select_features
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import (
    load_model,
    predict,
    save_feature_names,
    save_model,
)
from production_app.training import build_pipeline, train_model

logger = get_logger(__name__)


def run_training_pipeline() -> dict[str, object]:
    """Load -> split -> baseline -> select features -> retrain -> save."""
    setup_logging()
    features, labels = load_dataset()
    x_train, x_test, y_train, y_test = split_data(
        features, labels, settings.test_size, settings.random_state
    )
    logger.info("Baseline with %d features", x_train.shape[1])
    baseline = train_model(build_pipeline(settings.random_state), x_train, y_train)
    evaluate_model(baseline, x_test, y_test)

    selected = select_features(x_train, y_train, settings.random_state)
    logger.info("Final model with %d features: %s", len(selected), selected)
    model = train_model(
        build_pipeline(settings.random_state), x_train[selected], y_train
    )
    metrics = evaluate_model(model, x_test[selected], y_test)
    save_model(model, settings.model_path)
    save_feature_names(selected, settings.model_path)
    return metrics


def run_prediction_pipeline(values: list[float] | None = None) -> str:
    """Load the saved pipeline and predict, without retraining."""
    setup_logging()
    model = load_model(settings.model_path)
    if values is None:
        features, _ = load_dataset()
        values = features[list(model.feature_names_in_)].iloc[0].tolist()
        logger.info("No values given, using the first dataset row as a sample")
    label = predict(model, values)
    class_name = get_class_names()[label]
    logger.info("Predicted class: %s", class_name)
    return class_name
