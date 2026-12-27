"""FastAPI application: /health and /predict."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from production_app.config import settings
from production_app.data import get_class_names
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import load_model, predict_from_features
from production_app.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the saved pipeline once, when the server starts."""
    setup_logging()
    app.state.model = None
    app.state.class_names = get_class_names()
    try:
        model = load_model(settings.model_path)
        expected = [f.alias for f in PredictionRequest.model_fields.values()]
        if list(model.feature_names_in_) != expected:
            raise ValueError("Model features do not match the API schema")
        app.state.model = model
    except Exception:
        # The API still starts so that /health can report the problem.
        logger.exception("Could not load the model")
    yield


app = FastAPI(title="Breast Cancer Classifier API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 with field and reason, without echoing the input back."""
    errors = [
        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
        for e in exc.errors()
    ]
    logger.warning("Invalid request: %d validation error(s)", len(errors))
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health(response: Response) -> HealthResponse:
    if app.state.model is None:
        response.status_code = 503
        return HealthResponse(status="unhealthy", model_loaded=False)
    return HealthResponse(status="healthy", model_loaded=True)


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(payload: PredictionRequest) -> PredictionResponse:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available")
    try:
        label = predict_from_features(model, payload.model_dump(by_alias=True))
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    return PredictionResponse(
        predicted_class=label, class_label=app.state.class_names[label]
    )
