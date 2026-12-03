"""FastAPI service for predictive maintenance."""
import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from app.schemas import PredictionRequest, PredictionResponse
from deployment.inference import InferenceService
from deployment.model_activation import monitor_model_version
from deployment.prediction_log import (
    initialize_log,
    log_prediction,
)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models, monitoring and model activation."""
    initialize_log()
    app.state.inference = None
    try:
        app.state.inference = InferenceService()
        logger.info(
            "Prediction models loaded successfully."
        )
    except Exception:
        logger.exception(
            "Failed to initialize prediction models."
        )

    # Check periodically for newly approved model versions
    activation_task = asyncio.create_task(
        monitor_model_version(app)
    )
    try:
        yield

    finally:
        activation_task.cancel()
        with suppress(asyncio.CancelledError):
            await activation_task
        app.state.inference = None

app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Engine failure prediction and remaining useful life "
        "estimation using NASA C-MAPSS FD001 sensor data."
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def monitor_prediction_requests(request: Request, call_next):
    """Measure latency and record prediction request outcomes."""
    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)
    start_time = time.perf_counter()
    status_code = 500
    error = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        if status_code == 422:
            error = "Invalid prediction request."
        elif status_code == 503:
            error = "Prediction service unavailable."
        elif status_code >= 400:
            error = f"HTTP error {status_code}."
        return response
    except Exception:
        error = "Unexpected API error."
        raise

    finally:
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000
        prediction = getattr(
            request.state, "prediction", None
        )
        model_name = getattr(
            request.state, "model_name", None
        )
        model_version = getattr(
            request.state, "model_version", None
        )
        try:
            await run_in_threadpool(
                log_prediction,
                prediction=prediction,
                engine_id=getattr(
                    request.state, "engine_id", None
                ),
                current_cycle=getattr(
                    request.state, "current_cycle", None
                ),
                model_name=model_name,
                model_version=model_version,
                latency_ms=latency_ms,
                status_code=status_code,
                error=getattr(
                    request.state, "error", error
                ),
                sensor_readings=getattr(
                    request.state, "sensor_readings", None
                )
            )
        except Exception:
            logger.exception(
                "Failed to write prediction monitoring record."
            )

@app.get("/health")
def health(request: Request):
    """Report whether the prediction service is ready."""
    service = request.app.state.inference

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction models are unavailable."
        )

    return {
        "status": "healthy",
        "model_name": service.config["final_model"],
        "model_version": service.model_version,
        "threshold": service.threshold,
        "failure_horizon": service.config["horizon"]
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    """Generate predictions using the active approved model."""
    request.state.engine_id = payload.engine_id
    request.state.current_cycle = payload.current_cycle
    request.state.sensor_readings = {
        name: value
        for name, value in payload.history[-1].items()
        if name.startswith("sensor_")
    }

    # Preserve the exact model used by this request
    service = request.app.state.inference
    if service is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction service is unavailable."
        )

    request.state.model_name = service.config["final_model"]
    request.state.model_version = service.model_version

    try:
        result = service.predict(payload.history)
        request.state.prediction = result
        return result

    except Exception:
        logger.exception("Prediction failed.")
        request.state.error = "Model inference failed."
        raise HTTPException(
            status_code=500,
            detail="An error occurred during prediction."
        )