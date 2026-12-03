
# Prediction Service and Dashboard

This module provides the deployed predictive maintenance application.

## Components

| File | Purpose |
|---|---|
| `api.py` | FastAPI prediction service |
| `schemas.py` | Request and response validation |
| `dashboard.py` | Interactive prediction dashboard and sensor replay |
| `pages/2_System_Monitoring.py` | System monitoring dashboard |

## Prediction service

The API loads the approved XGBoost classifier from the MLflow
model registry and the saved RUL regression model.

It processes raw engine sensor histories using the original
feature engineering pipeline and returns failure probabilities,
maintenance alerts and estimated remaining useful life.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model status |
| POST | `/predict` | Failure and RUL prediction |
| GET | `/docs` | Interactive API documentation |

## Dashboard

The Streamlit application provides:

- Engine failure risk visualization.
- Maintenance recommendations.
- Remaining useful life estimation.
- Cycle-by-cycle sensor replay.
- API reliability and latency monitoring.
- Sensor range checks and data drift detection.

## Running the application

Initialize MLflow and start the Docker services using the
instructions in the [root README](../README.md).

Access the dashboard at http://localhost:8501 and the API
documentation at http://localhost:8000/docs.

## Local development

With MLflow running and the champion model registered,
start the API from the project root:

```powershell
python -m uvicorn app.api:app --port 8000
```

In a separate terminal with the virtual environment activated:

```powershell
python -m streamlit run app/dashboard.py
```

Stop the corresponding Docker services before starting local
instances on the same ports.

## Documentation

See the [Deployment Guide](../deployment/DEPLOYMENT.md) for
configuration, testing and deployment instructions.
