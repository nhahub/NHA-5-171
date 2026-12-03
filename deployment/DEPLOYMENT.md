
# Deployment Guide

## 1. Overview

The predictive maintenance system provides failure prediction and Remaining Useful Life (RUL) estimation for turbofan engines using NASA C-MAPSS FD001 sensor data.

The application uses FastAPI for model serving, Streamlit for visualization, MLflow for experiment tracking and model version management, and Docker Compose for local deployment.

The deployed models are:

| Component | Model |
|---|---|
| Failure classification | Tuned XGBoost classifier |
| Remaining Useful Life | XGBoost regressor |
| Failure prediction horizon | 30 operating cycles |
| Classification threshold | 0.31 |
| Engineered features | 138 |
| RUL cap | 125 cycles |

## 2. System Architecture

```text
Recorded FD001 Sensor Readings
              |
      Streamlit Dashboard
              |
        FastAPI Service <------- MLflow Model Registry
              |                           |
       Feature Engineering          Champion Classifier
              |
    XGBoost Classification + RUL
              |
      Predictions and Alerts
              |
      SQLite Prediction Logs
              |
     System Monitoring Dashboard
```

The application reuses the original feature engineering pipeline to maintain consistency between model development and deployment.

## 3. Prerequisites

- Python 3.12
- Git
- Docker Desktop with Docker Compose
- Original FD001 dataset
- Saved models and model configuration
- Historical model evaluation tables

The reference Windows development environment uses Python 3.12.10.

## 4. Environment Setup

Open a terminal in the project root.

Create and activate a virtual environment using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the recorded development dependencies:

```powershell
python -m pip install -r requirements-lock.txt
```

Verify dependency compatibility:

```powershell
python -m pip check
```

Ensure the required datasets, model files and evaluation results are available.

## 5. Docker Deployment

### 5.1 First-time initialization

Build the deployment image and start MLflow:

```powershell
docker compose up -d --build mlflow
```

Check the service status:

```powershell
docker compose ps
```

Once MLflow is healthy, initialize experiment tracking and the model registry:

```powershell
python -m deployment.bootstrap_mlflow
```

The bootstrap script imports saved classification and RUL evaluation results, registers the original selected classifier on a fresh installation and preserves an existing champion.

Start the remaining services:

```powershell
docker compose up -d
```

### 5.2 Starting an existing deployment

After the initial setup, the application can be started using:

```powershell
docker compose up -d
```

### 5.3 Checking service status

```powershell
docker compose ps
```

The deployment consists of four services:

| Service | Responsibility |
|---|---|
| MLflow | Experiment tracking and model registry |
| FastAPI | Model inference and prediction logging |
| Streamlit | Prediction visualization and system monitoring |
| Retraining scheduler | Periodic checks for new labelled data |

### 5.4 Application access

| Application | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI documentation | http://localhost:8000/docs |
| API health check | http://localhost:8000/health |
| MLflow | http://localhost:5000 |

The retraining scheduler runs internally and does not require a public endpoint.

## 6. Prediction API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API and model status |
| POST | `/predict` | Generate failure and RUL predictions |
| GET | `/docs` | Access interactive API documentation |

The prediction endpoint accepts an engine's historical sensor readings.

The API validates incoming data, generates the required features and returns failure probability, predicted class, maintenance alert, maintenance recommendation and estimated remaining useful life.

Model identification and version information support prediction traceability.

The interactive API documentation provides the exact request and response schemas.

## 7. Dashboard Usage

The Streamlit application provides:

- Failure risk visualization.
- Remaining Useful Life estimation.
- Maintenance recommendations.
- Sensor trend visualization.
- Cycle-by-cycle sensor replay.
- System monitoring.

The simulation uses recorded FD001 test-engine readings to demonstrate how predictions change as new observations become available.

Completion of the replay indicates that no further recorded observations are available, not that an engine failure has been observed.

## 8. Persistent Runtime Data

The `runtime/` directory stores generated databases, MLflow artifacts, monitoring records and retraining data.

Runtime files are excluded from version control and should not be deleted during normal operation.

A fresh installation initializes its own runtime storage using the saved project artifacts.

A reproducible FD003 retraining experiment is provided through deployment/prepare_fd003_retraining.py. Dataset preparation and retraining input requirements are described in data/README.md and docs/MONITORING_AND_RETRAINING.md

## 9. Testing

Run the development test suite from the project root with MLflow running and the champion model registered:

```powershell
python -m pytest -q
```

Automated prediction tests use a temporary database to avoid contaminating operational monitoring records.

Docker testing excludes development-only TensorFlow requirements.

## 10. Troubleshooting

| Issue | Recommended action |
|---|---|
| MLflow unavailable | Check Docker service status and MLflow logs |
| Champion model missing | Run the bootstrap script after MLflow becomes healthy |
| API unavailable | Check API logs and model loading |
| Dashboard cannot connect | Verify that the prediction API is running |
| Port already in use | Stop the conflicting local application |
| No retraining data available | Normal behavior when no new labelled engine histories exist |
| Insufficient drift samples | Collect additional sensor observations |

Inspect container logs using:

```powershell
docker compose logs --tail=100
```

## 11. Stopping the Application

```powershell
docker compose down
```

The persistent runtime data remains available for subsequent application startup.

## 12. Deployment Scope

The system targets local Docker deployment and demonstrates an integrated predictive maintenance workflow.

Physical industrial IoT integration, cloud-scale infrastructure and production validation using real equipment remain outside the demonstrated deployment scope.
