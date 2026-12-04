
# AI-Powered Predictive Maintenance for Industrial Equipment

Machine-learning system that reads the sensor history of a turbofan engine and gives an **early warning of failure**:
it predicts whether the engine will fail within the next **30 operating cycles** (core task) and estimates its
**Remaining Useful Life** (secondary task). Built on the public NASA **C-MAPSS FD001** dataset as the team project for
*Project 5, AI & Data Science Track*.

## Highlights

| | Result |
|---|---|
| Final model | Tuned **XGBoost** classifier, 138 engineered features, alert threshold 0.31 |
| Official test set (100 engines, last cycle) | **24 of 25** failing engines caught (recall 0.96), 2 false alarms among 75 healthy engines (precision 0.92), **F1 0.941**, ROC-AUC 0.994 |
| Uncertainty | 95% bootstrap interval over the 100 test engines: F1 0.86-1.00, recall 0.87-1.00 |
| Warning time | On the validation engines every engine is alerted before failure, the first alert at a median of 32.5 cycles before failure |
| RUL regression (secondary) | XGBoost: test MAE 9.5 and RMSE 12.7 cycles, about 3x better than the best rule that uses no sensor data (RMSE 37.8) |
| Leakage control | Engine-grouped cross-validation, features proven to use only past readings, thresholds chosen on out-of-fold predictions, test set used once |
| Deployment | Dockerized FastAPI prediction service and interactive Streamlit dashboard with live sensor replay |
| MLOps | MLflow experiment tracking, model registry, champion version management, monitoring and automated retraining |

## Repository structure

```
├── data/
│   ├── raw/                  original C-MAPSS FD001 files (see data/README.md)
│   └── processed/            cleaned + engineered data written by the notebook
|   └── experimental/
|     └── FD003/              FD003 retraining dataset
├── notebook/
│   └── AI-powered_predictive_maintenance.ipynb    EDA, analysis, modelling, evaluation
├── src/                      reusable pipeline code
│   ├── config.py             constants (seed, 30-cycle horizon, RUL cap, feature windows, columns)
│   ├── data.py               loading and cleaning
│   ├── features.py           causal time-series feature engineering
│   ├── models.py             LSTM sequence builder and architecture
│   ├── evaluation.py         metrics, alert-threshold selection, NASA score
│   └── predictor.py          FailurePredictor: raw sensor history -> probability, alert, RUL
├── models/                   saved models and model_config.json (created by the notebook)
├── app/                      API, dashboard and live sensor simulation
├── deployment/               MLflow, inference, monitoring, retraining and model version management
├── tests/                    automated tests (pytest)
├── reports/
│   ├── figures/              figures produced by the notebook (shown below)
│   ├── demo/                 showing Docker, pytest, dashboard UI, MLflow, monitoring (shown below)
│   ├── tables/               result tables produced by the notebook (CSV)
│   ├── benchmarks/
│   └── retraining/           retraining logs and screenshots
├── runtime/                  generated databases, logs and artifacts (excluded from Git)
├── requirements.txt          development dependencies
├── requirements-lock.txt     pinned Windows development dependencies
├── requirements-docker.txt   CPU-only deployment dependencies
├── requirements-docker-lock.txt    recorded Docker dependency versions
├── Dockerfile
├── compose.yaml
├── .gitignore
├── .dockerignore
└── README.md
```

## Quick start

### Prerequisites

- Python 3.12
- Git
- Docker Desktop with Docker Compose

### Environment setup

```bash
git clone <repository-url>
cd predictive-maintenance
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

Ensure that `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` are available in `data/raw/`
(see [data/README.md](data/README.md)), together with the processed datasets, saved models and evaluation tables.

### Deploy the application

Run the following commands from the project root.

1. Build the deployment image and start the MLflow tracking server:

   ```bash
   docker compose up -d --build mlflow
   ```

2. Check that the MLflow service is healthy:

   ```bash
   docker compose ps
   ```

3. Initialize MLflow with the saved evaluation results and selected classifier:

   ```bash
   python -m deployment.bootstrap_mlflow
   ```

   The initialization script imports historical evaluation results without repeating completed imports,
   registers the selected classifier on a fresh installation and preserves an existing champion model.

4. Start the remaining services:

   ```bash
   docker compose up -d
   ```

5. Check the running services:

   ```bash
   docker compose ps
   ```

### Application access

| Service | Address |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI interactive documentation | http://localhost:8000/deployment |
| FastAPI health check | http://localhost:8000/health |
| MLflow experiment tracking and model registry | http://localhost:5000 |
| Automated retraining scheduler | Internal Docker service |

The application uses the saved models, so rerunning the training notebook is not required for deployment.

### Reproduce model development

To reproduce the original machine learning experiments:

1. Put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` into `data/raw/` (see `data/README.md`).
2. Open `notebook/AI-powered_predictive_maintenance.ipynb` with Jupyter and **Run All**.
   A full run takes about an hour on a laptop CPU (the LSTM grid search and the Random Forest search dominate).
   Set `QUICK_RUN = True` in the setup cell for a ~10 minute smoke test with small searches.
3. Initialize MLflow and run the tests using the instructions above.

Predicting from raw sensor readings after the notebook has run:

```python
import pandas as pd
from src.config import ALL_COLS
from src.data import load_fd001
from src.predictor import FailurePredictor

_, test, _ = load_fd001("data/raw")
predictor = FailurePredictor("models")

history = test[test["unit"] == 1][ALL_COLS]          # raw readings of one engine up to the current cycle
print(predictor.predict(history))                    # {'probability': ..., 'threshold': 0.31, 'alert': ..., 'members': {...}}
print(predictor.predict_rul(history))                # estimated remaining cycles (capped at 125)
```

## Method

**Data.** NASA C-MAPSS FD001: 100 training engines run to failure, 100 test engines cut off before failure
(true RUL given), 21 sensors and 3 operating settings, one operating condition and one fault mode
(high-pressure compressor degradation). Six sensors and one setting are constant and dropped, leaving 15 active sensors.

**Target.** `will_fail_in_30 = RUL <= 30` (about 15% of the training rows). For regression, RUL is capped at 125 cycles.

**Evaluation protocol.** The 100 training engines are split **by engine** into 80 for fitting/tuning (5-fold
engine-grouped cross-validation) and 20 for validation; the 100 official test engines are evaluated once, at their last
cycle. The alert threshold of every model is chosen on its out-of-fold predictions (highest F1 with recall >= 0.85), so
validation and test scores are not tuned on.

### 1. Exploration

Sensors are flat early in life and bend in the last ~100 cycles; the degradation heatmap shows each sensor's mean
z-score against the engine's own healthy baseline by cycles left before failure. IQR outliers are end-of-life
degradation, not errors, so they are kept (the one exception is the two-valued `sensor_6`).

![Sensor behaviour as failure approaches](reports/figures/eda_sensor_trend_vs_rul.png)
![Degradation heatmap](reports/figures/degradation_heatmap.png)

### 2. Time-series analysis and PCA

After removing the trend, the sensors show **no cyclical component** (residual autocorrelation inside the noise
band, periodogram peak-to-mean 1.2-1.3): they are a slow degradation trend plus noise. PCA shows that 10 of the
15 sensors' components are needed for 95% of the variance, and **PC1 (60% of the variance) correlates -0.83 with RUL**:
it is the degradation direction. Six independent views (correlation, per-engine trendability, class shift, PCA,
mutual information, signal-to-noise) are combined into a ranking of **key failure indicators**; `sensor_11`,
`sensor_4`, `sensor_7`, `sensor_12` and `sensor_15` lead (pressures and temperatures around the high-pressure compressor).

![Cyclical patterns](reports/figures/cyclical_patterns_acf_spectrum.png)
![PCA](reports/figures/pca_scree_loadings.png)
![Key failure indicators](reports/figures/key_failure_indicators.png)

### 3. Feature engineering

All features use only the current and past readings of one engine (verified by a truncation test in the notebook and in
`tests/test_features.py`). Groups: 10-cycle rolling mean/std, one-cycle difference, 10-cycle slope, reading minus the
engine's own healthy baseline, and frequency-domain features (FFT band energies and spectral centroid over 32 cycles).
Each group is tested by cross-validation: PR-AUC rises from 0.948 (17 raw columns) to 0.979 with all groups and 0.985
when `cycle` is added. The frequency group is the clearest single contributor (removing it lowers PR-AUC from 0.979
to 0.969).

![Feature group ablation](reports/figures/feature_group_ablation.png)

### 4. Class imbalance

Class weights, random undersampling and SMOTE were compared inside the cross-validation folds. They are practically
equivalent for tree models at 15% positives (XGBoost PR-AUC 0.984-0.985 for all four strategies), so the final model uses no resampling.

![Imbalance strategies](reports/figures/imbalance_strategies.png)

### 5. Models and optimisation

Random Forest and XGBoost were tuned with randomized search and the LSTM (windows of 30-50 cycles) with a grid search,
all with the same engine-grouped folds. Soft-voting and stacking ensembles were also evaluated.

| Model | CV F1 | Validation precision | Validation recall | Validation F1 | Validation ROC-AUC | **Test F1** |
|---|---|---|---|---|---|---|
| Random Forest (tuned) | 0.920 | 0.960 | 0.919 | 0.939 | 0.997 | 0.898 |
| **XGBoost (tuned), final** | 0.934 | 0.920 | 0.950 | 0.935 | 0.997 | **0.941** |
| LSTM | 0.923 | 0.930 | 0.884 | 0.907 | 0.995 | 0.939 |
| Ensemble: soft vote | 0.934 | 0.958 | 0.913 | 0.935 | 0.997 | 0.939 |
| Ensemble: stacking | 0.936 | 0.919 | 0.945 | 0.932 | 0.997 | 0.962 |

The models make largely the same mistakes (out-of-fold correlation 0.85-0.92), so the ensembles add little: stacking
beats XGBoost in cross-validation by only 0.0025 F1, below the 0.01 required to justify a more complex model. With 100
test engines (25 failing) one engine moves recall by 4 points, so differences between the models on the test column are
within noise; the final model was chosen on cross-validation, not on test.

![Model comparison](reports/figures/model_comparison_validation.png)

### 6. Final evaluation and error analysis

On the test set the final model misses 1 of 25 failing engines and raises 2 false alarms. On the validation engines the
misses sit at the edge of the 30-cycle window (alert rate 100% in the last 20 cycles, 84.5% for 21-30 cycles left) and
are concentrated in a few engines.

![Test confusion matrix](reports/figures/confusion_test_final.png)
![Error analysis](reports/figures/error_analysis_validation.png)

The rolling means carry most of the model importance; sensors 17, 3, 11, 15 and 2 are the most used.

![Feature importance](reports/figures/feature_importance.png)

### 7. Remaining useful life (secondary task)

![RUL regression](reports/figures/rul_regression.png)

XGBoost reaches MAE 9.5 and RMSE 12.7 cycles on the test engines (NASA score 204), against RMSE 37.8 for the best
rule that uses no sensor data.

## Deployment and MLOps

### 1. System architecture

The selected classification and regression models are integrated into a local, Dockerized predictive maintenance
system that reuses the original data-processing and feature engineering pipeline.

```
Recorded FD001 Sensor Data
            |
     Streamlit Dashboard
            |
       FastAPI Service <---------- MLflow Model Registry
            |                              |
     Feature Engineering             Champion Model
            |
   XGBoost Classification + RUL
            |
     Predictions and Alerts
            |
     SQLite Prediction Logs
            |
     System Monitoring Dashboard
```

The application consists of four Docker services:

| Service | Responsibility |
|---|---|
| `mlflow` | Experiment tracking, model artifacts and model registry |
| `api` | Sensor history validation, feature engineering and model inference |
| `dashboard` | Predictions, maintenance alerts, sensor replay and system monitoring |
| `retraining` | Periodic checks for new labelled data, candidate training and model promotion |

The services share a persistent `runtime/` directory for databases, prediction logs, model artifacts and retraining data.

### 2. Prediction API

FastAPI provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API and model status |
| POST | `/predict` | Predict failure risk and remaining useful life from engine sensor history |
| GET | `/deployment` | Interactive API documentation |

**Deployment and API Health Verification:**
![Docker Services and Health Check](reports/demo/terminal_docker_stats_and_health.png)

The API applies the original causal feature engineering pipeline to raw sensor histories and generates:

- Failure probability within the next 30 operating cycles.
- Predicted failure class and maintenance alert.
- Maintenance recommendation.
- Estimated remaining useful life.
- Model identification and version information.

### 3. Interactive dashboard and sensor simulation

The Streamlit dashboard presents failure risk, remaining useful life, maintenance recommendations and sensor trends.

The live sensor simulation replays recorded FD001 test-engine readings cycle by cycle, allowing users to observe
how predictions change as additional sensor observations become available.

The replay demonstrates the behaviour of a live prediction system without requiring physical industrial IoT equipment.

**Dashboard Overview (Low Risk):**
![Dashboard Engine 027 Low Risk](reports/demo/dashboard_engine_027_low_risk.png)

**Maintenance Alert Triggered (High Risk):**
![Dashboard Engine 035 High Risk](reports/demo/dashboard_engine_035_high_risk.png)

**Sensor Trend Analysis:**
![Sensor Trends](reports/demo/dashboard_sensor_trends.png)

### 4. MLflow experiment tracking and model registry

MLflow stores historical classification and RUL evaluation results, model parameters, metrics and artifacts.

| Setting | Value |
|---|---|
| Experiment | `predictive-maintenance-fd001` |
| Registered classifier | `fd001-failure-30-xgboost` |
| Production model alias | `champion` |
| Initial model | Tuned XGBoost classifier |
| Classification threshold | 0.31 |
| Failure prediction horizon | 30 cycles |
| Number of engineered features | 138 |

The FastAPI service uses the registered champion classifier together with the saved XGBoost RUL regression model.

The bootstrap script supports initialization on a fresh installation while preserving existing MLflow records and
the champion alias.

**MLflow Model Registry (Champion Alias):**
![MLflow Model Registry](reports/demo/mlflow_model_registry.png)

**MLflow Experiment Tracking (Versions):**
![MLflow Experiments](reports/demo/mlflow_experiments_models_list.png)

### 5. Monitoring

Prediction requests are logged in SQLite and displayed through the System Monitoring dashboard.

The monitoring implementation includes:

- API request counts, HTTP response status and success rates.
- Average and percentile-based response latency.
- Failure probabilities and maintenance alert rates.
- Sensor range checks against the original training data.
- Distribution drift detection using the Kolmogorov-Smirnov statistic.
- Monitoring alerts for detected data-quality and distribution changes.

Automated tests use a separate temporary prediction database to avoid contaminating operational monitoring records.

**System Monitoring Dashboard:**
![Monitoring Overview](reports/demo/monitoring_service_overview.png)
![API Latency and Outcomes](reports/demo/monitoring_api_latency_and_outcomes.png)
![Request Logs](reports/demo/monitoring_request_logs_table.png)

**Data Drift Detection (KS Statistic):**
![Sensor Drift](reports/demo/monitoring_sensor_drift.png)
![Sensor Drift Table](reports/demo/monitoring_sensor_drift_table.png)

### 6. Automated retraining and model lifecycle

The retraining scheduler periodically checks `runtime/incoming/` for new labelled engine histories.

The workflow validates incoming data, applies the original feature engineering and failure target, separates new engines
into training and evaluation partitions, trains an XGBoost candidate and compares it with the existing champion.

A candidate qualifies for promotion only when it improves the F1-score, achieves the minimum recall target of 0.85
and does not reduce recall relative to the current champion.

MLflow manages candidate versions and the champion alias. The inference service periodically checks for approved
model updates, and rollback functionality allows a previous registered model version to be restored.

The RUL regression model remains unchanged during classifier retraining.

Automated retraining was successfully validated using NASA C-MAPSS FD003 simulated data. The scheduler detected and processed 100 labelled engine histories, trained an XGBoost candidate, and registered version 2 in MLflow. F1-score improved from 0.9033 to 0.9489, and recall increased from 0.8634 to 0.9774 on held-out FD003 data. Version 2 was automatically promoted and activated by the API. Rollback to version 1 and subsequent restoration of version 2 were also verified.

**Model Behavior and Failure Probability Distribution:**
![Model Monitoring](reports/demo/monitoring_model_behavior.png)

## Testing

Run the complete development test suite from the project root with MLflow running and the champion model registered:

```bash
python -m pytest -q
```

Run the deployment-compatible tests inside the Docker environment:

```bash
docker compose exec api python -m pytest -q --ignore=tests/test_models.py --ignore=tests/test_predictor.py --ignore=tests/test_model_integration.py
```
Tests requiring TensorFlow or the original multi-model prediction pipeline are executed in the Windows development environment.

The Windows development environment includes TensorFlow for offline LSTM development. TensorFlow is excluded
from the CPU-only deployment image because the deployed classification and regression models use XGBoost.

The automated tests cover data loading, preprocessing, causal feature engineering, model evaluation,
prediction API validation, model integration, monitoring and retraining logic.

**Local Test Suite (49 passed):**
![Local Pytest](reports/demo/terminal_pytest_local_results.png)

**Docker Test Suite (39 passed):**
![Docker Pytest](reports/demo/terminal_pytest_docker_results.png)

## Reproducibility

- One seed (`SEED = 42`, `src/config.py`) drives every random operation. Tree-model results reproduce with the same library versions; the LSTM can differ slightly between machines.
- The reference run used Python 3.12, NumPy 2.4 and pandas 3.0. The development environment uses Python 3.12.10, with dependencies recorded in `requirements.txt` and pinned versions in `requirements-lock.txt`.
- The CPU-only Docker environment uses `requirements-docker.txt`, with installed dependency versions recorded in `requirements-docker-lock.txt`.
- `tests/` checks the data loader, the cleaning rules, that features never use future readings, the LSTM sequence builder, the threshold logic and the predictor.
- MLflow initialization reuses the saved evaluation results and selected classifier without requiring model retraining.
- Runtime databases, logs and model artifacts are generated locally and excluded from version control.

## Limitations

- FD001 is simulated data with a single operating condition and a single fault mode. Automated retraining was validated using the separate FD003 dataset, but performance on real equipment or the FD002 and FD004 subsets has not been demonstrated.
- The test set has only 100 engines, so test metrics carry wide confidence intervals (see Highlights).
- The 30-cycle label is a sharp boundary on a continuous process: most remaining errors are engines a few cycles either side of it.
- The first alert comes about 32 cycles before failure on average; the model gives timely warning, not early warning.
- `cycle` improves cross-validation slightly but gets almost no model importance, so its benefit should be re-checked on other engines.
- The live sensor stream is simulated using recorded FD001 readings rather than a physical industrial IoT connection.
- Operational monitoring tracks API reliability, prediction behaviour, sensor ranges and data drift. Live classification performance requires confirmed failure outcomes and prediction-outcome matching.
- Historical monitoring records may include earlier automated test requests.
- Automated retraining, model registration, promotion, API activation, rollback and restoration were successfully validated using labelled simulated FD003 data. Retraining with newly collected industrial sensor data has not been demonstrated.
- The application targets local Docker deployment rather than a production-scale industrial infrastructure.

## Technical documentation

- [Dataset Documentation](data/README.md)
- [Deployment Guide](deployment/DEPLOYMENT.md)
- [Monitoring and Retraining Guide](deployment/MONITORING_AND_RETRAINING.md)
- [Application Documentation](app/README.md)
- [Dataset Exploration Report](reports/1.Dataset_Exploration_Report.pdf)
- [Advanced Analysis Report](reports/2.Advanced_Analysis_Report.pdf)
- [Model Evaluation Report](reports/3.Model_Evaluation_Report.pdf)
- [MLOps Report](reports/4.MLOps_Report.pdf)
- [Final Report](reports/Team171_Final_Report.pdf)
- [Final Presentation](reports/Team171_Final_Presentation.pdf)

## Stopping the application

```bash
docker compose down
```

The contents of `runtime/` are preserved when the Docker services are stopped or removed.

## Team

| Member | Responsibility |
|---|---|
| Malak Mohamed Elsaid | Project coordination and data engineering |
| Sandra Sameh Saad | Data analysis and feature engineering |
| Razan Ahmed Ramadan | Machine learning |
| Dareen Mohamed Elsayed | Time series and evaluation |
| Jana Ahmed Farouk | Deployment and MLOps |

## Roadmap

- [x] Milestone 1: data collection, exploration, preprocessing
- [x] Milestone 2: advanced analysis and feature engineering
- [x] Milestone 3: model development and optimisation
- [x] Milestone 4: FastAPI service, Streamlit dashboard, MLflow tracking, Docker, monitoring and retraining
- [x] Milestone 5: final report and presentation (`reports/`)

## Data citation

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
