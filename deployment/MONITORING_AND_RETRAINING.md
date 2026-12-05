
# Monitoring and Retraining Guide

## 1. Overview

The monitoring and retraining implementation supports the reliability and maintainability of the predictive maintenance application.

Operational monitoring tracks prediction requests, API performance, sensor quality and distribution changes.

The automated retraining pipeline supports controlled classifier updates when new labelled engine histories become available.

## 2. Monitoring Architecture

```text
FastAPI Prediction Service
             |
      SQLite Prediction Logs
             |
       Monitoring Module
             |
    System Monitoring Dashboard
```

### Implementation files

| File | Responsibility |
|---|---|
| `deployment/prediction_log.py` | Persistent prediction logging |
| `deployment/monitoring.py` | API statistics, sensor checks and drift detection |
| `app/pages/2_System_Monitoring.py` | Monitoring visualization |
| `deployment/retraining.py` | Candidate training and evaluation |
| `deployment/retrain_scheduler.py` | Periodic retraining checks |
| `deployment/model_activation.py` | Approved model activation |
| `deployment/rollback.py` | Model rollback |

## 3. Prediction Logging

Prediction requests are recorded in a persistent SQLite database under the `runtime/` directory.

Logged information supports operational analysis and prediction traceability, including:

- Request timestamp.
- Engine identifier and current cycle.
- HTTP response status.
- Request latency.
- Failure probability and predicted class.
- Maintenance alert.
- Model name and version.
- Sensor observations.

Automated tests use a temporary prediction database.

Existing operational records are preserved, including historical records that may contain older automated test requests.

## 4. API Reliability Monitoring

The monitoring dashboard analyzes the latest 500 logged requests.

The monitored indicators include:

| Indicator | Description |
|---|---|
| Request count | Number of requests in the monitoring window |
| Successful requests | Requests completed successfully |
| Validation errors | Invalid prediction requests |
| Server errors | Requests resulting in server-side errors |
| Success rate | Proportion of successful requests |
| Average latency | Mean request processing time |
| P95 latency | 95th percentile of request processing time |
| Maintenance alerts | Predictions requiring maintenance attention |
| Alert rate | Proportion of successful predictions generating alerts |

These indicators support identification of API failures, input validation problems and potential performance degradation.

## 5. Sensor Data Quality

Incoming sensor observations are compared with the training reference over the same observed operating-cycle range. The reference contains 16,561 observations from 80 training engines; validation engines are excluded.

Values outside the cycle-matched historical range are reported as potential data-quality or operating-condition changes. An out-of-range observation does not necessarily indicate an invalid sensor reading or equipment failure.

## 6. Data Drift Detection

Sensor distribution changes are monitored using the two-sample Kolmogorov-Smirnov statistic. To avoid treating many cycles from one engine as independent fleet observations, each engine contributes one median sensor value over the observed cycle range. The reference is restricted to the same cycle range before per-engine medians are compared.

### Monitoring configuration

| Parameter | Value |
|---|---:|
| Recent request window | 500 |
| Minimum unique observations | 50 |
| Minimum independent engines | 10 |
| KS drift threshold | 0.20 |

Drift is evaluated only when both the observation and independent-engine minimums are met. A single-engine replay is therefore reported as **Insufficient data** for fleet-level drift; normal within-engine degradation is not automatically labelled as fleet-wide input drift.

### Interpretation

| Status | Meaning |
|---|---|
| Insufficient data | Fewer than 50 unique observations or fewer than 10 independent engines are available |
| No drift detected | Per-engine median KS statistic is below 0.20 |
| Drift detected | Per-engine median KS statistic is at least 0.20 |

The threshold is an operational monitoring rule rather than proof of statistically significant model degradation. Repeated engine-cycle observations are deduplicated before engine-level summaries are calculated.

Detected drift indicates that recent fleet-level sensor distributions differ from the cycle-matched training reference. It does not automatically establish reduced prediction accuracy.

## 7. Model Performance Monitoring

Offline classification performance is evaluated using precision, recall, F1-score and ROC-AUC.

RUL regression is evaluated using MAE, RMSE and NASA score.

During deployment, predicted failure probabilities and maintenance alerts are monitored.

Actual live classification performance requires confirmed failure outcomes matched to historical predictions.

This outcome-matching functionality is not currently implemented. Consequently, operational prediction statistics must not be interpreted as measured live accuracy, precision or recall.

The recorded sensor replay demonstrates inference behavior and monitoring functionality without providing new operational failure outcomes.

## 8. Automated Retraining

### 8.1 Scheduling

The retraining scheduler runs as a dedicated Docker service.

It checks the incoming data directory every 60 seconds by default.

The interval can be configured using the `RETRAIN_INTERVAL_SECONDS` environment variable.

When no eligible data is available, the scheduler reports that no new labelled engine data is available.

### 8.2 Incoming data requirements

New labelled engine histories must be provided as CSV files in:

`runtime/incoming/`

Each batch must contain:

- All 26 raw C-MAPSS sensor-data columns, shared by FD001 and FD003.
- An additional `failure_observed` column.
- At least 10 new engines.
- Integer engine identifiers greater than 100.
- Consecutive cycle histories starting at cycle 1.
- At least 32 cycles per engine.
- Finite numerical sensor observations.
- Confirmed failure at the final cycle of each engine.

The `failure_observed` value must be 0 before failure and 1 at the final cycle.

Previously processed engine identifiers must not be reused.

Refer to [Dataset Documentation](../data/README.md) for additional information.

### 8.3 Retraining workflow

```text
New Labelled Engine Histories
              |
        Data Validation
              |
      Feature Engineering
              |
       Failure Labelling
              |
       Engine-Based Split
         /            \
    Training        Evaluation
      (70%)            (30%)
         |               |
Historical Training      |
         |               |
    Candidate Model      |
         |               |
         +-------+-------+
                 |
       Champion Comparison
                 |
        MLflow Registration
                 |
        Promotion Decision
           /           \
       Qualified    Not Qualified
           |             |
     Update Champion  Keep Champion
```

The original feature engineering pipeline and 30-cycle failure target are reused during candidate training.

New engine histories are separated into training and evaluation partitions to avoid engine-level leakage.

The candidate is trained using the historical training partition and the new training engines.

Both the candidate and current champion are evaluated on the same held-out new engines.

The original RUL regression model remains unchanged.

## 9. Model Promotion

A candidate qualifies for promotion when all of the following conditions are satisfied:

1. Candidate F1-score is higher than champion F1-score.
2. Candidate recall is at least 0.85.
3. Candidate recall is no lower than champion recall.

Both models are evaluated using the existing classification threshold.

Candidate models, parameters and evaluation metrics are registered in MLflow.

A qualifying candidate receives the `champion` alias. Otherwise, the existing champion remains approved for deployment.

## 10. Automatic Model Activation

The FastAPI service checks the MLflow champion alias every 30 seconds.

When the registered champion changes, the inference service attempts to load the approved classifier and its configuration.

The existing inference service remains available if loading the new model fails.

This allows approved model updates without requiring a manual API restart.

## 11. Model Rollback

The rollback utility restores the champion alias to a specified registered model version.

Example command:

```powershell
python -m deployment.rollback 1
```

Before executing a rollback:

1. Review the available versions in MLflow.
2. Select a previously approved and compatible model version.
3. Confirm the selected version contains the required configuration.
4. Execute the rollback command.
5. Verify the champion alias and API health status.

The API periodically checks for model version changes and activates the selected version.

The rollback command modifies the active model designation and should only be executed when restoration is required.

## 12. Retraining Data Storage

| Directory | Purpose |
|---|---|
| `runtime/incoming/` | New labelled data awaiting processing |
| `runtime/retraining/processed/` | Completed retraining batches |
| `runtime/retraining/rejected/` | Rejected input batches |

Processed data is archived to support traceability and prevent engine identifier reuse.

Rejected batches are retained for inspection.

Unexpected retraining failures retain incoming data for subsequent retry.

## 13. Operational Commands

Check the retraining scheduler logs:

```powershell
docker compose logs --tail=50 retraining
```

Check the prediction service logs:

```powershell
docker compose logs --tail=50 api
```

Check service status:

```powershell
docker compose ps
```

Review experiments, candidate versions and the champion alias at:

http://localhost:5000

Access operational monitoring through the System Monitoring page at:

http://localhost:8501

## 14. Verification and Limitations

The monitoring implementation has been tested for API statistics, sensor drift behavior and reference dataset selection.

Existing retraining unit tests verify incoming data validation and promotion criteria.

The automated retraining lifecycle was validated using 100 NASA C-MAPSS FD003 engines. The scheduler detected the labelled data, trained and registered a new candidate, and automatically promoted version 2 following improved F1-score and recall. The prediction API activated version 2. Rollback to version 1 and subsequent restoration of version 2 were also verified.

This validation used additional simulated engine histories rather than newly collected industrial data. Real-world retraining performance remains unverified.

Historical FD001 observations must not be presented as newly collected industrial data.

Detected sensor drift does not automatically trigger retraining. New validated and labelled engine histories are required.

The implementation provides operational monitoring and a controlled model update mechanism, while real-world performance validation remains dependent on additional confirmed failure data.

## 15. Additional FD001 Evaluation and Future Retraining Safeguard

### 15.1 Post-Retraining Performance Evaluation

Following the FD003 retraining experiment, an additional evaluation compared the original champion (version 1) with the promoted classifier (version 2) on FD001 data.

| FD001 Evaluation | V1 F1 | V2 F1 | V1 Recall | V2 Recall |
|---|---:|---:|---:|---:|
| Original validation (20 engines) | 0.9349 | 0.9257 | 0.9500 | 0.9548 |
| Official test (100 engines) | 0.9412 | 0.9804 | 0.9600 | 1.0000 |
| Recorded sensor replay | 0.8321 | 0.8679 | 0.8434 | 0.9006 |

Version 2 showed a small decrease in FD001 validation F1 (0.0092), while validation recall improved. It also achieved higher F1 and recall on the official FD001 test set and recorded sensor replay.

These results provide evidence that version 2 did not suffer broad performance degradation on the evaluated FD001 data. However, they do not guarantee performance on future engines. The official test results were examined after promotion for diagnostic purposes and were not used in the promotion decision.

### 15.2 Experimental Non-Regression Safeguard

The existing automated promotion gate evaluates the champion and candidate on held-out FD003 engines but does not explicitly protect performance on the original FD001 distribution.

To investigate this limitation, an additional non-regression condition was implemented and tested in an isolated CLEAN_TEST_GATE environment.

The experimental condition required:
- FD003 improvement according to the existing promotion criteria.
- FD001 validation recall no lower than the current champion.
- FD001 validation F1 decrease no greater than 0.01 in absolute terms.

The isolated retraining experiment successfully executed with the additional condition.

However, the 0.01 tolerance was selected after observing the performance difference between versions 1 and 2. Therefore, the experiment demonstrates technical feasibility but does not independently validate this tolerance for future retraining scenarios.

**This experimental safeguard was not merged into the submitted implementation.**

### 15.3 Proposed Future Improvement

Future work should introduce a validated FD001 non-regression check alongside the existing FD003 improvement criteria.

The acceptable performance margin should be established using repeated engine-grouped validation experiments and operational requirements, rather than selected from a single observed model comparison.

This would provide stronger protection against degradation on previously learned operating conditions while allowing beneficial model updates.
