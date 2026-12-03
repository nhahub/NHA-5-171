
# Data

## Source

NASA Prognostics Center of Excellence, **C-MAPSS turbofan engine degradation simulation**, subset **FD001**
(A. Saxena and K. Goebel, 2008, *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository).
FD001 has one operating condition and one fault mode (high-pressure compressor degradation).

## `raw/`

Put the three original files here (they are not modified by the notebook):

| File | Content |
|---|---|
| `train_FD001.txt` | 100 engines run to failure (20,631 rows) |
| `test_FD001.txt` | 100 engines cut off before failure (13,096 rows) |
| `RUL_FD001.txt` | true remaining useful life of each test engine at its last cycle |

The files have no header; the 26 column names (`unit`, `cycle`, 3 settings, 21 sensors) are added by `src/data.py`.

The test-engine sensor readings are also used by the Streamlit dashboard for the cycle-by-cycle live sensor simulation.


## `experimental/FD003/`

This directory contains the NASA C-MAPSS FD003 training dataset (`train_FD003.txt`), used to validate the automated retraining pipeline.
FD003 contains 100 complete engine trajectories with 24,720 sensor records. Unlike FD001, it includes two fault modes.
FD003 was not used to train the original FD001 classifier. It was introduced as a separate simulated dataset to evaluate automated retraining, model promotion, and rollback.
The preparation script is located at `deployment/prepare_fd003_retraining.py`.
To prepare an FD003 retraining batch, run from the project root:
```powershell
python -m deployment.prepare_fd003_retraining
```
The script converts the dataset into the required labelled format and places it in `runtime/incoming/` for automatic processing by the retraining scheduler.


## `processed/`

Written by the notebook (section 17); do not edit by hand.

| File | Content |
|---|---|
| `train_preprocessed.csv` | all training rows with every engineered feature, the targets (`RUL`, `RUL_capped`, `will_fail_in_30`) and a `split` column (`train` / `validation`, assigned by engine) |
| `test_preprocessed.csv` | all test rows with the engineered features (no labels except through `RUL_FD001.txt`) |
| `test_last_cycle.csv` | the last cycle of each test engine with its official label: the rows used for the final evaluation |
| `feature_groups.json`, `sensor_groups.json` | which columns belong to which feature group, and which sensors are constant / active |

### Training and validation split

| Partition | Engines | Rows |
|---|---:|---:|
| Training | 80 | 16,561 |
| Validation | 20 | 4,070 |
| Total | 100 | 20,631 |

The final classifier uses 138 engineered features and predicts whether an engine will fail within the next
30 operating cycles. The RUL regression target is capped at 125 cycles.

Only the original training partition is used as the reference for sensor drift monitoring and as historical
training data during automated retraining.

## New data for automated retraining

The automated retraining scheduler checks `runtime/incoming/` for new labelled engine histories in CSV format.

Each CSV batch must contain:

- All 26 raw FD001 columns, using the column names defined in `src/config.py`.
- An additional `failure_observed` column.
- At least 10 new engines.
- Integer engine identifiers greater than 100.
- Complete, consecutive cycle histories starting at cycle 1.
- At least 32 cycles per engine.
- Finite numerical values without missing observations.
- Confirmed failure outcomes at the final cycle of each engine.

The `failure_observed` column must contain `0` for all cycles before failure and `1` at the final cycle.
Previously processed engine identifiers must not be reused.

Feature engineering and the 30-cycle failure target are generated automatically by the retraining pipeline.

### Runtime data directories

| Directory | Purpose |
|---|---|
| `runtime/incoming/` | new labelled engine histories awaiting processing |
| `runtime/retraining/processed/` | archived batches that have completed candidate training and evaluation |
| `runtime/retraining/rejected/` | invalid data batches retained for inspection |

These directories are created automatically and are excluded from version control.


Recorded FD001 test-engine histories are used for the dashboard's simulated live sensor stream and are not considered new retraining data.

Automated retraining was validated separately using the NASA C-MAPSS FD003 dataset. The system successfully processed 100 labelled engine histories, trained a new candidate, registered and promoted model version 2, and activated it through the prediction API. Rollback to version 1 and subsequent restoration of version 2 were also verified.

This experiment demonstrates automated retraining with a separate simulated dataset. Retraining with newly collected industrial sensor data has not been demonstrated.

For further details, see the [Monitoring and Retraining Guide](../deployment/MONITORING_AND_RETRAINING.md).
