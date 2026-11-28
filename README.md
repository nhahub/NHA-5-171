# AI-Powered Predictive Maintenance for Industrial Equipment

Machine-learning system that reads the sensor history of a turbofan engine and gives an **early warning of failure**:
it predicts whether the engine will fail within the next **30 operating cycles** (core task) and estimates its
**Remaining Useful Life** (secondary task). Built on the public NASA **C-MAPSS FD001** dataset as the team project for
*Project 5, AI & Data Science Track*.

> **Status:** Milestones 1-3 (data, analysis, modelling) are complete in the notebook. Deployment and monitoring
> (Milestone 4, `app/`) and the final report and presentation (Milestone 5) are in progress.

## Highlights

| | Result (reference run) |
|---|---|
| Final model | Tuned **XGBoost** classifier, 138 engineered features, alert threshold 0.31 |
| Official test set (100 engines, last cycle) | **24 of 25** failing engines caught (recall 0.96), 2 false alarms among 75 healthy engines (precision 0.92), **F1 0.941**, ROC-AUC 0.994 |
| Uncertainty | 95% bootstrap interval over the 100 test engines: F1 0.86-1.00, recall 0.87-1.00 |
| Warning time | On the validation engines every engine is alerted before failure, the first alert at a median of 32.5 cycles before failure |
| RUL regression (secondary) | XGBoost: test MAE 9.5 and RMSE 12.7 cycles, about 3x better than the best rule that uses no sensor data (RMSE 37.8) |
| Leakage control | Engine-grouped cross-validation, features proven to use only past readings, thresholds chosen on out-of-fold predictions, test set used once |

## Repository structure

```
predictive-maintenance/
├── data/
│   ├── raw/                  original C-MAPSS FD001 files (see data/README.md)
│   └── processed/            cleaned + engineered data written by the notebook
├── notebook/
│   └── predictive_maintenance_milestones_1_3.ipynb    EDA, analysis, modelling, evaluation (Milestones 1-3)
├── src/                      reusable pipeline code
│   ├── config.py             constants (seed, 30-cycle horizon, RUL cap, feature windows, column names)
│   ├── data.py               loading and cleaning
│   ├── features.py           causal time-series feature engineering
│   ├── models.py             LSTM sequence builder and architecture
│   ├── evaluation.py         metrics, alert-threshold selection, NASA score
│   └── predictor.py          FailurePredictor: raw sensor history -> probability, alert, RUL
├── models/                   saved models and model_config.json (created by the notebook)
├── app/                      API and dashboard (Milestone 4)
├── tests/                    automated tests (pytest)
├── reports/
│   ├── figures/              figures produced by the notebook (shown below)
│   └── tables/               result tables produced by the notebook (CSV)
├── requirements.txt
└── README.md
```

## Quick start

```bash
git clone <repository-url>
cd predictive-maintenance
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` into `data/raw/` (see `data/README.md`).
2. Open `notebook/predictive_maintenance_milestones_1_3.ipynb` with Jupyter and **Run All**.
   A full run takes about an hour on a laptop CPU (the LSTM grid search and the Random Forest search dominate).
   Set `QUICK_RUN = True` in the setup cell for a ~10 minute smoke test with small searches.
3. Run the tests: `pytest` (the model test is skipped until step 2 has created `models/`).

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

## Reproducibility

- One seed (`SEED = 42`, `src/config.py`) drives every random operation. Tree-model results reproduce with the same library versions; the LSTM can differ slightly between machines.
- The reference run used Python 3.12, NumPy 2.4 and pandas 3.0. `requirements.txt` gives minimum versions; for a stricter setup run `pip freeze > requirements.lock` after a successful run.
- `tests/` checks the data loader, the cleaning rules, that features never use future readings, the LSTM sequence builder, the threshold logic and (after the notebook has run) the predictor.

## Limitations

- FD001 is simulated data with a single operating condition and a single fault mode; performance on real equipment, or on the other C-MAPSS subsets (FD002-FD004), is not demonstrated.
- The test set has only 100 engines, so test metrics carry wide confidence intervals (see Highlights).
- The 30-cycle label is a sharp boundary on a continuous process: most remaining errors are engines a few cycles either side of it.
- The first alert comes about 32 cycles before failure on average; the model gives timely warning, not early warning.
- `cycle` improves cross-validation slightly but gets almost no model importance, so its benefit should be re-checked on other engines.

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
- [ ] Milestone 4: FastAPI service, Streamlit dashboard with live replay, MLflow tracking, Docker, drift monitoring (`app/`)
- [ ] Milestone 5: final report and presentation (`reports/`)

## Data citation

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
