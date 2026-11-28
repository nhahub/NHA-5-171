# models/

Created by the notebook (section 34). Contents after a full run:

| File | Content |
|---|---|
| `rf_failure_30.joblib`, `xgb_failure_30.json`, `lstm_failure_30.keras` | tuned failure classifiers |
| `lstm_scaler.joblib`, `stacker.joblib` | LSTM input scaler and stacking meta-model |
| `rul_*` | selected RUL regressor (and its scaler if it is the LSTM) |
| `model_config.json` | feature columns, thresholds, selected final model, ensemble weights, validation/test metrics |

Load them with `src.predictor.FailurePredictor("models")`. If a file is too large for GitHub (100 MB limit), use Git LFS.
