# app/ (Milestone 4)

Reserved for the prediction service and the dashboard:

- `main.py`: FastAPI service. It should import `src.predictor.FailurePredictor` and load `models/model_config.json`;
  the notebook (section 34) already checks that this class reproduces the notebook predictions from raw sensor readings.
- `dashboard.py`: Streamlit dashboard with the cycle-by-cycle replay of a test engine.
- `Dockerfile` / `docker-compose.yml`: local container deployment.

Uncomment the Milestone 4 packages in `requirements.txt` before building it.
