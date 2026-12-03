"""Playback controls and prediction history for sensor simulation."""
import csv
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4
import streamlit as st
from deployment.settings import RUNTIME

LOG_FILE = RUNTIME / "simulation_predictions.csv"
LOG_LOCK = Lock()

def initialize_simulation(engine_id, model_version):
    """Initialize the simulation when the engine or model changes."""
    state = st.session_state
    if (
        state.get("simulation_engine") != engine_id
        or state.get("simulation_model") != model_version
    ):
        state.simulation_engine = engine_id
        state.simulation_model = model_version
        reset_simulation()

def reset_simulation():
    """Return to the first cycle and clear the replay history."""
    state = st.session_state
    state.current_cycle = 1
    state.playing = False
    state.predictions = {}
    state.replay_id = uuid4().hex


def start_simulation():
    """Start or resume automatic sensor playback."""
    st.session_state.playing = True

def pause_simulation():
    """Pause playback at the current operating cycle."""
    st.session_state.playing = False

def next_cycle(max_cycle):
    """Advance one cycle without exceeding the recorded history."""
    state = st.session_state
    if state.current_cycle < max_cycle:
        state.current_cycle += 1
    if state.current_cycle >= max_cycle:
        state.playing = False

def record_prediction(prediction):
    """Store a successful prediction in session history and CSV."""
    state = st.session_state
    cycle = prediction["current_cycle"]
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "replay_id": state.replay_id,
        **prediction
    }
    # Persist the simulation result for later inspection
    with LOG_LOCK:
        new_file = not LOG_FILE.exists()
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(record.keys())
            )
            if new_file:
                writer.writeheader()
            writer.writerow(record)

    # Store the prediction for dashboard updates
    state.predictions[cycle] = prediction