import numpy as np
import pandas as pd

from src.models import create_lstm_sequences


def _frame():
    return pd.DataFrame({"unit": [1] * 4 + [2] * 2, "cycle": [1, 2, 3, 4, 1, 2]})


def test_sequences_are_zero_padded_and_end_at_the_current_cycle():
    frame = _frame()
    scaled = np.arange(1, 13, dtype=float).reshape(6, 2)
    X = create_lstm_sequences(frame, scaled, seq_len=3)
    assert X.shape == (6, 3, 2)
    assert np.allclose(X[:, -1, :], scaled)                          # last step = current cycle
    assert np.all(X[0, :2] == 0)                                     # first cycle of engine 1: two padded steps
    assert np.allclose(X[3, 0], scaled[1])                           # window of cycle 4 = cycles 2, 3, 4
    assert np.all(X[4, :2] == 0)                                     # windows never cross into the previous engine


def test_last_only_returns_one_window_per_engine():
    frame = _frame()
    scaled = np.arange(1, 13, dtype=float).reshape(6, 2)
    X = create_lstm_sequences(frame, scaled, seq_len=3, last_only=True)
    assert X.shape == (2, 3, 2)
    assert np.allclose(X[0, -1], scaled[3]) and np.allclose(X[1, -1], scaled[5])
