"""Sequence preparation and LSTM architecture (TensorFlow is imported lazily, so the rest of `src` works without it)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def create_lstm_sequences(frame, scaled, seq_len, last_only=False):
    """Fixed-length windows of consecutive cycles ending at each cycle (zero-padded at the start of an engine).
    `frame` must be sorted by (unit, cycle) with a fresh index and `scaled` row-aligned with it.
    Returns (rows, seq_len, features), or (engines, seq_len, features) with last_only=True."""
    n_feat = scaled.shape[1]
    blocks = []
    for _, pos in frame.groupby("unit").indices.items():
        feats = scaled[pos].astype(np.float32)
        padded = np.vstack([np.zeros((seq_len - 1, n_feat), dtype=np.float32), feats])
        wins = sliding_window_view(padded, (seq_len, n_feat))[:, 0]
        blocks.append(wins[-1:] if last_only else wins)
    return np.concatenate(blocks).astype(np.float32)


def build_lstm_model(n_features, seq_len=30, units=64, dropout=0.25, lr=1e-3, dense_units=32, task="classification"):
    """Masking -> LSTM -> Dropout -> Dense(ReLU) -> Dense(1). `task` is "classification" (sigmoid) or "regression" (linear)."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    clf = task == "classification"
    model = models.Sequential([
        layers.Input(shape=(seq_len, n_features)),
        layers.Masking(mask_value=0.0),
        layers.LSTM(units),
        layers.Dropout(dropout),
        layers.Dense(dense_units, activation="relu"),
        layers.Dense(1, activation="sigmoid" if clf else "linear"),
    ])
    if clf:
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="binary_crossentropy",
                      metrics=[tf.keras.metrics.AUC(name="roc_auc"), tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    else:
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model
