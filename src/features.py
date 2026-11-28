"""Causal time-series feature engineering: every feature uses the current and past readings of one engine only."""
import numpy as np
import pandas as pd

from .config import BASE_N, FFT_LOW_BINS, FFT_WINDOW, WINDOW


def _rolling_slope(x, window=WINDOW):
    """Least-squares slope over the last `window` readings (shorter window at the start of an engine)."""
    n = len(x)
    t = np.arange(n, dtype=float)
    x = np.asarray(x, dtype=float) - x[0]                  # only for numerical stability; the slope is unchanged
    idx = np.arange(1, n + 1)

    def wsum(a):                                           # sum over the trailing window via cumulative sums
        c = np.concatenate([[0.0], np.cumsum(a)])
        return c[idx] - c[np.maximum(idx - window, 0)]

    cnt = np.minimum(idx, window).astype(float)
    st, sx, stx, stt = wsum(t), wsum(x), wsum(t * x), wsum(t * t)
    den = cnt * stt - st ** 2
    num = cnt * stx - st * sx
    return np.divide(num, den, out=np.zeros(n), where=den > 1e-9)


def _spectral_features(x, window=FFT_WINDOW, low_bins=FFT_LOW_BINS):
    """Low-band energy, high-band energy and spectral centroid of the last `window` readings.
    The history is padded with the first reading, so only past data is used."""
    x = np.asarray(x, dtype=float)
    padded = np.concatenate([np.full(window - 1, x[0]), x])
    win = np.lib.stride_tricks.sliding_window_view(padded, window)         # (n, window)
    win = win - win.mean(axis=1, keepdims=True)                            # remove the DC component
    power = np.abs(np.fft.rfft(win, axis=1)) ** 2 / window                 # (n, window // 2 + 1)
    bins = np.arange(power.shape[1])
    low = power[:, 1:low_bins + 1].sum(axis=1)
    high = power[:, low_bins + 1:].sum(axis=1)
    total = power[:, 1:].sum(axis=1)
    centroid = np.divide((power[:, 1:] * bins[1:]).sum(axis=1), total, out=np.zeros(len(x)), where=total > 1e-12)
    return low, high, centroid


def add_baseline_normalized(frame, sensor_cols, n=BASE_N):
    """Subtract each engine's own healthy baseline (first n cycles). Uses past data only:
    for cycles 1..n the baseline is the expanding mean of the cycles seen so far."""
    out = frame.sort_values(["unit", "cycle"]).copy()
    g = out.groupby("unit", sort=False)
    for s in sensor_cols:
        expanding = g[s].transform(lambda x: x.expanding().mean())
        fixed = g[s].transform(lambda x: x.iloc[:n].mean())
        baseline = expanding.where(out["cycle"] <= n, fixed)
        out[f"{s}_minus_base"] = out[s] - baseline
    return out


def build_features(frame, sensor_cols, window=WINDOW):
    """Create all engineered features from current and past readings only, engine by engine."""
    out = frame.sort_values(["unit", "cycle"]).reset_index(drop=True)
    grouped = out.groupby("unit", sort=False)
    positions = grouped.indices                                           # unit -> row positions
    new = {}
    for s in sensor_cols:
        new[f"{s}_roll_mean_{window}"] = grouped[s].transform(lambda v: v.rolling(window, min_periods=1).mean())
        new[f"{s}_roll_std_{window}"] = grouped[s].transform(lambda v: v.rolling(window, min_periods=2).std()).fillna(0.0)
        new[f"{s}_diff_1"] = grouped[s].diff().fillna(0.0)
        values = out[s].to_numpy(dtype=float)
        slope, low, high, centroid = (np.zeros(len(out)) for _ in range(4))
        for _, pos in positions.items():
            slope[pos] = _rolling_slope(values[pos], window)
            low[pos], high[pos], centroid[pos] = _spectral_features(values[pos])
        new[f"{s}_slope_{window}"] = slope
        new[f"{s}_fft_low"], new[f"{s}_fft_high"], new[f"{s}_fft_centroid"] = low, high, centroid
    out = pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)
    return add_baseline_normalized(out, sensor_cols).reset_index(drop=True)


def feature_groups(sensor_cols, base_cols, window=WINDOW):
    """Names of the columns that belong to each feature group.
    `sensor_cols` = active sensors; `base_cols` = raw columns used as base features (varying settings + active sensors)."""
    return {
        "base": list(base_cols),
        "rolling": [f"{s}_roll_mean_{window}" for s in sensor_cols] + [f"{s}_roll_std_{window}" for s in sensor_cols],
        "diff": [f"{s}_diff_1" for s in sensor_cols],
        "slope": [f"{s}_slope_{window}" for s in sensor_cols],
        "baseline_norm": [f"{s}_minus_base" for s in sensor_cols],
        "frequency": [f"{s}_fft_{k}" for s in sensor_cols for k in ("low", "high", "centroid")],
    }
