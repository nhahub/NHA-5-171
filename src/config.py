"""Project-wide constants. Change them here; the notebook and the prediction service both read this file."""

SEED = 42              # one seed for every random operation
HORIZON = 30           # "will fail within the next 30 cycles"
RUL_CAP = 125          # cap on the RUL regression target (checked in the notebook, section 18.2)
RECALL_TARGET = 0.85   # minimum failure recall the alert threshold must reach

# Feature-engineering settings (they must be identical in training and in serving)
WINDOW = 10            # cycles for rolling mean / std / slope
FFT_WINDOW = 32        # cycles for the spectral features
FFT_LOW_BINS = 4       # FFT bins 1..4 form the "low-frequency" band, the rest the "high-frequency" band
BASE_N = 10            # healthy-baseline length for the *_minus_base features

# Raw column names (the C-MAPSS files have no header)
INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS      # 26 columns
FEATURE_COLS = SETTING_COLS + SENSOR_COLS

TARGET = "will_fail_in_30"
TARGET_COLS = ["RUL", "RUL_capped", TARGET]
