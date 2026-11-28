"""Loading and cleaning of the C-MAPSS FD001 files."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ALL_COLS, FEATURE_COLS

FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")


def find_data_dir(root=None):
    """Return the folder that holds the three FD001 files (data/raw/ of the project, or the working directory)."""
    root = Path(root) if root is not None else Path.cwd()
    for p in (root / "data" / "raw", root, Path.cwd() / "data" / "raw", Path.cwd()):
        if all((p / f).exists() for f in FILES):
            return p
    raise FileNotFoundError(f"Put {', '.join(FILES)} into {root / 'data' / 'raw'} (see data/README.md).")


def load_cmapss(path):
    """Read one raw C-MAPSS file (space separated, no header, possible empty trailing columns)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, usecols=range(26), names=ALL_COLS)
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_fd001(data_dir=None):
    """Return (train, test, rul). `rul` has one row per test engine with its true RUL at the last test cycle."""
    data_dir = find_data_dir() if data_dir is None else Path(data_dir)
    train = load_cmapss(data_dir / "train_FD001.txt")
    test = load_cmapss(data_dir / "test_FD001.txt")
    rul = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])
    rul["unit"] = np.arange(1, len(rul) + 1)
    return train, test, rul


def clean_sensor_frame(df, fill_reference=None):
    """Order by engine/cycle, drop duplicate rows, and impute missing readings using past data only:
    the previous reading of the same engine, then (if there is none) `fill_reference` or the column median."""
    out = df.drop_duplicates().sort_values(["unit", "cycle"]).reset_index(drop=True)
    value_cols = [c for c in FEATURE_COLS if c in out.columns]
    out[value_cols] = out.groupby("unit")[value_cols].ffill()
    reference = fill_reference if fill_reference is not None else out[value_cols].median()
    out[value_cols] = out[value_cols].fillna(reference)
    return out
