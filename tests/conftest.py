import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def fd001():
    """The raw FD001 data; tests that need it are skipped if the files are not in data/raw/."""
    from src.data import FILES, load_fd001
    raw = ROOT / "data" / "raw"
    if not all((raw / f).exists() for f in FILES):
        pytest.skip("FD001 files not found in data/raw/ (see data/README.md)")
    return load_fd001(raw)


@pytest.fixture(scope="session")
def sensors(fd001):
    """Active (non-constant) sensors of the training data."""
    train, _, _ = fd001
    from src.config import SENSOR_COLS
    return [c for c in SENSOR_COLS if train[c].nunique() > 1]
