
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

@pytest.fixture(scope="session")
def fd001():
    """Load the original FD001 dataset."""
    from src.data import FILES, load_fd001
    raw = ROOT / "data" / "raw"
    if not all((raw / f).exists() for f in FILES):
        pytest.skip("FD001 files not found in data/raw/")
    return load_fd001(raw)

@pytest.fixture(scope="session")
def sensors(fd001):
    """Identify active sensors in the training data."""
    from src.config import SENSOR_COLS
    train, _, _ = fd001
    return [
        c for c in SENSOR_COLS
        if train[c].nunique() > 1
    ]

@pytest.fixture(scope="session", autouse=True)
def isolate_prediction_logs(tmp_path_factory):
    """Keep automated test logs separate from operational records."""
    from deployment import monitoring, prediction_log
    database = (
        tmp_path_factory.mktemp("prediction_logs")
        / "predictions.db"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prediction_log, "LOG_DB", database)
        patch.setattr(monitoring, "LOG_DB", database)
        yield database
