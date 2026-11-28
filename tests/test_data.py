import numpy as np

from src.config import ALL_COLS
from src.data import clean_sensor_frame


def test_loader_shapes(fd001):
    train, test, rul = fd001
    assert train.shape == (20631, 26) and test.shape == (13096, 26) and rul.shape == (100, 2)
    assert list(train.columns) == ALL_COLS
    assert train["unit"].nunique() == 100 and test["unit"].nunique() == 100
    assert list(rul["unit"]) == list(range(1, 101))


def test_cleaning_is_a_noop_on_clean_data(fd001):
    train, _, _ = fd001
    cleaned = clean_sensor_frame(train[ALL_COLS], train.drop(columns=["unit", "cycle"]).median())
    assert cleaned.equals(train[ALL_COLS].reset_index(drop=True))


def test_cleaning_fills_missing_values_from_the_past(fd001):
    train, _, _ = fd001
    demo = train[ALL_COLS].copy()
    demo.loc[[10, 500], "sensor_2"] = np.nan
    demo.loc[0, "sensor_3"] = np.nan                     # first reading of engine 1: no past value
    cleaned = clean_sensor_frame(demo, train[ALL_COLS].median())
    assert cleaned.isna().sum().sum() == 0
    assert cleaned.loc[10, "sensor_2"] == train.loc[9, "sensor_2"]      # forward fill from the previous cycle
