import numpy as np

from src.config import ALL_COLS, FEATURE_COLS
from src.features import build_features, feature_groups


def _groups(train, sensors):
    constant = [c for c in FEATURE_COLS if train[c].nunique() <= 1]
    base = [c for c in FEATURE_COLS if c not in constant]
    return feature_groups(sensors, base), base


def test_group_sizes_and_no_missing_values(fd001, sensors):
    train, _, _ = fd001
    feats = build_features(train[ALL_COLS], sensors)
    groups, base = _groups(train, sensors)
    assert {g: len(c) for g, c in groups.items()} == {"base": 17, "rolling": 30, "diff": 15, "slope": 15, "baseline_norm": 15, "frequency": 45}
    cols = [c for cs in groups.values() for c in cs]
    assert len(feats) == len(train)
    assert not feats[cols].isna().any().any()
    assert np.isfinite(feats[cols].to_numpy()).all()


def test_features_never_use_future_readings(fd001, sensors):
    """Features at cycle t must be identical when the engine is truncated after t."""
    train, _, _ = fd001
    groups, _ = _groups(train, sensors)
    engineered = [c for g, cs in groups.items() if g != "base" for c in cs]
    for unit in (1, 2, 3):
        engine = train[train["unit"] == unit][ALL_COLS]
        full = build_features(engine, sensors)
        part = build_features(engine.iloc[:100], sensors)
        assert np.allclose(full.iloc[:100][engineered].to_numpy(), part[engineered].to_numpy(), rtol=1e-6, atol=1e-6)


def test_row_order_does_not_matter(fd001, sensors):
    train, _, _ = fd001
    engine = train[train["unit"] == 5][ALL_COLS]
    a = build_features(engine, sensors)
    b = build_features(engine.sample(frac=1, random_state=0), sensors)
    assert np.allclose(a.to_numpy(), b.to_numpy())
