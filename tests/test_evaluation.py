import numpy as np
import pytest

from src.evaluation import best_f1, classification_metrics, nasa_score, select_threshold


def test_metrics_on_a_known_example():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.8, 0.9])
    m = classification_metrics(y, p, 0.5)
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_threshold_reaches_the_recall_target_when_possible():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.15).astype(int)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.15, 2000), 0, 1)
    th, met, sweep = select_threshold(y, p, recall_target=0.85)
    assert met
    assert sweep.loc[sweep["threshold"] == th, "recall"].iloc[0] >= 0.85


def test_threshold_falls_back_to_highest_recall_when_target_is_unreachable():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.0, 0.01, 0.9, 0.95])                 # positives always score below the smallest grid threshold
    th, met, _ = select_threshold(y, p, recall_target=0.85)
    assert not met


def test_best_f1_is_one_for_a_perfect_score():
    y = np.array([0, 0, 1, 1])
    assert best_f1(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0, abs=1e-6)


def test_nasa_score_penalises_late_predictions_more():
    assert nasa_score([50], [50]) == 0.0
    assert nasa_score([50], [60]) > nasa_score([50], [40])     # +10 cycles late costs more than 10 cycles early
