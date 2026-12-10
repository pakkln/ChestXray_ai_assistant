
import pytest

from app.inference import load_thresholds, classify_scores
from app.labels import CLASS_NAMES


def test_threshold_loading():
    thresholds = load_thresholds()

    assert list(thresholds) == CLASS_NAMES
    assert len(thresholds) == 14
    assert thresholds["effusion"] == 0.33
    assert thresholds["hernia"] == 0.01
    assert thresholds["pleural_thickening"] == 0.11


def test_positive_prediction():
    thresholds = load_thresholds()
    scores = {name: 0.0 for name in CLASS_NAMES}
    scores["effusion"] = 0.40

    predictions = classify_scores(scores, thresholds)

    assert predictions["effusion"] == 1


def test_negative_prediction():
    thresholds = load_thresholds()
    scores = {name: 0.0 for name in CLASS_NAMES}

    predictions = classify_scores(scores, thresholds)

    assert all(value == 0 for value in predictions.values())


def test_threshold_boundary():
    thresholds = load_thresholds()
    scores = thresholds.copy()

    predictions = classify_scores(scores, thresholds)

    assert all(value == 1 for value in predictions.values())


def test_missing_score_label():
    thresholds = load_thresholds()
    scores = {name: 0.0 for name in CLASS_NAMES}
    del scores["hernia"]

    with pytest.raises(ValueError):
        classify_scores(scores, thresholds)
