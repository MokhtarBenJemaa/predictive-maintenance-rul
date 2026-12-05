"""
Regression guard on the shipped model, scored exactly like src/evaluate.py.

Thresholds are loose on purpose (they leave room for retraining noise) but tight enough to catch
a broken pipeline: the train/serve scaler mismatch this project once had pushed RMSE above 50.
"""
import numpy as np
import pytest

from evaluate import evaluate_predictor
from inference import Predictor
from train import load_config


@pytest.fixture(scope="module")
def predictor():
    return Predictor(config=load_config())


@pytest.mark.parametrize("dataset", ["FD001", "FD003"])
def test_test_set_accuracy(predictor, dataset):
    preds, official, capped = evaluate_predictor(predictor, dataset)
    assert len(preds) == 100
    assert official["rmse"] < 16.5, official
    assert official["mae"] < 12.5, official
    assert official["nasa"] < 500, official
    assert capped["rmse"] <= official["rmse"]
    assert np.all(np.isfinite(preds["predicted_rul"]))
    assert preds["predicted_rul"].between(-20, 200).all()


def test_predictions_are_deterministic(predictor):
    a, _, _ = evaluate_predictor(predictor, "FD001")
    b, _, _ = evaluate_predictor(predictor, "FD001")
    assert np.array_equal(a["predicted_rul"].to_numpy(), b["predicted_rul"].to_numpy())
