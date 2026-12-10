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


# Single best network. The true test RUL is not capped, which weighs most on FD002/FD004.
LIMITS = {  # dataset: (engines, max RMSE, max MAE)
    "FD001": (100, 16.5, 12.5),
    "FD002": (259, 26.0, 19.0),
    "FD003": (100, 16.5, 12.5),
    "FD004": (248, 28.0, 20.0),
}


@pytest.fixture(scope="module")
def predictor():
    return Predictor(config=load_config())


@pytest.mark.parametrize("dataset", list(LIMITS))
def test_test_set_accuracy(predictor, dataset):
    preds, official, capped = evaluate_predictor(predictor, dataset)
    n, max_rmse, max_mae = LIMITS[dataset]
    assert len(preds) == n
    assert official["rmse"] < max_rmse, official
    assert official["mae"] < max_mae, official
    assert capped["rmse"] <= official["rmse"]
    assert np.all(np.isfinite(preds["predicted_rul"]))
    assert preds["predicted_rul"].between(-20, 200).all()


def test_predictions_are_deterministic(predictor):
    a, _, _ = evaluate_predictor(predictor, "FD001")
    b, _, _ = evaluate_predictor(predictor, "FD001")
    assert np.array_equal(a["predicted_rul"].to_numpy(), b["predicted_rul"].to_numpy())
