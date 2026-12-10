import math
import os

import numpy as np
import pytest
import torch

from inference import DEFAULT_MODEL_PATH, DEFAULT_SCALER_PATH, Predictor, build_window, health_status
from metrics import nasa_score, rul_metrics
from models import build_model
from preprocessing import raw_columns
from train import load_config


def test_build_window_keeps_last_cycles():
    feats = np.arange(50, dtype=np.float32).reshape(50, 1)
    assert build_window(feats, 40)[:, 0].tolist() == list(range(10, 50))


def test_build_window_pads_short_history_with_first_cycle_not_zeros():
    feats = np.array([[5.0, 1.0], [6.0, 2.0]], dtype=np.float32)
    w = build_window(feats, 4)
    assert w.tolist() == [[5, 1], [5, 1], [5, 1], [6, 2]]


def test_build_window_rejects_empty_history():
    with pytest.raises(ValueError):
        build_window(np.zeros((0, 3)), 4)


def test_nasa_score_matches_definition():
    assert math.isclose(nasa_score([20], [10]), math.e - 1)  # late by 10 -> exp(10/10) - 1
    assert math.isclose(nasa_score([0], [13]), math.e - 1)   # early by 13 -> exp(13/13) - 1
    assert nasa_score([10, 10], [10, 10]) == 0
    m = rul_metrics([12, 8], [10, 10])
    assert m["rmse"] == 2 and m["mae"] == 2 and m["bias"] == 0 and m["late_pct"] == 50


def test_health_status_thresholds():
    assert [health_status(v) for v in (0, 29, 30, 59, 60, 125)] == ["critical", "critical", "warning", "warning", "healthy", "healthy"]


def test_shipped_checkpoint_loads_strictly_and_matches_its_scaler():
    p = Predictor(DEFAULT_MODEL_PATH, DEFAULT_SCALER_PATH, config=load_config())
    assert p.scaler.n_features_in_ == len(p.features)
    assert len(p.input_names) == p.spec["input_size"]
    out = p.predict_windows(np.zeros((2, p.seq_len, len(p.input_names)), dtype=np.float32))
    assert out.shape == (2,) and np.all(np.isfinite(out))


def test_checkpoint_from_other_architecture_fails_loudly(tmp_path):
    config = load_config()
    spec = {"model_type": "cnn_lstm", "input_size": 20, "hidden_size": 16, "num_layers": 1, "dropout": 0.0}
    wrong = build_model(**spec).state_dict()
    path = os.path.join(tmp_path, "wrong.pth")
    # claims to be the default architecture but carries weights of a smaller one
    torch.save({"model_state_dict": wrong, "model_spec": {**spec, "hidden_size": 64, "num_layers": 2},
                "features": raw_columns(config["data"]), "sequence_length": 40}, path)
    with pytest.raises(RuntimeError):
        Predictor(path, DEFAULT_SCALER_PATH)
