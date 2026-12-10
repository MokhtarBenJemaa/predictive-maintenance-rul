"""Guards against collapsed training runs (a network stuck predicting one constant RUL)."""
import os

import numpy as np
import pytest
import torch
import torch.nn as nn

import train
from inference import Predictor
from models import build_model


@pytest.mark.parametrize("model_type", ["cnn_lstm", "lstm", "transformer"])
def test_output_scaling_lives_in_the_spec_not_the_weights(model_type):
    torch.manual_seed(0)
    plain = build_model(model_type, 17, hidden_size=16, num_layers=1)
    scaled = build_model(model_type, 17, hidden_size=16, num_layers=1, output_offset=80.0, output_scale=40.0)
    # same weights, so checkpoints saved before output scaling existed still load strictly
    assert plain.state_dict().keys() == scaled.state_dict().keys()
    scaled.load_state_dict(plain.state_dict())
    plain.eval()
    scaled.eval()
    x = torch.randn(3, 40, 17)
    with torch.no_grad():
        assert torch.allclose(scaled(x), 80.0 + 40.0 * plain(x), atol=1e-4)


def test_collapse_detection():
    y = np.linspace(0, 125, 200)
    assert train.predictions_collapsed(np.full(200, 64.0), y)
    assert train.predictions_collapsed(64.0 + np.random.default_rng(0).normal(0, 0.5, 200), y)
    assert not train.predictions_collapsed(y + np.random.default_rng(0).normal(0, 10, 200), y)


class ConstantModel(nn.Module):
    """Stands in for a collapsed network: it ignores its input entirely."""
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (80.0 + self.bias).expand(x.shape[0], 1)


def test_collapsed_run_is_restarted_from_fresh_weights(tmp_path, monkeypatch):
    built = []

    def first_model_collapses(**spec):
        built.append(spec)
        return ConstantModel() if len(built) == 1 else build_model(**spec)

    monkeypatch.setattr(train, "build_model", first_model_collapses)
    config = train.load_config()
    config["data"]["extra_datasets"] = []
    config["training"].update(epochs=2, collapse_check_epoch=1, hidden_size=16, num_layers=1)
    summary = train.train_pipeline(config, out_dir=str(tmp_path), seed=0, verbose=False)

    assert len(built) == 2
    assert summary["restarts"] == 1 and not summary["collapsed"]
    checkpoint = torch.load(os.path.join(tmp_path, "best_model.pth"), weights_only=True)
    assert checkpoint["restarts"] == 1
    spec = checkpoint["model_spec"]
    assert 0 < spec["output_offset"] <= config["data"]["rul_max_cap"] and spec["output_scale"] > 0

    # the collapsed attempt's checkpoint was replaced by a real, strictly loadable network
    predictor = Predictor(os.path.join(tmp_path, "best_model.pth"), os.path.join(tmp_path, "scaler.pkl"))
    window = np.random.default_rng(0).random((5, predictor.seq_len, len(predictor.input_names)), dtype=np.float32)
    assert np.std(predictor.predict_windows(window)) > 0
