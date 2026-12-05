"""Smoke tests: the Streamlit app renders, and a short training run produces a loadable checkpoint."""
import os

from streamlit.testing.v1 import AppTest

from evaluate import evaluate_predictor
from inference import ROOT, Predictor
from train import load_config, train_pipeline


def test_streamlit_app_renders_a_prediction():
    at = AppTest.from_file(os.path.join(ROOT, "app", "app.py"), default_timeout=120).run()
    assert not at.exception
    assert not at.error
    labels = [m.label for m in at.metric]
    assert any("Predicted" in label for label in labels)


def test_one_epoch_training_round_trip(tmp_path):
    config = load_config()
    config["data"]["extra_datasets"] = []
    config["training"]["epochs"] = 1
    config["training"]["hidden_size"] = 32  # small and fast; differs from config.yaml on purpose
    summary = train_pipeline(config, out_dir=str(tmp_path), seed=0, verbose=False)
    assert summary["epochs_run"] == 1 and summary["best_epoch"] == 1

    # no config passed: the checkpoint alone must describe the architecture it was trained with
    predictor = Predictor(os.path.join(tmp_path, "best_model.pth"), os.path.join(tmp_path, "scaler.pkl"))
    assert predictor.spec["hidden_size"] == 32
    assert predictor.seq_len == config["data"]["sequence_length"]
    preds, official, _ = evaluate_predictor(predictor, "FD001")
    assert len(preds) == 100 and official["rmse"] < 60  # one epoch: just "learned something"
