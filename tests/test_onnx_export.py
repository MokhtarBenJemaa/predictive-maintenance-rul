"""
The browser model (src/onnx_export.py, run by the static demo's Predict page) must answer exactly
like the Python predictor: same normalization, window, networks and range.
"""
import os

import numpy as np
import onnxruntime as ort
import pytest

from evaluate import load_test_set
from inference import DEFAULT_MODEL_PATH, DEFAULT_SCALER_PATH, Predictor, load_deployed_predictor
from onnx_export import export_onnx


def _histories(features):
    """Every 12th test engine of each set: its whole history, its first 7 cycles, and its first cycle alone."""
    for ds in ("FD001", "FD002", "FD003", "FD004"):
        df, _ = load_test_set(ds)
        for unit in df["unit"].unique()[::12]:
            raw = df[df["unit"] == unit][features].to_numpy()
            yield f"{ds}#{unit}", raw
            yield f"{ds}#{unit} first 7 cycles", raw[:7]
            yield f"{ds}#{unit} 1 cycle", raw[:1]


def _session(predictor, path):
    df, _ = load_test_set("FD002")
    export_onnx(predictor, path, df[df["unit"] == 1][predictor.features].to_numpy())
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@pytest.fixture(scope="module")
def ensemble():
    return load_deployed_predictor()


@pytest.fixture(scope="module")
def session(ensemble, tmp_path_factory):
    return _session(ensemble, os.path.join(tmp_path_factory.mktemp("onnx"), "model.onnx"))


def test_browser_model_matches_the_python_ensemble(ensemble, session):
    n = 0
    for name, raw in _histories(ensemble.features):
        point, low, high = ensemble.predict_history(raw, with_range=True)
        out = [float(o) for o in session.run(None, {"cycles": raw})]
        assert np.allclose(out[:2], [point, low], atol=1e-3), name
        assert (np.isinf(out[2]) and np.isinf(high)) or abs(out[2] - high) < 1e-3, name  # inf: no upper end
        assert round(out[0]) == round(point), name
        n += 1
    assert n >= 3 * 4 * 8


def test_browser_model_of_a_single_network_has_no_range(tmp_path):
    single = Predictor(DEFAULT_MODEL_PATH, DEFAULT_SCALER_PATH)
    sess = _session(single, os.path.join(tmp_path, "single.onnx"))
    df, _ = load_test_set("FD001")
    raw = df[df["unit"] == 31][single.features].to_numpy()
    rul, low, high = (float(o) for o in sess.run(None, {"cycles": raw}))
    assert abs(rul - single.predict_history(raw)) < 1e-3
    assert np.isnan(low) and np.isnan(high)
