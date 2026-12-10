"""
The deployed ensemble (src/ensemble.py -> models/ensemble/): loading, blending, the calibrated
engine-dependent RUL range, and a regression guard on its test-set accuracy and range coverage.
"""
import numpy as np
import pytest

from ensemble import BAND_EDGES, MIN_PER_CELL, calibrate_interval
from evaluate import evaluate_predictor, load_test_set
from inference import DEFAULT_ENSEMBLE_DIR, EnsemblePredictor, Predictor, build_window, load_deployed_predictor, window_summary

# Loose on purpose (room for retraining noise), tight enough to catch a broken pipeline.
# The true test RUL is not capped, which weighs most on FD002/FD004 (many long-lived engines).
MAX_RMSE = {"FD001": 15.0, "FD002": 27.5, "FD003": 15.5, "FD004": 28.0}  # deployed: 13.1, 25.4, 13.8, 26.0


@pytest.fixture(scope="module")
def ens():
    return EnsemblePredictor(DEFAULT_ENSEMBLE_DIR)


def test_calibration_widens_the_range_where_the_models_disagree():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 130, 20000)
    spread = rng.uniform(0, 10, pred.size)
    truth = pred + rng.normal(0, 1 + spread, pred.size)  # errors grow with model disagreement
    cal = calibrate_interval(pred, truth, spread, level=0.8)
    assert cal["edges"] == BAND_EDGES and len(cal["spread_edges"]) == 2
    assert all(row_hi == [None, None, None] for row_hi in cal["hi"][-1:])  # top band: no upper end
    for b in range(len(BAND_EDGES)):
        widths = [hi - lo for lo, hi in zip(cal["lo"][b], cal["hi"][b])]
        assert widths == sorted(widths) and widths[-1] > 2 * widths[0]
    # inside each closed cell, about 80% of cases fall in the range
    bands, levels = np.digitize(pred, BAND_EDGES), np.digitize(spread, cal["spread_edges"])
    for b in range(len(BAND_EDGES)):
        for k in range(3):
            r = (truth - pred)[(bands == b) & (levels == k)]
            assert 0.75 < np.mean((r >= cal["lo"][b][k]) & (r <= cal["hi"][b][k])) < 0.85


def test_a_sparse_cell_falls_back_to_its_whole_band():
    pred = np.r_[np.full(300, 10.0), np.full(300, 60.0)]
    spread = np.r_[np.linspace(0, 1, 300), np.r_[np.zeros(300 - (MIN_PER_CELL - 1)), np.full(MIN_PER_CELL - 1, 50.0)]]
    truth = pred + np.random.default_rng(1).normal(0, 3, pred.size)
    cal = calibrate_interval(pred, truth, spread)
    band = np.digitize(pred, BAND_EDGES) == 2
    whole = np.quantile((truth - pred)[band], [0.1, 0.9])
    assert cal["n"][2][2] == MIN_PER_CELL - 1 and cal["lo"][2][2] == round(float(whole[0]), 2)


def test_ensemble_is_the_deployed_model(ens):
    assert isinstance(load_deployed_predictor(), EnsemblePredictor)
    d = ens.describe()
    assert d["networks"] == len(ens.members) >= 2
    assert 0 <= d["network_weight"] <= 1 and d["range_level"] == 0.8
    assert ens.n_parameters == sum(m.n_parameters for m in ens.members)
    assert ens.has_range and ens._lo.shape == ens._hi.shape == (len(BAND_EDGES) + 1, len(ens._spread_edges) + 1)


def test_falls_back_to_the_single_model_without_an_ensemble(tmp_path):
    p = load_deployed_predictor(ensemble_dir=str(tmp_path))
    assert type(p) is Predictor and not p.has_range
    assert p.predict_with_range(np.zeros((2, p.seq_len, len(p.input_names)), dtype=np.float32))[1] is None


def windows(ens, dataset, units):
    df, _ = load_test_set(dataset)
    return np.stack([build_window(ens.scale(df[df.unit == u]), ens.seq_len) for u in units])


def test_prediction_is_the_blend_of_its_parts(ens):
    X = windows(ens, "FD002", (1, 31, 81))
    nn = np.mean([m.predict_windows(X) for m in ens.members], axis=0)
    expected = ens.nn_weight * nn + (1 - ens.nn_weight) * (ens.gbm.predict(window_summary(X)) if ens.gbm else 0)
    np.testing.assert_allclose(ens.predict_windows(X), expected, rtol=1e-5)
    point, low, high = ens.predict_with_range(X)
    np.testing.assert_allclose(point, ens.predict_windows(X), rtol=1e-6)
    assert np.all(low <= np.maximum(point, 0))


def test_range_contains_the_prediction_and_is_open_at_the_top(ens):
    points = np.linspace(-5, 150, 400)
    for spread in (0.0, 5.0, 50.0):
        low, high = ens.interval_for(points, np.full(points.size, spread))
        assert np.all(low >= 0) and np.all(low <= np.maximum(points, 0))
        healthy = points >= BAND_EDGES[-1]
        assert np.all(np.isinf(high[healthy])) and np.all(high[~healthy] >= points[~healthy])


@pytest.mark.parametrize("dataset", ["FD001", "FD002", "FD003", "FD004"])
def test_test_set_accuracy_and_range_coverage(ens, dataset):
    preds, official, _ = evaluate_predictor(ens, dataset)
    assert official["rmse"] < MAX_RMSE[dataset], official
    truth = preds["true_rul"]
    coverage = ((truth >= preds["rul_low"]) & (truth <= preds["rul_high"])).mean()
    assert 0.65 <= coverage <= 0.95, coverage  # nominal 80%; 100 to 259 engines per set
