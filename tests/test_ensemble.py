"""
The deployed ensemble (src/ensemble.py -> models/ensemble/): loading, blending, the calibrated RUL
range, and a regression guard on its test-set accuracy and range coverage.
"""
import numpy as np
import pytest

from ensemble import BAND_EDGES, MIN_PER_BAND, calibrate_interval
from evaluate import evaluate_predictor, load_test_set
from inference import DEFAULT_ENSEMBLE_DIR, EnsemblePredictor, Predictor, build_window, load_deployed_predictor, window_summary


@pytest.fixture(scope="module")
def ens():
    return EnsemblePredictor(DEFAULT_ENSEMBLE_DIR)


def test_calibration_brackets_each_band_and_leaves_the_top_open():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 130, 5000)
    truth = pred + rng.normal(0, 2 + pred / 10, pred.size)  # errors grow with the prediction
    cal = calibrate_interval(pred, truth, level=0.8)
    assert cal["edges"] == BAND_EDGES and cal["hi"][-1] is None
    assert all(lo < 0 for lo in cal["lo"]) and all(hi > 0 for hi in cal["hi"][:-1])
    widths = [hi - lo for lo, hi in zip(cal["lo"], cal["hi"][:-1])]
    assert widths == sorted(widths)  # wider where the errors are larger
    # inside each closed band, about 80% of cases fall in the range
    band = np.digitize(pred, BAND_EDGES)
    for b in range(len(BAND_EDGES)):
        r = (truth - pred)[band == b]
        assert 0.75 < np.mean((r >= cal["lo"][b]) & (r <= cal["hi"][b])) < 0.85


def test_calibration_falls_back_to_all_errors_for_a_sparse_band():
    pred = np.r_[np.full(200, 10.0), np.full(MIN_PER_BAND - 1, 60.0)]
    truth = pred + np.r_[np.linspace(-5, 5, 200), np.full(MIN_PER_BAND - 1, 50.0)]
    cal = calibrate_interval(pred, truth)
    overall = np.quantile(truth - pred, [0.1, 0.9])
    assert cal["lo"][2] == round(float(overall[0]), 2) and cal["n_per_band"][2] == MIN_PER_BAND - 1


def test_ensemble_is_the_deployed_model(ens):
    assert isinstance(load_deployed_predictor(), EnsemblePredictor)
    d = ens.describe()
    assert d["networks"] == len(ens.members) >= 2
    assert 0 <= d["network_weight"] <= 1 and d["range_level"] == 0.8
    assert ens.n_parameters == sum(m.n_parameters for m in ens.members)


def test_falls_back_to_the_single_model_without_an_ensemble(tmp_path):
    p = load_deployed_predictor(ensemble_dir=str(tmp_path))
    assert type(p) is Predictor and p.interval_for(np.zeros(3)) is None


def test_prediction_is_the_blend_of_its_parts(ens):
    df, _ = load_test_set("FD001")
    X = np.stack([build_window(ens.scale(df[df.unit == u]), ens.seq_len) for u in (1, 31, 81)])
    nn = np.mean([m.predict_windows(X) for m in ens.members], axis=0)
    expected = ens.nn_weight * nn + (1 - ens.nn_weight) * (ens.gbm.predict(window_summary(X)) if ens.gbm else 0)
    np.testing.assert_allclose(ens.predict_windows(X), expected, rtol=1e-5)


def test_range_contains_the_prediction_and_is_open_at_the_top(ens):
    points = np.linspace(-5, 150, 400)
    low, high = ens.interval_for(points)
    assert np.all(low >= 0) and np.all(low <= np.maximum(points, 0))
    healthy = points >= BAND_EDGES[-1]
    assert np.all(np.isinf(high[healthy])) and np.all(high[~healthy] >= points[~healthy])


@pytest.mark.parametrize("dataset", ["FD001", "FD003"])
def test_test_set_accuracy_and_range_coverage(ens, dataset):
    preds, official, _ = evaluate_predictor(ens, dataset)
    assert official["rmse"] < 15.5, official
    assert official["nasa"] < 450, official
    truth = preds["true_rul"]
    coverage = ((truth >= preds["rul_low"]) & (truth <= preds["rul_high"])).mean()
    assert 0.65 <= coverage <= 0.95, coverage  # nominal 80%, 100 engines per set
