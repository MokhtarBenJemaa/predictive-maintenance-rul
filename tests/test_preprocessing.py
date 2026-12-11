import numpy as np
import pandas as pd
import pytest

from preprocessing import (SETTINGS, ConditionScaler, add_rul, create_sequences, load_and_combine_datasets, load_cmapss_data,
                           split_engines, DATA_DIR)
from train import load_config, make_test_like_windows, prepare_data
import os

SENSORS = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]


def toy_frame():
    """Two engines: unit 1 runs 6 cycles, unit 2 runs 4. Feature 'f' encodes the unit (10s / 20s)."""
    rows = [{"unit": 1, "cycles": c, "f": 10 + c} for c in range(1, 7)] + [{"unit": 2, "cycles": c, "f": 20 + c} for c in range(1, 5)]
    return pd.DataFrame(rows)


def test_add_rul_counts_down_to_zero_and_caps():
    df = add_rul(toy_frame(), max_rul_cap=3)
    assert df[df.unit == 1]["rul"].tolist() == [3, 3, 3, 2, 1, 0]
    assert df[df.unit == 2]["rul"].tolist() == [3, 2, 1, 0]


def test_create_sequences_never_mixes_engines():
    df = add_rul(toy_frame(), max_rul_cap=125)
    X, y = create_sequences(df, sequence_length=3, feature_cols=["f"])
    assert X.shape == (4 + 2, 3, 1)  # (6-3+1) + (4-3+1) windows
    for window in X[:, :, 0]:
        assert len({int(v) // 10 for v in window}) == 1, f"window crosses engines: {window}"
    # target = RUL at the last cycle of each window
    assert y.tolist() == [3, 2, 1, 0, 1, 0]


def test_split_by_engine_is_disjoint_complete_stratified_and_deterministic():
    df = pd.DataFrame({"unit": np.repeat(np.arange(1, 151), 3), "dataset": np.repeat(["FD001"] * 50 + ["FD002"] * 100, 3)})
    a, b = split_engines(df, seed=7), split_engines(df, seed=7)
    units = {k: set(v.unit) for k, v in a.items()}
    assert units["train"].isdisjoint(units["val"]) and units["train"].isdisjoint(units["cal"]) and units["val"].isdisjoint(units["cal"])
    assert units["train"] | units["val"] | units["cal"] == set(range(1, 151))
    # 10% / 10% of each dataset: 5 + 10 engines each for validation and calibration
    for part in ("val", "cal"):
        assert a[part].groupby("dataset").unit.nunique().to_dict() == {"FD001": 5, "FD002": 10}
    assert all(set(a[k].unit) == set(b[k].unit) for k in a)
    assert set(split_engines(df, seed=8)["val"].unit) != units["val"]


def test_pipeline_scaler_is_fit_on_training_engines_only():
    config = load_config()
    config["data"]["extra_datasets"] = []
    data = prepare_data(config, split_seed=0)
    df = add_rul(load_and_combine_datasets("FD001", [], verbose=False), config["data"]["rul_max_cap"])
    parts = split_engines(df, 0, config["training"]["val_fraction"], config["training"]["calibration_fraction"])
    train_only = ConditionScaler(config["data"]["sensors"]).fit(parts["train"])
    every_engine = ConditionScaler(config["data"]["sensors"]).fit(df)
    assert np.allclose(data["scaler"].mean_, train_only.mean_) and np.allclose(data["scaler"].std_, train_only.std_)
    assert not np.array_equal(data["scaler"].mean_, every_engine.mean_)  # validation/calibration engines left out


def test_combined_datasets_get_unique_unit_ids():
    df = load_and_combine_datasets("FD001", ["FD002", "FD003", "FD004"], verbose=False)
    assert df["unit"].nunique() == 100 + 260 + 100 + 249
    assert df.groupby("unit")["dataset"].nunique().max() == 1
    assert df.groupby("dataset")["unit"].nunique().to_dict() == {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 249}
    assert df.groupby("unit")["cycles"].apply(lambda c: (c.diff().dropna() == 1).all()).all()


def test_condition_scaler_finds_the_six_conditions_and_shares_sea_level():
    fd002 = load_cmapss_data(os.path.join(DATA_DIR, "train_FD002.txt"))
    fd001 = load_cmapss_data(os.path.join(DATA_DIR, "train_FD001.txt"))
    scaler = ConditionScaler(SENSORS).fit(fd002)
    assert len(scaler.centroids_) == 6
    assert np.allclose(scaler.centroids_[0], [0, 0, 100], atol=0.01)  # sea level comes first
    # FD001 flies only at sea level (settings within +-0.01 of 0, some written -0.0): all its rows map there
    assert set(scaler.condition(fd001)) == {0}
    # single-condition data alone gives one condition, whatever the sign of its tiny setting noise
    assert len(ConditionScaler(SENSORS).fit(fd001).centroids_) == 1


def test_condition_scaler_normalizes_within_each_condition_using_training_stats_only():
    fd002 = load_cmapss_data(os.path.join(DATA_DIR, "train_FD002.txt"))
    train, test = fd002[fd002.unit <= 200], fd002[fd002.unit > 200]
    scaler = ConditionScaler(SENSORS).fit(train)
    out = scaler.transform(train[SETTINGS + SENSORS])
    assert out.shape == (len(train), len(SENSORS) + 6)
    assert scaler.output_names[-1] == "condition_5" and scaler.n_features_in_ == 3 + len(SENSORS)
    cond = scaler.condition(train)
    for k in range(6):
        z = out[cond == k, :len(SENSORS)]
        assert np.allclose(z.mean(axis=0), 0, atol=1e-3) and np.allclose(z.std(axis=0), 1, atol=1e-3)
    assert np.array_equal(out[:, len(SENSORS):].sum(axis=1), np.ones(len(train)))  # one-hot condition code
    # held-out engines use the training statistics: transforming them must not change the scaler
    before = scaler.mean_.copy()
    scaler.transform(test[SETTINGS + SENSORS])
    assert np.array_equal(before, scaler.mean_)
    # arrays in raw-column order give the same result as a DataFrame
    assert np.allclose(scaler.transform(test[SETTINGS + SENSORS].to_numpy()), scaler.transform(test[SETTINGS + SENSORS]))


def test_test_like_validation_windows():
    df = add_rul(toy_frame(), max_rul_cap=125)
    X, y = make_test_like_windows(df, seq_len=5, feature_cols=["f"], cuts_per_unit=4, seed=0, min_cycles=2)
    assert X.shape == (8, 5, 1)
    for window, target in zip(X[:, :, 0], y):
        unit = int(window[-1]) // 10
        cut = int(window[-1]) % 10  # cycles observed at the cut
        assert len({int(v) // 10 for v in window}) == 1
        total = 6 if unit == 1 else 4
        assert target == total - cut


@pytest.mark.parametrize("seq_len", [30, 40])
def test_real_training_windows_have_expected_shape(seq_len):
    df = add_rul(load_and_combine_datasets("FD001", [], verbose=False), 125)
    X, y = create_sequences(df, seq_len, ["sensor_2", "sensor_11"])
    expected = sum(max(0, n - seq_len + 1) for n in df.groupby("unit").size())
    assert X.shape == (expected, seq_len, 2) and y.max() == 125 and y.min() == 0
