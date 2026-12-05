import numpy as np
import pandas as pd
import pytest

from preprocessing import add_rul, create_sequences, load_and_combine_datasets, normalize_features
from train import make_test_like_windows, split_by_unit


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


def test_split_by_unit_is_disjoint_complete_and_deterministic():
    df = pd.DataFrame({"unit": np.repeat(np.arange(1, 51), 3)})
    train_a, val_a = split_by_unit(df, 0.8, seed=7)
    train_b, val_b = split_by_unit(df, 0.8, seed=7)
    assert set(train_a.unit).isdisjoint(val_a.unit)
    assert set(train_a.unit) | set(val_a.unit) == set(range(1, 51))
    assert (train_a.unit.nunique(), val_a.unit.nunique()) == (40, 10)
    assert set(val_a.unit) == set(val_b.unit)
    assert set(split_by_unit(df, 0.8, seed=8)[1].unit) != set(val_a.unit)


def test_scaler_is_fit_on_train_only():
    train = pd.DataFrame({"f": [0.0, 10.0]})
    test = pd.DataFrame({"f": [20.0]})
    train, test, scaler = normalize_features(train, test, ["f"])
    assert train["f"].tolist() == [0.0, 1.0]
    assert test["f"].tolist() == [2.0]  # transformed with the train range, not re-fit


def test_combined_datasets_get_unique_unit_ids():
    df = load_and_combine_datasets("FD001", ["FD003"], verbose=False)
    assert df["unit"].nunique() == 200
    assert df.groupby("unit")["cycles"].apply(lambda c: (c.diff().dropna() == 1).all()).all()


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
