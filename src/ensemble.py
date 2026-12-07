"""
Build the deployed ensemble: several networks + gradient boosting, with a calibrated RUL range.

    python src/ensemble.py                 # train the members (resumable), then build the ensemble
    python src/ensemble.py --build-only    # rebuild from members already trained in runs/ensemble/

All members share ONE engine split (config system.seed), so they share a scaler and a validation
set that none of them trained on. Everything is chosen on that validation set only:
  - the weight between the networks' average and gradient boosting (grid 0, 0.1, ..., 1),
  - the RUL range: for each band of predicted RUL, the 10th and 90th percentiles of validation
    errors (true remaining life - prediction), so about 80% of engines should fall inside the range.
    Errors use the TRUE remaining life, not the training label capped at rul_max_cap, because the
    official score does too. In the top band (predictions of 100+ cycles) the engine still looks
    healthy and the true life can be far beyond the cap, so that range has no upper end ("at least").
The holdout test sets are scored afterwards, for reporting only (results/ensemble.json).

Writes models/ensemble/ (members, gbm.pkl, scaler.pkl, ensemble.json), which the API and the
Streamlit app load in place of the single model.
"""
import argparse
import json
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from evaluate import evaluate_predictor, load_test_set
from inference import DEFAULT_ENSEMBLE_DIR, ROOT, EnsemblePredictor, Predictor, build_window, window_summary
from metrics import rul_metrics
from preprocessing import add_rul, create_sequences, load_and_combine_datasets, normalize_features
from train import load_config, make_test_like_windows, split_by_unit, train_pipeline

RUNS_DIR = os.path.join(ROOT, "runs", "ensemble")
RESULTS_PATH = os.path.join(ROOT, "results", "ensemble.json")
N_MEMBERS = 5
WEIGHT_GRID = [round(w, 1) for w in np.arange(0, 1.01, 0.1)]
INTERVAL_LEVEL = 0.8
BAND_EDGES = [25, 50, 75, 100]  # bands of predicted RUL: <25, 25-50, 50-75, 75-100, >=100
CALIBRATION_CUTS = 50           # test-like cuts per validation engine used to calibrate the range
MIN_PER_BAND = 30


def member_seeds(config):
    base = config["system"]["seed"]
    return [base + k for k in range(N_MEMBERS)]


def member_dir(seed):
    return os.path.join(RUNS_DIR, f"seed{seed}")


def train_member(seed, split_seed, threads):
    torch.set_num_threads(threads)
    summary = train_pipeline(load_config(), out_dir=member_dir(seed), seed=seed, split_seed=split_seed, verbose=False)
    with open(os.path.join(member_dir(seed), "summary.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in summary.items() if k != "out_dir"}, f, indent=2, default=float)
    return summary


def train_members(config, workers, threads):
    split_seed = config["system"]["seed"]
    todo = [s for s in member_seeds(config) if not os.path.exists(os.path.join(member_dir(s), "summary.json"))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(train_member, s, split_seed, threads): s for s in todo}
        for fut in as_completed(futures):
            r = fut.result()
            print(f"member seed {r['seed']} | val NASA/sample {r['val_nasa_mean']:.3f} | restarts {r['restarts']} "
                  f"| {r['train_seconds']:.0f}s", flush=True)


def calibrate_interval(pred, truth, level=INTERVAL_LEVEL):
    """
    Per band of predicted RUL: the error quantiles that bracket `level` of validation cases.
    The top band keeps only its lower end (hi = None): see the module docstring.
    """
    resid = np.asarray(truth, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    overall = np.quantile(resid, q)
    bands = np.digitize(pred, BAND_EDGES)
    lo, hi, counts = [], [], []
    for b in range(len(BAND_EDGES) + 1):
        r = resid[bands == b]
        a, z = np.quantile(r, q) if len(r) >= MIN_PER_BAND else overall  # too few cases: use all errors
        lo.append(round(float(a), 2))
        hi.append(round(float(z), 2))
        counts.append(int(len(r)))
    hi[-1] = None  # open-ended: "at least lo cycles"
    return {"level": level, "edges": BAND_EDGES, "lo": lo, "hi": hi, "n_per_band": counts}


def coverage(pred_df, truth):
    inside = (truth >= pred_df["rul_low"]) & (truth <= pred_df["rul_high"])
    return float(inside.mean())


def build(config):
    data_cfg = config["data"]
    split_seed = config["system"]["seed"]
    features, seq_len, cap = data_cfg["features"], data_cfg["sequence_length"], data_cfg["rul_max_cap"]
    seeds = member_seeds(config)

    # Same split and scaler as every member (train_pipeline with split_seed)
    df = add_rul(load_and_combine_datasets(data_cfg["dataset_name"], data_cfg.get("extra_datasets", []), verbose=False), cap)
    train_df, val_df = split_by_unit(df, 0.8, split_seed)
    train_df, val_df, scaler = normalize_features(train_df, val_df, features)
    X_train, y_train = create_sequences(train_df, seq_len, features)
    X_val, y_val = make_test_like_windows(val_df, seq_len, features, config["training"].get("val_cuts_per_engine", 10), split_seed)
    # Range calibration targets: the true remaining life (uncapped), as the official score uses
    val_true = val_df.copy()
    val_true["rul"] = val_true.groupby("unit")["cycles"].transform("max") - val_true["cycles"]
    X_cal, y_cal = make_test_like_windows(val_true, seq_len, features, CALIBRATION_CUTS, split_seed + 1)

    members = [Predictor(os.path.join(member_dir(s), "best_model.pth"), os.path.join(member_dir(s), "scaler.pkl")) for s in seeds]
    for m in members:
        if not (np.allclose(m.scaler.data_min_, scaler.data_min_) and np.allclose(m.scaler.data_max_, scaler.data_max_)):
            raise RuntimeError("A member was trained on a different split: its scaler does not match")

    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=split_seed)
    gbm.fit(window_summary(X_train), y_train)

    def parts(X):
        nn = np.stack([m.predict_windows(X) for m in members])
        return nn, gbm.predict(window_summary(X))

    def score(pred, y):
        m = rul_metrics(pred, y)
        return {"val_nasa_mean": m["nasa"] / len(y), "val_rmse": m["rmse"], "val_mae": m["mae"]}

    # 1. Mixing weight, chosen on validation only
    nn_val, gbm_val = parts(X_val)
    nn_mean_val = nn_val.mean(axis=0)
    by_weight = {w: score(w * nn_mean_val + (1 - w) * gbm_val, y_val) for w in WEIGHT_GRID}
    weight = min(WEIGHT_GRID, key=lambda w: (by_weight[w]["val_nasa_mean"], -w))  # tie: prefer the networks
    members_val = [score(p, y_val) for p in nn_val]
    validation = {
        "single_network": _mean_of(members_val),  # a typical single network: each member scored alone, averaged
        "network_average": by_weight[1.0],
        "gradient_boosting": by_weight[0.0],
        "ensemble": by_weight[weight],
        "members": members_val,
    }

    # 2. RUL range, calibrated on validation (more cut points per engine than training used)
    nn_cal, gbm_cal = parts(X_cal)
    interval = calibrate_interval(weight * nn_cal.mean(axis=0) + (1 - weight) * gbm_cal, y_cal)

    # 3. Write the deployable ensemble
    os.makedirs(DEFAULT_ENSEMBLE_DIR, exist_ok=True)
    names = []
    for k, s in enumerate(seeds):
        names.append(f"member_{k}.pth")
        shutil.copy2(os.path.join(member_dir(s), "best_model.pth"), os.path.join(DEFAULT_ENSEMBLE_DIR, names[-1]))
    shutil.copy2(os.path.join(member_dir(seeds[0]), "scaler.pkl"), os.path.join(DEFAULT_ENSEMBLE_DIR, "scaler.pkl"))
    with open(os.path.join(DEFAULT_ENSEMBLE_DIR, "gbm.pkl"), "wb") as f:
        pickle.dump(gbm, f)
    manifest = {"members": names, "member_seeds": seeds, "split_seed": split_seed, "gbm": "gbm.pkl",
                "nn_weight": weight, "interval": interval}
    with open(os.path.join(DEFAULT_ENSEMBLE_DIR, "ensemble.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 4. Report on the holdout test sets (never used above)
    ens = EnsemblePredictor(DEFAULT_ENSEMBLE_DIR)
    test = {}
    for ds in ("FD001", "FD003"):
        preds, official, capped = evaluate_predictor(ens, ds, cap)
        test_df, _ = load_test_set(ds)
        X = np.stack([build_window(ens.scale(test_df[test_df["unit"] == u]), ens.seq_len) for u in preds["unit"]])
        nn_t, gbm_t = parts(X)
        truth = preds["true_rul"].to_numpy()
        candidates = {"network_average": nn_t.mean(axis=0), "gradient_boosting": gbm_t}
        test[ds] = {
            "ensemble": {**_brief(official), "rmse_capped": round(capped["rmse"], 3),
                         "range_coverage": round(coverage(preds, truth), 3),
                         "range_coverage_capped_truth": round(coverage(preds, np.minimum(truth, cap)), 3),
                         "open_ended_pct": round(float(np.isinf(preds["rul_high"]).mean() * 100), 1),
                         "mean_closed_range_width": round(float((preds["rul_high"] - preds["rul_low"])[np.isfinite(preds["rul_high"])].mean()), 1)},
            "single_network": _mean_of([_brief(rul_metrics(p, truth)) for p in nn_t]),
            **{name: _brief(rul_metrics(p, truth)) for name, p in candidates.items()},
        }
    report = {"nn_weight": weight, "weights_tried": {str(w): round(v["val_nasa_mean"], 4) for w, v in by_weight.items()},
              "interval": interval, "validation": _round(validation), "test": test}
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


def _mean_of(scores):
    return {k: round(float(np.mean([s[k] for s in scores])), 4) for k in scores[0]}


def _brief(m):
    return {k: round(float(m[k]), 3) for k in ("rmse", "mae", "nasa", "bias", "within_10_pct")}


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v) for v in d]
    return round(float(d), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=N_MEMBERS, help="parallel training processes")
    parser.add_argument("--threads", type=int, default=2, help="torch threads per process")
    parser.add_argument("--build-only", action="store_true", help="skip training; use members in runs/ensemble/")
    args = parser.parse_args()
    config = load_config()
    if not args.build_only:
        train_members(config, args.workers, args.threads)
    build(config)


if __name__ == "__main__":
    main()
