"""
Build the deployed ensemble: the study's chosen network design (five seeds), optionally blended with
gradient boosting, plus a calibrated RUL range whose width depends on the engine.

    python src/ensemble.py                 # train any missing member (resumable), then build
    python src/ensemble.py --build-only    # build from members already trained in runs/

The members are the five runs (seeds 42-46) of the configuration experiments.py chose on validation
(results/selected_model.json). They were all trained on one engine split (config system.seed), so
they share a scaler, and none of them trained on the validation or calibration engines.

On the calibration engines only (never used in training or early stopping):
  - the weight between the networks' average and gradient boosting (grid 0, 0.1, ..., 1);
  - the RUL range. Cases are grouped by predicted RUL (bands) and by how much the models in use
    disagree (terciles of the spread of their predictions: the five networks, plus boosting only
    when it gets a weight above 0). In each group, the 10th and 90th
    percentiles of the errors give the range, so about 80% of engines should fall inside it.
    Errors use the TRUE remaining life, not the training label capped at rul_max_cap, because the
    official answers do too. In the top band (predictions of 100+ cycles) the engine still looks
    healthy and its true life can be far beyond the cap, so that range has no upper end.
The holdout test sets are scored afterwards, for reporting only (results/ensemble.json).

Writes models/ensemble/ (members, scaler.pkl, ensemble.json, and gbm.pkl only when boosting is used),
which evaluate.py and the API load in place of the single model.
"""
import argparse
import json
import os
import pickle
import shutil

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from evaluate import evaluate_predictor, load_test_set
from experiments import GRID, RESULTS_DIR, pending, run_dir, run_jobs, with_overrides
from inference import DEFAULT_ENSEMBLE_DIR, EnsemblePredictor, Predictor, build_window, window_summary
from metrics import rul_metrics
from train import load_config, prepare_data

RESULTS_PATH = os.path.join(RESULTS_DIR, "ensemble.json")
SELECTED_PATH = os.path.join(RESULTS_DIR, "selected_model.json")
N_MEMBERS = 5
TEST_SETS = ["FD001", "FD002", "FD003", "FD004"]
WEIGHT_GRID = [round(w, 1) for w in np.arange(0, 1.01, 0.1)]
INTERVAL_LEVEL = 0.8
BAND_EDGES = [25, 50, 75, 100]  # bands of predicted RUL: <25, 25-50, 50-75, 75-100, >=100
SPREAD_LEVELS = 3               # terciles of model disagreement
CALIBRATION_CUTS = 50           # test-like cuts per calibration engine
MIN_PER_CELL = 30


def chosen_config():
    with open(SELECTED_PATH, encoding="utf-8") as f:
        return json.load(f)["config"]


def member_seeds(config):
    base = config["system"]["seed"]
    return [base + k for k in range(N_MEMBERS)]


def _quantiles(resid, level):
    return np.quantile(resid, [(1 - level) / 2, 1 - (1 - level) / 2])


def calibrate_interval(pred, truth, spread=None, level=INTERVAL_LEVEL, spread_levels=SPREAD_LEVELS):
    """
    Error quantiles that bracket `level` of calibration cases, per band of predicted RUL and per
    level of model disagreement (spread terciles). A group with fewer than MIN_PER_CELL cases uses
    its whole band; a band that small uses all cases. The top band has no upper end (hi = None).
    Every range contains its prediction (lo <= 0 <= hi): where the model is consistently early,
    the 10th percentile of the error can be positive, and a range above its own prediction would
    read as a contradiction. This only widens such ranges, on the safe side.
    """
    pred, truth = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    resid = truth - pred
    overall = _quantiles(resid, level)
    bands = np.digitize(pred, BAND_EDGES)
    if spread is None or spread_levels < 2:
        spread_edges, levels = [], np.zeros(len(pred), dtype=int)
    else:
        spread_edges = [float(e) for e in np.quantile(spread, np.arange(1, spread_levels) / spread_levels)]
        levels = np.digitize(spread, spread_edges)
    n_levels = len(spread_edges) + 1
    lo, hi, counts = [], [], []
    for b in range(len(BAND_EDGES) + 1):
        in_band = bands == b
        band_q = _quantiles(resid[in_band], level) if in_band.sum() >= MIN_PER_CELL else overall
        row_lo, row_hi, row_n = [], [], []
        for k in range(n_levels):
            cell = in_band & (levels == k)
            a, z = _quantiles(resid[cell], level) if cell.sum() >= MIN_PER_CELL else band_q
            a, z = min(a, 0.0), max(z, 0.0)
            row_lo.append(round(float(a), 2))
            row_hi.append(None if b == len(BAND_EDGES) else round(float(z), 2))  # top band: "at least"
            row_n.append(int(cell.sum()))
        lo.append(row_lo)
        hi.append(row_hi)
        counts.append(row_n)
    return {"level": level, "edges": BAND_EDGES, "spread_edges": spread_edges, "lo": lo, "hi": hi, "n": counts}


def range_stats(truth, low, high):
    truth, low, high = (np.asarray(a, dtype=np.float64) for a in (truth, low, high))
    closed = np.isfinite(high)
    return {"coverage": round(float(((truth >= low) & (truth <= high)).mean()), 3),
            "open_ended_pct": round(float((~closed).mean() * 100), 1),
            "mean_closed_width": round(float((high - low)[closed].mean()), 1) if closed.any() else None}


def build(config):
    name = chosen_config()
    cfg = with_overrides(config, GRID[name])
    split_seed, cap = config["system"]["seed"], config["data"]["rul_max_cap"]
    seeds = member_seeds(config)

    # Same split and scaler as every member; calibration windows target the true remaining life
    data = prepare_data(cfg, split_seed, cal_cuts=CALIBRATION_CUTS)
    members = [Predictor(os.path.join(run_dir(name, s), "best_model.pth"), os.path.join(run_dir(name, s), "scaler.pkl")) for s in seeds]
    probe = load_test_set("FD002")[0].head(500)[data["raw_cols"]]
    for m in members:
        if not np.allclose(m.scaler.transform(probe), data["scaler"].transform(probe), atol=1e-5):
            raise RuntimeError("A member was trained on a different split: its scaler does not match")

    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=split_seed)
    gbm.fit(window_summary(data["X_train"]), data["y_train"])

    def parts(X):
        return np.stack([m.predict_windows(X) for m in members]).astype(np.float64), gbm.predict(window_summary(X))

    def score(pred, y):
        m = rul_metrics(pred, y)
        return {"nasa_mean": m["nasa"] / len(y), "rmse": m["rmse"], "mae": m["mae"]}

    # 1. Blend weight, chosen on the calibration engines (scored against the capped label, like training)
    nets_cal, gbm_cal = parts(data["X_cal"])
    y_cal_capped = np.minimum(data["y_cal"], cap)
    by_weight = {w: score(w * nets_cal.mean(axis=0) + (1 - w) * gbm_cal, y_cal_capped) for w in WEIGHT_GRID}
    weight = min(WEIGHT_GRID, key=lambda w: (by_weight[w]["nasa_mean"], -w))  # tie: prefer the networks

    # 2. RUL range, calibrated on the same engines against the true remaining life. The spread counts
    #    only the models the deployed ensemble uses (boosting is dropped when its weight is 0).
    use_gbm = weight < 1
    point_cal = weight * nets_cal.mean(axis=0) + (1 - weight) * gbm_cal
    spread_cal = EnsemblePredictor.spread(nets_cal, gbm_cal if use_gbm else None)
    interval = calibrate_interval(point_cal, data["y_cal"], spread_cal)
    band_only = calibrate_interval(point_cal, data["y_cal"], None)  # for comparison in the report

    # Validation engines: how the parts compare (members early-stopped on these, so slightly optimistic)
    nets_val, gbm_val = parts(data["X_val"])
    members_val = [score(p, data["y_val"]) for p in nets_val]
    validation = {
        "single_network": _mean_of(members_val),  # a typical single network: each member scored alone, averaged
        "network_average": score(nets_val.mean(axis=0), data["y_val"]),
        "gradient_boosting": score(gbm_val, data["y_val"]),
        "ensemble": score(weight * nets_val.mean(axis=0) + (1 - weight) * gbm_val, data["y_val"]),
        "members": members_val,
    }

    # 3. Write the deployable ensemble
    os.makedirs(DEFAULT_ENSEMBLE_DIR, exist_ok=True)
    for old in os.listdir(DEFAULT_ENSEMBLE_DIR):
        if old.startswith("member_"):
            os.remove(os.path.join(DEFAULT_ENSEMBLE_DIR, old))
    names = []
    for k, s in enumerate(seeds):
        names.append(f"member_{k}.pth")
        shutil.copy2(os.path.join(run_dir(name, s), "best_model.pth"), os.path.join(DEFAULT_ENSEMBLE_DIR, names[-1]))
    shutil.copy2(os.path.join(run_dir(name, seeds[0]), "scaler.pkl"), os.path.join(DEFAULT_ENSEMBLE_DIR, "scaler.pkl"))
    gbm_path = os.path.join(DEFAULT_ENSEMBLE_DIR, "gbm.pkl")
    if use_gbm:
        with open(gbm_path, "wb") as f:
            pickle.dump(gbm, f)
    elif os.path.exists(gbm_path):
        os.remove(gbm_path)  # weight 0: the deployed ensemble does not use it
    manifest = {"config": name, "members": names, "member_seeds": seeds, "split_seed": split_seed,
                "gbm": "gbm.pkl" if use_gbm else None, "nn_weight": weight, "interval": interval}
    with open(os.path.join(DEFAULT_ENSEMBLE_DIR, "ensemble.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 4. Report on the holdout test sets (never used above)
    ens = EnsemblePredictor(DEFAULT_ENSEMBLE_DIR)
    test, pooled = {}, {"truth": [], "low": [], "high": [], "spread": [], "low_b": [], "high_b": []}
    for ds in TEST_SETS:
        preds, official, capped = evaluate_predictor(ens, ds, cap)
        test_df, _ = load_test_set(ds)
        X = np.stack([build_window(ens.scale(test_df[test_df["unit"] == u]), ens.seq_len) for u in preds["unit"]])
        nets_t, gbm_t = parts(X)
        truth = preds["true_rul"].to_numpy()
        spread = EnsemblePredictor.spread(nets_t, gbm_t if use_gbm else None)
        ens_b = _band_only_predictor(ens, band_only)
        low_b, high_b = ens_b.interval_for(preds["predicted_rul"].to_numpy())
        test[ds] = {
            "ensemble": {**_brief(official), "rmse_capped": round(capped["rmse"], 3),
                         "range": range_stats(truth, preds["rul_low"], preds["rul_high"]),
                         "range_band_only": range_stats(truth, low_b, high_b)},
            "single_network": _mean_of([_brief(rul_metrics(p, truth)) for p in nets_t]),
            "network_average": _brief(rul_metrics(nets_t.mean(axis=0), truth)),
            "gradient_boosting": _brief(rul_metrics(gbm_t, truth)),
        }
        for key, values in (("truth", truth), ("low", preds["rul_low"]), ("high", preds["rul_high"]), ("spread", spread),
                            ("low_b", low_b), ("high_b", high_b)):
            pooled[key].append(np.asarray(values, dtype=np.float64))
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}
    by_spread = {}
    levels = np.digitize(pooled["spread"], interval["spread_edges"])
    for k, label in enumerate(["low", "medium", "high"][:len(interval["spread_edges"]) + 1]):
        sel = levels == k
        by_spread[label] = {"engines": int(sel.sum()),
                            "range": range_stats(pooled["truth"][sel], pooled["low"][sel], pooled["high"][sel]),
                            "range_band_only": range_stats(pooled["truth"][sel], pooled["low_b"][sel], pooled["high_b"][sel])}

    report = {"config": name, "nn_weight": weight,
              "weights_tried": {str(w): round(v["nasa_mean"], 4) for w, v in by_weight.items()},
              "calibration_engines": data["n_engines"]["cal"], "interval": interval, "interval_band_only": band_only,
              "validation": _round(validation), "test": test, "test_by_model_disagreement": by_spread}
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("config", "nn_weight", "test", "test_by_model_disagreement")}, indent=2))
    return report


def _band_only_predictor(ens, interval):
    """A view of the ensemble that uses the band-only range (for the comparison in the report)."""
    view = object.__new__(EnsemblePredictor)
    view._edges = np.asarray(interval["edges"], dtype=np.float64)
    view._spread_edges = np.asarray([], dtype=np.float64)
    view._lo = np.asarray(interval["lo"], dtype=np.float64)
    view._hi = np.asarray([[np.inf if v is None else v for v in row] for row in interval["hi"]], dtype=np.float64)
    return view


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
    parser.add_argument("--workers", type=int, default=2, help="parallel training processes for missing members")
    parser.add_argument("--threads", type=int, default=2, help="torch CPU threads per process")
    parser.add_argument("--build-only", action="store_true", help="skip training; use members already in runs/")
    args = parser.parse_args()
    config = load_config()
    if not args.build_only:
        run_jobs(pending([chosen_config()], member_seeds(config)), args.workers, args.threads)
    build(config)


if __name__ == "__main__":
    main()
