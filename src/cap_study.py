"""
Does the 125-cycle label cap cost accuracy? Train the chosen design with higher caps and compare all
of them on validation engines scored against their TRUE remaining life.

    python src/cap_study.py               # train missing runs (resumable), then score and summarize
    python src/cap_study.py --score-only  # score runs already trained

Training labels are capped (piecewise-linear RUL): a higher cap lets the model predict longer lives,
at the risk of noisier predictions for engines whose wear is not visible yet. The usual validation
score cannot settle this, because its targets are the capped labels, which differ between caps. So
every run is scored on the same validation windows against the true remaining life, as the official
test answers are.

The question is accuracy within a planning horizon of HORIZON = 200 cycles: each validation engine is
cut at random points where it has at most 200 cycles left (and at least 19 recorded cycles). Without a
horizon, cuts early in a long engine's life (300-400 cycles left) dominate every error measure. The
horizon was chosen knowing that the longest true RUL in the test answers is 195; no test answer is
used otherwise. Runs are compared on validation RMSE (the NASA score is meaningless with errors this
large), overall and split at 125 cycles left; the test sets are reported for information.

Writes results/cap_study.csv and results/cap_study.md. It does not change the deployed model, which
keeps the 125 cap: the most precise near failure, where maintenance decisions are made (see README).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

from evaluate import evaluate_predictor, load_test_set
from experiments import GRID, RESULTS_DIR, run_dir, with_overrides
from inference import Predictor, build_window
from metrics import rul_metrics
from train import load_config, prepare_data, train_pipeline

CAPS = [125, 150, 175]
SEEDS = [42, 43, 44]
TEST_SETS = ["FD001", "FD002", "FD003", "FD004"]
CUTS_PER_ENGINE = 50
HORIZON = 200
MIN_CYCLES = 19
CSV_PATH = os.path.join(RESULTS_DIR, "cap_study.csv")
MD_PATH = os.path.join(RESULTS_DIR, "cap_study.md")


def base_config_name():
    with open(os.path.join(RESULTS_DIR, "selected_model.json"), encoding="utf-8") as f:
        return json.load(f)["config"]


def cap_run_dir(name, cap, seed):
    """Cap 125 reuses the study's own runs; other caps get their own folders."""
    return run_dir(name, seed) if cap == 125 else run_dir(f"{name}_cap{cap}", seed)


def train_one(name, cap, seed, threads):
    torch.set_num_threads(threads)
    base = load_config()
    config = with_overrides(base, {**GRID[name], "data.rul_max_cap": cap})
    summary = train_pipeline(config, out_dir=cap_run_dir(name, cap, seed), seed=seed,
                             split_seed=base["system"]["seed"], verbose=False)
    return cap, seed, summary


def train_missing(name, workers, threads):
    todo = [(c, s) for c in CAPS for s in SEEDS if not os.path.exists(os.path.join(cap_run_dir(name, c, s), "best_model.pth"))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(train_one, name, c, s, threads) for c, s in todo]
        for fut in as_completed(futures):
            cap, seed, summary = fut.result()
            print(f"trained cap {cap} seed {seed} | val NASA/sample (capped labels) {summary['val_nasa_mean']:.3f} "
                  f"| best epoch {summary['best_epoch']} | {summary['train_seconds']:.0f}s", flush=True)


def true_rul_validation(config, seed):
    """Validation windows cut where the engine has at most HORIZON cycles left; target: the true remaining life."""
    data = prepare_data(config, seed)
    val, cols, seq_len = data["frames"]["val"], data["input_cols"], config["data"]["sequence_length"]
    rng = np.random.default_rng(seed + 2)
    X, y = [], []
    for unit in val["unit"].unique():
        engine = val[val["unit"] == unit]
        features = engine[cols].to_numpy(np.float32)
        life = len(engine)
        first = max(MIN_CYCLES, life - HORIZON)  # cut no earlier than HORIZON cycles before failure
        for cut in rng.integers(first, life + 1, size=CUTS_PER_ENGINE):
            X.append(build_window(features[:cut], seq_len))
            y.append(life - cut)  # true remaining life after the cut
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), data["scaler"]


def score(name):
    config = with_overrides(load_config(), GRID[name])
    X, y, scaler = true_rul_validation(config, config["system"]["seed"])
    probe = load_test_set("FD002")[0].head(500)
    rows = []
    for cap in CAPS:
        for seed in SEEDS:
            folder = cap_run_dir(name, cap, seed)
            if not os.path.exists(os.path.join(folder, "best_model.pth")):
                continue
            p = Predictor(os.path.join(folder, "best_model.pth"), os.path.join(folder, "scaler.pkl"))
            if not np.allclose(p.scaler.transform(probe[p.features]), scaler.transform(probe[p.features]), atol=1e-5):
                raise RuntimeError(f"{folder} was trained on a different split")
            pred = p.predict_windows(X)
            v = rul_metrics(pred, y)
            near, far = y <= 125, y > 125
            row = {"cap": cap, "seed": seed, "val_true_rmse": v["rmse"], "val_true_mae": v["mae"], "val_true_bias": v["bias"],
                   "val_rmse_up_to_125": rul_metrics(pred[near], y[near])["rmse"],
                   "val_rmse_above_125": rul_metrics(pred[far], y[far])["rmse"]}
            for ds in TEST_SETS:
                _, official, capped = evaluate_predictor(p, ds, 125)
                row.update({f"{ds}_rmse": official["rmse"], f"{ds}_rmse_capped": capped["rmse"], f"{ds}_nasa": official["nasa"]})
            rows.append(row)
            print(f"scored cap {cap} seed {seed} | val RMSE vs true RUL {row['val_true_rmse']:.2f} "
                  f"(up to 125: {row['val_rmse_up_to_125']:.2f}, above: {row['val_rmse_above_125']:.2f})", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(CSV_PATH, index=False)
    write_summary(results, name, len(y), float(np.mean(y > 125)))
    return results


def write_summary(results, name, n_windows, share_above_125):
    cols = ["val_true_rmse", "val_rmse_up_to_125", "val_rmse_above_125", "val_true_bias"] + [f"{ds}_rmse" for ds in TEST_SETS] \
        + [f"{ds}_rmse_capped" for ds in TEST_SETS]
    agg = results.groupby("cap")[cols].agg(["mean", "std"])
    chosen = int(agg[("val_true_rmse", "mean")].idxmin())

    def fmt(cap, col, d):
        m, s = agg.loc[cap, (col, "mean")], agg.loc[cap, (col, "std")]
        return f"{m:.{d}f} ± {s:.{d}f}" if pd.notna(s) else f"{m:.{d}f}"

    lines = [
        "# Label cap study",
        "",
        f"Design: {name}, {len(SEEDS)} seeds per cap, one shared engine split. Validation: {n_windows} windows from the",
        f"validation engines, cut where they have at most {HORIZON} cycles left and scored against the true remaining life",
        f"({share_above_125:.0%} of them above 125 cycles). Test columns for information; single networks, mean ± std over seeds.",
        "",
        "The deployed model keeps the 125 cap even though a higher cap has the lowest overall validation RMSE: 125 is",
        "the most precise where maintenance decisions are made, near failure (column \"up to 125\"). See the README.",
        "",
        "| Cap | Val RMSE (true RUL) | Val RMSE, true RUL up to 125 | Val RMSE, above 125 | Val bias | "
        + " | ".join(f"{ds} RMSE" for ds in TEST_SETS) + " | " + " | ".join(f"{ds} RMSE capped" for ds in TEST_SETS) + " |",
        "|---|---|---|---|---|" + "---|" * (2 * len(TEST_SETS)),
    ]
    for cap in agg.index:
        mark = " **(lowest overall validation RMSE)**" if cap == chosen else " **(deployed)**" if cap == 125 else ""
        lines.append(f"| {cap}{mark} | {fmt(cap, 'val_true_rmse', 2)} | {fmt(cap, 'val_rmse_up_to_125', 2)} | "
                     f"{fmt(cap, 'val_rmse_above_125', 2)} | {fmt(cap, 'val_true_bias', 2)} | "
                     + " | ".join(fmt(cap, f"{ds}_rmse", 2) for ds in TEST_SETS) + " | "
                     + " | ".join(fmt(cap, f"{ds}_rmse_capped", 2) for ds in TEST_SETS) + " |")
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gpu = torch.cuda.is_available()
    parser.add_argument("--workers", type=int, default=2 if gpu else 3, help="parallel training processes")
    parser.add_argument("--threads", type=int, default=2, help="torch CPU threads per process")
    parser.add_argument("--score-only", action="store_true", help="skip training; score runs already trained")
    args = parser.parse_args()
    name = base_config_name()
    if not args.score_only:
        train_missing(name, args.workers, args.threads)
    score(name)


if __name__ == "__main__":
    main()
