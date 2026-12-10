"""
Seed + hyper-parameter study.

Trains every configuration in GRID with several seeds (in parallel), scores each run on its
test-like validation set (the ONLY thing used to choose a model) and on the four holdout test sets
(reported, never used for choosing), then writes results/experiments.csv and results/summary.md.

Every run uses the same engine split (config system.seed); seeds change only the initial weights
and batch order. Configurations are therefore compared on the same validation engines, and the
chosen configuration's five runs are the deployed ensemble's networks (src/ensemble.py).

    python src/experiments.py              # run the study (resumable: finished runs are skipped)
    python src/experiments.py --finalize   # ship the best run (chosen on validation) to models/
"""
import argparse
import copy
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import torch

from inference import ROOT, Predictor
from train import DEFAULT_CONFIG, load_config, train_pipeline
from evaluate import evaluate_predictor

RUNS_DIR = os.path.join(ROOT, "runs")
RESULTS_DIR = os.path.join(ROOT, "results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "experiments.csv")
BASELINES_CSV = os.path.join(RESULTS_DIR, "baselines.csv")

# name -> overrides of config.yaml (dotted keys)
GRID = {
    "lstm_w40_h64": {"training.model_type": "lstm", "data.sequence_length": 40, "training.hidden_size": 64, "training.learning_rate": 0.001},
    "lstm_w30_h64": {"training.model_type": "lstm", "data.sequence_length": 30, "training.hidden_size": 64, "training.learning_rate": 0.001},
    "lstm_w40_h128": {"training.model_type": "lstm", "data.sequence_length": 40, "training.hidden_size": 128, "training.learning_rate": 0.001},
    "cnn_lstm_w40_h64": {"training.model_type": "cnn_lstm", "data.sequence_length": 40, "training.hidden_size": 64, "training.learning_rate": 0.001},
    "transformer_w40_d64": {"training.model_type": "transformer", "data.sequence_length": 40, "training.hidden_size": 64,
                            "training.learning_rate": 0.0005},
    "transformer_w40_d128": {"training.model_type": "transformer", "data.sequence_length": 40, "training.hidden_size": 128,
                             "training.learning_rate": 0.0005},
}
SEEDS = [42, 43, 44]
EXTRA_SEEDS_FOR_BEST = [45, 46]
TEST_SETS = ["FD001", "FD002", "FD003", "FD004"]
METRICS = ["val_nasa_mean", "val_rmse"] + [f"{ds}_{m}" for ds in TEST_SETS for m in ("rmse", "mae", "nasa", "rmse_capped")]


def with_overrides(config, overrides):
    config = copy.deepcopy(config)
    for dotted, value in overrides.items():
        section, key = dotted.split(".")
        config[section][key] = value
    return config


def run_dir(name, seed):
    return os.path.join(RUNS_DIR, name, f"seed{seed}")


def run_one(name, seed, threads):
    torch.set_num_threads(threads)
    base = load_config()
    config = with_overrides(base, GRID[name])
    out_dir = run_dir(name, seed)
    summary = train_pipeline(config, out_dir=out_dir, seed=seed, split_seed=base["system"]["seed"], verbose=False)

    predictor = Predictor(os.path.join(out_dir, "best_model.pth"), os.path.join(out_dir, "scaler.pkl"))
    row = {"config": name, "seed": seed, **{k: summary[k] for k in ("val_nasa_mean", "val_rmse", "val_mae", "best_epoch", "epochs_run",
                                                         "restarts", "collapsed", "train_seconds")}}
    for ds in TEST_SETS:
        _, official, capped = evaluate_predictor(predictor, ds, config["data"]["rul_max_cap"])
        row.update({f"{ds}_rmse": official["rmse"], f"{ds}_mae": official["mae"], f"{ds}_nasa": official["nasa"],
                    f"{ds}_bias": official["bias"], f"{ds}_rmse_capped": capped["rmse"]})
    return row


def load_results(path=RESULTS_CSV):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def run_jobs(jobs, workers, threads):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, name, seed, threads): (name, seed) for name, seed in jobs}
        for fut in as_completed(futures):
            row = fut.result()
            # append immediately so an interrupted study keeps its finished runs
            pd.DataFrame([row]).to_csv(RESULTS_CSV, mode="a", header=not os.path.exists(RESULTS_CSV), index=False)
            print(f"done {row['config']:20s} seed {row['seed']} | val NASA/sample {row['val_nasa_mean']:.3f} "
                  f"| test RMSE " + " ".join(f"{row[f'{ds}_rmse']:.2f}" for ds in TEST_SETS) + f" | restarts {row['restarts']}"
                  f"{' (STILL COLLAPSED)' if row['collapsed'] else ''} | {row['train_seconds']:.0f}s", flush=True)


def pending(names, seeds):
    done = load_results()
    finished = set(zip(done["config"], done["seed"])) if len(done) else set()
    return [(n, s) for n in names for s in seeds if (n, s) not in finished]


def best_config(results):
    """Choose on validation only: lowest mean test-like validation NASA score per sample."""
    return results.groupby("config")["val_nasa_mean"].mean().idxmin()


def write_summary(results):
    baselines = load_results(BASELINES_CSV)
    table = pd.concat([results, baselines], ignore_index=True) if len(baselines) else results
    chosen = best_config(results)
    agg = table.groupby("config")[METRICS].agg(["mean", "std"])
    n = table.groupby("config")["seed"].count()

    def fmt(cfg, metric, digits):
        m, s = agg.loc[cfg, (metric, "mean")], agg.loc[cfg, (metric, "std")]
        return f"{m:.{digits}f} ± {s:.{digits}f}" if pd.notna(s) else f"{m:.{digits}f}"

    order = agg[("val_nasa_mean", "mean")].sort_values().index
    lines = [
        "# Experiment summary",
        "",
        "Mean ± standard deviation over seeds; all runs share one engine split. **Validation** (test-like windows from",
        "held-out training engines of all four datasets) is the only thing used to choose a model; the test columns are",
        "reported for information. NASA = total NASA score over each test set's engines (lower is better).",
        "",
        "| Config | Seeds | Val NASA/sample | Val RMSE | " + " | ".join(f"{ds} RMSE" for ds in TEST_SETS) + " | "
        + " | ".join(f"{ds} NASA" for ds in TEST_SETS) + " |",
        "|---|---|---|---|" + "---|" * (2 * len(TEST_SETS)),
    ]
    for cfg in order:
        mark = " **(selected)**" if cfg == chosen else ""
        lines.append(
            f"| {cfg}{mark} | {n[cfg]} | {fmt(cfg, 'val_nasa_mean', 3)} | {fmt(cfg, 'val_rmse', 2)} | "
            + " | ".join(fmt(cfg, f"{ds}_rmse", 2) for ds in TEST_SETS) + " | "
            + " | ".join(fmt(cfg, f"{ds}_nasa", 0) for ds in TEST_SETS) + " |"
        )
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return chosen


def update_config_file(overrides, path=DEFAULT_CONFIG):
    """Rewrite the matching `key: value` lines in config.yaml, keeping its comments."""
    text = open(path, encoding="utf-8").read()
    for dotted, value in overrides.items():
        key = dotted.split(".")[1]
        rendered = f'"{value}"' if isinstance(value, str) else str(value)
        text, count = re.subn(rf"^(\s*{key}:\s*).*$", rf"\g<1>{rendered}", text, count=1, flags=re.M)
        if count != 1:
            raise KeyError(f"{key} not found in {path}")
    open(path, "w", encoding="utf-8").write(text)


def finalize():
    results = load_results()
    chosen = best_config(results)
    runs = results[results["config"] == chosen].sort_values("val_nasa_mean")
    best = runs.iloc[0]  # best seed of the chosen config, again by validation only
    src = run_dir(chosen, int(best["seed"]))
    for fname in ("best_model.pth", "scaler.pkl"):
        shutil.copy2(os.path.join(src, fname), os.path.join(ROOT, "models", fname))
    update_config_file(GRID[chosen])
    info = {"config": chosen, "seed": int(best["seed"]), "overrides": GRID[chosen],
            "run": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in best.to_dict().items()},
            "config_mean_over_seeds": results[results["config"] == chosen][METRICS].mean().round(4).to_dict(),
            "config_std_over_seeds": results[results["config"] == chosen][METRICS].std().round(4).to_dict()}
    with open(os.path.join(RESULTS_DIR, "selected_model.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"Shipped {chosen} seed {int(best['seed'])} to models/ and updated config.yaml")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gpu = torch.cuda.is_available()
    parser.add_argument("--workers", type=int, default=2 if gpu else 3, help="parallel training processes (they share the GPU)")
    parser.add_argument("--threads", type=int, default=2 if gpu else 4, help="torch CPU threads per process")
    parser.add_argument("--finalize", action="store_true", help="copy the best run to models/ and update config.yaml")
    args = parser.parse_args()

    if args.finalize:
        finalize()
        return

    run_jobs(pending(list(GRID), SEEDS), args.workers, args.threads)
    chosen = best_config(load_results())
    print(f"\nBest config on validation: {chosen}. Adding seeds {EXTRA_SEEDS_FOR_BEST} for it.")
    run_jobs(pending([chosen], EXTRA_SEEDS_FOR_BEST), args.workers, args.threads)
    write_summary(load_results())


if __name__ == "__main__":
    main()
