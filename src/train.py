"""
Train the RUL model.

    python src/train.py                       # uses config.yaml, writes models/best_model.pth + models/scaler.pkl
    python src/train.py --seed 7 --out-dir runs/try1

One network. The deployed model is the ensemble built by ensemble.py from the study's runs.
"""
import argparse
import os
import pickle
import random
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from preprocessing import (add_rul, create_sequences, fit_scaler, load_and_combine_datasets, raw_columns, scaled_frame,
                           split_engines)
from models import build_model
from inference import ROOT, build_window, model_spec_from_config
from metrics import rul_metrics

DEFAULT_CONFIG = os.path.join(ROOT, "config.yaml")
DEFAULT_OUT_DIR = os.path.join(ROOT, "models")


class NASAScore(nn.Module):
    """
    Custom PyTorch Loss Function for the NASA CMAPSS dataset.
    Penalizes late predictions (d >= 0) exponentially more aggressively than early ones (d < 0).
    """
    def __init__(self) -> None:
        super(NASAScore, self).__init__()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        Computes the NASA Score loss.
        """
        d = y_pred - y_true

        # Clamp differences so dramatic exponents don't overflow during early training instability
        d = torch.clamp(d, min=-100.0, max=100.0)

        # NASA formula: exp(-d/13) - 1 for early predictions (d < 0), exp(d/10) - 1 for late ones.
        # torch.where instead of boolean masks: same values, and no GPU-to-CPU sync on every batch.
        return torch.where(d < 0, torch.exp(-d / 13.0), torch.exp(d / 10.0)).sub(1.0).sum()


def load_config(config_path: str = DEFAULT_CONFIG) -> Dict[str, Any]:
    """
    Loads all hyperparameters and settings from a YAML configuration file.
    """
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    """Seeds every random number generator the pipeline touches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_test_like_windows(df, seq_len, feature_cols, cuts_per_unit, seed, min_cycles=19):
    """
    Validation samples that mimic the official test protocol: each validation engine is cut off
    at random points (as the test engines are truncated before failure) and only the window
    ending at the cut is scored, padded exactly like evaluate.py when fewer than seq_len cycles
    are available. min_cycles: the shortest history to cut at (config val_min_cycles; 19 matches
    the shortest test engine, in FD004).
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for unit_id in df['unit'].unique():
        unit_df = df[df['unit'] == unit_id]
        features = unit_df[feature_cols].to_numpy(dtype=np.float32)
        targets = unit_df['rul'].to_numpy(dtype=np.float32)
        low = min(min_cycles, len(features))
        for cut in rng.integers(low, len(features) + 1, size=cuts_per_unit):
            X.append(build_window(features[:cut], seq_len))
            y.append(targets[cut - 1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def predictions_collapsed(pred, target, min_spread_ratio=0.25):
    """
    True when a model ignores its input: its predictions vary far less than the targets do.
    Collapsed runs predict one constant RUL (spread ~0); healthy runs spread their validation
    predictions over more than 0.9 of the target spread, so 0.25 leaves a wide margin either way.
    """
    return float(np.std(pred)) < min_spread_ratio * float(np.std(target))


@torch.no_grad()
def predict_array(model, X, device, batch_size=2048):
    model.eval()
    out = [model(torch.as_tensor(X[i:i + batch_size], device=device)).squeeze(1).cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out)


def prepare_data(config, split_seed, cal_cuts=None):
    """
    Everything a model is trained and validated on, for one engine split (shared by train.py,
    baselines.py and ensemble.py so they can never drift apart):
    engines split per dataset into train / validation / calibration; the scaler fitted on the
    training engines only; every sliding training window; test-like validation windows. With
    cal_cuts, also test-like calibration windows whose targets are the TRUE remaining life
    (not capped), as the official test answers are.
    """
    data_cfg, train_cfg = config['data'], config['training']
    seq_len = data_cfg['sequence_length']
    df = add_rul(load_and_combine_datasets(data_cfg['dataset_name'], data_cfg.get('extra_datasets', []), verbose=False),
                 max_rul_cap=data_cfg['rul_max_cap'])
    parts = split_engines(df, split_seed, train_cfg.get('val_fraction', 0.1), train_cfg.get('calibration_fraction', 0.1))
    raw_cols = raw_columns(data_cfg)
    scaler = fit_scaler(parts['train'], data_cfg)
    frames = {k: scaled_frame(v, scaler, raw_cols)[0] for k, v in parts.items()}
    cols = scaled_frame(parts['train'].head(1), scaler, raw_cols)[1]
    min_cycles = train_cfg.get('val_min_cycles', 19)
    out = {'scaler': scaler, 'raw_cols': raw_cols, 'input_cols': cols, 'frames': frames,
           'n_engines': {k: int(v['unit'].nunique()) for k, v in parts.items()}}
    out['X_train'], out['y_train'] = create_sequences(frames['train'], seq_len, cols)
    out['X_val'], out['y_val'] = make_test_like_windows(frames['val'], seq_len, cols, train_cfg.get('val_cuts_per_engine', 20),
                                                        split_seed, min_cycles)
    if cal_cuts and len(frames['cal']):
        cal = frames['cal'].copy()
        cal['rul'] = cal.groupby('unit')['cycles'].transform('max') - cal['cycles']
        out['X_cal'], out['y_cal'] = make_test_like_windows(cal, seq_len, cols, cal_cuts, split_seed + 1, min_cycles)
        out['cal_dataset'] = np.repeat(cal.groupby('unit', sort=False)['dataset'].first().to_numpy(), cal_cuts)
    return out


def _fit(spec, X_train, y_train, X_val, y_val, train_cfg, device, loader_seed, checkpoint_path, meta, log):
    """
    One training attempt. Saves the best checkpoint (by test-like validation NASA score) and
    returns (best metrics, epochs run, collapsed). Stops early, as collapsed, when the best model
    so far still predicts an almost constant RUL after `collapse_check_epoch` epochs.

    The training windows live on the device and are shuffled there: feeding a GPU 64 windows at a
    time from Python would leave it idle most of the time.
    """
    X_all = torch.as_tensor(X_train, device=device)
    y_all = torch.as_tensor(y_train, device=device).unsqueeze(1)
    n, batch_size = len(X_all), train_cfg['batch_size']
    shuffler = torch.Generator().manual_seed(loader_seed)
    model = build_model(**spec).to(device)
    log(f"Training {spec['model_type']} (hidden {spec['hidden_size']}, layers {spec['num_layers']}) on {device}")

    nasa_criterion = NASAScore()
    optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])
    # Halve the learning rate whenever validation stalls for 5 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)

    best = {"val_nasa_mean": float('inf')}
    best_collapsed = True
    early_stop_patience = train_cfg.get('early_stopping_patience', 15)
    check_epoch = train_cfg.get('collapse_check_epoch', 5)
    patience_counter = 0
    epoch = 0

    for epoch in range(1, train_cfg['epochs'] + 1):
        model.train()
        train_loss = torch.zeros((), device=device)
        train_sq = torch.zeros((), device=device)
        order = torch.randperm(n, generator=shuffler).to(device)
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            X_batch, y_batch = X_all[idx], y_all[idx]
            y_pred = model(X_batch)
            loss = nasa_criterion(y_pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.detach()
            train_sq += torch.sum((y_pred.detach() - y_batch) ** 2)
        avg_train_loss = train_loss.item() / n
        train_rmse = (train_sq.item() / n) ** 0.5

        # Validation on test-like windows
        val_pred = predict_array(model, X_val, device)
        val = rul_metrics(val_pred, y_val)
        val_nasa_mean = val['nasa'] / len(y_val)
        scheduler.step(val_nasa_mean)

        log(f"Epoch {epoch:03d} | Train NASA/sample: {avg_train_loss:7.3f} (RMSE {train_rmse:5.2f}) | "
            f"Val NASA/sample: {val_nasa_mean:7.3f} (RMSE {val['rmse']:5.2f})")

        # Save the best checkpoint. It describes itself, so inference can never load it into the wrong architecture.
        if val_nasa_mean < best["val_nasa_mean"]:
            best = {"val_nasa_mean": val_nasa_mean, "val_rmse": val['rmse'], "val_mae": val['mae'], "best_epoch": epoch}
            best_collapsed = predictions_collapsed(val_pred, y_val)
            patience_counter = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'best_val_loss': val_nasa_mean, **meta},
                       checkpoint_path)
            log(f"  --> New best model saved at epoch {epoch}")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                log(f"\nEarly stopping: no improvement for {early_stop_patience} consecutive epochs.")
                break

        if epoch == check_epoch and best_collapsed:
            break  # a collapsed network has (near-)zero gradients: more epochs will not rescue it

    return best, epoch, best_collapsed


def train_pipeline(config: Dict[str, Any], out_dir: str = DEFAULT_OUT_DIR, seed: int = None, verbose: bool = True,
                   split_seed: int = None) -> Dict[str, Any]:
    """
    Trains one model and saves the best checkpoint (by test-like validation NASA score) and the
    fitted scaler to out_dir. Returns a summary of the run.

    `seed` sets the initial weights and batch order. `split_seed` (default: same as seed) sets the
    train/validation engine split and the validation cut points; ensemble members share one.
    """
    log = print if verbose else (lambda *args, **kwargs: None)
    data_cfg = config['data']
    train_cfg = config['training']
    seed = config['system']['seed'] if seed is None else seed
    split_seed = seed if split_seed is None else split_seed
    set_seed(seed)
    started = time.time()

    # 1-4. Load the datasets, split by engine (train / validation / calibration, per dataset), fit the
    #      scaler on training engines only, build training and test-like validation windows
    datasets = [data_cfg['dataset_name']] + list(data_cfg.get('extra_datasets', []))
    log(f"Loading datasets: {' + '.join(datasets)}...")
    data = prepare_data(config, split_seed)
    log(f"Split by engine (seed {split_seed}): {data['n_engines']}")
    seq_len = data_cfg['sequence_length']
    X_train, y_train, X_val, y_val = data['X_train'], data['y_train'], data['X_val'], data['y_val']
    os.makedirs(out_dir, exist_ok=True)
    scaler_path = os.path.join(out_dir, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(data['scaler'], f)
    log(f"Scaler saved to {scaler_path}")
    log(f"Windows of length {seq_len}: {len(X_train)} train, {len(X_val)} test-like validation")

    # 5. Model spec. The network predicts standardized RUL; mean and std of the training targets map
    #    it back to cycles (see models.build_model) and are saved in the spec with the checkpoint.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = {**model_spec_from_config(config, input_size=len(data['input_cols'])),
            "output_offset": float(np.mean(y_train)), "output_scale": float(np.std(y_train))}
    checkpoint_path = os.path.join(out_dir, "best_model.pth")
    meta = {'model_spec': spec, 'features': list(data['raw_cols']), 'sequence_length': seq_len, 'datasets': datasets,
            'rul_max_cap': data_cfg['rul_max_cap'], 'seed': seed, 'split_seed': split_seed}

    # 6. Train; if the best model only predicts a constant (a collapsed run), restart from fresh weights.
    #    The data split and scaler stay the same: only the initial weights and batch order change.
    max_restarts = train_cfg.get('max_restarts', 2)
    for attempt in range(max_restarts + 1):
        if attempt:
            set_seed(seed + 1000 * attempt)
        best, epoch, collapsed = _fit(spec, X_train, y_train, X_val, y_val, train_cfg, device,
                                      seed + 1000 * attempt, checkpoint_path, {**meta, 'restarts': attempt}, log)
        if not collapsed:
            break
        log(f"\nAttempt {attempt + 1}: the best model predicts an almost constant RUL (collapsed run). "
            + ("Restarting from fresh weights." if attempt < max_restarts else "No restarts left."))

    summary = {**best, "seed": seed, "split_seed": split_seed, "epochs_run": epoch, "restarts": attempt, "collapsed": collapsed,
               "train_seconds": round(time.time() - started, 1), "out_dir": out_dir}
    if collapsed:
        log(f"WARNING: still collapsed after {max_restarts} restarts; the saved model is not usable.")
    log(f"\nTraining complete. Best epoch {best['best_epoch']} | val NASA/sample {best['val_nasa_mean']:.3f} | "
        f"val RMSE {best['val_rmse']:.2f}. Saved to {checkpoint_path}")
    log(f">>> Next: python src/evaluate.py --model {checkpoint_path} --dataset FD001 to score it on a holdout test set <<<")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train the CMAPSS RUL model.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--seed", type=int, help="override system.seed")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="where to write best_model.pth and scaler.pkl")
    args = parser.parse_args()
    train_pipeline(load_config(args.config), out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
