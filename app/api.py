"""
Flask REST API serving the trained RUL model.

    python app/api.py          # http://localhost:5000

Endpoints (all JSON):
    GET  /api/health                 model + config info
    POST /api/predict                RUL (and its range) from an engine's recent sensor history
    GET  /api/fleet                  prediction for every engine of the holdout test set
    GET  /api/engines/<unit>         one test engine: sensor history + prediction over time
    GET  /api/metrics                test-set accuracy, error distribution, benchmark table
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from inference import DEFAULT_SCALER_PATH, Predictor, health_status, load_deployed_predictor  # noqa: E402
from evaluate import evaluate_predictor, load_test_set  # noqa: E402
from train import DEFAULT_CONFIG, load_config  # noqa: E402

MAX_CYCLES = 1000  # refuse absurdly large payloads


def _benchmark_rows():
    """Mean results per configuration from results/*.csv (written by experiments.py / baselines.py)."""
    frames = [pd.read_csv(os.path.join(ROOT, "results", f)) for f in ("experiments.csv", "baselines.csv")
              if os.path.exists(os.path.join(ROOT, "results", f))]
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True)
    cols = ["val_nasa_mean", "val_rmse", "FD001_rmse", "FD001_mae", "FD001_nasa", "FD003_rmse"]
    # same order as model selection: validation NASA score, never the test set
    agg = df.groupby("config")[cols].agg(["mean", "std"]).sort_values(("val_nasa_mean", "mean"))
    seeds = df.groupby("config")["seed"].count()
    rows = []
    for cfg, r in agg.iterrows():
        row = {"config": cfg, "seeds": int(seeds[cfg])}
        for c in cols:
            row[c] = round(float(r[(c, "mean")]), 6)
            row[f"{c}_std"] = None if pd.isna(r[(c, "std")]) else round(float(r[(c, "std")]), 6)
        rows.append(row)
    return rows


def _ensemble_report():
    """Validation and test comparison written by src/ensemble.py (one network, average, boosting, ensemble)."""
    path = os.path.join(ROOT, "results", "ensemble.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    return {k: report[k] for k in ("nn_weight", "validation", "test") if k in report}


def _selected_config():
    path = os.path.join(ROOT, "results", "selected_model.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("config")


def _range(low, high):
    """JSON form of a RUL range; rul_high is None when there is no upper end (a healthy-looking engine)."""
    return {"rul_low": max(0, int(round(float(low)))),
            "rul_high": int(round(float(high))) if np.isfinite(high) else None}


def create_app(model_path=None, scaler_path=DEFAULT_SCALER_PATH, config_path=DEFAULT_CONFIG):
    """Serves the deployed model (the ensemble when built), or the checkpoint at model_path if given."""
    config = load_config(config_path)
    predictor = load_deployed_predictor(config) if model_path is None else Predictor(model_path, scaler_path, config=config)
    has_range = predictor.interval_for(np.zeros(1)) is not None  # the ensemble has a calibrated RUL range
    dataset = config["data"]["dataset_name"]
    rul_cap = config["data"]["rul_max_cap"]

    # Pre-compute the holdout test set once: these are the engines the dashboard shows.
    test_df, true_rul = load_test_set(dataset)
    fleet, official, capped = evaluate_predictor(predictor, dataset, rul_cap)
    trajectory_cache = {}

    app = Flask(__name__)
    CORS(app)  # the Vite dev server proxies /api, but allow direct calls too

    def engine_summary(row):
        rul = max(0, int(round(row.predicted_rul)))
        return {
            "unit": int(row.unit),
            "n_cycles": int(row.n_cycles),
            "predicted_rul": rul,
            **(_range(row.rul_low, row.rul_high) if has_range else {}),
            "true_rul": int(row.true_rul),
            "error": round(float(row.predicted_rul - row.true_rul), 1),
            "status": health_status(rul),
            "typical_error": round(official["mae"], 1),
        }

    def range_report():
        """How often the true RUL of the test engines falls inside the predicted range."""
        if not has_range:
            return None
        truth, low, high = fleet["true_rul"], fleet["rul_low"], fleet["rul_high"]
        closed = np.isfinite(high)
        return {
            "level": predictor.interval_level,
            "coverage": round(float(((truth >= low) & (truth <= high)).mean()), 3),
            "open_ended_pct": round(float((~closed).mean() * 100), 1),
            "mean_width_closed": round(float((high - low)[closed].mean()), 1) if closed.any() else None,
        }

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model": predictor.spec,
            "features": predictor.features,
            "sequence_length": predictor.seq_len,
            "n_parameters": predictor.n_parameters,
            "ensemble": predictor.describe() if hasattr(predictor, "describe") else None,
            "dataset": dataset,
            "training_datasets": [dataset] + list(config["data"].get("extra_datasets", [])),
            "thresholds": {"critical": 30, "warning": 60},
            "checkpoint": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in predictor.checkpoint_info.items()},
        })

    @app.post("/api/predict")
    def predict():
        data = request.get_json(force=True, silent=True)
        if isinstance(data, dict) and "cycles" in data:
            cycles = data["cycles"]
        elif isinstance(data, dict):
            cycles = [data]  # a single cycle (legacy form)
        else:
            return jsonify({"error": 'Body must be {"cycles": [{feature: value, ...}, ...]} (oldest cycle first)'}), 400
        if not isinstance(cycles, list) or not cycles:
            return jsonify({"error": "'cycles' must be a non-empty list of objects"}), 400
        if len(cycles) > MAX_CYCLES:
            return jsonify({"error": f"At most {MAX_CYCLES} cycles per request"}), 400

        try:
            raw = np.array([[float(c[f]) for f in predictor.features] for c in cycles], dtype=np.float64)
        except KeyError as e:
            return jsonify({"error": f"Missing feature: {e}"}), 400
        except (TypeError, ValueError) as e:
            return jsonify({"error": f"Invalid value: {e}. Each cycle must map every feature to a number"}), 400
        if not np.all(np.isfinite(raw)):
            return jsonify({"error": "Feature values must be finite numbers"}), 400

        pred = predictor.predict_history(raw)
        rul = max(0, int(round(pred)))
        interval = predictor.interval_for(np.array([pred]))
        body = {
            "rul": rul,
            **(_range(interval[0][0], interval[1][0]) if interval is not None else {}),
            "rul_raw": round(pred, 2),
            "status": health_status(rul),
            "cycles_received": len(cycles),
            "cycles_used": min(len(cycles), predictor.seq_len),
            "typical_error": round(official["mae"], 1),
        }
        if len(cycles) < predictor.seq_len:
            body["warning"] = (f"Only {len(cycles)} cycle(s) given; the model reads {predictor.seq_len}. "
                               "Short histories are padded and predictions get much less accurate "
                               "(a single cycle roughly doubles the error).")
        return jsonify(body)

    @app.get("/api/fleet")
    def fleet_view():
        engines = [engine_summary(r) for r in fleet.itertuples()]
        counts = {s: sum(e["status"] == s for e in engines) for s in ("critical", "warning", "healthy")}
        return jsonify({"dataset": dataset, "engines": engines, "counts": counts, "typical_error": round(official["mae"], 1)})

    @app.get("/api/engines/<int:unit>")
    def engine_view(unit):
        match = fleet[fleet["unit"] == unit]
        if match.empty:
            return jsonify({"error": f"Unknown engine {unit}"}), 404
        row = next(match.itertuples())
        raw = test_df[test_df["unit"] == unit]
        if unit not in trajectory_cache:
            trajectory_cache[unit] = predictor.predict_trajectory(raw[predictor.features])
        traj = trajectory_cache[unit]
        interval = predictor.interval_for(traj)
        n = len(raw)
        final_true = float(true_rul[unit - 1])
        points = []
        # what the model would have predicted after each cycle (and its range), vs the true RUL at that cycle
        for i, (c, p) in enumerate(zip(raw["cycles"], traj)):
            point = {"cycle": int(c), "predicted_rul": round(max(0.0, float(p)), 1), "true_rul": final_true + (n - 1 - i)}
            if interval is not None:
                point.update(_range(interval[0][i], interval[1][i]))
            points.append(point)
        return jsonify({
            **engine_summary(row),
            "cycles": raw["cycles"].astype(int).tolist(),
            "trajectory": points,
            "sensors": {f: raw[f].round(4).tolist() for f in predictor.features},
        })

    @app.get("/api/metrics")
    def metrics_view():
        errors = (fleet["predicted_rul"] - fleet["true_rul"]).to_numpy()
        counts, edges = np.histogram(errors, bins=np.arange(-50, 55, 5))
        return jsonify({
            "dataset": dataset,
            "official": official,
            "capped": capped,
            "range": range_report(),
            "rul_cap": rul_cap,
            "error_histogram": [{"from": int(a), "to": int(b), "count": int(c)} for a, b, c in zip(edges[:-1], edges[1:], counts)],
            "scatter": [{"unit": int(r.unit), "true_rul": int(r.true_rul), "predicted_rul": round(float(r.predicted_rul), 1)} for r in fleet.itertuples()],
            "benchmark": _benchmark_rows(),
            "selected_config": _selected_config(),
            "ensemble": _ensemble_report(),
        })

    return app


if __name__ == "__main__":
    # Local only. For a production server use a WSGI server with the factory, e.g.
    #   waitress-serve --call --port 5000 api:create_app   (run from app/)
    print("[API] serving on http://localhost:5000")
    create_app().run(host="127.0.0.1", port=5000, debug=False)
