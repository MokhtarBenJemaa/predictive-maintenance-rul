"""
Export the API's answers as static JSON files for the online demo (GitHub Pages has no server).

    python app/export_static.py --out frontend/dist-pages/data

Writes health.json, fleet-FD00X.json, metrics-FD00X.json and engines/FD00X/<unit>.json for the
four test sets: exactly what the dashboard reads (see staticPath in frontend/src/api.js). The
answers come from the real API (Flask test client), so the demo shows the deployed model's real
predictions.

POST /api/predict scores new data, so it cannot be a file. Instead the deployed model is exported
to model.onnx (src/onnx_export.py) and runs in the browser; predict.json gives the browser the
columns, limits and thresholds the API uses (see frontend/src/browserModel.js).
"""
import argparse
import json
import os

import torch

from api import DATASETS, MAX_CYCLES, create_app
from evaluate import load_test_set
from inference import load_deployed_predictor
from onnx_export import export_onnx


def write(path, response):
    if response.status_code != 200:
        raise RuntimeError(f"{path}: API answered {response.status_code}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(response.get_json(), f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output folder (the static site's data/ folder)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="where the networks run (the GPU makes the per-cycle trajectories much faster)")
    args = parser.parse_args()
    client = create_app(device=args.device).test_client()
    health = client.get("/api/health")
    write(os.path.join(args.out, "health.json"), health)
    health = health.get_json()

    # the browser model (exported on the CPU, where inference always runs) and what the API adds around it
    predictor = load_deployed_predictor()
    test_df, _ = load_test_set("FD002")
    example = test_df[test_df["unit"] == 1][predictor.features]
    export_onnx(predictor, os.path.join(args.out, "model.onnx"), example.to_numpy())
    answer = client.post("/api/predict", json={"cycles": example.to_dict("records")}).get_json()
    meta = {"model": "model.onnx", "features": health["features"], "sequence_length": health["sequence_length"],
            "max_cycles": MAX_CYCLES, "thresholds": health["thresholds"], "typical_error": answer["typical_error"]}
    with open(os.path.join(args.out, "predict.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"model.onnx: {os.path.getsize(os.path.join(args.out, 'model.onnx')) / 1e6:.1f} MB", flush=True)
    for ds in DATASETS:
        fleet = client.get(f"/api/fleet?dataset={ds}")
        write(os.path.join(args.out, f"fleet-{ds}.json"), fleet)
        write(os.path.join(args.out, f"metrics-{ds}.json"), client.get(f"/api/metrics?dataset={ds}"))
        units = [e["unit"] for e in fleet.get_json()["engines"]]
        for unit in units:
            write(os.path.join(args.out, "engines", ds, f"{unit}.json"), client.get(f"/api/engines/{unit}?dataset={ds}"))
        print(f"{ds}: {len(units)} engines exported", flush=True)


if __name__ == "__main__":
    main()
