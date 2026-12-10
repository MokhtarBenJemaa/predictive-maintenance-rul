"""
Export the API's answers as static JSON files for the online demo (GitHub Pages has no server).

    python app/export_static.py --out frontend/dist-pages/data

Writes health.json, fleet-FD00X.json, metrics-FD00X.json and engines/FD00X/<unit>.json for the
four test sets: exactly what the dashboard reads (see staticPath in frontend/src/api.js). The
answers come from the real API (Flask test client), so the demo shows the deployed model's real
predictions. Only POST /api/predict, which scores new data, cannot work without a server.
"""
import argparse
import json
import os

import torch

from api import DATASETS, create_app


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
    write(os.path.join(args.out, "health.json"), client.get("/api/health"))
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
