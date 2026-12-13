# Engine RUL Monitor: the dashboard (React + Vite)

Web UI for the RUL model. Every number comes from the Flask API (`app/api.py`); nothing is generated in the browser.
The navbar picks the holdout test set (FD001 to FD004); it is kept in the URL (`#/engine/31?ds=FD002`) and sent to
the API as `?dataset=`.

| Page | Data |
|---|---|
| Dashboard | `/api/fleet`, `/api/metrics`: status and RUL range of every test engine, accuracy summary, CSV export |
| Engine Detail (`#/engine/<id>`) | `/api/engines/<id>`: prediction and range vs truth over the engine's history, normalized sensor trends |
| Predict | `POST /api/predict`: paste/upload a CSV of recent cycles (or one cycle, with an accuracy warning) |
| Reports | `/api/metrics`, `/api/health`: test metrics, ensemble and range coverage, benchmark over seeds, error plots, architecture |

## Run

```bash
# terminal 1, from the project root
python app/api.py            # http://127.0.0.1:5000

# terminal 2
cd frontend
npm ci
npm run dev                  # http://localhost:5173 (proxies /api to the Flask server)
```

To call an API hosted elsewhere, build with `VITE_API_URL=https://host/api npm run build`.

## Static build (GitHub Pages demo)

```bash
npm run build:pages                                        # dist-pages/, base /predictive-maintenance-rul/
python ../app/export_static.py --out dist-pages/data       # the API's answers as JSON files + the ONNX model
```

`npm run build:pages` uses Vite's `pages` mode (`.env.pages` sets `VITE_STATIC=1`): `src/api.js` then reads
`data/*.json` (see `staticPath`) instead of calling the API. Scoring new data needs the model, so on the Predict
page `POST /predict` runs in the browser instead (`src/browserModel.js`): onnxruntime-web runs `data/model.onnx`, the
deployed model's whole prediction path exported by `src/onnx_export.py`, and `data/predict.json` gives the columns,
limits and thresholds of the API. The runtime and the model load on the first prediction only.

## Checks

```bash
npm run lint
npm test                     # Vitest + Testing Library, API mocked with fixtures
npm run build
```
