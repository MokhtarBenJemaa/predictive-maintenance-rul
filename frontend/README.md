# Engine RUL Monitor: the web app (React + Vite)

Web UI for the RUL model. Every number comes from the Flask API (`app/api.py`), or on the static demo from the
API's answers saved as JSON and the model exported to ONNX (see below). Two pages, with hash routing:

| Page | Data |
|---|---|
| Predict (`#/`, the home page) | `POST /api/predict`: two sample engines (the last 40 cycles of FD001 test engines 55 and 68, read from `/api/engines/<id>`, so the answer can be checked) or your own CSV, uploaded, pasted or dropped |
| Accuracy (`#/accuracy/<id>?ds=FD002`) | `/api/fleet`, `/api/metrics`, `/api/engines/<id>`, `/api/health`: headline figures, estimate against answer for every engine, one engine's estimate cycle by cycle, and collapsible details (all engines, error histogram, ensemble, range coverage, design study, the model) |

The test set (FD001 to FD004) is picked with the tabs on the Accuracy page, kept in the URL and sent to the API as
`?dataset=`. Old links (`#/dashboard`, `#/engine/<id>`, `#/reports`) open the Accuracy page.

The code: `src/App.jsx` (routing, header), `src/components/predict.jsx`, `src/components/accuracy.jsx`,
`src/components/charts.jsx` (SVG charts with hover tooltips, sized to their container), `src/styles.css`. The fonts
(Newsreader, IBM Plex Sans and Mono) are bundled from npm, so the page makes no third-party requests.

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
