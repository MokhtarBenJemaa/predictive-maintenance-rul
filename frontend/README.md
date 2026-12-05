# AeroSense dashboard (React + Vite)

Web UI for the RUL model. Every number comes from the Flask API (`app/api.py`); nothing is generated in the browser.

| Page | Data |
|---|---|
| Dashboard | `/api/fleet`, `/api/metrics`: status of every holdout test engine, accuracy summary, CSV export |
| Engine Detail (`#/engine/<id>`) | `/api/engines/<id>`: prediction vs truth over the engine's history, sensor trends |
| Predict | `POST /api/predict`: paste/upload a CSV of recent cycles (or one cycle, with an accuracy warning) |
| Reports | `/api/metrics`, `/api/health`: test metrics, benchmark over seeds, error plots, architecture |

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

## Checks

```bash
npm run lint
npm test                     # Vitest + Testing Library, API mocked with fixtures
npm run build
```
