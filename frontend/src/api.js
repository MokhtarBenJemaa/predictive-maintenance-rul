import { useEffect, useState } from 'react';

// In development Vite proxies /api to the Flask server (see vite.config.js).
// Set VITE_API_URL to call an API hosted elsewhere.
const BASE = import.meta.env.VITE_API_URL ?? '/api';

// Static build (VITE_STATIC=1, the GitHub Pages demo): no server; every GET reads a JSON file that
// app/export_static.py wrote from the real API. Predictions on new data need the API, so POST fails.
export const STATIC = Boolean(import.meta.env.VITE_STATIC);

const OFFLINE = STATIC
  ? 'Could not load the demo data.'
  : 'The API is not responding. Start it with: python app/api.py';

export const STATIC_PREDICT =
  'This online demo has no server, so it cannot score new data. Run the project locally (python app/api.py) to use Predict.';

/** Where the static build keeps the answer to an API path (the same mapping as app/export_static.py). */
export function staticPath(path) {
  const [route, query = ''] = path.split('?');
  const dataset = new URLSearchParams(query).get('dataset') || 'FD001';
  const engine = /^\/engines\/(\d+)$/.exec(route);
  const file = engine ? `engines/${dataset}/${engine[1]}.json`
    : route === '/health' ? 'health.json'
      : `${route.slice(1)}-${dataset}.json`;
  return `${import.meta.env.BASE_URL}data/${file}`;
}

/** API path with the test set as a query parameter. */
export const withDataset = (path, dataset) => `${path}?dataset=${dataset}`;

async function request(path, options) {
  if (STATIC && options?.method === 'POST') throw new Error(STATIC_PREDICT);
  let response;
  try {
    response = await fetch(STATIC ? staticPath(path) : BASE + path, options);
  } catch {
    throw new Error(OFFLINE);
  }
  if (STATIC && response.status === 404) throw new Error('Not in this demo (unknown engine or test set).');
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (!body.error && response.status >= 500) throw new Error(OFFLINE);
    throw new Error(body.error || `API error ${response.status}`);
  }
  return body;
}

export const getJson = (path) => request(path);

export const postJson = (path, data) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });

/** Fetches `path` whenever it changes. Returns { data, error, loading }. */
export function useApi(path) {
  const [state, setState] = useState({ path: null, data: null, error: null });

  useEffect(() => {
    if (!path) return undefined;
    let alive = true;
    getJson(path)
      .then((data) => { if (alive) setState({ path, data, error: null }); })
      .catch((err) => { if (alive) setState({ path, data: null, error: err.message }); });
    return () => { alive = false; };
  }, [path]);

  const fresh = state.path === path;
  return { data: fresh ? state.data : null, error: fresh ? state.error : null, loading: Boolean(path) && !fresh };
}
