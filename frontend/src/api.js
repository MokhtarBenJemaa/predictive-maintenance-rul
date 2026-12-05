import { useEffect, useState } from 'react';

// In development Vite proxies /api to the Flask server (see vite.config.js).
// Set VITE_API_URL to call an API hosted elsewhere.
const BASE = import.meta.env.VITE_API_URL ?? '/api';

const OFFLINE = 'The API is not responding. Start it with: python app/api.py';

async function request(path, options) {
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch {
    throw new Error(OFFLINE);
  }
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
