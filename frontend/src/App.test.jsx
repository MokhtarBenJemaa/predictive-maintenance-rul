import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import App from './App.jsx';

// Fixtures with the same shape as the Flask API (app/api.py)
const FEATURES = ['setting_1', 'sensor_2', 'sensor_11'];
const HEALTH = {
  status: 'ok',
  model: { model_type: 'cnn_lstm', input_size: 3, hidden_size: 64, num_layers: 2, dropout: 0.2, output_offset: 83.08, output_scale: 41.91 },
  features: FEATURES,
  sequence_length: 40,
  n_parameters: 155329,
  dataset: 'FD001',
  training_datasets: ['FD001', 'FD003'],
  thresholds: { critical: 30, warning: 60 },
  checkpoint: { epoch: 30, seed: 42 },
};
const ENGINES = [
  { unit: 1, n_cycles: 31, predicted_rul: 112, true_rul: 112, error: 0.2, status: 'healthy', typical_error: 10.2 },
  { unit: 2, n_cycles: 49, predicted_rul: 45, true_rul: 50, error: -5, status: 'warning', typical_error: 10.2 },
  { unit: 3, n_cycles: 126, predicted_rul: 14, true_rul: 8, error: 6, status: 'critical', typical_error: 10.2 },
];
const FLEET = { dataset: 'FD001', engines: ENGINES, counts: { critical: 1, warning: 1, healthy: 1 }, typical_error: 10.2 };
const OFFICIAL = { rmse: 14.37, mae: 10.19, nasa: 307.3, bias: -2.47, late_pct: 46, within_10_pct: 66, within_20_pct: 82, max_abs_error: 41.9, n: 3 };
const METRICS = {
  dataset: 'FD001',
  official: OFFICIAL,
  capped: { ...OFFICIAL, rmse: 12.82 },
  rul_cap: 125,
  error_histogram: [{ from: -5, to: 0, count: 1 }, { from: 0, to: 5, count: 1 }, { from: 5, to: 10, count: 1 }],
  scatter: ENGINES.map((e) => ({ unit: e.unit, true_rul: e.true_rul, predicted_rul: e.predicted_rul })),
  benchmark: [
    { config: 'cnn_lstm_w40_h64', seeds: 5, val_nasa_mean: 2.1, val_nasa_mean_std: 0.2, val_rmse: 11.9, val_rmse_std: 0.3, FD001_rmse: 14.2, FD001_rmse_std: 0.3, FD001_mae: 10.1, FD001_mae_std: 0.2, FD001_nasa: 300, FD001_nasa_std: 20, FD003_rmse: 13.5, FD003_rmse_std: 0.4 },
    { config: 'baseline_gbm', seeds: 3, val_nasa_mean: 2.3, val_nasa_mean_std: 0.3, val_rmse: 11.86, val_rmse_std: 0.35, FD001_rmse: 13.67, FD001_rmse_std: 0.22, FD001_mae: 10.05, FD001_mae_std: 0.27, FD001_nasa: 303, FD001_nasa_std: 32, FD003_rmse: 12.85, FD003_rmse_std: 0.56 },
  ],
  selected_config: 'cnn_lstm_w40_h64',
};
const engineDetail = (unit) => {
  const e = ENGINES.find((x) => x.unit === unit);
  const n = 5;
  return {
    ...e,
    cycles: [1, 2, 3, 4, 5],
    trajectory: Array.from({ length: n }, (_, i) => ({ cycle: i + 1, predicted_rul: 120 - i, true_rul: e.true_rul + (n - 1 - i) })),
    sensors: { setting_1: [0, 0, 0, 0, 0], sensor_2: [642, 642.2, 642.4, 642.6, 643], sensor_11: [47.2, 47.3, 47.5, 47.6, 47.9], sensor_4: [1400, 1401, 1402, 1404, 1405], sensor_12: [522, 521.8, 521.5, 521.4, 521] },
  };
};

function respond(body, status = 200) {
  return Promise.resolve({ ok: status < 400, status, json: () => Promise.resolve(body) });
}

let fetchMock;

beforeEach(() => {
  window.location.hash = '';
  window.scrollTo = vi.fn();
  fetchMock = vi.fn((url, options = {}) => {
    const path = url.replace(/^\/api/, '');
    if (path === '/health') return respond(HEALTH);
    if (path === '/fleet') return respond(FLEET);
    if (path === '/metrics') return respond(METRICS);
    const m = /^\/engines\/(\d+)$/.exec(path);
    if (m) return ENGINES.some((e) => e.unit === Number(m[1])) ? respond(engineDetail(Number(m[1]))) : respond({ error: 'Unknown engine' }, 404);
    if (path === '/predict' && options.method === 'POST') {
      const { cycles } = JSON.parse(options.body);
      return respond({ rul: 42, rul_raw: 41.8, status: 'warning', cycles_received: cycles.length, cycles_used: Math.min(cycles.length, 40), typical_error: 10.2,
        warning: cycles.length < 40 ? `Only ${cycles.length} cycle(s) given` : undefined });
    }
    return respond({ error: 'not found' }, 404);
  });
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe('App', () => {
  it('shows real fleet counts, the alerts table and the API status', async () => {
    render(<App />);
    expect(await screen.findByText('Fleet Overview')).toBeTruthy();
    expect(await screen.findByText('API online · FD001')).toBeTruthy();
    const table = screen.getByRole('table');
    // healthy engine #1 is not an alert; warning #2 and critical #3 are, most urgent first
    const rows = within(table).getAllByRole('row').slice(1);
    expect(rows.map((r) => r.cells[0].textContent)).toEqual(['#003', '#002']);
    fireEvent.click(screen.getByRole('button', { name: 'All' }));
    expect(within(table).getAllByRole('row')).toHaveLength(4);
    expect(await screen.findByText('± 10.2')).toBeTruthy();
  });

  it('opens an engine from the fleet map and shows its history', async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: /Engine 3: critical/ }));
    expect(await screen.findByText(/Engine #003/)).toBeTruthy();
    expect(screen.getByText("What the Model Said Over This Engine's History")).toBeTruthy();
    expect(screen.getByText('+6.0')).toBeTruthy();
    expect(window.location.hash).toBe('#/engine/3');
  });

  it('shows an error instead of crashing for an unknown engine', async () => {
    window.location.hash = '#/engine/999';
    render(<App />);
    expect(await screen.findByText(/Unknown engine/)).toBeTruthy();
  });

  it('renders the reports page with metrics, benchmark and architecture', async () => {
    window.location.hash = '#/reports';
    render(<App />);
    expect(await screen.findByText('NASA CMAPSS Benchmark')).toBeTruthy();
    expect(screen.getByText('14.37')).toBeTruthy();
    expect(screen.getByText('CNN-BiLSTM · window 40 · hidden 64')).toBeTruthy();
    expect(screen.getByText('deployed')).toBeTruthy();
    expect(await screen.findByText(/155.329 parameters/)).toBeTruthy();
    expect(screen.getByText('83.1 + 41.9 × output')).toBeTruthy(); // standardized output mapped back to cycles
  });

  it('predicts from an example engine history sent to the API', async () => {
    window.location.hash = '#/predict';
    render(<App />);
    fireEvent.change(await screen.findByLabelText(/example: test engine/), { target: { value: '3' } });
    fireEvent.click(screen.getByRole('button', { name: /Load example/ }));
    const textarea = screen.getByLabelText('Cycle history CSV');
    await vi.waitFor(() => expect(textarea.value.split('\n')).toHaveLength(6)); // header + 5 cycles
    expect(screen.getByText(/5 cycles parsed/)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Predict RUL/ }));
    expect(await screen.findByText('42')).toBeTruthy();
    expect(screen.getByText(/Only 5 cycle\(s\) given/)).toBeTruthy();

    const [, options] = fetchMock.mock.calls.find(([u]) => u.endsWith('/predict'));
    const body = JSON.parse(options.body);
    expect(body.cycles).toHaveLength(5);
    expect(Object.keys(body.cycles[0])).toEqual(FEATURES);
  });

  it('blocks single-cycle submission until every channel is a number', async () => {
    window.location.hash = '#/predict';
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: 'Single cycle' }));
    const submit = screen.getByRole('button', { name: /Predict RUL/ });
    expect(submit.disabled).toBe(true);
    FEATURES.forEach((f, i) => fireEvent.change(screen.getByLabelText(f), { target: { value: String(i + 1) } }));
    expect(submit.disabled).toBe(false);
    fireEvent.change(screen.getByLabelText('sensor_2'), { target: { value: 'abc' } });
    expect(submit.disabled).toBe(true);
  });

  it('explains how to start the API when it is offline', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('Failed to fetch'))));
    render(<App />);
    expect(await screen.findByText(/python app\/api.py/)).toBeTruthy();
    expect(await screen.findByText('API offline')).toBeTruthy();
  });
});
