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
// The deployed ensemble (src/ensemble.py): same endpoints plus an 80% RUL range (rul_high null = open-ended)
const RANGES = { 1: { rul_low: 100, rul_high: null }, 2: { rul_low: 30, rul_high: 60 }, 3: { rul_low: 11, rul_high: 17 } };
const ENS = {
  health: {
    ...HEALTH,
    model: { model_type: 'lstm', input_size: 3, hidden_size: 64, num_layers: 2, dropout: 0.2, output_offset: 83.08, output_scale: 41.91 },
    n_parameters: 272965,
    ensemble: { networks: 5, seeds: [42, 43, 44, 45, 46], network_weight: 0.6, gradient_boosting_weight: 0.4, range_level: 0.8 },
  },
  engines: ENGINES.map((e) => ({ ...e, ...RANGES[e.unit] })),
};
ENS.fleet = { ...FLEET, engines: ENS.engines };
const brief = (rmse, nasa) => ({ rmse, mae: 10, nasa, bias: -2, within_10_pct: 60 });
ENS.metrics = {
  ...METRICS,
  benchmark: [{ ...METRICS.benchmark[0], config: 'lstm_w40_h64' }, METRICS.benchmark[1]],
  selected_config: 'lstm_w40_h64',
  range: { level: 0.8, coverage: 0.81, open_ended_pct: 38, mean_width_closed: 24.6 },
  ensemble: {
    nn_weight: 0.6,
    validation: {
      single_network: { val_nasa_mean: 1.85, val_rmse: 12.1 }, network_average: { val_nasa_mean: 1.79, val_rmse: 11.8 },
      gradient_boosting: { val_nasa_mean: 2.12, val_rmse: 11.9 }, ensemble: { val_nasa_mean: 1.71, val_rmse: 11.4 },
    },
    test_by_model_disagreement: {
      low: { engines: 236, range: { coverage: 0.84, open_ended_pct: 40, mean_closed_width: 14.2 }, range_band_only: { coverage: 0.9, open_ended_pct: 40, mean_closed_width: 22.0 } },
      high: { engines: 236, range: { coverage: 0.77, open_ended_pct: 30, mean_closed_width: 38.5 }, range_band_only: { coverage: 0.66, open_ended_pct: 30, mean_closed_width: 25.1 } },
    },
    test: Object.fromEntries(['FD001', 'FD003'].map((ds) => [ds, {
      single_network: brief(14.8, 340), network_average: brief(14.1, 310), gradient_boosting: brief(13.6, 333), ensemble: brief(13.5, 287.6),
    }])),
  },
};

let ensemble = false; // which API the fetch mock imitates
const api = () => (ensemble ? ENS : { health: HEALTH, fleet: FLEET, metrics: METRICS, engines: ENGINES });

const engineDetail = (unit) => {
  const e = api().engines.find((x) => x.unit === unit);
  const n = 5;
  return {
    ...e,
    cycles: [1, 2, 3, 4, 5],
    trajectory: Array.from({ length: n }, (_, i) => ({
      cycle: i + 1, predicted_rul: 120 - i, true_rul: e.true_rul + (n - 1 - i),
      ...(ensemble ? { rul_low: 108 - i, rul_high: null } : {}),
    })),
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
    const [path, query = ''] = url.replace(/^\/api/, '').split('?');
    const dataset = new URLSearchParams(query).get('dataset') ?? 'FD001';
    if (path === '/health') return respond(api().health);
    if (path === '/fleet') return respond({ ...api().fleet, dataset });
    if (path === '/metrics') return respond({ ...api().metrics, dataset });
    const m = /^\/engines\/(\d+)$/.exec(path);
    if (m) return ENGINES.some((e) => e.unit === Number(m[1])) ? respond(engineDetail(Number(m[1]))) : respond({ error: 'Unknown engine' }, 404);
    if (path === '/predict' && options.method === 'POST') {
      const { cycles } = JSON.parse(options.body);
      return respond({ rul: 42, rul_raw: 41.8, status: 'warning', cycles_received: cycles.length, cycles_used: Math.min(cycles.length, 40), typical_error: 10.2,
        ...(ensemble ? { rul_low: 29, rul_high: 55 } : {}),
        warning: cycles.length < 40 ? `Only ${cycles.length} cycle(s) given` : undefined });
    }
    return respond({ error: 'not found' }, 404);
  });
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  ensemble = false;
});

describe('App', () => {
  it('shows real fleet counts, the alerts table and the API status', async () => {
    render(<App />);
    expect(await screen.findByText('Fleet Overview')).toBeTruthy();
    expect(await screen.findByText('API online')).toBeTruthy();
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
    fireEvent.change(await screen.findByLabelText(/test engine #/), { target: { value: '3' } });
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

describe('App with the deployed ensemble', () => {
  beforeEach(() => { ensemble = true; });

  it('shows each engine\'s range in the fleet table and its coverage', async () => {
    render(<App />);
    const table = await screen.findByRole('table');
    expect(within(table).getByText('(30–60)')).toBeTruthy();
    expect(within(table).getByText('(11–17)')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'All' }));
    expect(within(table).getByText('(≥ 100)')).toBeTruthy(); // open-ended range of a healthy engine
    expect(await screen.findByText(/contained the true RUL for 81% of these engines/)).toBeTruthy();
  });

  it('plans maintenance from the low end of the range on the engine page', async () => {
    window.location.hash = '#/engine/2';
    render(<App />);
    expect(await screen.findByText('80% range: 30–60 cycles')).toBeTruthy();
    expect(screen.getByText(/truth inside the range/)).toBeTruthy();
    expect(screen.getByText(/Plan an inspection within 30 cycles/)).toBeTruthy();
    expect(screen.getByText(/5 × LSTM/)).toBeTruthy();
  });

  it('flags a true RUL outside the range', async () => {
    window.location.hash = '#/engine/3';
    render(<App />);
    expect(await screen.findByText(/truth outside the range/)).toBeTruthy();
  });

  it('compares the ensemble with its parts on the reports page', async () => {
    window.location.hash = '#/reports';
    render(<App />);
    expect(await screen.findByText('80% Range Coverage')).toBeTruthy();
    expect(screen.getByText('81%')).toBeTruthy();
    expect(screen.getByText('ensemble networks')).toBeTruthy();
    expect(screen.getByText('What the Ensemble Adds')).toBeTruthy();
    expect(screen.getByText('Ensemble (deployed)')).toBeTruthy();
    expect(screen.getAllByText('13.50')).toHaveLength(2); // ensemble RMSE on FD001 and FD003
    expect(await screen.findByText('Average × 5')).toBeTruthy();
    expect(screen.getByText('0.6 × networks + 0.4 × boosting')).toBeTruthy();
  });

  it('returns the range with a prediction', async () => {
    window.location.hash = '#/predict';
    render(<App />);
    fireEvent.change(await screen.findByLabelText(/test engine #/), { target: { value: '2' } });
    fireEvent.click(screen.getByRole('button', { name: /Load example/ }));
    const textarea = screen.getByLabelText('Cycle history CSV');
    await vi.waitFor(() => expect(textarea.value.split('\n')).toHaveLength(6));
    fireEvent.click(screen.getByRole('button', { name: /Predict RUL/ }));
    expect(await screen.findByText('29–55')).toBeTruthy();
    expect(screen.getByText(/Plan an inspection within 29 cycles/)).toBeTruthy();
    expect(screen.getByText(/5 × LSTM/)).toBeTruthy();
  });
});

describe('App across the four test sets', () => {
  it('switches test set from the navbar and keeps it in the URL', async () => {
    render(<App />);
    expect(await screen.findByText('Fleet Operations · FD001')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'FD002' }));
    expect(window.location.hash).toBe('#/dashboard?ds=FD002');
    expect(await screen.findByText('Fleet Operations · FD002')).toBeTruthy();
    expect(fetchMock.mock.calls.some(([u]) => u === '/api/fleet?dataset=FD002')).toBe(true);
    expect(screen.getByRole('button', { name: 'FD002' }).getAttribute('aria-pressed')).toBe('true');
  });

  it('opens an engine of the chosen test set from a link', async () => {
    window.location.hash = '#/engine/2?ds=FD004';
    render(<App />);
    expect(await screen.findByText('FD004 holdout test set')).toBeTruthy();
    expect(fetchMock.mock.calls.some(([u]) => u === '/api/engines/2?dataset=FD004')).toBe(true);
  });

  it('shows how well the range holds by test set and model disagreement', async () => {
    ensemble = true;
    window.location.hash = '#/reports?ds=FD003';
    render(<App />);
    expect(await screen.findByText('How Well the 80% Range Holds')).toBeTruthy();
    expect(screen.getByText('Models disagree: high')).toBeTruthy();
    expect(screen.getByText(/FD003 holdout test set/)).toBeTruthy();
  });
});
