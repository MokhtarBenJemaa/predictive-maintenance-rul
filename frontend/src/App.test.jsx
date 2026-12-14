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
  normalization: 'condition',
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
// the Predict page's two samples are FD001 test engines 55 and 68
const SAMPLES = { 55: { unit: 55, n_cycles: 113, predicted_rul: 120, true_rul: 137, error: -16.5, status: 'healthy' },
  68: { unit: 68, n_cycles: 187, predicted_rul: 7, true_rul: 8, error: -1.2, status: 'critical' } };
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
    { config: 'cnn_lstm_w40_h64', seeds: 5, val_nasa_mean: 2.1, val_nasa_mean_std: 0.2, val_rmse: 11.9, val_rmse_std: 0.3, FD001_rmse: 14.2, FD001_rmse_std: 0.3, FD003_rmse: 13.5, FD003_rmse_std: 0.4 },
    { config: 'baseline_gbm', seeds: 3, val_nasa_mean: 2.3, val_nasa_mean_std: 0.3, val_rmse: 11.86, val_rmse_std: 0.35, FD001_rmse: 13.67, FD001_rmse_std: 0.22, FD003_rmse: 12.85, FD003_rmse_std: 0.56 },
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
      single_network: brief(14.8, 340), network_average: brief(14.1, 310), gradient_boosting: brief(13.6, 333),
      ensemble: { ...brief(13.5, 287.6), range: { coverage: 0.82, open_ended_pct: 36, mean_closed_width: 30 } },
    }])),
  },
};

let ensemble = false; // which API the fetch mock imitates
const api = () => (ensemble ? ENS : { health: HEALTH, fleet: FLEET, metrics: METRICS, engines: ENGINES });

const engineDetail = (unit) => {
  const e = api().engines.find((x) => x.unit === unit) ?? SAMPLES[unit];
  if (!e) return null;
  const n = 5;
  return {
    ...e,
    cycles: [1, 2, 3, 4, 5],
    trajectory: Array.from({ length: n }, (_, i) => ({
      cycle: i + 1, predicted_rul: 120 - i, true_rul: e.true_rul + (n - 1 - i),
      ...(ensemble ? { rul_low: 108 - i, rul_high: null } : {}),
    })),
    sensors: { setting_1: [0, 0, 0, 0, 0], sensor_2: [642, 642.2, 642.4, 642.6, 643], sensor_11: [47.2, 47.3, 47.5, 47.6, 47.9] },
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
    if (m) {
      const detail = engineDetail(Number(m[1]));
      return detail ? respond({ ...detail, dataset }) : respond({ error: 'Unknown engine' }, 404);
    }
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

const estimateButton = () => screen.getByRole('button', { name: /Estimate remaining life/ });

async function loadSample(name) {
  render(<App />);
  fireEvent.click(await screen.findByRole('button', { name: new RegExp(name) }));
  const textarea = screen.getByLabelText('Sensor history as CSV');
  await vi.waitFor(() => expect(textarea.value.split('\n')).toHaveLength(6)); // header + 5 cycles
}

describe('Predict page', () => {
  it('opens on the predict page and keeps the button off until there is data', async () => {
    render(<App />);
    expect(await screen.findByText('Estimate an engine’s remaining life')).toBeTruthy();
    expect(estimateButton().disabled).toBe(true);
    expect(screen.getByText('Pick a sample or add data first.')).toBeTruthy();
    expect(screen.getByText('No estimate yet')).toBeTruthy();
  });

  it('loads a sample engine, estimates it and checks the answer', async () => {
    await loadSample('Healthy engine');
    expect(fetchMock.mock.calls.some(([u]) => u === '/api/engines/55?dataset=FD001')).toBe(true);
    expect(screen.getByText(/5 cycles read/)).toBeTruthy();
    expect(screen.getByRole('button', { name: /Healthy engine/ }).getAttribute('aria-pressed')).toBe('true');

    fireEvent.click(estimateButton());
    expect(await screen.findByText('42 cycles')).toBeTruthy();
    expect(screen.getByText('Plan maintenance')).toBeTruthy(); // status in words, not colour alone
    expect(screen.getByText(/Only 5 cycle\(s\) given/)).toBeTruthy();
    expect(screen.getByText(/Typical error: ± 10.2 cycles/)).toBeTruthy(); // no range from a single network
    expect(screen.getByText('Check against the answer')).toBeTruthy();
    expect(screen.getByText(/Its actual remaining life was 137 cycles/)).toBeTruthy();
    expect(screen.getByText(/one CNN-BiLSTM network/)).toBeTruthy();

    const [, options] = fetchMock.mock.calls.find(([u]) => u.endsWith('/predict'));
    const body = JSON.parse(options.body);
    expect(body.cycles).toHaveLength(5);
    expect(Object.keys(body.cycles[0])).toEqual(FEATURES);
  });

  it('forgets the sample once the data is edited', async () => {
    await loadSample('Engine near failure');
    const textarea = screen.getByLabelText('Sensor history as CSV');
    fireEvent.change(textarea, { target: { value: `${textarea.value}\n0,642,47` } });
    expect(screen.getByRole('button', { name: /Engine near failure/ }).getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(estimateButton());
    expect(await screen.findByText('42 cycles')).toBeTruthy();
    expect(screen.queryByText('Check against the answer')).toBeNull();
  });

  it('explains what is wrong with pasted data and blocks the estimate', async () => {
    render(<App />);
    const textarea = await screen.findByLabelText('Sensor history as CSV');
    fireEvent.change(textarea, { target: { value: 'setting_1,sensor_2\n0,642' } });
    expect(screen.getByText(/Missing column\(s\): sensor_11/)).toBeTruthy();
    expect(estimateButton().disabled).toBe(true);
    fireEvent.change(textarea, { target: { value: 'setting_1,sensor_2,sensor_11\n0,642,47' } });
    expect(screen.getByText(/1 cycle read\. Fewer than 40/)).toBeTruthy();
    expect(estimateButton().disabled).toBe(false);
  });

  it('explains how to start the API when it is offline', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('Failed to fetch'))));
    render(<App />);
    expect(await screen.findByText(/python app\/api.py/)).toBeTruthy();
  });

  it('links to the accuracy page', async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: /See how accurate it is/ }));
    expect(window.location.hash).toBe('#/accuracy');
    expect(await screen.findByText('How accurate is it?')).toBeTruthy();
  });
});

describe('Predict page with the deployed ensemble', () => {
  beforeEach(() => { ensemble = true; });

  it('returns the range and plans from its low end', async () => {
    await loadSample('Healthy engine');
    fireEvent.click(estimateButton());
    expect(await screen.findByText('80% range: 29 to 55 cycles')).toBeTruthy();
    expect(screen.getByText(/Plan an inspection within 29 cycles/)).toBeTruthy();
    expect(screen.getByText(/5 LSTM networks, averaged, blended with gradient boosting/)).toBeTruthy();
    expect(screen.getByText(/137 cycles: outside the 80% range/)).toBeTruthy();
  });
});

describe('Accuracy page', () => {
  it('shows the test figures and opens the engine with the longest record', async () => {
    window.location.hash = '#/accuracy';
    render(<App />);
    expect(await screen.findByText('How accurate is it?')).toBeTruthy();
    expect(await screen.findByText('10.2')).toBeTruthy(); // mean absolute error
    expect(screen.getByText('66%')).toBeTruthy(); // within 10 cycles
    expect(screen.getByText('14.4')).toBeTruthy(); // RMSE
    expect(screen.getByText(/12.8 when the answers are capped at 125/)).toBeTruthy();
    expect(await screen.findByRole('heading', { name: 'Engine 3' })).toBeTruthy(); // 126 cycles, the longest
    expect(fetchMock.mock.calls.some(([u]) => u === '/api/engines/3?dataset=FD001')).toBe(true);
    expect(await screen.findByText('6.0 cycles late')).toBeTruthy();
    expect(screen.getByText('Critical')).toBeTruthy();
  });

  it('opens an engine from the table and keeps it in the URL', async () => {
    window.location.hash = '#/accuracy';
    render(<App />);
    fireEvent.click(await screen.findByText('All 3 engines as a table'));
    fireEvent.click(screen.getByRole('button', { name: 'Engine 2' }));
    expect(window.location.hash).toBe('#/accuracy/2');
    expect(await screen.findByRole('heading', { name: 'Engine 2' })).toBeTruthy();
    expect(await screen.findByText('5.0 cycles early')).toBeTruthy();
    expect(window.scrollTo).not.toHaveBeenCalled(); // choosing an engine does not jump to the top
  });

  it('steps through engines with the previous and next buttons', async () => {
    window.location.hash = '#/accuracy/2';
    render(<App />);
    expect(await screen.findByRole('heading', { name: 'Engine 2' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Next engine' }));
    expect(window.location.hash).toBe('#/accuracy/3');
    expect(await screen.findByRole('heading', { name: 'Engine 3' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Next engine' }).disabled).toBe(true);
  });

  it('falls back to the longest engine for an engine number the test set does not have', async () => {
    window.location.hash = '#/accuracy/999';
    render(<App />);
    expect(await screen.findByRole('heading', { name: 'Engine 3' })).toBeTruthy();
  });

  it('switches test set and keeps it in the URL', async () => {
    window.location.hash = '#/accuracy';
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: 'FD002' }));
    expect(window.location.hash).toBe('#/accuracy?ds=FD002');
    expect(await screen.findByText(/six flight conditions/)).toBeTruthy();
    expect(fetchMock.mock.calls.some(([u]) => u === '/api/fleet?dataset=FD002')).toBe(true);
    expect(screen.getByRole('button', { name: 'FD002' }).getAttribute('aria-pressed')).toBe('true');
  });

  it('opens links from the earlier four-page layout', async () => {
    window.location.hash = '#/engine/2?ds=FD004';
    render(<App />);
    expect(await screen.findByRole('heading', { name: 'Engine 2' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'FD004' }).getAttribute('aria-pressed')).toBe('true');
    expect(fetchMock.mock.calls.some(([u]) => u === '/api/engines/2?dataset=FD004')).toBe(true);
    cleanup();
    window.location.hash = '#/reports';
    render(<App />);
    expect(await screen.findByText('How accurate is it?')).toBeTruthy();
  });

  it('describes the model and the design study', async () => {
    window.location.hash = '#/accuracy';
    render(<App />);
    expect(await screen.findByText('How the model works')).toBeTruthy();
    expect(await screen.findByText(/155,329 parameters\./)).toBeTruthy();
    expect(screen.getByText('CNN-BiLSTM · window 40 · hidden 64')).toBeTruthy();
    expect(screen.getByText('deployed')).toBeTruthy();
  });
});

describe('Accuracy page with the deployed ensemble', () => {
  beforeEach(() => { ensemble = true; });

  it('reports the range coverage and flags an answer outside the range', async () => {
    window.location.hash = '#/accuracy/3';
    render(<App />);
    expect(await screen.findByText('81%')).toBeTruthy();
    expect(screen.getByText('of engines inside their 80% range')).toBeTruthy();
    expect(await screen.findByText('80% range 11–17')).toBeTruthy();
    expect(screen.getByText(/outside the range/)).toBeTruthy();
    const table = screen.getAllByRole('table')[0];
    expect(within(table).getByText('≥ 100')).toBeTruthy(); // open-ended range of a healthy engine
  });

  it('compares the ensemble with its parts and shows how the range holds', async () => {
    window.location.hash = '#/accuracy';
    render(<App />);
    expect(await screen.findByText('What the ensemble adds')).toBeTruthy();
    const ensembleRow = screen.getByText('Deployed ensemble').closest('tr');
    expect(within(ensembleRow).getAllByText('13.50')).toHaveLength(2); // ensemble RMSE on FD001 and FD003
    // the design study shows each mean with its spread over seeds below it
    const studyRow = screen.getByText(/CNN-BiLSTM/).closest('tr');
    expect(within(studyRow).getByText('± 0.40')).toBeTruthy();
    expect(screen.getByText('Networks disagree: high (236 engines)')).toBeTruthy();
    expect(await screen.findByText(/54,593 parameters per network/)).toBeTruthy();
    expect(screen.getByText(/0.6 × networks \+ 0.4 × boosting/)).toBeTruthy();
  });
});
