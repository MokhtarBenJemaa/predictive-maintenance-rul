// Deterministic seeded RNG so values are stable across renders
function mulberry32(seed) {
  return function () {
    var t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rand = mulberry32(42);

// Generate 100 engines (FD001)
const ENGINES = Array.from({ length: 100 }, (_, i) => {
  const id = i + 1;
  const r = rand();
  let trueRul;
  if (r < 0.07) trueRul = Math.floor(rand() * 28) + 2;
  else if (r < 0.25) trueRul = Math.floor(rand() * 30) + 30;
  else trueRul = Math.floor(rand() * 65) + 60;

  const bias = -2.5;
  const noise = (rand() - 0.5) * 16;
  let predRul = Math.max(0, Math.round(trueRul + bias + noise));
  const error = predRul - trueRul;

  const totalCycles = Math.floor(rand() * 120) + 60;
  const lastChecked = Math.floor(rand() * 45);

  return {
    id,
    trueRul,
    predRul,
    error,
    totalCycles,
    lastChecked,
    operatingCondition: 'Sea Level',
    faultMode: 'HPC Degradation',
    dataset: 'FD001',
  };
});

function status(rul) {
  if (rul < 30) return 'critical';
  if (rul < 60) return 'warning';
  return 'healthy';
}

ENGINES.forEach((e) => {
  e.status = status(e.predRul);
});

const BUCKETS = ['0–20', '20–40', '40–60', '60–80', '80–100', '100+'];
const RUL_DIST = BUCKETS.map((b, i) => {
  const lo = i * 20;
  const hi = i === 5 ? 999 : lo + 20;
  return {
    label: b,
    count: ENGINES.filter((e) => e.predRul >= lo && e.predRul < hi).length,
  };
});

const FLEET_TREND = Array.from({ length: 30 }, (_, i) => {
  const base = 82 - i * 0.4;
  const noise = (mulberry32(i + 7)() - 0.5) * 5;
  return { day: i + 1, avg: +(base + noise).toFixed(1) };
});

function genSensor(seed, startVal, endVal, jitter) {
  const r = mulberry32(seed);
  return Array.from({ length: 40 }, (_, i) => {
    const t = i / 39;
    const trend = startVal + (endVal - startVal) * t * t;
    const noise = (r() - 0.5) * jitter;
    return +Math.max(0, Math.min(1, trend + noise)).toFixed(3);
  });
}

const SENSOR_TRACES = {
  s11: { label: 'Sensor 11 — Total Temp', color: '#3B82F6', data: genSensor(11, 0.32, 0.86, 0.04) },
  s14: { label: 'Sensor 14 — Fan Speed', color: '#F59E0B', data: genSensor(14, 0.55, 0.18, 0.05) },
  s15: { label: 'Sensor 15 — Bypass Ratio', color: '#10B981', data: genSensor(15, 0.42, 0.78, 0.035) },
};

ENGINES[41] = {
  ...ENGINES[41],
  predRul: 43,
  trueRul: 38,
  error: 5,
  totalCycles: 87,
  status: 'warning',
};

const ALERTS = [...ENGINES]
  .filter((e) => e.status !== 'healthy')
  .sort((a, b) => a.predRul - b.predRul)
  .slice(0, 12);

const SCATTER = ENGINES.map((e) => ({
  x: e.trueRul,
  y: e.predRul,
  err: Math.abs(e.error),
  id: e.id,
}));

function buildHistogram(values, binSize = 4, range = [-24, 24]) {
  const bins = {};
  for (let v = range[0]; v <= range[1]; v += binSize) bins[v] = 0;
  values.forEach((v) => {
    let b = Math.floor(v / binSize) * binSize;
    if (b < range[0]) b = range[0];
    if (b > range[1]) b = range[1];
    bins[b] = (bins[b] || 0) + 1;
  });
  return Object.entries(bins)
    .map(([k, count]) => ({ bin: +k, count }))
    .sort((a, b) => a.bin - b.bin);
}
const ERROR_HIST = buildHistogram(ENGINES.map((e) => e.error));

const METRICS = {
  nasaScore: 283,
  rmse: 13.5,
  mae: 10.1,
};

const BENCHMARK = [
  { model: 'CNN-BiLSTM (Ours)', rmse: 13.5, mae: 10.1, score: 283, ours: true },
  { model: 'LSTM Baseline', rmse: 15.2, mae: 11.8, score: 350, ours: false },
  { model: 'Industry Average', rmse: 17.8, mae: 13.4, score: 420, ours: false },
];

window.AERO = {
  ENGINES,
  RUL_DIST,
  FLEET_TREND,
  SENSOR_TRACES,
  ALERTS,
  SCATTER,
  ERROR_HIST,
  METRICS,
  BENCHMARK,
  counts: {
    critical: ENGINES.filter((e) => e.status === 'critical').length,
    warning: ENGINES.filter((e) => e.status === 'warning').length,
    healthy: ENGINES.filter((e) => e.status === 'healthy').length,
  },
};
