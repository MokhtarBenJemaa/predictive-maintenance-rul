/*
 * Predict in the browser (the static GitHub Pages demo, which has no server).
 *
 * The deployed model's whole prediction path (per-condition normalization, the 40-cycle window,
 * the five networks, their average and the calibrated range) is exported from Python into one ONNX
 * file by src/onnx_export.py, and runs here with onnxruntime-web. This file only checks the request
 * and shapes the answer like POST /api/predict in app/api.py, so the Predict page works unchanged.
 * data/predict.json (written by app/export_static.py) gives the columns, limits and thresholds.
 */
import { dataUrl } from './api.js';

let model;

/** Loads onnxruntime-web, the model and its settings once, on the first prediction. */
function load() {
  model ??= (async () => {
    const [ort, meta] = await Promise.all([
      import('onnxruntime-web/wasm'),
      fetch(dataUrl('predict.json')).then((r) => {
        if (!r.ok) throw new Error('predict.json is missing');
        return r.json();
      }),
    ]);
    // GitHub Pages cannot serve the headers that multi-threaded WebAssembly needs
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(dataUrl(meta.model), { executionProviders: ['wasm'] });
    return { ort, meta, session };
  })().catch((err) => {
    model = undefined; // let the next click retry
    throw new Error(`Could not load the in-browser model: ${err.message}`);
  });
  return model;
}

/** Python's round(): halves go to the even neighbour (2.5 -> 2, 3.5 -> 4). */
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** The request checks of POST /api/predict. Returns the raw cycles as float64, row by row. */
export function checkCycles(body, meta) {
  if (!body || typeof body !== 'object' || Array.isArray(body) || !('cycles' in body)) {
    throw new Error('Body must be {"cycles": [{feature: value, ...}, ...]} (oldest cycle first)');
  }
  const { cycles } = body;
  if (!Array.isArray(cycles) || !cycles.length) throw new Error("'cycles' must be a non-empty list of objects");
  if (cycles.length > meta.max_cycles) throw new Error(`At most ${meta.max_cycles} cycles per request`);
  const F = meta.features.length;
  const raw = new Float64Array(cycles.length * F);
  cycles.forEach((cycle, i) => {
    meta.features.forEach((f, j) => {
      if (!cycle || typeof cycle !== 'object') throw new Error('Invalid value. Each cycle must map every feature to a number');
      if (!(f in cycle)) throw new Error(`Missing feature: '${f}'`);
      const v = cycle[f];
      // like Python's float(): numbers and numeric strings pass; anything else is invalid
      const isNumeric = typeof v === 'number' || (typeof v === 'string' && v.trim() !== '' && !Number.isNaN(Number(v)));
      if (!isNumeric) throw new Error(`Invalid value: ${JSON.stringify(v)}. Each cycle must map every feature to a number`);
      const x = Number(v);
      if (!Number.isFinite(x)) throw new Error('Feature values must be finite numbers');
      raw[i * F + j] = x;
    });
  });
  return raw;
}

/** The answer of POST /api/predict, from the model's three outputs (rul_high is Infinity when open-ended). */
export function formatPrediction([pred, low, high], nCycles, meta) {
  const seqLen = meta.sequence_length;
  const rul = Math.max(0, roundHalfEven(pred));
  const { critical, warning } = meta.thresholds;
  return {
    rul,
    ...(Number.isNaN(low) ? {} : {
      rul_low: Math.max(0, roundHalfEven(low)),
      rul_high: Number.isFinite(high) ? roundHalfEven(high) : null,
    }),
    rul_raw: Math.round(pred * 100) / 100,
    status: rul < critical ? 'critical' : rul < warning ? 'warning' : 'healthy',
    cycles_received: nCycles,
    cycles_used: Math.min(nCycles, seqLen),
    typical_error: meta.typical_error,
    ...(nCycles < seqLen ? {
      warning: `Only ${nCycles} cycle(s) given; the model reads ${seqLen}. Short histories are padded and predictions `
        + 'get much less accurate (a single cycle roughly doubles the error).',
    } : {}),
  };
}

/** POST /api/predict, answered in the browser. */
export async function predictInBrowser(body) {
  const { ort, meta, session } = await load();
  const raw = checkCycles(body, meta);
  const n = body.cycles.length;
  const out = await session.run({ cycles: new ort.Tensor('float64', raw, [n, meta.features.length]) });
  return formatPrediction([out.rul.data[0], out.rul_low.data[0], out.rul_high.data[0]], n, meta);
}
