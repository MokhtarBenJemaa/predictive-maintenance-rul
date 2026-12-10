/** Human-readable name for an experiment config such as "cnn_lstm_w40_h64" or "baseline_gbm". */
const MODEL_NAMES = { lstm: 'LSTM', cnn_lstm: 'CNN-BiLSTM', transformer: 'Transformer' };

/** Display name of a model_type from the API. */
export const modelName = (type) => MODEL_NAMES[type] ?? type;

/** Display name of a study configuration (results/experiments.csv). */
export function configLabel(name) {
  if (name === 'baseline_gbm') return 'Gradient boosting (baseline)';
  if (name === 'baseline_mean_rul') return 'Always predict the mean RUL (baseline)';
  const m = /^(cnn_lstm|lstm|transformer)_w(\d+)_([hd])(\d+)$/.exec(name || '');
  if (!m) return name;
  return `${modelName(m[1])} · window ${m[2]} · ${m[3] === 'd' ? 'width' : 'hidden'} ${m[4]}`;
}

/** How the deployed ensemble combines its parts, e.g. "5 × Transformer" or "5 × LSTM + gradient boosting". */
export function ensembleLabel(ensemble, modelType) {
  const base = `${ensemble ? `${ensemble.networks} × ` : ''}${modelName(modelType)}`;
  return ensemble?.gradient_boosting_weight > 0 ? `${base} + gradient boosting` : base;
}

/**
 * Parses CSV text (header row with feature names, one row per cycle, oldest first) into
 * the API's cycle objects. Extra columns are ignored. Returns { cycles } or { error }.
 */
export function parseCycles(text, features) {
  const lines = (text || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length < 2) return { error: 'Paste a header row plus at least one cycle.' };
  const split = (line) => line.split(/[,;\t]/).map((v) => v.trim());
  const header = split(lines[0]).map((h) => h.toLowerCase());
  const missing = features.filter((f) => !header.includes(f));
  if (missing.length) return { error: `Missing column(s): ${missing.join(', ')}` };
  const index = Object.fromEntries(features.map((f) => [f, header.indexOf(f)]));
  const cycles = [];
  for (let i = 1; i < lines.length; i += 1) {
    const cells = split(lines[i]);
    const cycle = {};
    for (const f of features) {
      const value = Number(cells[index[f]]);
      if (cells[index[f]] === '' || cells[index[f]] === undefined || !Number.isFinite(value)) {
        return { error: `Row ${i + 1}: "${f}" is not a number.` };
      }
      cycle[f] = value;
    }
    cycles.push(cycle);
  }
  return { cycles };
}

/** CSV text from an array of row objects. */
export function toCsv(rows, columns) {
  const esc = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [columns.join(','), ...rows.map((r) => columns.map((c) => esc(r[c] ?? '')).join(','))].join('\n');
}

export function downloadText(filename, text, type = 'text/csv') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** Cycle objects for one engine from /api/engines/<unit> ({ sensors: { feature: [values] } }). */
export function engineCycles(engine, features) {
  const n = engine.cycles.length;
  return Array.from({ length: n }, (_, i) => Object.fromEntries(features.map((f) => [f, engine.sensors[f][i]])));
}

export const fmtSigned = (v, digits = 0) => `${v > 0 ? '+' : ''}${Number(v).toFixed(digits)}`;

/** A RUL range as text: "25–45", or "≥ 98" when it has no upper end (the engine still looks healthy). */
export function fmtRange(low, high) {
  if (low == null) return '';
  return high == null ? `≥ ${low}` : `${low}–${high}`;
}

/** Whether a value lies inside a range whose upper end may be open (null). */
export const inRange = (v, low, high) => low != null && v >= low && (high == null || v <= high);
