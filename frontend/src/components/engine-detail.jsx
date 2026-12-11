/* Engine Detail: one holdout test engine (GET /api/engines/<unit>) */
import { useApi, withDataset } from '../api.js';
import { fmtRange, fmtSigned, inRange, modelName } from '../utils.js';
import { DATASET_FACTS, FIELD_BY_ID, PREDICTED_COLOR, SERIES_COLORS, TRUE_COLOR } from '../fields.js';
import { Legend, LineChart, RulGauge } from './charts.jsx';
import { ApiError, Loading, StatusBadge } from './common.jsx';

// The three sensors whose normalized values track wear most closely in all four training sets
// (each scaled to its own range below)
const TREND_SENSORS = ['sensor_4', 'sensor_11', 'sensor_17'];

function DetailKpi({ label, value, unit, foot, color }) {
  return (
    <div className="card kpi" style={{ padding: '20px 22px' }}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={{ color: color || '#E5ECF6', fontSize: 44, marginTop: 12 }}>
        {value} <span style={{ fontSize: 16, color: 'var(--text-dim)', fontFamily: 'Inter, sans-serif', fontWeight: 400 }}>{unit}</span>
      </div>
      <div className="kpi-foot" style={{ marginTop: 12 }}>{foot}</div>
    </div>
  );
}

function Recommendation({ status, typicalError, low, level }) {
  const text = low != null ? {
    critical: `Fewer than 30 cycles predicted, and the ${level}% range goes down to ${low}. Plan engine removal or overhaul now.`,
    warning: `Plan an inspection within ${low} cycles, the low end of the ${level}% range: about 9 engines in 10 last at least that long.`,
    healthy: 'No action needed yet. Keep monitoring: predictions become more precise as the engine approaches end of life.',
  }[status] : {
    critical: `Fewer than 30 cycles predicted. Plan engine removal or overhaul now: with a typical error of ±${typicalError} cycles, the real margin may be smaller.`,
    warning: `Plan an inspection before the predicted RUL runs out, keeping at least ±${typicalError} cycles of margin for model error.`,
    healthy: 'No action needed yet. Keep monitoring: predictions become more precise as the engine approaches end of life.',
  }[status];
  const title = { critical: 'Act now', warning: 'Schedule maintenance', healthy: 'Engine nominal' }[status];
  const icon = { critical: '⛔', warning: '⚠', healthy: '✓' }[status];
  return (
    <div className={`alert-box ${status}`}>
      <div className="alert-icon" style={{ fontSize: 20 }}>{icon}</div>
      <div style={{ flex: 1 }}>
        <div className="alert-title">{title}</div>
        <div className="alert-msg">{text}</div>
      </div>
    </div>
  );
}

const SMOOTH = 10;

/** Trailing moving average: raw sensor readings are noisy, the trend is what matters. */
function movingAverage(values, k = SMOOTH) {
  let sum = 0;
  return values.map((v, i) => {
    sum += v;
    if (i >= k) sum -= values[i - k];
    return sum / Math.min(i + 1, k);
  });
}

function scaleToOwnRange(values) {
  const lo = Math.min(...values), hi = Math.max(...values);
  return values.map((v) => (hi > lo ? (v - lo) / (hi - lo) : 0.5));
}

const shortLabel = (id) => {
  const m = /\(([^)]+)\)\s*$/.exec(FIELD_BY_ID[id]?.label ?? '');
  return m ? `${id} (${m[1]})` : id;
};

export default function EngineDetail({ dataset, engineId, onBack, onSelect }) {
  const engine = useApi(withDataset(`/engines/${engineId}`, dataset));
  const fleet = useApi(withDataset('/fleet', dataset));
  const health = useApi('/health');

  const units = fleet.data?.engines.map((e) => e.unit) ?? [];
  const pos = units.indexOf(engineId);
  const header = (
    <div className="page-head">
      <div>
        <div className="back-link" onClick={onBack}>← Back to Fleet Overview</div>
        <h1 className="page-title">Engine #{String(engineId).padStart(3, '0')} — Detailed Analysis</h1>
        <div className="eyebrow" style={{ marginTop: 6 }}>{dataset} holdout test set</div>
        {engine.data && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 10 }}>
            <StatusBadge status={engine.data.status} />
            <span className="mono" style={{ fontSize: 12, color: 'var(--text-dim)' }}>{engine.data.n_cycles} recorded cycles</span>
          </div>
        )}
      </div>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
        <button className="btn" disabled={pos <= 0} onClick={() => onSelect(units[pos - 1])}>‹ Prev</button>
        <select className="select" aria-label="Choose engine" value={engineId} onChange={(e) => onSelect(Number(e.target.value))}>
          {(units.length ? fleet.data.engines : [{ unit: engineId, status: '' }]).map((e) => (
            <option key={e.unit} value={e.unit}>Engine #{e.unit}{e.status ? ` · ${e.status}` : ''}</option>
          ))}
        </select>
        <button className="btn" disabled={pos < 0 || pos >= units.length - 1} onClick={() => onSelect(units[pos + 1])}>Next ›</button>
      </div>
    </div>
  );

  if (engine.loading) return <div>{header}<Loading label="Loading engine…" /></div>;
  if (engine.error) return <div>{header}<ApiError message={engine.error} /></div>;

  const e = engine.data;
  const seqLen = health.data?.sequence_length ?? 40;
  const facts = DATASET_FACTS[dataset] || {};
  const late = e.error > 0;
  const hasRange = e.rul_low != null;
  const level = Math.round((health.data?.ensemble?.range_level ?? 0.8) * 100);
  const range = fmtRange(e.rul_low, e.rul_high);
  const trajectory = {
    x: e.trajectory.map((t) => t.cycle),
    series: [
      { label: 'Predicted RUL', color: PREDICTED_COLOR, data: e.trajectory.map((t) => t.predicted_rul) },
      { label: 'True RUL', color: TRUE_COLOR, data: e.trajectory.map((t) => t.true_rul) },
    ],
    band: hasRange ? {
      label: `${level}% range`, color: PREDICTED_COLOR,
      low: e.trajectory.map((t) => t.rul_low), high: e.trajectory.map((t) => t.rul_high),
    } : undefined,
  };
  const ensemble = health.data?.ensemble;
  const sensorSeries = TREND_SENSORS.map((id, i) => ({
    label: shortLabel(id),
    color: SERIES_COLORS[i],
    data: scaleToOwnRange(movingAverage(e.inputs?.[id] ?? e.sensors[id])),
    raw: e.sensors[id],
    unit: FIELD_BY_ID[id]?.unit,
  }));
  const n = e.cycles.length;
  const spec = health.data?.model;

  return (
    <div data-screen-label="02 Engine Detail">
      {header}

      <div className="grid grid-3" style={{ marginBottom: 16 }}>
        <DetailKpi label="Predicted RUL" value={e.predicted_rul} unit="cycles" color={PREDICTED_COLOR}
          foot={<span style={{ color: 'var(--text-dim)' }}>
            {hasRange ? `${level}% range: ${range} cycles` : `typical error ± ${e.typical_error} cycles`}
          </span>} />
        <DetailKpi label="True RUL (official answer)" value={e.true_rul} unit="cycles" color={TRUE_COLOR}
          foot={<span style={{ color: 'var(--text-dim)' }}>from the NASA test set answer key</span>} />
        <DetailKpi label="Prediction error" value={fmtSigned(e.error, 1)} unit="cycles"
          foot={<span style={{ color: late ? '#FCA5A5' : '#6EE7B7' }}>
            {e.error === 0 ? 'exact' : late ? '● predicted too late (risky side)' : '● predicted early (safe side)'}
            {hasRange
              ? (inRange(e.true_rul, e.rul_low, e.rul_high) ? ' · truth inside the range' : ' · truth outside the range')
              : (Math.abs(e.error) <= e.typical_error ? ' · within typical error' : ' · larger than typical')}
          </span>} />
      </div>

      {n < seqLen && (
        <div className="note warn" style={{ marginBottom: 16 }}>
          Only {n} cycles are recorded for this engine; the model reads {seqLen}. The history is padded by repeating
          its first cycle, so this prediction is less reliable than usual.
        </div>
      )}

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head">
          <div>
            <h3 className="card-title">What the Model Said Over This Engine's History</h3>
            <div className="card-sub">
              Prediction after each recorded cycle vs the true remaining life. Training capped RUL at 125, so early in
              life the model reports about 125 ("healthy") rather than the true, larger number.
              {hasRange && ` Shaded: the ${level}% range. Dashed: its low end where the range has no upper end (the engine still looks healthy).`}
            </div>
          </div>
          <Legend items={[
            ...trajectory.series.map((s) => ({ label: s.label, color: s.color, kind: 'line' })),
            ...(hasRange ? [
              { label: trajectory.band.label, color: 'rgba(59,130,246,0.35)' },
              { label: 'range low end', color: PREDICTED_COLOR, kind: 'dashed' },
            ] : []),
          ]} />
        </div>
        <div className="card-body">
          <LineChart series={trajectory.series} x={trajectory.x} band={trajectory.band} width={1240} height={300} directLabels
            xLabel="Cycle" yLabel="Remaining cycles" ariaLabel="Predicted and true RUL over the engine's history"
            refLines={[{ y: 30, label: 'critical < 30', color: '#EF4444' }, { y: 60, label: 'warning < 60', color: '#F59E0B' }]} />
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head">
          <div>
            <h3 className="card-title">Sensor Trends</h3>
            <div className="card-sub">
              {e.inputs ? 'Sensors as the model reads them (normalized within each operating condition, so flight-condition changes drop out), ' : ''}
              {SMOOTH}-cycle moving average, each scaled to its own range over this engine (hover for the raw
              reading). Shaded: the last {Math.min(seqLen, n)} cycles the model reads.
            </div>
          </div>
          <Legend items={sensorSeries.map((s) => ({ label: s.label, color: s.color, kind: 'line' }))} />
        </div>
        <div className="card-body">
          <LineChart series={sensorSeries} x={e.cycles} yMax={1} yMin={0} width={1240} height={280}
            xLabel="Cycle" yLabel="Relative value" formatY={(v) => v.toFixed(2)} ariaLabel="Sensor trends over the engine's history"
            shade={{ from: Math.max(0, n - seqLen), to: n - 1, label: 'model input window' }} />
        </div>
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Predicted vs True</h3>
              <div className="card-sub">
                {hasRange ? `Shaded band: the ${level}% range (${range} cycles)` : `Shaded band: typical model error (± ${e.typical_error} cycles)`}
              </div>
            </div>
          </div>
          <div className="card-body">
            <RulGauge predicted={e.predicted_rul} trueVal={e.true_rul} max={150}
              low={hasRange ? e.rul_low : Math.max(0, Math.round(e.predicted_rul - e.typical_error))}
              high={hasRange ? e.rul_high : Math.round(e.predicted_rul + e.typical_error)} />
          </div>
        </div>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Engine & Model</h3>
              <div className="card-sub">Where this number comes from</div>
            </div>
          </div>
          <div className="card-body">
            <div className="meta-row">
              <div className="meta-card"><div className="meta-label">Dataset</div><div className="meta-value">{dataset ?? '—'}</div></div>
              <div className="meta-card"><div className="meta-label">Operating conditions</div><div className="meta-value">{facts.conditions ?? '—'}</div></div>
              <div className="meta-card"><div className="meta-label">Fault mode(s)</div><div className="meta-value">{facts.faults ?? '—'}</div></div>
              <div className="meta-card"><div className="meta-label">Recorded cycles</div><div className="meta-value">{n}</div></div>
            </div>
            {spec && (
              <div className="pipeline mono">
                <div>→ input: {spec.input_size} channels × last {seqLen} cycles</div>
                <div>→ normalize: {health.data?.normalization === 'condition' ? 'per operating condition (z-score + condition code)' : 'min-max'}, fitted on training engines only</div>
                <div>→ model: {ensemble ? `${ensemble.networks} × ` : ''}{modelName(spec.model_type)} · {spec.model_type === 'transformer' ? 'width' : 'hidden'} {spec.hidden_size} · {spec.num_layers} layers · {health.data.n_parameters.toLocaleString('en-US')} parameters</div>
                {ensemble && (ensemble.gradient_boosting_weight > 0
                  ? <div>→ blend: {ensemble.network_weight} × networks + {ensemble.gradient_boosting_weight} × gradient boosting</div>
                  : <div>→ average of the {ensemble.networks} networks</div>)}
                <div>→ output: <span style={{ color: '#93C5FD' }}>RUL = {e.predicted_rul} cycles{hasRange ? ` (${level}% range ${range})` : ''}</span></div>
              </div>
            )}
          </div>
        </div>
      </div>

      <Recommendation status={e.status} typicalError={e.typical_error} low={e.rul_low} level={level} />
    </div>
  );
}
