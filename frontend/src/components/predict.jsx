/* Predict: RUL from an engine's recent sensor history (POST /api/predict) */
import { useState } from 'react';
import { STATIC, STATIC_PREDICT, getJson, postJson, useApi, withDataset } from '../api.js';
import { downloadText, engineCycles, ensembleLabel, fmtRange, parseCycles, toCsv } from '../utils.js';
import { FLOW_BLEED_SENSORS, SETTING_FIELDS, TEMP_PRESSURE_SENSORS } from '../fields.js';
import { RulGauge } from './charts.jsx';
import { ApiError, Loading } from './common.jsx';

const STATUS_META = {
  healthy: { icon: '✓', label: 'HEALTHY', color: '#10B981', soft: 'rgba(16,185,129,0.10)', border: 'rgba(16,185,129,0.3)', tone: '#6EE7B7' },
  warning: { icon: '⚠', label: 'WARNING', color: '#F59E0B', soft: 'rgba(245,158,11,0.10)', border: 'rgba(245,158,11,0.3)', tone: '#FCD34D' },
  critical: { icon: '⛔', label: 'CRITICAL', color: '#EF4444', soft: 'rgba(239,68,68,0.10)', border: 'rgba(239,68,68,0.3)', tone: '#FCA5A5' },
};

const RECOMMENDATION = {
  critical: 'Fewer than 30 cycles predicted: plan engine removal or overhaul now.',
  warning: 'Plan an inspection before the predicted RUL runs out, keeping the typical error as margin.',
  healthy: 'No action needed yet. Keep monitoring.',
};

function recommendation(result, level) {
  if (result.rul_low == null || result.status === 'healthy') return RECOMMENDATION[result.status];
  if (result.status === 'critical') return `${RECOMMENDATION.critical} The ${level}% range goes down to ${result.rul_low} cycles.`;
  return `Plan an inspection within ${result.rul_low} cycles, the low end of the ${level}% range: about 9 engines in 10 last at least that long.`;
}

function TelemetryField({ field, active, value, onChange }) {
  const invalid = active && value !== undefined && value !== '' && !Number.isFinite(Number(value));
  return (
    <div className={`tf ${active ? 'tf-active' : 'tf-inactive'}`} title={active ? undefined : 'Not used by the model (flat in the training data)'}>
      <div className="tf-label">
        <span className="mono tf-id">{field.id}</span>
        <span className="tf-desc">{field.label}</span>
        {!active && <span className="tf-lock">unused</span>}
      </div>
      <div className="tf-input-wrap">
        <input
          className="tf-input mono"
          type="text"
          inputMode="decimal"
          aria-label={field.id}
          aria-invalid={invalid}
          style={invalid ? { borderColor: '#EF4444' } : undefined}
          value={value ?? ''}
          onChange={(e) => onChange(field.id, e.target.value)}
          placeholder={active ? field.nominal : '— not used —'}
          disabled={!active}
        />
        <span className="tf-unit mono">{field.unit}</span>
      </div>
    </div>
  );
}

function Section({ title, fields, features, values, onChange }) {
  const [open, setOpen] = useState(true);
  const activeCount = fields.filter((f) => features.includes(f.id)).length;
  return (
    <div className="t-section">
      <div className="t-section-head" onClick={() => setOpen(!open)}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="t-section-toggle">{open ? '▾' : '▸'}</span>
          <span className="t-section-title mono">{title}</span>
        </div>
        <span className="t-section-meta mono">{activeCount}/{fields.length} used by the model</span>
      </div>
      {open && (
        <div className="t-section-body">
          {fields.map((f) => (
            <TelemetryField key={f.id} field={f} active={features.includes(f.id)} value={values[f.id]} onChange={onChange} />
          ))}
        </div>
      )}
    </div>
  );
}

function PlaceholderOutput({ nFeatures, seqLen }) {
  return (
    <div className="output-placeholder">
      <div className="op-glyph">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
          <path d="M3 12h4l3-9 4 18 3-9h4" />
        </svg>
      </div>
      <div className="op-title mono">// AWAITING TELEMETRY</div>
      <div className="op-sub">Provide sensor readings and click <span className="mono" style={{ color: '#93C5FD' }}>Predict RUL</span>.</div>
      <div className="op-checklist mono">
        <div>→ {nFeatures} channels per cycle</div>
        <div>→ best with the last {seqLen}+ consecutive cycles, oldest first</div>
        <div>→ a single cycle works but roughly doubles the error</div>
      </div>
    </div>
  );
}

function PredictionOutput({ result, level, onReset }) {
  const meta = STATUS_META[result.status];
  const hasRange = result.rul_low != null;
  return (
    <div className="output-result">
      <div className="op-banner" style={{ background: meta.soft, borderColor: meta.border, color: meta.tone }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 16 }}>{meta.icon}</span>
          <span style={{ fontWeight: 600, letterSpacing: '0.04em' }}>{meta.label}</span>
        </div>
        <span className="mono" style={{ fontSize: 11, opacity: 0.85 }}>
          used {result.cycles_used} of {result.cycles_received} cycle{result.cycles_received === 1 ? '' : 's'}
        </span>
      </div>

      <div className="op-rul">
        <div className="kpi-label">Predicted Remaining Useful Life</div>
        <div className="op-rul-value" style={{ color: meta.color }}>
          {result.rul}
          <span className="op-rul-unit">cycles</span>
        </div>
        <div className="op-rul-foot">
          {hasRange ? (
            <>{level}% range <span className="mono" style={{ color: '#93C5FD' }}>{fmtRange(result.rul_low, result.rul_high)}</span> cycles
              {result.rul_high == null ? ' (the engine still looks healthy: no upper end)' : ''}</>
          ) : (
            <>typical error ± <span className="mono" style={{ color: '#93C5FD' }}>{result.typical_error}</span> cycles (mean absolute error on the test set)</>
          )}
        </div>
      </div>

      <div style={{ padding: '8px 4px 4px' }}>
        <RulGauge predicted={result.rul} max={150}
          low={hasRange ? result.rul_low : Math.max(0, Math.round(result.rul - result.typical_error))}
          high={hasRange ? result.rul_high : Math.round(result.rul + result.typical_error)} />
      </div>

      {result.warning && <div className="note warn" style={{ margin: '0 20px 12px' }}>{result.warning}</div>}

      <div className="op-section" style={{ paddingTop: 6 }}>
        <div className="op-section-title mono">// MAINTENANCE RECOMMENDATION</div>
        <div className="op-reco" style={{ borderColor: meta.border, background: meta.soft, color: meta.tone }}>
          {recommendation(result, level)}
        </div>
      </div>

      <div style={{ display: 'flex', gap: 8, padding: '4px 20px 20px' }}>
        <button className="btn" onClick={onReset}>↺ Reset</button>
      </div>
    </div>
  );
}

export default function PredictPage({ dataset }) {
  const health = useApi('/health');
  const [mode, setMode] = useState('history');
  const [text, setText] = useState('');
  const [values, setValues] = useState({});
  const [exampleUnit, setExampleUnit] = useState('31');
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  if (health.loading) return <Loading label="Connecting to the model…" />;
  if (health.error) return <ApiError message={health.error} />;

  const features = health.data.features;
  const seqLen = health.data.sequence_length;
  const ensemble = health.data.ensemble;
  const level = Math.round((ensemble?.range_level ?? 0.8) * 100);
  const parsed = mode === 'history' && text.trim() ? parseCycles(text, features) : null;
  const filled = features.filter((f) => values[f] !== undefined && values[f] !== '' && Number.isFinite(Number(values[f]))).length;
  const canSubmit = !STATIC && !busy && (mode === 'history' ? Boolean(parsed?.cycles) : filled === features.length);

  const reset = () => { setResult(null); setError(null); };
  const switchMode = (m) => { setMode(m); reset(); };

  const loadExample = async () => {
    reset();
    try {
      const engine = await getJson(withDataset(`/engines/${Number(exampleUnit)}`, dataset));
      const cycles = engineCycles(engine, features);
      setText(toCsv(cycles, features));
      setValues(Object.fromEntries(features.map((f) => [f, String(cycles[cycles.length - 1][f])])));
    } catch (err) {
      setError(err.message);
    }
  };

  const onFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    reset();
    setText(await file.text());
  };

  const run = async () => {
    if (!canSubmit) return;
    setBusy(true);
    reset();
    const cycles = mode === 'history'
      ? parsed.cycles
      : [Object.fromEntries(features.map((f) => [f, Number(values[f])]))];
    try {
      setResult(await postJson('/predict', { cycles }));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div data-screen-label="04 Predict">
      <div className="page-head">
        <div>
          <div className="eyebrow">Live Telemetry</div>
          <h1 className="page-title">Predict Remaining Useful Life</h1>
          <div className="page-sub">Send an engine's recent sensor readings to the model and get its RUL estimate</div>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <label className="mono" style={{ fontSize: 12, color: 'var(--text-dim)' }} htmlFor="example-unit">example: {dataset} test engine #</label>
          <input id="example-unit" className="select" style={{ width: 70 }} type="number" min="1" max="259"
            value={exampleUnit} onChange={(e) => setExampleUnit(e.target.value)} />
          <button className="btn" onClick={loadExample}>↺ Load example</button>
        </div>
      </div>

      {STATIC && <div className="note warn" style={{ marginBottom: 16 }}>{STATIC_PREDICT}</div>}

      <div className="predict-grid">
        <div className="card terminal-card">
          <div className="terminal-head">
            <div className="terminal-dots">
              <span style={{ background: '#EF4444' }} />
              <span style={{ background: '#F59E0B' }} />
              <span style={{ background: '#10B981' }} />
            </div>
            <div className="seg" style={{ marginLeft: 8 }}>
              <button className={mode === 'history' ? 'active' : ''} onClick={() => switchMode('history')}>Cycle history (CSV)</button>
              <button className={mode === 'single' ? 'active' : ''} onClick={() => switchMode('single')}>Single cycle</button>
            </div>
          </div>

          {mode === 'history' ? (
            <div className="terminal-body">
              <div className="terminal-banner mono">
                <div><span style={{ color: '#6EE7B7' }}>{'//'}</span> One row per cycle, oldest first, header row with the {features.length} channel names</div>
                <div><span style={{ color: '#6EE7B7' }}>{'//'}</span> The model reads the last {seqLen} cycles; shorter histories are padded (less accurate)</div>
              </div>
              <div style={{ display: 'flex', gap: 8, margin: '12px 0', flexWrap: 'wrap' }}>
                <label className="btn">
                  ⤒ Upload CSV
                  <input type="file" accept=".csv,.txt,text/csv" onChange={onFile} style={{ display: 'none' }} />
                </label>
                <button className="btn" onClick={() => downloadText('telemetry_template.csv', `${features.join(',')}\n`)}>⤓ Download template</button>
                {text && <button className="btn" onClick={() => { setText(''); reset(); }}>Clear</button>}
              </div>
              <textarea
                className="csv-input mono"
                aria-label="Cycle history CSV"
                spellCheck={false}
                placeholder={`${features.join(',')}\n…`}
                value={text}
                onChange={(e) => { setText(e.target.value); reset(); }}
              />
              {parsed?.error && <div className="note warn" style={{ marginTop: 8 }}>{parsed.error}</div>}
              {parsed?.cycles && (
                <div className="mono" style={{ marginTop: 8, fontSize: 11.5, color: parsed.cycles.length >= seqLen ? '#6EE7B7' : '#FCD34D' }}>
                  {parsed.cycles.length} cycle{parsed.cycles.length === 1 ? '' : 's'} parsed
                  {parsed.cycles.length < seqLen ? ` · fewer than ${seqLen}: the prediction will be less accurate` : ''}
                </div>
              )}
            </div>
          ) : (
            <div className="terminal-body">
              <div className="note warn" style={{ marginBottom: 12 }}>
                One cycle gives the model no trend to read: on the test set this roughly doubles the error and skews
                predictions late (overestimating remaining life). Use the cycle history for real decisions.
              </div>
              <Section title="OPERATIONAL SETTINGS" fields={SETTING_FIELDS} features={features} values={values} onChange={(id, v) => { setValues((p) => ({ ...p, [id]: v })); reset(); }} />
              <Section title="TEMPERATURE & PRESSURE · sensors 1–11" fields={TEMP_PRESSURE_SENSORS} features={features} values={values} onChange={(id, v) => { setValues((p) => ({ ...p, [id]: v })); reset(); }} />
              <Section title="FLOW, SPEED & BLEED · sensors 12–21" fields={FLOW_BLEED_SENSORS} features={features} values={values} onChange={(id, v) => { setValues((p) => ({ ...p, [id]: v })); reset(); }} />
            </div>
          )}

          <div className="terminal-foot">
            {mode === 'single' && (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
                  <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-dim)' }}>{filled}/{features.length} channels filled</span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${(filled / features.length) * 100}%`, background: filled === features.length ? '#10B981' : '#3B82F6' }} />
                </div>
              </>
            )}
            <button className={`btn primary submit-btn ${canSubmit ? '' : 'disabled'}`} disabled={!canSubmit} onClick={run}>
              {busy ? <><span className="spinner" /> Predicting…</> : <>⚡ Predict RUL</>}
            </button>
          </div>
        </div>

        <div className="card output-card gridded">
          <div className="card-head">
            <div>
              <h3 className="card-title">Prediction</h3>
              <div className="card-sub">
                {ensembleLabel(ensemble, health.data.model.model_type)} · last {seqLen} cycles
              </div>
            </div>
          </div>
          {error && <div style={{ padding: 20 }}><ApiError message={error} /></div>}
          {!error && result && <PredictionOutput result={result} level={level} onReset={reset} />}
          {!error && !result && <PlaceholderOutput nFeatures={features.length} seqLen={seqLen} />}
        </div>
      </div>
    </div>
  );
}
