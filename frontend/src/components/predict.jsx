/* Predict: remaining useful life from an engine's recent sensor history (POST /predict) */
import { useEffect, useRef, useState } from 'react';
import { STATIC, getJson, postJson, useApi, withDataset } from '../api.js';
import { downloadText, engineCycles, inRange, modelName, parseCycles, toCsv } from '../utils.js';
import { ApiError, Loading, StatusLabel } from './common.jsx';

// Two engines of the FD001 test set (never used in training), last 40 cycles each:
// the same rows as examples/healthy_engine.csv and examples/failing_engine.csv.
const SAMPLES = [
  { id: 'healthy', label: 'Healthy engine', tone: 'healthy', dataset: 'FD001', unit: 55 },
  { id: 'failing', label: 'Engine near failure', tone: 'critical', dataset: 'FD001', unit: 68 },
];
const SAMPLE_CYCLES = 40;
const TEST_ENGINES = 707; // FD001-FD004 test sets: 100 + 259 + 100 + 248

const reducedMotion = () => Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches);

/** Counts from 0 up to `target` once, easing out; shows `target` straight away when motion is reduced. */
function useCountUp(target, ms = 800) {
  const [value, setValue] = useState(() => (reducedMotion() || typeof requestAnimationFrame !== 'function' ? target : 0));
  useEffect(() => {
    if (value === target) return undefined;
    const start = performance.now();
    let frame;
    const tick = (now) => {
      const p = Math.min(1, (now - start) / ms);
      setValue(Math.round(target * (1 - (1 - p) ** 3)));
      if (p < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
    // runs once per result: the card is re-mounted for every new estimate
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target, ms]);
  return value;
}

function rangeText(result, level) {
  if (result.rul_low == null) {
    return { main: `Typical error: ± ${result.typical_error} cycles`, sub: 'Mean absolute error on the test set.' };
  }
  if (result.rul_high == null) {
    return {
      main: `${level}% range: ${result.rul_low} cycles or more`,
      sub: 'The engine shows no wear yet, so the model cannot tell how much longer it will last.',
    };
  }
  return { main: `${level}% range: ${result.rul_low} to ${result.rul_high} cycles`, sub: null };
}

function recommendation(result, level, thresholds) {
  if (result.status === 'healthy') return 'No action needed yet. Keep monitoring.';
  if (result.status === 'critical') {
    const floor = result.rul_low != null ? ` The ${level}% range goes down to ${result.rul_low} cycles.` : '';
    return `Fewer than ${thresholds.critical} cycles left: plan removal or overhaul now.${floor}`;
  }
  if (result.rul_low == null) return 'Plan an inspection before the estimate runs out, keeping the typical error as margin.';
  return `Plan an inspection within ${result.rul_low} cycles, the low end of the ${level}% range: about 9 engines in 10 last at least that long.`;
}

/**
 * Number line 0..max: the status zones as a coloured line (each named underneath), the range as a band
 * and the estimate as a marker. Plain HTML positioned in %, so the text keeps its size on any screen.
 */
function RangeScale({ rul = null, low = null, high = null, thresholds, max = 150 }) {
  const pct = (v) => `${(Math.min(Math.max(v, 0), max) / max) * 100}%`;
  const span = (from, to) => ({ left: pct(from), width: `calc(${pct(to)} - ${pct(from)})` });
  const open = low != null && high == null;
  const zones = [
    { from: 0, to: thresholds.critical, status: 'critical', label: 'critical' },
    { from: thresholds.critical, to: thresholds.warning, status: 'warning', label: 'plan' },
    { from: thresholds.warning, to: max, status: 'healthy', label: 'healthy' },
  ];
  const ticks = [0, 30, 60, 90, 120, max];
  const label = rul == null ? `Scale of 0 to ${max} or more cycles, empty`
    : `Estimate ${rul} cycles${low != null ? `, range ${low} to ${high ?? 'open-ended'}` : ''}, on a scale of 0 to ${max} or more cycles`;
  return (
    <div className={`scale${rul == null ? ' empty' : ''}`} role="img" aria-label={label}>
      <div className="scale-track" aria-hidden="true">
        {low != null && <div className={`scale-range${open ? ' open' : ''}`} style={span(low, open ? max : high)} />}
        {zones.map((z) => <div key={z.status} className={`scale-zone ${z.status}`} style={span(z.from, z.to)} />)}
        {rul != null && <div className="scale-mark" style={{ left: pct(rul) }}><span className="num">{rul}</span></div>}
      </div>
      <div className="scale-labels num" aria-hidden="true">
        {ticks.map((t) => <span key={t} style={{ left: pct(t) }}>{t === max ? `${max}+` : t}</span>)}
      </div>
      <div className="scale-labels" aria-hidden="true">
        {zones.map((z) => <span key={z.status} style={{ left: `calc((${pct(z.from)} + ${pct(z.to)}) / 2)` }}>{z.label}</span>)}
      </div>
    </div>
  );
}

function Result({ result, sample, level, thresholds, modelLabel }) {
  const shown = useCountUp(result.rul);
  const range = rangeText(result, level);
  const gap = sample ? Math.abs(sample.true_rul - result.rul) : 0;
  const inside = sample && inRange(sample.true_rul, result.rul_low, result.rul_high);
  return (
    <div className="reveal" aria-live="polite">
      <div className="result-head">
        <span className="result-label">Estimated remaining useful life</span>
        <StatusLabel status={result.status} />
      </div>
      <div className="result-value num" aria-hidden="true">{shown}<small>cycles</small></div>
      <span className="visually-hidden">{result.rul} cycles</span>
      <p className="result-range">
        {range.main}
        {range.sub && <span className="sub">{range.sub}</span>}
      </p>

      <RangeScale rul={result.rul} low={result.rul_low ?? null} high={result.rul_high ?? null} thresholds={thresholds} />

      {result.warning && <p className="note" style={{ marginTop: 16 }}>{result.warning}</p>}

      <div className="result-section">
        <h3>What to do</h3>
        <p>{recommendation(result, level, thresholds)}</p>
      </div>

      {sample && (
        <div className="result-section">
          <h3>Check against the answer</h3>
          <div className="answer">
            <div className="answer-figure num">{sample.true_rul}<small>actual</small></div>
            <p>
              This sample is engine {sample.unit} of NASA’s {sample.dataset} test set, which the model never saw in
              training. Its actual remaining life was {sample.true_rul} cycles
              {result.rul_low != null ? `: ${inside ? 'inside' : 'outside'} the ${level}% range` : ''}, {gap} cycle{gap === 1 ? '' : 's'} from
              the estimate.
            </p>
          </div>
        </div>
      )}

      <p className="result-meta">
        Read the last {result.cycles_used} of {result.cycles_received} cycle{result.cycles_received === 1 ? '' : 's'}
        <span className="sep">·</span>{modelLabel}
        {STATIC && <><span className="sep">·</span>computed in your browser</>}
      </p>
    </div>
  );
}

function EmptyResult({ seqLen, level, thresholds }) {
  return (
    <div>
      <div className="result-head"><span className="result-label">Estimated remaining useful life</span></div>
      <p className="result-empty-title">No estimate yet</p>
      <p className="result-empty-text">
        Pick a sample or add your own data, then press <strong>Estimate remaining life</strong>. You will get the
        cycles left, a {level}% range around them and what to do next.
      </p>
      <RangeScale thresholds={thresholds} />
      <p className="result-meta">Best with at least {seqLen} consecutive cycles; shorter histories work but are less accurate.</p>
    </div>
  );
}

export default function PredictPage({ onNavigate }) {
  const health = useApi('/health');
  const [text, setText] = useState('');
  const [sample, setSample] = useState(null);
  const [result, setResult] = useState(null);
  const [runs, setRuns] = useState(0);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef(null);
  const resultCard = useRef(null);

  // on a narrow screen the result sits below the form: bring it into view
  useEffect(() => {
    if (result && window.matchMedia?.('(max-width: 920px)')?.matches) {
      resultCard.current?.scrollIntoView?.({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'start' });
    }
  }, [result]);

  if (health.loading) return <Loading label="Loading the model description…" />;
  if (health.error) return <ApiError message={health.error} />;

  const { features, sequence_length: seqLen, thresholds, ensemble } = health.data;
  const level = Math.round((ensemble?.range_level ?? 0.8) * 100);
  const net = modelName(health.data.model.model_type);
  const nets = ensemble ? `${ensemble.networks} ${net} networks, averaged` : `one ${net} network`;
  const modelLabel = ensemble?.gradient_boosting_weight > 0 ? `${nets}, blended with gradient boosting` : nets;
  const parsed = text.trim() ? parseCycles(text, features) : null;
  const canSubmit = !busy && Boolean(parsed?.cycles);

  const setInput = (value, sampleInfo = null) => {
    setText(value);
    setSample(sampleInfo);
    setResult(null);
    setError(null);
  };

  const loadSample = async (s) => {
    try {
      const engine = await getJson(withDataset(`/engines/${s.unit}`, s.dataset));
      const cycles = engineCycles(engine, features).slice(-SAMPLE_CYCLES);
      setInput(toCsv(cycles, features), { ...s, true_rul: engine.true_rul });
    } catch (err) {
      setError({ title: 'Could not load the sample.', message: err.message });
    }
  };

  const readFile = async (file) => {
    if (file) setInput(await file.text());
  };

  const run = async () => {
    if (!canSubmit) return;
    setBusy(true);
    setError(null);
    try {
      setResult(await postJson('/predict', { cycles: parsed.cycles }));
      setRuns((n) => n + 1);
    } catch (err) {
      setResult(null);
      setError({ title: 'Could not estimate.', message: err.message });
    } finally {
      setBusy(false);
    }
  };

  let status = <span className="hint">One row per cycle, oldest first, with a header row naming the {features.length} columns.</span>;
  if (parsed?.error) status = <span className="error-text">{parsed.error}</span>;
  else if (parsed?.cycles) {
    const n = parsed.cycles.length;
    status = (
      <span>
        {n} cycle{n === 1 ? '' : 's'} read.
        {n < seqLen ? ` Fewer than ${seqLen}: the estimate will be less accurate.` : n > seqLen ? ` The model reads the last ${seqLen}.` : ''}
      </span>
    );
  }

  return (
    <>
      <div className="hero">
        <h1>Estimate an engine’s remaining life</h1>
        <p>
          Give the model the sensor readings from a turbofan engine’s recent flights. It estimates how many more
          flight cycles the engine can run before it needs an overhaul, and how sure it is.
        </p>
      </div>

      <div className="workspace">
        <section className="card input-card" aria-labelledby="input-title">
          <h2 id="input-title">Sensor history</h2>
          <p className="lede">Start with an engine from NASA’s test set, or use your own data.</p>
          <div className="samples">
            {SAMPLES.map((s) => (
              <button key={s.id} type="button" className="sample" aria-pressed={sample?.id === s.id} onClick={() => loadSample(s)}>
                <span className="sample-title"><span className={`dot ${s.tone}`} aria-hidden="true" />{s.label}</span>
                <span className="sample-sub">Test engine {s.unit} · last {SAMPLE_CYCLES} cycles</span>
              </button>
            ))}
          </div>

          <div className="or-row">or use your own data</div>
          <p className="input-links">
            <button type="button" className="link" onClick={() => fileInput.current?.click()}>Upload a CSV file</button>,
            paste it below, or drop a file on the box.
            <input ref={fileInput} type="file" accept=".csv,.txt,text/csv" hidden aria-label="CSV file"
              onChange={(e) => { readFile(e.target.files?.[0]); e.target.value = ''; }} />
          </p>
          <textarea
            className={`csv${dragging ? ' dragging' : ''}`}
            aria-label="Sensor history as CSV"
            spellCheck={false}
            placeholder={`${features.join(',')}\n…`}
            value={text}
            onChange={(e) => setInput(e.target.value)}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); readFile(e.dataTransfer.files?.[0]); }}
          />
          <div className="input-status">
            {status}
            <span className="input-tools">
              {text && <><button type="button" className="link" onClick={() => setInput('')}>Clear</button><span className="sep">·</span></>}
              <button type="button" className="link" onClick={() => downloadText('engine_history_template.csv', `${features.join(',')}\n`)}>
                Download template
              </button>
            </span>
          </div>

          <div className="submit-row">
            <button type="button" className="button" disabled={!canSubmit} onClick={run}>
              {busy ? <><span className="spinner" aria-hidden="true" />{STATIC && !runs ? 'Loading the model…' : 'Estimating…'}</> : 'Estimate remaining life'}
            </button>
            {!text.trim() && <span className="hint">Pick a sample or add data first.</span>}
          </div>

          {STATIC && (
            <p className="privacy">
              Your data stays on this page: there is no server. The model ({ensemble?.networks ?? 1} networks, 6 MB)
              downloads once and runs in your browser.
            </p>
          )}
        </section>

        <section className={`card result-card ${result && !error ? result.status : ''}`} aria-label="Estimate" ref={resultCard}>
          {error && <ApiError title={error.title} message={error.message} />}
          {!error && result && (
            <Result key={runs} result={result} sample={sample} level={level} thresholds={thresholds} modelLabel={modelLabel} />
          )}
          {!error && !result && <EmptyResult seqLen={seqLen} level={level} thresholds={thresholds} />}
        </section>
      </div>

      <section className="about" aria-labelledby="about-title">
        <div className="about-text">
          <h2 id="about-title">About the model</h2>
          <p>
            It was trained on NASA’s C-MAPSS data: simulated turbofan engines run until they fail, in one or six
            flight conditions and with one or two kinds of wear. Each sensor is compared with its normal level for the
            current flight condition, then {ensemble ? `${ensemble.networks} ${net} networks` : `a ${net} network`} read
            the last {seqLen} cycles{ensemble ? ' and their estimates are averaged' : ''}.
          </p>
          <button type="button" className="link" onClick={() => onNavigate('accuracy')}>See how accurate it is →</button>
        </div>
        <dl className="facts">
          <div><dt className="num">{TEST_ENGINES}</dt><dd>test engines it never saw in training</dd></div>
          <div><dt className="num">{seqLen}</dt><dd>cycles of history read for each estimate</dd></div>
          <div><dt className="num">{level}%</dt><dd>range, calibrated on engines held out from training</dd></div>
        </dl>
      </section>
    </>
  );
}
