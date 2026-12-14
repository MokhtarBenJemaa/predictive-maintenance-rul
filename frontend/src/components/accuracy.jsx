/* Accuracy: the deployed model on NASA's test engines (GET /fleet, /metrics, /engines/<unit>, /health) */
import { useRef } from 'react';
import { useApi, withDataset } from '../api.js';
import { DATASET_FACTS, DATASETS } from '../fields.js';
import { configLabel, fmtRange, inRange, modelName } from '../utils.js';
import { ErrorHistogram, HistoryChart, Legend, ScatterPlot } from './charts.jsx';
import { ApiError, Loading, StatusLabel } from './common.jsx';

const BLUE = '#2a47c4';
const ORANGE = '#d9480f';
const INK = '#16191d';

const f1 = (v) => (v == null ? '—' : v.toFixed(1));
const f2 = (v) => (v == null ? '—' : v.toFixed(2));
const pct = (v) => (v == null ? '—' : `${Math.round(v * 100)}%`);

/** The engine shown first: the one with the longest record, which shows the whole story. */
const defaultEngine = (engines) => engines.reduce((a, b) => (b.n_cycles > a.n_cycles ? b : a), engines[0])?.unit;

function errorWords(error) {
  const v = Math.abs(error);
  if (v < 0.5) return 'exact';
  return `${v.toFixed(1)} cycles ${error < 0 ? 'early' : 'late'}`;
}

function EngineHistory({ dataset, unit, units, onSelect, level }) {
  const engine = useApi(withDataset(`/engines/${unit}`, dataset));
  const index = units.indexOf(unit);
  const e = engine.data;
  return (
    <>
      <div className="card-head">
        <div className="engine-title">
          <h2>Engine {unit}</h2>
          {e && <StatusLabel status={e.status} />}
        </div>
        <div className="engine-nav">
          <button type="button" className="icon-button" aria-label="Previous engine" disabled={index <= 0}
            onClick={() => onSelect(units[index - 1])}>‹</button>
          <select aria-label="Engine" value={unit} onChange={(evt) => onSelect(Number(evt.target.value))}>
            {units.map((u) => <option key={u} value={u}>Engine {u}</option>)}
          </select>
          <button type="button" className="icon-button" aria-label="Next engine" disabled={index < 0 || index >= units.length - 1}
            onClick={() => onSelect(units[index + 1])}>›</button>
        </div>
      </div>

      {engine.loading && <Loading label="Loading the engine…" />}
      {engine.error && <ApiError message={engine.error} />}
      {e && (
        <>
          <dl className="engine-figures">
            <div>
              <dt>Estimate</dt>
              <dd><span className="figure num">{e.predicted_rul}</span>
                {e.rul_low != null && <span className="figure-note">{level}% range {fmtRange(e.rul_low, e.rul_high)}</span>}</dd>
            </div>
            <div>
              <dt>Actual</dt>
              <dd><span className="figure num">{e.true_rul}</span><span className="figure-note">from NASA’s answer file</span></dd>
            </div>
            <div>
              <dt>Error</dt>
              <dd>
                <span className="figure num">{Math.abs(e.error).toFixed(1)}</span>
                <span className="figure-note">
                  {errorWords(e.error)}
                  {e.rul_low != null && ` · ${inRange(e.true_rul, e.rul_low, e.rul_high) ? 'inside' : 'outside'} the range`}
                </span>
              </dd>
            </div>
          </dl>
          <Legend items={[
            { label: 'Estimate', color: BLUE },
            { label: 'Actual remaining life', color: INK },
            ...(e.trajectory[0]?.rul_low !== undefined ? [{ label: `${level}% range`, color: BLUE, kind: 'band' }] : []),
          ]} />
          <HistoryChart trajectory={e.trajectory} level={level}
            ariaLabel={`Engine ${unit}: estimate after each of its ${e.n_cycles} recorded cycles against the actual remaining life`} />
          <p className="caption">
            What the model would have said after each recorded cycle. While the engine shows no wear the estimate stays
            just under 125, the cap used for training; once wear appears it follows the actual remaining life down.
          </p>
        </>
      )}
    </>
  );
}

function EnginesTable({ engines, onSelect, hasRange }) {
  return (
    <div className="table-wrap tall">
      <table className="table">
        <thead>
          <tr>
            <th>Engine</th>
            <th className="n">Cycles recorded</th>
            <th className="n">Estimate</th>
            {hasRange && <th className="n">Range</th>}
            <th className="n">Actual</th>
            <th className="n">Error</th>
            {hasRange && <th>Answer</th>}
          </tr>
        </thead>
        <tbody>
          {engines.map((e) => (
            <tr key={e.unit}>
              <td><button type="button" className="link" onClick={() => onSelect(e.unit)}>Engine {e.unit}</button></td>
              <td className="n">{e.n_cycles}</td>
              <td className="n">{e.predicted_rul}</td>
              {hasRange && <td className="n">{fmtRange(e.rul_low, e.rul_high)}</td>}
              <td className="n">{e.true_rul}</td>
              <td className="n">{e.error > 0 ? '+' : ''}{e.error.toFixed(1)}</td>
              {hasRange && <td>{inRange(e.true_rul, e.rul_low, e.rul_high) ? 'inside' : <span className="miss">outside</span>}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const ENSEMBLE_ROWS = [
  { key: 'single_network', label: 'One network (average score of the five, each alone)' },
  { key: 'network_average', label: 'Average of the networks' },
  { key: 'gradient_boosting', label: 'Gradient boosting' },
  { key: 'ensemble', label: 'Deployed ensemble' },
];

function EnsembleTable({ report }) {
  const sets = DATASETS.filter((ds) => report.test[ds]);
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Model</th>
            <th className="n">Validation RMSE</th>
            {sets.map((ds) => <th key={ds} className="n">{ds} RMSE</th>)}
          </tr>
        </thead>
        <tbody>
          {ENSEMBLE_ROWS.map(({ key, label }) => {
            const v = report.validation[key] ?? {};
            return (
              <tr key={key} className={key === 'ensemble' ? 'ours' : undefined}>
                <td>{label}</td>
                <td className="n">{f2(v.rmse ?? v.val_rmse)}</td>
                {sets.map((ds) => <td key={ds} className="n">{f2(report.test[ds][key]?.rmse)}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function RangeTable({ report }) {
  const groups = report.test_by_model_disagreement ?? {};
  const rows = [
    ...DATASETS.filter((ds) => report.test[ds]?.ensemble?.range).map((ds) => ({
      key: ds, label: `${ds} test engines`, a: report.test[ds].ensemble.range, b: report.test[ds].ensemble.range_band_only,
    })),
    ...['low', 'medium', 'high'].filter((k) => groups[k]).map((k) => ({
      key: k, label: `Networks disagree: ${k} (${groups[k].engines} engines)`, a: groups[k].range, b: groups[k].range_band_only,
    })),
  ];
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Engines</th>
            <th className="n">Answer inside</th>
            <th className="n">Average width</th>
            <th className="n">Open-ended</th>
            <th className="n muted-col">Estimate-only range: inside</th>
            <th className="n muted-col">width</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}>
              <td>{r.label}</td>
              <td className="n">{pct(r.a?.coverage)}</td>
              <td className="n">{r.a?.mean_closed_width == null ? '—' : Math.round(r.a.mean_closed_width)}</td>
              <td className="n">{r.a ? `${Math.round(r.a.open_ended_pct)}%` : '—'}</td>
              <td className="n muted-col">{pct(r.b?.coverage)}</td>
              <td className="n muted-col">{r.b?.mean_closed_width == null ? '—' : Math.round(r.b.mean_closed_width)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// mean, with the spread over seeds on a second, quieter line (keeps the table narrow)
const pm = (mean, std, digits = 2) => (mean == null ? '—' : (
  <>
    {mean.toFixed(digits)}
    {std != null && <span className="sd">± {std.toFixed(digits)}</span>}
  </>
));

function BenchmarkTable({ rows, selected }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Design</th>
            <th className="n">Seeds</th>
            <th className="n wrap">Validation NASA score / window</th>
            <th className="n">Validation RMSE</th>
            {DATASETS.map((ds) => <th key={ds} className="n">{ds} RMSE</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.config} className={r.config === selected ? 'ours' : undefined}>
              <td>{configLabel(r.config)}{r.config === selected && <span className="tag">deployed</span>}</td>
              <td className="n">{r.seeds}</td>
              <td className="n">{pm(r.val_nasa_mean, r.val_nasa_mean_std, 3)}</td>
              <td className="n">{pm(r.val_rmse, r.val_rmse_std)}</td>
              {DATASETS.map((ds) => <td key={ds} className="n">{pm(r[`${ds}_rmse`], r[`${ds}_rmse_std`])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ModelFacts({ health }) {
  const s = health.model;
  const ens = health.ensemble;
  const net = modelName(s.model_type);
  const perNet = ens ? Math.round(health.n_parameters / ens.networks) : health.n_parameters;
  const sensors = health.features.filter((f) => f.startsWith('sensor_')).length;
  const design = s.model_type === 'transformer'
    ? `Transformer encoder: width ${s.hidden_size}, ${s.num_layers} layers, ${s.heads ?? 4} attention heads; the output reads the last cycle and the average of all ${health.sequence_length}`
    : s.model_type === 'cnn_lstm'
      ? `1-D convolution, then a bidirectional LSTM (${s.num_layers} layers, ${s.hidden_size} per direction)`
      : `LSTM, ${s.num_layers} layers of ${s.hidden_size}`;
  return (
    <dl className="model-facts">
      <dt>Input</dt>
      <dd>The last {health.sequence_length} cycles of {sensors} sensors and the 3 settings that describe the flight condition. Shorter histories are padded by repeating their first cycle.</dd>
      {health.normalization === 'condition' && (
        <>
          <dt>Normalization</dt>
          <dd>The settings place each cycle in one of six flight conditions; every sensor is compared with its usual level in that condition, and a code for the condition is added ({s.input_size} inputs per cycle).</dd>
        </>
      )}
      <dt>Network</dt>
      <dd>{design}. {perNet.toLocaleString('en-US')} parameters{ens ? ' per network' : ''}.</dd>
      {ens && (
        <>
          <dt>Ensemble</dt>
          <dd>
            {ens.networks} {net} networks trained with different seeds ({ens.seeds?.join(', ')}), averaged.
            {ens.gradient_boosting_weight > 0
              ? ` Blended with gradient boosting: ${ens.network_weight} × networks + ${ens.gradient_boosting_weight} × boosting.`
              : ' Blending in gradient boosting was tried on held-out engines and got weight 0.'}
          </dd>
          <dt>Range</dt>
          <dd>
            From the errors on engines held out from training, grouped by the size of the estimate and by how much the
            networks disagree: the 10th to 90th percentile, measured against the real (uncapped) remaining life. Estimates of
            100 cycles or more get no upper end.
          </dd>
        </>
      )}
      <dt>Training</dt>
      <dd>
        On all four C-MAPSS training sets ({health.training_datasets.join(', ')}), split by engine: 80% to train, 10% to
        validate, 10% to calibrate the range. Labels are capped at 125 cycles; the loss is NASA’s score, which punishes late
        estimates more than early ones.
      </dd>
    </dl>
  );
}

export default function AccuracyPage({ dataset, engine, onNavigate }) {
  const fleet = useApi(withDataset('/fleet', dataset));
  const metrics = useApi(withDataset('/metrics', dataset));
  const health = useApi('/health');
  const engineCard = useRef(null);

  const intro = (
    <div className="hero">
      <h1>How accurate is it?</h1>
      <p>
        Every figure here comes from NASA’s test engines, which the model never saw in training. Each test engine’s record
        stops some time before it fails: the model estimates the remaining life at that point, and NASA’s answer file
        gives the real value.
      </p>
    </div>
  );

  const tabs = (
    <div className="dataset-bar">
      <div className="tabs" role="group" aria-label="Test set">
        {DATASETS.map((ds) => (
          <button key={ds} type="button" className="tab" aria-pressed={ds === dataset}
            onClick={() => onNavigate('accuracy', { dataset: ds, scroll: false })}>{ds}</button>
        ))}
      </div>
      {fleet.data && (
        <p className="dataset-note">
          {fleet.data.engines.length} engines · {DATASET_FACTS[dataset]?.conditionsText} · wear: {DATASET_FACTS[dataset]?.faults}
        </p>
      )}
    </div>
  );

  if (fleet.loading || metrics.loading) return <>{intro}{tabs}<Loading label="Loading the test results…" /></>;
  if (fleet.error || metrics.error) return <>{intro}{tabs}<ApiError message={fleet.error || metrics.error} /></>;

  const engines = fleet.data.engines.slice().sort((a, b) => a.unit - b.unit);
  const units = engines.map((e) => e.unit);
  const selected = units.includes(engine) ? engine : defaultEngine(engines);
  const { official: m, capped, range, rul_cap: cap } = metrics.data;
  const level = Math.round((range?.level ?? health.data?.ensemble?.range_level ?? 0.8) * 100);
  const hasRange = engines.some((e) => e.rul_low != null);
  const select = (unit, scrollTo = false) => {
    onNavigate('accuracy', { dataset, engine: unit, scroll: false });
    if (scrollTo) engineCard.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' });
  };

  return (
    <>
      {intro}
      {tabs}

      <dl className="facts facts-4">
        <div><dt className="num">{f1(m.mae)}</dt><dd>cycles: the typical error (mean absolute error)</dd></div>
        {range && <div><dt className="num">{pct(range.coverage)}</dt><dd>of engines inside their {level}% range</dd></div>}
        <div><dt className="num">{Math.round(m.within_10_pct)}%</dt><dd>of estimates within 10 cycles of the answer</dd></div>
        <div>
          <dt className="num">{f1(m.rmse)}</dt>
          <dd>RMSE in cycles; {f1(capped.rmse)} when the answers are capped at {cap}, as most papers report</dd>
        </div>
      </dl>

      <div className="evidence">
        <section className="card chart-card" aria-labelledby="scatter-title">
          <div className="card-head">
            <h2 id="scatter-title">Estimate against the answer</h2>
          </div>
          <p className="card-sub">
            One dot per engine. On the dashed diagonal the estimate is exact; below it the estimate is early, the safe
            side. Past about {cap} cycles the estimates level off: the model was trained with remaining life capped
            at {cap}, because a young engine shows no wear yet. Click a dot to open that engine.
          </p>
          <Legend items={hasRange
            ? [{ label: 'Answer inside the range', color: BLUE, kind: 'dot' }, { label: 'Outside the range', color: ORANGE, kind: 'dot' }]
            : [{ label: 'Engine', color: BLUE, kind: 'dot' }]} />
          <ScatterPlot engines={engines} selected={selected} cap={cap} onSelect={(u) => select(u, window.innerWidth < 1000)}
            ariaLabel={`Estimate against the actual remaining life for the ${engines.length} ${dataset} test engines`} />
        </section>

        <section className="card chart-card" ref={engineCard} aria-label={`Engine ${selected}`}>
          <EngineHistory key={`${dataset}-${selected}`} dataset={dataset} unit={selected} units={units} level={level}
            onSelect={(u) => select(u)} />
        </section>
      </div>

      <section className="details-list" aria-labelledby="details-title">
        <h2 id="details-title">Details</h2>

        <details>
          <summary>All {engines.length} engines as a table</summary>
          <EnginesTable engines={engines} hasRange={hasRange} onSelect={(u) => select(u, true)} />
        </details>

        {metrics.data.error_histogram?.length > 0 && (
          <details>
            <summary>Early or late?</summary>
            <p className="details-text">
              {Math.round(m.late_pct)}% of the estimates are late (above the actual remaining life), the risky side. The
              model was trained with NASA’s score, which punishes late estimates much more than early ones, so most errors
              fall on the early side. The largest error is {Math.round(m.max_abs_error)} cycles.
            </p>
            <ErrorHistogram bins={metrics.data.error_histogram} ariaLabel={`Number of ${dataset} engines per band of error, early or late`} />
          </details>
        )}

        {metrics.data.ensemble && (
          <details>
            <summary>What the ensemble adds</summary>
            <p className="details-text">
              Root-mean-square error of each option. Validation uses engines held out from the training sets; the four
              test sets are reported, never used to choose.
            </p>
            <EnsembleTable report={metrics.data.ensemble} />
          </details>
        )}

        {metrics.data.ensemble?.test && (
          <details>
            <summary>How well the {level}% range holds</summary>
            <p className="details-text">
              Share of engines whose answer falls inside their range, and how wide the ranges with an upper end are. The
              range depends on the estimate and on how much the five networks disagree; a range from the estimate alone is
              shown for comparison.
            </p>
            <RangeTable report={metrics.data.ensemble} />
          </details>
        )}

        {metrics.data.benchmark?.length > 0 && (
          <details>
            <summary>How the network design was chosen</summary>
            <p className="details-text">
              Mean ± standard deviation over training seeds, all trained on the same engines. The design was picked on
              validation only (best first): NASA’s score per validation window, measured at random points of each
              validation engine’s life. Test RMSE is for reporting.
            </p>
            <BenchmarkTable rows={metrics.data.benchmark} selected={metrics.data.selected_config} />
          </details>
        )}

        {health.data && (
          <details>
            <summary>How the model works</summary>
            <ModelFacts health={health.data} />
          </details>
        )}
      </section>
    </>
  );
}
