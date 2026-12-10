/* Model Performance: real test-set metrics (GET /api/metrics) and architecture (GET /api/health) */
import { Fragment } from 'react';
import { useApi, withDataset } from '../api.js';
import { configLabel, fmtSigned } from '../utils.js';
import { ErrorHistogram, Legend, ScatterChart } from './charts.jsx';
import { ApiError, Loading } from './common.jsx';

function MetricCard({ label, value, unit, foot }) {
  return (
    <div className="card kpi info" style={{ padding: '20px 22px' }}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={{ fontSize: 44, marginTop: 12 }}>
        {value} <span style={{ fontSize: 14, color: 'var(--text-dim)', fontFamily: 'Inter, sans-serif', fontWeight: 400 }}>{unit}</span>
      </div>
      <div className="kpi-foot" style={{ marginTop: 12 }}><span style={{ color: 'var(--text-mute)' }}>{foot}</span></div>
    </div>
  );
}

const TEST_SETS = ['FD001', 'FD002', 'FD003', 'FD004'];
const pm = (mean, std, digits = 2) => (mean == null ? '—' : std == null ? mean.toFixed(digits) : `${mean.toFixed(digits)} ± ${std.toFixed(digits)}`);

function BenchmarkTable({ rows, selected, ensemble }) {
  if (!rows.length) {
    return (
      <div className="card card-pad">
        <h3 className="card-title">Benchmark</h3>
        <div className="note">No experiment results yet. Run <span className="mono">python src/experiments.py</span> and <span className="mono">python src/baselines.py</span>.</div>
      </div>
    );
  }
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">Benchmark: Configurations and Baselines</h3>
          <div className="card-sub">
            Mean ± standard deviation over training seeds, all trained on the same engines of the four datasets. The
            deployed {ensemble ? 'network design' : 'model'} was chosen on validation only (sorted top to bottom); test
            RMSE is against the official answers and is for reporting.
          </div>
        </div>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th style={{ width: '28%' }}>Model</th>
            <th>Seeds</th>
            <th>Val NASA / sample</th>
            <th>Val RMSE</th>
            {TEST_SETS.map((ds) => <th key={ds}>{ds} RMSE</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const ours = r.config === selected;
            return (
              <tr key={r.config} style={ours ? { background: 'rgba(59,130,246,0.06)' } : {}}>
                <td>
                  <span style={{ fontWeight: ours ? 600 : 400 }}>{configLabel(r.config)}</span>
                  {ours && <span className="badge healthy" style={{ marginLeft: 8 }}>{ensemble ? 'ensemble networks' : 'deployed'}</span>}
                </td>
                <td className="cell-mono">{r.seeds}</td>
                <td className="cell-mono">{pm(r.val_nasa_mean, r.val_nasa_mean_std, 3)}</td>
                <td className="cell-mono">{pm(r.val_rmse, r.val_rmse_std)}</td>
                {TEST_SETS.map((ds) => <td key={ds} className="cell-mono">{pm(r[`${ds}_rmse`], r[`${ds}_rmse_std`])}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const ENSEMBLE_ROWS = [
  { key: 'single_network', label: 'One network' },
  { key: 'network_average', label: 'Average of the networks' },
  { key: 'gradient_boosting', label: 'Gradient boosting' },
  { key: 'ensemble', label: 'Ensemble (deployed)' },
];

function EnsembleTable({ report, networks }) {
  const n = (v, d) => (v == null ? '—' : v.toFixed(d));
  const w = report.nn_weight;
  const tests = TEST_SETS.filter((ds) => report.test[ds]);
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">What the Ensemble Adds</h3>
          <div className="card-sub">
            {networks} networks trained with different seeds on the same engines, then averaged.{' '}
            {w < 1
              ? `Blended with gradient boosting: ${w} × networks + ${Math.round((1 - w) * 10) / 10} × boosting (weight chosen on held-out calibration engines).`
              : 'Blending in gradient boosting was tried on held-out calibration engines and got weight 0: the networks alone scored best, so the deployed ensemble is their average.'}
            {' '}&quot;One network&quot; is the average score of the networks, each scored alone.
          </div>
        </div>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th style={{ width: '28%' }}>Model</th>
            <th>Val NASA / sample</th>
            <th>Val RMSE</th>
            {tests.map((ds) => <th key={ds}>{ds} RMSE</th>)}
          </tr>
        </thead>
        <tbody>
          {ENSEMBLE_ROWS.map(({ key, label }) => {
            const ours = key === 'ensemble';
            const v = report.validation[key] ?? {};
            return (
              <tr key={key} style={ours ? { background: 'rgba(59,130,246,0.06)' } : {}}>
                <td style={{ fontWeight: ours ? 600 : 400 }}>{label}</td>
                <td className="cell-mono">{n(v.nasa_mean ?? v.val_nasa_mean, 3)}</td>
                <td className="cell-mono">{n(v.rmse ?? v.val_rmse, 2)}</td>
                {tests.map((ds) => <td key={ds} className="cell-mono">{n(report.test[ds][key]?.rmse, 2)}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const pct = (v) => (v == null ? '—' : `${Math.round(v * 100)}%`);
const cyc = (v) => (v == null ? '—' : `${Math.round(v)}`);

function RangeTable({ report, level }) {
  const groups = report.test_by_model_disagreement ?? {};
  const rows = [
    ...TEST_SETS.filter((ds) => report.test[ds]?.ensemble?.range).map((ds) => ({
      key: ds, label: `${ds} test set`, n: null, a: report.test[ds].ensemble.range, b: report.test[ds].ensemble.range_band_only,
    })),
    ...['low', 'medium', 'high'].filter((k) => groups[k]).map((k) => ({
      key: k, label: `Models disagree: ${k}`, n: groups[k].engines, a: groups[k].range, b: groups[k].range_band_only,
    })),
  ];
  if (!rows.length) return null;
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">How Well the {level}% Range Holds</h3>
          <div className="card-sub">
            Share of test engines whose true RUL falls inside their range, and the average width of ranges that have an
            upper end. The deployed range depends on the predicted RUL and on how much the ensemble&apos;s models
            disagree (a third of calibration cases per level); the band-only range (predicted RUL alone) is shown for comparison.
          </div>
        </div>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th style={{ width: '28%' }}>Engines</th>
            <th>Inside the range</th>
            <th>Width (cycles)</th>
            <th>Open-ended</th>
            <th>Band-only: inside</th>
            <th>Band-only: width</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}>
              <td>{r.label}{r.n != null && <span style={{ color: 'var(--text-dim)' }}> · {r.n} engines</span>}</td>
              <td className="cell-mono">{pct(r.a?.coverage)}</td>
              <td className="cell-mono">{cyc(r.a?.mean_closed_width)}</td>
              <td className="cell-mono">{r.a ? `${Math.round(r.a.open_ended_pct)}%` : '—'}</td>
              <td className="cell-mono" style={{ color: 'var(--text-dim)' }}>{pct(r.b?.coverage)}</td>
              <td className="cell-mono" style={{ color: 'var(--text-dim)' }}>{cyc(r.b?.mean_closed_width)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Architecture({ health }) {
  if (!health) return null;
  const s = health.model;
  const ens = health.ensemble;
  // the network works in standardized units; the spec maps them back to cycles
  const output = s.output_scale
    ? { name: 'RUL', param: `${s.output_offset.toFixed(1)} + ${s.output_scale.toFixed(1)} × output` }
    : { name: 'RUL', param: 'cycles' };
  const input = { name: 'Input', param: `${s.input_size} channels × ${health.sequence_length} cycles` };
  const blocks = s.model_type === 'transformer'
    ? [
      input,
      { name: 'Transformer encoder', param: `width ${s.hidden_size} · ${s.num_layers} layers · ${s.heads ?? 4} heads`, highlight: true },
      { name: 'Last + mean', param: `${s.hidden_size * 2} → 1` },
      output,
    ]
    : s.model_type === 'cnn_lstm'
    ? [
      input,
      { name: 'Conv1D + ReLU', param: '32 filters · kernel 3' },
      { name: 'MaxPool', param: `÷2 → ${Math.floor(health.sequence_length / 2)} steps` },
      { name: 'BiLSTM', param: `${s.num_layers} layers · ${s.hidden_size} per direction`, highlight: true },
      { name: 'Dense', param: `${s.hidden_size * 2} → 32 → 1` },
      output,
    ]
    : [
      input,
      { name: 'LSTM', param: `${s.num_layers} layers · ${s.hidden_size} hidden`, highlight: true },
      { name: 'Dense', param: `${s.hidden_size} → 1` },
      output,
    ];
  if (health.normalization === 'condition') {
    blocks.unshift({ name: 'Normalize', param: `per operating condition (${health.features.length} raw columns)` });
  }
  if (ens) {
    blocks.push(
      { name: `Average × ${ens.networks}`, param: 'networks, different seeds', highlight: !(ens.gradient_boosting_weight > 0) },
      ...(ens.gradient_boosting_weight > 0
        ? [{ name: 'Blend', param: `${ens.network_weight} × networks + ${ens.gradient_boosting_weight} × boosting`, highlight: true }]
        : []),
      { name: 'Output', param: `RUL + ${Math.round(ens.range_level * 100)}% range` },
    );
  }
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">Deployed Architecture</h3>
          <div className="card-sub">
            {health.n_parameters.toLocaleString('en-US')} parameters · trained on {health.training_datasets.join(' + ')} ·{' '}
            {ens
              ? `${ens.networks} networks (seeds ${ens.seeds?.join(', ') ?? '—'})${ens.gradient_boosting_weight > 0 ? ' + gradient boosting on window summaries' : ', averaged'}`
              : `checkpoint epoch ${health.checkpoint.epoch ?? '—'}, seed ${health.checkpoint.seed ?? '—'}`}
          </div>
        </div>
      </div>
      <div className="card-body">
        <div className="arch">
          {blocks.map((b, i) => (
            <Fragment key={b.name}>
              <div className={`arch-block ${b.highlight ? 'highlight' : ''}`}>
                <div className="arch-name">{b.name}</div>
                <div className="arch-param">{b.param}</div>
              </div>
              {i < blocks.length - 1 && <div className="arch-arrow">→</div>}
            </Fragment>
          ))}
        </div>
        <div className="note">
          <span className="mono" style={{ color: '#93C5FD' }}>Loss:</span> NASA score (late predictions penalized exponentially more than early ones) ·{' '}
          <span className="mono" style={{ color: '#93C5FD' }}>Labels:</span> RUL capped at 125 ·{' '}
          <span className="mono" style={{ color: '#93C5FD' }}>Split:</span> by engine, within each dataset: 80% training,
          10% validation, 10% calibration
          {ens && <>
            {' · '}<span className="mono" style={{ color: '#93C5FD' }}>Range:</span> per band of predicted RUL and level of
            model disagreement, the 10th–90th percentile of calibration errors against the true (uncapped) remaining life;
            open-ended at 100+ cycles
          </>}
        </div>
      </div>
    </div>
  );
}

export default function Reports({ dataset: selected }) {
  const metrics = useApi(withDataset('/metrics', selected));
  const health = useApi('/health');
  if (metrics.loading) return <Loading label="Loading evaluation…" />;
  if (metrics.error) return <ApiError message={metrics.error} />;

  const { official: m, capped, rul_cap: cap, dataset, range } = metrics.data;
  const ens = health.data?.ensemble;
  const points = metrics.data.scatter.map((p) => ({ id: p.unit, x: p.true_rul, y: p.predicted_rul }));

  return (
    <div data-screen-label="03 Model Performance">
      <div className="page-head">
        <div>
          <div className="eyebrow">Model Evaluation</div>
          <h1 className="page-title">NASA CMAPSS Benchmark</h1>
          <div className="page-sub">Deployed model on the {dataset} holdout test set: {m.n} engines, one prediction each at its last recorded cycle</div>
        </div>
      </div>

      <div className={`grid ${range ? 'grid-4' : 'grid-3'}`} style={{ marginBottom: 16 }}>
        <MetricCard label="NASA Score" value={m.nasa.toFixed(0)} foot="sum over engines · lower is better" />
        <MetricCard label="RMSE" value={m.rmse.toFixed(2)} unit="cycles" foot={`${capped.rmse.toFixed(2)} with true RUL capped at ${cap} (common in papers)`} />
        <MetricCard label="MAE" value={m.mae.toFixed(2)} unit="cycles" foot={`bias ${fmtSigned(m.bias, 2)} · ${m.within_10_pct.toFixed(0)}% within ±10 cycles`} />
        {range && (
          <MetricCard label={`${Math.round(range.level * 100)}% Range Coverage`} value={`${Math.round(range.coverage * 100)}%`} unit="of engines"
            foot={`true RUL inside the range · ${range.open_ended_pct.toFixed(0)}% open-ended${range.mean_width_closed != null ? `, others ${range.mean_width_closed.toFixed(0)} cycles wide on average` : ''}`} />
        )}
      </div>

      {metrics.data.ensemble && ens && (
        <div style={{ marginBottom: 16 }}>
          <EnsembleTable report={metrics.data.ensemble} networks={ens.networks} />
        </div>
      )}

      {metrics.data.ensemble?.test_by_model_disagreement && (
        <div style={{ marginBottom: 16 }}>
          <RangeTable report={metrics.data.ensemble} level={Math.round((ens?.range_level ?? 0.8) * 100)} />
        </div>
      )}

      <div style={{ marginBottom: 16 }}>
        <BenchmarkTable rows={metrics.data.benchmark} selected={metrics.data.selected_config} ensemble={Boolean(ens)} />
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Predicted vs Actual RUL</h3>
              <div className="card-sub">{m.n} test engines · colored by absolute error</div>
            </div>
            <Legend items={[
              { label: 'error < 8', color: '#10B981' },
              { label: '8–16', color: '#F59E0B' },
              { label: '≥ 16', color: '#EF4444' },
            ]} />
          </div>
          <div className="card-body">
            <ScatterChart points={points} width={600} height={380} ariaLabel="Predicted versus true RUL for each test engine" />
          </div>
        </div>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Prediction Error Distribution</h3>
              <div className="card-sub">Engines per 5-cycle error band</div>
            </div>
            <Legend items={[{ label: 'Early', color: '#3B82F6' }, { label: 'Late', color: '#EF4444' }]} />
          </div>
          <div className="card-body">
            <ErrorHistogram data={metrics.data.error_histogram} width={600} height={380} ariaLabel="Histogram of prediction errors" />
            <div className="note">
              {m.late_pct.toFixed(0)}% of predictions are late (overestimate the remaining life); the largest error is{' '}
              {m.max_abs_error.toFixed(0)} cycles. Training with the NASA score pushes errors toward the early, safe side.
            </div>
          </div>
        </div>
      </div>

      {health.data && <Architecture health={health.data} />}
    </div>
  );
}
