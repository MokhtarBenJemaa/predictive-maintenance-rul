/* Fleet Overview: real predictions for every engine of the holdout test set (GET /api/fleet) */
import { useMemo, useState } from 'react';
import { useApi, withDataset } from '../api.js';
import { downloadText, fmtRange, fmtSigned, toCsv } from '../utils.js';
import { DATASET_FACTS } from '../fields.js';
import { BarChart, ChartTooltip, Legend } from './charts.jsx';
import { ApiError, Loading, StatusBadge } from './common.jsx';

const STATUS_COLOR = { critical: '#EF4444', warning: '#F59E0B', healthy: '#10B981' };
const BUCKETS = [
  { label: '0–30', lo: 0, hi: 30, status: 'critical' },
  { label: '30–60', lo: 30, hi: 60, status: 'warning' },
  { label: '60–90', lo: 60, hi: 90, status: 'healthy' },
  { label: '90–120', lo: 90, hi: 120, status: 'healthy' },
  { label: '120+', lo: 120, hi: Infinity, status: 'healthy' },
];

function KpiCard({ label, value, foot, kind }) {
  return (
    <div className={`card kpi ${kind || ''}`}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      <div className="kpi-foot">{foot}</div>
    </div>
  );
}

function FleetMap({ engines, dataset, level, onEngineClick }) {
  const [tip, setTip] = useState(null);
  const show = (e, ev) => setTip({
    x: ev.clientX, y: ev.clientY, title: `Engine #${e.unit} · ${e.status}`,
    rows: [
      { label: 'Predicted RUL', value: `${e.predicted_rul} cycles` },
      ...(e.rul_low != null ? [{ label: `${level}% range`, value: `${fmtRange(e.rul_low, e.rul_high)} cycles` }] : []),
      { label: 'True RUL', value: `${e.true_rul} cycles` },
      { label: 'Error', value: fmtSigned(e.error, 1) },
      { label: 'Recorded cycles', value: e.n_cycles },
    ],
  });
  return (
    <div className="card gridded" style={{ position: 'relative' }}>
      <div className="card-head">
        <div>
          <h3 className="card-title">Fleet Health Overview</h3>
          <div className="card-sub mono">{dataset} holdout test set · {engines.length} engines · click an engine for details</div>
        </div>
        <Legend items={[
          { label: 'Healthy (≥ 60)', color: STATUS_COLOR.healthy },
          { label: 'Warning (30–60)', color: STATUS_COLOR.warning },
          { label: 'Critical (< 30)', color: STATUS_COLOR.critical },
        ]} />
      </div>
      <div className="card-body">
        <div className="fleet-grid">
          {engines.map((e) => (
            <div
              key={e.unit}
              className={`tile ${e.status}`}
              role="button"
              tabIndex={0}
              aria-label={`Engine ${e.unit}: ${e.status}, predicted ${e.predicted_rul} cycles`}
              onPointerMove={(ev) => show(e, ev)}
              onPointerLeave={() => setTip(null)}
              onClick={() => onEngineClick(e.unit)}
              onKeyDown={(ev) => { if (ev.key === 'Enter' || ev.key === ' ') onEngineClick(e.unit); }}
            >
              <div className="tile-num">{e.unit}</div>
            </div>
          ))}
        </div>
      </div>
      <ChartTooltip tip={tip} />
    </div>
  );
}

const COLUMNS = [
  { key: 'unit', label: 'Engine' },
  { key: 'status', label: 'Status' },
  { key: 'predicted_rul', label: 'Predicted RUL' },
  { key: 'true_rul', label: 'True RUL' },
  { key: 'error', label: 'Error (cycles)' },
  { key: 'n_cycles', label: 'Recorded cycles' },
];

function EngineTable({ engines, dataset, onRowClick }) {
  const [sort, setSort] = useState({ key: 'predicted_rul', dir: 'asc' });
  const [scope, setScope] = useState('alerts');
  const [page, setPage] = useState(0);
  const perPage = 8;

  const rows = useMemo(() => {
    const scoped = scope === 'alerts' ? engines.filter((e) => e.status !== 'healthy') : engines;
    return [...scoped].sort((a, b) => {
      if (a[sort.key] === b[sort.key]) return a.unit - b.unit;
      const cmp = a[sort.key] > b[sort.key] ? 1 : -1;
      return sort.dir === 'asc' ? cmp : -cmp;
    });
  }, [engines, sort, scope]);

  const hasRange = engines.some((e) => e.rul_low != null);
  const csvKeys = COLUMNS.flatMap((c) => (c.key === 'predicted_rul' && hasRange ? [c.key, 'rul_low', 'rul_high'] : [c.key]));
  const pages = Math.max(1, Math.ceil(rows.length / perPage));
  const current = Math.min(page, pages - 1);
  const visible = rows.slice(current * perPage, (current + 1) * perPage);
  const setKey = (key) => setSort((s) => (s.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: 'asc' }));
  const ind = (k) => (sort.key === k ? (sort.dir === 'asc' ? '↑' : '↓') : '↕');

  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">{scope === 'alerts' ? 'Engines Needing Attention' : 'All Engines'}</h3>
          <div className="card-sub">Predicted RUL below 60 cycles · sorted by urgency (click a header to sort)</div>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <div className="seg">
            <button className={scope === 'alerts' ? 'active' : ''} onClick={() => { setScope('alerts'); setPage(0); }}>Alerts</button>
            <button className={scope === 'all' ? 'active' : ''} onClick={() => { setScope('all'); setPage(0); }}>All</button>
          </div>
          <button className="btn" onClick={() => downloadText(`fleet_${dataset}.csv`, toCsv(rows, csvKeys))}>
            ⤓ Export CSV
          </button>
        </div>
      </div>
      <table className="table">
        <thead>
          <tr>
            {COLUMNS.map((c) => (
              <th key={c.key} onClick={() => setKey(c.key)}>{c.label} <span className="sort-ind">{ind(c.key)}</span></th>
            ))}
          </tr>
        </thead>
        <tbody>
          {visible.map((e) => (
            <tr key={e.unit} onClick={() => onRowClick(e.unit)}>
              <td className="cell-mono cell-id">#{String(e.unit).padStart(3, '0')}</td>
              <td><StatusBadge status={e.status} /></td>
              <td className="cell-mono">
                {e.predicted_rul} cycles
                {e.rul_low != null && <span style={{ color: '#8B96AD', marginLeft: 8 }}>({fmtRange(e.rul_low, e.rul_high)})</span>}
              </td>
              <td className="cell-mono" style={{ color: '#8B96AD' }}>{e.true_rul}</td>
              <td className={`cell-mono ${e.error > 0 ? 'cell-pos' : e.error < 0 ? 'cell-neg' : 'cell-zero'}`}>
                {fmtSigned(e.error, 1)} {e.error < 0 ? '(early)' : e.error > 0 ? '(late)' : ''}
              </td>
              <td className="cell-mono" style={{ color: '#8B96AD' }}>{e.n_cycles}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="pagination">
        <div>{rows.length ? `Showing ${current * perPage + 1}–${Math.min((current + 1) * perPage, rows.length)} of ${rows.length}` : 'No engines'}</div>
        <div className="pg-btns">
          <button className="pg-btn" disabled={current === 0} onClick={() => setPage(current - 1)}>‹ Prev</button>
          <span className="mono" style={{ padding: '0 8px', fontSize: 12 }}>{current + 1} / {pages}</span>
          <button className="pg-btn" disabled={current >= pages - 1} onClick={() => setPage(current + 1)}>Next ›</button>
        </div>
      </div>
    </div>
  );
}

function AccuracyCard({ metrics, onNavigate }) {
  if (!metrics) return null;
  const m = metrics.official;
  const range = metrics.range;
  const items = [
    { label: 'Typical error (MAE)', value: `± ${m.mae.toFixed(1)}`, unit: 'cycles' },
    { label: 'RMSE', value: m.rmse.toFixed(1), unit: 'cycles' },
    { label: 'Within ± 10 cycles', value: `${m.within_10_pct.toFixed(0)}%`, unit: 'of engines' },
    { label: 'Predicted too late', value: `${m.late_pct.toFixed(0)}%`, unit: 'of engines' },
  ];
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">How Far to Trust These Numbers</h3>
          <div className="card-sub">Model accuracy on these {m.n} engines, against the official answers</div>
        </div>
        <button className="btn" onClick={() => onNavigate('reports')}>Details →</button>
      </div>
      <div className="card-body">
        <div className="meta-row" style={{ gridTemplateColumns: '1fr 1fr' }}>
          {items.map((it) => (
            <div key={it.label} className="meta-card">
              <div className="meta-label">{it.label}</div>
              <div className="meta-value">{it.value} <span style={{ fontSize: 12, color: 'var(--text-dim)' }}>{it.unit}</span></div>
            </div>
          ))}
        </div>
        <div className="note">
          Mean bias {fmtSigned(m.bias, 1)} cycles ({m.bias < 0 ? 'leans early, the safe side' : 'leans late'}
          {metrics.capped && Math.abs(metrics.capped.bias - m.bias) >= 1
            ? `; ${fmtSigned(metrics.capped.bias, 1)} with true RUL capped at ${metrics.rul_cap}, since training labels stop there`
            : ''}).
          {range
            ? ` Each engine also gets a ${Math.round(range.level * 100)}% range, which contained the true RUL for ${Math.round(range.coverage * 100)}% of these engines: plan maintenance from its low end.`
            : ' Leave at least the typical error as margin when planning maintenance.'}
        </div>
      </div>
    </div>
  );
}

export default function Dashboard({ dataset: selected, onEngineClick, onNavigate }) {
  const fleet = useApi(withDataset('/fleet', selected));
  const metrics = useApi(withDataset('/metrics', selected));
  if (fleet.loading) return <Loading label="Loading fleet predictions…" />;
  if (fleet.error) return <ApiError message={fleet.error} />;

  const { engines, counts, dataset } = fleet.data;
  const facts = DATASET_FACTS[dataset];
  const distribution = BUCKETS.map((b) => ({
    label: b.label,
    status: b.status,
    count: engines.filter((e) => e.predicted_rul >= b.lo && e.predicted_rul < b.hi).length,
  }));

  return (
    <div data-screen-label="01 Fleet Overview">
      <div className="page-head">
        <div>
          <div className="eyebrow">Fleet Operations · {dataset}</div>
          <h1 className="page-title">Fleet Overview</h1>
          <div className="page-sub">Predicted remaining useful life (RUL) for every engine in the NASA CMAPSS holdout test set</div>
        </div>
      </div>

      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <KpiCard label="Engines Monitored" value={engines.length} kind="info"
          foot={<span>{dataset}{facts ? ` · ${facts.conditionsText}` : ''}</span>} />
        <KpiCard label="Critical (RUL < 30)" value={counts.critical} kind="crit"
          foot={<span style={{ color: '#FCA5A5' }}>⛔ Plan removal / overhaul</span>} />
        <KpiCard label="Warning (RUL 30–60)" value={counts.warning} kind="warn"
          foot={<span style={{ color: '#FCD34D' }}>⚠ Schedule maintenance</span>} />
        <KpiCard label="Healthy (RUL ≥ 60)" value={counts.healthy} kind="ok"
          foot={<span style={{ color: '#6EE7B7' }}>✓ Keep monitoring</span>} />
      </div>

      <div style={{ marginBottom: 16 }}>
        <FleetMap engines={engines} dataset={dataset} level={Math.round((metrics.data?.range?.level ?? 0.8) * 100)} onEngineClick={onEngineClick} />
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Predicted RUL Across the Fleet</h3>
              <div className="card-sub">Engines per band of predicted remaining cycles</div>
            </div>
          </div>
          <div className="card-body">
            <BarChart data={distribution} colorFn={(d) => STATUS_COLOR[d.status]} unit="Engines"
              xLabel="Predicted RUL (cycles)" yLabel="Engines" ariaLabel="Number of engines per predicted RUL band" />
          </div>
        </div>
        {metrics.error ? <ApiError message={metrics.error} /> : <AccuracyCard metrics={metrics.data} onNavigate={onNavigate} />}
      </div>

      <EngineTable engines={engines} dataset={dataset} onRowClick={onEngineClick} />
    </div>
  );
}
