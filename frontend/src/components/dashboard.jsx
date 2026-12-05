/* Fleet Overview Dashboard */

function KpiCard({ label, value, foot, kind, sparkData }) {
  return (
    <div className={`card kpi ${kind || ''}`}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <div className="kpi-label">{label}</div>
          <div className="kpi-value">{value}</div>
        </div>
        {sparkData && (
          <div className="kpi-trend">
            <Sparkline data={sparkData} color={
              kind === 'crit' ? '#EF4444' :
              kind === 'warn' ? '#F59E0B' :
              kind === 'ok' ? '#10B981' : '#3B82F6'
            } width={56} height={28} />
          </div>
        )}
      </div>
      <div className="kpi-foot">{foot}</div>
    </div>
  );
}

function FleetMap({ engines, onEngineClick }) {
  const [tip, setTip] = React.useState(null);

  return (
    <div className="card gridded" style={{ position: 'relative' }}>
      <div className="card-head">
        <div>
          <h3 className="card-title">Fleet Health Overview</h3>
          <div className="card-sub mono">FD001 dataset · 100 engines · real-time RUL inference</div>
        </div>
        <div className="legend">
          <div className="legend-item"><span className="legend-swatch" style={{ background: '#10B981' }} /> Healthy</div>
          <div className="legend-item"><span className="legend-swatch" style={{ background: '#F59E0B' }} /> Warning</div>
          <div className="legend-item"><span className="legend-swatch" style={{ background: '#EF4444' }} /> Critical</div>
        </div>
      </div>
      <div className="card-body">
        <div className="fleet-grid">
          {engines.map((e) => (
            <div
              key={e.id}
              className={`tile ${e.status}`}
              onMouseEnter={(ev) => setTip({ engine: e, x: ev.clientX, y: ev.clientY })}
              onMouseMove={(ev) => setTip({ engine: e, x: ev.clientX, y: ev.clientY })}
              onMouseLeave={() => setTip(null)}
              onClick={() => onEngineClick(e.id)}
            >
              <div className="tile-num">{e.id}</div>
            </div>
          ))}
        </div>
      </div>
      {tip && (
        <div className="tooltip" style={{ left: tip.x, top: tip.y }}>
          <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 6 }}>
            Engine #{tip.engine.id} <span className={`badge ${tip.engine.status}`} style={{ marginLeft: 6 }}>{tip.engine.status}</span>
          </div>
          <div className="tooltip-row"><span className="tooltip-key">Predicted RUL</span><span className="tooltip-val">{tip.engine.predRul} flights</span></div>
          <div className="tooltip-row"><span className="tooltip-key">True RUL</span><span className="tooltip-val">{tip.engine.trueRul}</span></div>
          <div className="tooltip-row"><span className="tooltip-key">Cycles</span><span className="tooltip-val">{tip.engine.totalCycles}</span></div>
          <div className="tooltip-row"><span className="tooltip-key">Last update</span><span className="tooltip-val">{tip.engine.lastChecked}m ago</span></div>
        </div>
      )}
    </div>
  );
}

function AlertsTable({ alerts, onRowClick }) {
  const [sort, setSort] = React.useState({ key: 'predRul', dir: 'asc' });
  const [page, setPage] = React.useState(0);
  const perPage = 6;

  const sorted = React.useMemo(() => {
    const s = [...alerts].sort((a, b) => {
      const av = a[sort.key], bv = b[sort.key];
      if (av === bv) return 0;
      const cmp = av > bv ? 1 : -1;
      return sort.dir === 'asc' ? cmp : -cmp;
    });
    return s;
  }, [alerts, sort]);

  const pages = Math.ceil(sorted.length / perPage);
  const visible = sorted.slice(page * perPage, (page + 1) * perPage);

  const setKey = (key) => {
    setSort((s) => s.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: 'asc' });
  };

  const ind = (k) => sort.key === k ? (sort.dir === 'asc' ? '↑' : '↓') : '↕';

  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">Recent Alerts</h3>
          <div className="card-sub">Engines flagged in the last inference cycle</div>
        </div>
        <button className="btn">Export CSV</button>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th onClick={() => setKey('id')}>Engine ID <span className="sort-ind">{ind('id')}</span></th>
            <th onClick={() => setKey('status')}>Status <span className="sort-ind">{ind('status')}</span></th>
            <th onClick={() => setKey('predRul')}>Predicted RUL <span className="sort-ind">{ind('predRul')}</span></th>
            <th onClick={() => setKey('trueRul')}>True RUL <span className="sort-ind">{ind('trueRul')}</span></th>
            <th onClick={() => setKey('error')}>Error (flights) <span className="sort-ind">{ind('error')}</span></th>
            <th onClick={() => setKey('lastChecked')}>Last Checked <span className="sort-ind">{ind('lastChecked')}</span></th>
          </tr>
        </thead>
        <tbody>
          {visible.map((e) => (
            <tr key={e.id} onClick={() => onRowClick(e.id)}>
              <td className="cell-mono cell-id">#{String(e.id).padStart(3, '0')}</td>
              <td><span className={`badge ${e.status}`}>{e.status}</span></td>
              <td className="cell-mono">{e.predRul} flights</td>
              <td className="cell-mono" style={{ color: '#8B96AD' }}>{e.trueRul}</td>
              <td className={`cell-mono ${e.error > 0 ? 'cell-pos' : e.error < 0 ? 'cell-neg' : 'cell-zero'}`}>
                {e.error > 0 ? '+' : ''}{e.error} {e.error < 0 ? '(safe early)' : e.error > 0 ? '(late)' : ''}
              </td>
              <td className="cell-mono" style={{ color: '#8B96AD' }}>{e.lastChecked}m ago</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="pagination">
        <div>Showing {page * perPage + 1}–{Math.min((page + 1) * perPage, sorted.length)} of {sorted.length}</div>
        <div className="pg-btns">
          <button className="pg-btn" disabled={page === 0} onClick={() => setPage(p => p - 1)}>‹ Prev</button>
          {Array.from({ length: pages }, (_, i) => (
            <button key={i} className={`pg-btn ${i === page ? 'active' : ''}`} onClick={() => setPage(i)}>{i + 1}</button>
          ))}
          <button className="pg-btn" disabled={page >= pages - 1} onClick={() => setPage(p => p + 1)}>Next ›</button>
        </div>
      </div>
    </div>
  );
}

function Dashboard({ onEngineClick }) {
  const A = window.AERO;
  return (
    <div data-screen-label="01 Fleet Overview">
      <div className="page-head">
        <div>
          <div className="eyebrow">Fleet Operations · FD001</div>
          <h1 className="page-title">Fleet Overview</h1>
          <div className="page-sub">Real-time RUL inference across 100 monitored aircraft engines</div>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button className="btn">⤓ Export Report</button>
          <button className="btn primary">↻ Run Inference</button>
        </div>
      </div>

      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <KpiCard label="Engines Monitored" value="100" foot={<><span>FD001 · single op condition</span></>} kind="info"
          sparkData={[100,100,100,100,100,100]} />
        <KpiCard label="Critical (RUL < 30)" value={String(A.counts.critical)} foot={<><span style={{color:'#FCA5A5'}}>● Immediate action</span></>} kind="crit"
          sparkData={[4,5,5,6,7,A.counts.critical]} />
        <KpiCard label="Warning (RUL 30–60)" value={String(A.counts.warning)} foot={<><span style={{color:'#FCD34D'}}>● Schedule maintenance</span></>} kind="warn"
          sparkData={[15,15,16,17,17,A.counts.warning]} />
        <KpiCard label="Healthy (RUL > 60)" value={String(A.counts.healthy)} foot={<><span style={{color:'#6EE7B7'}}>● Nominal</span></>} kind="ok"
          sparkData={[81,80,79,78,76,A.counts.healthy]} />
      </div>

      <div style={{ marginBottom: 16 }}>
        <FleetMap engines={A.ENGINES} onEngineClick={onEngineClick} />
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">RUL Distribution Across Fleet</h3>
              <div className="card-sub">Predicted remaining cycles, bucketed</div>
            </div>
          </div>
          <div className="card-body">
            <BarChart
              data={A.RUL_DIST}
              colorFn={(d, i) => i < 1 ? '#EF4444' : i < 3 ? '#F59E0B' : '#10B981'}
              width={520} height={240}
            />
          </div>
        </div>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Average Fleet RUL — Last 30 Days</h3>
              <div className="card-sub">Aggregate health trend</div>
            </div>
            <span className="badge warning">↓ 4.2 flights</span>
          </div>
          <div className="card-body">
            <LineChart
              series={[{ data: A.FLEET_TREND.map(d => d.avg), color: '#3B82F6' }]}
              yMax={100}
              yMin={50}
              xLabel="Day"
              yLabel="Avg RUL"
              width={520}
              height={240}
            />
          </div>
        </div>
      </div>

      <AlertsTable alerts={A.ALERTS} onRowClick={onEngineClick} />
    </div>
  );
}

window.Dashboard = Dashboard;

export default Dashboard;
