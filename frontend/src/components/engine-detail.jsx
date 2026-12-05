/* Engine Detail Page */

function StatusBadgeLarge({ status, predRul }) {
  const map = {
    critical: { label: 'CRITICAL', icon: '⛔', msg: `${predRul} flights remaining — immediate action` },
    warning: { label: 'WARNING', icon: '⚠', msg: `${predRul} flights remaining — schedule maintenance` },
    healthy: { label: 'NOMINAL', icon: '✓', msg: `${predRul} flights remaining — operating normally` },
  };
  const m = map[status];
  return (
    <div className={`badge-large ${status}`}>
      <span style={{ fontSize: 16 }}>{m.icon}</span>
      <span>{m.label} — {m.msg}</span>
    </div>
  );
}

function DetailKpi({ icon, label, value, unit, foot, kind }) {
  return (
    <div className="card kpi" style={{ padding: '20px 22px' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <span style={{ fontSize: 14 }}>{icon}</span>
        <div className="kpi-label">{label}</div>
      </div>
      <div className={kind === 'crit' ? 'kpi-value' : kind === 'warn' ? 'kpi-value' : kind === 'ok' ? 'kpi-value' : 'kpi-value'}
        style={{
          color: kind === 'info' ? '#3B82F6' : kind === 'ok' ? '#10B981' : kind === 'warn' ? '#F59E0B' : kind === 'crit' ? '#EF4444' : '#E5ECF6',
          fontSize: 44, marginTop: 12
        }}>
        {value} <span style={{ fontSize: 16, color: 'var(--text-dim)', fontFamily: 'Inter, sans-serif', fontWeight: 400 }}>{unit}</span>
      </div>
      <div className="kpi-foot" style={{ marginTop: 12 }}>{foot}</div>
    </div>
  );
}

function MaintenanceRec({ status }) {
  const recs = {
    critical: {
      title: 'Immediate Action Required',
      msg: 'Schedule engine removal within 30 cycles. Coordinate with maintenance ops and route aircraft to nearest service base. Initiate replacement procurement now.',
      actions: ['Schedule removal', 'Notify ops'],
    },
    warning: {
      title: 'Schedule Maintenance',
      msg: 'Plan inspection within the next 2 months (≈ 60 flight cycles). Sensor 11 and Sensor 15 trends indicate HPC degradation consistent with end-of-life behavior. Early prediction provides safe lead time.',
      actions: ['Schedule inspection', 'View sensor trends'],
    },
    healthy: {
      title: 'Engine Nominal',
      msg: 'No immediate action required. Next recommended check in 60 cycles. All sensor readings within expected operating envelope.',
      actions: ['Add to next check cycle'],
    },
  };
  const r = recs[status];
  const icons = { critical: '⛔', warning: '⚠', healthy: '✓' };

  return (
    <div className={`alert-box ${status}`}>
      <div className="alert-icon" style={{ fontSize: 20 }}>{icons[status]}</div>
      <div style={{ flex: 1 }}>
        <div className="alert-title">{r.title}</div>
        <div className="alert-msg">{r.msg}</div>
        <div className="alert-actions">
          {r.actions.map((a, i) => (
            <button key={i} className={`btn ${i === 0 ? (status === 'critical' ? 'danger' : 'primary') : ''}`}>{a}</button>
          ))}
        </div>
      </div>
    </div>
  );
}

function EngineDetail({ engineId, onBack }) {
  const engine = window.AERO.ENGINES.find(e => e.id === engineId) || window.AERO.ENGINES[41];
  const status = engine.status;
  const errLabel = engine.error === 0 ? 'On target' : engine.error > 0 ? `+${engine.error} flights late` : `${engine.error} flights early`;
  const errKind = engine.error <= 0 ? 'ok' : engine.error <= 5 ? 'warn' : 'crit';
  const errNote = engine.error <= 0 ? 'Safe — early prediction' : engine.error <= 5 ? 'Acceptable margin' : 'Late prediction — risk';

  const traces = window.AERO.SENSOR_TRACES;
  const sensorSeries = [
    { label: traces.s11.label, color: traces.s11.color, data: traces.s11.data },
    { label: traces.s14.label, color: traces.s14.color, data: traces.s14.data },
    { label: traces.s15.label, color: traces.s15.color, data: traces.s15.data },
  ];

  return (
    <div data-screen-label="02 Engine Detail">
      <div className="page-head">
        <div>
          <div className="back-link" onClick={onBack}>← Back to Fleet Overview</div>
          <h1 className="page-title">Engine #{String(engine.id).padStart(3, '0')} — Detailed Analysis</h1>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 10 }}>
            <StatusBadgeLarge status={status} predRul={engine.predRul} />
            <span className="mono" style={{ fontSize: 12, color: 'var(--text-dim)' }}>last update · {engine.lastChecked}m ago</span>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button className="btn">⤓ Download Report</button>
          <button className="btn primary">Re-run Inference</button>
        </div>
      </div>

      {/* KPI row */}
      <div className="grid grid-3" style={{ marginBottom: 16 }}>
        <DetailKpi
          icon="🔮"
          label="AI Predicted RUL"
          value={engine.predRul} unit="flights"
          foot={<><span style={{color:'#93C5FD'}}>● CNN-BiLSTM</span><span style={{color:'var(--text-mute)'}}>confidence: 0.91</span></>}
          kind="info"
        />
        <DetailKpi
          icon="🎯"
          label="True RUL (ground truth)"
          value={engine.trueRul} unit="flights"
          foot={<><span style={{color:'#6EE7B7'}}>● NASA test set</span></>}
          kind="ok"
        />
        <DetailKpi
          icon="⚖️"
          label="Prediction Error"
          value={engine.error > 0 ? `+${engine.error}` : engine.error}
          unit={errLabel}
          foot={<><span style={{ color: errKind === 'ok' ? '#6EE7B7' : errKind === 'warn' ? '#FCD34D' : '#FCA5A5' }}>● {errNote}</span></>}
          kind={errKind}
        />
      </div>

      {/* Sensor degradation */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head">
          <div>
            <h3 className="card-title">Sensor Degradation Trend — Final 40 Cycles</h3>
            <div className="card-sub">Normalized readings from the 3 most informative sensors</div>
          </div>
          <div className="legend">
            {sensorSeries.map((s, i) => (
              <div key={i} className="legend-item">
                <span className="legend-swatch" style={{ background: s.color }} />
                {s.label}
              </div>
            ))}
            <div className="legend-item">
              <span className="legend-swatch" style={{ background: 'rgba(239,68,68,0.25)', border: '1px dashed rgba(239,68,68,0.5)' }} />
              Last 10 cycles
            </div>
          </div>
        </div>
        <div className="card-body">
          <LineChart
            series={sensorSeries}
            yMax={1} yMin={0}
            xLabel="Cycle (last 40)"
            yLabel="Normalized value"
            width={1240} height={320}
            shadeXRange={[30, 39]}
            showFill={false}
          />
        </div>
      </div>

      {/* Confidence + metadata side by side */}
      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Model Confidence & RUL Margin</h3>
              <div className="card-sub">Asymmetric safety: early predictions are safe</div>
            </div>
          </div>
          <div className="card-body">
            <ConfidenceGauge predicted={engine.predRul} trueVal={engine.trueRul} max={125} />
            <div style={{
              marginTop: 12, padding: '10px 14px', borderRadius: 8,
              background: 'rgba(16,185,129,0.06)', border: '1px solid rgba(16,185,129,0.2)',
              fontSize: 12.5, color: '#6EE7B7'
            }}>
              <strong>Asymmetric safety margin:</strong> model predicts {Math.abs(engine.error)} flights {engine.error > 0 ? 'late' : 'early'}.
              {engine.error <= 0 ? ' Maintenance triggered before failure window — safe.' : ' Within acceptable tolerance of NASA Score loss.'}
            </div>
          </div>
        </div>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Engine Metadata</h3>
              <div className="card-sub">Operational parameters and fault profile</div>
            </div>
          </div>
          <div className="card-body">
            <div className="meta-row">
              <div className="meta-card">
                <div className="meta-label">Dataset</div>
                <div className="meta-value">{engine.dataset}</div>
              </div>
              <div className="meta-card">
                <div className="meta-label">Operating Condition</div>
                <div className="meta-value">{engine.operatingCondition}</div>
              </div>
              <div className="meta-card">
                <div className="meta-label">Fault Mode</div>
                <div className="meta-value">{engine.faultMode}</div>
              </div>
              <div className="meta-card">
                <div className="meta-label">Total Cycles</div>
                <div className="meta-value">{engine.totalCycles}</div>
              </div>
            </div>
            <div style={{ marginTop: 16, padding: 14, borderRadius: 10, background: 'var(--panel-2)', border: '1px solid var(--line)' }}>
              <div className="meta-label" style={{ marginBottom: 8 }}>Inference Pipeline</div>
              <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-dim)', lineHeight: 1.8 }}>
                <div>→ ingest: 21 sensors × 30 cycles (window)</div>
                <div>→ normalize: min-max per sensor</div>
                <div>→ infer: CNN-BiLSTM (4.2M params)</div>
                <div>→ predict: <span style={{ color: '#93C5FD' }}>RUL = {engine.predRul} cycles</span></div>
                <div>→ latency: <span style={{ color: '#6EE7B7' }}>23ms</span></div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Maintenance recommendation */}
      <MaintenanceRec status={status} />
    </div>
  );
}

window.EngineDetail = EngineDetail;

export default EngineDetail;
