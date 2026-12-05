/* Model Performance / Reports Page */

function MetricCard({ label, value, unit, foot, better }) {
  return (
    <div className="card kpi info" style={{ padding: '20px 22px' }}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={{ fontSize: 44, marginTop: 12 }}>
        {value} <span style={{ fontSize: 14, color: 'var(--text-dim)', fontFamily: 'Inter, sans-serif', fontWeight: 400 }}>{unit}</span>
      </div>
      <div className="kpi-foot" style={{ marginTop: 12 }}>
        <span style={{ color: '#6EE7B7' }}>● {better}</span>
        <span style={{ color: 'var(--text-mute)' }}>{foot}</span>
      </div>
    </div>
  );
}

function BenchmarkTable({ rows }) {
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">Benchmark Comparison</h3>
          <div className="card-sub">CNN-BiLSTM vs published baselines on NASA CMAPSS FD001 test set</div>
        </div>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th style={{ width: '40%' }}>Model</th>
            <th>RMSE</th>
            <th>MAE</th>
            <th>NASA Score</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} style={r.ours ? { background: 'rgba(59,130,246,0.06)' } : {}}>
              <td>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontWeight: r.ours ? 600 : 400 }}>{r.model}</span>
                  {r.ours && <span className="badge healthy">Ours</span>}
                </div>
              </td>
              <td className="cell-mono">{r.rmse}</td>
              <td className="cell-mono">{r.mae}</td>
              <td className="cell-mono">{r.score}</td>
              <td>
                {r.ours ? (
                  <span className="mono" style={{ fontSize: 11, color: '#6EE7B7' }}>best</span>
                ) : (
                  <span className="mono" style={{ fontSize: 11, color: 'var(--text-mute)' }}>
                    +{((r.score / rows[0].score - 1) * 100).toFixed(0)}% worse
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Arch() {
  const blocks = [
    { name: 'Raw Sensors', param: '21 × 30 window' },
    { name: 'Conv1D', param: '32 filters · k=5' },
    { name: 'MaxPool', param: 'pool=2' },
    { name: 'Conv1D', param: '64 filters · k=3' },
    { name: 'BiLSTM', param: '128 hidden', highlight: true },
    { name: 'Dense', param: '32 → 1' },
    { name: 'RUL', param: 'flights' },
  ];
  return (
    <div className="card">
      <div className="card-head">
        <div>
          <h3 className="card-title">Architecture — CNN-BiLSTM</h3>
          <div className="card-sub">End-to-end inference pipeline · 4.2M params · trained with asymmetric NASA Score loss</div>
        </div>
        <span className="status-pill"><span className="status-dot" /> deployed v2.4.1</span>
      </div>
      <div className="card-body">
        <div className="arch">
          {blocks.map((b, i) => (
            <React.Fragment key={i}>
              <div className={`arch-block ${b.highlight ? 'highlight' : ''}`}>
                <div className="arch-name">{b.name}</div>
                <div className="arch-param">{b.param}</div>
              </div>
              {i < blocks.length - 1 && <div className="arch-arrow">→</div>}
            </React.Fragment>
          ))}
        </div>
        <div style={{
          marginTop: 8, padding: '12px 16px', borderRadius: 10,
          background: 'var(--panel-2)', border: '1px solid var(--line)',
          display: 'flex', gap: 24, fontSize: 12, color: 'var(--text-dim)'
        }}>
          <div><span className="mono" style={{ color: '#93C5FD' }}>Loss fn:</span> Asymmetric NASA Score (late predictions penalized exponentially)</div>
          <div><span className="mono" style={{ color: '#93C5FD' }}>Window:</span> 30 cycles</div>
          <div><span className="mono" style={{ color: '#93C5FD' }}>Inference:</span> 23ms @ batch=1 on T4 GPU</div>
        </div>
      </div>
    </div>
  );
}

function Reports() {
  const M = window.AERO.METRICS;
  return (
    <div data-screen-label="03 Model Performance">
      <div className="page-head">
        <div>
          <div className="eyebrow">Model Evaluation</div>
          <h1 className="page-title">NASA CMAPSS Benchmark</h1>
          <div className="page-sub">CNN-BiLSTM model performance on the FD001 test set — 100 engines</div>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button className="btn">⤓ Download PDF</button>
          <button className="btn primary">Share Report</button>
        </div>
      </div>

      <div className="grid grid-3" style={{ marginBottom: 16 }}>
        <MetricCard
          label="NASA Score"
          value={M.nasaScore}
          unit=""
          better="Best in class"
          foot="lower is better"
        />
        <MetricCard
          label="RMSE"
          value={M.rmse}
          unit="flights"
          better="−11% vs LSTM baseline"
          foot="root mean sq error"
        />
        <MetricCard
          label="MAE"
          value={M.mae}
          unit="flights"
          better="−14% vs LSTM baseline"
          foot="mean absolute error"
        />
      </div>

      <div style={{ marginBottom: 16 }}>
        <BenchmarkTable rows={window.AERO.BENCHMARK} />
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Predicted vs Actual RUL</h3>
              <div className="card-sub">100 test engines · colored by error magnitude</div>
            </div>
            <div className="legend">
              <div className="legend-item"><span className="legend-swatch" style={{ background: '#10B981' }} /> err &lt; 8</div>
              <div className="legend-item"><span className="legend-swatch" style={{ background: '#F59E0B' }} /> err &lt; 16</div>
              <div className="legend-item"><span className="legend-swatch" style={{ background: '#EF4444' }} /> err ≥ 16</div>
            </div>
          </div>
          <div className="card-body">
            <ScatterChart points={window.AERO.SCATTER} width={600} height={380} max={130} />
          </div>
        </div>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Prediction Error Distribution</h3>
              <div className="card-sub">Negative = early/safe · Positive = late/dangerous</div>
            </div>
            <div className="legend">
              <div className="legend-item"><span className="legend-swatch" style={{ background: '#3B82F6' }} /> Safe early</div>
              <div className="legend-item"><span className="legend-swatch" style={{ background: '#EF4444' }} /> Late</div>
            </div>
          </div>
          <div className="card-body">
            <ErrorHistogram data={window.AERO.ERROR_HIST} width={600} height={380} />
            <div style={{
              marginTop: 4, padding: '10px 14px', borderRadius: 8,
              background: 'rgba(59,130,246,0.06)', border: '1px solid rgba(59,130,246,0.2)',
              fontSize: 12.5, color: '#93C5FD'
            }}>
              <strong>Asymmetric loss bias:</strong> 68% of predictions skew early — exactly the safe direction.
              Late predictions (right of zero) get exponentially penalized during training.
            </div>
          </div>
        </div>
      </div>

      <Arch />
    </div>
  );
}

window.Reports = Reports;

export default Reports;
