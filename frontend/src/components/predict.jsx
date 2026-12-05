/* Manual Telemetry Input — Predict Page */

// === Field definitions ===
const SETTING_FIELDS = [
  { id: 'setting_1', label: 'Throttle Resolver Angle', unit: 'TRA', range: '0.0 – 42.0', nominal: '40.0', active: true },
  { id: 'setting_2', label: 'Flight Altitude', unit: '×1e4 ft', range: '0.00 – 0.84', nominal: '0.84', active: true },
  { id: 'setting_3', label: 'Mach Number', unit: 'M', range: '0.0 – 100.0', nominal: '—', active: false },
];

const TEMP_PRESSURE_SENSORS = [
  { id: 'sensor_1', label: 'Total temp — fan inlet (T2)', unit: '°R', nominal: '518.67', active: false },
  { id: 'sensor_2', label: 'Total temp — LPC outlet (T24)', unit: '°R', nominal: '642.78', active: true },
  { id: 'sensor_3', label: 'Total temp — HPC outlet (T30)', unit: '°R', nominal: '1589.21', active: true },
  { id: 'sensor_4', label: 'Total temp — LPT outlet (T50)', unit: '°R', nominal: '1405.94', active: true },
  { id: 'sensor_5', label: 'Pressure — fan inlet (P2)', unit: 'psia', nominal: '14.62', active: false },
  { id: 'sensor_6', label: 'Total pressure — bypass duct (P15)', unit: 'psia', nominal: '21.61', active: true },
  { id: 'sensor_7', label: 'Total pressure — HPC outlet (P30)', unit: 'psia', nominal: '553.31', active: true },
  { id: 'sensor_8', label: 'Physical fan speed (Nf)', unit: 'rpm', nominal: '2388.07', active: true },
  { id: 'sensor_9', label: 'Physical core speed (Nc)', unit: 'rpm', nominal: '9054.21', active: true },
  { id: 'sensor_10', label: 'Engine pressure ratio (EPR)', unit: '—', nominal: '1.30', active: false },
  { id: 'sensor_11', label: 'Static pressure — HPC outlet (Ps30)', unit: 'psia', nominal: '47.45', active: true },
];

const FLOW_BLEED_SENSORS = [
  { id: 'sensor_12', label: 'Fuel flow / Ps30 ratio (phi)', unit: 'pps/psia', nominal: '521.72', active: true },
  { id: 'sensor_13', label: 'Corrected fan speed (NRf)', unit: 'rpm', nominal: '2388.06', active: true },
  { id: 'sensor_14', label: 'Corrected core speed (NRc)', unit: 'rpm', nominal: '8138.93', active: true },
  { id: 'sensor_15', label: 'Bypass ratio (BPR)', unit: '—', nominal: '8.42', active: true },
  { id: 'sensor_16', label: 'Burner fuel-air ratio (farB)', unit: '—', nominal: '0.03', active: false },
  { id: 'sensor_17', label: 'Bleed enthalpy (htBleed)', unit: '—', nominal: '392', active: true },
  { id: 'sensor_18', label: 'Demanded fan speed (Nf_dmd)', unit: 'rpm', nominal: '2388', active: false },
  { id: 'sensor_19', label: 'Demanded corrected fan speed', unit: 'rpm', nominal: '100.00', active: false },
  { id: 'sensor_20', label: 'HPT coolant bleed (W31)', unit: 'lbm/s', nominal: '39.07', active: true },
  { id: 'sensor_21', label: 'LPT coolant bleed (W32)', unit: 'lbm/s', nominal: '23.42', active: true },
];

// Realistic example readings for "Engine #42 last cycle" (warning state)
const EXAMPLE_VALUES = {
  setting_1: '41.8', setting_2: '0.84', setting_3: '',
  sensor_1: '', sensor_2: '643.41', sensor_3: '1595.74', sensor_4: '1418.32',
  sensor_5: '', sensor_6: '21.61', sensor_7: '551.18', sensor_8: '2388.15',
  sensor_9: '9061.83', sensor_10: '', sensor_11: '48.20',
  sensor_12: '519.85', sensor_13: '2388.10', sensor_14: '8147.62',
  sensor_15: '8.47', sensor_16: '', sensor_17: '395', sensor_18: '',
  sensor_19: '', sensor_20: '38.74', sensor_21: '23.21',
};

// === Field component ===
function TelemetryField({ field, value, onChange }) {
  const [tip, setTip] = React.useState(false);

  return (
    <div className={`tf ${field.active ? 'tf-active' : 'tf-inactive'}`}
      onMouseEnter={() => !field.active && setTip(true)}
      onMouseLeave={() => setTip(false)}>
      <div className="tf-label">
        <span className="mono tf-id">{field.id}</span>
        <span className="tf-desc">{field.label}</span>
        {!field.active && (
          <span className="tf-lock" title="Inactive — excluded from AI model">
            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>
            </svg>
          </span>
        )}
      </div>
      <div className="tf-input-wrap">
        <input
          className="tf-input mono"
          type="text"
          value={value || ''}
          onChange={(e) => onChange(field.id, e.target.value)}
          placeholder={field.active ? field.nominal : '— flatlined —'}
          disabled={!field.active}
        />
        <span className="tf-unit mono">{field.unit}</span>
      </div>
      {tip && !field.active && (
        <div className="tf-tooltip">
          This sensor is flatlined across all engines and is excluded from the AI model.
        </div>
      )}
    </div>
  );
}

function Section({ title, hint, badge, fields, values, onChange, defaultOpen = true }) {
  const [open, setOpen] = React.useState(defaultOpen);
  const activeCount = fields.filter(f => f.active).length;

  return (
    <div className="t-section">
      <div className="t-section-head" onClick={() => setOpen(!open)}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="t-section-toggle">{open ? '▾' : '▸'}</span>
          <span className="t-section-title mono">{title}</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="t-section-meta mono">{activeCount}/{fields.length} active</span>
          {badge}
        </div>
      </div>
      {hint && open && <div className="t-section-hint mono">{hint}</div>}
      {open && (
        <div className="t-section-body">
          {fields.map(f => (
            <TelemetryField key={f.id} field={f} value={values[f.id]} onChange={onChange} />
          ))}
        </div>
      )}
    </div>
  );
}

// === Output panel ===
function PlaceholderOutput() {
  return (
    <div className="output-placeholder">
      <div className="op-glyph">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
          <path d="M3 12h4l3-9 4 18 3-9h4"/>
        </svg>
      </div>
      <div className="op-title mono">// AWAITING TELEMETRY INPUT</div>
      <div className="op-sub">Enter sensor values and click <span className="mono" style={{ color: '#93C5FD' }}>Run AI Prediction</span> to receive a remaining-useful-life estimate.</div>
      <div className="op-checklist mono">
        <div>→ 14 active sensors required</div>
        <div>→ 3 operational settings</div>
        <div>→ inference latency ≈ 23ms</div>
      </div>
    </div>
  );
}

function PredictionOutput({ result, onReset }) {
  const { status, predRul, confidence, errorEst, sensorContrib } = result;
  const statusMeta = {
    healthy: { icon: '✓', label: 'NOMINAL', color: '#10B981', soft: 'rgba(16,185,129,0.10)', border: 'rgba(16,185,129,0.3)', tone: '#6EE7B7' },
    warning: { icon: '⚠', label: 'WARNING', color: '#F59E0B', soft: 'rgba(245,158,11,0.10)', border: 'rgba(245,158,11,0.3)', tone: '#FCD34D' },
    critical: { icon: '⛔', label: 'CRITICAL', color: '#EF4444', soft: 'rgba(239,68,68,0.10)', border: 'rgba(239,68,68,0.3)', tone: '#FCA5A5' },
  }[status];

  return (
    <div className="output-result">
      {/* status banner */}
      <div className="op-banner" style={{ background: statusMeta.soft, borderColor: statusMeta.border, color: statusMeta.tone }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ fontSize: 16 }}>{statusMeta.icon}</span>
          <span style={{ fontWeight: 600, letterSpacing: '0.04em' }}>{statusMeta.label}</span>
        </div>
        <span className="mono" style={{ fontSize: 11, opacity: 0.8 }}>inference · 23ms · v2.4.1</span>
      </div>

      {/* big RUL */}
      <div className="op-rul">
        <div className="kpi-label">Predicted Remaining Useful Life</div>
        <div className="op-rul-value mono" style={{ color: statusMeta.color }}>
          {predRul}
          <span className="op-rul-unit">flights</span>
        </div>
        <div className="op-rul-foot">
          ≈ {Math.round(predRul * 1.7)} hrs of operation · model confidence <span className="mono" style={{ color: '#93C5FD' }}>{(confidence * 100).toFixed(0)}%</span>
        </div>
      </div>

      {/* mini gauge */}
      <div style={{ padding: '8px 4px 4px' }}>
        <ConfidenceGauge predicted={predRul} trueVal={Math.max(0, predRul - errorEst)} max={125} />
      </div>

      {/* sensor contributions */}
      <div className="op-section">
        <div className="op-section-title mono">// TOP SENSOR CONTRIBUTORS (SHAP)</div>
        <div className="op-bars">
          {sensorContrib.map((c, i) => (
            <div key={i} className="op-bar-row">
              <div className="op-bar-label mono">{c.id}</div>
              <div className="op-bar-track">
                <div className="op-bar-fill" style={{
                  width: `${Math.abs(c.weight) * 100}%`,
                  background: c.weight > 0 ? 'rgba(16,185,129,0.55)' : 'rgba(239,68,68,0.55)',
                  borderColor: c.weight > 0 ? '#10B981' : '#EF4444',
                }} />
              </div>
              <div className="op-bar-val mono" style={{ color: c.weight > 0 ? '#6EE7B7' : '#FCA5A5' }}>
                {c.weight > 0 ? '+' : ''}{(c.weight * 100).toFixed(0)}%
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* recommendation */}
      <div className="op-section" style={{ paddingTop: 6 }}>
        <div className="op-section-title mono">// MAINTENANCE RECOMMENDATION</div>
        <div className="op-reco" style={{ borderColor: statusMeta.border, background: statusMeta.soft, color: statusMeta.tone }}>
          {status === 'critical' && 'Immediate engine removal. Schedule replacement within 30 cycles.'}
          {status === 'warning' && 'Schedule inspection within next 60 cycles. Sensor 11 (Ps30) and Sensor 4 (T50) show end-of-life signatures consistent with HPC degradation.'}
          {status === 'healthy' && 'No action required. Engine operating within expected envelope. Next routine check in 60 cycles.'}
        </div>
      </div>

      <div style={{ display: 'flex', gap: 8, padding: '4px 20px 20px' }}>
        <button className="btn" onClick={onReset}>↺ Reset</button>
        <button className="btn primary" style={{ flex: 1 }}>Save Prediction</button>
      </div>
    </div>
  );
}

// === Main page ===
function PredictPage() {
  const [values, setValues] = React.useState({});
  const [result, setResult] = React.useState(null);
  const [busy, setBusy] = React.useState(false);

  const onChange = (id, v) => setValues(prev => ({ ...prev, [id]: v }));

  const loadExample = () => {
    setValues({ ...EXAMPLE_VALUES });
    setResult(null);
  };

  const clearAll = () => {
    setValues({});
    setResult(null);
  };

  const allFields = [...SETTING_FIELDS, ...TEMP_PRESSURE_SENSORS, ...FLOW_BLEED_SENSORS];
  const activeFields = allFields.filter(f => f.active);
  const filledActive = activeFields.filter(f => values[f.id] && values[f.id].length > 0).length;
  const totalActive = activeFields.length;
  const canSubmit = filledActive === totalActive && !busy;
  const progress = filledActive / totalActive;

  const runPrediction = () => {
    if (!canSubmit) return;
    setBusy(true);
    setResult(null);
    // Simulated inference: pseudo-randomly map filled values to a RUL
    setTimeout(() => {
      // Deterministic-ish from values
      const seed = Object.values(values).reduce((acc, v) => acc + (parseFloat(v) || 0), 0);
      // If example loaded → warning case, else vary
      const isExample = values.sensor_3 === EXAMPLE_VALUES.sensor_3;
      let predRul;
      if (isExample) predRul = 43;
      else predRul = Math.max(5, Math.round(60 + Math.sin(seed) * 35 + (seed % 17) - 8));
      const status = predRul < 30 ? 'critical' : predRul < 60 ? 'warning' : 'healthy';
      const confidence = 0.78 + (Math.cos(seed) + 1) * 0.08;
      const errorEst = -3 + Math.round(Math.sin(seed * 1.3) * 4);
      setResult({
        predRul,
        status,
        confidence,
        errorEst,
        sensorContrib: [
          { id: 'sensor_11', weight: -0.42 },
          { id: 'sensor_4',  weight: -0.31 },
          { id: 'sensor_15', weight: -0.24 },
          { id: 'sensor_14', weight: +0.18 },
          { id: 'sensor_9',  weight: -0.12 },
        ],
      });
      setBusy(false);
    }, 950);
  };

  return (
    <div data-screen-label="05 Predict">
      <div className="page-head">
        <div>
          <div className="eyebrow">Live Telemetry</div>
          <h1 className="page-title">Single-Cycle Prediction</h1>
          <div className="page-sub">Manually enter one cycle of raw sensor readings and receive an instant RUL estimate</div>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button className="btn" onClick={clearAll}>Clear All</button>
          <button className="btn" onClick={loadExample}>↺ Load Example Engine #042</button>
        </div>
      </div>

      <div className="predict-grid">
        {/* LEFT — Form */}
        <div className="card terminal-card">
          <div className="terminal-head">
            <div className="terminal-dots">
              <span style={{ background: '#EF4444' }} />
              <span style={{ background: '#F59E0B' }} />
              <span style={{ background: '#10B981' }} />
            </div>
            <span className="mono terminal-title">aircraft_telemetry_template.cmapss</span>
            <span className="mono terminal-meta">v1.0</span>
          </div>
          <div className="terminal-banner mono">
            <div><span style={{ color: '#6EE7B7' }}>{'//'}</span> AIRCRAFT_TELEMETRY_TEMPLATE v1.0</div>
            <div><span style={{ color: '#6EE7B7' }}>{'//'}</span> Fill all 21 sensor channels + operational settings</div>
            <div><span style={{ color: '#6EE7B7' }}>{'//'}</span> Greyed channels are inactive (flatlined — not used by AI)</div>
          </div>

          <div className="terminal-body">
            <Section
              title="SECTION_A · OPERATIONAL_SETTINGS"
              hint="// flight envelope parameters · 2/3 active"
              fields={SETTING_FIELDS}
              values={values}
              onChange={onChange}
            />
            <Section
              title="SECTION_B · TEMP_PRESSURE · sensors[1..11]"
              hint="// thermodynamic state across stages · 7/11 active"
              fields={TEMP_PRESSURE_SENSORS}
              values={values}
              onChange={onChange}
            />
            <Section
              title="SECTION_C · FLOW_SPEED_BLEED · sensors[12..21]"
              hint="// rotational & bleed channels · 7/10 active"
              fields={FLOW_BLEED_SENSORS}
              values={values}
              onChange={onChange}
            />
          </div>

          {/* footer with progress + submit */}
          <div className="terminal-foot">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-dim)' }}>
                INPUT_PROGRESS · {filledActive}/{totalActive} active channels
              </span>
              <span className="mono" style={{ fontSize: 11.5, color: progress === 1 ? '#6EE7B7' : '#FCD34D' }}>
                {(progress * 100).toFixed(0)}% complete
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{
                width: `${progress * 100}%`,
                background: progress === 1 ? '#10B981' : '#3B82F6',
              }} />
            </div>
            <button
              className={`btn primary submit-btn ${canSubmit ? '' : 'disabled'}`}
              disabled={!canSubmit}
              onClick={runPrediction}
            >
              {busy ? (
                <><span className="spinner" /> Running inference…</>
              ) : (
                <>⚡ Run AI Prediction</>
              )}
            </button>
          </div>
        </div>

        {/* RIGHT — Output */}
        <div className="card output-card gridded">
          <div className="card-head">
            <div>
              <h3 className="card-title">Live Prediction Output</h3>
              <div className="card-sub">CNN-BiLSTM · single-cycle inference</div>
            </div>
            {result && <span className={`badge ${result.status}`}>{result.status}</span>}
          </div>
          {busy && (
            <div className="output-busy">
              <div className="output-busy-orbit"><span /></div>
              <div className="mono" style={{ marginTop: 18, color: '#93C5FD', fontSize: 12.5 }}>
                STREAMING_INFERENCE
              </div>
              <div className="mono" style={{ marginTop: 6, color: 'var(--text-mute)', fontSize: 11 }}>
                normalize → conv1d → bilstm → dense → RUL
              </div>
            </div>
          )}
          {!busy && result && <PredictionOutput result={result} onReset={() => setResult(null)} />}
          {!busy && !result && <PlaceholderOutput />}
        </div>
      </div>
    </div>
  );
}

window.PredictPage = PredictPage;

export default PredictPage;
