/* App shell — navbar + routing */
import React from 'react';
import Dashboard from './components/dashboard.jsx';
import EngineDetail from './components/engine-detail.jsx';
import PredictPage from './components/predict.jsx';
import Reports from './components/reports.jsx';

function Navbar({ page, setPage }) {
  const links = [
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'engine', label: 'Engine Detail' },
    { id: 'predict', label: 'Predict' },
    { id: 'reports', label: 'Reports' },
    { id: 'settings', label: 'Settings' },
  ];
  return (
    <nav className="navbar">
      <div className="nav-inner">
        <div className="brand" onClick={() => setPage('dashboard')}>
          <div className="brand-logo">
            {/* Turbine icon */}
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="2.5" fill="white" stroke="none" />
              <path d="M12 12 L12 3 C 9 3, 7 5, 7 7 L12 12 Z" fill="white" stroke="none" opacity="0.95"/>
              <path d="M12 12 L21 12 C 21 9, 19 7, 17 7 L12 12 Z" fill="white" stroke="none" opacity="0.75"/>
              <path d="M12 12 L12 21 C 15 21, 17 19, 17 17 L12 12 Z" fill="white" stroke="none" opacity="0.55"/>
              <path d="M12 12 L3 12 C 3 15, 5 17, 7 17 L12 12 Z" fill="white" stroke="none" opacity="0.35"/>
            </svg>
          </div>
          <div>
            <span className="brand-name">AeroSense</span>
            <span className="brand-sub mono">/ Engine Health Monitor</span>
          </div>
        </div>

        <div className="nav-links">
          {links.map(l => (
            <div
              key={l.id}
              className={`nav-link ${page === l.id || (l.id === 'engine' && page === 'engine') ? 'active' : ''}`}
              onClick={() => setPage(l.id)}
            >
              {l.label}
            </div>
          ))}
        </div>

        <div className="nav-right">
          <span className="status-pill"><span className="status-dot" /> LIVE · FD001</span>
          <div className="icon-btn" title="Notifications">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/>
              <path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>
            </svg>
            <span className="notif-dot" />
          </div>
          <div className="icon-btn" title="Search">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>
            </svg>
          </div>
          <div className="avatar">MK</div>
        </div>
      </div>
    </nav>
  );
}

function Settings() {
  return (
    <div data-screen-label="04 Settings">
      <div className="page-head">
        <div>
          <div className="eyebrow">Account</div>
          <h1 className="page-title">Settings</h1>
          <div className="page-sub">Inference cadence, alert thresholds, and integrations</div>
        </div>
      </div>
      <div className="grid grid-2">
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Alert Thresholds</h3>
              <div className="card-sub">Adjust RUL bands for fleet status classification</div>
            </div>
          </div>
          <div className="card-body">
            <div style={{ display: 'grid', gap: 14 }}>
              {[
                { label: 'Critical', desc: 'RUL below this value flags engine as critical', val: 30, color: '#EF4444' },
                { label: 'Warning', desc: 'RUL below this value flags engine as warning', val: 60, color: '#F59E0B' },
              ].map((t, i) => (
                <div key={i} style={{
                  padding: 14, borderRadius: 10,
                  background: 'var(--panel-2)', border: '1px solid var(--line)',
                  display: 'flex', justifyContent: 'space-between', alignItems: 'center'
                }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 500 }}>
                      <span style={{ width: 8, height: 8, borderRadius: '50%', background: t.color }} />
                      {t.label}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--text-dim)', marginTop: 4 }}>{t.desc}</div>
                  </div>
                  <div className="mono" style={{
                    padding: '6px 12px', borderRadius: 7, background: 'var(--bg-1)',
                    border: '1px solid var(--line)', fontSize: 14
                  }}>
                    &lt; {t.val} flights
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
        <div className="card">
          <div className="card-head">
            <div>
              <h3 className="card-title">Model & Inference</h3>
              <div className="card-sub">Deployment configuration</div>
            </div>
          </div>
          <div className="card-body">
            <div className="meta-row" style={{ gridTemplateColumns: '1fr 1fr' }}>
              <div className="meta-card">
                <div className="meta-label">Active Model</div>
                <div className="meta-value">CNN-BiLSTM v2.4.1</div>
              </div>
              <div className="meta-card">
                <div className="meta-label">Inference Cadence</div>
                <div className="meta-value">every 5 min</div>
              </div>
              <div className="meta-card">
                <div className="meta-label">Window Size</div>
                <div className="meta-value">30 cycles</div>
              </div>
              <div className="meta-card">
                <div className="meta-label">GPU</div>
                <div className="meta-value">NVIDIA T4 ×2</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function App() {
  const [page, setPage] = React.useState('dashboard');
  const [selectedEngine, setSelectedEngine] = React.useState(42);

  const openEngine = (id) => {
    setSelectedEngine(id);
    setPage('engine');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const navigate = (newPage) => {
    setPage(newPage);
    window.scrollTo({ top: 0 });
  };

  return (
    <div className="app">
      <Navbar page={page} setPage={navigate} />
      <main className="main">
        {page === 'dashboard' && <Dashboard onEngineClick={openEngine} />}
        {page === 'engine' && <EngineDetail engineId={selectedEngine} onBack={() => navigate('dashboard')} />}
        {page === 'predict' && <PredictPage />}
        {page === 'reports' && <Reports />}
        {page === 'settings' && <Settings />}
      </main>
    </div>
  );
}

export default App;
