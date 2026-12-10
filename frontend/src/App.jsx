/* App shell: navbar + page routing */
import { useEffect, useState } from 'react';
import { STATIC, useApi } from './api.js';
import { DATASETS } from './fields.js';
import Dashboard from './components/dashboard.jsx';
import EngineDetail from './components/engine-detail.jsx';
import PredictPage from './components/predict.jsx';
import Reports from './components/reports.jsx';

const LINKS = [
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'engine', label: 'Engine Detail' },
  { id: 'predict', label: 'Predict' },
  { id: 'reports', label: 'Reports' },
];

function Navbar({ page, setPage, dataset, setDataset }) {
  const health = useApi('/health');
  const online = Boolean(health.data);
  return (
    <nav className="navbar">
      <div className="nav-inner">
        <div className="brand" onClick={() => setPage('dashboard')}>
          <div className="brand-logo">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle cx="12" cy="12" r="2.5" fill="white" />
              <path d="M12 12 L12 3 C 9 3, 7 5, 7 7 L12 12 Z" fill="white" opacity="0.95" />
              <path d="M12 12 L21 12 C 21 9, 19 7, 17 7 L12 12 Z" fill="white" opacity="0.75" />
              <path d="M12 12 L12 21 C 15 21, 17 19, 17 17 L12 12 Z" fill="white" opacity="0.55" />
              <path d="M12 12 L3 12 C 3 15, 5 17, 7 17 L12 12 Z" fill="white" opacity="0.35" />
            </svg>
          </div>
          <div>
            <span className="brand-name">AeroSense</span>
            <span className="brand-sub mono">/ Engine Health Monitor</span>
          </div>
        </div>

        <div className="nav-links">
          {LINKS.map((l) => (
            <div key={l.id} className={`nav-link ${page === l.id ? 'active' : ''}`} role="button" tabIndex={0}
              onClick={() => setPage(l.id)} onKeyDown={(e) => { if (e.key === 'Enter') setPage(l.id); }}>
              {l.label}
            </div>
          ))}
        </div>

        <div className="nav-right">
          <div className="seg" role="group" aria-label="Test set">
            {DATASETS.map((ds) => (
              <button key={ds} className={ds === dataset ? 'active' : ''} aria-pressed={ds === dataset} onClick={() => setDataset(ds)}>
                {ds}
              </button>
            ))}
          </div>
          <span className={`status-pill ${online ? '' : 'offline'}`} title={health.error || ''}>
            <span className="status-dot" />
            {health.loading ? 'connecting…' : online ? (STATIC ? 'Static demo' : 'API online') : (STATIC ? 'Demo data missing' : 'API offline')}
          </span>
        </div>
      </div>
    </nav>
  );
}

/**
 * Routes live in the URL hash (#/reports, #/engine/31?ds=FD002) so pages can be linked and the back
 * button works. ds is the holdout test set shown (FD001 when absent).
 */
function readHash() {
  const [path, query = ''] = window.location.hash.replace(/^#\/?/, '').split('?');
  const [page, id] = path.split('/');
  const ds = new URLSearchParams(query).get('ds')?.toUpperCase();
  return {
    page: LINKS.some((l) => l.id === page) ? page : 'dashboard',
    engine: Number(id) > 0 ? Number(id) : 1,
    dataset: DATASETS.includes(ds) ? ds : 'FD001',
  };
}

function App() {
  const [route, setRoute] = useState(readHash);

  useEffect(() => {
    const onChange = () => setRoute(readHash());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);

  const go = (page, engine = route.engine, dataset = route.dataset) => {
    const path = page === 'engine' ? `/engine/${engine}` : `/${page}`;
    window.location.hash = dataset === 'FD001' ? path : `${path}?ds=${dataset}`;
    window.scrollTo({ top: 0 });
  };
  // engine numbers restart in every test set: switching sets opens its first engine
  const setDataset = (ds) => go(route.page, 1, ds);
  const ds = route.dataset;

  return (
    <div className="app">
      <Navbar page={route.page} setPage={go} dataset={ds} setDataset={setDataset} />
      <main className="main">
        {route.page === 'dashboard' && <Dashboard dataset={ds} onEngineClick={(id) => go('engine', id)} onNavigate={go} />}
        {route.page === 'engine' && (
          <EngineDetail dataset={ds} engineId={route.engine} onBack={() => go('dashboard')} onSelect={(id) => go('engine', id)} />
        )}
        {route.page === 'predict' && <PredictPage dataset={ds} />}
        {route.page === 'reports' && <Reports dataset={ds} />}
      </main>
    </div>
  );
}

export default App;
