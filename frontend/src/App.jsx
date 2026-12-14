/* App shell: header, two pages, hash routing */
import { useEffect, useState } from 'react';
import { DATASETS } from './fields.js';
import AccuracyPage from './components/accuracy.jsx';
import PredictPage from './components/predict.jsx';

const PAGES = [
  { id: 'predict', label: 'Predict' },
  { id: 'accuracy', label: 'Accuracy' },
];

const REPO_URL = 'https://github.com/MokhtarBenJemaa/predictive-maintenance-rul';

/**
 * Routes live in the URL hash so pages can be linked and the back button works:
 * #/ (predict), #/accuracy?ds=FD002, #/accuracy/65?ds=FD002 (one engine opened).
 * Links of the earlier four-page layout (#/dashboard, #/reports, #/engine/31) open the accuracy page.
 */
function readHash(hash = window.location.hash) {
  const [path, query = ''] = hash.replace(/^#\/?/, '').split('?');
  const [page, id] = path.split('/');
  const ds = new URLSearchParams(query).get('ds')?.toUpperCase();
  const legacy = ['dashboard', 'reports', 'engine'].includes(page);
  return {
    page: page === 'accuracy' || legacy ? 'accuracy' : 'predict',
    engine: (page === 'accuracy' || page === 'engine') && Number(id) > 0 ? Number(id) : null,
    dataset: DATASETS.includes(ds) ? ds : 'FD001',
  };
}

function hashFor(page, engine, dataset) {
  if (page === 'predict') return '#/';
  const path = engine ? `#/accuracy/${engine}` : '#/accuracy';
  return dataset === 'FD001' ? path : `${path}?ds=${dataset}`;
}

export default function App() {
  const [route, setRoute] = useState(() => readHash());

  useEffect(() => {
    const onChange = () => setRoute(readHash());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);

  // scroll: false keeps the reader where they are (choosing an engine or a test set on the accuracy page)
  const go = (page, { engine = null, dataset = route.dataset, scroll = true } = {}) => {
    window.location.hash = hashFor(page, engine, dataset);
    if (scroll) window.scrollTo({ top: 0 });
  };

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <a className="wordmark" href="#/" onClick={(e) => { e.preventDefault(); go('predict'); }}>Engine RUL Monitor</a>
          <nav className="site-nav" aria-label="Pages">
            {PAGES.map((p) => (
              <a key={p.id} href={hashFor(p.id, null, route.dataset)} aria-current={route.page === p.id ? 'page' : undefined}
                onClick={(e) => { e.preventDefault(); go(p.id); }}>
                {p.label}
              </a>
            ))}
          </nav>
          <a className="source" href={REPO_URL} target="_blank" rel="noreferrer">Source code</a>
        </div>
      </header>

      <main className="page">
        {route.page === 'predict' && <PredictPage onNavigate={go} />}
        {route.page === 'accuracy' && <AccuracyPage dataset={route.dataset} engine={route.engine} onNavigate={go} />}
      </main>

      <footer className="site-footer">
        <div className="page">
          Remaining-useful-life estimates for turbofan engines, trained on the NASA C-MAPSS simulation data.
          A portfolio project, not a certified maintenance tool.
        </div>
      </footer>
    </>
  );
}
