/* Shared loading / error states */

export function Loading({ label = 'Loading…' }) {
  return (
    <div className="state-box" role="status">
      <span className="spinner" /> {label}
    </div>
  );
}

export function ApiError({ message }) {
  return (
    <div className="state-box error" role="alert">
      <strong>Could not load data.</strong> {message}
    </div>
  );
}

export function StatusBadge({ status }) {
  const icon = { critical: '⛔', warning: '⚠', healthy: '✓' }[status];
  return <span className={`badge ${status}`}>{icon} {status}</span>;
}
