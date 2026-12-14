/* Shared loading / error / status pieces */

export function Loading({ label = 'Loading…' }) {
  return (
    <div className="state" role="status">
      <span className="spinner" aria-hidden="true" /> {label}
    </div>
  );
}

export function ApiError({ message, title = 'Something went wrong.' }) {
  return (
    <div className="state error" role="alert">
      <strong>{title}</strong> {message}
    </div>
  );
}

const STATUS_WORDS = { healthy: 'Healthy', warning: 'Plan maintenance', critical: 'Critical' };

/** Engine state as a coloured dot plus a word: the colour never carries the meaning alone. */
export function StatusLabel({ status }) {
  return <span className={`status ${status}`}>{STATUS_WORDS[status] ?? status}</span>;
}
