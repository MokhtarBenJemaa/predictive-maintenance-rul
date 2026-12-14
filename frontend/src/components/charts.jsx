/*
 * Charts of the accuracy page, plain SVG drawn at the container's real width (text keeps its size).
 * Colours: the estimate / engines inside their range in the accent blue, misses and late errors in orange
 * (the pair passes the dataviz palette checks on white); the actual remaining life is a neutral ink line.
 */
import { useLayoutEffect, useRef, useState } from 'react';
import { fmtRange, inRange } from '../utils.js';

const BLUE = '#2a47c4';
const ORANGE = '#d9480f';
const INK = '#16191d';
const INK_3 = '#6a707a';
const GRID = '#ece9e2';
const AXIS = '#cdc8bd';
const FONT = 12;

/** Width of an element in CSS pixels, kept up to date (fallback before the first layout and in tests). */
function useWidth(fallback = 560) {
  const ref = useRef(null);
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const measure = () => { if (el.clientWidth > 0) setWidth(el.clientWidth); };
    measure();
    if (typeof ResizeObserver !== 'function') return undefined;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

const niceMax = (v, step = 50) => Math.max(step, Math.ceil(v / step) * step);
const ticksTo = (max, step) => Array.from({ length: Math.floor(max / step) + 1 }, (_, i) => i * step);

function Tooltip({ x, y, width, children }) {
  if (x == null) return null;
  const left = Math.min(Math.max(x + 14, 4), width - 214);
  return <div className="chart-tip" style={{ left, top: Math.max(0, y - 12) }}>{children}</div>;
}

/** Text legend for a chart header: a short line or dot per series, never colour alone (each has a word). */
export function Legend({ items }) {
  return (
    <ul className="legend">
      {items.map((it) => (
        <li key={it.label}>
          <span className={`legend-key ${it.kind ?? 'line'}`} style={{ '--key': it.color }} aria-hidden="true" />
          {it.label}
        </li>
      ))}
    </ul>
  );
}

/**
 * One dot per test engine: actual remaining life (x) against the estimate (y). Dots inside their range are
 * blue, misses orange. Hover shows an engine, click opens it; the selected engine shows its range as a
 * vertical bar, which crosses the diagonal exactly when the answer is inside the range.
 */
export function ScatterPlot({ engines, selected, onSelect, cap, ariaLabel }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState(null);
  const height = Math.round(Math.min(470, Math.max(300, width * 0.86)));
  const m = { left: 44, right: 14, top: 26, bottom: 46 };
  const D = niceMax(Math.max(150, ...engines.map((e) => Math.max(e.true_rul, e.predicted_rul))));
  const x = (v) => m.left + (Math.min(v, D) / D) * (width - m.left - m.right);
  const y = (v) => height - m.bottom - (Math.min(v, D) / D) * (height - m.top - m.bottom);
  const hasRange = engines.some((e) => e.rul_low != null);
  const colour = (e) => (!hasRange || inRange(e.true_rul, e.rul_low, e.rul_high) ? BLUE : ORANGE);
  const pts = engines.map((e) => ({ ...e, px: x(e.true_rul), py: y(e.predicted_rul) }));
  const sel = pts.find((p) => p.unit === selected);

  const nearest = (evt) => {
    const box = evt.currentTarget.ownerSVGElement.getBoundingClientRect(); // chart coordinates, not the plot area's
    const mx = evt.clientX - box.left;
    const my = evt.clientY - box.top;
    let best = null;
    let bestD = 24 * 24;
    for (const p of pts) {
      const d = (p.px - mx) ** 2 + (p.py - my) ** 2;
      if (d < bestD) { best = p; bestD = d; }
    }
    return best;
  };

  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel}>
        {ticksTo(D, 50).map((t) => (
          <g key={t}>
            <line x1={m.left} x2={width - m.right} y1={y(t)} y2={y(t)} stroke={t ? GRID : AXIS} />
            <line x1={x(t)} x2={x(t)} y1={m.top} y2={height - m.bottom} stroke={t ? GRID : AXIS} />
            <text x={m.left - 8} y={y(t) + 4} textAnchor="end" fontSize={FONT} fill={INK_3} className="num">{t}</text>
            <text x={x(t)} y={height - m.bottom + 18} textAnchor="middle" fontSize={FONT} fill={INK_3} className="num">{t}</text>
          </g>
        ))}
        <text x={m.left} y={m.top - 12} fontSize={FONT} fill={INK_3}>Estimate (cycles)</text>
        <text x={width - m.right} y={height - 8} textAnchor="end" fontSize={FONT} fill={INK_3}>Actual remaining life (cycles)</text>

        <line x1={x(0)} y1={y(0)} x2={x(D)} y2={y(D)} stroke={INK_3} strokeDasharray="4 4" />
        <text className="halo" x={x(D) - 4} y={y(D) + 16} textAnchor="end" fontSize={FONT} fill={INK_3}>exact</text>
        {cap && (
          <>
            <line x1={x(cap)} x2={x(D)} y1={y(cap)} y2={y(cap)} stroke={INK_3} strokeDasharray="2 4" />
            <text className="halo" x={x(D) - 4} y={y(cap) - 6} textAnchor="end" fontSize={FONT} fill={INK_3}>training cap {cap}</text>
          </>
        )}

        {pts.map((p) => (
          <circle key={p.unit} cx={p.px} cy={p.py} r={4.5} fill={colour(p)} stroke="#fff" strokeWidth="1" />
        ))}

        {sel && (
          <g>
            {sel.rul_low != null && (
              <line x1={sel.px} x2={sel.px} y1={y(sel.rul_low)} y2={y(sel.rul_high ?? D)} stroke={INK} strokeWidth="2"
                strokeDasharray={sel.rul_high == null ? '5 3' : undefined} />
            )}
            <circle cx={sel.px} cy={sel.py} r={7} fill={colour(sel)} stroke={INK} strokeWidth="2.5" />
          </g>
        )}
        {hover && hover.unit !== selected && (
          <circle cx={hover.px} cy={hover.py} r={7} fill="none" stroke={INK} strokeWidth="1.5" />
        )}

        <rect x={m.left} y={m.top} width={Math.max(0, width - m.left - m.right)} height={Math.max(0, height - m.top - m.bottom)}
          fill="transparent" style={{ cursor: hover ? 'pointer' : 'default' }}
          onMouseMove={(e) => setHover(nearest(e))} onMouseLeave={() => setHover(null)}
          onClick={(e) => { const p = nearest(e); if (p) onSelect(p.unit); }} />
      </svg>
      <Tooltip x={hover?.px} y={hover?.py} width={width}>
        {hover && (
          <>
            <strong>Engine {hover.unit}</strong>
            <span>Actual {hover.true_rul} · estimate {hover.predicted_rul}</span>
            {hover.rul_low != null && (
              <span>Range {fmtRange(hover.rul_low, hover.rul_high)} · {inRange(hover.true_rul, hover.rul_low, hover.rul_high) ? 'inside' : 'outside'}</span>
            )}
          </>
        )}
      </Tooltip>
    </div>
  );
}

/** Path through the points, skipping none (each trajectory point has a value). */
const linePath = (pts) => pts.map(([px, py], i) => `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`).join('');

/** Area between two lines given as [x, yTop, yBottom] points. */
const areaPath = (pts) => (pts.length
  ? `${linePath(pts.map(([px, top]) => [px, top]))}${pts.slice().reverse().map(([px, , bottom]) => `L${px.toFixed(1)},${bottom.toFixed(1)}`).join('')}Z`
  : '');

/**
 * What the model said after each recorded cycle of one engine: the estimate (blue) with its range (shaded;
 * a dashed low end where the range has no upper end) against the actual remaining life (ink). Hover reads
 * one cycle.
 */
export function HistoryChart({ trajectory, level, ariaLabel }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState(null);
  const height = 300;
  const m = { left: 44, right: 16, top: 26, bottom: 40 };
  const n = trajectory.length;
  const first = trajectory[0]?.cycle ?? 1;
  const last = trajectory[n - 1]?.cycle ?? 1;
  const D = niceMax(Math.max(150, ...trajectory.map((t) => Math.max(t.true_rul, t.predicted_rul))));
  const x = (c) => m.left + (last > first ? (c - first) / (last - first) : 0.5) * (width - m.left - m.right);
  const y = (v) => height - m.bottom - (Math.min(Math.max(v, 0), D) / D) * (height - m.top - m.bottom);
  const xStep = niceMax(last / 6, last > 300 ? 100 : 50);

  // range: closed stretches and open-ended stretches drawn separately
  const runs = [];
  for (const t of trajectory) {
    if (t.rul_low == null) continue;
    const open = t.rul_high == null;
    const pt = [x(t.cycle), y(open ? D : t.rul_high), y(t.rul_low)];
    const run = runs[runs.length - 1];
    if (run && run.open === open && run.end === t.cycle - 1) { run.pts.push(pt); run.end = t.cycle; } else runs.push({ open, pts: [pt], end: t.cycle });
  }

  const estimate = trajectory.map((t) => [x(t.cycle), y(t.predicted_rul)]);
  const actual = trajectory.map((t) => [x(t.cycle), y(t.true_rul)]);
  const start = trajectory[0];
  const labelX = x(first) + 8;

  const onMove = (evt) => {
    const box = evt.currentTarget.ownerSVGElement.getBoundingClientRect(); // chart coordinates, not the plot area's
    const mx = evt.clientX - box.left;
    const c = Math.round(first + ((mx - m.left) / (width - m.left - m.right)) * (last - first));
    setHover(trajectory[Math.min(n - 1, Math.max(0, c - first))] ?? null);
  };

  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel}>
        {ticksTo(D, 50).map((t) => (
          <g key={t}>
            <line x1={m.left} x2={width - m.right} y1={y(t)} y2={y(t)} stroke={t ? GRID : AXIS} />
            <text x={m.left - 8} y={y(t) + 4} textAnchor="end" fontSize={FONT} fill={INK_3} className="num">{t}</text>
          </g>
        ))}
        {[first, ...ticksTo(last, xStep).filter((c) => c > first + xStep / 3 && c < last - xStep / 3), last].map((c) => (
          <text key={c} x={x(c)} y={height - m.bottom + 18} textAnchor="middle" fontSize={FONT} fill={INK_3} className="num">{c}</text>
        ))}
        <text x={m.left} y={m.top - 12} fontSize={FONT} fill={INK_3}>Remaining life (cycles)</text>
        <text x={width - m.right} y={height - 6} textAnchor="end" fontSize={FONT} fill={INK_3}>Cycle</text>

        {runs.map((r) => (r.open
          ? <path key={`open-${r.end}`} d={linePath(r.pts.map(([px, , low]) => [px, low]))} fill="none" stroke={BLUE} strokeWidth="1.25" strokeDasharray="3 3" strokeOpacity="0.7" />
          : <path key={`closed-${r.end}`} d={areaPath(r.pts)} fill={BLUE} fillOpacity={0.15} />
        ))}
        <path d={linePath(actual)} fill="none" stroke={INK} strokeWidth="1.5" />
        <path d={linePath(estimate)} fill="none" stroke={BLUE} strokeWidth="2" strokeLinejoin="round" />

        {start && (
          <>
            <text className="halo" x={labelX} y={y(start.true_rul) - 7} fontSize={FONT} fill={INK}>actual</text>
            <text className="halo" x={labelX} y={y(start.predicted_rul) + (start.predicted_rul > start.true_rul ? -7 : 16)} fontSize={FONT} fill={BLUE}>estimate</text>
          </>
        )}

        {hover && (
          <g pointerEvents="none">
            <line x1={x(hover.cycle)} x2={x(hover.cycle)} y1={m.top} y2={height - m.bottom} stroke={AXIS} />
            <circle cx={x(hover.cycle)} cy={y(hover.true_rul)} r={4} fill={INK} stroke="#fff" strokeWidth="1.5" />
            <circle cx={x(hover.cycle)} cy={y(hover.predicted_rul)} r={4.5} fill={BLUE} stroke="#fff" strokeWidth="1.5" />
          </g>
        )}
        <rect x={m.left} y={m.top} width={Math.max(0, width - m.left - m.right)} height={Math.max(0, height - m.top - m.bottom)}
          fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </svg>
      <Tooltip x={hover ? x(hover.cycle) : null} y={hover ? y(Math.max(hover.true_rul, hover.predicted_rul)) : null} width={width}>
        {hover && (
          <>
            <strong>Cycle {hover.cycle}</strong>
            <span>Estimate {Math.round(hover.predicted_rul)}{hover.rul_low != null ? ` (${level}% range ${fmtRange(hover.rul_low, hover.rul_high)})` : ''}</span>
            <span>Actual {Math.round(hover.true_rul)}</span>
          </>
        )}
      </Tooltip>
    </div>
  );
}

/** Engines per band of error (estimate − actual): early bands blue, late bands orange. */
export function ErrorHistogram({ bins, ariaLabel }) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState(null);
  const height = 220;
  const m = { left: 36, right: 10, top: 18, bottom: 36 };
  const lo = Math.min(...bins.map((b) => b.from));
  const hi = Math.max(...bins.map((b) => b.to));
  const top = Math.max(1, ...bins.map((b) => b.count));
  const yMax = top <= 10 ? top : niceMax(top, top > 50 ? 20 : 10);
  const x = (v) => m.left + ((v - lo) / (hi - lo || 1)) * (width - m.left - m.right);
  const y = (v) => height - m.bottom - (v / yMax) * (height - m.top - m.bottom);
  const step = (hi - lo) > 100 ? 20 : 10;
  const xTicks = ticksTo(hi - Math.ceil(lo / step) * step, step).map((t) => t + Math.ceil(lo / step) * step);
  const yTicks = [0, Math.round(yMax / 2), yMax];

  return (
    <div className="chart" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={ariaLabel}>
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={m.left} x2={width - m.right} y1={y(t)} y2={y(t)} stroke={t ? GRID : AXIS} />
            <text x={m.left - 8} y={y(t) + 4} textAnchor="end" fontSize={FONT} fill={INK_3} className="num">{t}</text>
          </g>
        ))}
        {bins.map((b) => {
          const w = Math.max(1, x(b.to) - x(b.from) - 2);
          const h = Math.max(0, y(0) - y(b.count));
          const r = Math.min(4, w / 2, h);
          const bx = x(b.from) + 1;
          const by = y(b.count);
          // rounded data end at the top, square at the baseline
          const d = `M${bx},${y(0)}V${by + r}Q${bx},${by} ${bx + r},${by}H${bx + w - r}Q${bx + w},${by} ${bx + w},${by + r}V${y(0)}Z`;
          return (
            <path key={b.from} d={h ? d : ''} fill={b.to <= 0 ? BLUE : ORANGE} opacity={hover && hover !== b ? 0.55 : 1}
              onMouseEnter={() => setHover(b)} onMouseLeave={() => setHover(null)} />
          );
        })}
        <line x1={x(0)} x2={x(0)} y1={m.top - 6} y2={height - m.bottom} stroke={INK} strokeWidth="1" />
        {xTicks.map((t) => (
          <text key={t} x={x(t)} y={height - m.bottom + 18} textAnchor="middle" fontSize={FONT} fill={INK_3} className="num">{t > 0 ? `+${t}` : t}</text>
        ))}
        <text x={x(0) - 6} y={m.top - 8} textAnchor="end" fontSize={FONT} fill={BLUE}>← early</text>
        <text x={x(0) + 6} y={m.top - 8} fontSize={FONT} fill={ORANGE}>late →</text>
      </svg>
      <Tooltip x={hover ? x((hover.from + hover.to) / 2) : null} y={hover ? y(hover.count) : null} width={width}>
        {hover && (
          <>
            <strong>{hover.count} engine{hover.count === 1 ? '' : 's'}</strong>
            <span>error {hover.from} to {hover.to} cycles</span>
          </>
        )}
      </Tooltip>
    </div>
  );
}
