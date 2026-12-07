/* Reusable SVG chart primitives (dark theme): thin marks, recessive grid, hover tooltips. */
import { useId, useState } from 'react';
import { SERIES_COLORS, PREDICTED_COLOR, TRUE_COLOR } from '../fields.js';

const GRID_COLOR = 'rgba(148,163,184,0.08)';
const AXIS_COLOR = 'rgba(148,163,184,0.35)';
const TICK_COLOR = 'rgba(139,150,173,0.85)';
const LABEL_COLOR = '#C9D3E3';
const SURFACE = '#131A2A';
const MONO = 'JetBrains Mono, monospace';
const STATUS = { critical: '#EF4444', warning: '#F59E0B', healthy: '#10B981' };

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const niceMax = (v, step) => Math.max(step, Math.ceil(v / step) * step);

/** Round-number axis: step of 1, 2 or 5 × 10^k giving about `target` intervals above 0. */
function niceAxis(max, target = 4, integer = false) {
  const raw = Math.max(max, integer ? 1 : 1e-9) / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const n = raw / mag;
  let step = (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * mag;
  if (integer) step = Math.max(1, Math.round(step));
  const top = Math.ceil(max / step) * step || step;
  const ticks = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step);
  return { top, ticks: ticks.map((v) => ({ pos: v / top, label: Number(v.toFixed(6)) })) };
}

/** Floating tooltip: value first (strong), series label second, keyed by a short line. */
export function ChartTooltip({ tip }) {
  if (!tip) return null;
  return (
    <div className="tooltip" style={{ left: tip.x, top: tip.y }} role="status">
      {tip.title && <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 6 }}>{tip.title}</div>}
      {tip.rows.map((r) => (
        <div key={r.label} className="tooltip-row">
          <span className="tooltip-key">
            {r.color && <span style={{ display: 'inline-block', width: 12, height: 2, background: r.color, verticalAlign: 'middle', marginRight: 6 }} />}
            {r.label}
          </span>
          <span className="tooltip-val">{r.value}</span>
        </div>
      ))}
    </div>
  );
}

/** Legend that mirrors the mark: a line for line series, a box for bars/areas. */
export function Legend({ items }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <div key={it.label} className="legend-item">
          <span className="legend-swatch" style={it.kind === 'line'
            ? { background: it.color, height: 2, width: 14, borderRadius: 1 }
            : it.kind === 'dashed'
              ? { background: 'none', borderTop: `2px dashed ${it.color}`, height: 0, width: 14, borderRadius: 0 }
              : { background: it.color }} />
          {it.label}
        </div>
      ))}
    </div>
  );
}

function ChartFrame({ width, height, padding, children, yTicks = [], xTicks = [], xLabel, yLabel, svgProps = {}, ariaLabel }) {
  const innerW = width - padding.l - padding.r;
  const innerH = height - padding.t - padding.b;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" style={{ display: 'block', outline: 'none' }} role="img" aria-label={ariaLabel} {...svgProps}>
      {yTicks.map((t) => {
        const y = padding.t + (1 - t.pos) * innerH;
        return (
          <g key={`y${t.pos}`}>
            <line x1={padding.l} x2={padding.l + innerW} y1={y} y2={y} stroke={GRID_COLOR} strokeWidth="1" />
            <text x={padding.l - 8} y={y + 3} fill={TICK_COLOR} fontSize="10" textAnchor="end" fontFamily={MONO}>{t.label}</text>
          </g>
        );
      })}
      {xTicks.map((t) => {
        const x = padding.l + t.pos * innerW;
        return (
          <g key={`x${t.pos}`}>
            <line x1={x} x2={x} y1={padding.t + innerH} y2={padding.t + innerH + 4} stroke={AXIS_COLOR} strokeWidth="1" />
            <text x={x} y={padding.t + innerH + 16} fill={TICK_COLOR} fontSize="10" textAnchor="middle" fontFamily={MONO}>{t.label}</text>
          </g>
        );
      })}
      <line x1={padding.l} x2={padding.l + innerW} y1={padding.t + innerH} y2={padding.t + innerH} stroke={AXIS_COLOR} strokeWidth="1" />
      <g transform={`translate(${padding.l}, ${padding.t})`}>{children(innerW, innerH)}</g>
      {xLabel && <text x={padding.l + innerW / 2} y={height - 4} fill={TICK_COLOR} fontSize="10.5" textAnchor="middle">{xLabel}</text>}
      {yLabel && <text x={10} y={padding.t + innerH / 2} fill={TICK_COLOR} fontSize="10.5" textAnchor="middle" transform={`rotate(-90 10 ${padding.t + innerH / 2})`}>{yLabel}</text>}
    </svg>
  );
}

// =========================
//  LINE CHART (one y-axis, one or more series, crosshair tooltip)
// =========================
/**
 * series: [{ label, color, data: number[], raw?: number[], unit? }]
 * x: x values (same length as data). shade: { from, to, label } (indices). refLines: [{ y, label, color }]
 * band: { label, color, low: number[], high: (number|null)[] } range. Closed stretches are shaded; where high is
 *   null (no upper end) only the low end is drawn, dashed, so an open range never paints the whole chart.
 */
export function LineChart({
  series, x, width = 520, height = 240, xLabel, yLabel, yMax, yMin = 0, shade, refLines = [], band,
  fill = false, directLabels = false, formatY = (v) => v.toFixed(1), ariaLabel,
}) {
  const [hover, setHover] = useState(null);
  const gradId = useId().replace(/:/g, '');
  const len = series[0]?.data.length ?? 0;
  const xs = x ?? Array.from({ length: len }, (_, i) => i + 1);
  const padding = { t: 16, r: directLabels ? 96 : 20, b: 36, l: 48 };
  const allY = [...series.flatMap((s) => s.data), ...(band ? band.high : [])].filter(Number.isFinite);
  // consecutive stretches of closed (shaded) and open-ended (dashed low end) range
  const bandRuns = [];
  band?.high.forEach((h, i) => {
    const last = bandRuns[bandRuns.length - 1];
    if (last && last.open === (h == null)) last.idx.push(i);
    else bandRuns.push({ open: h == null, idx: [i] });
  });
  const auto = niceAxis(Math.max(...allY, yMin + 1) - yMin, 5);
  const top = yMax ?? yMin + auto.top;
  const range = top - yMin || 1;
  const innerW = width - padding.l - padding.r;
  const innerH = height - padding.t - padding.b;
  const xAt = (i) => (len > 1 ? (i / (len - 1)) * innerW : innerW / 2);
  const yAt = (v) => innerH - ((clamp(v, yMin, top) - yMin) / range) * innerH;

  const yTicks = yMax === undefined
    ? auto.ticks.map((t) => ({ pos: t.pos, label: yMin + t.label }))
    : [0, 0.25, 0.5, 0.75, 1].map((p) => ({ pos: p, label: (yMin + range * p).toFixed(range < 5 ? 2 : 0) }));
  const tickCount = Math.min(8, len);
  const xTicks = tickCount < 2 ? [] : [...new Set(Array.from({ length: tickCount }, (_, i) => Math.round((i / (tickCount - 1)) * (len - 1))))]
    .map((idx) => ({ pos: idx / (len - 1), label: String(xs[idx]) }));

  const tipFor = (idx, clientX, clientY) => ({
    idx,
    x: clientX,
    y: clientY,
    title: `${xLabel || 'x'} ${xs[idx]}`,
    rows: [
      ...series.map((s) => ({
        label: s.label,
        color: s.color,
        value: s.raw ? `${s.raw[idx]}${s.unit ? ` ${s.unit}` : ''}` : formatY(s.data[idx]),
      })),
      ...(band ? [{
        label: band.label,
        color: band.color,
        value: band.high[idx] == null ? `≥ ${band.low[idx]}` : `${band.low[idx]}–${band.high[idx]}`,
      }] : []),
    ],
  });
  const positionOf = (idx, rect) => ({
    clientX: rect.left + ((padding.l + xAt(idx)) / width) * rect.width,
    clientY: rect.top + (padding.t / height) * rect.height + 20,
  });

  const svgProps = len === 0 ? {} : {
    tabIndex: 0,
    onPointerMove: (e) => {
      const rect = e.currentTarget.getBoundingClientRect();
      if (!rect.width) return;
      const sx = ((e.clientX - rect.left) / rect.width) * width - padding.l;
      const idx = clamp(Math.round((sx / innerW) * (len - 1)), 0, len - 1);
      setHover(tipFor(idx, e.clientX, e.clientY));
    },
    onPointerLeave: () => setHover(null),
    onBlur: () => setHover(null),
    onKeyDown: (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      const idx = clamp((hover?.idx ?? len - 1) + (e.key === 'ArrowLeft' ? -1 : 1), 0, len - 1);
      const p = positionOf(idx, e.currentTarget.getBoundingClientRect());
      setHover(tipFor(idx, p.clientX, p.clientY));
    },
  };

  // End-of-line labels, nudged apart so they never overlap
  const endLabels = directLabels
    ? series.map((s) => ({ label: s.label, color: s.color, y: yAt(s.data[len - 1]) })).sort((a, b) => a.y - b.y)
    : [];
  for (let i = 1; i < endLabels.length; i += 1) endLabels[i].y = Math.max(endLabels[i].y, endLabels[i - 1].y + 13);

  return (
    <>
      <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks} xLabel={xLabel} yLabel={yLabel}
        svgProps={svgProps} ariaLabel={ariaLabel}>
        {() => (
          <g>
            <defs>
              <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={series[0]?.color} stopOpacity="0.25" />
                <stop offset="100%" stopColor={series[0]?.color} stopOpacity="0" />
              </linearGradient>
            </defs>
            {shade && (
              <g>
                <rect x={xAt(shade.from)} y={0} width={Math.max(1, xAt(shade.to) - xAt(shade.from))} height={innerH} fill="rgba(148,163,184,0.07)" />
                <text x={xAt(shade.from) + 6} y={12} fill={TICK_COLOR} fontSize="10">{shade.label}</text>
              </g>
            )}
            {refLines.map((r) => (
              <g key={r.label}>
                <line x1={0} x2={innerW} y1={yAt(r.y)} y2={yAt(r.y)} stroke={r.color} strokeOpacity="0.55" strokeDasharray="4 4" />
                <text x={4} y={yAt(r.y) - 4} fill={TICK_COLOR} fontSize="9.5">{r.label}</text>
              </g>
            ))}
            {bandRuns.map(({ open, idx }) => {
              const line = (vals) => idx.map((i, k) => `${k ? 'L' : 'M'} ${xAt(i).toFixed(2)} ${yAt(vals[i]).toFixed(2)}`);
              return open ? (
                <path key={idx[0]} d={line(band.low).join(' ')} fill="none" stroke={band.color} strokeOpacity="0.75"
                  strokeWidth="1.5" strokeDasharray="4 3" />
              ) : (
                <path key={idx[0]} d={`${line(band.high).join(' ')} ${line(band.low).reverse().join(' ').replace(/^M/, 'L')} Z`}
                  fill={band.color} fillOpacity="0.16" stroke={band.color} strokeOpacity={idx.length === 1 ? 0.4 : 0} />
              );
            })}
            {series.map((s) => {
              const path = s.data.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(2)} ${yAt(v).toFixed(2)}`).join(' ');
              return (
                <g key={s.label}>
                  {fill && series.length === 1 && <path d={`${path} L ${xAt(len - 1)} ${innerH} L ${xAt(0)} ${innerH} Z`} fill={`url(#${gradId})`} />}
                  <path d={path} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
                </g>
              );
            })}
            {endLabels.map((l) => (
              <g key={l.label}>
                <line x1={innerW + 6} x2={innerW + 14} y1={l.y} y2={l.y} stroke={l.color} strokeWidth="2" />
                <text x={innerW + 18} y={l.y + 3.5} fill={LABEL_COLOR} fontSize="10.5">{l.label}</text>
              </g>
            ))}
            {hover && (
              <g pointerEvents="none">
                <line x1={xAt(hover.idx)} x2={xAt(hover.idx)} y1={0} y2={innerH} stroke="rgba(229,236,246,0.35)" strokeWidth="1" />
                {series.map((s) => (
                  <circle key={s.label} cx={xAt(hover.idx)} cy={yAt(s.data[hover.idx])} r="4" fill={s.color} stroke={SURFACE} strokeWidth="2" />
                ))}
              </g>
            )}
          </g>
        )}
      </ChartFrame>
      <ChartTooltip tip={hover} />
    </>
  );
}

// =========================
//  BAR CHART (single series; optional per-bar status color)
// =========================
export function BarChart({ data, width = 520, height = 240, color = SERIES_COLORS[0], colorFn, xLabel, yLabel, unit = '', ariaLabel }) {
  const [tip, setTip] = useState(null);
  const padding = { t: 20, r: 16, b: 40, l: 40 };
  const { top: max, ticks: yTicks } = niceAxis(Math.max(...data.map((d) => d.count), 1), 4, true);
  const xTicks = data.map((d, i) => ({ pos: (i + 0.5) / data.length, label: d.label }));

  return (
    <>
      <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks} xLabel={xLabel} yLabel={yLabel} ariaLabel={ariaLabel}>
        {(innerW, innerH) => {
          const slot = innerW / data.length;
          const barW = slot * 0.62;
          return data.map((d, i) => {
            const h = (d.count / max) * innerH;
            const x = i * slot + (slot - barW) / 2;
            const y = innerH - h;
            const r = Math.min(4, barW / 2, h);
            const c = colorFn ? colorFn(d, i) : color;
            const show = (e) => setTip({ x: e.clientX, y: e.clientY, title: d.label, rows: [{ label: unit || 'Count', value: d.count }] });
            return (
              <g key={d.label} onPointerMove={show} onPointerLeave={() => setTip(null)}>
                <rect x={i * slot} y={0} width={slot} height={innerH} fill="transparent" />
                {h > 0 && (
                  <path d={`M ${x} ${innerH} V ${y + r} Q ${x} ${y} ${x + r} ${y} H ${x + barW - r} Q ${x + barW} ${y} ${x + barW} ${y + r} V ${innerH} Z`}
                    fill={c} opacity={tip?.title === d.label ? 1 : 0.85} />
                )}
                <text x={x + barW / 2} y={y - 6} fill={LABEL_COLOR} fontSize="11" textAnchor="middle" fontFamily={MONO}>{d.count}</text>
              </g>
            );
          });
        }}
      </ChartFrame>
      <ChartTooltip tip={tip} />
    </>
  );
}

// =========================
//  SCATTER PLOT (predicted vs true)
// =========================
/** points: [{ x: true RUL, y: predicted RUL, id }] */
export function ScatterChart({ points, width = 520, height = 360, ariaLabel }) {
  const [tip, setTip] = useState(null);
  const padding = { t: 16, r: 16, b: 40, l: 48 };
  const max = niceMax(Math.max(125, ...points.flatMap((p) => [p.x, p.y])), 25);
  const ticks = Array.from({ length: max / 25 + 1 }, (_, i) => i * 25);
  const axisTicks = ticks.map((v) => ({ pos: v / max, label: v }));

  return (
    <>
      <ChartFrame width={width} height={height} padding={padding} yTicks={axisTicks} xTicks={axisTicks}
        xLabel="True RUL (cycles)" yLabel="Predicted RUL (cycles)" ariaLabel={ariaLabel}>
        {(innerW, innerH) => {
          const xAt = (v) => (v / max) * innerW;
          const yAt = (v) => innerH - (clamp(v, 0, max) / max) * innerH;
          return (
            <g>
              <polygon points={`${xAt(0)},${yAt(0)} ${xAt(max)},${yAt(max)} ${xAt(0)},${yAt(max)}`} fill="rgba(239,68,68,0.04)" />
              <polygon points={`${xAt(0)},${yAt(0)} ${xAt(max)},${yAt(max)} ${xAt(max)},${yAt(0)}`} fill="rgba(16,185,129,0.04)" />
              <line x1={xAt(0)} y1={yAt(0)} x2={xAt(max)} y2={yAt(max)} stroke="rgba(229,236,246,0.4)" strokeWidth="1" strokeDasharray="4 4" />
              <text x={xAt(max) - 6} y={yAt(max) + 14} fill={TICK_COLOR} fontSize="10" textAnchor="end" fontFamily={MONO}>perfect (y = x)</text>
              <text x={8} y={16} fill={TICK_COLOR} fontSize="10">↑ above the line: predicted too late (risky)</text>
              <text x={innerW - 8} y={innerH - 8} fill={TICK_COLOR} fontSize="10" textAnchor="end">↓ below: predicted early (safe side)</text>
              {points.map((p) => {
                const err = Math.abs(p.y - p.x);
                const c = err < 8 ? STATUS.healthy : err < 16 ? STATUS.warning : STATUS.critical;
                const show = (e) => setTip({ x: e.clientX, y: e.clientY, title: `Engine #${p.id}`, rows: [
                  { label: 'Predicted', value: `${p.y} cycles` },
                  { label: 'True', value: `${p.x} cycles` },
                  { label: 'Error', value: `${p.y - p.x > 0 ? '+' : ''}${(p.y - p.x).toFixed(1)}` },
                ] });
                return (
                  <g key={p.id} onPointerMove={show} onPointerLeave={() => setTip(null)}>
                    <circle cx={xAt(p.x)} cy={yAt(p.y)} r="4" fill={c} stroke={SURFACE} strokeWidth="1.5" />
                    <circle cx={xAt(p.x)} cy={yAt(p.y)} r="11" fill="transparent" />
                  </g>
                );
              })}
            </g>
          );
        }}
      </ChartFrame>
      <ChartTooltip tip={tip} />
    </>
  );
}

// =========================
//  ERROR HISTOGRAM (early = blue, late = red)
// =========================
/** data: [{ from, to, count }] in cycles, error = predicted − true */
export function ErrorHistogram({ data, width = 520, height = 280, ariaLabel }) {
  const [tip, setTip] = useState(null);
  const padding = { t: 28, r: 16, b: 40, l: 40 };
  const { top: max, ticks: yTicks } = niceAxis(Math.max(...data.map((d) => d.count), 1), 4, true);
  const edges = [...data.map((d) => d.from), data[data.length - 1]?.to];
  const xTicks = edges.map((v, i) => ({ pos: i / data.length, label: v })).filter((_, i) => i % 2 === 0);

  return (
    <>
      <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks}
        xLabel="Prediction error = predicted − true (cycles)" yLabel="Engines" ariaLabel={ariaLabel}>
        {(innerW, innerH) => {
          const slot = innerW / data.length;
          const barW = slot - 2;
          const zeroIdx = data.findIndex((d) => d.from >= 0);
          const zeroX = (zeroIdx < 0 ? data.length : zeroIdx) * slot;
          return (
            <g>
              <line x1={zeroX} x2={zeroX} y1={-6} y2={innerH} stroke="rgba(229,236,246,0.4)" strokeDasharray="3 3" />
              <text x={zeroX - 6} y={-12} fill={TICK_COLOR} fontSize="10" textAnchor="end">← early (safe side)</text>
              <text x={zeroX + 6} y={-12} fill={TICK_COLOR} fontSize="10" textAnchor="start">late (risky) →</text>
              {data.map((d, i) => {
                const h = (d.count / max) * innerH;
                const x = i * slot + 1;
                const fillC = d.from >= 0 ? STATUS.critical : SERIES_COLORS[0];
                const show = (e) => setTip({ x: e.clientX, y: e.clientY, title: `${d.from} to ${d.to} cycles`, rows: [{ label: 'Engines', value: d.count }] });
                return (
                  <g key={d.from} onPointerMove={show} onPointerLeave={() => setTip(null)}>
                    <rect x={i * slot} y={0} width={slot} height={innerH} fill="transparent" />
                    {h > 0 && <rect x={x} y={innerH - h} width={barW} height={h} rx="2" fill={fillC} fillOpacity="0.7" />}
                  </g>
                );
              })}
            </g>
          );
        }}
      </ChartFrame>
      <ChartTooltip tip={tip} />
    </>
  );
}

// =========================
//  RUL GAUGE (status bands, predicted marker, optional true marker and typical-error band)
// =========================
/** low/high: the predicted range (high null = no upper end, drawn to the end of the scale). */
export function RulGauge({ predicted, trueVal, low, high, max = 150 }) {
  const gradId = useId().replace(/:/g, '');
  const W = 600, H = 116, padX = 28;
  const innerW = W - padX * 2;
  const xAt = (v) => padX + (clamp(v, 0, max) / max) * innerW;
  const trackY = 62;
  const crit = (30 / max) * 100, warn = (60 / max) * 100;
  const ticks = [0, 30, 60, 90, 120, 150].filter((t) => t <= max);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }} role="img"
      aria-label={`Predicted ${predicted} cycles${trueVal != null ? `, true ${trueVal} cycles` : ''}`}>
      <defs>
        <linearGradient id={gradId} x1="0" x2="1">
          <stop offset="0%" stopColor={STATUS.critical} />
          <stop offset={`${crit}%`} stopColor={STATUS.critical} />
          <stop offset={`${crit}%`} stopColor={STATUS.warning} />
          <stop offset={`${warn}%`} stopColor={STATUS.warning} />
          <stop offset={`${warn}%`} stopColor={STATUS.healthy} />
          <stop offset="100%" stopColor={STATUS.healthy} />
        </linearGradient>
      </defs>
      <rect x={padX} y={trackY - 6} width={innerW} height={12} rx="6" fill={`url(#${gradId})`} opacity="0.8" />
      {low != null && (
        <rect x={xAt(low)} y={trackY - 11} width={Math.max(2, xAt(high ?? max) - xAt(low))} height={22} rx="4"
          fill="rgba(59,130,246,0.18)" stroke={PREDICTED_COLOR} strokeOpacity="0.6" strokeDasharray="3 3" />
      )}
      {ticks.map((t) => (
        <g key={t}>
          <line x1={xAt(t)} x2={xAt(t)} y1={trackY + 7} y2={trackY + 10} stroke="rgba(148,163,184,0.5)" />
          <text x={xAt(t)} y={trackY + 48} fill="#8B96AD" fontSize="10" textAnchor="middle" fontFamily={MONO}>{t}</text>
        </g>
      ))}
      {trueVal != null && (
        <g transform={`translate(${xAt(trueVal)}, ${trackY})`}>
          <line x1="0" x2="0" y1="-24" y2="-8" stroke={TRUE_COLOR} strokeWidth="2" />
          <circle cx="0" cy="-28" r="5" fill={TRUE_COLOR} stroke={SURFACE} strokeWidth="2" />
          <text x="0" y="-38" fill={LABEL_COLOR} fontSize="10.5" textAnchor="middle" fontFamily={MONO}>TRUE {trueVal}</text>
        </g>
      )}
      <g transform={`translate(${xAt(predicted)}, ${trackY})`}>
        <polygon points="0,8 -7,20 7,20" fill={PREDICTED_COLOR} stroke={SURFACE} strokeWidth="1.5" />
        <text x="0" y="33" fill={LABEL_COLOR} fontSize="10.5" textAnchor="middle" fontFamily={MONO}>
          PRED {predicted}{low != null ? ` (${high == null ? `≥ ${low}` : `${low}–${high}`})` : ''}
        </text>
      </g>
    </svg>
  );
}
