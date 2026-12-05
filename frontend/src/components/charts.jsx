/* Reusable SVG chart primitives — dark theme */

const CHART_BG = 'transparent';
const GRID_COLOR = 'rgba(148,163,184,0.08)';
const AXIS_COLOR = 'rgba(148,163,184,0.5)';
const TICK_COLOR = 'rgba(139,150,173,0.7)';

function ChartFrame({ width, height, padding, children, title, yTicks = [], xTicks = [], xLabel, yLabel }) {
  const innerW = width - padding.l - padding.r;
  const innerH = height - padding.t - padding.b;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" style={{ display: 'block' }}>
      <defs>
        <linearGradient id="fade-blue" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#3B82F6" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#3B82F6" stopOpacity="0" />
        </linearGradient>
      </defs>
      {/* horizontal grid */}
      {yTicks.map((t, i) => {
        const y = padding.t + (1 - t.pos) * innerH;
        return (
          <g key={i}>
            <line x1={padding.l} x2={padding.l + innerW} y1={y} y2={y} stroke={GRID_COLOR} strokeWidth="1" />
            <text x={padding.l - 8} y={y + 3} fill={TICK_COLOR} fontSize="10" textAnchor="end" fontFamily="JetBrains Mono, monospace">{t.label}</text>
          </g>
        );
      })}
      {/* x ticks */}
      {xTicks.map((t, i) => {
        const x = padding.l + t.pos * innerW;
        return (
          <g key={i}>
            <line x1={x} x2={x} y1={padding.t + innerH} y2={padding.t + innerH + 4} stroke={AXIS_COLOR} strokeWidth="1" />
            <text x={x} y={padding.t + innerH + 16} fill={TICK_COLOR} fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono, monospace">{t.label}</text>
          </g>
        );
      })}
      {/* axis baseline */}
      <line x1={padding.l} x2={padding.l + innerW} y1={padding.t + innerH} y2={padding.t + innerH} stroke={AXIS_COLOR} strokeWidth="1" />
      <g transform={`translate(${padding.l}, ${padding.t})`}>{children(innerW, innerH)}</g>
      {xLabel && <text x={padding.l + innerW / 2} y={height - 4} fill={TICK_COLOR} fontSize="10.5" textAnchor="middle">{xLabel}</text>}
      {yLabel && <text x={10} y={padding.t + innerH / 2} fill={TICK_COLOR} fontSize="10.5" textAnchor="middle" transform={`rotate(-90 10 ${padding.t + innerH / 2})`}>{yLabel}</text>}
    </svg>
  );
}

// =========================
//  BAR CHART
// =========================
function BarChart({ data, width = 520, height = 240, color = '#3B82F6', colorFn }) {
  const padding = { t: 16, r: 16, b: 36, l: 40 };
  const max = Math.max(...data.map(d => d.count), 1);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(p => ({ pos: p, label: Math.round(max * p) }));
  const xTicks = data.map((d, i) => ({ pos: (i + 0.5) / data.length, label: d.label }));

  return (
    <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks}>
      {(innerW, innerH) => {
        const barW = (innerW / data.length) * 0.62;
        return data.map((d, i) => {
          const h = (d.count / max) * innerH;
          const x = (i + 0.5) * (innerW / data.length) - barW / 2;
          const y = innerH - h;
          const c = colorFn ? colorFn(d, i) : color;
          return (
            <g key={i}>
              <rect x={x} y={y} width={barW} height={h} rx="3" fill={c} opacity="0.85">
                <title>{`${d.label}: ${d.count}`}</title>
              </rect>
              <rect x={x} y={y} width={barW} height={2} rx="1" fill={c} />
              <text x={x + barW / 2} y={y - 6} fill="#E5ECF6" fontSize="11" textAnchor="middle" fontFamily="JetBrains Mono, monospace">{d.count}</text>
            </g>
          );
        });
      }}
    </ChartFrame>
  );
}

// =========================
//  LINE CHART (single or multi)
// =========================
function LineChart({ series, width = 520, height = 240, xLabel, yLabel, yMax, yMin = 0, shadeXRange, showFill = true }) {
  const padding = { t: 16, r: 20, b: 36, l: 44 };
  const allY = series.flatMap(s => s.data);
  const computedMax = yMax !== undefined ? yMax : Math.max(...allY) * 1.1;
  const computedMin = yMin;
  const range = computedMax - computedMin;
  const len = series[0].data.length;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(p => ({
    pos: p,
    label: (computedMin + range * p).toFixed(range < 5 ? 2 : 0),
  }));
  const xTickCount = Math.min(8, len);
  const xTicks = Array.from({ length: xTickCount }, (_, i) => {
    const idx = Math.round((i / (xTickCount - 1)) * (len - 1));
    return { pos: idx / (len - 1), label: String(idx + 1) };
  });

  return (
    <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks} xLabel={xLabel} yLabel={yLabel}>
      {(innerW, innerH) => {
        const xAt = (i) => (i / (len - 1)) * innerW;
        const yAt = (v) => innerH - ((v - computedMin) / range) * innerH;
        return (
          <g>
            {/* shaded region */}
            {shadeXRange && (
              <rect
                x={xAt(shadeXRange[0])}
                y={0}
                width={xAt(shadeXRange[1]) - xAt(shadeXRange[0])}
                height={innerH}
                fill="rgba(239, 68, 68, 0.08)"
                stroke="rgba(239, 68, 68, 0.2)"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
            )}
            {series.map((s, sIdx) => {
              const path = s.data.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i)} ${yAt(v)}`).join(' ');
              const areaPath = path + ` L ${xAt(len - 1)} ${innerH} L ${xAt(0)} ${innerH} Z`;
              return (
                <g key={sIdx}>
                  {showFill && series.length === 1 && (
                    <path d={areaPath} fill="url(#fade-blue)" />
                  )}
                  <path
                    d={path}
                    fill="none"
                    stroke={s.color}
                    strokeWidth="2"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    style={{ filter: `drop-shadow(0 0 6px ${s.color}66)` }}
                  />
                  {s.dots && s.data.map((v, i) => (
                    <circle key={i} cx={xAt(i)} cy={yAt(v)} r="2.5" fill={s.color} />
                  ))}
                </g>
              );
            })}
          </g>
        );
      }}
    </ChartFrame>
  );
}

// =========================
//  SCATTER PLOT
// =========================
function ScatterChart({ points, width = 520, height = 360, max = 130 }) {
  const padding = { t: 16, r: 16, b: 40, l: 48 };
  const yTicks = [0, 25, 50, 75, 100, 125].map(v => ({ pos: v / max, label: v }));
  const xTicks = [0, 25, 50, 75, 100, 125].map(v => ({ pos: v / max, label: v }));

  return (
    <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks}
      xLabel="True RUL (flights)" yLabel="Predicted RUL (flights)">
      {(innerW, innerH) => {
        const xAt = (v) => (v / max) * innerW;
        const yAt = (v) => innerH - (v / max) * innerH;
        return (
          <g>
            {/* y=x ideal line */}
            <line x1={xAt(0)} y1={yAt(0)} x2={xAt(max)} y2={yAt(max)}
              stroke="rgba(255,255,255,0.4)" strokeWidth="1" strokeDasharray="4 4" />
            <text x={xAt(max) - 6} y={yAt(max) + 14} fill="rgba(255,255,255,0.5)" fontSize="10" textAnchor="end" fontFamily="JetBrains Mono, monospace">y = x (ideal)</text>
            {/* safe zone */}
            <polygon points={`${xAt(0)},${yAt(0)} ${xAt(max)},${yAt(max)} ${xAt(0)},${yAt(max)}`}
              fill="rgba(16,185,129,0.04)" />
            <polygon points={`${xAt(0)},${yAt(0)} ${xAt(max)},${yAt(max)} ${xAt(max)},${yAt(0)}`}
              fill="rgba(239,68,68,0.04)" />
            <text x={innerW - 8} y={16} fill="rgba(252,165,165,0.7)" fontSize="10" textAnchor="end">↑ LATE predictions (dangerous)</text>
            <text x={8} y={innerH - 8} fill="rgba(110,231,183,0.7)" fontSize="10" textAnchor="start">↓ EARLY predictions (safe)</text>

            {points.map((p, i) => {
              const color = p.err < 8 ? '#10B981' : p.err < 16 ? '#F59E0B' : '#EF4444';
              return (
                <circle key={i} cx={xAt(p.x)} cy={yAt(p.y)} r="3.5" fill={color} fillOpacity="0.7"
                  stroke={color} strokeWidth="0.5">
                  <title>{`Engine #${p.id} — true ${p.x}, pred ${p.y}, err ${p.err}`}</title>
                </circle>
              );
            })}
          </g>
        );
      }}
    </ChartFrame>
  );
}

// =========================
//  ERROR HISTOGRAM
// =========================
function ErrorHistogram({ data, width = 520, height = 280 }) {
  const padding = { t: 24, r: 16, b: 40, l: 40 };
  const max = Math.max(...data.map(d => d.count), 1);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(p => ({ pos: p, label: Math.round(max * p) }));
  const xTicks = data.filter((_, i) => i % 2 === 0).map((d) => ({
    pos: (data.indexOf(d) + 0.5) / data.length,
    label: d.bin,
  }));

  return (
    <ChartFrame width={width} height={height} padding={padding} yTicks={yTicks} xTicks={xTicks}
      xLabel="Prediction Error (flights)" yLabel="Count">
      {(innerW, innerH) => {
        const barW = (innerW / data.length) * 0.88;
        const zeroIdx = data.findIndex(d => d.bin >= 0);
        const zeroX = (zeroIdx / data.length) * innerW;
        return (
          <g>
            {/* zero line */}
            <line x1={zeroX} x2={zeroX} y1={0} y2={innerH} stroke="rgba(255,255,255,0.4)" strokeDasharray="3 3" />
            <text x={zeroX} y={-8} fill="rgba(255,255,255,0.5)" fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono, monospace">0 (perfect)</text>
            {/* labels for safe/danger zones */}
            <text x={zeroX - 6} y={14} fill="rgba(110,231,183,0.8)" fontSize="10" textAnchor="end" fontWeight="500">← SAFE (early)</text>
            <text x={zeroX + 6} y={14} fill="rgba(252,165,165,0.8)" fontSize="10" textAnchor="start" fontWeight="500">LATE (dangerous) →</text>

            {data.map((d, i) => {
              const h = (d.count / max) * innerH;
              const x = (i + 0.5) * (innerW / data.length) - barW / 2;
              const y = innerH - h;
              const isLate = d.bin >= 0;
              const fill = isLate ? '#EF4444' : '#3B82F6';
              return (
                <g key={i}>
                  <rect x={x} y={y} width={barW} height={h} rx="2"
                    fill={fill} fillOpacity="0.55" stroke={fill} strokeWidth="1" />
                </g>
              );
            })}
          </g>
        );
      }}
    </ChartFrame>
  );
}

// =========================
//  SPARKLINE
// =========================
function Sparkline({ data, color = '#3B82F6', width = 60, height = 22 }) {
  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;
  const path = data.map((v, i) => {
    const x = (i / (data.length - 1)) * width;
    const y = height - ((v - min) / range) * (height - 4) - 2;
    return `${i === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`;
  }).join(' ');
  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <path d={path} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" />
    </svg>
  );
}

// =========================
//  CONFIDENCE GAUGE (horizontal)
// =========================
function ConfidenceGauge({ predicted, trueVal, max = 125 }) {
  const W = 600, H = 110, padX = 28;
  const innerW = W - padX * 2;
  const xAt = (v) => padX + (v / max) * innerW;
  const trackY = 60;
  // Zone thresholds: 0-30 crit, 30-60 warn, 60-max healthy
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
      <defs>
        <linearGradient id="gauge-grad" x1="0" x2="1">
          <stop offset="0%" stopColor="#EF4444" />
          <stop offset="24%" stopColor="#EF4444" />
          <stop offset="32%" stopColor="#F59E0B" />
          <stop offset="48%" stopColor="#F59E0B" />
          <stop offset="56%" stopColor="#10B981" />
          <stop offset="100%" stopColor="#10B981" />
        </linearGradient>
      </defs>
      {/* track */}
      <rect x={padX} y={trackY - 8} width={innerW} height={16} rx="8" fill="url(#gauge-grad)" opacity="0.85" />
      {/* zone tick labels */}
      {[0, 30, 60, 90, 125].map((t, i) => (
        <g key={i}>
          <line x1={xAt(t)} x2={xAt(t)} y1={trackY + 10} y2={trackY + 14} stroke="rgba(148,163,184,0.5)" />
          <text x={xAt(t)} y={trackY + 26} fill="#8B96AD" fontSize="10" textAnchor="middle" fontFamily="JetBrains Mono, monospace">{t}</text>
        </g>
      ))}
      {/* True marker (green) */}
      <g transform={`translate(${xAt(trueVal)}, ${trackY})`}>
        <line x1="0" x2="0" y1="-22" y2="-10" stroke="#10B981" strokeWidth="2" />
        <circle cx="0" cy="-26" r="6" fill="#10B981" stroke="#0A0E1A" strokeWidth="2" />
        <text x="0" y="-36" fill="#6EE7B7" fontSize="10.5" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontWeight="500">TRUE {trueVal}</text>
      </g>
      {/* Predicted marker (blue triangle) */}
      <g transform={`translate(${xAt(predicted)}, ${trackY})`}>
        <line x1="0" x2="0" y1="22" y2="10" stroke="#3B82F6" strokeWidth="2" />
        <polygon points="0,32 -7,44 7,44" fill="#3B82F6" stroke="#0A0E1A" strokeWidth="1.5" />
        <text x="0" y="58" fill="#93C5FD" fontSize="10.5" textAnchor="middle" fontFamily="JetBrains Mono, monospace" fontWeight="500">PRED {predicted}</text>
      </g>
    </svg>
  );
}

Object.assign(window, { BarChart, LineChart, ScatterChart, ErrorHistogram, Sparkline, ConfidenceGauge });
