import React from 'react';

interface BarItem {
  label: string;
  value: number;
  highlight?: boolean;
  subLabel?: string;
}

export const HorizontalBarChart: React.FC<{
  title: string;
  subtitle?: string;
  items: BarItem[];
  maxVal?: number;
  unit?: string;
}> = ({ title, subtitle, items, maxVal, unit = '' }) => {
  const peak = maxVal ?? Math.max(...items.map((d) => d.value), 1e-6);
  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h4 className="card-title">{title}</h4>
          {subtitle && <p className="card-desc">{subtitle}</p>}
        </div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {items.map((it) => {
          const pct = Math.min(100, Math.max(0, (it.value / peak) * 100));
          return (
            <div key={it.label}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: 4 }}>
                <span style={{ fontWeight: it.highlight ? 700 : 600, color: it.highlight ? '#00577c' : '#1b2a38' }}>
                  {it.label}
                  {it.subLabel && <span style={{ color: '#64788c', fontWeight: 400 }}> · {it.subLabel}</span>}
                </span>
                <span className="mono" style={{ fontWeight: 700, color: '#006994' }}>
                  {it.value.toFixed(4).replace(/\.?0+$/, (m) => (unit === '%' ? m : ''))}
                  {unit}
                </span>
              </div>
              <div
                style={{
                  height: 11,
                  borderRadius: 999,
                  background: '#efe7d8',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${pct}%`,
                    height: '100%',
                    borderRadius: 999,
                    background: it.highlight
                      ? 'linear-gradient(90deg, #00577c, #0284c7)'
                      : 'linear-gradient(90deg, #38bdf8, #006994)',
                    transition: 'width 0.3s ease',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export const ProbabilityHistogram: React.FC<{
  title: string;
  subtitle?: string;
  bars: Array<{ label: string; value: number; marked?: boolean }>;
}> = ({ title, subtitle, bars }) => {
  const maxV = Math.max(...bars.map((b) => b.value), 0.05);
  const w = 640;
  const h = 210;
  const padL = 42;
  const padB = 42;
  const padT = 14;
  const plotW = w - padL - 12;
  const plotH = h - padB - padT;
  const bw = Math.max(6, Math.floor(plotW / Math.max(bars.length, 1)) - 4);

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h4 className="card-title">{title}</h4>
          {subtitle && <p className="card-desc">{subtitle}</p>}
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={w - 10} y2={y} stroke="#ebe1d1" strokeWidth="1" />
              <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#64788c">
                {(maxV * frac).toFixed(2)}
              </text>
            </g>
          );
        })}
        {bars.map((b, i) => {
          const bh = (b.value / maxV) * plotH;
          const x = padL + i * (plotW / bars.length) + 2;
          const y = padT + plotH - bh;
          return (
            <g key={b.label}>
              <rect
                x={x}
                y={y}
                width={bw}
                height={Math.max(1, bh)}
                rx={3}
                fill={b.marked ? '#00577c' : '#38bdf8'}
              >
                <title>{`${b.label}: ${b.value}`}</title>
              </rect>
              {bars.length <= 20 && (
                <text
                  x={x + bw / 2}
                  y={h - 24}
                  textAnchor="middle"
                  fontSize="9.5"
                  fill={b.marked ? '#00577c' : '#43576b'}
                  fontWeight={b.marked ? 700 : 500}
                >
                  {b.label}
                </text>
              )}
            </g>
          );
        })}
        <text x={w / 2} y={h - 4} textAnchor="middle" fontSize="10.5" fill="#43576b" fontWeight={600}>
          Basis State |x⟩ {bars.length > 20 ? '(top basis states shown)' : ''}
        </text>
      </svg>
    </div>
  );
};

interface LineSeries {
  name: string;
  color: string;
  points: Array<{ x: number; y: number }>;
}

export const MultiLineChart: React.FC<{
  title: string;
  subtitle?: string;
  xLabel: string;
  yLabel: string;
  series: LineSeries[];
}> = ({ title, subtitle, xLabel, yLabel, series }) => {
  const allPts = series.flatMap((s) => s.points);
  if (allPts.length === 0) return null;
  const minX = Math.min(...allPts.map((p) => p.x));
  const maxX = Math.max(...allPts.map((p) => p.x));
  const minY = Math.min(...allPts.map((p) => p.y));
  const maxY = Math.max(...allPts.map((p) => p.y));
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  const w = 620;
  const h = 230;
  const padL = 54;
  const padR = 18;
  const padT = 16;
  const padB = 38;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const mapX = (x: number) => padL + ((x - minX) / spanX) * plotW;
  const mapY = (y: number) => padT + plotH - ((y - minY) / spanY) * plotH;

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h4 className="card-title">{title}</h4>
          {subtitle && <p className="card-desc">{subtitle}</p>}
        </div>
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
          {series.map((s) => (
            <span key={s.name} style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: '0.78rem', fontWeight: 600 }}>
              <span style={{ width: 10, height: 10, borderRadius: 2, background: s.color }} />
              {s.name}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const val = minY + f * spanY;
          const y = mapY(val);
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#ebe1d1" strokeWidth="1" />
              <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#64788c">
                {Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2)}
              </text>
            </g>
          );
        })}
        {series.map((s) => {
          const d = s.points
            .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${mapX(p.x).toFixed(1)} ${mapY(p.y).toFixed(1)}`)
            .join(' ');
          return (
            <g key={s.name}>
              <path d={d} fill="none" stroke={s.color} strokeWidth="2.6" strokeLinejoin="round" />
              {s.points.length <= 25 &&
                s.points.map((p, idx) => (
                  <circle key={idx} cx={mapX(p.x)} cy={mapY(p.y)} r={3.2} fill={s.color}>
                    <title>{`${s.name} (${p.x}, ${p.y})`}</title>
                  </circle>
                ))}
            </g>
          );
        })}
        <text x={padL + plotW / 2} y={h - 6} textAnchor="middle" fontSize="10.5" fill="#43576b" fontWeight={600}>
          {xLabel}
        </text>
        <text
          x={14}
          y={padT + plotH / 2}
          textAnchor="middle"
          fontSize="10.5"
          fill="#43576b"
          fontWeight={600}
          transform={`rotate(-90 14 ${padT + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>
    </div>
  );
};

export const ConfusionMatrixCard: React.FC<{
  title: string;
  labels: string[];
  matrix: number[][];
}> = ({ title, labels, matrix }) => {
  const maxVal = Math.max(...matrix.flat(), 1);
  return (
    <div className="card">
      <div className="card-header">
        <h4 className="card-title">{title}</h4>
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ textAlign: 'center' }}>
          <thead>
            <tr>
              <th>Actual \ Pred</th>
              {labels.map((l) => (
                <th key={l} style={{ textAlign: 'center' }}>
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, ri) => (
              <tr key={labels[ri]}>
                <td style={{ fontWeight: 700, textAlign: 'left', background: '#faf6ee' }}>{labels[ri]}</td>
                {row.map((val, ci) => {
                  const ratio = val / maxVal;
                  const bg = `rgba(0, 105, 148, ${0.08 + 0.72 * ratio})`;
                  const color = ratio > 0.5 ? '#ffffff' : '#1b2a38';
                  return (
                    <td key={ci} className="mono" style={{ background: bg, color, fontWeight: 700 }}>
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export const PMRSGauge: React.FC<{ score: number; riskBand: string }> = ({ score, riskBand }) => {
  const pct = Math.min(100, Math.max(0, score));
  const angle = -90 + (pct / 100) * 180;
  const strokeColor =
    pct >= 75 ? '#be123c' : pct >= 50 ? '#d97706' : pct >= 25 ? '#0284c7' : '#0f766e';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '8px 0' }}>
      <svg viewBox="0 0 220 130" style={{ width: 220, height: 130 }}>
        <path
          d="M 20 110 A 90 90 0 0 1 200 110"
          fill="none"
          stroke="#e5dccb"
          strokeWidth="18"
          strokeLinecap="round"
        />
        <path
          d="M 20 110 A 90 90 0 0 1 200 110"
          fill="none"
          stroke={strokeColor}
          strokeWidth="18"
          strokeLinecap="round"
          strokeDasharray={`${(pct / 100) * 283} 283`}
        />
        <g transform={`translate(110, 110) rotate(${angle})`}>
          <line x1="0" y1="0" x2="0" y2="-70" stroke="#1b2a38" strokeWidth="3" strokeLinecap="round" />
          <circle cx="0" cy="0" r="6" fill="#006994" />
        </g>
        <text x="110" y="92" textAnchor="middle" fontSize="22" fontWeight="800" fill="#064463">
          {score.toFixed(1)}
        </text>
        <text x="110" y="125" textAnchor="middle" fontSize="11" fontWeight="700" fill={strokeColor}>
          PMRS · {riskBand.toUpperCase()}
        </text>
      </svg>
    </div>
  );
};
