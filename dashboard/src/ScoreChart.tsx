import type { StreamMessage } from "./types";

const W = 760;
const H = 240;
const PAD = { l: 44, r: 12, t: 14, b: 26 };

export default function ScoreChart({ trace }: { trace: StreamMessage[] }) {
  if (trace.length < 2) {
    return (
      <div className="chart-empty">
        Press Start to replay the three held-out test days. Scores appear here once the stream connects.
      </div>
    );
  }
  const threshold = trace[trace.length - 1].threshold;
  const maxScore = Math.max(threshold * 1.5, ...trace.map((m) => m.score));
  const x = (i: number) => PAD.l + (i / (trace.length - 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - v / maxScore) * (H - PAD.t - PAD.b);
  const line = trace.map((m, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(m.score).toFixed(1)}`).join(" ");
  const ticks = [0, 0.5, 1].map((f) => f * maxScore);
  const first = new Date(trace[0].timestamp);
  const last = new Date(trace[trace.length - 1].timestamp);
  const fmt = (d: Date) => d.toISOString().slice(5, 16).replace("T", " ");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Anomaly score over the last four hours with alert threshold" className="chart">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="grid" />
          <text x={PAD.l - 8} y={y(t) + 4} className="axis" textAnchor="end">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      <line x1={PAD.l} x2={W - PAD.r} y1={y(threshold)} y2={y(threshold)} className="threshold" />
      <text x={W - PAD.r} y={y(threshold) - 6} className="threshold-label" textAnchor="end">
        alert threshold {threshold.toFixed(2)}
      </text>
      <path d={line} className="trace" fill="none" />
      {trace.map((m, i) =>
        m.alert ? <circle key={m.timestamp} cx={x(i)} cy={y(m.score)} r={5} className="alert-dot" /> : null,
      )}
      <text x={PAD.l} y={H - 6} className="axis">{fmt(first)}</text>
      <text x={W - PAD.r} y={H - 6} className="axis" textAnchor="end">{fmt(last)}</text>
    </svg>
  );
}
