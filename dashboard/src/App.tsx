import { useState } from "react";
import ScoreChart from "./ScoreChart";
import { useStream } from "./useStream";
import { SENSOR_UNITS, type ModelName } from "./types";

const STATUS_TEXT = {
  idle: "Not connected",
  connecting: "Connecting…",
  live: "Streaming",
  ended: "Replay finished",
  error: "Cannot reach the API. Is it running on port 8000?",
} as const;

export default function App() {
  const { status, trace, alerts, start, stop } = useStream();
  const [model, setModel] = useState<ModelName>("random_forest");
  const [speed, setSpeed] = useState(60);
  const latest = trace[trace.length - 1];
  const running = status === "live" || status === "connecting";

  return (
    <main className="page">
      <header className="top">
        <div>
          <h1>Pump P-101 condition monitor</h1>
          <p className="sub">Replay of simulated telemetry from the held-out test period. No real plant data.</p>
        </div>
        <form className="controls" onSubmit={(e) => e.preventDefault()}>
          <label>
            Model
            <select value={model} onChange={(e) => setModel(e.target.value as ModelName)} disabled={running}>
              <option value="random_forest">Random forest</option>
              <option value="isolation_forest">Isolation forest</option>
            </select>
          </label>
          <label>
            Replay speed
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} disabled={running}>
              <option value={30}>30 min per second</option>
              <option value={60}>60 min per second</option>
              <option value={120}>120 min per second</option>
            </select>
          </label>
          {running ? (
            <button type="button" onClick={stop}>Stop</button>
          ) : (
            <button type="button" className="primary" onClick={() => start(model, speed)}>Start replay</button>
          )}
        </form>
      </header>

      <section className="statusbar" aria-live="polite">
        <span className={`pill ${status}`}>{STATUS_TEXT[status]}</span>
        {latest && (
          <>
            <span>Clock {latest.timestamp.slice(0, 16).replace("T", " ")}</span>
            <span>Score {latest.score.toFixed(3)}</span>
            {latest.latency_ms !== undefined && <span>Scoring latency {latest.latency_ms} ms</span>}
            <span className={latest.flagged ? "flag on" : "flag"}>{latest.flagged ? "Above threshold" : "Normal"}</span>
          </>
        )}
      </section>

      <section className="grid">
        <div className="panel wide">
          <h2>Anomaly score</h2>
          <ScoreChart trace={trace} />
        </div>

        <div className="panel">
          <h2>Alerts</h2>
          {alerts.length === 0 ? (
            <p className="muted">No alerts raised yet. An alert needs three consecutive minutes above the threshold.</p>
          ) : (
            <ul className="alerts">
              {alerts.map((a) => (
                <li key={a.timestamp}>
                  <strong>{a.timestamp.slice(5, 16).replace("T", " ")}</strong>
                  <span>Check {a.signal.replace(/_/g, " ")}</span>
                  <span className="muted">score {a.score.toFixed(2)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="panel wide">
          <h2>Sensors, latest minute</h2>
          {latest ? (
            <table>
              <thead>
                <tr><th>Sensor</th><th className="num">Value</th><th>Unit</th></tr>
              </thead>
              <tbody>
                {Object.entries(latest.values).map(([name, value]) => (
                  <tr key={name} className={name === latest.top_signal ? "hot" : ""}>
                    <td>{name.replace(/_/g, " ")}</td>
                    <td className="num">{value.toFixed(2)}</td>
                    <td>{SENSOR_UNITS[name] ?? ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="muted">Sensor values show here during the replay.</p>
          )}
        </div>
      </section>
    </main>
  );
}
