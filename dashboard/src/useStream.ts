import { useCallback, useEffect, useRef, useState } from "react";
import type { AlertEntry, ModelName, Status, StreamMessage } from "./types";

const API = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000";
const WINDOW = 240; // minutes of score history kept on screen

export function useStream() {
  const [status, setStatus] = useState<Status>("idle");
  const [trace, setTrace] = useState<StreamMessage[]>([]);
  const [alerts, setAlerts] = useState<AlertEntry[]>([]);
  const wsRef = useRef<WebSocket | null>(null);

  const stop = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setStatus((s) => (s === "live" || s === "connecting" ? "idle" : s));
  }, []);

  const start = useCallback(
    (model: ModelName, speed: number) => {
      wsRef.current?.close();
      setTrace([]);
      setAlerts([]);
      setStatus("connecting");
      const url = `${API.replace(/^http/, "ws")}/ws/stream?model=${model}&speed=${speed}`;
      const ws = new WebSocket(url);
      wsRef.current = ws;
      ws.onopen = () => setStatus("live");
      ws.onerror = () => setStatus("error");
      ws.onclose = () => setStatus((s) => (s === "live" ? "ended" : s));
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data) as StreamMessage;
        setTrace((prev) => [...prev.slice(-(WINDOW - 1)), msg]);
        if (msg.alert) {
          setAlerts((prev) => [{ timestamp: msg.timestamp, score: msg.score, signal: msg.top_signal }, ...prev].slice(0, 20));
        }
      };
    },
    [],
  );

  useEffect(() => () => wsRef.current?.close(), []);

  return { status, trace, alerts, start, stop };
}
