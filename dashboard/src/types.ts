export interface StreamMessage {
  timestamp: string;
  score: number;
  threshold: number;
  flagged: boolean;
  alert: boolean;
  top_signal: string;
  latency_ms?: number;
  values: Record<string, number>;
}

export interface AlertEntry {
  timestamp: string;
  score: number;
  signal: string;
}

export type ModelName = "random_forest" | "isolation_forest";
export type Status = "idle" | "connecting" | "live" | "ended" | "error";

export const SENSOR_UNITS: Record<string, string> = {
  motor_current: "A",
  power_kw: "kW",
  vibration_rms: "mm/s",
  bearing_temp: "°C",
  motor_temp: "°C",
  discharge_pressure: "bar",
  flow_rate: "m³/h",
  suction_pressure: "bar",
  oil_pressure: "bar",
  rpm: "rpm",
  valve_position: "%",
  ambient_temp: "°C",
};
