"""Request / response models with strict validation."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator

from .. import config as C


class MinuteReading(BaseModel):
    timestamp: datetime
    values: dict[str, float]

    @field_validator("values")
    @classmethod
    def check_values(cls, v: dict[str, float]) -> dict[str, float]:
        missing = [s for s in C.SENSOR_NAMES if s not in v]
        if missing:
            raise ValueError(f"missing sensors: {missing}")
        for name, val in v.items():
            spec = C.SENSORS.get(name)
            if spec is None:
                raise ValueError(f"unknown sensor: {name}")
            if not (spec.valid_min <= val <= spec.valid_max):
                raise ValueError(f"{name}={val} outside valid range [{spec.valid_min}, {spec.valid_max}] {spec.unit}")
        return v


class PredictRequest(BaseModel):
    window: list[MinuteReading] = Field(min_length=C.SLOPE_WINDOW, max_length=C.BUFFER_MINUTES * 4)
    model: str = Field(default="random_forest", pattern="^(random_forest|isolation_forest)$")

    @model_validator(mode="after")
    def check_order(self):
        ts = [r.timestamp for r in self.window]
        if ts != sorted(ts):
            raise ValueError("window must be sorted by timestamp ascending")
        return self


class PredictResponse(BaseModel):
    timestamp: datetime
    model: str
    score: float
    threshold: float
    is_anomaly: bool
    top_signal: str


class AlertOut(BaseModel):
    id: int
    ts: datetime
    model: str
    score: float
    threshold: float
    top_signal: str

    model_config = {"from_attributes": True}
