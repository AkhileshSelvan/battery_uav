"""Pydantic request schemas for NASA Battery Intelligence FastAPI routes."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictCycleRequest(BaseModel):
    battery_id: str = Field(..., min_length=1, description="NASA battery ID (e.g. B0005)")
    horizon_cycles: int = Field(default=10, ge=5, le=30, description="Forecast horizon in cycles (5, 10, 20, or 30)")
    cycle_idx: int | None = Field(default=None, ge=1, description="Specific cycle index (defaults to latest)")
    step_index: int | None = Field(default=None, ge=0, description="Sample index within discharge cycle")
    required_energy_wh: float | None = Field(default=None, ge=0.0, description="Optional mission energy requirement (Wh)")


class PredictOperationalRequest(BaseModel):
    battery_id: str = Field(..., min_length=1)
    cycle_idx: int | None = Field(default=None, ge=1)
    step_index: int | None = Field(default=None, ge=0)
    override_features: dict[str, float] | None = Field(default=None)


class ExplanationRequest(BaseModel):
    category: str = Field(..., min_length=1)
    payload: dict
