"""SQLAlchemy ORM models for NASA Battery Intelligence Platform."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BatteryInfo(Base):
    __tablename__ = "batteries"

    battery_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_source: Mapped[str] = mapped_column(String(32), default="nasa_pcoe")
    split: Mapped[str] = mapped_column(String(16), index=True)
    chemistry: Mapped[str] = mapped_column(String(64), default="Li-ion 18650")
    nominal_capacity_ah: Mapped[float] = mapped_column(Float, default=2.0)
    initial_capacity_ah: Mapped[float] = mapped_column(Float)
    latest_soh_nominal_pct: Mapped[float] = mapped_column(Float)
    latest_soh_initial_pct: Mapped[float] = mapped_column(Float)
    is_censored: Mapped[bool] = mapped_column(Boolean, default=True)
    is_crashed_cohort: Mapped[bool] = mapped_column(Boolean, default=False)
    ambient_temp_c: Mapped[float] = mapped_column(Float)


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    battery_id: Mapped[str] = mapped_column(String(32), index=True)
    prediction_type: Mapped[str] = mapped_column(String(32), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    horizon_value: Mapped[float] = mapped_column(Float)
    horizon_unit: Mapped[str] = mapped_column(String(32))
    predicted_value: Mapped[float] = mapped_column(Float)
    lower_bound: Mapped[float | None] = mapped_column(Float, nullable=True)
    upper_bound: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    explanation_text: Mapped[str | None] = mapped_column(Text, nullable=True)


class AnomalyRecord(Base):
    __tablename__ = "anomaly_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    battery_id: Mapped[str] = mapped_column(String(32), index=True)
    category: Mapped[str] = mapped_column(String(64))
    severity: Mapped[str] = mapped_column(String(32))
    code: Mapped[str] = mapped_column(String(64))
    detail: Mapped[str] = mapped_column(Text)
    statistical_score: Mapped[float | None] = mapped_column(Float, nullable=True)


class MaintenanceRecord(Base):
    __tablename__ = "maintenance_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    battery_id: Mapped[str] = mapped_column(String(32), index=True)
    maintenance_status: Mapped[str] = mapped_column(String(64))
    readiness_status: Mapped[str] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(Text)
    suggested_action: Mapped[str] = mapped_column(Text)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_key: Mapped[str] = mapped_column(String(32), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    trained_at: Mapped[str] = mapped_column(String(64))
    test_mae: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_rmse: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_r2: Mapped[float | None] = mapped_column(Float, nullable=True)
    conformal_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
