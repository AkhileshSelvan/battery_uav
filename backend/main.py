"""FastAPI Application Entrypoint for NASA Battery Predictive Intelligence Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.db.database import SessionLocal, init_db
from backend.routes.api import router, service


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        service.seed_database(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="NASA Battery Predictive Intelligence API",
    version="2.0.0",
    description="NASA PCoE Battery Intelligence: SoH, Capacity, RUL, Voltage, Current, Power, Energy, Temperature, EIS Impedance, Efficiency, Conformal UQ, SHAP & NLP.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
