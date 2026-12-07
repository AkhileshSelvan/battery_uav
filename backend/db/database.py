"""Database engine & session management for the NASA Battery Intelligence Platform."""

from __future__ import annotations

import os
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.utils.config import load_config, resolve_path


def get_database_url() -> str:
    config = load_config()
    env_var = config["database"]["postgres_env_var"]
    url = os.environ.get(env_var)
    if url:
        return url
    sqlite_rel = config["database"]["default_sqlite_url"].replace("sqlite:///", "")
    sqlite_abs = resolve_path(sqlite_rel)
    sqlite_abs.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{sqlite_abs.as_posix()}"


DATABASE_URL = get_database_url()
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db() -> None:
    from backend.db import models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
