"""Utility functions for PostgreSQL database connection using SQLAlchemy.

This module defines a `create_engine` helper that reads the database URL from the
environment variable `DATABASE_URL`. The engine is configured with
`pool_pre_ping=True` to keep connections healthy. A lightweight `SessionLocal`
factory is also exposed for dependency injection in FastAPI.

If the database URL is not provided, the module falls back to an in‑memory SQLite
instance. This makes the code work for quick demos or unit tests without a
running Postgres server.
"""

from __future__ import annotations

import os
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

# Read database URL from environment or fallback to SQLite
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///:memory:")

# The engine is created at import time; keep it cached
engine = create_engine(DATABASE_URL, future=True, pool_pre_ping=True)
# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and ensure it gets closed.

    FastAPI can use this as a dependency via `Depends(get_db)`.
    """
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Export Base for declarative models if needed
from sqlalchemy.orm import declarative_base

Base = declarative_base()

# Simple version of a check to create any tables if they exist in Base
if hasattr(Base, "metadata"):
    Base.metadata.create_all(bind=engine)
