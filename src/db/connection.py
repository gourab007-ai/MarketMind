"""
MarketMind Database Connection & Session Management
"""

import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker
from src.config import DATABASE_URL
from src.db.models import Base
from loguru import logger

_engine = None


def get_engine(db_url: str = None):
    """Create and return a SQLAlchemy engine (singleton for default URL)."""
    global _engine
    if db_url is None and _engine is not None:
        return _engine

    url = db_url or os.getenv("DATABASE_URL", DATABASE_URL)
    kwargs = {
        "echo": False,
    }
    if url.startswith("sqlite"):
        from sqlalchemy.pool import StaticPool
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 10
        kwargs["pool_pre_ping"] = True

    engine = create_engine(url, **kwargs)
    if db_url is None:
        _engine = engine
    return engine


def get_session(engine=None):
    """Create and return a new database session."""
    if engine is None:
        engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()


def init_database(engine=None):
    """Create all tables defined in models.py and apply additive column updates."""
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)

    inspector = inspect(engine)
    if inspector.has_table("earnings_calls"):
        existing_cols = {col["name"] for col in inspector.get_columns("earnings_calls")}
        migrations = [
            ("date_source", "VARCHAR(50) DEFAULT 'unresolved'"),
            ("date_verification_status", "VARCHAR(50) DEFAULT 'unresolved'"),
        ]
        with engine.begin() as conn:
            for col_name, col_ddl in migrations:
                if col_name not in existing_cols:
                    conn.execute(text(f"ALTER TABLE earnings_calls ADD COLUMN {col_name} {col_ddl}"))
                    logger.info(f"Added column earnings_calls.{col_name}")

    logger.info("Database tables initialized.")


def test_connection(db_url: str = None):
    """Test database connectivity."""
    try:
        engine = get_engine(db_url)
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            row = result.fetchone()
            if row and row[0] == 1:
                logger.info("Database connection verified.")
                return True
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return False
