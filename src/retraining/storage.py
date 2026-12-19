import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from retraining.config import Settings


@contextmanager
def connect(settings: Settings) -> Iterator[sqlite3.Connection]:
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(settings.database, timeout=30)
    db.row_factory = sqlite3.Row

    try:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                version_a TEXT NOT NULL,
                version_b TEXT NOT NULL,
                traffic_b INTEGER NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                request_id TEXT PRIMARY KEY,
                experiment_id TEXT,
                user_id TEXT NOT NULL,
                arm TEXT NOT NULL,
                version TEXT NOT NULL,
                features TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                created_at TEXT NOT NULL,
                target INTEGER,
                UNIQUE (experiment_id, user_id)
            );
        """)

        with db:
            yield db
    finally:
        db.close()


def active_experiment(db: sqlite3.Connection) -> sqlite3.Row | None:
    row: sqlite3.Row | None = db.execute(
        'SELECT * FROM experiments WHERE status = ?', ('active',)
    ).fetchone()
    return row
