"""SQLite storage for VisualOcean V4 assets."""

from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing
from itertools import groupby
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "v4_assets.sqlite"
ASSETS_ROOT = Path(os.environ.get("VISUALOCEAN_ASSETS_ROOT") or (Path(__file__).resolve().parent.parent / "v4_assets"))
STAGING_ROOT = Path(os.environ.get("VISUALOCEAN_STAGING_ROOT") or (Path(__file__).resolve().parent.parent / "v4_staging"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY,
    reality_frame TEXT NOT NULL,
    source_medium TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_ref TEXT,
    local_path TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    file_bytes INTEGER,
    sha256 TEXT,
    dhash64 TEXT,
    blur_score REAL,
    brightness_mean REAL,
    brightness_std REAL,
    aspect_ratio REAL,
    caption TEXT,
    object_tags TEXT,
    prefilter_status TEXT DEFAULT 'kept',
    assigned_pool_id TEXT,
    gemini_status TEXT DEFAULT 'pending_gemini_review',
    gemini_notes TEXT,
    gpt_status TEXT DEFAULT 'pending_gpt_review',
    gpt_notes TEXT,
    final_review_status TEXT DEFAULT 'pending',
    created_at TEXT
);
"""
_INDEX_COLUMNS = (
    "source_medium", "source_name", "sha256", "dhash64", "prefilter_status",
    "assigned_pool_id", "final_review_status",
)
_SUMMARY_COLUMNS = ("source_medium", "source_name", "reality_frame")
_ASSET_COLUMNS = frozenset(
    line.strip().split()[0] for line in _SCHEMA.splitlines() if line.startswith("    ")
)


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path, timeout=60)
    try:
        connection.execute("PRAGMA busy_timeout=60000")
        connection.execute("PRAGMA synchronous=NORMAL")
    except BaseException:
        connection.close()
        raise
    return connection


def _retry_locked(operation):
    for attempt in range(3):
        try:
            return operation()
        except sqlite3.OperationalError as error:
            result_code = getattr(error, "sqlite_errorcode", 0) & 0xFF
            if attempt == 2 or result_code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            time.sleep(0.2 * 2**attempt)


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize the schema and persist WAL journal mode."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    def initialize() -> None:
        with closing(_connect(db_path)) as connection:
            journal_mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if journal_mode != "wal":
                raise RuntimeError(f"SQLite could not enable WAL mode at {db_path}: {journal_mode}")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(_SCHEMA)
                for column in _INDEX_COLUMNS:
                    connection.execute(f"CREATE INDEX IF NOT EXISTS idx_assets_{column} ON assets ({column})")

    _retry_locked(initialize)


class AssetDB:
    """Use one SQLite connection per operation so an instance can be shared across threads."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def load_existing_keys(self) -> tuple[set[str], set[str], set[str]]:
        asset_ids, sha256s, dhash64s = set(), set(), set()
        with closing(_connect(self.db_path)) as connection:
            for asset_id, sha256, dhash64 in connection.execute("SELECT asset_id, sha256, dhash64 FROM assets"):
                asset_ids.add(asset_id)
                if sha256:
                    sha256s.add(sha256)
                if dhash64:
                    dhash64s.add(dhash64)
        return asset_ids, sha256s, dhash64s

    def insert_batch(self, rows: list[dict]) -> int:
        """Commit a batch atomically, retaining column defaults when a key is omitted."""
        if not rows:
            return 0
        for row in rows:
            unknown = row.keys() - _ASSET_COLUMNS
            if unknown:
                raise ValueError(f"Unknown asset columns: {sorted(unknown)}")
            if not row.get("asset_id"):
                raise ValueError("Each asset row requires a nonempty asset_id")

        # Preserve input order for repeated asset IDs even when rows omit different columns.
        batches = [(columns, list(group)) for columns, group in groupby(rows, key=lambda row: tuple(sorted(row)))]

        def insert() -> int:
            with closing(_connect(self.db_path)) as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                for columns, batch in batches:
                    names = ", ".join(columns)
                    placeholders = ", ".join(f":{column}" for column in columns)
                    connection.executemany(f"INSERT OR IGNORE INTO assets ({names}) VALUES ({placeholders})", batch)
                return connection.total_changes

        return _retry_locked(insert)

    def count_by_source(self, source_name: str) -> int:
        with closing(_connect(self.db_path)) as connection:
            return connection.execute("SELECT COUNT(*) FROM assets WHERE source_name = ?", (source_name,)).fetchone()[0]

    def source_rows(self, source_name: str) -> list[tuple[str, str, str | None]]:
        """Return IDs, media and tags for restoring source-specific quotas."""
        with closing(_connect(self.db_path)) as connection:
            return connection.execute(
                "SELECT asset_id, source_medium, object_tags FROM assets WHERE source_name = ?", (source_name,)
            ).fetchall()

    def summary(self) -> dict:
        with closing(_connect(self.db_path)) as connection, connection:
            connection.execute("BEGIN")
            return {
                f"by_{column}": dict(connection.execute(
                    f"SELECT {column}, COUNT(*) FROM assets GROUP BY {column} ORDER BY {column}"
                ))
                for column in _SUMMARY_COLUMNS
            }
