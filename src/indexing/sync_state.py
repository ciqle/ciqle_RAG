"""SQLite-backed sync state for incremental Confluence synchronisation."""
import sqlite3
from pathlib import Path
from typing import Optional

from loguru import logger


class SyncStateDB:
    """Record indexed page state for incremental sync."""

    _DDL = """
    CREATE TABLE IF NOT EXISTS sync_state (
        page_id       TEXT PRIMARY KEY,
        version       INTEGER,
        last_modified TEXT,
        title         TEXT,
        indexed_at    TEXT DEFAULT (datetime('now')),
        updated_at    TEXT DEFAULT (datetime('now'))
    );
    """

    def __init__(self, db_path: str = "data/sync_state.db"):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(self._DDL)
        self._conn.commit()
        logger.debug(f"SyncStateDB opened at {path}")

    def upsert_page(self, page_id: str, version: int, last_modified: str, title: str) -> None:
        self._conn.execute(
            """
            INSERT INTO sync_state (page_id, version, last_modified, title, updated_at)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(page_id) DO UPDATE SET
                version       = excluded.version,
                last_modified = excluded.last_modified,
                title         = excluded.title,
                updated_at    = excluded.updated_at
            """,
            (page_id, version, last_modified, title),
        )
        self._conn.commit()

    def get_page(self, page_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM sync_state WHERE page_id = ?", (page_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_all_page_ids(self) -> set[str]:
        rows = self._conn.execute("SELECT page_id FROM sync_state").fetchall()
        return {row["page_id"] for row in rows}

    def delete_page(self, page_id: str) -> None:
        self._conn.execute("DELETE FROM sync_state WHERE page_id = ?", (page_id,))
        self._conn.commit()

    def get_sync_stats(self) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*) as total, MAX(updated_at) as last_sync FROM sync_state"
        ).fetchone()
        return {"total_pages": row["total"], "last_sync": row["last_sync"]}

    def clear_all(self) -> None:
        """Delete all records (used for full rebuild)."""
        self._conn.execute("DELETE FROM sync_state")
        self._conn.commit()
        logger.info("SyncStateDB cleared.")

    def get_all_pages(self) -> list[dict]:
        """Return all tracked pages as a list of dicts."""
        rows = self._conn.execute(
            "SELECT * FROM sync_state ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def get_failed_pages(self) -> list[dict]:
        """Return pages that have never been successfully indexed (version = -1 marker)."""
        rows = self._conn.execute(
            "SELECT * FROM sync_state WHERE version = -1"
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self._conn.close()
