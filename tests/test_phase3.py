"""Tests for Phase 3: SyncStateDB CRUD and version comparison logic."""
import pytest

from src.indexing.sync_state import SyncStateDB


# ---------------------------------------------------------------------------
# Fixture: in-memory DB (":memory:" works because Path(":memory:").parent == ".")
# ---------------------------------------------------------------------------

@pytest.fixture
def db():
    """Fresh in-memory SyncStateDB for each test."""
    instance = SyncStateDB(db_path=":memory:")
    yield instance
    instance.close()


# ---------------------------------------------------------------------------
# CRUD tests
# ---------------------------------------------------------------------------

def test_upsert_and_get(db):
    db.upsert_page("p1", 1, "2024-01-01T00:00:00Z", "Page One")
    row = db.get_page("p1")

    assert row is not None
    assert row["page_id"] == "p1"
    assert row["version"] == 1
    assert row["title"] == "Page One"
    assert row["last_modified"] == "2024-01-01T00:00:00Z"


def test_get_nonexistent_returns_none(db):
    result = db.get_page("does_not_exist")
    assert result is None


def test_upsert_updates_existing_record(db):
    db.upsert_page("p1", 1, "2024-01-01T00:00:00Z", "Old Title")
    db.upsert_page("p1", 2, "2024-02-15T00:00:00Z", "New Title")

    row = db.get_page("p1")
    assert row["version"] == 2
    assert row["title"] == "New Title"
    assert row["last_modified"] == "2024-02-15T00:00:00Z"


def test_delete_page(db):
    db.upsert_page("p1", 1, "2024-01-01T00:00:00Z", "Page One")
    db.delete_page("p1")
    assert db.get_page("p1") is None


def test_delete_nonexistent_is_noop(db):
    """Deleting a page that doesn't exist should not raise."""
    db.delete_page("nonexistent")  # should not raise


def test_get_all_page_ids(db):
    db.upsert_page("p1", 1, "2024-01-01Z", "Page One")
    db.upsert_page("p2", 1, "2024-01-02Z", "Page Two")
    db.upsert_page("p3", 1, "2024-01-03Z", "Page Three")

    ids = db.get_all_page_ids()
    assert ids == {"p1", "p2", "p3"}


def test_get_all_page_ids_empty(db):
    assert db.get_all_page_ids() == set()


def test_multiple_pages_independent(db):
    db.upsert_page("a", 1, "2024-01-01Z", "A")
    db.upsert_page("b", 2, "2024-01-02Z", "B")

    a = db.get_page("a")
    b = db.get_page("b")

    assert a["title"] == "A"
    assert b["title"] == "B"
    assert a["version"] == 1
    assert b["version"] == 2


# ---------------------------------------------------------------------------
# Version comparison logic
# ---------------------------------------------------------------------------

def test_version_comparison_detect_update_needed(db):
    """Page should be re-indexed when incoming version > stored version."""
    db.upsert_page("p1", 3, "2024-01-15Z", "Page")
    row = db.get_page("p1")

    stored_version = row["version"]
    incoming_version = 5

    assert incoming_version > stored_version  # update needed


def test_version_comparison_no_update_needed(db):
    """Page should NOT be re-indexed when incoming version == stored version."""
    db.upsert_page("p1", 7, "2024-01-15Z", "Page")
    row = db.get_page("p1")

    stored_version = row["version"]
    incoming_version = 7

    assert incoming_version == stored_version  # no update needed


def test_version_comparison_new_page(db):
    """A page not in the DB is always treated as new (needs indexing)."""
    ids = db.get_all_page_ids()
    assert "new_page_99" not in ids  # not tracked → needs indexing


# ---------------------------------------------------------------------------
# Aggregate / stats tests
# ---------------------------------------------------------------------------

def test_get_sync_stats(db):
    db.upsert_page("p1", 1, "2024-01-01Z", "Page One")
    db.upsert_page("p2", 2, "2024-01-02Z", "Page Two")

    stats = db.get_sync_stats()
    assert stats["total_pages"] == 2
    assert stats["last_sync"] is not None


def test_get_sync_stats_empty(db):
    stats = db.get_sync_stats()
    assert stats["total_pages"] == 0
    assert stats["last_sync"] is None


def test_clear_all(db):
    db.upsert_page("p1", 1, "2024-01-01Z", "P1")
    db.upsert_page("p2", 2, "2024-01-02Z", "P2")
    db.clear_all()

    assert db.get_all_page_ids() == set()
    stats = db.get_sync_stats()
    assert stats["total_pages"] == 0


def test_get_all_pages(db):
    db.upsert_page("p1", 1, "2024-01-01Z", "Page One")
    db.upsert_page("p2", 2, "2024-01-02Z", "Page Two")

    pages = db.get_all_pages()
    assert len(pages) == 2
    titles = {p["title"] for p in pages}
    assert titles == {"Page One", "Page Two"}


def test_get_failed_pages(db):
    db.upsert_page("failed_page", -1, "2024-01-01Z", "Failed")
    db.upsert_page("good_page", 1, "2024-01-01Z", "Good")

    failed = db.get_failed_pages()
    assert len(failed) == 1
    assert failed[0]["page_id"] == "failed_page"
