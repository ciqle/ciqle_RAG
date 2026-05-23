"""APScheduler-based daily sync daemon."""
import sys
import signal
from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from loguru import logger


def run_sync_job():
    """Execute incremental sync — called by the scheduler."""
    logger.info(f"[Scheduler] Starting sync job at {datetime.now().isoformat()}")
    try:
        # Import here to avoid circular imports at module load time
        from src.config import settings
        from src.confluence.loader import ConfluenceLoader
        from src.indexing.chunker import ParentChildChunker
        from src.indexing.indexer import QdrantIndexer
        from src.indexing.sync_state import SyncStateDB

        loader = ConfluenceLoader(settings)
        chunker = ParentChildChunker(settings)
        indexer = QdrantIndexer(settings)
        db = SyncStateDB()

        try:
            indexer.ensure_collection()

            remote_summaries = loader.get_all_page_summaries()
            remote_ids = {s["id"] for s in remote_summaries}
            local_ids = db.get_all_page_ids()

            deleted = local_ids - remote_ids
            new_or_modified = [
                s for s in remote_summaries
                if db.get_page(s["id"]) is None
                or db.get_page(s["id"])["version"] < s["version"]
            ]

            logger.info(
                f"[Scheduler] Sync plan: {len(new_or_modified)} new/modified, "
                f"{len(deleted)} deleted"
            )

            for pid in deleted:
                indexer.delete_by_page_id(pid)
                db.delete_page(pid)
                logger.info(f"[Scheduler] Deleted page {pid}")

            errors = 0
            for s in new_or_modified:
                try:
                    page = loader.load_page(s["id"])
                    indexer.delete_by_page_id(page.page_id)
                    chunks = chunker.chunk_page(page)
                    if chunks:
                        indexer.index_chunks(chunks)
                    db.upsert_page(page.page_id, page.version, page.last_modified, page.title)
                except Exception as exc:
                    logger.error(f"[Scheduler] Failed to sync page {s['id']}: {exc}")
                    errors += 1

            stats = db.get_sync_stats()
            logger.info(
                f"[Scheduler] Sync complete. "
                f"total_pages={stats['total_pages']}, errors={errors}"
            )
        finally:
            db.close()

    except Exception as exc:
        logger.error(f"[Scheduler] Sync job failed: {exc}")


def start_scheduler(cron_expr: str = "0 2 * * *"):
    """Start the blocking APScheduler with the given cron expression."""
    logger.info(f"[Scheduler] Starting with cron: {cron_expr}")

    scheduler = BlockingScheduler(timezone="Asia/Shanghai")

    # Parse cron: "0 2 * * *" → minute=0, hour=2
    parts = cron_expr.strip().split()
    if len(parts) == 5:
        minute, hour, day, month, day_of_week = parts
        trigger = CronTrigger(
            minute=minute, hour=hour,
            day=day, month=month,
            day_of_week=day_of_week,
            timezone="Asia/Shanghai",
        )
    else:
        raise ValueError(f"Invalid cron expression: {cron_expr!r}")

    scheduler.add_job(run_sync_job, trigger, id="daily_sync", max_instances=1)

    # Run once immediately on startup for validation
    logger.info("[Scheduler] Running initial sync on startup…")
    run_sync_job()

    def _shutdown(sig, frame):
        logger.info("[Scheduler] Shutting down…")
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(f"[Scheduler] Daemon running. Next sync: {scheduler.get_jobs()[0].next_run_time}")
    scheduler.start()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    start_scheduler()
