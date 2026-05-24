"""CLI entry point for the Confluence → Qdrant ingestion pipeline."""
import sys
import time

import click
from loguru import logger


def _setup_logging(verbose: bool = False) -> None:
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(sys.stderr, level=level, colorize=True,
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")


@click.group()
@click.option("--verbose", "-v", is_flag=True, default=False, help="Enable debug logging")
@click.pass_context
def cli(ctx, verbose):
    """Confluence RAG ingestion pipeline."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _setup_logging(verbose)


@cli.command()
@click.option("--full", is_flag=True, default=False,
              help="Force full rebuild (drop existing data and reimport everything)")
@click.pass_context
def ingest(ctx, full):
    """Full import of all Confluence pages into Qdrant."""
    _setup_logging(ctx.obj.get("verbose", False))

    from src.config import settings
    from src.confluence.loader import ConfluenceLoader
    from src.indexing.chunker import ParentChildChunker
    from src.indexing.indexer import QdrantIndexer
    from src.indexing.sync_state import SyncStateDB

    t0 = time.time()

    loader = ConfluenceLoader(settings)
    chunker = ParentChildChunker(settings)
    indexer = QdrantIndexer(settings)
    db = SyncStateDB()

    try:
        if full:
            click.echo("⚠️  Full rebuild requested — dropping existing data…")
            indexer.drop_collection()
            db.clear_all()

        indexer.ensure_collection()

        pages, failed = loader.load_all_pages()
        click.echo(f"📄 Loaded {len(pages)} pages from Confluence ({len(failed)} failed).")

        total_parents = 0
        total_children = 0

        for page in pages:
            chunks = chunker.chunk_page(page)
            if not chunks:
                continue

            parents = [c for c in chunks if c.chunk_type == "parent"]
            children = [c for c in chunks if c.chunk_type == "child"]
            total_parents += len(parents)
            total_children += len(children)

            indexer.index_chunks(chunks)
            db.upsert_page(page.page_id, page.version, page.last_modified, page.title)

        elapsed = time.time() - t0
        info = indexer.get_collection_info()

        click.echo(
            f"\n✅ Ingest complete in {elapsed:.1f}s\n"
            f"   Pages loaded:  {len(pages)}\n"
            f"   Pages failed:  {len(failed)}\n"
            f"   Parents:       {total_parents}\n"
            f"   Children:      {total_children}\n"
            f"   Qdrant points: {info['points_count']}"
        )

        if failed:
            click.echo(f"\n⚠️  {len(failed)} pages could not be loaded:", err=True)
            for f in failed:
                click.echo(f"   - [{f['id']}] {f['title']}", err=True)
            sys.exit(1)

    finally:
        db.close()


@cli.command()
@click.pass_context
def sync(ctx):
    """Incremental sync: detect new/modified/deleted pages and update Qdrant."""
    _setup_logging(ctx.obj.get("verbose", False))

    from src.config import settings
    from src.confluence.loader import ConfluenceLoader
    from src.indexing.chunker import ParentChildChunker
    from src.indexing.indexer import QdrantIndexer
    from src.indexing.sync_state import SyncStateDB

    t0 = time.time()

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
        new_or_modified = []
        for s in remote_summaries:
            existing = db.get_page(s["id"])
            if existing is None or existing["version"] < s["version"]:
                new_or_modified.append(s)

        click.echo(
            f"Sync plan: {len(new_or_modified)} new/modified, "
            f"{len(deleted)} deleted, {len(remote_ids) - len(new_or_modified)} unchanged."
        )

        # Delete removed pages
        for pid in deleted:
            indexer.delete_by_page_id(pid)
            db.delete_page(pid)
            logger.info(f"Deleted page {pid}")

        # Re-index new/modified pages
        sync_errors = []
        for s in new_or_modified:
            try:
                page = loader.load_page(s["id"])
                # Remove old vectors first (no-op if new)
                indexer.delete_by_page_id(page.page_id)
                chunks = chunker.chunk_page(page)
                if chunks:
                    indexer.index_chunks(chunks)
                db.upsert_page(page.page_id, page.version, page.last_modified, page.title)
                logger.info(f"Synced page {page.page_id} ({page.title!r})")
            except Exception as exc:
                logger.error(f"Failed to sync page {s['id']}: {exc}")
                sync_errors.append(s)

        elapsed = time.time() - t0
        stats = db.get_sync_stats()
        info = indexer.get_collection_info()
        click.echo(
            f"\n✅ Sync complete in {elapsed:.1f}s\n"
            f"   Total indexed pages: {stats['total_pages']}\n"
            f"   Sync errors:         {len(sync_errors)}\n"
            f"   Qdrant points:       {info['points_count']}"
        )

        if sync_errors:
            sys.exit(1)

    finally:
        db.close()


@cli.command()
@click.option("--cron", default=None, help="Cron expression (default: from settings)")
@click.pass_context
def scheduler(ctx, cron):
    """Start the APScheduler daemon for daily incremental sync."""
    _setup_logging(ctx.obj.get("verbose", False))
    import sys
    sys.path.insert(0, ".")
    from src.config import settings
    from scheduler.daily_sync import start_scheduler
    cron_expr = cron or settings.sync_cron
    click.echo(f"Starting scheduler with cron: {cron_expr}")
    start_scheduler(cron_expr)


@cli.command()
@click.pass_context
def status(ctx):
    """Show current sync status and Qdrant collection info."""
    _setup_logging(ctx.obj.get("verbose", False))
    from src.config import settings
    from src.indexing.sync_state import SyncStateDB
    from src.indexing.indexer import QdrantIndexer

    db = SyncStateDB()
    try:
        stats = db.get_sync_stats()
        pages = db.get_all_pages()
    finally:
        db.close()

    indexer = QdrantIndexer(settings)
    try:
        info = indexer.get_collection_info()
        qdrant_ok = True
    except Exception as e:
        info = {"points_count": "N/A", "status": str(e)}
        qdrant_ok = False

    click.echo("=== RAG Sync Status ===")
    click.echo(f"Indexed pages:  {stats['total_pages']}")
    click.echo(f"Last sync:      {stats['last_sync'] or 'Never'}")
    click.echo(f"Qdrant points:  {info['points_count']}")
    click.echo(f"Qdrant status:  {'OK' if qdrant_ok else 'ERROR'}")
    if pages:
        click.echo(f"\nRecent pages (last 5):")
        for p in pages[:5]:
            click.echo(f"  [{p['page_id']}] {p['title']} (v{p['version']}, {p['updated_at']})")


@cli.command()
@click.argument("question")
@click.option("--top-k", default=5, help="Number of results after re-ranking")
@click.option("--search-only", is_flag=True, help="Only search, no LLM generation")
@click.pass_context
def query(ctx, question, top_k, search_only):
    """Query the RAG system with a question."""
    _setup_logging(ctx.obj.get("verbose", False))
    from src.rag.chain import RAGChain

    chain = RAGChain()

    if search_only:
        results = chain.search_only(question, top_k=top_k)
        click.echo(f"\n🔍 Search results for: {question!r}\n")
        for i, r in enumerate(results, 1):
            click.echo(f"[{i}] {r.title} (score={r.score:.4f})")
            click.echo(f"    {r.url}")
            click.echo(f"    {r.text[:200]}…\n")
    else:
        response = chain.query(question, top_k=top_k)
        click.echo(f"\n💬 Answer:\n{response.answer}\n")
        click.echo(f"\n📚 Sources ({len(response.sources)}):")
        for s in response.sources:
            click.echo(f"  - {s['title']} ({s['url']})")


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True, help="Bind host")
@click.option("--port", default=8000, type=int, show_default=True, help="FastAPI port")
@click.option("--gradio-port", default=7860, type=int, show_default=True, help="Gradio port")
@click.option("--no-gradio", is_flag=True, default=False, help="Start only FastAPI, skip Gradio")
@click.option("--reload", is_flag=True, default=False, help="Enable uvicorn auto-reload")
@click.pass_context
def serve(ctx, host, port, gradio_port, no_gradio, reload):
    """Start FastAPI API server (+ optional Gradio UI)."""
    _setup_logging(ctx.obj.get("verbose", False))
    import threading
    import uvicorn

    if not no_gradio:
        from src.ui.gradio_app import launch_demo

        def _run_gradio():
            launch_demo(share=False, port=gradio_port)

        t = threading.Thread(target=_run_gradio, daemon=True)
        t.start()
        click.echo(f"🎨 Gradio UI starting on http://{host}:{gradio_port}")

    click.echo(f"🚀 FastAPI starting on http://{host}:{port}")
    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    cli()
