"""Confluence page loader using atlassian-python-api."""
import re
import time
from dataclasses import dataclass
from typing import Optional

from atlassian import Confluence
from bs4 import BeautifulSoup
from loguru import logger
from tqdm import tqdm


@dataclass
class ConfluencePage:
    page_id: str
    title: str
    text: str           # cleaned plain text
    raw_html: str       # original HTML
    version: int
    last_modified: str  # ISO format
    url: str
    parent_id: Optional[str]
    breadcrumb: str     # "Ancestor1 > Ancestor2 > CurrentPage"
    space_key: str


def _clean_html(html: str) -> str:
    """Convert Confluence HTML storage format to clean plain text."""
    soup = BeautifulSoup(html, "lxml")

    # Remove unwanted tags entirely (no text kept)
    for tag in soup.find_all(["script", "style", "head"]):
        tag.decompose()

    # Remove Confluence structured macros but keep their text content
    for macro in soup.find_all("ac:structured-macro"):
        macro.unwrap()

    # Add newlines before headings so structure is preserved
    for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        heading.insert_before("\n")
        heading.insert_after("\n")

    text = soup.get_text(separator="\n")

    # Collapse 3+ consecutive blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _with_retry(fn, retries: int = 3, backoff: float = 1.0):
    """Call fn() with exponential backoff retry."""
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            if attempt == retries - 1:
                raise
            wait = backoff * (2 ** attempt)
            logger.warning(f"Attempt {attempt + 1} failed: {exc}. Retrying in {wait:.1f}s…")
            time.sleep(wait)


class ConfluenceLoader:
    def __init__(self, settings):
        self.settings = settings
        self.client = Confluence(
            url=settings.confluence_url,
            username=settings.confluence_email,
            password=settings.confluence_api_token,
            cloud=True,
        )
        self.space_key = settings.confluence_space_key
        logger.info(f"ConfluenceLoader connected to {settings.confluence_url}, space={self.space_key}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_all_page_summaries(self) -> list[dict]:
        """Lightweight fetch of {id, title, version, last_modified} for all pages."""
        summaries = []
        start = 0
        limit = 50
        logger.info("Fetching page summaries…")
        while True:
            batch = _with_retry(lambda s=start, l=limit: self.client.get_all_pages_from_space(
                self.space_key,
                start=s,
                limit=l,
                expand="version",
                status="current",
            ))
            if not batch:
                break
            for page in batch:
                summaries.append({
                    "id": page["id"],
                    "title": page["title"],
                    "version": page["version"]["number"],
                    "last_modified": page["version"]["when"],
                })
            logger.debug(f"  fetched {len(summaries)} summaries so far (batch size {len(batch)})")
            if len(batch) < limit:
                break
            start += limit
            time.sleep(0.1)
        logger.info(f"Total page summaries: {len(summaries)}")
        return summaries

    def load_all_pages(self) -> tuple[list["ConfluencePage"], list[dict]]:
        """Fetch all pages with full content.
        
        Returns:
            (pages, failed): list of loaded pages and list of failed page summaries.
        """
        summaries = self.get_all_page_summaries()
        pages: list[ConfluencePage] = []
        failed: list[dict] = []
        for s in tqdm(summaries, desc="Loading pages", unit="page"):
            try:
                page = _with_retry(lambda pid=s["id"]: self.load_page(pid))
                pages.append(page)
            except Exception as exc:
                logger.error(f"Failed to load page {s['id']} ({s['title']}): {exc}")
                failed.append(s)
        logger.info(f"Loaded {len(pages)} pages, {len(failed)} failed.")
        return pages, failed

    def load_page(self, page_id: str) -> "ConfluencePage":
        """Fetch a single page by ID with full content + ancestors."""
        data = _with_retry(lambda: self.client.get_page_by_id(
            page_id,
            expand="body.storage,version,ancestors",
        ))

        title = data["title"]
        raw_html = data.get("body", {}).get("storage", {}).get("value", "")
        text = _clean_html(raw_html)

        version = data["version"]["number"]
        last_modified = data["version"]["when"]

        # Build URL
        url = f"{self.settings.confluence_url}/pages/{page_id}"
        if "_links" in data and "webui" in data["_links"]:
            url = self.settings.confluence_url.rstrip("/") + data["_links"]["webui"]

        # Parent
        ancestors = data.get("ancestors", [])
        parent_id: Optional[str] = ancestors[-1]["id"] if ancestors else None

        # Breadcrumb: ancestors + current page
        breadcrumb_parts = [a["title"] for a in ancestors] + [title]
        breadcrumb = " > ".join(breadcrumb_parts)

        return ConfluencePage(
            page_id=page_id,
            title=title,
            text=text,
            raw_html=raw_html,
            version=version,
            last_modified=last_modified,
            url=url,
            parent_id=parent_id,
            breadcrumb=breadcrumb,
            space_key=self.space_key,
        )
