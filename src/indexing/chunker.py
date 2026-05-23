"""Parent-Child document chunker for Confluence pages."""
from dataclasses import dataclass
from uuid import uuid4

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from src.confluence.loader import ConfluencePage


@dataclass
class DocumentChunk:
    chunk_id: str       # uuid hex
    parent_id: str      # parent chunk's chunk_id ("self" if this IS the parent)
    chunk_type: str     # "parent" or "child"
    text: str
    page_id: str
    title: str
    url: str
    breadcrumb: str
    space_key: str
    last_modified: str


class ParentChildChunker:
    # character counts ≈ token counts * 1.2
    PARENT_CHUNK_SIZE = 1200
    PARENT_OVERLAP = 120
    CHILD_CHUNK_SIZE = 250
    CHILD_OVERLAP = 50

    def __init__(self, settings=None):
        # settings kept for future configurability
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.PARENT_CHUNK_SIZE,
            chunk_overlap=self.PARENT_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.CHILD_CHUNK_SIZE,
            chunk_overlap=self.CHILD_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )

    def chunk_page(self, page: ConfluencePage) -> list[DocumentChunk]:
        """
        Returns a flat list of parent + child chunks for one page.
        If the page text is shorter than PARENT_CHUNK_SIZE, a single parent
        chunk is produced (no children).
        """
        text = page.text.strip()
        if not text:
            logger.warning(f"Page {page.page_id} ({page.title!r}) has no text — skipping.")
            return []

        common = dict(
            page_id=page.page_id,
            title=page.title,
            url=page.url,
            breadcrumb=page.breadcrumb,
            space_key=page.space_key,
            last_modified=page.last_modified,
        )

        # Short page → single parent, no children
        if len(text) <= self.PARENT_CHUNK_SIZE:
            parent_id = uuid4().hex
            return [
                DocumentChunk(
                    chunk_id=parent_id,
                    parent_id=parent_id,
                    chunk_type="parent",
                    text=text,
                    **common,
                )
            ]

        parent_texts = self._parent_splitter.split_text(text)
        result: list[DocumentChunk] = []

        for p_text in parent_texts:
            p_id = uuid4().hex
            result.append(
                DocumentChunk(
                    chunk_id=p_id,
                    parent_id=p_id,
                    chunk_type="parent",
                    text=p_text,
                    **common,
                )
            )

            child_texts = self._child_splitter.split_text(p_text)
            for c_text in child_texts:
                result.append(
                    DocumentChunk(
                        chunk_id=uuid4().hex,
                        parent_id=p_id,
                        chunk_type="child",
                        text=c_text,
                        **common,
                    )
                )

        parents = sum(1 for c in result if c.chunk_type == "parent")
        children = sum(1 for c in result if c.chunk_type == "child")
        logger.debug(
            f"Chunked page {page.page_id} ({page.title!r}): "
            f"{parents} parents, {children} children"
        )
        return result
