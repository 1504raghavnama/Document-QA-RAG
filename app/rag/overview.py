"""Document-level context: titles, page headings, an outline chunk, and overview-question detection.

Plain top-k retrieval fails on questions about the document as a whole
("what is the name of this unit?", "which topics does it cover?"):
the title is one short line on page 1 and the topics are spread over every page.
This module gives every chunk its document title + page heading, and adds one
outline chunk per document that overview questions are routed to.
"""

import re

from app.models.document import DocumentChunk, DocumentPage

TITLE_MAX_CHARS = 120
HEADING_MAX_CHARS = 100
OUTLINE_MAX_CHARS = 6000  # keeps the outline well inside the embedding input limit
OUTLINE_PAGE_NUMBER = 0  # outline is not a real page; the UI shows it as "outline"

# Bullet glyphs and OCR noise that often start a slide line
_LEADING_NOISE = re.compile(r"^[\s•●▪■◦\-–—*¢>»]+")

# Questions about the document as a whole rather than one fact inside it
_OVERVIEW_PATTERNS = [
    r"\b(name|title|heading)\b.*\b(unit|document|doc|chapter|module|lecture|file|pdf|ppt|presentation|deck|slides?|notes?|book|paper|report)\b",
    r"\b(unit|document|chapter|module|lecture|file|pdf|ppt|presentation|deck|slides?|notes?|paper|report)\b.*\b(name|title|called)\b",
    r"\b(topics?|contents?|outline|syllabus|overview|agenda)\b",
    r"\bsummar(y|ise|ize)\b",
    r"\bwhat\b.*\b(is|are)\b.*\b(this|the|these)\b.*\babout\b",
    r"\bwhat\b.*\b(does|do)\b.*\b(cover|include|discuss|contain)\b",
    r"\bmain (points|ideas|concepts)\b",
]
_OVERVIEW_RE = re.compile("|".join(f"(?:{p})" for p in _OVERVIEW_PATTERNS), re.IGNORECASE)


def is_overview_question(question: str) -> bool:
    """True for questions about the whole document (its name, topics, summary)."""
    return bool(_OVERVIEW_RE.search(question))


def _clean_lines(text: str) -> list[str]:
    lines = (_LEADING_NOISE.sub("", line).strip() for line in text.splitlines())
    return [line for line in lines if line]


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def document_title(pages: list[DocumentPage]) -> str:
    """Title = the opening lines of the first page (title slide / cover / heading)."""
    if not pages:
        return ""
    parts: list[str] = []
    for line in _clean_lines(pages[0].text):
        # Stop at the first line that would push the title past the limit
        if parts and len(" ".join(parts + [line])) > TITLE_MAX_CHARS:
            break
        parts.append(line)
    return _shorten(" ".join(parts), TITLE_MAX_CHARS)


def page_heading(page: DocumentPage) -> str:
    """Heading = first non-empty line of the page (slide title, section heading)."""
    lines = _clean_lines(page.text)
    return _shorten(lines[0], HEADING_MAX_CHARS) if lines else ""


def chunk_context(title: str, heading: str) -> str:
    """Short 'Title > Heading' label prepended to a chunk for embedding and search."""
    if heading and heading.lower() not in title.lower():
        return f"{title} > {heading}" if title else heading
    return title


def build_outline_chunk(document_name: str, title: str, pages: list[DocumentPage]) -> DocumentChunk:
    """One chunk listing the title and each page's heading (consecutive repeats merged)."""
    # Group consecutive pages sharing a heading: "p. 2-5: Review of CNN"
    groups: list[list] = []  # [first_page, last_page, heading]
    for page in pages[1:] if len(pages) > 1 else pages:
        heading = page_heading(page)
        if not heading:
            continue
        if groups and groups[-1][2].lower() == heading.lower():
            groups[-1][1] = page.page_number
        else:
            groups.append([page.page_number, page.page_number, heading])

    lines = [f"Document outline of '{document_name}'.", f"Title: {title or document_name}", "Topics by page:"]
    for first, last, heading in groups:
        pages_label = f"p. {first}" if first == last else f"p. {first}-{last}"
        lines.append(f"- {pages_label}: {heading}")

    text = "\n".join(lines)
    if len(text) > OUTLINE_MAX_CHARS:
        text = text[:OUTLINE_MAX_CHARS].rsplit("\n", 1)[0] + "\n- …"

    return DocumentChunk(
        chunk_id=f"{document_name}-outline",
        document_name=document_name,
        page_number=OUTLINE_PAGE_NUMBER,
        text=text,
        context=title,
        kind="outline",
    )


def add_document_context(chunks: list[DocumentChunk], pages: list[DocumentPage]) -> list[DocumentChunk]:
    """Return chunks with their 'title > page heading' context filled in."""
    title = document_title(pages)
    headings = {page.page_number: page_heading(page) for page in pages}
    return [
        chunk.model_copy(update={"context": chunk_context(title, headings.get(chunk.page_number, ""))})
        for chunk in chunks
    ]
