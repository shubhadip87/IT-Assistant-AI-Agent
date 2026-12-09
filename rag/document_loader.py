"""Load knowledge-base articles from PDF, Markdown, Word, and plain-text files.

Every returned document carries the metadata needed for citations:
    source  - file name, e.g. "KB_Email_Configuration.pdf"
    ref_id  - article/section identifier
    title   - article / section title
    page    - 1-based page number for PDFs, None for other formats
"""
import logging
import re
from pathlib import Path

from config import KNOWLEDGE_BASE_PATH
from langchain_community.document_loaders import PyPDFLoader, TextLoader

logger = logging.getLogger(__name__)

# "KB-EML-004    I am not receiving emails in Outlook" followed by an "Issue" line. The table of
# contents does not match because its ID and title are on separate lines and no "Issue" follows.
_ARTICLE_HEADING = re.compile(r"^(KB-[A-Z]{2,5}-\d{3})[ \t]+(\S.*)\n(?=[ \t]*Issue\b)", re.M)
_PAGE_LABEL = re.compile(r"^\s*Page\s+\d+\s*$", re.M)
_SECTION_LINES = {"issue", "troubleshooting steps", "escalate when"}
_STEP_LINE = re.compile(r"^\d+\.\s")


def _clean_page_texts(pages: list[str]) -> list[str]:
    """Remove the running page header ("Example Corp ... | Page N") that repeats on every page."""
    firsts = [re.sub(r"\d+", "", (p.strip().splitlines() or [""])[0]).strip() for p in pages]
    header = firsts[0] if len(pages) > 1 and firsts[0] and all(f == firsts[0] for f in firsts) else None
    cleaned = []
    for page, first in zip(pages, firsts):
        text = page.strip()
        if header and first == header:
            text = text.split("\n", 1)[1] if "\n" in text else ""
        cleaned.append(_PAGE_LABEL.sub("", text).strip())
    return cleaned


def _unwrap(text: str) -> str:
    """Join PDF line-wraps inside a step/sentence while keeping steps and headings on their own line."""
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        starts_new = (
            not out or _STEP_LINE.match(line) or line.lower() in _SECTION_LINES
            or out[-1].lower() in _SECTION_LINES or out[-1].startswith("KB-")
        )
        # A short "Issue"/"Escalate when" body that wrapped belongs to the previous line.
        if starts_new:
            out.append(line)
        else:
            out[-1] += " " + line
    return "\n".join(out)


def _parse_pdf(path: Path) -> list[dict]:
    """Extract article records from a PDF, or one record per page as a fallback."""
    pages = _clean_page_texts([doc.page_content for doc in PyPDFLoader(str(path)).load()])
    if not any(pages):
        logger.warning("No extractable text in %s (scanned PDF?) - skipped", path.name)
        return []

    full, starts = "", []
    for number, text in enumerate(pages, 1):
        starts.append((len(full), number))
        full += text + "\n"

    def page_at(offset: int) -> int:
        """Find the PDF page containing a character offset in the joined text."""
        page = 1
        for start, number in starts:
            if start <= offset:
                page = number
        return page

    headings = list(_ARTICLE_HEADING.finditer(full))
    docs = []
    if headings:
        for i, match in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(full)
            body = _unwrap(full[match.start():end])
            docs.append({"source": path.name, "path": str(path), "ref_id": match.group(1),
                         "title": match.group(2).strip(), "page": page_at(match.start()), "text": body})
    else:
        # Generic PDF with no recognisable articles: one document per page.
        for number, text in enumerate(pages, 1):
            if text:
                docs.append({"source": path.name, "path": str(path), "ref_id": f"{path.stem}-p{number}",
                             "title": f"{path.stem} (page {number})", "page": number, "text": text})
    return docs


def _parse_markdown(path: Path, counters: dict) -> list[dict]:
    """Convert Markdown headings into separately citable article sections."""
    text = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()[0].page_content.strip()
    if not text:
        return []
    prefix = _id_prefix(path)
    h1 = re.search(r"^#\s+(.+)$", text, re.M)
    doc_title = h1.group(1).strip() if h1 else path.stem
    parts = re.split(r"^(?=##\s)", text, flags=re.M)
    sections = [p.strip() for p in parts if p.strip()]
    docs = []
    for section in sections:
        h2 = re.match(r"##\s+(.+)", section)
        title = f"{doc_title} - {h2.group(1).strip()}" if h2 else doc_title
        # The intro before the first "##" is only the H1 line; do not index a heading with no content.
        if not h2 and len(sections) > 1 and len(section.splitlines()) <= 1:
            continue
        ref_id = _next_ref_id(prefix, counters)
        docs.append({"source": path.name, "path": str(path), "ref_id": ref_id,
                     "title": title, "page": None, "text": section})
    return docs


def _id_prefix(path: Path) -> str:
    """Derive a short identifier prefix from a knowledge-base filename."""
    return re.split(r"[_\-\s]", path.stem)[0].upper() or "KB"


def _next_ref_id(prefix: str, counters: dict) -> str:
    """Return a unique, readable identifier for a non-PDF source document."""
    counters[prefix] = counters.get(prefix, 0) + 1
    return f"{prefix}-{counters[prefix]:02d}"


def _parse_text(path: Path, counters: dict) -> list[dict]:
    """Load a plain-text file as one citable document."""
    text = TextLoader(str(path), encoding="utf-8-sig", autodetect_encoding=True).load()[0].page_content.strip()
    if not text:
        return []
    prefix = _id_prefix(path)
    return [{
        "source": path.name,
        "path": str(path),
        "ref_id": _next_ref_id(prefix, counters),
        "title": path.stem,
        "page": None,
        "text": text,
    }]


def _parse_docx(path: Path, counters: dict) -> list[dict]:
    """Extract paragraphs and tables from a modern Word document."""
    from docx import Document as WordDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = WordDocument(str(path))
    blocks = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                blocks.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))

    text = "\n".join(blocks).strip()
    if not text:
        return []
    prefix = _id_prefix(path)
    title = document.core_properties.title or path.stem
    return [{
        "source": path.name,
        "path": str(path),
        "ref_id": _next_ref_id(prefix, counters),
        "title": title,
        "page": None,
        "text": text,
    }]


def load_documents() -> list[dict]:
    """Load supported files and reject missing or duplicate article identifiers."""
    root = Path(KNOWLEDGE_BASE_PATH)
    if not root.exists():
        raise FileNotFoundError(f"Knowledge base folder not found: {root}")
    docs, counters = [], {}
    supported_extensions = {".pdf", ".md", ".docx", ".txt"}
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in supported_extensions):
        try:
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                docs.extend(_parse_pdf(path))
            elif suffix == ".md":
                docs.extend(_parse_markdown(path, counters))
            elif suffix == ".docx":
                docs.extend(_parse_docx(path, counters))
            else:
                docs.extend(_parse_text(path, counters))
        except Exception:
            logger.exception("Could not read knowledge-base file %s", path)
    if not docs:
        formats = ", ".join(sorted(supported_extensions))
        raise ValueError(f"No supported knowledge articles ({formats}) found in {root}")
    seen = set()
    for doc in docs:
        if doc["ref_id"] in seen:
            raise ValueError(f"Duplicate knowledge-base article ID: {doc['ref_id']}")
        seen.add(doc["ref_id"])
    return docs


# Backwards-compatible name used by earlier versions of the project.
load_markdown_documents = load_documents
