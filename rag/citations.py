"""Citation formatting and source validation for retrieved knowledge documents."""
import re
from pathlib import PureWindowsPath

from langchain_core.messages import ToolMessage

_CITATION_SHAPE = re.compile(r"\[((?:KB|[A-Z]{2,10})-(?:[A-Z]{2,5}-)?\d{2,3})\]")
_FILE_CITATION = re.compile(
    r"\[((?:[A-Za-z0-9 _().-]+\.[A-Za-z0-9]{1,8})(?:\s*,\s*[A-Za-z0-9 _().-]+\.[A-Za-z0-9]{1,8})*)\]"
)
_NO_KB_COVERAGE = re.compile(
    r"\b(?:does not|doesn't|do not|don't)\s+have\b[^.!?]{0,60}"
    r"\b(?:article|entry|guidance|information|coverage)\b"
    r"|\bno\s+(?:specific\s+|relevant\s+|direct\s+)?"
    r"(?:article|entry|guidance|information|coverage)\b",
    re.I,
)


def source_filename(source: str) -> str:
    """Return a readable basename for either POSIX or Windows source paths."""
    normalized = (source or "unknown").replace("\\", "/")
    return PureWindowsPath(normalized).name


def turn_messages(messages: list) -> list:
    """Return messages produced after the latest user message."""
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "type", "") == "human":
            return list(messages[i + 1:])
    return list(messages)


def collect_turn_sources(turn: list) -> list[dict]:
    """Collect retrieved chunks, keeping the highest-scoring copy of each article."""
    best: dict[str, dict] = {}
    for message in turn:
        if isinstance(message, ToolMessage) and getattr(message, "name", None) == "knowledge_search":
            for source in (getattr(message, "artifact", None) or []):
                if isinstance(source, dict) and source.get("ref_id"):
                    old = best.get(source["ref_id"])
                    if old is None or source.get("score", 0) > old.get("score", 0):
                        best[source["ref_id"]] = source
    return sorted(best.values(), key=lambda source: source.get("score", 0), reverse=True)


def answer_indicates_no_kb_coverage(answer: str) -> bool:
    """Return whether the answer explicitly says the knowledge base lacks an article."""
    return bool(_NO_KB_COVERAGE.search(answer or ""))


def _citation_filenames(text: str) -> list[tuple[int, str]]:
    """Find source filenames inside square-bracket citations."""
    found = []
    for match in _FILE_CITATION.finditer(text or ""):
        for filename in match.group(1).split(","):
            found.append((match.start(), filename.strip()))
    return found


def extract_citation_ids(text: str, allowed: set[str] | None = None) -> list[str]:
    """Return citation identifiers or allowed source filenames in order of appearance."""
    found: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in _CITATION_SHAPE.finditer(text or "")]
    if allowed:
        found.extend((pos, filename) for pos, filename in _citation_filenames(text)
                     if filename in allowed)
        for ref in allowed:
            for match in re.finditer(re.escape(f"[{ref}]"), text or ""):
                found.append((match.start(), ref))
    return list(dict.fromkeys(item[1] for item in sorted(found)))


def sanitize_citations(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove unapproved article IDs and filenames, returning what was removed."""
    removed: list[str] = []

    def drop_article_id(match: re.Match) -> str:
        """Remove an article ID unless it is in the allowed set."""
        ref = match.group(1)
        if ref in allowed:
            return match.group(0)
        removed.append(ref)
        return ""

    cleaned = _CITATION_SHAPE.sub(drop_article_id, text or "")

    def filter_files(match: re.Match) -> str:
        """Keep only retrieved filenames in a citation group."""
        filenames = [part.strip() for part in match.group(1).split(",")]
        approved = [filename for filename in filenames if filename in allowed]
        removed.extend(filename for filename in filenames if filename not in allowed)
        return f"[{', '.join(approved)}]" if approved else ""

    cleaned = _FILE_CITATION.sub(filter_files, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), removed


def remove_inline_citations(text: str) -> str:
    """Remove article IDs and source filenames from the answer body."""
    cleaned = _CITATION_SHAPE.sub("", text or "")
    cleaned = _FILE_CITATION.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def cited_sources(answer: str, sources: list[dict]) -> list[dict]:
    """Return retrieved sources cited in the answer, preserving citation order."""
    by_ref = {source["ref_id"]: source for source in sources}
    by_filename = {}
    for source in sources:
        by_filename.setdefault(source_filename(source.get("source", "")), source)
    allowed = set(by_ref) | set(by_filename)
    cited = extract_citation_ids(answer, allowed)
    result, seen = [], set()
    for citation in cited:
        source = by_ref.get(citation) or by_filename.get(citation)
        if source and source["ref_id"] not in seen:
            seen.add(source["ref_id"])
            result.append(source)
    return result


def format_source(source: dict) -> str:
    """Format one source for display in the chat's Sources panel."""
    page = f", p.{source['page']}" if source.get("page") else ""
    return f"[{source['ref_id']}] {source['title']} - {source['source']}{page}"
