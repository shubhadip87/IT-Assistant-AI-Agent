"""LangChain tool for searching approved IT knowledge documents."""

from langchain_core.tools import tool
from rag.service import get_retriever

NO_RESULT = "NO_RELEVANT_ARTICLE"


def format_source_label(r: dict) -> str:
    """Format source metadata for the text sent to the language model."""
    page = f", p.{r['page']}" if r.get("page") else ""
    return f"{r['title']} ({r['source']}{page})"


@tool(response_format="content_and_artifact")
def knowledge_search(query: str):
    """Search approved PDF, Markdown, DOCX, and TXT articles in the IT knowledge base.

    Results include source metadata and an article ID. Returns NO_RELEVANT_ARTICLE when no relevant
    content is found.
    """
    try:
        results = get_retriever().search(query)
    except Exception:
        return "Knowledge search is temporarily unavailable. Please try again later.", []
    if not results:
        return (f"{NO_RESULT}: the knowledge base has no article relevant to this question. "
                "Tell the user the information is not available. Do not answer from general knowledge."), []
    content = "\n\n---\n\n".join(f"[{r['ref_id']}] {format_source_label(r)}\n{r['text']}" for r in results)
    # The artifact is not shown to the model; the app and the output guardrail use it for citations.
    artifact = [{"ref_id": r["ref_id"], "title": r["title"], "source": r["source"],
                 "page": r.get("page"), "score": r["score"], "text": r["text"]} for r in results]
    return content, artifact
