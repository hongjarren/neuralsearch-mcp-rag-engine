"""
Agent Tool Registry
Wraps the existing 2-stage RAG pipeline (ChromaDB + Cross-Encoder) and external MCP tools into callable interfaces.
"""
import asyncio
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Forward reference to retrieval pipeline getter
_pipeline_getter = None


def set_pipeline_getter(fn):
    global _pipeline_getter
    _pipeline_getter = fn


async def search_knowledge_base(
    query: str,
    source_filter: Optional[str] = None,
    date_filter: Optional[str] = None
) -> Dict[str, Any]:
    """
    Asynchronously search internal enterprise documentation, wikis, Slack discussions, and Git commits.
    Uses 2-stage neural retrieval: ChromaDB dense vector search followed by Cross-Encoder reranking.
    """
    if _pipeline_getter is None:
        raise RuntimeError("Retrieval pipeline is not initialized.")

    pipeline = _pipeline_getter()
    loop = asyncio.get_event_loop()

    # Run heavy vector search + cross-encoder reranking in threadpool
    result = await loop.run_in_executor(
        None,
        lambda: pipeline.retrieve(
            query=query,
            source_filter=source_filter,
            date_filter=date_filter
        )
    )

    top_results = result.get("top_results", [])
    pipeline_meta = result.get("pipeline_meta", {})

    # Build structured citations
    citations = []
    for i, r in enumerate(top_results, 1):
        meta = r["metadata"]
        src_type = meta.get("source_type", "unknown")
        date_str = (meta.get("date", "") or "")[:10]
        if src_type == "slack":
            label = f"Slack #{meta.get('channel', '')} · {date_str}"
        elif src_type == "notion":
            label = f"Notion: {meta.get('title', '')} · {date_str}"
        elif src_type == "github":
            item_title = meta.get("title", meta.get("filepath", meta.get("repo", "Code")))
            sha_str = f" · {meta.get('sha', '')[:7]}" if meta.get("sha") else ""
            label = f"{item_title}{sha_str}"
        else:
            label = meta.get("title", r.get("id", ""))

        citations.append({
            "n": i,
            "type": src_type,
            "label": label,
            "title": meta.get("title", ""),
            "rerank_score": round(r.get("rerank_score", 0), 4),
            "cosine_similarity": round(r.get("cosine_similarity", 0), 4),
        })

    # Build numbered text context
    context_chunks = []
    for i, r in enumerate(top_results, 1):
        meta = r["metadata"]
        header = f"Source [{i}] ({meta.get('source_type', 'doc').upper()} - {meta.get('title', 'Doc')}):"
        context_chunks.append(f"{header}\n{r['text'][:1500]}")

    formatted_context = "\n\n---\n\n".join(context_chunks)

    return {
        "count": len(top_results),
        "results": top_results,
        "citations": citations,
        "formatted_context": formatted_context,
        "pipeline_meta": pipeline_meta,
    }


RAG_TOOL_DEFINITION = {
    "name": "search_knowledge_base",
    "description": (
        "Search internal enterprise knowledge including Slack channels, Notion wikis, and GitHub commits. "
        "Leverages 2-stage neural retrieval (dense ChromaDB vector search + deep learning cross-encoder reranking)."
    ),
    "is_write_action": False,
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Specific search query or key concepts to retrieve relevant internal documents."
            },
            "source_filter": {
                "type": ["string", "null"],
                "description": "Optional filter: 'slack', 'notion', 'github', or 'doc'."
            },
            "date_filter": {
                "type": ["string", "null"],
                "description": "Optional filter: '7d' or '30d'."
            }
        },
        "required": ["query"]
    }
}
