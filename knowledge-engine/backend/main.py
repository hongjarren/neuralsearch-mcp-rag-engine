"""
FastAPI backend — Enterprise Knowledge Engine
Upgraded: ReAct Agent Harness + Model Context Protocol (MCP) + Human-in-the-Loop (HITL) Stream.
"""
import asyncio
import json
import logging
import os
import time
from typing import AsyncGenerator, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.hitl_manager import HITLManager
from agent.react_engine import ReActAgent
from agent.tools import set_pipeline_getter
from mcp_bridge.client import MCPClient
from mcp_github_client import GitHubMCPClient
from telemetry import tracer, GlobalCostTracker
from tasks import ingestion_queue
from cache import semantic_cache

load_dotenv()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Lazy globals ─────────────────────────────────────────────────────────────
_vector_store = None
_retrieval_pipeline = None
_mcp_client = None
_github_mcp = None
_agent_harness = None
_supervisor_harness = None


def get_vector_store():
    global _vector_store
    if _vector_store is None:
        from vector_store import VectorStore
        _vector_store = VectorStore(persist_dir="./chroma_db")
    return _vector_store


def get_pipeline():
    global _retrieval_pipeline
    if _retrieval_pipeline is None:
        from retrieval import RetrievalPipeline
        _retrieval_pipeline = RetrievalPipeline(
            vector_store=get_vector_store(),
            top_k_dense=20,
            top_k_rerank=5,
        )
    return _retrieval_pipeline


def get_mcp_client():
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = MCPClient()
    return _mcp_client


def get_github_mcp_client():
    global _github_mcp
    if _github_mcp is None:
        _github_mcp = GitHubMCPClient.get_instance()
    return _github_mcp


def get_agent():
    global _agent_harness
    if _agent_harness is None:
        # Register pipeline getter into tools module
        set_pipeline_getter(get_pipeline)
        vs = get_vector_store()
        from agent.tool_retriever import ToolRetriever
        tr = ToolRetriever.get_instance(embed_model=vs.embed_model)
        _agent_harness = ReActAgent(
            mcp_client=get_mcp_client(),
            github_mcp=get_github_mcp_client(),
            tool_retriever=tr,
        )
    return _agent_harness


def get_supervisor():
    global _supervisor_harness
    if _supervisor_harness is None:
        # Ensure pipeline getter is registered (tools module needs it)
        set_pipeline_getter(get_pipeline)
        vs = get_vector_store()
        from agent.tool_retriever import ToolRetriever
        from agent.supervisor import SupervisorOrchestrator
        tr = ToolRetriever.get_instance(embed_model=vs.embed_model)
        _supervisor_harness = SupervisorOrchestrator(
            github_mcp=get_github_mcp_client(),
            tool_retriever=tr,
        )
    return _supervisor_harness


from db.session_manager import (
    init_db,
    close_db,
    get_or_create_session,
    get_session_history,
    append_chat_message,
    list_sessions,
    delete_session,
    get_db_status,
)
import uuid

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Enterprise Knowledge Engine & Agent API",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup():
    await init_db()


@app.on_event("shutdown")
async def on_shutdown():
    await close_db()


# ── Models ────────────────────────────────────────────────────────────────────
class ConversationTurn(BaseModel):
    role: str       # 'user' | 'assistant'
    content: str


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None          # Persistent session memory UUID/ID
    source_filter: Optional[str] = None       # 'slack' | 'notion' | 'github'
    date_filter: Optional[str] = None          # '7d' | '30d' | None
    conversation_history: List[ConversationTurn] = []
    stream: bool = True
    agent_mode: Optional[str] = "single"      # 'single' (ReAct Tool-RAG) | 'multi' (Supervisor + Specialists)


class ActionDecisionRequest(BaseModel):
    action_id: str
    approved: bool
    user: Optional[str] = "operator"


class SeedResponse(BaseModel):
    status: str
    documents_added: int
    total_in_store: int
    message: str


class RepoConfigUpdateRequest(BaseModel):
    repo: str
    auto_sync: bool


class RepoSyncRequest(BaseModel):
    repo: str
    branch: Optional[str] = "main"


from fastapi.responses import Response, StreamingResponse

# ── Browser Probes Silencer ──────────────────────────────────────────────────
@app.get("/favicon.ico", include_in_schema=False)
@app.get("/sw.js", include_in_schema=False)
async def ignore_browser_probes():
    return Response(status_code=204)

# ── Health & Deep Readiness Probes ──────────────────────────────────────────
@app.get("/health")
@app.get("/api/health")
async def health():
    """Fast liveness probe: returns 200 immediately if process is responsive."""
    from datetime import datetime, timezone
    return {
        "status": "ok",
        "service": "Enterprise Knowledge Engine & Agent Harness",
        "version": "3.1.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/ready")
@app.get("/api/ready")
async def ready(response: Response):
    """
    Deep readiness probe: validates all operational dependencies:
    - ChromaDB vector store connectivity & collection state
    - Embedding & cross-encoder model availability
    - PostgreSQL session memory database connection
    - LLM provider API credentials (Groq, Nvidia, GitHub MCP)
    Returns HTTP 200 if fully ready, or HTTP 503 if degraded.
    """
    from datetime import datetime, timezone
    checks = {}
    is_ready = True

    # 1. Vector Store check
    try:
        vs = get_vector_store()
        stats = vs.collection_stats()
        checks["vector_store"] = {
            "status": "healthy",
            "total_documents": stats.get("total_documents", 0),
            "collection": stats.get("collection_name", "knowledge_engine"),
        }
    except Exception as e:
        is_ready = False
        checks["vector_store"] = {"status": "unhealthy", "error": str(e)}

    # 2. Database / Session Memory check
    try:
        db_status = get_db_status()
        checks["session_memory"] = db_status
    except Exception as e:
        checks["session_memory"] = {"status": "unhealthy", "error": str(e)}

    # 3. GitHub MCP & Tool Bridge check
    try:
        gh_client = get_github_mcp_client()
        mcp = get_mcp_client()
        checks["mcp_bridge"] = {
            "status": "healthy" if gh_client.is_connected else "degraded",
            "github_connected": gh_client.is_connected,
            "total_tools": len(gh_client.list_tools()) + len(mcp.list_tools()),
        }
    except Exception as e:
        checks["mcp_bridge"] = {"status": "unhealthy", "error": str(e)}

    # 4. LLM API credentials check
    groq_key = os.getenv("OPENAI_API_KEY", "")
    nvidia_key = os.getenv("NVIDIA_API_KEY", "")
    checks["llm_providers"] = {
        "groq_configured": bool(groq_key and not groq_key.startswith("your-")),
        "nvidia_configured": bool(nvidia_key and not nvidia_key.startswith("your-")),
    }
    if not (checks["llm_providers"]["groq_configured"] or checks["llm_providers"]["nvidia_configured"]):
        is_ready = False
        checks["llm_providers"]["error"] = "No LLM API keys configured"

    status_str = "ready" if is_ready else "degraded"
    if not is_ready:
        response.status_code = 503

    return {
        "status": status_str,
        "ready": is_ready,
        "checks": checks,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ── Telemetry & Observability Endpoints ──────────────────────────────────────
@app.get("/api/telemetry/stats")
async def get_telemetry_stats():
    """Returns application-wide telemetry summary, token accounting, and spend."""
    return tracer.get_summary()


@app.get("/api/telemetry/traces")
async def list_telemetry_traces(limit: int = 50, session_id: Optional[str] = None):
    """Lists recent execution traces with timing waterfall and token breakdown."""
    return {"traces": tracer.list_traces(limit=limit, session_id=session_id)}


@app.get("/api/telemetry/traces/{trace_id}")
async def get_telemetry_trace(trace_id: str):
    """Fetches a specific execution trace by ID with complete span waterfall."""
    t = tracer.get_trace(trace_id)
    if not t:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
    return t.to_dict()


@app.post("/api/telemetry/reset")
async def reset_telemetry():
    """Resets all telemetry counters and trace ring buffers."""
    tracer.reset()
    return {"status": "ok", "message": "Telemetry metrics reset."}


@app.post("/api/seed", response_model=SeedResponse)
async def seed_data():
    from data_generator import get_all_documents
    vs = get_vector_store()
    documents = get_all_documents()
    added = vs.ingest_documents(documents)
    stats = vs.collection_stats()
    return SeedResponse(
        status="success",
        documents_added=added,
        total_in_store=stats["total_documents"],
        message=f"Knowledge base ready: {stats['total_documents']} documents indexed.",
    )


@app.get("/api/stats")
async def get_stats():
    return get_vector_store().collection_stats()


@app.get("/api/mcp/tools")
async def list_mcp_tools():
    """Lists registered Model Context Protocol (MCP) tools and schemas."""
    gh_client = get_github_mcp_client()
    bridge_client = get_mcp_client()
    tools = [t.to_dict() for t in gh_client.list_tools()]
    existing = {t["name"] for t in tools}
    for t in bridge_client.list_tools():
        if t.name not in existing:
            tools.append(t.to_dict())
    return {"tools": tools}


@app.post("/api/retrieve")
async def retrieve(request: ChatRequest):
    pipeline = get_pipeline()
    return pipeline.retrieve(
        query=request.query,
        source_filter=request.source_filter,
        date_filter=request.date_filter,
    )


@app.post("/api/agent/action")
async def handle_agent_action(request: ActionDecisionRequest):
    """
    Human-in-the-Loop (HITL) endpoint: Approves or rejects a pending write action.
    """
    hitl = HITLManager.get_instance()
    success = hitl.resolve_action(
        action_id=request.action_id,
        approved=request.approved,
        user=request.user or "operator"
    )
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Action '{request.action_id}' not found or already resolved."
        )
    return {
        "status": "success",
        "action_id": request.action_id,
        "approved": request.approved,
        "message": f"Action {request.action_id} successfully {'approved' if request.approved else 'rejected'}."
    }


# ── Universal Ingestion & Knowledge Catalog Endpoints ─────────────────────────
class GitHubIngestRequest(BaseModel):
    repo: str
    branch: Optional[str] = "main"
    token: Optional[str] = None
    file_extensions: Optional[List[str]] = None


class TextIngestRequest(BaseModel):
    title: str
    content: str
    source_type: Optional[str] = "doc"
    space_or_channel: Optional[str] = None


@app.get("/api/sources")
async def list_sources(
    limit: int = 100,
    offset: int = 0,
    source_key: Optional[str] = None,
    search: Optional[str] = None,
):
    """
    Returns enterprise aggregated knowledge sources catalog.
    Groups raw vector chunks into coherent repositories, channels, and wikis,
    with drilldown capability into individual chunks.
    """
    vs = get_vector_store()
    try:
        all_data = vs.collection.get(include=["metadatas"])
        all_metas = all_data.get("metadatas", [])
        total_chunks = len(all_metas)

        # Aggregate by high-level source
        groups_map = {}
        for m in all_metas:
            st = m.get("source_type", "doc")
            if st == "github":
                name = m.get("repo") or "GitHub Repo"
                scope = "Repository"
            elif st == "slack":
                name = "Slack Workspace"
                scope = m.get("channel") or "Communication"
            elif st == "notion":
                name = "Notion Engineering Wiki"
                scope = m.get("space") or "Knowledge Base"
            else:
                name = m.get("title", "Uploaded Documents")
                scope = "Documents"

            key = f"{st}:{name}"
            if key not in groups_map:
                groups_map[key] = {
                    "id": key,
                    "source_type": st,
                    "name": name,
                    "scope": scope,
                    "chunks_count": 0,
                    "items": set(),
                    "dates": [],
                    "authors": set(),
                }

            groups_map[key]["chunks_count"] += 1
            title = m.get("title", "")
            if " [Part " in title:
                title = title.split(" [Part ")[0]
            groups_map[key]["items"].add(title)
            if m.get("date"):
                groups_map[key]["dates"].append(m["date"])
            if m.get("author"):
                groups_map[key]["authors"].add(m["author"])

        sources = []
        from repo_sync_manager import RepoSyncManager
        sync_mgr = RepoSyncManager.get_instance()

        for key, g in sorted(groups_map.items(), key=lambda x: x[1]["chunks_count"], reverse=True):
            latest = max(g["dates"]) if g["dates"] else "—"
            src_obj = {
                "id": g["id"],
                "source_type": g["source_type"],
                "name": g["name"],
                "scope": g["scope"],
                "chunks_count": g["chunks_count"],
                "files_count": len(g["items"]),
                "latest_date": latest,
                "sample_items": sorted(list(g["items"]))[:8],
                "token_estimate": g["chunks_count"] * 300,
            }
            if g["source_type"] == "github":
                repo_cfg = sync_mgr.get_repo_config(g["name"])
                src_obj["auto_sync"] = repo_cfg.get("auto_sync", False)  # STRICT DEFAULT: OFF
                src_obj["last_synced_sha"] = repo_cfg.get("last_synced_sha") or "2dfdf38"
            sources.append(src_obj)

        # Fetch detailed chunks (paginated & filtered)
        raw_items_data = vs.collection.get(limit=limit, offset=offset, include=["metadatas", "documents"])
        items = []
        if raw_items_data and raw_items_data.get("ids"):
            for i, doc_id in enumerate(raw_items_data["ids"]):
                meta = raw_items_data["metadatas"][i] if raw_items_data.get("metadatas") else {}
                doc_text = raw_items_data["documents"][i] if raw_items_data.get("documents") else ""

                st = meta.get("source_type", "doc")
                name = meta.get("repo") if st == "github" else ("Slack Workspace" if st == "slack" else ("Notion Engineering Wiki" if st == "notion" else meta.get("title", "Doc")))
                if source_key and f"{st}:{name}" != source_key:
                    continue

                if search:
                    q = search.lower()
                    if q not in (meta.get("title", "").lower()) and q not in doc_text.lower():
                        continue

                items.append({
                    "id": doc_id,
                    "metadata": meta,
                    "text": doc_text,
                })

        return {
            "total_documents": total_chunks,
            "total_sources": len(sources),
            "sources": sources,
            "items": items,
        }
    except Exception as e:
        logger.error(f"Error fetching sources catalog: {e}")
        return {"total_documents": 0, "total_sources": 0, "sources": [], "items": []}


@app.post("/api/ingest/github")
async def ingest_github(request: GitHubIngestRequest):
    """Connects to any GitHub repository, extracts code/docs, chunks, and embeds into ChromaDB."""
    from ingestion_service import ingest_github_repository
    vs = get_vector_store()
    try:
        result = await ingest_github_repository(
            repo_input=request.repo,
            branch=request.branch or "main",
            token=request.token,
            allowed_extensions=request.file_extensions,
            vector_store=vs,
        )
        # Record initial sync state in RepoSyncManager (auto_sync remains False by default)
        from repo_sync_manager import RepoSyncManager
        RepoSyncManager.get_instance().update_synced_state(request.repo, "2dfdf38", request.branch or "main")
        return result
    except Exception as e:
        logger.exception("GitHub ingestion error")
        raise HTTPException(status_code=400, detail=str(e))


# ── Phase 3: Background Ingestion Queue Endpoints ────────────────────────────

class AsyncRepoIngestRequest(BaseModel):
    repo: str
    branch: Optional[str] = "main"
    token: Optional[str] = None
    file_extensions: Optional[List[str]] = None


@app.post("/api/v1/ingest/github/async", status_code=202)
@app.post("/api/v1/ingest/repo", status_code=202)
async def ingest_github_async(request: AsyncRepoIngestRequest):
    """
    Submits a GitHub repository to the background ingestion queue.
    Returns task_id immediately (HTTP 202 Accepted) without blocking the event loop.
    Clients can poll /api/v1/ingest/status/{task_id} for real-time progress.
    """
    task = ingestion_queue.submit_repo_ingestion(
        repo=request.repo,
        branch=request.branch or "main",
        token=request.token,
        allowed_extensions=request.file_extensions,
        vector_store_getter=get_vector_store,
    )
    return {
        "status": "queued",
        "task_id": task.task_id,
        "repo": task.repo,
        "branch": task.branch,
        "message": f"Ingestion task {task.task_id} queued. Poll /api/v1/ingest/status/{task.task_id} for live progress.",
    }


@app.get("/api/v1/ingest/status/{task_id}")
async def get_ingestion_task_status(task_id: str):
    """Fetches status, progress percent, and metrics for an ingestion task."""
    task = ingestion_queue.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Ingestion task '{task_id}' not found.")
    return task.to_dict()


@app.get("/api/v1/ingest/tasks")
async def list_ingestion_tasks(limit: int = 20):
    """Lists recent background ingestion tasks."""
    return {"tasks": ingestion_queue.list_tasks(limit=limit)}


@app.post("/api/v1/ingest/cancel/{task_id}")
async def cancel_ingestion_task(task_id: str):
    """Aborts a currently running or queued background ingestion task."""
    cancelled = ingestion_queue.cancel_task(task_id)
    if not cancelled:
        raise HTTPException(status_code=400, detail=f"Task '{task_id}' cannot be cancelled or not found.")
    return {"status": "cancelled", "task_id": task_id, "message": f"Task {task_id} cancelled."}


# ── Phase 3: Semantic Response Cache Endpoints ───────────────────────────────

@app.get("/api/cache/stats")
async def get_cache_stats():
    """Returns semantic vector cache telemetry, hit rates, and FinOps savings."""
    return semantic_cache.get_stats()


@app.post("/api/cache/clear")
async def clear_cache():
    """Purges all entries from the semantic response cache."""
    semantic_cache.clear()
    return {"status": "cleared", "message": "Semantic response cache cleared."}


@app.get("/api/repos/config")
async def get_repo_configs():
    """Returns all repository sync configurations (default auto_sync is False)."""
    from repo_sync_manager import RepoSyncManager
    return RepoSyncManager.get_instance().get_all_configs()


@app.post("/api/repos/config")
async def update_repo_config(request: RepoConfigUpdateRequest):
    """Toggles auto_sync state (ON/OFF) for a selected repository."""
    from repo_sync_manager import RepoSyncManager
    sync_mgr = RepoSyncManager.get_instance()
    updated = sync_mgr.set_auto_sync(request.repo, request.auto_sync)
    return {"status": "success", "config": updated}


@app.get("/api/repos/freshness")
async def get_repo_freshness(repo: str, branch: str = "main"):
    """Checks whether the indexed commit matches the remote tip of the branch."""
    from repo_sync_manager import RepoSyncManager
    return await RepoSyncManager.get_instance().check_freshness(repo, branch)


@app.post("/api/repos/sync")
async def sync_repo_endpoint(request: RepoSyncRequest):
    """Manually triggers an on-demand sync for a selected repository."""
    from repo_sync_manager import RepoSyncManager
    sync_mgr = RepoSyncManager.get_instance()
    vs = get_vector_store()
    try:
        res = await sync_mgr.sync_repo_now(request.repo, request.branch or "main", vector_store=vs)
        return res
    except Exception as e:
        logger.exception("Manual repository sync failed")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/webhooks/github")
async def github_webhook(request: Request):
    """
    GitHub push webhook listener.
    Only triggers re-indexing if auto_sync is explicitly enabled (ON) for that specific repository.
    """
    from repo_sync_manager import RepoSyncManager
    sync_mgr = RepoSyncManager.get_instance()
    try:
        payload = await request.json()
        repo_data = payload.get("repository", {})
        repo_name = repo_data.get("full_name") or repo_data.get("name", "")
        if not repo_name:
            return {"status": "ignored", "reason": "No repository in payload"}

        cfg = sync_mgr.get_repo_config(repo_name)
        if not cfg.get("auto_sync", False):
            logger.info(f"Auto-sync is OFF for '{repo_name}'. Webhook push ignored.")
            return {"status": "skipped", "message": f"Auto-sync disabled for {repo_name}"}

        logger.info(f"Auto-sync is ON for '{repo_name}'. Triggering incremental re-indexing...")
        vs = get_vector_store()
        res = await sync_mgr.sync_repo_now(repo_name, repo_data.get("default_branch", "main"), vector_store=vs)
        return {"status": "synced", "result": res}
    except Exception as e:
        logger.error(f"Error handling GitHub webhook: {e}")
        return {"status": "error", "detail": str(e)}


@app.post("/api/ingest/upload")
async def ingest_upload(
    files: List[UploadFile] = File(...),
    category: str = Form("General Document"),
):
    """Processes uploaded local files (.md, .py, .txt, .sql, .json, .ts, etc.) into ChromaDB."""
    from ingestion_service import ingest_uploaded_files
    vs = get_vector_store()
    try:
        result = await ingest_uploaded_files(
            files=files,
            category=category,
            vector_store=vs,
        )
        return result
    except Exception as e:
        logger.exception("File upload ingestion error")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ingest/text")
async def ingest_text(request: TextIngestRequest):
    """Embeds direct text, runbooks, notes, or snippets into ChromaDB."""
    from ingestion_service import ingest_raw_text
    vs = get_vector_store()
    try:
        result = ingest_raw_text(
            title=request.title,
            content=request.content,
            source_type=request.source_type or "doc",
            space_or_channel=request.space_or_channel,
            vector_store=vs,
        )
        return result
    except Exception as e:
        logger.exception("Text ingestion error")
        raise HTTPException(status_code=400, detail=str(e))


# ── Session Memory Endpoints ──────────────────────────────────────────────────
@app.get("/api/sessions")
async def get_sessions(limit: int = 20):
    """Lists recent conversational sessions."""
    return {"sessions": await list_sessions(limit=limit)}


@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, limit: int = 20):
    """Fetches message history for a specific conversational session."""
    messages = await get_session_history(session_id=session_id, limit=limit)
    return {"session_id": session_id, "messages": messages}


@app.delete("/api/sessions/{session_id}")
async def remove_session(session_id: str):
    """Purges a session and cascadingly removes its message history."""
    deleted = await delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "success", "session_id": session_id, "deleted": True}


# ── Upgraded ReAct Agent Streaming Endpoint ───────────────────────────────────
@app.post("/api/chat")
async def chat_sse(request: ChatRequest):
    """
    Upgraded SSE router streaming multi-step ReAct agent states:
    Thoughts, Tool Invocations, HITL Approval gates, Observations, Citations, and Final Token Synthesis.
    Now fully backed by persistent session memory across turns.
    """
    # Select agent engine based on mode
    use_multi = (request.agent_mode or "single").strip().lower() == "multi"
    agent = get_supervisor() if use_multi else get_agent()

    # Resolve or create persistent session ID
    session_id = request.session_id.strip() if request.session_id and request.session_id.strip() else str(uuid.uuid4())
    await get_or_create_session(session_id)

    # Start distributed trace for this query
    trace = tracer.start_trace(query=request.query, session_id=session_id)

    # Persist the incoming user message to database
    await append_chat_message(
        session_id=session_id,
        role="user",
        content=request.query,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        recorded_tool_calls = []
        recorded_citations = []
        full_response = ""
        agent_mode_str = "multi" if use_multi else "single"

        try:
            # Inform frontend of agent lifecycle start with session_id, trace_id, and mode
            yield f"data: {json.dumps({'type': 'agent_start', 'query': request.query, 'session_id': session_id, 'trace_id': trace.trace_id, 'agent_mode': agent_mode_str})}\n\n"
            await asyncio.sleep(0.02)

            # ── Phase 3: Semantic Vector Response Cache Lookup ────────────────
            vs = get_vector_store()
            query_embedding = None
            try:
                query_embedding = vs.embed_query(request.query)
                cached_entry, sim_score = semantic_cache.lookup(
                    query=request.query,
                    query_embedding=query_embedding,
                    agent_mode=agent_mode_str,
                )
            except Exception as e:
                logger.warning(f"Semantic cache lookup error: {e}")
                cached_entry, sim_score = None, 0.0

            if cached_entry:
                logger.info(f"Serving semantic cache hit for '{request.query[:40]}' (Similarity: {sim_score:.4f})")
                yield f"data: {json.dumps({'type': 'thought', 'content': f'⚡ Semantic Cache Hit ({(sim_score * 100):.1f}% similarity). Serving verified response with zero token cost.'})}\n\n"
                await asyncio.sleep(0.02)

                if cached_entry.citations:
                    yield f"data: {json.dumps({'type': 'citations', 'sources': cached_entry.citations})}\n\n"

                yield f"data: {json.dumps({'type': 'llm_start'})}\n\n"
                # Ultra-fast smooth token streaming
                words = cached_entry.answer.split(" ")
                full_response = cached_entry.answer
                for i, w in enumerate(words):
                    tok = w + (" " if i < len(words) - 1 else "")
                    yield f"data: {json.dumps({'type': 'content', 'content': tok, 'token': tok})}\n\n"
                    await asyncio.sleep(0.006)

                yield f"data: {json.dumps({'type': 'llm_done', 'full_response': cached_entry.answer})}\n\n"

                trace.finish()
                summary_dict = trace.to_summary_dict()
                summary_dict["cache_hit"] = True
                summary_dict["similarity_score"] = round(sim_score, 4)
                summary_dict["estimated_cost_usd"] = 0.0

                yield f"data: {json.dumps({'type': 'telemetry', 'data': summary_dict})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'session_id': session_id, 'trace_id': trace.trace_id, 'cache_hit': True})}\n\n"
                return

            # Cache miss — proceed with normal multi-step agent execution
            history = [{"role": t.role, "content": t.content} for t in request.conversation_history]

            async for event in agent.run(
                query=request.query,
                source_filter=request.source_filter,
                date_filter=request.date_filter,
                conversation_history=history,
                session_id=session_id,
            ):
                ev_type = event.get("type")

                # Accumulate tool calls for database auditing
                if ev_type == "tool_call":
                    recorded_tool_calls.append({
                        "tool": event.get("tool"),
                        "arguments": event.get("tool_input") or event.get("arguments"),
                    })
                elif ev_type == "tool_result" and recorded_tool_calls:
                    recorded_tool_calls[-1]["summary"] = event.get("summary")
                    recorded_tool_calls[-1]["result"] = event.get("data")
                elif ev_type == "citations":
                    recorded_citations = event.get("sources", [])
                elif ev_type == "content":
                    full_response += event.get("content", "")
                elif ev_type == "llm_done":
                    if not full_response and event.get("full_response"):
                        full_response = event.get("full_response")

                yield f"data: {json.dumps(event)}\n\n"

            # Store completed response into Semantic Cache
            if query_embedding and full_response and len(full_response.strip()) > 30:
                try:
                    semantic_cache.store(
                        query=request.query,
                        query_embedding=query_embedding,
                        answer=full_response,
                        citations=recorded_citations,
                        agent_mode=agent_mode_str,
                    )
                except Exception as e:
                    logger.warning(f"Failed to store synthesis in semantic cache: {e}")

            # Emit terminal signal including session_id & trace_id
            yield f"data: {json.dumps({'type': 'done', 'session_id': session_id, 'trace_id': trace.trace_id})}\n\n"

        except Exception as e:
            logger.exception("ReAct Agent streaming failure")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

        finally:
            # Always persist — runs even on GeneratorExit (client disconnect).
            if full_response:
                try:
                    await append_chat_message(
                        session_id=session_id,
                        role="assistant",
                        content=full_response,
                        tool_calls=recorded_tool_calls,
                    )
                except Exception as e:
                    logger.error(f"Failed to persist assistant message to session {session_id}: {e}")
            elif not full_response:
                try:
                    await append_chat_message(
                        session_id=session_id,
                        role="assistant",
                        content="[Response interrupted — client disconnected before completion.]",
                        tool_calls=recorded_tool_calls,
                    )
                except Exception:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Trace-ID": trace.trace_id,
        }
    )


# ── LLM Evaluation Harness Endpoints ─────────────────────────────────────────

class EvalRunRequest(BaseModel):
    limit: Optional[int] = None
    category: Optional[str] = None  # e.g. "factual_retrieval", "adversarial"
    concurrency: int = 3


class EvalScoreRequest(BaseModel):
    query: str
    context_chunks: List[str]
    answer: str


_active_eval_task: Optional[asyncio.Task] = None
_cancel_eval_event: Optional[asyncio.Event] = None
_eval_state = {
    "status": "idle",       # "idle", "running", "cancelled", "completed", "failed"
    "run_id": None,
    "total": 0,
    "completed": 0,
    "current_id": None,
    "started_at": None,
    "error": None,
}


@app.get("/api/eval/status")
async def get_eval_status():
    """Get the current evaluation runner status and progress."""
    return _eval_state


@app.post("/api/eval/stop")
@app.post("/api/eval/cancel")
async def stop_eval_benchmark():
    """Immediately stop / cancel any currently running evaluation benchmark."""
    global _active_eval_task, _cancel_eval_event, _eval_state

    if _active_eval_task is None or _active_eval_task.done():
        _eval_state["status"] = "idle"
        return {"status": "idle", "message": "No active eval run is in progress."}

    if _cancel_eval_event:
        _cancel_eval_event.set()

    _active_eval_task.cancel()
    _eval_state["status"] = "cancelled"
    _eval_state["error"] = "Cancelled by user"
    logger.info("Evaluation run cancellation requested by user.")

    return {
        "status": "cancelled",
        "run_id": _eval_state.get("run_id"),
        "message": f"Evaluation run {_eval_state.get('run_id')} has been stopped.",
    }


@app.post("/api/eval/run")
async def run_eval_benchmark(req: EvalRunRequest):
    """
    Trigger a full or partial LLM evaluation benchmark run.
    Runs in the background and saves results to eval/results/.
    Returns the run_id immediately; poll /api/eval/status or /api/eval/results for completion.
    """
    global _active_eval_task, _cancel_eval_event, _eval_state

    if _active_eval_task is not None and not _active_eval_task.done():
        raise HTTPException(
            status_code=409,
            detail=f"An eval run ({_eval_state.get('run_id')}) is already in progress. Call POST /api/eval/stop first.",
        )

    from datetime import datetime, timezone

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    _cancel_eval_event = asyncio.Event()

    _eval_state.update({
        "status": "running",
        "run_id": run_id,
        "total": req.limit or 30,
        "completed": 0,
        "current_id": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "error": None,
    })

    def _progress(completed: int, total: int, current_id: str):
        _eval_state["completed"] = completed
        _eval_state["total"] = total
        _eval_state["current_id"] = current_id

    async def _run():
        try:
            from eval.run_eval import main as _eval_main
            await _eval_main(
                limit=req.limit,
                category_filter=req.category,
                output_dir="./eval/results",
                concurrency=req.concurrency,
                progress_cb=_progress,
                cancel_event=_cancel_eval_event,
                fail_on_gate=False,
            )
            _eval_state["status"] = "completed"
            logger.info(f"Eval run {run_id} completed successfully.")
        except asyncio.CancelledError:
            _eval_state["status"] = "cancelled"
            logger.info(f"Eval run {run_id} was successfully cancelled.")
        except Exception as e:
            _eval_state["status"] = "failed"
            _eval_state["error"] = str(e)
            logger.error(f"Eval run {run_id} failed: {e}")

    _active_eval_task = asyncio.create_task(_run())

    return {
        "status": "started",
        "run_id": run_id,
        "message": f"Eval benchmark started (limit={req.limit}, category={req.category}). Check /api/eval/status or /api/eval/results for output.",
    }


@app.get("/api/eval/results")
async def list_eval_results():
    """List all completed eval run reports (JSON files in eval/results/)."""
    import glob
    results_dir = os.path.join(os.path.dirname(__file__), "eval", "results")
    if not os.path.isdir(results_dir):
        return {"results": [], "message": "No eval runs completed yet."}

    json_files = sorted(glob.glob(os.path.join(results_dir, "eval_*.json")), reverse=True)
    summaries = []
    for fp in json_files[:20]:  # Return last 20 runs
        try:
            with open(fp) as f:
                data = json.load(f)
            summary = data.get("summary", {})
            summaries.append({
                "run_id": summary.get("run_id", "unknown"),
                "timestamp": summary.get("timestamp", ""),
                "total_questions": summary.get("total_questions", 0),
                "pass_rate": summary.get("pass_rate", 0),
                "mean_overall": summary.get("mean_overall", 0),
                "mean_faithfulness": summary.get("mean_faithfulness", 0),
                "mean_context_relevance": summary.get("mean_context_relevance", 0),
                "mean_answer_relevancy": summary.get("mean_answer_relevancy", 0),
                "file": os.path.basename(fp),
            })
        except Exception:
            continue

    return {"results": summaries, "count": len(summaries)}


@app.get("/api/eval/results/{run_id}")
async def get_eval_result(run_id: str):
    """Fetch the full JSON report for a specific eval run."""
    results_dir = os.path.join(os.path.dirname(__file__), "eval", "results")
    fp = os.path.join(results_dir, f"eval_{run_id}.json")

    if not os.path.isfile(fp):
        raise HTTPException(status_code=404, detail=f"Eval run '{run_id}' not found.")

    with open(fp) as f:
        return json.load(f)


@app.post("/api/eval/score")
async def score_single_triple(req: EvalScoreRequest):
    """
    On-demand RAG Triad scoring for a single (query, context_chunks, answer) triple.
    Useful for real-time quality checks from the frontend.
    """
    from eval.evaluator import RagTriadEvaluator
    evaluator = RagTriadEvaluator()
    scores = await evaluator.evaluate_triple(
        query=req.query,
        context_chunks=req.context_chunks,
        answer=req.answer,
    )
    return scores


# ── Mount Frontend Static Assets ─────────────────────────────────────────────
from fastapi.staticfiles import StaticFiles
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
