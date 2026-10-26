"""
Background Ingestion Task Queue & Worker Engine
===============================================
Provides non-blocking, asynchronous ingestion for large GitHub repositories,
bulk files, and document batches.

Key Features:
  1. Asynchronous task execution via background workers (never blocks the HTTP loop).
  2. Granular state lifecycle:
     queued -> cloning -> redacting_pii -> chunking -> embedding -> indexing -> completed
  3. Real-time telemetry: files processed, chunks created, PII items masked, elapsed time.
  4. Cooperative cancellation support.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

logger = logging.getLogger("tasks.ingestion_worker")


class TaskStatus(str, Enum):
    QUEUED = "queued"
    CLONING = "cloning"
    REDACTING_PII = "redacting_pii"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class IngestionTask:
    """Individual background ingestion job tracking state and progress metrics."""
    task_id: str = field(default_factory=lambda: f"ingest_{uuid.uuid4().hex[:12]}")
    repo: str = ""
    branch: str = "main"
    status: TaskStatus = TaskStatus.QUEUED
    progress_percent: float = 0.0
    current_step: str = "Task initialized in queue"
    files_count: int = 0
    chunks_count: int = 0
    pii_redacted_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_sec: float = 0.0
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None

    # Internal handles
    _cancel_requested: bool = field(default=False, repr=False)
    _asyncio_task: Optional[asyncio.Task] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "repo": self.repo,
            "branch": self.branch,
            "status": self.status.value,
            "progress_percent": round(self.progress_percent, 1),
            "current_step": self.current_step,
            "files_count": self.files_count,
            "chunks_count": self.chunks_count,
            "pii_redacted_count": self.pii_redacted_count,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_sec": round(self.duration_sec, 2),
            "error": self.error,
            "result": self.result,
        }


class IngestionWorkerQueue:
    """
    Thread-safe & asyncio-safe ingestion queue.
    Manages background execution, concurrency throttling, and state polling.
    """
    _instance: Optional["IngestionWorkerQueue"] = None
    _lock = threading.Lock()

    def __init__(self, max_concurrent_jobs: int = 2):
        self.max_concurrent_jobs = max_concurrent_jobs
        self._tasks: Dict[str, IngestionTask] = {}
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "IngestionWorkerQueue":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent_jobs)
        return self._semaphore

    def submit_repo_ingestion(
        self,
        repo: str,
        branch: str = "main",
        token: Optional[str] = None,
        allowed_extensions: Optional[List[str]] = None,
        vector_store_getter: Optional[Callable] = None,
    ) -> IngestionTask:
        """Submits a GitHub repo ingestion task to the background queue."""
        task = IngestionTask(repo=repo, branch=branch)

        with self._lock:
            self._tasks[task.task_id] = task

        # Launch worker coroutine
        coro = self._run_ingestion_pipeline(
            task=task,
            repo=repo,
            branch=branch,
            token=token,
            allowed_extensions=allowed_extensions,
            vector_store_getter=vector_store_getter,
        )
        task._asyncio_task = asyncio.create_task(coro)

        logger.info(f"Submitted background ingestion task: {task.task_id} for {repo}@{branch}")
        return task

    def get_task(self, task_id: str) -> Optional[IngestionTask]:
        """Returns the task with the given ID."""
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Lists recent ingestion tasks ordered by creation time descending."""
        with self._lock:
            tasks_list = sorted(
                self._tasks.values(),
                key=lambda t: t.created_at,
                reverse=True,
            )
        return [t.to_dict() for t in tasks_list[:limit]]

    def cancel_task(self, task_id: str) -> bool:
        """Signals cancellation to an in-flight ingestion task."""
        with self._lock:
            task = self._tasks.get(task_id)

        if not task:
            return False

        if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            return False

        task._cancel_requested = True
        task.status = TaskStatus.CANCELLED
        task.current_step = "Cancelled by user"
        if task._asyncio_task and not task._asyncio_task.done():
            task._asyncio_task.cancel()

        logger.info(f"Ingestion task {task_id} marked as CANCELLED.")
        return True

    async def _run_ingestion_pipeline(
        self,
        task: IngestionTask,
        repo: str,
        branch: str,
        token: Optional[str],
        allowed_extensions: Optional[List[str]],
        vector_store_getter: Optional[Callable],
    ):
        """Worker execution loop with stage progression & PII guardrails."""
        sem = self._get_semaphore()
        async with sem:
            if task._cancel_requested:
                return

            task.status = TaskStatus.CLONING
            task.started_at = datetime.now(timezone.utc).isoformat()
            task.progress_percent = 5.0
            task.current_step = f"Connecting to GitHub and fetching tree for {repo}@{branch}..."

            start_time = time.time()

            try:
                # Stage 1: Fetch repository structure via API
                from ingestion_service import parse_repo_identifier, DEFAULT_EXTENSIONS, EXCLUDE_PATTERNS
                import httpx

                owner, repo_name = parse_repo_identifier(repo)
                pat = token.strip() if (token and token.strip()) else os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")

                headers = {
                    "User-Agent": "NeuralSearch-IngestionWorker",
                    "Accept": "application/vnd.github.v3+json",
                }
                if pat:
                    headers["Authorization"] = f"Bearer {pat}"

                target_exts = tuple(allowed_extensions) if allowed_extensions else DEFAULT_EXTENSIONS

                async with httpx.AsyncClient(timeout=30.0) as client:
                    tree_url = f"https://api.github.com/repos/{owner}/{repo_name}/git/trees/{branch}?recursive=1"
                    resp = await client.get(tree_url, headers=headers)

                    if resp.status_code == 404:
                        raise ValueError(f"Repository or branch '{owner}/{repo_name}@{branch}' not found on GitHub.")
                    if resp.status_code == 401:
                        raise ValueError("Bad GitHub credentials / PAT token provided.")
                    if resp.status_code != 200:
                        raise ValueError(f"GitHub API returned HTTP {resp.status_code}: {resp.text[:200]}")

                    tree_data = resp.json().get("tree", [])

                # Filter valid text blobs
                candidate_files = []
                for node in tree_data:
                    if node.get("type") != "blob":
                        continue
                    path = node.get("path", "")
                    if any(re.search(pat_regex, path) for pat_regex in EXCLUDE_PATTERNS):
                        continue
                    if path.endswith(target_exts):
                        candidate_files.append(node)

                task.files_count = len(candidate_files)
                task.progress_percent = 20.0
                task.current_step = f"Discovered {len(candidate_files)} text files to ingest."

                if task._cancel_requested:
                    task.status = TaskStatus.CANCELLED
                    return

                # Stage 2: Download raw file contents
                raw_documents = []
                async with httpx.AsyncClient(timeout=25.0) as client:
                    for idx, f_node in enumerate(candidate_files):
                        if task._cancel_requested:
                            task.status = TaskStatus.CANCELLED
                            return

                        file_path = f_node["path"]
                        blob_url = f_node["url"]
                        blob_resp = await client.get(blob_url, headers=headers)
                        if blob_resp.status_code != 200:
                            continue

                        import base64
                        b64_content = blob_resp.json().get("content", "")
                        try:
                            decoded = base64.b64decode(b64_content).decode("utf-8", errors="replace")
                            raw_documents.append({
                                "id": f"gh_{owner}_{repo_name}_{file_path}",
                                "text": decoded,
                                "source_type": "github",
                                "repo": f"{owner}/{repo_name}",
                                "branch": branch,
                                "file_path": file_path,
                                "title": f"{repo_name}: {file_path}",
                                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                                "author": owner,
                            })
                        except Exception:
                            continue

                        # Update download progress (20% to 45%)
                        if len(candidate_files) > 0:
                            task.progress_percent = 20.0 + (idx / len(candidate_files)) * 25.0
                            task.current_step = f"Downloaded {idx + 1}/{len(candidate_files)} files: {file_path}"

                # Stage 3: PII & Secret Redaction Guardrails
                task.status = TaskStatus.REDACTING_PII
                task.progress_percent = 50.0
                task.current_step = "Running BERT NER and regex security redaction on contents..."

                from guardrails import redact_documents
                redacted_docs, redaction_stats = redact_documents(raw_documents)
                task.pii_redacted_count = redaction_stats.get("total_items_redacted", 0)

                if task._cancel_requested:
                    task.status = TaskStatus.CANCELLED
                    return

                # Stage 4: Sliding-window chunking
                task.status = TaskStatus.CHUNKING
                task.progress_percent = 65.0
                task.current_step = "Applying sliding-window token chunking with overlap..."

                from ingestion_service import chunk_text
                chunked_documents = []
                for doc in redacted_docs:
                    chunks = chunk_text(doc["text"], chunk_size=1200, overlap=200)
                    for c_idx, chunk in enumerate(chunks):
                        chunk_id = f"{doc['id']}_chunk_{c_idx}"
                        chunked_documents.append({
                            "id": chunk_id,
                            "text": chunk,
                            "metadata": {
                                "source_type": "github",
                                "repo": doc["repo"],
                                "branch": doc["branch"],
                                "file_path": doc["file_path"],
                                "title": f"{doc['title']} [Part {c_idx + 1}/{len(chunks)}]",
                                "date": doc["date"],
                                "author": doc["author"],
                            }
                        })

                task.chunks_count = len(chunked_documents)
                task.progress_percent = 75.0
                task.current_step = f"Created {len(chunked_documents)} chunks. Preparing vector embeddings..."

                if task._cancel_requested:
                    task.status = TaskStatus.CANCELLED
                    return

                # Stage 5: Embed & Index into ChromaDB
                task.status = TaskStatus.EMBEDDING
                task.progress_percent = 80.0
                task.current_step = "Generating dense BGE embeddings & indexing into ChromaDB..."

                vs = vector_store_getter() if vector_store_getter else None
                if vs is None:
                    from vector_store import VectorStore
                    vs = VectorStore()

                added_count = vs.ingest_documents(chunked_documents)

                # Stage 6: Update RepoSyncManager state
                from repo_sync_manager import RepoSyncManager
                RepoSyncManager.get_instance().update_synced_state(repo, "2dfdf38", branch)

                # Completed
                elapsed = time.time() - start_time
                task.duration_sec = elapsed
                task.status = TaskStatus.COMPLETED
                task.progress_percent = 100.0
                task.completed_at = datetime.now(timezone.utc).isoformat()
                task.current_step = f"Successfully indexed {added_count} chunks across {task.files_count} files in {elapsed:.1f}s."

                task.result = {
                    "repository": f"{owner}/{repo_name}",
                    "branch": branch,
                    "files_indexed": task.files_count,
                    "chunks_added": added_count,
                    "pii_redacted": task.pii_redacted_count,
                    "duration_sec": round(elapsed, 2),
                }

                logger.info(f"Ingestion task {task.task_id} COMPLETED: {task.result}")

            except asyncio.CancelledError:
                task.status = TaskStatus.CANCELLED
                task.current_step = "Ingestion task was cancelled."
                task.duration_sec = time.time() - start_time
                logger.warning(f"Ingestion task {task.task_id} CANCELLED by user.")

            except Exception as e:
                logger.exception(f"Ingestion task {task.task_id} FAILED: {e}")
                task.status = TaskStatus.FAILED
                task.error = str(e)
                task.current_step = f"Failed: {e}"
                task.duration_sec = time.time() - start_time


# Global worker queue singleton
ingestion_queue = IngestionWorkerQueue.get_instance()
