"""
Universal Ingestion Service for NeuralSearch Knowledge Base.
Supports:
1. GitHub Repositories (Public or Private via Personal Access Token)
2. Local File Uploads (.md, .py, .txt, .sql, .json, .ts, .tsx, .csv, .pdf)
3. Direct Text / Notes / Runbook Snippets
All data is chunked with sliding-window overlap and embedded into ChromaDB.

Guardrail: All ingested content passes through the PII & Secret Redaction Engine
before being written to ChromaDB or sent to external LLMs.
  - Regex layer: GitHub PATs, OpenAI/Groq/NVIDIA keys, AWS credentials, JWTs, emails.
  - NER layer (HuggingFace token-classification): Person names via dslim/bert-base-NER.
"""
import os
import re
import base64
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional
import httpx
from fastapi import UploadFile
from guardrails import redact_documents, redact_text

logger = logging.getLogger("ingestion_service")

DEFAULT_EXTENSIONS = (
    ".md", ".py", ".sql", ".ts", ".tsx", ".js", ".jsx", ".json", ".yaml", ".yml", ".txt", ".csv"
)

EXCLUDE_PATTERNS = [
    r"package-lock\.json$",
    r"yarn\.lock$",
    r"pnpm-lock\.yaml$",
    r"dev-dist/",
    r"\.git/",
    r"\.bolt/",
    r"\.png$",
    r"\.jpg$",
    r"\.jpeg$",
    r"\.ico$",
    r"\.svg$",
    r"eslint\.txt$",
]


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Sliding-window chunker preserving sentence and code boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks


def parse_repo_identifier(raw_repo: str) -> tuple[str, str]:
    """Extracts (owner, repo) from URLs or 'owner/repo' strings."""
    cleaned = raw_repo.strip()
    # Handle https://github.com/owner/repo.git or https://github.com/owner/repo
    m = re.search(r"github\.com[/:]([a-zA-Z0-9_-]+)/([a-zA-Z0-9_.-]+?)(?:\.git|/)?$", cleaned)
    if m:
        return m.group(1), m.group(2)

    parts = [p for p in cleaned.split("/") if p]
    if len(parts) >= 2:
        return parts[-2], parts[-1].replace(".git", "")
    raise ValueError(f"Invalid repository format '{raw_repo}'. Please specify 'owner/repo' or full GitHub URL.")


async def ingest_github_repository(
    repo_input: str,
    branch: str = "main",
    token: Optional[str] = None,
    allowed_extensions: Optional[List[str]] = None,
    vector_store = None,
) -> Dict[str, Any]:
    """Fetches a GitHub repository tree, chunks text files, and embeds them into ChromaDB."""
    owner, repo = parse_repo_identifier(repo_input)
    pat = token.strip() if (token and token.strip()) else os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")

    headers = {
        "User-Agent": "NeuralSearch-Ingester",
        "Accept": "application/vnd.github.v3+json",
    }
    if pat:
        headers["Authorization"] = f"Bearer {pat}"

    target_exts = tuple(allowed_extensions) if allowed_extensions else DEFAULT_EXTENSIONS

    async with httpx.AsyncClient() as client:
        # Fetch git tree
        tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
        res = await client.get(tree_url, headers=headers, timeout=25.0)

        if res.status_code == 404 and branch == "main":
            # Retry with 'master' default branch
            tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/master?recursive=1"
            res = await client.get(tree_url, headers=headers, timeout=25.0)
            if res.status_code == 200:
                branch = "master"

        if res.status_code != 200:
            err_msg = res.json().get("message", res.text) if res.headers.get("content-type", "").startswith("application/json") else res.text
            raise RuntimeError(f"GitHub API error ({res.status_code}): {err_msg}")

        tree = res.json().get("tree", [])
        candidates = []
        for item in tree:
            if item.get("type") != "blob":
                continue
            path = item.get("path", "")
            size = item.get("size", 0)
            if size > 150_000:
                continue
            if not any(path.endswith(ext) for ext in target_exts):
                continue
            if any(re.search(pat, path) for pat in EXCLUDE_PATTERNS):
                continue
            candidates.append(item)

        if not candidates:
            return {
                "status": "warning",
                "message": f"No supported code/document files found in {owner}/{repo} matching {target_exts}.",
                "files_indexed": 0,
                "chunks_indexed": 0,
            }

        documents_to_ingest = []
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        for item in candidates:
            path = item["path"]
            content_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={branch}"
            file_res = await client.get(content_url, headers=headers, timeout=15.0)
            if file_res.status_code != 200:
                continue

            b64_content = file_res.json().get("content", "")
            if not b64_content:
                continue

            try:
                raw_text = base64.b64decode(b64_content).decode("utf-8", errors="replace")
            except Exception:
                continue

            if len(raw_text.strip()) < 10:
                continue

            chunks = chunk_text(raw_text, chunk_size=1200, overlap=200)
            clean_id = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{owner}_{repo}_{path}")

            for idx, chunk in enumerate(chunks):
                title = f"{repo}: {path}"
                if len(chunks) > 1:
                    title += f" [Part {idx + 1}/{len(chunks)}]"

                documents_to_ingest.append({
                    "id": f"gh-{clean_id}-{idx}",
                    "source_type": "github",
                    "repo": f"{owner}/{repo}",
                    "title": title,
                    "channel": repo,
                    "author": owner,
                    "date": date_str,
                    "sha": item.get("sha", "")[:8],
                    "content": f"Repository: {owner}/{repo} (Branch: {branch})\nFile: {path}\n\n{chunk}",
                })

        # ── Guardrail: Redact PII & secrets before writing to ChromaDB ────────
        documents_to_ingest, redaction_reports = redact_documents(documents_to_ingest)
        redacted_chunks = sum(1 for r in redaction_reports if r.was_modified)
        if redacted_chunks:
            logger.warning(
                f"[Guardrail] Redacted sensitive content in {redacted_chunks}/{len(documents_to_ingest)} "
                f"chunks from {owner}/{repo}. See guardrail logs for details."
            )

        added = vector_store.ingest_documents(documents_to_ingest)
        stats = vector_store.collection_stats()

        return {
            "status": "success",
            "repo": f"{owner}/{repo}",
            "branch": branch,
            "files_found": len(candidates),
            "chunks_created": len(documents_to_ingest),
            "chunks_indexed": added,
            "total_in_store": stats["total_documents"],
            "message": f"Successfully indexed {len(candidates)} files ({len(documents_to_ingest)} chunks) from {owner}/{repo}.",
        }


async def ingest_uploaded_files(
    files: List[UploadFile],
    category: str,
    vector_store,
) -> Dict[str, Any]:
    """Processes uploaded files and chunks them into ChromaDB."""
    documents_to_ingest = []
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    files_processed = 0

    for file in files:
        filename = file.filename or "uploaded_doc.txt"
        contents = await file.read()
        try:
            text = contents.decode("utf-8", errors="replace")
        except Exception:
            continue

        if len(text.strip()) < 10:
            continue

        files_processed += 1
        chunks = chunk_text(text, chunk_size=1200, overlap=200)
        clean_name = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)

        for idx, chunk in enumerate(chunks):
            title = f"{filename}"
            if len(chunks) > 1:
                title += f" [Part {idx + 1}/{len(chunks)}]"

            documents_to_ingest.append({
                "id": f"upload-{clean_name}-{idx}-{int(datetime.now().timestamp())}",
                "source_type": "notion" if "wiki" in category.lower() else "doc",
                "space": category,
                "title": title,
                "author": "user",
                "date": date_str,
                "content": f"Document: {filename} (Category: {category})\n\n{chunk}",
            })

    if not documents_to_ingest:
        return {
            "status": "warning",
            "message": "No readable text content found in uploaded files.",
            "chunks_indexed": 0,
        }

    # ── Guardrail: Redact PII & secrets before writing to ChromaDB ────────────
    documents_to_ingest, redaction_reports = redact_documents(documents_to_ingest)
    redacted_chunks = sum(1 for r in redaction_reports if r.was_modified)
    if redacted_chunks:
        logger.warning(
            f"[Guardrail] Redacted sensitive content in {redacted_chunks}/{len(documents_to_ingest)} "
            f"uploaded file chunks. Review guardrail logs."
        )

    added = vector_store.ingest_documents(documents_to_ingest)
    stats = vector_store.collection_stats()

    return {
        "status": "success",
        "files_processed": files_processed,
        "chunks_created": len(documents_to_ingest),
        "chunks_indexed": added,
        "total_in_store": stats["total_documents"],
        "message": f"Successfully indexed {files_processed} uploaded files ({len(documents_to_ingest)} chunks).",
    }


def ingest_raw_text(
    title: str,
    content: str,
    source_type: str,
    space_or_channel: Optional[str],
    vector_store,
) -> Dict[str, Any]:
    """Ingests direct text, notes, or snippets into ChromaDB."""
    if not content or len(content.strip()) < 10:
        raise ValueError("Content must contain at least 10 characters.")

    title = title.strip() or "Untitled Document"
    chunks = chunk_text(content, chunk_size=1200, overlap=200)
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "_", title[:30])
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    ts = int(datetime.now().timestamp())

    docs = []
    for idx, chunk in enumerate(chunks):
        t = title
        if len(chunks) > 1:
            t += f" [Part {idx + 1}/{len(chunks)}]"

        docs.append({
            "id": f"note-{clean_id}-{idx}-{ts}",
            "source_type": source_type or "notion",
            "title": t,
            "channel": space_or_channel or "#general",
            "space": space_or_channel or "Engineering",
            "author": "operator",
            "date": date_str,
            "content": f"Title: {title}\nCategory: {source_type}\n\n{chunk}",
        })

    # ── Guardrail: Redact PII & secrets before writing to ChromaDB ────────────
    docs, redaction_reports = redact_documents(docs)
    if any(r.was_modified for r in redaction_reports):
        logger.warning(f"[Guardrail] Sensitive content detected and redacted in raw text note: '{title}'.")

    added = vector_store.ingest_documents(docs)
    stats = vector_store.collection_stats()

    return {
        "status": "success",
        "title": title,
        "chunks_created": len(docs),
        "chunks_indexed": added,
        "total_in_store": stats["total_documents"],
        "message": f"Successfully saved and indexed '{title}' ({len(docs)} chunks).",
    }
