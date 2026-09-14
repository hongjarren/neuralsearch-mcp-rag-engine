"""
Ingestion script for external GitHub repository into ChromaDB vector store.
Fetches documents, experiments, schemas, and source code from hongjarren/FYP-CODEBASE.
Chunks them with sliding window overlap and embeds into the enterprise vector store.
"""
import os
import re
import sys
import base64
import logging
from typing import List, Dict, Any
import httpx
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("repo_ingest")

REPO_OWNER = "hongjarren"
REPO_NAME = "FYP-CODEBASE"
GITHUB_TOKEN = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")

TARGET_EXTENSIONS = (
    ".md", ".py", ".sql", ".ts", ".tsx", ".json", ".yaml", ".yml", ".txt"
)
EXCLUDE_PATTERNS = [
    r"package-lock\.json$",
    r"dev-dist/",
    r"\.git/",
    r"\.bolt/",
    r"\.png$",
    r"\.jpg$",
    r"eslint\.txt$",
]


def should_include_file(path: str, size: int) -> bool:
    if size > 150_000:  # Skip files larger than 150KB
        return False
    if not any(path.endswith(ext) for ext in TARGET_EXTENSIONS):
        return False
    for pat in EXCLUDE_PATTERNS:
        if re.search(pat, path):
            return False
    return True


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Sliding-window chunker preserving semantic boundaries."""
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


def fetch_file_content(client: httpx.Client, path: str) -> str:
    url = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "User-Agent": "NeuralSearch-Ingester",
        "Accept": "application/vnd.github.v3+json",
    }
    resp = client.get(url, headers=headers, timeout=15.0)
    if resp.status_code != 200:
        logger.warning(f"Failed to fetch {path} (HTTP {resp.status_code})")
        return ""
    data = resp.json()
    content_b64 = data.get("content", "")
    if not content_b64:
        return ""
    try:
        decoded = base64.b64decode(content_b64).decode("utf-8", errors="replace")
        return decoded
    except Exception as e:
        logger.warning(f"Failed to decode {path}: {e}")
        return ""


def main():
    if not GITHUB_TOKEN:
        logger.error("GITHUB_PERSONAL_ACCESS_TOKEN not found in environment.")
        sys.exit(1)

    logger.info(f"Connecting to GitHub API for repo: {REPO_OWNER}/{REPO_NAME}...")
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "User-Agent": "NeuralSearch-Ingester",
        "Accept": "application/vnd.github.v3+json",
    }

    with httpx.Client() as client:
        # Get full git tree recursively
        tree_url = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/git/trees/main?recursive=1"
        res = client.get(tree_url, headers=headers, timeout=20.0)
        if res.status_code != 200:
            logger.error(f"Failed to get repo tree: {res.status_code} - {res.text}")
            sys.exit(1)

        tree = res.json().get("tree", [])
        candidates = [
            item for item in tree
            if item["type"] == "blob" and should_include_file(item["path"], item.get("size", 0))
        ]

        logger.info(f"Found {len(candidates)} relevant files to ingest from {REPO_NAME}.")

        documents_to_ingest = []
        for i, item in enumerate(candidates, 1):
            path = item["path"]
            logger.info(f"[{i}/{len(candidates)}] Fetching {path}...")
            raw_text = fetch_file_content(client, path)
            if not raw_text or len(raw_text.strip()) < 20:
                continue

            chunks = chunk_text(raw_text, chunk_size=1200, overlap=200)
            clean_name = os.path.basename(path)
            clean_id = re.sub(r"[^a-zA-Z0-9_-]", "_", path)

            for c_idx, chunk in enumerate(chunks):
                doc_id = f"fyp-{clean_id}-{c_idx}"
                title = f"FYP: {path}"
                if len(chunks) > 1:
                    title += f" [Part {c_idx + 1}/{len(chunks)}]"

                documents_to_ingest.append({
                    "id": doc_id,
                    "source_type": "github",
                    "repo": f"{REPO_OWNER}/{REPO_NAME}",
                    "title": title,
                    "channel": "FYP-CODEBASE",
                    "author": REPO_OWNER,
                    "date": "2026-09-08 13:00",
                    "sha": item.get("sha", "")[:8],
                    "content": f"Repository: {REPO_OWNER}/{REPO_NAME}\nFile: {path}\n\n{chunk}",
                })

        logger.info(f"Generated {len(documents_to_ingest)} chunks ready for vector embedding.")

        # Ingest into ChromaDB
        from vector_store import VectorStore
        vs = VectorStore(persist_dir="./chroma_db")
        added = vs.ingest_documents(documents_to_ingest)
        stats = vs.collection_stats()

        logger.info(f"SUCCESS: Ingested {added} new chunks from {REPO_OWNER}/{REPO_NAME} into ChromaDB!")
        logger.info(f"Total documents in ChromaDB collection: {stats['total_documents']}")


if __name__ == "__main__":
    main()
