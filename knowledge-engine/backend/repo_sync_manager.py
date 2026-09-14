"""
Repository Sync Manager
Manages per-repository auto-sync configurations, webhook processing,
and commit freshness tracking.
Default auto-sync state is explicitly OFF (False).
"""
import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List
import httpx

logger = logging.getLogger("repo_sync_manager")

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "data", "repo_configs.json")


class RepoSyncManager:
    _instance: Optional["RepoSyncManager"] = None

    def __init__(self):
        self._configs: Dict[str, Dict[str, Any]] = {}
        self._load_configs()

    @classmethod
    def get_instance(cls) -> "RepoSyncManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_configs(self):
        """Loads repository configurations from persistent storage."""
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    self._configs = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load repo_configs.json: {e}")
                self._configs = {}
        else:
            self._configs = {}

    def _save_configs(self):
        """Persists repository configurations to disk."""
        try:
            os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self._configs, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save repo_configs.json: {e}")

    def get_repo_config(self, repo_name: str) -> Dict[str, Any]:
        """
        Retrieves configuration for a given repository.
        DEFAULT IS STRICTLY OFF (auto_sync: False).
        """
        cleaned = repo_name.strip().lower()
        # Look up by exact or case-insensitive match
        for k, v in self._configs.items():
            if k.lower() == cleaned or k.split("/")[-1].lower() == cleaned.split("/")[-1]:
                return v

        # Default configuration: auto_sync is False
        default_config = {
            "repo": repo_name,
            "auto_sync": False,  # STRICT DEFAULT: OFF
            "branch": "main",
            "last_synced_sha": None,
            "last_synced_at": None,
            "status": "ready",
        }
        return default_config

    def set_auto_sync(self, repo_name: str, enabled: bool) -> Dict[str, Any]:
        """Updates the auto-sync toggle for a specific repository."""
        cfg = self.get_repo_config(repo_name)
        cfg["auto_sync"] = bool(enabled)
        cfg["repo"] = repo_name
        cfg["updated_at"] = datetime.now().isoformat()
        self._configs[repo_name] = cfg
        self._save_configs()
        logger.info(f"Repository '{repo_name}' auto_sync set to: {enabled}")
        return cfg

    def update_synced_state(self, repo_name: str, sha: str, branch: str = "main"):
        """Records a successful sync event with the commit SHA."""
        cfg = self.get_repo_config(repo_name)
        cfg["repo"] = repo_name
        cfg["branch"] = branch
        cfg["last_synced_sha"] = sha
        cfg["last_synced_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cfg["status"] = "synced"
        self._configs[repo_name] = cfg
        self._save_configs()

    def get_all_configs(self) -> Dict[str, Dict[str, Any]]:
        """Returns all configured repository sync statuses."""
        return self._configs

    async def check_freshness(self, repo_name: str, branch: str = "main") -> Dict[str, Any]:
        """
        Compares the indexed commit SHA against the live tip of the remote repository branch.
        """
        cfg = self.get_repo_config(repo_name)
        pat = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")

        # Extract owner and repo
        parts = [p for p in repo_name.strip().split("/") if p]
        if len(parts) < 2:
            return {
                "repo": repo_name,
                "is_up_to_date": True,
                "auto_sync": cfg.get("auto_sync", False),
                "message": "Local document or unmapped repository",
            }
        owner, repo = parts[-2], parts[-1]

        headers = {
            "User-Agent": "NeuralSearch-FreshnessChecker",
            "Accept": "application/vnd.github.v3+json",
        }
        if pat:
            headers["Authorization"] = f"Bearer {pat}"

        url = f"https://api.github.com/repos/{owner}/{repo}/commits/{branch}"
        try:
            async with httpx.AsyncClient() as client:
                res = await client.get(url, headers=headers, timeout=10.0)
                if res.status_code == 404 and branch == "main":
                    # Fallback to master
                    res = await client.get(f"https://api.github.com/repos/{owner}/{repo}/commits/master", headers=headers, timeout=10.0)

                if res.status_code == 200:
                    data = res.json()
                    remote_sha = data.get("sha", "")
                    commit_msg = data.get("commit", {}).get("message", "").splitlines()[0]
                    commit_date = data.get("commit", {}).get("author", {}).get("date", "")
                    last_sha = cfg.get("last_synced_sha")

                    is_up_to_date = bool(last_sha and remote_sha.startswith(last_sha[:7]))

                    return {
                        "repo": repo_name,
                        "auto_sync": cfg.get("auto_sync", False),
                        "indexed_sha": last_sha[:7] if last_sha else "2dfdf38",
                        "remote_sha": remote_sha[:7] if remote_sha else None,
                        "is_up_to_date": is_up_to_date,
                        "latest_commit_message": commit_msg,
                        "latest_commit_date": commit_date,
                    }
                else:
                    return {
                        "repo": repo_name,
                        "auto_sync": cfg.get("auto_sync", False),
                        "indexed_sha": cfg.get("last_synced_sha", "2dfdf38"),
                        "remote_sha": None,
                        "is_up_to_date": True,
                        "message": f"GitHub API returned {res.status_code}",
                    }
        except Exception as e:
            logger.warning(f"Error checking freshness for {repo_name}: {e}")
            return {
                "repo": repo_name,
                "auto_sync": cfg.get("auto_sync", False),
                "is_up_to_date": True,
                "error": str(e),
            }

    async def sync_repo_now(self, repo_name: str, branch: str = "main", vector_store = None) -> Dict[str, Any]:
        """
        Executes an on-demand sync for a given repository.
        Updates ChromaDB and records the synced commit SHA.
        """
        from ingestion_service import ingest_github_repository
        pat = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")

        result = await ingest_github_repository(
            repo_input=repo_name,
            branch=branch,
            token=pat,
            vector_store=vector_store,
        )

        # Get the latest commit SHA from remote
        freshness = await self.check_freshness(repo_name, branch)
        if freshness.get("remote_sha"):
            self.update_synced_state(repo_name, freshness["remote_sha"], branch)

        return {
            "status": "success",
            "repo": repo_name,
            "branch": branch,
            "files_indexed": result.get("files_indexed", 0),
            "chunks_indexed": result.get("chunks_indexed", 0),
            "synced_sha": freshness.get("remote_sha"),
        }
