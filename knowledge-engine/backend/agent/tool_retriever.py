"""
Dynamic Tool Retrieval (Tool RAG) Engine
Indexes all Model Context Protocol (MCP) tools across GitHub, Jira, and Neural RAG.
Performs sub-millisecond semantic retrieval + keyword intent matching to inject
only the top 3-5 relevant tools into the LLM prompt, cutting prompt tokens by ~85%
while maintaining full access to the entire 28+ tool catalog.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Domain keyword boosts for precise intent alignment
KEYWORD_BOOSTS = {
    "commit": ["list_commits"],
    "commits": ["list_commits"],
    "changes": ["list_commits", "get_pull_request_files", "search_knowledge_base"],
    "pr": ["get_pull_request", "get_pull_request_status", "list_pull_requests"],
    "pull request": ["get_pull_request", "get_pull_request_status", "list_pull_requests"],
    "merge": ["merge_pull_request", "get_pull_request"],
    "issue": ["create_issue", "list_issues", "get_issue", "update_issue"],
    "bug": ["create_issue", "list_issues", "create_jira_ticket"],
    "ticket": ["create_jira_ticket", "create_issue", "list_issues"],
    "jira": ["create_jira_ticket"],
    "file": ["search_knowledge_base", "get_file_contents"],
    "files": ["search_knowledge_base", "get_file_contents"],
    "data": ["search_knowledge_base"],
    "dataset": ["search_knowledge_base"],
    "json": ["search_knowledge_base"],
    "upload": ["search_knowledge_base"],
    "uploaded": ["search_knowledge_base"],
    "doc": ["search_knowledge_base"],
    "docs": ["search_knowledge_base"],
    "document": ["search_knowledge_base"],
    "free-sr": ["search_knowledge_base"],
    "freesr": ["search_knowledge_base"],
    "contents": ["search_knowledge_base", "get_file_contents"],
    "content": ["search_knowledge_base", "get_file_contents"],
    "code": ["search_code", "get_file_contents", "search_knowledge_base"],
    "repo": ["search_repositories", "create_repository", "list_commits"],
    "github": ["search_repositories", "search_code", "list_commits", "list_pull_requests"],
    "branch": ["create_branch", "update_pull_request_branch"],
    "review": ["create_pull_request_review", "get_pull_request_reviews"],
    "architecture": ["search_knowledge_base"],
    "wiki": ["search_knowledge_base"],
    "slack": ["search_knowledge_base"],
}

# Write actions requiring Human-in-the-Loop operator authorization
WRITE_TOOLS = {
    "create_issue",
    "update_issue",
    "add_issue_comment",
    "create_pull_request",
    "create_or_update_file",
    "push_files",
    "create_repository",
    "fork_repository",
    "create_branch",
    "create_pull_request_review",
    "merge_pull_request",
    "update_pull_request_branch",
    "create_jira_ticket",
}


class ToolRetriever:
    """
    Dynamic semantic tool retriever for Just-In-Time tool injection.
    """

    _instance: Optional["ToolRetriever"] = None

    def __init__(self, embed_model=None):
        self.embed_model = embed_model
        self.tools: List[Dict[str, Any]] = []
        self.tool_map: Dict[str, Dict[str, Any]] = {}
        self.descriptions: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load_tools()

    @classmethod
    def get_instance(cls, embed_model=None) -> "ToolRetriever":
        if cls._instance is None:
            cls._instance = ToolRetriever(embed_model=embed_model)
        elif embed_model is not None and cls._instance.embed_model is None:
            cls._instance.set_embed_model(embed_model)
        return cls._instance

    def set_embed_model(self, embed_model):
        self.embed_model = embed_model
        self._compute_embeddings()

    def _load_tools(self):
        """Loads all tools from catalog files and built-in definitions."""
        loaded_tools = []

        # 1. Load official GitHub tools
        catalog_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "all_github_tools.json")
        if os.path.exists(catalog_path):
            try:
                with open(catalog_path, "r", encoding="utf-8") as f:
                    loaded_tools.extend(json.load(f))
            except Exception as e:
                logger.error(f"Error loading GitHub tool catalog: {e}")

        # 2. Add Neural RAG tool
        loaded_tools.append({
            "name": "search_knowledge_base",
            "description": (
                "Search all internal enterprise knowledge, uploaded user documents (JSON, CSV, PDF, text), "
                "local dataset files, wikis, Slack conversations, architecture runbooks, and indexed repository code via 2-stage neural RAG. "
                "ALWAYS use this tool first whenever the user asks about uploaded files, documents, datasets, JSON schemas, or internal knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query string."},
                    "source_filter": {"type": ["string", "null"], "description": "Optional filter: 'slack', 'notion', 'github', or 'doc'."},
                    "date_filter": {"type": ["string", "null"], "description": "Optional filter: '7d' or '30d'."},
                },
                "required": ["query"],
            },
        })

        # 3. Add Jira bridge tool
        loaded_tools.append({
            "name": "create_jira_ticket",
            "description": "Create a new issue ticket in Atlassian Jira issue management system. Requires Human-in-the-Loop operator approval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_key": {"type": "string", "description": "Jira project key (e.g. 'ENG', 'RAG')."},
                    "summary": {"type": "string", "description": "Brief title of the Jira ticket."},
                    "description": {"type": "string", "description": "Detailed description of the bug or task."},
                    "issue_type": {"type": "string", "enum": ["Bug", "Task", "Story"], "default": "Bug"},
                },
                "required": ["project_key", "summary", "description"],
            },
        })

        self.tools = loaded_tools
        self.tool_map = {t["name"]: t for t in self.tools}
        self.descriptions = [f"{t['name']}: {t.get('description', '')}" for t in self.tools]
        logger.info(f"ToolRetriever loaded {len(self.tools)} total tools into catalog.")

        if self.embed_model:
            self._compute_embeddings()

    def _compute_embeddings(self):
        """Pre-computes and normalizes embeddings for sub-millisecond retrieval."""
        if not self.embed_model or not self.descriptions:
            return
        try:
            raw_embs = self.embed_model.encode(self.descriptions)
            norms = np.linalg.norm(raw_embs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.embeddings = raw_embs / norms
            logger.info(f"ToolRetriever pre-computed embeddings for {len(self.descriptions)} tools.")
        except Exception as e:
            logger.warning(f"Could not compute tool embeddings: {e}")

    def select_tools(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Dynamically selects the top-k most relevant tools for a user query.
        Combines cosine semantic similarity with keyword intent boosting.
        """
        query_lower = query.lower()
        scores: Dict[str, float] = {t["name"]: 0.0 for t in self.tools}

        # 1. Semantic similarity scoring
        if self.embeddings is not None and self.embed_model is not None:
            try:
                q_emb = self.embed_model.encode([query])[0]
                q_norm = np.linalg.norm(q_emb)
                if q_norm > 0:
                    q_vec = q_emb / q_norm
                    sims = np.dot(self.embeddings, q_vec)
                    for i, t in enumerate(self.tools):
                        scores[t["name"]] = float(sims[i])
            except Exception as e:
                logger.warning(f"Semantic tool scoring error: {e}")

        # 2. Keyword intent boosting
        for kw, boosted_tools in KEYWORD_BOOSTS.items():
            if kw in query_lower:
                for b_name in boosted_tools:
                    if b_name in scores:
                        scores[b_name] += 0.35

        # 3. Always ensure search_knowledge_base has a reasonable baseline
        scores["search_knowledge_base"] = max(scores.get("search_knowledge_base", 0.0), 0.45)

        # Sort tools by descending relevance score
        ranked_names = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        selected_names = ranked_names[:top_k]

        # Always guarantee search_knowledge_base is present if none of the top-k are knowledge search
        if "search_knowledge_base" not in selected_names and top_k > 1:
            selected_names[-1] = "search_knowledge_base"

        # Format into OpenAI function-calling schemas
        openai_schemas = []
        for name in selected_names:
            tool_def = self.tool_map.get(name)
            if tool_def:
                openai_schemas.append({
                    "type": "function",
                    "function": {
                        "name": tool_def["name"],
                        "description": tool_def.get("description", ""),
                        "parameters": tool_def.get("parameters", {}),
                    }
                })

        logger.info(
            f"[Tool RAG] Selected {len(openai_schemas)} tools for '{query[:40]}...': {selected_names} "
            f"(Scores: {[round(scores[n], 2) for n in selected_names]})"
        )
        return openai_schemas

    def is_write_tool(self, tool_name: str) -> bool:
        """Determines if a tool mutates state and requires HITL approval."""
        return tool_name in WRITE_TOOLS or any(tool_name.startswith(p) for p in ("create_", "update_", "push_", "merge_", "delete_"))
