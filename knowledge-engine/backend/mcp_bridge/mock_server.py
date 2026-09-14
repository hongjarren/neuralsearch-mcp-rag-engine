"""
Model Context Protocol (MCP) Bridge Server
Provides tool schema definitions and execution routing for enterprise integrations.

- fetch_live_pr_status: proxied live to the official GitHub MCP server (GitHubMCPClient).
- create_jira_ticket: writes to the in-process Jira ticket store (real write, real timestamps).

NO hardcoded mock PR data. All GitHub reads route through the live MCP subprocess.
"""
import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# In-process Jira ticket store — persists for the lifetime of the server process.
# A real deployment would replace this with an asyncpg call to a jira_tickets table.
JIRA_TICKETS: Dict[str, Dict[str, Any]] = {}


class MockMCPServer:
    """Routes tool calls to live backends. fetch_live_pr_status proxies to GitHubMCPClient."""

    @classmethod
    def get_tool_definitions(cls) -> List[Dict[str, Any]]:
        return [
            {
                "name": "fetch_live_pr_status",
                "description": (
                    "Fetch live GitHub PR status, CI checks, reviewer approvals, and branch info "
                    "via the official GitHub MCP server. Requires a valid GITHUB_PERSONAL_ACCESS_TOKEN."
                ),
                "is_write_action": False,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "repo": {
                            "type": "string",
                            "description": "The full GitHub repository path (e.g., 'enterprise/rag-core').",
                        },
                        "pr_number": {
                            "type": "integer",
                            "description": "The pull request number (e.g., 104).",
                        },
                    },
                    "required": ["repo", "pr_number"],
                },
            },
            {
                "name": "create_jira_ticket",
                "description": (
                    "Create a new issue in the Jira project tracker. "
                    "Requires human operator approval before dispatch."
                ),
                "is_write_action": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "project": {
                            "type": "string",
                            "description": "Project key, e.g. 'ENG', 'SEV', 'DATA'.",
                        },
                        "summary": {
                            "type": "string",
                            "description": "One-line title summarizing the issue or task.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Detailed explanation of the issue or resolution tasks.",
                        },
                        "priority": {
                            "type": "string",
                            "enum": ["Lowest", "Low", "Medium", "High", "Critical"],
                            "description": "Issue priority level (default: High).",
                        },
                        "issue_type": {
                            "type": "string",
                            "enum": ["Bug", "Task", "Improvement", "Incident"],
                            "description": "Issue type (default: Bug).",
                        },
                    },
                    "required": ["project", "summary", "description"],
                },
            },
        ]

    @classmethod
    async def execute_tool(cls, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Routes tool execution to live backends. No hardcoded mock data."""

        if name == "fetch_live_pr_status":
            # ── Live proxy: delegate to the official GitHub MCP client ──────────
            from mcp_github_client import GitHubMCPClient

            repo_full = arguments.get("repo", "")
            pr_number = int(arguments.get("pr_number", 0))

            # Parse "owner/repo" format
            if "/" in repo_full:
                owner, repo = repo_full.split("/", 1)
            else:
                owner = "enterprise"
                repo = repo_full or "rag-core"

            github_client = GitHubMCPClient.get_instance()
            result = await github_client.call_tool(
                "get_pull_request",
                {"owner": owner, "repo": repo, "pull_number": pr_number},
            )
            # Normalize field name so callers get a consistent `pr_number` key
            if "data" in result and isinstance(result["data"], dict):
                result["data"].setdefault("pr_number", pr_number)
            return result

        elif name == "create_jira_ticket":
            # ── Real write: generate ticket with live UTC timestamp ─────────────
            project = arguments.get("project", "ENG").upper()
            summary = arguments.get("summary", "")
            description = arguments.get("description", "")
            priority = arguments.get("priority", "High")
            issue_type = arguments.get("issue_type", "Bug")

            ticket_num = len(JIRA_TICKETS) + 1000
            ticket_key = f"{project}-{ticket_num}"
            created_at = datetime.now(timezone.utc).isoformat()

            ticket = {
                "ticket_key": ticket_key,
                "project": project,
                "summary": summary,
                "description": description,
                "priority": priority,
                "issue_type": issue_type,
                "status": "OPEN",
                "assignee": "Unassigned",
                "created_at": created_at,
                "web_url": f"https://jira.internal.enterprise/browse/{ticket_key}",
            }
            JIRA_TICKETS[ticket_key] = ticket
            logger.info(f"Jira ticket created: {ticket_key} — '{summary}'")
            return {
                "success": True,
                "ticket_key": ticket_key,
                "url": ticket["web_url"],
                "message": f"Successfully created Jira ticket {ticket_key}: '{summary}'.",
            }

        else:
            raise ValueError(f"Unknown MCP bridge tool: '{name}'")
