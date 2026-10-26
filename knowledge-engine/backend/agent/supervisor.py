"""
Multi-Agent Supervisor Orchestration Engine
============================================
Implements a Supervisor (Planner) + Domain Specialist pattern:
  1. Supervisor (NVIDIA Nemotron) decomposes compound prompts into sub-tasks.
  2. Domain Specialists (Groq LPU) execute scoped tool calls within their domain.
  3. Supervisor aggregates results and streams the final synthesis.

Architecture:
  - SupervisorOrchestrator: Top-level entry point, mirrors ReActAgent.run() interface.
  - DomainSpecialist: A lightweight agent executor scoped to one integration domain.
  - DOMAIN_CONFIGS: Static configuration mapping domain names to tools + system prompts.
"""
import asyncio
import json
import logging
import os
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from agent.hitl_manager import HITLManager
from agent.tools import search_knowledge_base
from mcp_github_client import GitHubMCPClient, is_write_tool
from telemetry import tracer

logger = logging.getLogger(__name__)


# ── Domain Specialist Configurations ──────────────────────────────────────────

GITHUB_SYSTEM_PROMPT = (
    "You are a GitHub specialist agent. You ONLY handle tasks related to Git repositories, "
    "commits, pull requests, branches, code search, issues, and file operations.\n\n"
    "Rules:\n"
    "1. Use the tools provided to answer the user's task completely.\n"
    "2. If a task requires creating or modifying resources (issues, PRs, files), proceed but note it requires operator approval.\n"
    "3. Ground all responses strictly in tool observations. NEVER fabricate data.\n"
    "4. Return your findings as structured JSON with a 'summary' field and a 'data' field.\n"
    "5. If a tool returns an error, report it clearly."
)

JIRA_SYSTEM_PROMPT = (
    "You are a Jira project management specialist agent. You handle tasks related to "
    "Jira tickets, sprints, bug tracking, and project management.\n\n"
    "Rules:\n"
    "1. Use the tools provided to search, create, or manage Jira tickets.\n"
    "2. Creating tickets requires operator approval (Human-in-the-Loop).\n"
    "3. Ground all responses strictly in tool observations. NEVER fabricate data.\n"
    "4. Return your findings as structured JSON with a 'summary' field and a 'data' field."
)

KNOWLEDGE_SYSTEM_PROMPT = (
    "You are an internal knowledge retrieval specialist agent. You search enterprise documentation, "
    "uploaded files (JSON, CSV, PDF, text), Slack conversations, Notion wikis, and indexed repository code.\n\n"
    "Rules:\n"
    "1. ALWAYS use the search_knowledge_base tool to find relevant information.\n"
    "2. Ground all responses strictly in retrieved documents. NEVER fabricate content.\n"
    "3. Return your findings as structured JSON with a 'summary' field and a 'data' field containing citations."
)


def _get_github_tool_schemas(tool_retriever) -> List[Dict[str, Any]]:
    """Returns all GitHub MCP tools formatted as OpenAI function-calling schemas."""
    schemas = []
    for tool in tool_retriever.tools:
        name = tool.get("name", "")
        # Exclude non-GitHub tools
        if name in ("search_knowledge_base", "create_jira_ticket"):
            continue
        schemas.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters", {}),
            }
        })
    return schemas


def _get_jira_tool_schemas() -> List[Dict[str, Any]]:
    """Returns Jira tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": "create_jira_ticket",
                "description": "Create a new issue ticket in Atlassian Jira. Requires Human-in-the-Loop operator approval.",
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
            }
        },
    ]


def _get_knowledge_tool_schemas() -> List[Dict[str, Any]]:
    """Returns knowledge/RAG tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": (
                    "Search all internal enterprise knowledge, uploaded user documents (JSON, CSV, PDF, text), "
                    "local dataset files, wikis, Slack conversations, architecture runbooks, and indexed repository code "
                    "via 2-stage neural RAG."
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
            }
        },
    ]


# ── Domain Specialist Agent ──────────────────────────────────────────────────

class DomainSpecialist:
    """
    A lightweight, scoped agent executor for a single integration domain.
    Each specialist has its own system prompt, tool set, and isolated conversation.
    """

    def __init__(
        self,
        name: str,
        display_name: str,
        system_prompt: str,
        tools: List[Dict[str, Any]],
        hitl_manager: HITLManager,
        github_mcp: GitHubMCPClient,
    ):
        self.name = name
        self.display_name = display_name
        self.system_prompt = system_prompt
        self.tools = tools
        self.hitl_manager = hitl_manager
        self.github_mcp = github_mcp

    async def execute(
        self,
        task: str,
        client,
        models_cascade: List,
        source_filter: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Runs a scoped ReAct loop for this specialist's domain.
        Yields SSE events with agent_name attached for UI routing.
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]

        max_turns = 3
        active_idx = 0
        result_data = None

        for turn in range(max_turns):
            try:
                call_params = {
                    "messages": messages,
                    "tools": self.tools if self.tools else None,
                    "tool_choice": "auto" if self.tools else None,
                    "temperature": 0.1,
                    "timeout": 60.0,
                }
                # Remove None keys
                call_params = {k: v for k, v in call_params.items() if v is not None}

                response = None
                last_error = None

                for idx in range(active_idx, len(models_cascade)):
                    item = models_cascade[idx]
                    if isinstance(item, tuple):
                        item_client, candidate_model = item
                    else:
                        item_client, candidate_model = client, item

                    try:
                        response = await item_client.chat.completions.create(
                            model=candidate_model,
                            **call_params,
                        )
                        active_idx = idx

                        # Record telemetry
                        trace = tracer.get_current_trace()
                        if trace:
                            usage = getattr(response, "usage", None)
                            p_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
                            c_tok = getattr(usage, "completion_tokens", 0) if usage else 0
                            trace.record_token_usage(
                                model=candidate_model,
                                prompt_tokens=p_tok,
                                completion_tokens=c_tok,
                                latency_ms=0,
                                call_type=f"specialist:{self.name}",
                            )
                        break
                    except Exception as e:
                        last_error = e
                        if idx + 1 < len(models_cascade):
                            yield {
                                "type": "thought",
                                "agent_name": self.display_name,
                                "content": f"⚡ Failing over from {candidate_model} to next model...",
                            }
                            continue
                        raise

                if response is None:
                    raise last_error or RuntimeError("All models failed.")

                choice = response.choices[0].message

                # No tool calls — the specialist has its answer
                if not choice.tool_calls:
                    content = choice.content or ""
                    # Try to parse as JSON for structured result
                    try:
                        result_data = json.loads(content)
                    except (json.JSONDecodeError, TypeError):
                        result_data = {"summary": content, "data": {}}

                    yield {
                        "type": "specialist_result",
                        "agent_name": self.display_name,
                        "content": content,
                        "data": result_data,
                    }
                    return

                # Process tool call
                tool_call = choice.tool_calls[0]
                func_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except Exception:
                    args = {}

                yield {
                    "type": "tool_call",
                    "agent_name": self.display_name,
                    "tool": func_name,
                    "tool_input": args,
                    "arguments": args,
                }

                # Execute the tool
                tool_result = None

                # HITL check for write actions
                if is_write_tool(func_name):
                    pending = self.hitl_manager.create_pending_action(
                        tool=func_name,
                        arguments=args,
                        prompt=f"[{self.display_name}] Authorize write action `{func_name}`?",
                    )
                    yield {
                        "type": "hitl_request",
                        "agent_name": self.display_name,
                        "action_id": pending.action_id,
                        "tool": func_name,
                        "tool_input": args,
                        "payload": args,
                        "prompt": f"[{self.display_name}] Approve execution of `{func_name}`?",
                        "timeout_seconds": 60,
                    }
                    try:
                        approved = await asyncio.wait_for(pending.future, timeout=60.0)
                    except asyncio.TimeoutError:
                        approved = False

                    if not approved:
                        yield {
                            "type": "action_rejected",
                            "agent_name": self.display_name,
                            "action_id": pending.action_id,
                            "message": f"[{self.display_name}] Write action rejected by operator.",
                        }
                        tool_result = {"error": "Action was aborted by human supervisor."}
                    else:
                        yield {
                            "type": "action_approved",
                            "agent_name": self.display_name,
                            "action_id": pending.action_id,
                            "message": f"[{self.display_name}] Action approved by operator.",
                        }
                        tool_result = await self.github_mcp.call_tool(func_name, args)

                elif func_name == "search_knowledge_base":
                    rag_res = await search_knowledge_base(
                        query=args.get("query", task),
                        source_filter=args.get("source_filter") or source_filter,
                        date_filter=args.get("date_filter") or date_filter,
                    )
                    tool_result = {
                        "count": rag_res.get("count", 0),
                        "formatted_context": rag_res.get("formatted_context", ""),
                        "citations": rag_res.get("citations", []),
                    }
                    if rag_res.get("citations"):
                        yield {
                            "type": "citations",
                            "agent_name": self.display_name,
                            "sources": rag_res["citations"],
                        }
                else:
                    # Default: dispatch via GitHub MCP
                    if func_name in ("list_commits", "get_commits", "get_latest_commits"):
                        if "owner" not in args or not args["owner"]:
                            args["owner"] = "hongjarren"
                        if "repo" not in args or not args["repo"]:
                            args["repo"] = "FYP-CODEBASE"
                    tool_result = await self.github_mcp.call_tool(func_name, args)

                yield {
                    "type": "tool_result",
                    "agent_name": self.display_name,
                    "tool": func_name,
                    "summary": f"[{self.display_name}] Completed execution of {func_name}.",
                    "data": tool_result if isinstance(tool_result, dict) else {"length": len(str(tool_result))},
                }

                # Append to conversation for next turn
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": choice.content or None,
                }
                if choice.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in choice.tool_calls
                    ]
                messages.append(assistant_msg)

                obs_content = json.dumps(tool_result) if isinstance(tool_result, (dict, list)) else str(tool_result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": func_name,
                    "content": obs_content,
                })

            except Exception as e:
                logger.error(f"[{self.display_name}] Error during execution: {e}")
                yield {
                    "type": "specialist_result",
                    "agent_name": self.display_name,
                    "content": f"Error: {str(e)}",
                    "data": {"error": str(e)},
                }
                return

        # If we exhausted turns without a final answer, yield what we have
        yield {
            "type": "specialist_result",
            "agent_name": self.display_name,
            "content": "Task completed (max turns reached).",
            "data": result_data or {},
        }


# ── Supervisor Orchestrator ──────────────────────────────────────────────────

# The tools the Supervisor LLM can call — each maps to a domain specialist
SUPERVISOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "delegate_to_github_agent",
            "description": (
                "Delegate a task to the GitHub specialist agent. Use for anything related to "
                "git repositories, commits, pull requests, branches, code search, issues, "
                "file contents, and repository management."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "A clear, self-contained task description for the GitHub specialist.",
                    }
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_to_jira_agent",
            "description": (
                "Delegate a task to the Jira specialist agent. Use for anything related to "
                "Jira tickets, sprints, bug tracking, and project management."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "A clear, self-contained task description for the Jira specialist.",
                    }
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_to_knowledge_agent",
            "description": (
                "Delegate a task to the Knowledge/RAG specialist agent. Use for anything related to "
                "searching internal documentation, uploaded files, datasets, Slack conversations, "
                "Notion wikis, architecture docs, or indexed repository code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "A clear, self-contained task description for the Knowledge retrieval specialist.",
                    }
                },
                "required": ["task"],
            },
        },
    },
]


SUPERVISOR_SYSTEM_PROMPT = (
    "You are an enterprise AI Supervisor responsible for orchestrating multi-agent workflows.\n\n"
    "You have access to three specialist agents:\n"
    "1. **GitHub Agent** — handles git repositories, commits, pull requests, branches, code search, issues, file operations.\n"
    "2. **Jira Agent** — handles Jira tickets, sprints, bug tracking, project management.\n"
    "3. **Knowledge Agent** — searches internal docs, uploaded files, wikis, Slack conversations, indexed code.\n\n"
    "Rules:\n"
    "1. Analyze the user's request and break it down into discrete sub-tasks.\n"
    "2. Delegate each sub-task to the appropriate specialist using the delegation tools.\n"
    "3. You may delegate to multiple specialists sequentially.\n"
    "4. When a specialist returns its result, incorporate it into your context for subsequent delegations.\n"
    "5. After all sub-tasks complete, you MUST provide a final synthesized answer to the user.\n"
    "6. Format your final answer with clear GitHub-flavored Markdown.\n"
    "7. If a task only involves one domain, delegate to that single specialist — do not over-split simple queries.\n"
    "8. For simple questions about internal knowledge or uploaded documents, delegate directly to the Knowledge Agent.\n"
    "9. NEVER fabricate data. Only use information returned by the specialists."
)


class SupervisorOrchestrator:
    """
    Multi-Agent Supervisor that decomposes compound prompts and dispatches
    to domain-specific specialist agents.

    Mirrors the ReActAgent.run() interface so it can be swapped in transparently.
    """

    def __init__(
        self,
        github_mcp: Optional[GitHubMCPClient] = None,
        tool_retriever: Optional[Any] = None,
    ):
        from agent.tool_retriever import ToolRetriever
        self.github_mcp = github_mcp or GitHubMCPClient.get_instance()
        self.hitl_manager = HITLManager.get_instance()
        self.tool_retriever = tool_retriever or ToolRetriever.get_instance()

        # Build domain specialists
        self.specialists: Dict[str, DomainSpecialist] = {
            "github": DomainSpecialist(
                name="github",
                display_name="GitHub Agent",
                system_prompt=GITHUB_SYSTEM_PROMPT,
                tools=_get_github_tool_schemas(self.tool_retriever),
                hitl_manager=self.hitl_manager,
                github_mcp=self.github_mcp,
            ),
            "jira": DomainSpecialist(
                name="jira",
                display_name="Jira Agent",
                system_prompt=JIRA_SYSTEM_PROMPT,
                tools=_get_jira_tool_schemas(),
                hitl_manager=self.hitl_manager,
                github_mcp=self.github_mcp,
            ),
            "knowledge": DomainSpecialist(
                name="knowledge",
                display_name="Knowledge Agent",
                system_prompt=KNOWLEDGE_SYSTEM_PROMPT,
                tools=_get_knowledge_tool_schemas(),
                hitl_manager=self.hitl_manager,
                github_mcp=self.github_mcp,
            ),
        }

    async def run(
        self,
        query: str,
        source_filter: Optional[str] = None,
        date_filter: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        session_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Main entry point — mirrors ReActAgent.run() interface.
        Yields SSE events with agent_name fields for multi-agent UI rendering.
        """
        trace = tracer.get_current_trace() or tracer.start_trace(query=query, session_id=session_id)

        openai_key = os.getenv("OPENAI_API_KEY", "")
        if not openai_key or openai_key == "your-openai-key-here":
            # Fallback to single-agent if no LLM key
            yield {
                "type": "thought",
                "agent_name": "Supervisor",
                "content": "No LLM API key configured. Multi-agent mode requires an API key.",
            }
            return

        from openai import AsyncOpenAI

        # ── Build LLM client cascade ──
        base_url = os.getenv("LLM_BASE_URL") or None
        primary_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        fallback_env = os.getenv("LLM_FALLBACK_MODELS", "")
        if fallback_env:
            raw_fallbacks = [m.strip() for m in fallback_env.split(",") if m.strip()]
        elif base_url and "groq" in base_url:
            raw_fallbacks = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "qwen/qwen3.6-27b"]
        else:
            raw_fallbacks = ["gpt-4o-mini"]

        groq_models_cascade = [primary_model] + [m for m in raw_fallbacks if m != primary_model]
        groq_client = AsyncOpenAI(api_key=openai_key, base_url=base_url, max_retries=0)

        # ── NVIDIA Nemotron for Supervisor planning ──
        nvidia_key = os.getenv("NVIDIA_API_KEY", "").strip()
        nvidia_base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()
        nvidia_model = os.getenv("NVIDIA_ORCHESTRATOR_MODEL", "nvidia/nemotron-3-ultra-550b-a55b").strip()

        if nvidia_key:
            supervisor_client = AsyncOpenAI(api_key=nvidia_key, base_url=nvidia_base_url, max_retries=0)
            other_nemotron = "nvidia/nemotron-3-super-120b-a12b" if nvidia_model != "nvidia/nemotron-3-super-120b-a12b" else "nvidia/nemotron-3-ultra-550b-a55b"
            supervisor_cascade = [
                (supervisor_client, nvidia_model),
                (supervisor_client, other_nemotron),
            ] + [(groq_client, m) for m in groq_models_cascade]
            supervisor_display = f"NVIDIA Nemotron ({nvidia_model})"
        else:
            supervisor_client = groq_client
            supervisor_cascade = [(groq_client, m) for m in groq_models_cascade]
            supervisor_display = f"Groq ({groq_models_cascade[0]})"

        # Specialist cascade is always Groq (fast execution)
        specialist_cascade = [(groq_client, m) for m in groq_models_cascade]

        yield {
            "type": "thought",
            "agent_name": "Supervisor",
            "content": f"🧠 Multi-Agent Supervisor activated. Planning via {supervisor_display}...",
        }

        # ── Build supervisor conversation ──
        messages = [{"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT}]
        if conversation_history:
            for turn in conversation_history:
                messages.append({"role": turn.get("role", "user"), "content": turn.get("content", "")})
        messages.append({"role": "user", "content": query})

        # ── Supervisor planning + delegation loop ──
        max_supervisor_turns = 6  # Allow up to 6 delegation rounds
        active_supervisor_idx = 0

        for sup_turn in range(max_supervisor_turns):
            # Call supervisor LLM
            response = None
            last_error = None

            for idx in range(active_supervisor_idx, len(supervisor_cascade)):
                item = supervisor_cascade[idx]
                s_client, s_model = item

                try:
                    response = await s_client.chat.completions.create(
                        model=s_model,
                        messages=messages,
                        tools=SUPERVISOR_TOOLS,
                        tool_choice="auto",
                        temperature=0.1,
                        timeout=60.0,
                    )
                    active_supervisor_idx = idx

                    # Telemetry
                    t = tracer.get_current_trace()
                    if t:
                        usage = getattr(response, "usage", None)
                        p_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
                        c_tok = getattr(usage, "completion_tokens", 0) if usage else 0
                        t.record_token_usage(
                            model=s_model,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            latency_ms=0,
                            call_type="supervisor",
                        )
                    break
                except Exception as e:
                    last_error = e
                    if idx + 1 < len(supervisor_cascade):
                        yield {
                            "type": "thought",
                            "agent_name": "Supervisor",
                            "content": f"⚡ Supervisor failing over from {s_model}...",
                        }
                        continue
                    raise

            if response is None:
                raise last_error or RuntimeError("All supervisor models failed.")

            choice = response.choices[0].message

            # If no tool calls — supervisor is done, yield final answer
            if not choice.tool_calls:
                final_text = choice.content or ""
                yield {"type": "llm_start", "agent_name": "Supervisor"}
                for word in final_text.split(" "):
                    tok = word + " "
                    yield {"type": "content", "content": tok, "token": tok, "agent_name": "Supervisor"}
                    await asyncio.sleep(0.015)
                yield {"type": "llm_done", "full_response": final_text, "agent_name": "Supervisor"}

                # Finish trace and emit telemetry event
                t = tracer.get_current_trace()
                if t:
                    t.finish()
                    yield {
                        "type": "telemetry",
                        "data": t.to_summary_dict(),
                    }
                return

            # Process each tool call (delegation)
            for tool_call in choice.tool_calls:
                func_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except Exception:
                    args = {}

                task_desc = args.get("task", query)

                # Determine which specialist to invoke
                specialist_key = None
                if func_name == "delegate_to_github_agent":
                    specialist_key = "github"
                elif func_name == "delegate_to_jira_agent":
                    specialist_key = "jira"
                elif func_name == "delegate_to_knowledge_agent":
                    specialist_key = "knowledge"

                if specialist_key and specialist_key in self.specialists:
                    specialist = self.specialists[specialist_key]

                    yield {
                        "type": "thought",
                        "agent_name": "Supervisor",
                        "content": f"📋 Delegating to {specialist.display_name}: \"{task_desc[:80]}{'...' if len(task_desc) > 80 else ''}\"",
                    }

                    # Run the specialist and collect events + result
                    specialist_result_content = ""
                    async for event in specialist.execute(
                        task=task_desc,
                        client=groq_client,
                        models_cascade=specialist_cascade,
                        source_filter=source_filter,
                        date_filter=date_filter,
                    ):
                        yield event  # Forward all specialist events to the UI
                        if event.get("type") == "specialist_result":
                            specialist_result_content = event.get("content", "")

                    # Append the delegation result back to the supervisor conversation
                    assistant_msg: Dict[str, Any] = {
                        "role": "assistant",
                        "content": choice.content or None,
                    }
                    if choice.tool_calls:
                        assistant_msg["tool_calls"] = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in choice.tool_calls
                        ]
                    # Only append assistant message once (for the first tool call)
                    if tool_call == choice.tool_calls[0]:
                        messages.append(assistant_msg)

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": specialist_result_content or "No results returned.",
                    })
                else:
                    # Unknown delegation — skip
                    messages.append({
                        "role": "assistant",
                        "content": choice.content or None,
                        "tool_calls": [
                            {
                                "id": tool_call.id,
                                "type": "function",
                                "function": {
                                    "name": func_name,
                                    "arguments": tool_call.function.arguments,
                                },
                            }
                        ],
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": f"Unknown specialist for delegation: {func_name}",
                    })

        # If we exhausted supervisor turns, attempt a final synthesis
        yield {
            "type": "thought",
            "agent_name": "Supervisor",
            "content": "Reached maximum delegation rounds. Generating final synthesis...",
        }

        try:
            messages.append({
                "role": "user",
                "content": "Please provide your final synthesized answer now based on all specialist results above.",
            })
            final_item = supervisor_cascade[active_supervisor_idx]
            f_client, f_model = final_item
            final_res = await f_client.chat.completions.create(
                model=f_model,
                messages=messages,
                temperature=0.2,
                timeout=60.0,
            )
            final_text = final_res.choices[0].message.content or ""

            # Telemetry for supervisor final synthesis
            t = tracer.get_current_trace()
            if t:
                usage = getattr(final_res, "usage", None)
                p_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
                c_tok = getattr(usage, "completion_tokens", 0) if usage else 0
                t.record_token_usage(
                    model=f_model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    latency_ms=0,
                    call_type="supervisor_synthesis",
                )
        except Exception as e:
            logger.error(f"Supervisor final synthesis failed: {e}")
            final_text = "Multi-agent workflow completed but synthesis generation encountered an error."

        yield {"type": "llm_start", "agent_name": "Supervisor"}
        for word in final_text.split(" "):
            tok = word + " "
            yield {"type": "content", "content": tok, "token": tok, "agent_name": "Supervisor"}
            await asyncio.sleep(0.015)
        yield {"type": "llm_done", "full_response": final_text, "agent_name": "Supervisor"}

        # Finish trace and emit telemetry event
        t = tracer.get_current_trace()
        if t:
            t.finish()
            yield {
                "type": "telemetry",
                "data": t.to_summary_dict(),
            }
