"""
Human-in-the-Loop (HITL) Action Manager
Manages stateful pending actions requiring user approval before executing write operations.
"""
import asyncio
import logging
import time
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# How long to retain resolved/timed-out actions before eviction (seconds)
_RESOLVED_ACTION_TTL = 300   # 5 minutes — enough to audit, not enough to leak indefinitely


class PendingAction:
    def __init__(self, action_id: str, tool: str, arguments: Dict[str, Any], prompt: str):
        self.action_id = action_id
        self.tool = tool
        self.arguments = arguments
        self.prompt = prompt
        self.status = "pending"  # "pending", "approved", "rejected", "timed_out"
        self.created_at = time.time()
        self.decision_by: Optional[str] = None
        # Use get_running_loop() — safe in ASGI; get_event_loop() can return a
        # stale or incorrect loop in uvicorn/asyncio worker contexts, causing
        # Future.set_result() to target a different loop than the awaiting coroutine.
        self.loop = asyncio.get_running_loop()
        self.future: asyncio.Future = self.loop.create_future()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "tool": self.tool,
            "arguments": self.arguments,
            "prompt": self.prompt,
            "status": self.status,
            "created_at": self.created_at,
        }


class HITLManager:
    """Coordinates Human-in-the-Loop authorizations across API and SSE loops."""

    _instance = None

    def __init__(self):
        self._actions: Dict[str, PendingAction] = {}

    @classmethod
    def get_instance(cls) -> "HITLManager":
        if cls._instance is None:
            cls._instance = HITLManager()
        return cls._instance

    def purge_stale(self, max_age_seconds: float = _RESOLVED_ACTION_TTL) -> int:
        """
        Evicts resolved, rejected, or timed-out actions older than max_age_seconds.
        Called automatically before each new action is registered to keep the dict bounded.
        Cancels dangling Futures to release asyncio loop references.
        """
        now = time.time()
        stale = [
            action_id
            for action_id, action in self._actions.items()
            if action.status != "pending" and (now - action.created_at) > max_age_seconds
        ]
        for action_id in stale:
            action = self._actions.pop(action_id)
            # Cancel the Future if somehow still undone — releases the event loop reference
            if not action.future.done():
                action.future.cancel()
        if stale:
            logger.debug(f"HITLManager: purged {len(stale)} stale actions.")
        return len(stale)

    def create_pending_action(self, tool: str, arguments: Dict[str, Any], prompt: str) -> PendingAction:
        # Evict stale resolved actions before adding a new one — keeps dict bounded
        self.purge_stale()
        action_id = f"act_{uuid.uuid4().hex[:8]}"
        action = PendingAction(action_id, tool, arguments, prompt)
        self._actions[action_id] = action
        logger.info(f"Registered pending HITL action {action_id} for tool '{tool}'")
        return action

    def resolve_action(self, action_id: str, approved: bool, user: str = "operator") -> bool:
        action = self._actions.get(action_id)
        if not action or action.status != "pending":
            return False

        action.status = "approved" if approved else "rejected"
        action.decision_by = user
        if not action.future.done():
            action.future.set_result(approved)
        logger.info(f"Resolved HITL action {action_id} -> {action.status} (by {user})")
        return True

    def get_action(self, action_id: str) -> Optional[PendingAction]:
        return self._actions.get(action_id)

    def get_pending_actions(self) -> list[Dict[str, Any]]:
        """Returns only currently pending actions. Stale resolved actions are not included."""
        return [
            a.to_dict()
            for a in self._actions.values()
            if a.status == "pending"
        ]
