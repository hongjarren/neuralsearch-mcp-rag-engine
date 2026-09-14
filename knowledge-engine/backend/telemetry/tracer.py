"""
Distributed Trace & Span Tracking Engine
========================================
Lightweight, zero-overhead telemetry harness for tracing user queries,
retrieval pipelines, tool executions, and LLM completions.
"""
import asyncio
import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from .cost_tracker import GlobalCostTracker, TokenUsageRecord, calculate_cost

logger = logging.getLogger("telemetry.tracer")

# ContextVar for propagating active trace across async coroutines
active_trace_var: contextvars.ContextVar[Optional["Trace"]] = contextvars.ContextVar(
    "active_trace", default=None
)


@dataclass
class Span:
    """Individual unit of timed work in an execution trace."""
    name: str
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"  # "ok" | "error"
    error_message: Optional[str] = None

    def finish(self, status: str = "ok", error: Optional[str] = None):
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)
        self.status = status
        if error:
            self.error_message = str(error)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "metadata": self.metadata,
            "error_message": self.error_message,
        }


class SpanContextManager:
    """Synchronous context manager for timing a span."""
    def __init__(self, trace: "Trace", span: Span):
        self.trace = trace
        self.span = span

    def __enter__(self) -> Span:
        return self.span

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.span.finish(status="error", error=str(exc_val))
        else:
            self.span.finish(status="ok")
        return False


class AsyncSpanContextManager:
    """Asynchronous context manager for timing an async span."""
    def __init__(self, trace: "Trace", span: Span):
        self.trace = trace
        self.span = span

    async def __aenter__(self) -> Span:
        return self.span

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.span.finish(status="error", error=str(exc_val))
        else:
            self.span.finish(status="ok")
        return False


@dataclass
class Trace:
    """End-to-end execution trace for an incoming user query / agent turn."""
    trace_id: str = field(default_factory=lambda: f"trc_{uuid.uuid4().hex[:12]}")
    session_id: Optional[str] = None
    query: Optional[str] = None
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration_ms: float = 0.0
    spans: List[Span] = field(default_factory=list)
    token_records: List[TokenUsageRecord] = field(default_factory=list)
    failovers: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "active"  # "active", "completed", "error"
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def span(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> SpanContextManager:
        """Create and enter a synchronous span."""
        s = Span(name=name, metadata=metadata or {})
        self.spans.append(s)
        return SpanContextManager(self, s)

    def async_span(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> AsyncSpanContextManager:
        """Create and enter an asynchronous span."""
        s = Span(name=name, metadata=metadata or {})
        self.spans.append(s)
        return AsyncSpanContextManager(self, s)

    def record_token_usage(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float = 0.0,
        call_type: str = "orchestrator",
    ) -> TokenUsageRecord:
        """Records token usage locally on the trace and updates global telemetry."""
        record = GlobalCostTracker.get_instance().record_usage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            call_type=call_type,
        )
        self.token_records.append(record)
        return record

    def record_failover(self, from_model: str, to_model: str, reason: str):
        """Logs a zero-delay model failover event on the trace."""
        self.failovers.append({
            "from_model": from_model,
            "to_model": to_model,
            "reason": reason,
            "timestamp": time.time(),
        })

    def finish(self, status: str = "completed", error: Optional[str] = None):
        """Marks the trace as finished and calculates total execution metrics."""
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)
        self.status = status
        if error:
            self.error = str(error)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.token_records)

    @property
    def total_completion_tokens(self) -> int:
        return sum(r.completion_tokens for r in self.token_records)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.estimated_cost_usd for r in self.token_records), 6)

    @property
    def models_used(self) -> List[str]:
        seen = []
        for r in self.token_records:
            if r.model not in seen:
                seen.append(r.model)
        return seen

    def to_summary_dict(self) -> dict:
        """Lightweight summary dict for streaming SSE events."""
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "duration_ms": self.duration_ms or round((time.time() - self.start_time) * 1000, 2),
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "estimated_cost_usd": self.total_cost_usd,
            "models_used": self.models_used,
            "failover_count": len(self.failovers),
            "span_count": len(self.spans),
        }

    def to_dict(self) -> dict:
        """Full waterfall dict for REST inspection."""
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "query": self.query,
            "timestamp": self.timestamp,
            "duration_ms": self.duration_ms or round((time.time() - self.start_time) * 1000, 2),
            "status": self.status,
            "error": self.error,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "estimated_cost_usd": self.total_cost_usd,
            "models_used": self.models_used,
            "failover_count": len(self.failovers),
            "failovers": self.failovers,
            "token_records": [r.to_dict() for r in self.token_records],
            "spans": [s.to_dict() for s in self.spans],
        }


class TraceRegistry:
    """
    Thread-safe in-memory ring buffer holding recent traces.
    Provides querying, aggregations, and percentiles for observability.
    """
    _instance: Optional["TraceRegistry"] = None
    _lock = threading.Lock()

    def __init__(self, max_traces: int = 200):
        self.max_traces = max_traces
        self._traces: List[Trace] = []
        self._trace_map: Dict[str, Trace] = {}
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "TraceRegistry":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def start_trace(self, query: Optional[str] = None, session_id: Optional[str] = None) -> Trace:
        """Initializes a new Trace, stores it, and binds it to contextvars."""
        t = Trace(query=query, session_id=session_id)
        with self._lock:
            self._traces.append(t)
            self._trace_map[t.trace_id] = t
            # Prune ring buffer if oversized
            if len(self._traces) > self.max_traces:
                removed = self._traces.pop(0)
                self._trace_map.pop(removed.trace_id, None)

        active_trace_var.set(t)
        return t

    def get_current_trace(self) -> Optional[Trace]:
        """Returns the active trace for the current async task context."""
        return active_trace_var.get()

    def get_trace(self, trace_id: str) -> Optional[Trace]:
        """Fetch a specific trace by ID."""
        with self._lock:
            return self._trace_map.get(trace_id)

    def list_traces(self, limit: int = 50, session_id: Optional[str] = None) -> List[dict]:
        """List recent traces in reverse chronological order."""
        with self._lock:
            traces = list(self._traces)

        if session_id:
            traces = [t for t in traces if t.session_id == session_id]

        traces.sort(key=lambda t: t.start_time, reverse=True)
        return [t.to_dict() for t in traces[:limit]]

    def get_summary(self) -> dict:
        """Calculates aggregate metrics across recent traces."""
        with self._lock:
            traces = [t for t in self._traces if t.status != "active"]

        if not traces:
            return {
                "total_traces": 0,
                "avg_duration_ms": 0.0,
                "p50_duration_ms": 0.0,
                "p95_duration_ms": 0.0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
                "error_rate": 0.0,
                "global_stats": GlobalCostTracker.get_instance().get_stats(),
            }

        durations = sorted([t.duration_ms for t in traces if t.duration_ms > 0])
        total_tokens = sum(t.total_tokens for t in traces)
        total_cost = sum(t.total_cost_usd for t in traces)
        errors = sum(1 for t in traces if t.status == "error")

        p50 = durations[len(durations) // 2] if durations else 0.0
        p95_idx = int(len(durations) * 0.95)
        p95 = durations[min(p95_idx, len(durations) - 1)] if durations else 0.0
        avg_dur = round(sum(durations) / len(durations), 2) if durations else 0.0

        return {
            "total_traces": len(traces),
            "avg_duration_ms": avg_dur,
            "p50_duration_ms": p50,
            "p95_duration_ms": p95,
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 6),
            "error_rate": round(errors / len(traces), 4) if traces else 0.0,
            "global_stats": GlobalCostTracker.get_instance().get_stats(),
        }

    def reset(self):
        """Clears all in-memory traces and resets global tracker."""
        with self._lock:
            self._traces.clear()
            self._trace_map.clear()
        GlobalCostTracker.get_instance().reset()


# Singleton accessor
tracer = TraceRegistry.get_instance()
