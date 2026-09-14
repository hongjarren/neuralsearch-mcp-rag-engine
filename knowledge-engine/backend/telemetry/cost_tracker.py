"""
Token Usage & Cost Attribution Engine
=====================================
Calculates token usage and exact USD costs for enterprise LLM workloads
across Nemotron, Groq, OpenAI, and fallback models.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
from typing import Dict, Optional

logger = logging.getLogger("telemetry.cost_tracker")

# Pricing matrix: (cost_per_million_input_tokens, cost_per_million_output_tokens)
# Rates in USD per 1,000,000 tokens (Standard industry benchmark)
PRICING_TABLE: Dict[str, tuple[float, float]] = {
    # NVIDIA Nemotron Models
    "nvidia/nemotron-3-ultra-550b-a55b": (1.20, 1.20),
    "nvidia/nemotron-4-340b-instruct": (0.80, 0.80),
    "nvidia/llama-3.1-nemotron-70b-instruct": (0.35, 0.40),

    # Groq Hosted Open Models
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-70b-versatile": (0.59, 0.79),
    "llama3-70b-8192": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama3-8b-8192": (0.05, 0.08),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "gemma2-9b-it": (0.20, 0.20),
    "openai/gpt-oss-20b": (0.15, 0.60),

    # OpenAI Reference Pricing
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4-turbo": (10.00, 30.00),
    "text-embedding-3-small": (0.02, 0.00),

    # Default / Unknown Fallback
    "_default": (0.50, 1.00),
}


def get_model_rates(model_name: str) -> tuple[float, float]:
    """Resolves (input_rate_per_m, output_rate_per_m) for any model name."""
    if not model_name:
        return PRICING_TABLE["_default"]

    model_clean = model_name.strip().lower()

    # Exact match
    for key, rates in PRICING_TABLE.items():
        if key.lower() == model_clean:
            return rates

    # Substring / family match
    if "nemotron" in model_clean or "550b" in model_clean:
        return PRICING_TABLE["nvidia/nemotron-3-ultra-550b-a55b"]
    if "70b" in model_clean:
        return PRICING_TABLE["llama-3.3-70b-versatile"]
    if "8b" in model_clean:
        return PRICING_TABLE["llama-3.1-8b-instant"]
    if "gpt-4o-mini" in model_clean:
        return PRICING_TABLE["gpt-4o-mini"]
    if "gpt-4o" in model_clean:
        return PRICING_TABLE["gpt-4o"]
    if "mixtral" in model_clean:
        return PRICING_TABLE["mixtral-8x7b-32768"]

    return PRICING_TABLE["_default"]


def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """
    Computes exact USD cost for a model invocation down to 6 decimal places.
    Formula: (prompt_tokens / 1,000,000 * input_rate) + (completion_tokens / 1,000,000 * output_rate)
    """
    input_rate, output_rate = get_model_rates(model)
    prompt_cost = (max(0, prompt_tokens) / 1_000_000.0) * input_rate
    completion_cost = (max(0, completion_tokens) / 1_000_000.0) * output_rate
    return round(prompt_cost + completion_cost, 6)


@dataclass
class TokenUsageRecord:
    """Individual record of token usage for a single model completion."""
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_ms: float = 0.0
    call_type: str = "orchestrator"  # "orchestrator", "synthesis", "eval_judge"
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "latency_ms": self.latency_ms,
            "call_type": self.call_type,
            "timestamp": self.timestamp,
        }


class GlobalCostTracker:
    """Thread-safe accumulator for application-wide token & cost telemetry."""

    _instance: Optional["GlobalCostTracker"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._total_cost_usd: float = 0.0
        self._total_calls: int = 0
        self._model_breakdown: Dict[str, Dict[str, float]] = {}
        self._started_at: str = datetime.now(timezone.utc).isoformat()

    @classmethod
    def get_instance(cls) -> "GlobalCostTracker":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def record_usage(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float = 0.0,
        call_type: str = "orchestrator",
    ) -> TokenUsageRecord:
        """Records an LLM call into global accounting and returns the record."""
        total_tokens = prompt_tokens + completion_tokens
        cost = calculate_cost(model, prompt_tokens, completion_tokens)

        with self._lock:
            self._total_prompt_tokens += prompt_tokens
            self._total_completion_tokens += completion_tokens
            self._total_cost_usd += cost
            self._total_calls += 1

            if model not in self._model_breakdown:
                self._model_breakdown[model] = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                }

            mb = self._model_breakdown[model]
            mb["calls"] += 1
            mb["prompt_tokens"] += prompt_tokens
            mb["completion_tokens"] += completion_tokens
            mb["total_tokens"] += total_tokens
            mb["cost_usd"] = round(mb["cost_usd"] + cost, 6)

        return TokenUsageRecord(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            call_type=call_type,
        )

    def get_stats(self) -> dict:
        """Returns snapshot of cumulative application-wide token & cost statistics."""
        with self._lock:
            return {
                "started_at": self._started_at,
                "total_calls": self._total_calls,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "total_tokens": self._total_prompt_tokens + self._total_completion_tokens,
                "total_cost_usd": round(self._total_cost_usd, 6),
                "model_breakdown": dict(self._model_breakdown),
            }

    def reset(self):
        """Resets the tracker counters (useful for benchmarks & test runs)."""
        with self._lock:
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._total_cost_usd = 0.0
            self._total_calls = 0
            self._model_breakdown.clear()
            self._started_at = datetime.now(timezone.utc).isoformat()
