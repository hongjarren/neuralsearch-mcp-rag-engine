"""
LLM Evaluation Harness — RAG Triad Evaluator
=============================================
Implements the 3-metric RAG Triad for quantitative quality measurement:

  1. Context Relevance  — Did retrieval surface the needed chunks? (precision of Stage 1+2)
  2. Faithfulness       — Can every LLM claim be grounded in the retrieved context? (hallucination rate)
  3. Answer Relevancy   — Does the final answer directly address the user query?

Method: LLM-as-Judge using the system's own Groq/Nemotron fallback cascade.
  - Zero new library dependencies (no ragas, no deepeval).
  - Each metric scores 0.0–1.0; overall eval score = arithmetic mean.
  - Results saved as JSON + Markdown scorecards.

Usage:
  python -m eval.evaluator --query "What is X?" --context "..." --answer "..."
  or imported as a library via EvalHarness.
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("eval.evaluator")


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ContextChunk:
    """A single retrieved document chunk used as RAG context."""
    chunk_id: str
    text: str
    source_type: str
    title: str
    rerank_score: float = 0.0
    cosine_similarity: float = 0.0


@dataclass
class EvalResult:
    """Full evaluation result for a single query."""
    query_id: str
    query: str
    category: str
    difficulty: str

    # Retrieved context summary
    context_chunks_count: int = 0
    context_chunks: List[str] = field(default_factory=list)

    # Generated answer
    answer: str = ""

    # RAG Triad Scores (0.0 – 1.0)
    context_relevance_score: float = 0.0
    faithfulness_score: float = 0.0
    answer_relevancy_score: float = 0.0
    overall_score: float = 0.0

    # LLM judge reasoning (transparency)
    context_relevance_reasoning: str = ""
    faithfulness_reasoning: str = ""
    answer_relevancy_reasoning: str = ""

    # Operational metrics
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    eval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    # Outcome classification
    passed: bool = False
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    """Aggregate metrics across a full eval run."""
    run_id: str
    timestamp: str
    total_questions: int = 0
    evaluated: int = 0
    passed: int = 0
    failed: int = 0
    pass_rate: float = 0.0

    # Mean RAG Triad scores
    mean_context_relevance: float = 0.0
    mean_faithfulness: float = 0.0
    mean_answer_relevancy: float = 0.0
    mean_overall: float = 0.0

    # Per-category breakdown
    category_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Latency stats (ms)
    mean_retrieval_latency_ms: float = 0.0
    mean_llm_latency_ms: float = 0.0
    mean_total_latency_ms: float = 0.0

    # Threshold used for pass/fail
    pass_threshold: float = 0.75


# ─────────────────────────────────────────────────────────────────────────────
# LLM Judge Client
# ─────────────────────────────────────────────────────────────────────────────

class LLMJudgeClient:
    """
    Thin async wrapper that calls Groq (primary) → Nemotron (fallback)
    to act as an impartial LLM evaluator.
    Uses the cheapest/fastest models to keep eval costs near zero.
    """

    JUDGE_MODELS = [
        # (base_url, api_key_env, model_name)
        (
            "https://api.groq.com/openai/v1",
            "OPENAI_API_KEY",   # which is actually set to Groq key in .env
            "openai/gpt-oss-20b",  # fast, cheap Groq model
        ),
        (
            "https://integrate.api.nvidia.com/v1",
            "NVIDIA_API_KEY",
            "nvidia/nemotron-3-ultra-550b-a55b",
        ),
    ]

    def __init__(self):
        self._clients = []
        self._build_clients()

    def _build_clients(self):
        from openai import AsyncOpenAI
        for base_url, key_env, model in self.JUDGE_MODELS:
            api_key = os.getenv(key_env, "")
            if api_key and not api_key.startswith("your-"):
                self._clients.append((AsyncOpenAI(base_url=base_url, api_key=api_key), model))

        if not self._clients:
            logger.warning("No valid LLM judge clients configured — scores will default to 0.")

    async def judge(self, system_prompt: str, user_prompt: str) -> str:
        """Call LLM judge with failover, return raw response text."""
        from openai import RateLimitError, APIStatusError

        for client, model in self._clients:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
                return resp.choices[0].message.content.strip()
            except (RateLimitError, APIStatusError) as e:
                logger.warning(f"Judge model {model} failed ({e}), trying next...")
                continue
            except Exception as e:
                logger.warning(f"Unexpected judge error with {model}: {e}")
                continue

        return '{"score": 0.0, "reasoning": "All judge models failed."}'


# ─────────────────────────────────────────────────────────────────────────────
# Metric Evaluators
# ─────────────────────────────────────────────────────────────────────────────

CONTEXT_RELEVANCE_SYSTEM = """You are an impartial RAG evaluation judge measuring Context Relevance.
Your task: Assess whether the retrieved context chunks contain the information needed to answer the query.

Scoring criteria:
- 1.0 = Context perfectly addresses the query with precise, on-topic information
- 0.75 = Context mostly addresses the query but includes some noise
- 0.5 = Context partially addresses the query; key information may be missing
- 0.25 = Context is largely irrelevant or only tangentially related
- 0.0 = Context is completely unrelated to the query

Respond ONLY in this exact JSON format (no markdown, no extra text):
{"score": <float 0.0-1.0>, "reasoning": "<one sentence explanation>"}"""

FAITHFULNESS_SYSTEM = """You are an impartial RAG evaluation judge measuring Faithfulness (hallucination detection).
Your task: Assess whether EVERY factual claim in the generated answer can be directly traced to the provided context chunks.

Scoring criteria:
- 1.0 = Every claim is explicitly supported by the context (fully grounded)
- 0.75 = Most claims are supported; minor inferences that are reasonable
- 0.5 = Some claims are unsupported or go beyond what the context states
- 0.25 = Many claims cannot be verified from the context
- 0.0 = The answer contains fabricated information not in the context at all

Respond ONLY in this exact JSON format (no markdown, no extra text):
{"score": <float 0.0-1.0>, "reasoning": "<one sentence explanation>"}"""

ANSWER_RELEVANCY_SYSTEM = """You are an impartial RAG evaluation judge measuring Answer Relevancy.
Your task: Assess whether the generated answer directly and completely addresses the user's question.

Scoring criteria:
- 1.0 = Answer completely and directly resolves the question with no irrelevant content
- 0.75 = Answer mostly addresses the question with minor gaps or tangents
- 0.5 = Answer partially addresses the question; key aspects are missing or vague
- 0.25 = Answer is mostly off-topic or barely touches the actual question
- 0.0 = Answer is completely irrelevant to the question asked

Respond ONLY in this exact JSON format (no markdown, no extra text):
{"score": <float 0.0-1.0>, "reasoning": "<one sentence explanation>"}"""


class RagTriadEvaluator:
    """
    Evaluates a single (query, context, answer) triple using LLM-as-Judge
    for all three RAG Triad metrics.
    """

    def __init__(self, judge_client: Optional[LLMJudgeClient] = None):
        self.judge = judge_client or LLMJudgeClient()

    def _parse_judge_response(self, raw: str) -> Tuple[float, str]:
        """Robustly parse {"score": X, "reasoning": "Y"} from LLM output."""
        try:
            # Try direct parse
            data = json.loads(raw)
            score = float(data.get("score", 0.0))
            reasoning = str(data.get("reasoning", ""))
            return max(0.0, min(1.0, score)), reasoning
        except (json.JSONDecodeError, ValueError):
            pass

        # Fallback: try to extract JSON substring
        import re
        match = re.search(r'\{[^}]+\}', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                score = float(data.get("score", 0.0))
                reasoning = str(data.get("reasoning", ""))
                return max(0.0, min(1.0, score)), reasoning
            except Exception:
                pass

        # Last resort: extract a number
        numbers = re.findall(r'\b(0\.\d+|1\.0|0|1)\b', raw)
        if numbers:
            return max(0.0, min(1.0, float(numbers[0]))), raw[:200]

        return 0.0, f"Parse failed: {raw[:100]}"

    async def evaluate_context_relevance(self, query: str, context_chunks: List[str]) -> Tuple[float, str]:
        """Metric 1: Did retrieval surface relevant chunks?"""
        if not context_chunks:
            return 0.0, "No context chunks were retrieved."

        context_text = "\n\n---\n\n".join(
            f"[Chunk {i+1}]: {chunk[:800]}" for i, chunk in enumerate(context_chunks)
        )
        prompt = f"""QUERY: {query}

RETRIEVED CONTEXT:
{context_text}

Evaluate the Context Relevance score."""

        raw = await self.judge.judge(CONTEXT_RELEVANCE_SYSTEM, prompt)
        return self._parse_judge_response(raw)

    async def evaluate_faithfulness(self, query: str, context_chunks: List[str], answer: str) -> Tuple[float, str]:
        """Metric 2: Are all claims in the answer grounded in context? (Hallucination detector)"""
        if not answer:
            return 0.0, "No answer was generated."
        if not context_chunks:
            return 0.0, "No context was retrieved; cannot verify faithfulness."

        context_text = "\n\n---\n\n".join(
            f"[Chunk {i+1}]: {chunk[:800]}" for i, chunk in enumerate(context_chunks)
        )
        prompt = f"""QUERY: {query}

RETRIEVED CONTEXT:
{context_text}

GENERATED ANSWER:
{answer[:1500]}

Evaluate the Faithfulness score (are all claims in the answer supported by the context?)."""

        raw = await self.judge.judge(FAITHFULNESS_SYSTEM, prompt)
        return self._parse_judge_response(raw)

    async def evaluate_answer_relevancy(self, query: str, answer: str) -> Tuple[float, str]:
        """Metric 3: Does the answer directly resolve the user's query?"""
        if not answer:
            return 0.0, "No answer was generated."

        prompt = f"""QUERY: {query}

GENERATED ANSWER:
{answer[:1500]}

Evaluate the Answer Relevancy score (does the answer directly address what was asked?)."""

        raw = await self.judge.judge(ANSWER_RELEVANCY_SYSTEM, prompt)
        return self._parse_judge_response(raw)

    async def evaluate_triple(
        self,
        query: str,
        context_chunks: List[str],
        answer: str,
    ) -> Dict[str, Any]:
        """
        Run all three RAG Triad evaluations concurrently for a (query, context, answer) triple.
        Returns a dict with all three scores, reasonings, and overall mean.
        """
        eval_start = time.time()

        # Run all three metrics concurrently (3x faster than sequential)
        ctx_rel, faithful, ans_rel = await asyncio.gather(
            self.evaluate_context_relevance(query, context_chunks),
            self.evaluate_faithfulness(query, context_chunks, answer),
            self.evaluate_answer_relevancy(query, answer),
        )

        ctx_score, ctx_reason = ctx_rel
        faith_score, faith_reason = faithful
        ans_score, ans_reason = ans_rel
        overall = round((ctx_score + faith_score + ans_score) / 3, 4)
        eval_latency_ms = round((time.time() - eval_start) * 1000, 1)

        return {
            "context_relevance_score": round(ctx_score, 4),
            "context_relevance_reasoning": ctx_reason,
            "faithfulness_score": round(faith_score, 4),
            "faithfulness_reasoning": faith_reason,
            "answer_relevancy_score": round(ans_score, 4),
            "answer_relevancy_reasoning": ans_reason,
            "overall_score": overall,
            "eval_latency_ms": eval_latency_ms,
            "passed": overall >= 0.75,
        }
