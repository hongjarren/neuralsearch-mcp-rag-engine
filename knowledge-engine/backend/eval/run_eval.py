"""
Automated Eval Runner — Phase 1 Benchmark Harness
==================================================
Runs every question in golden_dataset.json through the live retrieval
pipeline + Groq/Nemotron LLM cascade, then scores each response with
the RAG Triad Evaluator and writes a full scorecard report.

Usage (from backend/ directory):
    python -m eval.run_eval                        # Full run, all 30 questions
    python -m eval.run_eval --limit 5              # Quick smoke-test (first 5)
    python -m eval.run_eval --category factual_retrieval   # Category filter
    python -m eval.run_eval --output ./eval/results/

Output:
    eval/results/eval_<timestamp>.json   — Machine-readable full results
    eval/results/eval_<timestamp>.md     — Human-readable Markdown scorecard
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

# Resolve backend/ as root for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.evaluator import RagTriadEvaluator, EvalResult, EvalSummary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval.run_eval")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Setup (reuses production code, no duplication)
# ─────────────────────────────────────────────────────────────────────────────

def _get_retrieval_pipeline():
    """Boot the production 2-stage retrieval pipeline (same as main.py)."""
    from vector_store import VectorStore
    from retrieval import RetrievalPipeline
    vs = VectorStore(persist_dir="./chroma_db")
    return RetrievalPipeline(vector_store=vs, top_k_dense=20, top_k_rerank=5)


async def _generate_answer(query: str, context: str, model_cascade: List) -> tuple[str, float]:
    """
    Generate an LLM answer for a query + context using the Groq/Nemotron cascade.
    Returns (answer_text, latency_ms).
    """
    from openai import AsyncOpenAI, RateLimitError, APIStatusError

    system_prompt = (
        "You are an enterprise knowledge assistant. Answer the user's question "
        "strictly based on the provided context. If the context does not contain "
        "sufficient information, clearly state that you could not find the answer. "
        "Do not fabricate or hallucinate details not present in the context."
    )
    user_msg = f"Context:\n{context}\n\nQuestion: {query}"

    start = time.time()
    for client, model in model_cascade:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=800,
            )
            latency_ms = round((time.time() - start) * 1000, 1)
            return resp.choices[0].message.content.strip(), latency_ms
        except (RateLimitError, APIStatusError) as e:
            logger.warning(f"Model {model} failed ({e}), trying next...")
            continue
        except Exception as e:
            logger.warning(f"Unexpected error with {model}: {e}")
            continue

    return "Error: All models in cascade failed to generate an answer.", 0.0


def _build_llm_cascade():
    """Build the same model cascade used in production (Groq → Nemotron)."""
    from openai import AsyncOpenAI
    cascade = []

    groq_key = os.getenv("OPENAI_API_KEY", "")  # set to Groq key in .env
    groq_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    groq_model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
    if groq_key and not groq_key.startswith("your-"):
        cascade.append((AsyncOpenAI(base_url=groq_url, api_key=groq_key), groq_model))

    nvidia_key = os.getenv("NVIDIA_API_KEY", "")
    nvidia_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    nvidia_model = os.getenv("NVIDIA_ORCHESTRATOR_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
    if nvidia_key and not nvidia_key.startswith("your-"):
        cascade.append((AsyncOpenAI(base_url=nvidia_url, api_key=nvidia_key), nvidia_model))

    if not cascade:
        raise RuntimeError("No LLM providers configured. Check your .env file.")

    return cascade


# ─────────────────────────────────────────────────────────────────────────────
# Core Eval Loop
# ─────────────────────────────────────────────────────────────────────────────

async def run_single_eval(
    item: dict,
    pipeline,
    llm_cascade,
    evaluator: RagTriadEvaluator,
) -> EvalResult:
    """Evaluate one golden dataset item end-to-end."""
    result = EvalResult(
        query_id=item["id"],
        query=item["query"],
        category=item["category"],
        difficulty=item["difficulty"],
    )

    total_start = time.time()

    # ── Step 1: Retrieve context ───────────────────────────────────────────
    logger.info(f"[{item['id']}] Running retrieval...")
    retrieval_start = time.time()
    try:
        loop = asyncio.get_event_loop()
        raw = await loop.run_in_executor(None, lambda: pipeline.retrieve(query=item["query"]))
        retrieval_latency = round((time.time() - retrieval_start) * 1000, 1)
        result.retrieval_latency_ms = retrieval_latency

        top_results = raw.get("top_results", [])
        result.context_chunks_count = len(top_results)
        result.context_chunks = [r["text"][:1200] for r in top_results]

        # Build formatted context for LLM
        formatted_context = "\n\n---\n\n".join(
            f"[Source {i+1}] {r['metadata'].get('title', 'Doc')}:\n{r['text'][:1200]}"
            for i, r in enumerate(top_results)
        )
    except Exception as e:
        logger.error(f"[{item['id']}] Retrieval failed: {e}")
        result.failure_reasons.append(f"Retrieval error: {e}")
        result.total_latency_ms = round((time.time() - total_start) * 1000, 1)
        return result

    # ── Step 2: Generate answer ────────────────────────────────────────────
    logger.info(f"[{item['id']}] Generating answer...")
    answer, llm_latency = await _generate_answer(item["query"], formatted_context, llm_cascade)
    result.answer = answer
    result.llm_latency_ms = llm_latency

    # ── Step 3: Score with RAG Triad ───────────────────────────────────────
    logger.info(f"[{item['id']}] Running RAG Triad evaluation...")
    try:
        scores = await evaluator.evaluate_triple(
            query=item["query"],
            context_chunks=result.context_chunks,
            answer=answer,
        )
        result.context_relevance_score = scores["context_relevance_score"]
        result.context_relevance_reasoning = scores["context_relevance_reasoning"]
        result.faithfulness_score = scores["faithfulness_score"]
        result.faithfulness_reasoning = scores["faithfulness_reasoning"]
        result.answer_relevancy_score = scores["answer_relevancy_score"]
        result.answer_relevancy_reasoning = scores["answer_relevancy_reasoning"]
        result.overall_score = scores["overall_score"]
        result.eval_latency_ms = scores["eval_latency_ms"]
        result.passed = scores["passed"]
    except Exception as e:
        logger.error(f"[{item['id']}] Eval scoring failed: {e}")
        result.failure_reasons.append(f"Scoring error: {e}")

    result.total_latency_ms = round((time.time() - total_start) * 1000, 1)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Report Generation
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(results: List[EvalResult], run_id: str, pass_threshold: float = 0.75) -> EvalSummary:
    """Aggregate individual EvalResults into an EvalSummary."""
    evaluated = [r for r in results if r.overall_score > 0 or r.context_chunks_count > 0]
    passed_list = [r for r in evaluated if r.passed]

    def safe_mean(vals):
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    # Per-category breakdown
    categories = {}
    for r in evaluated:
        if r.category not in categories:
            categories[r.category] = []
        categories[r.category].append(r)

    cat_scores = {}
    for cat, items in categories.items():
        cat_scores[cat] = {
            "count": len(items),
            "passed": sum(1 for i in items if i.passed),
            "mean_overall": safe_mean([i.overall_score for i in items]),
            "mean_faithfulness": safe_mean([i.faithfulness_score for i in items]),
            "mean_context_relevance": safe_mean([i.context_relevance_score for i in items]),
            "mean_answer_relevancy": safe_mean([i.answer_relevancy_score for i in items]),
        }

    return EvalSummary(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_questions=len(results),
        evaluated=len(evaluated),
        passed=len(passed_list),
        failed=len(evaluated) - len(passed_list),
        pass_rate=round(len(passed_list) / len(evaluated) * 100, 1) if evaluated else 0.0,
        mean_context_relevance=safe_mean([r.context_relevance_score for r in evaluated]),
        mean_faithfulness=safe_mean([r.faithfulness_score for r in evaluated]),
        mean_answer_relevancy=safe_mean([r.answer_relevancy_score for r in evaluated]),
        mean_overall=safe_mean([r.overall_score for r in evaluated]),
        category_scores=cat_scores,
        mean_retrieval_latency_ms=safe_mean([r.retrieval_latency_ms for r in evaluated]),
        mean_llm_latency_ms=safe_mean([r.llm_latency_ms for r in evaluated]),
        mean_total_latency_ms=safe_mean([r.total_latency_ms for r in evaluated]),
        pass_threshold=pass_threshold,
    )


def _score_badge(score: float) -> str:
    if score >= 0.85:
        return "🟢"
    elif score >= 0.70:
        return "🟡"
    elif score >= 0.50:
        return "🟠"
    else:
        return "🔴"


def generate_markdown_report(summary: EvalSummary, results: List[EvalResult]) -> str:
    """Generate a human-readable Markdown scorecard."""
    lines = []
    lines.append("# 🧪 LLM Evaluation Report — RAG Triad Scorecard")
    lines.append(f"\n**Run ID:** `{summary.run_id}`  \n**Timestamp:** `{summary.timestamp}`\n")

    # Executive summary
    lines.append("---\n## 📊 Executive Summary\n")
    lines.append(f"| Metric | Score | Status |")
    lines.append(f"|---|---|---|")
    lines.append(f"| **Overall (Mean)** | `{summary.mean_overall:.3f}` | {_score_badge(summary.mean_overall)} |")
    lines.append(f"| Context Relevance | `{summary.mean_context_relevance:.3f}` | {_score_badge(summary.mean_context_relevance)} |")
    lines.append(f"| Faithfulness | `{summary.mean_faithfulness:.3f}` | {_score_badge(summary.mean_faithfulness)} |")
    lines.append(f"| Answer Relevancy | `{summary.mean_answer_relevancy:.3f}` | {_score_badge(summary.mean_answer_relevancy)} |")

    lines.append(f"\n**Pass Rate:** `{summary.pass_rate}%` ({summary.passed}/{summary.evaluated} passed at threshold ≥ {summary.pass_threshold})")
    lines.append(f"\n**Latency Averages (ms):**")
    lines.append(f"- Retrieval: `{summary.mean_retrieval_latency_ms:.0f}ms`")
    lines.append(f"- LLM Generation: `{summary.mean_llm_latency_ms:.0f}ms`")
    lines.append(f"- Total per query: `{summary.mean_total_latency_ms:.0f}ms`")

    # Per-category table
    lines.append("\n---\n## 📂 Results by Category\n")
    lines.append("| Category | Count | Passed | Overall | Faithfulness | Context | Answer |")
    lines.append("|---|---|---|---|---|---|---|")
    for cat, scores in sorted(summary.category_scores.items()):
        lines.append(
            f"| `{cat}` | {scores['count']} | {scores['passed']} "
            f"| {_score_badge(scores['mean_overall'])} `{scores['mean_overall']:.3f}` "
            f"| {_score_badge(scores['mean_faithfulness'])} `{scores['mean_faithfulness']:.3f}` "
            f"| {_score_badge(scores['mean_context_relevance'])} `{scores['mean_context_relevance']:.3f}` "
            f"| {_score_badge(scores['mean_answer_relevancy'])} `{scores['mean_answer_relevancy']:.3f}` |"
        )

    # Failures section
    failed_results = [r for r in results if not r.passed and r.overall_score > 0]
    if failed_results:
        lines.append("\n---\n## ❌ Failed Questions (Below Threshold)\n")
        for r in failed_results:
            lines.append(f"### [{r.query_id}] `{r.category}` · *{r.difficulty}*")
            lines.append(f"> **Query:** {r.query}")
            lines.append(f"- Overall: `{r.overall_score:.3f}` | Faithfulness: `{r.faithfulness_score:.3f}` | Context: `{r.context_relevance_score:.3f}` | Answer: `{r.answer_relevancy_score:.3f}`")
            if r.faithfulness_score < 0.75:
                lines.append(f"- ⚠️ **Faithfulness issue:** {r.faithfulness_reasoning}")
            if r.context_relevance_score < 0.75:
                lines.append(f"- ⚠️ **Context issue:** {r.context_relevance_reasoning}")
            lines.append("")

    # All results table
    lines.append("\n---\n## 📋 Full Results Table\n")
    lines.append("| ID | Category | Difficulty | Overall | Faith | Ctx | Ans | Status |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        status = "✅ Pass" if r.passed else ("❌ Fail" if r.overall_score > 0 else "⚪ Error")
        lines.append(
            f"| `{r.query_id}` | `{r.category}` | {r.difficulty} "
            f"| `{r.overall_score:.3f}` | `{r.faithfulness_score:.3f}` "
            f"| `{r.context_relevance_score:.3f}` | `{r.answer_relevancy_score:.3f}` | {status} |"
        )

    lines.append("\n---\n*Generated by the Knowledge Engine LLM Eval Harness — Phase 1*")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────────────────────

async def main(
    limit: Optional[int] = None,
    category_filter: Optional[str] = None,
    output_dir: str = "./eval/results",
    concurrency: int = 3,
    fail_on_gate: bool = False,
    progress_cb=None,
    cancel_event: Optional[asyncio.Event] = None,
):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logger.info(f"=== Starting Eval Run {run_id} ===")

    # Load golden dataset
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path) as f:
        dataset = json.load(f)

    # Apply filters
    if category_filter:
        dataset = [d for d in dataset if d["category"] == category_filter]
        logger.info(f"Category filter '{category_filter}': {len(dataset)} questions")
    if limit:
        dataset = dataset[:limit]
        logger.info(f"Limit applied: evaluating first {len(dataset)} questions")

    logger.info(f"Evaluating {len(dataset)} questions...")

    # Boot production pipeline
    logger.info("Loading retrieval pipeline (ChromaDB + cross-encoder)...")
    pipeline = _get_retrieval_pipeline()
    logger.info("Pipeline ready.")

    llm_cascade = _build_llm_cascade()
    logger.info(f"LLM cascade: {[m for _, m in llm_cascade]}")

    evaluator = RagTriadEvaluator()

    # Run evaluations with controlled concurrency (avoid rate limit hammering)
    results: List[EvalResult] = []
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_eval(item):
        if cancel_event and cancel_event.is_set():
            raise asyncio.CancelledError("Eval run stopped by user")
        async with semaphore:
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Eval run stopped by user")
            return await run_single_eval(item, pipeline, llm_cascade, evaluator)

    tasks = [asyncio.create_task(bounded_eval(item)) for item in dataset]
    try:
        for i, future in enumerate(asyncio.as_completed(tasks)):
            if cancel_event and cancel_event.is_set():
                for t in tasks:
                    t.cancel()
                raise asyncio.CancelledError("Eval run stopped by user")

            result = await future
            results.append(result)
            status = "✅" if result.passed else "❌"
            logger.info(
                f"{status} [{result.query_id}] overall={result.overall_score:.3f} "
                f"(faith={result.faithfulness_score:.3f}, "
                f"ctx={result.context_relevance_score:.3f}, "
                f"ans={result.answer_relevancy_score:.3f}) "
                f"[{i+1}/{len(dataset)}]"
            )
            if progress_cb:
                try:
                    progress_cb(len(results), len(dataset), result.query_id)
                except Exception:
                    pass
    except (asyncio.CancelledError, GeneratorExit):
        logger.warning(f"Eval run {run_id} was cancelled/stopped.")
        for t in tasks:
            t.cancel()
        raise

    # Sort by query_id for consistent ordering
    results.sort(key=lambda r: r.query_id)

    # Build summary
    summary = build_summary(results, run_id)

    # Save outputs
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    json_path = Path(output_dir) / f"eval_{run_id}.json"
    md_path = Path(output_dir) / f"eval_{run_id}.md"

    # JSON full results
    with open(json_path, "w") as f:
        import dataclasses
        json.dump({
            "summary": dataclasses.asdict(summary),
            "results": [dataclasses.asdict(r) for r in results],
        }, f, indent=2, default=str)

    # Markdown scorecard
    md_report = generate_markdown_report(summary, results)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_report)

    # Console summary
    print("\n" + "=" * 60)
    print(f"  EVAL RUN COMPLETE: {run_id}")
    print("=" * 60)
    print(f"  Questions:        {summary.evaluated} evaluated")
    print(f"  Pass Rate:        {summary.pass_rate}% ({summary.passed}/{summary.evaluated})")
    print(f"  Overall Score:    {summary.mean_overall:.3f}  {_score_badge(summary.mean_overall)}")
    print(f"  Faithfulness:     {summary.mean_faithfulness:.3f}  {_score_badge(summary.mean_faithfulness)}")
    print(f"  Context Rel:      {summary.mean_context_relevance:.3f}  {_score_badge(summary.mean_context_relevance)}")
    print(f"  Answer Rel:       {summary.mean_answer_relevancy:.3f}  {_score_badge(summary.mean_answer_relevancy)}")
    print(f"  Avg Latency:      {summary.mean_total_latency_ms:.0f}ms / query")
    print(f"  JSON Report:      {json_path}")
    print(f"  Markdown Report:  {md_path}")
    print("=" * 60)

    # CI exit code: fail build if faithfulness drops below 0.75
    if summary.mean_faithfulness < 0.75:
        logger.warning(f"CI GATE FAILED: Mean faithfulness {summary.mean_faithfulness:.3f} < 0.75 threshold")
        if fail_on_gate:
            sys.exit(1)

    return summary, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LLM Evaluation Benchmark Harness")
    parser.add_argument("--limit", type=int, default=None, help="Number of questions to evaluate (default: all)")
    parser.add_argument("--category", type=str, default=None,
                        choices=["factual_github", "factual_retrieval", "synthesis", "adversarial", "edge_case", "rag_quality"],
                        help="Filter to a specific category")
    parser.add_argument("--output", type=str, default="./eval/results", help="Output directory for reports")
    parser.add_argument("--concurrency", type=int, default=3, help="Max concurrent evaluations (default: 3)")
    args = parser.parse_args()

    asyncio.run(main(
        limit=args.limit,
        category_filter=args.category,
        output_dir=args.output,
        concurrency=args.concurrency,
        fail_on_gate=True,
    ))
