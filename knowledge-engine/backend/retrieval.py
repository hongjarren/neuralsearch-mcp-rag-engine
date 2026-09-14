"""
Two-stage retrieval pipeline:
Stage 1: Dense vector search (ChromaDB + BGE embeddings)
Stage 2: Cross-encoder reranking (BAAI/bge-reranker-base)
"""
import logging
import time
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import numpy as np

logger = logging.getLogger(__name__)

RERANKER_MODEL = "BAAI/bge-reranker-base"  # ~280MB, good quality/speed trade-off


class CrossEncoderReranker:
    """
    Local deep learning cross-encoder reranker.
    Loads BAAI/bge-reranker-base and scores (query, passage) pairs.
    """

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        logger.info(f"Loading cross-encoder reranker: {RERANKER_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER_MODEL,
            torch_dtype=torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()
        self._loaded = True
        logger.info(f"Reranker loaded on {self.device}")

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """
        Score each (query, passage) pair and return candidates
        sorted by rerank score descending.
        """
        self._ensure_loaded()

        if not candidates:
            return []

        # Build input pairs
        pairs = [(query, c["text"][:2048]) for c in candidates]  # truncate long docs

        all_scores = []
        start_time = time.time()

        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i : i + batch_size]
                encoded = self.tokenizer(
                    [p[0] for p in batch],
                    [p[1] for p in batch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)

                logits = self.model(**encoded).logits
                # bge-reranker outputs a single logit; sigmoid for probability
                scores = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                if scores.ndim == 0:
                    scores = np.array([float(scores)])
                all_scores.extend(scores.tolist())

        rerank_latency_ms = round((time.time() - start_time) * 1000, 1)
        logger.info(
            f"Reranked {len(candidates)} candidates in {rerank_latency_ms}ms"
        )

        # Attach scores
        for cand, score in zip(candidates, all_scores):
            cand["rerank_score"] = round(float(score), 4)

        # Sort by rerank score descending
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked, rerank_latency_ms


class RetrievalPipeline:
    """
    Orchestrates the two-stage retrieval pipeline:
    1. Dense vector search → top-K candidates
    2. Cross-encoder reranking → top-N final results
    """

    def __init__(self, vector_store, top_k_dense: int = 20, top_k_rerank: int = 5):
        self.vector_store = vector_store
        self.top_k_dense = top_k_dense
        self.top_k_rerank = top_k_rerank
        self.reranker = CrossEncoderReranker()

    def retrieve(
        self,
        query: str,
        source_filter: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full two-stage retrieval.
        Returns detailed pipeline metrics and results.
        """
        pipeline_start = time.time()

        # ── Stage 1: Dense Vector Search ─────────────────────────────────
        stage1_start = time.time()
        dense_results = self.vector_store.dense_search(
            query=query,
            top_k=self.top_k_dense,
            source_filter=source_filter,
            date_filter=date_filter,
        )
        stage1_latency = round((time.time() - stage1_start) * 1000, 1)

        # ── Stage 2: Cross-Encoder Reranking ─────────────────────────────
        stage2_start = time.time()
        if dense_results:
            reranked, rerank_latency_ms = self.reranker.rerank(query, dense_results)
            top_results = reranked[: self.top_k_rerank]
        else:
            top_results = []
            rerank_latency_ms = 0.0

        stage2_latency = round((time.time() - stage2_start) * 1000, 1)
        total_latency = round((time.time() - pipeline_start) * 1000, 1)

        # Build pipeline metadata
        pipeline_meta = {
            "query": query,
            "stage1_dense_search": {
                "model": "BAAI/bge-small-en-v1.5",
                "candidates_retrieved": len(dense_results),
                "top_k_requested": self.top_k_dense,
                "latency_ms": stage1_latency,
            },
            "stage2_reranking": {
                "model": RERANKER_MODEL,
                "candidates_in": len(dense_results),
                "candidates_out": len(top_results),
                "latency_ms": stage2_latency,
            },
            "total_latency_ms": total_latency,
        }

        # Build score comparison data for visualization
        # Show ALL dense results with their scores for comparison chart
        score_comparison = []
        for item in dense_results[: self.top_k_dense]:
            score_comparison.append(
                {
                    "id": item["id"],
                    "title": item["metadata"].get("title", item["id"]),
                    "source_type": item["metadata"].get("source_type", "unknown"),
                    "cosine_similarity": item["cosine_similarity"],
                    "cosine_distance": item["cosine_distance"],
                    "rerank_score": item.get("rerank_score", None),
                    "in_top_results": item["id"] in [r["id"] for r in top_results],
                }
            )

        return {
            "pipeline_meta": pipeline_meta,
            "dense_results": dense_results,
            "top_results": top_results,
            "score_comparison": score_comparison,
        }
