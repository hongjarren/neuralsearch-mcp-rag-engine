"""
Semantic & Vector Response Caching Layer
========================================
Implements a fast, vector-similarity cache for LLM syntheses.
When an incoming query has high cosine similarity (>= 0.95) to an existing query,
the cached synthesis is returned immediately:
  - Latency: < 50ms (versus 15,000ms+ for fresh LLM synthesis)
  - Token Cost: $0.00 (versus ~$0.004 per query)
  - FinOps: Automatically tracks cumulative cost and latency savings.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("cache.semantic_cache")

DEFAULT_SIMILARITY_THRESHOLD = 0.95
MAX_CACHE_ENTRIES = 500


@dataclass
class SemanticCacheEntry:
    """Individual cached query-response item with its precomputed dense vector."""
    query: str
    query_embedding: List[float]
    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    agent_mode: str = "single"  # "single" | "multi"
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0
    last_hit_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer_preview": self.answer[:120] + "..." if len(self.answer) > 120 else self.answer,
            "citations_count": len(self.citations),
            "agent_mode": self.agent_mode,
            "created_at": self.created_at,
            "hit_count": self.hit_count,
            "last_hit_at": self.last_hit_at,
        }


class SemanticResponseCache:
    """
    In-memory semantic vector cache using normalized BGE embeddings
    and dot-product cosine similarity.
    """
    _instance: Optional["SemanticResponseCache"] = None
    _lock = threading.Lock()

    def __init__(
        self,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_entries: int = MAX_CACHE_ENTRIES,
    ):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries

        self._entries: List[SemanticCacheEntry] = []
        self._embedding_matrix: Optional[np.ndarray] = None  # Shape: (N, D)

        # FinOps & Performance Telemetry
        self._total_lookups: int = 0
        self._total_hits: int = 0
        self._total_misses: int = 0
        self._estimated_cost_saved_usd: float = 0.0
        self._estimated_latency_saved_ms: float = 0.0
        self._recent_hits: List[Dict[str, Any]] = []

        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "SemanticResponseCache":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _rebuild_matrix(self):
        """Rebuilds the contiguous numpy embedding matrix for vectorized dot product."""
        if not self._entries:
            self._embedding_matrix = None
            return
        vectors = [e.query_embedding for e in self._entries]
        self._embedding_matrix = np.array(vectors, dtype=np.float32)

    def lookup(
        self,
        query: str,
        query_embedding: List[float],
        agent_mode: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> Tuple[Optional[SemanticCacheEntry], float]:
        """
        Checks cache for an existing entry with cosine similarity >= threshold.
        Returns (best_match_entry, similarity_score).
        """
        effective_threshold = threshold if threshold is not None else self.similarity_threshold

        with self._lock:
            self._total_lookups += 1

            if not self._entries or self._embedding_matrix is None:
                self._total_misses += 1
                return None, 0.0

            # Vectorized dot product (embeddings are already L2-normalized)
            query_vec = np.array(query_embedding, dtype=np.float32)
            similarities = np.dot(self._embedding_matrix, query_vec)

            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            if best_score >= effective_threshold:
                entry = self._entries[best_idx]

                # If caller requested a specific agent_mode match, verify it
                if agent_mode and entry.agent_mode != agent_mode:
                    self._total_misses += 1
                    return None, best_score

                # Cache Hit!
                self._total_hits += 1
                entry.hit_count += 1
                entry.last_hit_at = time.time()

                # FinOps savings calculation: Average synthesis ~ 3500 tokens = ~$0.0035 + ~12,000ms latency
                self._estimated_cost_saved_usd += 0.0035
                self._estimated_latency_saved_ms += 12000.0

                self._recent_hits.append({
                    "query": query,
                    "matched_query": entry.query,
                    "similarity": round(best_score, 4),
                    "timestamp": time.time(),
                })
                if len(self._recent_hits) > 20:
                    self._recent_hits.pop(0)

                logger.info(
                    f"[CACHE HIT] Query: '{query[:50]}' matched '{entry.query[:50]}' "
                    f"(Similarity: {best_score:.4f} >= {effective_threshold})"
                )
                return entry, best_score

            self._total_misses += 1
            return None, best_score

    def store(
        self,
        query: str,
        query_embedding: List[float],
        answer: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        agent_mode: str = "single",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SemanticCacheEntry:
        """Stores a newly synthesized response in the semantic cache."""
        if not answer or len(answer.strip()) < 20:
            return None  # Don't cache empty / trivial errors

        with self._lock:
            # Check if identical query already in cache
            for existing in self._entries:
                if existing.query.strip().lower() == query.strip().lower() and existing.agent_mode == agent_mode:
                    existing.answer = answer
                    existing.citations = citations or []
                    existing.metadata = metadata or {}
                    return existing

            # Create new entry
            entry = SemanticCacheEntry(
                query=query.strip(),
                query_embedding=query_embedding,
                answer=answer,
                citations=citations or [],
                agent_mode=agent_mode,
                metadata=metadata or {},
            )

            # Enforce max entries via LRU-like eviction (drop least recently hit)
            if len(self._entries) >= self.max_entries:
                self._entries.sort(key=lambda e: (e.hit_count, e.last_hit_at or 0))
                self._entries.pop(0)

            self._entries.append(entry)
            self._rebuild_matrix()

            logger.info(f"[CACHE STORED] '{query[:50]}' (Total cached: {len(self._entries)})")
            return entry

    def get_stats(self) -> Dict[str, Any]:
        """Returns cache telemetry and FinOps efficiency metrics."""
        with self._lock:
            hit_rate = (self._total_hits / self._total_lookups) if self._total_lookups > 0 else 0.0
            return {
                "total_cached_entries": len(self._entries),
                "total_lookups": self._total_lookups,
                "cache_hits": self._total_hits,
                "cache_misses": self._total_misses,
                "hit_rate_percent": round(hit_rate * 100, 1),
                "similarity_threshold": self.similarity_threshold,
                "max_entries": self.max_entries,
                "estimated_cost_saved_usd": round(self._estimated_cost_saved_usd, 5),
                "estimated_latency_saved_sec": round(self._estimated_latency_saved_ms / 1000.0, 2),
                "recent_hits": list(self._recent_hits),
            }

    def clear(self):
        """Clears all cached vectors and entries."""
        with self._lock:
            self._entries.clear()
            self._embedding_matrix = None
            self._total_lookups = 0
            self._total_hits = 0
            self._total_misses = 0
            self._estimated_cost_saved_usd = 0.0
            self._estimated_latency_saved_ms = 0.0
            self._recent_hits.clear()
            logger.info("[CACHE CLEARED] Semantic response cache emptied.")


# Global cache singleton
semantic_cache = SemanticResponseCache.get_instance()
