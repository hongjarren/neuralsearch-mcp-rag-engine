"""
Vector store management using ChromaDB.
Handles document ingestion, embedding, and retrieval with cosine similarity.
"""
import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)

COLLECTION_NAME = "enterprise_knowledge"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # Fast + high quality


class VectorStore:
    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        # Initialize ChromaDB with persistence
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        # Load embedding model
        logger.info(f"Loading embedding model: {EMBED_MODEL_NAME}")
        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        logger.info("Embedding model loaded.")

        # Get or create collection with cosine distance
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts using BGE model with query prefix."""
        embeddings = self.embed_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed a query with BGE's recommended query prefix."""
        # BGE models work better with this prefix for queries
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        embedding = self.embed_model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding[0].tolist()

    def ingest_documents(self, documents: List[Dict[str, Any]]) -> int:
        """
        Ingest documents into the vector store.
        Returns number of documents added.
        """
        if not documents:
            return 0

        # Check which docs already exist
        existing_ids = set()
        try:
            existing = self.collection.get(include=[])
            existing_ids = set(existing["ids"])
        except Exception:
            pass

        new_docs = [d for d in documents if d["id"] not in existing_ids]
        if not new_docs:
            logger.info("All documents already ingested.")
            return 0

        # Prepare data
        ids = [d["id"] for d in new_docs]
        texts = [d["content"] for d in new_docs]
        metadatas = [
            {
                "source_type": d["source_type"],
                "title": d["title"],
                "date": d.get("date", ""),
                "channel": d.get("channel", ""),
                "space": d.get("space", ""),
                "repo": d.get("repo", ""),
                "author": d.get("author", ""),
                "sha": d.get("sha", ""),
            }
            for d in new_docs
        ]

        logger.info(f"Embedding {len(new_docs)} documents...")
        embeddings = self.embed_texts(texts)

        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(f"Ingested {len(new_docs)} documents into ChromaDB.")
        return len(new_docs)

    def dense_search(
        self,
        query: str,
        top_k: int = 20,
        source_filter: Optional[str] = None,
        date_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform dense vector search.
        Supports optional source_filter ('slack'|'notion'|'github') and
        date_filter ('7d'|'30d') to restrict results by metadata date.
        Returns results sorted by cosine similarity (descending).
        """
        query_embedding = self.embed_query(query)

        # Build ChromaDB where filter
        # Note: ChromaDB $gte operator only supports int/float operands.
        # We filter source_type at the DB level, and apply date_filter in Python post-retrieval.
        where_filter: Dict = {}
        if source_filter:
            where_filter = {"source_type": {"$eq": source_filter}}

        # Fetch candidates (expand if date_filter is active to account for post-filtering)
        fetch_k = top_k * 2 if date_filter else top_k
        n_results = max(1, min(fetch_k, self.collection.count()))
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter

        results = self.collection.query(**kwargs)

        # ChromaDB returns cosine DISTANCE (0=identical, 2=opposite)
        # Convert to similarity score: similarity = 1 - distance/2
        hits = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                cosine_sim = 1.0 - (distance / 2.0)
                hits.append(
                    {
                        "id": doc_id,
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "cosine_distance": distance,
                        "cosine_similarity": round(cosine_sim, 4),
                    }
                )

        # Apply date_filter in Python to avoid ChromaDB string $gte limitation
        if date_filter:
            cutoff = self._date_cutoff(date_filter)
            if cutoff:
                filtered = [
                    h for h in hits
                    if (h.get("metadata", {}).get("date", "") or "")[:10] >= cutoff
                ]
                if filtered:
                    hits = filtered

        return hits[:top_k]

    def _date_cutoff(self, date_filter: str) -> Optional[str]:
        """Return ISO date string cutoff for the given filter window."""
        from datetime import datetime, timedelta
        now = datetime.now()
        if date_filter == "7d":
            cutoff = now - timedelta(days=7)
        elif date_filter == "30d":
            cutoff = now - timedelta(days=30)
        else:
            return None
        return cutoff.strftime("%Y-%m-%d")

    def collection_stats(self) -> Dict[str, Any]:
        """Return collection statistics."""
        count = self.collection.count()
        return {
            "total_documents": count,
            "collection_name": COLLECTION_NAME,
            "embed_model": EMBED_MODEL_NAME,
        }
