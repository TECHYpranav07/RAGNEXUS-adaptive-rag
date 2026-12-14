"""Hybrid retriever combining semantic and keyword search via Reciprocal Rank Fusion.

RRF is a simple, effective technique that merges ranked lists from different
retrievers without requiring score normalization.  The weighted fused score for
a document is:  sum( weight_i / (k + rank_i) )  across all retrievers that returned it.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from retrieval.semantic_retriever import SemanticRetriever
from retrieval.keyword_retriever import KeywordRetriever
from config.settings import RRF_K, TOP_K_SEMANTIC, TOP_K_BM25


class HybridRetriever:
    """Fuse semantic (dense) and keyword (sparse) retrieval with query-adaptive RRF."""

    def __init__(
        self,
        semantic_retriever: Optional[SemanticRetriever] = None,
        keyword_retriever: Optional[KeywordRetriever] = None,
        faiss_index: Optional[Any] = None,
    ) -> None:
        """Store both sub-retrievers, supporting FAISS index input directly.

        Args:
            semantic_retriever: FAISS-based semantic retriever instance.
            keyword_retriever: BM25-based keyword retriever instance.
            faiss_index: A FAISS vector store instance. If provided, semantic_retriever is built from it.
        """
        if semantic_retriever is not None:
            self.semantic_retriever = semantic_retriever
        elif faiss_index is not None:
            from retrieval.semantic_retriever import SemanticRetriever as DefaultSemanticRetriever
            self.semantic_retriever = DefaultSemanticRetriever(faiss_index)
        else:
            raise ValueError("Either semantic_retriever or faiss_index must be supplied to HybridRetriever.")

        self.keyword_retriever = keyword_retriever

    # ----- internal helpers ------------------------------------------------

    @staticmethod
    def _content_hash(text: str) -> str:
        """Return an MD5 hex digest for a whitespace-trimmed chunk's page_content."""
        return hashlib.md5(text.strip().encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_adaptive_weights(query: str) -> Tuple[float, float]:
        """Determine (semantic_weight, keyword_weight) based on query cues."""
        clean_q = query.strip()
        lower_q = clean_q.lower()

        has_quotes = bool(re.search(r'["\'].{2,}?["\']', clean_q))
        has_tech_id = bool(
            re.search(r"\b[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+\b|\b[A-Z]{2,}[A-Z0-9_]*\d+\b", clean_q)
        )
        has_acronyms_or_numbers = bool(re.search(r"\b[A-Z]{2,6}\b|\b\d+(?:\.\d+)?\b", clean_q))

        is_conceptual = any(
            lower_q.startswith(p)
            for p in (
                "explain", "why ", "how does", "how do", "describe",
                "summarize", "what is the difference", "in simple terms",
            )
        )

        if has_quotes or has_tech_id:
            return 1.0, 1.25
        if is_conceptual and not has_acronyms_or_numbers:
            return 1.25, 1.0
        if has_acronyms_or_numbers and not is_conceptual:
            return 1.0, 1.15
        return 1.0, 1.0

    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        k: int = RRF_K,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """Merge two ranked result lists using weighted Reciprocal Rank Fusion.

        Args:
            semantic_results: Ranked results from the semantic retriever.
            keyword_results: Ranked results from the keyword retriever.
            k: RRF constant (default 60).  Higher values dampen rank differences.
            semantic_weight: Multiplier for dense semantic rank contribution.
            keyword_weight: Multiplier for sparse keyword rank contribution.

        Returns:
            A single fused list of result dicts, sorted by descending RRF score.
            Each dict contains: document, score (RRF), rank, retrievers (list).
        """
        fused_scores: Dict[str, float] = {}
        doc_map: Dict[str, Any] = {}
        retriever_map: Dict[str, List[str]] = {}

        for result in semantic_results:
            content_hash = self._content_hash(result["document"].page_content)
            rrf_score = semantic_weight / (k + result["rank"])
            fused_scores[content_hash] = fused_scores.get(content_hash, 0.0) + rrf_score
            doc_map[content_hash] = result["document"]
            retriever_map.setdefault(content_hash, []).append("semantic")

        for result in keyword_results:
            content_hash = self._content_hash(result["document"].page_content)
            rrf_score = keyword_weight / (k + result["rank"])
            fused_scores[content_hash] = fused_scores.get(content_hash, 0.0) + rrf_score
            doc_map.setdefault(content_hash, result["document"])
            retriever_map.setdefault(content_hash, []).append("keyword")

        sorted_hashes = sorted(
            fused_scores.keys(), key=lambda h: fused_scores[h], reverse=True
        )

        fused_results: List[Dict[str, Any]] = []
        for rank, content_hash in enumerate(sorted_hashes, start=1):
            fused_results.append({
                "document": doc_map[content_hash],
                "score": fused_scores[content_hash],
                "rank": rank,
                "retrievers": sorted(set(retriever_map[content_hash])),
            })

        return fused_results

    def _deduplicate(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate chunks based on content hash and re-number ranks."""
        seen: set[str] = set()
        unique: List[Dict[str, Any]] = []

        for result in results:
            content_hash = self._content_hash(result["document"].page_content)
            if content_hash not in seen:
                seen.add(content_hash)
                result["rank"] = len(unique) + 1
                unique.append(result)

        return unique

    # ----- public API ------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k_semantic: Optional[int] = None,
        top_k_bm25: Optional[int] = None,
        top_k_final: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run full hybrid retrieval: semantic + keyword → adaptive weighted RRF fusion.

        Args:
            query: The user's question.
            top_k_semantic: How many results to fetch from the semantic retriever.
            top_k_bm25: How many results to fetch from the keyword retriever.
            top_k_final: If set, truncate the final fused list to this many results.

        Returns:
            A tuple of (fused_results, metrics).
        """
        start_time: float = time.time()

        if top_k_semantic is None:
            top_k_semantic = (
                max(TOP_K_SEMANTIC, min(top_k_final * 2, 15))
                if top_k_final is not None
                else TOP_K_SEMANTIC
            )
        if top_k_bm25 is None:
            top_k_bm25 = (
                max(TOP_K_BM25, min(top_k_final * 2, 15))
                if top_k_final is not None
                else TOP_K_BM25
            )

        semantic_weight, keyword_weight = self._compute_adaptive_weights(query)

        # 1. Retrieve from available sub-retrievers
        semantic_results = self.semantic_retriever.retrieve(query, top_k=top_k_semantic)
        keyword_results = (
            self.keyword_retriever.retrieve(query, top_k=top_k_bm25)
            if self.keyword_retriever is not None
            else []
        )

        # 2. Fuse with weighted RRF
        fused_results = self._reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        # 3. Deduplicate and ensure sequential ranks
        fused_results = self._deduplicate(fused_results)

        # 4. Optionally truncate
        if top_k_final is not None:
            fused_results = fused_results[:top_k_final]

        elapsed_ms: float = (time.time() - start_time) * 1000.0

        metrics: Dict[str, Any] = {
            "retrieval_time_ms": round(elapsed_ms, 2),
            "num_semantic": len(semantic_results),
            "num_keyword": len(keyword_results),
            "num_fused": len(fused_results),
            "semantic_weight": semantic_weight,
            "keyword_weight": keyword_weight,
        }

        return fused_results, metrics
