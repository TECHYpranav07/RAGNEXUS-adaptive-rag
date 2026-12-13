"""Semantic retriever using FAISS vector similarity search.

Wraps a LangChain FAISS index and returns ranked results with
normalized similarity scores (L2 distance → [0, 1] similarity),
BGE query-instruction handling, and near-duplicate filtering.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from langchain_community.vectorstores import FAISS

from config.settings import TOP_K_SEMANTIC


_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _word_set(text: str) -> Set[str]:
    """Extract lowercase word set for lightweight redundancy checking."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


class SemanticRetriever:
    """Retrieve documents by dense-vector semantic similarity.

    Uses the FAISS index's similarity_search_with_score method, applies
    BGE retrieval instruction prefixes when appropriate, reduces
    near-duplicate overlapping chunks, and converts raw L2 distances into
    a 0-to-1 similarity score.
    """

    def __init__(self, faiss_index: FAISS) -> None:
        """Initialise with an existing FAISS vector store.

        Args:
            faiss_index: A LangChain FAISS vector store instance.
        """
        self.faiss_index: FAISS = faiss_index

    def _prepare_query(self, query: str) -> str:
        """Add BGE retrieval instruction prefix when using a BGE embedding model."""
        clean_q = query.strip()
        embedding_fn = getattr(self.faiss_index, "embedding_function", None)
        model_name = getattr(embedding_fn, "model_name", "")
        if (
            isinstance(model_name, str)
            and "bge" in model_name.lower()
            and not clean_q.startswith(_BGE_QUERY_PREFIX)
        ):
            return f"{_BGE_QUERY_PREFIX}{clean_q}"
        return clean_q

    def _diversify_candidates(
        self,
        raw_results: List[Tuple[Any, float]],
        top_k: int,
    ) -> List[Tuple[Any, float]]:
        """Deduplicate exact/whitespace variants and defer near-duplicate chunks."""
        seen_norm: Set[str] = set()
        selected: List[Tuple[Any, float]] = []
        selected_words: List[Set[str]] = []
        deferred: List[Tuple[Any, float]] = []

        for doc, distance in raw_results:
            norm_text = " ".join(doc.page_content.split())
            if norm_text in seen_norm:
                continue
            seen_norm.add(norm_text)

            words = _word_set(norm_text)
            is_near_dup = any(_jaccard(words, prev) > 0.85 for prev in selected_words)
            if is_near_dup:
                deferred.append((doc, distance))
                continue

            selected.append((doc, distance))
            selected_words.append(words)
            if len(selected) >= top_k:
                return selected

        for item in deferred:
            if len(selected) >= top_k:
                break
            selected.append(item)

        return selected[:top_k]

    def retrieve(
        self, query: str, top_k: int = TOP_K_SEMANTIC
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k semantically similar chunks for a query.

        Args:
            query: The user's natural-language question.
            top_k: Number of results to return.

        Returns:
            A list of result dicts, each containing:
                - document: the LangChain Document object
                - score: similarity score in [0, 1]  (higher = more similar)
                - rank: 1-based rank
                - retriever: literal "semantic"
        """
        if not query or not query.strip() or top_k <= 0:
            return []

        prepared_query = self._prepare_query(query)

        index_obj = getattr(self.faiss_index, "index", None)
        ntotal = getattr(index_obj, "ntotal", None)
        can_overfetch = (
            isinstance(ntotal, int)
            and not isinstance(ntotal, bool)
            and ntotal > top_k
        )

        if can_overfetch:
            fetch_k = min(ntotal, max(top_k * 2, top_k + 4))
            raw_results = self.faiss_index.similarity_search_with_score(
                prepared_query, k=fetch_k
            )
            filtered_results = self._diversify_candidates(raw_results, top_k)
        else:
            filtered_results = self.faiss_index.similarity_search_with_score(
                prepared_query, k=top_k
            )

        results: List[Dict[str, Any]] = []
        for rank, (doc, distance) in enumerate(filtered_results, start=1):
            similarity_score: float = 1.0 / (1.0 + float(distance))

            results.append({
                "document": doc,
                "score": similarity_score,
                "rank": rank,
                "retriever": "semantic",
            })

        return results
