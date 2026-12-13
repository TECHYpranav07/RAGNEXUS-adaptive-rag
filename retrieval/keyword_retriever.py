"""Keyword-based retriever using BM25 (Okapi BM25).

Provides sparse / lexical retrieval to complement the dense semantic
retriever, capturing exact keyword matches, technical identifiers, and
quoted phrases that dense embeddings might blur.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set

import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from config.settings import TOP_K_BM25


_STOPWORDS: Set[str] = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "and", "or", "but", "if", "then", "else", "what", "which",
    "who", "whom", "this", "that", "these", "those", "how", "why", "when", "where",
    "can", "could", "would", "should", "will", "shall", "may", "might",
    "tell", "me", "about", "show", "give", "explain", "describe", "find", "locate",
    "please", "exactly", "exact", "define", "definition",
}

_DIRECTIVE_PREFIX_RE = re.compile(
    r"^(?:find\s+exact|keyword\s*:|exact\s*:|locate\s+term\s*:?|contains\s*:|search\s+term\s*:?)\s*",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")


def _singularize(token: str) -> str:
    """Apply conservative plural stripping without altering technical suffixes."""
    if len(token) >= 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize(text: str, *, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving compound identifiers and stripping punctuation."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: List[str] = []

    for tok in raw_tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue

        tokens.append(tok)

        # Also emit split sub-parts for hyphenated/underscored identifiers (e.g. multi-head -> multi, head)
        if any(sep in tok for sep in ("_", "-", ".")):
            for part in re.split(r"[._-]+", tok):
                if len(part) >= 2 and (not remove_stopwords or part not in _STOPWORDS):
                    tokens.append(part)
        else:
            sing = _singularize(tok)
            if sing != tok and (not remove_stopwords or sing not in _STOPWORDS):
                tokens.append(sing)

    if not tokens and remove_stopwords and raw_tokens:
        return raw_tokens
    return tokens


def _extract_quoted_phrases(query: str) -> List[str]:
    """Extract phrases enclosed in single or double quotes."""
    phrases = re.findall(r'"([^"]{2,})"|\'([^\']{2,})\'', query)
    return [p[0] or p[1] for p in phrases if (p[0] or p[1]).strip()]


def _extract_technical_identifiers(query: str) -> List[str]:
    """Extract code-like or exact technical identifiers (snake_case, ALL_CAPS_CODE, alpha+digit)."""
    candidates = re.findall(r"\b[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+\b|\b[A-Z]{2,}[A-Z0-9_]*\d+[A-Z0-9_]*\b|\b[A-Za-z]+\d+\b", query)
    # Exclude pure ordinals like 1st, 2nd, 3rd, 4th
    return [c for c in candidates if not re.match(r"^\d+(?:st|nd|rd|th)$", c, re.IGNORECASE)]


class KeywordRetriever:
    """Retrieve documents by BM25 keyword relevance scoring with exact-match boosting."""

    def __init__(self, documents: List[Document]) -> None:
        """Build a BM25 index over the provided documents.

        Args:
            documents: List of LangChain Document objects to index.
        """
        self.documents: List[Document] = documents

        if not documents:
            self.tokenized_corpus: List[List[str]] = []
            self.corpus_token_sets: List[Set[str]] = []
            self.bm25: BM25Okapi | None = None
            return

        # Tokenize every document's text cleanly
        self.tokenized_corpus = [
            _tokenize(doc.page_content, remove_stopwords=True) for doc in documents
        ]
        self.corpus_token_sets = [set(toks) for toks in self.tokenized_corpus]

        # Ensure BM25Okapi never sees an all-empty corpus
        safe_corpus = [toks if toks else ["__empty__"] for toks in self.tokenized_corpus]
        self.bm25 = BM25Okapi(safe_corpus)

    def retrieve(
        self, query: str, top_k: int = TOP_K_BM25
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-k BM25-scored chunks for a query.

        Args:
            query: The user's query or exact keyword expression.
            top_k: Number of results to return.

        Returns:
            A list of result dicts, each containing:
                - document: the LangChain Document object
                - score: BM25 relevance score with exact-match boost
                - rank: 1-based rank
                - retriever: literal "keyword"
        """
        if not self.documents or self.bm25 is None or not query or not query.strip():
            return []

        cleaned_query = _DIRECTIVE_PREFIX_RE.sub("", query.strip())
        query_tokens: List[str] = _tokenize(cleaned_query, remove_stopwords=True)
        quoted_phrases = _extract_quoted_phrases(query)
        tech_ids = _extract_technical_identifiers(query)

        if not query_tokens and not quoted_phrases and not tech_ids:
            return []

        # Base BM25 scores
        if query_tokens:
            scores = np.array(self.bm25.get_scores(query_tokens), dtype=float)
        else:
            scores = np.zeros(len(self.documents), dtype=float)

        query_token_set = set(query_tokens)

        # Apply exact-phrase / technical-identifier boosts and small-corpus IDF safeguard
        for idx, doc in enumerate(self.documents):
            content = doc.page_content
            content_lower = content.lower()
            boost = 0.0

            for phrase in quoted_phrases:
                if phrase.lower() in content_lower:
                    boost += 5.0

            for ident in tech_ids:
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(ident)}(?![A-Za-z0-9_])", content, re.IGNORECASE):
                    boost += 3.0

            if boost > 0.0:
                scores[idx] = max(0.0, float(scores[idx])) + boost
            elif scores[idx] <= 0.0 and query_token_set:
                overlap = len(query_token_set & self.corpus_token_sets[idx])
                if overlap > 0:
                    scores[idx] = 0.1 * (overlap / len(query_token_set))

        top_indices: np.ndarray = np.argsort(scores)[::-1][:top_k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            score_value: float = float(scores[idx])
            if score_value <= 0:
                continue

            results.append({
                "document": self.documents[idx],
                "score": score_value,
                "rank": len(results) + 1,
                "retriever": "keyword",
            })

        return results
