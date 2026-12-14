"""Router module for adaptive 4-way retrieval strategy selection.

Analyzes query intent and document structure signals across all four systems:
  1. Structural cues (pages, sections in any word order, tables/figures, headings) -> 'pageindex'
  2. Exact identifiers / lexical lookups (quotes, codes, short keywords, metrics) -> 'bm25'
  3. Multi-faceted / domain-scoped / comparative-with-constraints queries -> 'hybrid'
  4. Conceptual / thematic / explanatory questions -> 'vector'
  5. Fallback -> 'hybrid'
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple
from workflow.learning_memory import default_learning_memory


_PAGEINDEX_PAGE_PATTERNS = [
    r"\b(?:page|pg|p\.?)\s*\d+\b",
    r"\bpages?\s*\d+\s*(?:-|to|through|–|—)\s*\d+\b",
    r"\bpp\.?\s*\d+\s*-\s*\d+\b",
    r"\b(?:\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|final|opening|cover)\s+page\b",
]

_PAGEINDEX_SECTION_PATTERNS = [
    r"\b(?:section|sec\.?|subsection|chapter|ch\.?|part|appendix)\s*(?:\d+(?:\.\d+)*|(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\b)",
    r"\b(?:\d+(?:\.\d+)*(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|final)\s+(?:section|subsection|chapter|part)\b",
]

_PAGEINDEX_ELEMENT_PATTERNS = [
    r"\b(?:table of contents|toc|outline|document structure|list of sections|all sections|headings|executive summary|abstract|appendix|bibliography|references section)\b",
    r"\b(?:table|figure|fig\.?|chart|diagram|algorithm|equation|eq\.?)\s*\d+(?:\.\d+)*\b",
]

_CONCEPTUAL_STARTERS = (
    "what is the difference between",
    "explain",
    "why ",
    "how does",
    "how do",
    "how is",
    "how are",
    "how can",
    "how to",
    "describe",
    "discuss",
    "elaborate",
    "clarify",
    "summarize",
    "summary of",
    "overview of",
    "in simple terms",
    "what does it mean",
)

_THEMATIC_CUES_RE = re.compile(
    r"\b(?:"
    r"what is (?:the|this) (?:paper|document|article|report|file|text) about|"
    r"what is this about|"
    r"main idea|main topic|key takeaway|key concepts?|core concept|"
    r"purpose of|goal of|motivation behind|intuition behind|"
    r"concept of|benefits of|advantages of|limitations of|importance of|significance of"
    r")\b",
    re.IGNORECASE,
)

_NON_BARE_STARTERS = (
    "what", "why", "how", "explain", "describe", "summarize",
    "tell", "overview", "discuss", "compare", "who", "when", "where", "which",
)

_GENERIC_IN_PHRASES = (
    "in simple terms",
    "in detail",
    "in brief",
    "in short",
    "in summary",
    "in the paper",
    "in this paper",
    "in the document",
    "in this document",
    "in the article",
    "in this article",
)


def _match_heading_in_corpus(
    clean_q: str,
    pageindex_retriever: Optional[Any],
    structure_index: Optional[Dict[str, Any]],
) -> Optional[Tuple[str, int, float]]:
    """Check whether the query directly names a multi-word heading in the indexed corpus."""
    if pageindex_retriever is not None and hasattr(pageindex_retriever, "match_document_heading"):
        return pageindex_retriever.match_document_heading(clean_q)
    if structure_index:
        from retrieval.pageindex_retriever import PageIndexRetriever
        temp = PageIndexRetriever([], structure_index=structure_index)
        return temp.match_document_heading(clean_q)
    return None


def _is_hybrid_multifaceted(clean_q: str, lower_q: str) -> Optional[str]:
    """Detect genuinely multi-faceted, comparative, or domain-scoped queries for Hybrid."""
    # 1. Multi-part compound questions combining two distinct question intents
    if re.search(r"\band\s+(?:what|how|why|which|when|where)\b", lower_q):
        return "Multi-part query combining distinct reasoning and lookup intents suits Hybrid RRF"

    # 2. Comparative queries with multiple entities, metrics, or constraints
    if re.search(r"\b(?:compare|comparison|versus|vs\.?)\b", lower_q):
        has_constraints = bool(
            re.search(r"\b(?:and|on|with|using|in terms of|metrics?|scores?|accuracy|latency|speed|cost|performance)\b", lower_q)
            or re.search(r"\b[A-Z]{2,6}\b|\b\d+(?:\.\d+)?\b", clean_q)
        )
        if has_constraints:
            return "Comparative multi-entity query with constraints benefits from Hybrid RRF"

    # 3. Domain-scoped conceptual queries ("What is <concept> in <domain context>?")
    if not lower_q.startswith("what is the difference between") and not any(
        phrase in lower_q for phrase in _GENERIC_IN_PHRASES
    ):
        if re.match(
            r"^(?:what\s+(?:is|are)|how\s+(?:is|are))\s+.+?\s+(?:in|for|within|across|during)\s+\w+\s+\w+",
            lower_q,
        ):
            return "Domain-scoped conceptual query benefits from fused semantic and keyword retrieval"

    # 4. Long complex queries (>= 12 words) combining conceptual phrasing and specific tokens
    words = re.findall(r"\b\w+\b", clean_q)
    if len(words) >= 12:
        has_conceptual = any(
            k in lower_q for k in ("explain", "how", "why", "what", "describe", "analyze", "evaluate", "compare")
        )
        has_specifics = bool(
            re.search(r"\b[A-Z]{2,6}\b|\b\d+(?:\.\d+)?\b", clean_q)
            or re.search(r"\b(?:score|rate|latency|parameter|dimension|budget|cost)\b", lower_q)
        )
        if has_conceptual and has_specifics:
            return "Complex query combining conceptual reasoning and specific technical criteria suits Hybrid RRF"

    return None


def _route_by_heuristics(
    clean_q: str,
    lower_q: str,
    pageindex_retriever: Optional[Any],
    structure_index: Optional[Dict[str, Any]],
) -> Tuple[str, str, float]:
    """Classify query intent deterministically across PageIndex, BM25, Hybrid, and Vector."""
    # 1. Structural cues -> PageIndex
    for pattern in _PAGEINDEX_PAGE_PATTERNS + _PAGEINDEX_SECTION_PATTERNS + _PAGEINDEX_ELEMENT_PATTERNS:
        match = re.search(pattern, lower_q)
        if match:
            return (
                "pageindex",
                f"The question refers to “{match.group()}”, a clue to look in the document structure.",
                0.92,
            )

    # Case-sensitive check for uppercase lettered sections like "Appendix A" or "Part B"
    letter_sec_match = re.search(
        r"\b(?:section|sec\.?|subsection|chapter|ch\.?|part|appendix)\s+[A-Z]\b",
        clean_q,
    )
    if letter_sec_match:
        return (
            "pageindex",
            f"The question refers to “{letter_sec_match.group()}”, a clue to look in the document structure.",
            0.90,
        )

    # Document-aware heading match against indexed sections
    heading_match = _match_heading_in_corpus(clean_q, pageindex_retriever, structure_index)
    if heading_match is not None:
        title, page, _ = heading_match
        return (
            "pageindex",
            f'Query matches document section "{title}" (page {page}).',
            0.88,
        )

    # 2. Strong exact lexical / identifier cues -> BM25
    if re.search(r'["\'].{2,}?["\']', clean_q):
        return (
            "bm25",
            "Query contains exact quoted text suited for BM25 lexical matching",
            0.90,
        )

    has_exact_directive = any(
        lower_q.startswith(prefix)
        for prefix in ("find exact", "keyword:", "exact:", "locate term", "contains:", "search term:")
    ) or bool(
        re.search(
            r"\b(?:exact phrase|exact match|exact quote|verbatim|where does it mention|occurrences of|mentions of)\b",
            lower_q,
        )
        or re.search(r"\bwhere is .{1,50} mentioned\b", lower_q)
    )
    if has_exact_directive:
        return (
            "bm25",
            "Query uses an explicit exact-keyword or verbatim lookup directive",
            0.88,
        )

    has_technical_id = bool(
        re.search(r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b", clean_q)
        or re.search(r"\b(?:[A-Za-z]+\d+(?:\.\d+)*|v\d+\.\d+|[A-Za-z]+-\d+(?:\.\d+)*)\b", clean_q)
        or re.search(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b", clean_q)
    )
    if has_technical_id:
        return (
            "bm25",
            "Query contains technical identifiers, error codes, or versioned tokens for exact BM25 matching",
            0.87,
        )

    # 3. Multi-faceted / compound / domain-scoped queries -> Hybrid
    hybrid_reason = _is_hybrid_multifaceted(clean_q, lower_q)
    if hybrid_reason:
        return "hybrid", hybrid_reason, 0.80

    # 4. Lookup / short keyword / acronym queries -> BM25
    words = re.findall(r"[A-Za-z0-9_-]+", clean_q)
    first_word = words[0].lower() if words else ""
    if 1 <= len(words) <= 4 and first_word not in _NON_BARE_STARTERS:
        return (
            "bm25",
            "Short bare keyword query is best resolved via sparse BM25 lexical ranking",
            0.84,
        )

    exact_lookup_starters = (
        "how many", "how much", "what is the value", "what value",
        "what is the score", "what score", "what is the formula", "what formula",
        "define ", "definition of ", "list all ", "who wrote", "who are the authors", "when was ",
    )
    if any(lower_q.startswith(p) for p in exact_lookup_starters) or re.search(
        r"\bwhat does [A-Z0-9]{2,} stand for\b", clean_q
    ):
        return (
            "bm25",
            "Query asks for a specific factual value, definition, or acronym lookup suited to BM25",
            0.84,
        )

    starts_conceptual = any(lower_q.startswith(s) for s in _CONCEPTUAL_STARTERS)
    if not starts_conceptual and re.search(r"\b(?:[A-Z]{2,6}|BM25)\b", clean_q):
        return (
            "bm25",
            "Query targets a specific uppercase technical acronym suited to exact BM25 matching",
            0.82,
        )

    # 5. Conceptual / semantic / thematic queries -> Vector
    if starts_conceptual or _THEMATIC_CUES_RE.search(lower_q):
        return (
            "vector",
            "Query is a broad conceptual or thematic question suited for dense semantic search",
            0.83,
        )

    if re.match(r"^(?:what\s+(?:is|are)|tell\s+me\s+about)\s+.+", lower_q):
        return (
            "vector",
            "Single-concept explanatory question is best matched via dense semantic embeddings",
            0.81,
        )

    # 6. Default fallback -> Hybrid
    return (
        "hybrid",
        "Query benefits from fused semantic and keyword retrieval via Reciprocal Rank Fusion",
        0.72,
    )


def route_query_strategy(
    query: str,
    use_memory: bool = True,
    structure_index: Optional[Dict[str, Any]] = None,
    pageindex_retriever: Optional[Any] = None,
) -> Tuple[str, str, float]:
    """Determine the optimal retrieval strategy based on query signals and learned memory.

    Args:
        query: User input query.
        use_memory: Whether to check self-improving experience memory before heuristics.
        structure_index: Optional pre-extracted PageIndex structure dict.
        pageindex_retriever: Optional PageIndexRetriever for heading-aware routing.

    Returns:
        A tuple of (strategy_name, reasoning, confidence):
            - strategy_name: one of "pageindex", "bm25", "vector", "hybrid"
            - reasoning: concise explanation of the decision
            - confidence: float score between 0.0 and 1.0
    """
    clean_q = query.strip()
    if not clean_q:
        return "hybrid", "Empty query default", 0.5

    lower_q = clean_q.lower()

    # 0. Check Learned Experience Memory (Self-Improving fast-track)
    if use_memory:
        if hasattr(default_learning_memory, "lookup_strategy_with_meta"):
            learned_strat, conf, matched_q, feedback = default_learning_memory.lookup_strategy_with_meta(clean_q)
        else:
            learned_strat, conf, matched_q = default_learning_memory.lookup_strategy(clean_q)
            feedback = None

        if learned_strat and conf >= 0.65:
            if feedback == "positive" or learned_strat != "hybrid":
                return (
                    learned_strat,
                    f"🧠 Learned routing: past experience '{matched_q}' succeeded with {learned_strat} (confidence: {conf:.2f})",
                    conf,
                )

            # For auto-recorded "hybrid" memories, let strong specialized heuristics win
            heur_strat, heur_reason, heur_conf = _route_by_heuristics(
                clean_q, lower_q, pageindex_retriever, structure_index
            )
            if heur_strat in ("pageindex", "bm25", "vector") and heur_conf >= 0.80:
                return heur_strat, heur_reason, heur_conf

            return (
                learned_strat,
                f"🧠 Learned routing: past experience '{matched_q}' succeeded with {learned_strat} (confidence: {conf:.2f})",
                conf,
            )

    return _route_by_heuristics(clean_q, lower_q, pageindex_retriever, structure_index)
