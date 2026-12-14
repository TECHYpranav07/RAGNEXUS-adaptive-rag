"""State definition for RAGNEXUS Adaptive LangGraph workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict
from langchain_core.documents import Document


class RAGGraphState(TypedDict, total=False):
    """Explicit state passing through the adaptive RAG workflow graph."""

    # Query inputs & tracking
    query: str
    original_query: str
    query_history: List[str]

    # Strategy & routing
    strategy: str  # "vector" | "bm25" | "pageindex" | "hybrid"
    routing_reason: str
    routing_confidence: float
    is_learned_route: bool
    tried_strategies: List[str]
    record_memory: bool
    document_chat: bool
    context_count: int

    # Retrieval
    retrieved_chunks: List[Dict[str, Any]]
    retrieval_strategy: Optional[str]
    context_text: str

    # Context Grading & Retries
    context_grade: str  # "relevant" | "inadequate"
    grade_reason: str
    retry_count: int
    max_retries: int

    # Generation & Grounding
    answer: str
    citations: List[Dict[str, Any]]
    is_grounded: bool
    diagnostic_trace: List[str]
    generation_outcome: str
    rate_limited: bool
    path: List[Dict[str, Any]]

    # Shared runtime references
    semantic_retriever: Any
    keyword_retriever: Any
    pageindex_retriever: Any
    hybrid_retriever: Any
    llm: Any
