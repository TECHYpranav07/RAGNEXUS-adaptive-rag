"""Adaptive RAG StateGraph assembly using LangGraph."""

from __future__ import annotations

from typing import Any, Dict, Literal
from langgraph.graph import StateGraph, START, END

from workflow.state import RAGGraphState
from workflow.router import constrained_route
from workflow.nodes import (
    route_node,
    retrieve_node,
    grade_context_node,
    rewrite_query_node,
    generate_node,
    verify_grounding_node,
    fallback_node,
)


def decide_after_grading(
    state: RAGGraphState,
) -> Literal["generate", "rewrite_query", "fallback"]:
    """Conditional transition routing based on context grading and retry limits."""
    grade = state.get("context_grade", "inadequate")
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    if grade == "relevant":
        return "generate"
    constraint = constrained_route(state.get("original_query", ""))
    if constraint and constraint[0] == "pageindex":
        return "fallback"
    if retry_count < max_retries:
        return "rewrite_query"
    else:
        return "fallback"


def build_adaptive_rag_graph():
    """Build and compile the adaptive stateful LangGraph for RAGNEXUS."""
    workflow = StateGraph(RAGGraphState)

    # Add all workflow nodes
    workflow.add_node("route", route_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_context", grade_context_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify_grounding", verify_grounding_node)
    workflow.add_node("fallback", fallback_node)

    # Connect workflow edges
    workflow.add_edge(START, "route")
    workflow.add_edge("route", "retrieve")
    workflow.add_edge("retrieve", "grade_context")

    # Conditional branching from grade_context
    workflow.add_conditional_edges(
        "grade_context",
        decide_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "fallback": "fallback",
        },
    )

    # Loop back from rewrite_query to route
    workflow.add_edge("rewrite_query", "route")

    # Generation and verification
    workflow.add_edge("generate", "verify_grounding")
    workflow.add_edge("verify_grounding", END)
    workflow.add_edge("fallback", END)

    return workflow.compile()


def run_adaptive_rag(
    query: str,
    semantic_retriever: Any = None,
    keyword_retriever: Any = None,
    pageindex_retriever: Any = None,
    hybrid_retriever: Any = None,
    llm: Any = None,
    max_retries: int = 2,
    *,
    include_steps: bool = False,
    on_step=None,
    record_memory: bool = True,
    document_chat: bool = False,
) -> RAGGraphState:
    """Convenience runner for executing the compiled adaptive graph.

    Args:
        query: User input query.
        semantic_retriever: SemanticRetriever instance.
        keyword_retriever: KeywordRetriever instance.
        pageindex_retriever: PageIndexRetriever instance.
        hybrid_retriever: HybridRetriever instance.
        llm: ChatGroq or compatible LLM instance.
        max_retries: Maximum permitted retries (default 2).
        include_steps: Include the ordered node results for the UI.

    Returns:
        Final RAGGraphState containing answer, citations, strategy, and diagnostics.
    """
    graph = build_adaptive_rag_graph()

    initial_state: RAGGraphState = {
        "query": query,
        "original_query": query,
        "query_history": [],
        "tried_strategies": [],
        "record_memory": record_memory,
        "document_chat": document_chat,
        "retry_count": 0,
        "max_retries": max_retries,
        "diagnostic_trace": [f"Initiated adaptive RAG for query: '{query}'"],
        "semantic_retriever": semantic_retriever,
        "keyword_retriever": keyword_retriever,
        "pageindex_retriever": pageindex_retriever,
        "hybrid_retriever": hybrid_retriever,
        "llm": llm,
    }

    if not include_steps:
        return graph.invoke(initial_state)

    final_state = initial_state.copy()
    path: list[dict[str, Any]] = [{"node": "question", "query": query}]
    for update in graph.stream(initial_state, stream_mode="updates"):
        for node, values in update.items():
            final_state.update(values)
            step = describe_step(node, final_state)
            path.append(step)
            if on_step:
                on_step(step, final_state)
    final_state["path"] = path
    return final_state


def describe_step(node: str, state: RAGGraphState) -> dict[str, Any]:
    """Expose the fields needed to explain a node without its runtime objects."""
    step: dict[str, Any] = {"node": node, "attempt": state.get("retry_count", 0) + 1}
    if node == "route":
        step.update(strategy=state["strategy"], reason=state["routing_reason"],
                    confidence=state["routing_confidence"])
    elif node == "retrieve":
        passages = []
        for hit in state.get("retrieved_chunks", []):
            document = hit.get("document")
            if document is not None:
                passages.append({
                    "source": document.metadata.get("source", "Document"),
                    "page": document.metadata.get("page_number"),
                    "text": document.page_content,
                })
        step.update(strategy=state.get("retrieval_strategy"), passages=passages)
    elif node == "grade_context":
        step.update(grade=state["context_grade"], reason=state["grade_reason"])
    elif node == "rewrite_query":
        step.update(previous=state["query_history"][-1], query=state["query"])
    elif node == "generate":
        step["outcome"] = state["generation_outcome"]
    elif node == "verify_grounding":
        step.update(citations=len(state.get("citations", [])), grounded=state.get("is_grounded", False))
    elif node == "fallback":
        step["reason"] = state["answer"]
    return step
