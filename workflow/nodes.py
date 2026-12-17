"""Workflow nodes for the RAGNEXUS Adaptive LangGraph pipeline."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set
from langchain_core.documents import Document

from workflow.state import RAGGraphState
from workflow.router import constrained_route, route_query_strategy
from utils.citation_formatter import format_citations
from utils.pages import page_numbers, targets_page
from llm.groq_llm import chat_context, format_context, generate_answer


_ESCALATION_ORDER: Dict[str, List[str]] = {
    "bm25": ["hybrid", "vector"],
    "pageindex": ["hybrid", "vector"],
    "vector": ["hybrid", "bm25"],
    "hybrid": ["vector", "bm25"],
}

_GRADING_STOPWORDS = {
    "what", "is", "the", "in", "on", "a", "an", "for", "to", "of", "and",
    "how", "tell", "me", "about", "show", "explain", "describe", "summarize",
    "summary", "discussed", "mentioned", "paper", "document", "section",
    "page", "chapter", "part", "added", "does", "are", "this", "that",
    "there", "please", "can", "you", "give", "find", "which", "where",
    "when", "why", "with", "from", "into", "have", "been",
}


def _is_strategy_configured(state: RAGGraphState, strategy: str) -> bool:
    """Check whether the retriever required for a strategy is present in state."""
    mapping = {
        "vector": "semantic_retriever",
        "bm25": "keyword_retriever",
        "pageindex": "pageindex_retriever",
        "hybrid": "hybrid_retriever",
    }
    key = mapping.get(strategy)
    return bool(key and state.get(key) is not None)


def route_node(state: RAGGraphState) -> RAGGraphState:
    """Analyze query characteristics, select strategy, and escalate on retries."""
    query = state.get("query", "")
    retry_count = state.get("retry_count", 0)
    tried = list(state.get("tried_strategies", []))

    constraint = constrained_route(state.get("original_query") or query)
    strategy, reason, conf = constraint or route_query_strategy(
        query,
        use_memory=state.get("record_memory", True),
        pageindex_retriever=state.get("pageindex_retriever"),
    )
    is_learned = "Learned" in reason or "🧠" in reason

    # On retries, escalate to an untried complementary retriever rather than repeating failure
    if not constraint and retry_count > 0 and strategy in tried:
        for candidate in _ESCALATION_ORDER.get(strategy, []):
            if candidate not in tried and _is_strategy_configured(state, candidate):
                reason = (
                    f"Escalated from '{strategy}' to '{candidate}' after insufficient context "
                    f"on retry {retry_count}."
                )
                strategy = candidate
                conf = 0.78
                is_learned = False
                break

    if strategy not in tried:
        tried.append(strategy)

    trace = list(state.get("diagnostic_trace", []))
    trace.append(f"Routing: Strategy selected '{strategy}' (confidence: {conf:.2f}). Reason: {reason}")

    return {
        **state,
        "strategy": strategy,
        "routing_reason": reason,
        "routing_confidence": conf,
        "is_learned_route": is_learned,
        "tried_strategies": tried,
        "diagnostic_trace": trace,
    }


def retrieve_node(state: RAGGraphState) -> RAGGraphState:
    """Invoke the chosen retriever based on state strategy."""
    strategy = state.get("strategy", "hybrid")
    query = state.get("query", "")
    trace = list(state.get("diagnostic_trace", []))

    retrieved_chunks: List[Dict[str, Any]] = []
    retrieval_strategy = None

    if strategy == "pageindex" and state.get("pageindex_retriever"):
        retrieval_strategy = "pageindex"
        retriever = state["pageindex_retriever"]
        retrieved_chunks = retriever.retrieve(query, top_k=5)
        trace.append(f"Retrieved {len(retrieved_chunks)} chunks via PageIndex")

    elif strategy == "bm25" and state.get("keyword_retriever"):
        retrieval_strategy = "bm25"
        retriever = state["keyword_retriever"]
        retrieved_chunks = retriever.retrieve(query, top_k=5)
        trace.append(f"Retrieved {len(retrieved_chunks)} chunks via BM25 Keyword Search")

    elif strategy == "vector" and state.get("semantic_retriever"):
        retrieval_strategy = "vector"
        retriever = state["semantic_retriever"]
        retrieved_chunks = retriever.retrieve(query, top_k=5)
        trace.append(f"Retrieved {len(retrieved_chunks)} chunks via Vector Semantic Search")

    elif state.get("hybrid_retriever"):
        retrieval_strategy = "hybrid"
        retriever = state["hybrid_retriever"]
        raw_ret = retriever.retrieve(query, top_k_final=5)
        if isinstance(raw_ret, tuple):
            results, meta = raw_ret
        else:
            results, meta = raw_ret, {}
        retrieved_chunks = results
        time_info = f" (Time: {meta.get('retrieval_time_ms', 0)}ms)" if meta else ""
        trace.append(f"Retrieved {len(retrieved_chunks)} chunks via Hybrid RRF{time_info}")

    elif state.get("semantic_retriever"):
        retrieval_strategy = "vector"
        retriever = state["semantic_retriever"]
        retrieved_chunks = retriever.retrieve(query, top_k=5)
        trace.append(f"Retriever fallback: {len(retrieved_chunks)} chunks via Semantic Search")

    # Format context string
    context_docs = [c["document"] for c in retrieved_chunks if "document" in c]
    if state.get("document_chat"):
        context_text, context_count = chat_context(context_docs)
    else:
        context_text, context_count = format_context(context_docs), len(context_docs)

    return {
        **state,
        "retrieved_chunks": retrieved_chunks,
        "retrieval_strategy": retrieval_strategy,
        "context_text": context_text,
        "context_count": context_count,
        "diagnostic_trace": trace,
    }


_EXPLICIT_ELEM_NUM_RE = re.compile(
    r"\b(?:section|sec\.?|subsection|chapter|ch\.?|part|table|figure|fig\.?|equation|eq\.?)\s*(\d+(?:\.\d+)*)\b"
    r"|\b(\d+(?:\.\d+)*)(?:st|nd|rd|th)?\s+(?:section|subsection|chapter|part)\b",
    re.IGNORECASE,
)


def _token_matches_text(token: str, doc_words: Set[str], combined_text: str) -> bool:
    """Match complete words with singular/plural and bounded spelling tolerance."""
    if token in doc_words:
        return True
    if ("_" in token or "-" in token) and token in combined_text:
        return True
    if len(token) >= 4 and token.endswith("s") and token[:-1] in doc_words:
        return True
    if len(token) >= 3 and f"{token}s" in doc_words:
        return True
    if len(token) >= 5:
        for word in doc_words:
            if abs(len(token) - len(word)) <= 2 and SequenceMatcher(None, token, word).ratio() >= 0.80:
                return True
    return False


def _has_matching_structural_target(
    query: str,
    chunks: List[Dict[str, Any]],
    retrieval_strategy: Optional[str],
    max_score: float,
    combined_text: str,
) -> Optional[str]:
    """Return a failure reason if an explicit numbered page/section/table target is missing."""
    page_nums = page_numbers(query)
    if page_nums:
        chunk_pages = {
            c["document"].metadata.get("page_number")
            for c in chunks
            if "document" in c and isinstance(c["document"].metadata.get("page_number"), int)
        }
        if page_nums != chunk_pages:
            return f"Retrieved evidence does not cover exactly the requested pages {sorted(page_nums)}."

    elem_nums = {
        (m[0] or m[1])
        for m in _EXPLICIT_ELEM_NUM_RE.findall(query)
        if (m[0] or m[1])
    }
    if elem_nums:
        if retrieval_strategy == "pageindex" and max_score >= 0.45:
            return None
        has_elem = any(re.search(rf"\b{re.escape(num)}\b", combined_text) for num in elem_nums)
        if not has_elem:
            return f"No retrieved chunks match requested structural reference(s) {sorted(elem_nums)}."

    return None


def grade_context_node(state: RAGGraphState) -> RAGGraphState:
    """Grade whether retrieved chunks contain sufficient topical or structural information."""
    query = state.get("query", "").lower()
    chunks = state.get("retrieved_chunks", [])
    retrieval_strategy = state.get("retrieval_strategy")
    trace = list(state.get("diagnostic_trace", []))

    if not chunks:
        trace.append("Context grading: Inadequate (0 chunks retrieved)")
        return {
            **state,
            "context_grade": "inadequate",
            "grade_reason": "No chunks were retrieved for the query.",
            "diagnostic_trace": trace,
        }

    # Unmatched retrieval fallbacks must never satisfy relevance by default
    if all(c.get("is_fallback") for c in chunks):
        reason = "Retrieved chunks are ungrounded fallback candidates with no query match."
        trace.append(f"Context grading: INADEQUATE. {reason}")
        return {
            **state,
            "context_grade": "inadequate",
            "grade_reason": reason,
            "diagnostic_trace": trace,
        }

    max_score = max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
    combined_text = " ".join(c["document"].page_content.lower() for c in chunks if "document" in c)

    # Reject explicit out-of-range page/section/table targets before score shortcuts
    target_query = (state.get("original_query") or query).lower()
    missing_target_reason = _has_matching_structural_target(
        target_query, chunks, retrieval_strategy, max_score, combined_text
    )
    if missing_target_reason:
        trace.append(f"Context grading: INADEQUATE. {missing_target_reason}")
        return {
            **state,
            "context_grade": "inadequate",
            "grade_reason": missing_target_reason,
            "diagnostic_trace": trace,
        }

    # Strategy-aware acceptance for strong structural or dense semantic matches
    if retrieval_strategy == "pageindex" and max_score >= 0.45:
        reason = f"Context satisfies structural targeting criteria (PageIndex score: {max_score:.2f})."
        trace.append(f"Context grading: RELEVANT. {reason}")
        return {
            **state,
            "context_grade": "relevant",
            "grade_reason": reason,
            "diagnostic_trace": trace,
        }

    if retrieval_strategy == "vector" and max_score >= 0.55:
        reason = f"Context satisfies dense semantic similarity criteria (Vector score: {max_score:.2f})."
        trace.append(f"Context grading: RELEVANT. {reason}")
        return {
            **state,
            "context_grade": "relevant",
            "grade_reason": reason,
            "diagnostic_trace": trace,
        }

    query_tokens = [
        w for w in re.findall(r"\w+", query)
        if w not in _GRADING_STOPWORDS and len(w) > 2
    ]

    doc_words = set(re.findall(r"[a-z0-9]+", combined_text))

    if query_tokens:
        matched_tokens = [t for t in query_tokens if _token_matches_text(t, doc_words, combined_text)]
        overlap_ratio = len(matched_tokens) / len(query_tokens)
        if overlap_ratio >= 0.3:
            grade = "relevant"
            reason = f"Context satisfies relevance criteria (keyword overlap: {overlap_ratio:.1%})."
        else:
            grade = "inadequate"
            reason = f"Context lacks key query terms (keyword overlap only {overlap_ratio:.1%})."
    else:
        # Handle queries with short/numeric tokens (e.g. "AI", "99") or pure meta phrasing
        short_tokens = [
            w for w in re.findall(r"\w+", query)
            if w not in _GRADING_STOPWORDS and len(w) >= 2
        ]
        if short_tokens:
            matched_short = [t for t in short_tokens if _token_matches_text(t, doc_words, combined_text)]
            overlap_ratio = len(matched_short) / len(short_tokens)
            if overlap_ratio >= 0.3:
                grade = "relevant"
                reason = f"Context satisfies relevance criteria (short-token overlap: {overlap_ratio:.1%})."
            else:
                grade = "inadequate"
                reason = f"Context lacks key query terms (short-token overlap only {overlap_ratio:.1%})."
        elif (
            (retrieval_strategy == "pageindex" and max_score < 0.45)
            or (retrieval_strategy == "vector" and max_score < 0.55)
            or (retrieval_strategy == "bm25" and max_score <= 0.0)
        ):
            grade = "inadequate"
            reason = f"No grading tokens matched and {retrieval_strategy} score ({max_score:.2f}) is below threshold."
        else:
            grade = "relevant"
            reason = "Context satisfies relevance criteria for general document query."

    trace.append(f"Context grading: {grade.upper()}. {reason}")

    return {
        **state,
        "context_grade": grade,
        "grade_reason": reason,
        "diagnostic_trace": trace,
    }


def rewrite_query_node(state: RAGGraphState) -> RAGGraphState:
    """Rewrite the query to improve retrieval on the next iteration."""
    query = state.get("query", "")
    retry_count = state.get("retry_count", 0) + 1
    history = list(state.get("query_history", []))
    history.append(query)
    trace = list(state.get("diagnostic_trace", []))

    # Strip conversational filler to focus on core terms
    filler_patterns = [
        r"^(?:please\s+)?(?:tell\s+me|explain|what\s+is|show\s+me|can\s+you\s+find)\s+(?:about\s+)?",
        r"\b(?:in\s+detail|briefly|clearly)\b",
    ]
    rewritten = query
    for pat in filler_patterns:
        rewritten = re.sub(pat, "", rewritten, flags=re.IGNORECASE).strip()

    if not rewritten or rewritten == query:
        # Fallback keyword extraction while preserving numeric and uppercase identifiers
        words = re.findall(r"\w+", query)
        rewritten = " ".join(
            w for w in words
            if len(w) > 3 or w.isdigit() or (w.isupper() and len(w) >= 2)
        )

    trace.append(f"Query rewrite [Retry {retry_count}]: '{query}' -> '{rewritten}'")

    return {
        **state,
        "query": rewritten,
        "retry_count": retry_count,
        "query_history": history,
        "diagnostic_trace": trace,
    }


def generation_error_message(exc: Exception) -> str:
    """Explain provider failures without returning raw request or account details."""
    status = getattr(exc, "status_code", None)
    if status == 429:
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else {}
        message = str(error.get("message", "")) if isinstance(error, dict) else ""
        wait = re.search(r"try again in\s+((?:\d+(?:\.\d+)?[hms]\s*){1,3})", message, re.I)
        limit = "daily request limit" if "requests per day" in message.lower() else "rate limit"
        timing = f"in {wait[1].strip()}" if wait else "later"
        return f"Groq reached the {limit} for this model. Retry {timing} or choose another model in Settings."
    if status == 401:
        return "Groq rejected the API key. Update it in Settings."
    if status in (403, 404) or getattr(exc, "code", "") in ("model_decommissioned", "model_not_found"):
        return "This model is unavailable for your account. Refresh models in Settings and choose another."
    if status == 413:
        return "The request exceeds this model’s size limit. Shorten the question or choose another model."
    if status == 400:
        return "Groq rejected the request. Try a different model or a shorter question."
    if type(exc).__name__ in ("APIConnectionError", "APITimeoutError", "TimeoutError"):
        return "Could not reach Groq. Check your connection and retry."
    return "Answer generation failed. Retry your question or check the routing trace for the error type."


def generate_node(state: RAGGraphState) -> RAGGraphState:
    """Generate answer grounded in retrieved context using LLM or structured formatter."""
    query = state.get("original_query", state.get("query", ""))
    chunks = state.get("retrieved_chunks", [])
    llm = state.get("llm")
    trace = list(state.get("diagnostic_trace", []))

    context_docs = [c["document"] for c in chunks if "document" in c]

    rate_limited = False
    if llm is not None:
        try:
            if state.get("document_chat"):
                answer, gen_time = generate_answer(query, context_docs, llm, chat_passages=state["context_text"])
            else:
                answer, gen_time = generate_answer(query, context_docs, llm)
            outcome = "generated"
            trace.append(f"LLM Generation completed in {gen_time:.2f}ms")
        except Exception as exc:
            answer = generation_error_message(exc)
            rate_limited = getattr(exc, "status_code", None) == 429
            outcome = "error"
            trace.append(f"LLM generation failed ({type(exc).__name__})")
    else:
        # Offline or test fallback without live LLM
        answer = f"Answer synthesized from {len(context_docs)} document chunks."
        outcome = "offline"
        trace.append("Generation synthesized in offline mode")

    if state.get("document_chat"):
        if outcome == "generated" and answer.strip().lower().rstrip(".") == "information not found in uploaded documents":
            outcome = "fallback"
        available = format_citations([c for c in chunks if "document" in c][:state["context_count"]])
        if outcome == "fallback" and targets_page(query) and available:
            answer = ("I found the requested page, but could not confirm an answer from its passages. "
                      "Open the retrieval path to review the text.")
        cited = {}

        def resolve(match):
            number = int(match[1])
            if not 1 <= number <= len(available):
                return "[source unavailable]"
            cited[number] = {**available[number - 1], "number": number}
            return f"[Chunk {number}]"

        answer = re.sub(r"\[chunk\s+(\d{1,6})\]", resolve, answer, flags=re.I)
        citations = list(cited.values())
    else:
        citations = format_citations(chunks)

    return {
        **state,
        "answer": answer,
        "generation_outcome": outcome,
        "rate_limited": rate_limited,
        "citations": citations,
        "diagnostic_trace": trace,
    }


def verify_grounding_node(state: RAGGraphState) -> RAGGraphState:
    """Verify answer citations and ensure strict context grounding."""
    answer = state.get("answer", "")
    citations = state.get("citations", [])
    trace = list(state.get("diagnostic_trace", []))

    if state.get("generation_outcome") == "error":
        is_grounded = False
        trace.append("Grounding skipped because generation failed.")
    elif state.get("generation_outcome") == "fallback":
        is_grounded = False
        trace.append("The supplied passages did not answer the question.")
    elif not citations or "[source unavailable]" in answer:
        is_grounded = False
        trace.append("Some or all source references are missing or unavailable.")
    else:
        is_grounded = True
        trace.append(f"Found {len(citations)} passage references. Claim accuracy was not checked.")

        # Self-improving update: record verified relevant experience into memory
        if (
            state.get("record_memory", True)
            and citations
            and state.get("context_grade") == "relevant"
            and state.get("generation_outcome") != "error"
        ):
            try:
                from workflow.learning_memory import default_learning_memory
                query_to_learn = state.get("original_query") or state.get("query", "")
                strategy = state.get("retrieval_strategy") or state.get("strategy", "hybrid")
                default_learning_memory.record_experience(
                    query=query_to_learn,
                    strategy=strategy,
                    score=0.90,
                    is_grounded=True,
                    citations_count=len(citations),
                    feedback="auto",
                )
                trace.append("Learning Memory: Auto-recorded verified trajectory for future routing optimization")
            except Exception as mem_err:
                trace.append(f"Learning Memory notice: {mem_err}")

    return {
        **state,
        "is_grounded": is_grounded,
        "diagnostic_trace": trace,
    }


def fallback_node(state: RAGGraphState) -> RAGGraphState:
    """Explicit fallback when retrieval cannot find grounding context after retries."""
    trace = list(state.get("diagnostic_trace", []))
    trace.append(f"Fallback triggered: Maximum retries ({state.get('retry_count', 0)}) reached without sufficient context.")

    answer = "Information not found in uploaded documents."
    if targets_page(state.get("original_query", "")):
        answer = ("Requested page information not found in uploaded documents. "
                  "Check the PDF page number, try one page at a time, or check for scanned pages without readable text.")
    return {
        **state,
        "answer": answer,
        "generation_outcome": "fallback",
        "citations": [],
        "is_grounded": True,
        "diagnostic_trace": trace,
    }
