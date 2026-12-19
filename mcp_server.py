"""MCP server exposing RAGNEXUS Adaptive RAG to Hermes Agent (and Telegram)."""

from __future__ import annotations

import io
import logging
import os
import sys
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Any, Literal

# Ensure project root is on sys.path regardless of caller's working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer  # mcp 2.x  # noqa: E402
except ImportError:  # pragma: no cover
    from mcp.server.fastmcp import FastMCP as _MCPServer  # mcp 1.x  # noqa: E402

# Send logs to stderr so stdout stays strictly JSON-RPC for MCP stdio transport.
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
logger = logging.getLogger("ragnexus.mcp")

mcp = _MCPServer(
    "ragnexus",
    instructions=(
        "RAGNEXUS Adaptive Multi-Strategy RAG server. Use index_documents to load "
        "local PDF, DOCX, or TXT files (including files received on Telegram), "
        "ask_ragnexus to answer questions with automatic routing across Vector, "
        "BM25, PageIndex, and Hybrid retrieval, list_indexed_documents / "
        "clear_indexed_documents to manage the corpus, and evaluate_corpus to "
        "run deterministic ground-truth evaluation."
    ),
)

_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
_state_lock = Lock()
_indexed_paths: list[Path] = []
_corpus: Any = None


def _get_llm(model: str = ""):
    from dotenv import dotenv_values
    from config.settings import DEFAULT_GROQ_MODEL, GROQ_API_KEY
    from llm.groq_llm import get_groq_llm

    api_key = os.getenv("GROQ_API_KEY", "").strip() or GROQ_API_KEY
    if not api_key:
        for candidate in (
            _PROJECT_ROOT / ".env",
            Path.home() / ".hermes" / ".env",
            Path(os.getenv("LOCALAPPDATA", "")) / "hermes" / ".env",
        ):
            if candidate.is_file():
                val = (dotenv_values(candidate).get("GROQ_API_KEY") or "").strip()
                if val:
                    api_key = val
                    break
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not configured. Set GROQ_API_KEY in .env or Hermes MCP env."
        )
    chosen_model = model.strip() or DEFAULT_GROQ_MODEL
    return get_groq_llm(model_name=chosen_model, api_key=api_key)


def _build_upload_adapter(path: Path) -> SimpleNamespace:
    raw = path.read_bytes()
    return SimpleNamespace(
        filename=path.name,
        size=len(raw),
        file=io.BytesIO(raw),
    )


def _format_citations(chunks: list[dict], limit: int = 4) -> str:
    seen: list[str] = []
    for item in chunks:
        doc = item.get("document") if isinstance(item, dict) else item
        meta = getattr(doc, "metadata", None) or {}
        src = meta.get("source") or "document"
        page = meta.get("page_number")
        label = f"{src} (p. {page})" if page is not None else str(src)
        if label not in seen:
            seen.append(label)
        if len(seen) >= limit:
            break
    return ", ".join(seen) if seen else "None"


@mcp.tool()
def index_documents(
    file_paths: list[str],
    replace: bool = False,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> str:
    """Index one or more local PDF, DOCX, or TXT files into RAGNEXUS.

    Args:
        file_paths: Absolute or relative paths to local documents to index.
        replace: If True, clears previously indexed documents before indexing.
        chunk_size: Character chunk size (default 800).
        chunk_overlap: Character overlap between chunks (default 120).
    """
    global _corpus, _indexed_paths

    if not file_paths:
        return "Error: provide at least one file path to index."
    if chunk_size < 100 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        return "Error: invalid chunk_size or chunk_overlap."

    resolved: list[Path] = []
    errors: list[str] = []
    for raw_path in file_paths:
        p = Path(raw_path).expanduser().resolve()
        if not p.is_file():
            errors.append(f"File not found: {raw_path}")
            continue
        if p.suffix.lower() not in _ALLOWED_EXTENSIONS:
            errors.append(
                f"Unsupported file type '{p.suffix}' for {p.name} (allowed: PDF, DOCX, TXT)."
            )
            continue
        resolved.append(p)

    if not resolved:
        return "Failed to index documents:\n" + "\n".join(f"- {e}" for e in errors)

    from frontend.workspace import index_documents as build_corpus

    with _state_lock:
        if replace:
            target_paths = list(dict.fromkeys(resolved))
        else:
            existing_by_name = {p.name: p for p in _indexed_paths}
            for p in resolved:
                existing_by_name[p.name] = p
            target_paths = list(existing_by_name.values())

        uploads = [_build_upload_adapter(p) for p in target_paths]
        try:
            corpus, warnings = build_corpus(uploads, chunk_size, chunk_overlap)
        except Exception as exc:
            return f"Indexing failed: {exc}"

        _corpus = corpus
        _indexed_paths = target_paths

    lines = [
        f"Indexed {len(corpus.files)} document(s) ({corpus.chunk_count} total chunks) into RAGNEXUS:",
    ]
    for f in corpus.files:
        lines.append(f"- {f['name']} ({f['chunks']} chunks)")
    if warnings:
        lines.append("\nWarnings:")
        lines.extend(f"- {w}" for w in warnings)
    if errors:
        lines.append("\nSkipped:")
        lines.extend(f"- {e}" for e in errors)
    return "\n".join(lines)


@mcp.tool()
def list_indexed_documents() -> str:
    """List the documents currently indexed in RAGNEXUS."""
    with _state_lock:
        corpus = _corpus
    if corpus is None:
        return "No documents are currently indexed in RAGNEXUS. Send or specify a PDF, DOCX, or TXT file to index first."

    lines = [f"RAGNEXUS corpus: {len(corpus.files)} file(s), {corpus.chunk_count} total chunks."]
    for f in corpus.files:
        lines.append(f"- {f['name']} ({f['chunks']} chunks)")
    return "\n".join(lines)


@mcp.tool()
def clear_indexed_documents() -> str:
    """Clear all currently indexed documents from RAGNEXUS memory."""
    global _corpus, _indexed_paths
    with _state_lock:
        _corpus = None
        _indexed_paths = []
    return "Cleared all indexed documents from RAGNEXUS."


def _format_retrieved_passages(chunks: list[dict], limit: int = 5) -> str:
    parts: list[str] = []
    for idx, item in enumerate(chunks[:limit], start=1):
        doc = item.get("document") if isinstance(item, dict) else item
        meta = getattr(doc, "metadata", None) or {}
        src = meta.get("source") or "document"
        page = meta.get("page_number")
        header = f"[{idx}] {src}" + (f" (p. {page})" if page is not None else "")
        text = (getattr(doc, "page_content", "") or "").strip()
        if text:
            parts.append(f"{header}\n{text}")
    return "\n\n".join(parts)


@mcp.tool()
def ask_ragnexus(
    question: str,
    strategy: Literal["adaptive", "vector", "bm25", "pageindex", "hybrid"] = "adaptive",
    model: str = "",
) -> str:
    """Answer a question against the indexed RAGNEXUS documents.

    Args:
        question: The user's question.
        strategy: 'adaptive' (auto-routes across vector/bm25/pageindex/hybrid with grading & rewrite)
                  or force a specific retriever: 'vector', 'bm25', 'pageindex', 'hybrid'.
        model: Optional Groq model override (defaults to settings.DEFAULT_GROQ_MODEL).
    """
    q = (question or "").strip()
    if not q:
        return "Error: question cannot be empty."

    with _state_lock:
        corpus = _corpus
    if corpus is None:
        return "No documents are indexed yet. Call index_documents with a PDF, DOCX, or TXT file first."

    llm = None
    llm_error = ""
    try:
        llm = _get_llm(model)
    except Exception as exc:
        llm_error = str(exc)

    if strategy == "adaptive":
        result = corpus.answer(q, llm, include_steps=False, record_memory=True)
        hits = result.get("retrieved_chunks") or []
        chosen = result.get("retrieval_strategy", "adaptive")
        rewrites = result.get("rewrite_count", 0)
        citations = _format_citations(hits)
        meta_line = f"Strategy: {chosen} | Rewrites: {rewrites} | Sources: {citations}"

        answer = (
            (result.get("answer") or "").strip()
            if llm is not None and result.get("generation_outcome") != "error"
            else ""
        )
        if answer:
            return f"{answer}\n\n---\n{meta_line}"

        passages = _format_retrieved_passages(hits)
        if passages:
            note = (
                "Groq LLM synthesis was unavailable; returning the top RAGNEXUS-retrieved "
                "passages so you can answer directly with citations."
            )
            if llm_error:
                note = f"{note} ({llm_error})"
            return f"{note}\n\n{passages}\n\n---\n{meta_line}"
        return f"No relevant passages found in the indexed documents.\n\n---\n{meta_line}"

    # Direct single-retriever mode
    from llm.groq_llm import generate_answer

    if strategy == "vector":
        hits = corpus.semantic.retrieve(q, top_k=5)
    elif strategy == "bm25":
        hits = corpus.keyword.retrieve(q, top_k=5)
    elif strategy == "pageindex":
        hits = corpus.pageindex.retrieve(q, top_k=5)
    else:
        hits, _ = corpus.hybrid.retrieve(q, top_k_final=5)

    if not hits:
        return f"No relevant passages found using `{strategy}` retrieval."

    citations = _format_citations(hits)
    if llm is not None:
        try:
            answer, _ = generate_answer(q, hits, llm)
            if answer and answer.strip():
                return f"{answer.strip()}\n\n---\nStrategy: {strategy} (manual) | Sources: {citations}"
        except Exception as exc:
            llm_error = str(exc)

    passages = _format_retrieved_passages(hits)
    note = (
        "Groq LLM synthesis was unavailable; returning the top RAGNEXUS-retrieved "
        "passages so you can answer directly with citations."
    )
    if llm_error:
        note = f"{note} ({llm_error})"
    return f"{note}\n\n{passages}\n\n---\nStrategy: {strategy} (manual) | Sources: {citations}"


@mcp.tool()
def evaluate_corpus(
    max_per_category: int = 2,
    pipeline: Literal["adaptive", "vector", "bm25", "pageindex", "hybrid"] = "adaptive",
    top_k: int = 5,
) -> str:
    """Run deterministic ground-truth evaluation on the currently indexed RAGNEXUS corpus.

    Args:
        max_per_category: Ground-truth cases per retrieval category (1-5, default 2).
        pipeline: Pipeline to evaluate ('adaptive', 'vector', 'bm25', 'pageindex', 'hybrid').
        top_k: Top-K retrieval depth (1-10, default 5).
    """
    with _state_lock:
        corpus = _corpus
    if corpus is None:
        return "No documents are indexed yet. Index at least one document before evaluating."

    max_per_category = max(1, min(int(max_per_category), 5))
    top_k = max(1, min(int(top_k), 10))

    from frontend.workspace import evaluate

    cases = corpus.generate_ground_truth(max_per_category=max_per_category)
    if not cases:
        return "Could not generate deterministic ground-truth cases from the current corpus."

    result = evaluate(corpus, "deterministic", pipeline, top_k, cases, llm=None)
    aggregate = result.get("aggregate") or {}
    routing = result.get("routing_summary") or {}

    def _fmt(val: Any) -> str:
        return f"{float(val):.3f}" if isinstance(val, (int, float)) else "N/A"

    lines = [
        f"Deterministic Evaluation ({pipeline}, top_k={top_k}, cases={len(cases)}):",
        f"- Precision@{top_k}: {_fmt(aggregate.get('precision_at_k'))}",
        f"- Recall@{top_k}: {_fmt(aggregate.get('recall_at_k'))}",
        f"- MRR: {_fmt(aggregate.get('mrr'))}",
        f"- Fact F1: {_fmt(aggregate.get('fact_f1'))}",
    ]
    if routing:
        lines.append(
            f"- Routing Accuracy: {_fmt(routing.get('accuracy'))} "
            f"({routing.get('correct', 0)}/{routing.get('total_labeled', 0)})"
        )
    lines.extend([
        f"- Answer Correctness (F1): {_fmt(aggregate.get('answer_correctness'))}",
        f"- Faithfulness: {_fmt(aggregate.get('faithfulness'))}",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")
