"""HTTP endpoints for the document workspace."""

from __future__ import annotations

import json
import logging
import os
import secrets
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import PlainTextResponse
from markdown_it import MarkdownIt
from pydantic import BaseModel, Field

from config.settings import (
    CHUNK_OVERLAP, CHUNK_SIZE, DEFAULT_GROQ_MODEL, GROQ_API_KEY, GROQ_MODELS,
    SAMPLE_EVAL_PATH, TOP_K_SEMANTIC, get_available_groq_models,
)
from frontend.workspace import Corpus, Workspace, evaluate, index_documents
from llm.groq_llm import get_groq_llm
from utils.helpers import export_chat_to_markdown
from workflow.learning_memory import default_learning_memory

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)
markdown = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
workspaces: dict[str, Workspace] = {}
workspaces_lock = Lock()
cookie_name = "ragnexus_workspace"
COMPACT = os.getenv("RAGNEXUS_COMPACT") == "1"
header_name = "X-Workspace-Token"


class ModelOptions(BaseModel):
    api_key: str = Field(default="", max_length=500)
    model: str = Field(default=DEFAULT_GROQ_MODEL, min_length=1, max_length=200)


class Question(ModelOptions):
    question: str = Field(min_length=1, max_length=6000)
    progress_id: UUID | None = None


class Feedback(BaseModel):
    positive: bool


class TestCase(BaseModel):
    question: str = Field(min_length=1, max_length=6000)
    ground_truth: str = Field(default="", max_length=12000)
    case_id: str | None = Field(default=None, max_length=100)
    category: str | None = Field(default=None, max_length=40)
    expected_strategy: str | None = Field(default=None, max_length=40)
    reference_answer: str | None = Field(default=None, max_length=12000)
    expected_chunk_ids: list[str] | None = None
    expected_pages: list[int] | None = None
    expected_sources: list[str] | None = None
    expected_terms: list[str] | None = None


class GenerateGroundTruthRequest(BaseModel):
    max_per_category: int = Field(default=3, ge=1, le=10)
    max_cases: int = Field(default=4, ge=1, le=20)


class Evaluation(ModelOptions):
    mode: Literal["benchmark", "deterministic", "ragas", "comparison"]
    pipeline: Literal["adaptive", "vector", "bm25", "pageindex", "hybrid"] = "adaptive"
    top_k: int = Field(default=TOP_K_SEMANTIC, ge=1, le=20)
    generate_answers: bool = False
    cases: list[TestCase] = Field(min_length=1, max_length=100)


def _request_token(request: Request, allow_query: bool = False) -> str:
    return (
        request.headers.get(header_name, "").strip()
        or request.cookies.get(cookie_name, "").strip()
        or (request.query_params.get("token", "").strip() if allow_query else "")
    )


def workspace_for(request: Request, allow_query: bool = False) -> Workspace:
    workspace = workspaces.get(_request_token(request, allow_query=allow_query))
    if workspace is None:
        raise HTTPException(409, "Reload the page to start a workspace.")
    return workspace


def snapshot(workspace: Workspace) -> dict:
    corpus = workspace.corpus
    return {
        "files": corpus.files if corpus else [],
        "chunks": corpus.chunk_count if corpus else 0,
        "preview": corpus.preview if corpus else {},
        "messages": list(workspace.messages),
    }


def require_corpus(workspace: Workspace) -> Corpus:
    if workspace.corpus is None:
        raise HTTPException(409, "Index a document first.")
    return workspace.corpus


def require_llm(settings: ModelOptions):
    api_key = settings.api_key.strip() or GROQ_API_KEY
    if not api_key:
        raise HTTPException(400, "Add a Groq API key in Settings to continue.")
    return get_groq_llm(model_name=settings.model, api_key=api_key)


@router.get("/workspace")
def get_workspace(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    token = _request_token(request)
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    with workspaces_lock:
        workspace = workspaces.get(token)
        if workspace is None:
            token = secrets.token_urlsafe(32)
            workspace = workspaces[token] = Workspace()
        response.set_cookie(
            cookie_name,
            token,
            httponly=True,
            samesite="none" if is_https else "lax",
            secure=is_https,
        )
    with workspace.lock:
        return {
            **snapshot(workspace),
            "workspace_token": token,
            "key_configured": bool(GROQ_API_KEY),
            "models": GROQ_MODELS,
            "default_model": DEFAULT_GROQ_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K_SEMANTIC,
        }


@router.post("/models")
def list_models(options: ModelOptions) -> dict:
    return get_available_groq_models(options.api_key.strip())


@router.post("/documents")
def upload_documents(
    request: Request,
    files: Annotated[list[UploadFile], File()],
    chunk_size: Annotated[int, Form(ge=200, le=1000)] = CHUNK_SIZE,
    chunk_overlap: Annotated[int, Form(ge=0, le=200)] = CHUNK_OVERLAP,
    progress_id: Annotated[UUID | None, Form()] = None,
) -> dict:
    workspace = workspace_for(request)
    if chunk_overlap >= chunk_size:
        raise HTTPException(400, "Chunk overlap must be smaller than chunk size.")
    limit = 5 if COMPACT else 200
    if sum(file.size or 0 for file in files) > limit * 1024 * 1024:
        raise HTTPException(413, f"Choose documents totaling {limit} MB or less.")

    last_stage = "parse"

    def progress(stage, detail):
        nonlocal last_stage
        last_stage = stage
        if progress_id is not None:
            workspace.index_progress = (str(progress_id), {"stage": stage, **detail})

    with workspace.lock:
        try:
            corpus, warnings = index_documents(files, chunk_size, chunk_overlap, on_progress=progress)
        except ValueError as error:
            progress("failed", {"failed_stage": last_stage})
            raise HTTPException(400, str(error)) from error
        except Exception as error:
            progress("failed", {"failed_stage": last_stage})
            logger.exception("Document indexing failed")
            raise HTTPException(502, "Indexing failed. Check the server log for details.") from error
        workspace.corpus = corpus
        workspace.query_progress = None
        workspace.messages.clear()
        progress("ready", {"files": len(corpus.files), "chunks": corpus.chunk_count})
        return {**snapshot(workspace), "warnings": warnings}


@router.get("/documents/progress/{progress_id}")
def document_progress(request: Request, response: Response, progress_id: UUID) -> dict:
    response.headers["Cache-Control"] = "no-store"
    current = workspace_for(request).index_progress
    return current[1] if current and current[0] == str(progress_id) else {}


@router.delete("/documents")
def clear_documents(request: Request) -> dict:
    workspace = workspace_for(request)
    with workspace.lock:
        workspace.corpus = None
        workspace.index_progress = None
        workspace.query_progress = None
        workspace.messages.clear()
        return snapshot(workspace)


@router.delete("/chat")
def clear_chat(request: Request) -> dict:
    workspace = workspace_for(request)
    with workspace.lock:
        workspace.messages.clear()
        workspace.query_progress = None
        return snapshot(workspace)


@router.get("/chat/export")
def export_chat(request: Request) -> PlainTextResponse:
    workspace = workspace_for(request, allow_query=True)
    with workspace.lock:
        return PlainTextResponse(
            export_chat_to_markdown(workspace.messages),
            headers={"Content-Disposition": 'attachment; filename="ragnexus-chat.md"', "Cache-Control": "no-store"},
        )


@router.get("/chat/progress/{progress_id}")
def chat_progress(request: Request, response: Response, progress_id: UUID) -> dict:
    response.headers["Cache-Control"] = "no-store"
    current = workspace_for(request).query_progress
    return current[1] if current and current[0] == str(progress_id) else {}


@router.post("/chat")
def ask(request: Request, question: Question) -> dict:
    workspace = workspace_for(request)
    query = question.question.strip()
    if not query:
        raise HTTPException(400, "Enter a question first.")
    with workspace.lock:
        corpus = require_corpus(workspace)
        # The lock serializes concurrent retries. Replay only the same submission,
        # so intentionally asking identical text again still starts a new turn.
        request_id = str(question.progress_id) if question.progress_id else None
        if request_id:
            for i in range(len(workspace.messages) - 1, 0, -1):
                previous = workspace.messages[i]
                if previous.get("request_id") != request_id:
                    continue
                if previous["query"] != query or previous["model"] != question.model:
                    raise HTTPException(409, "This request ID belongs to a different question or model.")
                return {"messages": workspace.messages[i - 1:i + 1]}
        llm = require_llm(question)
        started = perf_counter()
        def progress(update):
            if request_id:
                workspace.query_progress = (request_id, update)

        try:
            result = corpus.answer(query, llm, include_steps=True, on_progress=progress, record_memory=not COMPACT)
        except Exception as error:
            logger.exception("Answer generation failed")
            raise HTTPException(
                502, "The answer could not be generated. Check your Groq key and model in Settings."
            ) from error
        finally:
            workspace.query_progress = None
        answer = result.get("answer") or "No answer was returned."
        chunks = [
            {"text": chunk["document"].page_content, "metadata": chunk["document"].metadata}
            for chunk in result.get("retrieved_chunks", []) if "document" in chunk
        ]
        workspace.messages.extend([
            {"role": "user", "content": query},
            {
                "id": secrets.token_urlsafe(12), "role": "assistant", "query": query,
                "request_id": request_id,
                "content": answer, "html": markdown.render(answer), "feedback": None,
                "outcome": result.get("generation_outcome"),
                "model": question.model,
                "rate_limited": result.get("rate_limited", False),
                "citations": result.get("citations", []), "chunks": chunks,
                "metrics": {
                    "strategy": result.get("strategy"),
                    "retries": result.get("retry_count", 0),
                    "total_time_ms": round((perf_counter() - started) * 1000),
                    "learned": result.get("is_learned_route", False),
                    "trace": result.get("diagnostic_trace", []),
                    "path": result.get("path", []),
                    "attempts": result.get("attempts", []),
                },
            },
        ])
        return {"messages": workspace.messages[-2:]}


@router.post("/chat/{message_id}/feedback")
def record_feedback(request: Request, message_id: str, feedback: Feedback) -> dict:
    workspace = workspace_for(request)
    with workspace.lock:
        message = next((item for item in workspace.messages if item.get("id") == message_id), None)
        if message is None:
            raise HTTPException(404, "This answer is no longer in the conversation.")
        if message["feedback"] is not None:
            raise HTTPException(409, "Feedback has already been recorded for this answer.")
        if not COMPACT and not default_learning_memory.record_user_feedback(message["query"], is_positive=feedback.positive):
            raise HTTPException(409, "This answer has no recorded route to update.")
        message["feedback"] = "positive" if feedback.positive else "negative"
        return {"feedback": message["feedback"]}


@router.get("/evaluation/sample")
def sample_cases() -> list:
    path = Path(__file__).resolve().parent.parent / SAMPLE_EVAL_PATH
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/evaluation/generate")
def generate_ground_truth(
    request: Request,
    options: GenerateGroundTruthRequest | None = None,
) -> dict:
    workspace = workspace_for(request)
    max_per_category = options.max_per_category if options else 3
    max_cases = options.max_cases if options else 4
    with workspace.lock:
        corpus = require_corpus(workspace)
        generated = corpus.generate_ground_truth(max_per_category=max_per_category)
        grouped: dict[str, list[dict]] = {}
        for case in generated:
            grouped.setdefault(case.get("expected_strategy", case.get("category", "other")), []).append(case)
        cases = []
        while len(cases) < max_cases and any(grouped.values()):
            for strategy in ("pageindex", "bm25", "vector", "hybrid", *grouped.keys()):
                if grouped.get(strategy) and len(cases) < max_cases:
                    cases.append(grouped[strategy].pop(0))
        counts: dict[str, int] = {}
        for case in cases:
            cat = case.get("category", "other")
            counts[cat] = counts.get(cat, 0) + 1
        return {"cases": cases, "total": len(cases), "counts": counts}


@router.post("/evaluation")
def run_evaluation(request: Request, settings: Evaluation) -> dict:
    if COMPACT and settings.mode in ("ragas", "comparison"):
        raise HTTPException(400, "Use benchmark or deterministic evaluation on this free server.")
    workspace = workspace_for(request)
    with workspace.lock:
        corpus = require_corpus(workspace)
        llm = None
        if settings.mode in ("ragas", "comparison") or settings.generate_answers:
            llm = require_llm(settings)
        try:
            return evaluate(
                corpus, settings.mode, settings.pipeline, settings.top_k,
                [case.model_dump() for case in settings.cases], llm,
            )
        except Exception as error:
            logger.exception("Evaluation failed")
            raise HTTPException(502, "Evaluation failed. Check your settings and the server log.") from error
