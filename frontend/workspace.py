"""Document indexing and evaluation operations shared by the web endpoints."""

from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from threading import Lock
from types import SimpleNamespace
from typing import Callable

from langchain_community.vectorstores import FAISS

from embeddings.embedding_manager import create_faiss_index
from evaluation.benchmark_suite import FourWayBenchmarkRunner
from evaluation.comparison import run_comparison
from evaluation.ragas_evaluator import evaluate_rag
from ingestion.chunker import create_chunks
from ingestion.file_parser import parse_file
from ingestion.text_cleaner import clean_documents
from llm.groq_llm import generate_answer, generate_direct_answer
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.keyword_retriever import KeywordRetriever
from retrieval.pageindex_retriever import PageIndexRetriever
from retrieval.semantic_retriever import SemanticRetriever
from workflow.graph import run_adaptive_rag


@dataclass
class Corpus:
    files: list[dict]
    chunk_count: int
    index: FAISS
    keyword: KeywordRetriever
    pageindex: PageIndexRetriever
    semantic: SemanticRetriever = field(init=False)
    hybrid: HybridRetriever = field(init=False)

    def __post_init__(self):
        self.semantic = SemanticRetriever(self.index)
        self.hybrid = HybridRetriever(semantic_retriever=self.semantic, keyword_retriever=self.keyword)

    def answer(self, query, llm, *, include_steps=False):
        return run_adaptive_rag(
            query, semantic_retriever=self.semantic, keyword_retriever=self.keyword,
            pageindex_retriever=self.pageindex, hybrid_retriever=self.hybrid, llm=llm,
            include_steps=include_steps,
        )


@dataclass
class Workspace:
    corpus: Corpus | None = None
    messages: list[dict] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)
    index_progress: tuple[str, dict] | None = None


def index_documents(
    files, chunk_size, chunk_overlap, *, on_progress: Callable[..., None] | None = None,
):
    def report(stage, **detail):
        if on_progress is not None:
            on_progress(stage, detail)

    indexed_files = []
    chunks = []
    warnings = []
    parsed_files = {}
    report("parse", total=len(files))
    for upload in files:
        name = PureWindowsPath(upload.filename or "untitled").name
        report("parse", filename=name, total=len(files))
        if name in parsed_files:
            warnings.append(f"{name} was skipped because that filename is already indexed.")
            continue
        try:
            source = SimpleNamespace(name=name, read=upload.file.read)
            parsed = parse_file(source)
        except ValueError:
            warnings.append(f"{name} could not be read. Choose a readable PDF, DOCX, or TXT file.")
            continue
        cleaned = clean_documents(parsed)
        if not cleaned:
            warnings.append(f"{name} has no extractable text.")
            continue
        parsed_files[name] = (upload.size or 0, cleaned)

    if not parsed_files:
        raise ValueError(" ".join(warnings) or "Choose at least one document with extractable text.")

    report("chunk", files=len(parsed_files))
    for name, (size, documents) in parsed_files.items():
        file_chunks = create_chunks(documents, chunk_size, chunk_overlap)
        if not file_chunks:
            warnings.append(f"{name} produced no searchable chunks.")
            continue
        for index, chunk in enumerate(file_chunks, start=len(chunks)):
            chunk.metadata["chunk_index"] = index
        chunks.extend(file_chunks)
        indexed_files.append({"name": name, "size": size, "chunks": len(file_chunks)})

    if not chunks:
        raise ValueError(" ".join(warnings) or "Choose at least one document with extractable text.")

    report("vector", files=len(indexed_files), chunks=len(chunks))
    index = create_faiss_index(chunks)
    report("bm25", files=len(indexed_files), chunks=len(chunks))
    keyword = KeywordRetriever(chunks)
    report("pageindex", files=len(indexed_files), chunks=len(chunks))
    pageindex = PageIndexRetriever(chunks)
    return Corpus(indexed_files, len(chunks), index, keyword, pageindex), warnings


def evaluate(corpus, mode, pipeline, top_k, cases, llm):
    if mode == "benchmark":
        runner = FourWayBenchmarkRunner(
            semantic_retriever=corpus.semantic, keyword_retriever=corpus.keyword,
            pageindex_retriever=corpus.pageindex, hybrid_retriever=corpus.hybrid,
            llm=llm, top_k=top_k,
        )
        result = runner.run_benchmark(cases, generate_answers=llm is not None)
        result["report"] = Path(runner.save_benchmark_report(result)).name
        return result

    retrievers = {"vector": corpus.semantic, "bm25": corpus.keyword, "pageindex": corpus.pageindex}
    records = []
    for case in cases:
        question = case["question"]
        if mode == "comparison" or pipeline == "hybrid":
            hits, _ = corpus.hybrid.retrieve(question, top_k, top_k, top_k_final=top_k)
        elif pipeline == "adaptive":
            state = corpus.answer(question, llm)
            hits = state.get("retrieved_chunks", [])
        else:
            hits = retrievers[pipeline].retrieve(question, top_k=top_k)

        documents = [hit["document"] for hit in hits if "document" in hit]
        contexts = [document.page_content for document in documents]
        if mode == "comparison":
            rag_answer, rag_time = generate_answer(question, documents, llm)
            direct_answer, direct_time = generate_direct_answer(question, llm)
            records.append({
                **case, "contexts": contexts, "rag_answer": rag_answer, "rag_time_ms": rag_time,
                "direct_answer": direct_answer, "direct_time_ms": direct_time,
            })
        else:
            answer = state.get("answer", "") if pipeline == "adaptive" else generate_answer(question, documents, llm)[0]
            records.append({**case, "answer": answer, "contexts": contexts})

    if mode == "comparison":
        def score(questions, answers, contexts, ground_truths):
            return evaluate_rag(questions, answers, contexts, ground_truths, llm=llm)

        return run_comparison(records, evaluate_fn=score)
    return evaluate_rag(records, llm=llm)
