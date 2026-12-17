"""Document indexing and evaluation operations shared by the web endpoints."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from threading import Lock
from types import SimpleNamespace
from typing import Callable

from langchain_community.vectorstores import FAISS

from embeddings.embedding_manager import create_faiss_index
from evaluation.benchmark_suite import FourWayBenchmarkRunner
from evaluation.dataset import generate_deterministic_ground_truth_dataset
from evaluation.metrics import EvaluationMetrics
from ingestion.chunker import create_chunks
from ingestion.file_parser import parse_file
from ingestion.structure_extractor import extract_document_structure
from ingestion.text_cleaner import clean_documents
from llm.groq_llm import generate_answer, generate_direct_answer
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.keyword_retriever import KeywordRetriever
from retrieval.pageindex_retriever import PageIndexRetriever
from retrieval.semantic_retriever import SemanticRetriever
from utils.pages import targets_page
from workflow.graph import run_adaptive_rag


@dataclass
class Corpus:
    files: list[dict]
    chunk_count: int
    index: FAISS
    keyword: KeywordRetriever
    pageindex: PageIndexRetriever
    preview: dict = field(default_factory=dict)
    semantic: SemanticRetriever = field(init=False)
    hybrid: HybridRetriever = field(init=False)

    def __post_init__(self):
        self.semantic = SemanticRetriever(self.index)
        self.hybrid = HybridRetriever(semantic_retriever=self.semantic, keyword_retriever=self.keyword)

    def generate_ground_truth(self, max_per_category: int = 3) -> list[dict]:
        return generate_deterministic_ground_truth_dataset(
            self.pageindex.documents,
            structure_index=self.pageindex.structure_index,
            max_per_category=max_per_category,
        )

    def answer(self, query, llm, *, include_steps=False, on_progress=None, record_memory=True):
        if include_steps:
            return self.compare_routes(query, llm, on_progress, record_memory=record_memory)
        return run_adaptive_rag(
            query, semantic_retriever=self.semantic, keyword_retriever=self.keyword,
            pageindex_retriever=self.pageindex, hybrid_retriever=self.hybrid, llm=llm,
            include_steps=include_steps, record_memory=record_memory,
        )

    def compare_routes(self, query, llm, on_progress, *, record_memory=True):
        # Share the exact same ranked hits with hybrid fusion and the routed graph.
        def cached(retriever):
            return SimpleNamespace(retrieve=lru_cache(maxsize=3)(retriever.retrieve))

        vector = cached(self.semantic)
        keyword = cached(self.keyword)
        hybrid = HybridRetriever(semantic_retriever=vector, keyword_retriever=keyword)
        engines = {"vector": vector, "bm25": keyword, "hybrid": hybrid, "pageindex": self.pageindex}
        attempts = []

        def observe(step, state):
            node = step["node"]
            if node == "route":
                attempts.append({**step, "query": state["query"], "results": {}})
            attempt = attempts[-1]
            if node == "retrieve":
                results = {}
                for name, engine in engines.items():
                    if name != state["retrieval_strategy"] and targets_page(query):
                        continue
                    try:
                        if name == state["retrieval_strategy"]:
                            hits = state["retrieved_chunks"]
                        elif name == "hybrid":
                            hits, _ = engine.retrieve(state["query"], top_k_final=5)
                        else:
                            hits = engine.retrieve(state["query"], top_k=5)
                        results[name] = {"hits": [
                            {**chunk_preview(hit["document"]), "rank": int(hit["rank"]),
                             "score": float(hit["score"])} for hit in hits
                        ]}
                    except Exception:
                        results[name] = {"error": "Retrieval failed", "hits": []}
                attempt.update(results=results, selected=state["retrieval_strategy"])
            elif node == "grade_context":
                attempt.update(grade=step["grade"], grade_reason=step["reason"])
                if step["grade"] == "relevant":
                    attempt["context"] = state["context_text"]
            elif node == "generate":
                attempt["outcome"] = step["outcome"]
            elif node == "fallback":
                attempt["outcome"] = "fallback"
            if on_progress:
                on_progress({"stage": node, "attempt": dict(attempt)})

        result = run_adaptive_rag(
            query, semantic_retriever=vector, keyword_retriever=keyword,
            pageindex_retriever=self.pageindex, hybrid_retriever=hybrid, llm=llm,
            include_steps=True, on_step=observe, record_memory=record_memory, document_chat=True,
        )
        result["attempts"] = attempts
        return result


@dataclass
class Workspace:
    corpus: Corpus | None = None
    messages: list[dict] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)
    index_progress: tuple[str, dict] | None = None
    query_progress: tuple[str, dict] | None = None


def chunk_preview(document):
    return {"text": document.page_content, **{
        key: document.metadata.get(key) for key in ("source", "page_number", "chunk_id")
    }}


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

    report("chunk", files=len(parsed_files), excerpts=[
        {"source": name, "text": docs[0]["text"][:230]}
        for name, (_, docs) in list(parsed_files.items())[:3]
    ])
    all_cleaned_docs: list[dict] = []
    for name, (size, documents) in parsed_files.items():
        file_chunks = create_chunks(documents, chunk_size, chunk_overlap)
        if not file_chunks:
            warnings.append(f"{name} produced no searchable chunks.")
            continue
        for index, chunk in enumerate(file_chunks, start=len(chunks)):
            chunk.metadata["chunk_index"] = index
        all_cleaned_docs.extend(documents)
        chunks.extend(file_chunks)
        indexed_files.append({"name": name, "size": size, "chunks": len(file_chunks)})

    if not chunks:
        raise ValueError(" ".join(warnings) or "Choose at least one document with extractable text.")

    # Include a preview from each of the first three files before filling spare slots.
    sample_indices = []
    offset = 0
    for file in indexed_files[:3]:
        sample_indices.append(offset)
        offset += file["chunks"]
    for i in range(min(3, len(chunks))):
        if len(sample_indices) < 3 and i not in sample_indices:
            sample_indices.append(i)
    samples = [chunk_preview(chunks[i]) for i in sample_indices]
    preview = {"samples": samples}
    report("vector", files=len(indexed_files), chunks=len(chunks), preview=preview)
    index = create_faiss_index(chunks)
    preview = {**preview, "dimensions": index.index.d,
               "vectors": [index.index.reconstruct(i)[:40].tolist() for i in sample_indices]}
    report("bm25", files=len(indexed_files), chunks=len(chunks), preview=preview)
    keyword = KeywordRetriever(chunks)
    report("pageindex", files=len(indexed_files), chunks=len(chunks), preview=preview)
    structure_index = extract_document_structure(all_cleaned_docs, chunks)
    pageindex = PageIndexRetriever(chunks, structure_index=structure_index)
    return Corpus(indexed_files, len(chunks), index, keyword, pageindex, preview), warnings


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

    if mode == "deterministic":
        per_question = []
        routing_records = []
        for case in cases:
            question = case["question"]
            state = None
            if pipeline == "hybrid":
                hits, _ = corpus.hybrid.retrieve(question, top_k, top_k, top_k_final=top_k)
            elif pipeline == "adaptive":
                state = corpus.answer(question, llm, record_memory=False)
                hits = state.get("retrieved_chunks", [])
            else:
                hits = retrievers[pipeline].retrieve(question, top_k=top_k)

            documents = [hit["document"] for hit in hits if "document" in hit]
            answer = ""
            if llm is not None and documents:
                if pipeline == "adaptive" and state is not None:
                    answer = state.get("answer", "") if state.get("generation_outcome") != "error" else ""
                else:
                    answer = generate_answer(question, documents, llm)[0]

            reference = case.get("reference_answer") or case.get("ground_truth", "")
            scored = EvaluationMetrics.evaluate_case(
                question=question,
                retrieved_chunks=hits,
                generated_answer=answer,
                reference_answer=reference,
                expected_chunk_ids=case.get("expected_chunk_ids"),
                expected_pages=case.get("expected_pages"),
                expected_terms=case.get("expected_terms"),
                k=None if pipeline == "adaptive" else top_k,
            )
            expected_strategy = case.get("expected_strategy") or (
                case.get("category") if case.get("category") in ("vector", "bm25", "pageindex", "hybrid") else None
            )
            scored["expected_strategy"] = expected_strategy
            if pipeline == "adaptive" and state is not None:
                tried = state.get("tried_strategies") or []
                routed = tried[0] if tried else (state.get("retrieval_strategy") or state.get("strategy"))
                scored["routed_strategy"] = routed
                scored["final_strategy"] = state.get("retrieval_strategy") or state.get("strategy")
                if expected_strategy:
                    is_correct = routed == expected_strategy
                    scored["expected_strategy"] = expected_strategy
                    scored["route_correct"] = is_correct
                    routing_records.append(is_correct)

            per_question.append(scored)

        routing_summary = None
        if routing_records:
            correct_cnt = sum(1 for ok in routing_records if ok)
            routing_summary = {
                "total_labeled": len(routing_records),
                "correct": correct_cnt,
                "accuracy": round(correct_cnt / len(routing_records), 4),
            }

        return {
            "mode": "deterministic",
            "pipeline": pipeline,
            "num_questions": len(cases),
            "generate_answers": llm is not None,
            "aggregate": EvaluationMetrics.aggregate(per_question),
            "scoring_coverage": {
                "scored_questions": sum(1 for row in per_question if row.get("outcome") != "unscored"),
                "unscored_questions": sum(1 for row in per_question if row.get("outcome") == "unscored"),
                "outcomes": {name: sum(1 for row in per_question if row.get("outcome") == name)
                             for name in ("covered", "partial", "miss", "unscored")},
            },
            "routing_summary": routing_summary,
            "per_question": per_question,
        }

    from evaluation.comparison import run_comparison
    from evaluation.ragas_evaluator import evaluate_rag
    records = []
    for case in cases:
        question = case["question"]
        if mode == "comparison" or pipeline == "hybrid":
            hits, _ = corpus.hybrid.retrieve(question, top_k, top_k, top_k_final=top_k)
        elif pipeline == "adaptive":
            state = corpus.answer(question, llm, record_memory=False)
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
