"""Tests for deterministic ground-truth generation and RAGAS-inspired EvaluationMetrics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import app
from evaluation.benchmark_suite import FourWayBenchmarkRunner
from evaluation.dataset import generate_deterministic_ground_truth_dataset
from evaluation.metrics import EvaluationMetrics
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.keyword_retriever import KeywordRetriever
from retrieval.pageindex_retriever import PageIndexRetriever
from retrieval.semantic_retriever import SemanticRetriever
from workflow.graph import run_adaptive_rag
from workflow.learning_memory import LearningMemoryManager
from workflow.router import route_query_strategy


@pytest.fixture
def structured_corpus_chunks() -> list[Document]:
    """Multi-page, multi-section corpus covering all 4 retrieval profiles."""
    return [
        Document(
            page_content=(
                "1. Executive Summary\n"
                "Transformer architectures rely on scaled dot-product attention to model long-range dependencies. "
                "The system uses error code ERR_404_NOT_FOUND for missing endpoints."
            ),
            metadata={"source": "architecture.pdf", "page_number": 1, "chunk_id": "arch_p1_c0"},
        ),
        Document(
            page_content=(
                "2. Multi-Head Attention\n"
                "Multi-head attention projects queries, keys, and values across eight parallel subspaces. "
                "This mechanism enables joint attendance to positional representations."
            ),
            metadata={"source": "architecture.pdf", "page_number": 2, "chunk_id": "arch_p2_c0"},
        ),
        Document(
            page_content=(
                "3. Evaluation Benchmarks\n"
                "On WMT translation benchmarks, BLEU-4 reached 28.4 with Adam optimizer and dropout regularization. "
                "Strict grounding protocol strict_grounding_v1 validates citations."
            ),
            metadata={"source": "architecture.pdf", "page_number": 3, "chunk_id": "arch_p3_c0"},
        ),
        Document(
            page_content=(
                "4. Deployment Pipeline\n"
                "Quantized FAISS embeddings accelerate dense vector lookup across thousands of pages. "
                "Reciprocal rank fusion merges sparse BM25 and dense cosine rankings."
            ),
            metadata={"source": "architecture.pdf", "page_number": 4, "chunk_id": "arch_p4_c0"},
        ),
    ]


class TestDeterministicDatasetGenerator:
    """Tests for evaluation.dataset.generate_deterministic_ground_truth_dataset."""

    def test_empty_and_small_corpora(self) -> None:
        assert generate_deterministic_ground_truth_dataset([]) == []

        tiny = [
            Document(page_content="Plain text paragraph describing caching optimization.", metadata={"source": "a.txt", "page_number": 1}),
            Document(page_content="Another paragraph explaining retrieval latency reduction.", metadata={"source": "a.txt", "page_number": 1}),
        ]
        tiny_cases = generate_deterministic_ground_truth_dataset(tiny, max_per_category=1)
        assert len(tiny_cases) >= 2
        for case in tiny_cases:
            assert case["question"]
            assert case["ground_truth"]
            assert case["expected_chunk_ids"]

    def test_deterministic_reproducibility_and_four_categories(
        self, structured_corpus_chunks: list[Document]
    ) -> None:
        pi = PageIndexRetriever(structured_corpus_chunks)
        run1 = generate_deterministic_ground_truth_dataset(
            structured_corpus_chunks, structure_index=pi.structure_index, max_per_category=2
        )
        run2 = generate_deterministic_ground_truth_dataset(
            structured_corpus_chunks, structure_index=pi.structure_index, max_per_category=2
        )
        assert run1 == run2

        categories = {c["category"] for c in run1}
        assert categories == {"pageindex", "bm25", "vector", "hybrid"}

        for case in run1:
            assert case["question"]
            assert case["reference_answer"] == case["ground_truth"]
            assert len(case["expected_chunk_ids"]) >= 1
            assert len(case["expected_pages"]) >= 1
            assert len(case["expected_terms"]) >= 1

            routed, _, _ = route_query_strategy(
                case["question"], use_memory=False, pageindex_retriever=pi
            )
            assert routed == case["expected_strategy"], (
                f"Generated {case['category']} question {case['question']!r} routed to {routed!r}"
            )


class TestEvaluationMetrics:
    """Tests for EvaluationMetrics deterministic scoring."""

    def test_retrieval_quality_exact_partial_and_miss(
        self, structured_corpus_chunks: list[Document]
    ) -> None:
        hits = [
            {"document": structured_corpus_chunks[1], "score": 0.9, "rank": 1},
            {"document": structured_corpus_chunks[0], "score": 0.8, "rank": 2},
        ]
        exact = EvaluationMetrics.retrieval_quality(
            hits,
            expected_chunk_ids=["arch_p1_c0", "arch_p2_c0"],
            expected_pages=[1, 2],
            k=2,
        )
        assert exact["precision_at_k"] == 1.0
        assert exact["recall_at_k"] == 1.0
        assert exact["mrr"] == 1.0
        assert exact["page_f1"] == 1.0

        partial = EvaluationMetrics.retrieval_quality(
            hits,
            expected_chunk_ids=["arch_p1_c0"],
            expected_pages=[1],
            k=2,
        )
        assert partial["precision_at_k"] == 0.5
        assert partial["recall_at_k"] == 1.0
        assert partial["mrr"] == 0.5

        miss = EvaluationMetrics.retrieval_quality(
            hits,
            expected_chunk_ids=["missing_chunk"],
            expected_pages=[99],
            k=2,
        )
        assert miss["precision_at_k"] == 0.0
        assert miss["recall_at_k"] == 0.0
        assert miss["mrr"] == 0.0
        assert miss["page_f1"] == 0.0

    def test_fact_accuracy_answer_correctness_and_faithfulness(self) -> None:
        contexts = [
            "Scaled dot-product attention uses queries and keys of dimension d_k with BLEU-4 score 28.4."
        ]
        facts = EvaluationMetrics.fact_accuracy(contexts, ["attention", "d_k", "28.4", "missing_term"])
        assert facts["fact_precision"] == 1.0
        assert facts["fact_recall"] == 0.75

        identical = EvaluationMetrics.answer_correctness(
            "Scaled dot-product attention uses dimension d_k.",
            "Scaled dot-product attention uses dimension d_k.",
        )
        assert identical["answer_correctness"] == 1.0

        unrelated = EvaluationMetrics.answer_correctness(
            "Chocolate cake requires baking flour.",
            "Scaled dot-product attention uses dimension d_k.",
        )
        assert unrelated["answer_correctness"] == 0.0

        grounded_faith = EvaluationMetrics.faithfulness(
            "According to the document (Source: paper.pdf, Page: 1), scaled dot-product attention uses queries and keys of dimension d_k with BLEU-4 score 28.4.",
            contexts,
        )
        hallucinated_faith = EvaluationMetrics.faithfulness(
            "Quantum gravity equations prove teleportation achieved 99.9.",
            contexts,
        )
        assert grounded_faith >= 0.9
        assert hallucinated_faith < 0.3
        assert EvaluationMetrics.faithfulness("Information not found in uploaded documents.", contexts) == 1.0

        # Boundary-aware fact matching and refusal+hallucination detection
        no_substring = EvaluationMetrics.fact_accuracy(["program architecture overview"], ["ram"])
        assert no_substring["fact_precision"] == 0.0
        assert no_substring["fact_recall"] == 0.0
        refusal_plus_hallucination = EvaluationMetrics.faithfulness(
            "Information not found in uploaded documents. The launch code is 987654.",
            [],
        )
        assert refusal_plus_hallucination == 0.0

    def test_manual_fallback_without_expected_chunk_ids(
        self, structured_corpus_chunks: list[Document]
    ) -> None:
        res = EvaluationMetrics.evaluate_case(
            question="What is BLEU-4 score?",
            retrieved_chunks=[{"document": structured_corpus_chunks[2], "score": 0.9, "rank": 1}],
            generated_answer="BLEU-4 reached 28.4 with Adam optimizer.",
            reference_answer="BLEU-4 reached 28.4 using Adam optimizer and dropout regularization.",
        )
        assert res["precision_at_k"] == 1.0
        assert res["recall_at_k"] > 0.5
        assert res["answer_correctness"] > 0.7
        assert res["faithfulness"] >= 0.9


class TestBenchmarkAndMemoryIsolation:
    """Tests for 4-way benchmark integration, record_memory=False, and FastAPI endpoints."""

    def test_benchmark_runner_and_dataframe_with_deterministic_dataset(
        self, structured_corpus_chunks: list[Document]
    ) -> None:
        pi = PageIndexRetriever(structured_corpus_chunks)
        kw = KeywordRetriever(structured_corpus_chunks)
        mock_faiss = MagicMock()
        mock_faiss.similarity_search_with_score.return_value = [
            (structured_corpus_chunks[1], 0.1),
            (structured_corpus_chunks[0], 0.2),
        ]
        sem = SemanticRetriever(mock_faiss)
        hyb = HybridRetriever(semantic_retriever=sem, keyword_retriever=kw)

        cases = generate_deterministic_ground_truth_dataset(
            structured_corpus_chunks, structure_index=pi.structure_index, max_per_category=1
        )
        runner = FourWayBenchmarkRunner(
            semantic_retriever=sem,
            keyword_retriever=kw,
            pageindex_retriever=pi,
            hybrid_retriever=hyb,
            top_k=2,
        )
        output = runner.run_benchmark(cases, generate_answers=False)

        assert output["routing_summary"] is not None
        assert output["routing_summary"]["accuracy"] == 1.0
        for strat in FourWayBenchmarkRunner.STRATEGIES:
            assert output["summary"][strat]["avg_precision_at_k"] is not None
            assert output["summary"][strat]["avg_fact_f1"] is not None

        df = FourWayBenchmarkRunner.format_summary_dataframe(output)
        assert "Precision@K" in df.columns
        assert "Recall@K" in df.columns
        assert "Fact F1" in df.columns

    def test_record_memory_false_keeps_learning_memory_clean(
        self, structured_corpus_chunks: list[Document], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from workflow import learning_memory

        isolated = LearningMemoryManager(memory_path=tmp_path / "eval_mem.json")
        monkeypatch.setattr(learning_memory, "default_learning_memory", isolated)
        monkeypatch.setattr("workflow.router.default_learning_memory", isolated)

        kw = KeywordRetriever(structured_corpus_chunks)
        run_adaptive_rag(
            query='Find exact "ERR_404_NOT_FOUND"',
            keyword_retriever=kw,
            record_memory=False,
        )
        assert isolated.load_memory() == []

    def test_api_generate_and_offline_deterministic_evaluation(
        self, structured_corpus_chunks: list[Document]
    ) -> None:
        from frontend.api import cookie_name, workspaces
        from frontend.workspace import Corpus

        mock_faiss = MagicMock()
        mock_faiss.similarity_search_with_score.return_value = [
            (structured_corpus_chunks[1], 0.1),
            (structured_corpus_chunks[0], 0.2),
        ]
        kw = KeywordRetriever(structured_corpus_chunks)
        pi = PageIndexRetriever(structured_corpus_chunks)

        client = TestClient(app)
        ws_resp = client.get("/api/workspace")
        assert ws_resp.status_code == 200
        token = ws_resp.cookies.get(cookie_name)
        assert token in workspaces

        workspaces[token].corpus = Corpus(
            files=[{"name": "architecture.pdf", "size": 1024, "chunks": len(structured_corpus_chunks)}],
            chunk_count=len(structured_corpus_chunks),
            index=mock_faiss,
            keyword=kw,
            pageindex=pi,
        )

        gen_resp = client.post("/api/evaluation/generate", json={"max_per_category": 1})
        assert gen_resp.status_code == 200
        gen_data = gen_resp.json()
        assert gen_data["total"] >= 4
        assert set(gen_data["counts"].keys()) == {"pageindex", "bm25", "vector", "hybrid"}

        eval_resp = client.post(
            "/api/evaluation",
            json={
                "mode": "deterministic",
                "pipeline": "adaptive",
                "top_k": 2,
                "generate_answers": False,
                "cases": gen_data["cases"],
            },
        )
        assert eval_resp.status_code == 200
        eval_data = eval_resp.json()
        assert eval_data["mode"] == "deterministic"
        assert eval_data["generate_answers"] is False
        assert eval_data["aggregate"]["precision_at_k"] is not None
        assert eval_data["routing_summary"]["accuracy"] == 1.0

    def test_bm25_keeps_all_matching_chunks_and_benchmark_tracks_generation_errors(self) -> None:
        """BM25 ground-truth labels include >4 matching chunks, and failed generation scores 0.0."""
        many_docs = [
            Document(
                page_content=f"Chunk {i} mentions ERR_503_GATEWAY retry behavior.",
                metadata={"source": "ops.pdf", "page_number": i + 1, "chunk_id": f"ops_{i}"},
            )
            for i in range(6)
        ]
        cases = generate_deterministic_ground_truth_dataset(many_docs, max_per_category=1)
        bm25_case = next(c for c in cases if c["category"] == "bm25")
        assert len(bm25_case["expected_chunk_ids"]) == 6

        kw = KeywordRetriever(many_docs)
        pi = PageIndexRetriever(many_docs)
        mock_faiss = MagicMock()
        mock_faiss.similarity_search_with_score.return_value = [(many_docs[0], 0.1)]
        sem = SemanticRetriever(mock_faiss)
        hyb = HybridRetriever(semantic_retriever=sem, keyword_retriever=kw)
        failing_llm = MagicMock()
        failing_llm.invoke.side_effect = RuntimeError("LLM timeout")

        runner = FourWayBenchmarkRunner(
            semantic_retriever=sem,
            keyword_retriever=kw,
            pageindex_retriever=pi,
            hybrid_retriever=hyb,
            llm=failing_llm,
            top_k=2,
        )
        output = runner.run_benchmark([bm25_case], generate_answers=True)
        for strat in FourWayBenchmarkRunner.STRATEGIES:
            strat_res = output["results"][0]["strategies"][strat]
            assert strat_res["generation_error"] is not None
            assert strat_res["answer_correctness"] == 0.0
            assert strat_res["faithfulness"] == 0.0
            assert output["summary"][strat]["generation_error_count"] == 1
            assert output["summary"][strat]["successful_runs"] == 0
