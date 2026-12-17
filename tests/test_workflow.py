"""Tests for the Adaptive LangGraph workflow in RAGNEXUS."""

import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document

from workflow.router import route_query_strategy
from workflow.nodes import grade_context_node, rewrite_query_node, fallback_node
from workflow.graph import build_adaptive_rag_graph, run_adaptive_rag


class TestWorkflowRouter:
    """Tests for deterministic routing signals."""

    def test_routes_to_pageindex_on_structural_cues(self) -> None:
        strategy, reason, conf = route_query_strategy("What is discussed on page 4?")
        assert strategy == "pageindex"
        assert conf >= 0.8

        strategy2, _, _ = route_query_strategy("Summarize the Executive Summary in section 2")
        assert strategy2 == "pageindex"

    def test_routes_to_bm25_on_exact_identifiers_or_quotes(self) -> None:
        strategy, reason, _ = route_query_strategy('Find the definition of "strict_grounding_v1"')
        assert strategy == "bm25"

        strategy2, _, _ = route_query_strategy("What is error code ERR_404_NOT_FOUND?")
        assert strategy2 == "bm25"

    def test_routes_to_vector_on_broad_conceptual_questions(self) -> None:
        strategy, reason, _ = route_query_strategy("Explain how neural networks learn patterns")
        assert strategy == "vector"

    def test_routes_to_hybrid_on_standard_queries(self) -> None:
        strategy, reason, _ = route_query_strategy("What is machine learning in business applications?")
        assert strategy == "hybrid"

    def test_routes_real_user_queries_accurately(self) -> None:
        """Verify natural queries distribute properly across Vector, BM25, PageIndex, and Hybrid."""
        # Conceptual / thematic -> vector
        assert route_query_strategy("what is the paper about", use_memory=False)[0] == "vector"
        assert route_query_strategy("what is attention mechannsim", use_memory=False)[0] == "vector"
        assert route_query_strategy("How does scaled dot-product attention work?", use_memory=False)[0] == "vector"

        # Structural -> pageindex (forward, reversed, ranges, ordinals, tables, headings)
        assert route_query_strategy("what is added in 3 section", use_memory=False)[0] == "pageindex"
        assert route_query_strategy("Summarize pages 2-4", use_memory=False)[0] == "pageindex"
        assert route_query_strategy("What is in the third chapter?", use_memory=False)[0] == "pageindex"
        assert route_query_strategy("Show Table 2 results", use_memory=False)[0] == "pageindex"

        from retrieval.pageindex_retriever import PageIndexRetriever
        pi = PageIndexRetriever([
            Document(
                page_content="3.1 Encoder and Decoder Stacks\nThe encoder is composed of 6 identical layers.",
                metadata={"source": "paper.pdf", "page_number": 2, "chunk_id": "p2_c0"},
            )
        ])
        assert route_query_strategy(
            "what is the Encoder and Decoder Stacks",
            use_memory=False,
            pageindex_retriever=pi,
        )[0] == "pageindex"

        # Lexical / short keywords / exact lookups -> bm25
        assert route_query_strategy("BLEU score", use_memory=False)[0] == "bm25"
        assert route_query_strategy("How many attention heads are used?", use_memory=False)[0] == "bm25"
        assert route_query_strategy("keyword: dropout", use_memory=False)[0] == "bm25"
        assert route_query_strategy("What does RRF stand for?", use_memory=False)[0] == "bm25"

        # Multi-faceted / comparative-with-constraints -> hybrid
        assert route_query_strategy("Compare Transformer vs RNN on WMT 2014 BLEU score", use_memory=False)[0] == "hybrid"
        assert route_query_strategy("How does self-attention work and what is the training cost?", use_memory=False)[0] == "hybrid"


class TestWorkflowNodes:
    """Tests for individual node functions."""

    def test_grade_context_relevant(self) -> None:
        state = {
            "query": "machine learning patterns",
            "retrieved_chunks": [
                {"document": Document(page_content="Machine learning detects patterns in training data.")}
            ],
            "diagnostic_trace": [],
        }
        graded = grade_context_node(state)
        assert graded["context_grade"] == "relevant"

    def test_grade_context_inadequate(self) -> None:
        state = {
            "query": "quantum computing qubits",
            "retrieved_chunks": [
                {"document": Document(page_content="Baking a chocolate cake requires flour and sugar.")}
            ],
            "diagnostic_trace": [],
        }
        graded = grade_context_node(state)
        assert graded["context_grade"] == "inadequate"

    def test_grade_context_strategy_aware_acceptance(self) -> None:
        """High-confidence PageIndex and Vector hits should grade relevant despite phrasing gaps."""
        pi_state = {
            "query": "what is added in 3 section",
            "retrieval_strategy": "pageindex",
            "retrieved_chunks": [
                {"document": Document(page_content="3 Model Architecture. Most competitive neural sequence models."), "score": 0.65}
            ],
            "diagnostic_trace": [],
        }
        assert grade_context_node(pi_state)["context_grade"] == "relevant"

        vec_state = {
            "query": "what is attention mechannsim",
            "retrieval_strategy": "vector",
            "retrieved_chunks": [
                {"document": Document(page_content="An attention function maps a query and key-value pairs to an output."), "score": 0.62}
            ],
            "diagnostic_trace": [],
        }
        assert grade_context_node(vec_state)["context_grade"] == "relevant"

    def test_rewrite_query_increments_retry(self) -> None:
        state = {
            "query": "Please tell me in detail about neural network weights",
            "retry_count": 0,
            "query_history": [],
            "diagnostic_trace": [],
        }
        rewritten = rewrite_query_node(state)
        assert rewritten["retry_count"] == 1
        assert "neural network weights" in rewritten["query"]
        assert len(rewritten["query_history"]) == 1

    def test_fallback_node_returns_unfound(self) -> None:
        state = {"retry_count": 2, "diagnostic_trace": []}
        res = fallback_node(state)
        assert "not found" in res["answer"].lower()
        assert res["is_grounded"] is True


class TestAdaptiveGraphExecution:
    """Tests for compiled StateGraph end-to-end execution."""

    @pytest.fixture
    def mock_retrievers(self):
        doc1 = Document(
            page_content="Deep learning architectures use multiple layers for hierarchical feature extraction.",
            metadata={"source": "ai_book.pdf", "page_number": 5, "chunk_id": "ai_p5_c0"},
        )
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"document": doc1, "score": 0.92, "rank": 1, "retriever": "mock"}
        ]
        return mock_retriever

    def test_successful_adaptive_retrieval(self, mock_retrievers) -> None:
        """Graph should route, retrieve, grade as relevant, generate answer, and verify grounding."""
        final_state = run_adaptive_rag(
            query="Explain how deep learning architectures use layers",
            semantic_retriever=mock_retrievers,
            hybrid_retriever=mock_retrievers,
            max_retries=2,
        )

        assert final_state["strategy"] in ["vector", "hybrid"]
        assert final_state["context_grade"] == "relevant"
        assert len(final_state["retrieved_chunks"]) > 0
        assert len(final_state["citations"]) > 0
        assert final_state["is_grounded"] is True
        assert len(final_state["diagnostic_trace"]) >= 4

    def test_strict_retry_limit_to_fallback(self) -> None:
        """When retriever returns irrelevant content, graph must loop at most max_retries then fallback."""
        irrelevant_doc = Document(
            page_content="Unrelated text about gardening and planting trees.",
            metadata={"source": "garden.txt", "page_number": 1, "chunk_id": "g1"},
        )
        always_irrelevant = MagicMock()
        always_irrelevant.retrieve.return_value = [
            {"document": irrelevant_doc, "score": 0.1, "rank": 1, "retriever": "mock"}
        ]

        final_state = run_adaptive_rag(
            query="quantum supremacy algorithms",
            hybrid_retriever=always_irrelevant,
            semantic_retriever=always_irrelevant,
            max_retries=2,
        )

        # Must exit cleanly at fallback
        assert final_state["retry_count"] == 2
        assert "not found in uploaded documents" in final_state["answer"].lower()
        assert any("Fallback triggered" in t for t in final_state["diagnostic_trace"])

    def test_retry_escalates_to_complementary_strategy(self) -> None:
        """When the initial strategy yields inadequate context, retry should escalate to an untried retriever."""
        bad_doc = Document(page_content="Unrelated appendix filler.", metadata={"source": "a.pdf", "page_number": 9})
        good_doc = Document(
            page_content="Error code ERR_999_TIMEOUT indicates upstream socket timeout.",
            metadata={"source": "a.pdf", "page_number": 3, "chunk_id": "a_p3_c0"},
        )

        bad_bm25 = MagicMock()
        bad_bm25.retrieve.return_value = [{"document": bad_doc, "score": 0.1, "rank": 1, "retriever": "keyword"}]

        good_hybrid = MagicMock()
        good_hybrid.retrieve.return_value = (
            [{"document": good_doc, "score": 0.032, "rank": 1, "retrievers": ["semantic"]}],
            {"retrieval_time_ms": 5.0},
        )

        final_state = run_adaptive_rag(
            query="What is error code ERR_999_TIMEOUT?",
            keyword_retriever=bad_bm25,
            hybrid_retriever=good_hybrid,
            max_retries=2,
        )

        assert final_state["context_grade"] == "relevant"
        assert final_state["retrieval_strategy"] == "hybrid"
        assert final_state["retry_count"] == 1
        assert any("Escalated from 'bm25' to 'hybrid'" in t for t in final_state["diagnostic_trace"])

    def test_unrelated_five_char_prefix_is_rejected_and_typo_preserved(self) -> None:
        """Grading must not match 'classification' against 'classroom', while keeping typo tolerance."""
        false_prefix_state = {
            "query": "Explain classification",
            "retrieved_chunks": [
                {"document": Document(page_content="The classroom has twenty desks."), "score": 0.2}
            ],
            "diagnostic_trace": [],
        }
        assert grade_context_node(false_prefix_state)["context_grade"] == "inadequate"

        typo_state = {
            "query": "what is attention mechannsim",
            "retrieved_chunks": [
                {"document": Document(page_content="An attention mechanism maps a query and key-value pairs."), "score": 0.4}
            ],
            "diagnostic_trace": [],
        }
        assert grade_context_node(typo_state)["context_grade"] == "relevant"

    def test_out_of_range_page_reference_triggers_not_found(self) -> None:
        """An explicit page reference beyond the document must grade inadequate and fall back."""
        from retrieval.pageindex_retriever import PageIndexRetriever

        docs = [
            Document(page_content="1. Overview\nShort summary on page one.", metadata={"source": "doc.pdf", "page_number": 1}),
            Document(page_content="2. Details\nContent on page two.", metadata={"source": "doc.pdf", "page_number": 2}),
        ]
        pi = PageIndexRetriever(docs)
        fallback_mock = MagicMock()
        fallback_mock.retrieve.return_value = [{"document": docs[0], "score": 0.65, "rank": 1, "retriever": "semantic"}]

        final_state = run_adaptive_rag(
            query="Summarize page 99",
            pageindex_retriever=pi,
            semantic_retriever=fallback_mock,
            max_retries=1,
        )
        assert final_state["context_grade"] == "inadequate"
        assert "not found in uploaded documents" in final_state["answer"].lower()


@pytest.mark.parametrize("query, expected", [
    ("Why does the model repeat words?", "vector"),
    ("Can you explain ROUGE-1?", "vector"),
    ('Please explain "coverage".', "vector"),
    ("ROUGE-1", "bm25"),
    ('Find "pointer-generator"', "bm25"),
    ("coverage mechanism", "bm25"),
    ("Compare ROUGE-1 and ROUGE-2", "hybrid"),
    ("Explain the difference between copying and generating words", "hybrid"),
    ("Baseline vs pointer-generator", "hybrid"),
    ("Explain section number 3", "pageindex"),
    ("What info is on pagenumber 3?", "pageindex"),
    ("Why is coverage mentioned on page 4?", "pageindex"),
])
def test_explicit_routes_survive_retry(query, expected):
    from workflow.nodes import route_node
    assert route_query_strategy(query, use_memory=False)[0] == expected
    retry = route_node({"query": "coverage", "original_query": query, "retry_count": 1,
                        "tried_strategies": [expected], "record_memory": False})
    assert retry["strategy"] == expected
