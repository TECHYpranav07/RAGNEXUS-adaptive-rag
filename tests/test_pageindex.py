"""Tests for structure-aware PageIndex retrieval.

Covers:
  - Document outline and heading detection
  - Page-tree mapping and chunk linkage
  - Explicit page reference retrieval
  - Section title / structural keyword retrieval
  - Shared retrieval interface compliance
  - Unstructured document fallback
"""

import pytest
from langchain_core.documents import Document

from ingestion.structure_extractor import detect_heading, extract_document_structure
from retrieval.pageindex_retriever import PageIndexRetriever


@pytest.fixture
def structured_documents() -> list[Document]:
    """Sample structured corpus spanning multiple pages and sections."""
    return [
        Document(
            page_content="1. Executive Summary\nRAGNEXUS is an adaptive knowledge retrieval system.",
            metadata={"source": "report.pdf", "page_number": 1, "chunk_id": "report_p1_c0"},
        ),
        Document(
            page_content="The primary objective is eliminating hallucinations through strict grounding.",
            metadata={"source": "report.pdf", "page_number": 1, "chunk_id": "report_p1_c1"},
        ),
        Document(
            page_content="2. System Architecture\nThe architecture includes dense FAISS and sparse BM25 indices.",
            metadata={"source": "report.pdf", "page_number": 2, "chunk_id": "report_p2_c0"},
        ),
        Document(
            page_content="Section 3: Evaluation Protocol\nRAGAS metrics are used for benchmarking.",
            metadata={"source": "report.pdf", "page_number": 3, "chunk_id": "report_p3_c0"},
        ),
    ]


class TestStructureExtractor:
    """Tests for outline and heading extraction."""

    def test_detect_numbered_heading(self) -> None:
        assert detect_heading("1. Introduction") == "1. Introduction"
        assert detect_heading("2.3 Methodology") == "2.3 Methodology"

    def test_detect_section_keyword_heading(self) -> None:
        assert detect_heading("Section 4: Results") == "Section 4: Results"
        assert detect_heading("Chapter 2. Related Work") == "Chapter 2. Related Work"

    def test_detect_markdown_heading(self) -> None:
        assert detect_heading("## System Design") == "System Design"

    def test_ignore_normal_sentences(self) -> None:
        assert detect_heading("This is a normal paragraph discussing the system.") is None

    def test_extract_structure_from_documents(self, structured_documents: list[Document]) -> None:
        parsed = [
            {"source": d.metadata["source"], "page_number": d.metadata["page_number"], "text": d.page_content}
            for d in structured_documents
        ]
        structure = extract_document_structure(parsed, structured_documents)

        assert "sources" in structure
        assert "report.pdf" in structure["sources"]
        source_data = structure["sources"]["report.pdf"]
        assert len(source_data["pages"]) == 3
        assert len(source_data["sections"]) >= 2


class TestPageIndexRetriever:
    """Tests for PageIndexRetriever behavior and interface adherence."""

    def test_retriever_initialization(self, structured_documents: list[Document]) -> None:
        retriever = PageIndexRetriever(structured_documents)
        assert len(retriever.documents) == len(structured_documents)
        assert retriever.structure_index["total_pages"] == 3

    def test_page_reference_targeting(self, structured_documents: list[Document]) -> None:
        retriever = PageIndexRetriever(structured_documents)
        results = retriever.retrieve("Show me what is discussed on page 2", top_k=2)

        assert len(results) > 0
        top_result = results[0]
        assert top_result["document"].metadata["page_number"] == 2
        assert "System Architecture" in top_result["document"].page_content
        assert top_result["retriever"] == "pageindex"

    def test_section_heading_targeting(self, structured_documents: list[Document]) -> None:
        retriever = PageIndexRetriever(structured_documents)
        results = retriever.retrieve("Tell me about the Executive Summary", top_k=2)

        assert len(results) > 0
        top_doc = results[0]["document"]
        assert "Executive Summary" in top_doc.page_content or top_doc.metadata["page_number"] == 1

    def test_interface_compliance(self, structured_documents: list[Document]) -> None:
        """Every result must have document, score in [0, 1], rank, and retriever='pageindex'."""
        retriever = PageIndexRetriever(structured_documents)
        results = retriever.retrieve("Evaluation Protocol", top_k=3)

        assert len(results) > 0
        for item in results:
            assert "document" in item
            assert "score" in item
            assert "rank" in item
            assert item["retriever"] == "pageindex"
            assert 0.0 <= item["score"] <= 1.0

    def test_unstructured_document_graceful_handling(self) -> None:
        """Documents without headings should still return valid results without errors."""
        unstructured = [
            Document(page_content="Just plain text without headings.", metadata={"source": "plain.txt", "page_number": 1}),
            Document(page_content="Another sentence without headings.", metadata={"source": "plain.txt", "page_number": 1}),
        ]
        retriever = PageIndexRetriever(unstructured)
        results = retriever.retrieve("plain text", top_k=2)

        assert len(results) > 0
        assert results[0]["retriever"] == "pageindex"

    def test_empty_documents_returns_empty(self) -> None:
        retriever = PageIndexRetriever([])
        results = retriever.retrieve("test query", top_k=5)
        assert results == []

    def test_multipage_section_and_unnumbered_headings(self) -> None:
        """Multi-page sections should inherit continuation chunks and detect standard headings."""
        docs = [
            Document(page_content="Abstract\nTransformers rely purely on attention.", metadata={"source": "p.pdf", "page_number": 1}),
            Document(page_content="1. Introduction\nRecurrent models process sequentially.", metadata={"source": "p.pdf", "page_number": 1}),
            Document(page_content="Attention mechanisms allow parallelization across sequence positions.", metadata={"source": "p.pdf", "page_number": 2}),
            Document(page_content="3.1 Encoder and Decoder Stacks\nThe encoder has 6 layers.", metadata={"source": "p.pdf", "page_number": 3}),
            Document(page_content="Conclusion\nWe presented the Transformer architecture.", metadata={"source": "p.pdf", "page_number": 4}),
        ]
        retriever = PageIndexRetriever(docs)

        # Reversed section cue ("1 section") should gather both page 1 and page 2 continuation chunk
        sec1_res = retriever.retrieve("what is in 1 section", top_k=3)
        sec1_texts = [r["document"].page_content for r in sec1_res]
        assert any("Recurrent models" in t for t in sec1_texts)
        assert any("parallelization" in t for t in sec1_texts)

        # Reversed ordinal section and last page targeting
        sec31_res = retriever.retrieve("what is the Encoder and Decoder Stacks", top_k=2)
        assert "3.1 Encoder and Decoder Stacks" in sec31_res[0]["document"].page_content

        last_page_res = retriever.retrieve("What is on the last page?", top_k=1)
        assert last_page_res[0]["document"].metadata["page_number"] == 4

        # Heading matcher should identify multi-word headings, not 1-word topics
        heading_hit = retriever.match_document_heading("what is the Encoder and Decoder Stacks")
        assert heading_hit is not None
        assert "Encoder and Decoder Stacks" in heading_hit[0]

    def test_prose_mention_does_not_change_active_section(self) -> None:
        """A body-text reference to another heading on the same page must not hijack continuation chunks."""
        parsed = [
            {
                "source": "doc.pdf",
                "page_number": 1,
                "text": "1. Introduction\nOverview.\n2. Results\nCompared with Introduction above.",
            },
            {
                "source": "doc.pdf",
                "page_number": 2,
                "text": "Additional accuracy figures for the results section.",
            },
        ]
        chunks = [
            Document(page_content="1. Introduction\nOverview.", metadata={"source": "doc.pdf", "page_number": 1}),
            Document(page_content="2. Results\nCompared with Introduction above.", metadata={"source": "doc.pdf", "page_number": 1}),
            Document(page_content="Additional accuracy figures for the results section.", metadata={"source": "doc.pdf", "page_number": 2}),
        ]
        structure = extract_document_structure(parsed, chunks)
        sections = structure["sources"]["doc.pdf"]["sections"]
        intro = next(s for s in sections if "Introduction" in s["title"])
        results = next(s for s in sections if "Results" in s["title"])

        assert intro["chunk_indices"] == [0]
        assert results["chunk_indices"] == [1, 2]


@pytest.mark.parametrize("query", [
    "what info is on page number 3", "page no. 3", "pg. #3", "Page # 3",
    "p. 3", "3rd page", "third page", "page number: 3", "last page",
])
def test_explicit_page_route(query, structured_documents):
    from workflow.router import route_query_strategy
    from workflow.nodes import grade_context_node
    assert route_query_strategy(query)[0] == "pageindex"
    hits = PageIndexRetriever(structured_documents).retrieve(query, top_k=5)
    assert [h["document"].metadata["page_number"] for h in hits] == [3]
    state = grade_context_node({"query": query, "retrieved_chunks": hits, "retrieval_strategy": "pageindex"})
    assert state["context_grade"] == "relevant"


def test_no_unrelated_page_fallback(structured_documents):
    index = PageIndexRetriever(structured_documents)
    assert index.retrieve("page number 99") == []
    hits = index.retrieve("pages 1 through 3", top_k=3)
    assert {h["document"].metadata["page_number"] for h in hits} == {1, 2, 3}


def test_section_number_alias(structured_documents):
    index = PageIndexRetriever(structured_documents)
    hits = index.retrieve("Explain section number 2")
    assert {h["document"].metadata["page_number"] for h in hits} == {2}
