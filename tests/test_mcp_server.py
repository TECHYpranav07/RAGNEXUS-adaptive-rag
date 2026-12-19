"""Unit tests for the RAGNEXUS Hermes MCP server."""

from __future__ import annotations

from unittest.mock import patch

import mcp_server


class _FakeLLM:
    def invoke(self, _prompt):
        class _Resp:
            content = "RAGNEXUS routes queries across vector, BM25, PageIndex, and hybrid retrievers."

        return _Resp()


def test_mcp_index_list_ask_evaluate_and_clear(tmp_path):
    sample = tmp_path / "ragnexus_notes.txt"
    sample.write_text(
        "Section 1: Overview\n"
        "RAGNEXUS is an adaptive retrieval-augmented generation system.\n"
        "It routes queries across FAISS vector search, BM25 keyword search, "
        "PageIndex structure navigation, and Hybrid RRF fusion.\n\n"
        "Section 2: Error Codes\n"
        "Error code ERR-404 means the requested workspace token was not found.\n",
        encoding="utf-8",
    )

    mcp_server.clear_indexed_documents()
    assert "No documents" in mcp_server.list_indexed_documents()

    idx_out = mcp_server.index_documents([str(sample)], replace=True)
    assert "Indexed 1 document(s)" in idx_out
    assert "ragnexus_notes.txt" in idx_out

    list_out = mcp_server.list_indexed_documents()
    assert "ragnexus_notes.txt" in list_out

    with patch.object(mcp_server, "_get_llm", return_value=_FakeLLM()):
        ans_adaptive = mcp_server.ask_ragnexus("What is RAGNEXUS?", strategy="adaptive")
        assert "RAGNEXUS routes queries" in ans_adaptive
        assert "Strategy:" in ans_adaptive
        assert "ragnexus_notes.txt" in ans_adaptive

        ans_bm25 = mcp_server.ask_ragnexus("ERR-404", strategy="bm25")
        assert "RAGNEXUS routes queries" in ans_bm25
        assert "Strategy: bm25 (manual)" in ans_bm25

    # When Groq is unreachable (e.g. 403 network block), fallback returns retrieved passages
    class _FailingLLM:
        def invoke(self, _prompt):
            raise RuntimeError("403 Access denied")

    with patch.object(mcp_server, "_get_llm", return_value=_FailingLLM()):
        ans_fallback = mcp_server.ask_ragnexus("ERR-404", strategy="adaptive")
        assert "ERR-404" in ans_fallback
        assert "Strategy:" in ans_fallback
        assert "ragnexus_notes.txt" in ans_fallback

    eval_out = mcp_server.evaluate_corpus(max_per_category=1, pipeline="adaptive", top_k=3)
    assert "Deterministic Evaluation" in eval_out
    assert "Precision@3: 1.000" in eval_out or "Precision@3: 0." in eval_out
    assert "Precision@3: 0.000" not in eval_out
    assert "Answer Correctness (F1): N/A" in eval_out

    clear_out = mcp_server.clear_indexed_documents()
    assert "Cleared" in clear_out
    assert "No documents" in mcp_server.list_indexed_documents()


def test_mcp_rejects_missing_or_unsupported_files(tmp_path):
    bad = tmp_path / "image.png"
    bad.write_bytes(b"not a document")

    out = mcp_server.index_documents([str(bad), str(tmp_path / "missing.pdf")])
    assert "Failed to index documents" in out
    assert "Unsupported file type" in out
    assert "File not found" in out
