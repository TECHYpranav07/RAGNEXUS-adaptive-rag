"""Tests for the Self-Improving Learning Memory module."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from workflow.learning_memory import (
    LearningMemoryManager,
    normalize_query,
    extract_keywords,
)
from workflow.router import route_query_strategy


@pytest.fixture
def temp_memory_file(tmp_path: Path) -> Path:
    """Fixture providing a temporary JSON path for memory tests."""
    return tmp_path / "test_learning_memory.json"


@pytest.fixture
def memory_manager(temp_memory_file: Path) -> LearningMemoryManager:
    """Fixture providing an isolated memory manager."""
    return LearningMemoryManager(memory_path=temp_memory_file)


class TestLearningMemory:
    """Unit tests for LearningMemoryManager."""

    def test_normalize_query(self) -> None:
        """Test query text normalization."""
        assert normalize_query("What is the BLEU-score?!") == "what is the bleu score"
        assert normalize_query("  Section  3.2:   Attention   ") == "section 3 2 attention"

    def test_extract_keywords(self) -> None:
        """Test keyword extraction filters stopwords."""
        keywords = extract_keywords("What is the dimension of d_k in the paper?")
        assert "dimension" in keywords
        assert "d_k" in keywords
        assert "paper" in keywords
        assert "what" not in keywords
        assert "is" not in keywords
        assert "the" not in keywords

    def test_record_and_lookup_experience(self, memory_manager: LearningMemoryManager) -> None:
        """Test recording an experience and looking it up."""
        memory_manager.record_experience(
            query="What is the dimension of d_k in Table 3?",
            strategy="pageindex",
            score=0.95,
            is_grounded=True,
            citations_count=1,
            feedback="auto",
        )

        # Lookup exact query
        strat, conf, match_q = memory_manager.lookup_strategy("What is the dimension of d_k in Table 3?")
        assert strat == "pageindex"
        assert conf >= 0.90
        assert match_q == "What is the dimension of d_k in Table 3?"

        # Lookup similar query
        strat, conf, match_q = memory_manager.lookup_strategy("dimension of d_k in table 3")
        assert strat == "pageindex"
        assert conf >= 0.70

    def test_duplicate_query_updates_hit_count(self, memory_manager: LearningMemoryManager) -> None:
        """Test that recording the same query twice updates hit count rather than duplicating."""
        memory_manager.record_experience("BLEU score on WMT 2014", "bm25")
        memory_manager.record_experience("BLEU score on WMT 2014", "bm25")

        entries = memory_manager.load_memory()
        assert len(entries) == 1
        assert entries[0]["hit_count"] == 2

    def test_negative_feedback_suppression(self, memory_manager: LearningMemoryManager) -> None:
        """Test that negative user feedback prevents that strategy from being recommended."""
        query = "Explain multi-head attention projection"
        memory_manager.record_experience(query, "vector", feedback="auto")

        # Initial lookup succeeds
        strat, _, _ = memory_manager.lookup_strategy(query)
        assert strat == "vector"

        # User gives negative feedback (thumbs down)
        memory_manager.record_user_feedback(query, is_positive=False)

        # Subsequent lookup should reject the negative strategy
        strat_after, conf_after, _ = memory_manager.lookup_strategy(query)
        assert strat_after is None
        assert conf_after == 0.0

    def test_positive_feedback_reinforcement(self, memory_manager: LearningMemoryManager) -> None:
        """Test that positive user feedback boosts confidence."""
        query = "Positional encoding formula"
        memory_manager.record_experience(query, "bm25", score=0.75, feedback="auto")
        memory_manager.record_user_feedback(query, is_positive=True)

        stats = memory_manager.get_stats()
        assert stats["positive_feedback_count"] == 1
        assert stats["total_experiences"] == 1

    def test_get_stats_and_clear(self, memory_manager: LearningMemoryManager) -> None:
        """Test memory statistics calculation and clearing."""
        memory_manager.record_experience("Query 1", "vector")
        memory_manager.record_experience("Query 2", "pageindex")
        memory_manager.record_user_feedback("Query 1", is_positive=True)
        memory_manager.record_user_feedback("Query 2", is_positive=False)

        stats = memory_manager.get_stats()
        assert stats["total_experiences"] == 2
        assert stats["positive_feedback_count"] == 1
        assert stats["negative_feedback_count"] == 1
        assert stats["strategy_distribution"].get("vector") == 1
        assert stats["strategy_distribution"].get("pageindex") == 1

        memory_manager.clear()
        assert len(memory_manager.load_memory()) == 0


class TestRouterIntegration:
    """Test router integration with learning memory."""

    def test_router_uses_memory_prior(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that router routes to learned memory before falling back to heuristics."""
        from workflow import learning_memory

        custom_manager = LearningMemoryManager(memory_path=tmp_path / "custom_mem.json")
        custom_manager.record_experience(
            query="Custom unusual question with no cues",
            strategy="pageindex",
            score=0.95,
        )
        monkeypatch.setattr(learning_memory, "default_learning_memory", custom_manager)
        monkeypatch.setattr("workflow.router.default_learning_memory", custom_manager)

        strat, reason, conf = route_query_strategy("Custom unusual question with no cues")
        assert strat == "pageindex"
        assert "Learned routing" in reason
        assert conf >= 0.90

    def test_single_keyword_memory_does_not_hijack_and_auto_hybrid_yields(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """1-keyword entries should not match unrelated queries and auto-hybrid must not override strong routes."""
        from workflow import learning_memory

        custom_manager = LearningMemoryManager(memory_path=tmp_path / "custom_mem2.json")
        custom_manager.record_experience(
            query="what is the paper about",
            strategy="hybrid",
            score=0.90,
            feedback="auto",
        )
        custom_manager.record_experience(
            query="what is attention mechannsim",
            strategy="hybrid",
            score=0.90,
            feedback="auto",
        )
        monkeypatch.setattr(learning_memory, "default_learning_memory", custom_manager)
        monkeypatch.setattr("workflow.router.default_learning_memory", custom_manager)

        # Single keyword "paper" must not hijack another query mentioning "paper"
        assert custom_manager.lookup_strategy("what is the paper size in section 2")[0] is None

        # Even if auto-recorded as hybrid before optimization, strong specialized heuristics win
        assert route_query_strategy("what is attention mechannsim")[0] == "vector"
        assert route_query_strategy("what is added in 3 section")[0] == "pageindex"

        # Explicit positive user feedback still takes priority when reinforced
        custom_manager.record_user_feedback("what is attention mechannsim", is_positive=True)
        assert route_query_strategy("what is attention mechannsim")[0] == "hybrid"
