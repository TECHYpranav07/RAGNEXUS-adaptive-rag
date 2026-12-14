"""Learning Memory module for RAGNEXUS Adaptive Self-Improving Retrieval.

Maintains a lightweight, persistent trajectory store of successful queries,
effective retrieval strategies, and user feedback. Enables the router to
learn from prior experience and fast-track optimal retrieval strategies
without fine-tuning neural weights.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


DEFAULT_MEMORY_PATH = Path("data") / "learning_memory.json"

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "and", "or", "but", "if", "then", "else", "what", "which",
    "who", "whom", "this", "that", "these", "those", "how", "why", "when", "where",
    "can", "could", "would", "should", "tell", "me", "about", "show", "give", "explain"
}


def normalize_query(query: str) -> str:
    """Normalize query text for robust matching."""
    cleaned = re.sub(r"[^\w\s]", " ", query.lower())
    return " ".join(cleaned.split())


def extract_keywords(query: str) -> Set[str]:
    """Extract significant keywords from query, filtering out common stopwords."""
    norm = normalize_query(query)
    words = norm.split()
    return {w for w in words if len(w) >= 2 and w not in STOPWORDS}


def _calculate_similarity(q1_words: Set[str], q2_words: Set[str]) -> float:
    """Compute Jaccard similarity between two keyword sets."""
    if not q1_words or not q2_words:
        return 0.0
    intersection = len(q1_words & q2_words)
    union = len(q1_words | q2_words)
    return intersection / union if union > 0 else 0.0


class LearningMemoryManager:
    """Manages persistent query experience memory and user alignment feedback."""

    def __init__(self, memory_path: Optional[Path] = None) -> None:
        self.memory_path = memory_path or DEFAULT_MEMORY_PATH
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)

    def load_memory(self) -> List[Dict[str, Any]]:
        """Load experiences from disk."""
        if not self.memory_path.exists():
            return []
        try:
            with open(self.memory_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    def save_memory(self, entries: List[Dict[str, Any]]) -> None:
        """Save experiences safely to disk."""
        try:
            with open(self.memory_path, "w", encoding="utf-8") as f:
                json.dump(entries, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def record_experience(
        self,
        query: str,
        strategy: str,
        score: float = 0.85,
        is_grounded: bool = True,
        citations_count: int = 0,
        feedback: str = "auto",
    ) -> Dict[str, Any]:
        """Record or update a successful query trajectory in memory."""
        clean_q = query.strip()
        if not clean_q or not strategy:
            return {}

        norm_q = normalize_query(clean_q)
        keywords = sorted(list(extract_keywords(clean_q)))
        entries = self.load_memory()

        # Check if an existing entry matches the exact normalized query
        for entry in entries:
            if entry.get("normalized_query") == norm_q:
                # If negative feedback was already given, do not overwrite with auto
                if entry.get("feedback") == "negative" and feedback == "auto":
                    return entry

                entry["hit_count"] = entry.get("hit_count", 1) + 1
                entry["last_updated"] = datetime.now().isoformat()
                entry["strategy"] = strategy
                entry["score"] = max(entry.get("score", 0.0), score)
                if feedback != "auto":
                    entry["feedback"] = feedback
                self.save_memory(entries)
                return entry

        # Create new experience entry
        new_entry: Dict[str, Any] = {
            "query": clean_q,
            "normalized_query": norm_q,
            "keywords": keywords,
            "strategy": strategy,
            "score": round(score, 3),
            "is_grounded": is_grounded,
            "citations_count": citations_count,
            "feedback": feedback,
            "hit_count": 1,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
        }

        # Keep memory bounded to 200 items to remain ultra-fast
        if len(entries) >= 200:
            entries.pop(0)

        entries.append(new_entry)
        self.save_memory(entries)
        return new_entry

    def lookup_strategy_with_meta(
        self,
        query: str,
        min_similarity: float = 0.65,
    ) -> Tuple[Optional[str], float, Optional[str], Optional[str]]:
        """Look up past experience recommendation along with its feedback label.

        Returns:
            Tuple of (recommended_strategy, confidence, matched_query, feedback)
            or (None, 0.0, None, None) if no memory match.
        """
        clean_q = query.strip()
        if not clean_q:
            return None, 0.0, None, None

        query_keywords = extract_keywords(clean_q)
        norm_q = normalize_query(clean_q)
        entries = self.load_memory()

        best_strategy: Optional[str] = None
        best_score = 0.0
        best_match_q: Optional[str] = None
        best_feedback: Optional[str] = None

        for entry in entries:
            if entry.get("feedback") == "negative":
                continue

            entry_norm = entry.get("normalized_query", "")
            # Exact match shortcut
            if norm_q == entry_norm:
                return entry.get("strategy"), 0.95, entry.get("query"), entry.get("feedback")

            # Tightened substring shortcut: avoid short generic phrases hijacking distinct queries
            if (
                len(norm_q) > 10
                and norm_q in entry_norm
                and (
                    len(query_keywords) >= 2
                    or (len(norm_q) / max(len(entry_norm), 1)) >= 0.70
                )
            ):
                return entry.get("strategy"), 0.95, entry.get("query"), entry.get("feedback")

            entry_keywords = set(entry.get("keywords", []))
            # Require at least 2 meaningful keywords on both sides for fuzzy Jaccard matching
            if len(query_keywords) < 2 or len(entry_keywords) < 2:
                continue

            sim = _calculate_similarity(query_keywords, entry_keywords)

            # Boost if positive user feedback exists
            if entry.get("feedback") == "positive":
                sim = min(1.0, sim + 0.15)

            if sim > best_score:
                best_score = sim
                best_strategy = entry.get("strategy")
                best_match_q = entry.get("query")
                best_feedback = entry.get("feedback")

        if best_score >= min_similarity and best_strategy:
            return best_strategy, round(best_score, 2), best_match_q, best_feedback

        return None, 0.0, None, None

    def lookup_strategy(
        self,
        query: str,
        min_similarity: float = 0.65,
    ) -> Tuple[Optional[str], float, Optional[str]]:
        """Look up if past experience recommends a proven strategy for this query.

        Args:
            query: Input user query.
            min_similarity: Jaccard keyword similarity threshold.

        Returns:
            Tuple of (recommended_strategy, confidence, matched_query)
            or (None, 0.0, None) if no memory match.
        """
        strategy, conf, match_q, _ = self.lookup_strategy_with_meta(
            query, min_similarity=min_similarity
        )
        return strategy, conf, match_q

    def record_user_feedback(self, query: str, is_positive: bool) -> bool:
        """Update user alignment feedback for a query.

        Args:
            query: User query to update.
            is_positive: True for 👍 (positive), False for 👎 (negative).
        """
        norm_q = normalize_query(query)
        entries = self.load_memory()
        feedback_str = "positive" if is_positive else "negative"
        found = False

        for entry in entries:
            if entry.get("normalized_query") == norm_q:
                entry["feedback"] = feedback_str
                entry["last_updated"] = datetime.now().isoformat()
                found = True
                break

        if not found and query.strip():
            # Create a placeholder entry with user feedback
            new_entry = {
                "query": query.strip(),
                "normalized_query": norm_q,
                "keywords": sorted(list(extract_keywords(query))),
                "strategy": "hybrid",
                "score": 0.9 if is_positive else 0.2,
                "feedback": feedback_str,
                "hit_count": 1,
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
            }
            entries.append(new_entry)
            found = True

        if found:
            self.save_memory(entries)
        return found

    def get_stats(self) -> Dict[str, Any]:
        """Return memory statistics for UI inspection."""
        entries = self.load_memory()
        positive = sum(1 for e in entries if e.get("feedback") == "positive")
        negative = sum(1 for e in entries if e.get("feedback") == "negative")

        strategies: Dict[str, int] = {}
        for e in entries:
            s = e.get("strategy", "unknown")
            strategies[s] = strategies.get(s, 0) + 1

        return {
            "total_experiences": len(entries),
            "positive_feedback_count": positive,
            "negative_feedback_count": negative,
            "strategy_distribution": strategies,
        }

    def clear(self) -> None:
        """Clear all stored experience."""
        self.save_memory([])


# Shared singleton instance
default_learning_memory = LearningMemoryManager()
