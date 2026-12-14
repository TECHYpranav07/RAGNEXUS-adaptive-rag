"""Deterministic RAGAS-Inspired Evaluation Metrics for RAGNEXUS.

Scores retrieval quality (Precision@K, Recall@K, MRR, Page F1), context
fact coverage (Fact Precision/Recall/F1), Answer Correctness (Token F1),
and Faithfulness directly against deterministic document ground truth and
retrieved context — without circular LLM-as-a-judge dependencies.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


_STOPWORDS: Set[str] = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "and", "or", "but", "if", "then", "else", "what", "which",
    "who", "whom", "this", "that", "these", "those", "how", "why", "when", "where",
    "can", "could", "would", "should", "will", "shall", "may", "might", "also",
    "such", "more", "most", "some", "many", "each", "other", "than", "into", "over",
}

_CITATION_BOILERPLATE: Set[str] = {
    "source", "page", "pages", "chunk", "chunks", "document", "documents",
    "uploaded", "context", "provided", "based", "according", "section", "sections",
    "citation", "citations", "report", "file", "pdf", "docx", "txt",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")


def _singularize(token: str) -> str:
    if len(token) >= 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _extract_key_tokens(text: str, *, drop_boilerplate: bool = False) -> List[str]:
    """Extract normalized non-stopword tokens with conservative singularization."""
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        if drop_boilerplate and raw in _CITATION_BOILERPLATE:
            continue
        if len(raw) < 2 and not raw.isdigit():
            continue
        tokens.append(_singularize(raw))
    return tokens


def _harmonic_mean(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0


def _unwrap_chunk(item: Any, fallback_rank: int) -> Tuple[str, str, Optional[int]]:
    """Extract (text, chunk_id, page_number) from either a hit dict or Document."""
    doc = item.get("document") if isinstance(item, dict) else item
    if doc is None and isinstance(item, dict):
        text = str(item.get("text", item.get("page_content", "")))
        meta = item.get("metadata", {}) or {}
    elif doc is not None:
        text = str(getattr(doc, "page_content", ""))
        meta = getattr(doc, "metadata", {}) or {}
    else:
        text = ""
        meta = {}

    source = str(meta.get("source", "document"))
    page = meta.get("page_number")
    page_num = int(page) if isinstance(page, int) else None
    chunk_id = str(meta.get("chunk_id") or f"{source}_p{page_num or 0}_r{fallback_rank}")
    return text, chunk_id, page_num


class EvaluationMetrics:
    """Deterministic RAGAS-inspired evaluator across retrieval and generation."""

    @staticmethod
    def retrieval_quality(
        retrieved_chunks: Sequence[Any],
        expected_chunk_ids: Optional[Sequence[str]] = None,
        expected_pages: Optional[Sequence[int]] = None,
        ground_truth: str = "",
        k: Optional[int] = None,
    ) -> Dict[str, Optional[float]]:
        """Compute Precision@K, Recall@K, F1@K, MRR, and optional Page P/R/F1."""
        sliced = list(retrieved_chunks[:k]) if k is not None else list(retrieved_chunks)

        if not sliced:
            base: Dict[str, Optional[float]] = {
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "f1_at_k": 0.0,
                "mrr": 0.0,
                "page_precision": 0.0 if expected_pages else None,
                "page_recall": 0.0 if expected_pages else None,
                "page_f1": 0.0 if expected_pages else None,
            }
            return base

        texts: List[str] = []
        unique_ids: List[str] = []
        seen_ids: Set[str] = set()
        unique_pages: Set[int] = set()

        for idx, item in enumerate(sliced, start=1):
            text, cid, page_num = _unwrap_chunk(item, idx)
            texts.append(text)
            if cid not in seen_ids:
                seen_ids.add(cid)
                unique_ids.append(cid)
            if page_num is not None:
                unique_pages.add(page_num)

        expected_id_set = {str(cid) for cid in (expected_chunk_ids or []) if str(cid)}

        if expected_id_set:
            hits = sum(1 for cid in unique_ids if cid in expected_id_set)
            precision = hits / len(sliced) if sliced else 0.0
            recall = hits / len(expected_id_set)
            mrr = 0.0
            for rank, cid in enumerate(unique_ids, start=1):
                if cid in expected_id_set:
                    mrr = 1.0 / rank
                    break
        else:
            gt_tokens = set(_extract_key_tokens(ground_truth))
            if not gt_tokens:
                precision = 0.0
                recall = 0.0
                mrr = 0.0
            else:
                relevant_flags: List[bool] = []
                covered_tokens: Set[str] = set()
                for text in texts:
                    chunk_tokens = set(_extract_key_tokens(text))
                    overlap = gt_tokens & chunk_tokens
                    covered_tokens.update(overlap)
                    relevant_flags.append((len(overlap) / len(gt_tokens)) >= 0.20)
                precision = sum(1 for flag in relevant_flags if flag) / len(sliced)
                recall = len(covered_tokens) / len(gt_tokens)
                mrr = next(
                    (1.0 / rank for rank, flag in enumerate(relevant_flags, start=1) if flag),
                    0.0,
                )

        f1 = _harmonic_mean(precision, recall)

        page_precision: Optional[float] = None
        page_recall: Optional[float] = None
        page_f1: Optional[float] = None
        expected_page_set = {int(p) for p in (expected_pages or []) if isinstance(p, int)}
        if expected_page_set:
            if unique_pages:
                page_hits = len(unique_pages & expected_page_set)
                page_precision = page_hits / len(unique_pages)
                page_recall = page_hits / len(expected_page_set)
                page_f1 = _harmonic_mean(page_precision, page_recall)
            else:
                page_precision = 0.0
                page_recall = 0.0
                page_f1 = 0.0

        return {
            "precision_at_k": round(precision, 4),
            "recall_at_k": round(recall, 4),
            "f1_at_k": round(f1, 4),
            "mrr": round(mrr, 4),
            "page_precision": round(page_precision, 4) if page_precision is not None else None,
            "page_recall": round(page_recall, 4) if page_recall is not None else None,
            "page_f1": round(page_f1, 4) if page_f1 is not None else None,
        }

    @staticmethod
    def _evaluation_guidance(result: Dict[str, Any], expected_ids, expected_pages, expected_terms, reference_answer, has_answer):
        """Explain evidence coverage and the main per-case outcome in plain language."""
        checks = []
        checks.append("chunk IDs" if expected_ids else "reference text" if reference_answer else None)
        if expected_pages:
            checks.append("pages")
        if expected_terms:
            checks.append("key facts")
        elif reference_answer:
            checks.append("reference answer terms")
        if has_answer and reference_answer:
            checks.append("answer match")
        checks = [item for item in checks if item]
        result["evaluation_coverage"] = checks
        result["evaluation_note"] = (
            "Scored against " + ", ".join(checks) + "." if checks else
            "No expected chunks, pages, facts, or reference answer were provided; quality scores are unavailable."
        )
        p, r = result.get("precision_at_k"), result.get("recall_at_k")
        if not checks:
            result["outcome"] = "unscored"
        elif p == 0 and r == 0:
            result["outcome"] = "miss"
        elif r is not None and r < 1:
            result["outcome"] = "partial"
        else:
            result["outcome"] = "covered"
        return result

    @staticmethod
    def fact_accuracy(
        retrieved_contexts: Sequence[str],
        expected_terms: Sequence[str],
    ) -> Dict[str, Optional[float]]:
        """Compute key-fact coverage precision, recall, and F1 against expected terms."""
        norm_terms = [t.strip().lower() for t in expected_terms if t and t.strip()]
        if not norm_terms:
            return {"fact_precision": None, "fact_recall": None, "fact_f1": None}

        if not retrieved_contexts:
            return {"fact_precision": 0.0, "fact_recall": 0.0, "fact_f1": 0.0}

        combined_lower = " ".join(c.lower() for c in retrieved_contexts)
        combined_tokens = set(_extract_key_tokens(combined_lower))

        def term_in_text(term: str, text_lower: str, token_set: Set[str]) -> bool:
            if " " in term or not _TOKEN_RE.fullmatch(term):
                return bool(
                    re.search(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", text_lower)
                )
            return term in token_set or _singularize(term) in token_set

        matched_terms = sum(
            1 for term in norm_terms if term_in_text(term, combined_lower, combined_tokens)
        )
        recall = matched_terms / len(norm_terms)

        matching_chunks = 0
        for ctx in retrieved_contexts:
            ctx_low = ctx.lower()
            ctx_tokens = set(_extract_key_tokens(ctx_low))
            if any(term_in_text(term, ctx_low, ctx_tokens) for term in norm_terms):
                matching_chunks += 1

        precision = matching_chunks / len(retrieved_contexts)
        f1 = _harmonic_mean(precision, recall)

        return {
            "fact_precision": round(precision, 4),
            "fact_recall": round(recall, 4),
            "fact_f1": round(f1, 4),
        }

    @staticmethod
    def answer_correctness(
        generated_answer: str,
        reference_answer: str,
    ) -> Dict[str, Optional[float]]:
        """Compute token-level Precision, Recall, and F1 between generated and reference answers."""
        if not reference_answer or not reference_answer.strip():
            return {
                "answer_precision": None,
                "answer_recall": None,
                "answer_correctness": None,
            }
        if not generated_answer or not generated_answer.strip():
            return {
                "answer_precision": 0.0,
                "answer_recall": 0.0,
                "answer_correctness": 0.0,
            }

        gen_counts = Counter(_extract_key_tokens(generated_answer, drop_boilerplate=True))
        ref_counts = Counter(_extract_key_tokens(reference_answer, drop_boilerplate=True))

        if not gen_counts or not ref_counts:
            return {
                "answer_precision": 0.0,
                "answer_recall": 0.0,
                "answer_correctness": 0.0,
            }

        overlap = sum((gen_counts & ref_counts).values())
        precision = overlap / sum(gen_counts.values())
        recall = overlap / sum(ref_counts.values())
        f1 = _harmonic_mean(precision, recall)

        return {
            "answer_precision": round(precision, 4),
            "answer_recall": round(recall, 4),
            "answer_correctness": round(f1, 4),
        }

    @staticmethod
    def faithfulness(
        generated_answer: str,
        retrieved_contexts: Sequence[str],
    ) -> float:
        """Measure fraction of key content tokens in generated_answer supported by retrieved context."""
        clean_ans = generated_answer.strip()
        if not clean_ans:
            return 0.0
        refusal_norm = re.sub(r"[\s.]+$", "", clean_ans.lower())
        if refusal_norm == "information not found in uploaded documents":
            return 1.0
        if not retrieved_contexts:
            return 0.0

        # Strip standard RAGNEXUS source/page citations and exact refusal prefix so
        # citations aren't penalized while extra claims after a refusal ARE scored.
        answer_body = re.sub(r"information not found in uploaded documents\.?", " ", clean_ans, flags=re.IGNORECASE)
        answer_body = re.sub(r"\(Source:[^)]+\)", " ", answer_body, flags=re.IGNORECASE)
        answer_body = re.sub(r"\[[^\]]*\bp\.\s*\d+[^\]]*\]", " ", answer_body, flags=re.IGNORECASE)

        ans_tokens = _extract_key_tokens(answer_body, drop_boilerplate=True)
        if not ans_tokens:
            return 1.0

        combined_lower = " ".join(c.lower() for c in retrieved_contexts)
        ctx_tokens = set(_extract_key_tokens(combined_lower))

        # Also index sub-parts of hyphen/underscore tokens from context
        for raw_tok in list(ctx_tokens):
            if any(sep in raw_tok for sep in ("_", "-", ".")):
                for part in re.split(r"[._-]+", raw_tok):
                    if part:
                        ctx_tokens.add(_singularize(part))

        grounded = sum(1 for tok in ans_tokens if tok in ctx_tokens or tok in combined_lower)
        return round(grounded / len(ans_tokens), 4)

    @classmethod
    def evaluate_case(
        cls,
        question: str,
        retrieved_chunks: Sequence[Any],
        generated_answer: str = "",
        reference_answer: str = "",
        expected_chunk_ids: Optional[Sequence[str]] = None,
        expected_pages: Optional[Sequence[int]] = None,
        expected_terms: Optional[Sequence[str]] = None,
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluate a single RAG retrieval + optional answer output deterministically."""
        sliced = list(retrieved_chunks[:k]) if k is not None else list(retrieved_chunks)
        contexts = [_unwrap_chunk(item, idx)[0] for idx, item in enumerate(sliced, start=1)]

        ret_metrics = cls.retrieval_quality(
            sliced,
            expected_chunk_ids=expected_chunk_ids,
            expected_pages=expected_pages,
            ground_truth=reference_answer,
            k=k,
        )

        # Fall back to reference_answer key tokens when explicit expected_terms weren't provided
        effective_terms = (
            list(expected_terms)
            if expected_terms
            else _extract_key_tokens(reference_answer, drop_boilerplate=True)[:12]
        )
        fact_metrics = cls.fact_accuracy(contexts, effective_terms)

        # Ground-truth token overlap (preserving backward compatibility with 4-way benchmark)
        gt_overlap = 0.0
        if reference_answer and contexts:
            gt_words = set(reference_answer.lower().split())
            ctx_words = set(" ".join(contexts).lower().split())
            if gt_words:
                gt_overlap = round(len(gt_words & ctx_words) / len(gt_words), 4)

        has_answer = bool(generated_answer and generated_answer.strip())
        if has_answer:
            ans_metrics = cls.answer_correctness(generated_answer, reference_answer)
            faith = cls.faithfulness(generated_answer, contexts)
        else:
            ans_metrics = {
                "answer_precision": None,
                "answer_recall": None,
                "answer_correctness": None,
            }
            faith = None

        result = {
            "question": question,
            **ret_metrics,
            **fact_metrics,
            **ans_metrics,
            "faithfulness": faith,
            "ground_truth_overlap": gt_overlap,
        }
        if not expected_chunk_ids and not expected_pages and not effective_terms and not reference_answer:
            for key in ("precision_at_k", "recall_at_k", "f1_at_k", "mrr", "fact_precision", "fact_recall", "fact_f1", "ground_truth_overlap"):
                result[key] = None
        return cls._evaluation_guidance(
            result, expected_chunk_ids, expected_pages, effective_terms, reference_answer, has_answer
        )

    @staticmethod
    def aggregate(case_results: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
        """Aggregate per-case deterministic metrics by computing means over non-None entries."""
        metric_keys = [
            "precision_at_k",
            "recall_at_k",
            "f1_at_k",
            "mrr",
            "page_precision",
            "page_recall",
            "page_f1",
            "fact_precision",
            "fact_recall",
            "fact_f1",
            "answer_precision",
            "answer_recall",
            "answer_correctness",
            "faithfulness",
            "ground_truth_overlap",
        ]
        summary: Dict[str, Optional[float]] = {}
        for key in metric_keys:
            vals = [
                float(res[key])
                for res in case_results
                if isinstance(res.get(key), (int, float))
            ]
            summary[key] = round(sum(vals) / len(vals), 4) if vals else None
        return summary
