"""Deterministic Ground-Truth Dataset Generator for RAGNEXUS.

Builds non-circular evaluation questions and reference ground truth directly
from parsed document chunks, structural section/page indices, and corpus IDF
statistics — without invoking an LLM to invent benchmark answers.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.documents import Document

from ingestion.structure_extractor import STANDARD_HEADINGS, extract_document_structure


_STOPWORDS: Set[str] = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "and", "or", "but", "if", "then", "else", "what", "which",
    "who", "whom", "this", "that", "these", "those", "how", "why", "when", "where",
    "can", "could", "would", "should", "will", "shall", "may", "might", "also",
    "such", "more", "most", "some", "many", "each", "other", "than", "into", "over",
    "using", "used", "use", "based", "between", "through", "about", "section", "page",
    "figure", "table", "paper", "document", "chapter", "part", "results", "show",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_TECH_ID_RE = re.compile(
    r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b"
    r"|\b(?:[A-Za-z]+\d+(?:\.\d+)*|v\d+\.\d+|[A-Za-z]+-\d+(?:\.\d+)*)\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_GENERIC_ACRONYMS: Set[str] = {"THE", "AND", "FOR", "NOT", "WITH", "FROM", "THIS", "THAT", "PDF", "TXT", "DOCX"}
_CONCEPTUAL_VERBS: Tuple[str, ...] = (
    "is a", "are", "enables", "uses", "allows", "refers to", "maps",
    "consists of", "provides", "architecture", "mechanism", "process", "method",
)


def _strip_heading_prefix(title: str) -> str:
    cleaned = re.sub(
        r"^(?:section|chapter|part|appendix)\s+(?:[0-9]+(?:\.[0-9]+)*|[IVX]+|[A-Z])[:.\-\s]*",
        "",
        title.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.:]?\s+", "", cleaned)
    cleaned = re.sub(r"^[A-Z][.:]\s+", "", cleaned)
    return cleaned.strip() or title.strip()


def _extract_salient_tokens(text: str) -> List[str]:
    """Extract normalized non-stopword content tokens from text."""
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) < 3 or raw in _STOPWORDS or raw.isdigit():
            continue
        tokens.append(raw)
    return tokens


def _first_sentences(text: str, max_sentences: int = 2, max_chars: int = 320) -> str:
    """Extract deterministic lead sentences from a chunk without mid-word clipping."""
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", collapsed)
    chosen: List[str] = []
    total = 0
    for sent in sentences:
        if not sent:
            continue
        if chosen and total + len(sent) + 1 > max_chars:
            break
        chosen.append(sent)
        total += len(sent) + 1
        if len(chosen) >= max_sentences:
            break
    snippet = " ".join(chosen) if chosen else collapsed[:max_chars]
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0] + "..."
    return snippet


def _chunk_id_for(doc: Document, idx: int) -> str:
    source = str(doc.metadata.get("source", "document"))
    page = doc.metadata.get("page_number", 1)
    return str(doc.metadata.get("chunk_id") or f"{source}_p{page}_c{idx}")


def _chunk_page_for(doc: Document) -> int:
    page = doc.metadata.get("page_number", 1)
    return int(page) if isinstance(page, int) else 1


def _build_reference_answer(
    chunks: List[Document],
    indices: List[int],
    header: str = "",
) -> str:
    """Assemble a concise, deterministic reference answer from ground-truth chunks."""
    parts: List[str] = []
    if header:
        parts.append(header)
    for idx in indices[:3]:
        doc = chunks[idx]
        source = str(doc.metadata.get("source", "document"))
        page = _chunk_page_for(doc)
        excerpt = _first_sentences(doc.page_content, max_sentences=2, max_chars=240)
        if excerpt:
            parts.append(f"[{source} p.{page}] {excerpt}")
    return " ".join(parts).strip()


def _clean_topic_phrase(text: str, top_tokens: List[str]) -> str:
    """Build a lowercase multi-word topic phrase free of acronyms or numbers for Vector routing."""
    plain_words: List[str] = []
    seen: Set[str] = set()
    # Prefer lowercase plain words from the first sentence so phrase reads naturally
    lead = _first_sentences(text, max_sentences=1, max_chars=180)
    for word in re.findall(r"\b[a-z]{4,}\b", lead):
        if word not in _STOPWORDS and word not in seen:
            plain_words.append(word)
            seen.add(word)
        if len(plain_words) >= 3:
            break

    if len(plain_words) < 2:
        for tok in top_tokens:
            if re.fullmatch(r"[a-z]{4,}", tok) and tok not in seen:
                plain_words.append(tok)
                seen.add(tok)
            if len(plain_words) >= 3:
                break

    return " ".join(plain_words[:3]) if plain_words else "the main mechanism"


def generate_deterministic_ground_truth_dataset(
    chunks: List[Document],
    structure_index: Optional[Dict[str, Any]] = None,
    max_per_category: int = 3,
) -> List[Dict[str, Any]]:
    """Generate deterministic benchmark cases and reference ground truth from indexed chunks.

    Constructs balanced evaluation items across all four retrieval strategies
    (pageindex, bm25, vector, hybrid) using structural metadata and IDF salience
    without calling an LLM.
    """
    if not chunks or max_per_category <= 0:
        return []

    if structure_index is None:
        parsed_rep = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page_number": _chunk_page_for(doc),
                "text": doc.page_content,
            }
            for doc in chunks
        ]
        structure_index = extract_document_structure(parsed_rep, chunks)

    num_chunks = len(chunks)
    chunk_ids = [_chunk_id_for(doc, i) for i, doc in enumerate(chunks)]
    chunk_pages = [_chunk_page_for(doc) for doc in chunks]
    chunk_sources = [str(doc.metadata.get("source", "document")) for doc in chunks]

    # Compute deterministic corpus term frequencies & IDF weights
    chunk_tf: List[Counter[str]] = []
    df: Counter[str] = Counter()
    for doc in chunks:
        toks = _extract_salient_tokens(doc.page_content)
        counts = Counter(toks)
        chunk_tf.append(counts)
        for tok in counts:
            df[tok] += 1

    idf: Dict[str, float] = {
        tok: math.log((num_chunks + 1) / (freq + 1)) + 1.0
        for tok, freq in df.items()
    }

    chunk_top_terms: List[List[str]] = []
    for counts in chunk_tf:
        ranked = sorted(
            counts.keys(),
            key=lambda t: (-idf.get(t, 0.0), -counts[t], t),
        )
        chunk_top_terms.append(ranked[:8])

    def collect_metadata(indices: List[int], max_terms: int = 8) -> Tuple[List[str], List[int], List[str], List[str]]:
        exp_ids = [chunk_ids[i] for i in indices]
        exp_pages = sorted({chunk_pages[i] for i in indices})
        exp_sources = sorted({chunk_sources[i] for i in indices})
        term_scores: Dict[str, float] = {}
        for i in indices:
            for tok, cnt in chunk_tf[i].items():
                term_scores[tok] = term_scores.get(tok, 0.0) + idf.get(tok, 0.0) * cnt
        exp_terms = [
            t for t, _ in sorted(term_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_terms]
        ]
        return exp_ids, exp_pages, exp_sources, exp_terms

    dataset: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. PageIndex cases (sections ranked by structural centrality, then pages)
    # ------------------------------------------------------------------
    section_candidates: List[Tuple[int, int, str, Dict[str, Any]]] = []
    for source_name, source_data in structure_index.get("sources", {}).items():
        for sec in source_data.get("sections", []):
            sec_indices = [i for i in sec.get("chunk_indices", []) if 0 <= i < num_chunks]
            if not sec_indices:
                continue
            distinct_terms: Set[str] = set()
            for idx in sec_indices:
                distinct_terms.update(chunk_top_terms[idx])
            centrality = len(sec_indices) * 2 + len(distinct_terms)
            section_candidates.append((centrality, sec.get("page_number", 1), source_name, sec))

    section_candidates.sort(key=lambda item: (-item[0], item[1], item[3].get("title", "")))

    pageindex_cases: List[Dict[str, Any]] = []
    used_pi_signatures: Set[str] = set()

    for _, _, source_name, sec in section_candidates:
        if len(pageindex_cases) >= max_per_category:
            break
        all_sec_indices = [i for i in sec.get("chunk_indices", []) if 0 <= i < num_chunks]
        excerpt_indices = all_sec_indices[:4]
        title = sec.get("title", "")
        sec_num = sec.get("section_number")
        page_num = sec.get("page_number", 1)

        if sec_num:
            question = f"What is covered in section {sec_num}?"
        else:
            clean_title = _strip_heading_prefix(title)
            if len(clean_title.split()) >= 2 or clean_title.lower() in STANDARD_HEADINGS:
                question = f"What is covered in {clean_title}?"
            else:
                question = f"What is discussed in the {clean_title} section on page {page_num}?"

        sig = question.lower()
        if sig in used_pi_signatures:
            continue
        used_pi_signatures.add(sig)

        exp_ids, exp_pages, exp_sources, exp_terms = collect_metadata(all_sec_indices)
        ref_ans = _build_reference_answer(chunks, excerpt_indices, header=f"Section '{title}':")
        pageindex_cases.append({
            "case_id": f"pageindex_{len(pageindex_cases) + 1}",
            "category": "pageindex",
            "expected_strategy": "pageindex",
            "question": question,
            "ground_truth": ref_ans,
            "reference_answer": ref_ans,
            "expected_chunk_ids": exp_ids,
            "expected_pages": exp_pages,
            "expected_sources": exp_sources,
            "expected_terms": exp_terms,
        })

    # Fallback/supplement with explicit page-level structural cases
    if len(pageindex_cases) < max_per_category:
        pages_map: Dict[int, List[int]] = {}
        for idx, page in enumerate(chunk_pages):
            pages_map.setdefault(page, []).append(idx)
        for page_num in sorted(pages_map.keys()):
            if len(pageindex_cases) >= max_per_category:
                break
            question = f"What is discussed on page {page_num}?"
            if question.lower() in used_pi_signatures:
                continue
            used_pi_signatures.add(question.lower())
            p_indices = pages_map[page_num][:4]
            exp_ids, exp_pages, exp_sources, exp_terms = collect_metadata(p_indices)
            ref_ans = _build_reference_answer(chunks, p_indices, header=f"Page {page_num}:")
            pageindex_cases.append({
                "case_id": f"pageindex_{len(pageindex_cases) + 1}",
                "category": "pageindex",
                "expected_strategy": "pageindex",
                "question": question,
                "ground_truth": ref_ans,
                "reference_answer": ref_ans,
                "expected_chunk_ids": exp_ids,
                "expected_pages": exp_pages,
                "expected_sources": exp_sources,
                "expected_terms": exp_terms,
            })

    dataset.extend(pageindex_cases)

    # ------------------------------------------------------------------
    # 2. BM25 cases (rare technical IDs, acronyms, and high-IDF exact terms)
    # ------------------------------------------------------------------
    term_candidates: List[Tuple[int, float, int, str, int]] = []
    seen_candidates: Set[str] = set()

    for idx, doc in enumerate(chunks):
        text = doc.page_content
        for ident in _TECH_ID_RE.findall(text):
            if re.match(r"^\d+(?:st|nd|rd|th)$", ident, re.IGNORECASE):
                continue
            key = ident.lower()
            if key not in seen_candidates:
                seen_candidates.add(key)
                term_candidates.append((3, idf.get(key, 1.5), idx, ident, 1))

        for acro in _ACRONYM_RE.findall(text):
            if acro in _GENERIC_ACRONYMS:
                continue
            key = acro.lower()
            if key not in seen_candidates:
                seen_candidates.add(key)
                term_candidates.append((2, idf.get(key, 1.2), idx, acro, 1))

        for tok in chunk_top_terms[idx]:
            if len(tok) >= 5 and tok not in seen_candidates and df[tok] <= max(2, num_chunks // 2):
                seen_candidates.add(tok)
                term_candidates.append((1, idf.get(tok, 1.0), idx, tok, 0))

    term_candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3].lower()))

    bm25_cases: List[Dict[str, Any]] = []
    used_bm25_chunks: Set[int] = set()

    for pass_num in (0, 1):
        for priority, _, anchor_idx, raw_term, is_quoted_style in term_candidates:
            if len(bm25_cases) >= max_per_category:
                break
            if pass_num == 0 and anchor_idx in used_bm25_chunks and len(term_candidates) > max_per_category:
                continue

            pattern = rf"(?<![A-Za-z0-9_]){re.escape(raw_term)}(?![A-Za-z0-9_])"
            matching_indices = [
                i for i, doc in enumerate(chunks)
                if re.search(pattern, doc.page_content, re.IGNORECASE)
            ]
            if not matching_indices:
                continue

            if is_quoted_style:
                question = f'Find exact "{raw_term}" and its details'
                query_terms = [raw_term.lower()]
            else:
                companion = next(
                    (t for t in chunk_top_terms[anchor_idx] if t != raw_term.lower() and len(t) >= 4),
                    "",
                )
                question = f"keyword: {raw_term} {companion}".strip()
                query_terms = [raw_term.lower()] + ([companion] if companion else [])

            if any(c["question"].lower() == question.lower() for c in bm25_cases):
                continue

            used_bm25_chunks.add(anchor_idx)
            excerpt_indices = matching_indices[:4]
            exp_ids, exp_pages, exp_sources, exp_terms = collect_metadata(matching_indices)
            for qt in query_terms:
                if qt not in exp_terms:
                    exp_terms.insert(0, qt)
            exp_terms = exp_terms[:8]

            ref_ans = _build_reference_answer(chunks, excerpt_indices, header=f"Exact match '{raw_term}':")
            bm25_cases.append({
                "case_id": f"bm25_{len(bm25_cases) + 1}",
                "category": "bm25",
                "expected_strategy": "bm25",
                "question": question,
                "ground_truth": ref_ans,
                "reference_answer": ref_ans,
                "expected_chunk_ids": exp_ids,
                "expected_pages": exp_pages,
                "expected_sources": exp_sources,
                "expected_terms": exp_terms,
            })

    dataset.extend(bm25_cases)

    # ------------------------------------------------------------------
    # 3. Vector cases (conceptual / explanatory chunks)
    # ------------------------------------------------------------------
    vector_candidates: List[Tuple[float, int]] = []
    for idx, doc in enumerate(chunks):
        low = doc.page_content.lower()
        concept_bonus = sum(1 for cue in _CONCEPTUAL_VERBS if cue in low)
        density = sum(idf.get(t, 0.0) for t in chunk_top_terms[idx])
        if len(chunk_top_terms[idx]) >= 2:
            vector_candidates.append((concept_bonus * 2.0 + density, idx))

    vector_candidates.sort(key=lambda item: (-item[0], item[1]))

    vector_cases: List[Dict[str, Any]] = []
    used_vec_topics: Set[str] = set()

    for _, anchor_idx in vector_candidates:
        if len(vector_cases) >= max_per_category:
            break
        topic_phrase = _clean_topic_phrase(chunks[anchor_idx].page_content, chunk_top_terms[anchor_idx])
        if topic_phrase in used_vec_topics:
            continue
        used_vec_topics.add(topic_phrase)

        if len(vector_cases) % 2 == 0:
            question = f"Explain how {topic_phrase} works"
        else:
            question = f"Summarize the main concept of {topic_phrase}"

        anchor_terms = set(chunk_top_terms[anchor_idx])
        related_indices = [anchor_idx]
        for other_idx in range(num_chunks):
            if other_idx == anchor_idx:
                continue
            other_terms = set(chunk_top_terms[other_idx])
            if anchor_terms and len(anchor_terms & other_terms) / len(anchor_terms) >= 0.30:
                related_indices.append(other_idx)
            if len(related_indices) >= 3:
                break

        exp_ids, exp_pages, exp_sources, exp_terms = collect_metadata(related_indices)
        ref_ans = _build_reference_answer(chunks, related_indices)
        vector_cases.append({
            "case_id": f"vector_{len(vector_cases) + 1}",
            "category": "vector",
            "expected_strategy": "vector",
            "question": question,
            "ground_truth": ref_ans,
            "reference_answer": ref_ans,
            "expected_chunk_ids": exp_ids,
            "expected_pages": exp_pages,
            "expected_sources": exp_sources,
            "expected_terms": exp_terms,
        })

    dataset.extend(vector_cases)

    # ------------------------------------------------------------------
    # 4. Hybrid cases (multi-faceted comparative / compound across chunks)
    # ------------------------------------------------------------------
    hybrid_cases: List[Dict[str, Any]] = []
    ranked_indices = [idx for _, idx in vector_candidates] or list(range(num_chunks))

    if len(ranked_indices) >= 2:
        pair_count = min(max_per_category, len(ranked_indices) // 2 if len(ranked_indices) >= 4 else max_per_category)
        for step in range(pair_count):
            idx_a = ranked_indices[step % len(ranked_indices)]
            idx_b = ranked_indices[(step + max(1, len(ranked_indices) // 2)) % len(ranked_indices)]
            if idx_a == idx_b:
                idx_b = (idx_a + 1) % num_chunks

            topic_a = _clean_topic_phrase(chunks[idx_a].page_content, chunk_top_terms[idx_a])
            topic_b = _clean_topic_phrase(chunks[idx_b].page_content, chunk_top_terms[idx_b])
            key_term = next(
                (
                    t for t in chunk_top_terms[idx_b]
                    if re.fullmatch(r"[a-z]{4,}", t) and t not in topic_a and t not in topic_b
                ),
                "performance",
            )

            if topic_a != topic_b and step % 2 == 0:
                question = f"Compare {topic_a} vs {topic_b} in terms of {key_term}"
            else:
                question = f"How does {topic_a} work and what details are given for {key_term}?"

            if any(c["question"].lower() == question.lower() for c in hybrid_cases):
                continue

            pair_indices = [idx_a] if idx_a == idx_b else [idx_a, idx_b]
            exp_ids, exp_pages, exp_sources, exp_terms = collect_metadata(pair_indices)
            ref_ans = _build_reference_answer(chunks, pair_indices)
            hybrid_cases.append({
                "case_id": f"hybrid_{len(hybrid_cases) + 1}",
                "category": "hybrid",
                "expected_strategy": "hybrid",
                "question": question,
                "ground_truth": ref_ans,
                "reference_answer": ref_ans,
                "expected_chunk_ids": exp_ids,
                "expected_pages": exp_pages,
                "expected_sources": exp_sources,
                "expected_terms": exp_terms,
            })

    dataset.extend(hybrid_cases)
    return dataset
