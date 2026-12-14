"""Structure-aware PageIndex Retriever.

Navigates documents hierarchically using document outlines, section titles,
and page boundaries. Distinguishable from BM25 and vector search by operating
on structural units (chapters, sections, pages) and mapping questions to specific
document regions before chunk extraction.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from langchain_core.documents import Document

from ingestion.structure_extractor import extract_document_structure


_ORDINAL_WORDS: Dict[str, str] = {
    "first": "1",
    "second": "2",
    "third": "3",
    "fourth": "4",
    "fifth": "5",
    "sixth": "6",
    "seventh": "7",
    "eighth": "8",
    "ninth": "9",
    "tenth": "10",
}

_STOPWORDS: Set[str] = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "and", "or", "but",
    "what", "which", "who", "this", "that", "these", "those", "how", "why",
    "when", "where", "tell", "me", "about", "show", "give", "explain", "describe",
    "summarize", "summary", "added", "discussed", "mentioned", "please", "can", "you",
    "section", "chapter", "part", "page", "subsection", "appendix",
}

_ROMAN_NUMERALS = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}


def _strip_section_prefix(title: str) -> str:
    """Remove leading section/chapter numbering from a heading title."""
    cleaned = re.sub(
        r"^(?:section|chapter|part|appendix)\s+(?:[0-9]+(?:\.[0-9]+)*|[IVX]+|[A-Z])[:.\-\s]*",
        "",
        title.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.:]?\s+", "", cleaned)
    cleaned = re.sub(r"^[A-Z][.:]\s+", "", cleaned)
    return cleaned.strip() or title.strip()


def _content_words(text: str) -> Set[str]:
    """Extract lowercase content words excluding common stopwords."""
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    filtered = {w for w in words if w not in _STOPWORDS and len(w) >= 2}
    return filtered


class PageIndexRetriever:
    """Retrieve documents using hierarchical, structure-aware PageIndex navigation."""

    def __init__(
        self,
        documents: List[Document],
        structure_index: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the PageIndex retriever with document chunks and optional structure.

        Args:
            documents: List of LangChain Document chunks.
            structure_index: Pre-extracted structural index. If omitted, constructed from chunks.
        """
        self.documents: List[Document] = documents

        if structure_index is not None:
            self.structure_index: Dict[str, Any] = structure_index
        else:
            parsed_representation = [
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page_number": doc.metadata.get("page_number", 1),
                    "text": doc.page_content,
                }
                for doc in documents
            ]
            self.structure_index = extract_document_structure(parsed_representation, documents)

    def _max_page_number(self) -> int:
        """Return the highest page number known in the corpus."""
        max_page = 0
        for doc in self.documents:
            p = doc.metadata.get("page_number", 0)
            if isinstance(p, int) and p > max_page:
                max_page = p
        for source_data in self.structure_index.get("sources", {}).values():
            for p in source_data.get("pages", {}):
                if isinstance(p, int) and p > max_page:
                    max_page = p
        return max_page

    def _extract_page_references(self, query: str) -> Set[int]:
        """Extract explicit page numbers, ranges, and ordinals from query."""
        pages: Set[int] = set()

        # Page ranges: "pages 2-4", "pages 2 to 4", "pp. 2-4"
        for start_s, end_s in re.findall(
            r"\b(?:pages?|pp\.?)\s*(\d+)\s*(?:-|to|through|–|—)\s*(\d+)\b",
            query,
            re.IGNORECASE,
        ):
            start, end = int(start_s), int(end_s)
            if 1 <= start <= end and (end - start) <= 50:
                pages.update(range(start, end + 1))

        # Standard explicit page refs: "page 3", "pg 4", "p. 4"
        for m in re.findall(r"\b(?:page|pg|p\.?)\s*(\d+)\b", query, re.IGNORECASE):
            pages.add(int(m))

        # Reversed / numeric ordinal: "3 page", "2nd page"
        for m in re.findall(r"\b(\d+)(?:st|nd|rd|th)?\s+page\b", query, re.IGNORECASE):
            pages.add(int(m))

        # Word ordinals: "first page", "opening page", "cover page"
        for word in re.findall(
            r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|opening|cover)\s+page\b",
            query,
            re.IGNORECASE,
        ):
            low = word.lower()
            if low in ("opening", "cover"):
                pages.add(1)
            elif low in _ORDINAL_WORDS:
                pages.add(int(_ORDINAL_WORDS[low]))

        # Last / final page
        if re.search(r"\b(?:last|final)\s+page\b", query, re.IGNORECASE):
            max_page = self._max_page_number()
            if max_page > 0:
                pages.add(max_page)

        return pages

    def _extract_section_references(self, query: str) -> Set[str]:
        """Extract section/chapter/part identifiers in forward, reversed, or ordinal order."""
        refs: Set[str] = set()

        # Forward numeric: "section 3", "sec. 3.1", "subsection 2.2", "chapter 4"
        for m in re.findall(
            r"\b(?:section|sec\.?|subsection|chapter|ch\.?|part|appendix)\s*([0-9]+(?:\.[0-9]+)*)\b",
            query,
            re.IGNORECASE,
        ):
            refs.add(m.upper())

        # Forward Roman numerals / single uppercase letter: "part IV", "Appendix A", "section II"
        for m in re.findall(
            r"\b(?:section|sec\.?|chapter|ch\.?|part|appendix)\s+([IVX]+|[A-Z])\b",
            query,
        ):
            refs.add(m.upper())
        for m in re.findall(
            r"\b(?:section|sec\.?|chapter|ch\.?|part|appendix)\s+(i|ii|iii|iv|v|vi|vii|viii|ix|x)\b",
            query,
            re.IGNORECASE,
        ):
            refs.add(m.upper())

        # Reversed numeric / ordinal: "3 section", "3.1 section", "3rd section"
        for m in re.findall(
            r"\b(\d+(?:\.\d+)*)(?:st|nd|rd|th)?\s+(?:section|subsection|chapter|part)\b",
            query,
            re.IGNORECASE,
        ):
            refs.add(m.upper())

        # Word ordinals: "third section", "second chapter", "last section"
        for word in re.findall(
            r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|final)\s+(?:section|subsection|chapter|part)\b",
            query,
            re.IGNORECASE,
        ):
            low = word.lower()
            if low in ("last", "final"):
                refs.add("__LAST__")
            elif low in _ORDINAL_WORDS:
                refs.add(_ORDINAL_WORDS[low])

        return refs

    def _extract_figure_table_references(self, query: str) -> List[Tuple[str, str]]:
        """Extract references like 'Table 2', 'Figure 3', 'Fig. 1', 'Equation 4'."""
        refs: List[Tuple[str, str]] = []
        for kind, num in re.findall(
            r"\b(table|figure|fig\.?|chart|diagram|algorithm|equation|eq\.?)\s*(\d+(?:\.\d+)*)\b",
            query,
            re.IGNORECASE,
        ):
            low = kind.lower().rstrip(".")
            if low == "fig":
                low = "figure"
            elif low == "eq":
                low = "equation"
            refs.append((low, num))
        return refs

    def _is_outline_query(self, query: str) -> bool:
        """Detect queries asking for the document outline, table of contents, or section list."""
        return bool(
            re.search(
                r"\b(?:table of contents|toc|outline|document structure|list of sections|all sections|headings|chapters)\b",
                query,
                re.IGNORECASE,
            )
        )

    def _match_sections(self, query: str) -> List[Dict[str, Any]]:
        """Find sections matching explicit section numbers or heading titles."""
        query_lower = query.lower()
        query_words = _content_words(query_lower) or set(re.findall(r"\w+", query_lower))
        sec_refs = self._extract_section_references(query)
        matched_sections: List[Dict[str, Any]] = []

        sources = self.structure_index.get("sources", {})
        for source_name, source_data in sources.items():
            sections = source_data.get("sections", [])
            for sec_idx, sec in enumerate(sections):
                title = sec.get("title", "")
                title_lower = title.lower()
                clean_title = _strip_section_prefix(title).lower()
                title_words = _content_words(clean_title) or set(re.findall(r"\w+", title_lower))

                # 1. Explicit section identifier match ("3", "3.1", "IV", "A", "__LAST__")
                num_score = 0.0
                sec_num = sec.get("section_number")
                if "__LAST__" in sec_refs and sec_idx == len(sections) - 1:
                    num_score = 0.95
                if sec_num:
                    sec_num_norm = str(sec_num).upper()
                    if sec_num_norm in sec_refs:
                        num_score = 1.0
                    elif any(sec_num_norm.startswith(f"{ref}.") for ref in sec_refs if ref != "__LAST__"):
                        num_score = 0.85

                # 2. Title phrase / token overlap match
                text_score = 0.0
                if title_lower in query_lower or (len(clean_title) >= 4 and clean_title in query_lower):
                    text_score = 1.0
                elif len(query_lower) >= 4 and query_lower in title_lower:
                    text_score = 1.0
                elif title_words:
                    overlap = len(query_words & title_words)
                    text_score = overlap / len(title_words)

                best_score = max(num_score, text_score)
                if num_score > 0.0 or text_score > 0.2:
                    matched_sections.append({
                        "source": source_name,
                        "section": sec,
                        "score": best_score,
                        "text_score": text_score,
                        "title_word_count": len(title_words),
                        "overlap_count": len(query_words & title_words),
                    })

        matched_sections.sort(key=lambda s: s["score"], reverse=True)
        return matched_sections

    def match_document_heading(self, query: str) -> Optional[Tuple[str, int, float]]:
        """Return (section_title, page_number, score) if query strongly targets a multi-word heading."""
        matched = self._match_sections(query)
        query_lower = query.lower()
        for item in matched:
            sec = item["section"]
            clean_title = _strip_section_prefix(sec.get("title", "")).lower()
            text_score = item["text_score"]
            word_count = item["title_word_count"]
            overlap_count = item["overlap_count"]

            # Require a multi-word heading match to avoid hijacking single-word concept queries
            if word_count >= 2 and (
                (len(clean_title) >= 4 and clean_title in query_lower)
                or (overlap_count >= 2 and text_score >= 0.70)
            ):
                return sec.get("title", ""), sec.get("page_number", 1), round(text_score, 3)
        return None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks grounded in document structure and page hierarchy.

        Args:
            query: The user's query.
            top_k: Number of chunks to return.

        Returns:
            A list of result dicts conforming to the shared retrieval interface:
                - document: LangChain Document object
                - score: float in [0, 1]
                - rank: 1-based rank integer
                - retriever: literal "pageindex"
        """
        if not self.documents:
            return []

        page_refs = self._extract_page_references(query)
        sec_refs = self._extract_section_references(query)
        matched_sections = self._match_sections(query)
        fig_table_refs = self._extract_figure_table_references(query)
        is_outline = self._is_outline_query(query)
        query_words = _content_words(query) or set(re.findall(r"\w+", query.lower()))

        candidate_scores: Dict[int, float] = {}

        # 1. Structural matching via explicit page references
        if page_refs:
            for idx, doc in enumerate(self.documents):
                doc_page = doc.metadata.get("page_number", 0)
                if doc_page in page_refs:
                    candidate_scores[idx] = candidate_scores.get(idx, 0.0) + 0.90

        # 2. Structural matching via section numbers and headings
        for match in matched_sections:
            sec = match["section"]
            sec_score = match["score"]
            for chunk_idx in sec.get("chunk_indices", []):
                if 0 <= chunk_idx < len(self.documents):
                    candidate_scores[chunk_idx] = candidate_scores.get(chunk_idx, 0.0) + (sec_score * 0.85)

        # 3. Structural matching via Table / Figure / Equation references
        if fig_table_refs:
            for idx, doc in enumerate(self.documents):
                content = doc.page_content
                for kind, num in fig_table_refs:
                    if kind == "figure":
                        pattern = rf"\b(?:fig\.?|figure)\s*{re.escape(num)}\b"
                    elif kind == "equation":
                        pattern = rf"\b(?:eq\.?|equation)\s*\(?{re.escape(num)}\)?\b"
                    else:
                        pattern = rf"\b{re.escape(kind)}\s*{re.escape(num)}\b"
                    if re.search(pattern, content, re.IGNORECASE):
                        candidate_scores[idx] = candidate_scores.get(idx, 0.0) + 0.85

        # 4. Outline / Table of Contents queries: gather lead chunks of sections
        if is_outline:
            for source_data in self.structure_index.get("sources", {}).values():
                for sec in source_data.get("sections", []):
                    for chunk_idx in sec.get("chunk_indices", [])[:1]:
                        if 0 <= chunk_idx < len(self.documents):
                            candidate_scores[chunk_idx] = candidate_scores.get(chunk_idx, 0.0) + 0.80

        # 5. Contextual word overlap for chunks within target pages/sections (or fallback)
        has_structural_target = bool(page_refs or sec_refs or matched_sections or fig_table_refs or is_outline)
        for idx, doc in enumerate(self.documents):
            chunk_words = set(re.findall(r"[a-z0-9]+", doc.page_content.lower()))
            overlap = len(query_words & chunk_words)
            lexical_ratio = (overlap / len(query_words)) if query_words else 0.0

            if idx in candidate_scores:
                candidate_scores[idx] += lexical_ratio * 0.30
            elif not has_structural_target and lexical_ratio > 0.1:
                candidate_scores[idx] = lexical_ratio * 0.60

        is_fallback_result = not candidate_scores
        if is_fallback_result:
            sorted_indices = list(range(min(top_k, len(self.documents))))
        else:
            sorted_indices = sorted(
                candidate_scores.keys(),
                key=lambda i: (-candidate_scores[i], i),
            )[:top_k]

        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(sorted_indices, start=1):
            raw_score = candidate_scores.get(idx, 0.1)
            normalized_score = min(1.0, max(0.05, round(raw_score / 1.5, 4)))

            doc = self.documents[idx]
            results.append({
                "document": doc,
                "score": normalized_score,
                "rank": rank,
                "retriever": "pageindex",
                "is_fallback": is_fallback_result,
            })

        return results
