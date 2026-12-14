"""Structure extractor module for structure-aware PageIndex retrieval.

Extracts hierarchical outlines, section headers, and page-level metadata from
parsed documents. Enables navigation by structural boundaries (headings, sections,
pages) rather than treating text as a flat sequence of chunks.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.documents import Document


# Common patterns for section headings across PDF/DOCX/TXT
HEADING_PATTERNS = [
    re.compile(r"^(?:section|chapter|part)\s+[\dA-ZIVX]+(?:[.:]\d+)*[:.\s-].*", re.IGNORECASE),
    re.compile(r"^\d+(?:\.\d+)*[.:]?\s+[A-Z].*"),             # e.g., "1. Introduction", "3.1 Encoder"
    re.compile(r"^(?:[IVX]+[.:]\s+|[IVX]{2,}\s+)[A-Z].*"),   # Roman numerals: "II. Related Work"
    re.compile(r"^(?:Appendix\s+)?[A-Z][.:]\s+[A-Z].*"),     # Lettered / Appendix: "A. Proofs"
    re.compile(r"^#{1,6}\s+.+"),                             # Markdown headers: "# Heading"
    re.compile(r"^[A-Z][A-Z0-9\s,\-:]{3,60}$"),              # ALL CAPS headings
]

# Standard unnumbered section titles commonly found in papers and reports
STANDARD_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "overview",
    "executive summary",
    "methodology",
    "methods",
    "model architecture",
    "architecture",
    "system architecture",
    "implementation",
    "experiments",
    "experimental setup",
    "evaluation",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "future work",
    "references",
    "bibliography",
    "appendix",
    "acknowledgements",
    "acknowledgments",
    "table of contents",
    "summary",
}


def detect_heading(line: str) -> Optional[str]:
    """Check if a text line appears to be a section or chapter heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return None

    for pattern in HEADING_PATTERNS:
        if pattern.match(stripped):
            # Clean markdown symbols if present
            clean_heading = re.sub(r"^#{1,6}\s+", "", stripped)
            return clean_heading.strip()

    # Check standalone unnumbered standard headings (e.g., "Abstract", "Conclusion")
    if len(stripped) <= 60 and not stripped.endswith("."):
        normalized = re.sub(r"[:\-–—\s]+$", "", stripped).lower()
        if normalized in STANDARD_HEADINGS:
            return re.sub(r"[:\-–—\s]+$", "", stripped).strip()

    return None


def parse_section_meta(title: str) -> Tuple[Optional[str], int]:
    """Extract normalized section identifier and hierarchy level from a heading title.

    Examples:
        "3.1 Encoder and Decoder Stacks" -> ("3.1", 2)
        "Section 3: Evaluation Protocol" -> ("3", 1)
        "II. Related Work" -> ("II", 1)
        "Appendix A: Details" -> ("A", 1)
        "Abstract" -> (None, 1)
    """
    clean = title.strip()

    # Match "Section 3.1 ...", "Chapter 2 ...", "Part IV ..."
    kw_match = re.match(
        r"^(?:section|chapter|part)\s+([0-9]+(?:\.[0-9]+)*|[IVX]+|[A-Z])\b",
        clean,
        re.IGNORECASE,
    )
    if kw_match:
        sec_num = kw_match.group(1)
        level = sec_num.count(".") + 1 if sec_num[0].isdigit() else 1
        return sec_num, level

    # Match "Appendix A ..."
    app_match = re.match(r"^appendix\s+([A-Z0-9]+(?:\.[0-9]+)*)\b", clean, re.IGNORECASE)
    if app_match:
        sec_num = app_match.group(1)
        level = sec_num.count(".") + 1 if sec_num[0].isdigit() else 1
        return sec_num, level

    # Match leading numeric hierarchy: "1. Intro", "3.1.2 Sub"
    num_match = re.match(r"^(\d+(?:\.\d+)*)(?:[.:]|\s)", clean)
    if num_match:
        sec_num = num_match.group(1)
        return sec_num, sec_num.count(".") + 1

    # Match Roman numerals: "II. Related Work"
    roman_match = re.match(r"^([IVX]+)(?:[.:]|\s)", clean)
    if roman_match:
        return roman_match.group(1), 1

    # Match single lettered section: "A. Hyperparameters"
    letter_match = re.match(r"^([A-Z])[.:]\s+", clean)
    if letter_match:
        return letter_match.group(1), 1

    return None, 1


def _attach_chunk_to_section(
    sec: Dict[str, Any],
    chunk_idx: int,
    page_num: int,
    top_sec: Optional[Dict[str, Any]] = None,
) -> None:
    """Attach a chunk index to a section (and its parent top-level section if subsection)."""
    chunk_indices = sec["chunk_indices"]
    if not chunk_indices or chunk_indices[-1] != chunk_idx:
        chunk_indices.append(chunk_idx)
    sec["end_page"] = max(sec.get("end_page", page_num), page_num)

    if top_sec is not None and top_sec is not sec and sec.get("level", 1) > 1:
        top_indices = top_sec["chunk_indices"]
        if not top_indices or top_indices[-1] != chunk_idx:
            top_indices.append(chunk_idx)
        top_sec["end_page"] = max(top_sec.get("end_page", page_num), page_num)


def extract_document_structure(
    parsed_docs: List[Dict[str, Any]],
    chunks: Optional[List[Document]] = None,
) -> Dict[str, Any]:
    """Build a structural tree / PageIndex mapping from parsed documents.

    Args:
        parsed_docs: List of parsed document dictionaries (text, source, page_number).
        chunks: Optional list of LangChain Document chunks to map directly to sections.

    Returns:
        A structural index dict with per-source pages, sections, and summary counts.
    """
    structure_by_source: Dict[str, Dict[str, Any]] = {}
    total_sections = 0
    total_pages = 0

    for doc in parsed_docs:
        source = doc.get("source", "unknown")
        page_num = doc.get("page_number", 1)
        text = doc.get("text", "")

        if source not in structure_by_source:
            structure_by_source[source] = {
                "pages": {},
                "sections": [],
            }

        if page_num not in structure_by_source[source]["pages"]:
            total_pages += 1
            structure_by_source[source]["pages"][page_num] = {
                "headings": [],
                "text_preview": text[:200].strip(),
                "chunk_indices": [],
            }

        # Detect any headings within this page's text
        for line in text.splitlines():
            heading = detect_heading(line)
            if heading and heading not in structure_by_source[source]["pages"][page_num]["headings"]:
                sec_num, level = parse_section_meta(heading)
                structure_by_source[source]["pages"][page_num]["headings"].append(heading)
                structure_by_source[source]["sections"].append({
                    "title": heading,
                    "section_number": sec_num,
                    "level": level,
                    "page_number": page_num,
                    "end_page": page_num,
                    "chunk_indices": [],
                })
                total_sections += 1

    # Map chunks sequentially to sections per source so multi-page sections
    # inherit subsequent chunks until the next section heading appears.
    if chunks:
        active_section_by_source: Dict[str, Optional[Dict[str, Any]]] = {}
        active_top_by_source: Dict[str, Optional[Dict[str, Any]]] = {}

        for idx, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            page_num = chunk.metadata.get("page_number", 1)
            chunk_text = chunk.page_content
            chunk_lower = chunk_text.lower()

            if source not in structure_by_source:
                continue

            source_data = structure_by_source[source]
            if page_num in source_data["pages"]:
                source_data["pages"][page_num]["chunk_indices"].append(idx)

            sections = source_data["sections"]
            matched_in_chunk: List[Dict[str, Any]] = []

            # 1. Detect headings directly present in this chunk's lines in document order
            for line in chunk_text.splitlines():
                heading = detect_heading(line)
                if not heading:
                    continue
                matched_sec = next(
                    (
                        s for s in sections
                        if s["title"] == heading and s["page_number"] == page_num
                    ),
                    None,
                )
                if matched_sec is None:
                    matched_sec = next(
                        (s for s in sections if s["title"] == heading),
                        None,
                    )
                if matched_sec is not None and matched_sec not in matched_in_chunk:
                    matched_in_chunk.append(matched_sec)

            # 2. Only if no heading lines were detected, match standalone heading lines
            #    on the same page (never match mid-sentence prose references).
            if not matched_in_chunk:
                for sec in sections:
                    if sec["page_number"] == page_num:
                        escaped_title = re.escape(sec["title"].lower())
                        if re.search(rf"(?:^|\n)\s*(?:#{1,6}\s*)?{escaped_title}\s*(?:\n|$)", chunk_lower):
                            if sec not in matched_in_chunk:
                                matched_in_chunk.append(sec)

            active_top = active_top_by_source.get(source)
            active_sec = active_section_by_source.get(source)

            if matched_in_chunk:
                for sec in matched_in_chunk:
                    if sec.get("level", 1) == 1:
                        active_top = sec
                    _attach_chunk_to_section(sec, idx, page_num, active_top)
                    active_sec = sec
            else:
                if active_sec is None:
                    # Fallback to first section starting on this page if available
                    active_sec = next(
                        (s for s in sections if s["page_number"] == page_num),
                        None,
                    )
                    if active_sec is not None and active_sec.get("level", 1) == 1:
                        active_top = active_sec

                if active_sec is not None:
                    _attach_chunk_to_section(active_sec, idx, page_num, active_top)

            active_section_by_source[source] = active_sec
            active_top_by_source[source] = active_top

    return {
        "sources": structure_by_source,
        "total_sections": total_sections,
        "total_pages": total_pages,
    }
