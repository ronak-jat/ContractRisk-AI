"""Evidence extraction, verification, and page mapping service"""
import re
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass


@dataclass
class EvidenceVerificationResult:
    """Result of verifying an evidence snippet against document text"""
    verified: bool
    match_type: str  # "exact", "normalized", "unverified"
    evidence_text: Optional[str]
    char_start: Optional[int]
    char_end: Optional[int]
    page_number: Optional[int]
    confidence: float
    review_required: bool
    review_reason: Optional[str]
    metadata: Dict[str, Any]


class EvidenceVerifier:
    """
    Verifies that contract risk findings are strictly backed by real evidence
    in the original document text, calculates character offsets, and maps
    evidence passages to accurate PDF pages.
    """

    PAGE_MARKER_PATTERN = re.compile(r"(?:^|\n)--- Page (\d+) ---\n?", re.MULTILINE)

    @classmethod
    def get_page_boundaries(cls, text: str) -> List[Dict[str, int]]:
        """
        Extract page boundaries from text containing '--- Page X ---' markers.

        Returns list of dicts with:
        - page: int
        - content_start: int (first char of page content)
        - content_end: int (last char of page content)
        """
        if not text:
            return []

        markers = list(cls.PAGE_MARKER_PATTERN.finditer(text))
        if not markers:
            return []

        pages = []
        for i, match in enumerate(markers):
            page_num = int(match.group(1))
            content_start = match.end()
            if i + 1 < len(markers):
                content_end = markers[i + 1].start()
            else:
                content_end = len(text)

            pages.append({
                "page": page_num,
                "marker_start": match.start(),
                "marker_end": match.end(),
                "content_start": content_start,
                "content_end": content_end,
            })
        return pages

    @classmethod
    def determine_page_number(
        cls,
        char_start: Optional[int],
        char_end: Optional[int],
        page_boundaries: List[Dict[str, int]]
    ) -> Tuple[Optional[int], Dict[str, Any]]:
        """
        Determine which PDF page contains the evidence span.

        Handles:
        - Evidence contained on a single page
        - Evidence straddling a page boundary
        - Missing or invalid character offsets
        """
        if char_start is None or not page_boundaries:
            return None, {}

        target_start = char_start
        target_end = char_end if char_end is not None else char_start

        start_page = None
        end_page = None

        for p in page_boundaries:
            if p["marker_start"] <= target_start < p["content_end"]:
                start_page = p["page"]
            if p["marker_start"] <= target_end <= p["content_end"]:
                end_page = p["page"]

        meta: Dict[str, Any] = {}

        if start_page is not None and end_page is not None:
            if start_page == end_page:
                return start_page, meta
            else:
                # Evidence spans across a page boundary
                meta["cross_page"] = True
                meta["page_span"] = [start_page, end_page]
                return start_page, meta
        elif start_page is not None:
            return start_page, meta
        elif end_page is not None:
            return end_page, meta

        # Fallback: if offset is before first marker
        if target_start < page_boundaries[0]["marker_start"]:
            return page_boundaries[0]["page"], {"estimated_pre_marker": True}

        return None, {"unmapped_offset": True}

    @classmethod
    def normalize_for_matching(cls, text: str) -> str:
        """
        Safely normalize text for fallback matching:
        - Replaces smart quotes and dashes
        - Collapses whitespace
        - Strips punctuation extremes
        """
        if not text:
            return ""
        s = text
        s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        s = s.replace("—", "-").replace("–", "-")
        s = s.replace("\u00a0", " ")
        s = re.sub(r"\s+", " ", s)
        return s.strip()

    @classmethod
    def find_normalized_span(cls, original_text: str, query: str) -> Optional[Tuple[int, int]]:
        """
        Find exact start and end in original_text for a query that may have
        minor whitespace, line-break, or quotation variations.
        """
        if not query or not original_text:
            return None

        # Clean query words
        norm_query = cls.normalize_for_matching(query)
        words = norm_query.split()
        if not words:
            return None

        # Build regex allowing flexible whitespace and smart quote variations
        word_patterns = []
        for w in words:
            escaped = re.escape(w)
            escaped = escaped.replace(r'\"', r'["“”]')
            escaped = escaped.replace(r"\'", r"['‘’]")
            escaped = escaped.replace(r"\-", r"[-—–]")
            word_patterns.append(escaped)

        # Allow flexible whitespace between words, including linebreaks and page markers
        pattern_str = r"\s*(?:--- Page \d+ ---\s*)?".join(word_patterns)
        try:
            pattern = re.compile(pattern_str, re.IGNORECASE)
            match = pattern.search(original_text)
            if match:
                return match.start(), match.end()
        except re.error:
            pass

        # If full sentence regex didn't match (e.g. LLM truncated words),
        # try matching prefix and suffix
        if len(words) >= 6:
            prefix_pattern = r"\s+".join(re.escape(w) for w in words[:4])
            suffix_pattern = r"\s+".join(re.escape(w) for w in words[-4:])
            try:
                p_match = re.search(prefix_pattern, original_text, re.IGNORECASE)
                s_match = re.search(suffix_pattern, original_text, re.IGNORECASE)
                if p_match and s_match and p_match.start() < s_match.end() and (s_match.end() - p_match.start() < len(query) * 2):
                    return p_match.start(), s_match.end()
            except re.error:
                pass

        return None

    @classmethod
    def calculate_confidence(
        cls,
        verified: bool,
        match_type: str,
        finding_type: str,
        evidence_text: Optional[str],
        is_negative_inference: bool = False
    ) -> float:
        """
        Calculate an explainable confidence score between 0.0 and 1.0.

        Methodology:
        - Exact match in contract text: base 0.95
        - Normalized match in contract text: base 0.85
        - Unverified / missing evidence: base 0.30
        - Negative inference (absence of a clause): capped at 0.60 because
          absence requires holistic legal review.
        - Evidence length bonus: substantial evidence (+0.05).
        """
        if is_negative_inference:
            return 0.60

        if not verified or match_type == "unverified":
            return 0.30

        base = 0.95 if match_type == "exact" else 0.85

        ev_len = len(evidence_text.strip()) if evidence_text else 0
        if ev_len >= 35:
            base = min(1.0, base + 0.05)
        elif ev_len < 15:
            base = max(0.50, base - 0.10)

        return round(base, 2)

    @classmethod
    def verify_finding(
        cls,
        original_text: str,
        finding: Dict[str, Any],
        page_boundaries: Optional[List[Dict[str, int]]] = None
    ) -> EvidenceVerificationResult:
        """
        Verify an individual finding against document text.
        """
        if page_boundaries is None:
            page_boundaries = cls.get_page_boundaries(original_text)

        raw_evidence = finding.get("evidence_text")
        finding_type = finding.get("finding_type", "unknown")

        # Detect negative inference findings (e.g. "no liability cap found")
        is_negative = False
        if not raw_evidence or "no liability" in str(raw_evidence).lower() or "not found" in str(raw_evidence).lower() or "no limitation" in str(raw_evidence).lower():
            is_negative = True

        # Check if raw_evidence is missing or a placeholder
        if not raw_evidence or raw_evidence.strip().lower() in ["none", "n/a", "no evidence text identified", "no liability limitation clause identified"]:
            confidence = cls.calculate_confidence(False, "unverified", finding_type, None, is_negative_inference=is_negative)
            return EvidenceVerificationResult(
                verified=False,
                match_type="unverified",
                evidence_text=raw_evidence if raw_evidence else None,
                char_start=None,
                char_end=None,
                page_number=None,
                confidence=confidence,
                review_required=True,
                review_reason="Implicit risk inferred from clause absence; no direct text citation exists.",
                metadata={"negative_inference": is_negative}
            )

        evidence_str = raw_evidence.strip()

        # Step 1: Attempt exact match
        exact_idx = original_text.find(evidence_str)
        if exact_idx != -1:
            char_start = exact_idx
            char_end = exact_idx + len(evidence_str)
            verified_evidence = original_text[char_start:char_end]
            page_num, page_meta = cls.determine_page_number(char_start, char_end, page_boundaries)
            confidence = cls.calculate_confidence(True, "exact", finding_type, verified_evidence)

            return EvidenceVerificationResult(
                verified=True,
                match_type="exact",
                evidence_text=verified_evidence,
                char_start=char_start,
                char_end=char_end,
                page_number=page_num,
                confidence=confidence,
                review_required=False,
                review_reason=None,
                metadata={**page_meta, "match_method": "exact_substring"}
            )

        # Step 2: Attempt normalized match
        span = cls.find_normalized_span(original_text, evidence_str)
        if span:
            char_start, char_end = span
            verified_evidence = original_text[char_start:char_end]
            page_num, page_meta = cls.determine_page_number(char_start, char_end, page_boundaries)
            confidence = cls.calculate_confidence(True, "normalized", finding_type, verified_evidence)

            return EvidenceVerificationResult(
                verified=True,
                match_type="normalized",
                evidence_text=verified_evidence,
                char_start=char_start,
                char_end=char_end,
                page_number=page_num,
                confidence=confidence,
                review_required=False,
                review_reason="Verified with whitespace/quote normalization.",
                metadata={**page_meta, "match_method": "normalized_regex", "raw_evidence": evidence_str}
            )

        # Step 3: Unverified match (quotation not in document)
        confidence = cls.calculate_confidence(False, "unverified", finding_type, evidence_str)
        return EvidenceVerificationResult(
            verified=False,
            match_type="unverified",
            evidence_text=evidence_str,
            char_start=None,
            char_end=None,
            page_number=None,
            confidence=confidence,
            review_required=True,
            review_reason="Evidence quotation could not be verified in the contract text.",
            metadata={"match_failed": True, "raw_evidence": evidence_str}
        )
