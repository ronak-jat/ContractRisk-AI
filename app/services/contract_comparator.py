"""Contract Version Comparison Service for ContractRisk AI.

Aligns clauses between an original and revised contract version using multi-factor
structural and semantic matching, classifies changes (added, removed, modified, unchanged, reordered),
preserves precise coordinates and page numbers, and performs deterministic risk diffing
with calibrated severities and legal safeguards.
"""
import re
import difflib
import logging
from typing import List, Dict, Any, Optional, Tuple, Set

from app.models.schemas import (
    ClauseChangeType,
    RiskChangeType,
    ClauseVersionInfo,
    ClauseAlignment,
    RiskDiffItem,
    ComparisonSummary,
    ContractComparisonResponse,
    DocumentInfo
)
from app.services.cross_clause_analyzer import ClauseExtractor
from app.services.audit_service import AuditService
from app.services.rag_service import RAGService
from app.services.evidence_verifier import EvidenceVerifier

logger = logging.getLogger(__name__)


class ContractComparator:
    """
    Performs end-to-end version comparison between two contracts:
    - Extracts structured clauses with precise page numbers and character offsets
    - Aligns clauses across revisions regardless of section renumbering or reordering
    - Classifies changes: added, removed, modified, unchanged, reordered
    - Detects substantive changes in deadlines, liability caps, and indemnity scope
    - Compares deterministic risk findings to identify introduced, removed, and modified risks
    """

    MIN_ALIGNMENT_THRESHOLD = 0.35
    HIGH_SIMILARITY_THRESHOLD = 0.85
    UNCHANGED_THRESHOLD = 0.98

    def __init__(self, audit_service: Optional[AuditService] = None, rag_service: Optional[RAGService] = None):
        self.audit_service = audit_service or AuditService()
        self.rag_service = rag_service or RAGService()

    @staticmethod
    def normalize_text(text: Optional[str]) -> str:
        """Normalize contract text by collapsing whitespace, removing page headers, and lowercasing."""
        if not text:
            return ""
        # Remove page marker artifacts
        cleaned = re.sub(r"(?:^|\n)--- Page \d+ ---\n?", " ", text)
        # Collapse whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
        return cleaned

    @staticmethod
    def normalize_heading(heading: Optional[str]) -> str:
        """Strip section/article number prefixes to compare substantive clause titles."""
        if not heading:
            return ""
        # Strip prefixes like "Section 8.", "Article IV.", "8.1", "Clause 14 - "
        cleaned = re.sub(
            r"^(?:section|article|clause)?\s*(?:\d+(?:\.\d+)*|[a-z]|[ivxlcdm]+)[\.\:\-\s]+",
            "",
            heading.strip(),
            flags=re.IGNORECASE
        ).strip().lower()
        cleaned = re.sub(r"[^\w\s]", "", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def calculate_clause_similarity(
        cls,
        orig_clause: Dict[str, Any],
        rev_clause: Dict[str, Any]
    ) -> Tuple[float, bool]:
        """
        Calculate multi-factor similarity between two clauses.
        Returns: (similarity_score, is_heading_aligned)
        """
        orig_text_norm = cls.normalize_text(orig_clause.get("text", ""))
        rev_text_norm = cls.normalize_text(rev_clause.get("text", ""))

        if not orig_text_norm or not rev_text_norm:
            return 0.0, False

        # 1. Exact normalized text match -> 1.0 immediately
        if orig_text_norm == rev_text_norm:
            return 1.0, True

        # 2. Heading similarity
        orig_h_norm = cls.normalize_heading(orig_clause.get("heading"))
        rev_h_norm = cls.normalize_heading(rev_clause.get("heading"))

        heading_sim = 0.0
        if orig_h_norm and rev_h_norm:
            if orig_h_norm == rev_h_norm:
                heading_sim = 1.0
            else:
                heading_sim = difflib.SequenceMatcher(None, orig_h_norm, rev_h_norm).ratio()
        is_heading_aligned = heading_sim >= 0.70

        # 3. Text sequence ratio (word-level for speed and semantic continuity)
        orig_words = orig_text_norm.split()
        rev_words = rev_text_norm.split()
        
        # Word sequence matcher ratio
        word_sim = difflib.SequenceMatcher(None, orig_words, rev_words).ratio()

        # 4. Content token Jaccard overlap (captures reordered sentences inside clause)
        orig_tokens = set(orig_words)
        rev_tokens = set(rev_words)
        union = orig_tokens | rev_tokens
        jaccard_sim = len(orig_tokens & rev_tokens) / float(len(union)) if union else 0.0

        text_sim = max(word_sim, 0.75 * word_sim + 0.25 * jaccard_sim)

        # 5. Combined similarity
        if is_heading_aligned:
            combined = 0.35 * heading_sim + 0.65 * text_sim
        else:
            combined = 0.15 * heading_sim + 0.85 * text_sim

        return round(min(max(combined, 0.0), 1.0), 4), is_heading_aligned

    @classmethod
    def detect_substantive_changes(
        cls,
        orig_text: str,
        rev_text: str
    ) -> Tuple[str, List[str]]:
        """
        Analyze specific contractual terms that changed (deadlines, numbers, liability amounts).
        Returns: (diff_summary, substantive_changes)
        """
        substantive = []

        # 1. Notice days / deadlines
        orig_days = re.findall(r"(?:[a-zA-Z]+\s*)?\(?(\d+)\)?\s*(?:\([a-zA-Z]+\)\s*)?days?\b", orig_text, re.IGNORECASE)
        rev_days = re.findall(r"(?:[a-zA-Z]+\s*)?\(?(\d+)\)?\s*(?:\([a-zA-Z]+\)\s*)?days?\b", rev_text, re.IGNORECASE)
        if orig_days != rev_days and (orig_days or rev_days):
            substantive.append(
                f"Notice period / timeframe changed: '{', '.join(orig_days) or 'none'} days' -> '{', '.join(rev_days) or 'none'} days'"
            )

        # 2. Hours (e.g. security breach notice)
        orig_hrs = re.findall(r"(?:[a-zA-Z]+\s*)?\(?(\d+)\)?\s*(?:\([a-zA-Z]+\)\s*)?hours?\b", orig_text, re.IGNORECASE)
        rev_hrs = re.findall(r"(?:[a-zA-Z]+\s*)?\(?(\d+)\)?\s*(?:\([a-zA-Z]+\)\s*)?hours?\b", rev_text, re.IGNORECASE)
        if orig_hrs != rev_hrs and (orig_hrs or rev_hrs):
            substantive.append(
                f"Notification hours changed: '{', '.join(orig_hrs) or 'none'} hrs' -> '{', '.join(rev_hrs) or 'none'} hrs'"
            )

        # 3. Monetary amounts and liability caps
        orig_money = re.findall(r"\$\s*[\d,]+(?:\.\d+)?|\b\d+[\d,]*\s*(?:dollars|usd|eur|gbp)\b", orig_text, re.IGNORECASE)
        rev_money = re.findall(r"\$\s*[\d,]+(?:\.\d+)?|\b\d+[\d,]*\s*(?:dollars|usd|eur|gbp)\b", rev_text, re.IGNORECASE)
        if orig_money != rev_money and (orig_money or rev_money):
            substantive.append(
                f"Financial amount or liability cap changed: '{', '.join(orig_money) or 'unspecified'}' -> '{', '.join(rev_money) or 'unspecified'}'"
            )

        # 4. Liability cap exclusion / uncapped indemnity
        orig_uncapped = bool(re.search(r"(?:not\s+(?:be\s+)?subject\s+to\s+(?:any\s+)?liability\s+cap|unlimited|without\s+limit)", orig_text, re.IGNORECASE))
        rev_uncapped = bool(re.search(r"(?:not\s+(?:be\s+)?subject\s+to\s+(?:any\s+)?liability\s+cap|unlimited|without\s+limit)", rev_text, re.IGNORECASE))
        if orig_uncapped != rev_uncapped:
            substantive.append(
                f"Liability cap carveout modified: Original {'uncapped' if orig_uncapped else 'capped'} -> Revised {'uncapped' if rev_uncapped else 'capped'}"
            )

        # 5. Governing law / forum
        orig_gov = re.search(r"(?:laws\s+of|courts\s+of|arbitration\s+in)\s+([a-zA-Z\s]{3,30}?)(?:\.|;|,|\n|$)", orig_text, re.IGNORECASE)
        rev_gov = re.search(r"(?:laws\s+of|courts\s+of|arbitration\s+in)\s+([a-zA-Z\s]{3,30}?)(?:\.|;|,|\n|$)", rev_text, re.IGNORECASE)
        if orig_gov and rev_gov:
            og_f = orig_gov.group(1).strip()
            rv_f = rev_gov.group(1).strip()
            if og_f.lower() != rv_f.lower():
                substantive.append(f"Governing law / dispute forum changed: '{og_f}' -> '{rv_f}'")

        # 6. Carveouts for gross negligence / willful misconduct / data breach / IP
        orig_carveouts = set(re.findall(r"\b(gross\s+negligence|willful\s+misconduct|data\s+breach|ip\s+infringement|confidentiality\s+breach)\b", orig_text, re.IGNORECASE))
        rev_carveouts = set(re.findall(r"\b(gross\s+negligence|willful\s+misconduct|data\s+breach|ip\s+infringement|confidentiality\s+breach)\b", rev_text, re.IGNORECASE))
        if orig_carveouts != rev_carveouts:
            added_c = rev_carveouts - orig_carveouts
            removed_c = orig_carveouts - rev_carveouts
            notes = []
            if added_c:
                notes.append(f"added carveouts: {', '.join(sorted(added_c))}")
            if removed_c:
                notes.append(f"removed carveouts: {', '.join(sorted(removed_c))}")
            substantive.append(f"Liability carveout scope changed ({'; '.join(notes)})")

        # 7. Indemnity scope change (discretionary defense vs broad hold harmless)
        orig_broad_ind = bool(re.search(r"\b(?:defend,\s+indemnify|hold\s+harmless|any\s+and\s+all\s+claims)\b", orig_text, re.IGNORECASE))
        rev_broad_ind = bool(re.search(r"\b(?:defend,\s+indemnify|hold\s+harmless|any\s+and\s+all\s+claims)\b", rev_text, re.IGNORECASE))
        if orig_broad_ind != rev_broad_ind:
            substantive.append(
                f"Indemnification standard modified: {'broad defense & hold harmless introduced' if rev_broad_ind else 'broad hold harmless replaced with limited defense'}"
            )

        # Compact diff summary
        words_added = 0
        words_removed = 0
        s = difflib.SequenceMatcher(None, orig_text.split(), rev_text.split())
        for tag, i1, i2, j1, j2 in s.get_opcodes():
            if tag == "replace":
                words_removed += (i2 - i1)
                words_added += (j2 - j1)
            elif tag == "delete":
                words_removed += (i2 - i1)
            elif tag == "insert":
                words_added += (j2 - j1)

        diff_summary = f"Clause modified (+{words_added} words, -{words_removed} words)"
        if substantive:
            diff_summary += f": {'; '.join(substantive[:2])}"

        return diff_summary, substantive

    def align_clauses(
        self,
        original_clauses: List[Dict[str, Any]],
        revised_clauses: List[Dict[str, Any]],
        original_doc_id: str,
        revised_doc_id: str
    ) -> List[ClauseAlignment]:
        """
        Align clauses between original and revised contracts using bipartite matching.
        Preserves offsets, handles reordering and renumbering, and identifies change types.
        """
        # Assign original order indices
        for idx, c in enumerate(original_clauses):
            c["orig_index"] = idx
        for idx, c in enumerate(revised_clauses):
            c["rev_index"] = idx

        # Compute all pairwise scores
        candidates = []
        for o_idx, o_clause in enumerate(original_clauses):
            for r_idx, r_clause in enumerate(revised_clauses):
                score, heading_aligned = self.calculate_clause_similarity(o_clause, r_clause)
                if score >= self.MIN_ALIGNMENT_THRESHOLD:
                    candidates.append((score, heading_aligned, o_idx, r_idx))

        # Sort candidates descending by similarity score
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)

        matched_orig = set()
        matched_rev = set()
        alignments: List[ClauseAlignment] = []

        for score, heading_aligned, o_idx, r_idx in candidates:
            if o_idx in matched_orig or r_idx in matched_rev:
                continue

            orig_c = original_clauses[o_idx]
            rev_c = revised_clauses[r_idx]

            matched_orig.add(o_idx)
            matched_rev.add(r_idx)

            # Check if reordered or renumbered
            orig_h = orig_c.get("heading") or ""
            rev_h = rev_c.get("heading") or ""
            is_renumbered = False
            orig_num = re.search(r"\b(\d+)\b", orig_h)
            rev_num = re.search(r"\b(\d+)\b", rev_h)
            if orig_num and rev_num and orig_num.group(1) != rev_num.group(1):
                is_renumbered = True

            index_jump = abs(orig_c["orig_index"] - rev_c["rev_index"]) >= 2
            is_reordered = is_renumbered or index_jump

            # Classify change type
            orig_norm = self.normalize_text(orig_c.get("text"))
            rev_norm = self.normalize_text(rev_c.get("text"))

            # Substantive body comparison (ignoring section numbering prefix like 'section 2')
            orig_substantive = re.sub(r"^(?:section|article|clause)?\s*\d+(?:\.\d+)*[\.\:\-\s]+", "", orig_norm, flags=re.IGNORECASE).strip()
            rev_substantive = re.sub(r"^(?:section|article|clause)?\s*\d+(?:\.\d+)*[\.\:\-\s]+", "", rev_norm, flags=re.IGNORECASE).strip()

            if orig_norm == rev_norm or orig_substantive == rev_substantive or score >= self.UNCHANGED_THRESHOLD:
                change_type = ClauseChangeType.UNCHANGED
                if is_renumbered or is_reordered:
                    diff_summary = "Clause text is identical between versions (renumbered or reordered)."
                else:
                    diff_summary = "Clause text is identical between versions."
                substantive_changes = []
            else:
                change_type = ClauseChangeType.MODIFIED
                diff_summary, substantive_changes = self.detect_substantive_changes(
                    orig_c.get("text", ""),
                    rev_c.get("text", "")
                )

            # Check uncertainty
            uncertain = False
            uncertainty_reason = None
            if score < 0.55 and not heading_aligned:
                uncertain = True
                uncertainty_reason = f"Moderate similarity ({score:.0%}) with distinct headings. Manual verification recommended."

            orig_info = ClauseVersionInfo(
                clause_id=orig_c.get("clause_id"),
                document_id=original_doc_id,
                heading=orig_c.get("heading"),
                text=orig_c.get("text"),
                page_number=orig_c.get("page_number", 1),
                page_start=orig_c.get("page_start", 1),
                page_end=orig_c.get("page_end", 1),
                char_start=orig_c.get("char_start", 0),
                char_end=orig_c.get("char_end", len(orig_c.get("text", "")))
            )

            rev_info = ClauseVersionInfo(
                clause_id=rev_c.get("clause_id"),
                document_id=revised_doc_id,
                heading=rev_c.get("heading"),
                text=rev_c.get("text"),
                page_number=rev_c.get("page_number", 1),
                page_start=rev_c.get("page_start", 1),
                page_end=rev_c.get("page_end", 1),
                char_start=rev_c.get("char_start", 0),
                char_end=rev_c.get("char_end", len(rev_c.get("text", "")))
            )

            alignments.append(
                ClauseAlignment(
                    alignment_id=f"align_{o_idx + 1}_{r_idx + 1}",
                    change_type=change_type,
                    similarity_score=score,
                    is_reordered=is_reordered,
                    uncertain_alignment=uncertain,
                    uncertainty_reason=uncertainty_reason,
                    original_clause=orig_info,
                    revised_clause=rev_info,
                    diff_summary=diff_summary,
                    substantive_changes=substantive_changes
                )
            )

        # Handle unmatched revised clauses -> ADDED
        for r_idx, rev_c in enumerate(revised_clauses):
            if r_idx in matched_rev:
                continue
            rev_info = ClauseVersionInfo(
                clause_id=rev_c.get("clause_id"),
                document_id=revised_doc_id,
                heading=rev_c.get("heading"),
                text=rev_c.get("text"),
                page_number=rev_c.get("page_number", 1),
                page_start=rev_c.get("page_start", 1),
                page_end=rev_c.get("page_end", 1),
                char_start=rev_c.get("char_start", 0),
                char_end=rev_c.get("char_end", len(rev_c.get("text", "")))
            )
            alignments.append(
                ClauseAlignment(
                    alignment_id=f"align_add_{r_idx + 1}",
                    change_type=ClauseChangeType.ADDED,
                    similarity_score=0.0,
                    is_reordered=False,
                    uncertain_alignment=False,
                    original_clause=None,
                    revised_clause=rev_info,
                    diff_summary="New clause added in revised version.",
                    substantive_changes=["Entire clause newly introduced."]
                )
            )

        # Handle unmatched original clauses -> REMOVED
        for o_idx, orig_c in enumerate(original_clauses):
            if o_idx in matched_orig:
                continue
            orig_info = ClauseVersionInfo(
                clause_id=orig_c.get("clause_id"),
                document_id=original_doc_id,
                heading=orig_c.get("heading"),
                text=orig_c.get("text"),
                page_number=orig_c.get("page_number", 1),
                page_start=orig_c.get("page_start", 1),
                page_end=orig_c.get("page_end", 1),
                char_start=orig_c.get("char_start", 0),
                char_end=orig_c.get("char_end", len(orig_c.get("text", "")))
            )
            alignments.append(
                ClauseAlignment(
                    alignment_id=f"align_rem_{o_idx + 1}",
                    change_type=ClauseChangeType.REMOVED,
                    similarity_score=0.0,
                    is_reordered=False,
                    uncertain_alignment=False,
                    original_clause=orig_info,
                    revised_clause=None,
                    diff_summary="Clause removed in revised version.",
                    substantive_changes=["Clause deleted from agreement."]
                )
            )

        # Sort alignments into a natural reading order:
        # Group alignments by revised position if present, else original position
        def sort_key(a: ClauseAlignment):
            if a.revised_clause and a.revised_clause.char_start is not None:
                return (0, a.revised_clause.char_start)
            elif a.original_clause and a.original_clause.char_start is not None:
                return (1, a.original_clause.char_start)
            return (2, 0)

        alignments.sort(key=sort_key)
        return alignments

    def compare_risks(
        self,
        original_findings: List[Dict[str, Any]],
        revised_findings: List[Dict[str, Any]],
        original_doc_id: str,
        revised_doc_id: str
    ) -> List[RiskDiffItem]:
        """
        Compare deterministic risk findings between versions:
        - Introduced: finding in revised, absent in original
        - Removed: finding in original, absent in revised
        - Modified Severity: finding in both versions with severity escalation or mitigation
        - Unchanged: finding in both versions with identical severity
        """
        diff_items: List[RiskDiffItem] = []

        # Map findings by finding_type
        orig_by_type: Dict[str, List[Dict[str, Any]]] = {}
        for f in original_findings:
            orig_by_type.setdefault(f.get("finding_type", "unknown"), []).append(f)

        rev_by_type: Dict[str, List[Dict[str, Any]]] = {}
        for f in revised_findings:
            rev_by_type.setdefault(f.get("finding_type", "unknown"), []).append(f)

        all_types = set(orig_by_type.keys()) | set(rev_by_type.keys())

        diff_counter = 1
        for f_type in sorted(all_types):
            orig_list = orig_by_type.get(f_type, [])
            rev_list = rev_by_type.get(f_type, [])

            # Case 1: INTRODUCED (in revised, not in original)
            if not orig_list and rev_list:
                for rev_f in rev_list:
                    sev = (rev_f.get("severity") or "medium").lower()
                    diff_items.append(
                        RiskDiffItem(
                            diff_id=f"risk_diff_{diff_counter}",
                            finding_type=f_type,
                            change_type=RiskChangeType.INTRODUCED,
                            title=f"Newly Introduced Risk: {rev_f.get('title', f_type)}",
                            description=rev_f.get("description", "New risk introduced in revision."),
                            original_severity=None,
                            revised_severity=sev,
                            original_evidence=None,
                            revised_evidence=rev_f.get("evidence_text"),
                            original_page=None,
                            revised_page=rev_f.get("page_number") or rev_f.get("page", 1),
                            original_offsets=None,
                            revised_offsets={"char_start": rev_f.get("char_start"), "char_end": rev_f.get("char_end")},
                            explanation=f"This risk condition was not present in the original agreement and was introduced in the revised version.",
                            recommendation=rev_f.get("recommendation")
                        )
                    )
                    diff_counter += 1

            # Case 2: REMOVED (in original, not in revised)
            elif orig_list and not rev_list:
                for orig_f in orig_list:
                    orig_sev = (orig_f.get("severity") or "medium").lower()
                    diff_items.append(
                        RiskDiffItem(
                            diff_id=f"risk_diff_{diff_counter}",
                            finding_type=f_type,
                            change_type=RiskChangeType.REMOVED,
                            title=f"Risk Resolved / Removed: {orig_f.get('title', f_type)}",
                            description=f"Original risk finding '{orig_f.get('description', '')}' is no longer triggered in the revised contract.",
                            original_severity=orig_sev,
                            revised_severity=None,
                            original_evidence=orig_f.get("evidence_text"),
                            revised_evidence=None,
                            original_page=orig_f.get("page_number") or orig_f.get("page", 1),
                            revised_page=None,
                            original_offsets={"char_start": orig_f.get("char_start"), "char_end": orig_f.get("char_end")},
                            revised_offsets=None,
                            explanation=(
                                f"The original {orig_sev.upper()} risk was successfully removed or amended so that it no longer triggers "
                                f"contract risk rules. (Note: Deterministic audit verified absence; human review recommended before signing)."
                            ),
                            recommendation="Confirm that the revised text does not inadvertently reintroduce exposure through ancillary clauses."
                        )
                    )
                    diff_counter += 1

            # Case 3: Present in BOTH -> Check for MODIFIED_SEVERITY or UNCHANGED
            else:
                # Pair by closest character match or order
                for orig_f, rev_f in zip(orig_list, rev_list):
                    orig_sev = (orig_f.get("severity") or "medium").lower()
                    rev_sev = (rev_f.get("severity") or "medium").lower()

                    if orig_sev != rev_sev:
                        direction = "Escalated" if self._is_severity_higher(rev_sev, orig_sev) else "Mitigated"
                        diff_items.append(
                            RiskDiffItem(
                                diff_id=f"risk_diff_{diff_counter}",
                                finding_type=f_type,
                                change_type=RiskChangeType.MODIFIED_SEVERITY,
                                title=f"Risk Severity {direction}: {rev_f.get('title', f_type)}",
                                description=f"Risk severity changed from {orig_sev.upper()} to {rev_sev.upper()}.",
                                original_severity=orig_sev,
                                revised_severity=rev_sev,
                                original_evidence=orig_f.get("evidence_text"),
                                revised_evidence=rev_f.get("evidence_text"),
                                original_page=orig_f.get("page_number") or orig_f.get("page", 1),
                                revised_page=rev_f.get("page_number") or rev_f.get("page", 1),
                                original_offsets={"char_start": orig_f.get("char_start"), "char_end": orig_f.get("char_end")},
                                revised_offsets={"char_start": rev_f.get("char_start"), "char_end": rev_f.get("char_end")},
                                explanation=(
                                    f"Contract revision caused risk severity to shift from {orig_sev.upper()} to {rev_sev.upper()}. "
                                    f"Original: '{orig_f.get('description', '')}' -> Revised: '{rev_f.get('description', '')}'."
                                ),
                                recommendation=rev_f.get("recommendation") or orig_f.get("recommendation")
                            )
                        )
                        diff_counter += 1
                    else:
                        diff_items.append(
                            RiskDiffItem(
                                diff_id=f"risk_diff_{diff_counter}",
                                finding_type=f_type,
                                change_type=RiskChangeType.UNCHANGED,
                                title=f"Unchanged Risk: {rev_f.get('title', f_type)}",
                                description=f"Risk persists with {rev_sev.upper()} severity across both versions.",
                                original_severity=orig_sev,
                                revised_severity=rev_sev,
                                original_evidence=orig_f.get("evidence_text"),
                                revised_evidence=rev_f.get("evidence_text"),
                                original_page=orig_f.get("page_number") or orig_f.get("page", 1),
                                revised_page=rev_f.get("page_number") or rev_f.get("page", 1),
                                original_offsets={"char_start": orig_f.get("char_start"), "char_end": orig_f.get("char_end")},
                                revised_offsets={"char_start": rev_f.get("char_start"), "char_end": rev_f.get("char_end")},
                                explanation=f"This {rev_sev.upper()} risk remains active and unamended in the revised draft.",
                                recommendation=rev_f.get("recommendation")
                            )
                        )
                        diff_counter += 1

                # Any extra in rev_list beyond len(orig_list) -> INTRODUCED
                if len(rev_list) > len(orig_list):
                    for rev_f in rev_list[len(orig_list):]:
                        sev = (rev_f.get("severity") or "medium").lower()
                        diff_items.append(
                            RiskDiffItem(
                                diff_id=f"risk_diff_{diff_counter}",
                                finding_type=f_type,
                                change_type=RiskChangeType.INTRODUCED,
                                title=f"Newly Introduced Risk Instance: {rev_f.get('title', f_type)}",
                                description=rev_f.get("description", "Additional risk instance introduced in revision."),
                                original_severity=None,
                                revised_severity=sev,
                                original_evidence=None,
                                revised_evidence=rev_f.get("evidence_text"),
                                original_page=None,
                                revised_page=rev_f.get("page_number") or rev_f.get("page", 1),
                                original_offsets=None,
                                revised_offsets={"char_start": rev_f.get("char_start"), "char_end": rev_f.get("char_end")},
                                explanation=f"Additional risk instance detected in revised contract.",
                                recommendation=rev_f.get("recommendation")
                            )
                        )
                        diff_counter += 1

                # Any extra in orig_list beyond len(rev_list) -> REMOVED
                elif len(orig_list) > len(rev_list):
                    for orig_f in orig_list[len(rev_list):]:
                        sev = (orig_f.get("severity") or "medium").lower()
                        diff_items.append(
                            RiskDiffItem(
                                diff_id=f"risk_diff_{diff_counter}",
                                finding_type=f_type,
                                change_type=RiskChangeType.REMOVED,
                                title=f"Risk Instance Resolved: {orig_f.get('title', f_type)}",
                                description=f"Risk instance '{orig_f.get('description', '')}' is no longer present.",
                                original_severity=sev,
                                revised_severity=None,
                                original_evidence=orig_f.get("evidence_text"),
                                revised_evidence=None,
                                original_page=orig_f.get("page_number") or orig_f.get("page", 1),
                                revised_page=None,
                                original_offsets={"char_start": orig_f.get("char_start"), "char_end": orig_f.get("char_end")},
                                revised_offsets=None,
                                explanation=f"Original risk instance was resolved in revised version.",
                                recommendation="Confirm revision adequately addresses legal exposure."
                            )
                        )
                        diff_counter += 1

        return diff_items

    @staticmethod
    def _is_severity_higher(sev_a: str, sev_b: str) -> bool:
        weights = {"low": 1, "medium": 2, "high": 3, "critical": 4}
        return weights.get(sev_a, 0) > weights.get(sev_b, 0)

    def compare_documents(
        self,
        original_doc: DocumentInfo,
        original_text: str,
        revised_doc: DocumentInfo,
        revised_text: str,
        use_llm_for_audit: bool = False
    ) -> ContractComparisonResponse:
        """
        Execute full contract version comparison:
        1. Extract clauses from both documents
        2. Align clauses with multi-factor similarity
        3. Audit both versions deterministically for risks
        4. Diff risk findings
        5. Build summary with risk score delta
        """
        orig_id_str = str(original_doc.document_id)
        rev_id_str = str(revised_doc.document_id)

        # 1. Extract structured clauses
        orig_clauses = ClauseExtractor.extract_clauses(original_text, document_id=orig_id_str)
        rev_clauses = ClauseExtractor.extract_clauses(revised_text, document_id=rev_id_str)

        # 2. Align clauses
        alignments = self.align_clauses(
            original_clauses=orig_clauses,
            revised_clauses=rev_clauses,
            original_doc_id=orig_id_str,
            revised_doc_id=rev_id_str
        )

        # 3. Deterministic risk audit on both versions
        findings_orig = self.audit_service.audit(original_text, use_llm=use_llm_for_audit)
        findings_rev = self.audit_service.audit(revised_text, use_llm=use_llm_for_audit)

        score_orig = self.audit_service.calculate_risk_score(findings_orig)
        score_rev = self.audit_service.calculate_risk_score(findings_rev)
        score_delta = round(score_rev - score_orig, 1)

        # 4. Compare risks
        risk_diffs = self.compare_risks(
            original_findings=findings_orig,
            revised_findings=findings_rev,
            original_doc_id=orig_id_str,
            revised_doc_id=rev_id_str
        )

        # 5. Calculate summary metrics
        added_cnt = sum(1 for a in alignments if a.change_type == ClauseChangeType.ADDED)
        removed_cnt = sum(1 for a in alignments if a.change_type == ClauseChangeType.REMOVED)
        modified_cnt = sum(1 for a in alignments if a.change_type == ClauseChangeType.MODIFIED)
        unchanged_cnt = sum(1 for a in alignments if a.change_type == ClauseChangeType.UNCHANGED)
        reordered_cnt = sum(1 for a in alignments if a.is_reordered)
        uncertain_cnt = sum(1 for a in alignments if a.uncertain_alignment)

        intro_risk_cnt = sum(1 for r in risk_diffs if r.change_type == RiskChangeType.INTRODUCED)
        rem_risk_cnt = sum(1 for r in risk_diffs if r.change_type == RiskChangeType.REMOVED)
        mod_risk_cnt = sum(1 for r in risk_diffs if r.change_type == RiskChangeType.MODIFIED_SEVERITY)
        unchanged_risk_cnt = sum(1 for r in risk_diffs if r.change_type == RiskChangeType.UNCHANGED)

        summary = ComparisonSummary(
            total_aligned_clauses=len(alignments),
            added_clauses_count=added_cnt,
            removed_clauses_count=removed_cnt,
            modified_clauses_count=modified_cnt,
            unchanged_clauses_count=unchanged_cnt,
            reordered_clauses_count=reordered_cnt,
            uncertain_alignments_count=uncertain_cnt,
            original_risk_score=score_orig,
            revised_risk_score=score_rev,
            risk_score_delta=score_delta,
            introduced_risks_count=intro_risk_cnt,
            removed_risks_count=rem_risk_cnt,
            modified_risks_count=mod_risk_cnt,
            unchanged_risks_count=unchanged_risk_cnt
        )

        return ContractComparisonResponse(
            original_document=original_doc,
            revised_document=revised_doc,
            summary=summary,
            clause_alignments=alignments,
            risk_diffs=risk_diffs
        )
