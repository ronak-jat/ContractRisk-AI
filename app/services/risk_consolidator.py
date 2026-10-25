"""Service for detecting and consolidating duplicate contract risk findings"""
import re
import logging
from typing import List, Dict, Any, Tuple, Optional, Set

logger = logging.getLogger(__name__)


class RiskConsolidator:
    """
    Consolidation layer that detects duplicate or substantially overlapping
    risk findings and merges them into a single primary finding while preserving:
    - Strongest verified evidence and accurate PDF page & char offsets
    - All distinct risk explanations and recommendations
    - Traceable metadata of original detections and severities
    - Consistent and explainable severity selection
    - Clear distinction between genuinely different legal risks on the same clause
    """

    SEVERITY_ORDER = ["low", "medium", "high", "critical"]
    SEVERITY_RANK = {s: i for i, s in enumerate(SEVERITY_ORDER)}

    # Risk families group related risk types that may represent duplicate detections
    # of the same underlying contractual risk
    RISK_FAMILIES = {
        "unlimited_liability": "liability_indemnity",
        "broad_indemnity": "liability_indemnity",
        "indemnity_overreach": "liability_indemnity",
        "auto_renewal_short_notice": "renewal",
        "automatic_renewal": "renewal",
        "evergreen_renewal": "renewal",
        "unilateral_termination": "termination",
        "termination_without_cause": "termination",
        "early_termination_penalty": "termination",
        "unfavorable_jurisdiction": "governing_law_venue",
        "exclusive_venue": "governing_law_venue",
        "automatic_price_increase": "price_escalation",
        "uncapped_price_escalation": "price_escalation",
        "data_retention_risk": "data_privacy",
        "excessive_data_retention": "data_privacy",
        "ip_transfer": "ip_rights",
        "broad_ip_assignment": "ip_rights",
        "non_compete_overreach": "restrictive_covenants",
        "non_solicitation_overreach": "restrictive_covenants",
        "force_majeure_imbalance": "force_majeure",
        # Cross-clause risk types
        "cross_clause_liability_indemnity_mismatch": "liability_indemnity",
        "unlimited_liability_and_uncapped_indemnity": "liability_indemnity",
        "cross_clause_confidentiality_use_leak": "confidentiality_data_use",
        "cross_clause_retention_deletion_conflict": "data_privacy",
        "cross_clause_ip_transfer_reservation_conflict": "ip_rights",
        "cross_clause_termination_notice_discrepancy": "termination",
        "cross_clause_conflict": "cross_clause_general",
    }

    MATCH_TYPE_PRIORITY = {
        "exact": 3,
        "normalized": 2,
        "unverified": 1,
    }

    @classmethod
    def normalize_text(cls, text: Optional[str]) -> str:
        """Normalize text for evidence comparison"""
        if not text:
            return ""
        # Lowercase, replace smart quotes and normalize whitespace
        t = text.lower()
        t = re.sub(r'[""\'`]', '"', t)
        t = re.sub(r'[—–]', '-', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    @classmethod
    def calculate_text_overlap(cls, text1: str, text2: str) -> float:
        """
        Calculate token overlap coefficient between two evidence strings.
        Returns overlap ratio between 0.0 and 1.0.
        """
        norm1 = cls.normalize_text(text1)
        norm2 = cls.normalize_text(text2)

        if not norm1 or not norm2:
            return 0.0

        if norm1 in norm2 or norm2 in norm1:
            return 1.0

        words1 = set(norm1.split())
        words2 = set(norm2.split())

        if not words1 or not words2:
            return 0.0

        intersection = len(words1 & words2)
        min_words = min(len(words1), len(words2))
        return intersection / max(1, min_words)

    @classmethod
    def is_same_clause_or_evidence(
        cls,
        f1: Dict[str, Any],
        f2: Dict[str, Any]
    ) -> bool:
        """
        Determine if two findings refer to the same clause or overlapping evidence.
        Supports both single-clause findings and multi-passage cross-clause findings.
        """
        spans1 = []
        if f1.get("char_start") is not None and f1.get("char_end") is not None:
            spans1.append((f1["char_start"], f1["char_end"]))
        for p in f1.get("evidence_passages", []):
            if p.get("char_start") is not None and p.get("char_end") is not None:
                spans1.append((p["char_start"], p["char_end"]))

        spans2 = []
        if f2.get("char_start") is not None and f2.get("char_end") is not None:
            spans2.append((f2["char_start"], f2["char_end"]))
        for p in f2.get("evidence_passages", []):
            if p.get("char_start") is not None and p.get("char_end") is not None:
                spans2.append((p["char_start"], p["char_end"]))

        # 1. Character offset overlap check (most precise)
        if spans1 and spans2:
            for s1, e1 in spans1:
                for s2, e2 in spans2:
                    overlap = max(0, min(e1, e2) - max(s1, s2))
                    min_len = min(e1 - s1, e2 - s2)
                    if min_len > 0:
                        overlap_ratio = overlap / min_len
                        # If they overlap significantly or start within 40 chars of each other
                        if overlap_ratio >= 0.35 or abs(s1 - s2) <= 40:
                            return True
            # Non-overlapping offsets on distinct clauses
            return False

        # 2. Text-based overlap check when offsets are not both available
        ev1 = f1.get("evidence_text") or ""
        ev2 = f2.get("evidence_text") or ""
        if ev1 and ev2:
            overlap_coeff = cls.calculate_text_overlap(ev1, ev2)
            if overlap_coeff >= 0.50:
                return True

        return False

    @classmethod
    def is_duplicate_risk(cls, f1: Dict[str, Any], f2: Dict[str, Any]) -> bool:
        """
        Check if f1 and f2 represent duplicate detections of the same underlying risk.
        Rules:
        - Must refer to the same clause or overlapping evidence.
        - If finding_type is identical on same clause -> ALWAYS duplicate.
        - If different finding_types:
          - If from different risk families (e.g. IP transfer vs Non-compete) -> NOT duplicate (distinct legal risks).
          - If from the same risk family (e.g. unlimited liability vs broad indemnity on uncapped exposure) -> duplicate.
        """
        if not cls.is_same_clause_or_evidence(f1, f2):
            return False

        t1 = str(f1.get("finding_type", "unknown")).lower()
        t2 = str(f2.get("finding_type", "unknown")).lower()

        # Same finding type on same clause is definitely duplicate
        if t1 == t2:
            return True

        # Check risk family equivalence
        fam1 = cls.RISK_FAMILIES.get(t1, t1)
        fam2 = cls.RISK_FAMILIES.get(t2, t2)

        if fam1 == fam2:
            # Related risk family on the same clause text
            return True

        # Check if titles are substantially similar variants of the same risk
        title1 = cls.normalize_text(f1.get("title") or "")
        title2 = cls.normalize_text(f2.get("title") or "")
        if title1 and title2 and cls.calculate_text_overlap(title1, title2) >= 0.60:
            return True

        # Genuinely distinct legal consequences on the same clause must remain separate
        return False

    @classmethod
    def select_primary_finding(cls, cluster: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Select the best primary finding from a cluster:
        1. Multi-passage Cross-clause findings prioritized to retain richer contextual interaction
        2. Verified evidence preferred over unverified
        3. Exact match preferred over normalized over unverified
        4. Higher confidence score
        5. Longer, more complete evidence text
        """
        def sort_key(f: Dict[str, Any]):
            is_cross = 1 if f.get("is_cross_clause") else 0
            is_verified = 1 if f.get("evidence_verified", False) else 0
            match_priority = cls.MATCH_TYPE_PRIORITY.get(f.get("evidence_match_type", "unverified"), 0)
            confidence = float(f.get("confidence") if f.get("confidence") is not None else 0.0)
            evidence_len = len(f.get("evidence_text") or "")
            return (is_cross, is_verified, match_priority, confidence, evidence_len)

        sorted_cluster = sorted(cluster, key=sort_key, reverse=True)
        return sorted_cluster[0]

    @classmethod
    def select_consolidated_severity(
        cls,
        cluster: List[Dict[str, Any]]
    ) -> Tuple[str, str]:
        """
        Documented Severity Selection Policy for Merged Duplicate Detections:
        1. Consensus:
           If all detections evaluate to the same severity, retain that consensus severity.
        2. Standard Variance (e.g. [low, high, medium] or [medium, high]):
           Select the highest evaluated severity (e.g. 'high') to preserve prudent disclosure,
           while ensuring duplicate count does not inflate score.
        3. Contradictory Assessments (e.g. 'critical' vs 'low', or 'critical' vs 'medium' with safeguards):
           Do NOT automatically promote every merged finding to 'critical' if detections reflect uncertainty
           or contradictory assessments. Select a calibrated balanced severity ('high'), document the conflict,
           and flag for human legal review.
        """
        severities = [str(f.get("severity", "medium")).lower() for f in cluster]
        ranks = [cls.SEVERITY_RANK.get(s, 1) for s in severities]
        highest_rank = max(ranks) if ranks else 1
        lowest_rank = min(ranks) if ranks else 1
        rank_to_sev = {v: k for k, v in cls.SEVERITY_RANK.items()}

        if len(cluster) == 1:
            chosen_sev = severities[0]
            justification = f"Retained evaluated severity '{chosen_sev}'."
            return chosen_sev, justification

        # Check for contradictory critical divergence
        has_safeguards = any(
            bool(f.get("finding_metadata", {}).get("has_safeguards")) or
            bool(f.get("context_dependent"))
            for f in cluster
        )
        is_contradictory = (highest_rank == 3 and (lowest_rank == 0 or (lowest_rank == 1 and has_safeguards)))

        if is_contradictory:
            chosen_sev = "high"
            justification = (
                f"Selected '{chosen_sev}' after reconciling contradictory assessments ({', '.join(severities)}); "
                "avoided automatic promotion to 'critical' due to conflicting detections. Human review recommended."
            )
        else:
            chosen_sev = rank_to_sev.get(highest_rank, "medium")
            justification = (
                f"Selected '{chosen_sev}' as highest evaluated severity among {len(cluster)} "
                f"consolidated detections ({', '.join(severities)})."
            )

        return chosen_sev, justification

    @classmethod
    def consolidate_cluster(cls, cluster: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Merge a cluster of duplicate findings into one consolidated primary finding.
        """
        if len(cluster) == 1:
            return dict(cluster[0])

        primary = dict(cls.select_primary_finding(cluster))
        chosen_sev, severity_justification = cls.select_consolidated_severity(cluster)
        divergence_review = "contradictory" in severity_justification.lower()

        # Collect distinct explanations and recommendations
        explanations: List[str] = []
        recommendations: List[str] = []
        original_types: List[str] = []
        original_titles: List[str] = []
        original_severities: List[str] = []

        seen_exp: Set[str] = set()
        seen_rec: Set[str] = set()

        for f in cluster:
            ftype = f.get("finding_type", "unknown")
            ftitle = f.get("title") or ftype
            fsev = str(f.get("severity", "medium")).lower()

            if ftype not in original_types:
                original_types.append(ftype)
            if ftitle not in original_titles:
                original_titles.append(ftitle)
            original_severities.append(fsev)

            # Deduplicate explanations
            exp = (f.get("risk_explanation") or f.get("description") or "").strip()
            norm_exp = cls.normalize_text(exp)
            if norm_exp and norm_exp not in seen_exp:
                seen_exp.add(norm_exp)
                explanations.append(exp)

            # Deduplicate recommendations
            rec = (f.get("recommendation") or "").strip()
            norm_rec = cls.normalize_text(rec)
            if norm_rec and norm_rec not in seen_rec:
                seen_rec.add(norm_rec)
                recommendations.append(rec)

        # Build consolidated explanation and recommendation
        primary_exp = (primary.get("risk_explanation") or primary.get("description") or "").strip()
        other_exps = [e for e in explanations if cls.normalize_text(e) != cls.normalize_text(primary_exp)]
        if other_exps:
            combined_exp = f"{primary_exp}\n\nAdditional detection notes: {' '.join(other_exps)}"
        else:
            combined_exp = primary_exp

        combined_rec = "; ".join(recommendations) if recommendations else primary.get("recommendation", "")

        # Preserve structured severity fields
        impact_category = primary.get("impact_category")
        if not impact_category:
            for f in cluster:
                if f.get("impact_category"):
                    impact_category = f.get("impact_category")
                    break

        context_dependent = any(bool(f.get("context_dependent")) for f in cluster)
        review_required = bool(primary.get("review_required", False) or divergence_review)
        review_reason = primary.get("review_reason")
        if divergence_review and not review_reason:
            review_reason = "Contradictory severity assessments detected among duplicate findings."

        severity_reason = primary.get("severity_reason") or severity_justification
        if divergence_review and "human review" not in (severity_reason or "").lower():
            severity_reason = f"{severity_reason} {severity_justification}"

        evidence_confidence = primary.get("evidence_confidence")
        if evidence_confidence is None:
            evidence_confidence = primary.get("confidence")

        # Prepare metadata
        existing_meta = primary.get("finding_metadata") or {}
        consolidated_meta = {
            **existing_meta,
            "consolidated": True,
            "consolidation_count": len(cluster),
            "original_finding_types": original_types,
            "original_titles": original_titles,
            "original_severities": original_severities,
            "severity_justification": severity_justification,
            "severity_reason": severity_reason,
            "impact_category": impact_category,
            "context_dependent": context_dependent,
            "evidence_confidence": evidence_confidence,
            "merged_findings": [
                {
                    "finding_type": f.get("finding_type"),
                    "title": f.get("title"),
                    "severity": f.get("severity"),
                    "evidence_verified": f.get("evidence_verified", False),
                    "confidence": f.get("confidence"),
                }
                for f in cluster
            ]
        }

        # Preserve cross-clause interaction attributes
        is_cross_clause = any(bool(f.get("is_cross_clause")) for f in cluster)
        interaction_explanation = primary.get("interaction_explanation")
        source_clauses = primary.get("source_clauses") or []
        evidence_passages = primary.get("evidence_passages") or []
        if not interaction_explanation:
            for f in cluster:
                if f.get("interaction_explanation"):
                    interaction_explanation = f.get("interaction_explanation")
                    source_clauses = f.get("source_clauses") or source_clauses
                    evidence_passages = f.get("evidence_passages") or evidence_passages
                    break

        consolidated = {
            **primary,
            "severity": chosen_sev,
            "severity_reason": severity_reason,
            "impact_category": impact_category,
            "context_dependent": context_dependent,
            "review_required": review_required,
            "review_reason": review_reason,
            "evidence_confidence": evidence_confidence,
            "is_cross_clause": is_cross_clause,
            "interaction_explanation": interaction_explanation,
            "source_clauses": source_clauses,
            "evidence_passages": evidence_passages,
            "risk_explanation": combined_exp,
            "recommendation": combined_rec,
            "finding_metadata": consolidated_meta,
        }

        return consolidated

    @classmethod
    def consolidate_findings(cls, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Consolidate duplicate findings across the entire list.
        Uses connected-components clustering:
        - If findings f_i and f_j are duplicates, they belong to the same cluster.
        - Distinct findings (different clauses or distinct legal risks) remain in separate clusters.

        Returns:
            List of consolidated findings.
        """
        if not findings:
            return []

        n = len(findings)
        adj: Dict[int, List[int]] = {i: [] for i in range(n)}

        for i in range(n):
            for j in range(i + 1, n):
                if cls.is_duplicate_risk(findings[i], findings[j]):
                    adj[i].append(j)
                    adj[j].append(i)

        visited: Set[int] = set()
        clusters: List[List[Dict[str, Any]]] = []

        for i in range(n):
            if i not in visited:
                cluster_indices = []
                queue = [i]
                visited.add(i)

                while queue:
                    curr = queue.pop(0)
                    cluster_indices.append(curr)
                    for neighbor in adj[curr]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)

                clusters.append([findings[idx] for idx in cluster_indices])

        consolidated_findings = [cls.consolidate_cluster(c) for c in clusters]
        return consolidated_findings
