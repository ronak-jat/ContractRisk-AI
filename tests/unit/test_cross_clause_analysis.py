"""
Unit tests for Cross-Clause Risk Analysis in ContractRisk AI.

Covers all 14 key scenarios required for robust cross-clause evaluation:
1. Direct contradiction between two clauses
2. Liability cap and indemnity interaction
3. Confidentiality and permitted-use interaction
4. Data retention and deletion interaction
5. Two similar clauses that do not actually conflict
6. Clauses spanning multiple PDF pages
7. Correct original page numbers and character offsets
8. Unverifiable evidence handling
9. Ambiguous interactions requiring human review
10. Malformed LLM output and provider failures
11. Duplicate findings across clause-level and cross-clause analysis
12. Severity and score stability
13. Single-clause documents where cross-clause analysis is not applicable
14. Backward compatibility with existing API responses and schemas
"""
import json
import pytest
from unittest.mock import MagicMock, patch

from app.services.cross_clause_analyzer import (
    ClauseExtractor,
    CrossClauseAnalyzer,
    ExtractedClause,
    LLMCrossClauseItem
)
from app.services.audit_service import AuditService
from app.services.risk_consolidator import RiskConsolidator
from app.models.schemas import AuditFinding, AuditResponse, EvidencePassage, SourceClause
from app.models.document import SeverityLevel


# ---------------------------------------------------------------------------
# Synthetic Test Contracts
# ---------------------------------------------------------------------------

SAMPLE_MULTI_PAGE_CONTRACT = """--- Page 1 ---
MASTER SERVICES AGREEMENT

This Master Services Agreement is entered into between Client Inc. and Vendor LLC.

Section 1. Confidentiality
Recipient shall hold all Confidential Information in strict confidence and shall not disclose or use it for any commercial purpose without prior written authorization.

Section 2. Data Deletion
Upon termination of this Agreement for any reason, Vendor shall delete, destroy, and purge all customer data and records within thirty (30) days.

--- Page 2 ---
Section 3. Limitation of Liability
In no event shall either party's total aggregate liability arising out of or related to this Agreement exceed the fees paid by Client in the twelve (12) months preceding the claim.

Section 4. Indemnification
Client shall indemnify, defend, and hold harmless Vendor from and against any and all claims, liabilities, losses, and damages without limitation.

--- Page 3 ---
Section 5. Commercial Data Use
Client hereby grants Vendor a worldwide, royalty-free, perpetual license to use, market, publicize, and commercially exploit customer data and analytics for Vendor's products.

Section 6. Data Retention
Vendor reserves the right to keep, store, and retain customer data and records indefinitely for archival and model training purposes.

Section 7. IP Assignment and Retained Rights
Client shall exclusively own all right, title and interest in deliverables.
However, Vendor retains all right, title, and ownership of all intellectual property, source code, and technology.
"""

SAMPLE_MULTI_PAGE_SPANNING_CLAUSE = """--- Page 1 ---
Section 1. Comprehensive Services and Work Standards
The Vendor shall deliver continuous enterprise consulting services throughout the contract term.
All work completed under this section shall comply with the technical specifications outlined in Exhibit A.
Vendor covenants that every consultant assigned possesses appropriate industry credentials, and

--- Page 2 ---
shall maintain continuous adherence to Client's operational security protocols and code review standards.
Any deviation from these standards shall constitute a material breach subject to immediate remedy.

Section 2. Governing Law
This Agreement shall be construed in accordance with the laws of the State of Delaware.
"""

SAMPLE_NON_CONFLICTING_CONTRACT = """--- Page 1 ---
Section 1. Governing Law
This Agreement shall be governed by and construed in accordance with the laws of the State of New York.

Section 2. Dispute Resolution
All disputes arising under this Agreement shall be resolved through binding arbitration in New York City in accordance with the rules of the American Arbitration Association.

Section 3. Counterparts
This Agreement may be executed in one or more counterparts, each of which shall be deemed an original.
"""

SAMPLE_SINGLE_CLAUSE_CONTRACT = """
CONFIDENTIALITY UNDERTAKING
The receiving party agrees to hold all disclosed trade secrets in strict confidence for a period of two years.
"""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_1_direct_contradiction_between_two_clauses():
    """
    Scenario 1: Direct contradiction between two clauses.
    Clause 1 purports to transfer exclusive IP ownership to Client,
    while Clause 2 states Vendor retains all title and ownership.
    """
    contract_text = """
    Section 1. IP Transfer
    Client shall own all right, title and interest, including worldwide rights, in all deliverables.

    Section 2. Rights Reservation
    Vendor retains all right, title, and ownership of all software, inventions, and technology.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    assert len(findings) >= 1
    conflict_finding = next(
        (f for f in findings if f["finding_type"] == "cross_clause_ip_transfer_reservation_conflict"),
        None
    )
    assert conflict_finding is not None
    assert conflict_finding["is_cross_clause"] is True
    assert conflict_finding["evidence_verified"] is True
    assert "interaction_explanation" in conflict_finding
    assert len(conflict_finding["source_clauses"]) == 2
    assert len(conflict_finding["evidence_passages"]) == 2
    assert "retains all right, title" in conflict_finding["evidence_passages"][1]["text"]


def test_2_liability_cap_and_indemnity_interaction():
    """
    Scenario 2: Liability cap in one clause and broad indemnity in another.
    Aggregate liability is limited, but indemnity is uncapped.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=False)

    liability_finding = next(
        (f for f in findings if f["finding_type"] == "cross_clause_liability_indemnity_mismatch"),
        None
    )
    assert liability_finding is not None
    assert liability_finding["is_cross_clause"] is True
    assert liability_finding["severity"] in ["high", "critical", "medium"]
    assert "indemnif" in liability_finding["interaction_explanation"].lower()
    assert len(liability_finding["evidence_passages"]) == 2

    # Verify both passages are properly identified
    p1 = liability_finding["evidence_passages"][0]
    p2 = liability_finding["evidence_passages"][1]
    assert p1["verified"] is True
    assert p2["verified"] is True
    assert p1["page_number"] == 2
    assert p2["page_number"] == 2


def test_3_confidentiality_and_permitted_use_interaction():
    """
    Scenario 3: Strict confidentiality vs broad commercial data use right.
    One clause forbids commercial use, another clause permits broad commercial exploitation.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=False)

    leak_finding = next(
        (f for f in findings if f["finding_type"] == "cross_clause_confidentiality_use_leak"),
        None
    )
    assert leak_finding is not None
    assert leak_finding["is_cross_clause"] is True
    assert leak_finding["severity"] in ["high", "critical"]
    assert "commercial" in leak_finding["interaction_explanation"].lower()

    # Passages span across Page 1 and Page 3
    p1 = leak_finding["evidence_passages"][0]
    p2 = leak_finding["evidence_passages"][1]
    assert p1["page_number"] == 1
    assert p2["page_number"] == 3
    assert p1["verified"] is True
    assert p2["verified"] is True


def test_4_data_retention_and_deletion_interaction():
    """
    Scenario 4: Mandated data deletion upon termination vs indefinite retention rights.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=False)

    deletion_retention_finding = next(
        (f for f in findings if f["finding_type"] == "cross_clause_retention_deletion_conflict"),
        None
    )
    assert deletion_retention_finding is not None
    assert deletion_retention_finding["is_cross_clause"] is True
    assert deletion_retention_finding["evidence_verified"] is True
    assert "delet" in deletion_retention_finding["interaction_explanation"].lower()
    assert "indefinite" in deletion_retention_finding["interaction_explanation"].lower()


def test_5_two_similar_clauses_no_conflict():
    """
    Scenario 5: Two clauses discussing related topics (e.g. governing law & dispute resolution)
    that do not conflict. Must NOT generate false positive cross-clause risk findings.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(SAMPLE_NON_CONFLICTING_CONTRACT, use_llm=False)

    # Neither clause conflicts with the other
    assert len(findings) == 0


def test_6_clauses_spanning_multiple_pdf_pages():
    """
    Scenario 6: Clauses spanning multiple PDF pages.
    Ensures ClauseExtractor correctly tracks page_start and page_end across page markers.
    """
    clauses = ClauseExtractor.extract_clauses(SAMPLE_MULTI_PAGE_SPANNING_CLAUSE)
    assert len(clauses) >= 2

    spanning_clause = next(
        (c for c in clauses if "Section 1" in (c.get("heading") or "")),
        clauses[0]
    )
    assert spanning_clause["page_start"] == 1
    assert spanning_clause["page_end"] == 2
    assert spanning_clause["char_start"] < spanning_clause["char_end"]
    # The extracted text should contain content from both pages
    assert "technical specifications" in spanning_clause["text"]
    assert "security protocols" in spanning_clause["text"]


def test_7_correct_original_page_numbers_and_character_offsets():
    """
    Scenario 7: Evidence passages must contain exact character offsets into original document text.
    Every passage slice must match verbatim.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=False)

    assert len(findings) > 0
    for finding in findings:
        for passage in finding["evidence_passages"]:
            assert passage["page_number"] is not None
            assert passage["char_start"] is not None
            assert passage["char_end"] is not None
            # Verbatim slice verification
            sliced_text = SAMPLE_MULTI_PAGE_CONTRACT[passage["char_start"]:passage["char_end"]]
            assert sliced_text == passage["text"]


def test_8_unverifiable_evidence():
    """
    Scenario 8: If LLM produces hallucinated or unverifiable quotations,
    the finding must be marked evidence_verified=False and review_required=True.
    """
    mock_llm_output = {
        "has_conflict": True,
        "finding_type": "cross_clause_conflict",
        "title": "Hallucinated Conflict",
        "description": "Conflict based on fabricated text",
        "interaction_explanation": "These two clauses conflict directly.",
        "severity": "high",
        "severity_reason": "Severe risk",
        "impact_category": "financial_exposure",
        "recommendation": "Harmonize clauses",
        "passage_1": "Client must pay a $5,000,000 penalty immediately upon request.",
        "passage_2": "Vendor may terminate and seize all client assets without warning.",
        "context_dependent": False,
        "review_required": False
    }

    analyzer = CrossClauseAnalyzer()
    with patch.object(analyzer, "_analyze_pair_with_llm", return_value=mock_llm_output):
        analyzer.use_llm = True
        analyzer.client = MagicMock()
        findings = analyzer.analyze_cross_clauses(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=True)

        assert len(findings) >= 1
        finding = findings[0]
        assert finding["evidence_verified"] is False
        assert finding["review_required"] is True
        assert "unverified" in finding["review_reason"].lower() or "not be verified" in finding["review_reason"].lower()


def test_9_ambiguous_interactions_requiring_human_review():
    """
    Scenario 9: Ambiguous clause interaction where the clauses create legal uncertainty
    (e.g., standard liability cap with no explicit cross-reference to indemnity).
    Must flag review_required=True.
    """
    contract_text = """
    Section 1. Limitation of Liability
    Vendor's total cumulative liability shall not exceed $50,000.

    Section 2. Indemnity
    Vendor agrees to defend and hold harmless Client against third party patent infringement claims.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    assert len(findings) >= 1
    ambiguous_finding = findings[0]
    assert ambiguous_finding["review_required"] is True
    assert ambiguous_finding["context_dependent"] is True
    assert "ambigu" in (ambiguous_finding.get("review_reason") or "").lower() or "interpretive" in (ambiguous_finding.get("review_reason") or "").lower()


def test_10_malformed_llm_output_and_provider_failures():
    """
    Scenario 10: Graceful fallback when LLM throws an exception or returns malformed JSON.
    The system must catch the error and fallback to rule-based analysis without crashing.
    """
    analyzer = CrossClauseAnalyzer()
    analyzer.use_llm = True
    analyzer.client = MagicMock()

    # Simulate provider failure / network timeout
    with patch.object(analyzer, "_analyze_pair_with_llm", side_effect=Exception("API connection timeout")):
        findings = analyzer.analyze_cross_clauses(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=True)

        # Successfully fell back to rules
        assert len(findings) >= 1
        assert any(f["finding_type"] == "cross_clause_liability_indemnity_mismatch" for f in findings)


def test_11_duplicate_findings_across_clause_level_and_cross_clause():
    """
    Scenario 11: Duplicate consolidation across single-clause and cross-clause findings.
    When single-clause audit and cross-clause analyzer flag the same underlying clause/issue,
    RiskConsolidator must consolidate them to avoid double-counting.
    """
    single_clause_finding = {
        "finding_type": "broad_indemnity",
        "title": "Overly Broad Indemnification Obligations",
        "description": "Indemnification clause is overly broad",
        "severity": "medium",
        "evidence_text": "Client shall indemnify, defend, and hold harmless Vendor from and against any and all claims, liabilities, losses, and damages without limitation.",
        "page_number": 2,
        "char_start": 400,
        "char_end": 560,
        "recommendation": "Limit indemnity to direct damages.",
        "evidence_verified": True,
        "confidence": 0.95,
        "review_required": False
    }

    cross_clause_finding = {
        "finding_type": "cross_clause_liability_indemnity_mismatch",
        "title": "Liability Cap Excluded by Broad Indemnification",
        "description": "Indemnification obligations expressly carve around liability limitation.",
        "severity": "high",
        "interaction_explanation": "Indemnity bypasses the liability cap.",
        "evidence_text": "Section 3 Cap vs Section 4 Indemnity",
        "page_number": 2,
        "char_start": 300,
        "char_end": 560,
        "recommendation": "Harmonize cap with indemnity.",
        "evidence_verified": True,
        "confidence": 0.95,
        "review_required": False,
        "is_cross_clause": True,
        "evidence_passages": [
            {"page_number": 2, "char_start": 300, "char_end": 390, "text": "In no event shall either party's total aggregate liability..."},
            {"page_number": 2, "char_start": 400, "char_end": 560, "text": "Client shall indemnify, defend, and hold harmless Vendor..."}
        ]
    }

    consolidated = RiskConsolidator.consolidate_findings([single_clause_finding, cross_clause_finding])

    # Should consolidate into 1 primary finding
    assert len(consolidated) == 1
    primary = consolidated[0]
    # Cross-clause finding takes priority because of multi-passage scope and higher severity
    assert primary["is_cross_clause"] is True
    assert primary["severity"] == "high"
    assert primary["finding_metadata"]["consolidated"] is True
    assert primary["finding_metadata"]["consolidation_count"] == 2


def test_12_severity_and_score_stability():
    """
    Scenario 12: Deterministic risk scoring stability.
    Consolidated findings must yield a stable score in [0.0, 100.0] without inflating
    due to duplicate or unverified entries.
    """
    audit_service = AuditService()

    base_finding = {
        "finding_type": "cross_clause_liability_indemnity_mismatch",
        "severity": "high",
        "evidence_verified": True,
        "confidence": 0.95,
        "is_cross_clause": True,
        "evidence_text": "Section 3 Cap vs Section 4 Indemnity",
        "char_start": 300,
        "char_end": 500
    }

    score_single = audit_service.calculate_risk_score([base_finding])
    assert 0.0 <= score_single <= 100.0

    # Consolidating with a duplicate should produce the exact same consolidated finding and score
    duplicate_finding = {
        "finding_type": "cross_clause_liability_indemnity_mismatch",
        "severity": "high",
        "evidence_verified": True,
        "confidence": 0.90,
        "evidence_text": "Section 3 Cap vs Section 4 Indemnity",
        "char_start": 300,
        "char_end": 500
    }
    consolidated = RiskConsolidator.consolidate_findings([base_finding, duplicate_finding])
    assert len(consolidated) == 1
    score_consolidated = audit_service.calculate_risk_score(consolidated)

    assert score_consolidated == score_single


def test_13_single_clause_document_no_op():
    """
    Scenario 13: Documents with only a single clause cannot have cross-clause conflicts.
    CrossClauseAnalyzer must gracefully return an empty list without error.
    """
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(SAMPLE_SINGLE_CLAUSE_CONTRACT, use_llm=False)
    assert findings == []


def test_14_backward_compatibility_schemas():
    """
    Scenario 14: Backward compatibility with existing API responses and schemas.
    Both legacy finding payloads and new cross-clause finding payloads must validate
    cleanly under AuditFinding and AuditResponse schemas.
    """
    # 1. Legacy finding schema validation
    legacy_data = {
        "finding_type": "auto_renewal_short_notice",
        "title": "Auto Renewal Notice",
        "description": "Notice period under 30 days",
        "severity": SeverityLevel.HIGH,
        "evidence_text": "Renews unless 14 days notice given.",
        "page_number": 1,
        "char_start": 50,
        "char_end": 85,
        "confidence": 0.95,
        "recommendation": "Negotiate 60 days.",
        "risk_explanation": "Inadvertent renewal.",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "review_required": False
    }
    legacy_finding = AuditFinding(**legacy_data)
    assert legacy_finding.is_cross_clause is False
    assert legacy_finding.evidence_passages == []
    assert legacy_finding.source_clauses == []

    # 2. Cross-clause finding schema validation
    cross_data = {
        "finding_type": "cross_clause_liability_indemnity_mismatch",
        "title": "Liability & Indemnity Conflict",
        "description": "Cap bypassed by indemnity",
        "severity": SeverityLevel.CRITICAL,
        "evidence_text": "Section 1 Cap vs Section 2 Indemnity",
        "confidence": 0.92,
        "evidence_verified": True,
        "is_cross_clause": True,
        "interaction_explanation": "Indemnity is uncapped while liability is capped.",
        "source_clauses": [
            SourceClause(clause_id="clause_1", heading="Limitation", text="Total liability capped at $10k."),
            SourceClause(clause_id="clause_2", heading="Indemnity", text="Indemnify all claims without limit.")
        ],
        "evidence_passages": [
            EvidencePassage(clause_id="clause_1", heading="Limitation", text="Total liability capped at $10k.", page_number=1),
            EvidencePassage(clause_id="clause_2", heading="Indemnity", text="Indemnify all claims without limit.", page_number=2)
        ]
    }
    cross_finding = AuditFinding(**cross_data)
    assert cross_finding.is_cross_clause is True
    assert len(cross_finding.evidence_passages) == 2
    assert cross_finding.evidence_passages[0].page_number == 1
    assert cross_finding.evidence_passages[1].page_number == 2

    # 3. AuditResponse container validation
    response = AuditResponse(
        document_id="doc-test-123",
        risk_score=68.5,
        overall_severity=SeverityLevel.HIGH,
        total_findings=2,
        findings=[legacy_finding, cross_finding],
        findings_count_by_severity={"high": 1, "critical": 1},
        cross_clause_findings_count=1
    )
    serialized = response.model_dump()
    assert serialized["cross_clause_findings_count"] == 1
    assert serialized["findings"][1]["is_cross_clause"] is True


def test_explicitly_unlimited_liability_clause():
    """
    Scenario: Contract contains an explicitly unlimited liability clause alongside an uncapped indemnity clause.
    Must report direct compound risk without claiming a liability cap exists or inventing a cap-vs-indemnity conflict.
    """
    contract_text = """--- Page 1 ---
Section 1. General Liability
In no event shall either party's liability under this Agreement be subject to any limit or cap.

Section 2. Indemnification
Vendor agrees to defend, indemnify, and hold harmless Customer against any third-party claims, liabilities, and damages.
"""
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    assert len(findings) == 1
    f = findings[0]
    assert f["finding_type"] == "unlimited_liability_and_uncapped_indemnity"
    assert "cap" not in f["title"].lower() or "uncapped" in f["title"].lower()
    # Must NOT claim that a liability cap exists!
    assert "establishes an aggregate dollar limitation" not in f["interaction_explanation"]
    assert "compound" in f["interaction_explanation"].lower() or "uncapped" in f["interaction_explanation"].lower()
    assert f["severity"] in ["high", "critical"]
    assert f["evidence_verified"] is True
    assert len(f["evidence_passages"]) == 2
    assert "In no event shall either party's liability" in f["evidence_passages"][0]["text"]
    assert "Vendor agrees to defend, indemnify" in f["evidence_passages"][1]["text"]


def test_indemnity_clause_with_no_stated_cap_no_cap_in_contract():
    """
    Scenario: An indemnity clause with no stated cap in a contract that has NO liability limitation clause.
    Must NOT invent a cap-versus-indemnity conflict.
    """
    contract_text = """--- Page 1 ---
Section 1. Statement of Work
Vendor shall provide cloud migration consulting services.

Section 2. Indemnification
Customer agrees to indemnify and hold harmless Vendor against claims arising from Customer's data.

Section 3. Governing Law
This Agreement is governed by the laws of California.
"""
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    # No cap-vs-indemnity conflict should be generated because there is no cap clause
    assert not any(f["finding_type"] == "cross_clause_liability_indemnity_mismatch" for f in findings)


def test_true_cap_versus_indemnity_ambiguity():
    """
    Scenario: A true cap-versus-indemnity ambiguity where a dollar cap exists,
    an indemnity exists, and neither clause references the other.
    Must flag review_required=True and explain the interpretive ambiguity.
    """
    contract_text = """--- Page 1 ---
Section 4. Limitation of Liability
Provider's total cumulative liability under this Agreement shall not exceed $100,000.

Section 5. Indemnification
Provider shall defend, indemnify, and hold harmless Customer from any third-party intellectual property claims.
"""
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    assert len(findings) == 1
    f = findings[0]
    assert f["finding_type"] == "cross_clause_liability_indemnity_mismatch"
    assert "ambiguous" in f["title"].lower() or "ambiguity" in f["title"].lower()
    assert f["review_required"] is True
    assert f["context_dependent"] is True
    assert "ambiguity" in f["review_reason"].lower() or "cross-reference" in f["review_reason"].lower()
    # Recommendation covers both client and provider perspectives
    rec = f["recommendation"].lower()
    assert "representing" in rec
    assert "indemnifying" in rec and "indemnified" in rec


def test_two_exact_separately_verified_evidence_passages():
    """
    Scenario: Verify that each cross-clause finding contains separate evidence passages for each source clause,
    with exact substrings and traceable page numbers and offsets.
    """
    contract_text = """--- Page 1 ---
Section 1. Confidentiality Obligations
The recipient shall hold all Proprietary Information in strict confidence and shall not disclose it to any third party.

--- Page 2 ---
Section 2. Commercial Data Rights
The provider is granted a worldwide commercial license to use, market, and disclose customer data to affiliates.
"""
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    assert len(findings) == 1
    f = findings[0]
    assert f["is_cross_clause"] is True
    assert f["evidence_verified"] is True
    assert len(f["evidence_passages"]) == 2

    p1 = f["evidence_passages"][0]
    p2 = f["evidence_passages"][1]

    # Exact substring checks against document text
    assert p1["text"] in contract_text
    assert p2["text"] in contract_text
    assert contract_text[p1["char_start"]:p1["char_end"]] == p1["text"]
    assert contract_text[p2["char_start"]:p2["char_end"]] == p2["text"]

    # Accurate separate page numbers
    assert p1["page_number"] == 1
    assert p2["page_number"] == 2

    # Top-level evidence_text has no synthetic labels like "[Section 1]: ... vs [Section 2]: ..."
    assert not f["evidence_text"].startswith("[")
    assert " vs " not in f["evidence_text"]


def test_truncated_or_fabricated_evidence():
    """
    Scenario: Passages that are truncated with ellipsis or fabricated by LLM
    must be rejected from verified status and flagged with review_required=True.
    """
    # 1. Truncated evidence with '...'
    mock_truncated = {
        "has_conflict": True,
        "finding_type": "cross_clause_conflict",
        "title": "Truncated Evidence Finding",
        "description": "Snippet was truncated with ellipsis.",
        "interaction_explanation": "Interaction based on partial quote.",
        "severity": "high",
        "recommendation": "Harmonize clauses.",
        "passage_1": "The recipient shall hold all Proprietary Information in strict confidence...",
        "passage_2": "The provider is granted a worldwide commercial license...",
        "context_dependent": False,
        "review_required": False
    }

    contract_text = """--- Page 1 ---
Section 1. Confidentiality Obligations
The recipient shall hold all Proprietary Information in strict confidence and shall not disclose it to any third party.

Section 2. Commercial Data Rights
The provider is granted a worldwide commercial license to use, market, and disclose customer data to affiliates.
"""
    analyzer = CrossClauseAnalyzer()
    with patch.object(analyzer, "_analyze_pair_with_llm", return_value=mock_truncated):
        analyzer.use_llm = True
        analyzer.client = MagicMock()
        findings = analyzer.analyze_cross_clauses(contract_text, use_llm=True)

        assert len(findings) == 1
        f = findings[0]
        # Because passage_1 and passage_2 had '...', they must not be verified as exact quotations
        assert f["evidence_verified"] is False
        assert f["review_required"] is True
        assert f["confidence"] == 0.30

    # 2. Fabricated evidence
    mock_fabricated = {
        "has_conflict": True,
        "finding_type": "cross_clause_conflict",
        "title": "Fabricated Evidence Finding",
        "description": "Evidence does not exist in text.",
        "interaction_explanation": "Clauses clash.",
        "severity": "high",
        "recommendation": "Harmonize clauses.",
        "passage_1": "Client forfeits all corporate shares upon termination.",
        "passage_2": "Vendor takes ownership of client real estate.",
        "context_dependent": False,
        "review_required": False
    }
    with patch.object(analyzer, "_analyze_pair_with_llm", return_value=mock_fabricated):
        findings = analyzer.analyze_cross_clauses(contract_text, use_llm=True)
        assert len(findings) == 1
        f = findings[0]
        assert f["evidence_verified"] is False
        assert f["review_required"] is True
        assert f["evidence_passages"][0]["verified"] is False
        assert f["evidence_passages"][1]["verified"] is False


def test_contradictory_recommendations_sanitization():
    """
    Scenario: LLM output with contradictory recommendations (e.g. both retaining
    the clause unchanged and negotiating to amend it).
    Validator must reconcile the instruction into a coherent recommendation.
    """
    raw_item = {
        "title": "Conflicting Clause",
        "description": "Conflict detected.",
        "interaction_explanation": "Clauses interact.",
        "recommendation": "Retain the clause unchanged, while also negotiating to amend and delete the clause."
    }
    sanitized = CrossClauseAnalyzer.validate_and_sanitize_finding(raw_item)
    rec = sanitized["recommendation"]
    # Contradiction resolved: no longer says retain while also deleting without role distinction
    assert "Reconcile" in rec
    assert "benefiting" in rec and "burdened" in rec


def test_unknown_client_provider_role_neutrality():
    """
    Scenario: When user role is unknown, findings must explain both Client and Provider perspectives
    and provide recommendations covering both sides without biased assumptions.
    """
    contract_text = """--- Page 1 ---
Section 1. Deletion on Termination
Vendor shall purge, delete, and destroy all customer data within 14 days of termination.

Section 2. Archive Retention
Vendor shall retain customer records and database files indefinitely for auditing purposes.
"""
    analyzer = CrossClauseAnalyzer()
    findings = analyzer.analyze_cross_clauses(contract_text, use_llm=False)

    assert len(findings) == 1
    f = findings[0]
    explanation = f["interaction_explanation"]
    rec = f["recommendation"]

    # Must mention both perspectives
    assert "customer" in explanation.lower() or "client" in explanation.lower()
    assert "vendor" in explanation.lower() or "provider" in explanation.lower()
    assert "if representing" in rec.lower() or "representing" in rec.lower()


def test_backward_compatibility_existing_api_responses():
    """
    Scenario: Ensure legacy audit findings and responses without cross-clause fields
    continue to validate and serialize cleanly alongside new cross-clause findings.
    """
    # 1. Legacy finding payload
    legacy_payload = {
        "finding_type": "broad_indemnity",
        "title": "Broad Indemnity",
        "description": "Overly broad indemnity clause.",
        "severity": SeverityLevel.MEDIUM,
        "evidence_text": "Customer shall indemnify Provider for all claims.",
        "confidence": 0.95,
        "evidence_verified": True
    }
    legacy_finding = AuditFinding(**legacy_payload)
    assert legacy_finding.is_cross_clause is False
    assert legacy_finding.evidence_passages == []
    assert legacy_finding.source_clauses == []

    # 2. Response containing both legacy and cross-clause findings
    cross_finding = AuditFinding(
        finding_type="cross_clause_liability_indemnity_mismatch",
        title="Liability Cap Carve-Out for Indemnification",
        description="Indemnity carved out from cap.",
        severity=SeverityLevel.HIGH,
        evidence_text="Aggregate liability capped at $50,000.",
        is_cross_clause=True,
        interaction_explanation="Cap excludes indemnity.",
        evidence_passages=[
            EvidencePassage(clause_id="c1", text="Aggregate liability capped at $50,000.", page_number=1, verified=True),
            EvidencePassage(clause_id="c2", text="Customer shall indemnify without limitation.", page_number=2, verified=True)
        ]
    )
    response = AuditResponse(
        document_id="test-doc-999",
        risk_score=72.0,
        overall_severity=SeverityLevel.HIGH,
        total_findings=2,
        findings=[legacy_finding, cross_finding],
        findings_count_by_severity={"medium": 1, "high": 1},
        cross_clause_findings_count=1
    )
    dumped = response.model_dump()
    assert dumped["total_findings"] == 2
    assert dumped["cross_clause_findings_count"] == 1
    assert dumped["findings"][0]["is_cross_clause"] is False
    assert dumped["findings"][1]["is_cross_clause"] is True
    assert len(dumped["findings"][1]["evidence_passages"]) == 2
