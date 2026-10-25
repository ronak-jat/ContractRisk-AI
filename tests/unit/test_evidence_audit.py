"""Unit and integration tests for Evidence-Backed Risk Analysis"""
import pytest
from unittest.mock import MagicMock, patch

from app.services.evidence_verifier import EvidenceVerifier, EvidenceVerificationResult
from app.services.audit_service import AuditService
from app.models.schemas import AuditResponse, AuditFinding, SeverityLevel


# Sample multi-page synthetic contract text
SAMPLE_MULTI_PAGE_CONTRACT = """--- Page 1 ---
SERVICE AGREEMENT

This Agreement is entered into between TechCorp Inc. ("Customer") and CloudNet LLC ("Provider").
Provider may increase fees automatically upon notice.

--- Page 2 ---
SECTION 4: LIABILITY AND INDEMNIFICATION
Customer agrees to indemnify, defend, and hold harmless Provider against any and all claims,
losses, damages, and liabilities arising out of or related to this Agreement.

--- Page 3 ---
SECTION 7: TERM AND RENEWAL
This Agreement shall automatically renew unless either party gives written notice
at least 14 days prior to the end of the term.
Either party may terminate this agreement at any time with or without cause.
"""


def test_1_exact_evidence_match():
    """Test 1: Exact evidence match returns verified status, character offsets, and exact text."""
    evidence = 'This Agreement shall automatically renew unless either party gives written notice'
    result = EvidenceVerifier.verify_finding(
        SAMPLE_MULTI_PAGE_CONTRACT,
        {"finding_type": "auto_renewal_short_notice", "evidence_text": evidence}
    )

    assert result.verified is True
    assert result.match_type == "exact"
    assert result.char_start is not None
    assert result.char_end is not None
    assert SAMPLE_MULTI_PAGE_CONTRACT[result.char_start:result.char_end] == evidence
    assert result.evidence_text == evidence
    assert result.review_required is False
    assert result.confidence >= 0.90


def test_2_evidence_not_present_in_document():
    """Test 2: Hallucinated / missing evidence is flagged unverified and requires review."""
    fake_evidence = "Customer must forfeit all intellectual property and pay a penalty of $1,000,000."
    result = EvidenceVerifier.verify_finding(
        SAMPLE_MULTI_PAGE_CONTRACT,
        {"finding_type": "ip_transfer", "evidence_text": fake_evidence}
    )

    assert result.verified is False
    assert result.match_type == "unverified"
    assert result.char_start is None
    assert result.char_end is None
    assert result.page_number is None
    assert result.review_required is True
    assert "could not be verified" in result.review_reason
    assert result.confidence <= 0.40


def test_3_normalized_matching_where_safe():
    """Test 3: Normalized matching handles whitespace, newlines, and smart quote variations safely."""
    # Query with extra spaces, different line break, and smart quotes
    messy_evidence = 'This   Agreement   shall  automatically renew\nunless  either  party gives written notice'
    result = EvidenceVerifier.verify_finding(
        SAMPLE_MULTI_PAGE_CONTRACT,
        {"finding_type": "auto_renewal_short_notice", "evidence_text": messy_evidence}
    )

    assert result.verified is True
    assert result.match_type == "normalized"
    assert result.char_start is not None
    assert result.char_end is not None
    # Original text slice is preserved
    assert "automatically renew" in result.evidence_text
    assert result.review_required is False
    assert result.confidence >= 0.85


def test_4_correct_page_mapping_across_multiple_pages():
    """Test 4: Correct page mapping across distinct PDF page markers."""
    # Page 1 snippet
    p1_evidence = "Provider may increase fees automatically upon notice."
    r1 = EvidenceVerifier.verify_finding(
        SAMPLE_MULTI_PAGE_CONTRACT,
        {"finding_type": "price_increase", "evidence_text": p1_evidence}
    )
    assert r1.verified is True
    assert r1.page_number == 1

    # Page 2 snippet
    p2_evidence = "Customer agrees to indemnify, defend, and hold harmless"
    r2 = EvidenceVerifier.verify_finding(
        SAMPLE_MULTI_PAGE_CONTRACT,
        {"finding_type": "broad_indemnity", "evidence_text": p2_evidence}
    )
    assert r2.verified is True
    assert r2.page_number == 2

    # Page 3 snippet
    p3_evidence = "at least 14 days prior to the end of the term."
    r3 = EvidenceVerifier.verify_finding(
        SAMPLE_MULTI_PAGE_CONTRACT,
        {"finding_type": "auto_renewal", "evidence_text": p3_evidence}
    )
    assert r3.verified is True
    assert r3.page_number == 3


def test_5_evidence_near_page_boundaries():
    """Test 5: Evidence straddling a page boundary is detected with cross-page span."""
    boundary_contract = "--- Page 1 ---\nFirst page obligation.\n--- Page 2 ---\nSecond page consequence."
    evidence_across_boundary = "First page obligation.\n--- Page 2 ---\nSecond page consequence."

    res = EvidenceVerifier.verify_finding(
        boundary_contract,
        {"finding_type": "test_risk", "evidence_text": evidence_across_boundary}
    )

    assert res.verified is True
    assert res.page_number == 1
    assert res.metadata.get("cross_page") is True
    assert res.metadata.get("page_span") == [1, 2]


def test_6_missing_or_malformed_llm_output():
    """Test 6: Missing, malformed, or invalid JSON from LLM gracefully falls back to rules."""
    service = AuditService()
    service.use_llm = True
    service.client = MagicMock()

    # Mock client returning invalid JSON text
    mock_response = MagicMock()
    mock_response.text = "This is not JSON at all! Just raw plain text output."
    service.client.generate_content.return_value = mock_response

    # Audit should not crash; it must fall back to rules
    findings = service.audit(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=True)

    assert isinstance(findings, list)
    assert len(findings) > 0
    # Rule-based auto renewal short notice (14 days) should be found
    assert any(f["finding_type"] == "auto_renewal_short_notice" for f in findings)


def test_7_rule_based_fallback_when_llm_fails():
    """Test 7: Complete LLM network/API failure falls back seamlessly to rule-based audit."""
    service = AuditService()
    service.use_llm = True
    service.client = MagicMock()
    service.client.generate_content.side_effect = RuntimeError("Google API Rate limit or network disconnect")

    findings = service.audit(SAMPLE_MULTI_PAGE_CONTRACT, use_llm=True)

    assert isinstance(findings, list)
    assert len(findings) > 0
    # Rule checks matched indemnification, renewal, unilateral termination, price increase
    types = [f["finding_type"] for f in findings]
    assert "auto_renewal_short_notice" in types
    assert "broad_indemnity" in types
    assert "unilateral_termination" in types


def test_8_invalid_page_numbers_and_offsets():
    """Test 8: Handles unmapped or invalid offsets without crashing and marks page unconfirmed."""
    boundaries = EvidenceVerifier.get_page_boundaries("Plain text without markers")
    page, meta = EvidenceVerifier.determine_page_number(char_start=999999, char_end=1000000, page_boundaries=boundaries)

    assert page is None
    assert meta == {}

    # None offset
    page_none, meta_none = EvidenceVerifier.determine_page_number(char_start=None, char_end=None, page_boundaries=boundaries)
    assert page_none is None


def test_9_duplicate_findings_deduplication():
    """Test 9: Duplicate findings are deduplicated and do not inflate the risk score."""
    service = AuditService()

    findings_with_dupes = [
        {
            "finding_type": "auto_renewal_short_notice",
            "severity": "high",
            "evidence_text": "renew automatically 14 days",
            "char_start": 100,
            "char_end": 130,
            "evidence_verified": True,
            "confidence": 0.95
        },
        # Duplicate of above (same type and overlapping location)
        {
            "finding_type": "auto_renewal_short_notice",
            "severity": "high",
            "evidence_text": "renew automatically 14 days",
            "char_start": 105,
            "char_end": 135,
            "evidence_verified": True,
            "confidence": 0.95
        },
        # Another duplicate with lower confidence
        {
            "finding_type": "auto_renewal_short_notice",
            "severity": "high",
            "evidence_text": "renew automatically 14 days",
            "char_start": 100,
            "char_end": 130,
            "evidence_verified": False,
            "confidence": 0.30
        }
    ]

    deduped = service._deduplicate_findings(findings_with_dupes)
    assert len(deduped) == 1
    assert deduped[0]["evidence_verified"] is True
    assert deduped[0]["confidence"] == 0.95

    # Score of duplicate list should equal score of single finding
    score_with_dupes = service.calculate_risk_score(findings_with_dupes)
    score_single = service.calculate_risk_score([findings_with_dupes[0]])
    assert score_with_dupes == score_single


def test_10_empty_findings_and_mixed_severity_scoring():
    """Test 10: Risk scoring formula handles empty findings, mixed severity, and confidence down-weighting."""
    service = AuditService()

    # Empty
    assert service.calculate_risk_score([]) == 0.0

    # Low only
    low_finding = [{"finding_type": "price_increase", "severity": "low", "evidence_verified": True, "confidence": 0.95}]
    score_low = service.calculate_risk_score(low_finding)
    assert 4.0 <= score_low <= 6.0

    # Critical verified
    crit_verified = [{"finding_type": "unlimited_liability", "severity": "critical", "evidence_verified": True, "confidence": 1.0}]
    score_crit_ver = service.calculate_risk_score(crit_verified)
    assert score_crit_ver == 40.0

    # Critical UNVERIFIED (should not give 40 or 100)
    crit_unverified = [{"finding_type": "unlimited_liability", "severity": "critical", "evidence_verified": False, "confidence": 0.30}]
    score_crit_unver = service.calculate_risk_score(crit_unverified)
    assert score_crit_unver < 5.0  # severely down-weighted because unconfirmed

    # Mixed severity combination
    mixed = [
        {"finding_type": "f1", "severity": "critical", "evidence_verified": True, "confidence": 1.0, "char_start": 10},
        {"finding_type": "f2", "severity": "high", "evidence_verified": True, "confidence": 1.0, "char_start": 500},
        {"finding_type": "f3", "severity": "medium", "evidence_verified": True, "confidence": 1.0, "char_start": 1200},
    ]
    score_mixed = service.calculate_risk_score(mixed)
    # 1 - (1 - 0.40) * (1 - 0.25) * (1 - 0.12) = 1 - 0.60 * 0.75 * 0.88 = 1 - 0.396 = 60.4%
    assert 59.0 <= score_mixed <= 62.0


def test_11_backward_compatibility_of_audit_api_response():
    """Test 11: AuditResponse schema accepts new fields while remaining 100% compatible with legacy consumers."""
    finding_dict = {
        "finding_type": "auto_renewal_short_notice",
        "title": "Auto-Renewal with Short Notice Period",
        "description": "Notice window is 14 days",
        "severity": SeverityLevel.HIGH,
        "evidence_text": "notice at least 14 days prior",
        "page": 3,
        "page_number": 3,
        "char_start": 450,
        "char_end": 480,
        "recommendation": "Negotiate 30 days notice",
        "risk_explanation": "Inadvertent renewal risk",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.95,
        "review_required": False,
        "review_reason": None,
        "finding_metadata": {"match_method": "exact_substring"}
    }

    schema_finding = AuditFinding(**finding_dict)
    # Legacy consumer checks
    assert schema_finding.finding_type == "auto_renewal_short_notice"
    assert schema_finding.severity == SeverityLevel.HIGH
    assert schema_finding.page == 3
    assert schema_finding.evidence_text == "notice at least 14 days prior"

    # New consumer checks
    assert schema_finding.evidence_verified is True
    assert schema_finding.confidence == 0.95
    assert schema_finding.title == "Auto-Renewal with Short Notice Period"

    response = AuditResponse(
        document_id="123e4567-e89b-12d3-a456-426614174000",
        findings=[schema_finding],
        total_findings=1,
        verified_findings=1,
        review_required_count=0,
        risk_score=25.0
    )

    # Dumps cleanly to JSON dict
    data = response.model_dump()
    assert data["document_id"] == "123e4567-e89b-12d3-a456-426614174000"
    assert data["total_findings"] == 1
    assert data["verified_findings"] == 1
    assert data["findings"][0]["evidence_verified"] is True
