"""Unit tests for duplicate risk detection, consolidation, severity handling, and score stability"""
import pytest
from app.services.risk_consolidator import RiskConsolidator
from app.services.audit_service import AuditService
from app.models.schemas import AuditFinding as AuditFindingSchema, AuditResponse
from app.models.document import SeverityLevel


def test_1_identical_findings_identical_evidence():
    """Test 1: Identical findings with identical evidence must be consolidated into one primary finding."""
    f1 = {
        "finding_type": "unlimited_liability",
        "title": "Unlimited Liability Exposure",
        "description": "Liability is completely uncapped for vendor breaches.",
        "severity": "high",
        "evidence_text": "In no event shall Vendor's total liability be subject to any cap or limitation.",
        "page_number": 2,
        "char_start": 300,
        "char_end": 378,
        "recommendation": "Negotiate a 12-month fees cap.",
        "risk_explanation": "Exposes company to catastrophic financial liability.",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.95,
        "review_required": False,
        "finding_metadata": {"rule_id": "rule_unlimited_liability"}
    }
    f2 = {
        "finding_type": "unlimited_liability",
        "title": "Unlimited Liability Exposure",
        "description": "Liability is completely uncapped for vendor breaches.",
        "severity": "high",
        "evidence_text": "In no event shall Vendor's total liability be subject to any cap or limitation.",
        "page_number": 2,
        "char_start": 300,
        "char_end": 378,
        "recommendation": "Negotiate a 12-month fees cap.",
        "risk_explanation": "Exposes company to catastrophic financial liability.",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.95,
        "review_required": False,
        "finding_metadata": {"rule_id": "rule_unlimited_liability_v2"}
    }

    consolidated = RiskConsolidator.consolidate_findings([f1, f2])
    assert len(consolidated) == 1
    c = consolidated[0]
    assert c["finding_type"] == "unlimited_liability"
    assert c["severity"] == "high"
    assert c["char_start"] == 300
    assert c["char_end"] == 378
    assert c["page_number"] == 2
    assert c["finding_metadata"]["consolidated"] is True
    assert c["finding_metadata"]["consolidation_count"] == 2


def test_2_same_clause_different_risk_titles():
    """Test 2: Same clause detected under different risk titles/aliases should consolidate."""
    f1 = {
        "finding_type": "unlimited_liability",
        "title": "Unlimited Liability Exposure",
        "description": "Liability clause contains no monetary ceiling.",
        "severity": "high",
        "evidence_text": "Vendor shall defend and indemnify Customer against all claims without limitation of liability.",
        "page_number": 3,
        "char_start": 800,
        "char_end": 894,
        "recommendation": "Add a mutual liability cap equal to fees paid.",
        "risk_explanation": "No cap on liability.",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.90,
    }
    f2 = {
        "finding_type": "broad_indemnity",
        "title": "Overly Broad Indemnification Obligations",
        "description": "Indemnification obligation without liability limits.",
        "severity": "medium",
        "evidence_text": "Vendor shall defend and indemnify Customer against all claims without limitation of liability.",
        "page_number": 3,
        "char_start": 800,
        "char_end": 894,
        "recommendation": "Exclude indirect and consequential damages.",
        "risk_explanation": "Broad defense obligation without limitation.",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.85,
    }

    consolidated = RiskConsolidator.consolidate_findings([f1, f2])
    assert len(consolidated) == 1
    c = consolidated[0]
    assert c["finding_metadata"]["consolidated"] is True
    assert c["finding_metadata"]["consolidation_count"] == 2
    assert "unlimited_liability" in c["finding_metadata"]["original_finding_types"]
    assert "broad_indemnity" in c["finding_metadata"]["original_finding_types"]
    # Recommendations should be consolidated
    assert "mutual liability cap" in c["recommendation"]
    assert "consequential damages" in c["recommendation"]


def test_3_same_risk_type_on_two_different_clauses():
    """Test 3: Same risk type on two distinct clauses must NOT be merged; must remain separate."""
    f1 = {
        "finding_type": "auto_renewal_short_notice",
        "title": "Auto-Renewal with Short Notice Period",
        "description": "Section 2 renewal requires 10 days notice.",
        "severity": "medium",
        "evidence_text": "Term automatically renews unless notice given 10 days prior.",
        "page_number": 1,
        "char_start": 120,
        "char_end": 180,
        "recommendation": "Extend to 60 days.",
        "evidence_verified": True,
        "confidence": 0.90,
    }
    f2 = {
        "finding_type": "auto_renewal_short_notice",
        "title": "Auto-Renewal with Short Notice Period",
        "description": "Section 14 maintenance automatically renews on 5 days notice.",
        "severity": "medium",
        "evidence_text": "Maintenance support renews automatically unless cancelled 5 days prior.",
        "page_number": 4,
        "char_start": 3200,
        "char_end": 3271,
        "recommendation": "Align maintenance renewal with master agreement.",
        "evidence_verified": True,
        "confidence": 0.90,
    }

    consolidated = RiskConsolidator.consolidate_findings([f1, f2])
    assert len(consolidated) == 2
    # Verify both separate clauses are preserved
    pages = {c["page_number"] for c in consolidated}
    assert pages == {1, 4}
    starts = {c["char_start"] for c in consolidated}
    assert starts == {120, 3200}


def test_4_overlapping_and_non_overlapping_character_offsets():
    """Test 4: Overlapping character offsets trigger consolidation; non-overlapping offsets do not."""
    # Pair A: Overlapping offsets on same risk
    f_ov1 = {
        "finding_type": "unilateral_termination",
        "evidence_text": "Company may terminate this agreement at any time without cause upon notice.",
        "char_start": 500,
        "char_end": 575,
        "severity": "high",
        "evidence_verified": True,
    }
    f_ov2 = {
        "finding_type": "unilateral_termination",
        "evidence_text": "terminate this agreement at any time without cause",
        "char_start": 513,
        "char_end": 563,
        "severity": "medium",
        "evidence_verified": True,
    }
    merged_ov = RiskConsolidator.consolidate_findings([f_ov1, f_ov2])
    assert len(merged_ov) == 1
    assert merged_ov[0]["char_start"] == 500  # primary preserved longer passage

    # Pair B: Non-overlapping offsets on same risk
    f_sep1 = {
        "finding_type": "unilateral_termination",
        "evidence_text": "Company may terminate without cause in Year 1.",
        "char_start": 500,
        "char_end": 546,
        "severity": "high",
        "evidence_verified": True,
    }
    f_sep2 = {
        "finding_type": "unilateral_termination",
        "evidence_text": "Customer may terminate only for incurable material insolvency.",
        "char_start": 1800,
        "char_end": 1863,
        "severity": "high",
        "evidence_verified": True,
    }
    separate = RiskConsolidator.consolidate_findings([f_sep1, f_sep2])
    assert len(separate) == 2


def test_5_verified_versus_unverified_evidence():
    """Test 5: When consolidating verified vs unverified duplicate, verified evidence is preferred."""
    unverified = {
        "finding_type": "automatic_price_increase",
        "title": "Automatic Price Increase",
        "description": "Prices increase automatically.",
        "severity": "medium",
        "evidence_text": "Prices increase by 15% every year automatically",
        "page_number": None,
        "char_start": None,
        "char_end": None,
        "evidence_verified": False,
        "evidence_match_type": "unverified",
        "confidence": 0.20,
        "review_required": True,
        "review_reason": "Not verified in source text",
    }
    verified = {
        "finding_type": "automatic_price_increase",
        "title": "Uncapped Automatic Price Increase",
        "description": "Prices increase each year without cap.",
        "severity": "medium",
        "evidence_text": "Prices shall increase by 15% on each anniversary of the Effective Date.",
        "page_number": 2,
        "char_start": 950,
        "char_end": 1022,
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.95,
        "review_required": False,
        "review_reason": None,
    }

    consolidated = RiskConsolidator.consolidate_findings([unverified, verified])
    assert len(consolidated) == 1
    c = consolidated[0]
    assert c["evidence_verified"] is True
    assert c["evidence_match_type"] == "exact"
    assert c["page_number"] == 2
    assert c["char_start"] == 950
    assert c["char_end"] == 1022
    assert c["confidence"] == 0.95
    assert c["review_required"] is False


def test_6_different_risks_supported_by_same_clause():
    """Test 6: Distinct legal risks on the same clause must NOT be merged."""
    # A single sentence assigns IP and imposes non-compete
    shared_text = "Employee hereby assigns all worldwide patents and agrees not to engage in competing business for 3 years."
    f_ip = {
        "finding_type": "ip_transfer",
        "title": "Broad Intellectual Property Assignment",
        "description": "Employee assigns all patents.",
        "severity": "high",
        "evidence_text": shared_text,
        "char_start": 400,
        "char_end": 506,
        "evidence_verified": True,
    }
    f_noncompete = {
        "finding_type": "non_compete_overreach",
        "title": "Overly Restrictive Non-Compete",
        "description": "Restricts post-termination employment for 3 years.",
        "severity": "high",
        "evidence_text": shared_text,
        "char_start": 400,
        "char_end": 506,
        "evidence_verified": True,
    }

    consolidated = RiskConsolidator.consolidate_findings([f_ip, f_noncompete])
    assert len(consolidated) == 2
    types = {c["finding_type"] for c in consolidated}
    assert types == {"ip_transfer", "non_compete_overreach"}


def test_7_severity_selection_during_consolidation():
    """Test 7: Severity selection preserves maximum evaluated severity and documents justification."""
    f_low = {
        "finding_type": "unfavorable_jurisdiction",
        "severity": "low",
        "evidence_text": "Governing law shall be the laws of England and Wales.",
        "char_start": 600,
        "char_end": 653,
        "evidence_verified": True,
    }
    f_high = {
        "finding_type": "unfavorable_jurisdiction",
        "severity": "high",
        "evidence_text": "Governing law shall be the laws of England and Wales.",
        "char_start": 600,
        "char_end": 653,
        "evidence_verified": True,
    }
    f_med = {
        "finding_type": "unfavorable_jurisdiction",
        "severity": "medium",
        "evidence_text": "Governing law shall be the laws of England and Wales.",
        "char_start": 600,
        "char_end": 653,
        "evidence_verified": True,
    }

    consolidated = RiskConsolidator.consolidate_findings([f_low, f_high, f_med])
    assert len(consolidated) == 1
    c = consolidated[0]
    assert c["severity"] == "high"
    assert "high" in c["finding_metadata"]["severity_justification"]
    assert c["finding_metadata"]["original_severities"] == ["low", "high", "medium"]


def test_8_duplicate_findings_not_inflating_risk_score():
    """Test 8: Risk score remains identical whether duplicates are present or not."""
    service = AuditService()

    base_finding = {
        "finding_type": "unlimited_liability",
        "title": "Unlimited Liability Exposure",
        "description": "Uncapped liability.",
        "severity": "critical",
        "evidence_text": "Liability shall be unlimited in all events.",
        "char_start": 100,
        "char_end": 142,
        "evidence_verified": True,
        "confidence": 0.95,
    }

    # Single finding score
    score_single = service.calculate_risk_score([base_finding])

    # Finding with 3 exact duplicate detections
    dup1 = dict(base_finding)
    dup2 = dict(base_finding)
    dup3 = dict(base_finding)

    score_with_duplicates = service.calculate_risk_score([base_finding, dup1, dup2, dup3])

    assert score_single == score_with_duplicates
    assert score_single > 0.0


def test_9_empty_findings_and_score_boundaries():
    """Test 9: Empty findings produce 0.0, and scores are strictly bounded in [0.0, 100.0]."""
    service = AuditService()

    # Empty
    assert service.calculate_risk_score([]) == 0.0

    # Many distinct severe risks
    findings = []
    for i in range(15):
        findings.append({
            "finding_type": f"unique_risk_{i}",
            "severity": "critical",
            "evidence_text": f"Evidence for unique clause {i}",
            "char_start": i * 200,
            "char_end": (i * 200) + 50,
            "evidence_verified": True,
            "confidence": 0.95,
        })

    score = service.calculate_risk_score(findings)
    assert 0.0 <= score <= 100.0
    # Approaching but bounded by 100
    assert score >= 90.0


def test_10_backward_compatibility_of_api_response():
    """Test 10: Consolidated findings serialize cleanly to existing Pydantic AuditResponse schema."""
    service = AuditService()
    findings = [
        {
            "finding_type": "broad_indemnity",
            "title": "Overly Broad Indemnification Obligations",
            "description": "Vendor indemnifies Customer.",
            "severity": "high",
            "evidence_text": "Vendor agrees to indemnify Customer for all claims.",
            "page_number": 1,
            "char_start": 50,
            "char_end": 102,
            "recommendation": "Limit indemnity to third-party IP claims.",
            "risk_explanation": "Too broad.",
            "evidence_verified": True,
            "evidence_match_type": "exact",
            "confidence": 0.95,
            "review_required": False,
            "finding_metadata": {"rule_id": "r1"}
        },
        {
            "finding_type": "broad_indemnity",
            "title": "Overly Broad Indemnification Obligations",
            "description": "Vendor indemnifies Customer against all losses.",
            "severity": "medium",
            "evidence_text": "Vendor agrees to indemnify Customer for all claims.",
            "page_number": 1,
            "char_start": 50,
            "char_end": 102,
            "recommendation": "Cap indemnity exposure.",
            "risk_explanation": "No cap.",
            "evidence_verified": True,
            "evidence_match_type": "exact",
            "confidence": 0.90,
            "review_required": False,
            "finding_metadata": {"rule_id": "r2"}
        }
    ]

    consolidated = service._deduplicate_findings(findings)
    assert len(consolidated) == 1
    c = consolidated[0]

    # Convert to schema
    schema_item = AuditFindingSchema(
        finding_type=c["finding_type"],
        title=c["title"],
        description=c["description"],
        severity=SeverityLevel(c["severity"]),
        evidence_text=c["evidence_text"],
        page=c["page_number"],
        page_number=c["page_number"],
        char_start=c["char_start"],
        char_end=c["char_end"],
        recommendation=c["recommendation"],
        risk_explanation=c["risk_explanation"],
        evidence_verified=c["evidence_verified"],
        evidence_match_type=c["evidence_match_type"],
        confidence=c["confidence"],
        review_required=c["review_required"],
        finding_metadata=c["finding_metadata"],
    )

    response = AuditResponse(
        document_id="123e4567-e89b-12d3-a456-426614174000",
        findings=[schema_item],
        total_findings=1,
        verified_findings=1,
        review_required_count=0,
        risk_score=service.calculate_risk_score(consolidated),
    )

    data = response.model_dump()
    assert data["total_findings"] == 1
    assert data["findings"][0]["severity"] == "high"
    assert data["findings"][0]["finding_metadata"]["consolidated"] is True
    assert data["findings"][0]["finding_metadata"]["consolidation_count"] == 2
