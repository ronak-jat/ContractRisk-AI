"""
Unit tests for Risk Severity Calibration Engine in ContractRisk AI.

Covers:
1. Short auto-renewal notice periods (calibrated by window length).
2. Short convenience-termination notice periods.
3. Governing law without evidence of actual disadvantage.
4. Broad indemnity with and without a liability cap.
5. Unlimited liability with relevant exclusions or safeguards.
6. Indefinite data retention (data_privacy_security).
7. Missing security-incident notification obligations.
8. Duplicate findings with conflicting severity assignments.
9. Evidence confidence not determining severity (decoupling).
10. Ambiguous clauses flagged for review.
11. Deterministic risk scores and duplicate-score stability.
12. Backward compatibility with existing API responses.
"""
import pytest
from app.services.severity_calibrator import SeverityCalibrator, ImpactCategory, SeverityLevelName
from app.services.risk_consolidator import RiskConsolidator
from app.services.audit_service import AuditService
from app.models.schemas import AuditFinding as AuditFindingSchema, AuditResponse
from app.models.document import SeverityLevel


def test_1_short_auto_renewal_notice_calibrated_by_window():
    """Test 1: Auto-renewal severity calibrated by notice duration."""
    # 5-day notice: compressed window, high probability of involuntary renewal
    f_short = {
        "finding_type": "auto_renewal_short_notice",
        "evidence_text": "Agreement automatically renews for 2-year terms unless notice is given 5 days prior.",
        "severity": "medium"
    }
    cal_short = SeverityCalibrator.calibrate_finding(f_short)
    assert cal_short["severity"] == "high"
    assert "5 days" in cal_short["severity_reason"]
    assert cal_short["impact_category"] == ImpactCategory.COMMERCIAL_TERMS

    # 20-day notice: moderate operational risk, context-dependent
    f_med = {
        "finding_type": "auto_renewal_short_notice",
        "evidence_text": "Agreement renews automatically unless written notice is given 20 days in advance.",
        "severity": "high"
    }
    cal_med = SeverityCalibrator.calibrate_finding(f_med)
    assert cal_med["severity"] == "medium"
    assert cal_med["context_dependent"] is True

    # 45-day notice: standard commercial window
    f_standard = {
        "finding_type": "auto_renewal_short_notice",
        "evidence_text": "Either party may prevent auto-renewal by giving written notice 45 days prior to expiration.",
        "severity": "high"
    }
    cal_std = SeverityCalibrator.calibrate_finding(f_standard)
    assert cal_std["severity"] == "low"
    assert cal_std["context_dependent"] is True


def test_2_short_convenience_termination_notice():
    """Test 2: Convenience termination notice duration dictates operational risk."""
    # Immediate termination: High operational disruption
    f_immediate = {
        "finding_type": "unilateral_termination",
        "evidence_text": "Customer may terminate this agreement at any time without prior notice.",
        "severity": "medium"
    }
    cal_imm = SeverityCalibrator.calibrate_finding(f_immediate)
    assert cal_imm["severity"] == "high"
    assert cal_imm["impact_category"] == ImpactCategory.OPERATIONAL_DISRUPTION

    # 15 days notice: Medium operational risk
    f_15 = {
        "finding_type": "convenience_termination",
        "evidence_text": "Either party may terminate for convenience upon 15 days written notice.",
        "severity": "high"
    }
    cal_15 = SeverityCalibrator.calibrate_finding(f_15)
    assert cal_15["severity"] == "medium"
    assert cal_15["context_dependent"] is True

    # 60 days notice: Low operational risk
    f_60 = {
        "finding_type": "convenience_termination",
        "evidence_text": "Either party may terminate for convenience upon 60 days prior written notice.",
        "severity": "medium"
    }
    cal_60 = SeverityCalibrator.calibrate_finding(f_60)
    assert cal_60["severity"] == "low"
    assert cal_60["context_dependent"] is True


def test_3_governing_law_without_actual_disadvantage():
    """Test 3: Neutral governing law is context-dependent and not automatically elevated to High/Critical."""
    f_delaware = {
        "finding_type": "unfavorable_jurisdiction",
        "evidence_text": "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.",
        "severity": "high"  # previously uncalibrated detection might have guessed high
    }
    calibrated = SeverityCalibrator.calibrate_finding(f_delaware)
    assert calibrated["severity"] == "low"
    assert calibrated["context_dependent"] is True
    assert calibrated["impact_category"] == ImpactCategory.COMPLIANCE_GOVERNANCE
    assert "Delaware" in calibrated["evidence_text"]
    assert "domicile" in calibrated["severity_reason"].lower()


def test_4_broad_indemnity_with_and_without_liability_cap():
    """Test 4: Broad indemnity is mitigated by an overall contractual liability cap."""
    contract_with_cap = """
    Section 8. Indemnification. Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages.
    Section 12. Limitation of Liability. In no event shall either party's aggregate liability exceed the total fees paid during the prior 12 months.
    """
    f_indemnity = {
        "finding_type": "broad_indemnity",
        "evidence_text": "Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages.",
        "severity": "critical"
    }

    # Case A: Contract contains overall liability cap -> calibrated down to medium
    cal_with_cap = SeverityCalibrator.calibrate_finding(f_indemnity, contract_text=contract_with_cap)
    assert cal_with_cap["severity"] == "medium"
    assert "liability cap" in cal_with_cap["severity_reason"].lower()
    assert cal_with_cap["impact_category"] == ImpactCategory.FINANCIAL_EXPOSURE

    # Case B: Contract lacks liability cap and is expressly uncapped -> critical
    contract_uncapped = """
    Supplier shall indemnify Customer against any and all claims without limitation or cap.
    """
    f_uncapped = {
        "finding_type": "broad_indemnity",
        "evidence_text": "Supplier shall indemnify Customer against any and all claims without limitation or cap.",
        "severity": "medium"
    }
    cal_uncapped = SeverityCalibrator.calibrate_finding(f_uncapped, contract_text=contract_uncapped)
    assert cal_uncapped["severity"] == "critical"
    assert "uncapped" in cal_uncapped["severity_reason"].lower()


def test_5_unlimited_liability_with_exclusions_or_safeguards():
    """Test 5: Standard carve-outs from liability caps are not treated as pure unlimited direct liability."""
    contract_with_carveout = """
    Section 9. Limitation of Liability. Each party's total aggregate liability shall not exceed $1,000,000.
    The limitations in this Section 9 shall not apply to liability resulting from gross negligence, willful misconduct, or breach of confidentiality.
    """
    f_carveout = {
        "finding_type": "unlimited_liability",
        "evidence_text": "The limitations in this Section 9 shall not apply to liability resulting from gross negligence, willful misconduct, or breach of confidentiality.",
        "severity": "critical"
    }

    # Should be calibrated down to medium with explanation of customary carve-outs
    cal_carveout = SeverityCalibrator.calibrate_finding(f_carveout, contract_text=contract_with_carveout)
    assert cal_carveout["severity"] == "medium"
    assert "customary exclusions" in cal_carveout["severity_reason"].lower()
    assert cal_carveout["context_dependent"] is True

    # Pure unlimited direct liability without cap -> critical
    contract_raw = "In no event shall liability be subject to any limit or cap whatsoever."
    f_pure = {
        "finding_type": "unlimited_liability",
        "evidence_text": "In no event shall liability be subject to any limit or cap whatsoever.",
        "severity": "high"
    }
    cal_pure = SeverityCalibrator.calibrate_finding(f_pure, contract_text=contract_raw)
    assert cal_pure["severity"] == "critical"


def test_6_indefinite_data_retention():
    """Test 6: Indefinite personal data retention is classified under data_privacy_security as High severity."""
    f_retention = {
        "finding_type": "data_retention_risk",
        "evidence_text": "Company may retain personal data and customer information indefinitely without time limit.",
        "severity": "medium"
    }
    calibrated = SeverityCalibrator.calibrate_finding(f_retention)
    assert calibrated["severity"] == "high"
    assert calibrated["impact_category"] == ImpactCategory.DATA_PRIVACY_SECURITY
    assert "personal data" in calibrated["severity_reason"].lower()
    assert "gdpr" in calibrated["severity_reason"].lower()


def test_7_missing_security_incident_notification():
    """Test 7: Missing or vague security incident notification is tracked as a distinct data_privacy_security risk."""
    f_security = {
        "finding_type": "security_incident_notification",
        "evidence_text": "Vendor shall notify Customer promptly of any confirmed security incident or data breach.",
        "severity": "medium"
    }
    calibrated = SeverityCalibrator.calibrate_finding(f_security)
    assert calibrated["severity"] in ("medium", "high")
    assert calibrated["impact_category"] == ImpactCategory.DATA_PRIVACY_SECURITY
    assert "72 hours" in calibrated["severity_reason"] or "24" in calibrated["severity_reason"]


def test_8_duplicate_findings_with_conflicting_severity():
    """Test 8: Conflicting duplicate severities (e.g. Low vs Critical) reconcile without blind Critical escalation."""
    # Two detectors identified the same clause; one claimed Critical, another evaluated Low with safeguards
    f_detector1 = {
        "finding_type": "unlimited_liability",
        "severity": "critical",
        "evidence_text": "Neither party limits liability for breach of confidentiality.",
        "char_start": 400,
        "char_end": 462,
        "evidence_verified": True,
        "finding_metadata": {"detector": "keyword_rule"}
    }
    f_detector2 = {
        "finding_type": "unlimited_liability",
        "severity": "low",
        "evidence_text": "Neither party limits liability for breach of confidentiality.",
        "char_start": 400,
        "char_end": 462,
        "evidence_verified": True,
        "context_dependent": True,
        "finding_metadata": {"has_safeguards": True, "detector": "context_evaluator"}
    }

    consolidated = RiskConsolidator.consolidate_findings([f_detector1, f_detector2])
    assert len(consolidated) == 1
    c = consolidated[0]

    # Must NOT blindly escalate to Critical; reconciles to High and flags review
    assert c["severity"] == "high"
    assert c["review_required"] is True
    assert "contradictory" in c["severity_reason"].lower()
    assert c["finding_metadata"]["original_severities"] == ["critical", "low"]


def test_9_evidence_confidence_not_determining_severity():
    """Test 9: Evidence confidence is decoupled from legal severity."""
    # Scenario A: High confidence (0.98 verbatim match) of a Low-severity governing law clause
    f_law = {
        "finding_type": "unfavorable_jurisdiction",
        "severity": "low",
        "confidence": 0.98,
        "evidence_verified": True,
        "evidence_text": "Governed by the laws of England and Wales."
    }
    cal_law = SeverityCalibrator.calibrate_finding(f_law)
    assert cal_law["severity"] == "low"
    assert cal_law["evidence_confidence"] == 0.98
    # High confidence did NOT inflate severity to High/Critical

    # Scenario B: Low confidence (0.25 unverified) of a Critical unlimited liability clause
    f_unlim = {
        "finding_type": "unlimited_liability",
        "severity": "critical",
        "confidence": 0.25,
        "evidence_verified": False,
        "review_required": True,
        "evidence_text": "Strictly uncapped liability for all damages whatsoever."
    }
    cal_unlim = SeverityCalibrator.calibrate_finding(f_unlim)
    assert cal_unlim["severity"] == "critical"
    assert cal_unlim["evidence_confidence"] == 0.25
    assert cal_unlim["review_required"] is True
    # Low confidence did NOT demote catastrophic legal severity, but preserved review flag


def test_10_ambiguous_clause_flagged_for_review():
    """Test 10: Clause with contradictory standards is flagged with review_required and context_dependent."""
    f_ambig = {
        "finding_type": "unilateral_termination",
        "evidence_text": "Party may terminate in its sole discretion without liability, subject to mutual agreement in good faith.",
        "severity": "medium"
    }
    calibrated = SeverityCalibrator.calibrate_finding(f_ambig)
    assert calibrated["review_required"] is True
    assert calibrated["context_dependent"] is True
    assert "human review" in calibrated["severity_reason"].lower() or "review" in (calibrated.get("review_reason") or "").lower()


def test_11_deterministic_risk_scores_and_duplicate_stability():
    """Test 11: Risk score is deterministic, strictly in [0, 100], and stable across duplicate detections."""
    service = AuditService()

    base_finding = {
        "finding_type": "broad_indemnity",
        "title": "Overly Broad Indemnification Obligations",
        "description": "Broad indemnification obligation.",
        "severity": "high",
        "evidence_text": "Vendor agrees to defend and indemnify Customer against all claims.",
        "char_start": 300,
        "char_end": 365,
        "evidence_verified": True,
        "confidence": 0.90
    }

    # Score of 1 finding
    score_single = service.calculate_risk_score([base_finding])
    assert 0.0 <= score_single <= 100.0

    # Score of 3 duplicate detections of the same finding
    dup1 = dict(base_finding)
    dup2 = dict(base_finding)
    dup3 = dict(base_finding)

    score_duplicated = service.calculate_risk_score([dup1, dup2, dup3])
    # Must be identical: duplicate detections must NOT artificially inflate the score
    assert score_duplicated == score_single


def test_12_backward_compatibility_with_existing_api_response():
    """Test 12: AuditFinding and AuditResponse schemas accept and serialize new fields without breaking."""
    finding_dict = {
        "finding_type": "auto_renewal_short_notice",
        "title": "Auto-Renewal with Short Notice Period",
        "description": "Auto-renewal with 10 days notice",
        "severity": SeverityLevel.HIGH,
        "evidence_text": "Agreement renews automatically unless notice is given 10 days prior.",
        "page": 1,
        "page_number": 1,
        "char_start": 100,
        "char_end": 169,
        "recommendation": "Extend notice window to 60 days.",
        "risk_explanation": "Short window increases renewal risk.",
        "evidence_verified": True,
        "evidence_match_type": "exact",
        "confidence": 0.95,
        "review_required": False,
        "severity_reason": "Notice period of 10 days provides an unreasonably short window.",
        "impact_category": "commercial_terms",
        "context_dependent": False,
        "evidence_confidence": 0.95,
        "finding_metadata": {"rule_id": "rule_auto_renew"}
    }

    # Validate against Pydantic schema
    finding_schema = AuditFindingSchema(**finding_dict)
    assert finding_schema.severity == SeverityLevel.HIGH
    assert finding_schema.severity_reason == "Notice period of 10 days provides an unreasonably short window."
    assert finding_schema.impact_category == "commercial_terms"
    assert finding_schema.context_dependent is False
    assert finding_schema.evidence_confidence == 0.95

    # Validate full response schema
    response_schema = AuditResponse(
        document_id="00000000-0000-0000-0000-000000000001",
        findings=[finding_schema],
        total_findings=1,
        verified_findings=1,
        review_required_count=0,
        risk_score=24.0
    )

    dumped = response_schema.model_dump()
    assert dumped["document_id"] == "00000000-0000-0000-0000-000000000001"
    assert len(dumped["findings"]) == 1
    assert dumped["findings"][0]["severity_reason"] == "Notice period of 10 days provides an unreasonably short window."
    assert dumped["findings"][0]["evidence_confidence"] == 0.95
