"""Regression tests for ContractRisk AI's classification reliability and risk analysis accuracy"""
import pytest
from app.models.schemas import (
    ContractType,
    ContractClassificationResult,
    SecondaryClassification,
    AuditResponse,
    AuditFinding
)
from app.services.contract_classifier import ContractClassifier
from app.services.audit_service import AuditService
from app.services.severity_calibrator import SeverityCalibrator


def test_1_service_agreement_with_confidentiality_and_ip_not_nda_or_licensing():
    """
    Test 1: A service agreement with standard confidentiality and IP clauses
    is not automatically classified as an NDA or licensing agreement.
    """
    contract_text = """MASTER SERVICES AGREEMENT
This Master Services Agreement ("Agreement") is entered into by TechSolutions LLC ("Provider") and Enterprise Inc ("Customer").

1. Scope of Services. Provider shall perform software engineering and technical consulting services as described in Statements of Work.
2. Service Fees. Customer shall pay invoices for services within thirty (30) days of receipt.
3. Term and Termination. This Agreement shall remain in effect for one (1) year unless terminated for material breach.

4. Confidentiality. Each party agrees that all Confidential Information received from the Disclosing Party shall be held in confidence,
used solely for performing services under this Agreement, and not disclosed to third parties.

5. Intellectual Property. Customer shall own all work product and deliverables created under this Agreement.
Provider retains all right, title, and interest in its pre-existing materials, and grants Customer a non-exclusive license to use such materials with the deliverables.

6. Miscellaneous. This Agreement constitutes the entire understanding between the parties.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(contract_text)

    # Must be primary service agreement
    assert result.contract_type == ContractType.SERVICE.value
    assert result.confidence >= 0.85

    # Standard ancillary clauses must NOT create false secondary classifications
    assert result.secondary_types == []
    assert result.secondary_classifications == []
    assert ContractType.NDA.value not in result.secondary_types
    assert ContractType.LICENSING.value not in result.secondary_types
    assert result.review_required is False
    assert "service" in result.reasoning.lower()


def test_2_genuine_mixed_purpose_agreement_detected_with_evidence():
    """
    Test 2: A genuine mixed-purpose agreement with co-titling or substantive secondary
    signals is correctly recognized with secondary classification evidence and confidence.
    """
    mixed_text = """MASTER SERVICES AND INTELLECTUAL PROPERTY LICENSING AGREEMENT
This Agreement is entered into by Platform Systems ("Provider") and Corporate Client ("Customer").

1. Professional Services. Provider shall provide implementation and managed services.
2. Grant of License. Provider grants Customer a non-exclusive, non-transferable software license to use Provider's proprietary AI analytics platform.
3. License Fees and Royalties. Customer shall pay license royalties based on active user seats.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(mixed_text)

    assert result.contract_type in (ContractType.SERVICE.value, ContractType.LICENSING.value)
    # Licensing must be captured as secondary (or service if licensing primary)
    assert len(result.secondary_types) >= 1
    assert len(result.secondary_classifications) >= 1

    sec = result.secondary_classifications[0]
    assert sec.contract_type in (ContractType.LICENSING.value, ContractType.SERVICE.value)
    assert sec.confidence >= 0.80
    assert sec.evidence_text is not None
    assert result.review_required is True


def test_3_indian_governing_law_alone_not_flagged_as_unfavorable():
    """
    Test 3: A contract governed by Indian law alone is not automatically flagged as unfavorable
    simply because it designates India; evaluated as Low severity, context-dependent.
    """
    contract_text = """GOVERNING LAW AND DISPUTE RESOLUTION
This Agreement shall be governed by and construed in accordance with the laws of India.
The courts of New Delhi shall have jurisdiction to settle any disputes arising out of this Agreement.
"""
    service = AuditService()
    findings = service.audit_with_rules(contract_text)

    gov_findings = [f for f in findings if f.get("finding_type") == "unfavorable_jurisdiction"]
    assert len(gov_findings) == 1
    f = gov_findings[0]

    # Must be Low severity and labeled context-dependent
    assert f["severity"] == "low"
    assert f["context_dependent"] is True
    # Must NOT claim India is inherently disadvantageous
    assert f["finding_metadata"]["is_unfavorable"] is False
    assert "Disadvantage" not in f["title"]
    assert "Context-Dependent" in f["title"]
    # Explains missing information without inventing facts
    assert "missing context" in f["risk_explanation"].lower() or "unknown" in f["risk_explanation"].lower()


def test_4_governing_law_distinguishes_law_jurisdiction_and_arbitration():
    """
    Test 4: Clause analysis evaluates governing law, jurisdiction/venue, and arbitration
    as distinct legal concepts and tracks them in metadata.
    """
    contract_text = """DISPUTE RESOLUTION CLAUSE
1. Governing Law. This Agreement shall be governed by the laws of India.
2. Jurisdiction. The courts in Mumbai shall have exclusive jurisdiction over legal proceedings.
3. Arbitration. Any dispute shall be submitted to arbitration in Singapore under SIAC arbitration rules.
"""
    service = AuditService()
    findings = service.audit_with_rules(contract_text)

    gov_findings = [f for f in findings if f.get("finding_type") == "unfavorable_jurisdiction"]
    assert len(gov_findings) >= 1
    f = gov_findings[0]

    concepts = f["finding_metadata"].get("identified_concepts", [])
    assert "governing law" in concepts
    assert "jurisdiction / venue" in concepts
    assert "arbitration / dispute resolution" in concepts


def test_5_missing_security_incident_notification_without_universal_gdpr_assertion():
    """
    Test 5: Missing security incident notification is detected in data-handling contracts
    without incorrectly asserting universal statutory GDPR applicability.
    """
    data_contract = """CLOUD HOSTING AND CUSTOMER DATA SERVICES AGREEMENT
Provider shall store and process customer data on behalf of Customer.
Provider shall implement physical and logical security safeguards to protect customer data.
"""
    service = AuditService()
    findings = service.audit_with_rules(data_contract)

    sec_findings = [f for f in findings if f.get("finding_type") == "security_incident_notification"]
    assert len(sec_findings) == 1
    f = sec_findings[0]

    assert f["finding_metadata"]["notification_tier"] == "no_obligation"
    assert f["finding_metadata"]["has_deadline"] is False
    # Avoids claiming universal 72-hour statutory mandate on all commercial vendors
    explanation = f["risk_explanation"].lower()
    assert "supervisory" in explanation or "regulatory reporting" in explanation or "target" in explanation
    # Presents 24-72 hours as a recommended contractual negotiation target
    assert ("24–72" in f["risk_explanation"] or "24-72" in f["risk_explanation"]) and "hour" in f["risk_explanation"].lower()
    assert "target" in f["risk_explanation"].lower() or "target" in f["recommendation"].lower()


def test_6_security_incident_notification_defined_deadline_vs_no_deadline():
    """
    Test 6: A defined notification deadline (e.g. 24-72 hours) is distinguished
    from an obligation without a defined deadline (e.g. 'promptly').
    """
    contract_vague = """DATA PROTECTION AND INCIDENT REPORTING
Provider shall notify Customer promptly of any confirmed security incident or data breach affecting customer data.
"""
    contract_defined = """DATA PROTECTION AND INCIDENT REPORTING
Provider shall notify Customer in writing within 48 hours of discovering any security incident or data breach.
"""
    service = AuditService()

    # Vague obligation without deadline
    findings_vague = service.audit_with_rules(contract_vague)
    f_vague = next(f for f in findings_vague if f["finding_type"] == "security_incident_notification")
    assert f_vague["finding_metadata"]["notification_tier"] == "obligation_without_deadline"
    assert f_vague["finding_metadata"]["has_deadline"] is False
    assert f_vague["severity"] == "medium"
    assert "Without Defined Deadline" in f_vague["title"]

    # Defined obligation with deadline
    findings_defined = service.audit_with_rules(contract_defined)
    f_defined = next(f for f in findings_defined if f["finding_type"] == "security_incident_notification")
    assert f_defined["finding_metadata"]["notification_tier"] == "obligation_with_deadline"
    assert f_defined["finding_metadata"]["has_deadline"] is True
    assert "48 hours" in f_defined["finding_metadata"]["deadline"]
    assert f_defined["severity"] == "low"
    assert "With Defined Deadline" in f_defined["title"]


def test_7_broad_indemnity_evidence_based_scope_and_no_unsupported_cap_assertions():
    """
    Test 7: Broad indemnity findings explain actual scope (claims, responsible parties,
    exclusions) and avoid unsupported claims about liability caps.
    """
    # Case A: Indemnity with a general liability cap elsewhere in contract
    contract_with_cap = """SERVICE AGREEMENT
Section 8. Indemnification. Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages.
Section 12. Limitation of Liability. Total aggregate liability shall not exceed the fees paid under this Agreement in the prior 12 months.
"""
    service = AuditService()
    findings_with_cap = service.audit_with_rules(contract_with_cap)
    f_cap = next(f for f in findings_with_cap if f["finding_type"] == "broad_indemnity")

    assert f_cap["finding_metadata"]["has_separate_cap"] is True
    assert f_cap["finding_metadata"]["is_expressly_uncapped"] is False
    assert f_cap["severity"] == "medium"
    assert "general liability limitation was identified" in f_cap["description"].lower()
    assert "risk depends on which party the user represents" in f_cap["risk_explanation"].lower()

    # Case B: Indemnity without cap in examined text: must say "No applicable cap identified in the reviewed provisions"
    contract_no_cap = """SERVICE AGREEMENT
Section 8. Indemnification. Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages.
"""
    findings_no_cap = service.audit_with_rules(contract_no_cap)
    f_no_cap = next(f for f in findings_no_cap if f["finding_type"] == "broad_indemnity")

    assert f_no_cap["finding_metadata"]["has_separate_cap"] is False
    assert f_no_cap["finding_metadata"]["is_expressly_uncapped"] is False
    assert "no applicable cap identified in the reviewed provisions" in f_no_cap["description"].lower()
    assert "risk depends on which party the user represents" in f_no_cap["risk_explanation"].lower()
    # Must NOT assert that no cap exists anywhere in the contract
    assert "no cap exists anywhere in the contract" not in f_no_cap["description"].lower()


def test_8_exact_evidence_page_numbers_and_character_offsets_remain_valid():
    """
    Test 8: Exact evidence quotations, page numbers, and character offsets remain valid.
    """
    multi_page_contract = """--- Page 1 ---
MASTER SERVICES AGREEMENT
This Agreement governs commercial services provided by TechCorp to Client.

--- Page 2 ---
SECTION 6: INDEMNIFICATION
Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims.

--- Page 3 ---
SECTION 9: JURISDICTION
This Agreement shall be governed by the laws of India.
"""
    service = AuditService()
    findings = service.audit(multi_page_contract, use_llm=False)

    indemnity_finding = next(f for f in findings if f["finding_type"] == "broad_indemnity")
    assert indemnity_finding["page_number"] == 2
    assert indemnity_finding["char_start"] is not None
    assert indemnity_finding["char_end"] is not None
    assert multi_page_contract[indemnity_finding["char_start"]:indemnity_finding["char_end"]] == indemnity_finding["evidence_text"]
    assert indemnity_finding["evidence_verified"] is True
    assert indemnity_finding["evidence_confidence"] == 1.0


def test_9_api_schemas_and_classification_response_formats():
    """
    Test 9: Pydantic schemas serialize and validate all new classification and audit finding fields.
    """
    sec = SecondaryClassification(
        contract_type="licensing",
        contract_type_label="Licensing or Intellectual Property Agreement",
        confidence=0.85,
        evidence_text="Software License Agreement",
        reasoning="Co-equal licensing schedule identified."
    )
    res = ContractClassificationResult(
        contract_type="service",
        contract_type_label="Service Agreement",
        secondary_types=["licensing"],
        secondary_classifications=[sec],
        confidence=0.95,
        evidence_text="MASTER SERVICES AGREEMENT",
        evidence_verified=True,
        reasoning="Primary service contract.",
        review_required=True,
        review_reason="Mixed-purpose contract detected."
    )

    dumped = res.model_dump()
    assert dumped["contract_type"] == "service"
    assert dumped["secondary_types"] == ["licensing"]
    assert len(dumped["secondary_classifications"]) == 1
    assert dumped["secondary_classifications"][0]["contract_type"] == "licensing"

    reconstituted = ContractClassificationResult.model_validate(dumped)
    assert reconstituted.contract_type == "service"
    assert reconstituted.secondary_classifications[0].confidence == 0.85
