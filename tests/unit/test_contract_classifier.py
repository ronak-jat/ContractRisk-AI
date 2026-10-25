"""Comprehensive test suite for Contract Type Classification in ContractRisk AI"""
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime
import uuid

from app.models.schemas import (
    ContractType,
    ContractClassificationResult,
    ContractClassificationOverrideRequest,
    AuditResponse,
    AuditFinding as AuditFindingSchema
)
from app.models.document import Document, SeverityLevel
from app.services.contract_classifier import ContractClassifier
from app.services.audit_service import AuditService


# --- Test 1: NDA Classification ---
def test_1_nda_classification():
    """Test 1: Verify unambiguous NDA text is classified as NDA with high confidence."""
    nda_text = """MUTUAL NON-DISCLOSURE AGREEMENT
This Non-Disclosure Agreement ("Agreement") is made between Disclosing Party and Receiving Party.
1. Confidential Information. All proprietary trade secrets disclosed shall be kept strictly confidential.
2. Standard of Care. Receiving party shall protect confidential information with reasonable care.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(nda_text)
    assert result.contract_type == ContractType.NDA.value
    assert result.confidence >= 0.80
    assert result.evidence_verified is True
    assert "confidential" in result.evidence_text.lower() or "non-disclosure" in result.evidence_text.lower()
    assert result.review_required is False


# --- Test 2: Employment Agreement Classification ---
def test_2_employment_agreement_classification():
    """Test 2: Verify employment contract is classified as employment agreement."""
    employment_text = """EXECUTIVE EMPLOYMENT AGREEMENT
This Employment Agreement is entered into by Acme Corp ("Employer") and Jane Doe ("Employee").
1. Position and Job Duties. Employee shall serve as VP of Engineering.
2. Compensation. Employer shall pay Employee an annual base salary of $180,000.
3. At-Will Employment. Employment is at-will.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(employment_text)
    assert result.contract_type == ContractType.EMPLOYMENT.value
    assert result.confidence >= 0.80
    assert result.evidence_verified is True
    assert result.review_required is False


# --- Test 3: Service Agreement Classification ---
def test_3_service_agreement_classification():
    """Test 3: Verify Master Services Agreement is classified as service agreement."""
    service_text = """MASTER SERVICES AGREEMENT
This Master Services Agreement ("Agreement") is entered into by TechSolutions LLC ("Provider") and Client Inc. ("Customer").
1. Scope of Services. Provider agrees to deliver software engineering and IT consulting services as defined in Statements of Work.
2. Service Fees and Invoicing. Customer shall pay invoices within thirty (30) days.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(service_text)
    assert result.contract_type == ContractType.SERVICE.value
    assert result.confidence >= 0.80
    assert result.evidence_verified is True


# --- Test 4: Lease and Hire-Purchase Classification ---
def test_4_lease_and_hire_purchase_classification():
    """Test 4: Verify Lease agreement and Hire-Purchase agreement classification."""
    lease_text = """COMMERCIAL LEASE AGREEMENT
This Lease Agreement is made between City Properties LLC ("Landlord") and Retail Store Inc ("Tenant").
1. Leased Premises. Landlord leases to Tenant the commercial premises located at Suite 100.
2. Monthly Rent. Tenant agrees to pay a monthly rent of $4,500 plus a security deposit.
"""
    hire_purchase_text = """HIRE-PURCHASE AGREEMENT
This Hire-Purchase Agreement is entered between AutoFinance Corp ("Owner") and John Smith ("Hirer").
1. Bailment and Installments. Hirer agrees to pay 36 monthly installments for the vehicle.
2. Option to Purchase. Hirer shall have the option to purchase the vehicle upon payment of the final installment.
"""
    classifier = ContractClassifier()

    lease_res = classifier.classify_with_rules(lease_text)
    assert lease_res.contract_type == ContractType.LEASE.value
    assert lease_res.evidence_verified is True

    hp_res = classifier.classify_with_rules(hire_purchase_text)
    assert hp_res.contract_type == ContractType.HIRE_PURCHASE.value
    assert hp_res.evidence_verified is True


# --- Test 5: Ambiguous Document Returns Unknown / Requires Review ---
def test_5_ambiguous_document_returns_unknown_or_requires_review():
    """Test 5: Ambiguous text without contract structure returns unknown and flags review."""
    ambiguous_text = """MEMORANDUM OF THOUGHTS AND NOTES
The team met today to discuss project deadlines and upcoming calendar availability.
Nothing in this memo represents an agreement or legally binding contract.
Follow up with engineering next week regarding release candidates.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(ambiguous_text)
    assert result.contract_type == ContractType.UNKNOWN.value
    assert result.review_required is True
    assert result.review_reason is not None


# --- Test 6: Mixed-Purpose Agreement Supports Secondary Types ---
def test_6_mixed_purpose_agreement_supports_secondary_types():
    """Test 6: Verify mixed-purpose agreement identifies primary and secondary contract types."""
    mixed_text = """MASTER SERVICES AND INTELLECTUAL PROPERTY LICENSING AGREEMENT
This Master Services Agreement is entered into by CloudCorp ("Provider") and Enterprise LLC ("Customer").
1. Scope of Services. Provider provides professional cloud hosting services.
2. Grant of License. Provider grants Customer a non-exclusive software license to use proprietary API tools.
"""
    classifier = ContractClassifier()
    result = classifier.classify_with_rules(mixed_text)
    # Primary is service, licensing should be captured as secondary
    assert result.contract_type in (ContractType.SERVICE.value, ContractType.LICENSING.value)
    assert len(result.secondary_types) >= 1 or result.review_required is True


# --- Test 7: Empty Document and Extraction Failure ---
def test_7_empty_document_and_extraction_failure():
    """Test 7: Empty or whitespace-only documents safely return unknown without crashing."""
    classifier = ContractClassifier()
    res_empty = classifier.classify("")
    assert res_empty.contract_type == ContractType.UNKNOWN.value
    assert res_empty.confidence == 0.0
    assert res_empty.review_required is True

    res_short = classifier.classify("Short text.")
    assert res_short.contract_type == ContractType.UNKNOWN.value
    assert res_short.review_required is True


# --- Test 8: Malformed LLM Output and Provider Timeout Fallback ---
def test_8_malformed_llm_output_and_provider_timeout():
    """Test 8: Malformed LLM JSON or provider exceptions trigger rule-based fallback gracefully."""
    classifier = ContractClassifier()
    classifier.use_llm = True

    # Mock client throwing an error or returning invalid JSON
    mock_client = MagicMock()
    mock_client.generate_content.side_effect = Exception("LLM connection timeout")
    classifier.client = mock_client
    classifier.provider = "gemini"

    test_contract = """NON-DISCLOSURE AGREEMENT
This Non-Disclosure Agreement protects confidential information between Disclosing Party and Receiving Party.
"""
    # classify() must catch LLM error and seamlessly fall back to rules
    result = classifier.classify(test_contract, use_llm=True)
    assert result.contract_type == ContractType.NDA.value
    assert result.classified_by == "rules"
    assert result.evidence_verified is True


# --- Test 9: Classification Evidence Verification ---
def test_9_classification_evidence_verification():
    """Test 9: LLM returning fabricated evidence is flagged as unverified and requires review."""
    classifier = ContractClassifier()
    classifier.use_llm = True
    classifier.provider = "gemini"

    mock_client = MagicMock()
    # Mock LLM returning fabricated quote not in document
    mock_response = MagicMock()
    mock_response.text = '{"contract_type": "nda", "secondary_types": [], "confidence": 0.90, "evidence_text": "This clause was invented by the LLM and does not exist in text", "reasoning": "Confidentiality terms", "review_required": false}'
    mock_client.generate_content.return_value = mock_response
    classifier.client = mock_client

    real_doc = "NON-DISCLOSURE AGREEMENT between Company A and Company B regarding Project Mercury."
    result = classifier.classify_with_llm(real_doc)

    # Verification must fail and force review_required
    assert result.evidence_verified is False
    assert result.review_required is True
    assert "could not be verified" in result.review_reason.lower()
    assert result.confidence <= 0.40


# --- Test 10: Persistence and Retrieval of Classification ---
def test_10_persistence_and_retrieval_of_classification():
    """Test 10: Document model supports storing and retrieving classification dictionary."""
    doc = Document(
        id=uuid.uuid4(),
        filename="test_nda.pdf",
        file_path="/tmp/test_nda.pdf",
        file_size=1024,
        text_content="MUTUAL NON-DISCLOSURE AGREEMENT...",
    )
    result = ContractClassificationResult(
        contract_type=ContractType.NDA.value,
        contract_type_label="Non-Disclosure Agreement (NDA)",
        secondary_types=[],
        confidence=0.92,
        evidence_text="MUTUAL NON-DISCLOSURE AGREEMENT",
        evidence_verified=True,
        reasoning="Matched standard NDA title and recitals.",
        review_required=False,
        classifier_version="v1.0.0",
        classified_by="rules",
        classified_at=datetime.utcnow().isoformat(),
        relevant_risk_categories=["data_retention_risk", "unfavorable_jurisdiction"]
    )

    doc.contract_type = result.contract_type
    doc.classification = result.model_dump()

    # Reconstitute from stored JSON
    reconstituted = ContractClassificationResult(**doc.classification)
    assert reconstituted.contract_type == ContractType.NDA.value
    assert reconstituted.confidence == 0.92
    assert reconstituted.evidence_verified is True


# --- Test 11: Correct Selection of Relevant Risk Checks ---
def test_11_correct_selection_of_relevant_risk_checks():
    """Test 11: Risk check mapping returns tailored checks for each contract type."""
    nda_checks = ContractClassifier.get_relevant_risk_checks(ContractType.NDA.value)
    assert "data_retention_risk" in nda_checks
    assert "unfavorable_jurisdiction" in nda_checks

    employment_checks = ContractClassifier.get_relevant_risk_checks(ContractType.EMPLOYMENT.value)
    assert "non_compete_overreach" in employment_checks
    assert "ip_transfer" in employment_checks

    service_checks = ContractClassifier.get_relevant_risk_checks(ContractType.SERVICE.value)
    assert "unlimited_liability" in service_checks
    assert "broad_indemnity" in service_checks


# --- Test 12: Unknown Type Still Receives General Risk Audit ---
def test_12_unknown_type_still_receives_general_risk_audit():
    """Test 12: When contract type is unknown, the full general risk audit runs without skipping."""
    unknown_checks = ContractClassifier.get_relevant_risk_checks(ContractType.UNKNOWN.value)
    # Must include all primary check types
    assert "auto_renewal_short_notice" in unknown_checks
    assert "unlimited_liability" in unknown_checks
    assert "broad_indemnity" in unknown_checks
    assert "unilateral_termination" in unknown_checks

    service = AuditService()
    test_text = "Standard clause with unlimited liability. Company may terminate at any time."
    findings = service.audit_with_rules(test_text, relevant_checks=unknown_checks)
    # Unlimited liability finding must be detected
    found_types = {f["finding_type"] for f in findings}
    assert "unlimited_liability" in found_types


# --- Test 13: Existing Evidence Verification and Consolidation Remain Functional ---
def test_13_existing_evidence_verification_and_consolidation_remain_functional():
    """Test 13: Audit workflow with classification preserves evidence verification and deduplication."""
    service = AuditService()
    contract_text = """--- Page 1 ---
MASTER SERVICES AGREEMENT
1. Limitation of Liability. In no event shall Vendor's total liability be subject to any limit or cap.
2. In no event shall Vendor's total liability be subject to any limit or cap.
"""
    findings = service.audit(contract_text, use_llm=False, contract_type="service")
    assert len(findings) == 1  # Duplicate consolidated
    f = findings[0]
    assert f["finding_type"] == "unlimited_liability"
    assert f["evidence_verified"] is True
    assert f["page_number"] == 1
    assert f["finding_metadata"]["consolidated"] is True


# --- Test 14: Existing API Response Compatibility ---
def test_14_existing_api_response_compatibility():
    """Test 14: AuditResponse schema accepts and serializes classification payload cleanly."""
    classification = ContractClassificationResult(
        contract_type=ContractType.SERVICE.value,
        contract_type_label="Service Agreement",
        secondary_types=[],
        confidence=0.90,
        evidence_text="MASTER SERVICES AGREEMENT",
        evidence_verified=True,
        reasoning="Standard services agreement",
        review_required=False,
        classifier_version="v1.0.0",
        classified_by="rules",
        classified_at=datetime.utcnow().isoformat(),
        relevant_risk_categories=["unlimited_liability", "broad_indemnity"]
    )

    response = AuditResponse(
        document_id=str(uuid.uuid4()),
        findings=[],
        total_findings=0,
        verified_findings=0,
        review_required_count=0,
        risk_score=0.0,
        scoring_methodology="diminishing_returns_confidence_weighted",
        classification=classification
    )

    dumped = response.model_dump()
    assert dumped["classification"]["contract_type"] == "service"
    assert dumped["classification"]["confidence"] == 0.90
    assert dumped["risk_score"] == 0.0
