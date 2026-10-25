"""Unit and regression tests for Phase 1: Reliability Fixes

Tests cover:
1. Security incident notification false positive prevention on data retention / destruction clauses
2. Unrelated commercial clauses (security deposits, collateral, security interests) do not trigger false positives
3. Complete clause boundary capture without truncation for incident notification rules
4. Three-tier security incident classification and severity calibration:
   - Tier 1: No notification obligation -> High
   - Tier 2: Obligation present without defined deadline -> Medium
   - Tier 3: Obligation present with defined deadline -> Low
5. Broad indemnity severity preservation when indemnity is carved out from liability caps (Critical)
6. Evaluator metric accuracy: handling empty categories (0.0 metrics) and counting metrics only on labeled cases
7. Evidence verification checking substring, character offsets, and page boundaries against original text
"""
import pytest
from typing import List, Dict, Any

from app.services.audit_service import AuditService
from app.services.severity_calibrator import SeverityCalibrator, SeverityLevelName
from app.services.evidence_verifier import EvidenceVerifier
from evaluation.evaluator import ContractRiskEvaluator
from evaluation.schemas import EvaluationCase, ExpectedRisk


class TestSecurityIncidentNotificationReliability:
    """Regression tests for security incident notification detection logic"""

    @pytest.fixture
    def audit_service(self):
        return AuditService()

    def test_isolated_data_retention_does_not_trigger_missing_incident_notification(self, audit_service):
        """Bug 1: Standalone data retention clauses must not trigger Tier 1 missing incident notification"""
        text = (
            "--- Page 1 ---\nDATA PROCESSING SERVICES AGREEMENT\n"
            "Section 7. Data Handling. Vendor shall have the right to retain customer data indefinitely "
            "in archival copies without any time limit following termination of services."
        )
        findings = audit_service.audit_with_rules(text)
        finding_types = [f["finding_type"] for f in findings]
        assert "data_retention_risk" in finding_types
        assert "security_incident_notification" not in finding_types

    def test_scheduled_data_destruction_negative_does_not_trigger_incident_notification(self, audit_service):
        """Bug 1 (clean negative): Scheduled destruction clause must produce no findings"""
        text = (
            "--- Page 1 ---\nDATA PROTECTION SERVICES ADDENDUM\n"
            "Section 7. Deletion of Data. Within thirty (30) days following termination, Vendor shall "
            "permanently delete and certify destruction of all customer personal data from all production and backup systems."
        )
        findings = audit_service.audit_with_rules(text)
        finding_types = [f["finding_type"] for f in findings]
        assert "security_incident_notification" not in finding_types
        assert len(findings) == 0

    def test_unrelated_commercial_clauses_do_not_trigger_security_incident_findings(self, audit_service):
        """Bug 2: Security deposits, security interests, and collateral must not trigger security findings"""
        unrelated_texts = [
            "Tenant shall provide a security deposit of $10,000 to Landlord upon lease execution.",
            "Borrower grants Lender a first-priority security interest in all equipment and receivables as collateral.",
            "The pledge of security shall secure all payment obligations under the commercial loan facility."
        ]
        for t in unrelated_texts:
            findings = audit_service.audit_with_rules(t)
            finding_types = [f["finding_type"] for f in findings]
            assert "security_incident_notification" not in finding_types

    def test_incident_clause_captures_complete_sentence_and_detects_deadline(self, audit_service):
        """Bug 2: Regex must capture the full clause through the deadline, never truncating at 'notify'"""
        text = (
            "--- Page 1 ---\nCLOUD HOSTING AGREEMENT\n"
            "Section 8. Incident Response: Provider shall notify Customer in writing within 48 hours of discovering any security incident."
        )
        findings = audit_service.audit_with_rules(text)
        sec_findings = [f for f in findings if f["finding_type"] == "security_incident_notification"]
        assert len(sec_findings) == 1
        finding = sec_findings[0]
        # Must capture the full sentence including 'within 48 hours'
        assert "48 hours" in finding["evidence_text"]
        assert finding["finding_metadata"]["notification_tier"] == "obligation_with_deadline"
        assert finding["finding_metadata"]["has_deadline"] is True
        assert finding["severity"] == "low"

    def test_obligation_without_deadline_classified_as_tier2_medium(self, audit_service):
        """Bug 3: Subjective deadline standard ('promptly') must be Tier 2 with Medium calibrated severity"""
        text = (
            "--- Page 1 ---\nMASTER SERVICES AND DATA HOSTING AGREEMENT\n"
            "Section 8. Security Breach. Provider shall notify Customer promptly of any confirmed security incident or data breach affecting Customer systems."
        )
        findings = audit_service.audit(text, use_llm=False, contract_type="service")
        sec_findings = [f for f in findings if f["finding_type"] == "security_incident_notification"]
        assert len(sec_findings) == 1
        finding = sec_findings[0]
        assert finding["finding_metadata"]["notification_tier"] == "obligation_without_deadline"
        assert finding["finding_metadata"]["has_deadline"] is False
        assert finding["severity"] == "medium"
        assert "promptly" in finding["evidence_text"].lower()

    def test_missing_notification_in_hosting_contract_classified_as_tier1_high(self, audit_service):
        """Bug 3: Total absence of notification clause in hosting agreement must be Tier 1 with High severity"""
        text = (
            "--- Page 1 ---\nCLOUD HOSTING AND CUSTOMER DATA SERVICES AGREEMENT\n"
            "1. Hosting: Provider shall host Customer application and customer data on dedicated server clusters.\n"
            "2. Security: Provider shall implement technical security safeguards according to industry standards.\n"
            "3. Billing: Invoices are rendered monthly in arrears."
        )
        findings = audit_service.audit(text, use_llm=False, contract_type="service")
        sec_findings = [f for f in findings if f["finding_type"] == "security_incident_notification"]
        assert len(sec_findings) == 1
        finding = sec_findings[0]
        assert finding["finding_metadata"]["notification_tier"] == "no_obligation"
        assert finding["severity"] == "high"


class TestSeverityCalibrationReliability:
    """Regression tests for severity calibrator fixes"""

    def test_indemnity_carved_out_from_liability_cap_preserves_critical_severity(self):
        """Bug 4: Broad indemnity expressly carved out from liability cap must calibrate to Critical"""
        contract_text = (
            "--- Page 1 ---\nMASTER SERVICES AGREEMENT\n"
            "Section 8. Indemnification. Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages.\n"
            "Section 9. Limitation of Liability. Total aggregate liability is capped at $50,000; provided, however, that Supplier's indemnity obligations under Section 8 shall not be subject to any liability cap."
        )
        raw_finding = {
            "finding_type": "broad_indemnity",
            "title": "Broad Indemnification Obligations",
            "description": "Indemnification clause covers broad claims.",
            "severity": "critical",
            "evidence_text": "Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages",
            "char_start": 68,
            "char_end": 179,
            "finding_metadata": {"is_expressly_uncapped": True}
        }
        calibrated = SeverityCalibrator.calibrate_finding(raw_finding, contract_text=contract_text)
        assert calibrated["severity"] == SeverityLevelName.CRITICAL
        assert "expressly uncapped" in calibrated["severity_reason"].lower()

    def test_indemnity_subject_to_general_cap_mitigates_to_medium(self):
        """Indemnity without carveout where a general liability cap exists mitigates to Medium"""
        contract_text = (
            "--- Page 1 ---\nMASTER SERVICES AGREEMENT\n"
            "Section 8. Indemnification. Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages.\n"
            "Section 11. Limitation of Liability. The aggregate liability of either party under this agreement shall not exceed the fees paid in the prior 12 months."
        )
        raw_finding = {
            "finding_type": "broad_indemnity",
            "title": "Broad Indemnification Obligations",
            "description": "Indemnification clause covers broad claims.",
            "severity": "high",
            "evidence_text": "Supplier agrees to defend, indemnify, and hold harmless Customer against any and all claims, losses, and damages",
            "char_start": 68,
            "char_end": 179,
            "finding_metadata": {"is_expressly_uncapped": False}
        }
        calibrated = SeverityCalibrator.calibrate_finding(raw_finding, contract_text=contract_text)
        assert calibrated["severity"] == SeverityLevelName.MEDIUM


class TestEvaluatorMetricCalculationReliability:
    """Regression tests for metric calculations in ContractRiskEvaluator"""

    def test_empty_category_precision_recall_f1_returns_zeros(self):
        """Bug 5: Categories with zero TP, FP, and FN must report 0.0 when evaluated as empty category"""
        prec, rec, f1 = ContractRiskEvaluator.calculate_precision_recall_f1(0, 0, 0, empty_as_zero=True)
        assert prec == 0.0
        assert rec == 0.0
        assert f1 == 0.0

    def test_category_metrics_only_count_fp_on_labeled_cases(self):
        """Bug 5: An unpredicted finding on an unlabeled test case must not count as a category FP"""
        evaluator = ContractRiskEvaluator()
        case = EvaluationCase(
            id="test_data_ret_only",
            title="Data Retention Only Case",
            category_focus="data_retention_risk",
            difficulty="standard",
            is_positive_case=True,
            represented_party="Customer",
            contract_text=(
                "--- Page 1 ---\nDATA PROCESSING SERVICES AGREEMENT\n"
                "Section 7. Data Handling. Vendor shall have the right to retain customer data indefinitely in archival copies."
            ),
            expected_primary_type="service",
            expected_secondary_types=[],
            expected_risks=[
                ExpectedRisk(
                    finding_type="data_retention_risk",
                    expected_severity="high",
                    evidence_substring="retain customer data indefinitely in archival copies"
                )
            ],
            negative_risk_types=[]
        )
        result = evaluator.evaluate_case(case)
        # security_incident_notification is not labeled in this case, so its fp count must be 0
        counts = result["category_counts"]
        assert counts["security_incident_notification"]["fp"] == 0
        assert counts["data_retention_risk"]["tp"] == 1
        assert counts["data_retention_risk"]["fp"] == 0

    def test_evidence_integrity_verification_against_original_text(self):
        """Bug 6: Evidence integrity checks substring, character offset slicing, and page boundaries"""
        evaluator = ContractRiskEvaluator()
        text = "--- Page 1 ---\nMASTER AGREEMENT\nSection 1. Liability is completely unlimited without any aggregate dollar cap."
        valid_finding = {
            "finding_type": "unlimited_liability",
            "evidence_text": "Liability is completely unlimited without any aggregate dollar cap",
            "char_start": 43,
            "char_end": 109,
            "page_number": 1
        }
        sub_ok, off_ok, pg_ok = evaluator.evaluate_evidence_integrity(valid_finding, text)
        assert sub_ok is True
        assert off_ok is True
        assert pg_ok is True

        # Invalid offset test
        invalid_offset_finding = {
            "finding_type": "unlimited_liability",
            "evidence_text": "Liability is completely unlimited without any aggregate dollar cap",
            "char_start": 10,
            "char_end": 76,
            "page_number": 1
        }
        sub_ok2, off_ok2, pg_ok2 = evaluator.evaluate_evidence_integrity(invalid_offset_finding, text)
        assert sub_ok2 is True
        assert off_ok2 is False
