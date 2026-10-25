"""Automated unit tests for the ContractRisk AI Evaluation Framework

Tests evaluation metrics computation, evidence quotation verification,
dataset integrity, report generation, and ensures zero dataset leakage
into production risk logic.
"""
import os
import json
from pathlib import Path
import pytest

from evaluation.schemas import (
    EvaluationCase,
    ExpectedRisk,
    EvaluationSummaryReport,
    CategoryEvaluationMetric,
    EvidenceIntegrityMetric,
)
from evaluation.dataset import load_evaluation_dataset, get_cases_by_category, get_difficult_cases
from evaluation.evaluator import ContractRiskEvaluator
from evaluation.reporter import EvaluationReporter


def test_1_precision_recall_f1_math_and_safety():
    """Verify precision, recall, and F1 calculations including zero-division guards"""
    # 1. Perfect match
    p, r, f1 = ContractRiskEvaluator.calculate_precision_recall_f1(tp=10, fp=0, fn=0)
    assert p == 1.0
    assert r == 1.0
    assert f1 == 1.0

    # 2. Balanced partial
    p, r, f1 = ContractRiskEvaluator.calculate_precision_recall_f1(tp=6, fp=2, fn=2)
    assert round(p, 2) == 0.75
    assert round(r, 2) == 0.75
    assert round(f1, 2) == 0.75

    # 3. High false positives (low precision, perfect recall)
    p, r, f1 = ContractRiskEvaluator.calculate_precision_recall_f1(tp=5, fp=15, fn=0)
    assert round(p, 2) == 0.25
    assert r == 1.0
    assert round(f1, 4) == 0.40

    # 4. Zero division safety (no events)
    p, r, f1 = ContractRiskEvaluator.calculate_precision_recall_f1(tp=0, fp=0, fn=0)
    assert p == 1.0
    assert r == 1.0
    assert f1 == 1.0

    # 5. Pure false negatives
    p, r, f1 = ContractRiskEvaluator.calculate_precision_recall_f1(tp=0, fp=0, fn=5)
    assert p == 1.0
    assert r == 0.0
    assert f1 == 0.0


def test_2_evidence_integrity_verifier():
    """Verify that evidence validation correctly flags exact, unverified, and invalid offset citations"""
    evaluator = ContractRiskEvaluator()
    document_text = "--- Page 1 ---\nSECTION 8: Supplier agrees to defend, indemnify, and hold harmless Customer."

    # Case A: Exact substring with matching character offsets
    start_pos = document_text.find("Supplier agrees to defend")
    end_pos = start_pos + len("Supplier agrees to defend, indemnify, and hold harmless Customer.")
    finding_valid = {
        "finding_type": "broad_indemnity",
        "evidence_text": "Supplier agrees to defend, indemnify, and hold harmless Customer.",
        "char_start": start_pos,
        "char_end": end_pos,
        "page_number": 1
    }
    is_sub, is_off, is_pg = evaluator.evaluate_evidence_integrity(finding_valid, document_text)
    assert is_sub is True
    assert is_off is True
    assert is_pg is True

    # Case B: Fabricated evidence text not in document
    finding_fabricated = {
        "finding_type": "broad_indemnity",
        "evidence_text": "Supplier shall be completely liable for all cosmic damages.",
        "char_start": start_pos,
        "char_end": end_pos,
        "page_number": 1
    }
    is_sub, is_off, is_pg = evaluator.evaluate_evidence_integrity(finding_fabricated, document_text)
    assert is_sub is False
    assert is_off is False

    # Case C: Valid text but corrupt or misaligned offsets
    finding_bad_offsets = {
        "finding_type": "broad_indemnity",
        "evidence_text": "Supplier agrees to defend, indemnify, and hold harmless Customer.",
        "char_start": 0,
        "char_end": 10,  # points to "--- Page 1"
        "page_number": 1
    }
    is_sub, is_off, is_pg = evaluator.evaluate_evidence_integrity(finding_bad_offsets, document_text)
    assert is_sub is True
    assert is_off is False

    # Case D: Negative inference finding without text coordinates
    finding_neg_inference = {
        "finding_type": "security_incident_notification",
        "evidence_text": "No security incident notification obligation identified",
        "char_start": None,
        "char_end": None,
        "finding_metadata": {"negative_inference": True}
    }
    is_sub, is_off, is_pg = evaluator.evaluate_evidence_integrity(finding_neg_inference, document_text)
    assert is_sub is True
    assert is_off is True


def test_3_evaluation_dataset_structure_and_coverage():
    """Verify version-controlled dataset completeness, uniqueness, and edge-case coverage"""
    cases = load_evaluation_dataset()
    assert len(cases) >= 20, f"Expected at least 20 evaluation cases, got {len(cases)}"

    case_ids = set()
    categories = set()
    difficulties = set()

    has_auto_renewal = False
    has_unlimited_liab = False
    has_indemnity = False
    has_termination = False
    has_ip = False
    has_data_retention = False
    has_sec_incident = False
    has_governing_law = False
    has_classification = False
    has_ocr_case = False
    has_external_ref = False
    has_conflicting = False

    for c in cases:
        assert c.id not in case_ids, f"Duplicate case ID found: {c.id}"
        case_ids.add(c.id)
        categories.add(c.category_focus)
        difficulties.add(c.difficulty)

        assert len(c.contract_text.strip()) > 30, f"Case {c.id} text is too short"
        assert c.expected_primary_type in [
            "service", "nda", "licensing", "employment", "contractor",
            "lease", "sales", "hire_purchase", "loan", "partnership", "indemnity", "other", "unknown"
        ]

        if c.category_focus == "auto_renewal_short_notice":
            has_auto_renewal = True
        elif c.category_focus == "unlimited_liability":
            has_unlimited_liab = True
        elif c.category_focus == "broad_indemnity":
            has_indemnity = True
        elif c.category_focus == "unilateral_termination":
            has_termination = True
        elif c.category_focus == "ip_transfer":
            has_ip = True
        elif c.category_focus == "data_retention_risk":
            has_data_retention = True
        elif c.category_focus == "security_incident_notification":
            has_sec_incident = True
        elif c.category_focus == "unfavorable_jurisdiction":
            has_governing_law = True
        elif c.category_focus == "classification":
            has_classification = True

        if c.difficulty == "ocr_noisy":
            has_ocr_case = True
        if "external" in c.id:
            has_external_ref = True
        if "conflicting" in c.id:
            has_conflicting = True

    # Confirm all 9 required risk and classification domains are represented
    assert has_auto_renewal is True
    assert has_unlimited_liab is True
    assert has_indemnity is True
    assert has_termination is True
    assert has_ip is True
    assert has_data_retention is True
    assert has_sec_incident is True
    assert has_governing_law is True
    assert has_classification is True

    # Confirm difficult scenarios are represented
    assert has_ocr_case is True
    assert has_external_ref is True
    assert has_conflicting is True
    assert len(get_difficult_cases()) >= 5


def test_4_evaluator_execution_and_reporting_artifacts(tmp_path):
    """Verify that ContractRiskEvaluator runs end-to-end and produces valid JSON and Markdown reports"""
    evaluator = ContractRiskEvaluator()
    # Run on a representative slice of 5 cases for speed
    cases = load_evaluation_dataset()[:6]
    report = evaluator.evaluate_all(cases)

    assert isinstance(report, EvaluationSummaryReport)
    assert report.total_test_cases == 6
    assert 0.0 <= report.overall_risk_precision <= 1.0
    assert 0.0 <= report.overall_risk_recall <= 1.0
    assert 0.0 <= report.overall_risk_f1 <= 1.0
    assert report.evidence_integrity.substring_match_rate >= 90.0

    # Test report export
    json_file = tmp_path / "test_report.json"
    md_file = tmp_path / "test_summary.md"

    EvaluationReporter.save_json_report(report, json_file)
    EvaluationReporter.save_markdown_report(report, md_file)

    assert json_file.exists()
    assert md_file.exists()

    with open(json_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)
        assert loaded["total_test_cases"] == 6
        assert "evidence_integrity" in loaded
        assert "classification_metrics" in loaded

    with open(md_file, "r", encoding="utf-8") as f:
        md_text = f.read()
        assert "# ContractRisk AI — Evaluation & Benchmark Report" in md_text
        assert "Distinction between Evidence Matching and Legal Interpretation" in md_text
        assert "Limitations & Regulatory Disclaimer" in md_text


def test_5_zero_dataset_leakage_into_production():
    """
    Ensure the evaluation dataset does not leak into production behavior.
    Production app/ files must not import or hardcode evaluation case IDs.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    app_dir = project_root / "app"

    cases = load_evaluation_dataset()
    eval_ids = [c.id for c in cases]

    for root, _, files in os.walk(app_dir):
        for file in files:
            if file.endswith(".py"):
                file_path = Path(root) / file
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                # 1. No evaluation case IDs in production files
                for cid in eval_ids:
                    assert cid not in content, f"Leakage detected: {cid} found in production file {file_path}"

                # 2. No evaluation package imports in production files
                assert "import evaluation" not in content, f"Production file {file_path} imports evaluation package"
                assert "from evaluation" not in content, f"Production file {file_path} imports from evaluation package"
