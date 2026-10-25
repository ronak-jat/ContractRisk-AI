"""Pydantic schemas for the ContractRisk AI Evaluation Framework"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ExpectedRisk(BaseModel):
    """Expected risk finding for an evaluation test case"""
    finding_type: str = Field(..., description="Finding type identifier, e.g. broad_indemnity")
    expected_severity: str = Field(..., description="Expected calibrated severity: low, medium, high, critical")
    evidence_substring: Optional[str] = Field(default=None, description="Expected exact substring present in document")
    context_dependent: Optional[bool] = Field(default=None, description="Whether finding should be context dependent")
    is_unfavorable: Optional[bool] = Field(default=None, description="For jurisdiction: whether inherently unfavorable")
    notification_tier: Optional[str] = Field(default=None, description="For security incident: no_obligation, obligation_without_deadline, obligation_with_deadline")
    notes: Optional[str] = Field(default=None, description="Legal rationale for expectation")


class EvaluationCase(BaseModel):
    """A single evaluation case with contract text and ground-truth expectations"""
    id: str = Field(..., description="Unique case identifier, e.g. case_srv_01")
    title: str = Field(..., description="Short descriptive title of test scenario")
    category_focus: str = Field(..., description="Primary category under test, e.g. indemnity, classification")
    difficulty: str = Field(default="standard", description="standard, difficult, edge_case, ocr_noisy")
    is_positive_case: bool = Field(..., description="True if expecting risk, False if negative/clean example")
    represented_party: str = Field(default="Unknown", description="Assumed user role: Customer, Provider, Buyer, etc.")
    assumptions: str = Field(default="", description="Stated assumptions about jurisdiction, role, or context")
    contract_text: str = Field(..., description="Verbatim or synthetic contract text")
    expected_primary_type: str = Field(..., description="Expected primary contract type")
    expected_secondary_types: List[str] = Field(default_factory=list, description="Expected secondary types if mixed")
    expected_risks: List[ExpectedRisk] = Field(default_factory=list, description="Expected risk findings")
    negative_risk_types: List[str] = Field(
        default_factory=list,
        description="Risk types that must NOT be detected in this example (false positive guard)"
    )


class CategoryEvaluationMetric(BaseModel):
    """Precision, recall, and counts for a specific risk category"""
    category: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    severity_matches: int = 0
    severity_mismatches: int = 0
    severity_agreement_rate: float = 0.0


class EvidenceIntegrityMetric(BaseModel):
    """Metrics assessing evidence quotation fidelity and coordinate validity"""
    total_findings_evaluated: int = 0
    exact_substring_matches: int = 0
    substring_match_rate: float = 0.0
    valid_character_offsets: int = 0
    offset_validity_rate: float = 0.0
    valid_page_mappings: int = 0
    page_mapping_rate: float = 0.0
    unverified_findings_count: int = 0


class ClassificationAccuracyMetric(BaseModel):
    """Metrics assessing primary and secondary contract classification"""
    total_contracts: int = 0
    primary_correct: int = 0
    primary_accuracy: float = 0.0
    mixed_purpose_total: int = 0
    mixed_purpose_correct: int = 0
    mixed_purpose_accuracy: float = 0.0
    negative_classification_tests: int = 0
    negative_classification_passed: int = 0
    negative_classification_accuracy: float = 0.0


class EvaluationSummaryReport(BaseModel):
    """Top-level evaluation result summary combining all metrics"""
    framework_version: str = "v1.0.0"
    evaluated_at: str
    dataset_version: str = "v1.0.0"
    total_test_cases: int
    classification_metrics: ClassificationAccuracyMetric
    overall_risk_precision: float
    overall_risk_recall: float
    overall_risk_f1: float
    total_true_positives: int
    total_false_positives: int
    total_false_negatives: int
    overall_severity_agreement_rate: float
    category_metrics: Dict[str, CategoryEvaluationMetric]
    evidence_integrity: EvidenceIntegrityMetric
    case_results: List[Dict[str, Any]] = Field(default_factory=list)
