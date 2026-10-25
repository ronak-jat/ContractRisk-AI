"""Core evaluation engine for ContractRisk AI

Evaluates risk detection, severity calibration, classification accuracy,
and evidence quotation validity against ground truth evaluation cases.
Distinguishes evidence matching accuracy from legal interpretation accuracy.
"""
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from app.services.contract_classifier import ContractClassifier
from app.services.audit_service import AuditService
from app.services.evidence_verifier import EvidenceVerifier
from evaluation.schemas import (
    EvaluationCase,
    ExpectedRisk,
    EvaluationSummaryReport,
    CategoryEvaluationMetric,
    EvidenceIntegrityMetric,
    ClassificationAccuracyMetric,
)


class ContractRiskEvaluator:
    """
    Evaluates the performance of ContractRisk AI against a version-controlled
    benchmark dataset. Produces comprehensive category-specific and overall metrics.
    """

    SUPPORTED_CATEGORIES = [
        "auto_renewal_short_notice",
        "unlimited_liability",
        "broad_indemnity",
        "unilateral_termination",
        "ip_transfer",
        "data_retention_risk",
        "security_incident_notification",
        "unfavorable_jurisdiction",
        "automatic_price_increase",
        "non_compete_overreach",
        "force_majeure_imbalance"
    ]

    def __init__(self):
        self.classifier = ContractClassifier()
        self.audit_service = AuditService()

    @staticmethod
    def calculate_precision_recall_f1(tp: int, fp: int, fn: int, empty_as_zero: bool = False) -> Tuple[float, float, float]:
        """Calculate standard precision, recall, and F1 score with zero-division safety"""
        if tp == 0 and fp == 0 and fn == 0:
            if empty_as_zero:
                return 0.0, 0.0, 0.0
            return 1.0, 1.0, 1.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0 if (tp == 0 and fp == 0) else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0 if (tp == 0 and fn == 0) else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        return round(precision, 4), round(recall, 4), round(f1, 4)

    def evaluate_evidence_integrity(
        self,
        finding: Dict[str, Any],
        full_text: str
    ) -> Tuple[bool, bool, bool]:
        """
        Evaluate evidence fidelity against the original document text.

        Returns:
            (is_exact_substring, is_offset_valid, is_page_valid)
        """
        evidence = finding.get("evidence_text")
        char_start = finding.get("char_start")
        char_end = finding.get("char_end")
        page_num = finding.get("page_number")
        is_neg_inference = finding.get("finding_metadata", {}).get("negative_inference", False)

        # Negative inference findings (e.g. missing security incident clause)
        # do not have source text offsets because they indicate the absence of a clause.
        if is_neg_inference or (char_start is None and char_end is None):
            return True, True, True

        if not evidence:
            return False, False, False

        # 1. Exact substring check
        is_exact_substring = evidence in full_text

        # 2. Offset validity check
        is_offset_valid = False
        if char_start is not None and char_end is not None:
            if 0 <= char_start <= char_end <= len(full_text):
                sliced = full_text[char_start:char_end]
                # Allow minor strip discrepancies
                is_offset_valid = (sliced == evidence) or (sliced.strip() == evidence.strip())

        # 3. Page validity check
        is_page_valid = True
        if "--- Page " in full_text and char_start is not None:
            boundaries = EvidenceVerifier.get_page_boundaries(full_text)
            if boundaries:
                expected_page, _ = EvidenceVerifier.determine_page_number(char_start, char_end, boundaries)
                if expected_page is not None:
                    is_page_valid = (page_num == expected_page)
                else:
                    is_page_valid = (page_num is not None and page_num >= 1)
            else:
                is_page_valid = (page_num is not None and page_num >= 1)

        return is_exact_substring, is_offset_valid, is_page_valid

    def evaluate_case(self, case: EvaluationCase) -> Dict[str, Any]:
        """
        Evaluate a single test case through classification and risk audit pipelines.
        """
        text = case.contract_text

        # 1. Classification Evaluation
        cls_res = self.classifier.classify_with_rules(text)
        predicted_primary = cls_res.contract_type
        predicted_secondary = cls_res.secondary_types or []

        primary_match = (predicted_primary == case.expected_primary_type)
        secondary_match = set(predicted_secondary) == set(case.expected_secondary_types)

        # Negative classification check (e.g. standard service contract must NOT be NDA or licensing)
        is_neg_cls_test = (case.category_focus == "classification" and not case.is_positive_case)
        neg_cls_passed = False
        if is_neg_cls_test:
            neg_cls_passed = (predicted_primary != "nda" and predicted_primary != "licensing")

        # 2. Risk Detection Evaluation
        # Run audit with deterministic rules (use_llm=False) to avoid paid external dependencies
        predicted_findings = self.audit_service.audit(text, use_llm=False, contract_type=predicted_primary)

        # Match predicted findings to expected risks
        expected_matched = set()
        finding_matches: List[Dict[str, Any]] = []

        category_counts: Dict[str, Dict[str, int]] = {
            cat: {"tp": 0, "fp": 0, "fn": 0, "sev_match": 0, "sev_mismatch": 0}
            for cat in self.SUPPORTED_CATEGORIES
        }

        # Track evidence fidelity
        evidence_substring_matches = 0
        evidence_offset_matches = 0
        evidence_page_matches = 0

        for f in predicted_findings:
            f_type = f.get("finding_type", "unknown")
            if f_type not in category_counts:
                category_counts[f_type] = {"tp": 0, "fp": 0, "fn": 0, "sev_match": 0, "sev_mismatch": 0}

            sub_ok, off_ok, pg_ok = self.evaluate_evidence_integrity(f, text)
            if sub_ok:
                evidence_substring_matches += 1
            if off_ok:
                evidence_offset_matches += 1
            if pg_ok:
                evidence_page_matches += 1

            # Check if this finding was expected
            match_found = False
            for idx, exp in enumerate(case.expected_risks):
                if idx in expected_matched:
                    continue
                if exp.finding_type == f_type:
                    match_found = True
                    expected_matched.add(idx)
                    category_counts[f_type]["tp"] += 1

                    # Check severity agreement
                    pred_sev = str(f.get("severity", "")).lower()
                    exp_sev = exp.expected_severity.lower()
                    if pred_sev == exp_sev:
                        category_counts[f_type]["sev_match"] += 1
                    else:
                        category_counts[f_type]["sev_mismatch"] += 1

                    finding_matches.append({
                        "finding_type": f_type,
                        "matched": True,
                        "predicted_severity": pred_sev,
                        "expected_severity": exp_sev,
                        "severity_agrees": (pred_sev == exp_sev),
                        "evidence_substring_valid": sub_ok,
                        "offset_valid": off_ok,
                        "page_valid": pg_ok
                    })
                    break

            if not match_found:
                # Extra finding not expected
                # Determine categories explicitly labeled in this evaluation case
                labeled_categories = {case.category_focus} | {exp.finding_type for exp in case.expected_risks} | set(case.negative_risk_types)
                is_labeled_category = (f_type in labeled_categories)
                if is_labeled_category:
                    category_counts[f_type]["fp"] += 1

                finding_matches.append({
                    "finding_type": f_type,
                    "matched": False,
                    "predicted_severity": f.get("severity"),
                    "expected_severity": None,
                    "severity_agrees": False,
                    "is_false_positive": is_labeled_category,
                    "evidence_substring_valid": sub_ok,
                    "offset_valid": off_ok,
                    "page_valid": pg_ok
                })

        # Expected findings that were never produced: False Negatives
        for idx, exp in enumerate(case.expected_risks):
            if idx not in expected_matched:
                cat = exp.finding_type
                if cat not in category_counts:
                    category_counts[cat] = {"tp": 0, "fp": 0, "fn": 0, "sev_match": 0, "sev_mismatch": 0}
                category_counts[cat]["fn"] += 1
                finding_matches.append({
                    "finding_type": exp.finding_type,
                    "matched": False,
                    "predicted_severity": None,
                    "expected_severity": exp.expected_severity,
                    "severity_agrees": False,
                    "is_false_negative": True,
                    "evidence_substring_valid": False,
                    "offset_valid": False,
                    "page_valid": False
                })

        # Check explicit negative risk type guards
        negative_guards_passed = True
        for neg_type in case.negative_risk_types:
            if any(f.get("finding_type") == neg_type for f in predicted_findings):
                negative_guards_passed = False

        return {
            "case_id": case.id,
            "title": case.title,
            "category_focus": case.category_focus,
            "difficulty": case.difficulty,
            "is_positive_case": case.is_positive_case,
            "classification": {
                "expected_primary": case.expected_primary_type,
                "predicted_primary": predicted_primary,
                "primary_match": primary_match,
                "expected_secondary": case.expected_secondary_types,
                "predicted_secondary": predicted_secondary,
                "secondary_match": secondary_match,
                "is_neg_cls_test": is_neg_cls_test,
                "neg_cls_passed": neg_cls_passed
            },
            "category_counts": category_counts,
            "finding_matches": finding_matches,
            "evidence_stats": {
                "total_findings": len(predicted_findings),
                "substring_matches": evidence_substring_matches,
                "offset_matches": evidence_offset_matches,
                "page_matches": evidence_page_matches
            },
            "negative_guards_passed": negative_guards_passed
        }

    def evaluate_all(self, cases: List[EvaluationCase]) -> EvaluationSummaryReport:
        """
        Run the complete evaluation suite across all cases and synthesize metrics.
        """
        now_str = datetime.utcnow().isoformat() + "Z"
        case_results = [self.evaluate_case(c) for c in cases]

        # Aggregate classification metrics
        total_contracts = len(cases)
        primary_correct = sum(1 for cr in case_results if cr["classification"]["primary_match"])
        primary_acc = round((primary_correct / total_contracts) * 100.0, 2) if total_contracts > 0 else 0.0

        mixed_cases = [c for c in cases if len(c.expected_secondary_types) > 0]
        mixed_correct = sum(
            1 for cr in case_results
            if cr["case_id"] in [m.id for m in mixed_cases] and cr["classification"]["secondary_match"]
        )
        mixed_acc = round((mixed_correct / len(mixed_cases)) * 100.0, 2) if mixed_cases else 100.0

        neg_cls_cases = [cr for cr in case_results if cr["classification"]["is_neg_cls_test"]]
        neg_cls_passed = sum(1 for cr in neg_cls_cases if cr["classification"]["neg_cls_passed"])
        neg_cls_acc = round((neg_cls_passed / len(neg_cls_cases)) * 100.0, 2) if neg_cls_cases else 100.0

        cls_metrics = ClassificationAccuracyMetric(
            total_contracts=total_contracts,
            primary_correct=primary_correct,
            primary_accuracy=primary_acc,
            mixed_purpose_total=len(mixed_cases),
            mixed_purpose_correct=mixed_correct,
            mixed_purpose_accuracy=mixed_acc,
            negative_classification_tests=len(neg_cls_cases),
            negative_classification_passed=neg_cls_passed,
            negative_classification_accuracy=neg_cls_acc
        )

        # Aggregate category-level risk metrics
        aggregated_cats: Dict[str, Dict[str, int]] = {
            cat: {"tp": 0, "fp": 0, "fn": 0, "sev_match": 0, "sev_mismatch": 0}
            for cat in self.SUPPORTED_CATEGORIES
        }

        total_findings_evaluated = 0
        total_sub_matches = 0
        total_off_matches = 0
        total_pg_matches = 0

        for cr in case_results:
            c_counts = cr["category_counts"]
            for cat, cnts in c_counts.items():
                if cat not in aggregated_cats:
                    aggregated_cats[cat] = {"tp": 0, "fp": 0, "fn": 0, "sev_match": 0, "sev_mismatch": 0}
                aggregated_cats[cat]["tp"] += cnts["tp"]
                aggregated_cats[cat]["fp"] += cnts["fp"]
                aggregated_cats[cat]["fn"] += cnts["fn"]
                aggregated_cats[cat]["sev_match"] += cnts["sev_match"]
                aggregated_cats[cat]["sev_mismatch"] += cnts["sev_mismatch"]

            ev = cr["evidence_stats"]
            total_findings_evaluated += ev["total_findings"]
            total_sub_matches += ev["substring_matches"]
            total_off_matches += ev["offset_matches"]
            total_pg_matches += ev["page_matches"]

        # Build category metrics models
        cat_metrics_dict: Dict[str, CategoryEvaluationMetric] = {}
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_sev_matches = 0
        total_sev_mismatches = 0

        for cat, vals in aggregated_cats.items():
            tp, fp, fn = vals["tp"], vals["fp"], vals["fn"]
            sm, smm = vals["sev_match"], vals["sev_mismatch"]
            prec, rec, f1 = self.calculate_precision_recall_f1(tp, fp, fn, empty_as_zero=True)
            sev_rate = round(sm / (sm + smm) * 100.0, 2) if (sm + smm) > 0 else 0.0

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_sev_matches += sm
            total_sev_mismatches += smm

            cat_metrics_dict[cat] = CategoryEvaluationMetric(
                category=cat,
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
                precision=prec,
                recall=rec,
                f1_score=f1,
                severity_matches=sm,
                severity_mismatches=smm,
                severity_agreement_rate=sev_rate
            )

        overall_prec, overall_rec, overall_f1 = self.calculate_precision_recall_f1(total_tp, total_fp, total_fn)
        overall_sev_rate = (
            round(total_sev_matches / (total_sev_matches + total_sev_mismatches) * 100.0, 2)
            if (total_sev_matches + total_sev_mismatches) > 0 else 0.0
        )

        # Evidence integrity metrics
        sub_rate = round(total_sub_matches / total_findings_evaluated * 100.0, 2) if total_findings_evaluated > 0 else 0.0
        off_rate = round(total_off_matches / total_findings_evaluated * 100.0, 2) if total_findings_evaluated > 0 else 0.0
        pg_rate = round(total_pg_matches / total_findings_evaluated * 100.0, 2) if total_findings_evaluated > 0 else 0.0

        ev_integrity = EvidenceIntegrityMetric(
            total_findings_evaluated=total_findings_evaluated,
            exact_substring_matches=total_sub_matches,
            substring_match_rate=sub_rate,
            valid_character_offsets=total_off_matches,
            offset_validity_rate=off_rate,
            valid_page_mappings=total_pg_matches,
            page_mapping_rate=pg_rate,
            unverified_findings_count=(total_findings_evaluated - total_sub_matches)
        )

        return EvaluationSummaryReport(
            framework_version="v1.0.0",
            evaluated_at=now_str,
            dataset_version="v1.0.0",
            total_test_cases=len(cases),
            classification_metrics=cls_metrics,
            overall_risk_precision=overall_prec,
            overall_risk_recall=overall_rec,
            overall_risk_f1=overall_f1,
            total_true_positives=total_tp,
            total_false_positives=total_fp,
            total_false_negatives=total_fn,
            overall_severity_agreement_rate=overall_sev_rate,
            category_metrics=cat_metrics_dict,
            evidence_integrity=ev_integrity,
            case_results=case_results
        )
