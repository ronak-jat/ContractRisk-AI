"""Executable CLI entry point for ContractRisk AI Evaluation Framework

Usage:
    python evaluation/run_evaluation.py
    python evaluation/run_evaluation.py --category broad_indemnity
    python evaluation/run_evaluation.py --output-dir custom_reports
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.dataset import load_evaluation_dataset, get_cases_by_category
from evaluation.evaluator import ContractRiskEvaluator
from evaluation.reporter import EvaluationReporter


def main():
    parser = argparse.ArgumentParser(description="Run ContractRisk AI Evaluation Benchmark")
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filter evaluation to a specific category (e.g. broad_indemnity, classification)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "evaluation" / "reports"),
        help="Directory to save JSON and Markdown reports"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("ContractRisk AI — Comprehensive Evaluation Benchmark")
    print("=================================================================")

    if args.category:
        cases = get_cases_by_category(args.category)
        print(f"Loaded {len(cases)} cases filtered by category: '{args.category}'")
    else:
        cases = load_evaluation_dataset()
        print(f"Loaded {len(cases)} total evaluation cases across all categories.")

    evaluator = ContractRiskEvaluator()
    print("Executing evaluation suite across test contracts...")
    report = evaluator.evaluate_all(cases)

    json_path = output_dir / "evaluation_results.json"
    md_path = output_dir / "evaluation_summary.md"

    EvaluationReporter.save_json_report(report, json_path)
    EvaluationReporter.save_markdown_report(report, md_path)

    # Print human-readable summary to console
    cm = report.classification_metrics
    ei = report.evidence_integrity

    print("\n-----------------------------------------------------------------")
    print("EVALUATION RESULTS SUMMARY")
    print("-----------------------------------------------------------------")
    print(f"Primary Classification Accuracy:     {cm.primary_accuracy:.1f}% ({cm.primary_correct}/{cm.total_contracts})")
    print(f"Negative Classification (Ancillary): {cm.negative_classification_accuracy:.1f}% ({cm.negative_classification_passed}/{cm.negative_classification_tests})")
    print(f"Mixed-Purpose Secondary Recall:      {cm.mixed_purpose_accuracy:.1f}% ({cm.mixed_purpose_correct}/{cm.mixed_purpose_total})")
    print("-----------------------------------------------------------------")
    print(f"Risk Detection Precision:            {report.overall_risk_precision * 100:.1f}% (TP={report.total_true_positives}, FP={report.total_false_positives})")
    print(f"Risk Detection Recall:               {report.overall_risk_recall * 100:.1f}% (TP={report.total_true_positives}, FN={report.total_false_negatives})")
    print(f"Risk Detection F1-Score:             {report.overall_risk_f1 * 100:.1f}%")
    print(f"Severity Calibration Agreement:      {report.overall_severity_agreement_rate:.1f}%")
    print("-----------------------------------------------------------------")
    print(f"Evidence Exact Substring Match:      {ei.substring_match_rate:.1f}% ({ei.exact_substring_matches}/{ei.total_findings_evaluated})")
    print(f"Evidence Valid Char Offsets:         {ei.offset_validity_rate:.1f}% ({ei.valid_character_offsets}/{ei.total_findings_evaluated})")
    print(f"Evidence Page Number Validity:       {ei.page_mapping_rate:.1f}% ({ei.valid_page_mappings}/{ei.total_findings_evaluated})")
    print("-----------------------------------------------------------------")
    print(f"Reports saved to:")
    print(f"  - Machine-readable JSON: {json_path}")
    print(f"  - Summary Markdown:      {md_path}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
