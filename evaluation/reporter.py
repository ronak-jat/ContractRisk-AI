"""Report generator for ContractRisk AI Evaluation Framework

Produces machine-readable JSON and human-readable Markdown evaluation summaries.
Clearly separates evidence-match fidelity from legal interpretation accuracy.
"""
import json
from pathlib import Path
from typing import Optional
from evaluation.schemas import EvaluationSummaryReport


class EvaluationReporter:
    """Formats and exports evaluation metrics to JSON and Markdown reports"""

    @staticmethod
    def save_json_report(report: EvaluationSummaryReport, output_path: Path) -> Path:
        """Save complete machine-readable evaluation report to JSON"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dumped = report.model_dump()
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dumped, f, indent=2)
        return output_path

    @staticmethod
    def generate_markdown_summary(report: EvaluationSummaryReport) -> str:
        """
        Generate comprehensive, human-readable Markdown evaluation summary.
        Clearly distinguishes evidence matching accuracy from legal interpretation accuracy.
        """
        cm = report.classification_metrics
        ei = report.evidence_integrity

        md_lines = [
            "# ContractRisk AI — Evaluation & Benchmark Report",
            "",
            f"**Framework Version**: `{report.framework_version}`  ",
            f"**Dataset Version**: `{report.dataset_version}`  ",
            f"**Evaluated At**: `{report.evaluated_at}`  ",
            f"**Total Evaluation Cases**: `{report.total_test_cases}`  ",
            "",
            "---",
            "",
            "## 1. Executive Summary & Key Metrics",
            "",
            "| Evaluation Dimension | Metric | Score / Value | Status |",
            "| :--- | :--- | :--- | :--- |",
            f"| **Contract Classification** | Primary Type Accuracy | **{cm.primary_accuracy:.1f}%** ({cm.primary_correct}/{cm.total_contracts}) | " + ("PASS" if cm.primary_accuracy >= 90 else "REVIEW") + " |",
            f"| **Negative Classification** | Ancillary Clause Filtering | **{cm.negative_classification_accuracy:.1f}%** ({cm.negative_classification_passed}/{cm.negative_classification_tests}) | " + ("PASS" if cm.negative_classification_accuracy >= 90 else "REVIEW") + " |",
            f"| **Mixed-Purpose Classification** | Dual Relationship Recall | **{cm.mixed_purpose_accuracy:.1f}%** ({cm.mixed_purpose_correct}/{cm.mixed_purpose_total}) | " + ("PASS" if cm.mixed_purpose_accuracy >= 80 else "REVIEW") + " |",
            f"| **Risk Detection Precision** | Macro Precision | **{report.overall_risk_precision * 100:.1f}%** | " + ("PASS" if report.overall_risk_precision >= 0.8 else "REVIEW") + " |",
            f"| **Risk Detection Recall** | Macro Recall | **{report.overall_risk_recall * 100:.1f}%** | " + ("PASS" if report.overall_risk_recall >= 0.8 else "REVIEW") + " |",
            f"| **Risk Detection F1-Score** | Combined Balance | **{report.overall_risk_f1 * 100:.1f}%** | " + ("PASS" if report.overall_risk_f1 >= 0.8 else "REVIEW") + " |",
            f"| **Severity Calibration** | Exact Severity Agreement | **{report.overall_severity_agreement_rate:.1f}%** | " + ("PASS" if report.overall_severity_agreement_rate >= 80 else "REVIEW") + " |",
            f"| **Evidence Substring Fidelity** | Exact Text Slice | **{ei.substring_match_rate:.1f}%** ({ei.exact_substring_matches}/{ei.total_findings_evaluated}) | " + ("PASS" if ei.substring_match_rate >= 95 else "REVIEW") + " |",
            f"| **Evidence Coordinate Validity** | Char Offset Accuracy | **{ei.offset_validity_rate:.1f}%** ({ei.valid_character_offsets}/{ei.total_findings_evaluated}) | " + ("PASS" if ei.offset_validity_rate >= 95 else "REVIEW") + " |",
            "",
            "> [!NOTE]",
            "> **Distinction between Evidence Matching and Legal Interpretation:**",
            "> - **Evidence Matching Fidelity** ({ei.substring_match_rate:.1f}%) measures whether citations are authentic verbatim substrings from the source document text.",
            "> - **Legal Interpretation Accuracy** (Precision: {report.overall_risk_precision * 100:.1f}%, Severity Agreement: {report.overall_severity_agreement_rate:.1f}%) measures whether identified clauses represent actionable legal risks and correct severities under user assumptions.",
            "",
            "---",
            "",
            "## 2. Risk Detection & Severity Agreement by Category",
            "",
            "| Risk Category | TP | FP | FN | Precision | Recall | F1-Score | Severity Agreement |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        # Only list categories that have test activity
        active_cats = [
            c for c, m in report.category_metrics.items()
            if (m.true_positives + m.false_positives + m.false_negatives) > 0
        ]
        active_cats.sort()

        for cat in active_cats:
            m = report.category_metrics[cat]
            md_lines.append(
                f"| `{cat}` | {m.true_positives} | {m.false_positives} | {m.false_negatives} | "
                f"{m.precision * 100:.1f}% | {m.recall * 100:.1f}% | {m.f1_score * 100:.1f}% | "
                f"{m.severity_agreement_rate:.1f}% ({m.severity_matches}/{m.severity_matches + m.severity_mismatches}) |"
            )

        md_lines.extend([
            "",
            f"**Totals**: True Positives: `{report.total_true_positives}`, False Positives: `{report.total_false_positives}`, False Negatives: `{report.total_false_negatives}`",
            "",
            "---",
            "",
            "## 3. Evidence Integrity & Coordinate Audit",
            "",
            f"- **Total Evidence Findings Checked**: `{ei.total_findings_evaluated}`",
            f"- **Exact Substring Match Rate**: `{ei.substring_match_rate:.1f}%` ({ei.exact_substring_matches}/{ei.total_findings_evaluated})",
            f"- **Valid Character Offsets**: `{ei.offset_validity_rate:.1f}%` ({ei.valid_character_offsets}/{ei.total_findings_evaluated})",
            f"- **Valid Page Number Mappings**: `{ei.page_mapping_rate:.1f}%` ({ei.valid_page_mappings}/{ei.total_findings_evaluated})",
            f"- **Unverified Findings Flagged**: `{ei.unverified_findings_count}`",
            "",
            "---",
            "",
            "## 4. Difficult & Edge-Case Benchmark Breakdown",
            "",
            "| Case ID | Category | Scenario / Difficulty | Primary Prediction | Risk Detection | Evidence Valid |",
            "| :--- | :--- | :--- | :--- | :--- | :---: |",
        ])

        for cr in report.case_results:
            cid = cr["case_id"]
            cat = cr["category_focus"]
            diff = cr["difficulty"]
            cls_status = "Correct (" + cr["classification"]["predicted_primary"] + ")" if cr["classification"]["primary_match"] else "Mismatch"

            fps = sum(cnts["fp"] for cnts in cr["category_counts"].values())
            fns = sum(cnts["fn"] for cnts in cr["category_counts"].values())
            tps = sum(cnts["tp"] for cnts in cr["category_counts"].values())

            if fps == 0 and fns == 0:
                risk_status = f"Accurate (TP={tps})"
            else:
                risk_status = f"Deviation (TP={tps}, FP={fps}, FN={fns})"

            ev_ok = "PASS" if cr["evidence_stats"]["total_findings"] == cr["evidence_stats"]["substring_matches"] else "FAIL"

            md_lines.append(
                f"| `{cid}` | `{cat}` | {diff} | {cls_status} | {risk_status} | {ev_ok} |"
            )

        md_lines.extend([
            "",
            "---",
            "",
            "## 5. Limitations & Regulatory Disclaimer",
            "",
            "> [!IMPORTANT]",
            "> **Disclaimer**: Automated benchmark evaluations test software consistency, heuristic coverage, and pattern precision. Passing test scores do not constitute formal legal advice, guarantee enforceability in specific courts, or replace review by licensed legal counsel. Contract interpretation inherently depends on operative jurisdiction, party bargaining power, and extrinsic transaction history.",
            ""
        ])

        return "\n".join(md_lines)

    @classmethod
    def save_markdown_report(cls, report: EvaluationSummaryReport, output_path: Path) -> Path:
        """Save human-readable Markdown evaluation summary to disk"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary_md = cls.generate_markdown_summary(report)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary_md)
        return output_path
