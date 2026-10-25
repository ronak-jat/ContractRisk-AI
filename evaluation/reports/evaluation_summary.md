# ContractRisk AI — Evaluation & Benchmark Report

**Framework Version**: `v1.0.0`  
**Dataset Version**: `v1.0.0`  
**Evaluated At**: `2026-10-25T05:52:11.013623Z`  
**Total Evaluation Cases**: `24`  

---

## 1. Executive Summary & Key Metrics

| Evaluation Dimension | Metric | Score / Value | Status |
| :--- | :--- | :--- | :--- |
| **Contract Classification** | Primary Type Accuracy | **100.0%** (24/24) | PASS |
| **Negative Classification** | Ancillary Clause Filtering | **100.0%** (2/2) | PASS |
| **Mixed-Purpose Classification** | Dual Relationship Recall | **100.0%** (1/1) | PASS |
| **Risk Detection Precision** | Macro Precision | **100.0%** | PASS |
| **Risk Detection Recall** | Macro Recall | **87.5%** | PASS |
| **Risk Detection F1-Score** | Combined Balance | **93.3%** | PASS |
| **Severity Calibration** | Exact Severity Agreement | **100.0%** | PASS |
| **Evidence Substring Fidelity** | Exact Text Slice | **100.0%** (16/16) | PASS |
| **Evidence Coordinate Validity** | Char Offset Accuracy | **100.0%** (16/16) | PASS |

> [!NOTE]
> **Distinction between Evidence Matching and Legal Interpretation:**
> - **Evidence Matching Fidelity** ({ei.substring_match_rate:.1f}%) measures whether citations are authentic verbatim substrings from the source document text.
> - **Legal Interpretation Accuracy** (Precision: {report.overall_risk_precision * 100:.1f}%, Severity Agreement: {report.overall_severity_agreement_rate:.1f}%) measures whether identified clauses represent actionable legal risks and correct severities under user assumptions.

---

## 2. Risk Detection & Severity Agreement by Category

| Risk Category | TP | FP | FN | Precision | Recall | F1-Score | Severity Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `auto_renewal_short_notice` | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (1/1) |
| `broad_indemnity` | 3 | 0 | 2 | 100.0% | 60.0% | 75.0% | 100.0% (3/3) |
| `data_retention_risk` | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (1/1) |
| `ip_transfer` | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (1/1) |
| `security_incident_notification` | 3 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (3/3) |
| `unfavorable_jurisdiction` | 2 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (2/2) |
| `unilateral_termination` | 2 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (2/2) |
| `unlimited_liability` | 1 | 0 | 0 | 100.0% | 100.0% | 100.0% | 100.0% (1/1) |

**Totals**: True Positives: `14`, False Positives: `0`, False Negatives: `2`

---

## 3. Evidence Integrity & Coordinate Audit

- **Total Evidence Findings Checked**: `16`
- **Exact Substring Match Rate**: `100.0%` (16/16)
- **Valid Character Offsets**: `100.0%` (16/16)
- **Valid Page Number Mappings**: `100.0%` (16/16)
- **Unverified Findings Flagged**: `0`

---

## 4. Difficult & Edge-Case Benchmark Breakdown

| Case ID | Category | Scenario / Difficulty | Primary Prediction | Risk Detection | Evidence Valid |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `eval_cls_01_service_confidentiality_only` | `classification` | difficult | Correct (service) | Accurate (TP=0) | PASS |
| `eval_cls_02_service_ip_grant_only` | `classification` | difficult | Correct (service) | Accurate (TP=0) | PASS |
| `eval_cls_03_genuine_mixed_purpose` | `classification` | standard | Correct (service) | Accurate (TP=0) | PASS |
| `eval_auto_01_positive_short_notice` | `auto_renewal_short_notice` | standard | Correct (service) | Accurate (TP=1) | PASS |
| `eval_auto_02_negative_long_notice` | `auto_renewal_short_notice` | standard | Correct (service) | Accurate (TP=0) | PASS |
| `eval_liab_01_positive_unlimited_liability` | `unlimited_liability` | standard | Correct (service) | Accurate (TP=1) | PASS |
| `eval_liab_02_negative_capped_liability` | `unlimited_liability` | standard | Correct (service) | Accurate (TP=0) | PASS |
| `eval_ind_01_broad_uncapped` | `broad_indemnity` | difficult | Correct (service) | Deviation (TP=0, FP=0, FN=1) | PASS |
| `eval_ind_02_indemnity_subject_to_general_cap` | `broad_indemnity` | difficult | Correct (service) | Deviation (TP=0, FP=0, FN=1) | PASS |
| `eval_ind_03_indemnity_no_cap_in_provisions` | `broad_indemnity` | difficult | Correct (service) | Accurate (TP=1) | PASS |
| `eval_term_01_unilateral_termination_positive` | `unilateral_termination` | standard | Correct (service) | Accurate (TP=1) | PASS |
| `eval_term_02_mutual_termination_negative` | `unilateral_termination` | standard | Correct (service) | Accurate (TP=0) | PASS |
| `eval_ip_01_broad_ip_assignment_positive` | `ip_transfer` | standard | Correct (contractor) | Accurate (TP=1) | PASS |
| `eval_ip_02_standard_ip_carveout_negative` | `ip_transfer` | difficult | Correct (contractor) | Accurate (TP=0) | PASS |
| `eval_ret_01_indefinite_data_retention_positive` | `data_retention_risk` | standard | Correct (service) | Accurate (TP=1) | PASS |
| `eval_ret_02_scheduled_data_destruction_negative` | `data_retention_risk` | standard | Correct (service) | Accurate (TP=0) | PASS |
| `eval_sec_01_missing_notification_positive` | `security_incident_notification` | difficult | Correct (service) | Accurate (TP=1) | PASS |
| `eval_sec_02_obligation_without_deadline_positive` | `security_incident_notification` | difficult | Correct (service) | Accurate (TP=1) | PASS |
| `eval_sec_03_defined_deadline_satisfactory` | `security_incident_notification` | standard | Correct (service) | Accurate (TP=1) | PASS |
| `eval_law_01_indian_law_context_dependent` | `unfavorable_jurisdiction` | difficult | Correct (service) | Accurate (TP=1) | PASS |
| `eval_law_02_remote_offshore_forum_positive` | `unfavorable_jurisdiction` | difficult | Correct (service) | Accurate (TP=1) | PASS |
| `eval_edge_01_conflicting_provisions` | `unilateral_termination` | difficult | Correct (service) | Accurate (TP=1) | PASS |
| `eval_edge_02_ocr_noisy_text` | `broad_indemnity` | ocr_noisy | Correct (service) | Accurate (TP=1) | PASS |
| `eval_edge_03_external_agreement_reference` | `broad_indemnity` | difficult | Correct (service) | Accurate (TP=1) | PASS |

---

## 5. Limitations & Regulatory Disclaimer

> [!IMPORTANT]
> **Disclaimer**: Automated benchmark evaluations test software consistency, heuristic coverage, and pattern precision. Passing test scores do not constitute formal legal advice, guarantee enforceability in specific courts, or replace review by licensed legal counsel. Contract interpretation inherently depends on operative jurisdiction, party bargaining power, and extrinsic transaction history.
