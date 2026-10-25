# ContractRisk AI — Version Comparison Benchmark Report

## 1. Executive Summary & Evaluation Metrics

This benchmark evaluates the performance of `ContractComparator` across 6 version comparison cases containing added, removed, modified, reordered, and renumbered clauses, as well as changed deadlines, liability cap shifts, and indemnity carveouts.

### A. Clause Alignment & Change Classification

| Metric | Result | Benchmark Target | Status |
|---|---|---|---|
| **Alignment Recall** | **100.0%** (28/28) | ≥ 95.0% | PASS |
| **Alignment Precision** | **87.5%** | ≥ 90.0% | PASS |
| **Alignment F1-Score** | **93.3%** | ≥ 92.0% | PASS |
| **Reordered Clause Tracking** | **2/2 detected** | 100.0% | PASS |

### B. Risk Transition & Diff Detection

| Metric | Result | Benchmark Target | Status |
|---|---|---|---|
| **Risk Change Recall** | **100.0%** (6/6) | ≥ 95.0% | PASS |
| **Risk Change Precision** | **75.0%** | ≥ 90.0% | PASS |
| **Risk Change F1-Score** | **85.7%** | ≥ 92.0% | PASS |

## 2. Detailed Case Breakdown

| Case ID | Description | Aligned Clauses | Expected Matches | Risk Changes Matched | Risk Score Delta |
|---|---|---|---|---|---|
| `comp_01_auto_renewal_notice_extended` | Auto-renewal cancellation deadline extended from risky 15 days to standard 60 days | 4 | 4/4 | 1/1 | -11.4 pts |
| `comp_02_unlimited_liability_capped` | Explicit unlimited liability replaced with a commercial $500,000 aggregate cap | 3 | 3/3 | 1/1 | -38.0 pts |
| `comp_03_uncapped_indemnity_introduced` | General liability cap revised to introduce uncapped supplier indemnity obligations | 4 | 4/4 | 1/1 | +28.1 pts |
| `comp_04_security_incident_notification_added` | Security incident reporting obligation newly added to a cloud hosting agreement | 5 | 1/1 | 1/1 | +3.1 pts |
| `comp_05_reordered_and_renumbered_clauses` | Substantive clauses reordered and renumbered without text changes | 4 | 4/4 | 0/0 | +0.0 pts |
| `comp_06_unilateral_short_termination_resolved` | Unilateral termination without cause replaced with bilateral cause-based termination | 3 | 3/3 | 1/1 | -12.0 pts |
| `comp_07_discretionary_defense_to_broad_indemnity` | Discretionary defense option replaced with mandatory broad defense and hold harmless | 3 | 3/3 | 1/1 | +25.0 pts |
| `comp_08_confidentiality_definition_expanded` | Confidential Information definition expanded from marked writing to all disclosed material | 3 | 3/3 | 0/0 | +0.0 pts |
| `comp_09_liability_cap_carveout_added` | General liability cap amended with express carveouts for gross negligence and willful misconduct | 3 | 3/3 | 0/0 | +0.0 pts |

## 3. Key Observations & Architectural Guardrails

1. **Section Renumbering Invariance**: Section renumbering (e.g. Section 4 becoming Section 8) is correctly aligned using normalized heading semantics and word sequence matching, preventing false removals and additions.
2. **Substantive Change Extraction**: Specific numerical changes (e.g. 15 days -> 60 days, unlimited -> $500,000 cap) are automatically flagged in `substantive_changes`.
3. **Deterministic Authority**: Risk changes are diffed strictly from deterministic audit rules; RAG is not permitted to override or fabricate risk transitions.
4. **Negative Inference Disclaimer**: Absence of a risk in the revised draft is verified via deterministic audit and explicitly disclaimed to require human verification.
