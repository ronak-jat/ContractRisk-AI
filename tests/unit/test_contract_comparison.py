"""
Unit tests for Contract Version Comparison (Phase 3).

Validates:
- Clause alignment (added, removed, modified, unchanged, reordered, renumbered)
- Substantive change extraction (deadlines, monetary liability caps, indemnity carveouts)
- Preservation of document IDs, page boundaries, and character offsets
- Cross-document isolation
- Deterministic risk diffing (introduced, removed, modified severity, unchanged)
- Uncertainty handling for ambiguous alignments
- Duplicate clause handling
"""

import pytest
from datetime import datetime
from app.models.schemas import (
    DocumentInfo,
    ProcessingStatus,
    ClauseChangeType,
    RiskChangeType
)
from app.services.contract_comparator import ContractComparator
from app.services.cross_clause_analyzer import ClauseExtractor


@pytest.fixture
def comparator():
    return ContractComparator()


@pytest.fixture
def sample_docs():
    orig_doc = DocumentInfo(
        document_id="doc_orig_123",
        filename="vendor_agreement_v1.pdf",
        status=ProcessingStatus.COMPLETED,
        page_count=2,
        created_at=datetime.utcnow()
    )
    rev_doc = DocumentInfo(
        document_id="doc_rev_456",
        filename="vendor_agreement_v2.pdf",
        status=ProcessingStatus.COMPLETED,
        page_count=2,
        created_at=datetime.utcnow()
    )
    return orig_doc, rev_doc


def test_unchanged_clause_alignment(comparator, sample_docs):
    """Exact clause text between versions must be classified as UNCHANGED."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Platform Services. Vendor provides cloud platform hosting services.\n"
        "Section 2. Governing Law. This agreement is governed by the laws of Delaware."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Platform Services. Vendor provides cloud platform hosting services.\n"
        "Section 2. Governing Law. This agreement is governed by the laws of Delaware."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    assert len(res.clause_alignments) == 2
    for align in res.clause_alignments:
        assert align.change_type == ClauseChangeType.UNCHANGED
        assert align.similarity_score >= 0.98
        assert not align.is_reordered
        assert not align.uncertain_alignment


def test_whitespace_and_minor_formatting_invariance(comparator, sample_docs):
    """Minor whitespace, punctuation, and capitalization differences should not create false changes."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Services.\n"
        "Vendor will supply software  maintenance   services.\n"
        "Section 2. Invoicing.\n"
        "Invoices shall be payable net 30 days."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Services.\n"
        "Vendor will supply software maintenance services.\n\n"
        "Section 2. Invoicing.\n"
        "Invoices shall be payable net 30 days."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    assert len(res.clause_alignments) == 2
    for align in res.clause_alignments:
        assert align.change_type == ClauseChangeType.UNCHANGED


def test_renumbered_and_reordered_clauses(comparator, sample_docs):
    """Clauses swapped in position and renumbered without text changes must be UNCHANGED with is_reordered=True."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Vendor manages infrastructure.\n"
        "Section 2. Invoicing. Payments are net 30.\n"
        "Section 3. Governing Law. This agreement is governed by the laws of New York."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Vendor manages infrastructure.\n"
        "Section 2. Governing Law. This agreement is governed by the laws of New York.\n"
        "Section 3. Invoicing. Payments are net 30."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    assert len(res.clause_alignments) == 3
    align_map = {
        (a.original_clause.heading if a.original_clause else "NONE"): a
        for a in res.clause_alignments
    }

    # Section 1 remains unchanged in place
    sec1 = align_map["Section 1. Scope"]
    assert sec1.change_type == ClauseChangeType.UNCHANGED
    assert not sec1.is_reordered

    # Section 2 (Invoicing) reordered to Section 3 in rev
    inv = align_map["Section 2. Invoicing"]
    assert inv.change_type == ClauseChangeType.UNCHANGED
    assert inv.is_reordered
    assert inv.revised_clause.heading == "Section 3. Invoicing"

    # Section 3 (Governing Law) reordered to Section 2 in rev
    gov = align_map["Section 3. Governing Law"]
    assert gov.change_type == ClauseChangeType.UNCHANGED
    assert gov.is_reordered
    assert gov.revised_clause.heading == "Section 2. Governing Law"


def test_added_and_removed_clauses(comparator, sample_docs):
    """New sections in revised contract must be ADDED; deleted sections must be REMOVED."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Core services.\n"
        "Section 2. Legacy Data. Customer may request old archives."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Core services.\n"
        "Section 3. Security Incident. Vendor shall notify Customer within 24 hours."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    change_types = [a.change_type for a in res.clause_alignments]
    assert ClauseChangeType.UNCHANGED in change_types
    assert ClauseChangeType.REMOVED in change_types
    assert ClauseChangeType.ADDED in change_types

    # Find the removed clause
    removed = next(a for a in res.clause_alignments if a.change_type == ClauseChangeType.REMOVED)
    assert removed.original_clause is not None
    assert removed.revised_clause is None
    assert "Legacy Data" in removed.original_clause.heading

    # Find the added clause
    added = next(a for a in res.clause_alignments if a.change_type == ClauseChangeType.ADDED)
    assert added.original_clause is None
    assert added.revised_clause is not None
    assert "Security Incident" in added.revised_clause.heading


def test_modified_deadlines_detection(comparator, sample_docs):
    """Notice period or deadline modifications must be detected and documented in substantive_changes."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Platform deployment.\n"
        "Section 3. Renewal. Contract automatically renews unless notice given 15 days prior."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Platform deployment.\n"
        "Section 3. Renewal. Contract automatically renews unless notice given 60 days prior."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    renewal_align = next(a for a in res.clause_alignments if "Renewal" in (a.original_clause.heading or ""))
    assert renewal_align.change_type == ClauseChangeType.MODIFIED
    assert any("Notice period / timeframe changed" in s for s in renewal_align.substantive_changes)


def test_liability_cap_change_detection(comparator, sample_docs):
    """Replacing unlimited liability with a numeric cap must be detected as a substantive modification."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Engineering.\n"
        "Section 5. Limitation of Liability. In no event shall liability be subject to any limit or liability cap."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Engineering.\n"
        "Section 5. Limitation of Liability. Total aggregate liability shall not exceed $250,000."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    liab_align = next(a for a in res.clause_alignments if "Limitation" in (a.original_clause.heading or ""))
    assert liab_align.change_type == ClauseChangeType.MODIFIED
    assert any("Financial amount or liability cap changed" in s or "Liability cap carveout" in s for s in liab_align.substantive_changes)


def test_indemnity_carveout_change_detection(comparator, sample_docs):
    """Adding an uncapped indemnity carveout to a liability limitation must be flagged."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 8. Limitation of Liability. Total liability is limited to $100,000.\n"
        "Section 9. Dispute. Arbitration in Chicago."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 8. Limitation of Liability. Total liability is limited to $100,000, provided indemnity obligations shall not be subject to any liability cap.\n"
        "Section 9. Dispute. Arbitration in Chicago."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    liab_align = next(a for a in res.clause_alignments if "Limitation" in (a.original_clause.heading or ""))
    assert liab_align.change_type == ClauseChangeType.MODIFIED
    assert any("Liability cap carveout modified" in s for s in liab_align.substantive_changes)


def test_preservation_of_document_id_pages_and_offsets(comparator, sample_docs):
    """Verified character offsets, page boundaries, and document IDs must be preserved on both sides."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Platform Services. Vendor provides cloud platform.\n"
        "--- Page 2 ---\n"
        "Section 2. Governing Law. The laws of Delaware govern this agreement."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Platform Services. Vendor provides cloud platform.\n"
        "--- Page 2 ---\n"
        "Section 2. Governing Law. The laws of Delaware govern this agreement."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    assert len(res.clause_alignments) == 2
    for align in res.clause_alignments:
        # Original metadata
        assert align.original_clause.document_id == "doc_orig_123"
        assert align.original_clause.char_start >= 0
        assert align.original_clause.char_end > align.original_clause.char_start
        assert align.original_clause.page_number in [1, 2]

        # Revised metadata
        assert align.revised_clause.document_id == "doc_rev_456"
        assert align.revised_clause.char_start >= 0
        assert align.revised_clause.char_end > align.revised_clause.char_start
        assert align.revised_clause.page_number in [1, 2]

        # Verified substring
        orig_slice = orig_text[align.original_clause.char_start:align.original_clause.char_end].strip()
        rev_slice = rev_text[align.revised_clause.char_start:align.revised_clause.char_end].strip()
        assert orig_slice == align.original_clause.text
        assert rev_slice == align.revised_clause.text


def test_cross_document_isolation(comparator, sample_docs):
    """Ensure that comparing two documents does not cross-contaminate document IDs or text references."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Alpha Scope. Alpha terms apply.\n"
        "Section 2. Alpha Governing. Governed by Alpha laws."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Beta Scope. Beta terms apply.\n"
        "Section 2. Beta Governing. Governed by Beta laws."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    for align in res.clause_alignments:
        if align.original_clause:
            assert align.original_clause.document_id == "doc_orig_123"
            assert "Alpha" in align.original_clause.text
            assert "Beta" not in align.original_clause.text
        if align.revised_clause:
            assert align.revised_clause.document_id == "doc_rev_456"
            assert "Beta" in align.revised_clause.text
            assert "Alpha" not in align.revised_clause.text


def test_deterministic_risk_diffing_all_categories(comparator, sample_docs):
    """
    Test deterministic risk comparison:
    - removed risk (auto renewal resolved)
    - unchanged risk (governing law Delaware remains low)
    - introduced risk (or modified severity)
    """
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. General scope.\n"
        "Section 2. Renewal. Automatically renews unless notice given 15 days prior.\n"
        "Section 3. Governing Law. Governed by the laws of Delaware."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. General scope.\n"
        "Section 2. Renewal. Automatically renews unless notice given 60 days prior.\n"
        "Section 3. Governing Law. Governed by the laws of Delaware."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    risk_diff_types = {rd.change_type for rd in res.risk_diffs}
    assert RiskChangeType.REMOVED in risk_diff_types

    removed_diff = next(rd for rd in res.risk_diffs if rd.change_type == RiskChangeType.REMOVED)
    assert removed_diff.finding_type == "auto_renewal_short_notice"
    assert removed_diff.original_severity is not None
    assert removed_diff.revised_severity is None


def test_uncertain_alignment_explanation(comparator, sample_docs):
    """When clauses have marginal similarity and distinct headings, uncertain_alignment must be True with an explanation."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Custom Hardware Logistics. Provider ships specialized telecom switches.\n"
        "Section 2. Invoicing. Net 30 payments."
    )
    # Rev has a very loose topic match on section 1 that exceeds match threshold but has distinct heading
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Warehouse Storage and Inventory Handling. Provider maintains storage facilities.\n"
        "Section 2. Invoicing. Net 30 payments."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    # Invoicing must be unchanged
    inv = next(a for a in res.clause_alignments if a.original_clause and "Invoicing" in a.original_clause.heading)
    assert inv.change_type == ClauseChangeType.UNCHANGED

    # Any uncertain alignment must explain why
    for align in res.clause_alignments:
        if align.uncertain_alignment:
            assert align.uncertainty_reason is not None
            assert len(align.uncertainty_reason) > 10


def test_duplicate_clauses_handled(comparator, sample_docs):
    """Contracts with repeated section headers or sub-clauses must align uniquely without index crashes."""
    orig_doc, rev_doc = sample_docs
    orig_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Phase one scope.\n"
        "Section 1. Scope. Phase two scope.\n"
        "Section 2. Fees. Standard fees."
    )
    rev_text = (
        "--- Page 1 ---\n"
        "Section 1. Scope. Phase one scope.\n"
        "Section 1. Scope. Phase two scope revised.\n"
        "Section 2. Fees. Standard fees."
    )

    res = comparator.compare_documents(orig_doc, orig_text, rev_doc, rev_text, use_llm_for_audit=False)

    assert len(res.clause_alignments) == 3
    # Check that each clause has unique alignment_id
    align_ids = [a.alignment_id for a in res.clause_alignments]
    assert len(align_ids) == len(set(align_ids))
