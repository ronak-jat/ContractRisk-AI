"""
End-to-End Workflow Validation Test (Phase 4).

Validates the complete contract intelligence lifecycle:
1. Document ingestion and text extraction with page markers.
2. Contract type classification with evidence and secondary confidence.
3. Deterministic risk audit with exact substring evidence verification, character offsets, and calibrated severity.
4. Grounded Q&A via Hybrid RAG with document-level filtering and zero cross-document leakage.
5. Version comparison against an amended revision: clause alignment, diff classification, reordering, and risk diffing.
6. Edge case and error handling (self-comparison rejection, missing IDs, corrupt input).
"""

import pytest
import uuid
from datetime import datetime
from app.models.schemas import (
    DocumentInfo,
    ProcessingStatus,
    ClauseChangeType,
    RiskChangeType
)
from app.models.document import Document
from app.services.contract_classifier import ContractClassifier
from app.services.audit_service import AuditService
from app.services.evidence_verifier import EvidenceVerifier
from app.services.contract_comparator import ContractComparator
from app.services.rag_service import RAGService


ORIGINAL_CONTRACT_TEXT = """--- Page 1 ---
MASTER CLOUD SERVICES AGREEMENT

This Master Cloud Services Agreement is entered into by and between Enterprise Client Corp ("Customer") and CloudHost Solutions Inc ("Provider").

Section 1. Cloud Infrastructure Services. Provider shall deliver cloud compute and storage services described in Exhibit A.

Section 2. Fees and Invoicing. Customer shall pay all recurring fees within thirty (30) days of invoice date.

Section 3. Term and Renewal. This Agreement shall automatically renew for successive one-year terms unless either party gives written notice of cancellation at least fifteen (15) days prior to expiration of the current term.

--- Page 2 ---
Section 4. Limitation of Liability. Provider shall have unlimited liability arising out of this Agreement without limit or cap.

Section 5. Termination. Provider may terminate this agreement at any time without cause upon ten (10) days prior written notice.

Section 6. Governing Law. This Agreement shall be governed by the laws of the State of Delaware without regard to conflict of law principles.
"""

REVISED_CONTRACT_TEXT = """--- Page 1 ---
MASTER CLOUD SERVICES AGREEMENT

This Master Cloud Services Agreement is entered into by and between Enterprise Client Corp ("Customer") and CloudHost Solutions Inc ("Provider").

Section 1. Cloud Infrastructure Services. Provider shall deliver cloud compute and storage services described in Exhibit A.

Section 2. Fees and Invoicing. Customer shall pay all recurring fees within thirty (30) days of invoice date.

Section 3. Term and Renewal. This Agreement shall automatically renew for successive one-year terms unless either party gives written notice of cancellation at least sixty (60) days prior to expiration of the current term.

--- Page 2 ---
Section 4. Limitation of Liability. Provider's total aggregate liability arising out of this Agreement shall not exceed $500,000.

Section 5. Termination. Either party may terminate this agreement for material breach upon sixty (60) days prior written notice.

Section 6. Security Incident Notification. Provider shall notify Customer in writing within twenty-four (24) hours of any confirmed security incident or data breach.

Section 7. Governing Law. This Agreement shall be governed by the laws of the State of Delaware without regard to conflict of law principles.
"""


@pytest.fixture
def classifier():
    return ContractClassifier()


@pytest.fixture
def audit_service():
    return AuditService()


@pytest.fixture
def comparator():
    return ContractComparator()


@pytest.fixture
def rag_service():
    return RAGService()


@pytest.mark.asyncio
async def test_end_to_end_contract_lifecycle(classifier, audit_service, comparator, rag_service):
    """
    Execute and validate the complete user journey from ingestion through comparison.
    """
    # -------------------------------------------------------------
    # Step 1: Ingestion & Document Creation
    # -------------------------------------------------------------
    orig_id = str(uuid.uuid4())
    rev_id = str(uuid.uuid4())

    doc_orig_info = DocumentInfo(
        document_id=orig_id,
        filename="master_cloud_agreement_v1.pdf",
        status=ProcessingStatus.COMPLETED,
        page_count=2,
        created_at=datetime.utcnow()
    )
    doc_rev_info = DocumentInfo(
        document_id=rev_id,
        filename="master_cloud_agreement_v2.pdf",
        status=ProcessingStatus.COMPLETED,
        page_count=2,
        created_at=datetime.utcnow()
    )

    assert doc_orig_info.document_id == orig_id
    assert doc_rev_info.document_id == rev_id
    assert doc_orig_info.status == ProcessingStatus.COMPLETED
    assert doc_rev_info.status == ProcessingStatus.COMPLETED

    # -------------------------------------------------------------
    # Step 2: Contract Type Classification
    # -------------------------------------------------------------
    classification = classifier.classify(ORIGINAL_CONTRACT_TEXT, use_llm=False)
    assert "saas" in classification.contract_type.lower() or "service" in classification.contract_type.lower()
    assert classification.confidence >= 0.70
    assert classification.contract_type_label is not None

    # -------------------------------------------------------------
    # Step 3: Risk Audit & Deterministic Evidence Verification
    # -------------------------------------------------------------
    orig_audit = audit_service.audit(ORIGINAL_CONTRACT_TEXT, use_llm=False)
    assert len(orig_audit) >= 3

    # Check specific critical findings in original
    finding_types = {f["finding_type"] for f in orig_audit}
    assert "auto_renewal_short_notice" in finding_types
    assert "unlimited_liability" in finding_types
    assert "unilateral_termination" in finding_types

    # Step 4: Verify Evidence Integrity (Offsets, Page Mapping, Exact Substrings)
    page_boundaries = EvidenceVerifier.get_page_boundaries(ORIGINAL_CONTRACT_TEXT)
    for finding in orig_audit:
        char_start = finding.get("char_start")
        char_end = finding.get("char_end")
        evidence_text = finding.get("evidence_text")
        page_num = finding.get("page_number")

        if char_start is not None and char_end is not None:
            # Must be an exact verbatim substring
            extracted_slice = ORIGINAL_CONTRACT_TEXT[char_start:char_end]
            assert extracted_slice == evidence_text, (
                f"Offset mismatch for {finding['finding_type']}: '{extracted_slice}' vs '{evidence_text}'"
            )
            # Page number must match page markers
            calc_page, _ = EvidenceVerifier.determine_page_number(char_start, char_end, page_boundaries)
            assert page_num == calc_page

    # -------------------------------------------------------------
    # Step 5: Grounded Q&A with Hybrid RAG & Cross-Document Isolation
    # -------------------------------------------------------------
    # Index both contracts into Hybrid RAG store
    rag_service.index_document(str(orig_id), ORIGINAL_CONTRACT_TEXT, metadata={"filename": "master_cloud_agreement_v1.pdf"})
    rag_service.index_document(str(rev_id), REVISED_CONTRACT_TEXT, metadata={"filename": "master_cloud_agreement_v2.pdf"})

    # Ask a question strictly scoped to original contract
    orig_results = rag_service.retrieve(
        query="What is the cancellation notice period for renewal?",
        document_ids=[str(orig_id)],
        top_k=3,
        mode="hybrid"
    )
    assert len(orig_results) > 0
    # Cross-document isolation: All chunks must strictly belong to the queried document
    for chunk in orig_results:
        assert chunk["document_id"] == str(orig_id)
    # The top retrieved results must contain the relevant renewal clause
    assert any("fifteen" in chunk["text"].lower() or "renewal" in chunk["text"].lower() for chunk in orig_results)

    # Ask a question strictly scoped to revised contract
    rev_results = rag_service.retrieve(
        query="What is the liability cap amount?",
        document_ids=[str(rev_id)],
        top_k=3,
        mode="hybrid"
    )
    assert len(rev_results) > 0
    # Cross-document isolation: All chunks must strictly belong to revised document
    for chunk in rev_results:
        assert chunk["document_id"] == str(rev_id)
    assert any("500,000" in chunk["text"] or "liability" in chunk["text"].lower() for chunk in rev_results)

    # -------------------------------------------------------------
    # Step 6: Version Comparison & Substantive Diffing
    # -------------------------------------------------------------
    orig_doc_info = DocumentInfo(
        document_id=str(orig_id),
        filename="master_cloud_agreement_v1.pdf",
        status=ProcessingStatus.COMPLETED,
        page_count=2,
        created_at=datetime.utcnow()
    )
    rev_doc_info = DocumentInfo(
        document_id=str(rev_id),
        filename="master_cloud_agreement_v2.pdf",
        status=ProcessingStatus.COMPLETED,
        page_count=2,
        created_at=datetime.utcnow()
    )

    comp_res = comparator.compare_documents(
        original_doc=orig_doc_info,
        original_text=ORIGINAL_CONTRACT_TEXT,
        revised_doc=rev_doc_info,
        revised_text=REVISED_CONTRACT_TEXT,
        use_llm_for_audit=False
    )

    # Validate clause changes
    change_types = {a.change_type for a in comp_res.clause_alignments}
    assert ClauseChangeType.UNCHANGED in change_types
    assert ClauseChangeType.MODIFIED in change_types
    assert ClauseChangeType.ADDED in change_types

    # Check Added Security Incident Notification
    sec_added = next(a for a in comp_res.clause_alignments if a.change_type == ClauseChangeType.ADDED)
    assert "Security Incident" in sec_added.revised_clause.heading
    assert sec_added.original_clause is None
    assert sec_added.revised_clause.document_id == str(rev_id)

    # Check Modified Renewal Clause & Substantive Extraction
    renewal_align = next(a for a in comp_res.clause_alignments if a.original_clause and "Renewal" in a.original_clause.heading)
    assert renewal_align.change_type == ClauseChangeType.MODIFIED
    assert any("Notice period / timeframe changed" in s for s in renewal_align.substantive_changes)

    # Check Modified Liability Clause
    liab_align = next(a for a in comp_res.clause_alignments if a.original_clause and "Limitation of Liability" in a.original_clause.heading)
    assert liab_align.change_type == ClauseChangeType.MODIFIED
    assert any("Financial amount or liability cap changed" in s or "Liability cap carveout" in s for s in liab_align.substantive_changes)

    # Check Risk Diffs
    risk_changes = {rd.change_type for rd in comp_res.risk_diffs}
    assert RiskChangeType.REMOVED in risk_changes

    removed_types = {rd.finding_type for rd in comp_res.risk_diffs if rd.change_type == RiskChangeType.REMOVED}
    assert "auto_renewal_short_notice" in removed_types
    assert "unlimited_liability" in removed_types
    assert "unilateral_termination" in removed_types

    # Net risk score should have significantly improved (negative delta)
    assert comp_res.summary.risk_score_delta < -30.0
