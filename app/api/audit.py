"""Contract audit endpoint"""
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
import uuid

from datetime import datetime
from app.core.database import get_db
from app.models.schemas import (
    AuditRequest,
    AuditResponse,
    AuditFinding as AuditFindingSchema,
    ContractClassificationResult,
    ContractClassificationOverrideRequest,
    ContractType
)
from app.models.document import Document, AuditFinding, ProcessingStatus, SeverityLevel
from app.services.audit_service import AuditService
from app.services.contract_classifier import ContractClassifier
from app.api.admin import increment_metric
from app.api.webhook import send_webhook_event

router = APIRouter()


@router.post("/audit", response_model=AuditResponse)
async def audit_contract(
    request: AuditRequest,
    use_llm: bool = Query(True, description="Use LLM audit (True) or rule-based (False)"),
    db: AsyncSession = Depends(get_db)
):
    """
    Audit a contract for risky clauses

    - **document_id**: UUID of the document to audit
    - **use_llm**: Toggle between LLM and rule-based audit
    - Returns list of findings with severity, evidence, and recommendations
    """
    # Validate document ID
    try:
        doc_uuid = uuid.UUID(request.document_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document ID format"
        )

    # Get document from database
    result = await db.execute(
        select(Document).where(Document.id == doc_uuid)
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {request.document_id} not found"
        )

    # Check if document was successfully processed
    if document.status != ProcessingStatus.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document is not ready for audit. Status: {document.status}"
        )

    if not document.text_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document has no text content"
        )

    # 1. Retrieve or perform contract classification before auditing
    classifier = ContractClassifier()
    classification_res: ContractClassificationResult

    if document.classification:
        try:
            classification_res = ContractClassificationResult(**document.classification)
        except Exception:
            classification_res = classifier.classify(document.text_content, use_llm=use_llm)
            document.contract_type = classification_res.contract_type
            document.classification = classification_res.model_dump()
            await db.commit()
    else:
        classification_res = classifier.classify(document.text_content, use_llm=use_llm)
        document.contract_type = classification_res.contract_type
        document.classification = classification_res.model_dump()
        await db.commit()

    # 2. Perform audit tailored to contract type
    audit_service = AuditService()
    try:
        findings = audit_service.audit(
            text=document.text_content,
            use_llm=use_llm,
            contract_type=classification_res.contract_type
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audit failed: {str(e)}"
        )

    # Calculate risk score
    risk_score = audit_service.calculate_risk_score(findings)

    # Delete existing audit findings for this document to prevent duplicate accumulation
    await db.execute(
        delete(AuditFinding).where(AuditFinding.document_id == doc_uuid)
    )

    # Save findings to database with full evidence metadata
    for finding in findings:
        meta = dict(finding.get("finding_metadata") or {})
        meta["severity_reason"] = finding.get("severity_reason") or meta.get("severity_reason")
        meta["impact_category"] = finding.get("impact_category") or meta.get("impact_category")
        meta["context_dependent"] = bool(finding.get("context_dependent") or meta.get("context_dependent"))
        meta["evidence_confidence"] = finding.get("evidence_confidence") or finding.get("confidence")
        meta["is_cross_clause"] = bool(finding.get("is_cross_clause"))
        meta["interaction_explanation"] = finding.get("interaction_explanation")
        meta["evidence_passages"] = finding.get("evidence_passages") or []

        audit_finding = AuditFinding(
            document_id=doc_uuid,
            finding_type=finding.get("finding_type", "unknown"),
            description=finding.get("description", ""),
            severity=SeverityLevel(finding.get("severity", "medium")),
            evidence_text=finding.get("evidence_text"),
            page_number=finding.get("page_number") or finding.get("page"),
            char_start=finding.get("char_start"),
            char_end=finding.get("char_end"),
            recommendation=finding.get("recommendation"),
            finding_metadata=meta
        )
        db.add(audit_finding)

    await db.commit()

    # Calculate verified, review, and cross-clause metrics
    verified_count = sum(1 for f in findings if f.get("evidence_verified", False))
    review_count = sum(1 for f in findings if f.get("review_required", False))
    cross_clause_count = sum(1 for f in findings if f.get("is_cross_clause", False))

    # Increment metrics
    increment_metric("audits_completed")

    # Trigger webhook event
    await send_webhook_event(
        event_type="audit.completed",
        document_id=request.document_id,
        data={
            "audit_method": "llm" if use_llm else "rule-based",
            "contract_type": classification_res.contract_type,
            "total_findings": len(findings),
            "verified_findings": verified_count,
            "review_required_count": review_count,
            "cross_clause_findings_count": cross_clause_count,
            "risk_score": risk_score,
            "status": "completed"
        }
    )

    # Build response with full evidence metadata
    formatted_findings = [
        AuditFindingSchema(
            finding_type=f.get("finding_type"),
            title=f.get("title"),
            description=f.get("description"),
            severity=SeverityLevel(f.get("severity", "medium")),
            evidence_text=f.get("evidence_text"),
            page=f.get("page"),
            page_number=f.get("page_number") or f.get("page"),
            char_start=f.get("char_start"),
            char_end=f.get("char_end"),
            recommendation=f.get("recommendation"),
            risk_explanation=f.get("risk_explanation"),
            evidence_verified=f.get("evidence_verified", False),
            evidence_match_type=f.get("evidence_match_type", "unverified"),
            confidence=f.get("confidence"),
            review_required=f.get("review_required", False),
            review_reason=f.get("review_reason"),
            severity_reason=f.get("severity_reason") or f.get("finding_metadata", {}).get("severity_reason"),
            impact_category=f.get("impact_category") or f.get("finding_metadata", {}).get("impact_category"),
            context_dependent=bool(f.get("context_dependent") or f.get("finding_metadata", {}).get("context_dependent")),
            evidence_confidence=f.get("evidence_confidence") or f.get("confidence"),
            is_cross_clause=bool(f.get("is_cross_clause")),
            interaction_explanation=f.get("interaction_explanation"),
            source_clauses=f.get("source_clauses") or [],
            evidence_passages=f.get("evidence_passages") or [],
            finding_metadata=f.get("finding_metadata") or {}
        )
        for f in findings
    ]

    return AuditResponse(
        document_id=request.document_id,
        findings=formatted_findings,
        total_findings=len(formatted_findings),
        verified_findings=verified_count,
        review_required_count=review_count,
        cross_clause_findings_count=cross_clause_count,
        risk_score=risk_score,
        scoring_methodology="diminishing_returns_confidence_weighted",
        classification=classification_res
    )


@router.get("/documents/{document_id}/classification", response_model=ContractClassificationResult)
async def get_document_classification(
    document_id: str,
    use_llm: bool = Query(True, description="Whether to use LLM if classification needs to be computed"),
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve or compute contract type classification for a document.
    """
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document ID format"
        )

    result = await db.execute(
        select(Document).where(Document.id == doc_uuid)
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found"
        )

    if not document.text_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document has no text content"
        )

    # Return cached classification if present
    if document.classification:
        try:
            return ContractClassificationResult(**document.classification)
        except Exception:
            pass

    # Compute and persist classification
    classifier = ContractClassifier()
    classification_res = classifier.classify(document.text_content, use_llm=use_llm)
    document.contract_type = classification_res.contract_type
    document.classification = classification_res.model_dump()
    await db.commit()

    return classification_res


@router.post("/documents/{document_id}/classification/override", response_model=ContractClassificationResult)
async def override_document_classification(
    document_id: str,
    override: ContractClassificationOverrideRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Allow user to confirm or manually override the contract type classification.
    """
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document ID format"
        )

    result = await db.execute(
        select(Document).where(Document.id == doc_uuid)
    )
    document = result.scalar_one_or_none()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found"
        )

    # Validate target contract type
    target_type = override.contract_type.strip().lower()
    valid_types = {t.value for t in ContractType}
    if target_type not in valid_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid contract type '{override.contract_type}'. Allowed types: {sorted(list(valid_types))}"
        )

    # Preserve any existing evidence or secondary types
    existing = document.classification or {}
    updated_result = ContractClassificationResult(
        contract_type=target_type,
        contract_type_label=ContractClassifier.get_type_label(target_type),
        secondary_types=existing.get("secondary_types", []),
        secondary_classifications=existing.get("secondary_classifications", []),
        confidence=1.0,
        evidence_text=existing.get("evidence_text"),
        evidence_verified=True,
        reasoning=f"User manually confirmed/overrode classification: {override.reason}",
        review_required=False,
        review_reason=None,
        classifier_version=ContractClassifier.VERSION,
        classified_by="user_override",
        classified_at=datetime.utcnow().isoformat(),
        relevant_risk_categories=ContractClassifier.get_relevant_risk_checks(target_type)
    )

    document.contract_type = target_type
    document.classification = updated_result.model_dump()
    await db.commit()

    return updated_result

