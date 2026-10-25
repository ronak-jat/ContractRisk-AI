"""Contract Version Comparison API Endpoints for Phase 3"""
import os
import uuid
import logging
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.core.config import settings
from app.models.document import Document, ProcessingStatus
from app.models.schemas import (
    ContractComparisonRequest,
    ContractComparisonResponse,
    DocumentInfo
)
from app.services.contract_comparator import ContractComparator
from app.services.pdf_processor import PDFProcessor
from app.services.rag_service import RAGService
from app.api.admin import increment_metric
from app.api.webhook import send_webhook_event

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/compare", response_model=ContractComparisonResponse)
async def compare_contracts(
    request: ContractComparisonRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Compare two versions of a contract:
    - Verifies both documents are accessible and distinct versions
    - Aligns clauses using multi-factor normalized text and heading similarity
    - Classifies changes as added, removed, modified, or unchanged
    - Detects reordered and renumbered clauses
    - Performs deterministic risk diffing identifying introduced, removed, and modified risks
    - Returns side-by-side alignment, exact character offsets, page citations, and risk delta
    """
    orig_id_str = str(request.original_document_id).strip()
    rev_id_str = str(request.revised_document_id).strip()

    # 1. Verify distinct versions
    if orig_id_str == rev_id_str:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot compare a document version with itself. Please select two distinct document versions."
        )

    # 2. Validate UUID formats
    try:
        orig_uuid = uuid.UUID(orig_id_str)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid original document ID format: {orig_id_str}"
        )

    try:
        rev_uuid = uuid.UUID(rev_id_str)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid revised document ID format: {rev_id_str}"
        )

    # 3. Retrieve both documents
    result_orig = await db.execute(select(Document).where(Document.id == orig_uuid))
    orig_doc = result_orig.scalar_one_or_none()

    result_rev = await db.execute(select(Document).where(Document.id == rev_uuid))
    rev_doc = result_rev.scalar_one_or_none()

    if not orig_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Original document {orig_id_str} not found."
        )

    if not rev_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Revised document {rev_id_str} not found."
        )

    # 4. Verify processing readiness
    if orig_doc.status != ProcessingStatus.COMPLETED or not orig_doc.text_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Original document is not ready (status: {orig_doc.status})."
        )

    if rev_doc.status != ProcessingStatus.COMPLETED or not rev_doc.text_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Revised document is not ready (status: {rev_doc.status})."
        )

    # 5. Execute comparison
    comparator = ContractComparator()
    orig_info = DocumentInfo(
        document_id=str(orig_doc.id),
        filename=orig_doc.filename,
        status=orig_doc.status,
        page_count=orig_doc.page_count,
        created_at=orig_doc.created_at,
        processed_at=orig_doc.processed_at
    )
    rev_info = DocumentInfo(
        document_id=str(rev_doc.id),
        filename=rev_doc.filename,
        status=rev_doc.status,
        page_count=rev_doc.page_count,
        created_at=rev_doc.created_at,
        processed_at=rev_doc.processed_at
    )

    try:
        comparison_response = comparator.compare_documents(
            original_doc=orig_info,
            original_text=orig_doc.text_content,
            revised_doc=rev_info,
            revised_text=rev_doc.text_content,
            use_llm_for_audit=request.use_llm_for_audit
        )
    except Exception as e:
        logger.exception("Comparison error: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing version comparison: {str(e)}"
        )

    # Metrics and Webhook notification
    increment_metric("version_comparisons")
    await send_webhook_event(
        event_type="version_comparison.completed",
        document_id=rev_id_str,
        data={
            "original_document_id": orig_id_str,
            "revised_document_id": rev_id_str,
            "total_aligned_clauses": comparison_response.summary.total_aligned_clauses,
            "modified_clauses": comparison_response.summary.modified_clauses_count,
            "risk_score_delta": comparison_response.summary.risk_score_delta
        }
    )

    return comparison_response


@router.post("/compare/upload", response_model=ContractComparisonResponse, status_code=status.HTTP_201_CREATED)
async def compare_uploaded_contracts(
    original_file: UploadFile = File(..., description="Original version contract PDF"),
    revised_file: UploadFile = File(..., description="Revised version contract PDF"),
    use_llm_for_audit: bool = Form(default=False, description="Use LLM for risk audit"),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload and compare two PDF contract versions in a single workflow.
    Ingests and indexes both documents, then performs side-by-side clause alignment
    and deterministic risk diffing.
    """
    for file in [original_file, revised_file]:
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Filename is missing or empty."
            )
        clean_name = os.path.basename(file.filename.replace("\\", "/"))
        if not clean_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File {clean_name} is not a PDF."
            )

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    pdf_processor = PDFProcessor()
    rag_service = RAGService()

    async def save_and_ingest(file: UploadFile) -> Document:
        clean_name = os.path.basename(file.filename.replace("\\", "/"))
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File {clean_name} is empty (0 bytes)."
            )

        if file_size > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File {clean_name} exceeds maximum size limit."
            )

        content = await file.read()
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File {clean_name} is not a valid PDF document (missing %PDF- header)."
            )

        doc_id = uuid.uuid4()
        stored_filename = f"{doc_id}.pdf"
        file_path = os.path.join(settings.UPLOAD_DIR, stored_filename)

        with open(file_path, "wb") as buffer:
            buffer.write(content)

        try:
            text_content, page_count = pdf_processor.extract_text(file_path)
            if not text_content or not text_content.strip():
                raise ValueError("No readable text found in PDF.")
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not extract readable text from {clean_name}: {str(e)}"
            )

        doc = Document(
            id=doc_id,
            filename=clean_name,
            file_path=file_path,
            file_size=file_size,
            mime_type="application/pdf",
            text_content=text_content,
            page_count=page_count,
            status=ProcessingStatus.COMPLETED,
            processed_at=datetime.utcnow()
        )
        db.add(doc)
        await db.commit()
        await db.refresh(doc)

        # Index into ChromaDB and BM25
        try:
            rag_service.index_document(
                document_id=str(doc.id),
                text=text_content,
                metadata={"filename": clean_name}
            )
        except Exception as e:
            logger.warning("Failed indexing document %s into RAG: %s", str(doc.id), str(e))

        return doc

    doc_orig = await save_and_ingest(original_file)
    doc_rev = await save_and_ingest(revised_file)

    req = ContractComparisonRequest(
        original_document_id=str(doc_orig.id),
        revised_document_id=str(doc_rev.id),
        use_llm_for_audit=use_llm_for_audit
    )

    return await compare_contracts(request=req, db=db)
