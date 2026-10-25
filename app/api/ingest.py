"""Document ingestion endpoint"""
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List
import os
import uuid
from datetime import datetime

from app.core.database import get_db
from app.core.config import settings
from app.models.schemas import IngestResponse
from app.models.document import Document, ProcessingStatus
from app.services.pdf_processor import PDFProcessor
from app.api.admin import increment_metric
from app.api.webhook import send_webhook_event
from app.services.rag_service import RAGService
from sqlalchemy import select

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_documents(
    files: List[UploadFile] = File(..., description="PDF files to ingest"),
    db: AsyncSession = Depends(get_db)
):
    """
    Ingest one or more PDF documents

    - **files**: List of PDF files to upload
    - Returns list of document IDs for uploaded files
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided"
        )

    if len(files) > 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum batch limit exceeded (maximum 20 files per request)"
        )

    # Create upload directory if it doesn't exist
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    document_ids = []
    pdf_processor = PDFProcessor()
    rag_service = RAGService()

    for file in files:
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Filename is missing or empty"
            )

        clean_filename = os.path.basename(file.filename.replace("\\", "/"))
        if not clean_filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File {clean_filename} is not a PDF"
            )

        # Validate file size
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning

        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File {clean_filename} is empty (0 bytes)"
            )

        if file_size > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File {clean_filename} exceeds maximum size of {settings.MAX_FILE_SIZE} bytes"
            )

        # Read content and validate PDF magic header
        content = await file.read()
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File {clean_filename} is not a valid PDF document (missing %PDF- header)"
            )

        # Generate unique filename using safe extension
        file_id = str(uuid.uuid4())
        unique_filename = f"{file_id}.pdf"
        file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)

        # Save file to disk
        try:
            with open(file_path, "wb") as f:
                f.write(content)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error saving file {clean_filename}: {str(e)}"
            )

        # Extract text from PDF
        try:
            text_content, page_count = pdf_processor.extract_text(file_path)
            
            if not text_content or not text_content.strip():
                raise ValueError("No readable text found in PDF")
            
            processing_status = ProcessingStatus.COMPLETED
            error_message = None
            processed_at = datetime.utcnow()
        except Exception as e:
            # If extraction fails, still save the document but mark as failed
            text_content = None
            page_count = None
            processing_status = ProcessingStatus.FAILED
            error_message = str(e)
            processed_at = None

        # Create document record in database
        document = Document(
            id=uuid.UUID(file_id),
            filename=clean_filename,
            file_path=file_path,
            file_size=file_size,
            mime_type="application/pdf",
            text_content=text_content,
            page_count=page_count,
            status=processing_status,
            error_message=error_message,
            processed_at=processed_at
        )

        db.add(document)
        document_ids.append(file_id)

    # Commit all documents to database
    try:
        await db.commit()
        # Index successfully processed documents for RAG
        for doc_id in document_ids:
            result = await db.execute(
                select(Document).where(Document.id == uuid.UUID(doc_id))
            )
            document = result.scalar_one_or_none()

            if document and document.status == ProcessingStatus.COMPLETED and document.text_content:
                try:
                    rag_service.index_document(
                        document_id=str(document.id),
                        text=document.text_content,
                        metadata={"filename": document.filename}
                    )
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception(
                        "Failed to index document %s", doc_id
                    )
    except Exception as e:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error saving documents to database: {str(e)}"
        )

    # Increment metrics and trigger webhooks for each document
    for doc_id in document_ids:
        increment_metric("documents_ingested")
        # Trigger webhook event
        await send_webhook_event(
            event_type="document.ingested",
            document_id=doc_id,
            data={
                "filename": files[document_ids.index(doc_id)].filename if document_ids.index(doc_id) < len(files) else "unknown",
                "status": "completed"
            }
        )

    return IngestResponse(
        document_ids=document_ids,
        total_files=len(document_ids),
        message=f"Successfully ingested {len(document_ids)} document(s)"
    )


@router.get("/documents")
async def list_documents(
    db: AsyncSession = Depends(get_db)
):
    """
    List all ingested documents.
    """
    from sqlalchemy import select

    result = await db.execute(select(Document).order_by(Document.created_at.desc()))
    documents = result.scalars().all()

    return [
        {
            "document_id": str(d.id),
            "id": str(d.id),
            "filename": d.filename,
            "status": d.status.value if hasattr(d.status, "value") else str(d.status),
            "page_count": d.page_count,
            "file_size": d.file_size,
            "contract_type": d.contract_type,
            "created_at": d.created_at,
            "processed_at": d.processed_at
        }
        for d in documents
    ]


@router.get("/documents/{document_id}")
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get document information by ID

    - **document_id**: UUID of the document
    """
    from sqlalchemy import select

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

    return {
        "document_id": str(document.id),
        "filename": document.filename,
        "status": document.status,
        "page_count": document.page_count,
        "file_size": document.file_size,
        "created_at": document.created_at,
        "processed_at": document.processed_at,
        "error_message": document.error_message
    }
