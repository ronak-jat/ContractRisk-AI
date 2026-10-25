"""RAG question answering endpoint"""
from fastapi import APIRouter, Depends, HTTPException, status, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import uuid
import json
import asyncio

from app.core.database import get_db
from app.core.config import settings
from app.models.schemas import AskRequest, AskResponse, Citation, RetrievalRequest, RetrievalResponse, RetrievalPassage
from app.models.document import Document, ProcessingStatus
from app.services.rag_service import RAGService
from app.api.admin import increment_metric

router = APIRouter()


@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve_passages(
    request: RetrievalRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Retrieve contract passages using Hybrid RAG (Dense + BM25 + Reciprocal Rank Fusion).

    - **query**: Search query or clause terms
    - **document_ids**: Optional list of document IDs to isolate retrieval
    - **top_k**: Number of ranked passages to return (default 5)
    - **mode**: "hybrid" (default), "dense", or "bm25"
    - **rrf_k**: RRF rank smoothing constant (default 60)
    - Returns ranked passages with exact page/char references, component ranks, and retrieval source attribution.
    """
    rag_service = RAGService()

    # Validate document IDs if provided
    validated_doc_ids = None
    if request.document_ids:
        validated_doc_ids = []
        for doc_id in request.document_ids:
            try:
                validated_doc_ids.append(str(uuid.UUID(doc_id)))
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid document ID format: {doc_id}"
                )

        # Ensure documents exist and are indexed
        result = await db.execute(
            select(Document).where(Document.id.in_([uuid.UUID(d) for d in validated_doc_ids]))
        )
        documents = result.scalars().all()

        if len(documents) != len(validated_doc_ids):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="One or more requested documents not found"
            )

        # Check for unindexed or stale documents
        for doc in documents:
            if doc.status == ProcessingStatus.COMPLETED and doc.text_content:
                if not rag_service.is_document_indexed(str(doc.id)):
                    rag_service.index_document(
                        document_id=str(doc.id),
                        text=doc.text_content,
                        metadata={"filename": doc.filename}
                    )

    # Execute retrieval
    try:
        raw_passages = rag_service.retrieve(
            query=request.query,
            document_ids=validated_doc_ids,
            top_k=request.top_k,
            mode=request.mode or "hybrid",
            rrf_k=request.rrf_k
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving passages: {str(e)}"
        )

    # Format passages
    passages = [
        RetrievalPassage(
            chunk_id=p["chunk_id"],
            document_id=str(p["document_id"]),
            text=p["text"],
            page_number=p.get("page_number", 1),
            char_start=p.get("char_start"),
            char_end=p.get("char_end"),
            clause_heading=p.get("clause_heading"),
            dense_rank=p.get("dense_rank"),
            dense_score=p.get("dense_score"),
            bm25_rank=p.get("bm25_rank"),
            bm25_score=p.get("bm25_score"),
            fused_rank=p["fused_rank"],
            rrf_score=p.get("rrf_score"),
            retrieval_source=p.get("retrieval_source", "hybrid")
        )
        for p in raw_passages
    ]

    increment_metric("retrieval_queries")

    return RetrievalResponse(
        query=request.query,
        mode=request.mode or "hybrid",
        total_results=len(passages),
        results=passages
    )


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Ask a contract-grounded question using Hybrid RAG.

    - **question**: Question to ask about the contracts
    - **document_ids**: Optional list of document IDs to search in
    - **mode**: "hybrid" (default), "dense", or "bm25"
    - **top_k**: Number of passages to retrieve for grounding
    - Returns answer with exact verified citations from the documents.
    """
    rag_service = RAGService()
    contract_text_context = None

    # Validate document IDs if provided
    validated_doc_ids = None
    if request.document_ids:
        validated_doc_ids = []
        for doc_id in request.document_ids:
            try:
                validated_doc_ids.append(str(uuid.UUID(doc_id)))
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid document ID format: {doc_id}"
                )

        # Check if documents exist and are processed
        result = await db.execute(
            select(Document).where(Document.id.in_([uuid.UUID(d) for d in validated_doc_ids]))
        )
        documents = result.scalars().all()

        if len(documents) != len(validated_doc_ids):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="One or more documents not found"
            )

        # Check if all documents are processed
        unprocessed = [str(d.id) for d in documents if d.status != ProcessingStatus.COMPLETED]
        if unprocessed:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Documents not ready: {', '.join(unprocessed)}"
            )

        # Ensure documents are indexed in both vector store and BM25 index
        for doc in documents:
            if doc.status == ProcessingStatus.COMPLETED and doc.text_content:
                if not rag_service.is_document_indexed(str(doc.id)):
                    rag_service.index_document(
                        document_id=str(doc.id),
                        text=doc.text_content,
                        metadata={"filename": doc.filename}
                    )

        if len(documents) == 1 and documents[0].text_content:
            contract_text_context = documents[0].text_content

    # Answer the question using Hybrid RAG
    try:
        answer, citations = rag_service.answer_question(
            question=request.question,
            document_ids=validated_doc_ids,
            n_results=request.top_k or 5,
            mode=request.mode or "hybrid",
            contract_text=contract_text_context
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error answering question: {str(e)}"
        )

    # Format verified citations
    formatted_citations = [
        Citation(
            document_id=str(c["document_id"]),
            text=c["text"],
            page=c.get("page", c.get("page_number", 1)),
            page_number=c.get("page_number", c.get("page", 1)),
            char_start=c.get("char_start"),
            char_end=c.get("char_end"),
            chunk_id=c.get("chunk_id"),
            clause_heading=c.get("clause_heading"),
            retrieval_source=c.get("retrieval_source"),
            verified=c.get("verified", True)
        )
        for c in citations
    ]

    # Increment metrics
    increment_metric("questions_asked")

    return AskResponse(
        answer=answer,
        citations=formatted_citations,
        confidence=0.85 if citations else 0.0
    )


@router.websocket("/ask/stream")
async def ask_question_stream(websocket: WebSocket):
    """
    Ask a question with streaming response (WebSocket)

    Expects JSON message:
    {
        "question": "What are the payment terms?",
        "document_ids": ["uuid1", "uuid2"]  // optional
    }

    Streams back JSON messages:
    - {"type": "token", "content": "partial text"}
    - {"type": "done", "content": ""}
    - {"type": "error", "content": "error message"}
    """
    await websocket.accept()

    try:
        # Receive question from client
        data = await websocket.receive_json()

        question = data.get("question")
        document_ids = data.get("document_ids")

        if not question:
            await websocket.send_json({
                "type": "error",
                "content": "Question is required"
            })
            await websocket.close()
            return

        # Validate document IDs if provided
        doc_id_list = None
        if document_ids:
            doc_id_list = document_ids if isinstance(document_ids, list) else [document_ids]

            # Validate UUIDs
            for doc_id in doc_id_list:
                try:
                    uuid.UUID(doc_id)
                except ValueError:
                    await websocket.send_json({
                        "type": "error",
                        "content": f"Invalid document ID format: {doc_id}"
                    })
                    await websocket.close()
                    return

        # Get database session
        from app.core.database import AsyncSessionLocal
        async with AsyncSessionLocal() as db:
            # Check if documents exist
            if doc_id_list:
                result = await db.execute(
                    select(Document).where(Document.id.in_([uuid.UUID(d) for d in doc_id_list]))
                )
                documents = result.scalars().all()

                if len(documents) != len(doc_id_list):
                    await websocket.send_json({
                        "type": "error",
                        "content": "One or more documents not found"
                    })
                    await websocket.close()
                    return

                # Ensure documents are indexed
                rag_service = RAGService()
                for doc in documents:
                    if not rag_service.vector_store.document_exists(str(doc.id)):
                        rag_service.index_document(
                            document_id=str(doc.id),
                            text=doc.text_content,
                            metadata={"filename": doc.filename}
                        )

        # Stream the answer
        rag_service = RAGService()

        # Retrieve relevant chunks
        relevant_chunks = rag_service.vector_store.query(
            query_text=question,
            document_ids=doc_id_list,
            n_results=5
        )

        if not relevant_chunks:
            await websocket.send_json({
                "type": "token",
                "content": "I cannot answer this based on the available contract documents."
            })
            await websocket.send_json({"type": "done", "content": ""})
            await websocket.close()
            return

        # Build context
        context_parts = []
        for idx, chunk in enumerate(relevant_chunks, 1):
            doc_id = chunk["metadata"].get("document_id", "unknown")
            context_parts.append(f"[Document {doc_id}, Chunk {idx}]\n{chunk['text']}")

        context = "\n\n".join(context_parts)

        # Build prompt
        prompt = f"""You are a legal contract analyst. Answer questions about contracts based ONLY on the provided context.

Context from contracts:
{context}

Question: {question}

Provide a clear, concise answer:"""

        try:
            # Stream response based on configured provider
            if settings.LLM_PROVIDER == "openai" and settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("your_"):
                from openai import OpenAI
                client = OpenAI(api_key=settings.OPENAI_API_KEY)

                stream = client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a legal contract analyst."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=1000,
                    stream=True
                )

                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        token = chunk.choices[0].delta.content
                        await websocket.send_json({
                            "type": "token",
                            "content": token
                        })
                        await asyncio.sleep(0)  # Allow other tasks to run
            else:
                # Provider-aware fallback (Gemini or offline deterministic grounded answer)
                answer, _ = rag_service.answer_question(question=question, document_ids=doc_id_list)
                # Stream words cleanly to client
                words = answer.split(" ")
                for i, word in enumerate(words):
                    separator = " " if i < len(words) - 1 else ""
                    await websocket.send_json({
                        "type": "token",
                        "content": word + separator
                    })
                    await asyncio.sleep(0.01)

            # Send completion message
            await websocket.send_json({"type": "done", "content": ""})

        except Exception as e:
            import logging
            logging.getLogger(__name__).exception("WebSocket streaming execution error")
            await websocket.send_json({
                "type": "error",
                "content": "An error occurred while generating streaming answer."
            })

        await websocket.close()

    except WebSocketDisconnect:
        pass
    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("WebSocket connection error")
        try:
            await websocket.send_json({
                "type": "error",
                "content": "Unexpected connection error occurred."
            })
            await websocket.close()
        except Exception:
            pass
