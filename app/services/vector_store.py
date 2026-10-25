"""Vector store service for RAG"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
from openai import OpenAI
import uuid

from app.core.config import settings


class VectorStore:
    """Vector store for storing and retrieving document chunks"""

    def __init__(self, collection_name: str = "contracts", persist_directory: Optional[str] = None):
        # Initialize ChromaDB
        persist_path = persist_directory or settings.CHROMA_PERSIST_DIR
        self.client = chromadb.PersistentClient(
            path=persist_path,
            settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Contract document chunks for RAG"}
        )

        # Initialize OpenAI for embeddings only if valid key provided
        is_valid_openai_key = bool(
            settings.OPENAI_API_KEY
            and not settings.OPENAI_API_KEY.startswith("your_")
            and len(settings.OPENAI_API_KEY.strip()) > 20
        )
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY) if is_valid_openai_key else None

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Get embedding for text using OpenAI if configured
        """
        if not self.openai_client:
            return None

        try:
            response = self.openai_client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=text
            )
            return response.data[0].embedding
        except Exception:
            return None

    def add_document(self, document_id: str, text: str, metadata: Optional[Dict] = None):
        """
        Add a document to the vector store

        Args:
            document_id: Unique document identifier
            text: Full document text
            metadata: Optional metadata for the document
        """
        from app.services.pdf_processor import PDFProcessor

        # Chunk the document
        chunks = PDFProcessor.chunk_text(
            text,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
            document_id=document_id
        )

        if not chunks:
            return []

        # Prepare data for vector store
        chunk_ids = []
        chunk_texts = []
        chunk_metadatas = []
        chunk_embeddings = []

        for idx, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id") or f"{document_id}_chunk_{idx}"
            chunk_ids.append(chunk_id)
            chunk_texts.append(chunk["text"])

            chunk_metadata = {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "start_char": chunk.get("start_char", chunk.get("char_start", 0)),
                "end_char": chunk.get("end_char", chunk.get("char_end", len(chunk["text"]))),
                "char_start": chunk.get("char_start", chunk.get("start_char", 0)),
                "char_end": chunk.get("char_end", chunk.get("end_char", len(chunk["text"]))),
                "page_number": chunk.get("page_number", 1),
                "clause_heading": chunk.get("clause_heading") or "",
                **(metadata or {})
            }
            chunk_metadatas.append(chunk_metadata)

            # Get embedding if OpenAI configured
            if self.openai_client:
                embedding = self._get_embedding(chunk["text"])
                if embedding:
                    chunk_embeddings.append(embedding)

        # Add to vector store
        if len(chunk_embeddings) == len(chunk_ids):
            self.collection.add(
                ids=chunk_ids,
                documents=chunk_texts,
                metadatas=chunk_metadatas,
                embeddings=chunk_embeddings
            )
        else:
            # Use ChromaDB's default embedding function
            self.collection.add(
                ids=chunk_ids,
                documents=chunk_texts,
                metadatas=chunk_metadatas
            )

        return chunks

    def query(
        self,
        query_text: str,
        document_ids: Optional[List[str]] = None,
        n_results: int = 5
    ) -> List[Dict]:
        """
        Query the vector store for relevant chunks with dense semantic ranking.

        Args:
            query_text: Query text
            document_ids: Optional list of document IDs to filter by
            n_results: Number of results to return

        Returns:
            List of relevant chunks with metadata, dense_rank, and dense_score
        """
        where_filter = None
        if document_ids:
            str_ids = [str(d) for d in document_ids]
            if len(str_ids) == 1:
                where_filter = {"document_id": str_ids[0]}
            else:
                where_filter = {"document_id": {"$in": str_ids}}

        # Get query embedding
        query_embedding = self._get_embedding(query_text) if self.openai_client else None
        if query_embedding:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter
            )
        else:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where_filter
            )

        # Format results
        formatted_results = []
        if results and results.get("documents") and results["documents"]:
            docs = results["documents"][0]
            ids = results["ids"][0] if results.get("ids") else [f"chunk_{i}" for i in range(len(docs))]
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

            for rank_idx, doc_text in enumerate(docs):
                dist = distances[rank_idx] if rank_idx < len(distances) else 0.0
                # Convert distance to similarity score
                dense_score = round(1.0 / (1.0 + max(float(dist), 0.0)), 4)
                meta = dict(metas[rank_idx]) if rank_idx < len(metas) else {}

                formatted_results.append({
                    "chunk_id": ids[rank_idx],
                    "document_id": meta.get("document_id"),
                    "text": doc_text,
                    "metadata": meta,
                    "distance": dist,
                    "dense_score": dense_score,
                    "dense_rank": rank_idx + 1
                })

        return formatted_results

    def delete_document(self, document_id: str):
        """
        Delete all chunks for a document

        Args:
            document_id: Document ID to delete
        """
        # Get all chunk IDs for this document
        results = self.collection.get(
            where={"document_id": document_id}
        )

        if results and results["ids"]:
            self.collection.delete(ids=results["ids"])

    def document_exists(self, document_id: str) -> bool:
        """
        Check if document exists in vector store

        Args:
            document_id: Document ID to check

        Returns:
            True if document exists
        """
        results = self.collection.get(
            where={"document_id": document_id},
            limit=1
        )

        return bool(results and results["ids"])
