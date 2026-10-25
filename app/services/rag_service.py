"""RAG service for hybrid retrieval and contract-grounded question answering"""
from typing import List, Dict, Optional, Tuple, Any
import logging

from app.core.config import settings
from app.services.vector_store import VectorStore
from app.services.bm25_retriever import BM25Retriever
from app.services.hybrid_retriever import HybridRetriever
from app.services.pdf_processor import PDFProcessor
from app.services.evidence_verifier import EvidenceVerifier

logger = logging.getLogger(__name__)

# Import LLM clients based on provider
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None


class RAGService:
    """
    Hybrid Retrieval-Augmented Generation service for contract Q&A.
    Combines dense semantic retrieval (ChromaDB) and sparse keyword retrieval (BM25)
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        hybrid_retriever: Optional[HybridRetriever] = None
    ):
        self.vector_store = vector_store or VectorStore()
        self.bm25_retriever = bm25_retriever or BM25Retriever()
        self.hybrid_retriever = hybrid_retriever or HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever
        )
        self.provider = settings.LLM_PROVIDER

        if self.provider == "gemini" and settings.GEMINI_API_KEY:
            if genai:
                genai.configure(api_key=settings.GEMINI_API_KEY)
                self.client = genai.GenerativeModel(settings.GEMINI_MODEL)
            else:
                self.client = None
        elif self.provider == "openai" and settings.OPENAI_API_KEY:
            if OpenAI:
                self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
            else:
                self.client = None
        else:
            self.client = None

    def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid, dense-only, or BM25-only retrieval with document isolation.
        """
        return self.hybrid_retriever.retrieve(
            query=query,
            document_ids=document_ids,
            top_k=top_k,
            mode=mode,
            rrf_k=rrf_k
        )

    def answer_question(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        n_results: int = 5,
        mode: str = "hybrid",
        contract_text: Optional[str] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Answer a question about contracts using retrieved passages with exact citation grounding.

        Args:
            question: Question to ask about the contract(s)
            document_ids: Optional list of document IDs to search in
            n_results: Number of passages to retrieve
            mode: "hybrid" | "dense" | "bm25"
            contract_text: Optional full contract text for quotation verification

        Returns:
            Tuple of (answer, verified_citations)
        """
        # Retrieve relevant passages using hybrid search
        relevant_chunks = self.retrieve(
            query=question,
            document_ids=document_ids,
            top_k=n_results,
            mode=mode
        )

        if not relevant_chunks:
            return "I cannot answer this based on the available contract documents.", []

        # Check evidence sufficiency: if top chunk score is negligible or empty text
        if all(len(c.get("text", "").strip()) == 0 for c in relevant_chunks):
            return "I cannot answer this based on the available contract documents.", []

        # Build context from passages with source and page attribution
        context_parts = []
        for idx, chunk in enumerate(relevant_chunks, 1):
            doc_id = chunk.get("document_id") or chunk.get("metadata", {}).get("document_id", "unknown")
            page_num = chunk.get("page_number") or chunk.get("metadata", {}).get("page_number", 1)
            heading = chunk.get("clause_heading") or chunk.get("metadata", {}).get("clause_heading") or ""
            heading_str = f" - {heading}" if heading else ""
            context_parts.append(
                f"[Passage {idx} | Document: {doc_id} | Page: {page_num}{heading_str}]\n{chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        # Build prompt enforcing contract grounding and no invention
        prompt = f"""You are a legal contract analyst. Answer questions about contracts based ONLY on the provided context passages.

Context from contract documents:
{context}

Question: {question}

Instructions:
1. Answer based ONLY on the provided context passages.
2. If the answer is not supported by the context, state clearly: "I cannot answer this based on the available contract documents."
3. Do not assume or invent facts, dates, clauses, or numbers not present in the passages.
4. Note on negative inferences: Do not treat failure to retrieve a clause as absolute proof that the clause is absent from the entire agreement; if not found in the passages, clarify that the term is not identified in the retrieved text.
5. Cite exact page numbers and verbatim excerpts when providing your answer.

Provide a clear, precise, contract-grounded answer:"""

        answer = ""
        if self.client:
            try:
                if self.provider == "gemini":
                    response = self.client.generate_content(prompt)
                    answer = response.text.strip()
                else:
                    response = self.client.chat.completions.create(
                        model=settings.OPENAI_MODEL,
                        messages=[
                            {"role": "system", "content": "You are a legal contract analyst. Answer questions based only on the provided context."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0.2,
                        max_tokens=1000
                    )
                    answer = response.choices[0].message.content.strip()
            except Exception as e:
                logger.warning("LLM generation failed, using grounded passage summary fallback: %s", str(e))
                answer = self._generate_grounded_fallback_answer(question, relevant_chunks)
        else:
            # Deterministic grounded fallback when external LLM is not configured (e.g. unit tests, offline mode)
            answer = self._generate_grounded_fallback_answer(question, relevant_chunks)

        # Build verified citations
        citations = []
        for chunk in relevant_chunks:
            meta = chunk.get("metadata") or {}
            c_text = chunk.get("text", "")
            snippet = c_text[:250].strip()

            c_start = chunk.get("char_start", meta.get("char_start", meta.get("start_char")))
            c_end = chunk.get("char_end", meta.get("char_end", meta.get("end_char")))
            page = chunk.get("page_number", meta.get("page_number", 1))

            # Verify against contract_text if provided
            is_verified = True
            if contract_text:
                is_verified = (snippet in contract_text) or (c_text in contract_text)

            citations.append({
                "document_id": chunk.get("document_id") or meta.get("document_id"),
                "chunk_id": chunk.get("chunk_id"),
                "text": snippet,
                "page": page,
                "page_number": page,
                "char_start": c_start,
                "char_end": c_end,
                "clause_heading": chunk.get("clause_heading") or meta.get("clause_heading"),
                "retrieval_source": chunk.get("retrieval_source", "hybrid"),
                "dense_rank": chunk.get("dense_rank"),
                "bm25_rank": chunk.get("bm25_rank"),
                "fused_rank": chunk.get("fused_rank"),
                "rrf_score": chunk.get("rrf_score"),
                "verified": is_verified
            })

        return answer, citations

    @staticmethod
    def _generate_grounded_fallback_answer(question: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Produce a deterministic, contract-grounded answer citing the retrieved passages
        without hallucinating when external paid LLM is unconfigured or in tests.
        """
        if not chunks:
            return "I cannot answer this based on the available contract documents."

        top = chunks[0]
        meta = top.get("metadata") or {}
        page = top.get("page_number", meta.get("page_number", 1))
        heading = top.get("clause_heading") or meta.get("clause_heading")
        heading_note = f" under '{heading}'" if heading else ""

        # Check for query match in passage
        q_tokens = BM25Retriever.tokenize(question)
        passage_text = top.get("text", "").strip()

        # If question asks about something completely absent
        matches = [t for t in q_tokens if t in passage_text.lower()]
        if not matches and len(q_tokens) > 2:
            return "I cannot answer this based on the available contract documents."

        return (
            f"Based on the contract text (Page {page}{heading_note}): "
            f"\"{passage_text[:200]}...\""
        )

    def index_document(self, document_id: str, text: str, metadata: Optional[Dict] = None):
        """
        Idempotently index a document into both ChromaDB (dense) and BM25 (sparse) indexes.
        Handles missing or stale vector/BM25 entries cleanly.
        """
        if not document_id:
            raise ValueError("document_id is required")

        if not text or not text.strip():
            # Handle empty document: ensure any existing entries are cleaned up
            self.remove_document(document_id)
            return []

        # 1. Chunk document once with full page and offset metadata
        chunks = PDFProcessor.chunk_text(
            text=text,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
            document_id=document_id
        )

        # 2. Idempotently index into ChromaDB vector store
        try:
            if self.vector_store.document_exists(document_id):
                self.vector_store.delete_document(document_id)
            self.vector_store.add_document(document_id=document_id, text=text, metadata=metadata)
        except Exception as e:
            logger.warning("Error updating vector store for doc %s: %s", document_id, str(e))

        # 3. Idempotently index into BM25 index
        try:
            self.bm25_retriever.index_document(document_id=document_id, chunks=chunks, persist=True)
        except Exception as e:
            logger.warning("Error updating BM25 index for doc %s: %s", document_id, str(e))

        return chunks

    def remove_document(self, document_id: str):
        """Remove a document from both vector store and BM25 index"""
        try:
            self.vector_store.delete_document(document_id)
        except Exception as e:
            logger.warning("Error removing from vector store: %s", str(e))

        try:
            self.bm25_retriever.delete_document(document_id)
        except Exception as e:
            logger.warning("Error removing from BM25 index: %s", str(e))

    def is_document_indexed(self, document_id: str) -> bool:
        """Check if document exists in both dense and sparse indices"""
        dense_ok = self.vector_store.document_exists(document_id)
        sparse_ok = self.bm25_retriever.document_exists(document_id)
        return dense_ok and sparse_ok
