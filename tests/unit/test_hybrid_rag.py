"""Unit and integration tests for Phase 2: Hybrid RAG in ContractRisk AI

Tests cover:
- PDF chunking with page number and clause heading tracking
- BM25 sparse keyword retrieval
- Dense semantic retrieval & document isolation
- Reciprocal Rank Fusion (RRF) and deduplication
- Retrieval source attribution (both, dense, bm25)
- Document-level isolation across multiple contracts
- Page number and character offset accuracy
- Ingestion idempotency (replacing stale chunks cleanly)
- Empty documents and whitespace handling
- Provider failure resilience (fallback when one retriever fails)
- Contract-grounded Q&A with citation verification & negative inference safeguards
"""
import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.services.pdf_processor import PDFProcessor
from app.services.bm25_retriever import BM25Retriever
from app.services.vector_store import VectorStore
from app.services.hybrid_retriever import HybridRetriever
from app.services.rag_service import RAGService


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp(prefix="rag_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_contract_multi_page():
    return (
        "--- Page 1 ---\n"
        "MASTER SERVICES AGREEMENT\n"
        "Section 1. Definitions and Engagement Scope.\n"
        "Supplier agrees to provide enterprise cloud management services.\n"
        "--- Page 2 ---\n"
        "Section 8. Limitation of Liability and Indemnity.\n"
        "Supplier's aggregate liability shall not exceed $100,000; provided that indemnity obligations "
        "under Section 9 shall be uncapped.\n"
        "--- Page 3 ---\n"
        "Section 12. Security Incident Notification.\n"
        "Vendor must notify Customer in writing within 48 hours of any confirmed security breach."
    )


class TestPDFProcessorMetadata:
    """Verifies chunking preserves page numbers, clause headings, and offsets."""

    def test_chunking_with_page_and_heading_preservation(self, sample_contract_multi_page):
        chunks = PDFProcessor.chunk_text(
            sample_contract_multi_page,
            chunk_size=200,
            overlap=30,
            document_id="doc_test_1"
        )
        assert len(chunks) >= 3

        # First chunk should have page 1
        assert chunks[0]["page_number"] == 1
        assert chunks[0]["chunk_id"].startswith("doc_test_1_chunk_")
        assert chunks[0]["char_start"] >= 0
        assert chunks[0]["char_end"] > chunks[0]["char_start"]

        # Ensure page markers are accurately tracked across later chunks
        page_numbers = {c["page_number"] for c in chunks}
        assert 1 in page_numbers
        assert 2 in page_numbers or 3 in page_numbers

        # Verify substring matches exact slice from original text
        for chunk in chunks:
            start = chunk["char_start"]
            end = chunk["char_end"]
            expected_snippet = sample_contract_multi_page[start:end]
            assert chunk["text"] == expected_snippet


class TestBM25Retriever:
    """Tests sparse keyword search, tokenization, persistence, and isolation."""

    def test_bm25_keyword_exact_matching(self, temp_dir):
        retriever = BM25Retriever(index_path=str(Path(temp_dir) / "bm25.json"))
        chunks = [
            {"chunk_id": "c1", "text": "Customer may terminate for convenience with sixty (60) days notice.", "char_start": 0, "char_end": 75, "page_number": 1, "clause_heading": "Termination"},
            {"chunk_id": "c2", "text": "Vendor shall notify of any breach within 48 hours of confirmation.", "char_start": 76, "char_end": 145, "page_number": 2, "clause_heading": "Security"},
            {"chunk_id": "c3", "text": "Fees are payable net 30 days from date of monthly invoice.", "char_start": 146, "char_end": 210, "page_number": 2, "clause_heading": "Fees"}
        ]
        retriever.add_document_chunks("doc_1", chunks)

        # Keyword search for exact numerical window
        results = retriever.search("48 hours breach confirmation", document_ids=["doc_1"], top_k=2)
        assert len(results) >= 1
        assert results[0]["chunk_id"] == "c2"
        assert results[0]["bm25_rank"] == 1
        assert results[0]["bm25_score"] > 0

    def test_bm25_document_isolation(self, temp_dir):
        retriever = BM25Retriever(index_path=str(Path(temp_dir) / "bm25.json"))
        retriever.add_document_chunks("doc_A", [{"chunk_id": "cA", "text": "Confidentiality lasts for three years.", "page_number": 1}])
        retriever.add_document_chunks("doc_B", [{"chunk_id": "cB", "text": "Confidentiality lasts for five years.", "page_number": 1}])

        results_A = retriever.search("Confidentiality years", document_ids=["doc_A"])
        assert len(results_A) == 1
        assert results_A[0]["chunk_id"] == "cA"
        assert results_A[0]["document_id"] == "doc_A"

        results_B = retriever.search("Confidentiality years", document_ids=["doc_B"])
        assert len(results_B) == 1
        assert results_B[0]["chunk_id"] == "cB"
        assert results_B[0]["document_id"] == "doc_B"


class TestHybridRetrieverAndRRF:
    """Tests Reciprocal Rank Fusion, deduplication, and source attribution."""

    def test_reciprocal_rank_fusion_scoring(self):
        # Mock vector store and BM25 retriever
        mock_vs = MagicMock()
        mock_bm25 = MagicMock()

        # Both return the same chunk_1 at rank 1, different chunks at rank 2
        mock_vs.query.return_value = [
            {"chunk_id": "chunk_1", "text": "Shared top chunk", "dense_score": 0.95, "metadata": {"page_number": 1}},
            {"chunk_id": "chunk_dense_only", "text": "Dense only text", "dense_score": 0.80, "metadata": {"page_number": 1}}
        ]
        mock_bm25.search.return_value = [
            {"chunk_id": "chunk_1", "text": "Shared top chunk", "bm25_score": 4.5, "metadata": {"page_number": 1}},
            {"chunk_id": "chunk_bm25_only", "text": "BM25 only text", "bm25_score": 3.0, "metadata": {"page_number": 2}}
        ]

        hybrid = HybridRetriever(vector_store=mock_vs, bm25_retriever=mock_bm25, default_rrf_k=60)
        results = hybrid.retrieve(query="test query", top_k=5, mode="hybrid")

        # Top result should be chunk_1 with source 'both'
        assert len(results) == 3
        top_item = results[0]
        assert top_item["chunk_id"] == "chunk_1"
        assert top_item["retrieval_source"] == "both"
        assert top_item["dense_rank"] == 1
        assert top_item["bm25_rank"] == 1
        # Expected RRF score: 1/(60+1) + 1/(60+1) = 2/61 ~ 0.032787
        expected_rrf = (1.0 / 61.0) + (1.0 / 61.0)
        assert abs(top_item["rrf_score"] - expected_rrf) < 1e-4

        # Sources for other items
        source_map = {r["chunk_id"]: r["retrieval_source"] for r in results}
        assert source_map["chunk_dense_only"] == "dense"
        assert source_map["chunk_bm25_only"] == "bm25"

    def test_single_channel_modes(self):
        mock_vs = MagicMock()
        mock_bm25 = MagicMock()

        mock_vs.query.return_value = [{"chunk_id": "c_dense", "text": "dense result", "dense_score": 0.9, "metadata": {}}]
        mock_bm25.search.return_value = [{"chunk_id": "c_bm25", "text": "bm25 result", "bm25_score": 5.0, "metadata": {}}]

        hybrid = HybridRetriever(vector_store=mock_vs, bm25_retriever=mock_bm25)

        dense_res = hybrid.retrieve("query", mode="dense")
        assert len(dense_res) == 1
        assert dense_res[0]["retrieval_source"] == "dense"
        assert dense_res[0]["chunk_id"] == "c_dense"

        bm25_res = hybrid.retrieve("query", mode="bm25")
        assert len(bm25_res) == 1
        assert bm25_res[0]["retrieval_source"] == "bm25"
        assert bm25_res[0]["chunk_id"] == "c_bm25"


class TestIngestionAndResilience:
    """Tests idempotency, empty inputs, and provider failure handling."""

    def test_idempotent_reingestion(self, temp_dir):
        # Using isolated in-memory/temp instances
        bm25 = BM25Retriever(index_path=str(Path(temp_dir) / "bm25.json"))
        vs = VectorStore(collection_name="test_idempotent_col", persist_directory=temp_dir)
        rag = RAGService(vector_store=vs, bm25_retriever=bm25)

        doc_id = "doc_idem_test"
        text_v1 = "Section 1. Initial version of agreement. Governing law is New York."
        text_v2 = "Section 1. Updated version of agreement. Governing law is Delaware."

        # Index v1
        chunks_1 = rag.index_document(doc_id, text_v1)
        assert len(chunks_1) >= 1
        res_v1 = rag.hybrid_retriever.retrieve("Governing law", document_ids=[doc_id])
        assert any("New York" in r["text"] for r in res_v1)

        # Re-index v2 with same document_id
        chunks_2 = rag.index_document(doc_id, text_v2)
        res_v2 = rag.hybrid_retriever.retrieve("Governing law", document_ids=[doc_id])

        # Must find Delaware, and NO chunk should contain New York
        assert any("Delaware" in r["text"] for r in res_v2)
        assert not any("New York" in r["text"] for r in res_v2)

    def test_empty_and_whitespace_handling(self):
        hybrid = HybridRetriever()
        assert hybrid.retrieve("") == []
        assert hybrid.retrieve("   ") == []

        rag = RAGService()
        assert rag.index_document("doc_empty", "") == []
        assert rag.index_document("doc_spaces", "   \n\t  ") == []

    def test_dense_failure_bm25_fallback(self):
        mock_vs = MagicMock()
        mock_vs.query.side_effect = RuntimeError("Vector DB connection timeout")
        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = [
            {"chunk_id": "c_bm25", "text": "Surviving BM25 passage", "bm25_score": 3.0, "metadata": {"page_number": 1}}
        ]

        hybrid = HybridRetriever(vector_store=mock_vs, bm25_retriever=mock_bm25)
        # Should not raise exception, should still return BM25 result
        results = hybrid.retrieve("test query", mode="hybrid")
        assert len(results) == 1
        assert results[0]["chunk_id"] == "c_bm25"
        assert results[0]["retrieval_source"] == "bm25"


class TestContractGroundedQA:
    """Tests evidence verification, insufficiency handling, and legal safeguards."""

    def test_qa_insufficient_evidence_refusal(self):
        rag = RAGService()
        passages = [
            {
                "chunk_id": "c1",
                "text": "Supplier provides daily server backups.",
                "page_number": 1,
                "char_start": 0,
                "char_end": 40,
                "retrieval_source": "dense",
                "clause_heading": "Backups",
                "metadata": {"page_number": 1, "document_id": "doc_1"}
            }
        ]

        with patch.object(rag.hybrid_retriever, "retrieve", return_value=passages):
            ans, citations = rag.answer_question(
                question="What is the interest rate on late payments?",
                document_ids=["doc_1"],
                contract_text="Supplier provides daily server backups."
            )
            assert "cannot answer" in ans.lower() or "insufficient" in ans.lower()

    def test_qa_exact_quotation_and_negative_inference_safeguard(self):
        rag = RAGService()
        full_text = "Section 4. Notice. Any termination notice must be delivered within 30 days."
        passages = [
            {
                "chunk_id": "c1",
                "text": full_text,
                "page_number": 1,
                "char_start": 0,
                "char_end": len(full_text),
                "retrieval_source": "both",
                "clause_heading": "Notice",
                "metadata": {"page_number": 1, "char_start": 0, "char_end": len(full_text), "document_id": "doc_1"}
            }
        ]

        with patch.object(rag.hybrid_retriever, "retrieve", return_value=passages):
            ans, citations = rag.answer_question(
                question="What is the notice requirement for termination?",
                document_ids=["doc_1"],
                contract_text=full_text
            )
            assert ans
            assert len(citations) >= 1
            for cit in citations:
                assert cit["page_number"] == 1
                assert cit["verified"] is True
                assert cit["text"] in full_text

