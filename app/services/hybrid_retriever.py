"""Hybrid Retriever combining Dense Semantic Search (ChromaDB) and Sparse Keyword Search (BM25)

Implements Reciprocal Rank Fusion (RRF) with chunk deduplication, document isolation,
and comprehensive source metadata tracking.
"""
from typing import List, Dict, Any, Optional
import logging

from app.services.vector_store import VectorStore
from app.services.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retrieval engine combining dense vector search and sparse BM25 search.
    Merges ranked lists using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        default_rrf_k: int = 60
    ):
        self.vector_store = vector_store or VectorStore()
        self.bm25_retriever = bm25_retriever or BM25Retriever()
        self.rrf_k = default_rrf_k

    def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute retrieval across dense, sparse, or hybrid channels.

        Args:
            query: User search query or question
            document_ids: Optional list of document IDs to isolate search
            top_k: Number of final results to return
            mode: "hybrid" | "dense" | "bm25"
            rrf_k: Smoothing constant for RRF (defaults to 60)

        Returns:
            List of deduplicated, ranked passage dictionaries with source metadata
        """
        if not query or not query.strip():
            return []

        # Validate mode
        mode = (mode or "hybrid").lower()
        if mode not in ("hybrid", "dense", "bm25"):
            mode = "hybrid"

        effective_rrf_k = rrf_k if rrf_k is not None else self.rrf_k

        # Clean document_ids
        doc_id_strs = [str(d) for d in document_ids] if document_ids else None

        # 1. Sparse BM25 Retrieval
        bm25_results: List[Dict[str, Any]] = []
        if mode in ("hybrid", "bm25"):
            try:
                bm25_results = self.bm25_retriever.search(
                    query=query,
                    document_ids=doc_id_strs,
                    top_k=max(top_k * 2, 10)
                )
            except Exception as e:
                logger.warning("BM25 retrieval encountered an error: %s", str(e))
                bm25_results = []

        # 2. Dense Semantic Retrieval
        dense_results: List[Dict[str, Any]] = []
        if mode in ("hybrid", "dense"):
            try:
                dense_results = self.vector_store.query(
                    query_text=query,
                    document_ids=doc_id_strs,
                    n_results=max(top_k * 2, 10)
                )
            except Exception as e:
                logger.warning("Dense vector retrieval encountered an error: %s", str(e))
                dense_results = []

        # Return single-channel results directly if requested
        if mode == "bm25":
            return self._format_single_channel_results(bm25_results[:top_k], source="bm25")
        elif mode == "dense":
            return self._format_single_channel_results(dense_results[:top_k], source="dense")

        # 3. Reciprocal Rank Fusion (RRF) for Hybrid Mode
        return self._reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=top_k,
            rrf_k=effective_rrf_k
        )

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        top_k: int,
        rrf_k: int
    ) -> List[Dict[str, Any]]:
        """
        Merge and deduplicate ranked results using Reciprocal Rank Fusion:
        RRF_score(d) = sum(1.0 / (k + rank_m(d))) for m in {dense, bm25}
        """
        # chunk_id -> aggregate record
        merged: Dict[str, Dict[str, Any]] = {}

        # Process Dense results
        for rank, item in enumerate(dense_results, 1):
            chunk_id = item.get("chunk_id") or item.get("metadata", {}).get("chunk_id")
            if not chunk_id:
                # Fallback to document_id + text hash
                doc_id = item.get("document_id") or item.get("metadata", {}).get("document_id", "doc")
                chunk_id = f"{doc_id}_hash_{abs(hash(item['text']))}"

            meta = dict(item.get("metadata") or {})
            dense_score = item.get("dense_score")

            if chunk_id not in merged:
                merged[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document_id": item.get("document_id") or meta.get("document_id"),
                    "text": item.get("text", ""),
                    "metadata": meta,
                    "dense_rank": rank,
                    "dense_score": dense_score,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": 1.0 / (rrf_k + rank),
                    "sources": {"dense"}
                }
            else:
                merged[chunk_id]["dense_rank"] = rank
                merged[chunk_id]["dense_score"] = dense_score
                merged[chunk_id]["rrf_score"] += 1.0 / (rrf_k + rank)
                merged[chunk_id]["sources"].add("dense")

        # Process BM25 results
        for rank, item in enumerate(bm25_results, 1):
            chunk_id = item.get("chunk_id") or item.get("metadata", {}).get("chunk_id")
            if not chunk_id:
                doc_id = item.get("document_id") or item.get("metadata", {}).get("document_id", "doc")
                chunk_id = f"{doc_id}_hash_{abs(hash(item['text']))}"

            meta = dict(item.get("metadata") or {})
            bm25_score = item.get("bm25_score")

            if chunk_id not in merged:
                merged[chunk_id] = {
                    "chunk_id": chunk_id,
                    "document_id": item.get("document_id") or meta.get("document_id"),
                    "text": item.get("text", ""),
                    "metadata": meta,
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": rank,
                    "bm25_score": bm25_score,
                    "rrf_score": 1.0 / (rrf_k + rank),
                    "sources": {"bm25"}
                }
            else:
                merged[chunk_id]["bm25_rank"] = rank
                merged[chunk_id]["bm25_score"] = bm25_score
                merged[chunk_id]["rrf_score"] += 1.0 / (rrf_k + rank)
                merged[chunk_id]["sources"].add("bm25")
                # If BM25 has more complete metadata (page_number, heading), merge it
                for k, v in meta.items():
                    if v and not merged[chunk_id]["metadata"].get(k):
                        merged[chunk_id]["metadata"][k] = v

        # Sort descending by combined RRF score
        sorted_chunks = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]

        results = []
        for fused_rank, item in enumerate(sorted_chunks, 1):
            sources = item["sources"]
            retrieval_source = "both" if ("dense" in sources and "bm25" in sources) else list(sources)[0]
            meta = item["metadata"]

            results.append({
                "chunk_id": item["chunk_id"],
                "document_id": item["document_id"] or meta.get("document_id"),
                "text": item["text"],
                "page_number": meta.get("page_number", 1),
                "char_start": meta.get("char_start", meta.get("start_char")),
                "char_end": meta.get("char_end", meta.get("end_char")),
                "clause_heading": meta.get("clause_heading") or "",
                "dense_rank": item["dense_rank"],
                "dense_score": item["dense_score"],
                "bm25_rank": item["bm25_rank"],
                "bm25_score": item["bm25_score"],
                "fused_rank": fused_rank,
                "rrf_score": round(item["rrf_score"], 6),
                "retrieval_source": retrieval_source,
                "metadata": meta
            })

        return results

    def _format_single_channel_results(
        self,
        raw_results: List[Dict[str, Any]],
        source: str
    ) -> List[Dict[str, Any]]:
        """Format dense-only or BM25-only results consistently with retrieval schema"""
        results = []
        for rank, item in enumerate(raw_results, 1):
            meta = dict(item.get("metadata") or {})
            chunk_id = item.get("chunk_id") or meta.get("chunk_id") or f"chunk_{rank}"
            doc_id = item.get("document_id") or meta.get("document_id")

            results.append({
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "text": item.get("text", ""),
                "page_number": meta.get("page_number", 1),
                "char_start": meta.get("char_start", meta.get("start_char")),
                "char_end": meta.get("char_end", meta.get("end_char")),
                "clause_heading": meta.get("clause_heading") or "",
                "dense_rank": rank if source == "dense" else None,
                "dense_score": item.get("dense_score") if source == "dense" else None,
                "bm25_rank": rank if source == "bm25" else None,
                "bm25_score": item.get("bm25_score") if source == "bm25" else None,
                "fused_rank": rank,
                "rrf_score": item.get("dense_score") if source == "dense" else item.get("bm25_score"),
                "retrieval_source": source,
                "metadata": meta
            })
        return results
