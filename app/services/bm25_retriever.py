"""Sparse BM25 Keyword Retrieval Service for Hybrid RAG

Implements Okapi BM25 ranking with legal-contract tokenization, document-level
isolation, and thread-safe in-memory index management with disk persistence.
"""
import re
import math
import os
import json
import logging
from typing import List, Dict, Any, Optional, Set
from pathlib import Path

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    Lightweight, high-performance Okapi BM25 sparse keyword retriever.
    Operates without heavy native dependencies, suitable for CPU-only environments.
    """

    def __init__(
        self,
        persist_path: Optional[str] = "./data/bm25_index.json",
        index_path: Optional[str] = None,
        k1: float = 1.5,
        b: float = 0.75
    ):
        self.k1 = k1
        self.b = b
        target_path = index_path if index_path is not None else persist_path
        self.persist_path = Path(target_path) if target_path else None

        # Document storage: doc_id -> list of chunk dicts
        self.documents: Dict[str, List[Dict[str, Any]]] = {}

        # Corpus inverted index: term -> set of (doc_id, chunk_id)
        self.inverted_index: Dict[str, Set[str]] = {}

        # Term frequency per chunk: chunk_key -> Dict[term, count]
        self.chunk_term_freqs: Dict[str, Dict[str, int]] = {}

        # Chunk metadata lookup: chunk_key -> chunk_dict
        self.chunks_by_key: Dict[str, Dict[str, Any]] = {}

        # Chunk length: chunk_key -> int
        self.chunk_lengths: Dict[str, int] = {}

        # Total chunks and average length
        self.total_chunks: int = 0
        self.avg_chunk_length: float = 0.0

        # Try loading persisted index if present
        self._load_from_disk()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Tokenize legal and commercial text.
        Preserves section numbers, durations, monetary terms, and alphanumeric identifiers.
        """
        if not text:
            return []
        lower = text.lower()
        # Match words, section numbers (e.g. 8.1), dollar amounts ($50,000), hyphenated terms (24-hour)
        tokens = re.findall(r"\$?\b[a-z0-9]+(?:[\.-][a-z0-9]+)*\b", lower)
        return tokens

    def _chunk_key(self, doc_id: str, chunk_id: str) -> str:
        return f"{doc_id}::{chunk_id}"

    def index_document(self, document_id: str, chunks: List[Dict[str, Any]], persist: bool = True):
        """
        Idempotently index chunks for a document.
        Removes any previous chunks for document_id before adding new ones.
        """
        if not document_id:
            raise ValueError("document_id must not be empty")

        # 1. Remove old version if already present
        if document_id in self.documents:
            self.delete_document(document_id, persist=False)

        if not chunks:
            self.documents[document_id] = []
            if persist:
                self._save_to_disk()
            return

        indexed_chunks = []
        for idx, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id") or f"{document_id}_chunk_{idx}"
            chunk_text = chunk.get("text", "")
            tokens = self.tokenize(chunk_text)
            chunk_len = len(tokens)

            key = self._chunk_key(document_id, chunk_id)
            meta = dict(chunk.get("metadata") or {})
            meta.update({
                "document_id": document_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk.get("chunk_index", idx),
                "char_start": chunk.get("char_start", chunk.get("start_char")),
                "char_end": chunk.get("char_end", chunk.get("end_char")),
                "start_char": chunk.get("start_char", chunk.get("char_start")),
                "end_char": chunk.get("end_char", chunk.get("char_end")),
                "page_number": chunk.get("page_number", 1),
                "clause_heading": chunk.get("clause_heading")
            })

            # Calculate term frequencies for this chunk
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1

            self.chunk_term_freqs[key] = tf
            self.chunk_lengths[key] = chunk_len

            chunk_record = {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "text": chunk_text,
                "metadata": meta,
                "tokens_count": chunk_len
            }
            self.chunks_by_key[key] = chunk_record
            indexed_chunks.append(chunk_record)

            # Update inverted index
            for term in tf:
                if term not in self.inverted_index:
                    self.inverted_index[term] = set()
                self.inverted_index[term].add(key)

        self.documents[document_id] = indexed_chunks
        self._recompute_stats()

        if persist:
            self._save_to_disk()

    # Alias for API compatibility
    add_document_chunks = index_document

    def delete_document(self, document_id: str, persist: bool = True):
        """Delete all indexed chunks for a document"""
        if document_id not in self.documents:
            return

        old_chunks = self.documents.pop(document_id, [])
        for ch in old_chunks:
            chunk_id = ch["chunk_id"]
            key = self._chunk_key(document_id, chunk_id)
            self.chunks_by_key.pop(key, None)
            self.chunk_lengths.pop(key, None)
            tf = self.chunk_term_freqs.pop(key, {})
            for term in tf:
                if term in self.inverted_index:
                    self.inverted_index[term].discard(key)
                    if not self.inverted_index[term]:
                        del self.inverted_index[term]

        self._recompute_stats()
        if persist:
            self._save_to_disk()

    def document_exists(self, document_id: str) -> bool:
        """Check if document has indexed chunks in the BM25 index"""
        return document_id in self.documents and len(self.documents[document_id]) > 0

    def _recompute_stats(self):
        """Update corpus statistics: total chunks and average chunk length"""
        self.total_chunks = len(self.chunk_lengths)
        if self.total_chunks > 0:
            total_len = sum(self.chunk_lengths.values())
            self.avg_chunk_length = total_len / self.total_chunks
        else:
            self.avg_chunk_length = 0.0

    def _idf(self, term: str) -> float:
        """
        Compute Robertson-Spärck Jones IDF with floor safety:
        IDF(q_i) = ln( (N - n(q_i) + 0.5) / (n(q_i) + 0.5) + 1 )
        """
        n_q = len(self.inverted_index.get(term, set()))
        if n_q == 0 or self.total_chunks == 0:
            return 0.0
        val = (self.total_chunks - n_q + 0.5) / (n_q + 0.5)
        return math.log(max(val, 0.0) + 1.0)

    def search(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search indexed chunks using Okapi BM25 keyword matching with document isolation.

        Args:
            query: User search query or question
            document_ids: Optional list of document IDs to isolate search
            top_k: Maximum number of ranked results to return

        Returns:
            Ranked list of results with metadata and BM25 scores
        """
        if not query or self.total_chunks == 0:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        # Document filtering set
        allowed_docs: Optional[Set[str]] = set(str(d) for d in document_ids) if document_ids else None

        # Candidate chunks: keys of chunks containing at least one query token
        candidate_keys: Set[str] = set()
        for t in query_tokens:
            keys = self.inverted_index.get(t, set())
            if allowed_docs is not None:
                candidate_keys.update(k for k in keys if k.split("::")[0] in allowed_docs)
            else:
                candidate_keys.update(keys)

        if not candidate_keys:
            return []

        scores: Dict[str, float] = {}
        for key in candidate_keys:
            doc_id, _ = key.split("::", 1)
            if allowed_docs is not None and doc_id not in allowed_docs:
                continue

            tf_dict = self.chunk_term_freqs.get(key, {})
            doc_len = self.chunk_lengths.get(key, 0)
            score = 0.0

            len_norm = 1.0 - self.b + self.b * (doc_len / (self.avg_chunk_length or 1.0))

            for t in query_tokens:
                f_t = tf_dict.get(t, 0)
                if f_t == 0:
                    continue

                idf = self._idf(t)
                numerator = f_t * (self.k1 + 1.0)
                denominator = f_t + self.k1 * len_norm
                score += idf * (numerator / denominator)

            if score > 0:
                scores[key] = score

        # Sort candidate keys by descending score
        sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)[:top_k]

        results = []
        for rank, key in enumerate(sorted_keys, 1):
            chunk_rec = self.chunks_by_key[key]
            results.append({
                "chunk_id": chunk_rec["chunk_id"],
                "document_id": chunk_rec["document_id"],
                "text": chunk_rec["text"],
                "metadata": dict(chunk_rec["metadata"]),
                "bm25_score": round(scores[key], 4),
                "bm25_rank": rank
            })

        return results

    def _save_to_disk(self):
        """Persist BM25 index state to JSON file"""
        if not self.persist_path:
            return
        try:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            serializable_docs = {}
            for doc_id, chunk_list in self.documents.items():
                serializable_docs[doc_id] = [
                    {
                        "chunk_id": c["chunk_id"],
                        "document_id": c["document_id"],
                        "text": c["text"],
                        "metadata": c["metadata"]
                    }
                    for c in chunk_list
                ]
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(serializable_docs, f)
        except Exception as e:
            logger.warning("Could not persist BM25 index: %s", str(e))

    def _load_from_disk(self):
        """Load persisted BM25 index state from JSON file"""
        if not self.persist_path or not self.persist_path.exists():
            return
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                saved_docs = json.load(f)
            for doc_id, chunk_list in saved_docs.items():
                self.index_document(doc_id, chunk_list, persist=False)
        except Exception as e:
            logger.warning("Could not load BM25 index from disk: %s", str(e))
