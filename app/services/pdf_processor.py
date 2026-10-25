"""PDF processing service for text extraction"""
import PyPDF2
import pdfplumber
from typing import Tuple, Dict, List, Optional
import os
from pathlib import Path


class PDFProcessor:
    """Service for processing PDF files and extracting text"""

    @staticmethod
    def extract_text_with_pypdf2(file_path: str) -> Tuple[str, int]:
        """
        Extract text from PDF using PyPDF2

        Args:
            file_path: Path to the PDF file

        Returns:
            Tuple of (extracted_text, page_count)
        """
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                page_count = len(pdf_reader.pages)

                text_parts = []
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    text = page.extract_text()
                    if text:
                        text_parts.append(f"--- Page {page_num} ---\n{text}")

                full_text = "\n\n".join(text_parts)
                return full_text, page_count

        except Exception as e:
            raise ValueError(f"Error extracting text with PyPDF2: {str(e)}")

    @staticmethod
    def extract_text_with_pdfplumber(file_path: str) -> Tuple[str, int, Dict]:
        """
        Extract text from PDF using pdfplumber (better for complex layouts)

        Args:
            file_path: Path to the PDF file

        Returns:
            Tuple of (extracted_text, page_count, metadata)
        """
        try:
            with pdfplumber.open(file_path) as pdf:
                page_count = len(pdf.pages)

                text_parts = []
                page_metadata = []

                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        text_parts.append(f"--- Page {page_num} ---\n{text}")

                    # Extract page metadata
                    page_metadata.append({
                        "page": page_num,
                        "width": page.width,
                        "height": page.height,
                    })

                full_text = "\n\n".join(text_parts)
                metadata = {
                    "total_pages": page_count,
                    "pages": page_metadata
                }

                return full_text, page_count, metadata

        except Exception as e:
            raise ValueError(f"Error extracting text with pdfplumber: {str(e)}")

    @staticmethod
    def extract_text(file_path: str, method: str = "pdfplumber") -> Tuple[str, int]:
        """
        Extract text from PDF using specified method

        Args:
            file_path: Path to the PDF file
            method: Extraction method ('pdfplumber' or 'pypdf2')

        Returns:
            Tuple of (extracted_text, page_count)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if method == "pdfplumber":
            text, page_count, _ = PDFProcessor.extract_text_with_pdfplumber(file_path)
            return text, page_count
        elif method == "pypdf2":
            return PDFProcessor.extract_text_with_pypdf2(file_path)
        else:
            # Fallback: try pdfplumber first, then pypdf2
            try:
                text, page_count, _ = PDFProcessor.extract_text_with_pdfplumber(file_path)
                return text, page_count
            except Exception:
                return PDFProcessor.extract_text_with_pypdf2(file_path)

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200,
        document_id: Optional[str] = None
    ) -> List[Dict[str, any]]:
        """
        Split text into overlapping chunks for RAG, preserving page numbers,
        character offsets, clause headings, and unique chunk IDs.

        Args:
            text: Input text to chunk
            chunk_size: Size of each chunk in characters
            overlap: Overlap between chunks
            document_id: Optional document ID to namespace chunk_id

        Returns:
            List of chunks with full metadata
        """
        if not text:
            return []

        import re

        # Extract page boundaries if page markers exist
        page_markers = list(re.finditer(r"(?:^|\n)--- Page (\d+) ---\n?", text))

        def get_page_for_offset(offset: int) -> int:
            if not page_markers:
                return 1
            current_page = int(page_markers[0].group(1))
            for m in page_markers:
                if m.start() <= offset:
                    current_page = int(m.group(1))
                else:
                    break
            return current_page

        def extract_heading(snippet: str) -> Optional[str]:
            # Look for Section / Article / Numbered headings
            m = re.search(
                r"(?:^|\n)((?:Section|Article|\d+)\.?\s*[A-Za-z0-9\s,\-_]{3,60})(?:\.|\n|:)",
                snippet,
                re.IGNORECASE
            )
            if m:
                return m.group(1).strip()
            # Fallback: check for prominent capitalized title line
            m_caps = re.search(r"(?:^|\n)([A-Z0-9\s,\-_]{4,50})(?:\n|$)", snippet)
            if m_caps:
                heading = m_caps.group(1).strip()
                if not heading.startswith("--- PAGE"):
                    return heading
            return None

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            end_pos = min(end, len(text))
            chunk_idx = len(chunks)
            chunk_id = f"{document_id}_chunk_{chunk_idx}" if document_id else f"chunk_{chunk_idx}"

            chunks.append({
                "text": chunk_text,
                "start_char": start,
                "end_char": end_pos,
                "char_start": start,
                "char_end": end_pos,
                "chunk_index": chunk_idx,
                "chunk_id": chunk_id,
                "page_number": get_page_for_offset(start),
                "clause_heading": extract_heading(chunk_text)
            })

            start += (chunk_size - overlap)

        return chunks
