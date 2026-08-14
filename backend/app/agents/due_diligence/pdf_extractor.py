"""
PDF Extraction with OCR Fallback Module.

Extracts text from inspection PDFs using PyPDF2. If a page contains under ~50 characters
of text (e.g. scanned image PDF), it rasterizes the page via pdf2image and runs
pytesseract OCR to extract image-embedded text.
"""

import os
import logging
from typing import Dict, Any, List
from PyPDF2 import PdfReader

logger = logging.getLogger("agam.agents.due_diligence.pdf_extractor")


def extract_text_from_pdf_with_ocr(file_path: str, max_pages: int = 15, ocr_threshold: int = 50) -> Dict[str, Any]:
    """
    Extract text page by page from PDF. Uses pytesseract OCR fallback if page text < ocr_threshold chars.

    Returns dict with:
    - 'text': concatenated text across all pages
    - 'page_count': total processed pages
    - 'ocr_triggered': boolean indicating if OCR fallback was invoked
    - 'error': error message string if extraction failed completely
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    extracted_pages: List[str] = []
    ocr_triggered = False
    error_msg = None

    try:
        reader = PdfReader(file_path)
        total_pages = min(len(reader.pages), max_pages)

        for idx in range(total_pages):
            page = reader.pages[idx]
            text = (page.extract_text() or "").strip()

            if len(text) < ocr_threshold:
                logger.info(f"Page {idx + 1} has only {len(text)} chars. Triggering OCR fallback...")
                ocr_text = run_ocr_fallback_for_page(file_path, page_num=idx + 1)
                if ocr_text:
                    ocr_triggered = True
                    text = f"{text}\n[OCR Extracted Text]:\n{ocr_text}".strip()

            if text:
                extracted_pages.append(f"--- Page {idx + 1} ---\n{text}")

        full_text = "\n\n".join(extracted_pages).strip()
        if not full_text:
            full_text = "No readable text or OCR content extracted from PDF."

        return {
            "text": full_text,
            "page_count": total_pages,
            "ocr_triggered": ocr_triggered,
            "error": None
        }

    except Exception as e:
        logger.error(f"Error extracting PDF text from {file_path}: {e}")
        return {
            "text": f"Error extracting text from PDF: {str(e)}",
            "page_count": 0,
            "ocr_triggered": ocr_triggered,
            "error": str(e)
        }


def run_ocr_fallback_for_page(file_path: str, page_num: int) -> str:
    """
    Rasterizes a single PDF page into an image via pdf2image and processes via pytesseract.
    Returns extracted text string, or empty string on missing binaries/error.
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract

        images = convert_from_path(
            file_path,
            first_page=page_num,
            last_page=page_num,
            fmt="png"
        )
        if not images:
            return ""

        ocr_text = pytesseract.image_to_string(images[0])
        return ocr_text.strip()

    except ImportError:
        logger.warning("pdf2image or pytesseract not installed. Skipping OCR fallback.")
        return ""
    except Exception as e:
        logger.warning(f"OCR fallback execution failed for page {page_num}: {e}")
        return ""
