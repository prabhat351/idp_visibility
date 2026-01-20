"""
PDF Processing Module - Handles extraction of text from PDF documents.
"""

import re
import logging
from pathlib import Path
from typing import Dict, Tuple, Union, Optional, Any

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURE YOUR PATHS HERE (Windows users)
# ============================================================================
TESSERACT_PATH: Optional[str] = r"C:\Users\prabhat.rai\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
POPPLER_PATH: Optional[str] = r"C:\Users\prabhat.rai\Downloads\Release-24.08.0-0 2 (1)\poppler-24.08.0\Library\bin"
# ============================================================================


class PDFProcessor:
    """PDF text extraction with multiple backends and OCR support."""
    
    def __init__(self, config: dict):
        self.config = config.get('pdf', {})
        
        ocr_config = self.config.get('ocr', {})
        self.tesseract_path = ocr_config.get('tesseract_path') or TESSERACT_PATH
        self.poppler_path = ocr_config.get('poppler_path') or POPPLER_PATH
        
        self.ocr_enabled = ocr_config.get('enabled', True)
        self.ocr_language = ocr_config.get('language', 'eng')
        self.ocr_dpi = ocr_config.get('dpi', 200)
        self.max_pages = self.config.get('max_pages', 50)
        self.max_chars = self.config.get('max_chars', 100000)
        self.min_text_length = 50
        
        self._check_libraries()
        
    def _check_libraries(self) -> None:
        """Check which libraries are available."""
        self.has_pymupdf = False
        self.has_pdfplumber = False
        self.has_ocr = False
        self.has_pdf2image = False
        self.fitz: Any = None
        self.pdfplumber: Any = None
        self.pytesseract: Any = None
        self.convert_from_path: Any = None
        
        try:
            import fitz
            self.has_pymupdf = True
            self.fitz = fitz
            logger.info("[OK] PyMuPDF available")
        except ImportError:
            logger.warning("[X] PyMuPDF not available")
        
        try:
            import pdfplumber
            self.has_pdfplumber = True
            self.pdfplumber = pdfplumber
            logger.info("[OK] pdfplumber available")
        except ImportError:
            logger.warning("[X] pdfplumber not available")
        
        try:
            import pytesseract
            if self.tesseract_path:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_path
            pytesseract.get_tesseract_version()
            self.has_ocr = True
            self.pytesseract = pytesseract
            logger.info("[OK] Tesseract OCR available")
        except ImportError:
            logger.info("[--] pytesseract not installed")
        except Exception as e:
            logger.warning(f"[X] Tesseract not found: {e}")
        
        try:
            from pdf2image import convert_from_path
            self.has_pdf2image = True
            self.convert_from_path = convert_from_path
            logger.info("[OK] pdf2image available")
        except ImportError:
            logger.info("[--] pdf2image not installed")
    
    def extract_text(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """Extract text from a PDF file."""
        pdf_path = Path(pdf_path)
        
        result: Dict[str, Any] = {
            'text': '',
            'pages': 0,
            'method': None,
            'success': False,
            'error': None,
            'is_scanned': False
        }
        
        if not pdf_path.exists():
            result['error'] = f'File not found: {pdf_path}'
            return result
        
        try:
            file_size = pdf_path.stat().st_size
            if file_size == 0:
                result['error'] = 'File is empty'
                return result
        except Exception as e:
            result['error'] = f'Cannot access file: {e}'
            return result
        
        text = ''
        pages = 0
        method = 'none'
        
        # Method 1: PyMuPDF
        if self.has_pymupdf:
            try:
                text, pages, method = self._extract_pymupdf(pdf_path)
            except Exception as e:
                logger.debug(f"PyMuPDF failed: {e}")
        
        # Method 2: pdfplumber
        if self.has_pdfplumber and len(text) < self.min_text_length:
            try:
                text2, pages2, method2 = self._extract_pdfplumber(pdf_path)
                if len(text2) > len(text):
                    text, pages, method = text2, pages2, method2
            except Exception as e:
                logger.debug(f"pdfplumber failed: {e}")
        
        # Method 3: OCR
        if len(text) < self.min_text_length:
            result['is_scanned'] = True
            
            if self.ocr_enabled and self.has_ocr and self.has_pdf2image:
                try:
                    text, pages, method = self._extract_ocr(pdf_path)
                except Exception as e:
                    logger.debug(f"OCR failed: {e}")
                    result['error'] = f'OCR failed: {e}'
            else:
                result['error'] = 'PDF is scanned. OCR not available.'
        
        text = self._clean_text(text)
        
        if len(text) > self.max_chars:
            text = text[:self.max_chars]
        
        result['text'] = text
        result['pages'] = pages
        result['method'] = method
        result['success'] = len(text.strip()) >= self.min_text_length
        
        if not result['success'] and not result['error']:
            result['error'] = 'Insufficient text extracted'
        
        return result
    
    def _extract_pymupdf(self, pdf_path: Path) -> Tuple[str, int, str]:
        """Extract using PyMuPDF."""
        text_parts = []
        pages_processed = 0
        
        doc = self.fitz.open(str(pdf_path))
        try:
            total_pages = min(len(doc), self.max_pages)
            
            for page_num in range(total_pages):
                page = doc[page_num]
                page_text = page.get_text("text")
                
                if page_text and page_text.strip():
                    text_parts.append(page_text)
                
                pages_processed += 1
        finally:
            doc.close()
        
        return '\n\n'.join(text_parts), pages_processed, 'pymupdf'
    
    def _extract_pdfplumber(self, pdf_path: Path) -> Tuple[str, int, str]:
        """Extract using pdfplumber."""
        text_parts = []
        pages_processed = 0
        
        with self.pdfplumber.open(str(pdf_path)) as pdf:
            total_pages = min(len(pdf.pages), self.max_pages)
            
            for page_num in range(total_pages):
                page = pdf.pages[page_num]
                page_text = page.extract_text() or ""
                
                if page_text and page_text.strip():
                    text_parts.append(page_text)
                
                pages_processed += 1
        
        return '\n\n'.join(text_parts), pages_processed, 'pdfplumber'
    
    def _extract_ocr(self, pdf_path: Path) -> Tuple[str, int, str]:
        """Extract using OCR."""
        text_parts = []
        pages_processed = 0
        
        if self.poppler_path:
            images = self.convert_from_path(
                str(pdf_path),
                dpi=self.ocr_dpi,
                last_page=self.max_pages,
                poppler_path=self.poppler_path
            )
        else:
            images = self.convert_from_path(
                str(pdf_path),
                dpi=self.ocr_dpi,
                last_page=self.max_pages
            )
        
        for img in images:
            page_text = self.pytesseract.image_to_string(
                img,
                lang=self.ocr_language
            )
            
            if page_text and page_text.strip():
                text_parts.append(page_text)
            
            pages_processed += 1
        
        return '\n\n'.join(text_parts), pages_processed, 'ocr'
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        if not text:
            return ""
        
        text = ''.join(c for c in text if ord(c) >= 32 or c in '\n\r\t')
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()