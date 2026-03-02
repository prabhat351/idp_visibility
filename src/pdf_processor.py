# src/pdf_processor.py - WITH YOUR FALLBACK PATHS

"""
PDF Processing Module - Handles extraction of text from PDF documents.
"""

import os
import re
import logging
from pathlib import Path
from typing import Dict, Tuple, Union, Optional, Any

logger = logging.getLogger(__name__)

# ============================================================================
# DEFAULT PATHS (fallback if not in config or environment)
# ============================================================================
DEFAULT_TESSERACT_PATH = r"C:\Users\prabhat.rai\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
DEFAULT_POPPLER_PATH = r"C:\Users\prabhat.rai\Downloads\Release-24.08.0-0 2 (1)\poppler-24.08.0\Library\bin"
# ============================================================================


class PDFProcessor:
    """PDF text extraction with multiple backends and OCR support."""
    
    def __init__(self, config: dict):
        self.config = config.get('pdf', {})
        
        ocr_config = self.config.get('ocr', {})
        
        # Get paths: config > environment > default fallback
        self.tesseract_path = (
            ocr_config.get('tesseract_path') or 
            os.environ.get('TESSERACT_PATH') or
            DEFAULT_TESSERACT_PATH
        )
        self.poppler_path = (
            ocr_config.get('poppler_path') or 
            os.environ.get('POPPLER_PATH') or
            DEFAULT_POPPLER_PATH
        )
        
        # Validate paths exist
        if self.tesseract_path and not Path(self.tesseract_path).exists():
            logger.warning(f"Tesseract path not found: {self.tesseract_path}")
            self.tesseract_path = None
        
        if self.poppler_path and not Path(self.poppler_path).exists():
            logger.warning(f"Poppler path not found: {self.poppler_path}")
            self.poppler_path = None
        
        self.ocr_enabled = ocr_config.get('enabled', True)
        self.ocr_language = ocr_config.get('language', 'eng')
        self.ocr_dpi = ocr_config.get('dpi', 200)
        self.max_pages = self.config.get('max_pages', 50)
        self.max_chars = self.config.get('max_chars', 100000)
        self.max_file_size = self.config.get('max_file_size_mb', 100) * 1024 * 1024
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
        
        # Check PyMuPDF
        try:
            import fitz
            self.has_pymupdf = True
            self.fitz = fitz
            logger.info("[OK] PyMuPDF available")
        except ImportError:
            logger.warning("[X] PyMuPDF not available - pip install PyMuPDF")
        
        # Check pdfplumber
        try:
            import pdfplumber
            self.has_pdfplumber = True
            self.pdfplumber = pdfplumber
            logger.info("[OK] pdfplumber available")
        except ImportError:
            logger.warning("[X] pdfplumber not available - pip install pdfplumber")
        
        # Check Tesseract OCR
        try:
            import pytesseract
            if self.tesseract_path:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_path
                logger.info(f"[OK] Tesseract path: {self.tesseract_path}")
            
            # Test if Tesseract actually works
            version = pytesseract.get_tesseract_version()
            self.has_ocr = True
            self.pytesseract = pytesseract
            logger.info(f"[OK] Tesseract OCR available (version {version})")
        except ImportError:
            logger.warning("[X] pytesseract not installed - pip install pytesseract")
        except Exception as e:
            logger.warning(f"[X] Tesseract OCR not working: {e}")
            logger.warning(f"    Expected path: {self.tesseract_path}")
        
        # Check pdf2image
        try:
            from pdf2image import convert_from_path
            self.has_pdf2image = True
            self.convert_from_path = convert_from_path
            logger.info("[OK] pdf2image available")
            if self.poppler_path:
                logger.info(f"[OK] Poppler path: {self.poppler_path}")
        except ImportError:
            logger.warning("[X] pdf2image not installed - pip install pdf2image")
        
        # Summary
        if self.has_ocr and self.has_pdf2image:
            logger.info("[OK] OCR is fully configured and ready")
        elif not self.has_ocr:
            logger.warning("[!] OCR not available - scanned PDFs will fail")
        elif not self.has_pdf2image:
            logger.warning("[!] pdf2image not available - OCR will fail")
    
    def _validate_pdf(self, pdf_path: Path) -> Optional[str]:
        """Validate PDF file."""
        if not pdf_path.exists():
            return f'File not found: {pdf_path}'
        
        try:
            file_size = pdf_path.stat().st_size
            if file_size == 0:
                return 'File is empty'
            if file_size > self.max_file_size:
                return f'File too large: {file_size / 1024 / 1024:.1f}MB'
        except Exception as e:
            return f'Cannot access file: {e}'
        
        # Check magic bytes
        try:
            with open(pdf_path, 'rb') as f:
                header = f.read(8)
                if not header.startswith(b'%PDF'):
                    return f'Not a valid PDF file'
        except Exception as e:
            return f'Cannot read file: {e}'
        
        return None
    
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
        
        # Validate file
        validation_error = self._validate_pdf(pdf_path)
        if validation_error:
            result['error'] = validation_error
            return result
        
        text = ''
        pages = 0
        method = 'none'
        
        # Method 1: PyMuPDF (fastest, works for most PDFs)
        if self.has_pymupdf:
            try:
                text, pages, method = self._extract_pymupdf(pdf_path)
                logger.debug(f"PyMuPDF extracted {len(text)} chars from {pdf_path.name}")
            except Exception as e:
                logger.debug(f"PyMuPDF failed for {pdf_path.name}: {e}")
        
        # Method 2: pdfplumber (if PyMuPDF got insufficient text)
        if self.has_pdfplumber and len(text) < self.min_text_length:
            try:
                text2, pages2, method2 = self._extract_pdfplumber(pdf_path)
                if len(text2) > len(text):
                    text, pages, method = text2, pages2, method2
                    logger.debug(f"pdfplumber extracted {len(text)} chars from {pdf_path.name}")
            except Exception as e:
                logger.debug(f"pdfplumber failed for {pdf_path.name}: {e}")
        
        # Method 3: OCR (for scanned PDFs)
        if len(text) < self.min_text_length:
            result['is_scanned'] = True
            logger.debug(f"PDF appears to be scanned: {pdf_path.name}")
            
            if self.ocr_enabled and self.has_ocr and self.has_pdf2image:
                try:
                    text, pages, method = self._extract_ocr(pdf_path)
                    logger.debug(f"OCR extracted {len(text)} chars from {pdf_path.name}")
                except Exception as e:
                    logger.warning(f"OCR failed for {pdf_path.name}: {e}")
                    result['error'] = f'OCR failed: {e}'
            else:
                missing = []
                if not self.has_ocr:
                    missing.append("Tesseract")
                if not self.has_pdf2image:
                    missing.append("pdf2image/Poppler")
                result['error'] = f'Scanned PDF but OCR not available. Missing: {", ".join(missing)}'
        
        # Clean and truncate text
        text = self._clean_text(text)
        
        if len(text) > self.max_chars:
            text = text[:self.max_chars]
        
        result['text'] = text
        result['pages'] = pages
        result['method'] = method
        result['success'] = len(text.strip()) >= self.min_text_length
        
        if not result['success'] and not result['error']:
            result['error'] = f'Insufficient text extracted ({len(text)} chars < {self.min_text_length} required)'
        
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
        
        convert_kwargs: Dict[str, Any] = {
            'dpi': self.ocr_dpi,
            'last_page': self.max_pages
        }
        
        if self.poppler_path:
            convert_kwargs['poppler_path'] = self.poppler_path
        
        try:
            images = self.convert_from_path(str(pdf_path), **convert_kwargs)
        except Exception as e:
            raise RuntimeError(f"pdf2image failed: {e}. Check Poppler installation.")
        
        for img in images:
            try:
                page_text = self.pytesseract.image_to_string(
                    img,
                    lang=self.ocr_language
                )
                
                if page_text and page_text.strip():
                    text_parts.append(page_text)
            except Exception as e:
                logger.warning(f"OCR failed on page {pages_processed + 1}: {e}")
            
            pages_processed += 1
        
        return '\n\n'.join(text_parts), pages_processed, 'ocr'
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        if not text:
            return ""
        
        # Remove control characters except whitespace
        text = ''.join(c for c in text if ord(c) >= 32 or c in '\n\r\t')
        
        # Normalize whitespace
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Fix hyphenation at line breaks
        text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
        
        return text.strip()
    
    def get_page_count(self, pdf_path: Union[str, Path]) -> int:
        """Get the number of pages in a PDF."""
        pdf_path = Path(pdf_path)
        
        if self.has_pymupdf:
            try:
                doc = self.fitz.open(str(pdf_path))
                count = len(doc)
                doc.close()
                return count
            except Exception:
                pass
        
        if self.has_pdfplumber:
            try:
                with self.pdfplumber.open(str(pdf_path)) as pdf:
                    return len(pdf.pages)
            except Exception:
                pass
        
        return 0
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status of PDF processor."""
        return {
            'pymupdf_available': self.has_pymupdf,
            'pdfplumber_available': self.has_pdfplumber,
            'ocr_available': self.has_ocr,
            'pdf2image_available': self.has_pdf2image,
            'tesseract_path': self.tesseract_path,
            'poppler_path': self.poppler_path,
            'ocr_enabled': self.ocr_enabled,
            'ocr_ready': self.has_ocr and self.has_pdf2image,
        }