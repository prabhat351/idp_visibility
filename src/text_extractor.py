"""
Text Extractor - wraps PDFProcessor and TextPreprocessor for multimodal inference.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Union

logger = logging.getLogger(__name__)


class TextExtractor:
    """Extracts and preprocesses text from PDF documents."""

    def __init__(self, config: dict = None, config_path: str = "config.yaml"):
        if config is not None:
            self.config = config
        else:
            self.config = self._load_config(config_path)

        from .pdf_processor import PDFProcessor
        from .text_preprocessor import TextPreprocessor

        self.pdf_processor = PDFProcessor(self.config)
        self.text_preprocessor = TextPreprocessor(self.config)

    def _load_config(self, config_path: str) -> dict:
        config_file = Path(config_path)
        if config_file.exists():
            try:
                import yaml
                with open(config_file, "r") as f:
                    return yaml.safe_load(f) or {}
            except Exception:
                return {}
        return {}

    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract raw text from a PDF.  Returns empty string on failure."""
        result = self.pdf_processor.extract_text(pdf_path)
        if result["success"]:
            return result["text"]
        logger.warning(f"Text extraction failed for {pdf_path}: {result.get('error')}")
        return ""

    def extract_and_preprocess(
        self, pdf_path: Union[str, Path]
    ) -> Tuple[str, List[str]]:
        """
        Extract + preprocess text from a PDF.

        Returns:
            (cleaned_text, token_list)
        """
        raw_text = self.extract_text(pdf_path)
        if not raw_text:
            return "", []
        return self.text_preprocessor.process(raw_text)
