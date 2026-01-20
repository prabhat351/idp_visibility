"""
Text Preprocessing Module - Handles text cleaning, tokenization, and preparation.
"""

import re
import string
import logging
from typing import List, Tuple, Set, Optional

logger = logging.getLogger(__name__)

# ============================================================================
# NLTK SETUP
# ============================================================================
def ensure_nltk_data() -> None:
    """Download required NLTK data if not present."""
    import nltk
    
    packages = [
        ('punkt', 'tokenizers/punkt'),
        ('punkt_tab', 'tokenizers/punkt_tab'),
        ('stopwords', 'corpora/stopwords'),
        ('wordnet', 'corpora/wordnet'),
        ('averaged_perceptron_tagger', 'taggers/averaged_perceptron_tagger'),
        ('omw-1.4', 'corpora/omw-1.4'),
    ]
    
    for package_name, _ in packages:
        try:
            nltk.download(package_name, quiet=True)
        except Exception:
            pass

ensure_nltk_data()

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

try:
    from unidecode import unidecode
except ImportError:
    def unidecode(text: str) -> str:
        return text


# Legal domain specific terms to preserve
LEGAL_TERMS: Set[str] = {
    'plaintiff', 'defendant', 'appellant', 'respondent', 'petitioner',
    'court', 'judge', 'jury', 'verdict', 'judgment', 'order', 'decree',
    'contract', 'agreement', 'clause', 'provision', 'term', 'condition',
    'party', 'parties', 'witness', 'testimony', 'evidence', 'exhibit',
    'motion', 'petition', 'complaint', 'answer', 'brief', 'memorandum',
    'statute', 'regulation', 'ordinance', 'code', 'law', 'act',
    'liability', 'damages', 'remedy', 'relief', 'injunction',
    'attorney', 'counsel', 'advocate', 'lawyer', 'solicitor',
    'affidavit', 'deposition', 'subpoena', 'summons', 'warrant',
    'hearing', 'trial', 'appeal', 'review', 'proceeding',
    'jurisdiction', 'venue', 'forum', 'standing', 'capacity',
    'breach', 'negligence', 'fraud', 'misrepresentation', 'tort',
    'indemnity', 'warranty', 'guarantee', 'covenant', 'obligation',
}


class TextPreprocessor:
    """Text preprocessing for legal documents."""
    
    def __init__(self, config: dict):
        self.config = config.get('preprocessing', {})
        
        self.lowercase = self.config.get('lowercase', True)
        self.remove_numbers = self.config.get('remove_numbers', False)
        self.remove_punctuation = self.config.get('remove_punctuation', True)
        self.remove_stopwords = self.config.get('remove_stopwords', True)
        self.lemmatize = self.config.get('lemmatize', True)
        self.stem = self.config.get('stem', False)
        self.min_token_length = self.config.get('min_token_length', 2)
        self.max_token_length = self.config.get('max_token_length', 50)
        self.preserve_legal_terms = self.config.get('preserve_legal_terms', True)
        
        # Initialize tools
        try:
            self.stop_words: Set[str] = set(stopwords.words('english'))
        except Exception:
            self.stop_words = set()
        
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        
        # Punctuation to remove
        self.punct_table = str.maketrans('', '', string.punctuation)
        
        # Patterns for cleaning
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.email_pattern = re.compile(r'\S+@\S+')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
        self.case_number_pattern = re.compile(r'\b\d{2,4}[-/]\w+[-/]\d+\b')
        
    def clean_text(self, text: str) -> str:
        """Clean raw text."""
        if not text:
            return ""
        
        # Normalize unicode
        text = unidecode(text)
        
        # Replace URLs, emails with placeholders
        text = self.url_pattern.sub(' URL ', text)
        text = self.email_pattern.sub(' EMAIL ', text)
        text = self.phone_pattern.sub(' PHONE ', text)
        
        # Keep case numbers
        text = self.case_number_pattern.sub(' CASENUMBER ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        try:
            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        return tokens
    
    def normalize_token(self, token: str) -> str:
        """Normalize a single token."""
        # Lowercase
        if self.lowercase:
            token = token.lower()
        
        # Skip if it's a preserved legal term
        if self.preserve_legal_terms and token.lower() in LEGAL_TERMS:
            return token.lower()
        
        # Remove punctuation
        if self.remove_punctuation:
            token = token.translate(self.punct_table)
        
        # Skip empty tokens
        if not token:
            return ""
        
        # Lemmatize or stem
        if self.lemmatize:
            token = self.lemmatizer.lemmatize(token)
        elif self.stem:
            token = self.stemmer.stem(token)
        
        return token
    
    def filter_tokens(self, tokens: List[str]) -> List[str]:
        """Filter tokens based on criteria."""
        filtered = []
        
        for token in tokens:
            # Skip empty
            if not token:
                continue
            
            # Length filter
            if len(token) < self.min_token_length:
                continue
            if len(token) > self.max_token_length:
                continue
            
            # Skip stopwords (unless it's a legal term)
            if self.remove_stopwords:
                if token.lower() in self.stop_words and token.lower() not in LEGAL_TERMS:
                    continue
            
            # Skip pure numbers
            if self.remove_numbers and token.isdigit():
                continue
            
            filtered.append(token)
        
        return filtered
    
    def process(self, text: str) -> Tuple[str, List[str]]:
        """Process text and return both cleaned text and tokens."""
        # Clean
        cleaned = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned)
        
        # Normalize each token
        normalized = [self.normalize_token(t) for t in tokens]
        
        # Filter
        filtered = self.filter_tokens(normalized)
        
        # Join back to text
        processed_text = ' '.join(filtered)
        
        return processed_text, filtered


class TextAugmenter:
    """Text augmentation for training data."""
    
    def __init__(self, config: dict):
        self.config = config.get('augmentation', {})
        self.enabled = self.config.get('enabled', False)
    
    def augment(self, text: str) -> List[str]:
        """Generate augmented versions of text."""
        if not self.enabled:
            return [text]
        return [text]
