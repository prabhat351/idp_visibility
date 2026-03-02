# """
# Text Preprocessing Module - Handles text cleaning, tokenization, and preparation.
# """
# import nltk
# import re
# import string
# import logging
# from typing import List, Tuple, Set, Optional

# logger = logging.getLogger(__name__)

# # ============================================================================
# # NLTK SETUP
# # ============================================================================
# def ensure_nltk_data() -> None:
#     """Download required NLTK data if not present."""
#     import nltk
    
#     packages = [
#         ('punkt', 'tokenizers/punkt'),
#         ('punkt_tab', 'tokenizers/punkt_tab'),
#         ('stopwords', 'corpora/stopwords'),
#         ('wordnet', 'corpora/wordnet'),
#         ('averaged_perceptron_tagger', 'taggers/averaged_perceptron_tagger'),
#         ('omw-1.4', 'corpora/omw-1.4'),
#     ]
    
#     for package_name, _ in packages:
#         try:
#             nltk.download(package_name, quiet=True)
#         except Exception:
#             pass

# ensure_nltk_data()


# from nltk.tokenize import word_tokenize
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer, PorterStemmer

# try:
#     from unidecode import unidecode
# except ImportError:
#     def unidecode(text: str) -> str:
#         return text


# # Legal domain specific terms to preserve
# LEGAL_TERMS: Set[str] = {
#     'plaintiff', 'defendant', 'appellant', 'respondent', 'petitioner',
#     'court', 'judge', 'jury', 'verdict', 'judgment', 'order', 'decree',
#     'contract', 'agreement', 'clause', 'provision', 'term', 'condition',
#     'party', 'parties', 'witness', 'testimony', 'evidence', 'exhibit',
#     'motion', 'petition', 'complaint', 'answer', 'brief', 'memorandum',
#     'statute', 'regulation', 'ordinance', 'code', 'law', 'act',
#     'liability', 'damages', 'remedy', 'relief', 'injunction',
#     'attorney', 'counsel', 'advocate', 'lawyer', 'solicitor',
#     'affidavit', 'deposition', 'subpoena', 'summons', 'warrant',
#     'hearing', 'trial', 'appeal', 'review', 'proceeding',
#     'jurisdiction', 'venue', 'forum', 'standing', 'capacity',
#     'breach', 'negligence', 'fraud', 'misrepresentation', 'tort',
#     'indemnity', 'warranty', 'guarantee', 'covenant', 'obligation',
# }


# class TextPreprocessor:
#     """Text preprocessing for legal documents."""
    
#     def __init__(self, config: dict):
#         self.config = config.get('preprocessing', {})
        
#         self.lowercase = self.config.get('lowercase', True)
#         self.remove_numbers = self.config.get('remove_numbers', False)
#         self.remove_punctuation = self.config.get('remove_punctuation', True)
#         self.remove_stopwords = self.config.get('remove_stopwords', True)
#         self.lemmatize = self.config.get('lemmatize', True)
#         self.stem = self.config.get('stem', False)
#         self.min_token_length = self.config.get('min_token_length', 2)
#         self.max_token_length = self.config.get('max_token_length', 50)
#         self.preserve_legal_terms = self.config.get('preserve_legal_terms', True)
        
#         # Initialize tools
#         try:
#             self.stop_words: Set[str] = set(stopwords.words('english'))
#         except Exception:
#             self.stop_words = set()
        
#         self.lemmatizer = WordNetLemmatizer()
#         self.stemmer = PorterStemmer()
        
#         # Punctuation to remove
#         self.punct_table = str.maketrans('', '', string.punctuation)
        
#         # Patterns for cleaning
#         self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
#         self.email_pattern = re.compile(r'\S+@\S+')
#         self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')
#         self.case_number_pattern = re.compile(r'\b\d{2,4}[-/]\w+[-/]\d+\b')
        
#     def clean_text(self, text: str) -> str:
#         """Clean raw text."""
#         if not text:
#             return ""
        
#         # Normalize unicode
#         text = unidecode(text)
        
#         # Replace URLs, emails with placeholders
#         text = self.url_pattern.sub(' URL ', text)
#         text = self.email_pattern.sub(' EMAIL ', text)
#         text = self.phone_pattern.sub(' PHONE ', text)
        
#         # Keep case numbers
#         text = self.case_number_pattern.sub(' CASENUMBER ', text)
        
#         # Remove extra whitespace
#         text = re.sub(r'\s+', ' ', text)
        
#         return text.strip()
    
#     def tokenize(self, text: str) -> List[str]:
#         """Tokenize text into words."""
#         try:
#             tokens = word_tokenize(text)
#         except Exception:
#             tokens = text.split()
#         return tokens
    
#     def normalize_token(self, token: str) -> str:
#         """Normalize a single token."""
#         # Lowercase
#         if self.lowercase:
#             token = token.lower()
        
#         # Skip if it's a preserved legal term
#         if self.preserve_legal_terms and token.lower() in LEGAL_TERMS:
#             return token.lower()
        
#         # Remove punctuation
#         if self.remove_punctuation:
#             token = token.translate(self.punct_table)
        
#         # Skip empty tokens
#         if not token:
#             return ""
        
#         # Lemmatize or stem
#         if self.lemmatize:
#             token = self.lemmatizer.lemmatize(token)
#         elif self.stem:
#             token = self.stemmer.stem(token)
        
#         return token
    
#     def filter_tokens(self, tokens: List[str]) -> List[str]:
#         """Filter tokens based on criteria."""
#         filtered = []
        
#         for token in tokens:
#             # Skip empty
#             if not token:
#                 continue
            
#             # Length filter
#             if len(token) < self.min_token_length:
#                 continue
#             if len(token) > self.max_token_length:
#                 continue
            
#             # Skip stopwords (unless it's a legal term)
#             if self.remove_stopwords:
#                 if token.lower() in self.stop_words and token.lower() not in LEGAL_TERMS:
#                     continue
            
#             # Skip pure numbers
#             if self.remove_numbers and token.isdigit():
#                 continue
            
#             filtered.append(token)
        
#         return filtered
    
#     def process(self, text: str) -> Tuple[str, List[str]]:
#         """Process text and return both cleaned text and tokens."""
#         # Clean
#         cleaned = self.clean_text(text)
        
#         # Tokenize
#         tokens = self.tokenize(cleaned)
        
#         # Normalize each token
#         normalized = [self.normalize_token(t) for t in tokens]
        
#         # Filter
#         filtered = self.filter_tokens(normalized)
        
#         # Join back to text
#         processed_text = ' '.join(filtered)
        
#         return processed_text, filtered


# class TextAugmenter:
#     """Text augmentation for training data."""
    
#     def __init__(self, config: dict):
#         self.config = config.get('augmentation', {})
#         self.enabled = self.config.get('enabled', False)
    
#     def augment(self, text: str) -> List[str]:
#         """Generate augmented versions of text."""
#         if not self.enabled:
#             return [text]
#         return [text]
# src/text_preprocessor.py - UPDATED (Implemented TextAugmenter)

"""
Text Preprocessing Module - Handles text cleaning, tokenization, and augmentation.
"""

import random
import re
import string
import logging
from typing import List, Tuple, Set, Optional, Dict

logger = logging.getLogger(__name__)

# =============================================================================
# NLTK SETUP
# =============================================================================
_nltk_initialized = False

def ensure_nltk_data() -> None:
    """Download required NLTK data if not present."""
    global _nltk_initialized
    if _nltk_initialized:
        return
    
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
    
    _nltk_initialized = True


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
    # Extended legal terms
    'lease', 'license', 'assignment', 'sublease', 'amendment',
    'addendum', 'exhibit', 'schedule', 'annex',
    'execute', 'terminate', 'rescind', 'waive', 'assign',
    'lessor', 'lessee', 'licensor', 'licensee', 'assignor',
    'assignee', 'grantor', 'grantee', 'trustee', 'beneficiary',
    'consideration', 'payment', 'fee', 'royalty', 'penalty',
    'severability', 'arbitration', 'mediation', 'governing',
}


class TextPreprocessor:
    """Text preprocessing for legal documents."""
    
    def __init__(self, config: dict):
        ensure_nltk_data()
        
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
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer, PorterStemmer
        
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
        try:
            from unidecode import unidecode
            text = unidecode(text)
        except ImportError:
            pass
        
        # Replace URLs, emails with placeholders
        text = self.url_pattern.sub(' URL ', text)
        text = self.email_pattern.sub(' EMAIL ', text)
        text = self.phone_pattern.sub(' PHONE ', text)
        
        # Keep case numbers as placeholder
        text = self.case_number_pattern.sub(' CASENUMBER ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        from nltk.tokenize import word_tokenize
        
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
    
    def get_text_stats(self, text: str) -> Dict[str, any]:
        """Get statistics about the text."""
        processed_text, tokens = self.process(text)
        
        legal_terms_found = [t for t in tokens if t in LEGAL_TERMS]
        
        return {
            'original_length': len(text),
            'processed_length': len(processed_text),
            'token_count': len(tokens),
            'unique_tokens': len(set(tokens)),
            'avg_token_length': sum(len(t) for t in tokens) / len(tokens) if tokens else 0,
            'legal_terms_found': legal_terms_found,
            'legal_term_count': len(legal_terms_found),
            'legal_term_ratio': len(legal_terms_found) / len(tokens) if tokens else 0,
        }


class TextAugmenter:
    """Text augmentation for training data expansion."""
    
    def __init__(self, config: dict):
        ensure_nltk_data()
        
        self.config = config.get('augmentation', {})
        self.enabled = self.config.get('enabled', False)
        self.num_augmentations = self.config.get('num_augmentations', 2)
        
        # Augmentation probabilities
        self.synonym_prob = self.config.get('synonym_probability', 0.15)
        self.deletion_prob = self.config.get('deletion_probability', 0.10)
        self.swap_prob = self.config.get('swap_probability', 0.10)
        self.insertion_prob = self.config.get('insertion_probability', 0.10)
        
        # Legal terms to never modify
        self.protected_terms = LEGAL_TERMS
        self.preserve_legal = self.config.get('preserve_legal_terms', True)
        
        # Cache for synonyms
        self._synonym_cache: Dict[str, List[str]] = {}
        self._wordnet_available = False
        
        # Try to load WordNet
        try:
            from nltk.corpus import wordnet
            self.wordnet = wordnet
            self._wordnet_available = True
        except Exception:
            logger.warning("WordNet not available. Synonym replacement disabled.")
            self.wordnet = None
    
    def _get_synonyms(self, word: str) -> List[str]:
        """Get synonyms from WordNet with caching."""
        if not self._wordnet_available:
            return []
        
        word_lower = word.lower()
        
        if word_lower in self._synonym_cache:
            return self._synonym_cache[word_lower]
        
        synonyms = set()
        try:
            for syn in self.wordnet.synsets(word_lower):
                for lemma in syn.lemmas():
                    synonym = lemma.name().replace('_', ' ').lower()
                    if synonym != word_lower and len(synonym.split()) == 1:
                        synonyms.add(synonym)
        except Exception:
            pass
        
        result = list(synonyms)[:5]
        self._synonym_cache[word_lower] = result
        return result
    
    def _is_protected(self, word: str) -> bool:
        """Check if word should not be modified."""
        if not self.preserve_legal:
            return False
        return word.lower() in self.protected_terms
    
    def synonym_replacement(self, tokens: List[str], n: int = None) -> List[str]:
        """Replace n random non-protected words with synonyms."""
        if not self._wordnet_available:
            return tokens
        
        if n is None:
            n = max(1, int(len(tokens) * self.synonym_prob))
        
        new_tokens = tokens.copy()
        
        # Get replaceable positions
        candidates = [
            i for i, t in enumerate(tokens)
            if not self._is_protected(t) and t.isalpha() and len(t) > 2
        ]
        
        if not candidates:
            return new_tokens
        
        random.shuffle(candidates)
        
        replacements = 0
        for idx in candidates:
            if replacements >= n:
                break
            
            synonyms = self._get_synonyms(new_tokens[idx])
            if synonyms:
                new_tokens[idx] = random.choice(synonyms)
                replacements += 1
        
        return new_tokens
    
    def random_deletion(self, tokens: List[str], p: float = None) -> List[str]:
        """Randomly delete tokens (except protected terms)."""
        if len(tokens) <= 5:
            return tokens
        
        p = p or self.deletion_prob
        
        new_tokens = []
        for token in tokens:
            # Never delete protected terms
            if self._is_protected(token):
                new_tokens.append(token)
            elif random.random() > p:
                new_tokens.append(token)
        
        # Ensure we keep at least some tokens
        if len(new_tokens) < 3:
            return tokens
        
        return new_tokens
    
    def random_swap(self, tokens: List[str], n: int = None) -> List[str]:
        """Randomly swap adjacent tokens."""
        if len(tokens) < 2:
            return tokens
        
        if n is None:
            n = max(1, int(len(tokens) * self.swap_prob))
        
        new_tokens = tokens.copy()
        
        for _ in range(n):
            if len(new_tokens) < 2:
                break
            idx = random.randint(0, len(new_tokens) - 2)
            new_tokens[idx], new_tokens[idx + 1] = new_tokens[idx + 1], new_tokens[idx]
        
        return new_tokens
    
    def random_insertion(self, tokens: List[str], n: int = None) -> List[str]:
        """Insert synonyms of random words at random positions."""
        if not self._wordnet_available:
            return tokens
        
        if n is None:
            n = max(1, int(len(tokens) * self.insertion_prob))
        
        new_tokens = tokens.copy()
        
        # Get words that have synonyms
        eligible = [t for t in tokens if t.isalpha() and not self._is_protected(t)]
        
        if not eligible:
            return new_tokens
        
        for _ in range(n):
            word = random.choice(eligible)
            synonyms = self._get_synonyms(word)
            
            if synonyms:
                insert_pos = random.randint(0, len(new_tokens))
                new_tokens.insert(insert_pos, random.choice(synonyms))
        
        return new_tokens
    
    def back_translation_simulate(self, tokens: List[str]) -> List[str]:
        """Simulate back-translation by combining multiple augmentations."""
        # This simulates the effect of translating to another language and back
        augmented = self.synonym_replacement(tokens, n=max(1, len(tokens) // 5))
        augmented = self.random_swap(augmented, n=1)
        return augmented
    
    def augment(self, text: str, num_aug: int = None) -> List[str]:
        """
        Generate augmented versions of text.
        
        Args:
            text: Input text string
            num_aug: Number of augmentations to generate
            
        Returns:
            List of augmented text strings (including original)
        """
        if not self.enabled:
            return [text]
        
        num_aug = num_aug or self.num_augmentations
        tokens = text.split()
        
        if len(tokens) < 3:
            return [text]
        
        augmented_texts = [text]  # Original always included
        
        # Different augmentation strategies
        strategies = [
            lambda t: self.synonym_replacement(t),
            lambda t: self.random_deletion(t),
            lambda t: self.random_swap(t),
            lambda t: self.random_insertion(t),
            lambda t: self.back_translation_simulate(t),
            # Combined strategies
            lambda t: self.synonym_replacement(self.random_swap(t)),
            lambda t: self.random_deletion(self.synonym_replacement(t)),
        ]
        
        for i in range(num_aug):
            strategy = strategies[i % len(strategies)]
            try:
                aug_tokens = strategy(tokens.copy())
                aug_text = ' '.join(aug_tokens)
                if aug_text and aug_text != text:
                    augmented_texts.append(aug_text)
            except Exception as e:
                logger.debug(f"Augmentation failed: {e}")
                continue
        
        return augmented_texts
    
    def augment_dataset(self, 
                        texts: List[str], 
                        labels: List[int],
                        target_per_class: int = None,
                        balance_classes: bool = True) -> Tuple[List[str], List[int]]:
        """
        Augment entire dataset with optional class balancing.
        
        Args:
            texts: List of text samples
            labels: List of corresponding labels
            target_per_class: Target number of samples per class
            balance_classes: Whether to balance classes
            
        Returns:
            Tuple of (augmented_texts, augmented_labels)
        """
        from collections import Counter
        
        if not self.enabled:
            return texts, labels
        
        class_counts = Counter(labels)
        
        if target_per_class is None and balance_classes:
            target_per_class = max(class_counts.values())
        elif target_per_class is None:
            target_per_class = int(sum(class_counts.values()) / len(class_counts) * 1.5)
        
        augmented_texts = []
        augmented_labels = []
        
        # Group by class
        class_texts: Dict[int, List[str]] = {label: [] for label in set(labels)}
        for text, label in zip(texts, labels):
            class_texts[label].append(text)
        
        # Augment each class
        for label, texts_list in class_texts.items():
            current_count = len(texts_list)
            
            # Add original texts
            augmented_texts.extend(texts_list)
            augmented_labels.extend([label] * current_count)
            
            # Generate more samples if needed
            needed = target_per_class - current_count
            if needed > 0 and balance_classes:
                aug_per_text = max(1, (needed // current_count) + 1)
                
                generated = 0
                for text in texts_list:
                    if generated >= needed:
                        break
                    
                    augs = self.augment(text, num_aug=aug_per_text)
                    for aug_text in augs[1:]:  # Skip original
                        if generated >= needed:
                            break
                        augmented_texts.append(aug_text)
                        augmented_labels.append(label)
                        generated += 1
        
        logger.info(f"Dataset augmented: {len(texts)} -> {len(augmented_texts)} samples")
        
        return augmented_texts, augmented_labels