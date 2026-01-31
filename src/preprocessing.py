"""
Email Text Preprocessing Module

This module provides comprehensive text preprocessing utilities for email data,
optimized for large-scale datasets. It handles HTML cleaning, tokenization,
stopword removal, and normalization for downstream NLP tasks.

Author: ML Engineering Team
Date: January 2026
"""

import re
import string
from typing import List, Optional
from html.parser import HTMLParser
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HTMLStripper(HTMLParser):
    """
    Custom HTML parser to strip HTML tags from email content.
    More efficient than regex-based approaches for malformed HTML.
    """
    
    def __init__(self):
        super().__init__()
        self.reset()
        self.strict = False
        self.convert_charrefs = True
        self.text = []
    
    def handle_data(self, data):
        self.text.append(data)
    
    def get_text(self):
        return ''.join(self.text)


class EmailPreprocessor:
    """
    Comprehensive email text preprocessing pipeline.
    
    This class provides methods for cleaning and normalizing email text,
    including HTML removal, URL/email extraction, tokenization, and stopword removal.
    Designed for efficiency with large datasets.
    
    Attributes:
        remove_stopwords (bool): Whether to remove stopwords
        lowercase (bool): Whether to convert text to lowercase
        remove_numbers (bool): Whether to remove numeric characters
        remove_punctuation (bool): Whether to remove punctuation
        stopwords (set): Set of stopwords to remove
    """
    
    def __init__(
        self,
        remove_stopwords: bool = True,
        lowercase: bool = True,
        remove_numbers: bool = True,
        remove_punctuation: bool = True,
        custom_stopwords: Optional[set] = None
    ):
        """
        Initialize the preprocessor with configuration options.
        
        Args:
            remove_stopwords: If True, remove common stopwords
            lowercase: If True, convert all text to lowercase
            remove_numbers: If True, remove numeric characters
            remove_punctuation: If True, remove punctuation marks
            custom_stopwords: Optional set of custom stopwords to use
        """
        self.remove_stopwords = remove_stopwords
        self.lowercase = lowercase
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        
        # Initialize stopwords
        if custom_stopwords:
            self.stopwords = custom_stopwords
        else:
            self.stopwords = self._load_default_stopwords()
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
        
        logger.info("EmailPreprocessor initialized with config: "
                   f"stopwords={remove_stopwords}, lowercase={lowercase}")
    
    def _load_default_stopwords(self) -> set:
        """
        Load default English stopwords.
        
        Uses nltk stopwords if available, otherwise falls back to a basic set.
        
        Returns:
            Set of stopword strings
        """
        try:
            import nltk
            try:
                from nltk.corpus import stopwords
                return set(stopwords.words('english'))
            except LookupError:
                logger.warning("NLTK stopwords not found. Downloading...")
                nltk.download('stopwords', quiet=True)
                from nltk.corpus import stopwords
                return set(stopwords.words('english'))
        except ImportError:
            logger.warning("NLTK not available. Using basic stopword list.")
            # Basic stopword list as fallback
            return {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
                'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
                'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
                'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
                'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
                'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
                'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
                'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
                'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
                'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
                'further', 'then', 'once'
            }
    
    def _compile_patterns(self):
        """Compile regex patterns for efficient text processing."""
        # URL pattern
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        
        # Email address pattern
        self.email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        )
        
        # Multiple spaces pattern
        self.space_pattern = re.compile(r'\s+')
        
        # Number pattern
        self.number_pattern = re.compile(r'\d+')
        
        # Special characters pattern (keep letters and spaces)
        self.special_char_pattern = re.compile(r'[^a-zA-Z\s]')
    
    def remove_html_tags(self, text: str) -> str:
        """
        Remove HTML tags from text using custom HTML parser.
        
        Args:
            text: Raw text potentially containing HTML
            
        Returns:
            Text with HTML tags removed
        """
        stripper = HTMLStripper()
        try:
            stripper.feed(text)
            return stripper.get_text()
        except Exception as e:
            logger.warning(f"HTML parsing failed: {e}. Using regex fallback.")
            # Fallback to regex if parsing fails
            return re.sub(r'<[^>]+>', '', text)
    
    def remove_urls(self, text: str) -> str:
        """
        Remove URLs from text.
        
        Args:
            text: Input text containing URLs
            
        Returns:
            Text with URLs removed
        """
        return self.url_pattern.sub('', text)
    
    def remove_email_addresses(self, text: str) -> str:
        """
        Remove email addresses from text.
        
        Args:
            text: Input text containing email addresses
            
        Returns:
            Text with email addresses removed
        """
        return self.email_pattern.sub('', text)
    
    def normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace by replacing multiple spaces with single space.
        
        Args:
            text: Input text with irregular whitespace
            
        Returns:
            Text with normalized whitespace
        """
        return self.space_pattern.sub(' ', text).strip()
    
    def tokenize(self, text: str) -> List[str]:
        """
        Simple whitespace-based tokenization.
        
        For production, consider using nltk.word_tokenize for better quality.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        try:
            import nltk
            try:
                return nltk.word_tokenize(text)
            except LookupError:
                logger.warning("NLTK tokenizer not found. Downloading...")
                nltk.download('punkt', quiet=True)
                return nltk.word_tokenize(text)
        except ImportError:
            # Fallback to simple split
            return text.split()
    
    def remove_stopwords_from_tokens(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens with stopwords removed
        """
        return [token for token in tokens if token.lower() not in self.stopwords]
    
    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to text.
        
        Pipeline stages:
        1. HTML tag removal
        2. URL removal
        3. Email address removal
        4. Lowercase conversion (optional)
        5. Number removal (optional)
        6. Punctuation removal (optional)
        7. Tokenization
        8. Stopword removal (optional)
        9. Whitespace normalization
        
        Args:
            text: Raw email text
            
        Returns:
            Preprocessed text string
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Remove HTML tags
        text = self.remove_html_tags(text)
        
        # Remove URLs and email addresses
        text = self.remove_urls(text)
        text = self.remove_email_addresses(text)
        
        # Lowercase conversion
        if self.lowercase:
            text = text.lower()
        
        # Remove numbers
        if self.remove_numbers:
            text = self.number_pattern.sub('', text)
        
        # Remove punctuation and special characters
        if self.remove_punctuation:
            text = self.special_char_pattern.sub(' ', text)
        
        # Normalize whitespace
        text = self.normalize_whitespace(text)
        
        # Tokenization
        tokens = self.tokenize(text)
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = self.remove_stopwords_from_tokens(tokens)
        
        # Rejoin tokens
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str], show_progress: bool = False) -> List[str]:
        """
        Preprocess a batch of texts efficiently.
        
        Args:
            texts: List of raw email texts
            show_progress: If True, display progress bar (requires tqdm)
            
        Returns:
            List of preprocessed texts
        """
        if show_progress:
            try:
                from tqdm import tqdm
                return [self.preprocess(text) for text in tqdm(texts, desc="Preprocessing")]
            except ImportError:
                logger.warning("tqdm not available. Processing without progress bar.")
        
        return [self.preprocess(text) for text in texts]


def preprocess_email(text: str, **kwargs) -> str:
    """
    Convenience function for quick preprocessing.
    
    Args:
        text: Raw email text
        **kwargs: Additional arguments passed to EmailPreprocessor
        
    Returns:
        Preprocessed text
    """
    preprocessor = EmailPreprocessor(**kwargs)
    return preprocessor.preprocess(text)


if __name__ == "__main__":
    # Example usage and testing
    sample_email = """
    <html>
    <body>
    <h1>Congratulations! You've Won $1,000,000!</h1>
    <p>Click here: http://spam-site.com/claim to claim your prize!</p>
    <p>Contact us at winner@spam.com for more information.</p>
    <p>Act now! This offer expires in 24 hours!!!</p>
    </body>
    </html>
    """
    
    print("Original Email:")
    print(sample_email)
    print("\n" + "="*50 + "\n")
    
    preprocessor = EmailPreprocessor()
    cleaned = preprocessor.preprocess(sample_email)
    
    print("Preprocessed Email:")
    print(cleaned)
    print("\n" + "="*50 + "\n")
    
    # Test with minimal preprocessing
    preprocessor_minimal = EmailPreprocessor(
        remove_stopwords=False,
        remove_punctuation=False
    )
    cleaned_minimal = preprocessor_minimal.preprocess(sample_email)
    
    print("Minimal Preprocessing (kept stopwords & punctuation):")
    print(cleaned_minimal)
