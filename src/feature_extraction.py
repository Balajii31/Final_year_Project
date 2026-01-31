"""
Feature Extraction Module

This module provides feature engineering capabilities for email text data,
including Bag of Words (BoW) and TF-IDF vectorization. Designed for scalability
and reusability across different NLP tasks.

Author: ML Engineering Team
Date: January 2026
"""

import numpy as np
import pickle
import logging
from typing import List, Optional, Tuple, Union
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from scipy.sparse import csr_matrix

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Feature extraction wrapper for text vectorization.
    
    Supports both Bag of Words (BoW) and TF-IDF vectorization strategies.
    Provides methods for fitting, transforming, and persisting vectorizers.
    
    Attributes:
        method (str): Vectorization method ('bow' or 'tfidf')
        vectorizer: Underlying sklearn vectorizer object
        max_features (int): Maximum number of features to extract
        ngram_range (tuple): Range of n-grams to consider
        is_fitted (bool): Whether vectorizer has been fitted to data
    """
    
    def __init__(
        self,
        method: str = 'tfidf',
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
        **kwargs
    ):
        """
        Initialize feature extractor with configuration.
        
        Args:
            method: Vectorization method - 'bow' or 'tfidf'
            max_features: Maximum number of features to keep
            ngram_range: Tuple of (min_n, max_n) for n-grams
            min_df: Minimum document frequency for feature
            max_df: Maximum document frequency (as ratio or count)
            **kwargs: Additional arguments passed to vectorizer
        """
        self.method = method.lower()
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.is_fitted = False
        
        # Validate method
        if self.method not in ['bow', 'tfidf']:
            raise ValueError(f"Method must be 'bow' or 'tfidf', got '{method}'")
        
        # Initialize vectorizer
        self.vectorizer = self._create_vectorizer(**kwargs)
        
        logger.info(f"FeatureExtractor initialized: method={method}, "
                   f"max_features={max_features}, ngram_range={ngram_range}")
    
    def _create_vectorizer(self, **kwargs):
        """
        Create appropriate vectorizer based on method.
        
        Args:
            **kwargs: Additional vectorizer parameters
            
        Returns:
            Initialized vectorizer object
        """
        common_params = {
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df,
            'strip_accents': 'unicode',
            'lowercase': False,  # Already handled in preprocessing
            'stop_words': None,   # Already handled in preprocessing
            'token_pattern': r'(?u)\b\w+\b'
        }
        
        # Merge with additional kwargs
        common_params.update(kwargs)
        
        if self.method == 'bow':
            return CountVectorizer(**common_params)
        else:  # tfidf
            # TF-IDF specific parameters
            tfidf_params = common_params.copy()
            tfidf_params.update({
                'use_idf': True,
                'smooth_idf': True,
                'sublinear_tf': True  # Use log scaling for term frequency
            })
            return TfidfVectorizer(**tfidf_params)
    
    def fit(self, texts: List[str]) -> 'FeatureExtractor':
        """
        Fit vectorizer to training texts.
        
        Args:
            texts: List of preprocessed text documents
            
        Returns:
            Self (for method chaining)
        """
        logger.info(f"Fitting vectorizer on {len(texts)} documents...")
        self.vectorizer.fit(texts)
        self.is_fitted = True
        
        vocab_size = len(self.vectorizer.vocabulary_)
        logger.info(f"Vectorizer fitted. Vocabulary size: {vocab_size}")
        
        return self
    
    def transform(self, texts: List[str]) -> csr_matrix:
        """
        Transform texts to feature matrix.
        
        Args:
            texts: List of preprocessed text documents
            
        Returns:
            Sparse feature matrix (documents × features)
            
        Raises:
            ValueError: If vectorizer has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transform. Call fit() first.")
        
        logger.info(f"Transforming {len(texts)} documents...")
        features = self.vectorizer.transform(texts)
        
        logger.info(f"Feature matrix shape: {features.shape}")
        logger.info(f"Sparsity: {(1.0 - features.nnz / (features.shape[0] * features.shape[1])) * 100:.2f}%")
        
        return features
    
    def fit_transform(self, texts: List[str]) -> csr_matrix:
        """
        Fit vectorizer and transform texts in one step.
        
        Args:
            texts: List of preprocessed text documents
            
        Returns:
            Sparse feature matrix
        """
        logger.info(f"Fitting and transforming {len(texts)} documents...")
        features = self.vectorizer.fit_transform(texts)
        self.is_fitted = True
        
        vocab_size = len(self.vectorizer.vocabulary_)
        logger.info(f"Vectorizer fitted. Vocabulary size: {vocab_size}")
        logger.info(f"Feature matrix shape: {features.shape}")
        logger.info(f"Sparsity: {(1.0 - features.nnz / (features.shape[0] * features.shape[1])) * 100:.2f}%")
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """
        Get list of feature names (vocabulary terms).
        
        Returns:
            List of feature names
            
        Raises:
            ValueError: If vectorizer has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before getting feature names.")
        
        try:
            # For newer sklearn versions
            return self.vectorizer.get_feature_names_out().tolist()
        except AttributeError:
            # For older sklearn versions
            return self.vectorizer.get_feature_names()
    
    def get_top_features(
        self,
        feature_vector: Union[np.ndarray, csr_matrix],
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Get top N features by weight from a feature vector.
        
        Args:
            feature_vector: Feature vector (single document)
            top_n: Number of top features to return
            
        Returns:
            List of (feature_name, weight) tuples
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted first.")
        
        # Convert to dense if sparse
        if isinstance(feature_vector, csr_matrix):
            feature_vector = feature_vector.toarray().flatten()
        
        # Get top indices
        top_indices = np.argsort(feature_vector)[-top_n:][::-1]
        
        # Get feature names
        feature_names = self.get_feature_names()
        
        # Return feature-weight pairs
        return [(feature_names[i], feature_vector[i]) for i in top_indices]
    
    def save(self, filepath: Union[str, Path]):
        """
        Save fitted vectorizer to disk.
        
        Args:
            filepath: Path to save vectorizer (will add .pkl extension)
        """
        if not self.is_fitted:
            logger.warning("Saving unfitted vectorizer. It must be fitted before use.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Ensure .pkl extension
        if filepath.suffix != '.pkl':
            filepath = filepath.with_suffix('.pkl')
        
        # Save complete object state
        save_dict = {
            'method': self.method,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df,
            'is_fitted': self.is_fitted,
            'vectorizer': self.vectorizer
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_dict, f)
        
        logger.info(f"Vectorizer saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'FeatureExtractor':
        """
        Load fitted vectorizer from disk.
        
        Args:
            filepath: Path to saved vectorizer
            
        Returns:
            Loaded FeatureExtractor instance
        """
        filepath = Path(filepath)
        
        # Ensure .pkl extension
        if filepath.suffix != '.pkl':
            filepath = filepath.with_suffix('.pkl')
        
        if not filepath.exists():
            raise FileNotFoundError(f"Vectorizer file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            save_dict = pickle.load(f)
        
        # Reconstruct object
        instance = cls.__new__(cls)
        instance.method = save_dict['method']
        instance.max_features = save_dict['max_features']
        instance.ngram_range = save_dict['ngram_range']
        instance.min_df = save_dict['min_df']
        instance.max_df = save_dict['max_df']
        instance.is_fitted = save_dict['is_fitted']
        instance.vectorizer = save_dict['vectorizer']
        
        logger.info(f"Vectorizer loaded from {filepath}")
        return instance
    
    def get_vocabulary_size(self) -> int:
        """
        Get size of fitted vocabulary.
        
        Returns:
            Number of features in vocabulary
        """
        if not self.is_fitted:
            return 0
        return len(self.vectorizer.vocabulary_)
    
    def get_config(self) -> dict:
        """
        Get configuration dictionary.
        
        Returns:
            Dictionary of configuration parameters
        """
        return {
            'method': self.method,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df,
            'is_fitted': self.is_fitted,
            'vocabulary_size': self.get_vocabulary_size()
        }


class BagOfWordsExtractor(FeatureExtractor):
    """Convenience class for Bag of Words extraction."""
    
    def __init__(self, **kwargs):
        """Initialize BoW extractor."""
        super().__init__(method='bow', **kwargs)


class TfidfExtractor(FeatureExtractor):
    """Convenience class for TF-IDF extraction."""
    
    def __init__(self, **kwargs):
        """Initialize TF-IDF extractor."""
        super().__init__(method='tfidf', **kwargs)


def extract_features(
    texts: List[str],
    method: str = 'tfidf',
    **kwargs
) -> Tuple[csr_matrix, FeatureExtractor]:
    """
    Convenience function for quick feature extraction.
    
    Args:
        texts: List of preprocessed texts
        method: 'bow' or 'tfidf'
        **kwargs: Additional arguments for FeatureExtractor
        
    Returns:
        Tuple of (feature_matrix, fitted_extractor)
    """
    extractor = FeatureExtractor(method=method, **kwargs)
    features = extractor.fit_transform(texts)
    return features, extractor


if __name__ == "__main__":
    # Example usage and testing
    sample_texts = [
        "win prize money click now",
        "meeting schedule tomorrow afternoon",
        "congratulations won lottery claim prize",
        "project deadline next week submit report",
        "free money limited offer act now"
    ]
    
    print("Sample Texts:")
    for i, text in enumerate(sample_texts, 1):
        print(f"{i}. {text}")
    print("\n" + "="*60 + "\n")
    
    # Test TF-IDF extraction
    print("TF-IDF Feature Extraction:")
    tfidf_extractor = TfidfExtractor(max_features=20, ngram_range=(1, 2))
    tfidf_features = tfidf_extractor.fit_transform(sample_texts)
    
    print(f"Feature matrix shape: {tfidf_features.shape}")
    print(f"Vocabulary size: {tfidf_extractor.get_vocabulary_size()}")
    print(f"\nTop features for first document:")
    top_features = tfidf_extractor.get_top_features(tfidf_features[0], top_n=5)
    for feature, weight in top_features:
        print(f"  {feature}: {weight:.4f}")
    
    print("\n" + "="*60 + "\n")
    
    # Test BoW extraction
    print("Bag of Words Extraction:")
    bow_extractor = BagOfWordsExtractor(max_features=20)
    bow_features = bow_extractor.fit_transform(sample_texts)
    
    print(f"Feature matrix shape: {bow_features.shape}")
    print(f"Vocabulary size: {bow_extractor.get_vocabulary_size()}")
    
    # Test save/load
    print("\n" + "="*60 + "\n")
    print("Testing save/load functionality...")
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_vectorizer"
        tfidf_extractor.save(save_path)
        
        loaded_extractor = FeatureExtractor.load(save_path)
        print(f"Loaded extractor config: {loaded_extractor.get_config()}")
        
        # Verify transform works
        new_text = ["new email about prize money"]
        transformed = loaded_extractor.transform(new_text)
        print(f"Transform on new text successful: {transformed.shape}")
