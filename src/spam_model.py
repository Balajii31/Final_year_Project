"""
Spam Detection Model Module

This module implements a Naive Bayes classifier for email spam detection.
The model uses TF-IDF features and provides methods for training, prediction,
evaluation, and persistence.

Naive Bayes is chosen for spam detection because:
- Fast training and prediction (linear time complexity)
- Works well with high-dimensional text data
- Probabilistic output enables confidence scoring
- Robust to irrelevant features
- Low memory footprint for large datasets

Author: ML Engineering Team
Date: January 2026
"""

import numpy as np
import pickle
import logging
from typing import Union, List, Tuple, Optional
from pathlib import Path
from sklearn.naive_bayes import MultinomialNB
from scipy.sparse import csr_matrix

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpamDetector:
    """
    Naive Bayes-based spam detection classifier.
    
    This class wraps sklearn's MultinomialNB classifier and provides
    a clean interface for spam detection tasks including training,
    prediction, probability estimation, and model persistence.
    
    Attributes:
        model: Underlying MultinomialNB classifier
        alpha (float): Smoothing parameter for Naive Bayes
        is_trained (bool): Whether model has been trained
        classes_ (array): Class labels (0: legitimate, 1: spam)
    """
    
    def __init__(self, alpha: float = 1.0, fit_prior: bool = True):
        """
        Initialize spam detector with Multinomial Naive Bayes.
        
        Args:
            alpha: Additive (Laplace/Lidstone) smoothing parameter.
                   Alpha=1.0 is Laplace smoothing, alpha=0 is no smoothing.
            fit_prior: Whether to learn class prior probabilities.
                       If False, uses uniform prior.
        """
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.model = MultinomialNB(alpha=alpha, fit_prior=fit_prior)
        self.is_trained = False
        self.classes_ = None
        
        logger.info(f"SpamDetector initialized: alpha={alpha}, fit_prior={fit_prior}")
    
    def train(
        self,
        X: Union[np.ndarray, csr_matrix],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None
    ) -> 'SpamDetector':
        """
        Train the spam detection model.
        
        Args:
            X: Feature matrix (documents × features), typically TF-IDF vectors
            y: Binary labels (0: legitimate, 1: spam)
            sample_weight: Optional weights for training samples
            
        Returns:
            Self (for method chaining)
        """
        logger.info(f"Training spam detector on {X.shape[0]} samples with {X.shape[1]} features...")
        
        # Validate inputs
        if len(y) != X.shape[0]:
            raise ValueError(f"X and y must have same number of samples. Got {X.shape[0]} and {len(y)}")
        
        # Check class distribution
        unique, counts = np.unique(y, return_counts=True)
        class_dist = dict(zip(unique, counts))
        logger.info(f"Class distribution: {class_dist}")
        
        if len(unique) != 2:
            logger.warning(f"Expected 2 classes, found {len(unique)}. Ensure binary classification.")
        
        # Train model
        self.model.fit(X, y, sample_weight=sample_weight)
        self.is_trained = True
        self.classes_ = self.model.classes_
        
        # Log training statistics
        train_score = self.model.score(X, y)
        logger.info(f"Training completed. Training accuracy: {train_score:.4f}")
        logger.info(f"Number of features: {self.model.n_features_in_}")
        
        return self
    
    def predict(self, X: Union[np.ndarray, csr_matrix]) -> np.ndarray:
        """
        Predict class labels for samples.
        
        Args:
            X: Feature matrix (documents × features)
            
        Returns:
            Predicted class labels (0: legitimate, 1: spam)
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction. Call train() first.")
        
        predictions = self.model.predict(X)
        logger.info(f"Predicted {len(predictions)} samples")
        
        return predictions
    
    def predict_proba(self, X: Union[np.ndarray, csr_matrix]) -> np.ndarray:
        """
        Predict class probabilities for samples.
        
        Args:
            X: Feature matrix (documents × features)
            
        Returns:
            Array of shape (n_samples, 2) with probabilities for each class.
            Column 0: probability of legitimate, Column 1: probability of spam
            
        Raises:
            ValueError: If model has not been trained
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction. Call train() first.")
        
        probabilities = self.model.predict_proba(X)
        return probabilities
    
    def predict_with_confidence(
        self,
        X: Union[np.ndarray, csr_matrix],
        threshold: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with confidence scores.
        
        Args:
            X: Feature matrix
            threshold: Classification threshold (default 0.5)
            
        Returns:
            Tuple of (predictions, confidence_scores)
            - predictions: Binary class labels
            - confidence_scores: Probability of predicted class
        """
        probabilities = self.predict_proba(X)
        
        # Predict based on threshold
        spam_probs = probabilities[:, 1]
        predictions = (spam_probs >= threshold).astype(int)
        
        # Get confidence as max probability
        confidence_scores = np.max(probabilities, axis=1)
        
        return predictions, confidence_scores
    
    def get_feature_importance(
        self,
        feature_names: List[str],
        top_n: int = 20,
        class_idx: int = 1
    ) -> List[Tuple[str, float]]:
        """
        Get most important features for a class.
        
        For Naive Bayes, this returns features with highest log probabilities.
        
        Args:
            feature_names: List of feature names (from vectorizer)
            top_n: Number of top features to return
            class_idx: Class index (0: legitimate, 1: spam)
            
        Returns:
            List of (feature_name, log_probability) tuples
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first.")
        
        if len(feature_names) != self.model.n_features_in_:
            raise ValueError(f"Expected {self.model.n_features_in_} feature names, "
                           f"got {len(feature_names)}")
        
        # Get log probabilities for the class
        log_probs = self.model.feature_log_prob_[class_idx]
        
        # Get top indices
        top_indices = np.argsort(log_probs)[-top_n:][::-1]
        
        # Return feature-probability pairs
        return [(feature_names[i], log_probs[i]) for i in top_indices]
    
    def get_spam_indicators(self, feature_names: List[str], top_n: int = 20) -> List[Tuple[str, float]]:
        """
        Get strongest spam indicators (features most associated with spam).
        
        Args:
            feature_names: List of feature names
            top_n: Number of top indicators to return
            
        Returns:
            List of (feature, importance) tuples
        """
        return self.get_feature_importance(feature_names, top_n=top_n, class_idx=1)
    
    def get_legitimate_indicators(self, feature_names: List[str], top_n: int = 20) -> List[Tuple[str, float]]:
        """
        Get strongest legitimate email indicators.
        
        Args:
            feature_names: List of feature names
            top_n: Number of top indicators to return
            
        Returns:
            List of (feature, importance) tuples
        """
        return self.get_feature_importance(feature_names, top_n=top_n, class_idx=0)
    
    def save(self, filepath: Union[str, Path]):
        """
        Save trained model to disk.
        
        Args:
            filepath: Path to save model (will add .pkl extension)
        """
        if not self.is_trained:
            logger.warning("Saving untrained model. It must be trained before use.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Ensure .pkl extension
        if filepath.suffix != '.pkl':
            filepath = filepath.with_suffix('.pkl')
        
        # Save complete object state
        save_dict = {
            'model': self.model,
            'alpha': self.alpha,
            'fit_prior': self.fit_prior,
            'is_trained': self.is_trained,
            'classes_': self.classes_
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_dict, f)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'SpamDetector':
        """
        Load trained model from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            Loaded SpamDetector instance
        """
        filepath = Path(filepath)
        
        # Ensure .pkl extension
        if filepath.suffix != '.pkl':
            filepath = filepath.with_suffix('.pkl')
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            save_dict = pickle.load(f)
        
        # Reconstruct object
        instance = cls.__new__(cls)
        instance.model = save_dict['model']
        instance.alpha = save_dict['alpha']
        instance.fit_prior = save_dict['fit_prior']
        instance.is_trained = save_dict['is_trained']
        instance.classes_ = save_dict['classes_']
        
        logger.info(f"Model loaded from {filepath}")
        return instance
    
    def get_model_info(self) -> dict:
        """
        Get model information and statistics.
        
        Returns:
            Dictionary containing model metadata
        """
        info = {
            'model_type': 'MultinomialNB',
            'alpha': self.alpha,
            'fit_prior': self.fit_prior,
            'is_trained': self.is_trained
        }
        
        if self.is_trained:
            info.update({
                'n_features': self.model.n_features_in_,
                'classes': self.classes_.tolist(),
                'class_prior': self.model.class_log_prior_.tolist()
            })
        
        return info


class SpamPipeline:
    """
    Complete spam detection pipeline combining preprocessing, 
    feature extraction, and classification.
    
    This class provides an end-to-end interface for spam detection,
    managing the entire workflow from raw text to predictions.
    """
    
    def __init__(
        self,
        preprocessor=None,
        feature_extractor=None,
        classifier: Optional[SpamDetector] = None
    ):
        """
        Initialize spam detection pipeline.
        
        Args:
            preprocessor: Text preprocessor (from preprocessing.py)
            feature_extractor: Feature extractor (from feature_extraction.py)
            classifier: SpamDetector instance
        """
        self.preprocessor = preprocessor
        self.feature_extractor = feature_extractor
        self.classifier = classifier or SpamDetector()
        self.is_fitted = False
    
    def fit(self, texts: List[str], labels: np.ndarray) -> 'SpamPipeline':
        """
        Fit the complete pipeline.
        
        Args:
            texts: Raw email texts
            labels: Binary labels (0: legitimate, 1: spam)
            
        Returns:
            Self (for method chaining)
        """
        # Preprocess
        if self.preprocessor:
            logger.info("Preprocessing texts...")
            texts = self.preprocessor.preprocess_batch(texts)
        
        # Extract features
        logger.info("Extracting features...")
        features = self.feature_extractor.fit_transform(texts)
        
        # Train classifier
        logger.info("Training classifier...")
        self.classifier.train(features, labels)
        
        self.is_fitted = True
        return self
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """
        Predict spam/legitimate for texts.
        
        Args:
            texts: Raw email texts
            
        Returns:
            Predictions (0: legitimate, 1: spam)
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first.")
        
        # Preprocess
        if self.preprocessor:
            texts = self.preprocessor.preprocess_batch(texts)
        
        # Extract features
        features = self.feature_extractor.transform(texts)
        
        # Predict
        return self.classifier.predict(features)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Predict probabilities for texts.
        
        Args:
            texts: Raw email texts
            
        Returns:
            Probability matrix
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first.")
        
        # Preprocess
        if self.preprocessor:
            texts = self.preprocessor.preprocess_batch(texts)
        
        # Extract features
        features = self.feature_extractor.transform(texts)
        
        # Predict
        return self.classifier.predict_proba(features)


if __name__ == "__main__":
    # Example usage and testing
    from scipy.sparse import random
    
    print("Testing SpamDetector with synthetic data...\n")
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 100
    
    # Create sparse feature matrix (simulating TF-IDF)
    X_train = random(n_samples, n_features, density=0.1, format='csr')
    y_train = np.random.randint(0, 2, n_samples)
    
    X_test = random(200, n_features, density=0.1, format='csr')
    y_test = np.random.randint(0, 2, 200)
    
    # Initialize and train detector
    detector = SpamDetector(alpha=1.0)
    detector.train(X_train, y_train)
    
    # Make predictions
    predictions = detector.predict(X_test)
    probabilities = detector.predict_proba(X_test)
    
    print(f"Test predictions shape: {predictions.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Sample predictions: {predictions[:10]}")
    print(f"Sample spam probabilities: {probabilities[:10, 1]}")
    
    # Test prediction with confidence
    pred_conf, confidence = detector.predict_with_confidence(X_test[:5])
    print(f"\nPredictions with confidence:")
    for i, (pred, conf) in enumerate(zip(pred_conf, confidence)):
        label = "SPAM" if pred == 1 else "LEGITIMATE"
        print(f"  Sample {i+1}: {label} (confidence: {conf:.3f})")
    
    # Test model info
    print(f"\nModel info:")
    info = detector.get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Test save/load
    print("\n" + "="*60)
    print("Testing save/load functionality...")
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "spam_model"
        detector.save(model_path)
        
        loaded_detector = SpamDetector.load(model_path)
        loaded_predictions = loaded_detector.predict(X_test)
        
        # Verify predictions match
        assert np.array_equal(predictions, loaded_predictions)
        print("✓ Save/load successful - predictions match!")
