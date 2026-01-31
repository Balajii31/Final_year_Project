"""
Training Pipeline for Email Spam Detection

This script provides an end-to-end training pipeline for the spam detection model.
It handles data loading, preprocessing, feature extraction, model training, and persistence.

Supports various data formats:
- CSV files with 'text' and 'label' columns
- JSON files with text/label pairs
- Custom formats (extensible)

Usage:
    python train.py --data path/to/data.csv --output models/spam_detector

Author: ML Engineering Team
Date: January 2026
"""

import argparse
import sys
import json
import logging
from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Data loader for email datasets in various formats.
    
    Supports CSV, JSON, and can be extended for other formats.
    Expected data format: text column and binary label column.
    """
    
    @staticmethod
    def load_csv(
        filepath: str,
        text_column: str = 'text',
        label_column: str = 'label',
        encoding: str = 'utf-8'
    ) -> Tuple[List[str], np.ndarray]:
        """
        Load data from CSV file.
        
        Args:
            filepath: Path to CSV file
            text_column: Name of column containing email text
            label_column: Name of column containing labels (0/1 or ham/spam)
            encoding: File encoding
            
        Returns:
            Tuple of (texts, labels)
        """
        logger.info(f"Loading CSV data from {filepath}...")
        
        try:
            df = pd.read_csv(filepath, encoding=encoding)
        except UnicodeDecodeError:
            logger.warning(f"Failed with {encoding} encoding, trying 'latin-1'...")
            df = pd.read_csv(filepath, encoding='latin-1')
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found. Available: {list(df.columns)}")
        
        if label_column not in df.columns:
            raise ValueError(f"Column '{label_column}' not found. Available: {list(df.columns)}")
        
        # Extract texts
        texts = df[text_column].fillna('').astype(str).tolist()
        
        # Extract and normalize labels
        labels_raw = df[label_column].values
        
        # Convert string labels to binary if needed
        if labels_raw.dtype == object:
            # Assume labels like 'spam'/'ham' or 'spam'/'legitimate'
            labels = np.array([1 if str(label).lower() in ['spam', '1', 'true'] else 0 
                             for label in labels_raw])
        else:
            labels = labels_raw.astype(int)
        
        logger.info(f"Loaded {len(texts)} samples")
        logger.info(f"Label distribution: {np.bincount(labels)}")
        
        return texts, labels
    
    @staticmethod
    def load_json(
        filepath: str,
        text_key: str = 'text',
        label_key: str = 'label'
    ) -> Tuple[List[str], np.ndarray]:
        """
        Load data from JSON file.
        
        Args:
            filepath: Path to JSON file (list of objects)
            text_key: Key for email text
            label_key: Key for label
            
        Returns:
            Tuple of (texts, labels)
        """
        logger.info(f"Loading JSON data from {filepath}...")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("JSON file must contain a list of objects")
        
        texts = [item.get(text_key, '') for item in data]
        labels_raw = [item.get(label_key, 0) for item in data]
        
        # Normalize labels
        labels = np.array([1 if str(label).lower() in ['spam', '1', 'true'] else 0 
                          for label in labels_raw])
        
        logger.info(f"Loaded {len(texts)} samples")
        logger.info(f"Label distribution: {np.bincount(labels)}")
        
        return texts, labels
    
    @staticmethod
    def load_data(
        filepath: str,
        file_format: Optional[str] = None,
        **kwargs
    ) -> Tuple[List[str], np.ndarray]:
        """
        Load data with automatic format detection.
        
        Args:
            filepath: Path to data file
            file_format: Optional format override ('csv' or 'json')
            **kwargs: Additional arguments for specific loaders
            
        Returns:
            Tuple of (texts, labels)
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")
        
        # Determine format
        if file_format is None:
            file_format = filepath.suffix.lower().lstrip('.')
        
        if file_format == 'csv':
            return DataLoader.load_csv(str(filepath), **kwargs)
        elif file_format == 'json':
            return DataLoader.load_json(str(filepath), **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")


class TrainingPipeline:
    """
    Complete training pipeline for spam detection model.
    
    Orchestrates preprocessing, feature extraction, training,
    evaluation, and model persistence.
    """
    
    def __init__(
        self,
        preprocessor_config: Optional[dict] = None,
        feature_config: Optional[dict] = None,
        model_config: Optional[dict] = None
    ):
        """
        Initialize training pipeline.
        
        Args:
            preprocessor_config: Configuration for EmailPreprocessor
            feature_config: Configuration for TfidfExtractor
            model_config: Configuration for SpamDetector
        """
        # Default configurations
        self.preprocessor_config = preprocessor_config or {}
        self.feature_config = feature_config or {
            'max_features': 5000,
            'ngram_range': (1, 2),
            'min_df': 2,
            'max_df': 0.95
        }
        self.model_config = model_config or {'alpha': 1.0}
        
        # Initialize components
        self.preprocessor = EmailPreprocessor(**self.preprocessor_config)
        self.feature_extractor = TfidfExtractor(**self.feature_config)
        self.model = SpamDetector(**self.model_config)
        
        logger.info("Training pipeline initialized")
    
    def train(
        self,
        texts: List[str],
        labels: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42,
        save_dir: Optional[str] = None
    ) -> dict:
        """
        Execute complete training pipeline.
        
        Args:
            texts: Raw email texts
            labels: Binary labels (0: legitimate, 1: spam)
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            save_dir: Directory to save trained models (optional)
            
        Returns:
            Dictionary with training results and metrics
        """
        logger.info("="*60)
        logger.info("Starting Training Pipeline")
        logger.info("="*60)
        
        # Split data
        logger.info(f"Splitting data: {1-test_size:.0%} train, {test_size:.0%} test")
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        
        logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Preprocess
        logger.info("\nStep 1: Preprocessing texts...")
        X_train_clean = self.preprocessor.preprocess_batch(X_train, show_progress=True)
        X_test_clean = self.preprocessor.preprocess_batch(X_test, show_progress=True)
        
        # Feature extraction
        logger.info("\nStep 2: Extracting TF-IDF features...")
        X_train_features = self.feature_extractor.fit_transform(X_train_clean)
        X_test_features = self.feature_extractor.transform(X_test_clean)
        
        # Train model
        logger.info("\nStep 3: Training Naive Bayes classifier...")
        self.model.train(X_train_features, y_train)
        
        # Evaluate
        logger.info("\nStep 4: Evaluating model...")
        train_predictions = self.model.predict(X_train_features)
        test_predictions = self.model.predict(X_test_features)
        
        train_accuracy = np.mean(train_predictions == y_train)
        test_accuracy = np.mean(test_predictions == y_test)
        
        logger.info(f"Train accuracy: {train_accuracy:.4f}")
        logger.info(f"Test accuracy: {test_accuracy:.4f}")
        
        # Get spam indicators
        feature_names = self.feature_extractor.get_feature_names()
        spam_indicators = self.model.get_spam_indicators(feature_names, top_n=10)
        
        logger.info("\nTop spam indicators:")
        for i, (feature, score) in enumerate(spam_indicators, 1):
            logger.info(f"  {i}. {feature}: {score:.4f}")
        
        # Save models
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"\nStep 5: Saving models to {save_dir}...")
            
            self.model.save(save_dir / "spam_detector.pkl")
            self.feature_extractor.save(save_dir / "tfidf_vectorizer.pkl")
            
            # Save preprocessing config
            config = {
                'preprocessor': self.preprocessor_config,
                'feature_extractor': self.feature_config,
                'model': self.model_config
            }
            
            with open(save_dir / "config.json", 'w') as f:
                json.dump(config, f, indent=2)
            
            logger.info("Models saved successfully")
        
        logger.info("\n" + "="*60)
        logger.info("Training Pipeline Completed")
        logger.info("="*60)
        
        # Return results
        results = {
            'train_accuracy': float(train_accuracy),
            'test_accuracy': float(test_accuracy),
            'train_size': len(X_train),
            'test_size': len(X_test),
            'n_features': self.feature_extractor.get_vocabulary_size(),
            'top_spam_indicators': spam_indicators[:10]
        }
        
        return results


def main():
    """Main function for command-line execution."""
    parser = argparse.ArgumentParser(
        description='Train spam detection model on email data'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to training data file (CSV or JSON)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='../models/spam_detector',
        help='Directory to save trained models'
    )
    
    parser.add_argument(
        '--text-column',
        type=str,
        default='text',
        help='Name of text column in CSV (default: text)'
    )
    
    parser.add_argument(
        '--label-column',
        type=str,
        default='label',
        help='Name of label column in CSV (default: label)'
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Test set proportion (default: 0.2)'
    )
    
    parser.add_argument(
        '--max-features',
        type=int,
        default=5000,
        help='Maximum TF-IDF features (default: 5000)'
    )
    
    parser.add_argument(
        '--alpha',
        type=float,
        default=1.0,
        help='Naive Bayes smoothing parameter (default: 1.0)'
    )
    
    parser.add_argument(
        '--random-seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    try:
        # Load data
        logger.info("Loading data...")
        texts, labels = DataLoader.load_data(
            args.data,
            text_column=args.text_column,
            label_column=args.label_column
        )
        
        # Configure pipeline
        feature_config = {
            'max_features': args.max_features,
            'ngram_range': (1, 2),
            'min_df': 2,
            'max_df': 0.95
        }
        
        model_config = {'alpha': args.alpha}
        
        # Initialize and run pipeline
        pipeline = TrainingPipeline(
            feature_config=feature_config,
            model_config=model_config
        )
        
        results = pipeline.train(
            texts,
            labels,
            test_size=args.test_size,
            random_state=args.random_seed,
            save_dir=args.output
        )
        
        # Save results
        output_dir = Path(args.output)
        results_file = output_dir / "training_results.json"
        with open(results_file, 'w') as f:
            # Convert non-serializable items
            results_serializable = results.copy()
            results_serializable['top_spam_indicators'] = [
                {'feature': feat, 'score': float(score)} 
                for feat, score in results['top_spam_indicators']
            ]
            json.dump(results_serializable, f, indent=2)
        
        logger.info(f"\nTraining results saved to {results_file}")
        logger.info(f"\n✓ Training completed successfully!")
        logger.info(f"  Models saved to: {args.output}")
        logger.info(f"  Test accuracy: {results['test_accuracy']:.4f}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
