"""
Model Evaluation Module

This module provides comprehensive evaluation utilities for the spam detection model,
including metrics calculation, confusion matrix generation, and visualization support.

Metrics:
- Accuracy: Overall correctness
- Precision: Spam detection precision (minimize false positives)
- Recall: Spam detection recall (minimize false negatives)
- F1-Score: Harmonic mean of precision and recall
- Confusion Matrix: Detailed classification breakdown

Author: ML Engineering Team
Date: January 2026
"""

import argparse
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import EmailPreprocessor
from feature_extraction import FeatureExtractor
from spam_model import SpamDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation toolkit.
    
    Calculates various performance metrics and provides visualization utilities
    for understanding model behavior on spam detection tasks.
    """
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Initialize evaluator.
        
        Args:
            class_names: Names for classes (default: ['Legitimate', 'Spam'])
        """
        self.class_names = class_names or ['Legitimate', 'Spam']
    
    def calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Calculate comprehensive classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional, for AUC-ROC)
            
        Returns:
            Dictionary of metric name to value
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # Add AUC-ROC if probabilities provided
        if y_proba is not None:
            try:
                # Use probability of spam class
                if y_proba.ndim > 1:
                    y_proba_spam = y_proba[:, 1]
                else:
                    y_proba_spam = y_proba
                
                metrics['roc_auc'] = roc_auc_score(y_true, y_proba_spam)
            except Exception as e:
                logger.warning(f"Could not calculate ROC-AUC: {e}")
        
        return metrics
    
    def get_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> np.ndarray:
        """
        Calculate confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Confusion matrix [[TN, FP], [FN, TP]]
        """
        return confusion_matrix(y_true, y_pred)
    
    def print_confusion_matrix(
        self,
        cm: np.ndarray,
        normalize: bool = False
    ):
        """
        Print formatted confusion matrix.
        
        Args:
            cm: Confusion matrix
            normalize: Whether to show normalized values
        """
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'
        
        print("\n" + "="*50)
        print("Confusion Matrix")
        print("="*50)
        print(f"\n{'':>15} {'Predicted':>25}")
        print(f"{'':>15} {self.class_names[0]:>12} {self.class_names[1]:>12}")
        print("-"*50)
        
        for i, true_label in enumerate(self.class_names):
            print(f"{'Actual':>8} {true_label:>6}", end="")
            for j in range(len(self.class_names)):
                if normalize:
                    print(f" {cm[i, j]:>11.2%}", end="")
                else:
                    print(f" {cm[i, j]:>12d}", end="")
            print()
        print("="*50)
        
        # Calculate derived metrics
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\nBreakdown:")
        print(f"  True Negatives (TN):  {tn:>6d} - Correctly identified legitimate emails")
        print(f"  False Positives (FP): {fp:>6d} - Legitimate marked as spam (Type I error)")
        print(f"  False Negatives (FN): {fn:>6d} - Spam marked as legitimate (Type II error)")
        print(f"  True Positives (TP):  {tp:>6d} - Correctly identified spam emails")
    
    def print_metrics(self, metrics: Dict[str, float]):
        """
        Print formatted metrics.
        
        Args:
            metrics: Dictionary of metric name to value
        """
        print("\n" + "="*50)
        print("Classification Metrics")
        print("="*50)
        
        metric_descriptions = {
            'accuracy': 'Overall correctness',
            'precision': 'Spam precision (TP / (TP + FP))',
            'recall': 'Spam recall (TP / (TP + FN))',
            'f1_score': 'Harmonic mean of precision & recall',
            'roc_auc': 'Area under ROC curve'
        }
        
        for metric, value in metrics.items():
            description = metric_descriptions.get(metric, '')
            metric_display = metric.replace('_', ' ').title()
            print(f"{metric_display:>12}: {value:>6.4f}  - {description}")
        
        print("="*50)
    
    def print_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ):
        """
        Print detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        print("\n" + "="*50)
        print("Detailed Classification Report")
        print("="*50)
        
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            digits=4
        )
        
        print(report)
    
    def analyze_errors(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        texts: Optional[List[str]] = None,
        top_n: int = 5
    ) -> Dict[str, List]:
        """
        Analyze misclassified examples.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            texts: Original texts (optional)
            top_n: Number of examples to show per error type
            
        Returns:
            Dictionary with false positive and false negative examples
        """
        # Find errors
        false_positives = np.where((y_true == 0) & (y_pred == 1))[0]
        false_negatives = np.where((y_true == 1) & (y_pred == 0))[0]
        
        errors = {
            'false_positives': false_positives.tolist()[:top_n],
            'false_negatives': false_negatives.tolist()[:top_n],
            'total_fp': len(false_positives),
            'total_fn': len(false_negatives)
        }
        
        # Add text examples if provided
        if texts:
            errors['fp_examples'] = [texts[i] for i in errors['false_positives']]
            errors['fn_examples'] = [texts[i] for i in errors['false_negatives']]
        
        return errors
    
    def print_error_analysis(self, errors: Dict):
        """
        Print error analysis.
        
        Args:
            errors: Dictionary from analyze_errors
        """
        print("\n" + "="*50)
        print("Error Analysis")
        print("="*50)
        
        print(f"\nTotal False Positives: {errors['total_fp']}")
        print(f"Total False Negatives: {errors['total_fn']}")
        
        if 'fp_examples' in errors and errors['fp_examples']:
            print(f"\nSample False Positives (Legitimate marked as Spam):")
            for i, text in enumerate(errors['fp_examples'], 1):
                preview = text[:100] + "..." if len(text) > 100 else text
                print(f"  {i}. {preview}")
        
        if 'fn_examples' in errors and errors['fn_examples']:
            print(f"\nSample False Negatives (Spam marked as Legitimate):")
            for i, text in enumerate(errors['fn_examples'], 1):
                preview = text[:100] + "..." if len(text) > 100 else text
                print(f"  {i}. {preview}")
        
        print("="*50)
    
    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        texts: Optional[List[str]] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Complete model evaluation.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            texts: Original texts (optional, for error analysis)
            verbose: Whether to print results
            
        Returns:
            Dictionary with all evaluation results
        """
        # Calculate metrics
        metrics = self.calculate_metrics(y_true, y_pred, y_proba)
        
        # Get confusion matrix
        cm = self.get_confusion_matrix(y_true, y_pred)
        
        # Analyze errors
        errors = self.analyze_errors(y_true, y_pred, texts)
        
        # Print results if verbose
        if verbose:
            self.print_metrics(metrics)
            self.print_confusion_matrix(cm)
            self.print_classification_report(y_true, y_pred)
            
            if texts:
                self.print_error_analysis(errors)
        
        # Compile results
        results = {
            'metrics': metrics,
            'confusion_matrix': cm.tolist(),
            'errors': {
                'total_fp': errors['total_fp'],
                'total_fn': errors['total_fn']
            }
        }
        
        return results


def load_model_and_vectorizer(model_dir: str) -> Tuple[SpamDetector, FeatureExtractor, dict]:
    """
    Load trained model and vectorizer.
    
    Args:
        model_dir: Directory containing saved model files
        
    Returns:
        Tuple of (model, vectorizer, config)
    """
    model_dir = Path(model_dir)
    
    # Load model
    model_path = model_dir / "spam_detector.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = SpamDetector.load(model_path)
    
    # Load vectorizer
    vectorizer_path = model_dir / "tfidf_vectorizer.pkl"
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Vectorizer not found: {vectorizer_path}")
    vectorizer = FeatureExtractor.load(vectorizer_path)
    
    # Load config
    config_path = model_dir / "config.json"
    config = {}
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    logger.info(f"Model and vectorizer loaded from {model_dir}")
    
    return model, vectorizer, config


def main():
    """Main function for command-line execution."""
    parser = argparse.ArgumentParser(
        description='Evaluate spam detection model'
    )
    
    parser.add_argument(
        '--model-dir',
        type=str,
        required=True,
        help='Directory containing trained model'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to test data file (CSV or JSON)'
    )
    
    parser.add_argument(
        '--text-column',
        type=str,
        default='text',
        help='Name of text column in CSV'
    )
    
    parser.add_argument(
        '--label-column',
        type=str,
        default='label',
        help='Name of label column in CSV'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Path to save evaluation results (JSON)'
    )
    
    args = parser.parse_args()
    
    try:
        # Load model and vectorizer
        logger.info("Loading model and vectorizer...")
        model, vectorizer, config = load_model_and_vectorizer(args.model_dir)
        
        # Load preprocessor
        preprocessor_config = config.get('preprocessor', {})
        preprocessor = EmailPreprocessor(**preprocessor_config)
        
        # Load test data
        logger.info("Loading test data...")
        from train import DataLoader
        texts, labels = DataLoader.load_data(
            args.data,
            text_column=args.text_column,
            label_column=args.label_column
        )
        
        # Preprocess
        logger.info("Preprocessing texts...")
        texts_clean = preprocessor.preprocess_batch(texts, show_progress=True)
        
        # Extract features
        logger.info("Extracting features...")
        features = vectorizer.transform(texts_clean)
        
        # Make predictions
        logger.info("Making predictions...")
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)
        
        # Evaluate
        logger.info("\nEvaluating model performance...")
        evaluator = ModelEvaluator()
        results = evaluator.evaluate_model(
            labels,
            predictions,
            probabilities,
            texts=texts,
            verbose=True
        )
        
        # Save results
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            logger.info(f"\nEvaluation results saved to {output_path}")
        
        logger.info("\n✓ Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
