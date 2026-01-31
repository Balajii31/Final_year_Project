"""
Email Management System

A production-ready machine learning system for intelligent email processing
with spam detection using Naive Bayes classification.

Author: ML Engineering Team
Date: January 2026
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "ML Engineering Team"

# Import main components for easy access
from .preprocessing import EmailPreprocessor
from .feature_extraction import FeatureExtractor, TfidfExtractor, BagOfWordsExtractor
from .spam_model import SpamDetector, SpamPipeline
from .evaluate import ModelEvaluator

__all__ = [
    'EmailPreprocessor',
    'FeatureExtractor',
    'TfidfExtractor',
    'BagOfWordsExtractor',
    'SpamDetector',
    'SpamPipeline',
    'ModelEvaluator'
]
