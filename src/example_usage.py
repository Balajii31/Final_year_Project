"""
Complete Example: Email Spam Detection Workflow

This script demonstrates the complete workflow from data loading
to model training and evaluation.

Usage: python example_usage.py
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector
from evaluate import ModelEvaluator


def main():
    """Demonstrate complete spam detection workflow."""
    
    print("="*70)
    print("Email Spam Detection - Complete Example")
    print("="*70)
    print()
    
    # ========== 1. Prepare Sample Data ==========
    print("Step 1: Preparing sample data...")
    print("-" * 70)
    
    sample_data = {
        'spam': [
            "Congratulations! You've won $1,000,000! Click here to claim now!",
            "Get rich quick! Make money from home with this amazing offer!!!",
            "FREE! Limited time offer! Buy now and get 90% discount!!!",
            "URGENT: Your account needs verification. Send password immediately!",
            "You have been selected for a special prize. Act now!",
            "Weight loss miracle! Lose 30 pounds in 10 days guaranteed!",
            "Make $5000 per week working from home! No experience needed!",
            "Click here to claim your inheritance of $10 million dollars!",
        ],
        'legitimate': [
            "Hi, the meeting has been scheduled for tomorrow at 10 AM.",
            "Please review the attached report and send your feedback by Friday.",
            "Your package has been shipped and will arrive on Thursday.",
            "Thank you for your purchase. Order confirmation #12345 attached.",
            "Reminder: Your dentist appointment is on Wednesday at 2 PM.",
            "The project deadline has been extended to next week.",
            "Your flight booking is confirmed. Departure at 8:30 AM.",
            "Can we schedule a call this week to discuss the proposal?",
        ]
    }
    
    # Combine data
    all_emails = sample_data['spam'] + sample_data['legitimate']
    all_labels = np.array([1] * len(sample_data['spam']) + [0] * len(sample_data['legitimate']))
    
    print(f"✓ Loaded {len(all_emails)} emails")
    print(f"  - Spam: {sum(all_labels)} emails")
    print(f"  - Legitimate: {len(all_labels) - sum(all_labels)} emails")
    print()
    
    # ========== 2. Text Preprocessing ==========
    print("Step 2: Preprocessing emails...")
    print("-" * 70)
    
    preprocessor = EmailPreprocessor(
        remove_stopwords=True,
        lowercase=True,
        remove_numbers=True,
        remove_punctuation=True
    )
    
    # Show example preprocessing
    example_idx = 0
    print(f"Example - Original email:")
    print(f"  {all_emails[example_idx][:80]}...")
    
    cleaned_emails = preprocessor.preprocess_batch(all_emails)
    
    print(f"\nExample - Preprocessed email:")
    print(f"  {cleaned_emails[example_idx][:80]}...")
    print()
    print(f"✓ Preprocessed {len(cleaned_emails)} emails")
    print()
    
    # ========== 3. Feature Extraction ==========
    print("Step 3: Extracting TF-IDF features...")
    print("-" * 70)
    
    extractor = TfidfExtractor(
        max_features=200,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95
    )
    
    features = extractor.fit_transform(cleaned_emails)
    
    print(f"✓ Feature matrix shape: {features.shape}")
    print(f"  - Samples: {features.shape[0]}")
    print(f"  - Features: {features.shape[1]}")
    print(f"  - Sparsity: {(1.0 - features.nnz / (features.shape[0] * features.shape[1])) * 100:.1f}%")
    print()
    
    # Show top features for first spam email
    print("Top features for first spam email:")
    top_features = extractor.get_top_features(features[0], top_n=5)
    for i, (feature, weight) in enumerate(top_features, 1):
        print(f"  {i}. {feature}: {weight:.3f}")
    print()
    
    # ========== 4. Model Training ==========
    print("Step 4: Training Naive Bayes classifier...")
    print("-" * 70)
    
    model = SpamDetector(alpha=1.0, fit_prior=True)
    model.train(features, all_labels)
    
    print(f"✓ Model trained successfully")
    print(f"  - Algorithm: Multinomial Naive Bayes")
    print(f"  - Features used: {model.model.n_features_in_}")
    print(f"  - Classes: {model.classes_.tolist()}")
    print()
    
    # ========== 5. Model Evaluation ==========
    print("Step 5: Evaluating model performance...")
    print("-" * 70)
    
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    
    evaluator = ModelEvaluator()
    metrics = evaluator.calculate_metrics(all_labels, predictions, probabilities)
    
    print("Classification Metrics:")
    for metric, value in metrics.items():
        metric_name = metric.replace('_', ' ').title()
        print(f"  {metric_name:15}: {value:.4f} ({value*100:.2f}%)")
    print()
    
    # Confusion matrix
    cm = evaluator.get_confusion_matrix(all_labels, predictions)
    print("Confusion Matrix:")
    print(f"  True Negatives (Correct Legitimate):  {cm[0, 0]}")
    print(f"  False Positives (Legit as Spam):      {cm[0, 1]}")
    print(f"  False Negatives (Spam as Legit):      {cm[1, 0]}")
    print(f"  True Positives (Correct Spam):        {cm[1, 1]}")
    print()
    
    # ========== 6. Feature Importance ==========
    print("Step 6: Analyzing feature importance...")
    print("-" * 70)
    
    feature_names = extractor.get_feature_names()
    spam_indicators = model.get_spam_indicators(feature_names, top_n=10)
    
    print("Top Spam Indicators:")
    for i, (feature, score) in enumerate(spam_indicators, 1):
        print(f"  {i:2}. {feature:20} (score: {score:.3f})")
    print()
    
    legit_indicators = model.get_legitimate_indicators(feature_names, top_n=10)
    print("Top Legitimate Indicators:")
    for i, (feature, score) in enumerate(legit_indicators, 1):
        print(f"  {i:2}. {feature:20} (score: {score:.3f})")
    print()
    
    # ========== 7. Test on New Emails ==========
    print("Step 7: Testing on new emails...")
    print("-" * 70)
    
    test_emails = [
        "Win a FREE iPhone today! Limited offer! Click here now!!!",
        "The quarterly meeting is scheduled for next Monday at 3 PM.",
        "Congratulations! You've been selected for a $5000 prize!",
        "Please send me the latest version of the project documentation."
    ]
    
    print("Testing new emails:\n")
    for i, email in enumerate(test_emails, 1):
        # Preprocess and predict
        cleaned = preprocessor.preprocess(email)
        email_features = extractor.transform([cleaned])
        prediction = model.predict(email_features)[0]
        proba = model.predict_proba(email_features)[0]
        
        # Display results
        label = "🚨 SPAM" if prediction == 1 else "✅ LEGITIMATE"
        confidence = proba[1] if prediction == 1 else proba[0]
        
        print(f"Email {i}:")
        print(f"  Text: {email[:60]}...")
        print(f"  Classification: {label}")
        print(f"  Confidence: {confidence:.2%}")
        print(f"  Spam Probability: {proba[1]:.2%}")
        print()
    
    # ========== 8. Save Models ==========
    print("Step 8: Saving trained models...")
    print("-" * 70)
    
    # Create temporary directory for demonstration
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = Path(tmpdir) / "demo_model"
        save_dir.mkdir(exist_ok=True)
        
        model.save(save_dir / "spam_detector.pkl")
        extractor.save(save_dir / "tfidf_vectorizer.pkl")
        
        print(f"✓ Models saved to: {save_dir}")
        print(f"  - spam_detector.pkl")
        print(f"  - tfidf_vectorizer.pkl")
        print()
        
        # Demonstrate loading
        print("Step 9: Loading saved models...")
        print("-" * 70)
        
        loaded_model = SpamDetector.load(save_dir / "spam_detector.pkl")
        loaded_extractor = TfidfExtractor.load(save_dir / "tfidf_vectorizer.pkl")
        
        print(f"✓ Models loaded successfully")
        print()
        
        # Verify loaded models work
        test_text = "Free money! Click now!"
        test_clean = preprocessor.preprocess(test_text)
        test_feat = loaded_extractor.transform([test_clean])
        test_pred = loaded_model.predict(test_feat)[0]
        
        print("Verification test:")
        print(f"  Test email: {test_text}")
        print(f"  Prediction: {'SPAM' if test_pred == 1 else 'LEGITIMATE'}")
        print(f"  ✓ Loaded models work correctly")
    
    # ========== Summary ==========
    print()
    print("="*70)
    print("Workflow Complete!")
    print("="*70)
    print()
    print("Summary:")
    print(f"  ✓ Preprocessed {len(all_emails)} emails")
    print(f"  ✓ Extracted {features.shape[1]} TF-IDF features")
    print(f"  ✓ Trained Naive Bayes classifier")
    print(f"  ✓ Achieved {metrics['accuracy']:.1%} accuracy")
    print(f"  ✓ Tested on {len(test_emails)} new emails")
    print(f"  ✓ Successfully saved and loaded models")
    print()
    print("Next Steps:")
    print("  1. Train on your own dataset using train.py")
    print("  2. Evaluate with evaluate.py")
    print("  3. Integrate into your application")
    print("  4. Extend with additional NLP features")
    print()
    print("For more information, see README.md and QUICKSTART.md")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
