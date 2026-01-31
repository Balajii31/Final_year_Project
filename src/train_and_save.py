"""
Train and Save Spam Detection Model

This script trains a model and saves it for later use.
Run this once to create a trained model.

Usage: python train_and_save.py
"""

import sys
from pathlib import Path
import pickle

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector


def train_and_save():
    """Train model and save to disk."""
    
    print("=" * 70)
    print("Training Email Spam Detection Model")
    print("=" * 70)
    print()
    
    # Training data
    print("Step 1: Preparing training data...")
    spam_samples = [
        "Win FREE money! Click now to claim your prize!!!",
        "Congratulations! You've won $1,000,000 dollars!",
        "Get rich quick! Make money from home!!!",
        "URGENT: Your account needs verification NOW!",
        "Limited time offer! Buy now with 90% discount!!!",
        "Weight loss miracle! Lose 30 pounds fast!",
        "Click here for a free iPhone! Act now!",
        "You have been selected for a special prize!",
        "Make $5000 per week working from home!",
        "Guaranteed approval! No credit check required!",
        "FREE vacation! Book now and save 90%!",
        "Your lucky day! Claim your prize immediately!",
        "Lose weight fast without exercise or diet!",
        "Make money online! No skills required!",
        "Act now! Limited time special offer!",
    ]
    
    legitimate_samples = [
        "Hi, the meeting has been scheduled for tomorrow at 10 AM.",
        "Please review the attached report by Friday.",
        "Your package has been shipped and will arrive Thursday.",
        "Can you send me the latest version of the document?",
        "Thanks for your help with the project last week.",
        "Reminder: Team meeting at 2 PM in conference room B.",
        "The quarterly review is scheduled for next Monday.",
        "Please confirm your attendance for the training session.",
        "Let me know if you have any questions about the proposal.",
        "I've updated the spreadsheet with the latest figures.",
        "Your flight booking has been confirmed for next week.",
        "Please find the invoice attached for your review.",
        "The project deadline has been extended to next month.",
        "Thank you for your prompt response to my query.",
        "Looking forward to our meeting on Tuesday.",
    ]
    
    texts = spam_samples + legitimate_samples
    labels = [1] * len(spam_samples) + [0] * len(legitimate_samples)
    
    print(f"✓ Loaded {len(texts)} training samples")
    print(f"  - Spam: {len(spam_samples)}")
    print(f"  - Legitimate: {len(legitimate_samples)}")
    print()
    
    # Step 2: Initialize components
    print("Step 2: Initializing components...")
    preprocessor = EmailPreprocessor()
    extractor = TfidfExtractor(max_features=1000, ngram_range=(1, 2))
    model = SpamDetector(alpha=1.0)
    print("✓ Components initialized")
    print()
    
    # Step 3: Preprocess
    print("Step 3: Preprocessing emails...")
    cleaned_texts = preprocessor.preprocess_batch(texts)
    print(f"✓ Preprocessed {len(cleaned_texts)} emails")
    print()
    
    # Step 4: Extract features
    print("Step 4: Extracting TF-IDF features...")
    features = extractor.fit_transform(cleaned_texts)
    print(f"✓ Feature matrix shape: {features.shape}")
    print()
    
    # Step 5: Train model
    print("Step 5: Training Naive Bayes classifier...")
    model.train(features, labels)
    print("✓ Model trained successfully")
    print()
    
    # Step 6: Save models
    print("Step 6: Saving trained model...")
    models_dir = Path(__file__).parent.parent / 'models' / 'web_app'
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = models_dir / 'spam_detector.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Model saved: {model_path}")
    
    # Save vectorizer
    vectorizer_path = models_dir / 'tfidf_vectorizer.pkl'
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(extractor, f)
    print(f"✓ Vectorizer saved: {vectorizer_path}")
    
    # Save preprocessor
    preprocessor_path = models_dir / 'preprocessor.pkl'
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"✓ Preprocessor saved: {preprocessor_path}")
    print()
    
    # Test the saved model
    print("Step 7: Testing saved model...")
    with open(model_path, 'rb') as f:
        loaded_model = pickle.load(f)
    with open(vectorizer_path, 'rb') as f:
        loaded_vectorizer = pickle.load(f)
    with open(preprocessor_path, 'rb') as f:
        loaded_preprocessor = pickle.load(f)
    
    test_email = "Win FREE iPhone! Click now!!!"
    cleaned = loaded_preprocessor.preprocess(test_email)
    test_features = loaded_vectorizer.transform([cleaned])
    prediction = loaded_model.predict(test_features)[0]
    print(f"✓ Test prediction: {'SPAM' if prediction == 1 else 'LEGITIMATE'}")
    print()
    
    print("=" * 70)
    print("Training Complete! Model saved to:")
    print(f"  {models_dir}")
    print()
    print("Files created:")
    print("  - spam_detector.pkl")
    print("  - tfidf_vectorizer.pkl")
    print("  - preprocessor.pkl")
    print()
    print("Next: Run the web app with 'python web_app.py'")
    print("=" * 70)


if __name__ == "__main__":
    train_and_save()
