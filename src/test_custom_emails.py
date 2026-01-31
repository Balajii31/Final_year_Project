"""
Quick Test Script for Custom Emails

Replace the emails in the TEST_EMAILS list with your own test cases.
Run: python test_custom_emails.py
"""

import sys
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector


# ============================================================
# YOUR TEST EMAILS HERE - Replace with your own test cases
# ============================================================
TEST_EMAILS = [
    # Add your test emails here
    "Congratulations! You've won a FREE iPhone! Click here to claim now!",
    "Hi John, can we schedule a meeting for next Tuesday at 2 PM?",
    "URGENT: Your bank account needs verification. Reply with your password.",
    "The project report is attached. Please review and send feedback.",
    "Make $5000 per week from home! No experience needed!!!",
    "Reminder: Team lunch tomorrow at noon in the conference room.",
    "Limited time offer! 90% discount on all products! Buy now!",
    "Please find the invoice for last month's services attached.",
]


def quick_train_model():
    """Train a quick model on sample data."""
    print("Training quick model on sample data...")
    print("-" * 70)
    
    # Sample training data
    spam_samples = [
        "Win FREE money! Click now to claim your prize!!!",
        "Congratulations! You've won $1,000,000 dollars!",
        "Get rich quick! Make money from home!!!",
        "URGENT: Your account needs verification NOW!",
        "Limited time offer! Buy now with 90% discount!!!",
        "Weight loss miracle! Lose 30 pounds fast!",
        "Click here for a free iPhone! Act now!",
        "You have been selected for a special prize!",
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
    ]
    
    # Combine and create labels
    texts = spam_samples + legitimate_samples
    labels = [1] * len(spam_samples) + [0] * len(legitimate_samples)
    
    # Preprocess
    preprocessor = EmailPreprocessor()
    cleaned = preprocessor.preprocess_batch(texts)
    
    # Extract features
    extractor = TfidfExtractor(max_features=500, ngram_range=(1, 2))
    features = extractor.fit_transform(cleaned)
    
    # Train model
    model = SpamDetector()
    model.train(features, labels)
    
    print(f"✓ Model trained on {len(texts)} samples")
    print()
    
    return preprocessor, extractor, model


def classify_email(email_text, preprocessor, extractor, model):
    """Classify a single email."""
    # Preprocess
    cleaned = preprocessor.preprocess(email_text)
    
    # Extract features
    features = extractor.transform([cleaned])
    
    # Predict
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    return {
        'is_spam': bool(prediction),
        'spam_probability': probabilities[1],
        'legitimate_probability': probabilities[0],
        'confidence': max(probabilities)
    }


def main():
    """Main test function."""
    print("=" * 70)
    print("Custom Email Spam Detection Test")
    print("=" * 70)
    print()
    
    # Train model
    preprocessor, extractor, model = quick_train_model()
    
    # Test emails
    print("Testing Your Custom Emails")
    print("=" * 70)
    print()
    
    for i, email in enumerate(TEST_EMAILS, 1):
        result = classify_email(email, preprocessor, extractor, model)
        
        # Display results
        print(f"Email {i}:")
        print(f"  Text: {email[:60]}{'...' if len(email) > 60 else ''}")
        
        if result['is_spam']:
            print(f"  Classification: 🚨 SPAM")
        else:
            print(f"  Classification: ✅ LEGITIMATE")
        
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Spam Probability: {result['spam_probability']:.2%}")
        print(f"  Legitimate Probability: {result['legitimate_probability']:.2%}")
        print()
    
    # Summary
    spam_count = sum(1 for email in TEST_EMAILS 
                     if classify_email(email, preprocessor, extractor, model)['is_spam'])
    legit_count = len(TEST_EMAILS) - spam_count
    
    print("=" * 70)
    print(f"Summary: {spam_count} spam, {legit_count} legitimate out of {len(TEST_EMAILS)} emails")
    print("=" * 70)
    print()
    print("💡 To test more emails:")
    print("   1. Edit the TEST_EMAILS list at the top of this file")
    print("   2. Run: python test_custom_emails.py")
    print()


if __name__ == "__main__":
    main()
