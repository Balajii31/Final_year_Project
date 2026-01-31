"""
Interactive Email Spam Detector

Type or paste emails one at a time to classify them as spam or legitimate.
Run: python interactive_test.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector


def train_model():
    """Train model on sample data."""
    print("Loading spam detection model...")
    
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
        "Make $5000 per week working from home!",
        "Guaranteed approval! No credit check required!",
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
    ]
    
    texts = spam_samples + legitimate_samples
    labels = [1] * len(spam_samples) + [0] * len(legitimate_samples)
    
    # Initialize components
    preprocessor = EmailPreprocessor()
    extractor = TfidfExtractor(max_features=500, ngram_range=(1, 2))
    model = SpamDetector()
    
    # Train
    cleaned = preprocessor.preprocess_batch(texts)
    features = extractor.fit_transform(cleaned)
    model.train(features, labels)
    
    print("✓ Model ready!\n")
    return preprocessor, extractor, model


def classify_email(email_text, preprocessor, extractor, model):
    """Classify a single email."""
    cleaned = preprocessor.preprocess(email_text)
    features = extractor.transform([cleaned])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    return {
        'is_spam': bool(prediction),
        'spam_probability': probabilities[1],
        'confidence': max(probabilities)
    }


def main():
    """Interactive email testing."""
    print("=" * 70)
    print("Interactive Email Spam Detector")
    print("=" * 70)
    print()
    
    # Train model
    preprocessor, extractor, model = train_model()
    
    print("Instructions:")
    print("  - Type or paste an email and press Enter")
    print("  - Type 'quit' or 'exit' to stop")
    print("  - Type 'examples' to see test examples")
    print()
    print("-" * 70)
    print()
    
    while True:
        try:
            # Get user input
            print("Enter email text (or command):")
            email_text = input("> ").strip()
            
            # Check for exit commands
            if email_text.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye! 👋")
                break
            
            # Show examples
            if email_text.lower() == 'examples':
                print("\nExample emails to try:")
                print("  1. Win a FREE iPhone! Click here now!")
                print("  2. Can we schedule a meeting for tomorrow?")
                print("  3. URGENT: Verify your account immediately!")
                print("  4. Please review the attached document.")
                print()
                continue
            
            # Skip empty input
            if not email_text:
                print("(Empty input - please enter some text)\n")
                continue
            
            # Classify
            result = classify_email(email_text, preprocessor, extractor, model)
            
            # Display results
            print()
            print("-" * 70)
            if result['is_spam']:
                print("Result: 🚨 SPAM")
            else:
                print("Result: ✅ LEGITIMATE")
            
            print(f"Confidence: {result['confidence']:.1%}")
            print(f"Spam probability: {result['spam_probability']:.1%}")
            print("-" * 70)
            print()
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye! 👋")
            break
        except EOFError:
            print("\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()
