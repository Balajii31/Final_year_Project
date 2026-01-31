"""
Web Interface for Email Spam Detection

A simple Flask web application to classify emails as spam or legitimate.
Enter email text in the browser and get instant results.

Usage:
    1. First run: python train_and_save.py
    2. Then run: python web_app.py
    3. Open browser: http://localhost:5000

Requirements:
    pip install flask

Author: ML Engineering Team
"""

import sys
from pathlib import Path
import pickle
from flask import Flask, render_template, request, jsonify

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Initialize Flask app
app = Flask(__name__)

# Global variables for model components
model = None
vectorizer = None
preprocessor = None


def load_models():
    """Load trained models from disk."""
    global model, vectorizer, preprocessor
    
    models_dir = Path(__file__).parent.parent / 'models' / 'web_app'
    
    print("Loading trained models...")
    
    # Check if models exist
    model_path = models_dir / 'spam_detector.pkl'
    vectorizer_path = models_dir / 'tfidf_vectorizer.pkl'
    preprocessor_path = models_dir / 'preprocessor.pkl'
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}\n"
            "Please run 'python train_and_save.py' first to train and save the model."
        )
    
    # Load models
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"✓ Model loaded from {model_path}")
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    print(f"✓ Vectorizer loaded from {vectorizer_path}")
    
    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)
    print(f"✓ Preprocessor loaded from {preprocessor_path}")
    
    print("All models loaded successfully!\n")


def classify_email(email_text):
    """Classify an email as spam or legitimate."""
    # Preprocess
    cleaned = preprocessor.preprocess(email_text)
    
    # Extract features
    features = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    return {
        'is_spam': bool(prediction),
        'classification': 'SPAM' if prediction == 1 else 'LEGITIMATE',
        'spam_probability': float(probabilities[1]),
        'legitimate_probability': float(probabilities[0]),
        'confidence': float(max(probabilities))
    }


@app.route('/')
def index():
    """Home page with email input form."""
    return render_template('index.html')


@app.route('/classify', methods=['POST'])
def classify():
    """API endpoint to classify email."""
    try:
        data = request.get_json()
        email_text = data.get('email_text', '').strip()
        
        if not email_text:
            return jsonify({'error': 'Please enter some email text'}), 400
        
        # Classify
        result = classify_email(email_text)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Load models on startup
    try:
        load_models()
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}\n")
        sys.exit(1)
    
    print("=" * 70)
    print("Email Spam Detection Web App")
    print("=" * 70)
    print()
    print("Starting server...")
    print("Open your browser and go to: http://localhost:5000")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 70)
    print()
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
