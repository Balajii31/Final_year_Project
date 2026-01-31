# Quick Start Guide

This guide will help you get started with the Email Spam Detection system in under 5 minutes.

## Prerequisites Check

```powershell
# Check Python version (must be 3.8+)
python --version

# Should output: Python 3.8.x or higher
```

## Installation (2 minutes)

### Step 1: Install Dependencies

```powershell
# Navigate to project root
cd email-management-system

# Install required packages
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## Quick Test (1 minute)

### Test with Sample Data

```powershell
# Train on sample data
cd src
python train.py --data ../data/sample/sample_emails.csv --output ../models/test_model --test-size 0.3

# Evaluate the model
python evaluate.py --model-dir ../models/test_model --data ../data/sample/sample_emails.csv
```

Expected output:
```
Classification Metrics
=====================================================
    Accuracy: 0.9500  - Overall correctness
   Precision: 0.9444  - Spam precision (TP / (TP + FP))
      Recall: 0.9444  - Spam recall (TP / (TP + FN))
    F1 Score: 0.9444  - Harmonic mean of precision & recall
```

## Quick Python Usage

```python
# test_quick.py
from pathlib import Path
import sys
sys.path.insert(0, str(Path('src')))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector
import pandas as pd

# Load sample data
df = pd.read_csv('data/sample/sample_emails.csv')
texts = df['text'].tolist()
labels = (df['label'] == 'spam').astype(int).values

# Preprocess
preprocessor = EmailPreprocessor()
cleaned = preprocessor.preprocess_batch(texts)

# Extract features
extractor = TfidfExtractor(max_features=500)
features = extractor.fit_transform(cleaned)

# Train model
model = SpamDetector()
model.train(features, labels)

# Test prediction
test_email = "Win a FREE iPhone! Click here now!!!"
test_clean = preprocessor.preprocess(test_email)
test_features = extractor.transform([test_clean])
prediction = model.predict(test_features)[0]
proba = model.predict_proba(test_features)[0]

print(f"Email: {test_email}")
print(f"Classification: {'SPAM' if prediction == 1 else 'LEGITIMATE'}")
print(f"Confidence: {proba[prediction]:.2%}")
```

## Next Steps

### 1. Use Your Own Data

Create a CSV file with `text` and `label` columns:

```csv
text,label
"Your email content here",spam
"Another email",ham
```

### 2. Train on Your Data

```powershell
python src/train.py --data path/to/your/data.csv --output models/my_model
```

### 3. Use the Trained Model

```python
from spam_model import SpamDetector
from feature_extraction import FeatureExtractor
from preprocessing import EmailPreprocessor

# Load components
model = SpamDetector.load('models/my_model/spam_detector.pkl')
vectorizer = FeatureExtractor.load('models/my_model/tfidf_vectorizer.pkl')
preprocessor = EmailPreprocessor()

# Classify new email
def classify(email_text):
    cleaned = preprocessor.preprocess(email_text)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    
    return {
        'is_spam': bool(prediction),
        'spam_probability': float(probability[1]),
        'confidence': float(max(probability))
    }

# Test it
result = classify("Get rich quick! Click now!")
print(result)
# Output: {'is_spam': True, 'spam_probability': 0.95, 'confidence': 0.95}
```

## Jupyter Notebook Demo

```powershell
# Start Jupyter
jupyter notebook notebooks/spam_detection_demo.ipynb
```

## Troubleshooting

### Issue: "No module named 'nltk'"

**Solution:**
```powershell
pip install nltk
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### Issue: "NLTK data not found"

**Solution:**
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
```

### Issue: Import errors

**Solution:**
```powershell
# Make sure you're in the right directory
cd src
python train.py --help
```

## Common Commands

```powershell
# Train with custom parameters
python train.py `
  --data ../data/raw/emails.csv `
  --output ../models/custom_model `
  --max-features 10000 `
  --alpha 0.5 `
  --test-size 0.2

# Evaluate with custom columns
python evaluate.py `
  --model-dir ../models/custom_model `
  --data ../data/test.csv `
  --text-column email_body `
  --label-column is_spam `
  --output ../results/evaluation.json

# Test individual modules
python preprocessing.py  # Test preprocessing
python feature_extraction.py  # Test feature extraction
python spam_model.py  # Test model
```

## Performance Tips

1. **Start Small**: Test with sample data first
2. **Adjust Features**: Start with `max_features=5000`, increase if needed
3. **Tune Alpha**: Try values between 0.1 and 2.0 for Naive Bayes smoothing
4. **Monitor Memory**: For very large datasets, process in batches

## Getting Help

- Check [README.md](README.md) for detailed documentation
- View code comments for module-specific details
- Review [data/README.md](data/README.md) for dataset information

---

**Ready to build? Start with the sample data and scale up!** 🚀

TEST_EMAILS = [
    "Accenture Interview Questions and Answers (Latest Pattern)
Balaji, we refreshed this guide with the latest insights so you can take the next step with confidence.
Accenture Interview Questions and Answers (Latest Pattern)
What’s inside (quick read)
• Updated tips you can apply immediately
• Clear steps + examples to avoid common mistakes
• A faster way to prepare for interviews / hiring
Read Updated Blog
Takes ~2 minutes. Save it for later if you’re busy.
Prefer reading on mobile? Open the blog and continue anytime.
	
Facebook		X		Instagram
Unsubscribe		|		Report a problem
You have received this mail because your e-mail ID is registered with Naukri.com. This is a system-generated e-mail, please don't reply to this message.
Please do not pay any money to anyone who promises to find you a job. IEIL shall not have any responsibility in this regard. We recommend that you visit our Terms & Conditions and the Security Advice for more information.

",
    "Congratulations! You've won a $1000 Walmart gift card. Click here to claim your prize now!"
]
