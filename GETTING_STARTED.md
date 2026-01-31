# Getting Started Checklist

Follow this checklist to get your Email Management System up and running.

## ☐ Step 1: Verify Installation

### Check Python Version
```powershell
python --version
# Should show: Python 3.8.x or higher
```

If Python is not installed or version is too old:
- Download from: https://www.python.org/downloads/
- Install Python 3.8 or higher
- Make sure to check "Add Python to PATH" during installation

---

## ☐ Step 2: Install Dependencies

```powershell
# Navigate to project directory
cd "c:\Users\Balaji G\Try-new\email-management-system"

# Install all required packages
pip install -r requirements.txt

# This will install:
# - numpy, pandas, scikit-learn (ML libraries)
# - nltk (NLP library)
# - tqdm (progress bars)
# - matplotlib, seaborn (visualization)
# - jupyter (notebooks)
```

**Expected Output:**
```
Successfully installed numpy-1.x.x pandas-2.x.x scikit-learn-1.x.x ...
```

---

## ☐ Step 3: Download NLTK Data

```powershell
# Download required NLTK datasets
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

**Expected Output:**
```
[nltk_data] Downloading package stopwords to ...
[nltk_data] Downloading package punkt to ...
```

---

## ☐ Step 4: Run System Tests

```powershell
# Navigate to src directory
cd src

# Run comprehensive test suite
python test_system.py
```

**Expected Output:**
```
Testing preprocessing module...
  ✓ Preprocessing module works correctly

Testing feature extraction module...
  ✓ Feature extraction module works correctly

Testing spam model module...
  ✓ Spam model module works correctly

...

🎉 All tests passed! The system is working correctly.
```

---

## ☐ Step 5: Run Example Demo

```powershell
# Still in src directory
python example_usage.py
```

**Expected Output:**
```
Email Spam Detection - Complete Example
======================================================================

Step 1: Preparing sample data...
✓ Loaded 16 emails

Step 2: Preprocessing emails...
✓ Preprocessed 16 emails

...

Workflow Complete!
```

---

## ☐ Step 6: Train on Sample Data

```powershell
# Train on the provided sample dataset
python train.py --data ../data/sample/sample_emails.csv --output ../models/sample_model --test-size 0.3
```

**Expected Output:**
```
Loading CSV data from ../data/sample/sample_emails.csv...
Loaded 40 samples

Starting Training Pipeline
============================================================
Train size: 28, Test size: 12

Step 1: Preprocessing texts...
Step 2: Extracting TF-IDF features...
Step 3: Training Naive Bayes classifier...

Test accuracy: 0.9167

Top spam indicators:
  1. free: -5.1234
  2. win: -5.2345
  ...

Models saved successfully

Training completed successfully!
```

---

## ☐ Step 7: Evaluate the Model

```powershell
python evaluate.py --model-dir ../models/sample_model --data ../data/sample/sample_emails.csv
```

**Expected Output:**
```
Classification Metrics
======================================================
    Accuracy: 0.9500
   Precision: 0.9444
      Recall: 0.9444
    F1 Score: 0.9444

Confusion Matrix
======================================================
                       Predicted
                 Legitimate        Spam
Actual Legitimate        18           2
       Spam               2          18
```

---

## ☐ Step 8: Try the Jupyter Notebook

```powershell
# From project root
jupyter notebook notebooks/spam_detection_demo.ipynb
```

This will:
1. Open your web browser
2. Load the interactive demo notebook
3. Let you run cells step-by-step

**Tip:** Execute cells with `Shift + Enter`

---

## ☐ Step 9: Test with Your Own Email

Create a Python script:

```python
# test_my_email.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path('src')))

from preprocessing import EmailPreprocessor
from feature_extraction import TfidfExtractor
from spam_model import SpamDetector

# Load trained model
model = SpamDetector.load('models/sample_model/spam_detector.pkl')
vectorizer = TfidfExtractor.load('models/sample_model/tfidf_vectorizer.pkl')
preprocessor = EmailPreprocessor()

# Your email to test
my_email = """
Subject: Important Meeting Tomorrow

Hi Team,

Just a reminder that we have our quarterly review meeting tomorrow
at 10:00 AM in the main conference room. Please bring your project
updates and any questions you may have.

See you there!
Best regards
"""

# Classify
cleaned = preprocessor.preprocess(my_email)
features = vectorizer.transform([cleaned])
prediction = model.predict(features)[0]
proba = model.predict_proba(features)[0]

# Display result
if prediction == 1:
    print(f"🚨 SPAM (confidence: {proba[1]:.2%})")
else:
    print(f"✅ LEGITIMATE (confidence: {proba[0]:.2%})")
```

Run it:
```powershell
python test_my_email.py
```

---

## ☐ Step 10: Train on Your Own Dataset

### Prepare Your Data

Create a CSV file with this format:

```csv
text,label
"Your email text here",ham
"Another email",spam
"More email content",ham
```

### Train the Model

```powershell
python src/train.py `
  --data path/to/your/emails.csv `
  --output models/my_custom_model `
  --max-features 10000 `
  --test-size 0.2
```

### Evaluate Performance

```powershell
python src/evaluate.py `
  --model-dir models/my_custom_model `
  --data path/to/your/test_data.csv `
  --output results/my_evaluation.json
```

---

## 🎯 Quick Reference

### File Locations

```
email-management-system/
├── src/                    ← Your code is here
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── spam_model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── example_usage.py
│   └── test_system.py
├── data/
│   └── sample/            ← Sample dataset
├── models/                ← Trained models saved here
├── notebooks/             ← Jupyter notebooks
├── README.md              ← Comprehensive documentation
├── QUICKSTART.md          ← Quick start guide
├── PROJECT_SUMMARY.md     ← Project overview
└── requirements.txt       ← Dependencies list
```

### Common Commands

```powershell
# Test the system
python src/test_system.py

# Run complete demo
python src/example_usage.py

# Train on sample data
python src/train.py --data data/sample/sample_emails.csv --output models/demo

# Evaluate model
python src/evaluate.py --model-dir models/demo --data data/sample/sample_emails.csv

# Start Jupyter
jupyter notebook
```

---

## 🔍 Troubleshooting

### Issue: "No module named 'sklearn'"

**Solution:**
```powershell
pip install scikit-learn
```

### Issue: "NLTK data not found"

**Solution:**
```powershell
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### Issue: "Permission denied" on Windows

**Solution:**
```powershell
# Run as administrator or use:
pip install --user -r requirements.txt
```

### Issue: Import errors in scripts

**Solution:**
```powershell
# Make sure you're in the correct directory
cd src
python train.py --help
```

### Issue: Low accuracy on sample data

**Reason:** Sample data is very small (40 emails)

**Solution:** Train on a larger dataset (1000+ emails recommended)

---

## 📚 Documentation Quick Links

- **Comprehensive Guide:** [README.md](README.md)
- **Quick Start:** [QUICKSTART.md](QUICKSTART.md)
- **Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Project Summary:** [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)

---

## ✅ Verification Checklist

Mark these as you complete them:

- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] NLTK data downloaded
- [ ] System tests passed (`python src/test_system.py`)
- [ ] Example demo ran successfully (`python src/example_usage.py`)
- [ ] Trained on sample data
- [ ] Evaluated the model
- [ ] Tried Jupyter notebook
- [ ] Tested with custom email
- [ ] Reviewed documentation

---

## 🚀 You're Ready!

Once all items are checked, you have a fully functional spam detection system!

### Next Steps:

1. **Collect Your Data:** Gather email datasets (1000+ emails recommended)
2. **Train Custom Model:** Use your data with `train.py`
3. **Evaluate Performance:** Check metrics with `evaluate.py`
4. **Integrate:** Use the model in your application
5. **Extend:** Add new features (categorization, summarization, etc.)

---

## 💡 Tips for Success

1. **Start Small:** Test with sample data before using large datasets
2. **Iterate:** Train → Evaluate → Adjust → Repeat
3. **Monitor Performance:** Keep track of metrics
4. **Version Models:** Save different versions as you improve
5. **Document Changes:** Note what works and what doesn't

---

**Need Help?** Check the documentation files or review the code comments!

Good luck with your Email Management System! 🎉
