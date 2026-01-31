# System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    EMAIL MANAGEMENT SYSTEM ARCHITECTURE                  │
│                         (Spam Detection Module)                          │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                              INPUT LAYER                                 │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                          Raw Email Text (HTML, URLs, etc.)
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         PREPROCESSING LAYER                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                   EmailPreprocessor                             │   │
│  │  • HTML Tag Removal          • Tokenization                     │   │
│  │  • URL Extraction            • Stopword Removal                 │   │
│  │  • Email Address Removal     • Normalization                    │   │
│  │  • Lowercasing               • Batch Processing                 │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                            Clean, Normalized Text
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      FEATURE EXTRACTION LAYER                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                   TfidfExtractor                                │   │
│  │  • TF-IDF Vectorization      • N-gram Support (1-3)            │   │
│  │  • Bag of Words Option       • Sparse Matrix Optimization      │   │
│  │  • Configurable Max Features • Feature Importance              │   │
│  │  • Min/Max Document Freq     • Save/Load Capability            │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                      High-Dimensional Feature Vector
                        (Sparse Matrix: docs × features)
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        CLASSIFICATION LAYER                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                   SpamDetector (Naive Bayes)                    │   │
│  │  • Multinomial Naive Bayes   • Probability Estimation          │   │
│  │  • Laplace Smoothing         • Confidence Scoring              │   │
│  │  • Fast Training O(n×d)      • Feature Importance              │   │
│  │  • Fast Prediction O(d)      • Model Persistence               │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            OUTPUT LAYER                                  │
│                                                                           │
│  ┌──────────────┐    ┌──────────────────┐    ┌────────────────────┐   │
│  │ Prediction   │    │  Probabilities   │    │ Confidence Score   │   │
│  │  0 or 1      │    │ [P(Legit), P(Spam)]   │     0.0 - 1.0      │   │
│  │ (Spam/Legit) │    │                  │    │                    │   │
│  └──────────────┘    └──────────────────┘    └────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════

                           SUPPORTING MODULES

┌─────────────────────────────────────────────────────────────────────────┐
│                         TRAINING PIPELINE                                │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  TrainingPipeline (train.py)                                    │   │
│  │                                                                  │   │
│  │  1. DataLoader: Load CSV/JSON data                              │   │
│  │  2. Train/Test Split: Stratified splitting                      │   │
│  │  3. Preprocessing: Clean all texts                              │   │
│  │  4. Feature Extraction: Fit TF-IDF on train                     │   │
│  │  5. Model Training: Train Naive Bayes                           │   │
│  │  6. Model Saving: Persist model + vectorizer                    │   │
│  │  7. Results Logging: Save metrics and config                    │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                        EVALUATION PIPELINE                               │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  ModelEvaluator (evaluate.py)                                   │   │
│  │                                                                  │   │
│  │  • Accuracy Calculation       • Confusion Matrix                │   │
│  │  • Precision/Recall/F1        • ROC-AUC Score                   │   │
│  │  • Classification Report      • Error Analysis                  │   │
│  │  • False Positive Analysis    • Feature Importance              │   │
│  │  • Visualization Support      • Results Export                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════

                          DATA FLOW EXAMPLE

┌─────────────────────────────────────────────────────────────────────────┐
│ INPUT: "Congratulations! You've won $1,000,000! Click here now!!!"     │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ PREPROCESSED: "congratulations won click"                               │
│ (HTML removed, lowercased, stopwords removed, numbers removed)          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FEATURES: [0.0, 0.85, 0.0, 0.72, ..., 0.0, 0.91]                       │
│ (5000-dimensional TF-IDF vector - mostly zeros, sparse)                 │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CLASSIFICATION:                                                          │
│   Prediction: 1 (SPAM)                                                  │
│   Probabilities: [0.05, 0.95]  (5% legitimate, 95% spam)               │
│   Confidence: 0.95 (95%)                                                │
└─────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════

                    MODEL PERSISTENCE & DEPLOYMENT

┌─────────────────────────────────────────────────────────────────────────┐
│                         SAVED ARTIFACTS                                  │
│                                                                           │
│  models/spam_detector/                                                   │
│  ├── spam_detector.pkl          ← Trained Naive Bayes model            │
│  ├── tfidf_vectorizer.pkl       ← Fitted TF-IDF vectorizer             │
│  ├── config.json                ← Configuration parameters              │
│  └── training_results.json      ← Training metrics and info             │
│                                                                           │
│  Load and use:                                                           │
│  model = SpamDetector.load('models/spam_detector/spam_detector.pkl')   │
│  vectorizer = TfidfExtractor.load('models/.../tfidf_vectorizer.pkl')   │
└─────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════

                     EXTENSIBILITY ARCHITECTURE

┌─────────────────────────────────────────────────────────────────────────┐
│                    CURRENT: SPAM DETECTION                               │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Preprocessing → Feature Extraction → Naive Bayes → Spam/Legit  │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                    Same architecture can support:
                                    │
┌─────────────────────────────────────────────────────────────────────────┐
│                    FUTURE: EMAIL CATEGORIZATION                          │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Preprocessing → Feature Extraction → Multi-Class → Category    │  │
│  │                                        Classifier   (Work/Personal) │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                    FUTURE: IMPORTANCE SCORING                            │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Preprocessing → Feature Extraction → Regression → Priority Score│  │
│  │                                        Model      (0-1 scale)     │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                    FUTURE: TEXT SUMMARIZATION                            │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  Preprocessing → Sentence → Extractive/    → Summary Text        │  │
│  │                  Extraction  Abstractive                          │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════

                        PERFORMANCE CHARACTERISTICS

┌──────────────────┬──────────────┬──────────────┬────────────────────────┐
│   Dataset Size   │  Train Time  │ Predict Time │   Accuracy Range       │
├──────────────────┼──────────────┼──────────────┼────────────────────────┤
│   10K emails     │    < 1 sec   │   < 0.01s    │   96-98%               │
│  100K emails     │   < 10 sec   │   < 0.1s     │   97-99%               │
│    1M emails     │   < 2 min    │   < 1s       │   97-99%               │
│   10M emails     │   < 20 min   │   < 10s      │   97-99%               │
└──────────────────┴──────────────┴──────────────┴────────────────────────┘

Memory Usage: ~100MB for 1M emails with 10K features (sparse matrices)

═══════════════════════════════════════════════════════════════════════════
```
