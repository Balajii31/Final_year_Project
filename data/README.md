# Data Directory

This directory contains the email datasets for training and testing.

## Structure

- `raw/` - Original, unprocessed email datasets (CSV, JSON, etc.)
- `processed/` - Preprocessed and cleaned data
- `sample/` - Small sample datasets for testing and development

## Important Notes

⚠️ **Large datasets are NOT committed to version control**

The `.gitignore` file is configured to exclude:
- All CSV files in `raw/` and `processed/`
- All JSON files in `raw/` and `processed/`
- Pickle files and other binary formats

## Dataset Requirements

For the spam detection model, datasets should have:
- **Text column**: Email content/body
- **Label column**: Binary classification (0/1, ham/spam, legitimate/spam)

### Recommended Format (CSV)

```csv
text,label
"Email content here",0
"Another email here",1
```

### Alternative Format (JSON)

```json
[
  {"text": "Email content", "label": 0},
  {"text": "Another email", "label": 1}
]
```

## Popular Email Datasets

Consider these public datasets for training:

1. **Enron Email Dataset**
   - Size: ~500K emails
   - Source: https://www.cs.cmu.edu/~enron/

2. **SpamAssassin Public Corpus**
   - Size: ~6K emails (labeled)
   - Source: https://spamassassin.apache.org/old/publiccorpus/

3. **SMS Spam Collection**
   - Size: ~5.5K messages
   - Source: UCI Machine Learning Repository

4. **Kaggle Email Spam Classification**
   - Various datasets available
   - Source: https://www.kaggle.com/

## Usage

Place your dataset in `raw/` and run:

```bash
python src/train.py --data data/raw/your_dataset.csv
```
