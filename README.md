# Assignment 2(C) – Sentiment Analysis using Machine Learning


---

## Project Overview

Complete Sentiment Analysis pipeline on the **Twitter US Airline Sentiment** dataset.
Takes raw tweet text → predicts one of three sentiments:

| Label | Meaning |
|-------|---------|
| 😊 Positive | Happy, satisfied, praising |
| 😠 Negative | Angry, disappointed, complaining |
| 😐 Neutral | Factual, neither good nor bad |

---

## Project Structure

```
Sentiment-Analysis/
│
├── dataset/
│   └── Tweets.csv          
│
├── sentiment_analysis.ipynb         
│
├── models/
│   ├── model.pkl                   
│   └── vectorizer.pkl            
│
├── images/
│   ├── before_after_balancing.png   ← Bar charts (before/after undersampling)
│   ├── confusion_matrix.png        
│   ├── wordcloud.png              
│   └── top_words_per_sentiment.png  ← Top 20 important words per class
│
├── requirements.txt
└── README.md
```

---

## Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas | Data loading & manipulation |
| NumPy | Numerical operations |
| NLTK | NLP preprocessing (stopwords, lemmatization) |
| Scikit-learn | TF-IDF + LinearSVC + evaluation |
| Matplotlib / Seaborn | Charts & confusion matrix heatmap |
| WordCloud | Word frequency visualization |
| Pickle | Save/load trained model |
| Jupyter Notebook | Interactive development |

---

## Dataset Details

**Source:** [Twitter US Airline Sentiment — Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)

**File:** `dataset/Tweets.csv`

| Column | Description |
|--------|-------------|
| `text` | Raw tweet text |
| `airline_sentiment` | `positive` / `negative` / `neutral` |

| Stage | Records |
|-------|---------|
| Raw | 14,640 |
| After cleaning (drop nulls + duplicates) | 14,427 |
| After undersampling (balanced) | 6,870 (2,290 × 3) |

**Class distribution (raw):**

```
negative    9,178   (~63%)
neutral     3,099   (~21%)
positive    2,363   (~16%)
```

---

## ML Pipeline

```
Raw Tweet
    ↓
Data Loading (Tweets.csv)
    ↓
Data Cleaning (drop nulls, duplicates, invalid labels)
    ↓
NLP Preprocessing
 ├── Lowercase
 ├── Remove URLs, @mentions, #hashtags
 ├── Remove punctuation & numbers
 ├── Remove stopwords (198 base + 15 custom airline words)
 └── Lemmatization (WordNetLemmatizer)
    ↓
Dataset Balancing (Undersampling → 2,290 per class)
    ↓
TF-IDF Vectorization
 ├── max_features = 20,000
 ├── ngram_range  = (1, 3)
 ├── sublinear_tf = True
 └── min_df = 2, max_df = 0.95
    ↓
Train-Test Split (80% / 20%)
    ↓
Model Training — LinearSVC (C=0.5)
    ↓
5-Fold Cross Validation
    ↓
Evaluation (Accuracy, Confusion Matrix, Classification Report)
    ↓
Visualizations (Heatmap, Bar Chart, WordCloud, Top Words)
    ↓
Save Model → models/model.pkl + models/vectorizer.pkl
    ↓
Custom Prediction System
```

---

## Model — TF-IDF + LinearSVC

**TF-IDF** converts text to numerical vectors — rare-but-relevant words get high weight.

**LinearSVC** finds optimal hyperplane to separate classes. Chosen because:
- Fast on high-dimensional sparse text features
- Outperforms Naive Bayes / Logistic Regression on many NLP tasks
- Scales to 100,000+ features via LIBLINEAR

---

## Results

### Accuracy

```
========================================
MODEL EVALUATION RESULTS
========================================
Accuracy   : 70.45%
CV Accuracy: 70.61%  (5-fold avg, ±1.05%)
========================================
```

### Cross Validation (5-Fold)

```
Fold Scores : ['68.92%', '69.87%', '71.18%', '71.40%', '71.69%']
CV Mean     : 70.61%
CV Std Dev  : ±1.05%   ← low = consistent model
```

### Classification Report

```
              precision    recall  f1-score   support

    negative       0.71      0.72      0.71       458
     neutral       0.65      0.65      0.65       458
    positive       0.76      0.75      0.75       458

    accuracy                           0.70      1374
   macro avg       0.70      0.70      0.70      1374
weighted avg       0.70      0.70      0.70      1374
```

---

## Setup & Run

### Step 1 — Create Virtual Environment

```bash
python -m venv .venv
```

Activate:
```bash
# Windows
.venv\Scripts\activate

# Mac / Linux
source .venv/bin/activate
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Download Dataset

1. Go to: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
2. Download `Tweets.csv`
3. Place inside `dataset/` folder

### Step 4 — Run Notebook

```bash
jupyter notebook sentiment_analysis.ipynb
```

Then: **Kernel → Restart & Run All**

---

## Custom Prediction

```python
import pickle
from sentiment_analysis import preprocess_text

with open('models/model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

text = "This airline is absolutely fantastic!"
cleaned = preprocess_text(text)
features = vectorizer.transform([cleaned])
result = model.predict(features)[0]
print(f"Sentiment: {result}")  # → positive
```

### Sample Predictions

```
Input      : This product is absolutely amazing! I love it so much.
Predicted  : 😊 POSITIVE
Confidence : 90.8%
-----------------------------------------------------------------

Input      : Worst experience ever. I am extremely disappointed and angry.
Predicted  : 😠 NEGATIVE
Confidence : 74.3%
-----------------------------------------------------------------

Input      : The item looks exactly as described. Delivery was normal.
Predicted  : 😐 NEUTRAL
Confidence : 44.1%
```

---

## Conclusion

This project demonstrates a complete NLP + ML pipeline for sentiment analysis using **TF-IDF vectorization** and **LinearSVC** on the Twitter US Airline Sentiment dataset. After balancing the dataset via undersampling, the model achieves **70.45% accuracy** with a consistent **70.61% cross-validation score (±1.05%)**, showing stable performance across all three sentiment classes — Positive, Negative, and Neutral.