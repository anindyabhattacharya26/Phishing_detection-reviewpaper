# Phishing Email Detection using Logistic Regression
> A machine learning pipeline for binary classification of phishing vs. legitimate emails using the Enron dataset.

---

## 📋 Overview

This project implements a complete end-to-end pipeline for phishing email detection. It was developed as part of a research paper and covers Exploratory Data Analysis (EDA), text preprocessing, TF-IDF feature extraction, normalisation, and model evaluation using Stratified K-Fold Cross Validation with Logistic Regression.

---

## 📁 Project Structure

```
phishing-detection/
│
├── phishing_detection_full.py   # Main pipeline script
├── Enron.csv                    # Dataset (place in same directory)
├── README.md                    # This file
│
└── outputs/                     # Auto-generated on run
    ├── eda_01_class_distribution.png
    ├── eda_02_histograms.png
    ├── eda_03_boxplots.png
    ├── eda_04_scatter.png
    ├── eda_05_correlation_matrix.png
    ├── eda_06_avg_wordcount_bar.png
    ├── eval_01_cm_roc.png
    ├── eval_02_kfold_metrics.png
    ├── eval_03_mean_std_bar.png
    ├── eval_04_metric_boxplots.png
```

---

## 📊 Dataset

**Name:** Enron Email Dataset  
**Format:** CSV  
**Columns:**

| Column | Type | Description |
|--------|------|-------------|
| `subject` | string | Email subject line |
| `body` | string | Email body text |
| `label` | int | `0` = Legitimate, `1` = Phishing |

> Place `Enron.csv` in the same directory as the script before running.

---

## ⚙️ Pipeline Blocks

### Block 1 — Data Loading & Cleaning
- Loads the CSV and validates all three required columns
- Handles missing values in subject and body fields
- Robustly coerces labels from float (`0.0`/`1.0`) or string formats to clean integers
- Drops any rows with unparseable or invalid labels

### Block 2 — Exploratory Data Analysis (EDA)
Six plots are generated and saved automatically:

| File | Chart Type | What it Shows |
|------|-----------|---------------|
| `eda_01_class_distribution.png` | Bar + Pie | Class counts and proportions |
| `eda_02_histograms.png` | Histograms (×4) | Text length distributions by class |
| `eda_03_boxplots.png` | Box Plots (×3) | Feature spread and outliers by class |
| `eda_04_scatter.png` | Scatter Plot | Body length vs word count by class |
| `eda_05_correlation_matrix.png` | Heatmap | Feature correlations including label |
| `eda_06_avg_wordcount_bar.png` | Grouped Bar | Average word count per class |

Quantitative statistics (mean, median, std, min, max) are also printed to the console per class.

### Block 3 — Text Preprocessing
The subject and body fields are concatenated, then cleaned through:
1. Lowercasing
2. URL removal
3. HTML tag removal
4. Non-alphabetic character removal
5. Tokenisation
6. Stopword removal (NLTK English stopwords)
7. Porter Stemming

### Block 4 — Feature Extraction & Normalisation
- **TF-IDF Vectorisation**: `max_features=10,000`, `ngram_range=(1,2)`, `sublinear_tf=True`, `min_df=2`
- **MaxAbsScaler**: Scales features to [−1, 1] while preserving sparse matrix structure

### Block 5 — Stratified 10-Fold Cross Validation
- `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`
- Evaluates: Accuracy, Precision, Recall, F1-Score per fold
- Reports mean ± std across all 10 folds

### Block 6 — Confusion Matrix
- Identifies the best fold by F1-Score
- Generates confusion matrix and ROC curve from that fold

### Block 7 — Evaluation Plots
Four evaluation plots saved automatically:

| File | What it Shows |
|------|---------------|
| `eval_01_cm_roc.png` | Confusion Matrix + ROC Curve (best fold) |
| `eval_02_kfold_metrics.png` | Per-fold metric line chart |
| `eval_03_mean_std_bar.png` | Mean ± Std bar chart across folds |
| `eval_04_metric_boxplots.png` | Metric distribution across all 10 folds |

### Block 8 — Feature Importance
- Extracts top 20 most influential words/bigrams from the best fold's model
- Saves a horizontal bar chart coloured by direction (phishing vs legitimate)

---

## 🧪 Model Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| Solver | `lbfgs` |
| Regularisation | L2, `C=1.0` |
| Class Weighting | `balanced` |
| Max Iterations | 1000 |
| Random State | 42 |

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall fraction of correct predictions |
| **Precision** | Of predicted phishing, fraction truly phishing |
| **Recall** | Of actual phishing, fraction correctly detected |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **AUC-ROC** | Discrimination ability across all thresholds |

> **Recall is the most security-critical metric** — a missed phishing email (false negative) poses greater risk than a false alarm.

---

## 🔧 Requirements

```
pandas
numpy
scikit-learn
nltk
matplotlib
seaborn
```

Install all dependencies:

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn
```

---

## ▶️ How to Run

```bash
python phishing_detection_full.py
```

Make sure `Enron.csv` is in the same directory. All plots and result CSVs will be saved automatically in the working directory.

---

## 📤 Output Files

| File | Contents |
|------|----------|
| `results_summary_kfold.csv` | Mean ± Std of all metrics across 10 folds |
| `results_per_fold.csv` | Individual metric scores for each of the 10 folds |
| `*.png` (11 files) | All EDA and evaluation plots |

---

## 📝 Citation

If you use this code in your research, please cite accordingly and reference the Enron Email Dataset used for training and evaluation.

---

## 📌 Notes

- All random operations use `random_state=42` for full reproducibility
- `class_weight='balanced'` handles class imbalance automatically
- `MaxAbsScaler` is used instead of `StandardScaler` to preserve TF-IDF matrix sparsity
- The confusion matrix and ROC curve are drawn from the **best fold by F1-Score**, not an average
