# Credit Scoring Model

**Author:** KAVIN S  
**Internship:** CodeAlpha Machine Learning Internship  
**Project:** Task 1 — Credit Scoring Model  

---

## Overview

This project builds an end-to-end **Credit Scoring Model** that predicts whether a loan applicant is a credit risk using the **German Credit Dataset**. The pipeline includes data preprocessing, feature engineering, handling class imbalance using **SMOTE**, and training an **XGBoost classifier** with hyperparameter tuning. Model performance is evaluated using accuracy, ROC-AUC score, and confusion matrix — making it suitable for real-world credit risk assessment scenarios.

---

## Problem Statement

Given a set of financial and personal attributes of a loan applicant, predict whether they are a **good** or **bad** credit risk.

| Label | Meaning        |
|-------|----------------|
| 0     | Good Credit    |
| 1     | Bad Credit Risk |

---

## Project Structure
CodeAlpha_CreditScoringModel/

├── model.py          # XGBoost model definition

├── train.py          # Data preprocessing and training pipeline

├── predict.py        # Inference on new applicant data

├── requirements.txt  # Python dependencies

└── README.md
---

## Dataset

- **German Credit Dataset**
- 1000 samples, 20 features
- Download: [German Credit Data on Kaggle](https://www.kaggle.com/datasets/uciml/german-credit)

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Train

```bash
python train.py --data_path ./data/german_credit.csv --epochs 100
```

---

## Predict

```bash
python predict.py --input applicant_data.csv --checkpoint model.pkl
```

---

## Model Pipeline

1. **Data Loading** — Load German Credit Dataset
2. **Preprocessing** — Label encoding, missing value handling
3. **Class Imbalance** — SMOTE oversampling on training data
4. **Model Training** — XGBoost classifier with GridSearchCV tuning
5. **Evaluation** — Accuracy, ROC-AUC, confusion matrix, classification report

---

## Model Architecture

- **Algorithm:** XGBoost (Extreme Gradient Boosting)
- **Hyperparameter Tuning:** GridSearchCV
- **Class Imbalance Handling:** SMOTE (Synthetic Minority Oversampling Technique)
- **Evaluation Metrics:** Accuracy, ROC-AUC, Precision, Recall, F1-Score

---

## Results

| Metric     | Score     |
|------------|-----------|
| Accuracy   | ~78–82%   |
| ROC-AUC    | ~0.82–0.86 |
| Evaluation | Confusion Matrix, Classification Report |

---

## Tech Stack

- Python 3.9+
- XGBoost
- scikit-learn
- imbalanced-learn (SMOTE)
- pandas
- NumPy
- matplotlib
- seaborn

---

## References

- German Credit Dataset — UCI Machine Learning Repository
- XGBoost Documentation — [xgboost.readthedocs.io](https://xgboost.readthedocs.io)
- imbalanced-learn — [imbalanced-learn.org](https://imbalanced-learn.org)

---

## License

This project is submitted as part of the **CodeAlpha Machine Learning Internship**.  
For educational and internship purposes only.
