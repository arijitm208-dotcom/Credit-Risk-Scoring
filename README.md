
URL: https://arijit-credit-risk-scoring.streamlit.app/

# Enterprise Loan Default & Credit Risk Scoring System

## 1. Project Overview

A machine learning project that predicts the probability of loan default using applicant financial information.

The goal is to build a complete credit risk scoring system using multiple machine learning algorithms.

## 2. Machine Learning Models

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Joblib

## 4. Project Structure

- data/ : Dataset storage
- artifacts/ : Saved models and reports
- src/ : Python source code

## 5. Setup and Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 6. Run the Project

Train the machine learning models:

```bash
python -m src.train
```

Make predictions:

```bash
python -m src.predict
```

## 7. Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

## 8. Final Objective

Build an end-to-end machine learning pipeline that can evaluate loan applicants and estimate their probability of default.
