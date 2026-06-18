# Credit Scoring for Thin-File Borrowers Using Alternative Data

## Project Overview

Traditional credit scoring systems rely heavily on past loan repayment history and credit bureau records. However, millions of individuals have little or no formal credit history, making it difficult for lenders to assess their creditworthiness.

This project builds a machine learning-based credit scoring system that evaluates borrowers using alternative financial and behavioral indicators such as:

- Mobile recharge behavior
- UPI transaction frequency
- Digital payment activity
- App usage patterns
- Income level
- Employment status

The model predicts default risk and generates an interpretable credit score between 300 and 900.

## Problem Statement

Thin-file borrowers often face difficulties obtaining loans because they lack sufficient credit history.

The goal of this project is to:

- Predict probability of default
- Generate an alternative credit score
- Categorize borrowers into risk levels
- Provide explainable lending decisions

## Features

- Data preprocessing pipeline
- Feature engineering
- Machine Learning model training
- Credit score generation
- Risk categorization
- FastAPI backend API
- Streamlit interactive dashboard
- Real-time borrower assessment

## Tech Stack

### Languages
- Python

### Machine Learning
- Scikit-Learn
- XGBoost

### Data Processing
- Pandas
- NumPy

### Backend
- FastAPI
- Uvicorn

### Frontend
- Streamlit

### Model Serialization
- Joblib

### Dataset Features
## Example input features:

- Age
- Monthly Income
- Employment Status
- UPI Transactions per Month
- Mobile Recharge Frequency
- Average Transaction Amount
- Digital Wallet Usage
- Utility Bill Payment History

## Machine Learning Workflow
1.Data Collection
2.Data Cleaning
3.Feature Engineering
4.Train-Test Split
5.Model Training
6.Model Evaluation
7.Credit Score Generation
8.Deployment

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

## | Credit Score  Risk Level  |
   | ------------  ----------- |
   | 750 - 900     Low Risk    |
   | 650 - 749     Medium Risk |
   | 300 - 649     High Risk   |

## Future Improvements

- SHAP-based explainability
- Deep Learning models
- Real-world financial datasets
- Cloud deployment
- Loan approval recommendation engine
  
## Project Structure

credit-scoring-project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── score_generator.py
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── xgboost_credit_model.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
