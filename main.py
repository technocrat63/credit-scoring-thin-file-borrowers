import joblib

from src.data_generation.generate_data import generate_dataset

from src.feature_engineering.features import create_features

from src.training.train_model import train_credit_model

from src.evaluation.evaluate import evaluate_model

from src.training.compare_models import compare_models

from src.training.xgboost_model import train_xgboost

from src.evaluation.fairness import fairness_audit

from src.evaluation.feature_importance import show_feature_importance


print("\nGenerating Dataset...")

df = generate_dataset()

df.to_csv(
    "data/raw/thin_file_credit.csv",
    index=False
)
print("Dataset Generated")

df = create_features(df)
df.to_csv(
    "data/processed/thin_file_credit_processed.csv",
    index=False
)

print("Features Created")


compare_models(df)

xgb_model = train_xgboost(df)

feature_names = [

    "credit_history_years",
    "num_previous_loans",
    "credit_utilization",

    "monthly_income",
    "upi_txn_count",
    "avg_txn_amount",
    "recharge_frequency",
    "late_bill_payments",
    "employment_months",
    "avg_balance",
    "finance_app_usage",
    "gaming_app_usage",

    "savings_ratio",
    "productivity_score",
    "upi_per_income"
]

report = fairness_audit(
    df,
    xgb_model,
    feature_names
)

print(report)
report.to_csv(
    "data/reports/fairness_report.csv",
    index=False
)

df.to_csv(
    "data/raw/thin_file_credit.csv",
    index=False
)

print("Dataset Saved")


model, X_test, y_test = (
    train_credit_model(df)
)

evaluate_model(
    model,
    X_test,
    y_test
)

joblib.dump(
    model,
    "models/credit_model.pkl"
)

print(
    "\nModel saved to models/credit_model.pkl"
)

show_feature_importance(
    xgb_model,
    feature_names
)