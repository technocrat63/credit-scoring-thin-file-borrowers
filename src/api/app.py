from fastapi import FastAPI
import joblib
import pandas as pd

from src.evaluation.credit_score import calculate_credit_score

app = FastAPI()

model = joblib.load(
    "models/credit_model.pkl"
)
@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    df["savings_ratio"] = (
        df["avg_balance"] /
        df["monthly_income"]
    )

    df["productivity_score"] = (
        df["finance_app_usage"] /
        (df["gaming_app_usage"] + 1)
    )

    df["upi_per_income"] = (
        df["upi_txn_count"] /
        df["monthly_income"]
    )

    decision = (
    "Approved"
    if score >= 700
    else "Rejected"
)

    probability = model.predict_proba(df)[:, 1][0]

    score, risk = calculate_credit_score(
        probability
    )

    return {
    "probability_default": round(probability,4),
    "credit_score": score,
    "risk": risk,
    "decision": decision
}