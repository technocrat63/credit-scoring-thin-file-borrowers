import pandas as pd
import numpy as np


def generate_dataset(n=50000):

    np.random.seed(42)

    df = pd.DataFrame({
        "credit_history_years": np.random.uniform(0, 5, n),
        "num_previous_loans": np.random.randint(0, 8, n),
        "credit_utilization": np.random.uniform(0, 100, n),
        "monthly_income": np.random.normal(35000, 12000, n),
        "upi_txn_count": np.random.randint(5, 250, n),
        "avg_txn_amount": np.random.randint(50, 3000, n),
        "recharge_frequency": np.random.randint(1, 12, n),
        "late_bill_payments": np.random.randint(0, 6, n),
        "employment_months": np.random.randint(1, 120, n),
        "avg_balance": np.random.randint(500, 150000, n),
        "finance_app_usage": np.random.randint(0, 30, n),
        "gaming_app_usage": np.random.randint(0, 50, n),
        "gender": np.random.choice(["Male", "Female"], n),
        "age_group": np.random.choice(["18-25", "26-40", "40+"], n),
        "occupation": np.random.choice(
    [

        "Student",

        "Salaried",

        "Shopkeeper",

        "Freelancer",

        "Gig Worker"

    ],

    n
),
    })

    df["monthly_income"] = df["monthly_income"].clip(lower=5000)

    risk_score = (
        -0.5 * df["credit_history_years"]
        -0.2 * df["num_previous_loans"]
        + 0.02 * df["credit_utilization"]
        -0.00003 * df["monthly_income"]
        -0.01 * df["upi_txn_count"]
        -0.00001 * df["avg_balance"]
        + 0.7 * df["late_bill_payments"]
        -0.01 * df["employment_months"]
    )

    probability_default = 1 / (1 + np.exp(-risk_score))

    df["default"] = (np.random.rand(n) < probability_default).astype(int)

    return df
