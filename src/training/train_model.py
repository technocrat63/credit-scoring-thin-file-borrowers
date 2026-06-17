from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


def train_credit_model(df):

    features = [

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

    X = df[features]

    y = df["default"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(
        X_train,
        y_train
    )

    return (
        model,
        X_test,
        y_test
    )