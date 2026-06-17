from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def compare_models(df):

    traditional_features = [

        "credit_history_years",

        "num_previous_loans",

        "credit_utilization"
    ]

    alternative_features = [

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

    y = df["default"]

    X_traditional = df[traditional_features]

    X_alternative = df[alternative_features]

    X_train_t, X_test_t, y_train, y_test = train_test_split(
        X_traditional,
        y,
        test_size=0.20,
        random_state=42
    )

    X_train_a, X_test_a, _, _ = train_test_split(
        X_alternative,
        y,
        test_size=0.20,
        random_state=42
    )

    traditional_model = LogisticRegression(
        max_iter=1000
    )

    alternative_model = LogisticRegression(
        max_iter=1000
    )

    traditional_model.fit(
        X_train_t,
        y_train
    )

    alternative_model.fit(
        X_train_a,
        y_train
    )

    auc_traditional = roc_auc_score(
        y_test,
        traditional_model.predict_proba(
            X_test_t
        )[:,1]
    )

    auc_alternative = roc_auc_score(
        y_test,
        alternative_model.predict_proba(
            X_test_a
        )[:,1]
    )

    print("\n====================")
    print("MODEL COMPARISON")
    print("====================")

    print(
        f"Traditional AUC : {auc_traditional:.4f}"
    )

    print(
        f"Alternative AUC : {auc_alternative:.4f}"
    )

    return (
        traditional_model,
        alternative_model
    )