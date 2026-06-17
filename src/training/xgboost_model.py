from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

import pandas as pd
import joblib


def train_xgboost(df):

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

    model = XGBClassifier(

        n_estimators=200,

        max_depth=5,

        learning_rate=0.05,

        subsample=0.8,

        colsample_bytree=0.8,

        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    probabilities = (
        model.predict_proba(X_test)
        [:,1]
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    gini = (
        2 * auc - 1
    )

    print("\n====================")
    print("XGBOOST RESULTS")
    print("====================")

    print(
        f"AUC : {auc:.4f}"
    )

    print(
        f"Gini : {gini:.4f}"
    )

    # ==========================
    # SAVE MODEL
    # ==========================

    joblib.dump(

        model,

        "models/xgboost_model.pkl"
    )

    # ==========================
    # SAVE METRICS
    # ==========================

    metrics = {

        "auc": float(auc),

        "gini": float(gini)
    }

    joblib.dump(

        metrics,

        "models/model_metrics.pkl"
    )

    # ==========================
    # SAVE FEATURE IMPORTANCE
    # ==========================

    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance":
            model.feature_importances_
    })

    importance_df = (

        importance_df

        .sort_values(

            by="Importance",

            ascending=False
        )
    )

    joblib.dump(

        importance_df,

        "models/feature_importance.pkl"
    )

    print(
        "\nXGBoost model saved."
    )

    print(
        "Metrics saved."
    )

    print(
        "Feature importance saved."
    )

    return model