def create_features(df):

    df["savings_ratio"] = (
        df["avg_balance"]
        /
        df["monthly_income"]
    )

    df["productivity_score"] = (
        df["finance_app_usage"]
        /
        (df["gaming_app_usage"] + 1)
    )

    df["upi_per_income"] = (
        df["upi_txn_count"]
        /
        df["monthly_income"]
    )

    return df