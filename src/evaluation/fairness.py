import pandas as pd


def fairness_audit(df, model, feature_columns):

    X = df[feature_columns]

    probabilities = model.predict_proba(X)[:, 1]

    df = df.copy()

    df["predicted_default"] = probabilities

    df["approved"] = probabilities < 0.5

    gender_report = (
        df.groupby("gender")["approved"]
        .mean()
        .reset_index()
    )

    female_rate = gender_report.loc[
        gender_report["gender"] == "Female",
        "approved"
    ].iloc[0]

    male_rate = gender_report.loc[
        gender_report["gender"] == "Male",
        "approved"
    ].iloc[0]

    disparate_impact_ratio = (
        min(female_rate, male_rate)
        /
        max(female_rate, male_rate)
    )

    print("\n=== FAIRNESS AUDIT ===")
    print(gender_report)

    print(
        f"\nDisparate Impact Ratio: "
        f"{disparate_impact_ratio:.3f}"
    )

    if disparate_impact_ratio >= 0.80:
        print("Fairness Check: PASSED")
    else:
        print("Fairness Check: FAILED")

    return gender_report