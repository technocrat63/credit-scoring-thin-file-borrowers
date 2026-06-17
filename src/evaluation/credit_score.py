def calculate_credit_score(pd_probability):

    score = int(
        850 - (pd_probability * 550)
    )

    score = max(
        300,
        min(score,850)
    )

    if score >= 750:
        risk = "Low Risk"

    elif score >= 650:
        risk = "Medium Risk"

    else:
        risk = "High Risk"

    return score, risk