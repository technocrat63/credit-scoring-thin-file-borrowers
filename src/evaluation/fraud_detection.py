def detect_fraud(

    occupation,

    monthly_income,

    avg_balance,

    upi_txn_count,

    finance_app_usage,

    gaming_app_usage,

    employment_months
):

    fraud_score = 0

    reasons = []

    txn_to_income_ratio = (

        upi_txn_count

        /

        max(monthly_income, 1)

    )

    # --------------------------------
    # Income vs Balance Consistency
    # --------------------------------

    if (

        monthly_income > 150000

        and

        avg_balance < 1000

    ):

        fraud_score += 30

        reasons.append(

            "Declared income does not match account balance"

        )

    # --------------------------------
    # UPI Activity Check
    # --------------------------------

    if occupation != "Shopkeeper":

        if (

            upi_txn_count > 1000

            and

            monthly_income < 30000

            and

            avg_balance < 5000

        ):

            fraud_score += 25

            reasons.append(

                "Transaction activity appears inconsistent with income profile"

            )

    # --------------------------------
    # Employment Stability
    # --------------------------------

    if employment_months < 2:

        fraud_score += 10

        reasons.append(

            "Employment history is extremely short"

        )

    # --------------------------------
    # Finance App Usage
    # --------------------------------

    if finance_app_usage == 0:

        fraud_score += 10

        reasons.append(

            "No financial app activity detected"

        )

    # --------------------------------
    # Excessive Gaming
    # --------------------------------

    if gaming_app_usage > 40:

        fraud_score += 10

        reasons.append(

            "Excessive gaming activity detected"

        )

    # --------------------------------
    # Balance Check
    # --------------------------------

    if (

        avg_balance < 500

        and

        monthly_income > 30000

    ):

        fraud_score += 15

        reasons.append(

            "Account balance unusually low compared to income"

        )

    # --------------------------------
    # Risk Level
    # --------------------------------

    if fraud_score >= 60:

        level = "High"

    elif fraud_score >= 30:

        level = "Medium"

    else:

        level = "Low"

    return {

        "score": fraud_score,

        "level": level,

        "reasons": reasons
    }