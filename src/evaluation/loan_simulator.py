import math


def simulate_loan(
    credit_score,
    loan_amount,
    tenure_years
):

    if credit_score >= 800:
        rate = 9

    elif credit_score >= 700:
        rate = 11

    elif credit_score >= 650:
        rate = 14

    else:
        rate = 17

    monthly_rate = (
        rate / 100
    ) / 12

    months = (
        tenure_years * 12
    )

    emi = (

        loan_amount

        *

        monthly_rate

        *

        ((1 + monthly_rate) ** months)

    ) / (

        ((1 + monthly_rate) ** months)

        - 1

    )

    total_payment = (
        emi * months
    )

    total_interest = (
        total_payment
        -
        loan_amount
    )

    return {

        "rate": rate,

        "emi":
            round(emi),

        "interest":
            round(total_interest)
    }