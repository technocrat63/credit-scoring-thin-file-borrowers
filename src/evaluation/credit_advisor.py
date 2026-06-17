def generate_advice(
    score,
    late_bill_payments,
    avg_balance,
    employment_months
):

    advice = []

    estimated_gain = 0

    if late_bill_payments > 2:

        advice.append(
            "Reduce late bill payments below 2"
        )

        estimated_gain += 40

    if avg_balance < 10000:

        advice.append(
            "Increase average balance above ₹10,000"
        )

        estimated_gain += 35

    if employment_months < 12:

        advice.append(
            "Maintain employment for at least 12 months"
        )

        estimated_gain += 25

    new_score = min(
        score + estimated_gain,
        850
    )

    return advice, new_score