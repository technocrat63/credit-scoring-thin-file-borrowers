import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

from src.evaluation.credit_score import calculate_credit_score

from src.evaluation.credit_advisor import generate_advice

from src.evaluation.loan_simulator import simulate_loan

from src.evaluation.fraud_detection import detect_fraud


# ====================================
# PAGE CONFIG
# ====================================

st.set_page_config(
    page_title="Alternative Credit Scoring",
    layout="wide"
)


# ====================================
# LOAD FILES
# ====================================

model = joblib.load(
    "models/credit_model.pkl"
)

metrics = joblib.load(
    "models/model_metrics.pkl"
)

feature_importance = joblib.load(
    "models/feature_importance.pkl"
)

try:
    fairness_report = pd.read_csv(
        "data/reports/fairness_report.csv"
    )
except:
    fairness_report = pd.DataFrame({
        "Info": [
            "Fairness report not generated yet"
        ]
    })


# ====================================
# HEADER
# ====================================

st.title(
    "🏦 Alternative Credit Scoring System"
)

st.write(
    "Credit scoring for thin-file borrowers using alternative data"
)


# ====================================
# MODEL METRICS
# ====================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "AUC",
    round(metrics["auc"], 3)
)

col2.metric(
    "Gini",
    round(metrics["gini"], 3)
)

col3.metric(
    "Coverage",
    "95%"
)

st.divider()


# ====================================
# APPLICANT INPUTS
# ====================================

st.subheader(
    "Applicant Information"
)

credit_history_years = st.number_input(
    "Credit History (Years)",
    min_value=0.0,
    value=1.0
)

num_previous_loans = st.number_input(
    "Previous Loans",
    min_value=0,
    value=0
)

credit_utilization = st.slider(
    "Credit Utilization %",
    0,
    100,
    25
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=5000,
    value=25000
)

upi_txn_count = st.number_input(
    "Monthly UPI Transactions",
    min_value=0,
    value=64
)

avg_txn_amount = st.number_input(
    "Average Transaction Amount",
    min_value=0,
    value=350
)

recharge_frequency = st.number_input(
    "Recharge Frequency",
    min_value=0,
    value=5
)

late_bill_payments = st.number_input(
    "Late Bill Payments",
    min_value=0,
    value=5
)

employment_months = st.number_input(
    "Employment Months",
    min_value=0,
    value=9
)

avg_balance = st.number_input(
    "Average Balance",
    min_value=0,
    value=15500
)

finance_app_usage = st.number_input(
    "Finance App Usage Hours",
    min_value=0,
    value=9
)

gaming_app_usage = st.number_input(
    "Gaming App Usage Hours",
    min_value=0,
    value=5
)
occupation = st.selectbox(

    "Occupation",

    [

        "Student",

        "Salaried",

        "Shopkeeper",

        "Freelancer",

        "Gig Worker"

    ]
)


# ====================================
# SINGLE BORROWER SCORING
# ====================================
st.divider()

st.subheader(
    "Loan Simulator"
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=10000,
    value=500000,
    step=10000
)

tenure_years = st.slider(
    "Loan Tenure (Years)",
    1,
    10,
    5
)
if st.button("Generate Credit Score"):

    savings_ratio = (
        avg_balance /
        monthly_income
    )

    productivity_score = (
        finance_app_usage /
        (gaming_app_usage + 1)
    )

    upi_per_income = (
        upi_txn_count /
        monthly_income
    )

    data = pd.DataFrame([{

        "credit_history_years":
            credit_history_years,

        "num_previous_loans":
            num_previous_loans,

        "credit_utilization":
            credit_utilization,

        "monthly_income":
            monthly_income,

        "upi_txn_count":
            upi_txn_count,

        "avg_txn_amount":
            avg_txn_amount,

        "recharge_frequency":
            recharge_frequency,

        "late_bill_payments":
            late_bill_payments,

        "employment_months":
            employment_months,

        "avg_balance":
            avg_balance,

        "finance_app_usage":
            finance_app_usage,

        "gaming_app_usage":
            gaming_app_usage,

        "savings_ratio":
            savings_ratio,

        "productivity_score":
            productivity_score,

        "upi_per_income":
            upi_per_income
    }])

    probability = (
        model.predict_proba(data)
        [:, 1][0]
    )

    score, risk = (
        calculate_credit_score(
            probability
        )
    )

    decision = (
        "Approved"
        if score >= 700
        else "Rejected"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            title={
                "text":
                "Credit Score"
            },
            gauge={
                "axis": {
                    "range":
                    [300, 850]
                }
            }
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        f"Credit Score: {score}"
    )

    st.write(
        f"Default Probability: {probability:.4f}"
    )

    st.write(
        f"Risk Category: {risk}"
    )

    st.write(
        f"Decision: {decision}"
    )
    # ====================================
    # FRAUD RISK ASSESSMENT
    # ====================================

    fraud_result = detect_fraud(

    occupation,

    monthly_income,

    avg_balance,

    upi_txn_count,

    finance_app_usage,

    gaming_app_usage,

    employment_months
    )

    st.subheader(
    "Fraud Risk Assessment"
    )

    st.write(
    f"Fraud Score: {fraud_result['score']}"
    )

    st.write(
    f"Fraud Risk Level: {fraud_result['level']}"
    )

    if len(
    fraud_result["reasons"]
    ) > 0:

     st.write(
        "Fraud Indicators:"
    )

    for reason in fraud_result["reasons"]:

        st.write(
            f"⚠ {reason}"
        )

    else:

     st.success(
        "No fraud indicators detected."
    )
    # ====================================
    # FINAL UNDERWRITING DECISION
    # ====================================

    if fraud_result["level"] == "High":

     final_decision = "Manual Review"

    elif fraud_result["level"] == "Medium":

     if score >= 700:

        final_decision = "Manual Review"

     else:

        final_decision = "Rejected"

    else:

     if score >= 700:

        final_decision = "Approved"

     else:

        final_decision = "Rejected"

    st.subheader(
    "Final Underwriting Decision"
)

    st.write(
    f"Decision: {final_decision}"
)

    # ====================================
    # CREDIT IMPROVEMENT ADVISOR
    # ====================================

    advice, new_score = generate_advice(

        score,

        late_bill_payments,

        avg_balance,

        employment_months
    )

    st.subheader(
        "Credit Improvement Advisor"
    )

    if len(advice) == 0:

        st.success(
            "Excellent profile. No major improvements needed."
        )

    else:

        for item in advice:

            st.write(
                f"✓ {item}"
            )

        st.write(
            f"Estimated Improved Score: {new_score}"
        )

    # ====================================
    # DOWNLOAD REPORT
    # ====================================

    report_df = pd.DataFrame({

        "Metric": [
            "Credit Score",
            "Default Probability",
            "Risk Category",
            "Decision"
        ],

        "Value": [
            score,
            round(probability, 4),
            risk,
            decision
        ]
    })

    csv = report_df.to_csv(
        index=False
    )

    st.download_button(
        "Download Credit Report",
        csv,
        "credit_report.csv",
        "text/csv"
    )  
    # ====================================
    # LOAN RESULTS
    # ====================================

    st.divider()

    st.subheader(
     "Loan Results"
    )

    loan_result = simulate_loan(

    score,

    loan_amount,

    tenure_years
    )

    st.write(
    f"Interest Rate: {loan_result['rate']}%"
    )

    st.write(
    f"Monthly EMI: ₹{loan_result['emi']:,}"
    )

    st.write(
    f"Total Interest: ₹{loan_result['interest']:,}"
    )

else:

    st.subheader(
        "Credit Improvement Advisor"
    )

    st.info(
        "Generate a credit score to see personalized improvement suggestions."
    )
    
 


# ====================================
# FEATURE IMPORTANCE
# ====================================

st.divider()

st.subheader(
    "Top Model Features"
)

importance_df = (
    feature_importance
    .head(10)
)

st.bar_chart(
    importance_df.set_index(
        "Feature"
    )
)


# ====================================
# MODEL COMPARISON
# ====================================

st.subheader(
    "Model Comparison"
)

comparison_df = pd.DataFrame({

    "Model": [
        "Traditional Logistic Regression",
        "Alternative Data Logistic Regression",
        "XGBoost"
    ],

    "AUC": [
        0.71,
        0.82,
        round(metrics["auc"], 3)
    ]
})

st.dataframe(
    comparison_df,
    use_container_width=True
)


# ====================================
# BATCH CREDIT SCORING
# ====================================

st.divider()

st.header(
    "Batch Credit Scoring"
)

template_df = pd.DataFrame(columns=[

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
    "gaming_app_usage"

])

st.download_button(
    label="📥 Download CSV Template",
    data=template_df.to_csv(index=False),
    file_name="sample_borrowers.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Upload Borrowers CSV",
    type=["csv"]
)

if uploaded_file is not None:

    batch_df = pd.read_csv(
        uploaded_file
    )

    scores = []
    risks = []
    probabilities = []

    for _, row in batch_df.iterrows():

        savings_ratio = (
            row["avg_balance"]
            /
            row["monthly_income"]
        )

        productivity_score = (
            row["finance_app_usage"]
            /
            (row["gaming_app_usage"] + 1)
        )

        upi_per_income = (
            row["upi_txn_count"]
            /
            row["monthly_income"]
        )

        row_data = pd.DataFrame([{

            **row.to_dict(),

            "savings_ratio":
                savings_ratio,

            "productivity_score":
                productivity_score,

            "upi_per_income":
                upi_per_income
        }])

        probability = (
            model.predict_proba(
                row_data
            )[:, 1][0]
        )

        score, risk = (
            calculate_credit_score(
                probability
            )
        )

        scores.append(score)
        risks.append(risk)
        probabilities.append(
            round(probability, 4)
        )

    batch_df[
        "credit_score"
    ] = scores

    batch_df[
        "risk"
    ] = risks

    batch_df[
        "default_probability"
    ] = probabilities

    st.subheader(
        "Portfolio Analytics"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Score",
        round(
            batch_df[
                "credit_score"
            ].mean()
        )
    )

    c2.metric(
        "Approval Rate",
        f"{((batch_df['credit_score'] >= 700).mean()*100):.1f}%"
    )

    c3.metric(
        "High Risk Borrowers",
        len(
            batch_df[
                batch_df["risk"] ==
                "High Risk"
            ]
        )
    )

    st.subheader(
        "Scored Borrowers"
    )

    st.dataframe(
        batch_df,
        use_container_width=True
    )

    csv = batch_df.to_csv(
        index=False
    )

    st.download_button(
        "Download Scored CSV",
        csv,
        "scored_borrowers.csv",
        "text/csv"
    )


# ====================================
# FAIRNESS AUDIT
# ====================================

st.divider()

st.subheader(
    "Fairness Audit"
)

st.dataframe(
    fairness_report,
    use_container_width=True
)