
# ==============================================================================
# FILE: app.py
# PROJECT: Enterprise Loan Default & Credit Risk Scoring System
#
# PURPOSE:
# 1. Create a professional Streamlit web application.
# 2. Accept loan applicant information through a web interface.
# 3. Connect to our existing trained machine-learning model.
# 4. Predict loan default probability.
# 5. Display the credit-risk assessment.
# ==============================================================================

import streamlit as st
import pandas as pd

from src.predict import (
    load_trained_model,
    create_applicant,
    predict_default,
)


# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="Credit Risk Scoring System",
    page_icon="🏦",
    layout="wide",
)


# ==============================================================================
# 2. CUSTOM APPLICATION DESIGN
# ==============================================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #2563EB;
        text-align: center;
    }

    .subtitle {
        font-size: 16px;
        color: #64748B;
        text-align: center;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 600;
        color: #2563EB;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 3. APPLICATION HEADER
# ==============================================================================

st.markdown(
    '<div class="main-title">🏦 CREDIT RISK SCORING SYSTEM</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Enterprise Loan Default Prediction & Risk Assessment'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# ==============================================================================
# 4. LOAD TRAINED MACHINE LEARNING MODEL
# ==============================================================================

@st.cache_resource
def get_model():

    return load_trained_model()


try:

    model = get_model()

    st.success("Machine Learning Model Loaded Successfully!")

except Exception as error:

    st.error(f"Unable to load trained model: {error}")

    st.stop()


# ==============================================================================
# 5. APPLICANT INFORMATION FORM
# ==============================================================================

st.markdown(
    '<div class="section-title">Applicant Financial Information</div>',
    unsafe_allow_html=True,
)

st.write(
    "Enter the applicant's financial and credit information "
    "to generate a credit-risk prediction."
)


with st.form("credit_risk_form"):

    # --------------------------------------------------------------------------
    # 5.1 NUMERICAL FINANCIAL INFORMATION
    # --------------------------------------------------------------------------

    st.subheader("Financial Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        annual_income = st.number_input(
            "Annual Income (₹)",
            min_value=0.0,
            value=60000.0,
            step=10000.0,
        )

    with col2:

        loan_amount = st.number_input(
            "Loan Amount (₹)",
            min_value=0.0,
            value=20000.0,
            step=10000.0,
        )

    with col3:

        monthly_debt = st.number_input(
            "Monthly Debt (₹)",
            min_value=0.0,
            value=1000.0,
            step=1000.0,
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        credit_utilization = st.slider(
            "Credit Utilization",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.01,
        )

    with col5:

        num_delinquencies_2y = st.number_input(
            "Delinquencies in Last 2 Years",
            min_value=0,
            max_value=50,
            value=1,
            step=1,
        )

    with col6:

        employment_years = st.number_input(
            "Employment Experience (Years)",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=1.0,
        )

    st.divider()

    # --------------------------------------------------------------------------
    # 5.2 CATEGORICAL INFORMATION
    # --------------------------------------------------------------------------

    st.subheader("Credit & Applicant Information")

    col7, col8, col9 = st.columns(3)

    with col7:

        credit_grade = st.selectbox(
            "Credit Grade",
            ["A", "B", "C", "D", "E"],
            index=1,
        )

    with col8:

        home_ownership = st.selectbox(
            "Home Ownership",
            ["RENT", "MORTGAGE", "OWN"],
            index=1,
        )

    with col9:

        loan_purpose = st.selectbox(
            "Loan Purpose",
            [
                "debt_consolidation",
                "home_improvement",
                "medical",
                "education",
                "business",
            ],
        )

    st.divider()

    # --------------------------------------------------------------------------
    # 5.3 SUBMIT BUTTON
    # --------------------------------------------------------------------------

    submitted = st.form_submit_button(
        "🔍 Assess Credit Risk",
        use_container_width=True,
    )


# ==============================================================================
# 6. GENERATE CREDIT RISK PREDICTION
# ==============================================================================

if submitted:

    # Create applicant DataFrame using existing project function.
    applicant = create_applicant(

        annual_income=annual_income,

        loan_amount=loan_amount,

        monthly_debt=monthly_debt,

        credit_utilization=credit_utilization,

        num_delinquencies_2y=num_delinquencies_2y,

        employment_years=employment_years,

        credit_grade=credit_grade,

        home_ownership=home_ownership,

        loan_purpose=loan_purpose,

    )

    # Generate prediction using the trained model.
    result = predict_default(
        model,
        applicant,
    )

    st.divider()

    st.markdown(
        '<div class="section-title">Credit Risk Assessment Results</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # 6.1 DISPLAY PREDICTION
    # --------------------------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        if result["default_prediction"] == 1:

            st.metric(
                "Predicted Outcome",
                "DEFAULT",
            )

        else:

            st.metric(
                "Predicted Outcome",
                "NO DEFAULT",
            )

    with col2:

        st.metric(
            "Probability of Default",
            f'{result["default_percentage"]}%',
        )

    with col3:

        st.metric(
            "Risk Category",
            result["risk_category"],
        )

    # --------------------------------------------------------------------------
    # 6.2 VISUAL RISK INDICATOR
    # --------------------------------------------------------------------------

    st.subheader("Default Probability Indicator")

    st.progress(
        result["default_probability"],
    )

    st.write(
        f'Estimated probability of default: '
        f'{result["default_percentage"]}%'
    )

    # --------------------------------------------------------------------------
    # 6.3 RISK CATEGORY MESSAGE
    # --------------------------------------------------------------------------

    if result["risk_category"] == "LOW":

        st.success(
            "LOW RISK: The model estimates a relatively low "
            "probability of loan default."
        )

    elif result["risk_category"] == "MEDIUM":

        st.warning(
            "MEDIUM RISK: The model estimates a moderate "
            "probability of loan default."
        )

    else:

        st.error(
            "HIGH RISK: The model estimates a relatively high "
            "probability of loan default."
        )

    # --------------------------------------------------------------------------
    # 6.4 APPLICANT INFORMATION SUMMARY
    # --------------------------------------------------------------------------

    st.subheader("Applicant Information Summary")

    st.dataframe(
        applicant,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------------------------
    # 6.5 EDUCATIONAL DISCLAIMER
    # --------------------------------------------------------------------------

    st.info(
        "Disclaimer: This is an educational machine-learning "
        "prediction using synthetic training data. It is not a "
        "real lending decision or a validated credit assessment."
    )


# ==============================================================================
# 7. APPLICATION FOOTER
# ==============================================================================

st.divider()

st.caption(
    "Enterprise Credit Risk Scoring System | "
    "Powered by Python, Scikit-learn & Streamlit"
)
