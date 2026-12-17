
# ==============================================================================
# FILE: src/predict.py
# PROJECT: Enterprise Loan Default & Credit Risk Scoring System
#
# PURPOSE:
# 1. Load the previously trained machine-learning model.
# 2. Accept new loan applicant information.
# 3. Apply the same preprocessing used during training.
# 4. Predict whether the applicant may default.
# 5. Calculate the probability of default.
# 6. Display a simple credit-risk assessment.
# ==============================================================================

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


# ==============================================================================
# 1. PROJECT PATHS
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model.joblib"


# ==============================================================================
# 2. LOAD TRAINED MODEL
# ==============================================================================

def load_trained_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}. "
            "Please run python -m src.train first."
        )

    model = joblib.load(MODEL_PATH)

    print("Trained model loaded successfully.")

    return model


# ==============================================================================
# 3. CREATE NEW LOAN APPLICANT DATA
# ==============================================================================

def create_applicant(
    annual_income: float,
    loan_amount: float,
    monthly_debt: float,
    credit_utilization: float,
    num_delinquencies_2y: int,
    employment_years: float,
    credit_grade: str,
    home_ownership: str,
    loan_purpose: str,
) -> pd.DataFrame:

    applicant = pd.DataFrame([{

        "annual_income": annual_income,

        "loan_amount": loan_amount,

        "monthly_debt": monthly_debt,

        "credit_utilization": credit_utilization,

        "num_delinquencies_2y": num_delinquencies_2y,

        "employment_years": employment_years,

        "credit_grade": credit_grade,

        "home_ownership": home_ownership,

        "loan_purpose": loan_purpose,

    }])

    return applicant


# ==============================================================================
# 4. PREDICT CREDIT DEFAULT RISK
# ==============================================================================

def predict_default(
    model,
    applicant: pd.DataFrame,
) -> dict:

    # Predict the applicant's class.
    prediction = int(
        model.predict(applicant)[0]
    )

    # Calculate probability of default.
    probabilities = model.predict_proba(applicant)[0]

    # Locate the probability corresponding to class 1.
    default_class_index = list(
        model.classes_
    ).index(1)

    default_probability = float(
        probabilities[default_class_index]
    )

    # Convert probability into percentage.
    default_percentage = default_probability * 100

    # Basic illustrative risk categorization.
    if default_percentage < 30:

        risk_category = "LOW"

    elif default_percentage < 60:

        risk_category = "MEDIUM"

    else:

        risk_category = "HIGH"

    result = {

        "default_prediction": prediction,

        "default_probability": round(
            default_probability,
            4
        ),

        "default_percentage": round(
            default_percentage,
            2
        ),

        "risk_category": risk_category,

    }

    return result


# ==============================================================================
# 5. DISPLAY PREDICTION RESULT
# ==============================================================================

def display_result(
    applicant: pd.DataFrame,
    result: dict,
) -> None:

    print("\n" + "=" * 65)

    print("LOAN APPLICANT CREDIT RISK ASSESSMENT")

    print("=" * 65)

    print("\nAPPLICANT INFORMATION:")

    print(
        applicant.to_string(
            index=False
        )
    )

    print("\nPREDICTION RESULTS:")

    if result["default_prediction"] == 1:

        print("Predicted outcome: DEFAULT")

    else:

        print("Predicted outcome: NO DEFAULT")

    print(
        f"Probability of default: "
        f"{result['default_percentage']}%"
    )

    print(
        f"Risk category: {result['risk_category']}"
    )

    print("=" * 65)

    print(
        "\nNote: This is an educational prediction using "
        "synthetic training data. It is not a real lending decision."
    )


# ==============================================================================
# 6. MAIN EXECUTION FUNCTION
# ==============================================================================

def main():

    print("\nCREDIT RISK PREDICTION SYSTEM")

    # Load previously saved model.
    model = load_trained_model()

    # Example applicant information.
    applicant = create_applicant(

        annual_income=750000,

        loan_amount=250000,

        monthly_debt=12000,

        credit_utilization=0.45,

        num_delinquencies_2y=1,

        employment_years=5,

        credit_grade="B",

        home_ownership="MORTGAGE",

        loan_purpose="debt_consolidation",

    )

    # Generate prediction.
    result = predict_default(
        model,
        applicant
    )

    # Display result.
    display_result(
        applicant,
        result
    )


# ==============================================================================
# 7. SCRIPT ENTRY POINT
# ==============================================================================

if __name__ == "__main__":

    main()
