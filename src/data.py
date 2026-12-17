
# ==============================================================================
# FILE: src/data.py
# PROJECT: Enterprise Loan Default & Credit Risk Scoring System
# ==============================================================================

# STEP 1: IMPORT LIBRARIES
# ------------------------------------------------------------------------------
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# STEP 2: GENERATE REALISTIC LOAN DATA
# ------------------------------------------------------------------------------
def generate_realistic_loan_data(
    n_samples: int = 1500,
    seed: int = 42
) -> pd.DataFrame:

    # Random number generator ensures reproducible data.
    rng = np.random.default_rng(seed)

    # STEP 2.1: Generate numerical financial features

    annual_income = np.round(
        rng.lognormal(mean=10.8, sigma=0.55, size=n_samples), 2
    )

    loan_amount = np.round(
        rng.uniform(3000.0, 45000.0, size=n_samples), 2
    )

    monthly_debt = np.round(
        rng.normal(1150.0, 550.0, size=n_samples).clip(100.0, None), 2
    )

    credit_utilization = np.round(
        rng.beta(a=2.2, b=3.0, size=n_samples).clip(0.01, 0.99), 4
    )

    num_delinquencies_2y = rng.poisson(
        lam=0.45, size=n_samples
    ).astype(int)

    employment_years = np.round(
        rng.gamma(shape=2.5, scale=2.2, size=n_samples).clip(0.0, 35.0), 1
    )

    # STEP 2.2: Generate categorical features

    credit_grade = rng.choice(
        ["A", "B", "C", "D", "E"],
        size=n_samples,
        p=[0.25, 0.30, 0.22, 0.14, 0.09],
    )

    home_ownership = rng.choice(
        ["RENT", "MORTGAGE", "OWN"],
        size=n_samples,
        p=[0.42, 0.44, 0.14],
    )

    loan_purpose = rng.choice(
        [
            "debt_consolidation",
            "home_improvement",
            "medical",
            "education",
            "business",
        ],
        size=n_samples,
        p=[0.38, 0.20, 0.14, 0.14, 0.14],
    )

    # STEP 2.3: Convert credit grades into numerical risk scores

    grade_risk_map = {
        "A": -0.9,
        "B": -0.4,
        "C": 0.1,
        "D": 0.65,
        "E": 1.25
    }

    grade_risk = np.array([
        grade_risk_map[g] for g in credit_grade
    ])

    # STEP 2.4: Calculate financial ratios

    dti_approx = (
        monthly_debt * 12.0
    ) / np.maximum(annual_income, 1.0)

    loan_to_income = (
        loan_amount / np.maximum(annual_income, 1.0)
    )

    # STEP 2.5: Calculate default risk using log-odds

    log_odds = (
        -1.45
        + 1.85 * dti_approx
        + 1.35 * loan_to_income
        + 1.60 * (credit_utilization - 0.4)
        + 0.55 * num_delinquencies_2y
        - 0.04 * employment_years
        + grade_risk
        + rng.normal(0.0, 0.45, size=n_samples)
    )

    # STEP 2.6: Convert log-odds into probabilities using sigmoid

    default_prob = 1.0 / (
        1.0 + np.exp(-np.clip(log_odds, -20.0, 20.0))
    )

    # Generate binary target:
    # 1 = Loan default
    # 0 = No loan default

    default_flag = rng.binomial(
        1, default_prob, size=n_samples
    ).astype(int)

    # STEP 2.7: Combine all features and target into a DataFrame

    df = pd.DataFrame({
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "monthly_debt": monthly_debt,
        "credit_utilization": credit_utilization,
        "num_delinquencies_2y": num_delinquencies_2y,
        "employment_years": employment_years,
        "credit_grade": credit_grade,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
        "default_flag": default_flag,
    })

    # STEP 2.8: Introduce realistic missing values

    missing_specs = {
        "annual_income": 0.04,
        "monthly_debt": 0.03,
        "employment_years": 0.03,
        "credit_grade": 0.02,
        "home_ownership": 0.02,
    }

    for col, frac in missing_specs.items():

        n_miss = max(1, int(n_samples * frac))

        miss_idx = rng.choice(
            n_samples,
            size=n_miss,
            replace=False
        )

        df.loc[miss_idx, col] = np.nan

    return df


# STEP 3: LOAD DATASET
# ------------------------------------------------------------------------------
def load_dataset(
    csv_path: str | None = None,
    target_col: str = "default_flag",
    n_samples: int = 1500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:

    # If a CSV path is supplied, load the external dataset.
    if csv_path:

        path = Path(csv_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}"
            )

        df = pd.read_csv(path).drop_duplicates().reset_index(drop=True)

        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found. "
                f"Available: {list(df.columns)}"
            )

    # Otherwise, generate our own synthetic loan dataset.
    else:
        df = generate_realistic_loan_data(
            n_samples=n_samples,
            seed=seed
        )

    # Remove rows where the target is missing.
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    # Separate target variable.
    y_raw = df[target_col]

    # Convert categorical targets into numerical labels.
    if (
        y_raw.dtype == object
        or str(y_raw.dtype).startswith("string")
        or str(y_raw.dtype) == "category"
    ):
        y = pd.Series(
            pd.factorize(y_raw)[0],
            index=df.index,
            name=target_col
        )

    else:
        y = y_raw.astype(int)

    # Remove target column from input features.
    X = df.drop(columns=[target_col])

    return X, y


# STEP 4: SUMMARIZE DATASET
# ------------------------------------------------------------------------------
def summarize_dataset(
    X: pd.DataFrame,
    y: pd.Series
) -> dict[str, object]:

    # Count missing values in each feature.
    missing_by_col = {
        col: int(cnt)
        for col, cnt in X.isna().sum().items()
        if int(cnt) > 0
    }

    # Count observations belonging to each target class.
    class_counts = {
        int(k): int(v)
        for k, v in y.value_counts().to_dict().items()
    }

    # Calculate positive class percentage.
    positive_rate = (
        float((y == 1).mean())
        if set(np.unique(y)).issubset({0, 1})
        else float("nan")
    )

    return {
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "missing_by_col": missing_by_col,
        "class_counts": class_counts,
        "positive_rate": positive_rate,
    }
