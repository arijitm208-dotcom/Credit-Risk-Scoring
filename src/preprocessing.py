
# ==============================================================================
# FILE: src/preprocessing.py
# PROJECT: Enterprise Loan Default & Credit Risk Scoring System
#
# PURPOSE:
# 1. Identify numerical and categorical columns.
# 2. Handle missing numerical values using median imputation.
# 3. Handle missing categorical values using most-frequent imputation.
# 4. Encode categorical variables using One-Hot Encoding.
# 5. Scale numerical variables using StandardScaler.
# 6. Combine all preprocessing steps into one reusable pipeline.
# ==============================================================================

from __future__ import annotations

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def identify_feature_types(
    X: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """
    Identify numerical and categorical columns.

    Parameters
    ----------
    X : pd.DataFrame
        Input feature dataset.

    Returns
    -------
    numerical_features : list[str]
        Names of numerical columns.

    categorical_features : list[str]
        Names of categorical columns.
    """

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    return numerical_features, categorical_features


def build_preprocessor(
    X: pd.DataFrame,
) -> ColumnTransformer:
    """
    Build a complete preprocessing pipeline.

    Numerical pipeline:
        1. Fill missing values using median.
        2. Standardize numerical values.

    Categorical pipeline:
        1. Fill missing values using most frequent value.
        2. Convert categories into numerical columns using One-Hot Encoding.

    Parameters
    ----------
    X : pd.DataFrame
        Training feature dataset.

    Returns
    -------
    ColumnTransformer
        Combined preprocessing transformer.
    """

    numerical_features, categorical_features = (
        identify_feature_types(X)
    )

    # --------------------------------------------------------------------------
    # Numerical preprocessing
    # --------------------------------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    # --------------------------------------------------------------------------
    # Categorical preprocessing
    # --------------------------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    # --------------------------------------------------------------------------
    # Combine numerical and categorical pipelines
    # --------------------------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names(
    preprocessor: ColumnTransformer,
) -> list[str]:
    """
    Return the names of features generated after preprocessing.

    Useful for understanding the transformed dataset.
    """

    return preprocessor.get_feature_names_out().tolist()
