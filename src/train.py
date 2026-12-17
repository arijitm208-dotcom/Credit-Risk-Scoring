
# ==============================================================================
# FILE: src/train.py
# PROJECT: Enterprise Loan Default & Credit Risk Scoring System
#
# PURPOSE:
# 1. Load loan data.
# 2. Split data into training and testing sets.
# 3. Build preprocessing and machine-learning pipelines.
# 4. Train multiple classification models.
# 5. Evaluate models using classification metrics.
# 6. Compare models and select the best one.
# 7. Save the best complete pipeline.
# ==============================================================================

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_dataset, summarize_dataset
from src.preprocessing import build_preprocessor


# ==============================================================================
# 1. PROJECT PATHS
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==============================================================================
# 2. RANDOM STATE
# ==============================================================================

RANDOM_STATE = 42


# ==============================================================================
# 3. DEFINE MACHINE-LEARNING MODELS
# ==============================================================================

def get_models() -> dict:

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),

        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=RANDOM_STATE,
        ),
    }

    return models


# ==============================================================================
# 4. EVALUATE A TRAINED MODEL
# ==============================================================================

def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {

        "accuracy": accuracy_score(
            y_test,
            y_pred
        ),

        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            y_prob
        ),
    }

    return metrics


# ==============================================================================
# 5. TRAIN ALL MODELS
# ==============================================================================

def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict:

    models = get_models()

    trained_models = {}

    for model_name, classifier in models.items():

        print("\n" + "=" * 70)

        print(f"Training: {model_name}")

        print("=" * 70)

        # Build a fresh preprocessing pipeline for each model.
        preprocessor = build_preprocessor(X_train)

        # Combine preprocessing and classification.
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )

        # Fit the complete pipeline using training data only.
        pipeline.fit(
            X_train,
            y_train
        )

        trained_models[model_name] = pipeline

        print(f"{model_name} training completed.")

    return trained_models


# ==============================================================================
# 6. COMPARE MODEL PERFORMANCE
# ==============================================================================

def compare_models(
    trained_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:

    results = []

    for model_name, model in trained_models.items():

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        metrics["model"] = model_name

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]
    ]

    results_df = results_df.sort_values(
        by="roc_auc",
        ascending=False
    ).reset_index(drop=True)

    return results_df


# ==============================================================================
# 7. SAVE THE BEST MODEL
# ==============================================================================

def save_best_model(
    best_model: Pipeline,
    best_model_name: str,
    results_df: pd.DataFrame,
) -> None:

    model_path = ARTIFACTS_DIR / "best_model.joblib"

    metrics_path = ARTIFACTS_DIR / "model_metrics.json"

    # Save the complete pipeline, including preprocessing.
    joblib.dump(
        best_model,
        model_path
    )

    # Save model comparison results.
    results_df.to_json(
        metrics_path,
        orient="records",
        indent=4
    )

    metadata = {

        "best_model": best_model_name,

        "selection_metric": "roc_auc",

        "model_path": str(model_path),

        "metrics_path": str(metrics_path),
    }

    metadata_path = ARTIFACTS_DIR / "model_metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nBest model saved successfully.")

    print(f"Model location: {model_path}")


# ==============================================================================
# 8. MAIN EXECUTION FUNCTION
# ==============================================================================

def main():

    print("\n" + "#" * 70)

    print("ENTERPRISE CREDIT RISK SCORING SYSTEM")

    print("#" * 70)

    # --------------------------------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------------------------------

    print("\nSTEP 1: Loading loan dataset...")

    X, y = load_dataset()

    dataset_summary = summarize_dataset(
        X,
        y
    )

    print("\nDataset Summary:")

    print(
        json.dumps(
            dataset_summary,
            indent=4
        )
    )

    # --------------------------------------------------------------------------
    # STEP 2: SPLIT DATA
    # --------------------------------------------------------------------------

    print("\nSTEP 2: Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Training records: {len(X_train)}")

    print(f"Testing records: {len(X_test)}")

    # --------------------------------------------------------------------------
    # STEP 3: TRAIN MODELS
    # --------------------------------------------------------------------------

    print("\nSTEP 3: Training machine-learning models...")

    trained_models = train_models(
        X_train,
        y_train
    )

    # --------------------------------------------------------------------------
    # STEP 4: COMPARE MODELS
    # --------------------------------------------------------------------------

    print("\nSTEP 4: Evaluating model performance...")

    results_df = compare_models(
        trained_models,
        X_test,
        y_test
    )

    print("\nMODEL COMPARISON RESULTS:")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------------------------
    # STEP 5: SELECT BEST MODEL
    # --------------------------------------------------------------------------

    best_model_name = results_df.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    print("\n" + "=" * 70)

    print(f"BEST MODEL: {best_model_name}")

    print("=" * 70)

    # --------------------------------------------------------------------------
    # STEP 6: CLASSIFICATION REPORT
    # --------------------------------------------------------------------------

    y_pred = best_model.predict(X_test)

    print("\nCLASSIFICATION REPORT:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("CONFUSION MATRIX:")

    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    # --------------------------------------------------------------------------
    # STEP 7: SAVE BEST MODEL
    # --------------------------------------------------------------------------

    print("\nSTEP 7: Saving model artifacts...")

    save_best_model(
        best_model,
        best_model_name,
        results_df
    )

    print("\n" + "#" * 70)

    print("MODEL TRAINING COMPLETED SUCCESSFULLY")

    print("#" * 70)


# ==============================================================================
# 9. SCRIPT ENTRY POINT
# ==============================================================================

if __name__ == "__main__":

    main()
