"""
train_model.py
--------------
Trains a Random Forest classifier on salary_data.csv to predict
salary_category from {years_experience, education_level, job_role,
hours_per_week}.

Saves the fitted Pipeline to salary_model.pkl using joblib.

Run:  python train_model.py
"""

import os
import joblib
import pandas as pd

from sklearn.compose       import ColumnTransformer
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline      import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH  = "salary_data.csv"
MODEL_PATH = "salary_model.pkl"

NUMERIC     = ["years_experience", "hours_per_week"]
CATEGORICAL = ["education_level", "job_role"]
TARGET      = "salary_category"


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run: python generate_dataset.py first."
        )
    return pd.read_csv(DATA_PATH)


def build_pipeline() -> Pipeline:
    # sklearn changed the kwarg name in 1.2; this works on both old and new.
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", ohe,              CATEGORICAL),
    ])

    return Pipeline([
        ("preprocess", preprocessor),
        ("model",      RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        )),
    ])


def main() -> None:
    df = load_data()
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.3f}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipe, MODEL_PATH)
    print(f"Model saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
