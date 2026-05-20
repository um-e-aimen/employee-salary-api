"""
app.py — Employee Salary Prediction API (Task 1)

A Flask REST API that predicts an employee's salary category
(Low / Medium / High) from:
  - years_experience  (number, e.g. 5.5)
  - education_level   ("High School" | "Bachelors" | "Masters" | "PhD")
  - job_role          ("Software Engineer" | "Data Scientist" | "Manager"
                       | "HR" | "Analyst" | "Designer")
  - hours_per_week    (integer, e.g. 40)

Endpoints
---------
GET  /          -> service info + usage example
GET  /health    -> health check (for Railway)
POST /predict   -> JSON in, JSON out

Locally:
    python generate_dataset.py
    python train_model.py
    python app.py

Production (Railway uses Procfile -> gunicorn):
    gunicorn app:app
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

MODEL_PATH = "salary_model.pkl"

VALID_EDUCATION = {"High School", "Bachelors", "Masters", "PhD"}
VALID_ROLES = {
    "Software Engineer", "Data Scientist", "Manager",
    "HR", "Analyst", "Designer",
}

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Model loading — load once at startup, not per request.
# ---------------------------------------------------------------------------
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run train_model.py before starting the API."
        )
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
    MODEL_LOAD_ERROR = None
except Exception as exc:  # pragma: no cover - shown via /health
    model = None
    MODEL_LOAD_ERROR = str(exc)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def validate_payload(data):
    """Return (cleaned_dict, error_message). error_message is None on success."""
    if not isinstance(data, dict):
        return None, "Request body must be a JSON object."

    required = ["years_experience", "education_level", "job_role", "hours_per_week"]
    missing  = [k for k in required if k not in data]
    if missing:
        return None, f"Missing field(s): {', '.join(missing)}"

    try:
        years = float(data["years_experience"])
        hours = int  (data["hours_per_week"])
    except (TypeError, ValueError):
        return None, "years_experience must be a number and hours_per_week an integer."

    if not (0 <= years <= 60):
        return None, "years_experience must be between 0 and 60."
    if not (1 <= hours <= 100):
        return None, "hours_per_week must be between 1 and 100."

    edu = str(data["education_level"]).strip()
    if edu not in VALID_EDUCATION:
        return None, f"education_level must be one of {sorted(VALID_EDUCATION)}."

    role = str(data["job_role"]).strip()
    if role not in VALID_ROLES:
        return None, f"job_role must be one of {sorted(VALID_ROLES)}."

    return {
        "years_experience": years,
        "education_level":  edu,
        "job_role":         role,
        "hours_per_week":   hours,
    }, None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "service": "Employee Salary Prediction API",
        "version": "1.0",
        "model_loaded": model is not None,
        "endpoints": {
            "GET  /":         "service info",
            "GET  /health":   "health check",
            "POST /predict":  "predict salary category",
        },
        "example_request": {
            "years_experience": 5.5,
            "education_level":  "Bachelors",
            "job_role":         "Software Engineer",
            "hours_per_week":   45,
        },
        "valid_values": {
            "education_level": sorted(VALID_EDUCATION),
            "job_role":        sorted(VALID_ROLES),
        },
    })


@app.route("/health", methods=["GET"])
def health():
    if model is None:
        return jsonify({"status": "error", "detail": MODEL_LOAD_ERROR}), 503
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded", "detail": MODEL_LOAD_ERROR}), 503

    data = request.get_json(silent=True)
    cleaned, err = validate_payload(data)
    if err:
        return jsonify({"error": err}), 400

    X = pd.DataFrame([cleaned])
    pred = model.predict(X)[0]

    # Confidence scores (RandomForest gives predict_proba)
    proba_response = {}
    if hasattr(model, "predict_proba"):
        proba   = model.predict_proba(X)[0]
        classes = list(model.classes_)
        proba_response = {
            c: float(round(p, 4)) for c, p in zip(classes, proba)
        }

    return jsonify({
        "input":                 cleaned,
        "predicted_category":    str(pred),
        "class_probabilities":   proba_response,
    })


# ---------------------------------------------------------------------------
# Error handlers — always return JSON, never HTML.
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found",
                    "hint":  "Use GET / for the endpoint list."}), 404


@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify({"error": "Method not allowed",
                    "hint":  "Use GET / or POST /predict."}), 405


# ---------------------------------------------------------------------------
# Local entry point.  Railway uses gunicorn (see Procfile) and ignores this.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
