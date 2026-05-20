"""
test_api.py — Quick smoke test for the Employee Salary Prediction API.

Usage:
    # Local:
    python test_api.py
    # Against deployed Railway URL:
    python test_api.py https://your-app.up.railway.app
"""

import json
import sys

import requests


def test(base_url: str) -> None:
    print(f"Testing API at: {base_url}\n")

    # ---- health ---------------------------------------------------------
    r = requests.get(f"{base_url}/health", timeout=15)
    print("GET /health ->", r.status_code, r.json())
    print()

    # ---- /predict -------------------------------------------------------
    cases = [
        {"years_experience": 1.0,  "education_level": "High School",
         "job_role": "HR",                "hours_per_week": 35},
        {"years_experience": 5.5,  "education_level": "Bachelors",
         "job_role": "Software Engineer", "hours_per_week": 45},
        {"years_experience": 15.0, "education_level": "PhD",
         "job_role": "Data Scientist",    "hours_per_week": 50},
    ]
    for i, payload in enumerate(cases, 1):
        r = requests.post(f"{base_url}/predict", json=payload, timeout=15)
        print(f"POST /predict case {i}:  {r.status_code}")
        print("  in :", payload)
        print("  out:", json.dumps(r.json(), indent=2))
        print()

    # ---- bad input ------------------------------------------------------
    bad = {"years_experience": "lots", "education_level": "Bachelors",
           "job_role": "Software Engineer", "hours_per_week": 40}
    r = requests.post(f"{base_url}/predict", json=bad, timeout=15)
    print("Bad input ->", r.status_code, r.json())


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"
    test(url.rstrip("/"))
