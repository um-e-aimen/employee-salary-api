"""
generate_dataset.py
-------------------
Creates a synthetic salary dataset (salary_data.csv) so the model can be
trained anywhere — no external download needed.

Columns:
  - years_experience : float, 0..40
  - education_level  : one of {High School, Bachelors, Masters, PhD}
  - job_role         : one of {Software Engineer, Data Scientist, Manager,
                                HR, Analyst, Designer}
  - hours_per_week   : int, 30..70
  - salary_category  : Low / Medium / High  (the target label)

Run once:  python generate_dataset.py
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

EDUCATION = ["High School", "Bachelors", "Masters", "PhD"]
EDU_BONUS = {"High School": 0, "Bachelors": 10, "Masters": 20, "PhD": 30}

ROLES = ["Software Engineer", "Data Scientist", "Manager", "HR", "Analyst", "Designer"]
ROLE_BONUS = {
    "Software Engineer": 25,
    "Data Scientist":    30,
    "Manager":           28,
    "HR":                10,
    "Analyst":           18,
    "Designer":          15,
}


def make_dataset(n: int = 1500) -> pd.DataFrame:
    years = RNG.uniform(0, 35, size=n).round(1)
    edu   = RNG.choice(EDUCATION, size=n, p=[0.20, 0.45, 0.25, 0.10])
    role  = RNG.choice(ROLES,     size=n)
    hours = RNG.integers(30, 71, size=n)

    # Hidden "salary score" — used only to build the label.
    score = (
        years * 2.0
        + np.array([EDU_BONUS[e]  for e in edu])
        + np.array([ROLE_BONUS[r] for r in role])
        + (hours - 40) * 0.5
        + RNG.normal(0, 8, size=n)            # noise
    )

    # Map score to three classes by quantile so the dataset is balanced.
    q1, q2 = np.quantile(score, [0.33, 0.66])
    category = np.where(score <= q1, "Low",
              np.where(score <= q2, "Medium", "High"))

    return pd.DataFrame({
        "years_experience": years,
        "education_level":  edu,
        "job_role":         role,
        "hours_per_week":   hours,
        "salary_category":  category,
    })


if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("salary_data.csv", index=False)
    print(f"Wrote salary_data.csv  ({len(df)} rows)")
    print(df.head())
    print("\nClass balance:")
    print(df["salary_category"].value_counts())
