# Lab Task 1 — Employee Salary Prediction API

A Machine Learning REST API built with **Python + Flask + scikit-learn** that
predicts an employee's salary **category** (Low / Medium / High) from four
inputs:

| Field              | Type    | Example              |
| ------------------ | ------- | -------------------- |
| `years_experience` | number  | `5.5`                |
| `education_level`  | string  | `Bachelors`          |
| `job_role`         | string  | `Software Engineer`  |
| `hours_per_week`   | integer | `45`                 |

**Valid `education_level`**: `High School`, `Bachelors`, `Masters`, `PhD`
**Valid `job_role`**: `Software Engineer`, `Data Scientist`, `Manager`, `HR`, `Analyst`, `Designer`

---

## Project Structure

```
Task1_Employee_Salary_API/
├── app.py                  # Flask API (endpoints: /, /health, /predict)
├── generate_dataset.py     # Builds synthetic salary_data.csv
├── train_model.py          # Trains RandomForest -> salary_model.pkl
├── test_api.py             # Quick smoke test (also for Postman fallback)
├── requirements.txt        # Pip dependencies
├── Procfile                # Railway start command (gunicorn)
├── runtime.txt             # Pins Python 3.11
├── nixpacks.toml           # Trains the model during Railway build
├── .gitignore
└── README.md               # this file
```

---

## 1. Run locally

```bash
# 1. (Recommended) create a virtual env
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset and train the model (creates salary_model.pkl)
python generate_dataset.py
python train_model.py

# 4. Start the API
python app.py
# -> Running on http://0.0.0.0:5000
```

Quick test:

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"years_experience":5.5,"education_level":"Bachelors","job_role":"Software Engineer","hours_per_week":45}'
```

Or run the bundled smoke test:

```bash
python test_api.py
```

---

## 2. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Employee Salary Prediction API"
git branch -M main
git remote add origin https://github.com/<your-username>/employee-salary-api.git
git push -u origin main
```

---

## 3. Deploy to Railway

1. Go to **https://railway.app** → New Project → Deploy from GitHub repo.
2. Pick this repository.
3. Railway auto-detects Python and uses `nixpacks.toml`, which:
   * installs `requirements.txt`
   * runs `generate_dataset.py` then `train_model.py`
     (so `salary_model.pkl` is baked into the image)
   * starts the app with `gunicorn app:app --bind 0.0.0.0:$PORT`
4. Once deployed, Railway gives you a public URL like
   `https://employee-salary-api-production.up.railway.app`.

---

## 4. Test with Postman

| Method | URL                                   | Body                |
| ------ | ------------------------------------- | ------------------- |
| GET    | `<base_url>/`                         | —                   |
| GET    | `<base_url>/health`                   | —                   |
| POST   | `<base_url>/predict`                  | raw JSON (below)    |

**Example POST body (raw → JSON):**

```json
{
  "years_experience": 5.5,
  "education_level": "Bachelors",
  "job_role": "Software Engineer",
  "hours_per_week": 45
}
```

**Example response:**

```json
{
  "input": {
    "years_experience": 5.5,
    "education_level": "Bachelors",
    "job_role": "Software Engineer",
    "hours_per_week": 45
  },
  "predicted_category": "Medium",
  "class_probabilities": {
    "High":   0.18,
    "Low":    0.10,
    "Medium": 0.72
  }
}
```

---

## Submission

* **GitHub repo link**:  `https://github.com/<you>/employee-salary-api`
* **Railway deployed URL**:  `https://<your-app>.up.railway.app`
