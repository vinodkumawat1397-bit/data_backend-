"""Reproducible synthetic sample datasets for testing and demonstration."""

from typing import Dict, List
import numpy as np
import pandas as pd


SAMPLE_CATALOG: List[Dict] = [
    {
        "key": "student_performance",
        "name": "Student Performance Dataset",
        "description": "Academic performance metrics with study hours, attendance, parental education, test prep, and exam scores.",
        "rows": 320,
        "columns": 10,
        "recommended_workflows": ["EDA", "Correlation & Regression", "t-test / ANOVA", "Score Prediction"],
    },
    {
        "key": "sales_analysis",
        "name": "Retail & Marketing Sales Dataset",
        "description": "Monthly regional sales with ad spend across channels, discounts, customer traffic, and revenue.",
        "rows": 360,
        "columns": 9,
        "recommended_workflows": ["Time & Channel EDA", "Ad Spend Regression", "Regional ANOVA"],
    },
    {
        "key": "customer_segmentation",
        "name": "Customer Segmentation Dataset",
        "description": "E-commerce customer behavior including tenure, annual income, spending score, purchase frequency, and churn.",
        "rows": 400,
        "columns": 9,
        "recommended_workflows": ["K-Means Clustering", "PCA", "Churn Classification"],
    },
    {
        "key": "employee_salary",
        "name": "Employee Compensation & Experience Dataset",
        "description": "HR compensation data with department, role level, years of experience, performance rating, and salary.",
        "rows": 300,
        "columns": 8,
        "recommended_workflows": ["Salary Regression", "Group Comparison", "Outlier & Bias Check"],
    },
    {
        "key": "healthcare_synthetic",
        "name": "Clinical Health Risk Synthetic Dataset",
        "description": "Synthetic patient checkup indicators including age, BMI, blood pressure, cholesterol, glucose, and risk class.",
        "rows": 420,
        "columns": 10,
        "recommended_workflows": ["Risk Classification", "Normality & Nonparametric Tests", "Missing Value Cleaning"],
    },
]


def build_sample_dataframe(sample_key: str) -> pd.DataFrame:
    """Generate deterministic synthetic sample dataset by key."""
    rng = np.random.default_rng(42)

    if sample_key == "student_performance":
        n = 320
        study_hours = np.round(rng.normal(14.0, 4.5, n).clip(1, 30), 1)
        attendance_pct = np.round(rng.normal(84.0, 10.0, n).clip(45, 100), 1)
        sleep_hours = np.round(rng.normal(7.0, 1.1, n).clip(4.0, 10.0), 1)
        prep_course = rng.choice(["Completed", "None"], size=n, p=[0.42, 0.58])
        parent_edu = rng.choice(["High School", "Bachelor", "Master", "PhD"], size=n, p=[0.30, 0.40, 0.22, 0.08])
        gender = rng.choice(["Female", "Male"], size=n)
        practice_tests = rng.integers(0, 8, size=n)

        bonus_prep = np.where(prep_course == "Completed", 6.5, 0.0)
        bonus_edu = np.select(
            [parent_edu == "PhD", parent_edu == "Master", parent_edu == "Bachelor"],
            [5.0, 3.0, 1.5],
            default=0.0,
        )
        math_score = np.round(
            (32 + 1.8 * study_hours + 0.25 * attendance_pct + bonus_prep + bonus_edu + rng.normal(0, 6.5, n)).clip(20, 100),
            1,
        )
        reading_score = np.round(
            (36 + 1.3 * study_hours + 0.22 * attendance_pct + 1.4 * sleep_hours + bonus_prep * 0.8 + rng.normal(0, 6.0, n)).clip(25, 100),
            1,
        )
        passed = np.where((math_score + reading_score) / 2 >= 78, "Yes", "No")

        df = pd.DataFrame(
            {
                "student_id": [f"STU-{1000 + i}" for i in range(n)],
                "gender": gender,
                "parent_education": parent_edu,
                "test_prep": prep_course,
                "study_hours_per_week": study_hours,
                "attendance_pct": attendance_pct,
                "sleep_hours": sleep_hours,
                "practice_tests_taken": practice_tests,
                "math_score": math_score,
                "reading_score": reading_score,
                "passed_exam": passed,
            }
        )
        # Inject realistic missing values and a few duplicates for cleaning workflow
        df.loc[rng.choice(n, 10, replace=False), "sleep_hours"] = np.nan
        df.loc[rng.choice(n, 8, replace=False), "attendance_pct"] = np.nan
        df = pd.concat([df, df.iloc[:3]], ignore_index=True)
        return df

    if sample_key == "sales_analysis":
        n = 360
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        regions = rng.choice(["North", "South", "East", "West"], size=n)
        channel = rng.choice(["Digital", "Retail", "Partner"], size=n, p=[0.48, 0.34, 0.18])
        ad_spend = np.round(rng.uniform(500, 8500, n), 2)
        discount_pct = np.round(rng.choice([0, 5, 10, 15, 20], size=n, p=[0.3, 0.25, 0.25, 0.12, 0.08]), 1)
        website_visits = (ad_spend * 0.42 + rng.normal(400, 180, n)).clip(100, 6000).astype(int)
        region_mult = np.select([regions == "North", regions == "West"], [1.12, 1.06], default=1.0)
        units_sold = ((website_visits * 0.035 + discount_pct * 1.4) * region_mult + rng.normal(0, 8, n)).clip(5, 350).astype(int)
        revenue = np.round(units_sold * (120 - discount_pct * 1.1) + rng.normal(0, 350, n), 2)

        df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "region": regions,
                "sales_channel": channel,
                "ad_spend_usd": ad_spend,
                "discount_pct": discount_pct,
                "website_visits": website_visits,
                "units_sold": units_sold,
                "revenue_usd": revenue,
                "campaign_active": np.where(ad_spend > 3500, "Yes", "No"),
            }
        )
        df.loc[rng.choice(n, 9, replace=False), "ad_spend_usd"] = np.nan
        return df

    if sample_key == "customer_segmentation":
        n = 400
        segment_seed = rng.choice([0, 1, 2], size=n, p=[0.35, 0.40, 0.25])
        age = np.where(segment_seed == 0, rng.normal(27, 5, n), np.where(segment_seed == 1, rng.normal(41, 7, n), rng.normal(54, 8, n))).clip(18, 75).astype(int)
        annual_income_k = np.where(segment_seed == 0, rng.normal(38, 9, n), np.where(segment_seed == 1, rng.normal(72, 14, n), rng.normal(112, 18, n))).clip(18, 175).round(1)
        spending_score = np.where(segment_seed == 0, rng.normal(76, 11, n), np.where(segment_seed == 1, rng.normal(48, 13, n), rng.normal(82, 10, n))).clip(5, 100).round(1)
        tenure_months = rng.integers(1, 72, size=n)
        purchases_per_year = np.round((spending_score * 0.28 + tenure_months * 0.12 + rng.normal(0, 3, n)).clip(1, 50), 0).astype(int)
        membership = rng.choice(["Basic", "Silver", "Gold"], size=n, p=[0.45, 0.35, 0.20])
        churn_prob = 1 / (1 + np.exp(-(-1.2 - 0.03 * tenure_months - 0.04 * purchases_per_year + 0.015 * age)))
        churned = np.where(rng.random(n) < churn_prob, "Yes", "No")

        return pd.DataFrame(
            {
                "customer_id": [f"CUST-{2000 + i}" for i in range(n)],
                "age": age,
                "gender": rng.choice(["Female", "Male"], size=n),
                "membership_tier": membership,
                "annual_income_k": annual_income_k,
                "spending_score": spending_score,
                "tenure_months": tenure_months,
                "purchases_per_year": purchases_per_year,
                "churned": churned,
            }
        )

    if sample_key == "employee_salary":
        n = 300
        dept = rng.choice(["Engineering", "Data Science", "Sales", "Marketing", "Operations"], size=n, p=[0.28, 0.18, 0.22, 0.16, 0.16])
        level = rng.choice(["Junior", "Mid", "Senior", "Lead"], size=n, p=[0.28, 0.36, 0.26, 0.10])
        exp_map = {"Junior": 1.8, "Mid": 5.0, "Senior": 9.2, "Lead": 13.5}
        years_exp = np.round([max(0.5, rng.normal(exp_map[lv], 1.6)) for lv in level], 1)
        dept_base = np.select(
            [dept == "Engineering", dept == "Data Science", dept == "Sales"],
            [18000, 20000, 9000],
            default=5000,
        )
        level_base = np.select(
            [level == "Lead", level == "Senior", level == "Mid"],
            [65000, 42000, 22000],
            default=8000,
        )
        perf = np.round(rng.normal(3.6, 0.65, n).clip(1.5, 5.0), 2)
        salary = np.round(42000 + dept_base + level_base + years_exp * 2900 + perf * 3500 + rng.normal(0, 5500, n), 0)
        # Add 2 legitimate high-earner outliers
        salary[5] = 245000
        salary[42] = 232000

        return pd.DataFrame(
            {
                "employee_id": [f"EMP-{300 + i}" for i in range(n)],
                "department": dept,
                "role_level": level,
                "education": rng.choice(["Bachelor", "Master", "PhD"], size=n, p=[0.55, 0.35, 0.10]),
                "years_experience": years_exp,
                "performance_rating": perf,
                "remote_work": rng.choice(["Hybrid", "Remote", "Onsite"], size=n, p=[0.45, 0.35, 0.20]),
                "annual_salary_usd": salary,
            }
        )

    if sample_key == "healthcare_synthetic":
        n = 420
        age = rng.integers(22, 82, size=n)
        bmi = np.round(rng.normal(27.2, 4.9, n).clip(16.5, 46.0), 1)
        systolic_bp = np.round((96 + 0.55 * age + 0.75 * bmi + rng.normal(0, 10, n)).clip(88, 195), 0)
        cholesterol = np.round((145 + 0.7 * age + 1.2 * bmi + rng.normal(0, 24, n)).clip(110, 340), 0)
        fasting_glucose = np.round((78 + 0.25 * age + 0.9 * bmi + rng.normal(0, 14, n)).clip(65, 240), 0)
        smoker = rng.choice(["No", "Yes"], size=n, p=[0.74, 0.26])
        exercise_freq = rng.choice(["Low", "Moderate", "High"], size=n, p=[0.35, 0.42, 0.23])
        risk_logit = -6.2 + 0.045 * age + 0.085 * bmi + 0.018 * systolic_bp + 0.015 * fasting_glucose + np.where(smoker == "Yes", 0.95, 0.0)
        risk_prob = 1 / (1 + np.exp(-risk_logit))
        risk_category = np.where(rng.random(n) < risk_prob, "High Risk", "Low Risk")

        df = pd.DataFrame(
            {
                "patient_id": [f"PAT-{5000 + i}" for i in range(n)],
                "age": age,
                "sex": rng.choice(["Female", "Male"], size=n),
                "bmi": bmi,
                "systolic_bp": systolic_bp,
                "cholesterol_mg_dl": cholesterol,
                "fasting_glucose": fasting_glucose,
                "smoker": smoker,
                "exercise_level": exercise_freq,
                "cardio_risk": risk_category,
            }
        )
        df.loc[rng.choice(n, 14, replace=False), "cholesterol_mg_dl"] = np.nan
        df.loc[rng.choice(n, 9, replace=False), "bmi"] = np.nan
        return df

    raise ValueError(f"Unknown sample dataset key: {sample_key}")
