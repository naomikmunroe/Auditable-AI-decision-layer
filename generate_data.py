"""
generate_data.py
Generates a synthetic dataset matching the statistical properties
of the UCI Pima Indians Diabetes dataset (public domain).

Run this first if you don't have diabetes.csv:
    python generate_data.py
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N = 768


def generate():
    np.random.seed(RANDOM_SEED)

    pregnancies = np.random.poisson(3.8, N).clip(0, 17)
    glucose = np.random.normal(120, 32, N).clip(0, 200).astype(int)
    bp = np.random.normal(69, 19, N).clip(0, 122).astype(int)
    skin = np.random.normal(20, 16, N).clip(0, 99).astype(int)
    insulin = np.random.exponential(80, N).clip(0, 846).astype(int)
    bmi = np.random.normal(32, 7, N).clip(0, 67).round(1)
    dpf = np.random.exponential(0.47, N).clip(0.078, 2.42).round(3)
    age = np.random.normal(33, 11, N).clip(21, 81).astype(int)

    log_odds = -6 + 0.04 * glucose + 0.07 * bmi + 0.02 * age + 0.1 * pregnancies
    prob = 1 / (1 + np.exp(-log_odds))
    outcome = (np.random.random(N) < prob).astype(int)

    df = pd.DataFrame({
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
        "Outcome": outcome
    })

    df.to_csv("diabetes.csv", index=False)
    print(f"Generated diabetes.csv — {N} records, {df.Outcome.mean():.1%} positive rate")


if __name__ == "__main__":
    generate()
