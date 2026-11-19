"""Toy credit dataset with known structure, for offline pipeline tests only."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 6000
sex = rng.choice(["Male", "Female"], n, p=[0.6, 0.4])
race = rng.choice(["White", "Black", "Asian"], n, p=[0.7, 0.2, 0.1])
age = rng.integers(18, 70, n)
edu = rng.choice(["HS", "College", "Master"], n, p=[0.5, 0.35, 0.15])
edu_score = pd.Series(edu).map({"HS": 0, "College": 1, "Master": 2}).to_numpy()
# occupation depends on sex, age and education (proxy)
occ_lat = 0.8 * edu_score + 0.7 * (sex == "Male") + 0.02 * (age - 40) + rng.normal(0, 1, n)
occ = np.select([occ_lat < 0.3, occ_lat < 1.2, occ_lat < 2.0], ["Service", "Clerical", "Technical"], "Manager")
hours = np.clip(np.round(38 + 6 * (sex == "Male") + 3 * (occ == "Manager") + rng.normal(0, 6, n)), 10, 80)
married = np.where(rng.random(n) < 0.3 + 0.004 * (age - 18) + 0.1 * (sex == "Male"), "Married", "Single")
logit = -3 + 0.9 * edu_score + 0.8 * (occ == "Manager") + 0.5 * (occ == "Technical") + 0.04 * (hours - 40) \
        + 0.6 * (married == "Married") + 0.4 * (sex == "Male") - 0.3 * (race == "Black")
income = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), ">50K", "<=50K")
from pathlib import Path
Path("data/processed/toy").mkdir(parents=True, exist_ok=True)
pd.DataFrame({"sex": sex, "race": np.where(race == "White", "White", "non-White"),
              "age": pd.cut(age, [0, 30, 50, 200], labels=["<=30", "31-50", ">50"]).astype(str),
              "education": edu, "occupation": occ, "hours": hours, "marital": married,
              "income": (income == ">50K").astype(int)}).to_csv("data/processed/toy/data.csv", index=False)
print("wrote data/processed/toy/data.csv")
