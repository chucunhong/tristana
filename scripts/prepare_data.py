"""Prepare the processed datasets: data/processed/<name>/data.csv.

  python scripts/prepare_data.py --dataset all
Raw files go to data/raw/ (see README): zeri_adult.csv (or adult.data / adult.test from UCI),
zeri_german.csv (or german.data from UCI), credit_scoring.csv, compas-scores-two-years.csv,
acs_income_CA_2018.csv. The first three are the files of the SENNA repository (data/).
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"
COMPAS_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            raise SystemExit(f"Download failed ({e}). Place the file manually at {path}.")
    return path


def save(name, df):
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()
    out = Path("data/processed") / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data.csv", index=False)
    print(f"  {name}: {len(df)} rows, columns {list(df.columns)}")


def adult():
    if (RAW / "zeri_adult.csv").exists():
        df = pd.read_csv(RAW / "zeri_adult.csv").rename(columns={
            "educational-num": "education_num", "gender": "sex", "class-label": "income"})
        df.columns = [c.replace("-", "_") for c in df.columns]
        df["race"] = np.where(df["race"] == "White", "White", "non-White")
        df["age"] = pd.cut(df["age"], [0, 30, 50, 200], labels=["<=30", "31-50", ">50"]).astype(str)
        df = df.drop(columns=["fnlwgt"]).reset_index(drop=True)
        save("adult", df)
        return
    cols = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
            "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country",
            "income"]
    a = pd.read_csv(fetch(f"{UCI}/adult/adult.data", RAW / "adult.data"), names=cols, skipinitialspace=True)
    b = pd.read_csv(fetch(f"{UCI}/adult/adult.test", RAW / "adult.test"), names=cols, skipinitialspace=True,
                    skiprows=1)
    df = pd.concat([a, b], ignore_index=True).replace("?", np.nan).dropna()
    df["income"] = df["income"].str.rstrip(".").eq(">50K").astype(int)
    df["race"] = np.where(df["race"] == "White", "White", "non-White")
    df["age"] = pd.cut(df["age"], [0, 30, 50, 200], labels=["<=30", "31-50", ">50"]).astype(str)
    df = df.drop(columns=["fnlwgt"]).reset_index(drop=True)
    save("adult", df)


GERMAN_CODES = {
    "checking_status": {"A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "no checking account"},
    "credit_history": {"A30": "no credits taken / all paid back duly", "A31": "all credits at this bank paid back duly",
                       "A32": "existing credits paid back duly till now", "A33": "delay in paying off in the past",
                       "A34": "critical account / other credits existing"},
    "purpose": {"A40": "car (new)", "A41": "car (used)", "A42": "furniture/equipment", "A43": "radio/television",
                "A44": "domestic appliances", "A45": "repairs", "A46": "education", "A47": "vacation",
                "A48": "retraining", "A49": "business", "A410": "others"},
    "savings": {"A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM", "A64": ">= 1000 DM",
                "A65": "unknown / no savings account"},
    "employment": {"A71": "unemployed", "A72": "< 1 year", "A73": "1-4 years", "A74": "4-7 years", "A75": ">= 7 years"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {"A121": "real estate", "A122": "building society savings / life insurance",
                 "A123": "car or other", "A124": "unknown / no property"},
    "other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {"A171": "unemployed / unskilled non-resident", "A172": "unskilled resident",
            "A173": "skilled employee / official", "A174": "management / self-employed / highly qualified"},
    "telephone": {"A191": "none", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}


ZERI_GERMAN = {"checking-account": "checking_status", "credit-history": "credit_history", "credit-amount": "credit_amount",
               "savings-account": "savings", "employment-since": "employment", "installment-rate": "installment_rate",
               "other-debtors": "other_debtors", "residence-since": "residence_since",
               "other-installment": "other_installment_plans", "existing-credits": "existing_credits",
               "number-people-provide-maintenance-for": "num_dependents", "foreign-worker": "foreign_worker",
               "class-label": "credit"}


def german():
    if (RAW / "zeri_german.csv").exists():
        df = pd.read_csv(RAW / "zeri_german.csv").rename(columns=ZERI_GERMAN)
        df = df.drop(columns=["marital-status"])
        df["age"] = np.where(df["age"] <= 25, "<=25", ">25")
        df["credit"] = df["credit"].astype(int)
        save("german", df)
        return
    cols = ["checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings", "employment",
            "installment_rate", "personal_status", "other_debtors", "residence_since", "property", "age",
            "other_installment_plans", "housing", "existing_credits", "job", "num_dependents", "telephone",
            "foreign_worker", "credit"]
    df = pd.read_csv(fetch(f"{UCI}/statlog/german/german.data", RAW / "german.data"), sep=" ", names=cols)
    for c, m in GERMAN_CODES.items():
        df[c] = df[c].map(m)
    df["sex"] = np.where(df["personal_status"].isin(["A92", "A95"]), "female", "male")
    df["age"] = np.where(df["age"] <= 25, "<=25", ">25")
    df["credit"] = (df["credit"] == 1).astype(int)
    df = df.drop(columns=["personal_status"])
    df = df[[c if c != "personal_status" else "sex" for c in cols]]
    save("german", df)


def credit_scoring():
    path = RAW / "credit_scoring.csv"           # Kaggle (Davronov 2021), file of the SENNA repository
    if not path.exists():
        raise SystemExit(f"Place the Kaggle file at {path}")
    raw = pd.read_csv(path)
    df = raw.copy()
    df["sex"] = df.pop("Sex").map(lambda v: {1: "male", 2: "female"}.get(v, {"1": "male", "2": "female"}.get(str(v), str(v))))
    age = df.pop("Age")
    thr = int(age.median())                      # median age, 36
    df["age"] = np.where(age <= thr, f"<={thr}", f">{thr}")
    df = df.rename(columns={"class-label": "label"})
    df["label"] = df["label"].astype(int)
    df = df.dropna().reset_index(drop=True)
    save("credit_scoring", df)


def compas():
    df = pd.read_csv(fetch(COMPAS_URL, RAW / "compas-scores-two-years.csv"))
    df = df[(df["days_b_screening_arrest"] <= 30) & (df["days_b_screening_arrest"] >= -30)]
    df = df[(df["is_recid"] != -1) & (df["c_charge_degree"] != "O") & (df["score_text"] != "N/A")]
    df = df[["sex", "age", "race", "juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count",
             "c_charge_degree", "two_year_recid"]].copy()
    df["race"] = np.where(df["race"] == "African-American", "African-American", "other")
    df["age"] = pd.cut(df["age"], [0, 24, 45, 200], labels=["<25", "25-45", ">45"]).astype(str)
    df["c_charge_degree"] = df["c_charge_degree"].map({"F": "felony", "M": "misdemeanor"})
    df["no_recid"] = (df.pop("two_year_recid") == 0).astype(int)    # favourable outcome
    save("compas", df.reset_index(drop=True))


def acs_income():
    path = RAW / "acs_income_CA_2018.csv"        # written by scripts/download_acs.py
    if not path.exists():
        raise SystemExit(f"Run scripts/download_acs.py first (writes {path})")
    df = pd.read_csv(path)
    df["SEX"] = df["SEX"].map({1: "male", 2: "female", "1": "male", "2": "female"})
    df["RAC1P"] = np.where(df["RAC1P"].astype(str) == "1", "White", "non-White")
    df["AGEP"] = pd.cut(df["AGEP"], [0, 30, 50, 200], labels=["<=30", "31-50", ">50"]).astype(str)
    df = df.rename(columns={"SEX": "sex", "RAC1P": "race", "AGEP": "age"})
    save("acs_income", df.reset_index(drop=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    jobs = {"adult": adult, "german": german, "credit_scoring": credit_scoring, "compas": compas,
            "acs_income": acs_income}
    ap.add_argument("--dataset", default="all", choices=["all", *jobs])
    a = ap.parse_args()
    for name, fn in jobs.items():
        if a.dataset in ("all", name):
            print(f"[{name}]")
            try:
                fn()
            except SystemExit as e:
                if a.dataset != "all":
                    raise
                print(f"  skipped: {e}")
