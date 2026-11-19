"""Download ACS Income (California, 2018, 1-year person survey) with folktables and save a CSV.

  pip install folktables
  python scripts/download_acs.py --state CA --year 2018
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="CA")
    ap.add_argument("--year", default="2018")
    args = ap.parse_args()
    from folktables import ACSDataSource, ACSIncome
    src = ACSDataSource(survey_year=args.year, horizon="1-Year", survey="person", root_dir="data/acs_cache")
    raw = src.get_data(states=[args.state], download=True)
    X, y, _ = ACSIncome.df_to_pandas(raw)
    df = X.copy()
    df["PINCP"] = y.astype(int).to_numpy().ravel()
    for c in ["COW", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"]:
        df[c] = df[c].astype(int).astype(str)
    out = Path("data/raw") / f"acs_income_{args.state}_{args.year}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} with {len(df)} rows")


if __name__ == "__main__":
    main()
