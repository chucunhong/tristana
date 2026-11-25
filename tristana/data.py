"""Processed datasets, column roles, column typing and splits.

Processed files are data/processed/<name>/data.csv, written by scripts/prepare_data.py, with the protected
attributes already encoded (e.g. Adult age as <=30 / 31-50 / >50). The split is 70/30, stratified by
protected attributes and label; every method, TRISTANA and baselines, is trained on the same split of a seed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

NUMERIC_MIN_UNIQUE = 15  # numeric dtype with more distinct values -> numeric column


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Dataset:
    name: str
    df: pd.DataFrame
    label: str                       # binary 0/1 column
    protected: list[str]
    resolving: list[str]
    features: list[str]              # X (everything except S, R, Y, Z)
    outcome: list[str]               # Z: generated, never used for prediction
    numeric: set[str] = field(default_factory=set)
    ordinal: set[str] = field(default_factory=set)   # few numeric values with a natural order (counts)
    description: str = ""
    columns: dict = field(default_factory=dict)   # column descriptions shown to the LLM

    def cells(self, df: pd.DataFrame | None = None) -> pd.Series:
        d = self.df if df is None else df
        return d[self.protected].astype(str).agg("|".join, axis=1)

    def is_numeric(self, col: str) -> bool:
        return col in self.numeric

    def describe(self, col: str) -> str:
        return self.columns.get(col, col)


def norm_cat(s: pd.Series) -> pd.Series:
    """Categorical values as strings, with integer-valued floats written without decimals (13.0 -> '13')."""
    def f(v):
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v).strip()
    return s.map(f)


def roles_path(name: str, cfg: dict) -> Path:
    """File with the resolving columns that the LLM selected for a dataset (scripts/propose_roles.py)."""
    return Path(cfg.get("roles_dir", "roles")) / f"{name}.json"


def llm_resolving(name: str, cfg: dict) -> list[str]:
    f = roles_path(name, cfg)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found; the resolving columns are selected by the LLM, "
                                f"run scripts/propose_roles.py --dataset {name} first")
    return list(json.loads(f.read_text())["resolving"])


def load_dataset(name: str, cfg: dict, resolving: list[str] | None = None) -> Dataset:
    """Load a processed dataset with its column roles.

    The resolving columns are those that the LLM selected by majority vote (resolving: llm in config.yaml,
    read from roles/<name>.json). An explicit list in config.yaml overrides the LLM and is used only for the
    offline toy data and the ablation without resolving columns. The argument resolving overrides both and is
    used by scripts/propose_roles.py, which loads the data before any column is resolving."""
    spec = cfg["datasets"][name]
    path = Path(spec.get("path", f"data/processed/{name}/data.csv"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.py --dataset {name}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    label = spec["label"]
    df[label] = df[label].astype(int)
    protected = list(spec["protected"])
    for c in protected:
        df[c] = df[c].astype(str).str.strip()
    if resolving is None:
        r = spec.get("resolving", "llm")
        resolving = llm_resolving(name, cfg) if r == "llm" else list(r)
    resolving = list(resolving)
    outcome = [c for c in spec.get("outcome", []) if c in df.columns]
    df = df.drop(columns=[c for c in spec.get("drop", []) if c in df.columns]).dropna().reset_index(drop=True)
    features = [c for c in df.columns if c not in set(protected) | set(resolving) | set(outcome) | {label}]
    numeric = set()
    forced_cat = set(spec.get("categorical", []))
    for c in resolving + features + outcome:
        if c not in forced_cat and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > NUMERIC_MIN_UNIQUE:
            numeric.add(c)
        else:
            df[c] = norm_cat(df[c])
    ordinal = set()
    for c in resolving + features + outcome:
        if c in numeric or c in forced_cat:
            continue
        try:
            df[c].astype(float)
            ordinal.add(c)
        except ValueError:
            pass
    return Dataset(name=name, df=df, label=label, protected=protected, resolving=resolving,
                   features=features, outcome=outcome, numeric=numeric, ordinal=ordinal,
                   description=spec.get("task", spec.get("description", "")),
                   columns=dict(spec.get("columns", {})))


def split(ds: Dataset, seed: int, test_size: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """70/30 split stratified by protected attributes and label, rare strata merged."""
    strata = ds.df[list(ds.protected) + [ds.label]].astype(str).agg("|".join, axis=1)
    vc = strata.value_counts()
    strata = strata.where(strata.map(vc) >= 2, "rare")
    tr, te = train_test_split(ds.df, test_size=test_size, stratify=strata, random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def results_dir(root: str, dataset: str, method: str) -> Path:
    p = Path(root) / dataset / method
    p.mkdir(parents=True, exist_ok=True)
    return p
