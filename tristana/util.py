"""Small shared helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def row_keys(df: pd.DataFrame, cols: list[str], numeric: set) -> pd.Series:
    """String key of each row with numbers normalized, used to detect copies of training records."""
    parts = []
    for c in cols:
        if c in numeric:
            parts.append(pd.to_numeric(df[c], errors="coerce").astype(float).round(4).astype(str))
        else:
            s = df[c]
            if pd.api.types.is_numeric_dtype(s):
                s = s.astype(float).map(lambda v: str(int(v)) if float(v).is_integer() else str(v))
            parts.append(s.astype(str))
    return pd.concat(parts, axis=1).agg("|".join, axis=1) if parts else pd.Series([""] * len(df), index=df.index)


def rare_keys(df: pd.DataFrame, cols: list[str], numeric: set, k: int) -> set:
    """Keys of the combinations that occur fewer than k times in df. Reproducing such a combination may
    identify an individual record, while a combination shared by at least k records does not."""
    vc = row_keys(df, cols, numeric).value_counts()
    return set(vc.index[vc < k])
