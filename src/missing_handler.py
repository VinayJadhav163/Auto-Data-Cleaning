"""
missing_handler.py
------------------
Detects, reports, and handles missing values in a dataframe.
"""

import pandas as pd
import numpy as np
from typing import Literal


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def get_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a per-column missing-value report.

    Returns
    -------
    pd.DataFrame with columns:
        - missing_count   : number of nulls
        - missing_pct     : percentage of nulls (0-100)
        - dtype           : column dtype
        - col_type        : 'numeric' | 'categorical'
    Sorted descending by missing_pct.
    """
    total = len(df)
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / total * 100).round(2)

    numeric_cols = set(df.select_dtypes(include=[np.number]).columns)

    report = pd.DataFrame({
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "dtype": df.dtypes.astype(str),
        "col_type": [
            "numeric" if col in numeric_cols else "categorical"
            for col in df.columns
        ],
    })

    return report.sort_values("missing_pct", ascending=False)


def has_missing(df: pd.DataFrame) -> bool:
    """Return True if any column has at least one null."""
    return df.isnull().any().any()


# ---------------------------------------------------------------------------
# Handling strategies
# ---------------------------------------------------------------------------

Strategy = Literal["mean", "median", "mode", "drop_rows", "drop_col", "constant", "ffill", "bfill"]


def apply_missing_strategy(
    df: pd.DataFrame,
    column: str,
    strategy: Strategy,
    constant_value=None,
) -> pd.DataFrame:
    """
    Apply a single missing-value strategy to one column.

    Parameters
    ----------
    df            : input dataframe (not modified in-place)
    column        : target column name
    strategy      : one of the Strategy literals
    constant_value: used only when strategy == 'constant'

    Returns
    -------
    A new dataframe with the strategy applied.
    """
    df = df.copy()

    if strategy == "drop_col":
        return df.drop(columns=[column])

    if strategy == "drop_rows":
        return df.dropna(subset=[column])

    if strategy == "mean":
        fill_val = df[column].mean()
        df[column] = df[column].fillna(fill_val)

    elif strategy == "median":
        fill_val = df[column].median()
        df[column] = df[column].fillna(fill_val)

    elif strategy == "mode":
        mode_series = df[column].mode()
        if not mode_series.empty:
            df[column] = df[column].fillna(mode_series.iloc[0])

    elif strategy == "constant":
        df[column] = df[column].fillna(constant_value)

    elif strategy == "ffill":
        df[column] = df[column].ffill()

    elif strategy == "bfill":
        df[column] = df[column].bfill()

    return df


def apply_all_missing_strategies(
    df: pd.DataFrame,
    strategy_map: dict,
) -> pd.DataFrame:
    """
    Apply a mapping of {column: strategy} to the dataframe.

    Parameters
    ----------
    strategy_map : dict like {"Age": "median", "City": "mode", "Salary": "drop_col"}

    Returns
    -------
    Cleaned dataframe.
    """
    df = df.copy()
    for col, strategy in strategy_map.items():
        if col in df.columns:
            df = apply_missing_strategy(df, col, strategy)
    return df


# ---------------------------------------------------------------------------
# Auto-fill (bulk, rule-based)
# ---------------------------------------------------------------------------

def auto_fill_missing(df: pd.DataFrame, skew_threshold: float = 1.0) -> pd.DataFrame:
    """
    Automatically fill missing values using the suggestion engine's rules:
      - Numeric, |skew| > threshold  → median
      - Numeric, |skew| <= threshold → mean
      - Categorical                  → mode
      - Columns with >50 % missing   → drop

    Returns a cleaned copy.
    """
    report = get_missing_report(df)
    df = df.copy()

    for col, row in report.iterrows():
        if row["missing_pct"] == 0:
            continue
        if row["missing_pct"] > 50:
            df = df.drop(columns=[col])
            continue

        if row["col_type"] == "numeric":
            skew = df[col].skew() if col in df.columns else 0
            if abs(skew) > skew_threshold:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mean())
        else:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])

    return df
