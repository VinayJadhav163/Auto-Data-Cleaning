"""
cleaner.py
----------
Orchestrates the full auto-cleaning pipeline.
Can also apply individual cleaning steps.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass

from .missing_handler import auto_fill_missing, apply_missing_strategy
from .outlier_detector import auto_handle_outliers, handle_outliers
from .suggestion_engine import Suggestion


# ---------------------------------------------------------------------------
# Data model for the cleaning log
# ---------------------------------------------------------------------------

@dataclass
class CleaningStep:
    """Records what was done during cleaning."""
    step: str
    column: str
    action: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after

    @property
    def cols_removed(self) -> int:
        return self.cols_before - self.cols_after


# ---------------------------------------------------------------------------
# Full auto-clean pipeline
# ---------------------------------------------------------------------------

def auto_clean(
    df: pd.DataFrame,
    handle_missing: bool = True,
    handle_outliers_flag: bool = True,
    drop_duplicates: bool = True,
    fix_dtypes: bool = True,
    outlier_method: str = "iqr",
    outlier_action: str = "cap",
    skew_threshold: float = 1.0,
) -> Tuple[pd.DataFrame, List[CleaningStep]]:
    """
    Run the full auto-cleaning pipeline.

    Returns
    -------
    (cleaned_df, log) where log is a list of CleaningStep records.
    """
    df = df.copy()
    log: List[CleaningStep] = []

    # 1. Fix dtypes
    if fix_dtypes:
        df, step = _fix_dtypes(df)
        if step:
            log.append(step)

    # 2. Drop duplicates
    if drop_duplicates:
        df, step = _drop_duplicates(df)
        if step:
            log.append(step)

    # 3. Handle missing values
    if handle_missing:
        df, step = _fill_missing(df, skew_threshold)
        log.append(step)

    # 4. Handle outliers
    if handle_outliers_flag:
        df, step = _handle_outliers(df, outlier_method, outlier_action)
        log.append(step)

    return df, log


# ---------------------------------------------------------------------------
# Apply suggestions selectively
# ---------------------------------------------------------------------------

def apply_suggestions(
    df: pd.DataFrame,
    suggestions: List[Suggestion],
    selected_indices: List[int] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply a subset of suggestions (by index) to the dataframe.

    Parameters
    ----------
    selected_indices : list of int
        Which suggestions to apply. If None, apply all auto-fixable ones.

    Returns
    -------
    (cleaned_df, applied_descriptions)
    """
    df = df.copy()
    applied = []

    if selected_indices is None:
        to_apply = [s for s in suggestions if s.auto_fix]
    else:
        to_apply = [suggestions[i] for i in selected_indices if suggestions[i].auto_fix]

    # Sort: dataset-level ops (column=None) first, then per-column
    to_apply.sort(key=lambda s: 0 if s.column is None else 1)

    for s in to_apply:
        if s.column is not None and s.column not in df.columns:
            continue  # Column may have been dropped by a prior step

        try:
            df, desc = _apply_single_suggestion(df, s)
            applied.append(desc)
        except Exception as exc:
            applied.append(f"⚠️ Failed to apply '{s.action}' on '{s.column}': {exc}")

    return df, applied


def _apply_single_suggestion(
    df: pd.DataFrame,
    s: Suggestion,
) -> Tuple[pd.DataFrame, str]:
    """Dispatch a single suggestion to the appropriate handler."""

    action = s.action

    # Missing value strategies
    if action == "drop_col":
        df = df.drop(columns=[s.column])
        return df, f"Dropped column '{s.column}' (>50% missing or constant)"

    if action.startswith("fill_"):
        strategy = action[len("fill_"):]  # e.g. 'median', 'mean', 'mode'
        df = apply_missing_strategy(df, s.column, strategy)
        return df, f"Filled '{s.column}' with {strategy}"

    # Outlier strategies
    if action == "cap_outliers":
        df = handle_outliers(df, s.column, action="cap", method="iqr")
        return df, f"Capped outliers in '{s.column}' (IQR)"

    # Duplicate rows
    if action == "drop_duplicates":
        before = len(df)
        df = df.drop_duplicates()
        after = len(df)
        return df, f"Removed {before - after} duplicate rows"

    # Dtype conversion
    if action == "convert_to_numeric":
        df[s.column] = pd.to_numeric(df[s.column], errors="coerce")
        return df, f"Converted '{s.column}' to numeric dtype"

    return df, f"No handler for action '{action}' — skipped"


# ---------------------------------------------------------------------------
# Individual pipeline steps
# ---------------------------------------------------------------------------

def _fix_dtypes(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningStep]:
    rb, cb = len(df), len(df.columns)
    for col in df.select_dtypes(include=["object"]).columns:
        sample = df[col].dropna().head(200)
        converted = pd.to_numeric(sample, errors="coerce")
        if converted.notna().mean() > 0.8:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    ra, ca = len(df), len(df.columns)
    return df, CleaningStep("dtype_fix", "all object cols", "convert_to_numeric",
                            rb, ra, cb, ca)


def _drop_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningStep | None]:
    rb, cb = len(df), len(df.columns)
    n_dup = df.duplicated().sum()
    if n_dup == 0:
        return df, None
    df = df.drop_duplicates()
    ra, ca = len(df), len(df.columns)
    return df, CleaningStep("duplicates", "— (dataset)", "drop_duplicates",
                            rb, ra, cb, ca)


def _fill_missing(df: pd.DataFrame, skew_threshold: float) -> Tuple[pd.DataFrame, CleaningStep]:
    rb, cb = len(df), len(df.columns)
    df = auto_fill_missing(df, skew_threshold)
    ra, ca = len(df), len(df.columns)
    return df, CleaningStep("missing_values", "all columns", "auto_fill",
                            rb, ra, cb, ca)


def _handle_outliers(df: pd.DataFrame, method: str, action: str) -> Tuple[pd.DataFrame, CleaningStep]:
    rb, cb = len(df), len(df.columns)
    df = auto_handle_outliers(df, method=method, action=action)
    ra, ca = len(df), len(df.columns)
    return df, CleaningStep("outliers", "numeric columns", f"{action}_outliers",
                            rb, ra, cb, ca)
