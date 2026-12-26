"""
suggestion_engine.py
--------------------
Core logic that analyses the dataset and produces actionable cleaning recommendations.
Each suggestion is a dict with a consistent schema so the UI can render it uniformly.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Optional


# ---------------------------------------------------------------------------
# Suggestion data model
# ---------------------------------------------------------------------------

@dataclass
class Suggestion:
    """A single, actionable cleaning recommendation."""
    category: str           # 'missing', 'outlier', 'duplicate', 'dtype', 'skewness'
    column: Optional[str]   # None if dataset-level
    issue: str              # Human-readable description of the problem
    action: str             # Recommended action string (e.g. 'fill_median')
    reason: str             # Why this action is recommended
    severity: str           # 'high' | 'medium' | 'low'
    auto_fix: bool          # Can the cleaner.py apply this automatically?
    extra: dict = field(default_factory=dict)  # Any extra data (e.g., pct_missing)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_suggestions(
    df: pd.DataFrame,
    missing_report: pd.DataFrame,
    outlier_report: pd.DataFrame,
    skew_threshold: float = 1.0,
    missing_fill_cutoff: float = 10.0,
    missing_drop_cutoff: float = 50.0,
    outlier_pct_threshold: float = 5.0,
) -> List[Suggestion]:
    """
    Analyse the dataset and return a prioritised list of Suggestion objects.

    Parameters
    ----------
    df                    : raw (un-cleaned) dataframe
    missing_report        : output of missing_handler.get_missing_report()
    outlier_report        : output of outlier_detector.get_outlier_report()
    skew_threshold        : |skew| above which we recommend median over mean
    missing_fill_cutoff   : % below which we suggest filling
    missing_drop_cutoff   : % above which we suggest dropping the column
    outlier_pct_threshold : % of outliers above which we act

    Returns
    -------
    List of Suggestion objects sorted by severity (high → low).
    """
    suggestions: List[Suggestion] = []

    suggestions.extend(_check_missing(missing_report, df, skew_threshold,
                                      missing_fill_cutoff, missing_drop_cutoff))
    suggestions.extend(_check_outliers(outlier_report, df, outlier_pct_threshold))
    suggestions.extend(_check_duplicates(df))
    suggestions.extend(_check_dtypes(df))
    suggestions.extend(_check_skewness(df, skew_threshold))
    suggestions.extend(_check_constants(df))

    # Sort: high > medium > low
    severity_order = {"high": 0, "medium": 1, "low": 2}
    suggestions.sort(key=lambda s: severity_order.get(s.severity, 3))

    return suggestions


# ---------------------------------------------------------------------------
# Sub-checks
# ---------------------------------------------------------------------------

def _check_missing(
    report: pd.DataFrame,
    df: pd.DataFrame,
    skew_threshold: float,
    fill_cutoff: float,
    drop_cutoff: float,
) -> List[Suggestion]:
    results = []
    for col, row in report.iterrows():
        pct = row["missing_pct"]
        if pct == 0:
            continue

        col_type = row["col_type"]
        extra = {"missing_pct": pct, "missing_count": int(row["missing_count"])}

        if pct > drop_cutoff:
            results.append(Suggestion(
                category="missing",
                column=col,
                issue=f"{pct:.1f}% of values are missing",
                action="drop_col",
                reason=f"More than {drop_cutoff:.0f}% missing — retaining this column adds noise without value.",
                severity="high",
                auto_fix=True,
                extra=extra,
            ))
        elif pct > fill_cutoff:
            # Determine best fill strategy
            if col_type == "numeric":
                skew = df[col].skew()
                strategy = "median" if abs(skew) > skew_threshold else "mean"
                reason = (
                    f"Skewness = {skew:.2f} → median is more robust."
                    if abs(skew) > skew_threshold
                    else "Distribution is approximately symmetric → mean is appropriate."
                )
            else:
                strategy = "mode"
                reason = "Categorical column — fill with the most frequent value."

            results.append(Suggestion(
                category="missing",
                column=col,
                issue=f"{pct:.1f}% of values are missing",
                action=f"fill_{strategy}",
                reason=reason,
                severity="medium",
                auto_fix=True,
                extra={**extra, "strategy": strategy},
            ))
        else:  # pct <= fill_cutoff (small amount missing)
            if col_type == "numeric":
                skew = df[col].skew()
                strategy = "median" if abs(skew) > skew_threshold else "mean"
            else:
                strategy = "mode"

            results.append(Suggestion(
                category="missing",
                column=col,
                issue=f"{pct:.1f}% of values are missing (minor)",
                action=f"fill_{strategy}",
                reason="Small proportion missing — simple imputation is safe.",
                severity="low",
                auto_fix=True,
                extra={**extra, "strategy": strategy},
            ))

    return results


def _check_outliers(
    report: pd.DataFrame,
    df: pd.DataFrame,
    threshold: float,
) -> List[Suggestion]:
    results = []
    for col, row in report.iterrows():
        pct = row["outlier_pct"]
        if pct == 0:
            continue

        if pct > threshold:
            severity = "high" if pct > 10 else "medium"
            results.append(Suggestion(
                category="outlier",
                column=col,
                issue=f"{pct:.1f}% of values are statistical outliers",
                action="cap_outliers",
                reason=(
                    "Outliers can skew model performance. Capping (Winsorisation) "
                    "retains rows while limiting extreme influence."
                ),
                severity=severity,
                auto_fix=True,
                extra={"outlier_pct": pct},
            ))
        else:
            results.append(Suggestion(
                category="outlier",
                column=col,
                issue=f"{pct:.1f}% of values are statistical outliers (minor)",
                action="review_outliers",
                reason="Low proportion — manual review recommended before acting.",
                severity="low",
                auto_fix=False,
                extra={"outlier_pct": pct},
            ))

    return results


def _check_duplicates(df: pd.DataFrame) -> List[Suggestion]:
    n_dup = int(df.duplicated().sum())
    if n_dup == 0:
        return []
    pct = round(n_dup / len(df) * 100, 2)
    severity = "high" if pct > 5 else "medium"
    return [
        Suggestion(
            category="duplicate",
            column=None,
            issue=f"{n_dup} fully duplicate rows detected ({pct}%)",
            action="drop_duplicates",
            reason="Duplicate rows bias statistics and inflate sample size artificially.",
            severity=severity,
            auto_fix=True,
            extra={"duplicate_count": n_dup, "duplicate_pct": pct},
        )
    ]


def _check_dtypes(df: pd.DataFrame) -> List[Suggestion]:
    """Flag columns that look numeric but are stored as object."""
    results = []
    for col in df.select_dtypes(include=["object"]).columns:
        sample = df[col].dropna().head(200)
        converted = pd.to_numeric(sample, errors="coerce")
        ratio = converted.notna().mean()
        if ratio > 0.8:
            results.append(Suggestion(
                category="dtype",
                column=col,
                issue=f"Column '{col}' is stored as object but appears numeric ({ratio*100:.0f}% parseable)",
                action="convert_to_numeric",
                reason="Incorrect dtype prevents numerical operations and statistics.",
                severity="medium",
                auto_fix=True,
                extra={"parseable_ratio": round(ratio, 3)},
            ))
    return results


def _check_skewness(df: pd.DataFrame, threshold: float) -> List[Suggestion]:
    results = []
    for col in df.select_dtypes(include=[np.number]).columns:
        skew = df[col].skew()
        if abs(skew) > threshold * 2:  # Only flag highly skewed
            direction = "right (positive)" if skew > 0 else "left (negative)"
            results.append(Suggestion(
                category="skewness",
                column=col,
                issue=f"High skewness ({skew:.2f}) — {direction} tail",
                action="log_transform",
                reason=(
                    "Highly skewed features can hurt linear/parametric models. "
                    "Consider log or Box-Cox transform if using such models."
                ),
                severity="low",
                auto_fix=False,
                extra={"skewness": round(skew, 4)},
            ))
    return results


def _check_constants(df: pd.DataFrame) -> List[Suggestion]:
    """Flag columns with zero variance (constant value)."""
    results = []
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        if n_unique <= 1:
            results.append(Suggestion(
                category="dtype",
                column=col,
                issue=f"Column '{col}' has only {n_unique} unique value(s) — constant or near-constant",
                action="drop_col",
                reason="Constant columns carry no information and should be removed.",
                severity="medium",
                auto_fix=True,
                extra={"n_unique": int(n_unique)},
            ))
    return results


# ---------------------------------------------------------------------------
# Helpers for the UI
# ---------------------------------------------------------------------------

SEVERITY_EMOJI = {"high": "🔴", "medium": "🟡", "low": "🟢"}
CATEGORY_EMOJI = {
    "missing": "❓",
    "outlier": "📊",
    "duplicate": "🔁",
    "dtype": "🔤",
    "skewness": "📈",
}


def format_suggestion_for_display(s: Suggestion) -> dict:
    """Return a display-ready dict for the Streamlit UI."""
    return {
        "Severity": f"{SEVERITY_EMOJI.get(s.severity, '')} {s.severity.capitalize()}",
        "Category": f"{CATEGORY_EMOJI.get(s.category, '')} {s.category.capitalize()}",
        "Column": s.column if s.column else "— (dataset level)",
        "Issue": s.issue,
        "Recommended Action": s.action.replace("_", " ").title(),
        "Reason": s.reason,
        "Auto-Fix Available": "✅ Yes" if s.auto_fix else "🔧 Manual",
    }
