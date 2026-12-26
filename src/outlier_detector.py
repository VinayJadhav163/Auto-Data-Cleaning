"""
outlier_detector.py
-------------------
Detects and handles outliers using IQR and Z-score methods.
Also provides plotting utilities for visualisation.
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import io
from typing import Literal


Method = Literal["iqr", "zscore"]


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Return a boolean mask (True = outlier) using the IQR method.

    Bounds:
        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Return a boolean mask (True = outlier) using the Z-score method.
    """
    z_scores = np.abs(stats.zscore(series.dropna()))
    # Re-index to match original series (NaNs get False)
    mask = pd.Series(False, index=series.index)
    mask.loc[series.dropna().index] = z_scores > threshold
    return mask


def get_outlier_report(
    df: pd.DataFrame,
    method: Method = "iqr",
    multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Build a per-column outlier report for all numeric columns.

    Returns
    -------
    pd.DataFrame with columns:
        - outlier_count
        - outlier_pct
        - lower_bound   (IQR only)
        - upper_bound   (IQR only)
        - q1, q3        (IQR only)
        - mean, std     (Z-score only)
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    records = []

    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        if method == "iqr":
            mask = detect_outliers_iqr(df[col], multiplier)
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            records.append({
                "column": col,
                "outlier_count": int(mask.sum()),
                "outlier_pct": round(mask.mean() * 100, 2),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_bound": round(q1 - multiplier * iqr, 4),
                "upper_bound": round(q3 + multiplier * iqr, 4),
            })
        else:  # zscore
            mask = detect_outliers_zscore(df[col], zscore_threshold)
            records.append({
                "column": col,
                "outlier_count": int(mask.sum()),
                "outlier_pct": round(mask.mean() * 100, 2),
                "mean": round(series.mean(), 4),
                "std": round(series.std(), 4),
                "threshold": zscore_threshold,
            })

    report = pd.DataFrame(records).set_index("column")
    return report.sort_values("outlier_pct", ascending=False)


# ---------------------------------------------------------------------------
# Handling strategies
# ---------------------------------------------------------------------------

OutlierAction = Literal["remove", "cap", "none"]


def handle_outliers(
    df: pd.DataFrame,
    column: str,
    action: OutlierAction = "cap",
    method: Method = "iqr",
    multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Apply an outlier-handling action to a single numeric column.

    Actions
    -------
    'remove' : Drop rows where the value is an outlier.
    'cap'    : Winsorise — clip values to the lower/upper bounds.
    'none'   : Do nothing (pass-through).
    """
    df = df.copy()
    if action == "none":
        return df

    series = df[column]

    if method == "iqr":
        mask = detect_outliers_iqr(series, multiplier)
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
    else:
        mask = detect_outliers_zscore(series, zscore_threshold)
        lower = series.mean() - zscore_threshold * series.std()
        upper = series.mean() + zscore_threshold * series.std()

    if action == "remove":
        df = df[~mask]
    elif action == "cap":
        df[column] = series.clip(lower=lower, upper=upper)

    return df


def auto_handle_outliers(
    df: pd.DataFrame,
    method: Method = "iqr",
    action: OutlierAction = "cap",
    pct_threshold: float = 5.0,
) -> pd.DataFrame:
    """
    Automatically handle outliers for every numeric column with outlier_pct > pct_threshold.
    """
    report = get_outlier_report(df, method=method)
    df = df.copy()

    for col, row in report.iterrows():
        if row["outlier_pct"] > pct_threshold:
            df = handle_outliers(df, col, action=action, method=method)

    return df


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def plot_boxplots(df: pd.DataFrame, columns: list = None, max_cols: int = 6) -> bytes:
    """
    Generate side-by-side box plots for numeric columns.
    Returns PNG bytes suitable for st.image().
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if columns:
        numeric_cols = [c for c in columns if c in numeric_cols]
    numeric_cols = numeric_cols[:max_cols]

    if not numeric_cols:
        return None

    n = len(numeric_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]

    palette = sns.color_palette("mako", n)
    for ax, col, color in zip(axes, numeric_cols, palette):
        sns.boxplot(y=df[col].dropna(), ax=ax, color=color, width=0.5,
                    flierprops=dict(marker='o', markersize=4, alpha=0.5))
        ax.set_title(col, fontsize=11, fontweight='bold')
        ax.set_xlabel("")

    fig.suptitle("Box Plots — Outlier Overview", fontsize=13, y=1.02)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def plot_histograms(df: pd.DataFrame, columns: list = None, max_cols: int = 6) -> bytes:
    """
    Generate histograms with KDE overlay for numeric columns.
    Returns PNG bytes.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if columns:
        numeric_cols = [c for c in columns if c in numeric_cols]
    numeric_cols = numeric_cols[:max_cols]

    if not numeric_cols:
        return None

    n = len(numeric_cols)
    cols_grid = min(n, 3)
    rows_grid = (n + cols_grid - 1) // cols_grid

    fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(5 * cols_grid, 4 * rows_grid))
    axes = np.array(axes).flatten()

    palette = sns.color_palette("viridis", n)
    for i, (col, color) in enumerate(zip(numeric_cols, palette)):
        sns.histplot(df[col].dropna(), ax=axes[i], kde=True, color=color, bins=30)
        axes[i].set_title(col, fontsize=11, fontweight='bold')
        axes[i].set_xlabel("")

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Histograms — Distribution Overview", fontsize=13, y=1.01)
    plt.tight_layout()
    return _fig_to_bytes(fig)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()
