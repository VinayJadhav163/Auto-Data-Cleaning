"""
data_loader.py
--------------
Handles file ingestion: CSV and Excel uploads.
Provides dataset preview and basic structural info.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_file(file_obj, filename: str) -> pd.DataFrame:
    """
    Load a CSV or Excel file from a Streamlit UploadedFile object.

    Parameters
    ----------
    file_obj : UploadedFile
        The file object returned by st.file_uploader.
    filename : str
        Original filename (used to detect the extension).

    Returns
    -------
    pd.DataFrame
        Loaded dataframe.

    Raises
    ------
    ValueError
        If the file extension is not supported.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".csv":
        df = _load_csv(file_obj)
    elif suffix in (".xlsx", ".xls"):
        df = _load_excel(file_obj)
    else:
        raise ValueError(
            f"Unsupported file type: '{suffix}'. Please upload a .csv or .xlsx/.xls file."
        )

    return df


def get_dataset_overview(df: pd.DataFrame) -> dict:
    """
    Return a structured summary of the dataframe.

    Returns
    -------
    dict with keys:
        - shape          : (rows, cols)
        - dtypes         : dict {column: dtype_str}
        - numeric_cols   : list of numeric column names
        - categorical_cols: list of non-numeric column names
        - duplicate_rows : number of fully duplicate rows
        - memory_usage   : human-readable string (e.g. "1.4 MB")
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    mem_bytes = df.memory_usage(deep=True).sum()
    memory_str = _format_bytes(mem_bytes)

    return {
        "shape": df.shape,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage": memory_str,
    }


def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extended describe() that includes skewness and kurtosis for numeric columns.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()

    stats = numeric_df.describe().T  # rows = columns, cols = stats
    stats["skewness"] = numeric_df.skew()
    stats["kurtosis"] = numeric_df.kurtosis()
    return stats.round(4)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_csv(file_obj) -> pd.DataFrame:
    """Try multiple encodings to load a CSV robustly."""
    encodings = ["utf-8", "latin-1", "cp1252"]
    for enc in encodings:
        try:
            file_obj.seek(0)
            return pd.read_csv(file_obj, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the CSV file. Try converting it to UTF-8 first.")


def _load_excel(file_obj) -> pd.DataFrame:
    """Load the first sheet of an Excel file."""
    return pd.read_excel(file_obj, sheet_name=0)


def _format_bytes(n_bytes: int) -> str:
    """Convert byte count to a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"
