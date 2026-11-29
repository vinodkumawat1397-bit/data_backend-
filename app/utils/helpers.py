"""JSON serialization and DataFrame metadata helpers."""

import math
from typing import Any, Dict, List
import numpy as np
import pandas as pd


def to_python_scalar(val: Any) -> Any:
    """Convert numpy/pandas values cleanly to JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return round(float(val), 6) if abs(float(val)) < 1e12 else float(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (pd.Timestamp,)):
        return None if pd.isna(val) else val.isoformat()
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if isinstance(val, np.ndarray):
        return [to_python_scalar(v) for v in val.tolist()]
    if isinstance(val, dict):
        return {str(k): to_python_scalar(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [to_python_scalar(v) for v in val]
    return val


def sanitize_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame slice into JSON-safe list of row dicts."""
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({str(k): to_python_scalar(v) for k, v in row.items()})
    return records


def classify_column_kind(series: pd.Series) -> str:
    """Classify a pandas Series into numerical, datetime, boolean, or categorical."""
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    # Check if string column parses cleanly as datetime
    non_null = series.dropna()
    if len(non_null) > 0 and series.dtype == object:
        sample = non_null.astype(str).head(30)
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.85 and not sample.str.fullmatch(r"-?\d+(\.\d+)?").all():
                return "datetime"
        except Exception:
            pass
    return "categorical"


def extract_dataset_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute structured dataset-level and column-level metadata."""
    columns_info: List[Dict[str, Any]] = []
    type_counts = {"numerical": 0, "categorical": 0, "datetime": 0}

    for col in df.columns:
        s = df[col]
        kind = classify_column_kind(s)
        type_counts[kind] = type_counts.get(kind, 0) + 1
        missing = int(s.isna().sum())
        total = len(df)
        non_null = s.dropna()
        sample_values = [to_python_scalar(v) for v in non_null.head(5).tolist()]
        columns_info.append(
            {
                "name": str(col),
                "dtype": str(s.dtype),
                "kind": kind,
                "missing_count": missing,
                "missing_pct": round((missing / total) * 100, 2) if total > 0 else 0.0,
                "unique_count": int(s.nunique(dropna=True)),
                "sample_values": sample_values,
            }
        )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_count": int(df.isna().sum().sum()),
        "duplicate_count": int(df.duplicated().sum()),
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        "type_counts": type_counts,
        "columns": columns_info,
    }
