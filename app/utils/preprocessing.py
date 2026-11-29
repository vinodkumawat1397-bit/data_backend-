"""Leakage-free Scikit-learn preprocessing pipeline utilities."""

from typing import List, Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.utils.helpers import classify_column_kind


def split_feature_types(df: pd.DataFrame, feature_columns: List[str]) -> Tuple[List[str], List[str]]:
    """Split selected feature columns into numerical and categorical lists (excludes target)."""
    num_cols: List[str] = []
    cat_cols: List[str] = []
    for col in feature_columns:
        if col not in df.columns:
            continue
        kind = classify_column_kind(df[col])
        if kind == "numerical":
            num_cols.append(col)
        else:
            # Skip ultra-high-cardinality identifier-like columns in automatic OHE if > 40 uniques
            if df[col].nunique(dropna=True) <= 50:
                cat_cols.append(col)
    return num_cols, cat_cols


def build_preprocessor(num_cols: List[str], cat_cols: List[str], scale_numeric: bool = True) -> ColumnTransformer:
    """Create a ColumnTransformer fit strictly inside a Pipeline on training folds only."""
    transformers = []
    if num_cols:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
