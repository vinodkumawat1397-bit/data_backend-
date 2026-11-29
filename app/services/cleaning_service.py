"""Interactive data cleaning, outlier analysis, transformation, and undo/redo service."""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models.database_models import CleaningOperation, Dataset, DatasetVersion
from app.services.file_service import (
    load_active_dataframe,
    load_original_dataframe,
    save_new_version,
)
from app.utils.helpers import classify_column_kind, sanitize_json_records, to_python_scalar


def analyze_missing_values(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Inspect missingness per column and suggest scientifically appropriate treatments."""
    total = len(df)
    items: List[Dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        pct = round((missing / total) * 100, 2) if total > 0 else 0.0
        kind = classify_column_kind(s)

        if missing == 0:
            suggested = "No action needed"
        elif pct > 50:
            suggested = "Consider dropping column (>50% missing) or domain-specific imputation"
        elif kind == "numerical":
            clean_s = pd.to_numeric(s, errors="coerce").dropna()
            skew = abs(float(clean_s.skew())) if len(clean_s) > 2 else 0.0
            suggested = "median" if skew > 1.0 else "mean"
        else:
            suggested = "mode"

        items.append(
            {
                "column": str(col),
                "missing_count": missing,
                "missing_pct": pct,
                "dtype": str(s.dtype),
                "kind": kind,
                "suggested_treatment": suggested,
            }
        )
    return items


def _record_operation(
    db: Session,
    dataset: Dataset,
    parent_version_id: Optional[str],
    new_version: DatasetVersion,
    operation_type: str,
    columns_affected: List[str],
    previous_config: Dict[str, Any],
    new_config: Dict[str, Any],
    rows_before: int,
    rows_after: int,
    cols_before: int,
    cols_after: int,
    summary: str,
) -> CleaningOperation:
    op = CleaningOperation(
        dataset_id=dataset.id,
        version_id=new_version.id,
        parent_version_id=parent_version_id,
        operation_type=operation_type,
        columns_affected=columns_affected,
        previous_config=previous_config,
        new_config=new_config,
        rows_before=rows_before,
        rows_after=rows_after,
        cols_before=cols_before,
        cols_after=cols_after,
        summary=summary,
        is_undone=False,
    )
    db.add(op)
    db.commit()
    db.refresh(op)
    return op


def handle_missing_values(
    db: Session,
    dataset_id: str,
    columns: List[str],
    strategy: str,
    constant_value: Any = None,
    confirm: bool = True,
) -> Dict[str, Any]:
    """Apply missing value treatment safely creating a new cleaned version."""
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User confirmation is required before modifying dataset.",
        )
    dataset, df = load_active_dataframe(db, dataset_id)
    parent_version_id = dataset.active_version_id
    rows_before, cols_before = df.shape

    valid_cols = [c for c in columns if c in df.columns]
    if not valid_cols:
        raise HTTPException(status_code=400, detail="No valid columns selected.")

    new_df = df.copy()
    prev_missing = {c: int(df[c].isna().sum()) for c in valid_cols}

    if strategy == "drop_rows":
        new_df = new_df.dropna(subset=valid_cols).reset_index(drop=True)
    elif strategy == "drop_columns":
        new_df = new_df.drop(columns=valid_cols)
    else:
        for col in valid_cols:
            kind = classify_column_kind(new_df[col])
            if strategy == "mean":
                if kind != "numerical":
                    raise HTTPException(status_code=400, detail=f"Mean imputation is only valid for numerical column '{col}'.")
                fill_val = float(pd.to_numeric(new_df[col], errors="coerce").mean())
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce").fillna(fill_val)
            elif strategy == "median":
                if kind != "numerical":
                    raise HTTPException(status_code=400, detail=f"Median imputation is only valid for numerical column '{col}'.")
                fill_val = float(pd.to_numeric(new_df[col], errors="coerce").median())
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce").fillna(fill_val)
            elif strategy == "mode":
                modes = new_df[col].dropna().mode()
                if len(modes) == 0:
                    raise HTTPException(status_code=400, detail=f"Column '{col}' has no non-null values to compute mode.")
                new_df[col] = new_df[col].fillna(modes.iloc[0])
            elif strategy == "constant":
                if constant_value is None or str(constant_value) == "":
                    raise HTTPException(status_code=400, detail="Please provide a constant value.")
                val = constant_value
                if kind == "numerical":
                    try:
                        val = float(constant_value)
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=f"Constant value must be numeric for '{col}'.") from exc
                new_df[col] = new_df[col].fillna(val)
            elif strategy == "ffill":
                new_df[col] = new_df[col].ffill()
            elif strategy == "bfill":
                new_df[col] = new_df[col].bfill()
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported strategy '{strategy}'.")

    rows_after, cols_after = new_df.shape
    summary = f"Missing values ({strategy}) applied to {', '.join(valid_cols)}"
    new_ver = save_new_version(db, dataset, new_df, summary)
    op = _record_operation(
        db=db,
        dataset=dataset,
        parent_version_id=parent_version_id,
        new_version=new_ver,
        operation_type=f"missing_{strategy}",
        columns_affected=valid_cols,
        previous_config={"missing_counts": prev_missing},
        new_config={"strategy": strategy, "constant_value": constant_value},
        rows_before=rows_before,
        rows_after=rows_after,
        cols_before=cols_before,
        cols_after=cols_after,
        summary=summary,
    )
    return {
        "operation_id": op.id,
        "version_id": new_ver.id,
        "summary": summary,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "missing_analysis": analyze_missing_values(new_df),
    }


def handle_duplicates(
    db: Session,
    dataset_id: str,
    action: str = "preview",
    keep: str = "first",
    subset: Optional[List[str]] = None,
    confirm: bool = True,
) -> Dict[str, Any]:
    """Detect, preview, or remove duplicate rows."""
    dataset, df = load_active_dataframe(db, dataset_id)
    valid_subset = [c for c in (subset or []) if c in df.columns] or None

    keep_arg: Any = False if keep == "none" else keep
    dup_mask = df.duplicated(subset=valid_subset, keep=keep_arg)
    all_dup_mask = df.duplicated(subset=valid_subset, keep=False)
    dup_count = int(df.duplicated(subset=valid_subset, keep="first").sum())

    if action == "preview":
        sample_dups = sanitize_json_records(df[all_dup_mask].head(50))
        return {
            "dataset_id": dataset_id,
            "duplicate_count": dup_count,
            "total_duplicate_rows_involved": int(all_dup_mask.sum()),
            "preview_rows": sample_dups,
        }

    if not confirm:
        raise HTTPException(status_code=400, detail="User confirmation required to remove duplicates.")

    parent_version_id = dataset.active_version_id
    rows_before, cols_before = df.shape
    new_df = df[~dup_mask].reset_index(drop=True)
    rows_after, cols_after = new_df.shape

    summary = f"Removed {rows_before - rows_after} duplicate rows (keep={keep})"
    new_ver = save_new_version(db, dataset, new_df, summary)
    op = _record_operation(
        db=db,
        dataset=dataset,
        parent_version_id=parent_version_id,
        new_version=new_ver,
        operation_type="remove_duplicates",
        columns_affected=valid_subset or ["ALL"],
        previous_config={"duplicate_count": dup_count},
        new_config={"keep": keep, "subset": valid_subset},
        rows_before=rows_before,
        rows_after=rows_after,
        cols_before=cols_before,
        cols_after=cols_after,
        summary=summary,
    )
    return {
        "operation_id": op.id,
        "version_id": new_ver.id,
        "removed_rows": rows_before - rows_after,
        "rows_after": rows_after,
        "summary": summary,
    }


def handle_outliers(
    db: Session,
    dataset_id: str,
    columns: List[str],
    method: str = "iqr",
    threshold: float = 1.5,
    treatment: str = "inspect",
    confirm: bool = True,
) -> Dict[str, Any]:
    """Detect statistical outliers using IQR or Z-score and optionally filter/cap/transform."""
    dataset, df = load_active_dataframe(db, dataset_id)
    valid_cols = [c for c in columns if c in df.columns and classify_column_kind(df[c]) == "numerical"]
    if not valid_cols:
        raise HTTPException(status_code=400, detail="Select at least one numerical column for outlier analysis.")

    report: List[Dict[str, Any]] = []
    combined_mask = pd.Series(False, index=df.index)

    for col in valid_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        clean = s.dropna()
        if len(clean) < 4:
            continue
        if method == "zscore":
            mean = float(clean.mean())
            std = float(clean.std(ddof=1))
            if std == 0:
                lower, upper = mean, mean
                col_mask = pd.Series(False, index=df.index)
            else:
                z = (s - mean) / std
                col_mask = z.abs() > threshold
                lower = mean - threshold * std
                upper = mean + threshold * std
        else:
            q1 = float(clean.quantile(0.25))
            q3 = float(clean.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            col_mask = (s < lower) | (s > upper)

        col_mask = col_mask.fillna(False)
        combined_mask = combined_mask | col_mask
        outlier_vals = [to_python_scalar(v) for v in s[col_mask].head(20).tolist()]

        report.append(
            {
                "column": col,
                "method": method,
                "threshold": threshold,
                "outlier_count": int(col_mask.sum()),
                "outlier_pct": round(float(col_mask.mean() * 100), 2),
                "lower_bound": to_python_scalar(lower),
                "upper_bound": to_python_scalar(upper),
                "min": to_python_scalar(clean.min()),
                "q1": to_python_scalar(clean.quantile(0.25)),
                "median": to_python_scalar(clean.median()),
                "q3": to_python_scalar(clean.quantile(0.75)),
                "max": to_python_scalar(clean.max()),
                "sample_outliers": outlier_vals,
                "boxplot_values": [to_python_scalar(v) for v in clean.tolist()[:1500]],
                "scientific_note": (
                    "Statistical outliers are extreme observations relative to the bulk distribution; "
                    "they are NOT automatically data errors. Verify domain plausibility before filtering."
                ),
            }
        )

    if treatment == "inspect":
        return {
            "dataset_id": dataset_id,
            "treatment": "inspect",
            "total_flagged_rows": int(combined_mask.sum()),
            "columns_report": report,
            "sample_flagged_rows": sanitize_json_records(df[combined_mask].head(30)),
        }

    if not confirm:
        raise HTTPException(status_code=400, detail="Confirmation required to transform/filter outliers.")

    parent_version_id = dataset.active_version_id
    rows_before, cols_before = df.shape
    new_df = df.copy()

    if treatment == "filter":
        new_df = new_df[~combined_mask].reset_index(drop=True)
    elif treatment == "cap":
        for item in report:
            col = item["column"]
            lo, hi = item["lower_bound"], item["upper_bound"]
            if lo is not None and hi is not None:
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce").clip(lower=lo, upper=hi)
    elif treatment == "log_transform":
        for item in report:
            col = item["column"]
            s = pd.to_numeric(new_df[col], errors="coerce")
            min_val = float(s.min())
            shift = abs(min_val) + 1.0 if min_val <= 0 else 0.0
            new_df[col] = np.log1p(s + shift) if shift > 0 else np.log1p(s)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported outlier treatment '{treatment}'.")

    rows_after, cols_after = new_df.shape
    summary = f"Outlier treatment ({treatment}, {method}) on {', '.join(valid_cols)}"
    new_ver = save_new_version(db, dataset, new_df, summary)
    op = _record_operation(
        db=db,
        dataset=dataset,
        parent_version_id=parent_version_id,
        new_version=new_ver,
        operation_type=f"outlier_{treatment}",
        columns_affected=valid_cols,
        previous_config={"flagged_rows": int(combined_mask.sum())},
        new_config={"method": method, "threshold": threshold, "treatment": treatment},
        rows_before=rows_before,
        rows_after=rows_after,
        cols_before=cols_before,
        cols_after=cols_after,
        summary=summary,
    )
    return {
        "operation_id": op.id,
        "version_id": new_ver.id,
        "summary": summary,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "columns_report": report,
    }


def apply_transformation(
    db: Session,
    dataset_id: str,
    operation: str,
    columns: List[str],
    params: Dict[str, Any],
    confirm: bool = True,
) -> Dict[str, Any]:
    """Execute safe, predefined data transformations and record versioned history."""
    if not confirm:
        raise HTTPException(status_code=400, detail="Confirmation required to transform dataset.")

    dataset, df = load_active_dataframe(db, dataset_id)
    parent_version_id = dataset.active_version_id
    rows_before, cols_before = df.shape
    new_df = df.copy()

    if operation in {"minmax", "standard", "log", "sqrt"}:
        valid_cols = [c for c in columns if c in new_df.columns]
        if not valid_cols:
            raise HTTPException(status_code=400, detail="Select at least one valid column.")
        for col in valid_cols:
            s = pd.to_numeric(new_df[col], errors="coerce")
            if s.dropna().empty:
                raise HTTPException(status_code=400, detail=f"Column '{col}' cannot be coerced to numeric.")
            if operation == "minmax":
                mn, mx = float(s.min()), float(s.max())
                new_df[col] = 0.0 if mx == mn else (s - mn) / (mx - mn)
            elif operation == "standard":
                mean, std = float(s.mean()), float(s.std(ddof=0))
                new_df[col] = 0.0 if std == 0 else (s - mean) / std
            elif operation == "log":
                min_val = float(s.min())
                if min_val < 0:
                    shift = abs(min_val) + 1.0
                    new_df[col] = np.log1p(s + shift)
                else:
                    new_df[col] = np.log1p(s)
            elif operation == "sqrt":
                if float(s.min()) < 0:
                    raise HTTPException(status_code=400, detail=f"Square-root requires non-negative values in '{col}'.")
                new_df[col] = np.sqrt(s)
        affected = valid_cols
        summary = f"Applied {operation} scaling/transform to {', '.join(valid_cols)}"

    elif operation == "onehot":
        valid_cols = [c for c in columns if c in new_df.columns]
        if not valid_cols:
            raise HTTPException(status_code=400, detail="Select at least one categorical column for one-hot encoding.")
        drop_first = bool(params.get("drop_first", False))
        new_df = pd.get_dummies(new_df, columns=valid_cols, drop_first=drop_first, dtype=int)
        affected = valid_cols
        summary = f"One-hot encoded {', '.join(valid_cols)}"

    elif operation == "label_encode":
        valid_cols = [c for c in columns if c in new_df.columns]
        if not valid_cols:
            raise HTTPException(status_code=400, detail="Select at least one column for label encoding.")
        for col in valid_cols:
            codes, _ = pd.factorize(new_df[col], use_na_sentinel=True)
            new_df[col] = pd.Series(codes, index=new_df.index).replace(-1, np.nan)
        affected = valid_cols
        summary = f"Label encoded {', '.join(valid_cols)}"

    elif operation == "cast_type":
        target_type = params.get("target_type", "float")
        valid_cols = [c for c in columns if c in new_df.columns]
        if not valid_cols:
            raise HTTPException(status_code=400, detail="Select column(s) to convert data type.")
        for col in valid_cols:
            if target_type == "float":
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
            elif target_type == "int":
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce").round().astype("Int64")
            elif target_type == "string":
                new_df[col] = new_df[col].astype(str)
            elif target_type == "datetime":
                new_df[col] = pd.to_datetime(new_df[col], errors="coerce", format="mixed")
            elif target_type == "category":
                new_df[col] = new_df[col].astype(str)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported target type '{target_type}'.")
        affected = valid_cols
        summary = f"Converted {', '.join(valid_cols)} to {target_type}"

    elif operation == "datetime_extract":
        valid_cols = [c for c in columns if c in new_df.columns]
        if not valid_cols:
            raise HTTPException(status_code=400, detail="Select datetime column(s).")
        parts = params.get("parts") or ["year", "month", "day", "dayofweek"]
        for col in valid_cols:
            dt = pd.to_datetime(new_df[col], errors="coerce", format="mixed")
            if "year" in parts:
                new_df[f"{col}_year"] = dt.dt.year
            if "month" in parts:
                new_df[f"{col}_month"] = dt.dt.month
            if "day" in parts:
                new_df[f"{col}_day"] = dt.dt.day
            if "dayofweek" in parts:
                new_df[f"{col}_dayofweek"] = dt.dt.dayofweek
        affected = valid_cols
        summary = f"Extracted datetime parts ({', '.join(parts)}) from {', '.join(valid_cols)}"

    elif operation == "rename":
        mapping = params.get("mapping") or {}
        if not mapping:
            old_col = columns[0] if columns else params.get("old_name")
            new_col = params.get("new_name")
            if old_col and new_col:
                mapping = {old_col: str(new_col).strip()}
        if not mapping:
            raise HTTPException(status_code=400, detail="Provide old and new column names.")
        for k, v in mapping.items():
            if k not in new_df.columns:
                raise HTTPException(status_code=404, detail=f"Column '{k}' not found.")
            if not v or v in new_df.columns and v != k:
                raise HTTPException(status_code=400, detail=f"Invalid or conflicting target name '{v}'.")
        new_df = new_df.rename(columns=mapping)
        affected = list(mapping.keys())
        summary = f"Renamed columns: {mapping}"

    elif operation == "drop_columns":
        valid_cols = [c for c in columns if c in new_df.columns]
        if not valid_cols:
            raise HTTPException(status_code=400, detail="No valid columns selected to delete.")
        if len(valid_cols) >= len(new_df.columns):
            raise HTTPException(status_code=400, detail="Cannot delete all columns in the dataset.")
        new_df = new_df.drop(columns=valid_cols)
        affected = valid_cols
        summary = f"Deleted columns: {', '.join(valid_cols)}"

    elif operation == "derive_column":
        # Safe predefined operations only (no arbitrary eval)
        new_name = str(params.get("new_name", "")).strip()
        op_kind = params.get("derive_op", "sum")
        col_a = params.get("col_a") or (columns[0] if len(columns) > 0 else None)
        col_b = params.get("col_b") or (columns[1] if len(columns) > 1 else None)
        if not new_name:
            raise HTTPException(status_code=400, detail="Provide a name for the new derived column.")
        if new_name in new_df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{new_name}' already exists.")
        if not col_a or col_a not in new_df.columns:
            raise HTTPException(status_code=400, detail="Valid primary column 'col_a' is required.")
        sa = pd.to_numeric(new_df[col_a], errors="coerce")
        if op_kind in {"sum", "difference", "product", "ratio"}:
            if not col_b or col_b not in new_df.columns:
                raise HTTPException(status_code=400, detail="Second column 'col_b' is required for binary derivation.")
            sb = pd.to_numeric(new_df[col_b], errors="coerce")
            if op_kind == "sum":
                new_df[new_name] = sa + sb
            elif op_kind == "difference":
                new_df[new_name] = sa - sb
            elif op_kind == "product":
                new_df[new_name] = sa * sb
            elif op_kind == "ratio":
                new_df[new_name] = sa / sb.replace(0, np.nan)
            affected = [col_a, col_b, new_name]
        elif op_kind == "zscore":
            std = float(sa.std(ddof=0))
            new_df[new_name] = 0.0 if std == 0 else (sa - float(sa.mean())) / std
            affected = [col_a, new_name]
        elif op_kind == "bin_quartiles":
            new_df[new_name] = pd.qcut(sa, q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop").astype(str)
            affected = [col_a, new_name]
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported derived operation '{op_kind}'.")
        summary = f"Created derived column '{new_name}' via {op_kind}"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported transformation '{operation}'.")

    rows_after, cols_after = new_df.shape
    new_ver = save_new_version(db, dataset, new_df, summary)
    op = _record_operation(
        db=db,
        dataset=dataset,
        parent_version_id=parent_version_id,
        new_version=new_ver,
        operation_type=f"transform_{operation}",
        columns_affected=affected,
        previous_config={"columns": [str(c) for c in df.columns]},
        new_config={"operation": operation, "params": params},
        rows_before=rows_before,
        rows_after=rows_after,
        cols_before=cols_before,
        cols_after=cols_after,
        summary=summary,
    )
    return {
        "operation_id": op.id,
        "version_id": new_ver.id,
        "summary": summary,
        "rows_after": rows_after,
        "cols_after": cols_after,
    }


def undo_last_operation(db: Session, dataset_id: str) -> Dict[str, Any]:
    """Undo the most recent non-undone cleaning operation by restoring its parent version."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    last_op = (
        db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == dataset_id, CleaningOperation.is_undone.is_(False))
        .order_by(CleaningOperation.created_at.desc())
        .first()
    )
    if not last_op or not last_op.parent_version_id:
        raise HTTPException(status_code=400, detail="No cleaning operations available to undo.")

    parent_ver = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.id == last_op.parent_version_id, DatasetVersion.dataset_id == dataset_id)
        .first()
    )
    if not parent_ver:
        raise HTTPException(status_code=404, detail="Parent dataset version not found.")

    db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset_id).update({"is_active": False})
    parent_ver.is_active = True
    dataset.active_version_id = parent_ver.id
    dataset.row_count = parent_ver.row_count
    dataset.column_count = parent_ver.column_count
    dataset.missing_count = parent_ver.missing_count
    dataset.duplicate_count = parent_ver.duplicate_count
    dataset.memory_usage_bytes = parent_ver.memory_usage_bytes
    dataset.schema_metadata = parent_ver.schema_metadata
    last_op.is_undone = True
    db.commit()
    return {"status": "undone", "operation_id": last_op.id, "active_version_id": parent_ver.id}


def redo_last_operation(db: Session, dataset_id: str) -> Dict[str, Any]:
    """Redo the oldest undone cleaning operation whose parent matches current active version."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    undone_op = (
        db.query(CleaningOperation)
        .filter(
            CleaningOperation.dataset_id == dataset_id,
            CleaningOperation.is_undone.is_(True),
            CleaningOperation.parent_version_id == dataset.active_version_id,
        )
        .order_by(CleaningOperation.created_at.asc())
        .first()
    )
    if not undone_op or not undone_op.version_id:
        raise HTTPException(status_code=400, detail="No undone operation available to redo.")

    target_ver = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.id == undone_op.version_id, DatasetVersion.dataset_id == dataset_id)
        .first()
    )
    if not target_ver:
        raise HTTPException(status_code=404, detail="Target version for redo not found.")

    db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset_id).update({"is_active": False})
    target_ver.is_active = True
    dataset.active_version_id = target_ver.id
    dataset.row_count = target_ver.row_count
    dataset.column_count = target_ver.column_count
    dataset.missing_count = target_ver.missing_count
    dataset.duplicate_count = target_ver.duplicate_count
    dataset.memory_usage_bytes = target_ver.memory_usage_bytes
    dataset.schema_metadata = target_ver.schema_metadata
    undone_op.is_undone = False
    db.commit()
    return {"status": "redone", "operation_id": undone_op.id, "active_version_id": target_ver.id}


def reset_to_original(db: Session, dataset_id: str) -> Dict[str, Any]:
    """Reset the active dataset pointer back to the original immutable version."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    orig_ver = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset_id, DatasetVersion.is_original.is_(True))
        .first()
    )
    if not orig_ver:
        raise HTTPException(status_code=404, detail="Original version not found.")

    db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset_id).update({"is_active": False})
    orig_ver.is_active = True
    dataset.active_version_id = orig_ver.id
    dataset.row_count = orig_ver.row_count
    dataset.column_count = orig_ver.column_count
    dataset.missing_count = orig_ver.missing_count
    dataset.duplicate_count = orig_ver.duplicate_count
    dataset.memory_usage_bytes = orig_ver.memory_usage_bytes
    dataset.schema_metadata = orig_ver.schema_metadata
    db.query(CleaningOperation).filter(CleaningOperation.dataset_id == dataset_id).update({"is_undone": True})
    db.commit()
    return {"status": "reset", "active_version_id": orig_ver.id, "row_count": orig_ver.row_count}
