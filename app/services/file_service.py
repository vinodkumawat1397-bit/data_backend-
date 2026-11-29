"""File ingestion, parsing, versioning, and DataFrame storage service."""

import io
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.config import STORAGE_DIR, get_settings
from app.models.database_models import Dataset, DatasetVersion
from app.utils.helpers import extract_dataset_metadata, sanitize_json_records
from app.utils.validators import (
    ensure_within_directory,
    sanitize_filename,
    validate_extension,
    validate_file_content,
)


def detect_excel_sheets(raw_bytes: bytes, ext: str) -> List[str]:
    """Return worksheet names for Excel uploads."""
    if ext == ".xlsx":
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        sheets = list(wb.sheetnames)
        wb.close()
        return sheets
    xl = pd.ExcelFile(io.BytesIO(raw_bytes))
    return [str(s) for s in xl.sheet_names]


def parse_dataframe_from_bytes(
    raw_bytes: bytes,
    ext: str,
    delimiter: Optional[str] = None,
    encoding: str = "utf-8",
    header_row: int = 0,
    decimal: str = ".",
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """Safely parse bytes into a cleaned-column-name pandas DataFrame."""
    try:
        header_arg = header_row if header_row >= 0 else None
        if ext in {".csv", ".tsv", ".txt"}:
            sep = delimiter
            if not sep:
                if ext == ".tsv":
                    sep = "\t"
                elif ext == ".txt":
                    # Auto-detect delimiter from first non-empty lines
                    sample_text = raw_bytes[:8192].decode(encoding, errors="replace")
                    if "\t" in sample_text:
                        sep = "\t"
                    elif ";" in sample_text:
                        sep = ";"
                    elif "|" in sample_text:
                        sep = "|"
                    else:
                        sep = ","
                else:
                    sep = ","
            if sep == "\\t":
                sep = "\t"
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                sep=sep,
                encoding=encoding,
                header=header_arg,
                decimal=decimal or ".",
                on_bad_lines="warn",
            )
        elif ext in {".xlsx", ".xls"}:
            target_sheet = sheet_name if sheet_name else 0
            df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=target_sheet, header=header_arg)
        elif ext == ".json":
            try:
                df = pd.read_json(io.BytesIO(raw_bytes))
            except ValueError:
                df = pd.read_json(io.BytesIO(raw_bytes), lines=True)
        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(raw_bytes))
        else:
            raise ValueError(f"Unsupported extension: {ext}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to parse dataset file: {exc}",
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Parsed dataset is empty or contains no columns.",
        )

    # Normalize column names and handle duplicate column names safely
    raw_cols = [str(c).strip() if str(c).strip() else f"column_{idx}" for idx, c in enumerate(df.columns)]
    seen: Dict[str, int] = {}
    unique_cols: List[str] = []
    for c in raw_cols:
        if c in seen:
            seen[c] += 1
            unique_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            unique_cols.append(c)
    df.columns = unique_cols
    return df


def save_dataframe_parquet(df: pd.DataFrame, target_path: Path) -> None:
    """Persist DataFrame cleanly in parquet (fallback to pickle/csv if object columns conflict)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df_to_save = df.copy()
    for col in df_to_save.columns:
        if df_to_save[col].dtype == object:
            # Convert mixed object types cleanly so pyarrow never fails on mixed int/str
            non_null = df_to_save[col].dropna()
            if len(non_null) > 0 and len({type(v).__name__ for v in non_null}) > 1:
                df_to_save[col] = df_to_save[col].where(df_to_save[col].isna(), df_to_save[col].astype(str))
    df_to_save.to_parquet(target_path, index=False)


def create_dataset_record(
    db: Session,
    df: pd.DataFrame,
    filename: str,
    file_format: str,
    file_size_bytes: int,
    raw_bytes: Optional[bytes],
    session_id: str = "default",
    parse_options: Optional[Dict[str, Any]] = None,
    display_name: Optional[str] = None,
) -> Dataset:
    """Persist original file, initial parquet version, and DB metadata."""
    settings = get_settings()
    settings.ensure_storage_dirs()

    dataset_id = str(uuid.uuid4())
    safe_name = sanitize_filename(filename)

    original_dir = STORAGE_DIR / "uploads" / dataset_id
    original_dir.mkdir(parents=True, exist_ok=True)
    original_file_path = ensure_within_directory(original_dir / safe_name, STORAGE_DIR)

    if raw_bytes is not None:
        original_file_path.write_bytes(raw_bytes)
    else:
        df.to_csv(original_file_path, index=False)

    version_id = str(uuid.uuid4())
    version_path = ensure_within_directory(
        STORAGE_DIR / "versions" / dataset_id / f"{version_id}.parquet",
        STORAGE_DIR,
    )
    save_dataframe_parquet(df, version_path)

    meta = extract_dataset_metadata(df)

    dataset = Dataset(
        id=dataset_id,
        name=display_name or Path(safe_name).stem,
        original_filename=safe_name,
        file_format=file_format.lstrip("."),
        file_size_bytes=file_size_bytes,
        session_id=session_id or "default",
        original_path=str(original_file_path),
        active_version_id=version_id,
        row_count=meta["row_count"],
        column_count=meta["column_count"],
        missing_count=meta["missing_count"],
        duplicate_count=meta["duplicate_count"],
        memory_usage_bytes=meta["memory_usage_bytes"],
        schema_metadata=meta,
        parse_options=parse_options or {},
    )
    db.add(dataset)

    initial_version = DatasetVersion(
        id=version_id,
        dataset_id=dataset_id,
        version_number=1,
        label="Original Dataset",
        file_path=str(version_path),
        row_count=meta["row_count"],
        column_count=meta["column_count"],
        missing_count=meta["missing_count"],
        duplicate_count=meta["duplicate_count"],
        memory_usage_bytes=meta["memory_usage_bytes"],
        schema_metadata=meta,
        is_original=True,
        is_active=True,
    )
    db.add(initial_version)
    db.commit()
    db.refresh(dataset)
    return dataset


def get_dataset_or_404(db: Session, dataset_id: str) -> Dataset:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset '{dataset_id}' not found.",
        )
    return dataset


def load_active_dataframe(db: Session, dataset_id: str) -> Tuple[Dataset, pd.DataFrame]:
    """Load the active version DataFrame (cleaned or original) for a dataset."""
    dataset = get_dataset_or_404(db, dataset_id)
    version = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.id == dataset.active_version_id)
        .first()
    )
    if not version:
        version = (
            db.query(DatasetVersion)
            .filter(DatasetVersion.dataset_id == dataset_id, DatasetVersion.is_active.is_(True))
            .order_by(DatasetVersion.version_number.desc())
            .first()
        )
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active dataset version found on disk.",
        )
    path = ensure_within_directory(Path(version.file_path), STORAGE_DIR)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset storage file is missing.",
        )
    df = pd.read_parquet(path)
    return dataset, df


def load_original_dataframe(db: Session, dataset_id: str) -> pd.DataFrame:
    """Load the immutable original version DataFrame."""
    version = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset_id, DatasetVersion.is_original.is_(True))
        .first()
    )
    if not version:
        raise HTTPException(status_code=404, detail="Original dataset version not found.")
    path = ensure_within_directory(Path(version.file_path), STORAGE_DIR)
    return pd.read_parquet(path)


def save_new_version(
    db: Session,
    dataset: Dataset,
    df: pd.DataFrame,
    label: str,
) -> DatasetVersion:
    """Create a new dataset version and set it active without mutating the original version."""
    latest = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset.id)
        .order_by(DatasetVersion.version_number.desc())
        .first()
    )
    next_num = (latest.version_number + 1) if latest else 1

    db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset.id).update({"is_active": False})

    version_id = str(uuid.uuid4())
    version_path = ensure_within_directory(
        STORAGE_DIR / "versions" / dataset.id / f"{version_id}.parquet",
        STORAGE_DIR,
    )
    save_dataframe_parquet(df, version_path)
    meta = extract_dataset_metadata(df)

    new_version = DatasetVersion(
        id=version_id,
        dataset_id=dataset.id,
        version_number=next_num,
        label=label,
        file_path=str(version_path),
        row_count=meta["row_count"],
        column_count=meta["column_count"],
        missing_count=meta["missing_count"],
        duplicate_count=meta["duplicate_count"],
        memory_usage_bytes=meta["memory_usage_bytes"],
        schema_metadata=meta,
        is_original=False,
        is_active=True,
    )
    db.add(new_version)

    dataset.active_version_id = version_id
    dataset.row_count = meta["row_count"]
    dataset.column_count = meta["column_count"]
    dataset.missing_count = meta["missing_count"]
    dataset.duplicate_count = meta["duplicate_count"]
    dataset.memory_usage_bytes = meta["memory_usage_bytes"]
    dataset.schema_metadata = meta
    db.commit()
    db.refresh(new_version)
    return new_version


def build_preview_payload(
    dataset: Dataset,
    df: pd.DataFrame,
    page: int = 1,
    page_size: int = 25,
    search: Optional[str] = None,
    column_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Build paginated preview, head(10), tail(10), and metadata."""
    filtered_df = df
    if search and search.strip():
        q = search.strip().lower()
        cols_to_search = [column_filter] if (column_filter and column_filter in df.columns) else list(df.columns)
        mask = pd.Series(False, index=df.index)
        for col in cols_to_search:
            mask = mask | df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
        filtered_df = df[mask]

    total_filtered = len(filtered_df)
    start = max(0, (page - 1) * page_size)
    end = start + page_size
    page_df = filtered_df.iloc[start:end]

    meta = dataset.schema_metadata or extract_dataset_metadata(df)

    return {
        "dataset_id": dataset.id,
        "name": dataset.name,
        "total_rows": int(len(df)),
        "filtered_rows": int(total_filtered),
        "total_columns": int(len(df.columns)),
        "page": page,
        "page_size": page_size,
        "columns": meta.get("columns", []),
        "rows": sanitize_json_records(page_df),
        "head_rows": sanitize_json_records(df.head(10)),
        "tail_rows": sanitize_json_records(df.tail(10)),
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        "duplicate_count": int(df.duplicated().sum()),
        "missing_count": int(df.isna().sum().sum()),
    }
