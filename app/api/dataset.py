"""Dataset retrieval, listing, preview, column inspection, and deletion endpoints."""

import shutil
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.config import STORAGE_DIR
from app.database import get_db
from app.models.database_models import Dataset, DatasetVersion
from app.schemas.dataset import DatasetOut
from app.services.file_service import (
    build_preview_payload,
    get_dataset_or_404,
    load_active_dataframe,
)
from app.utils.helpers import extract_dataset_metadata, to_python_scalar
from app.utils.validators import ensure_within_directory

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


@router.get("")
def list_datasets(session_id: str = Query(default="default"), db: Session = Depends(get_db)):
    """List datasets belonging to the current session."""
    datasets = (
        db.query(Dataset)
        .filter(Dataset.session_id == session_id)
        .order_by(Dataset.updated_at.desc())
        .all()
    )
    return {"datasets": [DatasetOut.model_validate(d).model_dump() for d in datasets]}


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Fetch metadata for a specific dataset."""
    return get_dataset_or_404(db, dataset_id)


@router.get("/{dataset_id}/preview")
def get_dataset_preview(
    dataset_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=200),
    search: Optional[str] = Query(default=None),
    column: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Return paginated rows, head(10), tail(10), and quality metrics."""
    dataset, df = load_active_dataframe(db, dataset_id)
    return build_preview_payload(
        dataset=dataset,
        df=df,
        page=page,
        page_size=page_size,
        search=search,
        column_filter=column,
    )


@router.get("/{dataset_id}/columns")
def get_dataset_columns(
    dataset_id: str,
    column: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Return detailed column metadata and optional single-column deep inspection."""
    dataset, df = load_active_dataframe(db, dataset_id)
    meta = extract_dataset_metadata(df)

    if column:
        if column not in df.columns:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Column '{column}' not found.")
        s = df[column]
        col_meta = next((c for c in meta["columns"] if c["name"] == column), {})
        top_values = [
            {"value": to_python_scalar(k), "count": int(v)}
            for k, v in s.value_counts(dropna=True).head(15).items()
        ]
        summary_stats = {}
        if col_meta.get("kind") == "numerical":
            clean_s = s.dropna().astype(float)
            if len(clean_s) > 0:
                summary_stats = {
                    "min": to_python_scalar(clean_s.min()),
                    "max": to_python_scalar(clean_s.max()),
                    "mean": to_python_scalar(clean_s.mean()),
                    "median": to_python_scalar(clean_s.median()),
                    "std": to_python_scalar(clean_s.std()),
                }
        return {
            "dataset_id": dataset.id,
            "column": col_meta,
            "top_values": top_values,
            "summary_stats": summary_stats,
        }

    return {"dataset_id": dataset.id, "columns": meta["columns"], "type_counts": meta["type_counts"]}


@router.get("/{dataset_id}/summary")
def get_dataset_summary(dataset_id: str, db: Session = Depends(get_db)):
    """Return high-level KPI summary and version list for the dataset."""
    dataset, df = load_active_dataframe(db, dataset_id)
    meta = extract_dataset_metadata(df)
    versions = (
        db.query(DatasetVersion)
        .filter(DatasetVersion.dataset_id == dataset_id)
        .order_by(DatasetVersion.version_number.asc())
        .all()
    )
    return {
        "dataset": DatasetOut.model_validate(dataset).model_dump(),
        "metadata": meta,
        "versions": [
            {
                "id": v.id,
                "version_number": v.version_number,
                "label": v.label,
                "row_count": v.row_count,
                "column_count": v.column_count,
                "missing_count": v.missing_count,
                "duplicate_count": v.duplicate_count,
                "is_original": v.is_original,
                "is_active": v.is_active,
                "created_at": v.created_at,
            }
            for v in versions
        ],
    }


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """Delete a dataset, its versions, analysis records, and stored files."""
    dataset = get_dataset_or_404(db, dataset_id)
    for sub in ("uploads", "versions"):
        folder = ensure_within_directory(STORAGE_DIR / sub / dataset_id, STORAGE_DIR)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
    db.delete(dataset)
    db.commit()
    return {"status": "deleted", "dataset_id": dataset_id}
