"""Data cleaning, transformation, undo/redo, reset, and export endpoints."""

import io
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import CleaningOperation
from app.schemas.cleaning import (
    CleaningHistoryItem,
    DatasetIdRequest,
    DuplicateAction,
    MissingValueAction,
    OutlierAction,
    TransformAction,
)
from app.services.cleaning_service import (
    analyze_missing_values,
    apply_transformation,
    handle_duplicates,
    handle_missing_values,
    handle_outliers,
    redo_last_operation,
    reset_to_original,
    undo_last_operation,
)
from app.services.file_service import load_active_dataframe

router = APIRouter(prefix="/api/cleaning", tags=["Data Cleaning"])


@router.get("/missing-analysis/{dataset_id}")
def get_missing_analysis(dataset_id: str, db: Session = Depends(get_db)):
    """Analyze missing values per column and recommend treatments."""
    _, df = load_active_dataframe(db, dataset_id)
    return {"dataset_id": dataset_id, "columns": analyze_missing_values(df)}


@router.post("/missing-values")
def clean_missing_values(payload: MissingValueAction, db: Session = Depends(get_db)):
    return handle_missing_values(
        db=db,
        dataset_id=payload.dataset_id,
        columns=payload.columns,
        strategy=payload.strategy,
        constant_value=payload.constant_value,
        confirm=payload.confirm,
    )


@router.post("/remove-duplicates")
def clean_duplicates(payload: DuplicateAction, db: Session = Depends(get_db)):
    return handle_duplicates(
        db=db,
        dataset_id=payload.dataset_id,
        action=payload.action,
        keep=payload.keep,
        subset=payload.subset,
        confirm=payload.confirm,
    )


@router.post("/outliers")
def clean_outliers(payload: OutlierAction, db: Session = Depends(get_db)):
    return handle_outliers(
        db=db,
        dataset_id=payload.dataset_id,
        columns=payload.columns,
        method=payload.method,
        threshold=payload.threshold,
        treatment=payload.treatment,
        confirm=payload.confirm,
    )


@router.post("/transform")
def transform_dataset(payload: TransformAction, db: Session = Depends(get_db)):
    return apply_transformation(
        db=db,
        dataset_id=payload.dataset_id,
        operation=payload.operation,
        columns=payload.columns,
        params=payload.params,
        confirm=payload.confirm,
    )


@router.post("/apply")
def apply_cleaning_checkpoint(payload: DatasetIdRequest, db: Session = Depends(get_db)):
    """Confirm the active cleaned version for downstream EDA/ML."""
    dataset, _ = load_active_dataframe(db, payload.dataset_id)
    return {
        "status": "applied",
        "dataset_id": dataset.id,
        "active_version_id": dataset.active_version_id,
        "row_count": dataset.row_count,
        "column_count": dataset.column_count,
    }


@router.post("/undo")
def undo_cleaning(payload: DatasetIdRequest, db: Session = Depends(get_db)):
    return undo_last_operation(db, payload.dataset_id)


@router.post("/redo")
def redo_cleaning(payload: DatasetIdRequest, db: Session = Depends(get_db)):
    return redo_last_operation(db, payload.dataset_id)


@router.post("/reset")
def reset_cleaning(payload: DatasetIdRequest, db: Session = Depends(get_db)):
    return reset_to_original(db, payload.dataset_id)


@router.get("/history")
def get_cleaning_history(dataset_id: str = Query(...), db: Session = Depends(get_db)):
    ops = (
        db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == dataset_id)
        .order_by(CleaningOperation.created_at.desc())
        .all()
    )
    return {"history": [CleaningHistoryItem.model_validate(o).model_dump() for o in ops]}


@router.get("/download/{dataset_id}")
def download_cleaned_dataset(
    dataset_id: str,
    fmt: str = Query(default="csv"),
    db: Session = Depends(get_db),
):
    """Download the currently active cleaned dataset in CSV or XLSX format."""
    dataset, df = load_active_dataframe(db, dataset_id)
    if fmt == "xlsx":
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{dataset.name}_cleaned.xlsx"'},
        )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{dataset.name}_cleaned.csv"'},
    )
