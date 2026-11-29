"""Dataset upload and sample dataset loading endpoints."""

from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.schemas.dataset import DatasetOut, SampleLoadRequest
from app.services.file_service import (
    build_preview_payload,
    create_dataset_record,
    detect_excel_sheets,
    parse_dataframe_from_bytes,
)
from app.services.sample_data_service import SAMPLE_CATALOG, build_sample_dataframe
from app.utils.validators import validate_extension, validate_file_content

router = APIRouter(prefix="/api/datasets", tags=["Dataset Upload"])


@router.get("/samples")
def list_sample_datasets():
    """Return built-in synthetic sample datasets for demonstration and testing."""
    return {"samples": SAMPLE_CATALOG}


@router.post("/load-sample", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def load_sample_dataset(payload: SampleLoadRequest, db: Session = Depends(get_db)):
    """Load one of the built-in synthetic sample datasets into the active workspace."""
    try:
        df = build_sample_dataframe(payload.sample_key)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    sample_meta = next((s for s in SAMPLE_CATALOG if s["key"] == payload.sample_key), None)
    display_name = sample_meta["name"] if sample_meta else payload.sample_key
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    dataset = create_dataset_record(
        db=db,
        df=df,
        filename=f"{payload.sample_key}.csv",
        file_format="csv",
        file_size_bytes=len(csv_bytes),
        raw_bytes=csv_bytes,
        session_id=payload.session_id,
        parse_options={"source": "sample", "sample_key": payload.sample_key},
        display_name=display_name,
    )
    return dataset


@router.post("/inspect-sheets")
async def inspect_excel_sheets(file: UploadFile = File(...)):
    """Inspect worksheet names of an uploaded Excel file before full ingestion."""
    settings = get_settings()
    ext = validate_extension(file.filename or "")
    if ext not in {".xlsx", ".xls"}:
        return {"sheets": [], "is_excel": False}
    raw_bytes = await file.read()
    if len(raw_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )
    validate_file_content(raw_bytes, ext)
    sheets = detect_excel_sheets(raw_bytes, ext)
    return {"sheets": sheets, "is_excel": True}


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    delimiter: Optional[str] = Form(default=None),
    encoding: str = Form(default="utf-8"),
    header_row: int = Form(default=0),
    decimal: str = Form(default="."),
    sheet_name: Optional[str] = Form(default=None),
    session_id: str = Form(default="default"),
    display_name: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    """Upload, validate, parse, and store a structured dataset with initial preview."""
    settings = get_settings()
    filename = file.filename or "dataset.csv"
    ext = validate_extension(filename)

    raw_bytes = await file.read()
    if len(raw_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
        )

    validate_file_content(raw_bytes, ext)

    sheets = detect_excel_sheets(raw_bytes, ext) if ext in {".xlsx", ".xls"} else []
    parse_options = {
        "delimiter": delimiter,
        "encoding": encoding,
        "header_row": header_row,
        "decimal": decimal,
        "sheet_name": sheet_name or (sheets[0] if sheets else None),
        "available_sheets": sheets,
    }

    df = parse_dataframe_from_bytes(
        raw_bytes=raw_bytes,
        ext=ext,
        delimiter=delimiter,
        encoding=encoding,
        header_row=header_row,
        decimal=decimal,
        sheet_name=parse_options["sheet_name"],
    )

    dataset = create_dataset_record(
        db=db,
        df=df,
        filename=filename,
        file_format=ext.lstrip("."),
        file_size_bytes=len(raw_bytes),
        raw_bytes=raw_bytes,
        session_id=session_id,
        parse_options=parse_options,
        display_name=display_name,
    )

    preview = build_preview_payload(dataset, df, page=1, page_size=25)
    return {
        "dataset": DatasetOut.model_validate(dataset).model_dump(),
        "preview": preview,
        "sheets": sheets,
    }
