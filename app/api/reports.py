"""Report generation, listing, and file download endpoints."""

from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import STORAGE_DIR
from app.database import get_db
from app.models.database_models import GeneratedReport
from app.schemas.ml import ReportGenerateRequest
from app.services.report_service import assemble_report_bundle, create_report
from app.utils.validators import ensure_within_directory

router = APIRouter(prefix="/api/reports", tags=["Reports & Export"])


@router.post("/generate")
def generate_report_endpoint(payload: ReportGenerateRequest, db: Session = Depends(get_db)):
    rec = create_report(
        db=db,
        dataset_id=payload.dataset_id,
        title=payload.title,
        report_format=payload.report_format,
        sections=payload.sections,
    )
    return {
        "id": rec.id,
        "dataset_id": rec.dataset_id,
        "title": rec.title,
        "report_format": rec.report_format,
        "sections": rec.sections,
        "file_size_bytes": rec.file_size_bytes,
        "created_at": rec.created_at,
        "download_url": f"/api/reports/{rec.id}/download",
    }


@router.get("/dataset/{dataset_id}")
def list_dataset_reports(dataset_id: str, db: Session = Depends(get_db)):
    rows = (
        db.query(GeneratedReport)
        .filter(GeneratedReport.dataset_id == dataset_id)
        .order_by(GeneratedReport.created_at.desc())
        .all()
    )
    return {
        "reports": [
            {
                "id": r.id,
                "title": r.title,
                "report_format": r.report_format,
                "file_size_bytes": r.file_size_bytes,
                "created_at": r.created_at,
                "download_url": f"/api/reports/{r.id}/download",
            }
            for r in rows
        ]
    }


@router.get("/preview-bundle/{dataset_id}")
def preview_report_bundle(dataset_id: str, db: Session = Depends(get_db)):
    return assemble_report_bundle(db, dataset_id)


@router.get("/{report_id}/download")
def download_report(report_id: str, db: Session = Depends(get_db)):
    rec = db.query(GeneratedReport).filter(GeneratedReport.id == report_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Report not found.")
    path = ensure_within_directory(Path(rec.file_path), STORAGE_DIR)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing from storage.")

    media_types = {
        "pdf": "application/pdf",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "csv": "text/csv",
        "json": "application/json",
        "html": "text/html",
    }
    return FileResponse(
        path=str(path),
        media_type=media_types.get(rec.report_format, "application/octet-stream"),
        filename=f"{rec.title.replace(' ', '_')}.{rec.report_format}",
    )
