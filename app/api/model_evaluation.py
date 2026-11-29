"""Model evaluation and feature importance endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import MLModelRecord
from app.services.ml_service import serialize_ml_model

router = APIRouter(prefix="/api/ml", tags=["Model Evaluation"])


@router.get("/evaluate/{model_id}")
def evaluate_model_endpoint(model_id: str, db: Session = Depends(get_db)):
    rec = db.query(MLModelRecord).filter(MLModelRecord.id == model_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Trained model not found.")
    return serialize_ml_model(rec)


@router.get("/feature-importance/{model_id}")
def feature_importance_endpoint(model_id: str, db: Session = Depends(get_db)):
    rec = db.query(MLModelRecord).filter(MLModelRecord.id == model_id).first()
    if not rec or not rec.evaluation:
        raise HTTPException(status_code=404, detail="Model evaluation not found.")
    return {
        "model_id": rec.id,
        "algorithm": rec.display_name,
        "feature_importance": rec.evaluation.feature_importance,
    }
