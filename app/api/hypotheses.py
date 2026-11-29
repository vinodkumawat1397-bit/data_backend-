"""AI Hypothesis Generation and Hypothesis Library endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import SavedHypothesis
from app.schemas.hypothesis import (
    HypothesisCreate,
    HypothesisGenerateRequest,
    HypothesisOut,
    HypothesisUpdate,
)
from app.services.file_service import get_dataset_or_404
from app.services.hypothesis_service import generate_and_store_hypotheses

router = APIRouter(prefix="/api/hypotheses", tags=["Hypotheses"])


@router.post("/generate")
def generate_hypotheses(payload: HypothesisGenerateRequest, db: Session = Depends(get_db)):
    saved = generate_and_store_hypotheses(
        db=db,
        dataset_id=payload.dataset_id,
        research_question=payload.research_question,
        auto_generate=payload.auto_generate,
        max_hypotheses=payload.max_hypotheses,
    )
    return {"hypotheses": [HypothesisOut.model_validate(h).model_dump() for h in saved]}


@router.post("/save", response_model=HypothesisOut, status_code=status.HTTP_201_CREATED)
def save_hypothesis(payload: HypothesisCreate, db: Session = Depends(get_db)):
    get_dataset_or_404(db, payload.dataset_id)
    hyp = SavedHypothesis(**payload.model_dump())
    db.add(hyp)
    db.commit()
    db.refresh(hyp)
    return hyp


@router.get("/{dataset_id}")
def list_hypotheses(dataset_id: str, db: Session = Depends(get_db)):
    get_dataset_or_404(db, dataset_id)
    items = (
        db.query(SavedHypothesis)
        .filter(SavedHypothesis.dataset_id == dataset_id)
        .order_by(SavedHypothesis.relevance_score.desc(), SavedHypothesis.created_at.desc())
        .all()
    )
    return {"hypotheses": [HypothesisOut.model_validate(h).model_dump() for h in items]}


@router.put("/{hypothesis_id}", response_model=HypothesisOut)
def update_hypothesis(hypothesis_id: str, payload: HypothesisUpdate, db: Session = Depends(get_db)):
    hyp = db.query(SavedHypothesis).filter(SavedHypothesis.id == hypothesis_id).first()
    if not hyp:
        raise HTTPException(status_code=404, detail="Hypothesis not found.")
    for field, val in payload.model_dump(exclude_unset=True).items():
        setattr(hyp, field, val)
    db.commit()
    db.refresh(hyp)
    return hyp


@router.delete("/{hypothesis_id}")
def delete_hypothesis(hypothesis_id: str, db: Session = Depends(get_db)):
    hyp = db.query(SavedHypothesis).filter(SavedHypothesis.id == hypothesis_id).first()
    if not hyp:
        raise HTTPException(status_code=404, detail="Hypothesis not found.")
    db.delete(hyp)
    db.commit()
    return {"status": "deleted", "hypothesis_id": hypothesis_id}
