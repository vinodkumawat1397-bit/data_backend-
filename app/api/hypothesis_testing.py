"""Hypothesis Testing execution, recommendation, and result retrieval endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import HypothesisTestResult, SavedHypothesis
from app.schemas.hypothesis import (
    ExecuteHypothesisTestRequest,
    RecommendTestRequest,
    ValidateAssumptionsRequest,
)
from app.services.file_service import load_active_dataframe
from app.services.hypothesis_service import (
    execute_hypothesis_test,
    recommend_statistical_test,
    validate_test_assumptions,
)

router = APIRouter(prefix="/api/hypothesis-testing", tags=["Hypothesis Testing"])


def _serialize_test_result(r: HypothesisTestResult) -> dict:
    return {
        "id": r.id,
        "dataset_id": r.dataset_id,
        "hypothesis_id": r.hypothesis_id,
        "test_name": r.test_name,
        "variables": r.variables,
        "null_hypothesis": r.null_hypothesis,
        "alternative_hypothesis": r.alternative_hypothesis,
        "significance_level": r.significance_level,
        "test_statistic": r.test_statistic,
        "p_value": r.p_value,
        "confidence_interval": r.confidence_interval,
        "effect_size": r.effect_size,
        "assumption_checks": r.assumption_checks,
        "decision": r.decision,
        "statistical_conclusion": r.statistical_conclusion,
        "ai_interpretation": r.ai_interpretation,
        "details": r.details,
        "created_at": r.created_at,
    }


@router.post("/recommend-test")
def recommend_test(payload: RecommendTestRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    indep = payload.independent_variable
    dep = payload.dependent_variable
    if payload.hypothesis_id:
        hyp = db.query(SavedHypothesis).filter(SavedHypothesis.id == payload.hypothesis_id).first()
        if hyp:
            indep = indep or hyp.independent_variable
            dep = dep or hyp.dependent_variable
    return recommend_statistical_test(df, indep, dep, paired=payload.paired)


@router.post("/validate-assumptions")
def validate_assumptions(payload: ValidateAssumptionsRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    checks = validate_test_assumptions(
        df=df,
        test_name=payload.test_name,
        indep_col=payload.independent_variable,
        dep_col=payload.dependent_variable,
        alpha=payload.alpha,
    )
    return {"test_name": payload.test_name, "assumption_checks": checks}


@router.post("/execute")
def execute_test(payload: ExecuteHypothesisTestRequest, db: Session = Depends(get_db)):
    record = execute_hypothesis_test(
        db=db,
        dataset_id=payload.dataset_id,
        hypothesis_id=payload.hypothesis_id,
        test_name=payload.test_name,
        indep_col=payload.independent_variable,
        dep_col=payload.dependent_variable,
        null_hypothesis=payload.null_hypothesis,
        alternative_hypothesis=payload.alternative_hypothesis,
        alpha=payload.alpha,
        include_ai_interpretation=payload.include_ai_interpretation,
    )
    return _serialize_test_result(record)


@router.get("/results/{result_id}")
def get_test_result(result_id: str, db: Session = Depends(get_db)):
    record = db.query(HypothesisTestResult).filter(HypothesisTestResult.id == result_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Hypothesis test result not found.")
    return _serialize_test_result(record)


@router.get("/dataset/{dataset_id}")
def list_dataset_test_results(dataset_id: str, db: Session = Depends(get_db)):
    records = (
        db.query(HypothesisTestResult)
        .filter(HypothesisTestResult.dataset_id == dataset_id)
        .order_by(HypothesisTestResult.created_at.desc())
        .all()
    )
    return {"results": [_serialize_test_result(r) for r in records]}
