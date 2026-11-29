"""Statistical hypothesis testing endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.statistics import (
    ChiSquareRequest,
    GroupComparisonRequest,
    NormalityTestRequest,
    StatCorrelationRequest,
    VarianceTestRequest,
)
from app.services.file_service import load_active_dataframe
from app.services.statistics_service import (
    run_chi_square_test,
    run_correlation_test,
    run_group_comparison_test,
    run_normality_test,
    run_variance_test,
)

router = APIRouter(prefix="/api/statistics", tags=["Statistical Analysis"])


@router.post("/normality")
def test_normality(payload: NormalityTestRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return run_normality_test(df, payload.column, payload.test_type, payload.alpha)


@router.post("/correlation")
def test_correlation(payload: StatCorrelationRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return run_correlation_test(df, payload.column_x, payload.column_y, payload.method, payload.alpha)


@router.post("/group-comparison")
def test_group_comparison(payload: GroupComparisonRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return run_group_comparison_test(
        df=df,
        value_col=payload.value_column,
        group_col=payload.group_column,
        second_value_col=payload.second_value_column,
        test_type=payload.test_type,
        alpha=payload.alpha,
        correction=payload.correction,
    )


@router.post("/chi-square")
def test_chi_square(payload: ChiSquareRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return run_chi_square_test(df, payload.column_a, payload.column_b, payload.alpha)


@router.post("/variance")
def test_variance(payload: VarianceTestRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return run_variance_test(df, payload.value_column, payload.group_column, payload.test_type, payload.alpha)
