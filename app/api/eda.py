"""Exploratory Data Analysis (EDA) API endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.cleaning import DatasetIdRequest
from app.schemas.statistics import (
    BivariateRequest,
    CorrelationRequest,
    EDADatasetRequest,
    MultivariateRequest,
    UnivariateRequest,
)
from app.services.eda_service import (
    compute_bivariate_analysis,
    compute_correlation_matrix,
    compute_descriptive_statistics,
    compute_multivariate_analysis,
    compute_univariate_analysis,
    generate_automated_eda_report,
)
from app.services.file_service import load_active_dataframe

router = APIRouter(prefix="/api/eda", tags=["Exploratory Data Analysis"])


@router.get("/overview/{dataset_id}")
def get_eda_overview(dataset_id: str, db: Session = Depends(get_db)):
    """Return full automated EDA overview and dashboard chart series."""
    _, df = load_active_dataframe(db, dataset_id)
    report = generate_automated_eda_report(df)
    report["dataset_id"] = dataset_id
    return report


@router.post("/descriptive-statistics")
def get_descriptive_statistics(payload: EDADatasetRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return {
        "dataset_id": payload.dataset_id,
        **compute_descriptive_statistics(df, payload.columns),
    }


@router.post("/univariate")
def get_univariate(payload: UnivariateRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return {
        "dataset_id": payload.dataset_id,
        **compute_univariate_analysis(df, payload.column, payload.chart_type, payload.bins),
    }


@router.post("/bivariate")
def get_bivariate(payload: BivariateRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return {
        "dataset_id": payload.dataset_id,
        **compute_bivariate_analysis(df, payload.x_column, payload.y_column, payload.chart_type, payload.color_by),
    }


@router.post("/correlation")
def get_correlation(payload: CorrelationRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return {
        "dataset_id": payload.dataset_id,
        **compute_correlation_matrix(df, payload.columns, payload.method),
    }


@router.post("/multivariate")
def get_multivariate(payload: MultivariateRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return {
        "dataset_id": payload.dataset_id,
        **compute_multivariate_analysis(
            df,
            columns=payload.columns,
            analysis_type=payload.analysis_type,
            group_by=payload.group_by,
            n_components=payload.n_components,
        ),
    }
