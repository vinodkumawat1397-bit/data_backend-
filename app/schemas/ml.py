"""Pydantic schemas for machine learning, evaluation, AI chat, and reports."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DetectProblemRequest(BaseModel):
    dataset_id: str
    target_column: Optional[str] = None


class RecommendModelsRequest(BaseModel):
    dataset_id: str
    problem_type: Optional[str] = None
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None


class TrainModelRequest(BaseModel):
    dataset_id: str
    algorithm: str
    problem_type: str  # classification, regression, clustering, dimensionality_reduction
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_state: int = 42
    stratify: bool = True
    cv_folds: int = Field(default=5, ge=2, le=10)
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)


class CompareModelsRequest(BaseModel):
    dataset_id: str
    problem_type: str
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None
    algorithms: Optional[List[str]] = None
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_state: int = 42
    stratify: bool = True
    cv_folds: int = Field(default=5, ge=2, le=10)


class TuneModelRequest(BaseModel):
    dataset_id: str
    algorithm: str
    problem_type: str
    target_column: str
    feature_columns: Optional[List[str]] = None
    search_type: str = "grid"  # grid or randomized
    n_iter: int = Field(default=10, ge=3, le=30)
    cv_folds: int = Field(default=3, ge=2, le=10)
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_state: int = 42


class AIChatRequest(BaseModel):
    dataset_id: Optional[str] = None
    session_id: str = "default"
    message: str


class AIInsightRequest(BaseModel):
    dataset_id: str
    eda_summary: Optional[Dict[str, Any]] = None


class AIChartInterpretRequest(BaseModel):
    dataset_id: str
    chart_title: str
    chart_type: str
    summary_stats: Dict[str, Any]


class AIHypothesisInterpretRequest(BaseModel):
    result_id: str


class AIModelInterpretRequest(BaseModel):
    model_id: str


class ReportGenerateRequest(BaseModel):
    dataset_id: str
    title: Optional[str] = None
    report_format: str = "pdf"  # pdf, xlsx, csv, json, html
    sections: List[str] = Field(
        default_factory=lambda: [
            "cover",
            "executive_summary",
            "dataset_description",
            "data_quality",
            "cleaning_operations",
            "eda",
            "descriptive_statistics",
            "visualizations",
            "correlation_analysis",
            "hypotheses",
            "hypothesis_testing",
            "ml_methodology",
            "model_evaluation",
            "ai_interpretation",
            "conclusions",
            "limitations",
        ]
    )
