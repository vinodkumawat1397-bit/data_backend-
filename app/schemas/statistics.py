"""Pydantic schemas for EDA and statistical tests."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EDADatasetRequest(BaseModel):
    dataset_id: str
    columns: Optional[List[str]] = None


class UnivariateRequest(BaseModel):
    dataset_id: str
    column: str
    chart_type: str = "auto"  # auto, histogram, kde, boxplot, violin, bar, pie
    bins: int = Field(default=30, ge=5, le=200)


class BivariateRequest(BaseModel):
    dataset_id: str
    x_column: str
    y_column: str
    chart_type: str = "auto"  # auto, scatter, line, grouped_bar, boxplot, crosstab
    color_by: Optional[str] = None


class CorrelationRequest(BaseModel):
    dataset_id: str
    columns: Optional[List[str]] = None
    method: str = "pearson"  # pearson, spearman, kendall


class MultivariateRequest(BaseModel):
    dataset_id: str
    columns: Optional[List[str]] = None
    analysis_type: str = "pca"  # pca, pairplot, parallel, grouped_summary
    group_by: Optional[str] = None
    n_components: int = Field(default=2, ge=2, le=5)


class NormalityTestRequest(BaseModel):
    dataset_id: str
    column: str
    test_type: str = "shapiro"  # shapiro, dagostino, ks
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class StatCorrelationRequest(BaseModel):
    dataset_id: str
    column_x: str
    column_y: str
    method: str = "pearson"  # pearson, spearman
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class GroupComparisonRequest(BaseModel):
    dataset_id: str
    value_column: str
    group_column: Optional[str] = None
    second_value_column: Optional[str] = None
    test_type: str = "independent_t"  # independent_t, paired_t, oneway_anova, welch_anova, mann_whitney, wilcoxon, kruskal
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    correction: str = "bonferroni"  # none, bonferroni, holm


class ChiSquareRequest(BaseModel):
    dataset_id: str
    column_a: str
    column_b: str
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class VarianceTestRequest(BaseModel):
    dataset_id: str
    value_column: str
    group_column: str
    test_type: str = "levene"  # levene, bartlett
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
