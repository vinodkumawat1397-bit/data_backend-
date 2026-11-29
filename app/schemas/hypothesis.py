"""Pydantic schemas for AI hypothesis generation and statistical hypothesis testing."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HypothesisGenerateRequest(BaseModel):
    dataset_id: str
    research_question: Optional[str] = None
    auto_generate: bool = False
    max_hypotheses: int = Field(default=5, ge=1, le=10)


class HypothesisCreate(BaseModel):
    dataset_id: str
    title: str
    research_question: str
    independent_variable: Optional[str] = None
    dependent_variable: Optional[str] = None
    null_hypothesis: str
    alternative_hypothesis: str
    suggested_test: str
    test_rationale: str = ""
    required_assumptions: List[str] = Field(default_factory=list)
    relevant_columns: List[str] = Field(default_factory=list)
    expected_relationship: Optional[str] = None
    limitations: Optional[str] = None
    relevance_score: float = 0.85
    status: str = "proposed"
    source: str = "ai"


class HypothesisUpdate(BaseModel):
    title: Optional[str] = None
    research_question: Optional[str] = None
    independent_variable: Optional[str] = None
    dependent_variable: Optional[str] = None
    null_hypothesis: Optional[str] = None
    alternative_hypothesis: Optional[str] = None
    suggested_test: Optional[str] = None
    test_rationale: Optional[str] = None
    required_assumptions: Optional[List[str]] = None
    relevant_columns: Optional[List[str]] = None
    expected_relationship: Optional[str] = None
    limitations: Optional[str] = None
    status: Optional[str] = None


class HypothesisOut(BaseModel):
    id: str
    dataset_id: str
    title: str
    research_question: str
    independent_variable: Optional[str]
    dependent_variable: Optional[str]
    null_hypothesis: str
    alternative_hypothesis: str
    suggested_test: str
    test_rationale: str
    required_assumptions: List[str]
    relevant_columns: List[str]
    expected_relationship: Optional[str]
    limitations: Optional[str]
    relevance_score: float
    status: str
    source: str
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class RecommendTestRequest(BaseModel):
    dataset_id: str
    hypothesis_id: Optional[str] = None
    independent_variable: Optional[str] = None
    dependent_variable: Optional[str] = None
    paired: bool = False


class ValidateAssumptionsRequest(BaseModel):
    dataset_id: str
    test_name: str
    independent_variable: Optional[str] = None
    dependent_variable: Optional[str] = None
    alpha: float = 0.05


class ExecuteHypothesisTestRequest(BaseModel):
    dataset_id: str
    hypothesis_id: Optional[str] = None
    test_name: str
    independent_variable: Optional[str] = None
    dependent_variable: Optional[str] = None
    null_hypothesis: Optional[str] = None
    alternative_hypothesis: Optional[str] = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    include_ai_interpretation: bool = True
