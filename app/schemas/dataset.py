"""Pydantic schemas for datasets, upload, preview, and metadata."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ColumnMeta(BaseModel):
    name: str
    dtype: str
    kind: str
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: List[Any] = Field(default_factory=list)


class DatasetMetadata(BaseModel):
    row_count: int
    column_count: int
    missing_count: int
    duplicate_count: int
    memory_usage_bytes: int
    type_counts: Dict[str, int]
    columns: List[ColumnMeta]


class DatasetOut(BaseModel):
    id: str
    name: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    session_id: str
    active_version_id: Optional[str] = None
    row_count: int
    column_count: int
    missing_count: int
    duplicate_count: int
    memory_usage_bytes: int
    schema_metadata: Dict[str, Any]
    parse_options: Dict[str, Any] = Field(default_factory=dict)
    ai_summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DatasetPreviewResponse(BaseModel):
    dataset_id: str
    name: str
    total_rows: int
    filtered_rows: int
    total_columns: int
    page: int
    page_size: int
    columns: List[ColumnMeta]
    rows: List[Dict[str, Any]]
    head_rows: List[Dict[str, Any]]
    tail_rows: List[Dict[str, Any]]
    memory_usage_bytes: int
    duplicate_count: int
    missing_count: int


class SampleDatasetInfo(BaseModel):
    key: str
    name: str
    description: str
    rows: int
    columns: int
    recommended_workflows: List[str]


class SampleLoadRequest(BaseModel):
    sample_key: str
    session_id: str = "default"
