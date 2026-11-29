"""Pydantic schemas for data cleaning and versioning."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MissingValueAction(BaseModel):
    dataset_id: str
    columns: List[str]
    strategy: str  # mean, median, mode, constant, ffill, bfill, drop_rows, drop_columns
    constant_value: Optional[Any] = None
    confirm: bool = True


class DuplicateAction(BaseModel):
    dataset_id: str
    action: str = "remove"  # preview or remove
    keep: str = "first"  # first, last, none
    subset: Optional[List[str]] = None
    confirm: bool = True


class OutlierAction(BaseModel):
    dataset_id: str
    columns: List[str]
    method: str = "iqr"  # iqr, zscore
    threshold: float = 1.5  # 1.5 for IQR, 3.0 for Z-score
    treatment: str = "inspect"  # inspect, filter, cap, log_transform
    confirm: bool = True


class TransformAction(BaseModel):
    dataset_id: str
    operation: str  # minmax, standard, log, sqrt, onehot, label_encode, cast_type, datetime_extract, rename, drop_columns, derive_column
    columns: List[str] = Field(default_factory=list)
    params: Dict[str, Any] = Field(default_factory=dict)
    confirm: bool = True


class CleaningHistoryItem(BaseModel):
    id: str
    dataset_id: str
    version_id: Optional[str] = None
    operation_type: str
    columns_affected: List[str]
    previous_config: Dict[str, Any]
    new_config: Dict[str, Any]
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    summary: str
    is_undone: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class DatasetIdRequest(BaseModel):
    dataset_id: str
    confirm: bool = True
