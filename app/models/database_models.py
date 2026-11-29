"""SQLAlchemy ORM models for datasets, cleaning, hypotheses, ML, reports, and AI chat."""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def gen_uuid() -> str:
    return str(uuid.uuid4())


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    name = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_format = Column(String(32), nullable=False)
    file_size_bytes = Column(Integer, nullable=False, default=0)
    session_id = Column(String(64), nullable=False, default="default", index=True)
    original_path = Column(String(512), nullable=False)
    active_version_id = Column(String(36), nullable=True)
    row_count = Column(Integer, nullable=False, default=0)
    column_count = Column(Integer, nullable=False, default=0)
    missing_count = Column(Integer, nullable=False, default=0)
    duplicate_count = Column(Integer, nullable=False, default=0)
    memory_usage_bytes = Column(Integer, nullable=False, default=0)
    schema_metadata = Column(JSON, nullable=False, default=dict)
    parse_options = Column(JSON, nullable=False, default=dict)
    ai_summary = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    versions = relationship("DatasetVersion", back_populates="dataset", cascade="all, delete-orphan")
    cleaning_operations = relationship("CleaningOperation", back_populates="dataset", cascade="all, delete-orphan")
    hypotheses = relationship("SavedHypothesis", back_populates="dataset", cascade="all, delete-orphan")
    hypothesis_tests = relationship("HypothesisTestResult", back_populates="dataset", cascade="all, delete-orphan")
    ml_models = relationship("MLModelRecord", back_populates="dataset", cascade="all, delete-orphan")
    ai_conversations = relationship("AIConversation", back_populates="dataset", cascade="all, delete-orphan")
    reports = relationship("GeneratedReport", back_populates="dataset", cascade="all, delete-orphan")


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version_number = Column(Integer, nullable=False, default=1)
    label = Column(String(255), nullable=False, default="Original")
    file_path = Column(String(512), nullable=False)
    row_count = Column(Integer, nullable=False, default=0)
    column_count = Column(Integer, nullable=False, default=0)
    missing_count = Column(Integer, nullable=False, default=0)
    duplicate_count = Column(Integer, nullable=False, default=0)
    memory_usage_bytes = Column(Integer, nullable=False, default=0)
    schema_metadata = Column(JSON, nullable=False, default=dict)
    is_original = Column(Boolean, nullable=False, default=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="versions")


class CleaningOperation(Base):
    __tablename__ = "cleaning_operations"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version_id = Column(String(36), nullable=True)
    parent_version_id = Column(String(36), nullable=True)
    operation_type = Column(String(100), nullable=False)
    columns_affected = Column(JSON, nullable=False, default=list)
    previous_config = Column(JSON, nullable=False, default=dict)
    new_config = Column(JSON, nullable=False, default=dict)
    rows_before = Column(Integer, nullable=False, default=0)
    rows_after = Column(Integer, nullable=False, default=0)
    cols_before = Column(Integer, nullable=False, default=0)
    cols_after = Column(Integer, nullable=False, default=0)
    summary = Column(Text, nullable=False, default="")
    is_undone = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="cleaning_operations")


class SavedHypothesis(Base):
    __tablename__ = "saved_hypotheses"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    research_question = Column(Text, nullable=False)
    independent_variable = Column(String(255), nullable=True)
    dependent_variable = Column(String(255), nullable=True)
    null_hypothesis = Column(Text, nullable=False)
    alternative_hypothesis = Column(Text, nullable=False)
    suggested_test = Column(String(150), nullable=False)
    test_rationale = Column(Text, nullable=False, default="")
    required_assumptions = Column(JSON, nullable=False, default=list)
    relevant_columns = Column(JSON, nullable=False, default=list)
    expected_relationship = Column(Text, nullable=True)
    limitations = Column(Text, nullable=True)
    relevance_score = Column(Float, nullable=False, default=0.8)
    status = Column(String(50), nullable=False, default="proposed")  # proposed, accepted, rejected, tested
    source = Column(String(50), nullable=False, default="ai")  # ai, manual
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="hypotheses")
    test_results = relationship("HypothesisTestResult", back_populates="hypothesis")


class HypothesisTestResult(Base):
    __tablename__ = "hypothesis_test_results"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    hypothesis_id = Column(String(36), ForeignKey("saved_hypotheses.id", ondelete="SET NULL"), nullable=True, index=True)
    test_name = Column(String(150), nullable=False)
    variables = Column(JSON, nullable=False, default=dict)
    null_hypothesis = Column(Text, nullable=False)
    alternative_hypothesis = Column(Text, nullable=False)
    significance_level = Column(Float, nullable=False, default=0.05)
    test_statistic = Column(Float, nullable=True)
    p_value = Column(Float, nullable=True)
    confidence_interval = Column(JSON, nullable=True)
    effect_size = Column(JSON, nullable=True)
    assumption_checks = Column(JSON, nullable=False, default=list)
    decision = Column(String(100), nullable=False)
    statistical_conclusion = Column(Text, nullable=False)
    ai_interpretation = Column(Text, nullable=True)
    details = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="hypothesis_tests")
    hypothesis = relationship("SavedHypothesis", back_populates="test_results")


class MLModelRecord(Base):
    __tablename__ = "ml_models"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    algorithm = Column(String(100), nullable=False)
    display_name = Column(String(150), nullable=False)
    problem_type = Column(String(50), nullable=False)  # classification, regression, clustering, dimensionality_reduction
    target_column = Column(String(255), nullable=True)
    feature_columns = Column(JSON, nullable=False, default=list)
    hyperparameters = Column(JSON, nullable=False, default=dict)
    split_config = Column(JSON, nullable=False, default=dict)
    training_duration_sec = Column(Float, nullable=False, default=0.0)
    status = Column(String(50), nullable=False, default="completed")
    model_path = Column(String(512), nullable=True)
    warnings = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="ml_models")
    evaluation = relationship("ModelEvaluationRecord", back_populates="ml_model", uselist=False, cascade="all, delete-orphan")


class ModelEvaluationRecord(Base):
    __tablename__ = "model_evaluations"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    model_id = Column(String(36), ForeignKey("ml_models.id", ondelete="CASCADE"), nullable=False, unique=True)
    metrics = Column(JSON, nullable=False, default=dict)
    train_metrics = Column(JSON, nullable=False, default=dict)
    cv_metrics = Column(JSON, nullable=True)
    confusion_matrix = Column(JSON, nullable=True)
    roc_curve = Column(JSON, nullable=True)
    classification_report = Column(JSON, nullable=True)
    residual_data = Column(JSON, nullable=True)
    feature_importance = Column(JSON, nullable=False, default=list)
    ai_interpretation = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    ml_model = relationship("MLModelRecord", back_populates="evaluation")


class AIConversation(Base):
    __tablename__ = "ai_conversations"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=True, index=True)
    session_id = Column(String(64), nullable=False, default="default", index=True)
    role = Column(String(20), nullable=False)  # user, assistant
    message = Column(Text, nullable=False)
    context_snapshot = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="ai_conversations")


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    dataset_id = Column(String(36), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    report_format = Column(String(20), nullable=False)  # pdf, xlsx, csv, json, html
    sections = Column(JSON, nullable=False, default=list)
    file_path = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    dataset = relationship("Dataset", back_populates="reports")
