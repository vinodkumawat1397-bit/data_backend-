"""Gemini AI interpretation and AI Data Scientist chatbot endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models.database_models import (
    AIConversation,
    HypothesisTestResult,
    MLModelRecord,
    SavedHypothesis,
)
from app.schemas.ml import (
    AIChartInterpretRequest,
    AIChatRequest,
    AIHypothesisInterpretRequest,
    AIInsightRequest,
    AIModelInterpretRequest,
)
from app.services.eda_service import generate_automated_eda_report
from app.services.file_service import load_active_dataframe
from app.services.gemini_service import (
    chat_with_data_scientist,
    generate_hypotheses_with_gemini,
    interpret_chart,
    interpret_dataset_insights,
    interpret_hypothesis_test,
    interpret_ml_model,
)
from app.services.hypothesis_service import build_dataset_ai_context

router = APIRouter(prefix="/api/ai", tags=["Gemini AI"])


@router.get("/status")
def get_ai_status():
    """Check whether Gemini API is configured in backend .env (never reveals keys)."""
    settings = get_settings()
    return {
        "configured": settings.gemini_configured,
        "model": settings.GEMINI_MODEL,
        "message": (
            f"Gemini ready using model '{settings.GEMINI_MODEL}'."
            if settings.gemini_configured
            else "GEMINI_API_KEY is missing or placeholder in backend/.env."
        ),
    }


@router.post("/dataset-insights")
def ai_dataset_insights(payload: AIInsightRequest, db: Session = Depends(get_db)):
    dataset, df = load_active_dataframe(db, payload.dataset_id)
    summary = payload.eda_summary or generate_automated_eda_report(df)
    compact = {
        "dataset_name": dataset.name,
        "overview": summary.get("overview"),
        "quality_warnings": summary.get("quality_warnings"),
        "potential_outliers": summary.get("potential_outliers"),
        "skewed_columns": summary.get("skewed_columns"),
        "top_correlations": (summary.get("correlation") or {}).get("top_pairs", [])[:10],
        "numerical_stats": (summary.get("descriptive_statistics") or {}).get("numerical", [])[:10],
    }
    insights = interpret_dataset_insights(compact)
    dataset.ai_summary = insights
    db.commit()
    return {"dataset_id": dataset.id, "insights": insights}


@router.post("/interpret-chart")
def ai_interpret_chart(payload: AIChartInterpretRequest, db: Session = Depends(get_db)):
    load_active_dataframe(db, payload.dataset_id)
    explanation = interpret_chart(payload.chart_title, payload.chart_type, payload.summary_stats)
    return {"explanation": explanation}


@router.post("/generate-hypotheses")
def ai_generate_hypotheses(
    dataset_id: str,
    research_question: str = "",
    max_hypotheses: int = 5,
    db: Session = Depends(get_db),
):
    dataset, df = load_active_dataframe(db, dataset_id)
    context = build_dataset_ai_context(df, dataset.name)
    items = generate_hypotheses_with_gemini(context, research_question or None, max_hypotheses=max_hypotheses)
    return {"hypotheses": items}


@router.post("/interpret-hypothesis-test")
def ai_interpret_hypothesis_test(payload: AIHypothesisInterpretRequest, db: Session = Depends(get_db)):
    record = db.query(HypothesisTestResult).filter(HypothesisTestResult.id == payload.result_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Hypothesis test result not found.")
    explanation = interpret_hypothesis_test({
        "test_name": record.test_name,
        "variables": record.variables,
        "null_hypothesis": record.null_hypothesis,
        "alternative_hypothesis": record.alternative_hypothesis,
        "significance_level": record.significance_level,
        "test_statistic": record.test_statistic,
        "p_value": record.p_value,
        "confidence_interval": record.confidence_interval,
        "effect_size": record.effect_size,
        "assumption_checks": record.assumption_checks,
        "decision": record.decision,
        "statistical_conclusion": record.statistical_conclusion,
    })
    record.ai_interpretation = explanation
    db.commit()
    return {"result_id": record.id, "ai_interpretation": explanation}


@router.post("/interpret-model")
def ai_interpret_model(payload: AIModelInterpretRequest, db: Session = Depends(get_db)):
    model_rec = db.query(MLModelRecord).filter(MLModelRecord.id == payload.model_id).first()
    if not model_rec or not model_rec.evaluation:
        raise HTTPException(status_code=404, detail="Evaluated ML model not found.")
    ev = model_rec.evaluation
    explanation = interpret_ml_model({
        "algorithm": model_rec.display_name,
        "problem_type": model_rec.problem_type,
        "target_column": model_rec.target_column,
        "feature_columns": model_rec.feature_columns,
        "hyperparameters": model_rec.hyperparameters,
        "test_metrics": ev.metrics,
        "train_metrics": ev.train_metrics,
        "cv_metrics": ev.cv_metrics,
        "feature_importance": ev.feature_importance[:15],
        "warnings": model_rec.warnings,
    })
    ev.ai_interpretation = explanation
    db.commit()
    return {"model_id": model_rec.id, "ai_interpretation": explanation}


@router.get("/chat/history")
def get_chat_history(
    dataset_id: str | None = Query(default=None),
    session_id: str = Query(default="default"),
    db: Session = Depends(get_db),
):
    q = db.query(AIConversation).filter(AIConversation.session_id == session_id)
    if dataset_id:
        q = q.filter(AIConversation.dataset_id == dataset_id)
    msgs = q.order_by(AIConversation.created_at.asc()).all()
    return {
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "message": m.message,
                "dataset_id": m.dataset_id,
                "created_at": m.created_at,
            }
            for m in msgs
        ]
    }


@router.delete("/chat/history")
def clear_chat_history(
    dataset_id: str | None = Query(default=None),
    session_id: str = Query(default="default"),
    db: Session = Depends(get_db),
):
    q = db.query(AIConversation).filter(AIConversation.session_id == session_id)
    if dataset_id:
        q = q.filter(AIConversation.dataset_id == dataset_id)
    q.delete()
    db.commit()
    return {"status": "cleared"}


@router.post("/chat")
def ai_chat(payload: AIChatRequest, db: Session = Depends(get_db)):
    dataset_context = None
    if payload.dataset_id:
        dataset, df = load_active_dataframe(db, payload.dataset_id)
        ctx = build_dataset_ai_context(df, dataset.name)
        tests = (
            db.query(HypothesisTestResult)
            .filter(HypothesisTestResult.dataset_id == dataset.id)
            .order_by(HypothesisTestResult.created_at.desc())
            .limit(5)
            .all()
        )
        models = (
            db.query(MLModelRecord)
            .filter(MLModelRecord.dataset_id == dataset.id)
            .order_by(MLModelRecord.created_at.desc())
            .limit(5)
            .all()
        )
        hyps = (
            db.query(SavedHypothesis)
            .filter(SavedHypothesis.dataset_id == dataset.id)
            .limit(5)
            .all()
        )
        ctx["completed_hypothesis_tests"] = [
            {
                "test": t.test_name,
                "variables": t.variables,
                "p_value": t.p_value,
                "decision": t.decision,
            }
            for t in tests
        ]
        ctx["trained_models"] = [
            {
                "model": m.display_name,
                "problem_type": m.problem_type,
                "target": m.target_column,
                "metrics": m.evaluation.metrics if m.evaluation else {},
            }
            for m in models
        ]
        ctx["saved_hypotheses"] = [h.title for h in hyps]
        dataset_context = ctx

    history_rows = (
        db.query(AIConversation)
        .filter(AIConversation.session_id == payload.session_id)
        .order_by(AIConversation.created_at.desc())
        .limit(8)
        .all()
    )
    history = [{"role": r.role, "message": r.message} for r in reversed(history_rows)]

    reply = chat_with_data_scientist(payload.message, dataset_context, history)

    user_row = AIConversation(
        dataset_id=payload.dataset_id,
        session_id=payload.session_id,
        role="user",
        message=payload.message,
    )
    assistant_row = AIConversation(
        dataset_id=payload.dataset_id,
        session_id=payload.session_id,
        role="assistant",
        message=reply,
    )
    db.add(user_row)
    db.add(assistant_row)
    db.commit()
    return {"reply": reply, "dataset_id": payload.dataset_id}
