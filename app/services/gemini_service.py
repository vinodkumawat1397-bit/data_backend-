"""Google Gemini API integration service (strictly interprets computed outputs, never exposes keys)."""

import json
import re
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status

from app.config import get_settings


def _require_gemini_client():
    """Initialize Google GenAI client using backend .env configuration without logging secrets."""
    settings = get_settings()
    if not settings.gemini_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Gemini API key is missing or still set to the placeholder value. "
                "Set GEMINI_API_KEY in backend/.env and restart the backend server."
            ),
        )
    try:
        from google import genai
        client = genai.Client(api_key=settings.GEMINI_API_KEY.strip())
        return client, settings.GEMINI_MODEL
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to initialize Google Gemini client: {type(exc).__name__}",
        ) from exc


def generate_text(prompt: str, system_instruction: str) -> str:
    """Call Gemini safely with error handling that never leaks API keys."""
    client, model_name = _require_gemini_client()
    try:
        from google.genai import types
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise HTTPException(status_code=502, detail="Gemini returned an empty response.")
        return text.strip()
    except HTTPException:
        raise
    except Exception as exc:
        err_msg = str(exc)
        # Redact anything resembling an API key if present in upstream error string
        err_msg = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED_KEY]", err_msg)
        if "API_KEY_INVALID" in err_msg or "401" in err_msg or "403" in err_msg:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Gemini API key was rejected as invalid or unauthorized. Verify GEMINI_API_KEY in backend/.env.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini API request failed: {err_msg[:300]}",
        ) from exc


def interpret_dataset_insights(dataset_summary: Dict[str, Any]) -> str:
    """Generate research-grade dataset overview and EDA interpretation from computed summary."""
    system = (
        "You are a senior research data scientist. Interpret ONLY the actual computed statistics provided. "
        "Never invent numbers, never claim causation from correlation, distinguish exploratory findings from confirmatory conclusions, "
        "and clearly note data quality limitations."
    )
    prompt = (
        "Analyze the following computed dataset summary and automated EDA metrics. "
        "Provide: (1) Domain & structural overview, (2) Key distribution & correlation patterns, "
        "(3) Data quality concerns, and (4) Recommended next statistical or ML steps.\n\n"
        f"COMPUTED SUMMARY:\n{json.dumps(dataset_summary, indent=2)[:12000]}"
    )
    return generate_text(prompt, system)


def interpret_chart(chart_title: str, chart_type: str, summary_stats: Dict[str, Any]) -> str:
    """Explain an already-computed chart and its numerical summary."""
    system = (
        "You are a statistical visualization expert. Explain ONLY the provided chart metadata and computed statistics. "
        "Do not fabricate data points or imply causation."
    )
    prompt = (
        f"Chart Title: {chart_title}\nChart Type: {chart_type}\n"
        f"Computed Statistics:\n{json.dumps(summary_stats, indent=2)[:8000]}\n\n"
        "Explain the visible distribution/relationship, notable anomalies, and statistical caveats."
    )
    return generate_text(prompt, system)


def generate_hypotheses_with_gemini(
    dataset_context: Dict[str, Any],
    research_question: Optional[str],
    max_hypotheses: int = 5,
) -> List[Dict[str, Any]]:
    """Generate structured, testable hypotheses strictly referencing existing dataset columns."""
    system = (
        "You are a quantitative research methodologist. Generate testable scientific hypotheses strictly using the column names "
        "and computed summary provided. Never claim any hypothesis is already proven. Return ONLY a valid JSON array."
    )
    focus = (
        f"User research objective: {research_question}"
        if research_question
        else "Automatically propose the highest-value, statistically testable hypotheses across the dataset variables."
    )
    prompt = (
        f"{focus}\nGenerate up to {max_hypotheses} candidate hypotheses ranked by relevance and testability.\n"
        "Each JSON item MUST have exactly these keys:\n"
        "title, research_question, independent_variable, dependent_variable, null_hypothesis, "
        "alternative_hypothesis, suggested_test, test_rationale, required_assumptions (array of strings), "
        "relevant_columns (array of exact column names), expected_relationship, limitations, relevance_score (float 0-1).\n\n"
        "Allowed suggested_test values: independent_t, paired_t, oneway_anova, welch_anova, mann_whitney, wilcoxon, kruskal, pearson, spearman, chi_square.\n\n"
        f"DATASET CONTEXT:\n{json.dumps(dataset_context, indent=2)[:12000]}"
    )
    raw = generate_text(prompt, system)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "hypotheses" in parsed:
            parsed = parsed["hypotheses"]
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array of hypotheses.")
        return parsed[:max_hypotheses]
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini response could not be parsed as structured hypotheses: {exc}",
        ) from exc


def interpret_hypothesis_test(test_result: Dict[str, Any]) -> str:
    """Explain computed SciPy/Statsmodels hypothesis test outputs in clear scientific language."""
    system = (
        "You are an applied statistician. Explain the computed hypothesis test result below. "
        "Do NOT alter the test statistic, p-value, or statistical decision. "
        "Never interpret a non-significant result as proof that H0 is true. "
        "Address effect size, assumptions, and limitations."
    )
    prompt = (
        "Interpret this statistical test result clearly for researchers and students:\n\n"
        f"{json.dumps(test_result, indent=2)[:9000]}"
    )
    return generate_text(prompt, system)


def interpret_ml_model(model_summary: Dict[str, Any]) -> str:
    """Explain computed ML model evaluation metrics, feature importance, overfitting, and improvements."""
    system = (
        "You are a machine learning scientist. Interpret ONLY the actual computed evaluation metrics, "
        "train vs test comparison, cross-validation scores, and feature importances provided. "
        "Never invent metrics."
    )
    prompt = (
        "Provide a clear evaluation of this trained machine learning model:\n"
        "- Which metrics stand out and what they mean for this task\n"
        "- Potential overfitting/underfitting (compare train vs test/CV)\n"
        "- Key predictive features\n"
        "- Limitations and concrete next improvements\n\n"
        f"MODEL EVALUATION:\n{json.dumps(model_summary, indent=2)[:11000]}"
    )
    return generate_text(prompt, system)


def chat_with_data_scientist(
    user_message: str,
    dataset_context: Optional[Dict[str, Any]],
    history: List[Dict[str, str]],
) -> str:
    """Dataset-aware AI Data Scientist conversational assistant (never executes Python/SQL)."""
    system = (
        "You are 'AI Data Scientist', an expert assistant embedded in an interactive EDA, Statistics, and ML platform. "
        "You receive only computed summaries and analysis results—never execute arbitrary Python or SQL. "
        "Ground every answer in the provided dataset summary and completed analyses. "
        "Be accurate about p-values, causation vs correlation, and sample limitations. Format responses in clean Markdown."
    )
    history_text = "\n".join([f"{m['role'].upper()}: {m['message']}" for m in history[-8:]])
    context_str = json.dumps(dataset_context, indent=2)[:10000] if dataset_context else "No active dataset selected."
    prompt = (
        f"ACTIVE DATASET & ANALYSIS CONTEXT:\n{context_str}\n\n"
        f"RECENT CONVERSATION:\n{history_text}\n\n"
        f"USER QUESTION:\n{user_message}"
    )
    return generate_text(prompt, system)
