"""Multi-format research report generation service (PDF, Excel, CSV, JSON, HTML)."""

import html
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi import HTTPException
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from app.config import STORAGE_DIR
from app.models.database_models import (
    CleaningOperation,
    GeneratedReport,
    HypothesisTestResult,
    MLModelRecord,
    SavedHypothesis,
)
from app.services.eda_service import generate_automated_eda_report
from app.services.file_service import load_active_dataframe
from app.utils.helpers import to_python_scalar
from app.utils.validators import ensure_within_directory


def assemble_report_bundle(db: Session, dataset_id: str) -> Dict[str, Any]:
    """Gather all computed analyses for a dataset into one coherent structured bundle."""
    dataset, df = load_active_dataframe(db, dataset_id)
    eda = generate_automated_eda_report(df)
    cleaning_ops = (
        db.query(CleaningOperation)
        .filter(CleaningOperation.dataset_id == dataset_id, CleaningOperation.is_undone.is_(False))
        .order_by(CleaningOperation.created_at.asc())
        .all()
    )
    hypotheses = (
        db.query(SavedHypothesis)
        .filter(SavedHypothesis.dataset_id == dataset_id)
        .order_by(SavedHypothesis.relevance_score.desc())
        .all()
    )
    tests = (
        db.query(HypothesisTestResult)
        .filter(HypothesisTestResult.dataset_id == dataset_id)
        .order_by(HypothesisTestResult.created_at.desc())
        .all()
    )
    models = (
        db.query(MLModelRecord)
        .filter(MLModelRecord.dataset_id == dataset_id)
        .order_by(MLModelRecord.created_at.desc())
        .all()
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": dataset.id,
            "name": dataset.name,
            "original_filename": dataset.original_filename,
            "file_format": dataset.file_format,
            "row_count": dataset.row_count,
            "column_count": dataset.column_count,
            "missing_count": dataset.missing_count,
            "duplicate_count": dataset.duplicate_count,
            "memory_usage_bytes": dataset.memory_usage_bytes,
            "ai_summary": dataset.ai_summary,
        },
        "eda": eda,
        "cleaning_operations": [
            {
                "operation_type": o.operation_type,
                "columns_affected": o.columns_affected,
                "summary": o.summary,
                "rows_before": o.rows_before,
                "rows_after": o.rows_after,
                "created_at": o.created_at.isoformat() if o.created_at else None,
            }
            for o in cleaning_ops
        ],
        "hypotheses": [
            {
                "title": h.title,
                "research_question": h.research_question,
                "null_hypothesis": h.null_hypothesis,
                "alternative_hypothesis": h.alternative_hypothesis,
                "suggested_test": h.suggested_test,
                "status": h.status,
                "limitations": h.limitations,
            }
            for h in hypotheses
        ],
        "hypothesis_tests": [
            {
                "test_name": t.test_name,
                "variables": t.variables,
                "test_statistic": t.test_statistic,
                "p_value": t.p_value,
                "significance_level": t.significance_level,
                "effect_size": t.effect_size,
                "decision": t.decision,
                "statistical_conclusion": t.statistical_conclusion,
                "ai_interpretation": t.ai_interpretation,
            }
            for t in tests
        ],
        "ml_models": [
            {
                "algorithm": m.display_name,
                "problem_type": m.problem_type,
                "target_column": m.target_column,
                "training_duration_sec": m.training_duration_sec,
                "metrics": m.evaluation.metrics if m.evaluation else {},
                "cv_metrics": m.evaluation.cv_metrics if m.evaluation else None,
                "feature_importance": (m.evaluation.feature_importance or [])[:8] if m.evaluation else [],
                "ai_interpretation": m.evaluation.ai_interpretation if m.evaluation else None,
            }
            for m in models
        ],
    }


def _build_pdf_bytes(title: str, bundle: Dict[str, Any], sections: List[str]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=48, bottomMargin=48, leftMargin=48, rightMargin=48)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=colors.HexColor("#1e293b"), spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#3730a3"), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6)

    story = []
    ds = bundle["dataset"]
    eda = bundle["eda"]
    sec_set = set(sections)

    def add_table(data: List[List[Any]], col_widths=None):
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 10))

    if "cover" in sec_set:
        story.append(Spacer(1, 70))
        story.append(Paragraph(html.escape(title), h1))
        story.append(Spacer(1, 10))
        story.append(Paragraph(f"Dataset: <b>{html.escape(ds['name'])}</b> ({html.escape(ds['original_filename'])})", body))
        story.append(Paragraph(f"Generated: {bundle['generated_at']}", body))
        story.append(Paragraph("Intelligent Data Science & EDA Platform — Research Analysis Report", body))
        story.append(PageBreak())

    if "executive_summary" in sec_set:
        story.append(Paragraph("Executive Summary", h2))
        ov = eda["overview"]
        story.append(
            Paragraph(
                f"The analyzed dataset contains <b>{ov['total_rows']}</b> records across <b>{ov['total_columns']}</b> columns "
                f"({ov['numerical_columns']} numerical, {ov['categorical_columns']} categorical, {ov['datetime_columns']} datetime). "
                f"Total missing cells: <b>{ov['missing_values']}</b>; duplicate rows: <b>{ov['duplicate_records']}</b>.",
                body,
            )
        )
        if ds.get("ai_summary"):
            story.append(Paragraph(html.escape(ds["ai_summary"][:2500]).replace("\n", "<br/>"), body))

    if "dataset_description" in sec_set or "data_quality" in sec_set:
        story.append(Paragraph("Dataset Description & Data Quality", h2))
        if eda["quality_warnings"]:
            for w in eda["quality_warnings"]:
                story.append(Paragraph(f"• {html.escape(w)}", body))
        else:
            story.append(Paragraph("No critical data quality warnings detected on the active version.", body))

    if "cleaning_operations" in sec_set:
        story.append(Paragraph("Data Cleaning Operations", h2))
        ops = bundle["cleaning_operations"]
        if ops:
            rows = [["Operation", "Columns", "Rows Before -> After", "Summary"]]
            for o in ops[:25]:
                rows.append([o["operation_type"], ", ".join(o["columns_affected"][:4]), f"{o['rows_before']} -> {o['rows_after']}", o["summary"][:80]])
            add_table(rows)
        else:
            story.append(Paragraph("No cleaning transformations recorded on this dataset.", body))

    if "descriptive_statistics" in sec_set or "eda" in sec_set:
        story.append(Paragraph("Descriptive Statistics (Numerical Variables)", h2))
        num_stats = eda["descriptive_statistics"]["numerical"]
        if num_stats:
            rows = [["Column", "Count", "Mean", "Median", "Std", "Min", "Max", "Skew"]]
            for s in num_stats[:20]:
                rows.append([s["column"], s["count"], s["mean"], s["median"], s["std"], s["min"], s["max"], s["skewness"]])
            add_table(rows)

    if "correlation_analysis" in sec_set:
        story.append(Paragraph("Correlation Analysis", h2))
        pairs = eda["correlation"]["top_pairs"]
        if pairs:
            rows = [["Variable 1", "Variable 2", "Pearson r", "p-value", "Significant (0.05)"]]
            for p in pairs[:15]:
                rows.append([p["var1"], p["var2"], p["coefficient"], p["p_value"], str(p["significant_at_05"])])
            add_table(rows)
        story.append(Paragraph("Note: Correlation measures association and does not establish causation.", body))

    if "hypotheses" in sec_set:
        story.append(Paragraph("Generated & Saved Hypotheses", h2))
        hyps = bundle["hypotheses"]
        if hyps:
            for h in hyps[:12]:
                story.append(Paragraph(f"<b>{html.escape(h['title'])}</b> [{h['status']}] — Test: {html.escape(h['suggested_test'])}", body))
                story.append(Paragraph(f"H0: {html.escape(h['null_hypothesis'])}<br/>H1: {html.escape(h['alternative_hypothesis'])}", body))
        else:
            story.append(Paragraph("No hypotheses recorded.", body))

    if "hypothesis_testing" in sec_set:
        story.append(Paragraph("Statistical Hypothesis Testing Results", h2))
        tests = bundle["hypothesis_tests"]
        if tests:
            rows = [["Test", "Statistic", "p-value", "Alpha", "Decision", "Conclusion"]]
            for t in tests[:15]:
                rows.append([t["test_name"], t["test_statistic"], t["p_value"], t["significance_level"], t["decision"], t["statistical_conclusion"][:120]])
            add_table(rows)
        else:
            story.append(Paragraph("No hypothesis tests executed yet.", body))

    if "ml_methodology" in sec_set or "model_evaluation" in sec_set:
        story.append(Paragraph("Machine Learning Methodology & Model Evaluation", h2))
        models = bundle["ml_models"]
        if models:
            rows = [["Algorithm", "Problem Type", "Target", "Duration (s)", "Key Metrics"]]
            for m in models[:15]:
                rows.append([m["algorithm"], m["problem_type"], m["target_column"] or "Unsupervised", m["training_duration_sec"], json.dumps(m["metrics"])[:100]])
            add_table(rows)
        else:
            story.append(Paragraph("No machine learning models trained yet.", body))

    if "conclusions" in sec_set or "limitations" in sec_set:
        story.append(Paragraph("Conclusions & Methodological Limitations", h2))
        story.append(
            Paragraph(
                "All quantitative outputs were computed programmatically using Pandas, SciPy, Statsmodels, and Scikit-learn. "
                "Exploratory patterns should be confirmed with pre-registered hypothesis tests or out-of-sample validation. "
                "Observational associations do not imply causal mechanisms.",
                body,
            )
        )

    doc.build(story)
    buf.seek(0)
    return buf.read()


def _build_html_bytes(title: str, bundle: Dict[str, Any]) -> bytes:
    ds = bundle["dataset"]
    ov = bundle["eda"]["overview"]
    num_rows = "".join(
        f"<tr><td>{html.escape(str(s['column']))}</td><td>{s['count']}</td><td>{s['mean']}</td><td>{s['median']}</td><td>{s['std']}</td><td>{s['skewness']}</td></tr>"
        for s in bundle["eda"]["descriptive_statistics"]["numerical"]
    )
    test_rows = "".join(
        f"<tr><td>{html.escape(str(t['test_name']))}</td><td>{t['test_statistic']}</td><td>{t['p_value']}</td><td>{html.escape(str(t['decision']))}</td><td>{html.escape(str(t['statistical_conclusion']))}</td></tr>"
        for t in bundle["hypothesis_tests"]
    )
    ml_rows = "".join(
        f"<tr><td>{html.escape(str(m['algorithm']))}</td><td>{html.escape(str(m['problem_type']))}</td><td>{html.escape(str(m['target_column'] or '-'))}</td><td>{html.escape(json.dumps(m['metrics']))}</td></tr>"
        for m in bundle["ml_models"]
    )
    doc_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1080px; margin: 40px auto; padding: 0 24px; color: #0f172a; line-height: 1.6; }}
h1 {{ color: #1e1b4b; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }}
h2 {{ color: #312e81; margin-top: 32px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
.kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }}
table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 13px; }}
th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
th {{ background: #0f172a; color: #fff; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p><strong>Dataset:</strong> {html.escape(ds['name'])} | <strong>Generated:</strong> {bundle['generated_at']}</p>
<div class="kpi-grid">
  <div class="kpi"><strong>Rows</strong><br>{ov['total_rows']}</div>
  <div class="kpi"><strong>Columns</strong><br>{ov['total_columns']}</div>
  <div class="kpi"><strong>Missing Cells</strong><br>{ov['missing_values']}</div>
  <div class="kpi"><strong>Duplicates</strong><br>{ov['duplicate_records']}</div>
</div>
<h2>Descriptive Statistics (Numerical)</h2>
<table><thead><tr><th>Column</th><th>Count</th><th>Mean</th><th>Median</th><th>Std</th><th>Skewness</th></tr></thead><tbody>{num_rows or '<tr><td colspan="6">None</td></tr>'}</tbody></table>
<h2>Hypothesis Testing Results</h2>
<table><thead><tr><th>Test</th><th>Statistic</th><th>p-value</th><th>Decision</th><th>Conclusion</th></tr></thead><tbody>{test_rows or '<tr><td colspan="5">No hypothesis tests executed</td></tr>'}</tbody></table>
<h2>Machine Learning Models</h2>
<table><thead><tr><th>Algorithm</th><th>Problem</th><th>Target</th><th>Metrics</th></tr></thead><tbody>{ml_rows or '<tr><td colspan="4">No models trained</td></tr>'}</tbody></table>
</body></html>"""
    return doc_html.encode("utf-8")


def create_report(
    db: Session,
    dataset_id: str,
    title: str | None,
    report_format: str,
    sections: List[str],
) -> GeneratedReport:
    dataset, df = load_active_dataframe(db, dataset_id)
    report_title = title or f"Analysis Report — {dataset.name}"
    fmt = report_format.lower().strip(".")
    bundle = assemble_report_bundle(db, dataset_id)

    report_id = str(uuid.uuid4())
    rep_dir = STORAGE_DIR / "reports" / dataset_id
    rep_dir.mkdir(parents=True, exist_ok=True)
    file_path = ensure_within_directory(rep_dir / f"{report_id}.{fmt}", STORAGE_DIR)

    if fmt == "pdf":
        content = _build_pdf_bytes(report_title, bundle, sections)
        file_path.write_bytes(content)
    elif fmt == "html":
        content = _build_html_bytes(report_title, bundle)
        file_path.write_bytes(content)
    elif fmt == "json":
        content = json.dumps(to_python_scalar(bundle), indent=2).encode("utf-8")
        file_path.write_bytes(content)
    elif fmt == "csv":
        content = df.to_csv(index=False).encode("utf-8")
        file_path.write_bytes(content)
    elif fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Active_Dataset", index=False)
            num_df = pd.DataFrame(bundle["eda"]["descriptive_statistics"]["numerical"])
            if not num_df.empty:
                num_df.to_excel(writer, sheet_name="Descriptive_Stats", index=False)
            if bundle["hypothesis_tests"]:
                pd.DataFrame(bundle["hypothesis_tests"]).to_excel(writer, sheet_name="Hypothesis_Tests", index=False)
            if bundle["ml_models"]:
                pd.DataFrame(bundle["ml_models"]).to_excel(writer, sheet_name="ML_Models", index=False)
        file_path.write_bytes(buf.getvalue())
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported report format '{report_format}'.")

    rec = GeneratedReport(
        id=report_id,
        dataset_id=dataset_id,
        title=report_title,
        report_format=fmt,
        sections=sections,
        file_path=str(file_path),
        file_size_bytes=file_path.stat().st_size,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec
