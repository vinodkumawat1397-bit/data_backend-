"""AI Hypothesis Generation and Hypothesis Testing workflow orchestration service."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException
from scipy import stats
from sqlalchemy.orm import Session

from app.models.database_models import HypothesisTestResult, SavedHypothesis
from app.services.eda_service import compute_correlation_matrix, compute_descriptive_statistics
from app.services.file_service import load_active_dataframe
from app.services.gemini_service import generate_hypotheses_with_gemini, interpret_hypothesis_test
from app.services.statistics_service import (
    run_chi_square_test,
    run_correlation_test,
    run_group_comparison_test,
)
from app.utils.helpers import classify_column_kind, to_python_scalar


def build_dataset_ai_context(df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
    """Assemble compact, privacy-conscious statistical context for Gemini (no raw row dump)."""
    desc = compute_descriptive_statistics(df)
    corr = compute_correlation_matrix(df, method="pearson")
    cols_summary = []
    for col in df.columns:
        cols_summary.append({
            "name": str(col),
            "kind": classify_column_kind(df[col]),
            "dtype": str(df[col].dtype),
            "unique_count": int(df[col].nunique(dropna=True)),
            "missing_count": int(df[col].isna().sum()),
        })
    return {
        "dataset_name": dataset_name,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": cols_summary,
        "numerical_stats": desc["numerical"][:15],
        "categorical_stats": [
            {k: v for k, v in item.items() if k != "frequency_distribution"}
            for item in desc["categorical"][:15]
        ],
        "top_correlations": corr["top_pairs"][:12],
    }


def generate_and_store_hypotheses(
    db: Session,
    dataset_id: str,
    research_question: Optional[str],
    auto_generate: bool,
    max_hypotheses: int,
) -> List[SavedHypothesis]:
    dataset, df = load_active_dataframe(db, dataset_id)
    context = build_dataset_ai_context(df, dataset.name)
    effective_q = None if auto_generate else research_question
    items = generate_hypotheses_with_gemini(context, effective_q, max_hypotheses=max_hypotheses)

    saved: List[SavedHypothesis] = []
    valid_cols = set(df.columns)
    for item in items:
        rel_cols = [c for c in item.get("relevant_columns", []) if c in valid_cols]
        indep = item.get("independent_variable")
        dep = item.get("dependent_variable")
        hyp = SavedHypothesis(
            dataset_id=dataset_id,
            title=str(item.get("title", "Untitled Hypothesis"))[:250],
            research_question=str(item.get("research_question", "")),
            independent_variable=indep if indep in valid_cols else (rel_cols[0] if rel_cols else None),
            dependent_variable=dep if dep in valid_cols else (rel_cols[1] if len(rel_cols) > 1 else None),
            null_hypothesis=str(item.get("null_hypothesis", "H0: No effect or relationship exists.")),
            alternative_hypothesis=str(item.get("alternative_hypothesis", "H1: A statistically significant effect or relationship exists.")),
            suggested_test=str(item.get("suggested_test", "pearson")),
            test_rationale=str(item.get("test_rationale", "")),
            required_assumptions=[str(a) for a in item.get("required_assumptions", [])],
            relevant_columns=rel_cols,
            expected_relationship=item.get("expected_relationship"),
            limitations=item.get("limitations"),
            relevance_score=float(item.get("relevance_score", 0.8)),
            status="proposed",
            source="ai",
        )
        db.add(hyp)
        saved.append(hyp)

    db.commit()
    for h in saved:
        db.refresh(h)
    return saved


def recommend_statistical_test(
    df: pd.DataFrame,
    indep_col: Optional[str],
    dep_col: Optional[str],
    paired: bool = False,
) -> Dict[str, Any]:
    """Deterministically recommend the most appropriate test based on variable types, groups, normality, and variance."""
    if not indep_col or not dep_col or indep_col not in df.columns or dep_col not in df.columns:
        raise HTTPException(status_code=400, detail="Both independent and dependent variables must be valid dataset columns.")

    x_kind = classify_column_kind(df[indep_col])
    y_kind = classify_column_kind(df[dep_col])
    rationale: List[str] = []
    alternatives: List[str] = []

    if paired:
        if x_kind == "numerical" and y_kind == "numerical":
            diff = (pd.to_numeric(df[indep_col], errors="coerce") - pd.to_numeric(df[dep_col], errors="coerce")).dropna()
            if len(diff) >= 3:
                _, norm_p = stats.shapiro(diff[:5000])
                if norm_p >= 0.05 or len(diff) >= 30:
                    recommended = "paired_t"
                    rationale.append(f"Paired numerical columns with n={len(diff)} and Shapiro-Wilk p={norm_p:.4f}.")
                    alternatives = ["wilcoxon"]
                else:
                    recommended = "wilcoxon"
                    rationale.append(f"Paired differences deviate from normality (Shapiro p={norm_p:.4f}); non-parametric Wilcoxon recommended.")
                    alternatives = ["paired_t"]
            else:
                recommended = "wilcoxon"
                rationale.append("Small paired sample; non-parametric test preferred.")
        else:
            raise HTTPException(status_code=400, detail="Paired comparison requires two numerical measurement columns.")
    elif x_kind == "numerical" and y_kind == "numerical":
        sub = pd.DataFrame({
            "x": pd.to_numeric(df[indep_col], errors="coerce"),
            "y": pd.to_numeric(df[dep_col], errors="coerce"),
        }).dropna()
        if len(sub) < 3:
            raise HTTPException(status_code=400, detail="Insufficient non-missing pairs.")
        _, px = stats.shapiro(sub["x"][:5000])
        _, py = stats.shapiro(sub["y"][:5000])
        if px >= 0.05 and py >= 0.05:
            recommended = "pearson"
            rationale.append(f"Both '{indep_col}' and '{dep_col}' are numerical and pass normality checks (p={px:.3f}, {py:.3f}).")
            alternatives = ["spearman"]
        else:
            recommended = "spearman"
            rationale.append(f"Both variables are numerical, but at least one departs from normality (Shapiro p={min(px, py):.4f}); Spearman rank correlation is more robust.")
            alternatives = ["pearson"]
    elif x_kind == "categorical" and y_kind == "numerical":
        sub = pd.DataFrame({
            "grp": df[indep_col].dropna().astype(str),
            "val": pd.to_numeric(df[dep_col], errors="coerce"),
        }).dropna()
        groups = [g["val"].to_numpy(dtype=float) for _, g in sub.groupby("grp") if len(g) >= 2]
        if len(groups) < 2:
            raise HTTPException(status_code=400, detail=f"Grouping column '{indep_col}' must have at least 2 groups with >= 2 rows.")
        normal_ok = all(stats.shapiro(g[:5000])[1] >= 0.05 for g in groups if len(g) >= 3)
        _, lev_p = stats.levene(*groups, center="median")
        if len(groups) == 2:
            if normal_ok or all(len(g) >= 30 for g in groups):
                recommended = "independent_t"
                rationale.append(f"2 independent groups comparing numerical '{dep_col}' (Levene variance p={lev_p:.4f}).")
                alternatives = ["mann_whitney"]
            else:
                recommended = "mann_whitney"
                rationale.append("2 independent groups with small/non-normal samples; Mann-Whitney U recommended.")
                alternatives = ["independent_t"]
        else:
            if not normal_ok and any(len(g) < 30 for g in groups):
                recommended = "kruskal"
                rationale.append(f"{len(groups)} groups with non-normal small samples; Kruskal-Wallis recommended.")
                alternatives = ["welch_anova", "oneway_anova"]
            elif lev_p < 0.05:
                recommended = "welch_anova"
                rationale.append(f"{len(groups)} groups with unequal variances (Levene p={lev_p:.4f}); Welch's ANOVA recommended.")
                alternatives = ["kruskal", "oneway_anova"]
            else:
                recommended = "oneway_anova"
                rationale.append(f"{len(groups)} groups satisfy variance homogeneity (Levene p={lev_p:.4f}); One-Way ANOVA recommended.")
                alternatives = ["welch_anova", "kruskal"]
    elif x_kind == "categorical" and y_kind == "categorical":
        recommended = "chi_square"
        rationale.append("Both variables are categorical; Chi-square test of independence evaluates association.")
        alternatives = []
    else:
        # Numerical X vs Categorical Y -> group by Y
        recommended = "oneway_anova" if df[dep_col].nunique() > 2 else "independent_t"
        rationale.append(f"Detected numerical '{indep_col}' across categorical '{dep_col}'; evaluate '{indep_col}' grouped by '{dep_col}'.")
        alternatives = ["kruskal", "mann_whitney"]

    return {
        "recommended_test": recommended,
        "alternatives": alternatives,
        "independent_variable": indep_col,
        "dependent_variable": dep_col,
        "x_kind": x_kind,
        "y_kind": y_kind,
        "rationale": rationale,
    }


def validate_test_assumptions(
    df: pd.DataFrame,
    test_name: str,
    indep_col: Optional[str],
    dep_col: Optional[str],
    alpha: float = 0.05,
) -> List[Dict[str, Any]]:
    """Run quantitative assumption checks prior to executing a statistical test."""
    checks: List[Dict[str, Any]] = []
    if not indep_col or not dep_col or indep_col not in df.columns or dep_col not in df.columns:
        return [{"assumption": "Column selection", "passed": False, "detail": "Select valid independent and dependent columns."}]

    x_kind = classify_column_kind(df[indep_col])
    y_kind = classify_column_kind(df[dep_col])

    if test_name in {"pearson", "spearman"}:
        sub = pd.DataFrame({
            "x": pd.to_numeric(df[indep_col], errors="coerce"),
            "y": pd.to_numeric(df[dep_col], errors="coerce"),
        }).dropna()
        checks.append({
            "assumption": "Minimum sample size (n >= 10)",
            "passed": len(sub) >= 10,
            "detail": f"Complete paired observations: n = {len(sub)}.",
        })
        if test_name == "pearson" and len(sub) >= 3:
            _, px = stats.shapiro(sub["x"][:5000])
            _, py = stats.shapiro(sub["y"][:5000])
            checks.append({
                "assumption": "Approximate normality (Shapiro-Wilk)",
                "passed": bool(px >= alpha and py >= alpha),
                "detail": f"{indep_col} p={px:.4f}, {dep_col} p={py:.4f}",
            })
    elif test_name in {"independent_t", "mann_whitney", "oneway_anova", "welch_anova", "kruskal"}:
        grp_col = indep_col if x_kind == "categorical" else dep_col
        val_col = dep_col if x_kind == "categorical" else indep_col
        sub = pd.DataFrame({
            "grp": df[grp_col].dropna().astype(str),
            "val": pd.to_numeric(df[val_col], errors="coerce"),
        }).dropna()
        groups = [(name, g["val"].to_numpy(dtype=float)) for name, g in sub.groupby("grp") if len(g) >= 2]
        checks.append({
            "assumption": "At least 2 groups with n >= 2",
            "passed": len(groups) >= 2,
            "detail": f"Detected {len(groups)} groups across '{grp_col}'.",
        })
        if len(groups) >= 2 and test_name in {"independent_t", "oneway_anova", "welch_anova"}:
            norm_results = [
                f"{name}: p={stats.shapiro(arr[:5000])[1]:.3f}"
                for name, arr in groups[:6] if len(arr) >= 3
            ]
            all_norm = all(stats.shapiro(arr[:5000])[1] >= alpha for _, arr in groups if len(arr) >= 3)
            checks.append({
                "assumption": "Within-group normality (Shapiro-Wilk)",
                "passed": all_norm,
                "detail": "; ".join(norm_results) or "Too few rows per group for Shapiro-Wilk.",
            })
            _, lev_p = stats.levene(*[arr for _, arr in groups], center="median")
            checks.append({
                "assumption": "Homogeneity of variances (Levene's test)",
                "passed": bool(lev_p >= alpha) or test_name == "welch_anova",
                "detail": f"Levene p = {lev_p:.4f}" + (" (Welch's test relaxes equal-variance requirement)" if test_name == "welch_anova" else ""),
            })
    elif test_name == "chi_square":
        sub = df[[indep_col, dep_col]].dropna()
        ct = pd.crosstab(sub[indep_col].astype(str), sub[dep_col].astype(str))
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            _, _, _, expected = stats.chi2_contingency(ct)
            pct_ok = float((expected >= 5).mean() * 100)
            checks.append({
                "assumption": "Expected cell frequencies >= 5 (>=80% of cells)",
                "passed": pct_ok >= 80.0,
                "detail": f"{pct_ok:.1f}% of contingency cells have expected count >= 5.",
            })
    elif test_name in {"paired_t", "wilcoxon"}:
        diff = (pd.to_numeric(df[indep_col], errors="coerce") - pd.to_numeric(df[dep_col], errors="coerce")).dropna()
        checks.append({
            "assumption": "Paired sample size >= 10",
            "passed": len(diff) >= 10,
            "detail": f"Valid pairs: n = {len(diff)}.",
        })
        if test_name == "paired_t" and len(diff) >= 3:
            _, dp = stats.shapiro(diff[:5000])
            checks.append({
                "assumption": "Normality of paired differences",
                "passed": bool(dp >= alpha),
                "detail": f"Shapiro-Wilk on differences p = {dp:.4f}",
            })
    return checks


def execute_hypothesis_test(
    db: Session,
    dataset_id: str,
    hypothesis_id: Optional[str],
    test_name: str,
    indep_col: Optional[str],
    dep_col: Optional[str],
    null_hypothesis: Optional[str],
    alternative_hypothesis: Optional[str],
    alpha: float = 0.05,
    include_ai_interpretation: bool = True,
) -> HypothesisTestResult:
    """Validate assumptions, compute exact statistical test via SciPy/Statsmodels, persist result, and ask Gemini to explain."""
    _, df = load_active_dataframe(db, dataset_id)
    hypothesis = None
    if hypothesis_id:
        hypothesis = db.query(SavedHypothesis).filter(
            SavedHypothesis.id == hypothesis_id,
            SavedHypothesis.dataset_id == dataset_id,
        ).first()
        if hypothesis:
            indep_col = indep_col or hypothesis.independent_variable
            dep_col = dep_col or hypothesis.dependent_variable
            null_hypothesis = null_hypothesis or hypothesis.null_hypothesis
            alternative_hypothesis = alternative_hypothesis or hypothesis.alternative_hypothesis

    if not indep_col or not dep_col:
        raise HTTPException(status_code=400, detail="Independent and dependent variables must be specified.")

    assumptions = validate_test_assumptions(df, test_name, indep_col, dep_col, alpha)

    x_kind = classify_column_kind(df[indep_col])
    if test_name in {"pearson", "spearman"}:
        computed = run_correlation_test(df, indep_col, dep_col, method=test_name, alpha=alpha)
    elif test_name == "chi_square":
        computed = run_chi_square_test(df, indep_col, dep_col, alpha=alpha)
    elif test_name in {"paired_t", "wilcoxon"}:
        computed = run_group_comparison_test(df, value_col=indep_col, second_value_column=dep_col, test_type=test_name, alpha=alpha)
    elif test_name in {"independent_t", "mann_whitney", "oneway_anova", "welch_anova", "kruskal"}:
        grp_col = indep_col if x_kind == "categorical" else dep_col
        val_col = dep_col if x_kind == "categorical" else indep_col
        computed = run_group_comparison_test(df, value_col=val_col, group_col=grp_col, test_type=test_name, alpha=alpha)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported hypothesis test '{test_name}'.")

    h0_text = null_hypothesis or computed["null_hypothesis"]
    h1_text = alternative_hypothesis or computed["alternative_hypothesis"]

    ai_explanation = None
    if include_ai_interpretation:
        try:
            ai_explanation = interpret_hypothesis_test({
                **computed,
                "null_hypothesis": h0_text,
                "alternative_hypothesis": h1_text,
                "assumption_checks": assumptions,
            })
        except HTTPException as exc:
            ai_explanation = f"AI explanation unavailable: {exc.detail}"

    record = HypothesisTestResult(
        dataset_id=dataset_id,
        hypothesis_id=hypothesis.id if hypothesis else None,
        test_name=computed["test_name"],
        variables={"independent": indep_col, "dependent": dep_col},
        null_hypothesis=h0_text,
        alternative_hypothesis=h1_text,
        significance_level=alpha,
        test_statistic=computed.get("test_statistic"),
        p_value=computed.get("p_value"),
        confidence_interval=computed.get("confidence_interval"),
        effect_size=computed.get("effect_size"),
        assumption_checks=assumptions,
        decision=computed["decision"],
        statistical_conclusion=computed["interpretation"],
        ai_interpretation=ai_explanation,
        details=computed.get("details") or {"group_summaries": computed.get("group_summaries"), "multiple_comparisons": computed.get("multiple_comparisons")},
    )
    db.add(record)
    if hypothesis:
        hypothesis.status = "tested"
    db.commit()
    db.refresh(record)
    return record
