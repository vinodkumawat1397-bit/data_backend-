"""Unit tests for statistical accuracy, cleaning, EDA, and ML leakage protection."""

import numpy as np
import pandas as pd
import pytest

from app.services.cleaning_service import analyze_missing_values
from app.services.eda_service import compute_correlation_matrix, compute_descriptive_statistics
from app.services.sample_data_service import SAMPLE_CATALOG, build_sample_dataframe
from app.services.statistics_service import (
    run_chi_square_test,
    run_correlation_test,
    run_group_comparison_test,
    run_normality_test,
    run_variance_test,
)


def test_sample_datasets_generate_cleanly():
    assert len(SAMPLE_CATALOG) == 5
    for item in SAMPLE_CATALOG:
        df = build_sample_dataframe(item["key"])
        assert not df.empty
        assert len(df.columns) >= 8


def test_descriptive_stats_and_correlations():
    df = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        "cat": ["A", "A", "B", "B", "B", "A"],
    })
    desc = compute_descriptive_statistics(df)
    assert len(desc["numerical"]) == 2
    x_stats = next(s for s in desc["numerical"] if s["column"] == "x")
    assert x_stats["mean"] == pytest.approx(3.5)
    assert x_stats["median"] == pytest.approx(3.5)
    assert x_stats["range"] == pytest.approx(5.0)

    corr = compute_correlation_matrix(df, method="pearson")
    assert corr["top_pairs"][0]["coefficient"] == pytest.approx(1.0)
    assert "causation" in corr["scientific_note"].lower()


def test_statistical_tests_scientific_outputs():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "score": np.concatenate([rng.normal(70, 5, 30), rng.normal(82, 5, 30)]),
        "group": ["Control"] * 30 + ["Treatment"] * 30,
        "pre": rng.normal(60, 4, 60),
        "post": rng.normal(65, 4, 60),
        "tier": rng.choice(["Low", "Mid", "High"], size=60),
        "outcome": rng.choice(["Yes", "No"], size=60),
    })

    norm = run_normality_test(df, "pre", "shapiro", alpha=0.05)
    assert "Shapiro" in norm["test_name"]
    assert norm["p_value"] is not None

    t_res = run_group_comparison_test(df, value_col="score", group_col="group", test_type="independent_t", alpha=0.05)
    assert t_res["decision"] == "Reject H0"
    assert t_res["effect_size"]["metric"] == "Cohen's d"
    assert t_res["confidence_interval"] is not None

    mw_res = run_group_comparison_test(df, value_col="score", group_col="group", test_type="mann_whitney", alpha=0.05)
    assert mw_res["decision"] == "Reject H0"

    anova_res = run_group_comparison_test(df, value_col="score", group_col="tier", test_type="oneway_anova", alpha=0.05, correction="bonferroni")
    assert "multiple_comparisons" in anova_res
    assert len(anova_res["multiple_comparisons"]) == 3

    lev = run_variance_test(df, "score", "group", test_type="levene", alpha=0.05)
    assert "Levene" in lev["test_name"]

    corr_res = run_correlation_test(df, "pre", "post", method="pearson", alpha=0.05)
    assert corr_res["p_value"] is not None

    chi_res = run_chi_square_test(df, "tier", "outcome", alpha=0.05)
    assert chi_res["effect_size"]["metric"] == "Cramer's V"


def test_insufficient_sample_size_raises_clean_error():
    from fastapi import HTTPException
    small_df = pd.DataFrame({"x": [1.0, 2.0], "g": ["A", "B"]})
    with pytest.raises(HTTPException) as exc:
        run_normality_test(small_df, "x", "shapiro")
    assert exc.value.status_code == 400


def test_missing_value_analyzer():
    df = pd.DataFrame({
        "num_normal": [1.0, 2.0, 3.0, np.nan, 5.0],
        "cat_col": ["a", "b", None, "a", "a"],
    })
    res = analyze_missing_values(df)
    assert res[0]["missing_count"] == 1
    assert res[1]["suggested_treatment"] == "mode"
