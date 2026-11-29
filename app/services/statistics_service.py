"""Scientifically rigorous statistical hypothesis testing engine using SciPy and Statsmodels."""

from itertools import combinations
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from app.utils.helpers import classify_column_kind, to_python_scalar


def _decision_text(p_value: Optional[float], alpha: float) -> Dict[str, str]:
    if p_value is None or np.isnan(p_value):
        return {
            "decision": "Inconclusive",
            "conclusion": "The test could not produce a valid p-value due to degenerate or insufficient data.",
        }
    pct = round(alpha * 100, 2)
    if p_value < alpha:
        return {
            "decision": "Reject H0",
            "conclusion": (
                f"At the selected {pct}% significance level (p = {p_value:.6g} < {alpha}), "
                "the result provides sufficient statistical evidence to reject the null hypothesis."
            ),
        }
    return {
        "decision": "Fail to Reject H0",
        "conclusion": (
            f"At the selected {pct}% significance level (p = {p_value:.6g} >= {alpha}), "
            "the analysis does not provide sufficient statistical evidence to reject the null hypothesis. "
            "Note: Failing to reject H0 does not prove that the null hypothesis is true."
        ),
    }


def run_normality_test(df: pd.DataFrame, column: str, test_type: str = "shapiro", alpha: float = 0.05) -> Dict[str, Any]:
    if column not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    n = len(s)
    if n < 3:
        raise HTTPException(status_code=400, detail=f"Insufficient sample size (n={n}) for normality testing; need at least 3.")

    arr = s.to_numpy(dtype=float)
    if np.std(arr) == 0:
        raise HTTPException(status_code=400, detail=f"Column '{column}' has zero variance; normality test is undefined.")

    warnings: List[str] = []
    if test_type == "shapiro":
        test_name = "Shapiro-Wilk Normality Test"
        if n > 5000:
            warnings.append("Shapiro-Wilk p-value may be overly sensitive for n > 5000; inspect histogram/Q-Q skewness alongside p-value.")
            arr_eval = arr[:5000]
        else:
            arr_eval = arr
        res = stats.shapiro(arr_eval)
        stat_val, p_val = float(res.statistic), float(res.pvalue)
        assumptions = [
            "Observations are independent random samples.",
            "Test evaluates departure from a normal distribution; very large samples detect trivial deviations.",
        ]
    elif test_type == "dagostino":
        test_name = "D'Agostino's K-squared Test"
        if n < 20:
            raise HTTPException(status_code=400, detail=f"D'Agostino's K-squared test requires at least 20 observations (got {n}).")
        res = stats.normaltest(arr)
        stat_val, p_val = float(res.statistic), float(res.pvalue)
        assumptions = [
            "Requires sample size >= 20 to evaluate combined skewness and kurtosis.",
            "Assumes independent observations on a continuous scale.",
        ]
    elif test_type == "ks":
        test_name = "Kolmogorov-Smirnov Test (Standardized Normal)"
        standardized = (arr - np.mean(arr)) / np.std(arr, ddof=1)
        res = stats.kstest(standardized, "norm")
        stat_val, p_val = float(res.statistic), float(res.pvalue)
        warnings.append("Because mean and SD were estimated from the sample, standard KS p-values are conservative compared to Lilliefors-corrected bounds.")
        assumptions = [
            "Continuous distribution with parameters compared against standardized normal N(0,1).",
            "Sensitive to ties and estimated location/scale parameters.",
        ]
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported normality test '{test_type}'.")

    dec = _decision_text(p_val, alpha)
    return {
        "test_name": test_name,
        "selected_variables": {"column": column, "n": n},
        "null_hypothesis": f"The population distribution of '{column}' follows a normal distribution.",
        "alternative_hypothesis": f"The population distribution of '{column}' deviates from a normal distribution.",
        "test_statistic": to_python_scalar(stat_val),
        "p_value": to_python_scalar(p_val),
        "significance_level": alpha,
        "decision": dec["decision"],
        "interpretation": dec["conclusion"],
        "assumptions_and_limitations": assumptions + warnings,
        "details": {
            "mean": to_python_scalar(np.mean(arr)),
            "std": to_python_scalar(np.std(arr, ddof=1)),
            "skewness": to_python_scalar(stats.skew(arr)),
            "kurtosis": to_python_scalar(stats.kurtosis(arr)),
        },
    }


def run_correlation_test(df: pd.DataFrame, col_x: str, col_y: str, method: str = "pearson", alpha: float = 0.05) -> Dict[str, Any]:
    for c in (col_x, col_y):
        if c not in df.columns:
            raise HTTPException(status_code=404, detail=f"Column '{c}' not found.")

    work = pd.DataFrame({
        "x": pd.to_numeric(df[col_x], errors="coerce"),
        "y": pd.to_numeric(df[col_y], errors="coerce"),
    }).dropna()
    n = len(work)
    if n < 3:
        raise HTTPException(status_code=400, detail=f"Insufficient paired observations (n={n}); need at least 3.")
    if work["x"].nunique() < 2 or work["y"].nunique() < 2:
        raise HTTPException(status_code=400, detail="One or both variables have zero variance.")

    ci = None
    if method == "spearman":
        test_name = "Spearman Rank Correlation Test"
        res = stats.spearmanr(work["x"], work["y"])
        r, p_val = float(res.statistic), float(res.pvalue)
        effect_label = "Spearman rho"
        assumptions = [
            "Variables are at least ordinal or continuous.",
            "Evaluates monotonic (not strictly linear) association.",
            "Correlation does not imply causation.",
        ]
    else:
        test_name = "Pearson Product-Moment Correlation Test"
        res = stats.pearsonr(work["x"], work["y"])
        r, p_val = float(res.statistic), float(res.pvalue)
        effect_label = "Pearson r"
        if n > 3 and abs(r) < 0.999999:
            z = np.arctanh(r)
            se = 1.0 / np.sqrt(n - 3)
            z_crit = stats.norm.ppf(1 - alpha / 2)
            ci = {
                "lower": to_python_scalar(np.tanh(z - z_crit * se)),
                "upper": to_python_scalar(np.tanh(z + z_crit * se)),
                "level": round((1 - alpha) * 100, 1),
            }
        assumptions = [
            "Assumes linear relationship, bivariate normality (or large n), and absence of extreme leverage outliers.",
            "Correlation does not imply causation.",
        ]

    dec = _decision_text(p_val, alpha)
    return {
        "test_name": test_name,
        "selected_variables": {"x": col_x, "y": col_y, "n": n},
        "null_hypothesis": f"There is no linear/monotonic correlation between '{col_x}' and '{col_y}' in the population (rho = 0).",
        "alternative_hypothesis": f"There is a non-zero correlation between '{col_x}' and '{col_y}' in the population (rho != 0).",
        "test_statistic": to_python_scalar(r),
        "p_value": to_python_scalar(p_val),
        "significance_level": alpha,
        "confidence_interval": ci,
        "effect_size": {"metric": effect_label, "value": to_python_scalar(r), "r_squared": to_python_scalar(r ** 2)},
        "decision": dec["decision"],
        "interpretation": dec["conclusion"],
        "assumptions_and_limitations": assumptions,
    }


def run_chi_square_test(df: pd.DataFrame, col_a: str, col_b: str, alpha: float = 0.05) -> Dict[str, Any]:
    for c in (col_a, col_b):
        if c not in df.columns:
            raise HTTPException(status_code=404, detail=f"Column '{c}' not found.")

    sub = df[[col_a, col_b]].dropna()
    if len(sub) < 5:
        raise HTTPException(status_code=400, detail="Insufficient non-missing observations for Chi-square test.")

    ct = pd.crosstab(sub[col_a].astype(str), sub[col_b].astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise HTTPException(status_code=400, detail="Both variables must have at least 2 distinct categories.")

    chi2, p_val, dof, expected = stats.chi2_contingency(ct)
    n = int(ct.values.sum())
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if (n > 0 and min_dim > 0) else 0.0

    low_expected_pct = float((expected < 5).mean() * 100)
    assumptions = [
        "Observations are independent and mutually exclusive across contingency cells.",
        f"Expected cell counts >= 5 rule: {100 - low_expected_pct:.1f}% of cells have expected count >= 5.",
    ]
    if low_expected_pct > 20:
        assumptions.append("WARNING: >20% of cells have expected frequency < 5; Chi-square p-value approximation may be inaccurate.")

    dec = _decision_text(float(p_val), alpha)
    return {
        "test_name": "Chi-Square Test of Independence",
        "selected_variables": {"column_a": col_a, "column_b": col_b, "n": n, "dof": int(dof)},
        "null_hypothesis": f"'{col_a}' and '{col_b}' are statistically independent.",
        "alternative_hypothesis": f"'{col_a}' and '{col_b}' are statistically associated (not independent).",
        "test_statistic": to_python_scalar(chi2),
        "p_value": to_python_scalar(p_val),
        "significance_level": alpha,
        "effect_size": {"metric": "Cramer's V", "value": to_python_scalar(cramers_v)},
        "decision": dec["decision"],
        "interpretation": dec["conclusion"],
        "assumptions_and_limitations": assumptions,
        "details": {
            "contingency_table": {
                "rows": [str(r) for r in ct.index[:20]],
                "columns": [str(c) for c in ct.columns[:20]],
                "observed": ct.iloc[:20, :20].values.tolist(),
            }
        },
    }


def run_variance_test(df: pd.DataFrame, value_col: str, group_col: str, test_type: str = "levene", alpha: float = 0.05) -> Dict[str, Any]:
    for c in (value_col, group_col):
        if c not in df.columns:
            raise HTTPException(status_code=404, detail=f"Column '{c}' not found.")

    sub = pd.DataFrame({
        "val": pd.to_numeric(df[value_col], errors="coerce"),
        "grp": df[group_col].astype(str),
    }).dropna()

    groups = [g["val"].to_numpy(dtype=float) for _, g in sub.groupby("grp") if len(g) >= 2]
    group_names = [str(name) for name, g in sub.groupby("grp") if len(g) >= 2]
    if len(groups) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 groups with >= 2 observations each for variance testing.")

    if test_type == "bartlett":
        test_name = "Bartlett's Test for Homogeneity of Variances"
        stat_val, p_val = stats.bartlett(*groups)
        assumptions = [
            "Bartlett's test is highly sensitive to departures from normality. Verify normality within each group first.",
            "Observations across and within groups must be independent.",
        ]
    else:
        test_name = "Levene's Test for Equality of Variances (Median-centered)"
        stat_val, p_val = stats.levene(*groups, center="median")
        assumptions = [
            "Robust to moderate departures from normality when centered at group medians.",
            "Observations across and within groups must be independent.",
        ]

    dec = _decision_text(float(p_val), alpha)
    return {
        "test_name": test_name,
        "selected_variables": {"value_column": value_col, "group_column": group_col, "groups": group_names[:15]},
        "null_hypothesis": f"All groups of '{group_col}' have equal population variances for '{value_col}'.",
        "alternative_hypothesis": f"At least one group of '{group_col}' has a different variance for '{value_col}'.",
        "test_statistic": to_python_scalar(stat_val),
        "p_value": to_python_scalar(p_val),
        "significance_level": alpha,
        "decision": dec["decision"],
        "interpretation": dec["conclusion"],
        "assumptions_and_limitations": assumptions,
    }


def run_group_comparison_test(
    df: pd.DataFrame,
    value_col: str,
    group_col: Optional[str] = None,
    second_value_col: Optional[str] = None,
    test_type: str = "independent_t",
    alpha: float = 0.05,
    correction: str = "bonferroni",
) -> Dict[str, Any]:
    """Execute independent/paired t-test, one-way/Welch ANOVA, Mann-Whitney, Wilcoxon, or Kruskal-Wallis."""
    if value_col not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{value_col}' not found.")

    ci = None
    effect_size = None
    multiple_comparisons = None
    group_summaries: List[Dict[str, Any]] = []

    if test_type in {"paired_t", "wilcoxon"}:
        if not second_value_col or second_value_col not in df.columns:
            raise HTTPException(status_code=400, detail="Paired tests require a valid 'second_value_column'.")
        work = pd.DataFrame({
            "a": pd.to_numeric(df[value_col], errors="coerce"),
            "b": pd.to_numeric(df[second_value_col], errors="coerce"),
        }).dropna()
        n = len(work)
        if n < 3:
            raise HTTPException(status_code=400, detail=f"Insufficient paired samples (n={n}); need at least 3.")
        diff = work["a"] - work["b"]

        if test_type == "paired_t":
            test_name = "Paired Samples t-Test"
            res = stats.ttest_rel(work["a"], work["b"])
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            sd_diff = float(diff.std(ddof=1))
            cohens_dz = float(diff.mean() / sd_diff) if sd_diff > 0 else 0.0
            se = sd_diff / np.sqrt(n)
            t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
            ci = {
                "lower": to_python_scalar(diff.mean() - t_crit * se),
                "upper": to_python_scalar(diff.mean() + t_crit * se),
                "level": round((1 - alpha) * 100, 1),
            }
            effect_size = {"metric": "Cohen's dz", "value": to_python_scalar(cohens_dz)}
            assumptions = [
                "Paired differences should be approximately normally distributed (or n >= 30).",
                "Pairs must represent matched/repeated measurements on the same units.",
            ]
        else:
            test_name = "Wilcoxon Signed-Rank Test"
            non_zero = diff[diff != 0]
            if len(non_zero) < 3:
                raise HTTPException(status_code=400, detail="Need at least 3 non-zero paired differences for Wilcoxon test.")
            res = stats.wilcoxon(work["a"], work["b"])
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            r_rb = float(1 - (2 * stat_val) / (len(non_zero) * (len(non_zero) + 1) / 2))
            effect_size = {"metric": "Matched-pairs rank-biserial r", "value": to_python_scalar(r_rb)}
            assumptions = [
                "Non-parametric test; assumes paired differences are symmetrically distributed around the median.",
            ]

        dec = _decision_text(p_val, alpha)
        return {
            "test_name": test_name,
            "selected_variables": {"variable_1": value_col, "variable_2": second_value_col, "n_pairs": n},
            "null_hypothesis": f"The mean/median difference between '{value_col}' and '{second_value_col}' is zero.",
            "alternative_hypothesis": f"There is a non-zero difference between '{value_col}' and '{second_value_col}'.",
            "test_statistic": to_python_scalar(stat_val),
            "p_value": to_python_scalar(p_val),
            "significance_level": alpha,
            "confidence_interval": ci,
            "effect_size": effect_size,
            "decision": dec["decision"],
            "interpretation": dec["conclusion"],
            "assumptions_and_limitations": assumptions,
        }

    # Unpaired group comparison
    if not group_col or group_col not in df.columns:
        raise HTTPException(status_code=400, detail="Select a valid grouping column.")

    sub = pd.DataFrame({
        "val": pd.to_numeric(df[value_col], errors="coerce"),
        "grp": df[group_col].where(df[group_col].notna(), np.nan),
    }).dropna()
    sub["grp"] = sub["grp"].astype(str)

    grouped_items = [(name, g["val"].to_numpy(dtype=float)) for name, g in sub.groupby("grp") if len(g) >= 2]
    if len(grouped_items) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 groups with >= 2 observations each.")

    for name, arr in grouped_items:
        group_summaries.append({
            "group": str(name),
            "n": int(len(arr)),
            "mean": to_python_scalar(np.mean(arr)),
            "median": to_python_scalar(np.median(arr)),
            "std": to_python_scalar(np.std(arr, ddof=1)),
        })

    if test_type in {"independent_t", "mann_whitney"}:
        if len(grouped_items) != 2:
            raise HTTPException(
                status_code=400,
                detail=f"{test_type} requires exactly 2 groups, but '{group_col}' has {len(grouped_items)} groups. Use ANOVA or Kruskal-Wallis instead.",
            )
        (g1_name, g1), (g2_name, g2) = grouped_items[0], grouped_items[1]
        if test_type == "independent_t":
            # Check Levene variance equality to report assumption status
            _, lev_p = stats.levene(g1, g2, center="median")
            equal_var = bool(lev_p >= 0.05)
            test_name = "Independent Samples t-Test" if equal_var else "Welch's Independent t-Test (Unequal Variances)"
            res = stats.ttest_ind(g1, g2, equal_var=equal_var)
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            pooled_sd = np.sqrt(((len(g1) - 1) * np.var(g1, ddof=1) + (len(g2) - 1) * np.var(g2, ddof=1)) / (len(g1) + len(g2) - 2))
            cohens_d = float((np.mean(g1) - np.mean(g2)) / pooled_sd) if pooled_sd > 0 else 0.0
            se_diff = np.sqrt(np.var(g1, ddof=1) / len(g1) + np.var(g2, ddof=1) / len(g2))
            df_approx = len(g1) + len(g2) - 2
            t_crit = stats.t.ppf(1 - alpha / 2, df=df_approx)
            diff_mean = float(np.mean(g1) - np.mean(g2))
            ci = {
                "lower": to_python_scalar(diff_mean - t_crit * se_diff),
                "upper": to_python_scalar(diff_mean + t_crit * se_diff),
                "level": round((1 - alpha) * 100, 1),
            }
            effect_size = {"metric": "Cohen's d", "value": to_python_scalar(cohens_d)}
            assumptions = [
                "Independent observations between and within groups.",
                f"Levene variance equality p = {lev_p:.4f} ({'equal variance assumed' if equal_var else 'Welch correction applied'}).",
                "Approximate normality within groups (robust for n >= 30 per group).",
            ]
        else:
            test_name = "Mann-Whitney U Test"
            res = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            r_rb = float(1 - (2 * stat_val) / (len(g1) * len(g2)))
            effect_size = {"metric": "Rank-biserial r", "value": to_python_scalar(r_rb)}
            assumptions = [
                "Non-parametric rank-based comparison of two independent groups.",
                "Does not assume normality; evaluates stochastic dominance / median shift under equal shapes.",
            ]

    elif test_type in {"oneway_anova", "welch_anova", "kruskal"}:
        arrays = [arr for _, arr in grouped_items]
        total_n = sum(len(a) for a in arrays)
        k = len(arrays)
        if test_type == "oneway_anova":
            test_name = "One-Way ANOVA"
            res = stats.f_oneway(*arrays)
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            grand_mean = np.mean(np.concatenate(arrays))
            ss_between = sum(len(a) * ((np.mean(a) - grand_mean) ** 2) for a in arrays)
            ss_total = sum(np.sum((a - grand_mean) ** 2) for a in arrays)
            eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
            effect_size = {"metric": "Eta-squared", "value": to_python_scalar(eta_sq)}
            _, lev_p = stats.levene(*arrays, center="median")
            assumptions = [
                "Independent observations across groups.",
                f"Homogeneity of variances (Levene p = {lev_p:.4f})." + (" Consider Welch's ANOVA if violated." if lev_p < 0.05 else ""),
                "Residuals approximately normally distributed.",
            ]
        elif test_type == "welch_anova":
            test_name = "Welch's One-Way ANOVA"
            res = anova_oneway(arrays, use_var="unequal")
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            grand_mean = np.mean(np.concatenate(arrays))
            ss_between = sum(len(a) * ((np.mean(a) - grand_mean) ** 2) for a in arrays)
            ss_total = sum(np.sum((a - grand_mean) ** 2) for a in arrays)
            eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
            effect_size = {"metric": "Eta-squared", "value": to_python_scalar(eta_sq)}
            assumptions = [
                "Robust to unequal group variances (heteroscedasticity).",
                "Assumes independent observations and approximate normality within groups.",
            ]
        else:
            test_name = "Kruskal-Wallis H Test"
            res = stats.kruskal(*arrays)
            stat_val, p_val = float(res.statistic), float(res.pvalue)
            eps_sq = float((stat_val - k + 1) / (total_n - k)) if total_n > k else 0.0
            effect_size = {"metric": "Epsilon-squared", "value": to_python_scalar(max(0.0, eps_sq))}
            assumptions = [
                "Non-parametric rank test for 2+ independent groups.",
                "Does not assume normality.",
            ]

        # Post-hoc pairwise comparisons with multiple-testing correction when significant
        if k > 2 and k <= 10:
            raw_pvals = []
            pair_labels = []
            for (n1, a1), (n2, a2) in combinations(grouped_items, 2):
                if test_type == "kruskal":
                    _, pw_p = stats.mannwhitneyu(a1, a2, alternative="two-sided")
                else:
                    _, pw_p = stats.ttest_ind(a1, a2, equal_var=(test_type == "oneway_anova"))
                raw_pvals.append(float(pw_p))
                pair_labels.append((n1, n2))
            method_arg = correction if correction in {"bonferroni", "holm"} else "bonferroni"
            if correction != "none" and raw_pvals:
                reject_flags, adj_pvals, _, _ = multipletests(raw_pvals, alpha=alpha, method=method_arg)
            else:
                adj_pvals = raw_pvals
                reject_flags = [p < alpha for p in raw_pvals]
            multiple_comparisons = [
                {
                    "group_1": pair_labels[idx][0],
                    "group_2": pair_labels[idx][1],
                    "raw_p": to_python_scalar(raw_pvals[idx]),
                    "adjusted_p": to_python_scalar(adj_pvals[idx]),
                    "correction": correction,
                    "significant": bool(reject_flags[idx]),
                }
                for idx in range(len(pair_labels))
            ]
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported group comparison test '{test_type}'.")

    dec = _decision_text(p_val, alpha)
    return {
        "test_name": test_name,
        "selected_variables": {
            "value_column": value_col,
            "group_column": group_col,
            "num_groups": len(grouped_items),
        },
        "null_hypothesis": f"The distribution/mean of '{value_col}' is equal across all groups of '{group_col}'.",
        "alternative_hypothesis": f"At least one group of '{group_col}' differs in '{value_col}'.",
        "test_statistic": to_python_scalar(stat_val),
        "p_value": to_python_scalar(p_val),
        "significance_level": alpha,
        "confidence_interval": ci,
        "effect_size": effect_size,
        "decision": dec["decision"],
        "interpretation": dec["conclusion"],
        "assumptions_and_limitations": assumptions,
        "group_summaries": group_summaries,
        "multiple_comparisons": multiple_comparisons,
    }
