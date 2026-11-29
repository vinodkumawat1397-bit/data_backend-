"""Automated Exploratory Data Analysis (EDA) engine using Pandas, NumPy, SciPy, and Scikit-learn."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from app.utils.helpers import classify_column_kind, sanitize_json_records, to_python_scalar


def compute_descriptive_statistics(df: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """Compute comprehensive numerical and categorical descriptive statistics."""
    target_cols = [c for c in (columns or list(df.columns)) if c in df.columns]
    numerical_stats: List[Dict[str, Any]] = []
    categorical_stats: List[Dict[str, Any]] = []

    for col in target_cols:
        s = df[col]
        kind = classify_column_kind(s)
        missing = int(s.isna().sum())
        if kind == "numerical":
            clean = pd.to_numeric(s, errors="coerce").dropna()
            if len(clean) == 0:
                continue
            modes = clean.mode()
            mode_val = to_python_scalar(modes.iloc[0]) if len(modes) > 0 else None
            q25 = float(clean.quantile(0.25))
            q50 = float(clean.quantile(0.50))
            q75 = float(clean.quantile(0.75))
            mn = float(clean.min())
            mx = float(clean.max())
            numerical_stats.append(
                {
                    "column": col,
                    "count": int(len(clean)),
                    "missing": missing,
                    "mean": to_python_scalar(clean.mean()),
                    "median": to_python_scalar(clean.median()),
                    "mode": mode_val,
                    "std": to_python_scalar(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
                    "variance": to_python_scalar(clean.var(ddof=1)) if len(clean) > 1 else 0.0,
                    "min": to_python_scalar(mn),
                    "max": to_python_scalar(mx),
                    "range": to_python_scalar(mx - mn),
                    "q25": to_python_scalar(q25),
                    "q50": to_python_scalar(q50),
                    "q75": to_python_scalar(q75),
                    "iqr": to_python_scalar(q75 - q25),
                    "skewness": to_python_scalar(clean.skew()) if len(clean) > 2 else None,
                    "kurtosis": to_python_scalar(clean.kurtosis()) if len(clean) > 3 else None,
                }
            )
        else:
            clean = s.dropna().astype(str)
            vc = clean.value_counts()
            total_non_null = int(len(clean))
            top_val = str(vc.index[0]) if len(vc) > 0 else None
            top_count = int(vc.iloc[0]) if len(vc) > 0 else 0
            freq_dist = [
                {
                    "value": str(k),
                    "count": int(v),
                    "percentage": round((int(v) / total_non_null) * 100, 2) if total_non_null > 0 else 0.0,
                }
                for k, v in vc.head(20).items()
            ]
            categorical_stats.append(
                {
                    "column": col,
                    "kind": kind,
                    "count": total_non_null,
                    "missing": missing,
                    "unique_values": int(clean.nunique()),
                    "most_frequent": top_val,
                    "most_frequent_count": top_count,
                    "most_frequent_pct": round((top_count / total_non_null) * 100, 2) if total_non_null > 0 else 0.0,
                    "frequency_distribution": freq_dist,
                }
            )

    return {
        "numerical": numerical_stats,
        "categorical": categorical_stats,
    }


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
) -> Dict[str, Any]:
    """Compute correlation coefficients and exact two-tailed p-values across numerical columns."""
    num_cols = [
        c for c in (columns or list(df.columns))
        if c in df.columns and classify_column_kind(df[c]) == "numerical"
    ]
    if len(num_cols) < 2:
        return {
            "method": method,
            "columns": num_cols,
            "matrix": [],
            "p_value_matrix": [],
            "top_pairs": [],
            "scientific_note": "At least two numerical columns are required for correlation analysis. Note: Correlation does not imply causation.",
        }

    num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
    n = len(num_cols)
    corr_matrix = [[1.0 if i == j else None for j in range(n)] for i in range(n)]
    pval_matrix = [[0.0 if i == j else None for j in range(n)] for i in range(n)]
    pairs: List[Dict[str, Any]] = []

    for i in range(n):
        for j in range(i + 1, n):
            sub = num_df[[num_cols[i], num_cols[j]]].dropna()
            if len(sub) < 3 or sub[num_cols[i]].nunique() < 2 or sub[num_cols[j]].nunique() < 2:
                r, p = None, None
            else:
                if method == "spearman":
                    res = stats.spearmanr(sub[num_cols[i]], sub[num_cols[j]])
                elif method == "kendall":
                    res = stats.kendalltau(sub[num_cols[i]], sub[num_cols[j]])
                else:
                    res = stats.pearsonr(sub[num_cols[i]], sub[num_cols[j]])
                r = to_python_scalar(res.statistic)
                p = to_python_scalar(res.pvalue)

            corr_matrix[i][j] = r
            corr_matrix[j][i] = r
            pval_matrix[i][j] = p
            pval_matrix[j][i] = p

            if r is not None:
                pairs.append(
                    {
                        "var1": num_cols[i],
                        "var2": num_cols[j],
                        "coefficient": r,
                        "abs_coefficient": round(abs(r), 4),
                        "p_value": p,
                        "sample_size": int(len(sub)),
                        "significant_at_05": bool(p is not None and p < 0.05),
                    }
                )

    pairs.sort(key=lambda x: x["abs_coefficient"], reverse=True)
    return {
        "method": method,
        "columns": num_cols,
        "matrix": corr_matrix,
        "p_value_matrix": pval_matrix,
        "top_pairs": pairs[:20],
        "scientific_note": (
            "Correlation measures linear (Pearson) or monotonic (Spearman/Kendall) association only. "
            "Correlation does not imply causation; confounding variables or reverse causality may explain observed associations."
        ),
    }


def compute_univariate_analysis(df: pd.DataFrame, column: str, chart_type: str = "auto", bins: int = 30) -> Dict[str, Any]:
    """Generate univariate statistical summary and Plotly-ready chart payloads."""
    if column not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")

    s = df[column]
    kind = classify_column_kind(s)
    desc = compute_descriptive_statistics(df, [column])

    if kind == "numerical":
        clean = pd.to_numeric(s, errors="coerce").dropna()
        values = [to_python_scalar(v) for v in clean.tolist()[:5000]]
        if chart_type == "auto":
            chart_type = "histogram"
        kde_x, kde_y = [], []
        if len(clean) >= 5 and clean.nunique() > 1:
            try:
                kde = stats.gaussian_kde(clean.to_numpy(dtype=float))
                grid = np.linspace(float(clean.min()), float(clean.max()), 100)
                kde_x = [to_python_scalar(v) for v in grid]
                kde_y = [to_python_scalar(v) for v in kde(grid)]
            except Exception:
                pass

        counts, edges = np.histogram(clean.to_numpy(dtype=float), bins=min(bins, max(5, clean.nunique()))) if len(clean) > 0 else ([], [])
        histogram_bins = [
            {
                "bin_start": to_python_scalar(edges[i]),
                "bin_end": to_python_scalar(edges[i + 1]),
                "label": f"{round(float(edges[i]), 2)}–{round(float(edges[i+1]), 2)}",
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ]
        return {
            "column": column,
            "kind": kind,
            "chart_type": chart_type,
            "values": values,
            "histogram_bins": histogram_bins,
            "kde": {"x": kde_x, "y": kde_y},
            "summary": desc["numerical"][0] if desc["numerical"] else {},
        }

    # Categorical or datetime
    clean_cat = s.dropna().astype(str)
    vc = clean_cat.value_counts().head(25)
    freq_table = [
        {
            "category": str(k),
            "count": int(v),
            "percentage": round((int(v) / len(clean_cat)) * 100, 2) if len(clean_cat) > 0 else 0.0,
        }
        for k, v in vc.items()
    ]
    if chart_type == "auto":
        chart_type = "bar"
    return {
        "column": column,
        "kind": kind,
        "chart_type": chart_type,
        "frequency_table": freq_table,
        "summary": desc["categorical"][0] if desc["categorical"] else {},
    }


def compute_bivariate_analysis(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    chart_type: str = "auto",
    color_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate bivariate statistics, cross-tabulations, and chart data."""
    for c in [x_col, y_col]:
        if c not in df.columns:
            raise HTTPException(status_code=404, detail=f"Column '{c}' not found.")

    x_kind = classify_column_kind(df[x_col])
    y_kind = classify_column_kind(df[y_col])

    if chart_type == "auto":
        if x_kind == "numerical" and y_kind == "numerical":
            chart_type = "scatter"
        elif x_kind == "datetime" and y_kind == "numerical":
            chart_type = "line"
        elif x_kind == "categorical" and y_kind == "numerical":
            chart_type = "boxplot"
        else:
            chart_type = "grouped_bar"

    cols_needed = [x_col, y_col] + ([color_by] if color_by and color_by in df.columns and color_by not in {x_col, y_col} else [])
    sub = df[cols_needed].dropna(subset=[x_col, y_col]).head(3000)

    correlation_info = None
    crosstab_info = None
    grouped_stats = None

    if x_kind == "numerical" and y_kind == "numerical" and len(sub) >= 3:
        xs = pd.to_numeric(sub[x_col], errors="coerce")
        ys = pd.to_numeric(sub[y_col], errors="coerce")
        valid = pd.DataFrame({"x": xs, "y": ys}).dropna()
        if len(valid) >= 3 and valid["x"].nunique() > 1 and valid["y"].nunique() > 1:
            pr = stats.pearsonr(valid["x"], valid["y"])
            sr = stats.spearmanr(valid["x"], valid["y"])
            correlation_info = {
                "pearson_r": to_python_scalar(pr.statistic),
                "pearson_p": to_python_scalar(pr.pvalue),
                "spearman_rho": to_python_scalar(sr.statistic),
                "spearman_p": to_python_scalar(sr.pvalue),
                "n": int(len(valid)),
                "note": "Correlation does not imply causation.",
            }

    if x_kind == "categorical" and y_kind == "numerical":
        temp = pd.DataFrame({
            "group": sub[x_col].astype(str),
            "val": pd.to_numeric(sub[y_col], errors="coerce"),
        }).dropna()
        grouped = temp.groupby("group")["val"].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
        grouped_stats = sanitize_json_records(grouped.head(30))

    if x_kind == "categorical" and y_kind == "categorical":
        ct = pd.crosstab(sub[x_col].astype(str), sub[y_col].astype(str))
        crosstab_info = {
            "rows": [str(r) for r in ct.index[:20]],
            "columns": [str(c) for c in ct.columns[:20]],
            "values": ct.iloc[:20, :20].values.tolist(),
        }

    return {
        "x_column": x_col,
        "y_column": y_col,
        "x_kind": x_kind,
        "y_kind": y_kind,
        "chart_type": chart_type,
        "records": sanitize_json_records(sub),
        "correlation": correlation_info,
        "grouped_stats": grouped_stats,
        "crosstab": crosstab_info,
    }


def compute_multivariate_analysis(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    analysis_type: str = "pca",
    group_by: Optional[str] = None,
    n_components: int = 2,
) -> Dict[str, Any]:
    """Compute PCA, pairplot slices, parallel coordinates, or grouped multivariate summaries."""
    num_cols = [
        c for c in (columns or list(df.columns))
        if c in df.columns and classify_column_kind(df[c]) == "numerical"
    ]

    if analysis_type == "grouped_summary":
        if not group_by or group_by not in df.columns:
            raise HTTPException(status_code=400, detail="Select a valid categorical 'group_by' column.")
        if not num_cols:
            raise HTTPException(status_code=400, detail="Need at least one numerical column for grouped summary.")
        temp = df[[group_by] + num_cols[:8]].copy()
        for c in num_cols[:8]:
            temp[c] = pd.to_numeric(temp[c], errors="coerce")
        grouped = temp.groupby(group_by)[num_cols[:8]].agg(["count", "mean", "median", "std"])
        grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
        grouped = grouped.reset_index()
        return {
            "analysis_type": "grouped_summary",
            "group_by": group_by,
            "rows": sanitize_json_records(grouped.head(50)),
        }

    if len(num_cols) < 2:
        raise HTTPException(status_code=400, detail="At least two numerical columns are required for multivariate analysis.")

    selected_cols = num_cols[:8]
    work = df[selected_cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(work) < 3:
        raise HTTPException(status_code=400, detail="Insufficient complete numerical rows for multivariate analysis.")

    if analysis_type == "pca":
        k = min(n_components, len(selected_cols), len(work))
        scaled = StandardScaler().fit_transform(work)
        pca = PCA(n_components=k, random_state=42)
        coords = pca.fit_transform(scaled)
        groups = (
            df.loc[work.index, group_by].astype(str).tolist()
            if group_by and group_by in df.columns
            else None
        )
        points = []
        for idx in range(min(len(coords), 1500)):
            pt: Dict[str, Any] = {f"PC{c+1}": to_python_scalar(coords[idx, c]) for c in range(k)}
            if groups is not None:
                pt["group"] = groups[idx]
            points.append(pt)

        loadings = []
        for feat_idx, feat_name in enumerate(selected_cols):
            row = {"feature": feat_name}
            for comp_idx in range(k):
                row[f"PC{comp_idx+1}"] = to_python_scalar(pca.components_[comp_idx, feat_idx])
            loadings.append(row)

        return {
            "analysis_type": "pca",
            "features": selected_cols,
            "explained_variance_ratio": [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_],
            "points": points,
            "loadings": loadings,
        }

    # pairplot or parallel
    sample_cols = selected_cols[:5]
    sample_idx = work.index[:500]
    slice_df = df.loc[sample_idx, sample_cols + ([group_by] if group_by and group_by in df.columns else [])]
    return {
        "analysis_type": analysis_type,
        "features": sample_cols,
        "group_by": group_by if group_by and group_by in df.columns else None,
        "records": sanitize_json_records(slice_df),
    }


def generate_automated_eda_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate automated EDA findings, data quality checks, distributions, and dashboard chart data."""
    total_rows, total_cols = df.shape
    desc = compute_descriptive_statistics(df)
    corr = compute_correlation_matrix(df, method="pearson")

    type_counts = {"numerical": 0, "categorical": 0, "datetime": 0}
    missing_chart: List[Dict[str, Any]] = []
    outlier_flags: List[Dict[str, Any]] = []
    quality_warnings: List[str] = []

    for col in df.columns:
        kind = classify_column_kind(df[col])
        type_counts[kind] = type_counts.get(kind, 0) + 1
        miss = int(df[col].isna().sum())
        miss_pct = round((miss / total_rows) * 100, 2) if total_rows > 0 else 0.0
        if miss > 0:
            missing_chart.append({"column": str(col), "missing_count": miss, "missing_pct": miss_pct})
        if miss_pct > 20:
            quality_warnings.append(f"Column '{col}' has {miss_pct}% missing values.")
        if df[col].nunique(dropna=True) <= 1:
            quality_warnings.append(f"Column '{col}' has constant/zero variance (unique values <= 1).")

        if kind == "numerical":
            clean = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(clean) >= 5:
                q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    outliers = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())
                    if outliers > 0:
                        outlier_flags.append(
                            {
                                "column": str(col),
                                "outlier_count": outliers,
                                "outlier_pct": round((outliers / len(clean)) * 100, 2),
                            }
                        )

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        quality_warnings.append(f"Dataset contains {dup_count} exact duplicate rows.")
    if total_rows < 30:
        quality_warnings.append(f"Small sample size ({total_rows} rows) may limit statistical power and ML generalization.")

    # Default dashboard preview charts
    primary_num = next((c for c in df.columns if classify_column_kind(df[c]) == "numerical"), None)
    primary_cat = next((c for c in df.columns if classify_column_kind(df[c]) == "categorical" and 1 < df[c].nunique() <= 25), None)
    if not primary_cat:
        primary_cat = next((c for c in df.columns if classify_column_kind(df[c]) == "categorical"), None)

    num_dist = compute_univariate_analysis(df, primary_num, "histogram", 25) if primary_num else None
    cat_dist = compute_univariate_analysis(df, primary_cat, "bar", 25) if primary_cat else None

    skewed_cols = [
        {"column": item["column"], "skewness": item["skewness"]}
        for item in desc["numerical"]
        if item.get("skewness") is not None and abs(item["skewness"]) > 1.0
    ]

    next_steps = []
    if missing_chart:
        next_steps.append("Inspect and impute or remove missing values in Data Cleaning.")
    if dup_count > 0:
        next_steps.append("Review and deduplicate repeated records before modeling.")
    if skewed_cols:
        next_steps.append(f"Consider non-parametric tests or log transformation for skewed columns ({', '.join(c['column'] for c in skewed_cols[:3])}).")
    if corr["top_pairs"]:
        top = corr["top_pairs"][0]
        next_steps.append(f"Investigate the relationship between {top['var1']} and {top['var2']} (r = {top['coefficient']}) via Hypothesis Generation.")
    next_steps.append("Run formal statistical tests or train baseline ML models with cross-validation.")

    return {
        "overview": {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_records": dup_count,
            "numerical_columns": type_counts["numerical"],
            "categorical_columns": type_counts["categorical"],
            "datetime_columns": type_counts["datetime"],
            "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        },
        "type_distribution": [
            {"type": k.capitalize(), "count": v} for k, v in type_counts.items()
        ],
        "missing_chart": sorted(missing_chart, key=lambda x: x["missing_count"], reverse=True),
        "primary_numerical_distribution": num_dist,
        "primary_categorical_frequency": cat_dist,
        "descriptive_statistics": desc,
        "correlation": corr,
        "potential_outliers": outlier_flags,
        "skewed_columns": skewed_cols,
        "quality_warnings": quality_warnings,
        "suggested_next_steps": next_steps,
    }
