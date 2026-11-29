"""Machine Learning problem detection, model recommendation, leakage-free pipelines, training, and tuning."""

import time
import uuid
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sqlalchemy.orm import Session

from app.config import STORAGE_DIR
from app.models.database_models import MLModelRecord, ModelEvaluationRecord
from app.services.file_service import load_active_dataframe
from app.services.model_evaluation_service import (
    evaluate_classification,
    evaluate_clustering,
    evaluate_regression,
)
from app.utils.helpers import classify_column_kind, to_python_scalar
from app.utils.preprocessing import build_preprocessor, split_feature_types
from app.utils.validators import ensure_within_directory


CLASSIFICATION_ALGORITHMS = {
    "logistic_regression": ("Logistic Regression", lambda p: LogisticRegression(max_iter=1000, C=float(p.get("C", 1.0)), random_state=int(p.get("random_state", 42)))),
    "decision_tree": ("Decision Tree Classifier", lambda p: DecisionTreeClassifier(max_depth=p.get("max_depth"), random_state=int(p.get("random_state", 42)))),
    "random_forest": ("Random Forest Classifier", lambda p: RandomForestClassifier(n_estimators=int(p.get("n_estimators", 120)), max_depth=p.get("max_depth"), random_state=int(p.get("random_state", 42)))),
    "knn": ("K-Nearest Neighbors", lambda p: KNeighborsClassifier(n_neighbors=int(p.get("n_neighbors", 5)))),
    "svm": ("Support Vector Machine (SVC)", lambda p: SVC(C=float(p.get("C", 1.0)), kernel=p.get("kernel", "rbf"), probability=True, random_state=int(p.get("random_state", 42)))),
    "naive_bayes": ("Gaussian Naive Bayes", lambda p: GaussianNB()),
    "gradient_boosting": ("Gradient Boosting Classifier", lambda p: GradientBoostingClassifier(n_estimators=int(p.get("n_estimators", 100)), learning_rate=float(p.get("learning_rate", 0.1)), random_state=int(p.get("random_state", 42)))),
    "hist_gradient_boosting": ("HistGradientBoosting Classifier", lambda p: HistGradientBoostingClassifier(max_iter=int(p.get("max_iter", 100)), learning_rate=float(p.get("learning_rate", 0.1)), random_state=int(p.get("random_state", 42)))),
}

REGRESSION_ALGORITHMS = {
    "linear_regression": ("Linear Regression", lambda p: LinearRegression()),
    "ridge": ("Ridge Regression", lambda p: Ridge(alpha=float(p.get("alpha", 1.0)), random_state=int(p.get("random_state", 42)))),
    "lasso": ("Lasso Regression", lambda p: Lasso(alpha=float(p.get("alpha", 0.1)), max_iter=2000, random_state=int(p.get("random_state", 42)))),
    "decision_tree_regressor": ("Decision Tree Regressor", lambda p: DecisionTreeRegressor(max_depth=p.get("max_depth"), random_state=int(p.get("random_state", 42)))),
    "random_forest_regressor": ("Random Forest Regressor", lambda p: RandomForestRegressor(n_estimators=int(p.get("n_estimators", 120)), max_depth=p.get("max_depth"), random_state=int(p.get("random_state", 42)))),
    "svr": ("Support Vector Regression (SVR)", lambda p: SVR(C=float(p.get("C", 1.0)), kernel=p.get("kernel", "rbf"))),
    "gradient_boosting_regressor": ("Gradient Boosting Regressor", lambda p: GradientBoostingRegressor(n_estimators=int(p.get("n_estimators", 100)), learning_rate=float(p.get("learning_rate", 0.1)), random_state=int(p.get("random_state", 42)))),
    "hist_gradient_boosting_regressor": ("HistGradientBoosting Regressor", lambda p: HistGradientBoostingRegressor(max_iter=int(p.get("max_iter", 100)), learning_rate=float(p.get("learning_rate", 0.1)), random_state=int(p.get("random_state", 42)))),
}


def detect_problem_type(df: pd.DataFrame, target_column: Optional[str]) -> Dict[str, Any]:
    """Automatically detect ML problem type and inspect target & feature characteristics."""
    if not target_column:
        return {
            "problem_type": "clustering",
            "target_column": None,
            "reason": "No target variable selected; unsupervised clustering or dimensionality reduction (PCA) applies.",
            "available_problem_types": ["clustering", "dimensionality_reduction"],
        }
    if target_column not in df.columns:
        raise HTTPException(status_code=404, detail=f"Target column '{target_column}' not found.")

    s = df[target_column].dropna()
    kind = classify_column_kind(s)
    nunique = int(s.nunique())
    warnings: List[str] = []

    if kind == "categorical" or (kind == "numerical" and nunique <= 12 and pd.api.types.is_integer_dtype(s)):
        problem_type = "classification"
        vc = s.value_counts(normalize=True)
        if len(vc) > 1 and vc.iloc[0] >= 0.70:
            warnings.append(f"Target '{target_column}' is imbalanced (top class = {round(float(vc.iloc[0])*100, 1)}%). Stratified splitting and F1/AUC recommended.")
        reason = f"Target '{target_column}' has {nunique} discrete classes ({kind}); Classification is recommended."
    else:
        problem_type = "regression"
        reason = f"Target '{target_column}' is continuous numerical ({nunique} unique values); Regression is recommended."

    return {
        "problem_type": problem_type,
        "target_column": target_column,
        "target_kind": kind,
        "unique_target_values": nunique,
        "missing_in_target": int(df[target_column].isna().sum()),
        "warnings": warnings,
        "reason": reason,
    }


def recommend_models(
    df: pd.DataFrame,
    problem_type: Optional[str],
    target_column: Optional[str],
    feature_columns: Optional[List[str]],
) -> Dict[str, Any]:
    """Inspect dataset features & target and recommend preprocessing + algorithms."""
    detected = detect_problem_type(df, target_column)
    ptype = problem_type or detected["problem_type"]

    candidate_features = feature_columns or [c for c in df.columns if c != target_column]
    # Remove target from features if accidentally passed (target leakage guard)
    if target_column and target_column in candidate_features:
        candidate_features = [c for c in candidate_features if c != target_column]

    num_cols, cat_cols = split_feature_types(df, candidate_features)
    missing_features = [c for c in candidate_features if c in df.columns and df[c].isna().sum() > 0]

    preprocessing_steps = [
        f"Numerical features ({len(num_cols)}): Median imputation + StandardScaler (fit on training fold only to prevent data leakage).",
        f"Categorical features ({len(cat_cols)}): Most-frequent imputation + OneHotEncoder(handle_unknown='ignore').",
    ]
    if missing_features:
        preprocessing_steps.append(f"Detected missing values in {len(missing_features)} feature(s); handled cleanly inside Pipeline.")

    recommendations: List[Dict[str, str]] = []
    if ptype == "classification":
        recommendations = [
            {"algorithm": "logistic_regression", "name": "Logistic Regression", "why": "Interpretable linear baseline with calibrated class probabilities."},
            {"algorithm": "random_forest", "name": "Random Forest Classifier", "why": "Handles non-linear interactions and mixed features robustly."},
            {"algorithm": "hist_gradient_boosting", "name": "HistGradientBoosting Classifier", "why": "Fast histogram-based boosting with strong tabular accuracy."},
            {"algorithm": "gradient_boosting", "name": "Gradient Boosting Classifier", "why": "High predictive performance on structured medium-sized datasets."},
            {"algorithm": "svm", "name": "Support Vector Machine (SVC)", "why": "Effective decision boundaries after feature scaling."},
            {"algorithm": "knn", "name": "K-Nearest Neighbors", "why": "Non-parametric local similarity baseline."},
            {"algorithm": "decision_tree", "name": "Decision Tree Classifier", "why": "Transparent rule-based baseline."},
            {"algorithm": "naive_bayes", "name": "Gaussian Naive Bayes", "why": "Fast probabilistic baseline."},
        ]
    elif ptype == "regression":
        recommendations = [
            {"algorithm": "linear_regression", "name": "Linear Regression", "why": "Interpretable baseline showing linear feature coefficients."},
            {"algorithm": "ridge", "name": "Ridge Regression", "why": "L2 regularization prevents coefficient blow-up under multicollinearity."},
            {"algorithm": "lasso", "name": "Lasso Regression", "why": "L1 regularization performs automatic sparse feature selection."},
            {"algorithm": "random_forest_regressor", "name": "Random Forest Regressor", "why": "Captures non-linear relationships without heavy tuning."},
            {"algorithm": "hist_gradient_boosting_regressor", "name": "HistGradientBoosting Regressor", "why": "High-accuracy gradient boosting for tabular regression."},
            {"algorithm": "gradient_boosting_regressor", "name": "Gradient Boosting Regressor", "why": "Strong ensemble regressor for complex interactions."},
            {"algorithm": "svr", "name": "Support Vector Regression (SVR)", "why": "Margin-based non-linear regression on scaled features."},
            {"algorithm": "decision_tree_regressor", "name": "Decision Tree Regressor", "why": "Simple non-linear rule-based regressor."},
        ]
    elif ptype == "clustering":
        recommendations = [
            {"algorithm": "kmeans", "name": "K-Means Clustering", "why": "Partitions standardized data into k compact spherical clusters."},
            {"algorithm": "agglomerative", "name": "Agglomerative Clustering", "why": "Hierarchical clustering capturing nested group structure."},
            {"algorithm": "dbscan", "name": "DBSCAN", "why": "Density-based clustering that isolates noise and arbitrary cluster shapes."},
        ]
    else:
        recommendations = [
            {"algorithm": "pca", "name": "Principal Component Analysis (PCA)", "why": "Projects standardized features onto orthogonal variance-maximizing components."},
        ]

    return {
        "problem_type": ptype,
        "target_column": target_column,
        "numerical_features": num_cols,
        "categorical_features": cat_cols,
        "preprocessing_plan": preprocessing_steps,
        "recommendations": recommendations,
        "warnings": detected.get("warnings", []),
    }


def _detect_leakage_warnings(df: pd.DataFrame, feature_columns: List[str], target_column: Optional[str]) -> List[str]:
    warnings: List[str] = []
    if not target_column or target_column not in df.columns:
        return warnings
    if target_column in feature_columns:
        warnings.append(f"Target column '{target_column}' was removed from feature_columns to prevent direct target leakage.")
    # Check ID-like columns or suspicious near-perfect correlation
    for col in feature_columns:
        if "id" == col.lower() or col.lower().endswith("_id"):
            if df[col].nunique() > 0.9 * len(df):
                warnings.append(f"Column '{col}' appears to be a unique identifier; consider excluding it to avoid overfitting.")
        if classify_column_kind(df[col]) == "numerical" and classify_column_kind(df[target_column]) == "numerical":
            sub = df[[col, target_column]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) >= 10 and sub[col].std() > 0 and sub[target_column].std() > 0:
                corr = abs(float(sub[col].corr(sub[target_column])))
                if corr >= 0.995:
                    warnings.append(f"Feature '{col}' has |r|={corr:.4f} with target '{target_column}'; verify it is not a leaky post-outcome variable.")
    return warnings


def train_and_evaluate_model(
    db: Session,
    dataset_id: str,
    algorithm: str,
    problem_type: str,
    target_column: Optional[str],
    feature_columns: Optional[List[str]],
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
    cv_folds: int = 5,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> MLModelRecord:
    """Train a leakage-free Pipeline model, evaluate on hold-out test set & CV, and persist record."""
    _, df = load_active_dataframe(db, dataset_id)
    params = dict(hyperparameters or {})
    params["random_state"] = random_state

    raw_features = feature_columns or [c for c in df.columns if c != target_column]
    leak_warnings = _detect_leakage_warnings(df, raw_features, target_column)
    clean_features = [c for c in raw_features if c != target_column and c in df.columns]

    num_cols, cat_cols = split_feature_types(df, clean_features)
    used_features = num_cols + cat_cols
    if not used_features:
        raise HTTPException(status_code=400, detail="No usable numerical or low-cardinality categorical features selected.")

    t0 = time.perf_counter()

    if problem_type in {"classification", "regression"}:
        if not target_column or target_column not in df.columns:
            raise HTTPException(status_code=400, detail="Supervised training requires a valid target_column.")

        work = df[used_features + [target_column]].dropna(subset=[target_column]).copy()
        if len(work) < 15:
            raise HTTPException(status_code=400, detail=f"Insufficient non-missing target rows ({len(work)}) for train/test modeling.")

        X = work[used_features]
        y_raw = work[target_column]

        if problem_type == "classification":
            if algorithm not in CLASSIFICATION_ALGORITHMS:
                raise HTTPException(status_code=400, detail=f"Unknown classification algorithm '{algorithm}'.")
            display_name, builder = CLASSIFICATION_ALGORITHMS[algorithm]
            le = LabelEncoder()
            y = le.fit_transform(y_raw.astype(str))
            class_labels = [str(c) for c in le.classes_]
            if len(class_labels) < 2:
                raise HTTPException(status_code=400, detail="Classification requires at least 2 distinct target classes.")
            vc_counts = np.bincount(y)
            can_stratify = stratify and np.min(vc_counts) >= 2 and int(len(y) * test_size) >= len(class_labels)
            strat_arg = y if can_stratify else None
            if stratify and not can_stratify:
                leak_warnings.append("Stratified split skipped because at least one class has too few observations.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=strat_arg
            )
            preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
            estimator = builder(params)
            pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(X_train, y_train)

            # Cross-validation on training split only (prevents test leakage)
            cv_k = min(cv_folds, int(np.min(np.bincount(y_train)))) if len(np.bincount(y_train)) > 0 else 2
            cv_metrics = None
            if cv_k >= 2:
                scores = cross_val_score(pipeline, X_train, y_train, cv=cv_k, scoring="accuracy")
                cv_metrics = {
                    "metric": "accuracy",
                    "folds": cv_k,
                    "mean": round(float(np.mean(scores)), 4),
                    "std": round(float(np.std(scores)), 4),
                }
            eval_payload = evaluate_classification(pipeline, X_train, y_train, X_test, y_test, class_labels, random_state)
            if eval_payload.get("imbalance_warning"):
                leak_warnings.append(eval_payload["imbalance_warning"])
        else:
            if algorithm not in REGRESSION_ALGORITHMS:
                raise HTTPException(status_code=400, detail=f"Unknown regression algorithm '{algorithm}'.")
            display_name, builder = REGRESSION_ALGORITHMS[algorithm]
            y_num = pd.to_numeric(y_raw, errors="coerce")
            valid_mask = y_num.notna()
            X = X.loc[valid_mask]
            y = y_num.loc[valid_mask].to_numpy(dtype=float)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
            estimator = builder(params)
            pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(X_train, y_train)

            cv_k = min(cv_folds, len(X_train))
            cv_metrics = None
            if cv_k >= 2:
                scores = cross_val_score(pipeline, X_train, y_train, cv=cv_k, scoring="r2")
                cv_metrics = {
                    "metric": "r2",
                    "folds": cv_k,
                    "mean": round(float(np.mean(scores)), 4),
                    "std": round(float(np.std(scores)), 4),
                }
            eval_payload = evaluate_regression(pipeline, X_train, y_train, X_test, y_test, random_state)

    elif problem_type == "clustering":
        X = df[used_features].copy()
        preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
        X_proc = preprocessor.fit_transform(X)
        if algorithm == "kmeans":
            display_name = "K-Means Clustering"
            k = int(params.get("n_clusters", 3))
            model = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
            labels = model.fit_predict(X_proc)
        elif algorithm == "dbscan":
            display_name = "DBSCAN Clustering"
            eps = float(params.get("eps", 0.8))
            min_samples = int(params.get("min_samples", 5))
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(X_proc)
        elif algorithm == "agglomerative":
            display_name = "Agglomerative Clustering"
            k = int(params.get("n_clusters", 3))
            model = AgglomerativeClustering(n_clusters=k)
            labels = model.fit_predict(X_proc)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown clustering algorithm '{algorithm}'.")

        pipeline = {"preprocessor": preprocessor, "model": model}
        cluster_eval = evaluate_clustering(X_proc, labels)
        # 2D PCA projection for cluster scatter visualization
        coords = PCA(n_components=min(2, X_proc.shape[1]), random_state=random_state).fit_transform(X_proc)
        projection = [
            {
                "x": to_python_scalar(coords[i, 0]),
                "y": to_python_scalar(coords[i, 1]) if coords.shape[1] > 1 else 0.0,
                "cluster": int(labels[i]),
            }
            for i in range(min(len(coords), 1000))
        ]
        cv_metrics = None
        eval_payload = {
            "metrics": cluster_eval["metrics"],
            "train_metrics": cluster_eval["metrics"],
            "residual_data": {"cluster_sizes": cluster_eval["cluster_sizes"], "projection": projection},
            "feature_importance": [],
        }

    elif problem_type == "dimensionality_reduction":
        display_name = "Principal Component Analysis (PCA)"
        X = df[used_features].copy()
        preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=True)
        X_proc = preprocessor.fit_transform(X)
        n_comp = min(int(params.get("n_components", 2)), X_proc.shape[1], len(X_proc))
        pca = PCA(n_components=n_comp, random_state=random_state)
        coords = pca.fit_transform(X_proc)
        pipeline = {"preprocessor": preprocessor, "model": pca}
        explained = [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_]
        cv_metrics = None
        eval_payload = {
            "metrics": {
                "n_components": n_comp,
                "total_explained_variance_pct": round(sum(explained), 2),
                "explained_variance_by_component": explained,
            },
            "train_metrics": {"total_explained_variance_pct": round(sum(explained), 2)},
            "residual_data": {
                "projection": [
                    {
                        "x": to_python_scalar(coords[i, 0]),
                        "y": to_python_scalar(coords[i, 1]) if coords.shape[1] > 1 else 0.0,
                    }
                    for i in range(min(len(coords), 1000))
                ]
            },
            "feature_importance": [],
        }
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported problem type '{problem_type}'.")

    duration = round(time.perf_counter() - t0, 3)

    model_id = str(uuid.uuid4())
    model_dir = STORAGE_DIR / "models" / dataset_id
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = ensure_within_directory(model_dir / f"{model_id}.joblib", STORAGE_DIR)
    joblib.dump(pipeline, model_path)

    model_rec = MLModelRecord(
        id=model_id,
        dataset_id=dataset_id,
        algorithm=algorithm,
        display_name=display_name,
        problem_type=problem_type,
        target_column=target_column,
        feature_columns=used_features,
        hyperparameters=params,
        split_config={
            "test_size": test_size,
            "random_state": random_state,
            "stratify": stratify,
            "cv_folds": cv_folds,
        },
        training_duration_sec=duration,
        status="completed",
        model_path=str(model_path),
        warnings=leak_warnings,
    )
    db.add(model_rec)

    eval_rec = ModelEvaluationRecord(
        model_id=model_id,
        metrics=eval_payload["metrics"],
        train_metrics=eval_payload.get("train_metrics", {}),
        cv_metrics=cv_metrics,
        confusion_matrix=eval_payload.get("confusion_matrix"),
        roc_curve=eval_payload.get("roc_curve"),
        classification_report=eval_payload.get("classification_report"),
        residual_data=eval_payload.get("residual_data"),
        feature_importance=eval_payload.get("feature_importance", []),
    )
    db.add(eval_rec)
    db.commit()
    db.refresh(model_rec)
    return model_rec


def tune_model(
    db: Session,
    dataset_id: str,
    algorithm: str,
    problem_type: str,
    target_column: str,
    feature_columns: Optional[List[str]],
    search_type: str = "grid",
    n_iter: int = 10,
    cv_folds: int = 3,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run GridSearchCV or RandomizedSearchCV on training split only, then train best model."""
    _, df = load_active_dataframe(db, dataset_id)
    raw_features = feature_columns or [c for c in df.columns if c != target_column]
    clean_features = [c for c in raw_features if c != target_column and c in df.columns]
    num_cols, cat_cols = split_feature_types(df, clean_features)
    used_features = num_cols + cat_cols
    if not used_features:
        raise HTTPException(status_code=400, detail="No valid features for tuning.")

    work = df[used_features + [target_column]].dropna(subset=[target_column]).copy()
    X = work[used_features]

    param_grids = {
        "logistic_regression": {"model__C": [0.1, 1.0, 10.0]},
        "decision_tree": {"model__max_depth": [3, 5, 8, None]},
        "random_forest": {"model__n_estimators": [60, 120], "model__max_depth": [5, 10, None]},
        "knn": {"model__n_neighbors": [3, 5, 9, 13]},
        "svm": {"model__C": [0.5, 1.0, 5.0], "model__kernel": ["rbf", "linear"]},
        "gradient_boosting": {"model__n_estimators": [60, 120], "model__learning_rate": [0.05, 0.1]},
        "hist_gradient_boosting": {"model__max_iter": [60, 120], "model__learning_rate": [0.05, 0.1]},
        "ridge": {"model__alpha": [0.1, 1.0, 10.0]},
        "lasso": {"model__alpha": [0.01, 0.1, 1.0]},
        "decision_tree_regressor": {"model__max_depth": [3, 5, 8, None]},
        "random_forest_regressor": {"model__n_estimators": [60, 120], "model__max_depth": [5, 10, None]},
        "svr": {"model__C": [0.5, 1.0, 5.0], "model__kernel": ["rbf", "linear"]},
        "gradient_boosting_regressor": {"model__n_estimators": [60, 120], "model__learning_rate": [0.05, 0.1]},
        "hist_gradient_boosting_regressor": {"model__max_iter": [60, 120], "model__learning_rate": [0.05, 0.1]},
    }
    grid = param_grids.get(algorithm)
    if not grid:
        raise HTTPException(status_code=400, detail=f"Hyperparameter tuning is not defined for '{algorithm}'.")

    if problem_type == "classification":
        _, builder = CLASSIFICATION_ALGORITHMS[algorithm]
        y = LabelEncoder().fit_transform(work[target_column].astype(str))
        scoring = "accuracy"
    else:
        _, builder = REGRESSION_ALGORITHMS[algorithm]
        y_num = pd.to_numeric(work[target_column], errors="coerce")
        X = X.loc[y_num.notna()]
        y = y_num.loc[y_num.notna()].to_numpy(dtype=float)
        scoring = "r2"

    X_train, _, y_train, _ = train_test_split(X, y, test_size=test_size, random_state=random_state)
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(num_cols, cat_cols, scale_numeric=True)),
        ("model", builder({"random_state": random_state})),
    ])

    if search_type == "randomized":
        search = RandomizedSearchCV(pipe, param_distributions=grid, n_iter=min(n_iter, 6), cv=cv_folds, scoring=scoring, random_state=random_state, n_jobs=1)
    else:
        search = GridSearchCV(pipe, param_grid=grid, cv=cv_folds, scoring=scoring, n_jobs=1)

    search.fit(X_train, y_train)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_model = train_and_evaluate_model(
        db=db,
        dataset_id=dataset_id,
        algorithm=algorithm,
        problem_type=problem_type,
        target_column=target_column,
        feature_columns=used_features,
        test_size=test_size,
        random_state=random_state,
        stratify=True,
        cv_folds=cv_folds,
        hyperparameters=best_params,
    )
    return {
        "best_params": best_params,
        "best_cv_score": round(float(search.best_score_), 4),
        "model": serialize_ml_model(best_model),
    }


def serialize_ml_model(m: MLModelRecord) -> Dict[str, Any]:
    ev = m.evaluation
    return {
        "id": m.id,
        "dataset_id": m.dataset_id,
        "algorithm": m.algorithm,
        "display_name": m.display_name,
        "problem_type": m.problem_type,
        "target_column": m.target_column,
        "feature_columns": m.feature_columns,
        "hyperparameters": m.hyperparameters,
        "split_config": m.split_config,
        "training_duration_sec": m.training_duration_sec,
        "status": m.status,
        "warnings": m.warnings,
        "created_at": m.created_at,
        "evaluation": {
            "metrics": ev.metrics,
            "train_metrics": ev.train_metrics,
            "cv_metrics": ev.cv_metrics,
            "confusion_matrix": ev.confusion_matrix,
            "roc_curve": ev.roc_curve,
            "classification_report": ev.classification_report,
            "residual_data": ev.residual_data,
            "feature_importance": ev.feature_importance,
            "ai_interpretation": ev.ai_interpretation,
        } if ev else None,
    }
