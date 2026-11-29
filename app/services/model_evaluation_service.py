"""Evaluation metrics, residual plots, ROC curves, and permutation feature importance."""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)

from app.utils.helpers import to_python_scalar


def evaluate_classification(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_labels: List[str],
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute train/test classification metrics, confusion matrix, ROC curve, and feature importance."""
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    avg_mode = "binary" if len(class_labels) == 2 else "weighted"
    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "precision": round(float(precision_score(y_test, y_test_pred, average=avg_mode, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_test_pred, average=avg_mode, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_test_pred, average=avg_mode, zero_division=0)), 4),
    }
    train_metrics = {
        "accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4),
        "f1_score": round(float(f1_score(y_train, y_train_pred, average=avg_mode, zero_division=0)), 4),
    }

    cm = confusion_matrix(y_test, y_test_pred).tolist()
    report_dict = classification_report(
        y_test,
        y_test_pred,
        target_names=[str(lbl) for lbl in class_labels[:len(np.unique(np.concatenate([y_test, y_test_pred])))] ]
        if len(class_labels) == len(np.unique(y_test))
        else None,
        output_dict=True,
        zero_division=0,
    )

    roc_payload = None
    if hasattr(pipeline, "predict_proba") and len(np.unique(y_test)) >= 2:
        try:
            probs = pipeline.predict_proba(X_test)
            if len(class_labels) == 2 and probs.shape[1] == 2:
                auc_val = float(roc_auc_score(y_test, probs[:, 1]))
                fpr, tpr, _ = roc_curve(y_test, probs[:, 1])
                test_metrics["roc_auc"] = round(auc_val, 4)
                roc_payload = {
                    "auc": round(auc_val, 4),
                    "fpr": [to_python_scalar(v) for v in fpr.tolist()],
                    "tpr": [to_python_scalar(v) for v in tpr.tolist()],
                }
            elif len(class_labels) > 2:
                auc_val = float(roc_auc_score(y_test, probs, multi_class="ovr", average="weighted"))
                test_metrics["roc_auc"] = round(auc_val, 4)
        except Exception:
            pass

    # Detect class imbalance warning
    _, counts = np.unique(y_test, return_counts=True)
    imbalance_warning = None
    if len(counts) > 1 and (counts.max() / counts.sum()) >= 0.70:
        imbalance_warning = (
            f"Dataset is class-imbalanced (majority class = {round((counts.max()/counts.sum())*100, 1)}% of test set). "
            "Accuracy alone can be misleading; prioritize F1-score, Precision, Recall, and ROC-AUC."
        )

    feat_imp = extract_feature_importance(pipeline, X_test, y_test, scoring="accuracy", random_state=random_state)

    return {
        "metrics": test_metrics,
        "train_metrics": train_metrics,
        "confusion_matrix": {"labels": [str(l) for l in class_labels], "matrix": cm},
        "roc_curve": roc_payload,
        "classification_report": to_python_scalar(report_dict),
        "feature_importance": feat_imp,
        "imbalance_warning": imbalance_warning,
    }


def evaluate_regression(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute regression metrics, adjusted R2, actual-vs-predicted and residual plots, and feature importance."""
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_test_pred))
    mse = float(mean_squared_error(y_test, y_test_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_test_pred))

    n = len(y_test)
    p = X_test.shape[1]
    adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - p - 1)) if n > p + 1 else None

    test_metrics = {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "adjusted_r2": round(adj_r2, 4) if adj_r2 is not None else None,
    }
    train_metrics = {
        "rmse": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 4),
        "r2": round(float(r2_score(y_train, y_train_pred)), 4),
    }

    residuals = y_test - y_test_pred
    limit = min(len(y_test), 400)
    residual_data = {
        "actual": [to_python_scalar(v) for v in y_test[:limit]],
        "predicted": [to_python_scalar(v) for v in y_test_pred[:limit]],
        "residual": [to_python_scalar(v) for v in residuals[:limit]],
    }

    feat_imp = extract_feature_importance(pipeline, X_test, y_test, scoring="r2", random_state=random_state)

    return {
        "metrics": test_metrics,
        "train_metrics": train_metrics,
        "residual_data": residual_data,
        "feature_importance": feat_imp,
    }


def evaluate_clustering(X_transformed: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Compute internal clustering validity indices when >= 2 clusters exist."""
    unique_clusters = [c for c in set(labels.tolist()) if c != -1]
    noise_count = int((labels == -1).sum())
    mask = labels != -1

    metrics: Dict[str, Any] = {
        "n_clusters": len(unique_clusters),
        "noise_points": noise_count,
        "silhouette_score": None,
        "davies_bouldin_index": None,
        "calinski_harabasz_score": None,
    }
    if len(unique_clusters) >= 2 and mask.sum() > len(unique_clusters):
        X_valid = X_transformed[mask]
        lbl_valid = labels[mask]
        metrics["silhouette_score"] = round(float(silhouette_score(X_valid, lbl_valid)), 4)
        metrics["davies_bouldin_index"] = round(float(davies_bouldin_score(X_valid, lbl_valid)), 4)
        metrics["calinski_harabasz_score"] = round(float(calinski_harabasz_score(X_valid, lbl_valid)), 4)

    cluster_sizes = [
        {"cluster": int(c), "count": int((labels == c).sum())}
        for c in sorted(set(labels.tolist()))
    ]
    return {"metrics": metrics, "cluster_sizes": cluster_sizes}


def extract_feature_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    scoring: str,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Compute permutation importance on raw input columns plus native model importances/coefficients."""
    items: List[Dict[str, Any]] = []
    try:
        perm = permutation_importance(
            pipeline,
            X_test,
            y_test,
            n_repeats=5,
            random_state=random_state,
            scoring=scoring,
            n_jobs=1,
        )
        raw_cols = list(X_test.columns)
        for idx, col in enumerate(raw_cols):
            items.append({
                "feature": str(col),
                "permutation_importance": round(float(perm.importances_mean[idx]), 5),
                "permutation_std": round(float(perm.importances_std[idx]), 5),
            })
    except Exception:
        pass

    # Attach transformed model-native importances or coefficients if available
    try:
        model = pipeline.named_steps["model"]
        pre = pipeline.named_steps["preprocessor"]
        out_names = list(pre.get_feature_names_out())
        native_map: Dict[str, float] = {}
        if hasattr(model, "feature_importances_"):
            for name, val in zip(out_names, model.feature_importances_):
                native_map[name] = round(float(val), 5)
        elif hasattr(model, "coef_"):
            coefs = np.asarray(model.coef_)
            vals = np.mean(np.abs(coefs), axis=0) if coefs.ndim > 1 else coefs
            for name, val in zip(out_names, vals):
                native_map[name] = round(float(val), 5)

        if items and native_map:
            for it in items:
                matched = [v for k, v in native_map.items() if k.endswith(f"__{it['feature']}") or f"__{it['feature']}_" in k]
                if matched:
                    it["model_importance"] = round(float(sum(abs(x) for x in matched)), 5)
        elif not items and native_map:
            for k, v in native_map.items():
                items.append({"feature": k.split("__", 1)[-1], "model_importance": v, "permutation_importance": abs(v)})
    except Exception:
        pass

    items.sort(key=lambda x: abs(x.get("permutation_importance", 0.0)), reverse=True)
    return items
