"""End-to-end API integration tests covering Upload -> Clean -> EDA -> Stats -> Hypothesis -> ML -> Reports."""

import io
import json
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app

init_db()
client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "gemini_configured" in data


def test_invalid_file_upload_rejected():
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("bad.exe", b"MZ\x90\x00fake_binary", "application/octet-stream")},
    )
    assert resp.status_code == 400

    resp2 = client.post(
        "/api/datasets/upload",
        files={"file": ("fake.parquet", b"NOT_PARQUET_BYTES", "application/octet-stream")},
    )
    assert resp2.status_code == 400


def test_full_end_to_end_workflow():
    # 1. Load sample dataset (student_performance)
    resp = client.post("/api/datasets/load-sample", json={"sample_key": "student_performance", "session_id": "test_suite"})
    assert resp.status_code == 201
    dataset = resp.json()
    dataset_id = dataset["id"]
    assert dataset["row_count"] == 323  # 320 + 3 intentional duplicates

    # 2. Preview with search & pagination
    prev = client.get(f"/api/datasets/{dataset_id}/preview?page=1&page_size=10&search=Completed")
    assert prev.status_code == 200
    assert len(prev.json()["rows"]) == 10
    assert len(prev.json()["head_rows"]) == 10
    assert len(prev.json()["tail_rows"]) == 10

    # 3. Data Cleaning: missing values + duplicates + undo/redo + outlier inspect
    clean_miss = client.post(
        "/api/cleaning/missing-values",
        json={"dataset_id": dataset_id, "columns": ["sleep_hours", "attendance_pct"], "strategy": "median", "confirm": True},
    )
    assert clean_miss.status_code == 200

    clean_dup = client.post(
        "/api/cleaning/remove-duplicates",
        json={"dataset_id": dataset_id, "action": "remove", "keep": "first", "confirm": True},
    )
    assert clean_dup.status_code == 200
    assert clean_dup.json()["removed_rows"] == 3
    assert clean_dup.json()["rows_after"] == 320

    undo = client.post("/api/cleaning/undo", json={"dataset_id": dataset_id})
    assert undo.status_code == 200
    redo = client.post("/api/cleaning/redo", json={"dataset_id": dataset_id})
    assert redo.status_code == 200

    outliers = client.post(
        "/api/cleaning/outliers",
        json={"dataset_id": dataset_id, "columns": ["math_score"], "method": "iqr", "treatment": "inspect"},
    )
    assert outliers.status_code == 200
    assert len(outliers.json()["columns_report"]) == 1

    # 4. EDA overview, correlation, bivariate, multivariate PCA
    eda_ov = client.get(f"/api/eda/overview/{dataset_id}")
    assert eda_ov.status_code == 200
    assert eda_ov.json()["overview"]["total_rows"] == 320

    corr = client.post("/api/eda/correlation", json={"dataset_id": dataset_id, "method": "pearson"})
    assert corr.status_code == 200
    assert len(corr.json()["top_pairs"]) > 0

    pca = client.post("/api/eda/multivariate", json={"dataset_id": dataset_id, "analysis_type": "pca", "n_components": 2})
    assert pca.status_code == 200
    assert len(pca.json()["explained_variance_ratio"]) == 2

    # 5. Statistical Analysis
    stat_t = client.post(
        "/api/statistics/group-comparison",
        json={"dataset_id": dataset_id, "value_column": "math_score", "group_column": "test_prep", "test_type": "independent_t", "alpha": 0.05},
    )
    assert stat_t.status_code == 200
    assert stat_t.json()["decision"] == "Reject H0"

    # 6. Hypothesis generation (mock Gemini call to verify pipeline without external network)
    fake_hyps = [
        {
            "title": "Test Prep Impact on Math Score",
            "research_question": "Does completing test prep affect math scores?",
            "independent_variable": "test_prep",
            "dependent_variable": "math_score",
            "null_hypothesis": "Mean math_score is equal across test_prep groups.",
            "alternative_hypothesis": "Mean math_score differs across test_prep groups.",
            "suggested_test": "independent_t",
            "test_rationale": "Categorical binary predictor with continuous outcome.",
            "required_assumptions": ["Independence", "Approximate normality"],
            "relevant_columns": ["test_prep", "math_score"],
            "expected_relationship": "Completed prep may associate with higher scores.",
            "limitations": "Observational data.",
            "relevance_score": 0.95,
        }
    ]
    with patch("app.services.hypothesis_service.generate_hypotheses_with_gemini", return_value=fake_hyps):
        gen = client.post("/api/hypotheses/generate", json={"dataset_id": dataset_id, "auto_generate": True, "max_hypotheses": 1})
    assert gen.status_code == 200
    hyp_id = gen.json()["hypotheses"][0]["id"]

    # 7. Hypothesis Testing Engine
    rec_test = client.post("/api/hypothesis-testing/recommend-test", json={"dataset_id": dataset_id, "hypothesis_id": hyp_id})
    assert rec_test.status_code == 200
    assert rec_test.json()["recommended_test"] in {"independent_t", "mann_whitney"}

    exec_test = client.post(
        "/api/hypothesis-testing/execute",
        json={"dataset_id": dataset_id, "hypothesis_id": hyp_id, "test_name": "independent_t", "alpha": 0.05, "include_ai_interpretation": False},
    )
    assert exec_test.status_code == 200
    assert exec_test.json()["decision"] == "Reject H0"

    # 8. Machine Learning (Classification + Regression + Clustering)
    prob = client.post("/api/ml/detect-problem-type", json={"dataset_id": dataset_id, "target_column": "passed_exam"})
    assert prob.status_code == 200
    assert prob.json()["problem_type"] == "classification"

    train_cls = client.post(
        "/api/ml/train",
        json={
            "dataset_id": dataset_id,
            "algorithm": "random_forest",
            "problem_type": "classification",
            "target_column": "passed_exam",
            "feature_columns": ["study_hours_per_week", "attendance_pct", "test_prep"],
            "test_size": 0.2,
            "random_state": 42,
        },
    )
    assert train_cls.status_code == 200
    model_id = train_cls.json()["id"]
    assert train_cls.json()["evaluation"]["metrics"]["accuracy"] > 0.5

    eval_resp = client.get(f"/api/ml/evaluate/{model_id}")
    assert eval_resp.status_code == 200

    # Regression compare
    comp_reg = client.post(
        "/api/ml/compare",
        json={
            "dataset_id": dataset_id,
            "problem_type": "regression",
            "target_column": "math_score",
            "feature_columns": ["study_hours_per_week", "attendance_pct", "test_prep"],
            "algorithms": ["linear_regression", "ridge"],
        },
    )
    assert comp_reg.status_code == 200
    assert len(comp_reg.json()["models"]) == 2

    # 9. Report Generation (PDF, XLSX, JSON, HTML, CSV)
    for fmt in ("pdf", "xlsx", "json", "html", "csv"):
        rep = client.post(
            "/api/reports/generate",
            json={"dataset_id": dataset_id, "report_format": fmt},
        )
        assert rep.status_code == 200
        dl = client.get(rep.json()["download_url"])
        assert dl.status_code == 200
        assert len(dl.content) > 100

    # 10. Cleanup
    del_resp = client.delete(f"/api/datasets/{dataset_id}")
    assert del_resp.status_code == 200


def test_csv_upload_with_custom_delimiter():
    csv_text = "col_a;col_b;col_c\n1,5;10;Alpha\n2,5;20;Beta\n3,5;30;Alpha\n4,5;40;Gamma\n"
    resp = client.post(
        "/api/datasets/upload",
        data={"delimiter": ";", "decimal": ",", "session_id": "test_suite"},
        files={"file": ("custom.csv", csv_text.encode("utf-8"), "text/csv")},
    )
    assert resp.status_code == 201
    ds = resp.json()["dataset"]
    assert ds["row_count"] == 4
    assert ds["column_count"] == 3
    client.delete(f"/api/datasets/{ds['id']}")


def test_excel_and_json_upload():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "z"]})
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    resp = client.post(
        "/api/datasets/upload",
        data={"session_id": "test_suite"},
        files={"file": ("sample.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 201
    client.delete(f"/api/datasets/{resp.json()['dataset']['id']}")

    json_bytes = json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]).encode("utf-8")
    resp_json = client.post(
        "/api/datasets/upload",
        data={"session_id": "test_suite"},
        files={"file": ("sample.json", json_bytes, "application/json")},
    )
    assert resp_json.status_code == 201
    client.delete(f"/api/datasets/{resp_json.json()['dataset']['id']}")
