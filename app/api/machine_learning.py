"""Machine Learning training, problem detection, recommendation, comparison, and tuning APIs."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import MLModelRecord
from app.schemas.ml import (
    CompareModelsRequest,
    DetectProblemRequest,
    RecommendModelsRequest,
    TrainModelRequest,
    TuneModelRequest,
)
from app.services.file_service import load_active_dataframe
from app.services.ml_service import (
    detect_problem_type,
    recommend_models,
    serialize_ml_model,
    train_and_evaluate_model,
    tune_model,
)

router = APIRouter(prefix="/api/ml", tags=["Machine Learning"])


@router.post("/detect-problem-type")
def api_detect_problem_type(payload: DetectProblemRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return detect_problem_type(df, payload.target_column)


@router.post("/recommend-models")
def api_recommend_models(payload: RecommendModelsRequest, db: Session = Depends(get_db)):
    _, df = load_active_dataframe(db, payload.dataset_id)
    return recommend_models(df, payload.problem_type, payload.target_column, payload.feature_columns)


@router.post("/train")
def api_train_model(payload: TrainModelRequest, db: Session = Depends(get_db)):
    rec = train_and_evaluate_model(
        db=db,
        dataset_id=payload.dataset_id,
        algorithm=payload.algorithm,
        problem_type=payload.problem_type,
        target_column=payload.target_column,
        feature_columns=payload.feature_columns,
        test_size=payload.test_size,
        random_state=payload.random_state,
        stratify=payload.stratify,
        cv_folds=payload.cv_folds,
        hyperparameters=payload.hyperparameters,
    )
    return serialize_ml_model(rec)


@router.post("/compare")
def api_compare_models(payload: CompareModelsRequest, db: Session = Depends(get_db)):
    default_algos = {
        "classification": ["logistic_regression", "random_forest", "gradient_boosting", "hist_gradient_boosting"],
        "regression": ["linear_regression", "ridge", "random_forest_regressor", "gradient_boosting_regressor"],
        "clustering": ["kmeans", "agglomerative", "dbscan"],
        "dimensionality_reduction": ["pca"],
    }
    algos = payload.algorithms or default_algos.get(payload.problem_type, [])
    if not algos:
        raise HTTPException(status_code=400, detail="No algorithms selected for comparison.")

    results = []
    errors = []
    for algo in algos:
        try:
            rec = train_and_evaluate_model(
                db=db,
                dataset_id=payload.dataset_id,
                algorithm=algo,
                problem_type=payload.problem_type,
                target_column=payload.target_column,
                feature_columns=payload.feature_columns,
                test_size=payload.test_size,
                random_state=payload.random_state,
                stratify=payload.stratify,
                cv_folds=payload.cv_folds,
            )
            results.append(serialize_ml_model(rec))
        except Exception as exc:
            errors.append({"algorithm": algo, "error": str(exc)})

    return {"models": results, "errors": errors}


@router.post("/tune")
def api_tune_model(payload: TuneModelRequest, db: Session = Depends(get_db)):
    return tune_model(
        db=db,
        dataset_id=payload.dataset_id,
        algorithm=payload.algorithm,
        problem_type=payload.problem_type,
        target_column=payload.target_column,
        feature_columns=payload.feature_columns,
        search_type=payload.search_type,
        n_iter=payload.n_iter,
        cv_folds=payload.cv_folds,
        test_size=payload.test_size,
        random_state=payload.random_state,
    )


@router.get("/dataset/{dataset_id}")
def list_dataset_models(dataset_id: str, db: Session = Depends(get_db)):
    models = (
        db.query(MLModelRecord)
        .filter(MLModelRecord.dataset_id == dataset_id)
        .order_by(MLModelRecord.created_at.desc())
        .all()
    )
    return {"models": [serialize_ml_model(m) for m in models]}
