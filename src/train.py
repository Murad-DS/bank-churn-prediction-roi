from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor, get_clean_feature_names, prepare_dataset


def build_models(random_state: int) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        C=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.05,
                        num_leaves=31,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "catboost": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    CatBoostClassifier(
                        iterations=500,
                        learning_rate=0.05,
                        depth=6,
                        auto_class_weights="Balanced",
                        random_seed=random_state,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
            ]
        ),
    }


def evaluate_cv(
    pipeline: Pipeline,
    X_train,
    y_train,
    skf: StratifiedKFold,
) -> tuple[dict, np.ndarray]:
    oof_proba = np.zeros(len(X_train), dtype=float)
    fold_metrics: dict[str, list[float]] = {
        "pr_auc": [],
        "roc_auc": [],
        "recall": [],
        "precision": [],
        "f1": [],
    }

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        pipeline.fit(X_tr, y_tr)
        val_proba = pipeline.predict_proba(X_val)[:, 1]
        val_pred = (val_proba >= 0.50).astype(int)
        oof_proba[val_idx] = val_proba

        fold_metrics["pr_auc"].append(float(average_precision_score(y_val, val_proba)))
        fold_metrics["roc_auc"].append(float(roc_auc_score(y_val, val_proba)))
        fold_metrics["recall"].append(float(recall_score(y_val, val_pred)))
        fold_metrics["precision"].append(float(precision_score(y_val, val_pred)))
        fold_metrics["f1"].append(float(f1_score(y_val, val_pred)))

    oof_pred = (oof_proba >= 0.50).astype(int)
    summary = {
        "mean": {k: float(np.mean(v)) for k, v in fold_metrics.items()},
        "std": {k: float(np.std(v, ddof=1)) for k, v in fold_metrics.items()},
        "oof": {
            "pr_auc": float(average_precision_score(y_train, oof_proba)),
            "roc_auc": float(roc_auc_score(y_train, oof_proba)),
            "recall": float(recall_score(y_train, oof_pred)),
            "precision": float(precision_score(y_train, oof_pred)),
            "f1": float(f1_score(y_train, oof_pred)),
        },
    }
    return summary, oof_proba


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare churn models using Stratified K-Fold CV."
    )
    parser.add_argument(
        "--input",
        default="data/raw/BankChurners.csv",
        help="Path to raw BankChurners.csv file.",
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory to save model and CV artifacts.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    X, y = prepare_dataset(args.input)

    # Hold out 20% before any CV or threshold tuning so final evaluation stays unbiased.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    skf = StratifiedKFold(
        n_splits=args.n_splits,
        shuffle=True,
        random_state=args.random_state,
    )

    candidates = build_models(args.random_state)
    cv_results: dict[str, dict] = {}
    oof_store: dict[str, np.ndarray] = {}

    print(
        f"Dataset split: train={len(X_train)} (churn={y_train.mean() * 100:.2f}%), "
        f"holdout={len(X_test)} (churn={y_test.mean() * 100:.2f}%)"
    )
    print(f"Running {args.n_splits}-fold Stratified CV (threshold=0.50 for Recall/Precision/F1)...\n")

    for name, pipeline in candidates.items():
        summary, oof_proba = evaluate_cv(pipeline, X_train, y_train, skf)
        cv_results[name] = summary
        oof_store[name] = oof_proba
        m, s = summary["mean"], summary["std"]
        print(
            f"{name:<20} | "
            f"PR-AUC: {m['pr_auc']:.4f} +/- {s['pr_auc']:.4f} | "
            f"ROC-AUC: {m['roc_auc']:.4f} +/- {s['roc_auc']:.4f} | "
            f"Recall: {m['recall']:.4f} | "
            f"F1: {m['f1']:.4f}"
        )

    best_model_name = max(
        cv_results,
        key=lambda name: cv_results[name]["mean"]["pr_auc"],
    )
    print(f"\nBest model by mean CV PR-AUC: {best_model_name}")

    best_pipeline = build_models(args.random_state)[best_model_name]
    best_pipeline.fit(X_train, y_train)
    holdout_proba = best_pipeline.predict_proba(X_test)[:, 1]
    feature_names = get_clean_feature_names(best_pipeline.named_steps["prep"])

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, models_dir / "best_model.joblib")
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "oof_proba": oof_store[best_model_name],
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "holdout_proba": holdout_proba,
            "feature_names": feature_names,
            "random_state": args.random_state,
            "test_size": args.test_size,
            "n_splits": args.n_splits,
        },
        models_dir / "train_artifacts.joblib",
    )

    metrics_payload = {
        "train_size": int(len(X_train)),
        "holdout_size": int(len(X_test)),
        "n_splits": args.n_splits,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "n_model_features": len(feature_names),
        "best_model": best_model_name,
        "cv_results": cv_results,
    }
    with open(models_dir / "metrics_cv.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Saved model and artifacts to: {models_dir}/")


if __name__ == "__main__":
    main()
