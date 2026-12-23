from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.preprocessing import get_clean_feature_names


def compute_retention_economics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float,
    offer_cost: float,
    churn_loss: float,
    save_rate: float,
) -> dict:
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    targeted = int(tp + fp)
    target_rate = targeted / len(y_arr) if len(y_arr) > 0 else 0.0

    expected_saved = float(tp * save_rate)
    gross_savings = float(expected_saved * churn_loss)
    campaign_cost = float(targeted * offer_cost)
    net_benefit = float(gross_savings - campaign_cost)
    roi_pct = float(net_benefit / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "targeted": targeted,
        "target_rate": float(target_rate),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "expected_saved_customers": expected_saved,
        "gross_savings": gross_savings,
        "campaign_cost": campaign_cost,
        "net_benefit": net_benefit,
        "net_benefit_per_1k": float(net_benefit / len(y_arr) * 1000.0),
        "roi_pct": roi_pct,
    }


def find_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    offer_cost: float,
    churn_loss: float,
    save_rate: float,
    thresholds: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 181)

    rows = [
        compute_retention_economics(
            y_true=y_true,
            y_proba=y_proba,
            threshold=float(thr),
            offer_cost=offer_cost,
            churn_loss=churn_loss,
            save_rate=save_rate,
        )
        for thr in thresholds
    ]
    curve_df = pd.DataFrame(rows)
    best_idx = curve_df["net_benefit"].idxmax()
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def compute_shap_explanation(pipeline, X_df: pd.DataFrame) -> shap.Explanation:
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feature_names = get_clean_feature_names(prep)
    X_transformed = prep.transform(X_df)

    if clf.__class__.__name__ == "LogisticRegression":
        explainer = shap.LinearExplainer(clf, X_transformed)
        exp = explainer(X_transformed)
    else:
        explainer = shap.TreeExplainer(clf)
        exp = explainer(X_transformed)

    if exp.values.ndim == 3:
        exp = exp[:, :, 1]

    exp.feature_names = feature_names
    exp.data = X_transformed
    return exp


def save_roi_curve_plot(
    oof_curve: pd.DataFrame,
    holdout_curve: pd.DataFrame,
    optimal_threshold: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        oof_curve["threshold"],
        oof_curve["net_benefit_per_1k"],
        label="OOF CV (n=8,101)",
        color="#4c72b0",
        linewidth=2,
    )
    ax.plot(
        holdout_curve["threshold"],
        holdout_curve["net_benefit_per_1k"],
        label="Holdout Test (n=2,026)",
        color="#dd8452",
        linewidth=2,
        linestyle="--",
    )
    ax.axvline(
        0.50,
        color="#666666",
        linestyle=":",
        linewidth=1.5,
        label="Default threshold (0.50)",
    )
    ax.axvline(
        optimal_threshold,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"OOF-optimal threshold ({optimal_threshold:.2f})",
    )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_title("Net Retention Benefit per 1,000 Customers vs Probability Threshold")
    ax.set_xlabel("Churn Probability Threshold")
    ax.set_ylabel("Net Benefit per 1,000 Customers ($)")
    ax.legend(loc="lower center", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_shap_summary_plot(exp: shap.Explanation, output_path: Path) -> None:
    plt.figure(figsize=(9, 6.5))
    shap.plots.beeswarm(exp, max_display=15, show=False)
    plt.title("Global Feature Impact on Churn Risk (Holdout Set SHAP)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def save_individual_waterfall_plot(
    exp_row: shap.Explanation,
    predicted_proba: float,
    output_path: Path,
) -> None:
    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp_row, max_display=12, show=False)
    plt.title(f"Individual Churn Risk Drivers (Predicted P(churn) = {predicted_proba:.3f})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune churn threshold for Retention ROI and generate SHAP plots."
    )
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--figures-dir", default="reports/figures")
    parser.add_argument("--offer-cost", type=float, default=50.0)
    parser.add_argument("--churn-loss", type=float, default=500.0)
    parser.add_argument("--save-rate", type=float, default=0.30)
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    best_pipeline = joblib.load(models_dir / "best_model.joblib")
    artifacts = joblib.load(models_dir / "train_artifacts.joblib")

    best_model_name = artifacts["best_model_name"]
    oof_proba = artifacts["oof_proba"]
    y_train = artifacts["y_train"]
    X_test = artifacts["X_test"]
    y_test = artifacts["y_test"]
    holdout_proba = artifacts["holdout_proba"]

    # Threshold is selected strictly on OOF predictions, then evaluated on holdout.
    optimal_threshold, oof_curve = find_optimal_threshold(
        y_true=y_train,
        y_proba=oof_proba,
        offer_cost=args.offer_cost,
        churn_loss=args.churn_loss,
        save_rate=args.save_rate,
    )
    _, holdout_curve = find_optimal_threshold(
        y_true=y_test,
        y_proba=holdout_proba,
        offer_cost=args.offer_cost,
        churn_loss=args.churn_loss,
        save_rate=args.save_rate,
    )

    holdout_pr_auc = float(average_precision_score(y_test, holdout_proba))
    holdout_roc_auc = float(roc_auc_score(y_test, holdout_proba))

    no_action = {
        "strategy": "No intervention",
        "threshold": None,
        "targeted": 0,
        "target_rate": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "campaign_cost": 0.0,
        "gross_savings": 0.0,
        "net_benefit": 0.0,
        "roi_pct": 0.0,
    }
    target_all = compute_retention_economics(
        y_test, holdout_proba, 0.0, args.offer_cost, args.churn_loss, args.save_rate
    )
    default_050 = compute_retention_economics(
        y_test, holdout_proba, 0.50, args.offer_cost, args.churn_loss, args.save_rate
    )
    tuned = compute_retention_economics(
        y_test,
        holdout_proba,
        optimal_threshold,
        args.offer_cost,
        args.churn_loss,
        args.save_rate,
    )

    save_roi_curve_plot(
        oof_curve=oof_curve,
        holdout_curve=holdout_curve,
        optimal_threshold=optimal_threshold,
        output_path=figures_dir / "threshold_roi_curve.png",
    )

    print(f"Model: {best_model_name}")
    print(f"Holdout (n={len(y_test)}): PR-AUC={holdout_pr_auc:.4f}, ROC-AUC={holdout_roc_auc:.4f}")
    print(
        f"Economics: offer_cost=${args.offer_cost:.2f}, "
        f"churn_loss=${args.churn_loss:.2f}, save_rate={args.save_rate * 100:.0f}%"
    )
    print(f"OOF-optimal threshold: {optimal_threshold:.3f}\n")

    print("Holdout Strategy Comparison:")
    strategies = [
        ("No intervention", no_action),
        ("Target everyone (thr=0.00)", target_all),
        ("Model @ default (thr=0.50)", default_050),
        (f"Model @ tuned (thr={optimal_threshold:.2f})", tuned),
    ]
    for label, stats in strategies:
        print(
            f"  {label:<28} | Targeted: {stats['targeted']:4d} ({stats['target_rate']*100:5.1f}%) | "
            f"Recall: {stats['recall']:.3f} | Prec: {stats['precision']:.3f} | F1: {stats['f1']:.3f} | "
            f"Cost: ${stats['campaign_cost']:8,.0f} | Net: ${stats['net_benefit']:8,.0f} | "
            f"ROI: {stats['roi_pct']:6.1f}%"
        )

    # SHAP explanations on the untouched holdout set.
    exp = compute_shap_explanation(best_pipeline, X_test)
    save_shap_summary_plot(exp, figures_dir / "shap_summary.png")

    mean_abs_shap = np.abs(exp.values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:10]
    top_global_features = [
        {"feature": exp.feature_names[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in top_idx
    ]
    print("\nTop 10 Global SHAP Features (Holdout):")
    for rank, item in enumerate(top_global_features, start=1):
        print(f"  {rank:2d}. {item['feature']:<30} {item['mean_abs_shap']:.4f}")

    # Pick a representative high-risk actual churner near the 95th percentile of churner risk.
    y_test_arr = np.asarray(y_test, dtype=int)
    churn_positions = np.where(y_test_arr == 1)[0]
    churn_probs = holdout_proba[churn_positions]
    target_prob = np.quantile(churn_probs, 0.95)
    chosen_pos = int(churn_positions[np.argmin(np.abs(churn_probs - target_prob))])
    chosen_prob = float(holdout_proba[chosen_pos])

    save_individual_waterfall_plot(
        exp[chosen_pos],
        chosen_prob,
        figures_dir / "shap_individual_high_risk.png",
    )

    row_shap = exp.values[chosen_pos]
    top_risk_idx = np.argsort(row_shap)[::-1][:3]
    individual_top_drivers = [
        {
            "feature": exp.feature_names[i],
            "shap_value": float(row_shap[i]),
            "value": float(exp.data[chosen_pos, i]),
        }
        for i in top_risk_idx
    ]
    print(f"\nRepresentative high-risk churned customer (holdout pos={chosen_pos}, P(churn)={chosen_prob:.3f}):")
    for item in individual_top_drivers:
        print(f"  + {item['feature']:<28} value={item['value']:.3f}, SHAP={item['shap_value']:+.4f}")

    summary = {
        "best_model": best_model_name,
        "holdout_size": int(len(y_test)),
        "holdout_pr_auc": holdout_pr_auc,
        "holdout_roc_auc": holdout_roc_auc,
        "economics_params": {
            "offer_cost": args.offer_cost,
            "churn_loss": args.churn_loss,
            "save_rate": args.save_rate,
        },
        "optimal_threshold": optimal_threshold,
        "strategies": {
            "no_intervention": no_action,
            "target_everyone": target_all,
            "default_050": default_050,
            "roi_tuned": tuned,
        },
        "top_global_shap_features": top_global_features,
        "individual_example": {
            "holdout_position": chosen_pos,
            "actual_churn": int(y_test_arr[chosen_pos]),
            "predicted_proba": chosen_prob,
            "top_3_risk_drivers": individual_top_drivers,
        },
    }
    with open(models_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved figures to: {figures_dir}/")
    print(f"Saved evaluation summary to: {models_dir / 'evaluation_summary.json'}")


if __name__ == "__main__":
    main()
