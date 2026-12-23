from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.evaluate import compute_retention_economics, find_optimal_threshold
from src.preprocessing import (
    CATEGORICAL_COLS,
    add_features,
    get_clean_feature_names,
)

MODELS_DIR = Path("models")
RELEASE_BASE_URL = (
    "https://github.com/Murad-DS/bank-churn-prediction-roi/releases/download/v1.0.0"
)
ARTIFACT_SHA256 = {
    "best_model.joblib": "85afb34fc80306f4e9411d67a9b0a731b8b0a3c488e41623016b1d134a7e9c4e",
    "train_artifacts.joblib": "8d6fa292aae3790fb1ff285bf8dda8a2d32241c4085c3d9ef6e186dd6e69352b",
    "evaluation_summary.json": "d982d2e440fa9fa5dfbad9417c88d480ec6c4a57f79cae664146cc603af300ba",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_writable_dir(preferred: Path) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.write_bytes(b"ok")
        probe.unlink()
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "bank_churn_models"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _download_artifact(filename: str, dest: Path) -> None:
    url = f"{RELEASE_BASE_URL}/{filename}"
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp_path, "wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        expected = ARTIFACT_SHA256[filename]
        actual = _sha256_file(tmp_path)
        if actual != expected:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
            )
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@st.cache_resource
def load_artifacts(models_dir: str = str(MODELS_DIR)) -> tuple[object, dict, dict]:
    base = Path(models_dir)
    required = ("best_model.joblib", "train_artifacts.joblib", "evaluation_summary.json")
    missing = [name for name in required if not (base / name).exists()]

    if missing:
        target_dir = _resolve_writable_dir(base)
        for name in required:
            dest = target_dir / name
            if not dest.exists():
                _download_artifact(name, dest)
        base = target_dir

    pipeline = joblib.load(base / "best_model.joblib")
    artifacts = joblib.load(base / "train_artifacts.joblib")
    with open(base / "evaluation_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    return pipeline, artifacts, summary


@st.cache_resource
def load_shap_explainer(_pipeline) -> shap.Explainer:
    clf = _pipeline.named_steps["clf"]
    if clf.__class__.__name__ == "LogisticRegression":
        raise ValueError("LinearExplainer requires background data; retrain with a tree model.")
    return shap.TreeExplainer(clf)


@st.cache_data
def compute_roi_curves(
    y_train_arr: np.ndarray,
    oof_proba: np.ndarray,
    y_test_arr: np.ndarray,
    holdout_proba: np.ndarray,
    offer_cost: float,
    churn_loss: float,
    save_rate: float,
) -> tuple[float, pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    optimal_threshold, oof_curve = find_optimal_threshold(
        y_true=y_train_arr,
        y_proba=oof_proba,
        offer_cost=offer_cost,
        churn_loss=churn_loss,
        save_rate=save_rate,
    )
    _, holdout_curve = find_optimal_threshold(
        y_true=y_test_arr,
        y_proba=holdout_proba,
        offer_cost=offer_cost,
        churn_loss=churn_loss,
        save_rate=save_rate,
    )

    no_action = {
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
    strategies = {
        "No intervention": no_action,
        "Target everyone (thr=0.00)": compute_retention_economics(
            y_test_arr, holdout_proba, 0.0, offer_cost, churn_loss, save_rate
        ),
        "Model @ default (thr=0.50)": compute_retention_economics(
            y_test_arr, holdout_proba, 0.50, offer_cost, churn_loss, save_rate
        ),
        f"Model @ OOF-tuned (thr={optimal_threshold:.2f})": compute_retention_economics(
            y_test_arr, holdout_proba, optimal_threshold, offer_cost, churn_loss, save_rate
        ),
    }
    return optimal_threshold, oof_curve, holdout_curve, strategies


def classify_risk(prob: float, optimal_threshold: float) -> tuple[str, float, float]:
    med_cutoff = round(max(0.10, optimal_threshold * 0.5), 2)
    if med_cutoff >= optimal_threshold:
        med_cutoff = round(optimal_threshold * 0.5, 2)

    if prob >= optimal_threshold:
        return "High", med_cutoff, optimal_threshold
    if prob >= med_cutoff:
        return "Medium", med_cutoff, optimal_threshold
    return "Low", med_cutoff, optimal_threshold


def explain_single_customer(explainer, pipeline, customer_df: pd.DataFrame) -> pd.DataFrame:
    prep = pipeline.named_steps["prep"]
    feature_names = get_clean_feature_names(prep)
    X_transformed = prep.transform(customer_df)

    exp = explainer(X_transformed)
    if exp.values.ndim == 3:
        values = exp.values[0, :, 1]
    else:
        values = exp.values[0]

    contrib_df = pd.DataFrame(
        {
            "feature": feature_names,
            "value": np.asarray(X_transformed[0], dtype=float),
            "shap_value": np.asarray(values, dtype=float),
        }
    ).sort_values("shap_value", ascending=False, ignore_index=True)
    return contrib_df


def recommend_retention_action(
    risk_level: str,
    top_drivers: pd.DataFrame,
    customer_row: pd.Series,
) -> list[str]:
    if risk_level == "Low":
        return [
            "No proactive retention spend needed. Keep customer on standard engagement cadence."
        ]
    if risk_level == "Medium":
        return [
            "Place on retention watchlist and send a low-cost digital nudge "
            "(e.g., cashback reminder or app check-in)."
        ]

    driver_names = set(top_drivers["feature"].tolist())
    actions: list[str] = []

    if "Contacts_Count_12_mon" in driver_names or customer_row["Contacts_Count_12_mon"] >= 3:
        actions.append(
            "Priority support escalation: review recent service interactions and schedule "
            "a senior-agent follow-up before sending an incentive."
        )

    spend_features = {
        "Total_Trans_Ct",
        "Total_Trans_Amt",
        "Total_Ct_Chng_Q4_Q1",
        "Total_Amt_Chng_Q4_Q1",
        "trans_per_month_tenure",
        "avg_trans_amt",
    }
    if driver_names & spend_features:
        actions.append(
            "Spending drop-off detected: offer a targeted 60-day cashback bonus or "
            "fee waiver tied to card activity."
        )

    balance_features = {
        "Total_Revolving_Bal",
        "Avg_Utilization_Ratio",
        "is_zero_revolving_bal",
    }
    if driver_names & balance_features:
        actions.append(
            "Low or zero balance utilization: promote an everyday-spend reward boost "
            "or promotional installment plan to reactivate usage."
        )

    if "Months_Inactive_12_mon" in driver_names:
        actions.append(
            "Extended inactivity: launch a time-limited reactivation bonus on the "
            "next card transaction."
        )

    if "Total_Relationship_Count" in driver_names:
        actions.append(
            "Shallow product relationship: present a bundled multi-product perk "
            "(fee waiver or deposit/card bundle)."
        )

    if not actions:
        actions.append(
            "Trigger proactive retention outreach with a personalized fee-waiver or cashback offer."
        )
    return actions[:2]


def plot_customer_shap(contrib_df: pd.DataFrame) -> plt.Figure:
    plot_df = (
        contrib_df.assign(abs_shap=contrib_df["shap_value"].abs())
        .sort_values("abs_shap", ascending=False)
        .head(8)
        .sort_values("shap_value", ascending=True)
    )
    labels = [
        f"{row.feature} ({row.value:.2f})" if abs(row.value) < 100 else f"{row.feature} ({row.value:,.0f})"
        for row in plot_df.itertuples()
    ]
    colors = ["#d95f02" if val > 0 else "#4c72b0" for val in plot_df["shap_value"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.barh(labels, plot_df["shap_value"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_xlabel("SHAP Impact on Churn Log-Odds (+ increases risk, - decreases risk)")
    ax.set_title("Top Local Drivers for This Customer")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    return fig


def plot_roi_curve(
    oof_curve: pd.DataFrame,
    holdout_curve: pd.DataFrame,
    optimal_threshold: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(
        oof_curve["threshold"],
        oof_curve["net_benefit_per_1k"],
        label="OOF CV",
        color="#4c72b0",
        linewidth=2,
    )
    ax.plot(
        holdout_curve["threshold"],
        holdout_curve["net_benefit_per_1k"],
        label="Holdout Test",
        color="#dd8452",
        linewidth=2,
        linestyle="--",
    )
    ax.axvline(0.50, color="#666666", linestyle=":", linewidth=1.4, label="Default (0.50)")
    ax.axvline(
        optimal_threshold,
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.8,
        label=f"OOF-optimal ({optimal_threshold:.2f})",
    )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Churn Probability Threshold")
    ax.set_ylabel("Net Benefit per 1,000 Customers ($)")
    ax.set_title("Net Retention Benefit per 1,000 Customers vs Threshold")
    ax.legend(loc="lower center", fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    return fig


def build_manual_input_df(reference_df: pd.DataFrame) -> pd.DataFrame:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Behavioral & Support**")
        total_trans_ct = st.number_input(
            "Total_Trans_Ct (12m)", 0, 200, int(reference_df["Total_Trans_Ct"].median())
        )
        total_trans_amt = st.number_input(
            "Total_Trans_Amt (12m, $)",
            0.0,
            25000.0,
            float(round(reference_df["Total_Trans_Amt"].median(), 0)),
            step=100.0,
        )
        total_ct_chng = st.number_input(
            "Total_Ct_Chng_Q4_Q1",
            0.0,
            5.0,
            float(round(reference_df["Total_Ct_Chng_Q4_Q1"].median(), 3)),
            step=0.05,
        )
        total_amt_chng = st.number_input(
            "Total_Amt_Chng_Q4_Q1",
            0.0,
            5.0,
            float(round(reference_df["Total_Amt_Chng_Q4_Q1"].median(), 3)),
            step=0.05,
        )
        contacts_12m = st.slider(
            "Contacts_Count_12_mon", 0, 6, int(reference_df["Contacts_Count_12_mon"].median())
        )
        inactive_12m = st.slider(
            "Months_Inactive_12_mon", 0, 6, int(reference_df["Months_Inactive_12_mon"].median())
        )

    with col2:
        st.markdown("**Account & Credit**")
        revolving_bal = st.number_input(
            "Total_Revolving_Bal ($)",
            0.0,
            5000.0,
            float(round(reference_df["Total_Revolving_Bal"].median(), 0)),
            step=50.0,
        )
        credit_limit = st.number_input(
            "Credit_Limit ($)",
            1000.0,
            40000.0,
            float(round(reference_df["Credit_Limit"].median(), 0)),
            step=250.0,
        )
        open_to_buy = st.number_input(
            "Avg_Open_To_Buy ($)",
            0.0,
            40000.0,
            float(round(reference_df["Avg_Open_To_Buy"].median(), 0)),
            step=250.0,
        )
        util_ratio = st.slider(
            "Avg_Utilization_Ratio",
            0.0,
            1.0,
            float(round(reference_df["Avg_Utilization_Ratio"].median(), 2)),
            step=0.01,
        )
        rel_count = st.slider(
            "Total_Relationship_Count",
            1,
            6,
            int(reference_df["Total_Relationship_Count"].median()),
        )
        months_on_book = st.number_input(
            "Months_on_book", 1, 72, int(reference_df["Months_on_book"].median())
        )

    with col3:
        st.markdown("**Demographics**")
        age = st.number_input("Customer_Age", 18, 90, int(reference_df["Customer_Age"].median()))
        dependents = st.slider("Dependent_count", 0, 5, int(reference_df["Dependent_count"].median()))
        cat_values: dict[str, str] = {}
        for col in CATEGORICAL_COLS:
            options = sorted(reference_df[col].dropna().unique().tolist())
            mode_val = reference_df[col].mode().iloc[0]
            default_idx = options.index(mode_val) if mode_val in options else 0
            cat_values[col] = st.selectbox(col, options, index=default_idx)

    raw_row = {
        "Customer_Age": age,
        "Dependent_count": dependents,
        "Months_on_book": months_on_book,
        "Total_Relationship_Count": rel_count,
        "Months_Inactive_12_mon": inactive_12m,
        "Contacts_Count_12_mon": contacts_12m,
        "Credit_Limit": credit_limit,
        "Total_Revolving_Bal": revolving_bal,
        "Avg_Open_To_Buy": open_to_buy,
        "Total_Amt_Chng_Q4_Q1": total_amt_chng,
        "Total_Trans_Amt": total_trans_amt,
        "Total_Trans_Ct": total_trans_ct,
        "Total_Ct_Chng_Q4_Q1": total_ct_chng,
        "Avg_Utilization_Ratio": util_ratio,
        **cat_values,
    }
    return add_features(pd.DataFrame([raw_row]))


def main() -> None:
    st.set_page_config(
        page_title="Bank Customer Churn & Retention ROI",
        layout="wide",
    )

    try:
        pipeline, artifacts, summary = load_artifacts()
        explainer = load_shap_explainer(pipeline)
    except Exception as exc:
        st.error(
            f"Could not load model artifacts: {exc}\n\n"
            "Run `python -m src.train` and `python -m src.evaluate` first."
        )
        st.stop()

    X_test: pd.DataFrame = artifacts["X_test"].reset_index(drop=True)
    y_test_arr = np.asarray(artifacts["y_test"], dtype=int)
    holdout_proba = np.asarray(artifacts["holdout_proba"], dtype=float)
    y_train_arr = np.asarray(artifacts["y_train"], dtype=int)
    oof_proba = np.asarray(artifacts["oof_proba"], dtype=float)

    st.title("Bank Customer Churn & Retention ROI")
    st.caption(
        f"Active model: **{summary['best_model']}** | "
        f"Holdout PR-AUC: **{summary['holdout_pr_auc']:.4f}** | "
        f"Holdout ROC-AUC: **{summary['holdout_roc_auc']:.4f}** | "
        f"Holdout n = **{len(X_test):,}**"
    )

    with st.sidebar:
        st.header("Controls")
        input_mode = st.radio(
            "Input Mode",
            ["Select Holdout Customer", "Manual Input"],
        )

        st.divider()
        st.subheader("Retention Economics")
        default_econ = summary["economics_params"]
        offer_cost = st.number_input(
            "Offer Cost ($)",
            min_value=1.0,
            max_value=500.0,
            value=float(default_econ["offer_cost"]),
            step=5.0,
        )
        churn_loss = st.number_input(
            "Churn Loss ($)",
            min_value=50.0,
            max_value=5000.0,
            value=float(default_econ["churn_loss"]),
            step=25.0,
        )
        save_rate = st.slider(
            "Save Rate",
            min_value=0.05,
            max_value=1.00,
            value=float(default_econ["save_rate"]),
            step=0.05,
        )
        st.caption(
            "The optimal threshold is re-computed strictly on out-of-fold CV predictions "
            "whenever economics change."
        )

    optimal_threshold, oof_curve, holdout_curve, strategies = compute_roi_curves(
        y_train_arr,
        oof_proba,
        y_test_arr,
        holdout_proba,
        offer_cost,
        churn_loss,
        save_rate,
    )

    tab_risk, tab_roi = st.tabs(["Customer Risk & Explanation", "Retention ROI Simulator"])

    with tab_risk:
        actual_label: int | None = None
        if input_mode == "Select Holdout Customer":
            risk_labels = [classify_risk(float(p), optimal_threshold)[0] for p in holdout_proba]
            filter_choice = st.selectbox(
                "Filter Holdout Customers by Risk Level",
                ["All", "High", "Medium", "Low"],
            )
            if filter_choice == "All":
                candidate_indices = list(range(len(X_test)))
            else:
                candidate_indices = [
                    i for i, lvl in enumerate(risk_labels) if lvl == filter_choice
                ]

            if not candidate_indices:
                st.info("No holdout customers fall into the selected risk level.")
                st.stop()

            selected_idx = st.selectbox(
                "Customer",
                candidate_indices,
                format_func=lambda i: (
                    f"Holdout #{i} — Risk Score {holdout_proba[i] * 100:.1f}% ({risk_labels[i]})"
                ),
            )
            customer_df = X_test.iloc[[selected_idx]].copy()
            actual_label = int(y_test_arr[selected_idx])
            pred_prob = float(holdout_proba[selected_idx])

            with st.expander("Customer Profile & Actual Holdout Outcome"):
                st.dataframe(customer_df, width="stretch", hide_index=True)
                outcome_text = "Attrited Customer (1)" if actual_label == 1 else "Existing Customer (0)"
                st.write(f"**Actual Holdout Outcome:** {outcome_text}")
        else:
            st.subheader("Enter Customer Parameters")
            customer_df = build_manual_input_df(X_test)
            pred_prob = float(pipeline.predict_proba(customer_df)[0, 1])

        risk_level, med_cutoff, high_cutoff = classify_risk(pred_prob, optimal_threshold)
        decision = "Target for Retention" if pred_prob >= high_cutoff else "Do Not Target"

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn Risk Score", f"{pred_prob * 100:.1f}%")
        m2.metric("Risk Level", risk_level)
        m3.metric("Campaign Decision", decision, f"Threshold: {high_cutoff:.2f}")

        if risk_level == "High":
            st.error(
                f"High risk (>= {high_cutoff:.2f}). Prioritize proactive retention outreach."
            )
        elif risk_level == "Medium":
            st.warning(
                f"Medium risk ({med_cutoff:.2f}–{high_cutoff:.2f}). Monitor with low-cost engagement."
            )
        else:
            st.success(
                f"Low risk (< {med_cutoff:.2f}). No retention incentive recommended."
            )

        st.caption(
            "Note: Risk scores come from a class-balanced model (which shifts scores upward "
            "relative to the 16% base rate). Decisions rely on the OOF ROI-tuned threshold "
            "rather than treating raw scores as calibrated probabilities."
        )

        contrib_df = explain_single_customer(explainer, pipeline, customer_df)
        pos_drivers = contrib_df[contrib_df["shap_value"] > 0]
        top_3_drivers = pos_drivers.head(3) if len(pos_drivers) >= 3 else contrib_df.head(3)

        left_col, right_col = st.columns([1.0, 1.3])
        with left_col:
            st.subheader("Top-3 Risk Factors (SHAP)")
            display_df = top_3_drivers.copy()
            display_df.columns = ["Feature", "Customer Value", "SHAP Impact"]
            display_df["Customer Value"] = display_df["Customer Value"].round(3)
            display_df["SHAP Impact"] = display_df["SHAP Impact"].map(lambda v: f"{v:+.3f}")
            st.dataframe(display_df, width="stretch", hide_index=True)

            st.subheader("Recommended Actions")
            actions = recommend_retention_action(
                risk_level=risk_level,
                top_drivers=top_3_drivers,
                customer_row=customer_df.iloc[0],
            )
            for action in actions:
                st.markdown(f"- {action}")

        with right_col:
            st.subheader("Local SHAP Explanation")
            fig_shap = plot_customer_shap(contrib_df)
            st.pyplot(fig_shap, clear_figure=True)

    with tab_roi:
        st.subheader("Holdout Strategy Comparison")
        tuned_key = f"Model @ OOF-tuned (thr={optimal_threshold:.2f})"
        tuned_stats = strategies[tuned_key]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("OOF-Optimal Threshold", f"{optimal_threshold:.2f}")
        c2.metric("Targeted (Holdout)", f"{tuned_stats['targeted']:,} ({tuned_stats['target_rate'] * 100:.1f}%)")
        c3.metric("Net Benefit (Holdout)", f"${tuned_stats['net_benefit']:,.0f}")
        c4.metric("ROI", f"{tuned_stats['roi_pct']:.1f}%")

        table_rows = []
        for label, stats in strategies.items():
            table_rows.append(
                {
                    "Strategy": label,
                    "Targeted": f"{stats['targeted']:,} ({stats['target_rate'] * 100:.1f}%)",
                    "Recall": f"{stats['recall']:.3f}",
                    "Precision": f"{stats['precision']:.3f}",
                    "F1": f"{stats['f1']:.3f}",
                    "Campaign Cost": f"${stats['campaign_cost']:,.0f}",
                    "Gross Savings": f"${stats['gross_savings']:,.0f}",
                    "Net Benefit": f"${stats['net_benefit']:,.0f}",
                    "ROI": f"{stats['roi_pct']:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        fig_roi = plot_roi_curve(oof_curve, holdout_curve, optimal_threshold)
        st.pyplot(fig_roi, clear_figure=True)

        st.caption(
            f"Economics applied: Offer Cost = ${offer_cost:.2f}, Churn Loss = ${churn_loss:.2f}, "
            f"Save Rate = {save_rate * 100:.0f}% on untouched holdout (n = {len(X_test):,})."
        )


if __name__ == "__main__":
    main()
