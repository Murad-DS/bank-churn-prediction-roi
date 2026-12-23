from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Attrition_Flag"
PROCESSED_TARGET_COL = "churn"
TARGET_MAPPING = {
    "Existing Customer": 0,
    "Attrited Customer": 1,
}

ID_COL = "CLIENTNUM"
LEAKAGE_PREFIX = "Naive_Bayes_Classifier_"

CATEGORICAL_COLS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]

RAW_NUMERIC_COLS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

ENGINEERED_COLS = [
    "avg_trans_amt",
    "trans_per_month_tenure",
    "inactive_months_ratio",
    "is_zero_revolving_bal",
]

# Exact linear duplicate (r = 1.0) of Months_Inactive_12_mon; kept in the processed CSV
# for EDA/reporting, excluded from model inputs by default to avoid split SHAP attribution.
REDUNDANT_MODEL_COLS = ["inactive_months_ratio"]
MODEL_NUMERIC_COLS = [
    col for col in RAW_NUMERIC_COLS + ENGINEERED_COLS if col not in REDUNDANT_MODEL_COLS
]


def load_raw_data(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {file_path}")
    return pd.read_csv(file_path)


def drop_leakage_and_id(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    leakage_cols = [
        col
        for col in df.columns
        if col.startswith(LEAKAGE_PREFIX) or "naive_bayes" in col.lower()
    ]
    cols_to_drop = leakage_cols.copy()
    if ID_COL in df.columns:
        cols_to_drop.append(ID_COL)

    cleaned = df.drop(columns=cols_to_drop).copy()

    remaining_leakage = [
        col for col in cleaned.columns if "naive_bayes" in col.lower()
    ]
    if remaining_leakage or ID_COL in cleaned.columns:
        raise RuntimeError(
            f"Leakage/ID columns remained after drop: {remaining_leakage}, "
            f"id_present={ID_COL in cleaned.columns}"
        )

    return cleaned, cols_to_drop


def encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET_COL not in df.columns:
        raise KeyError(f"Target column '{TARGET_COL}' not found in dataset.")

    unique_values = set(df[TARGET_COL].dropna().unique())
    unexpected = unique_values - set(TARGET_MAPPING.keys())
    if unexpected or df[TARGET_COL].isna().any():
        raise ValueError(
            f"Unexpected or missing values in '{TARGET_COL}': "
            f"unexpected={sorted(unexpected)}, nulls={int(df[TARGET_COL].isna().sum())}"
        )

    y = df[TARGET_COL].map(TARGET_MAPPING).astype(int)
    y.name = PROCESSED_TARGET_COL
    X = df.drop(columns=[TARGET_COL]).copy()
    return X, y


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    featured = df.copy()

    # Guard against zero denominators during single-row inference or edge inputs.
    featured["avg_trans_amt"] = np.where(
        featured["Total_Trans_Ct"] > 0,
        featured["Total_Trans_Amt"] / featured["Total_Trans_Ct"],
        0.0,
    )
    featured["trans_per_month_tenure"] = np.where(
        featured["Months_on_book"] > 0,
        featured["Total_Trans_Ct"] / featured["Months_on_book"],
        0.0,
    )
    featured["inactive_months_ratio"] = featured["Months_Inactive_12_mon"] / 12.0
    featured["is_zero_revolving_bal"] = (featured["Total_Revolving_Bal"] == 0).astype(int)

    return featured


def build_preprocessor(
    scale_numeric: bool = False,
    drop_redundant: bool = True,
) -> ColumnTransformer:
    # Returned unfitted so CV pipelines fit scaling/encoding strictly on train folds.
    # "Unknown" in Education_Level, Income_Category, and Marital_Status is kept as
    # an explicit category rather than imputed.
    numeric_cols = (
        MODEL_NUMERIC_COLS if drop_redundant else RAW_NUMERIC_COLS + ENGINEERED_COLS
    )
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )


def get_clean_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return [
        name.removeprefix("num__").removeprefix("cat__")
        for name in preprocessor.get_feature_names_out()
    ]


def prepare_dataset(
    raw_path: str | Path,
    output_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    df = load_raw_data(raw_path)
    df, _ = drop_leakage_and_id(df)
    X, y = encode_target(df)
    X = add_features(X)

    expected_cols = RAW_NUMERIC_COLS + CATEGORICAL_COLS + ENGINEERED_COLS
    missing_cols = [col for col in expected_cols if col not in X.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns after preprocessing: {missing_cols}")

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        X.assign(**{PROCESSED_TARGET_COL: y}).to_csv(out_path, index=False)

    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean BankChurners dataset, remove leakage columns, and add features."
    )
    parser.add_argument(
        "--input",
        default="data/raw/BankChurners.csv",
        help="Path to raw BankChurners.csv file.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/bank_churners_clean.csv",
        help="Path to save the cleaned dataset CSV.",
    )
    args = parser.parse_args()

    raw_df = load_raw_data(args.input)
    _, dropped_cols = drop_leakage_and_id(raw_df)
    X, y = prepare_dataset(args.input, args.output)

    churn_count = int(y.sum())
    churn_rate = churn_count / len(y) * 100
    null_count = int(X.isna().sum().sum() + y.isna().sum())

    print(f"Loaded raw data: {raw_df.shape}")
    print(f"Dropped columns ({len(dropped_cols)}): {dropped_cols}")
    print(f"Processed features: {X.shape}")
    print(f"Target churn: {churn_count}/{len(y)} ({churn_rate:.2f}%)")
    print(f"Total nulls: {null_count}")
    print(f"Saved processed dataset to: {args.output}")


if __name__ == "__main__":
    main()
