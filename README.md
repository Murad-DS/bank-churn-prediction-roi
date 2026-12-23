**English** | [Русский](README.ru.md) | [Azərbaycan dili](README.az.md)

# Bank Customer Churn Prediction & Retention ROI

**Live Demo:** [Open interactive Streamlit dashboard](https://bank-churn-prediction-murad-raiz.streamlit.app/)

This project predicts which bank credit card customers are likely to leave (churn), explains the main reasons behind each prediction using SHAP, and checks whether a targeted retention campaign actually makes money. It also includes an interactive Streamlit dashboard so non-technical users can explore customer risk and test different campaign budgets.

The dataset is Kaggle's `BankChurners.csv` (10,127 customers, ~16.1% churn rate).

## Business Problem

When a bank loses a customer, it loses future revenue from card usage and fees. On the other hand, sending retention offers (cashback, discounts, or personal calls) to every customer wastes budget on people who were never going to leave.

The goal of this project is to answer three practical questions:
1. **Who** is likely to stop using their credit card?
2. **Why** are they at risk?
3. **Who is worth contacting** so that the retention campaign brings a positive return (ROI)?

## Key Findings from the Data (EDA)

Before training any models, I explored the dataset in `notebooks/01_eda.ipynb`:

- **Dataset size and quality:** 10,127 customers, 0 missing values, and 16.1% churn (1,627 attrited vs 8,500 active customers). Because the classes are imbalanced, accuracy alone is not a good metric.
- **Data leakage caught early:** The raw CSV includes two precomputed `Naive_Bayes_Classifier_*` columns derived from the target, plus a customer ID (`CLIENTNUM`). Leaving those columns in gives a fake ~99% accuracy. `src/preprocessing.py` removes them right at the start and runs an automated check to make sure they are gone.
- **Clear behavioral signals of churn:**
  - Churned customers made fewer transactions (median **43** vs **71**) and spent less (median **$2,329** vs **$4,100**).
  - **54.9%** of churned customers had a **$0** revolving balance, compared to **18.6%** of active customers.
  - Contacting support frequently was a strong warning sign: churn rose from **1.8%** (0 contacts) to **20.2%** (3 contacts), **33.5%** (5 contacts), and **100%** for customers with 6 contacts (54 out of 54).
  - A drop in transaction activity from Q4 to Q1 (`Total_Ct_Chng_Q4_Q1`) and months of inactivity (`Months_Inactive_12_mon`) were also linked to higher churn.

## How the Problem Is Solved

1. **Preprocessing and feature engineering (`src/preprocessing.py`):** Drops the leakage columns and ID, keeps `"Unknown"` category values as-is instead of guessing them, and adds simple behavioral features:
   - `avg_trans_amt`: average transaction size
   - `trans_per_month_tenure`: transactions per month as a customer
   - `is_zero_revolving_bal`: flag for customers with zero revolving balance
   - `inactive_months_ratio`: kept in the cleaned file for analysis only (dropped from model training because it is an exact copy of `Months_Inactive_12_mon`)
2. **Model training and comparison (`src/train.py`):** Splits the data into a stratified 80/20 train/test split (`8,101` train / `2,026` untouched test set). Models are compared with 5-fold cross-validation on the training set using balanced class weights: a simple baseline (`Logistic Regression`) vs two gradient boosting models (`LightGBM` and `CatBoost`).
3. **Threshold tuning and explanations (`src/evaluate.py`):** Picks a probability cutoff that maximizes expected profit on out-of-fold predictions, checks the final numbers on the untouched test set, and generates SHAP charts to explain the model.
4. **Interactive dashboard (`app.py`):** A Streamlit app with two tabs: inspecting an individual customer (or entering values manually) with risk level (`Low / Medium / High`), top 3 risk reasons, and a suggested retention action; plus an ROI simulator where you can change campaign costs and save rate.

## Model Results

Because only 16.1% of customers churn, I focused on **PR-AUC** (how well the model separates churners from active customers under imbalance) and **Recall** (how many real churners we catch).

5-fold cross-validation results on the training set (`n = 8,101`):

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression (baseline) | 0.783 | 0.939 | 0.858 | 0.554 | 0.673 |
| LightGBM | 0.972 | 0.994 | 0.921 | 0.914 | 0.917 |
| CatBoost *(selected)* | 0.972 | 0.994 | 0.936 | 0.898 | 0.916 |

`CatBoost` was chosen as the final model because it had slightly higher Recall and more stable scores across folds.

On the untouched test set (`n = 2,026`, including `325` churners), CatBoost achieved:
- **PR-AUC:** `0.970`
- **ROC-AUC:** `0.994`

## Business Impact (Retention ROI)

To translate model scores into money, I used simple example campaign assumptions:
- Offer cost: **$50** per contacted customer
- Loss if a customer leaves: **$500**
- Save rate: **30%** of contacted real churners stay

The best threshold found on cross-validation predictions was **0.415**. Here is how different strategies compare on the test set (`n = 2,026`):

| Strategy | Customers Contacted | Recall | Campaign Cost | Net Benefit | ROI |
| --- | --- | --- | --- | --- | --- |
| Do nothing | 0 (0.0%) | 0.0% | $0 | $0 | 0.0% |
| Contact everyone (`thr = 0.00`) | 2,026 (100.0%) | 100.0% | $101,300 | -$52,550 | -51.9% |
| Model @ default (`thr = 0.50`) | 329 (16.2%) | 90.8% | $16,450 | +$27,800 | 169.0% |
| Model @ tuned (`thr = 0.415`) | 350 (17.3%) | 92.3% | $17,500 | +$27,500 | 157.1% |

*Note:* Both `0.415` and `0.50` give almost the same net profit because the model separates the two groups very well. Threshold `0.415` catches a few more at-risk customers (92.3% vs 90.8%) at a slightly higher campaign cost.

![Retention Net Benefit vs Threshold](reports/figures/threshold_roi_curve.png)

## Why Customers Leave (SHAP Explainability)

Using SHAP on the test set, the top 5 drivers of churn predictions are:
1. `Total_Trans_Ct` — total number of transactions (fewer transactions increase risk)
2. `Total_Trans_Amt` — total spending amount
3. `Total_Revolving_Bal` — revolving balance (a $0 balance is a strong risk sign)
4. `avg_trans_amt` — average transaction size (engineered feature)
5. `Total_Ct_Chng_Q4_Q1` — change in transaction count between Q4 and Q1

![Global SHAP Summary](reports/figures/shap_summary.png)

The model also explains individual predictions, so a retention manager can see why one specific customer was flagged:

![Individual High-Risk Customer Explanation](reports/figures/shap_individual_high_risk.png)

## Value for the Business

- **Saves campaign budget:** Contacting ~17% of customers instead of 100% turns a **-$52,550** loss into roughly **+$27,500 to +$27,800** in net benefit on the test set.
- **Catches most churners early:** Identifies over **90%** of customers who actually leave.
- **Actionable explanations:** Instead of sending the same generic discount to everyone, SHAP highlights each customer's top risk factors (for example, low card activity or frequent support calls) so offers can match the problem.
- **Easy to use:** The Streamlit dashboard lets business users explore customers and test different cost assumptions without writing code.

## Project Structure

```text
.
├── data/
│   ├── raw/                  # Raw BankChurners.csv (ignored by git)
│   └── processed/            # Cleaned data after preprocessing (ignored by git)
├── models/                   # Saved model and evaluation metrics (ignored by git)
├── notebooks/
│   └── 01_eda.ipynb          # Exploratory data analysis
├── reports/
│   └── figures/              # ROI and SHAP plots
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Leakage removal and feature engineering
│   ├── train.py              # Cross-validation and model comparison
│   └── evaluate.py           # Threshold tuning and SHAP plots
├── app.py                    # Interactive Streamlit dashboard
├── requirements.txt          # App and training dependencies
├── requirements-dev.txt      # Extra packages for running the EDA notebook
├── .gitignore
├── LICENSE
├── README.md                 # English documentation
├── README.ru.md              # Russian documentation
└── README.az.md              # Azerbaijani documentation
```

## How to Run

1. Create and activate a virtual environment (Python 3.12), then install dependencies:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
2. **Quick demo (no Kaggle download needed):** launch the Streamlit dashboard right away. If local files in `models/` are missing, the app automatically downloads the pretrained demo artifacts from GitHub Release `v1.0.0` (verified with SHA-256):
   ```bash
   streamlit run app.py
   ```
3. **Full pipeline from scratch:** place `BankChurners.csv` into `data/raw/BankChurners.csv` and run:
   ```bash
   python -m src.preprocessing
   python -m src.train
   python -m src.evaluate --offer-cost 50 --churn-loss 500 --save-rate 0.30
   ```
4. Optional — install notebook dependencies and open the EDA notebook:
   ```bash
   pip install -r requirements-dev.txt
   jupyter lab notebooks/01_eda.ipynb
   ```
