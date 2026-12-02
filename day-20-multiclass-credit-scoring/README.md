# Day 20: Multi-Class Credit Score Bracket Classification (Phase 1 Finale)

## Executive Summary
Real-world financial bureau exports are notoriously messy—combining corrupted string suffixes, impossible numeric outliers, and repeated monthly snapshots of the same customers. Concluding **Phase 1 (Supervised Learning & Business Tabular Data)**, this project builds a strictly leak-free multi-class classification pipeline (`Poor`, `Standard`, `Good`) across `100,000` monthly credit records (`12,500` unique customers), combining regex telemetry sanitization, **GroupShuffleSplit by `Customer_ID`**, **LightGBM multi-class modeling**, and **multi-class SHAP explainability**.

## Business Problem
Consumer lenders categorize applicants into discrete credit tiers (`Poor`, `Standard`, `Good`) to automate credit-limit assignment and risk-adjusted pricing. However, evaluating models with a naive random split leaks the same individual's profile across training and testing folds. The objectives of this project are to:
1. Audit and sanitize heavily corrupted financial strings (`"_"`, `"!@9#%8"`, `"_______"`, `"22 Years and 1 Months"`) and impossible outliers (`Age = 8698`).
2. Enforce **zero customer-level leakage** via `GroupShuffleSplit` on `Customer_ID` so the model generalizes to completely unseen applicants.
3. Maximize **Macro F1-Score** and minimize **Multi-Class LogLoss** across all three brackets.

## Dataset Overview & Key EDA Findings (Before Cleaning)
* **Source**: [Credit Score Classification (`parisrohan/credit-score-classification` on Kaggle)](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) (`train.csv`)
* **Raw Dimensions**: 100,000 monthly records (`12,500` unique `Customer_ID`s × `8` consecutive months) across 28 attributes.
* **Target Distribution**: `Standard` (`~53.17%`), `Poor` (`~28.99%`), `Good` (`~17.83%`).
* **Critical EDA Discoveries**:
  1. **Customer-Level Panel Leakage Risk**: Each `Customer_ID` appears 8 times; random splitting leaks static customer attributes (`Annual_Income`, `Occupation`, `Credit_History_Age`) between train and test sets.
  2. **Corrupted Strings & Underscore Artifacts**: Numeric columns (`Annual_Income`, `Age`, `Outstanding_Debt`, `Monthly_Balance`) contain trailing underscores (`"2985_"`), while `Occupation` (`"_______"`), `Credit_Mix` (`"_"`), and `Payment_Behaviour` (`"!@9#%8"`) contain sentinel garbage strings.
  3. **Impossible Numeric Outliers**: Uncovered extreme data-entry corruptions such as `Age` up to `8,698` or negative values (`-500`), negative bank accounts, and `Delay_from_due_date < 0`.

## Methodology & Architecture
1. **Evidence-Based Sanitization**: Stripped underscores, converted sentinel garbage strings to `np.nan`, regex-parsed `Credit_History_Age` into total months, nullified impossible range outliers, and dropped PII (`ID`, `Name`, `SSN`, `Month`).
2. **Financial Feature Engineering**:
   * `debt_to_income_ratio`, `emi_to_salary_ratio`, & `invest_to_salary_ratio`: Measures debt serviceability and savings buffer relative to income.
   * `loan_types_count` & `total_credit_accounts`: Captures credit portfolio complexity.
3. **Customer-Grouped Benchmarking**: Benchmarked `Multinomial Logistic Regression` against `LGBMClassifier(objective="multiclass")` using a strict `80/20 GroupShuffleSplit` on `Customer_ID` (`0` overlapping customers).

## Key Results & Evaluation Metrics (Unseen Customers Test Set: 20,000 Rows)

| Model | Macro F1 (Primary) | Weighted F1 | Accuracy | Multi-Class LogLoss |
| :--- | :--- | :--- | :--- | :--- |
| **Multinomial Logistic Regression (Baseline)** | 0.6492 | 0.6566 | 0.6539 | 0.8239 |
| **LightGBM Multi-Class (Customer-Grouped)** | **0.6695** | **0.6931** | **0.6934** | **0.6781** |

### Validation Leakage Audit: Customer-Grouped Split vs. Naive Random Split (LightGBM)

| Validation Strategy | Macro F1 | Weighted F1 | Accuracy | Multi-Class LogLoss |
| :--- | :--- | :--- | :--- | :--- |
| **Strict `GroupShuffleSplit` (Unseen Customers)** | 0.6695 | 0.6931 | 0.6934 | 0.6781 |
| **Naive Random Split (Customer_ID Leakage)** | 0.7560 | 0.7705 | 0.7704 | 0.5588 |

*Key Insight*: Splitting randomly across 8-month customer panels artificially inflates Macro F1 by **+8.65 points** because tree splits memorize customer-specific income and debt fingerprints across train and test folds.

## Business Impact & FinTech Underwriting Insights
1. **Honest Generalization for New Applicants**: Enforcing `GroupShuffleSplit` measures true out-of-customer performance rather than memorization of repeated `Customer_ID` profiles.
2. **Interpretable Tier Drivers**: Multi-class SHAP confirms `Outstanding_Debt`, `Interest_Rate`, `Credit_Mix`, `Delay_from_due_date`, and `Credit_History_Months` as the strongest discriminators across `Poor`, `Standard`, and `Good` brackets.

## How to Run
1. Download `train.csv` from [Kaggle Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) and place it in `data/raw/`.
2. Install dependencies and execute the notebook:
   ```bash
   pip install -r requirements.txt
   jupyter notebook src/notebook.ipynb