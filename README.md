# Customer Segmentation Loan Analysis

## Overview
- **Goal:** explore loan application data and build a baseline classifier that predicts loan approval.
- **Data:** `loan_data.csv` containing 598 records with demographics and loan status.
- **Workflow:** exploratory data analysis, outlier handling with IQR, label encoding, class rebalancing with RandomOverSampler, and SVC modeling.

## Repository Structure
- `new.ipynb` – main notebook with EDA, preprocessing, and modeling steps.
- `loan_data.csv` – dataset used throughout the notebook.

## Notebook Highlights
- **EDA:** distribution plots, boxplots, and categorical breakdowns to understand loan patterns.
- **Outlier Treatment:** IQR-based filtering for `ApplicantIncome` and `LoanAmount` with before/after visualizations.
- **Preprocessing:** label encoding of categorical features and feature scaling via `StandardScaler`.
- **Rebalancing:** `RandomOverSampler` to address class imbalance.
- **Modeling:** Support Vector Classifier (`rbf` kernel) evaluated using ROC AUC, confusion matrix, and classification report.

## Key Results
- Training ROC AUC: ~0.67
- Validation ROC AUC: ~0.57
- Validation accuracy: ~0.62
- Performance indicates limited predictive power; feature set and model choice leave room for improvement.

## How to Reproduce
1. Launch Jupyter Notebook:
   ```bash
   jupyter notebook new.ipynb
   ```
2. Run the notebook cells in order to reproduce the analysis and model training results.
