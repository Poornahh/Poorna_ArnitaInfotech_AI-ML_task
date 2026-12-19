# Loan Approval Prediction

Predicts whether a loan application is approved from applicant income, CIBIL (credit) score, assets and demographic features. Compares **Logistic Regression**, **Random Forest** and **XGBoost**.

Dataset: [Loan Approval Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)

## Setup
```bash
pip install -r requirements.txt
```
Download `loan_approval_dataset.csv` from Kaggle and place it in this folder.

## Run
```bash
python loan_approval_prediction.py
# or with a custom path
python loan_approval_prediction.py path/to/loan_approval_dataset.csv
```

## Pipeline
1. Clean data (strip whitespace, encode target and categorical columns)
2. Feature engineering (total assets, loan-to-income, loan-to-assets, repayment ratios)
3. EDA plots
4. Stratified 80/20 train-test split
5. Hyperparameter tuning with 5-fold CV (ROC-AUC)
6. Evaluation: accuracy, precision, recall, F1, ROC-AUC
7. Feature importance comparison and sample prediction

## Outputs
`model_comparison.csv`, `eda_plots.png`, `correlation_heatmap.png`, `roc_curves.png`, `confusion_matrices.png`, `feature_importance.png`
## Results (hold-out test set)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.939 | 0.950 | 0.984 |
| Random Forest | 0.999 | 0.999 | 1.000 |
| XGBoost | 0.999 | 0.999 | 1.000 |

Tree-based models clearly outperform Logistic Regression, because the approval decision depends on non-linear thresholds (mainly CIBIL score and loan-to-income ratio). The near-perfect scores likely reflect the dataset's synthetic, rule-based structure; real-world loan data is noisier and would score lower.

![ROC curves](roc_curves.png)
![Feature importance](feature_importance.png)
