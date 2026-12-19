"""
Loan Approval Prediction
Compare Logistic Regression vs Random Forest vs XGBoost.

Dataset: https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset
Download loan_approval_dataset.csv and place it next to this script
(or pass a path:  python loan_approval_prediction.py path/to/file.csv)

Requirements: pip install pandas numpy scikit-learn xgboost matplotlib seaborn
"""
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, classification_report)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "loan_approval_dataset.csv"

# ----------------------------------------------------------------------------
# 1. LOAD & CLEAN
# ----------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()                       # raw file has leading spaces in headers
for c in df.select_dtypes("object"):
    df[c] = df[c].str.strip()                             # ' Graduate' -> 'Graduate', ' Approved' -> 'Approved'

print("Shape:", df.shape)
print(df.dtypes, "\n")
print("Missing values:\n", df.isna().sum(), "\n")
print("Target distribution:\n", df["loan_status"].value_counts(normalize=True).round(3), "\n")

df = df.drop(columns=["loan_id"], errors="ignore")
df["loan_status"] = (df["loan_status"] == "Approved").astype(int)   # 1 = Approved
df["education"] = (df["education"] == "Graduate").astype(int)
df["self_employed"] = (df["self_employed"] == "Yes").astype(int)

# ----------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ----------------------------------------------------------------------------
df["total_assets"] = (df["residential_assets_value"] + df["commercial_assets_value"]
                      + df["luxury_assets_value"] + df["bank_asset_value"])
df["loan_to_income"] = df["loan_amount"] / df["income_annum"]
df["loan_to_assets"] = df["loan_amount"] / (df["total_assets"] + 1)
df["annual_repayment"] = df["loan_amount"] / df["loan_term"]
df["repayment_to_income"] = df["annual_repayment"] / df["income_annum"]

# ----------------------------------------------------------------------------
# 3. EDA PLOTS
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.countplot(x="loan_status", data=df, ax=axes[0]); axes[0].set_title("Class balance (1 = Approved)")
sns.boxplot(x="loan_status", y="cibil_score", data=df, ax=axes[1]); axes[1].set_title("CIBIL score vs approval")
sns.boxplot(x="loan_status", y="loan_to_income", data=df, ax=axes[2]); axes[2].set_title("Loan-to-income vs approval")
plt.tight_layout(); plt.savefig("eda_plots.png", dpi=150); plt.close()

plt.figure(figsize=(11, 9))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 7})
plt.title("Correlation matrix"); plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150); plt.close()

# ----------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------------
X = df.drop(columns="loan_status")
y = df["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# Scale for Logistic Regression only (trees don't need it)
scale_cols = [c for c in X.columns if c not in ("education", "self_employed")]
lr_pre = ColumnTransformer([("scale", StandardScaler(), scale_cols)], remainder="passthrough")

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ----------------------------------------------------------------------------
# 5. MODELS + HYPERPARAMETER TUNING
# ----------------------------------------------------------------------------
searches = {
    "Logistic Regression": GridSearchCV(
        Pipeline([("pre", lr_pre),
                  ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                             random_state=RANDOM_STATE))]),
        {"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv, scoring="roc_auc", n_jobs=-1),

    "Random Forest": GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        {"n_estimators": [200, 400], "max_depth": [None, 6, 10],
         "min_samples_leaf": [1, 3, 5]},
        cv=cv, scoring="roc_auc", n_jobs=-1),

    "XGBoost": GridSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
                      scale_pos_weight=neg / pos),
        {"n_estimators": [200, 400], "max_depth": [3, 5],
         "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0],
         "colsample_bytree": [0.8, 1.0]},
        cv=cv, scoring="roc_auc", n_jobs=-1),
}

results, fitted, probas = [], {}, {}
for name, gs in searches.items():
    print(f"Tuning {name} ...")
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    fitted[name], probas[name] = best, proba
    results.append({
        "Model": name,
        "CV AUC": round(gs.best_score_, 4),
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, proba), 4),
        "Best params": gs.best_params_,
    })
    print(f"  best params: {gs.best_params_}")
    print(classification_report(y_test, pred, target_names=["Rejected", "Approved"]))

res = pd.DataFrame(results).set_index("Model")
print("\n=== MODEL COMPARISON (hold-out test set) ===")
print(res.drop(columns="Best params").to_string())
res.to_csv("model_comparison.csv")

# ----------------------------------------------------------------------------
# 6. PLOTS: ROC, CONFUSION MATRICES, FEATURE IMPORTANCE
# ----------------------------------------------------------------------------
plt.figure(figsize=(6, 5))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves"); plt.legend(); plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, fitted.items()):
    sns.heatmap(confusion_matrix(y_test, model.predict(X_test)), annot=True, fmt="d",
                cmap="Blues", ax=ax, xticklabels=["Rej", "App"], yticklabels=["Rej", "App"])
    ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("confusion_matrices.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
lr_coef = fitted["Logistic Regression"].named_steps["clf"].coef_[0]
lr_names = scale_cols + ["education", "self_employed"]   # ColumnTransformer output order
pd.Series(lr_coef, index=lr_names).sort_values().plot.barh(ax=axes[0])
axes[0].set_title("Logistic Regression coefficients (standardised)")
pd.Series(fitted["Random Forest"].feature_importances_, index=X.columns)\
    .sort_values().plot.barh(ax=axes[1]); axes[1].set_title("Random Forest importance")
pd.Series(fitted["XGBoost"].feature_importances_, index=X.columns)\
    .sort_values().plot.barh(ax=axes[2]); axes[2].set_title("XGBoost importance")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()

print("\nSaved: eda_plots.png, correlation_heatmap.png, roc_curves.png, "
      "confusion_matrices.png, feature_importance.png, model_comparison.csv")

# ----------------------------------------------------------------------------
# 7. PREDICT ON A NEW APPLICANT (example)
# ----------------------------------------------------------------------------
def predict_applicant(model, **a):
    row = pd.DataFrame([a])
    row["total_assets"] = (row.residential_assets_value + row.commercial_assets_value
                           + row.luxury_assets_value + row.bank_asset_value)
    row["loan_to_income"] = row.loan_amount / row.income_annum
    row["loan_to_assets"] = row.loan_amount / (row.total_assets + 1)
    row["annual_repayment"] = row.loan_amount / row.loan_term
    row["repayment_to_income"] = row.annual_repayment / row.income_annum
    row = row[X.columns]
    p = model.predict_proba(row)[0, 1]
    return ("Approved" if p >= 0.5 else "Rejected"), round(p, 3)

best_name = res["ROC-AUC"].idxmax()
print(f"\nBest model by test ROC-AUC: {best_name}")
print("Sample applicant ->", predict_applicant(
    fitted[best_name], no_of_dependents=2, education=1, self_employed=0,
    income_annum=7_000_000, loan_amount=15_000_000, loan_term=12, cibil_score=750,
    residential_assets_value=5_000_000, commercial_assets_value=3_000_000,
    luxury_assets_value=10_000_000, bank_asset_value=4_000_000))
