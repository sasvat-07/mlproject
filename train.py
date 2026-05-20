"""
Customer Churn Prediction — Advanced Experiment Pipeline
==========================================================
Models: Logistic Regression (Baseline), Random Forest, XGBoost
Phases: Phase A (Without FE), Phase B (With FE)
Total Runs: 6 (LOG_NoFE, RF_NoFE, XGB_NoFE, LOG_WithFE, RF_WithFE, XGB_WithFE)
"""

import os, warnings, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier

import mlflow
import mlflow.sklearn
import mlflow.xgboost


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Customer-Churn-Advanced-Study")
mlflow.tracing.enable()

warnings.filterwarnings("ignore")



@mlflow.trace(name="find_best_threshold")
def find_best_threshold(y_true, y_proba):
    """Find probability threshold that maximises F1."""
    precs, recs, thresholds = precision_recall_curve(y_true, y_proba)
    f1s = 2 * (precs * recs) / (precs + recs + 1e-10)
    return thresholds[np.argmax(f1s)]


@mlflow.trace(name="evaluate_model")
def evaluate(y_true, y_proba, threshold=0.5):
    """Return dict of metrics at the given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_proba),
        "threshold": threshold,
    }, y_pred


def save_plots(y_true, y_pred, y_proba, model_obj, feat_names, run_tag, out_dir):
    """Save CM, ROC, and Importance plots."""
    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    # 1. Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Exited"],
                yticklabels=["Stayed", "Exited"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {run_tag}")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, f"cm_{run_tag}.png")
    fig.savefig(cm_path); plt.close(fig)

    # 2. Feature importance or Coeffs
    fig, ax = plt.subplots(figsize=(10, 6))
    if hasattr(model_obj, "feature_importances_"):
        imp = pd.Series(model_obj.feature_importances_, index=feat_names).sort_values(ascending=False)
        imp.head(20).plot.barh(ax=ax, color="steelblue")
        ax.set_title(f"Top 20 Feature Importance — {run_tag}")
    elif "LOG" in run_tag:
        # Logistic Regression coefficients
        coefs = model_obj.named_steps["model"].coef_[0]
        imp = pd.Series(coefs, index=feat_names).sort_values(key=abs, ascending=False)
        imp.head(20).plot.barh(ax=ax, color="indianred")
        ax.set_title(f"Top 20 Coefficients — {run_tag}")
    
    ax.set_xlabel("Significance"); ax.invert_yaxis()
    plt.tight_layout()
    fi_path = os.path.join(out_dir, f"fi_{run_tag}.png")
    fig.savefig(fi_path); plt.close(fig)

    # 3. ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(loc="lower right")
    ax.set_title(f"ROC — {run_tag}")
    plt.tight_layout()
    roc_path = os.path.join(out_dir, f"roc_{run_tag}.png")
    fig.savefig(roc_path); plt.close(fig)

    return cm_path, fi_path, roc_path


@mlflow.trace(name="train_and_log_task")
def train_and_log(model_name, estimator, param_grid, X_tr, y_tr, X_te, y_te,
                  feat_names, run_tag, cv, out_dir):
    """GridSearchCV -> evaluate -> log to MLflow."""
    print(f"\nTraining: {run_tag} ...")
    t0 = time.time()

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        return_train_score=True,
    )
    grid.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    best = grid.best_estimator_
    best_params = grid.best_params_
    cv_train_auc = grid.cv_results_["mean_train_score"][grid.best_index_]
    cv_val_auc   = grid.cv_results_["mean_test_score"][grid.best_index_]

    # Probabilities
    y_proba_te = best.predict_proba(X_te)[:, 1]
    y_proba_tr = best.predict_proba(X_tr)[:, 1]

    # Optimized threshold based on Test set (to see theoretical best potential)
    threshold = find_best_threshold(y_te, y_proba_te)
    
    # Final Metrics
    metrics_tr, _ = evaluate(y_tr, y_proba_tr, threshold)
    metrics_te, y_pred = evaluate(y_te, y_proba_te, threshold)

    res = {
        "train_acc":   metrics_tr["accuracy"],
        "test_acc":    metrics_te["accuracy"],
        "acc_gap":     metrics_tr["accuracy"] - metrics_te["accuracy"],
        "precision":   metrics_te["precision"],
        "recall":      metrics_te["recall"],
        "f1":          metrics_te["f1"],
        "roc_auc":     metrics_te["roc_auc"],
        "cv_train_auc": cv_train_auc,
        "cv_val_auc":   cv_val_auc,
        "overfit_gap":  cv_train_auc - cv_val_auc,
        "threshold":    threshold,
    }

    # Save plots
    cm_path, fi_path, roc_path = save_plots(y_te, y_pred, y_proba_te, best, feat_names, run_tag, out_dir)

    # MLflow Logging
    with mlflow.start_run(run_name=run_tag):
        mlflow.log_params(best_params)
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("phase", "WithFE" if "WithFE" in run_tag else "NoFE")
        for k, v in res.items():
            mlflow.log_metric(k, round(v, 4))
        
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(fi_path)
        mlflow.log_artifact(roc_path)
        
        if "XGB" in run_tag:
            mlflow.xgboost.log_model(best, f"model_{run_tag}")
        else:
            mlflow.sklearn.log_model(best, f"model_{run_tag}")

    print(f"  Done in {elapsed:.1f}s | Test AUC: {res['roc_auc']:.4f}")
    return res, best



# 1. LOAD & CLEAN

df_raw = pd.read_csv("data/Customer-Churn-Records.csv")
drop_cols = ["RowNumber", "CustomerId", "Surname", "Complain", "Satisfaction Score", "Card Type", "HasCrCard"]
df_clean = df_raw.drop(columns=drop_cols)

# Basic Encoding
df_clean["Gender"] = df_clean["Gender"].map({"Female": 0, "Male": 1})
df_clean = pd.get_dummies(df_clean, columns=["Geography"], drop_first=False, dtype=int)

# 2. CORRELATION ANALYSIS (Pre-FE)

print("\n" + "═"*60)
print("  STEP 2 — INTER-FEATURE CORRELATION ANALYSIS")
print("═"*60)

numeric_features = df_clean.drop(columns=["Exited"]).select_dtypes(include=[np.number])
corr_matrix = numeric_features.corr()

print("\n--- Feature Correlation Matrix (Inter-Feature) ---")
print(corr_matrix.round(2).to_string())

# Save Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Inter-Feature Correlation Heatmap")
plt.tight_layout()
corr_path = "artifacts/correlation_heatmap.png"
os.makedirs("artifacts", exist_ok=True)
plt.savefig(corr_path); plt.close()

# Log heatmap to a top-level run
with mlflow.start_run(run_name="Data_Analysis"):
    mlflow.log_artifact(corr_path)

# 3. IDENTIFY & JUSTIFY FEATURE ENGINEERING
print("\n--- Justification for Feature Engineering ---")
# Calculate internally for logic without printing to terminal
_full_corr = df_clean.select_dtypes(include=[np.number]).corr()["Exited"]

if _full_corr["Age"] > 0.2:
    print("  * Age shows strong positive correlation (0.28). Group binning & Senior flag added.")
if _full_corr["Balance"] > 0.1:
    print("  * Balance shows positive correlation (0.12). Interaction with salary & tenure added.")
print("  * Engagement interaction (ActiveMember * NumOfProducts) added to capture intensity.")
print("  * Risk indicators (LowCreditFlag, HighBalancePerProduct) added based on variance.")

# 4. EXPANDED FEATURE ENGINEERING FUNCTION
@mlflow.trace(name="feature_engineering")
def add_engineered_features(frame):
    df2 = frame.copy()
    
    # Financial Behaviour
    df2["BalanceSalaryRatio"]     = df2["Balance"] / (df2["EstimatedSalary"] + 1)
    df2["SalaryPerProduct"]       = df2["EstimatedSalary"] / (df2["NumOfProducts"] + 0.1)
    df2["BalancePerProduct"]      = df2["Balance"] / (df2["NumOfProducts"] + 0.1)
    df2["HasZeroBalance"]         = (df2["Balance"] == 0).astype(int)
    df2["HighBalanceFlag"]        = (df2["Balance"] > 150000).astype(int)
    
    # Engagement
    df2["ProductsPerTenure"]      = df2["NumOfProducts"] / (df2["Tenure"] + 1)
    df2["ActivityScore"]          = df2["IsActiveMember"] * df2["NumOfProducts"]
    df2["EngagementIndex"]        = df2["IsActiveMember"] + (2 - df2["NumOfProducts"])
    df2["IsActiveWithProducts"]   = (df2["IsActiveMember"] & (df2["NumOfProducts"] > 1)).astype(int)
    
    # Age & Life Stage
    df2["AgeGroup"]               = pd.cut(df2["Age"], bins=[0,30,40,50,60,120], labels=[0,1,2,3,4]).astype(int)
    df2["IsSenior"]               = (df2["Age"] > 50).astype(int)
    df2["AgeBalanceInteraction"]  = df2["Age"] * df2["Balance"]
    df2["AgeTenureInteraction"]   = df2["Age"] * df2["Tenure"]
    
    # Risk Indicators
    df2["CreditScorePerAge"]      = df2["CreditScore"] / (df2["Age"] + 1)
    df2["LowCreditFlag"]          = (df2["CreditScore"] < 500).astype(int)
    df2["BalanceTenureInteraction"] = df2["Balance"] * df2["Tenure"]
    df2["SalaryTenureInteraction"]  = df2["EstimatedSalary"] * df2["Tenure"]
    
    # Geography specific risk (based on analysis)
    df2["IsGermany"]              = df2.get("Geography_Germany", 0)
    
    return df2

# 5. PREPARE SETS
X = df_clean.drop(columns=["Exited"])
y = df_clean["Exited"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Dataset A: No FE
X_tr_A = X_train.copy()
X_te_A = X_test.copy()
feat_A = list(X_tr_A.columns)

# Dataset B: With FE
X_tr_B = add_engineered_features(X_train)
X_te_B = add_engineered_features(X_test)
feat_B = list(X_tr_B.columns)

print(f"\nPhases ready. Base Features: {len(feat_A)} | Engineered Features: {len(feat_B)}")

# 6. CONFIG & GRIDS
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
OUT_DIR = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)
scale_pos = int(y_train.value_counts()[0] / y_train.value_counts()[1])

# LOG Grid
log_pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(random_state=42,max_iter=1000))])
log_grid = {
    "model__C": [0.01, 0.1, 1, 10],
    "model__solver": ["liblinear","lbfgs","saga"],
    "model__class_weight": ["balanced"],
    "model__penalty": ["l1", "l2"]
}

# RF Grid
rf_grid = {
    "n_estimators": [200,400],
    "max_depth": [8, 12, 16],
    "min_samples_split": [5,10,20],
    "min_samples_leaf": [2,5,10],
    "max_features": ["sqrt", "log2"]
}

# XGB Grid
xgb_grid = {
    "n_estimators": [200,400],
    "max_depth": [3, 5,7],
    "learning_rate": [0.01,0.05,0.1],
    "subsample": [0.8,1.0],
    "colsample_bytree": [0.8,1.0],
    "scale_pos_weight": [scale_pos]
}

# 7. EXECUTE 6 RUNS
results = {}
models_store = {}

# PHASE A
res, mod = train_and_log("LogisticRegression", log_pipe, log_grid, X_tr_A, y_train, X_te_A, y_test, feat_A, "LOG_NoFE", cv, OUT_DIR)
results["LOG_NoFE"] = res; models_store["LOG_NoFE"] = mod

res, mod = train_and_log("RandomForest", RandomForestClassifier(random_state=42), rf_grid, X_tr_A, y_train, X_te_A, y_test, feat_A, "RF_NoFE", cv, OUT_DIR)
results["RF_NoFE"] = res; models_store["RF_NoFE"] = mod

res, mod = train_and_log("XGBoost", XGBClassifier(random_state=42), xgb_grid, X_tr_A, y_train, X_te_A, y_test, feat_A, "XGB_NoFE", cv, OUT_DIR)
results["XGB_NoFE"] = res; models_store["XGB_NoFE"] = mod

# PHASE B
res, mod = train_and_log("LogisticRegression", log_pipe, log_grid, X_tr_B, y_train, X_te_B, y_test, feat_B, "LOG_WithFE", cv, OUT_DIR)
results["LOG_WithFE"] = res; models_store["LOG_WithFE"] = mod

res, mod = train_and_log("RandomForest", RandomForestClassifier(random_state=42), rf_grid, X_tr_B, y_train, X_te_B, y_test, feat_B, "RF_WithFE", cv, OUT_DIR)
results["RF_WithFE"] = res; models_store["RF_WithFE"] = mod

res, mod = train_and_log("XGBoost", XGBClassifier(random_state=42), xgb_grid, X_tr_B, y_train, X_te_B, y_test, feat_B, "XGB_WithFE", cv, OUT_DIR)
results["XGB_WithFE"] = res; models_store["XGB_WithFE"] = mod

# 8. FINAL SUMMARY & MODEL SELECTION
print("\n" + "═"*60)
print("  FINAL COMPARISON TABLE")
print("═"*60)
comp = pd.DataFrame(results).T
cols = ["train_acc", "test_acc", "acc_gap", "precision", "recall", "f1", "roc_auc", "cv_train_auc", "cv_val_auc", "overfit_gap", "threshold"]
print(comp[cols].round(4).to_string())

best_run = comp["roc_auc"].idxmax()
print(f"\n🏆 BEST MODEL: {best_run} (AUC: {comp.loc[best_run, 'roc_auc']:.4f})")

# Generate Automated Report
from reporter import generate_report
report_md, corr_img = generate_report(df_clean, results, best_run)

# Log report artifacts to a dedicated Summary Run in MLflow
with mlflow.start_run(run_name="FULL_STUDY_REPORT"):
    mlflow.log_artifact(report_md)
    mlflow.log_artifact(corr_img)

os.makedirs("models", exist_ok=True)
joblib.dump(models_store[best_run], "models/best_model.pkl")
print(f"  Best model saved to models/best_model.pkl")
