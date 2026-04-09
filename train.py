"""
Customer Churn Prediction — Full Pipeline
==========================================
Phase A: Random Forest + XGBoost WITHOUT feature engineering (baseline)
Phase B: Random Forest + XGBoost WITH feature engineering
All 4 runs logged to MLflow for direct comparison.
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
from sklearn.preprocessing import LabelEncoder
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

# ════════════════════════════════════════════════════════════
# MLFLOW SETUP (Must be at the top for Tracing)
# ════════════════════════════════════════════════════════════
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Customer-Churn-Prediction-Traces")
mlflow.tracing.enable() # Ensure tracing is active

# Explicit verification trace
with mlflow.start_run(run_name="Tracer_Check"):
    @mlflow.trace(name="verification_trace")
    def check_tracer():
        return "Tracer is working!"
    check_tracer()

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════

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


def save_plots(y_true, y_pred, y_proba, feat_imp, feat_names, run_tag, out_dir):
    """Save confusion matrix, feature importance, and ROC curve."""
    os.makedirs(out_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Exited"],
                yticklabels=["Stayed", "Exited"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {run_tag}")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, f"cm_{run_tag}.png")
    fig.savefig(cm_path); plt.close(fig)

    # Feature importance
    if feat_imp is not None:
        imp = pd.Series(feat_imp, index=feat_names).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        imp.head(15).plot.barh(ax=ax, color="steelblue")
        ax.set_xlabel("Importance"); ax.set_title(f"Feature Importance — {run_tag}")
        ax.invert_yaxis(); plt.tight_layout()
        fi_path = os.path.join(out_dir, f"fi_{run_tag}.png")
        fig.savefig(fi_path); plt.close(fig)
    else:
        fi_path = None

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"ROC — {run_tag}"); ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(out_dir, f"roc_{run_tag}.png")
    fig.savefig(roc_path); plt.close(fig)

    return cm_path, fi_path, roc_path


@mlflow.trace(name="train_and_log_task")
def train_and_log(model_name, estimator, param_grid, X_tr, y_tr, X_te, y_te,
                  feat_names, run_tag, cv, out_dir):
    """GridSearchCV → evaluate → log to MLflow. Returns metrics dict."""
    print(f"\n{'─'*50}")
    print(f"  Training: {run_tag}")
    print(f"{'─'*50}")
    t0 = time.time()

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
        return_train_score=True,
    )
    grid.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    best = grid.best_estimator_
    best_params = grid.best_params_
    best_idx = grid.best_index_
    cv_train = grid.cv_results_["mean_train_score"][best_idx]
    cv_val   = grid.cv_results_["mean_test_score"][best_idx]
    overfit_gap = cv_train - cv_val

    # Predict on test set
    y_proba = best.predict_proba(X_te)[:, 1]
    threshold = find_best_threshold(y_te, y_proba)
    metrics, y_pred = evaluate(y_te, y_proba, threshold)
    metrics["cv_train_auc"] = cv_train
    metrics["cv_val_auc"]   = cv_val
    metrics["overfit_gap"]  = overfit_gap

    print(f"  Best params  : {best_params}")
    print(f"  CV Train AUC : {cv_train:.4f}  |  CV Val AUC: {cv_val:.4f}  |  Gap: {overfit_gap:.4f}")
    print(f"  Threshold    : {threshold:.4f}")
    print(f"  Accuracy={metrics['accuracy']:.4f}  Precision={metrics['precision']:.4f}  "
          f"Recall={metrics['recall']:.4f}  F1={metrics['f1']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}")
    print(f"  Time: {elapsed:.1f}s")

    # Feature importances
    feat_imp = best.feature_importances_ if hasattr(best, "feature_importances_") else None

    # Save plots
    cm_path, fi_path, roc_path = save_plots(
        y_te, y_pred, y_proba, feat_imp, feat_names, run_tag, out_dir
    )

    # Log to MLflow
    with mlflow.start_run(run_name=run_tag):
        mlflow.log_params(best_params)
        mlflow.log_param("model", model_name)
        mlflow.log_param("feature_engineering", "Yes" if "WithFE" in run_tag else "No")
        mlflow.log_param("n_features", len(feat_names))
        mlflow.log_param("threshold", round(threshold, 4))
        for k, v in metrics.items():
            mlflow.log_metric(k, round(v, 4))
        mlflow.log_artifact(cm_path)
        if fi_path: mlflow.log_artifact(fi_path)
        mlflow.log_artifact(roc_path)
        if "XGB" in run_tag:
            mlflow.xgboost.log_model(best, f"model_{run_tag}")
        else:
            mlflow.sklearn.log_model(best, f"model_{run_tag}")

    return metrics, best


# ════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN
# ════════════════════════════════════════════════════════════
DATA_PATH = os.path.join("data", "Customer-Churn-Records.csv")
df_raw = pd.read_csv(DATA_PATH)
print("=" * 60)
print("STEP 1 — DATA LOADED")
print(f"  Shape : {df_raw.shape}")
print(f"  Target: {dict(df_raw['Exited'].value_counts())}")
print("=" * 60)

# Drop leaky / useless columns
drop_cols = ["RowNumber", "CustomerId", "Surname",
             "Complain", "Satisfaction Score", "Card Type", "HasCrCard"]
df = df_raw.drop(columns=drop_cols)
print(f"\nDropped: {drop_cols}")
print(f"  Remaining columns: {list(df.columns)}")

# ════════════════════════════════════════════════════════════
# 2. ENCODE CATEGORICALS (common to both phases)
# ════════════════════════════════════════════════════════════
# Gender → binary
df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

# Geography → one-hot
df = pd.get_dummies(df, columns=["Geography"], drop_first=False, dtype=int)

print(f"\nAfter encoding: {list(df.columns)}")

# ════════════════════════════════════════════════════════════
# 3. SPLIT (same for both phases to ensure fair comparison)
# ════════════════════════════════════════════════════════════
X = df.drop(columns=["Exited"])
y = df["Exited"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ════════════════════════════════════════════════════════════
# 4. DEFINE FEATURE-ENGINEERING FUNCTION
# ════════════════════════════════════════════════════════════
@mlflow.trace(name="feature_engineering")
def add_engineered_features(frame):
    """Add 10 engineered features. Returns a copy."""
    df2 = frame.copy()
    df2["BalanceSalaryRatio"]     = df2["Balance"] / (df2["EstimatedSalary"] + 1)
    df2["HasZeroBalance"]         = (df2["Balance"] == 0).astype(int)
    df2["AgeGroup"]               = pd.cut(df2["Age"], bins=[0,30,40,50,60,120],
                                           labels=[0,1,2,3,4]).astype(int)
    df2["TenureGroup"]            = pd.cut(df2["Tenure"], bins=[-1,2,5,8,10],
                                           labels=[0,1,2,3]).astype(int)
    df2["ProductsPerTenure"]      = df2["NumOfProducts"] / (df2["Tenure"] + 1)
    df2["CreditScorePerAge"]      = df2["CreditScore"] / (df2["Age"] + 1)
    df2["IsActiveWithCard"]       = df2["IsActiveMember"]  # HasCrCard already dropped
    df2["IsGermany"]              = df2.get("Geography_Germany", 0)
    df2["AgeBalanceInteraction"]  = df2["Age"] * df2["Balance"]
    df2["IsSenior"]               = (df2["Age"] > 50).astype(int)
    return df2

# ════════════════════════════════════════════════════════════
# 5. PREPARE THE TWO DATASETS
# ════════════════════════════════════════════════════════════
# Phase A — no feature engineering (baseline)
X_train_nofe = X_train.copy()
X_test_nofe  = X_test.copy()
feat_nofe    = list(X_train_nofe.columns)

# Phase B — with feature engineering
X_train_fe = add_engineered_features(X_train)
X_test_fe  = add_engineered_features(X_test)
feat_fe    = list(X_train_fe.columns)

print(f"\nPhase A features ({len(feat_nofe)}): {feat_nofe}")
print(f"Phase B features ({len(feat_fe)}): {feat_fe}")

# ════════════════════════════════════════════════════════════
# 6. SETUP
# ════════════════════════════════════════════════════════════
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
OUT_DIR = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)

# Class imbalance ratio for XGBoost
scale_pos = int(y_train.value_counts()[0] / y_train.value_counts()[1])  # ~3.9

# ── Hyperparameter grids ──
rf_grid = {
    "n_estimators":     [200],          # Reduced from [200, 300]
    "max_depth":        [5, 10],        # Reduced from [5, 10, 15]
    "min_samples_split":[20],           # Reduced from [10, 20]
    "min_samples_leaf": [10],           # Reduced from [5, 10]
    "max_features":     ["sqrt"],
}

xgb_grid = {
    "n_estimators":     [220],          # Reduced from [200, 300]
    "max_depth":        [3,8],         # Reduced from [3, 5, 7]
    "learning_rate":    [0.1],          # Reduced from [0.05, 0.1]
    "subsample":        [0.8],
    "colsample_bytree": [0.8],
    "scale_pos_weight": [scale_pos],
}

# ════════════════════════════════════════════════════════════
# 7. TRAIN ALL 4 MODELS
# ════════════════════════════════════════════════════════════
results = {}

# ── Phase A: WITHOUT Feature Engineering ──
print("\n" + "═"*60)
print("  PHASE A — WITHOUT FEATURE ENGINEERING (BASELINE)")
print("═"*60)

metrics_rf_nofe, model_rf_nofe = train_and_log(
    "RandomForest",
    RandomForestClassifier(random_state=42),
    rf_grid,
    X_train_nofe, y_train, X_test_nofe, y_test,
    feat_nofe, "RF_NoFE", cv, OUT_DIR,
)
results["RF_NoFE"] = metrics_rf_nofe

metrics_xgb_nofe, model_xgb_nofe = train_and_log(
    "XGBoost",
    XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False),
    xgb_grid,
    X_train_nofe, y_train, X_test_nofe, y_test,
    feat_nofe, "XGB_NoFE", cv, OUT_DIR,
)
results["XGB_NoFE"] = metrics_xgb_nofe

# ── Phase B: WITH Feature Engineering ──
print("\n" + "═"*60)
print("  PHASE B — WITH FEATURE ENGINEERING")
print("═"*60)

metrics_rf_fe, model_rf_fe = train_and_log(
    "RandomForest",
    RandomForestClassifier(random_state=42),
    rf_grid,
    X_train_fe, y_train, X_test_fe, y_test,
    feat_fe, "RF_WithFE", cv, OUT_DIR,
)
results["RF_WithFE"] = metrics_rf_fe

metrics_xgb_fe, model_xgb_fe = train_and_log(
    "XGBoost",
    XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False),
    xgb_grid,
    X_train_fe, y_train, X_test_fe, y_test,
    feat_fe, "XGB_WithFE", cv, OUT_DIR,
)
results["XGB_WithFE"] = metrics_xgb_fe

# ════════════════════════════════════════════════════════════
# 8. COMPARISON TABLE
# ════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  FINAL COMPARISON — ALL 4 MODELS")
print("═"*60)

comp = pd.DataFrame(results).T
comp = comp[["accuracy", "precision", "recall", "f1", "roc_auc",
             "cv_train_auc", "cv_val_auc", "overfit_gap", "threshold"]]
comp = comp.round(4)
print(comp.to_string())

# ════════════════════════════════════════════════════════════
# 9. SELECT & SAVE BEST MODEL
# ════════════════════════════════════════════════════════════
best_run = comp["roc_auc"].idxmax()
print(f"\n🏆 Best model by ROC-AUC: {best_run} (AUC={comp.loc[best_run, 'roc_auc']:.4f})")

best_models = {
    "RF_NoFE": model_rf_nofe, "XGB_NoFE": model_xgb_nofe,
    "RF_WithFE": model_rf_fe, "XGB_WithFE": model_xgb_fe,
}
best_model = best_models[best_run]
model_path = "models/best_model.pkl"
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, model_path)
print(f"  Saved to: {model_path}")

# ════════════════════════════════════════════════════════════
# 10. FEATURE ENGINEERING IMPACT SUMMARY
# ════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("  FEATURE ENGINEERING IMPACT")
print("═"*60)
for model_type in ["RF", "XGB"]:
    nofe = results[f"{model_type}_NoFE"]["roc_auc"]
    fe   = results[f"{model_type}_WithFE"]["roc_auc"]
    delta = fe - nofe
    arrow = "↑" if delta > 0 else "↓"
    print(f"  {model_type}: AUC {nofe:.4f} → {fe:.4f}  ({arrow} {abs(delta):.4f})")

print(f"\n✅ All 4 MLflow runs logged. Run `mlflow ui` to compare at http://127.0.0.1:5000")

