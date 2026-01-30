# Run Stratified K-Fold CV for LogReg, LogReg + SMOTE, SVM, SVM + SMOTE, RF, RF + SMOTE, Decision Tree, XGBoost
from data_preprocessing import (
    load_and_sample,
    basic_cleaning,
    feature_engineering
)
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE

# ---------- CONFIG ----------
DATA_PATH = "synthetic_mobile_money_transaction_dataset.csv"
RANDOM_STATE = 42
SAMPLE_SIZE = 150_000
N_SPLITS = 5

# ---------- COST SETTINGS ----------
cost_fn = 100  # cost of missing a fraudulent transaction
cost_fp = 1  # cost of incorrectly flagging a legitimate transaction 

# ---------- HELPERS ----------
def proba_or_score(model, X):
    """Return positive-class probability if available, else decision scores if available, else None."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        return s
    return None

def make_preprocessor(X):
    """Build a ColumnTransformer for numeric & categorical features."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return preprocessor

def eval_fold(y_true, y_pred, scores):
    """Compute all metrics for a single CV fold."""
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    if scores is not None:
        try:
            roc_auc = roc_auc_score(y_true, scores)
            pr_auc = average_precision_score(y_true, scores)
        except ValueError:
            roc_auc = None
            pr_auc = None
    else:
        roc_auc = None
        pr_auc = None

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cost = fn * cost_fn + fp * cost_fp

    return dict(
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        cost=cost,
    )

def run_cv_for_model(name, base_model, X_raw, y, use_smote=False, n_splits=N_SPLITS):
    """
    Runs Stratified K-Fold CV for a single model
    - Fits preprocessing + (if applicable) SMOTE inside each fold.
    """
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fold = 1

    for train_idx, val_idx in skf.split(X_raw, y):
        X_tr_raw = X_raw.iloc[train_idx]
        X_val_raw = X_raw.iloc[val_idx]
        y_tr = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Build a fresh preprocessor for this fold
        preprocessor = make_preprocessor(X_tr_raw)
        X_tr_enc = preprocessor.fit_transform(X_tr_raw)
        X_val_enc = preprocessor.transform(X_val_raw)

        if use_smote:
            sm = SMOTE(random_state=RANDOM_STATE)
            X_tr_enc, y_tr = sm.fit_resample(X_tr_enc, y_tr)

        model = clone(base_model)
        model.fit(X_tr_enc, y_tr)

        y_pred = model.predict(X_val_enc)
        scores = proba_or_score(model, X_val_enc)
        metrics = eval_fold(y_val, y_pred, scores)
        metrics["model"] = name
        metrics["fold"] = fold
        rows.append(metrics)

        fold += 1

    return pd.DataFrame(rows)

# ---------- MAIN FUNCTION ----------
def main():
    # 1) Load & preprocess raw data
    df = load_and_sample(DATA_PATH, SAMPLE_SIZE, RANDOM_STATE)
    df_clean = basic_cleaning(df)
    df_feat, feature_cols = feature_engineering(df_clean)

    X_raw = df_feat[feature_cols].copy()
    y = df_feat["isFraud"].copy()

    # 2) Define models
    neg_pos = (y == 0).sum() / (y == 1).sum()
    
    MODELS = [
        ("Logistic Regression (balanced, CV)", LogisticRegression(
            penalty="l2",
            solver="liblinear",
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
         False),
        ("Logistic Regression + SMOTE (CV)", LogisticRegression(
            penalty="l2",
            solver="liblinear",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
         True),
        ("Linear SVM (balanced, CV)", LinearSVC(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
         False),
        ("Linear SVM + SMOTE (CV)", LinearSVC(
            random_state=RANDOM_STATE,
        ),
         True),
        ("Decision Tree (CV)", DecisionTreeClassifier(
            criterion="gini",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",  
            random_state=RANDOM_STATE,
        ),
         False),
        ("Random Forest (balanced, CV)", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
        ),
         False),
        ("Random Forest + SMOTE (CV)", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=RANDOM_STATE, 
        ),
         True),
        ("XGBoost (CV)",
                XGBClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    scale_pos_weight=neg_pos,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
                False)
    ]

    # Run CV for each model
    dfs = []
    for name, model, use_smote in MODELS:
        print(f"\n... Running CV for: {name} | SMOTE: {use_smote}")
        cv_results = run_cv_for_model(name, model, X_raw, y, use_smote=use_smote)
        dfs.append(cv_results)
    
    cv_all = pd.concat(dfs, ignore_index=True)
    cv_all.to_csv("cv_per_fold_results.csv", index=False)
    print("Saved per-fold CV results in cv_per_fold_results.csv")

    # 4) Summary: mean metrics per model
    cv_summary = (
        cv_all.groupby("model")[["precision", "recall", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp", "cost"]]
        .mean()
        .sort_values(by="cost")
    )

    print("\n=== Stratified K-Fold CV Summary (average over all folds) ===")
    print(cv_summary)

    cv_summary.to_csv("cv_summary_results.csv")
    print("Saved CV summary in cv_summary_results.csv")


if __name__ == "__main__":
    main()