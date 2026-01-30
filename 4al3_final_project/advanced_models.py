import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import make_scorer, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import (
    classification_report, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
from baseline_models import logistic_smote
import matplotlib.pyplot as plt

# ---------- LOAD DATA ----------
FIG_DIR = Path("figs")
FIG_DIR.mkdir(exist_ok=True)

X_train = pd.read_csv("processed_data/X_train.csv")
X_test = pd.read_csv("processed_data/X_test.csv")
y_train = pd.read_csv("processed_data/y_train.csv").squeeze()  # convert to series
y_test = pd.read_csv("processed_data/y_test.csv").squeeze()  # convert to series   

# Print class balance info (calculates the fraud rate/positive class rate)
pos_rate = y_train.mean()
print(f"Fraud rate (train): {pos_rate:.4f} | Neg:Pos ~ {(1-pos_rate)/pos_rate:.2f}:1")

# ---------- COST SETTINGS ----------
cost_fn = 100  # cost of missing a fraudulent transaction
cost_fp = 1  # cost of incorrectly flagging a legitimate transaction

def evaluate_cost_matrix(y_true, y_pred, cost_fn=cost_fn, cost_fp=cost_fp):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = (fn * cost_fn) + (fp * cost_fp)
    return tn, fp, fn, tp, total_cost

# ---------- HELPERS ----------
def prf_pos(y_true, y_pred):
    """Precision, recall, F1 for the positive (fraud) class only.
    Allows us to get all three metrics for a single label at once."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[1]
    )
    return float(p[0]), float(r[0]), float(f1[0])

def proba_or_score(model, X):
    """Return positive-class probability if available, else decision scores if available, else None.
    Used for ROC-AUC and PR-AUC calculations."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        # decision_function can be any scale; ok for ROC/PR curves
        # but average_precision_score expects higher==more positive, which fits
        return s
    return None

def evaluate_model(name, model, X_test, y_test, verbose=True):
    y_pred = model.predict(X_test) 
    p, r, f1 = prf_pos(y_test, y_pred) # Gets P, R, F1 for the fraud class

    scores = proba_or_score(model, X_test)
    if scores is not None:
        roc_auc = roc_auc_score(y_test, scores)
        pr_auc  = average_precision_score(y_test, scores)
    else:
        roc_auc = None
        pr_auc  = None

    tn, fp, fn, tp, cost = evaluate_cost_matrix(y_test, y_pred)
    if verbose:
        print(f"\n===== {name} =====")
        print(f"True Positives: {tp} | True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | Total Cost: {cost}\n")
        print(classification_report(y_test, y_pred, digits=4))
        if roc_auc is not None:
            print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

    return dict(model=name, precision=p, recall=r, f1=f1, roc_auc=roc_auc, pr_auc=pr_auc, tn=tn, fp=fp, fn=fn, tp=tp, cost=cost), scores

def plot_roc(models_and_scores, y_true, outpath):
    plt.figure()
    for label, scores in models_and_scores:
        if scores is None:
            continue
        fpr, tpr, _ = roc_curve(y_true, scores)
        plt.plot(fpr, tpr, label=label)
    plt.plot([0,1],[0,1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curves (Advanced Models)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_pr(models_and_scores, y_true, outpath):
    plt.figure()
    for label, scores in models_and_scores:
        if scores is None:
            continue
        prec, rec, _ = precision_recall_curve(y_true, scores)
        plt.plot(rec, prec, label=label)
    # baseline = positive class prevalence
    plt.hlines(y_true.mean(), 0, 1, linestyles="--", label=f"Baseline (p={y_true.mean():.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves (Advanced Models)")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

# ---------- MODELS ----------
results = [] # for comparison table
curves = []  # (label, scores)

# 1) Decision Tree (non-linear baseline)
tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None, # baseline; tune later
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",  
    random_state=42
)
tree.fit(X_train, y_train)
r_tree, s_tree = evaluate_model("Decision Tree", tree, X_test, y_test)
results.append(r_tree); curves.append(("Decision Tree", s_tree))

# 2) Random Forest (bagging ensemble)
rf = RandomForestClassifier(
    n_estimators=300, # strong default
    max_depth=None,
    n_jobs=-1,
    class_weight="balanced_subsample",  
    random_state=42
)
rf.fit(X_train, y_train)
r_rf, s_rf = evaluate_model("Random Forest", rf, X_test, y_test)
results.append(r_rf); curves.append(("Random Forest", s_rf))

# 2b) Random Forest + SMOTE (oversample minority class in training)
sm = SMOTE(random_state=42)
X_train_rf_sm, y_train_rf_sm = sm.fit_resample(X_train, y_train)

rf_sm = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    n_jobs=-1,
    random_state=42,
)
rf_sm.fit(X_train_rf_sm, y_train_rf_sm)
r_rf_sm, s_rf_sm = evaluate_model("Random Forest + SMOTE", rf_sm, X_test, y_test)
results.append(r_rf_sm); curves.append(("Random Forest + SMOTE", s_rf_sm))

# 3) XGBoost (with hyperparameter tuning)
# 1. Define PR-AUC as the scoring metric 
pr_auc_scorer = make_scorer(average_precision_score, greater_is_better=True)

# 2. Define the base model for tuning
neg_pos = ((y_train == 0).sum() / (y_train == 1).sum())
xgb_base = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=neg_pos, 
    n_jobs=-1,
    random_state=42,
    n_estimators=300 
)

# 3. Define the hyperparameter grid
param_grid = {
    'max_depth': [5, 7, 9],
    'learning_rate': [0.03, 0.05, 0.1],
    'subsample': [0.7, 0.9],
    'colsample_bytree': [0.7, 0.9],
}

# 4. Use Stratified K-Fold for robust cross-validation on imbalanced data
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# 5. Initialize and Run GridSearchCV
grid_search = GridSearchCV(
    estimator=xgb_base, 
    param_grid=param_grid, 
    scoring=pr_auc_scorer, 
    cv=cv, 
    verbose=1, 
    n_jobs=-1
)
print("\n--- Starting XGBoost Hyperparameter Tuning (Max PR-AUC) ---")
grid_search.fit(X_train, y_train)
print(f"Best PR-AUC score: {grid_search.best_score_:.4f}")
print(f"Best parameters found: {grid_search.best_params_}")

# 6. Final Model Assignment and Evaluation
xgb_tuned = grid_search.best_estimator_
# Evaluate the new tuned model
r_xgb_tuned, s_xgb_tuned = evaluate_model("XGBoost (Tuned)", xgb_tuned, X_test, y_test)
results.append(r_xgb_tuned); curves.append(("XGBoost (Tuned)", s_xgb_tuned))


# 4) Stacking Classifier (hybrid model)
estimators = [
    # 1. High Recall Model - Logistic Regression with SMOTE
    ('logreg_smote', logistic_smote), 
    
    # 2. High Precision Model - Random Forest
    ('rf_high_precision', rf),           
    
    # 3. Best Overall Non-Linear Model - XGBoost 
    ('xgb_tuned', xgb_tuned)                   
]

# Define the Meta-Learner (using Logistic Regression with balanced weight to learn the optimal combination)
meta_learner = LogisticRegression(
    class_weight="balanced", 
    solver="liblinear", 
    max_iter=1000, 
    random_state=42
)

# Initialize and train the Stacking Classifier
stack = StackingClassifier(
    estimators=estimators, 
    final_estimator=meta_learner,
    cv=5, # 5-fold cross-validation is used internally to generate predictions for the meta-learner
    n_jobs=-1
)
stack.fit(X_train, y_train)
r_stack, s_stack = evaluate_model("Stacking (LogReg(SMOTE)+RF+XGB)", stack, X_test, y_test)
results.append(r_stack); curves.append(("Stacking Classifier", s_stack))

# ---------- SUMMARIZE & PLOT ----------
df = pd.DataFrame(results)

cols = ["model", "precision", "recall", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp", "cost"]
df = df[cols]
print("\n=== Advanced Model Comparison ===")
print(df.to_string(index=False))

out_csv = "advanced_model_comparison.csv"
df.to_csv(out_csv, index=False)
print(f"\nSaved comparison table -> {out_csv}")

roc_path = FIG_DIR / "roc_curves_advanced.png"
pr_path  = FIG_DIR / "pr_curves_advanced.png"
plot_roc(curves, y_test, roc_path)
plot_pr(curves, y_test, pr_path)
print(f"Saved ROC curves -> {roc_path}")
print(f"Saved PR curves  -> {pr_path}")