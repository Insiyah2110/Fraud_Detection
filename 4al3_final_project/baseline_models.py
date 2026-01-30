import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (precision_score, recall_score, f1_score,
    classification_report,
    roc_auc_score, average_precision_score,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE

# ---------- LOAD DATA ----------
X_train = pd.read_csv("processed_data/X_train.csv")
X_test = pd.read_csv("processed_data/X_test.csv")
y_train = pd.read_csv("processed_data/y_train.csv").squeeze()  # convert to series
y_test = pd.read_csv("processed_data/y_test.csv").squeeze()  # convert to series

# ---------- COST SETTINGS ----------
cost_fn = 100  # cost of missing a fraudulent transaction
cost_fp = 1  # cost of incorrectly flagging a legitimate transaction

def evaluate_cost_matrix(y_true, y_pred, cost_fn=cost_fn, cost_fp=cost_fp):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = (fn * cost_fn) + (fp * cost_fp)
    return tn, fp, fn, tp, total_cost

# ---------- HELPERS ----------
def metrics(y_true, y_pred):
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    return precision, recall, f1

def safe_aucs(model, X, y):
    """
    Returns ROC-AUC and PR-AUC for models that are able to return probabilities.
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        return roc_auc_score(y, proba), average_precision_score(y, proba)
    return None, None

results = {}

# ---------- MAJORITY BASELINE ----------
# This is a minimum performance floor. 
# Any real model should outperform this, especially on recall for the fraud class.
majority = DummyClassifier(strategy="most_frequent")
majority.fit(X_train, y_train)
y_pred = majority.predict(X_test)

# Compute metrics
precision, recall, f1 = metrics(y_test, y_pred)
roc_auc, pr_auc = safe_aucs(majority, X_test, y_test)
tn, fp, fn, tp, cost = evaluate_cost_matrix(y_test, y_pred)

# results.update({"Majority": [precision, recall, f1, roc_auc, pr_auc, fp, fn, cost]})
results["Majority"] = {"Precision": precision,
                       "Recall": recall,
                       "F1": f1,
                       "ROC-AUC": roc_auc,
                       "PR-AUC": pr_auc,
                       "False Positives": fp,
                       "False Negatives": fn,
                       "Total Cost": cost}

print("\n======================= Majority =======================\n")
print(f"True Positives: {tp} | True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | Total Cost: {cost}\n")
print(classification_report(y_test, y_pred, digits=4, zero_division=0))
if roc_auc is not None:
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

# ---------- LOGISTIC REGRESSION ----------
# Provides a strong interpretable baseline that shows how linear separation of fraud vs non-fraud performs.
# It also produces class probabilities, letting you compute ROC-AUC and PR-AUC.
logistic = LogisticRegression(
    penalty="l2",
    class_weight="balanced",
    solver="liblinear",
    max_iter=1000,
    random_state=42
)
logistic.fit(X_train, y_train)
y_pred = logistic.predict(X_test)

# Compute metrics
precision, recall, f1 = metrics(y_test, y_pred)
roc_auc, pr_auc = safe_aucs(logistic, X_test, y_test)
tn, fp, fn, tp, cost = evaluate_cost_matrix(y_test, y_pred)

# results.update({"Logistic Regression": [precision, recall, f1, roc_auc, pr_auc, fp, fn, cost]})
results["Logistic Regression"] = {"Precision": precision,
                       "Recall": recall,
                       "F1": f1,
                       "ROC-AUC": roc_auc,
                       "PR-AUC": pr_auc,
                       "True Positives": tp,
                       "True Negatives": tn,
                       "False Positives": fp,
                       "False Negatives": fn,
                       "Total Cost": cost}

print("\n================== Logistic Regression ==================\n")
print(f"True Positives: {tp} | True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | Total Cost: {cost}\n")
print(classification_report(y_test, y_pred, digits=4))
if roc_auc is not None:
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")


# ---------- LINEAR SUPPORT VECTOR MACHINE ----------
# Tests a different optimization approach: Focuses on maximizing the decision boundary margin between classes.
# It’s more robust to outliers but doesn’t produce probabilities.
svm = LinearSVC(class_weight="balanced", random_state=42)
svm.fit(X_train, y_train)
y_pred = svm.predict(X_test)

# Compute metrics
precision, recall, f1 = metrics(y_test, y_pred)
roc_auc, pr_auc = safe_aucs(svm, X_test, y_test)  # no probs
tn, fp, fn, tp, cost = evaluate_cost_matrix(y_test, y_pred)

# results.update({"Linear SVM (balanced)": [precision, recall, f1, roc_auc, pr_auc, fp, fn, cost]})
results["Linear SVM (balanced)"] = {"Precision": precision,
                       "Recall": recall,
                       "F1": f1,
                       "ROC-AUC": roc_auc,
                       "PR-AUC": pr_auc,
                       "True Positives": tp,
                       "True Negatives": tn,
                       "False Positives": fp,
                       "False Negatives": fn,
                       "Total Cost": cost}

print("\n================== Linear SVM ==================\n")
print(f"True Positives: {tp} | True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | Total Cost: {cost}\n")
print(classification_report(y_test, y_pred, digits=4))
if roc_auc is not None:
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")


# ---------- SMOTE EXPERIMENTS (Logistic Regression & SVM) ----------
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Logistic Regression with SMOTE
logistic_smote = LogisticRegression(
    penalty="l2",
    class_weight="balanced",
    solver="liblinear",
    max_iter=1000,
    random_state=42
)
logistic_smote.fit(X_train_smote, y_train_smote)
y_pred_log_smote = logistic_smote.predict(X_test)

precision, recall, f1 = metrics(y_test, y_pred_log_smote)
roc_auc, pr_auc = safe_aucs(logistic_smote, X_test, y_test)
tn, fp, fn, tp, cost = evaluate_cost_matrix(y_test, y_pred_log_smote)

results["Logistic Regression (SMOTE)"] = {"Precision": precision,
                       "Recall": recall,
                       "F1": f1,
                       "ROC-AUC": roc_auc,
                       "PR-AUC": pr_auc,
                       "True Positives": tp,
                       "True Negatives": tn,
                       "False Positives": fp,
                       "False Negatives": fn,
                       "Total Cost": cost}

print("\n================== Logistic Regression (SMOTE) ==================\n")
print(f"True Positives: {tp} | True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | Total Cost: {cost}\n")
print(classification_report(y_test, y_pred_log_smote, digits=4))
if roc_auc is not None:
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}") 

# Linear SVM with SMOTE
svm_smote = LinearSVC(class_weight="balanced", random_state=42)
svm_smote.fit(X_train_smote, y_train_smote)
y_pred_svm_smote = svm_smote.predict(X_test)

precision, recall, f1 = metrics(y_test, y_pred_svm_smote)
roc_auc, pr_auc = safe_aucs(svm_smote, X_test, y_test)  # no probs
tn, fp, fn, tp, cost = evaluate_cost_matrix(y_test, y_pred_svm_smote)

# results.update({"Linear SVM (SMOTE)": [precision, recall, f1, roc_auc, pr_auc, fp, fn, cost]})
results["Linear SVM (SMOTE)"] = {"Precision": precision,
                       "Recall": recall,
                       "F1": f1,
                       "ROC-AUC": roc_auc,
                       "PR-AUC": pr_auc,
                       "True Positives": tp,
                       "True Negatives": tn,
                       "False Positives": fp,
                       "False Negatives": fn,
                       "Total Cost": cost}

print("\n================== Linear SVM (SMOTE) ==================\n")
print(f"True Positives: {tp} | True Negatives: {tn} | False Positives: {fp} | False Negatives: {fn} | Total Cost: {cost}\n")
print(classification_report(y_test, y_pred_svm_smote, digits=4))
if roc_auc is not None:
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}") 


# ---------- SUMMARY TABLES ----------

results_df = pd.DataFrame(results).T
print("\n================== Baseline Models with Cost ==================\n")
print(results_df)

results_df.to_csv("baseline_models_comparison.csv", index=True)
print("\nSaved baseline results with cost in baseline_models_comparison.csv")