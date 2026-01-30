import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# ---------- CONFIG ----------
DATA_PATH = "synthetic_mobile_money_transaction_dataset.csv"
OUTPUT_DIR = "processed_data"
RANDOM_STATE = 42
SAMPLE_SIZE = 150_000

# ---------- HELPERS ----------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# ---------- LOAD & SAMPLE ----------
def load_and_sample(csv_path, sample_size, random_state):
    df = pd.read_csv(csv_path)
    print(f"Total rows: {len(df):,}")
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        print(f"Sampled {len(df):,} rows.")
    return df

# ---------- CLEAN ----------
def basic_cleaning(df):
    df.columns = [c.strip() for c in df.columns]
    numeric_cols = [
        "step", "amount", "oldBalInitiator", "newBalInitiator",
        "oldBalRecipient", "newBalRecipient"
    ]
    for c in numeric_cols:
        if c in df.columns:
            # Convert to numeric, coercing errors to NaN
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # Drop rows where 'amount' or 'isFraud' columns have missing values
    df = df.dropna(subset=["amount", "isFraud"])
    # Remove duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)
    # Fill remaining missing numeric values with 0
    df[numeric_cols] = df[numeric_cols].fillna(0)
    return df

# ---------- FEATURE ENGINEERING ----------
def feature_engineering(df):
    # Actual net changes in balances
    df["deltaInitiator"] = df["newBalInitiator"] - df["oldBalInitiator"]
    df["deltaRecipient"] = df["newBalRecipient"] - df["oldBalRecipient"]

    # This lets us check for suspiciously large transfers relative to balances, like "drain account" behavior
    df["amount_over_oldInitiator"] = df.apply(
        lambda r: r["amount"] / r["oldBalInitiator"] if r["oldBalInitiator"] != 0 else 0,
        axis=1
    )
    df["amount_over_oldRecipient"] = df.apply(
        lambda r: r["amount"] / r["oldBalRecipient"] if r["oldBalRecipient"] != 0 else 0,
        axis=1
    )
    # Standardize categorical values
    df["transactionType"] = df["transactionType"].astype(str).str.upper()
    df["isFraud"] = df["isFraud"].astype(int)
    # Select feature columns
    feature_cols = [
        "step", "transactionType", "amount",
        "oldBalInitiator", "newBalInitiator",
        "oldBalRecipient", "newBalRecipient",
        "deltaInitiator", "deltaRecipient",
        "amount_over_oldInitiator", "amount_over_oldRecipient"
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    return df, feature_cols


# ---------- FEATURE IMPORTANCE ----------
def apply_feature_selection(X_train_df, y_train, X_test_df, threshold_ratio=0.05):
    """
    Runs feature importance and removes only features that contribute extremely little (threshold_ratio)
    threshold_ratio defines how small a feature's importance must be relative to the max.
    """

    print("\nRunning Feature Importance Analysis...")

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
    rf.fit(X_train_df, y_train)

    importance_df = pd.DataFrame({
        "feature": X_train_df.columns,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\nFeature Importances:")
    print(importance_df)

    # Compute threshold
    max_importance = importance_df["importance"].max()
    threshold = max_importance * threshold_ratio

    # Select features above threshold
    selected_features = importance_df[
        importance_df["importance"] >= threshold
    ].feature.tolist()

    print("\nDropped features (below threshold):")
    dropped = set(importance_df.feature.tolist()) - set(selected_features)
    print(list(dropped))

    print("\nSelected Features for Model Training:")
    print(selected_features)

    # Filter datasets
    X_train_f = X_train_df[selected_features].copy()
    X_test_f = X_test_df[selected_features].copy()

    return X_train_f, X_test_f, selected_features

# ---------- SPLIT & ENCODE ----------
def prepare_and_split(df, feature_cols, label_col="isFraud"):
    X = df[feature_cols].copy()
    y = df[label_col].copy()

    # Identify numeric and categorical columns
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    print("Numeric:", num_cols)
    print("Categorical:", cat_cols)

    # Define preprocessing pipelines for feature scaling / normalization
    num_pipe = Pipeline([("scaler", StandardScaler())])
    cat_pipe = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])
    
    # Combine into a ColumnTransformer
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    # Split data into 80/20 train/test with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Fit and transform training data, transform test data
    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)

    # Retrieve encoded column names
    encoded_cat_names = preprocessor.named_transformers_["cat"]["onehot"].get_feature_names_out(cat_cols)
    all_feature_names = num_cols + encoded_cat_names.tolist()

    # Convert to DataFrame for easier handling
    X_train_df = pd.DataFrame(X_train_enc, columns=all_feature_names)
    X_test_df = pd.DataFrame(X_test_enc, columns=all_feature_names)

    return X_train_df, X_test_df, y_train, y_test

# ---------- SAVE AS CSV ----------
def save_as_csv(outdir, X_train, X_test, y_train, y_test, df_raw):
    ensure_dir(outdir)
    df_raw.to_csv(os.path.join(outdir, "sampled_raw.csv"), index=False)
    X_train.to_csv(os.path.join(outdir, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(outdir, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(outdir, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(outdir, "y_test.csv"), index=False)
    print(f"Saved all CSV files to: {outdir}")

# ---------- REMOVES TRANSACTIONTYPE FEATURES ----------
def drop_transaction_type_features(X_train_df, X_test_df):
    """
    Removes all one-hot encoded transactionType_* features
    so the model trains only on numeric features.
    """
    cols_to_drop = [c for c in X_train_df.columns if c.startswith("transactionType_")]
    print("\nDropping transaction type features:", cols_to_drop)

    X_train_num = X_train_df.drop(columns=cols_to_drop)
    X_test_num = X_test_df.drop(columns=cols_to_drop)

    return X_train_num, X_test_num, cols_to_drop

# ---------- MAIN ----------
def main():
    df = load_and_sample(DATA_PATH, SAMPLE_SIZE, RANDOM_STATE)
    df_clean = basic_cleaning(df)
    df_feat, feature_cols = feature_engineering(df_clean)
    X_train, X_test, y_train, y_test = prepare_and_split(df_feat, feature_cols)

    # ------------------------------------------------------------------
    # Apply threshold-based feature selection (COMMENTED OUT TO KEEP ALL FEATURES)
    #X_train, X_test, selected = apply_feature_selection(
        #X_train_df, y_train, X_test_df, threshold_ratio=0.05
    #)
    # ------------------------------------------------------------------
    # OPTIONAL EXPERIMENT: NUMERIC-ONLY MODEL (COMMENTED OUT)
    #
    # This experiment removes all transactionType_* one-hot columns
    # to test whether the model can rely purely on numeric behavior
    # such as balance deltas, ratios, and transaction amounts.
    #
    # X_train, X_test, dropped_cols = drop_transaction_type_features(
         # X_train,
         # X_test
     # )
    save_as_csv(OUTPUT_DIR, X_train, X_test, y_train, y_test, df_feat)

if __name__ == "__main__":
    main()