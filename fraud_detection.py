"""
Credit Card Fraud Detection
============================
Trains a fraud-detection classifier on fraudTrain.csv and evaluates it on
fraudTest.csv (the standard Kaggle "Credit Card Transactions Fraud
Detection Dataset" format).

Usage:
    python fraud_detection.py --train fraudTrain.csv --test fraudTest.csv

Outputs:
    - Console report: accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
      confusion matrix, classification report
    - fraud_model.pkl        : trained model + preprocessing pipeline
    - feature_importance.csv : top features driving fraud predictions
    - roc_pr_curves.png      : ROC and Precision-Recall curve plots
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    f1_score,
)
import joblib

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    HAS_XGB = False


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create predictive features from raw transaction data."""
    df = df.copy()

    # Drop the unnamed index column if present
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(columns=[df.columns[0]])

    # Parse datetimes
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])

    # Time-based features
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek
    df["month"] = df["trans_date_trans_time"].dt.month
    df["is_night"] = df["hour"].apply(lambda h: 1 if (h < 6 or h >= 22) else 0)

    # Age at time of transaction
    df["age"] = (df["trans_date_trans_time"] - df["dob"]).dt.days // 365

    # Distance between cardholder and merchant location (rough haversine)
    def haversine(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return 2 * 6371 * np.arcsin(np.sqrt(a))  # km

    df["distance_km"] = haversine(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    # Log-transform skewed numeric features
    df["amt_log"] = np.log1p(df["amt"])
    df["city_pop_log"] = np.log1p(df["city_pop"])

    # Drop columns that are identifiers / free text / redundant / leaky
    drop_cols = [
        "trans_date_trans_time", "cc_num", "first", "last", "street",
        "city", "zip", "trans_num", "unix_time", "dob",
        "lat", "long", "merch_lat", "merch_long",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return df


def encode_categoricals(train_df, test_df, cat_cols):
    """Label-encode categorical columns, fit on train, applied to both.
    Unseen test categories are mapped to a new 'unknown' bucket."""
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        train_vals = train_df[col].astype(str)
        le.fit(list(train_vals) + ["__unknown__"])
        train_df[col] = le.transform(train_vals)

        test_vals = test_df[col].astype(str).apply(
            lambda x: x if x in le.classes_ else "__unknown__"
        )
        test_df[col] = le.transform(test_vals)

        encoders[col] = le
    return train_df, test_df, encoders


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def main(train_path, test_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CREDIT CARD FRAUD DETECTION PIPELINE")
    print("=" * 70)

    # ---- Load ----
    print("\n[1/6] Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    print(f"  Train: {train_df.shape[0]:,} rows | Test: {test_df.shape[0]:,} rows")
    print(f"  Train fraud rate: {train_df['is_fraud'].mean():.4%}")
    print(f"  Test  fraud rate: {test_df['is_fraud'].mean():.4%}")

    # ---- Feature engineering ----
    print("\n[2/6] Engineering features...")
    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)

    cat_cols = ["merchant", "category", "gender", "state", "job"]
    train_df, test_df, encoders = encode_categoricals(train_df, test_df, cat_cols)

    feature_cols = [c for c in train_df.columns if c != "is_fraud"]
    X_train, y_train = train_df[feature_cols], train_df["is_fraud"]
    X_test, y_test = test_df[feature_cols], test_df["is_fraud"]

    # Scale numeric features (helps if swapping in linear models later)
    scaler = StandardScaler()
    num_cols = X_train.select_dtypes(include=[np.number]).columns
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    print(f"  Features used ({len(feature_cols)}): {feature_cols}")

    # ---- Train ----
    print(f"\n[3/6] Training model ({'XGBoost' if HAS_XGB else 'RandomForest'})...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    if HAS_XGB:
        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        )
    else:
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)

    # ---- Predict ----
    print("\n[4/6] Evaluating on test set...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # ---- Metrics ----
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"ROC-AUC:              {roc_auc:.4f}")
    print(f"PR-AUC (avg. prec.):  {pr_auc:.4f}")
    print(f"F1 Score (fraud=1):   {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["legit", "fraud"], digits=4))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(f"                 Predicted Legit   Predicted Fraud")
    print(f"  Actual Legit   {cm[0][0]:>15,}   {cm[0][1]:>15,}")
    print(f"  Actual Fraud   {cm[1][0]:>15,}   {cm[1][1]:>15,}")

    # ---- Feature importance ----
    print("\n[5/6] Extracting feature importance...")
    importances = model.feature_importances_
    fi_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False)
    fi_df.to_csv(output_dir / "feature_importance.csv", index=False)
    print("Top 10 features:")
    print(fi_df.head(10).to_string(index=False))

    # ---- Plots ----
    print("\n[6/6] Saving plots and model...")
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    prec, rec, _ = precision_recall_curve(y_test, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    axes[1].plot(rec, prec, label=f"PR-AUC = {pr_auc:.4f}", color="orange")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "roc_pr_curves.png", dpi=150)
    plt.close()

    # ---- Save model ----
    joblib.dump(
        {"model": model, "scaler": scaler, "encoders": encoders, "feature_cols": feature_cols},
        output_dir / "fraud_model.pkl",
    )

    print(f"\nSaved outputs to: {output_dir}/")
    print("  - fraud_model.pkl")
    print("  - feature_importance.csv")
    print("  - roc_pr_curves.png")
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit card fraud detection pipeline")
    parser.add_argument("--train", default="fraudTrain.csv", help="Path to training CSV")
    parser.add_argument("--test", default="fraudTest.csv", help="Path to test CSV")
    parser.add_argument("--output_dir", default="output", help="Directory for outputs")
    args = parser.parse_args()

    main(args.train, args.test, args.output_dir)
