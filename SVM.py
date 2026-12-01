
import os
import glob
import time
import argparse

import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. Exclude non-feature columns
# ============================================================

EXCLUDE_COLUMNS = [
    "category",
    "label",
    "stress_label",
    "participant_id",
    "subject_id",
    "Subject_ID",
    "timestamp",
    "index",
    "age",
    "gender",
    "window_id",
    "start",
    "end",
    "start_time",
    "end_time",
    "source_row",
    "Unnamed: 0"
]


# ============================================================
# 2. Load participant CSV files
# ============================================================

def load_data(input_dir):

    files = sorted(
        glob.glob(
            os.path.join(
                input_dir,
                "[0-9][0-9][0-9][0-9][0-9].csv"
            )
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No CSV files found:\n{input_dir}"
        )

    print("\nLoading data:")
    print(input_dir)

    data_list = []

    for file in files:

        df = pd.read_csv(file)

        participant_id = os.path.splitext(
            os.path.basename(file)
        )[0]

        df["participant_id"] = participant_id

        df["source_row"] = np.arange(len(df))

        data_list.append(df)

    data = pd.concat(
        data_list,
        ignore_index=True
    )

    print("Participants:",
          data["participant_id"].nunique())

    print("Total windows:", len(data))

    return data


# ============================================================
# 3. Get ECG feature columns
# ============================================================

def get_feature_columns(data):

    features = data.drop(
        columns=EXCLUDE_COLUMNS,
        errors="ignore"
    )

    features = features.select_dtypes(
        include=[np.number]
    )

    features = features.loc[
        :,
        ~features.columns.str.startswith("Unnamed:")
    ]

    return features.columns.tolist()


# ============================================================
# 4. Create binary labels
# ============================================================

def create_stress_labels(data):

    data = data.copy()

    data["category"] = (
        data["category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Normalize activity category aliases while retaining all valid conditions.
    aliases = {
        "low_physical_activity": "low_activity",
        "moderate_physical_activity": "moderate_activity",
        "high_physical_activity": "high_activity",
    }
    data["category"] = data["category"].replace(aliases)

    valid_categories = [
        "mental_stress", "baseline", "low_activity",
        "moderate_activity", "high_activity"
    ]
    unknown = sorted(set(data["category"].dropna()) - set(valid_categories))
    if unknown:
        raise ValueError(f"Unknown categories (check label mapping): {unknown}")
    if data["category"].isna().any():
        raise ValueError("Missing category values; cannot assign stress labels")

    print("\nAll activity conditions retained; no physical activity windows excluded.")
    # mental_stress = 1; baseline and all physical activities = 0

    data["stress_label"] = (
        data["category"] == "mental_stress"
    ).astype(int)

    data = data.reset_index(drop=True)

    print("\nCategory distribution:")

    print(
        data["category"]
        .value_counts()
        .to_string()
    )

    print("\nBinary class distribution:")

    print(
        data["stress_label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return data


# ============================================================
# 5. Subject-independent train/test split
# ============================================================

def split_data(data, args):
    # OOF：每位受試者恰好一次作為測試集
    groups = data["participant_id"]
    splitter = GroupKFold(n_splits=5)
    fold_ids = np.zeros(len(data), dtype=int)
    split_records = []
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(data, data["stress_label"], groups), start=1
    ):
        train_subjects = set(groups.iloc[train_idx])
        test_subjects = set(groups.iloc[test_idx])
        assert train_subjects.isdisjoint(test_subjects), "Subject leakage detected!"
        fold_ids[test_idx] = fold
        for subject in sorted(train_subjects):
            split_records.append({"fold": fold, "participant_id": subject, "split": "train"})
        for subject in sorted(test_subjects):
            split_records.append({"fold": fold, "participant_id": subject, "split": "test"})
    assert (fold_ids > 0).all()
    assert data.groupby("participant_id")["participant_id"].size().size == groups.nunique()
    data = data.copy()
    data["fold"] = fold_ids
    pd.DataFrame(split_records).to_csv(
        os.path.join(args.output_dir, "subject_split.csv"), index=False
    )
    return data


# ============================================================
# 6. Train one SVM model
# ============================================================

def train_svm(
    train_data,
    test_data,
    features,
    feature_count,
    args
):

    print("\n" + "=" * 60)

    print(f"Training SVM with {feature_count} features")

    print("=" * 60)

    output_dir = os.path.join(
        args.output_dir,
        f"svm_{feature_count}"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Prepare features and labels
    # --------------------------------------------------------

    # 五折 OOF，所有特徵填補與標準化都在各折 Train 中擬合
    data = train_data  # 已經標記每筆視窗的 fold
    y_test = data["stress_label"].astype(int)
    X_all = data[features].replace([np.inf, -np.inf], np.nan)
    y_pred = np.full(len(data), -1, dtype=int)
    y_score = np.full(len(data), np.nan, dtype=float)
    fold_records = []
    start_time = time.perf_counter()

    for fold in sorted(data["fold"].unique()):
        train_idx = np.flatnonzero(data["fold"].to_numpy() != fold)
        test_idx = np.flatnonzero(data["fold"].to_numpy() == fold)
        train_subjects = set(data.iloc[train_idx]["participant_id"])
        test_subjects = set(data.iloc[test_idx]["participant_id"])
        assert train_subjects.isdisjoint(test_subjects), "Subject leakage detected!"
        X_train = X_all.iloc[train_idx]
        X_test = X_all.iloc[test_idx]
        y_train = y_test.iloc[train_idx]
        y_fold = y_test.iloc[test_idx]
        if y_train.nunique() != 2 or y_fold.nunique() != 2:
            raise ValueError(f"Fold {fold}: both classes required in train/test")
        all_missing = X_train.columns[X_train.isna().all()].tolist()
        if all_missing:
            raise ValueError(f"Fold {fold}: all-missing training features: {all_missing}")

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel="rbf", C=args.C, gamma="scale",
                class_weight="balanced", probability=False,
                cache_size=args.cache_size, verbose=True,
                random_state=args.random_state
            ))
        ])
        print(f"\n[SVM {feature_count} Fold {fold}/5] "
              f"Train subjects={len(train_subjects)}, Test subjects={len(test_subjects)}")
        model.fit(X_train, y_train)
        y_pred[test_idx] = model.predict(X_test)
        y_score[test_idx] = model.decision_function(X_test)
        fold_cm = confusion_matrix(y_fold, y_pred[test_idx], labels=[0, 1])
        ftn, ffp, ffn, ftp = fold_cm.ravel()
        fold_records.append({
            "fold": int(fold), "train_participants": len(train_subjects),
            "test_participants": len(test_subjects),
            "train_windows": len(train_idx), "test_windows": len(test_idx),
            "accuracy": accuracy_score(y_fold, y_pred[test_idx]),
            "f1_score": f1_score(y_fold, y_pred[test_idx], zero_division=0),
            "roc_auc": roc_auc_score(y_fold, y_score[test_idx]),
            "TN": int(ftn), "FP": int(ffp), "FN": int(ffn), "TP": int(ftp)
        })

    assert (y_pred >= 0).all() and np.isfinite(y_score).all()
    training_seconds = time.perf_counter() - start_time
    print(f"\nOOF training completed: {training_seconds / 60:.2f} minutes")
    pd.DataFrame(fold_records).to_csv(
        os.path.join(output_dir, "fold_results.csv"), index=False
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        y_score
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn)

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n===== SVM Results =====")

    print("Features:", feature_count)

    print(f"Accuracy: {accuracy:.4f}")

    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall: {recall:.4f}")

    print(f"F1-score: {f1:.4f}")

    print(f"ROC-AUC: {auc:.4f}")

    print(f"False Positive Rate: {fpr:.4f}")

    print("\nConfusion Matrix:")

    print(cm)

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Non-stress",
                "Stress"
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    results = {

        "model": "SVM",

        "kernel": "rbf",

        "features": feature_count,

        "C": args.C,

        "accuracy": accuracy,

        "balanced_accuracy": balanced_acc,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "roc_auc": auc,

        "false_positive_rate": fpr,

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp),

        "training_windows": np.nan,  # OOF 無單一 train set
        "validation": "5-fold subject-grouped OOF",

        "testing_windows": len(data),

        "training_seconds": training_seconds
    }

    pd.DataFrame(
        [results]
    ).to_csv(

        os.path.join(
            output_dir,
            "results.csv"
        ),

        index=False
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    pd.DataFrame(

        cm,

        index=[
            "Actual_NonStress",
            "Actual_Stress"
        ],

        columns=[
            "Predicted_NonStress",
            "Predicted_Stress"
        ]

    ).to_csv(

        os.path.join(
            output_dir,
            "confusion_matrix.csv"
        )
    )

    # --------------------------------------------------------
    # Save individual predictions
    # --------------------------------------------------------

    prediction_columns = [
        "participant_id", "source_row", "fold", "category", "stress_label"
    ]
    if "label" in test_data.columns:
        prediction_columns.insert(-1, "label")
    predictions = test_data[prediction_columns].copy()

    predictions = predictions.rename(
        columns={
            "stress_label": "y_true"
        }
    )

    predictions["y_pred"] = y_pred

    predictions["decision_score"] = y_score

    conditions = [

        (
            (predictions["y_true"] == 0)
            & (predictions["y_pred"] == 0)
        ),

        (
            (predictions["y_true"] == 0)
            & (predictions["y_pred"] == 1)
        ),

        (
            (predictions["y_true"] == 1)
            & (predictions["y_pred"] == 0)
        ),

        (
            (predictions["y_true"] == 1)
            & (predictions["y_pred"] == 1)
        )
    ]

    predictions["prediction_type"] = np.select(
        conditions,
        ["TN", "FP", "FN", "TP"],
        default="UNKNOWN"
    )

    predictions.to_csv(

        os.path.join(
            output_dir,
            "predictions.csv"
        ),

        index=False
    )

    # Summarize binary predictions separately for each experimental condition.
    category_rows = []
    for category, part in predictions.groupby("category", sort=True):
        counts = part["prediction_type"].value_counts()
        tn_c = int(counts.get("TN", 0))
        fp_c = int(counts.get("FP", 0))
        fn_c = int(counts.get("FN", 0))
        tp_c = int(counts.get("TP", 0))
        category_rows.append({
            "category": category,
            "windows": len(part),
            "TN": tn_c, "FP": fp_c, "FN": fn_c, "TP": tp_c,
            "false_positive_rate": fp_c / (fp_c + tn_c)
                if fp_c + tn_c else np.nan,
            "recall": tp_c / (tp_c + fn_c)
                if tp_c + fn_c else np.nan,
        })
    pd.DataFrame(category_rows).to_csv(
        os.path.join(output_dir, "category_results.csv"), index=False
    )

    # Save false positives separately
    false_positives = predictions.loc[
        predictions["prediction_type"] == "FP"
    ]

    false_positives.to_csv(

        os.path.join(
            output_dir,
            "false_positives.csv"
        ),

        index=False
    )

    # Save feature names
    pd.DataFrame({

        "feature": features

    }).to_csv(

        os.path.join(
            output_dir,
            "features.csv"
        ),

        index=False
    )

    print("\nResults saved to:")

    print(os.path.abspath(output_dir))

    return results


# ============================================================
# 7. Main
# ============================================================

def main(args):

    print("=" * 60)

    print("ECG STRESS CLASSIFICATION - SVM")

    print("Original 32 vs Full 55 Features")

    print("Mental Stress vs Baseline + Physical Activities")

    print("=" * 60)

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load original 32-feature data
    # --------------------------------------------------------

    data_32 = load_data(
        args.features_32_dir
    )

    features_32 = get_feature_columns(
        data_32
    )

    print("\nOriginal feature count:",
          len(features_32))

    if len(features_32) != 32:
        raise ValueError(
            f"Expected 32 features, "
            f"found {len(features_32)}"
        )

    # 保留原始32特徵資料，檢查與55特徵的視窗是否一致

    # --------------------------------------------------------
    # Load full 55-feature data
    # --------------------------------------------------------

    data_55 = load_data(
        args.features_55_dir
    )

    features_55 = get_feature_columns(
        data_55
    )

    print("\nFull feature count:",
          len(features_55))

    if len(features_55) != 55:
        raise ValueError(
            f"Expected 55 features, "
            f"found {len(features_55)}"
        )

    # 32/55 原始 CSV 必須同一受試者、同一視窗、同一標籤
    keys = ["participant_id", "source_row"]
    if len(data_32) != len(data_55) or not data_32[keys].equals(data_55[keys]):
        raise ValueError("32/55 datasets do not have aligned participant/window rows")
    if not data_32["category"].astype(str).str.strip().str.lower().equals(
        data_55["category"].astype(str).str.strip().str.lower()
    ):
        raise ValueError("32/55 datasets have different categories")
    # Check that original 32 features exist in full 55
    missing_features = set(
        features_32
    ) - set(
        features_55
    )

    if missing_features:
        raise ValueError(
            f"Original features missing in full data: "
            f"{missing_features}"
        )

    print("\nAdded features:",
          len(set(features_55) - set(features_32)))

    # --------------------------------------------------------
    # Use the same full dataset for both experiments
    # --------------------------------------------------------

    data = create_stress_labels(data_55)
    data_32 = create_stress_labels(data_32)

    # 以同一份受試者清單建立折號，32與55使用各自原始特徵值
    data = split_data(data, args)
    data_32["fold"] = data["fold"].to_numpy()
    train_data, test_data = data, data

    # --------------------------------------------------------
    # Train SVM 32
    # --------------------------------------------------------

    print("\n[1/2] Running SVM 32...")

    result_32 = train_svm(

        train_data=data_32,

        test_data=data_32,

        features=features_32,

        feature_count=32,

        args=args
    )

    # Save partial result immediately
    pd.DataFrame(
        [result_32]
    ).to_csv(

        os.path.join(
            args.output_dir,
            "comparison.csv"
        ),

        index=False
    )

    # --------------------------------------------------------
    # Train SVM 55
    # --------------------------------------------------------

    print("\n[2/2] Running SVM 55...")

    result_55 = train_svm(

        train_data=train_data,

        test_data=test_data,

        features=features_55,

        feature_count=55,

        args=args
    )

    # --------------------------------------------------------
    # Compare both models
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        result_32,
        result_55
    ])

    comparison.to_csv(

        os.path.join(
            args.output_dir,
            "comparison.csv"
        ),

        index=False
    )

    print("\n" + "=" * 60)

    print("ALL SVM EXPERIMENTS COMPLETED")

    print("=" * 60)

    print("\nFinal comparison:")

    print(

        comparison[[

            "features",

            "accuracy",

            "balanced_accuracy",

            "precision",

            "recall",

            "f1_score",

            "roc_auc",

            "FP",

            "FN"

        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\nComparison saved to:")

    print(
        os.path.abspath(
            os.path.join(
                args.output_dir,
                "comparison.csv"
            )
        )
    )


# ============================================================
# 8. Arguments
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "Compare SVM using 32 and 55 ECG features."
        )
    )

    parser.add_argument(

        "--features_32_dir",

        type=str,

        default=(
            "data/features/1000/"
            "no_quality_filter/"
            "30/10.0full"
        )
    )

    parser.add_argument(

        "--features_55_dir",

        type=str,

        default=(
            "data/features/1000/"
            "no_quality_filter_full_features/"
            "30/10.0full"
        )
    )

    parser.add_argument(

        "--output_dir",

        type=str,

        default="data/results/svm_30s"
    )

    parser.add_argument(

        "--C",

        type=float,

        default=1.0
    )

    parser.add_argument(

        "--cache_size",

        type=float,

        default=1024
    )

    parser.add_argument(

        "--test_size",

        type=float,

        default=0.2
    )

    parser.add_argument(

        "--random_state",

        type=int,

        default=42
    )

    args = parser.parse_args()

    main(args)
