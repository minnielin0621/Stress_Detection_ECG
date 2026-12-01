"""Random Forest ECG stress classification with subject-grouped nested CV.

Selection rule (INNER CV): mean sensitivity > 0.80, then highest mean
specificity, with mean ROC AUC as a tie breaker. OUTER CV provides OOF scores.

Outputs are separated into summary/, oof/, errors/, interpretability/,
cv_details/, and models/ under a single run directory.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    make_scorer, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

SENSITIVITY_LIMIT = 0.80  # strict >, not >=, per collaborator's description
SCORING = {
    "sensitivity": "recall",  # positive class is Stress (1)
    "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
    "roc_auc": "roc_auc",
    "f1": "f1",
}


def best_index_with_min_sensitivity(cv_results):
    """Pick eligible candidate with max specificity; break ties by AUC."""
    sens = np.asarray(cv_results["mean_test_sensitivity"], dtype=float)
    spec = np.asarray(cv_results["mean_test_specificity"], dtype=float)
    auc = np.asarray(cv_results["mean_test_roc_auc"], dtype=float)
    eligible = np.flatnonzero((sens > SENSITIVITY_LIMIT) & np.isfinite(sens)
                              & np.isfinite(spec) & np.isfinite(auc))
    if len(eligible) == 0:
        best_sens = np.nanmax(sens) if np.isfinite(sens).any() else float("nan")
        raise ValueError(
            f"No inner-CV parameter configuration has mean Sensitivity > "
            f"{SENSITIVITY_LIMIT:.2f} with finite Specificity/AUC "
            f"(maximum inner mean sensitivity: {best_sens:.4f}). "
            "The threshold is NOT automatically relaxed."
        )
    # lexsort: last key is primary sort; negative values mean descending
    ranked = eligible[np.lexsort((-auc[eligible], -spec[eligible]))]
    return int(ranked[0])


def division(a, b):
    return float(a / b) if b else float("nan")


def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan"),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "sensitivity": division(tp, tp + fn),
        "specificity": division(tn, tn + fp),
        "fpr": division(fp, tn + fp),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def make_folder_tree(run_dir):
    folders = {
        name: run_dir / name
        for name in ("summary", "oof", "errors", "interpretability", "cv_details", "models")
    }
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)
    return folders


def main(args):
    project_root = Path(__file__).resolve().parent
    # Results are grouped by dataset variant, model, and feature count.
    # Confirm the input truly uses 30-second windows before using this suffix.
    default_name = f"rf_{args.feature_count}_30"
    if args.output_dir:
        run_dir = Path(args.output_dir).expanduser().resolve()
        if run_dir.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {run_dir}. "
                "Supply --overwrite to explicitly replace it."
            )
    else:
        run_name = args.run_name or default_name
        run_dir = project_root / "result" / args.dataset_group / "random_forest" / run_name
        if run_name != default_name and run_dir.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {run_dir}. "
                "Supply --overwrite to explicitly replace it."
            )
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary sibling first; swap into place ONLY after success.
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{run_dir.name}_building_", dir=run_dir.parent))
    paths = make_folder_tree(staging_dir)

    source_dir = Path(args.input_dir).expanduser().resolve()
    files = sorted(glob.glob(str(source_dir / "[0-9][0-9][0-9][0-9][0-9].csv")))
    if not files:
        raise FileNotFoundError(f"No five-digit participant CSVs found in {source_dir}")
    print(f"Loaded files: {len(files)}")
    parts = []
    for i, file in enumerate(files, 1):
        frame = pd.read_csv(file)
        frame["participant_id"] = Path(file).stem
        frame["source_row"] = np.arange(len(frame))
        parts.append(frame)
        if i % 10 == 0 or i == len(files):
            print(f"Loaded {i}/{len(files)} participants")
    data = pd.concat(parts, ignore_index=True)
    del parts

    if "category" not in data.columns:
        raise ValueError("Input CSV must contain a category column")
    category_mapping = {
        "baseline": "baseline", "mental_stress": "mental_stress",
        "low_activity": "low_activity", "low_physical_activity": "low_activity",
        "moderate_activity": "moderate_activity", "moderate_physical_activity": "moderate_activity",
        "high_activity": "high_activity", "high_physical_activity": "high_activity",
    }
    data["category"] = data["category"].astype("string").str.strip().str.lower().map(category_mapping)
    before = len(data)
    data = data.loc[data["category"].notna()].copy().reset_index(drop=True)
    print(f"Windows: {len(data)} (excluded unknown categories: {before - len(data)})")
    if data.empty:
        raise ValueError("No valid windows after category filtering")
    data["stress_label"] = data["category"].eq("mental_stress").astype(int)
    print("Categories:\n", data["category"].value_counts())
    print("Labels:\n", data["stress_label"].value_counts())

    # Kept the original script's exclusion list; explicit feature allowlist is safer
    # if the source CSVs contain additional numeric metadata.
    exclude = [
        "category", "label", "stress_label", "participant_id", "subject_id",
        "Subject_ID", "timestamp", "index", "age", "gender", "window_id",
        "source_row", "start", "end", "start_time", "end_time", "Unnamed: 0",
    ]
    features = data.drop(columns=exclude, errors="ignore").select_dtypes(include=[np.number])
    features = features.loc[:, ~features.columns.str.startswith("Unnamed:")]
    features = features.replace([np.inf, -np.inf], np.nan)
    if args.feature_list:
        names = [line.strip() for line in Path(args.feature_list).read_text(encoding="utf-8-sig").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate feature names in --feature_list")
        missing = sorted(set(names) - set(features.columns))
        if missing:
            raise ValueError(f"Listed features are missing/not numeric: {missing}")
        features = features.loc[:, names]
    feature_names = features.columns.tolist()
    if len(feature_names) != args.feature_count:
        raise ValueError(f"Expected {args.feature_count} features but found {len(feature_names)}. "
                         f"Columns: {feature_names}")
    if features.isna().all().any():
        raise ValueError(f"All-missing features: {features.columns[features.isna().all()].tolist()}")

    y = data["stress_label"]
    groups = data["participant_id"]
    if groups.nunique() < 5:
        raise ValueError("Outer 5-Fold GroupKFold needs at least 5 participants")
    print(f"Participants: {groups.nunique()}, Features: {len(feature_names)}")
    (paths["cv_details"] / "feature_names.txt").write_text(
        "\n".join(feature_names) + "\n", encoding="utf-8")
    (paths["cv_details"] / "run_config.json").write_text(
        json.dumps({"model": "RandomForestClassifier", "feature_count": args.feature_count,
                    "input_dir": str(source_dir), "outer_cv": "GroupKFold(5)",
                    "inner_cv": "GroupKFold(5)", "sensitivity_rule": "> 0.80",
                    "selection": "max_specificity_then_max_roc_auc",
                    "params": {"rf__n_estimators": [100, 200],
                               "rf__max_depth": [5, 10, 15, None],
                               "rf__min_samples_leaf": [1, 3, 5]}},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    oof_pred = np.full(len(data), -1, dtype=int)
    oof_prob = np.full(len(data), np.nan, dtype=float)
    fold_id = np.zeros(len(data), dtype=int)
    fold_metrics, best_params_rows, cv_candidates, split_rows, importance_rows = [], [], [], [], []
    outer_cv = GroupKFold(n_splits=5)

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(features, y, groups), 1):
        X_train, X_test = features.iloc[train_idx], features.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        group_train, group_test = groups.iloc[train_idx], groups.iloc[test_idx]
        assert set(group_train).isdisjoint(set(group_test)), "Subject leakage in Outer CV"
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            raise ValueError(f"Outer fold {fold} lacks both classes; cannot assess all metrics")
        if group_train.nunique() < 5:
            raise ValueError(f"Outer fold {fold}: fewer than 5 training subjects for Inner CV")

        inner_cv = GroupKFold(n_splits=5)
        # AUC requires both labels in every INNER validation fold.
        for inner_fold, (it, iv) in enumerate(inner_cv.split(X_train, y_train, group_train), 1):
            if y_train.iloc[it].nunique() < 2 or y_train.iloc[iv].nunique() < 2:
                raise ValueError(f"Outer fold {fold}, inner fold {inner_fold}: single class "
                                 "in train or validation. Reconsider grouped split strategy.")
            if X_train.iloc[it].isna().all().any():
                raise ValueError(f"Outer fold {fold}, inner fold {inner_fold}: all-missing "
                                 "training feature; cannot median-impute consistently.")

        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1)),
        ])
        param_grid = {
            "rf__n_estimators": [100, 200],
            "rf__max_depth": [5, 10, 15, None],
            "rf__min_samples_leaf": [1, 3, 5],
        }
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring=SCORING,
            refit=best_index_with_min_sensitivity,
            cv=inner_cv,
            n_jobs=args.n_jobs,
            error_score="raise",
        )
        print(f"\n[RF Outer {fold}/5] Train subjects={group_train.nunique()}, "
              f"Test subjects={group_test.nunique()} | searching {len(param_grid['rf__n_estimators']) * len(param_grid['rf__max_depth']) * len(param_grid['rf__min_samples_leaf'])} configs")
        search.fit(X_train, y_train, groups=group_train)
        best_idx = search.best_index_
        print(f"  Best params: {search.best_params_}")
        print(f"  Inner sensitivity={search.cv_results_['mean_test_sensitivity'][best_idx]:.4f}, "
              f"specificity={search.cv_results_['mean_test_specificity'][best_idx]:.4f}")
        oof_pred[test_idx] = search.predict(X_test)
        oof_prob[test_idx] = search.predict_proba(X_test)[:, 1]
        fold_id[test_idx] = fold

        model_filename = f"rf_outer_fold_{fold}.joblib"
        joblib.dump(search.best_estimator_, paths["models"] / model_filename)
        current = compute_metrics(y_test, oof_pred[test_idx], oof_prob[test_idx])
        fold_metrics.append({"fold": fold, "train_participants": group_train.nunique(),
                             "test_participants": group_test.nunique(), "train_windows": len(train_idx),
                             "test_windows": len(test_idx), **current})
        best_params_rows.append({"fold": fold, "best_candidate_index": best_idx,
                                 "best_params": json.dumps(search.best_params_, ensure_ascii=False),
                                 "inner_sensitivity": search.cv_results_["mean_test_sensitivity"][best_idx],
                                 "inner_specificity": search.cv_results_["mean_test_specificity"][best_idx],
                                 "inner_roc_auc": search.cv_results_["mean_test_roc_auc"][best_idx],
                                 "inner_f1": search.cv_results_["mean_test_f1"][best_idx],
                                 "model_file": model_filename})
        candidate_table = pd.DataFrame(search.cv_results_)[
            ["params", "mean_test_sensitivity", "mean_test_specificity", "mean_test_roc_auc", "mean_test_f1"]
        ].copy()
        candidate_table["fold"] = fold
        candidate_table["eligible_sensitivity_gt_080"] = candidate_table["mean_test_sensitivity"] > 0.80
        candidate_table["params"] = candidate_table["params"].map(str)
        cv_candidates.append(candidate_table)
        for subject in sorted(group_train.unique()):
            split_rows.append({"fold": fold, "participant_id": subject, "split": "train"})
        for subject in sorted(group_test.unique()):
            split_rows.append({"fold": fold, "participant_id": subject, "split": "test"})
        for feature, value in zip(feature_names, search.best_estimator_.named_steps["rf"].feature_importances_):
            importance_rows.append({"fold": fold, "feature": feature, "importance": value})

    assert (oof_pred >= 0).all() and np.isfinite(oof_prob).all() and (fold_id > 0).all()
    assert pd.DataFrame({"subject": groups.to_numpy(), "fold": fold_id}).groupby("subject")["fold"].nunique().eq(1).all()
    summary = compute_metrics(y, oof_pred, oof_prob)
    print("\n===== Pooled 5-Fold Subject-Grouped OOF =====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\n" + classification_report(y, oof_pred, zero_division=0))
    pd.DataFrame([{"model": "random_forest", "features": args.feature_count,
                   "validation": "nested 5x5 subject-grouped CV / pooled OOF",
                   "test_windows": len(data), "test_participants": groups.nunique(), **summary}]).to_csv(
        paths["summary"] / "overall_metrics.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(paths["summary"] / "fold_metrics.csv", index=False)
    (paths["summary"] / "classification_report.txt").write_text(
        classification_report(y, oof_pred, zero_division=0), encoding="utf-8")
    (paths["summary"] / "label_distribution.csv").write_text(
        y.value_counts().sort_index().rename_axis("stress_label").rename("windows").to_csv(),
        encoding="utf-8")
    data["category"].value_counts().rename_axis("category").rename("windows").to_csv(
        paths["summary"] / "category_distribution.csv")
    pd.DataFrame(best_params_rows).to_csv(paths["cv_details"] / "best_params_by_fold.csv", index=False)
    pd.concat(cv_candidates, ignore_index=True).to_csv(paths["cv_details"] / "inner_gridsearch_candidates.csv", index=False)
    pd.DataFrame(split_rows).to_csv(paths["cv_details"] / "subject_splits.csv", index=False)

    predictions = data.copy().rename(columns={"stress_label": "true_label"})
    predictions["fold"] = fold_id
    predictions["predicted_label"] = oof_pred
    predictions["stress_probability"] = oof_prob
    predictions["prediction_type"] = np.select(
        [(predictions.true_label.eq(0) & predictions.predicted_label.eq(0)),
         (predictions.true_label.eq(0) & predictions.predicted_label.eq(1)),
         (predictions.true_label.eq(1) & predictions.predicted_label.eq(0)),
         (predictions.true_label.eq(1) & predictions.predicted_label.eq(1))],
        ["TN", "FP", "FN", "TP"], default="Unknown")
    primary_cols = ["participant_id", "source_row", "fold", "category", "true_label",
                    "predicted_label", "stress_probability", "prediction_type"]
    predictions = predictions[primary_cols + [c for c in predictions if c not in primary_cols]]
    predictions.to_csv(paths["oof"] / "predictions.csv", index=False)
    # Original script also published the same FP rows as false_positives.csv.
    predictions.loc[predictions.prediction_type.eq("FP")].to_csv(
        paths["errors"] / "false_positives.csv", index=False)
    for label in ["FP", "TN", "FN", "TP"]:
        predictions.loc[predictions.prediction_type.eq(label)].to_csv(
            paths["errors"] / f"{label.lower()}_windows.csv", index=False)
    assert len(predictions.loc[predictions.prediction_type.eq("FP")]) == summary["FP"]

    by_category = (predictions.groupby(["category", "prediction_type"], observed=True)
                   .size().unstack(fill_value=0).reindex(columns=["TN", "FP", "FN", "TP"], fill_value=0))
    by_category["total"] = by_category[["TN", "FP", "FN", "TP"]].sum(axis=1)
    by_category["fp_rate"] = by_category["FP"] / (by_category["TN"] + by_category["FP"]).replace(0, np.nan)
    by_category.reset_index().to_csv(paths["summary"] / "category_metrics.csv", index=False)

    imp = pd.DataFrame(importance_rows)
    imp.to_csv(paths["interpretability"] / "feature_importance_by_fold.csv", index=False)
    agg = (imp.groupby("feature")["importance"].agg(["mean", "std"])
           .rename(columns={"mean": "importance", "std": "importance_std"})
           .sort_values("importance", ascending=False).reset_index())
    agg.insert(0, "rank", np.arange(1, len(agg) + 1))
    agg.to_csv(paths["interpretability"] / "feature_importance.csv", index=False)

    print("\nOOF prediction counts:")
    print(predictions["prediction_type"].value_counts().reindex(["TN", "FP", "FN", "TP"], fill_value=0))
    print("\nCategory results:")
    print(by_category.to_string())

    # Publish only complete results. If this execution failed earlier, the
    # existing result/no_filter/random_forest/rf_*_30 remains untouched.
    backup_dir = None
    if run_dir.exists():
        backup_dir = Path(tempfile.mkdtemp(prefix=f".{run_dir.name}_old_", dir=run_dir.parent))
        backup_dir.rmdir()
        run_dir.rename(backup_dir)
    try:
        staging_dir.rename(run_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not run_dir.exists():
            backup_dir.rename(run_dir)
        raise
    if backup_dir is not None:
        shutil.rmtree(backup_dir)
    print(f"\nCompleted nested-CV results saved in: {run_dir}")
    for label in paths:
        print(f"  {label}: {run_dir / label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Folder with five-digit participant CSVs")
    parser.add_argument("--feature_count", type=int, choices=[32, 55], required=True)
    parser.add_argument("--output_dir", default=None, help="Optional full output path; overrides default")
    parser.add_argument("--run_name", default=None, help="Run folder name inside result/<dataset_group>/random_forest")
    parser.add_argument("--dataset_group", default="no_filter", help="Dataset variant under result/ (default: no_filter)")
    parser.add_argument("--feature_list", default=None, help="Optional .txt allowlist, one feature per line")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing custom output directory; default rf_32_30/rf_55_30 folders replace automatically")
    main(parser.parse_args())
