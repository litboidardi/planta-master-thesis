
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODEL_FEATURES = [
    "laplacian_var_sharpness",
    "brightness_mean",
    "saturation_mean",
    "gray_std_contrast",
    "green_fraction",
    "amber_fraction",
    "pale_fraction",
    "dark_fraction",
    "highlight_fraction",
    "rgb_mean_r",
    "rgb_mean_g",
    "rgb_mean_b",
    "hue_mean_deg",
    "lab_L_mean",
    "lab_a_mean",
    "lab_b_mean",
    "shannon_entropy",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "exg_mean",
]
LABEL_ORDER = ["clear", "milky", "amber"]


def cluster_majority_map(y_true: pd.Series, clusters: np.ndarray) -> dict:
    mapping = {}
    for cluster in sorted(np.unique(clusters)):
        mask = clusters == cluster
        majority = y_true.loc[mask].value_counts().idxmax()
        mapping[int(cluster)] = majority
    return mapping


def lopo_predict(X: pd.DataFrame, y: pd.Series, groups: pd.Series, model_factory):
    logo = LeaveOneGroupOut()
    pred = np.empty(len(X), dtype=object)
    for train_idx, test_idx in logo.split(X, y, groups):
        model = model_factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred[test_idx] = model.predict(X.iloc[test_idx])
    return pred


def per_class_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, zero_division=0
    )
    out = {}
    for i, label in enumerate(LABEL_ORDER):
        out[f"{label}_precision"] = float(precision[i])
        out[f"{label}_recall"] = float(recall[i])
        out[f"{label}_f1"] = float(f1[i])
        out[f"{label}_support"] = int(support[i])
    return out


def summarise(model_name: str, subset_name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict:
    row = {
        "subset": subset_name,
        "n": int(len(y_true)),
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    row.update(per_class_metrics(y_true, y_pred))
    return row


def run_subset(df: pd.DataFrame, subset_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_cols = [c for c in MODEL_FEATURES if c in df.columns]
    X = df[feature_cols]
    y = df["assistant_proxy_label"]
    groups = df["cultivar"].astype(str) + df["plant_num"].astype(str)

    # KMeans baseline
    km_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_km = km_pipe.fit_transform(X)
    clusters = KMeans(n_clusters=3, random_state=42, n_init=20).fit_predict(X_km)
    mapping = cluster_majority_map(y, clusters)
    kmeans_pred = np.array([mapping[int(c)] for c in clusters], dtype=object)

    # Logistic regression LOPO
    def make_lr():
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42),
        )

    def make_rf():
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                max_depth=None,
                min_samples_leaf=1,
            ),
        )

    lr_pred = lopo_predict(X, y, groups, make_lr)
    rf_pred = lopo_predict(X, y, groups, make_rf)

    pred_df = df[[
        "sample_id",
        "cultivar",
        "plant_num",
        "photo_date",
        "assistant_proxy_label",
        "assistant_proxy_confidence",
        "recommended_for_image_model",
        "review_blur",
        "review_exposure",
        "review_low_contrast",
    ]].copy()
    pred_df["kmeans_pred"] = kmeans_pred
    pred_df["kmeans_correct"] = pred_df["kmeans_pred"] == pred_df["assistant_proxy_label"]
    pred_df["logreg_lopo_pred"] = lr_pred
    pred_df["logreg_lopo_correct"] = pred_df["logreg_lopo_pred"] == pred_df["assistant_proxy_label"]
    pred_df["rf_lopo_pred"] = rf_pred
    pred_df["rf_lopo_correct"] = pred_df["rf_lopo_pred"] == pred_df["assistant_proxy_label"]

    metrics_rows = [
        summarise("KMeans_handcrafted", subset_name, y, kmeans_pred),
        summarise("LogReg_handcrafted_LOPO", subset_name, y, lr_pred),
        summarise("RandomForest_handcrafted_LOPO", subset_name, y, rf_pred),
    ]
    return pred_df, pd.DataFrame(metrics_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline image models and export predictions / metrics.")
    parser.add_argument("proxy_csv", help="Proxy label CSV from script 05.")
    parser.add_argument("--out-dir", default="baseline_outputs", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.proxy_csv)
    full_pred, full_metrics = run_subset(df, "full58")
    rec_df = df[df["recommended_for_image_model"].fillna(False)].copy()
    rec_pred, rec_metrics = run_subset(rec_df, "recommended31")

    # merge recommended predictions back into full table for convenience
    full_pred.to_csv(out_dir / "interim_classification_predictions_full58.csv", index=False)
    rec_pred.to_csv(out_dir / "interim_classification_predictions_recommended31.csv", index=False)
    pd.concat([full_metrics, rec_metrics], ignore_index=True).to_csv(out_dir / "confusion_matrix_metrics_summary.csv", index=False)

    # Thesis-style primary outputs keep full58 names
    full_pred.to_csv(out_dir / "interim_classification_predictions.csv", index=False)
    full_metrics[["model", "subset", "accuracy", "balanced_accuracy", "macro_f1"]].rename(
        columns={"subset": "dataset"}
    ).to_csv(out_dir / "interim_baseline_metrics.csv", index=False)
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
