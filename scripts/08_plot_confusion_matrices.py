
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


LABEL_ORDER = ["clear", "milky", "amber"]
MODEL_MAP = {
    "KMeans_handcrafted": ("kmeans_pred", "KMeans handcrafted"),
    "LogReg_handcrafted_LOPO": ("logreg_lopo_pred", "LogReg handcrafted LOPO"),
    "RandomForest_handcrafted_LOPO": ("rf_lopo_pred", "RandomForest handcrafted LOPO"),
}


def plot_cm(cm: np.ndarray, title: str, out_path: Path, normalize: bool = False) -> None:
    disp = cm.astype(float)
    if normalize:
        row_sums = disp.sum(axis=1, keepdims=True)
        disp = np.divide(disp, row_sums, out=np.zeros_like(disp, dtype=float), where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(5.3, 4.6))
    im = ax.imshow(disp, vmin=0, vmax=(1 if normalize else np.max(cm)))
    ax.set_xticks(range(len(LABEL_ORDER)))
    ax.set_yticks(range(len(LABEL_ORDER)))
    ax.set_xticklabels(LABEL_ORDER)
    ax.set_yticklabels(LABEL_ORDER)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = disp[i, j]
            txt = f"{val:.2f}" if normalize else str(int(cm[i, j]))
            ax.text(j, i, txt, ha="center", va="center", color="white" if val > (0.5 if normalize else np.max(disp) / 2) else "black")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_grid(df: pd.DataFrame, subset_name: str, out_counts: Path, out_norm: Path) -> None:
    fig_counts, axes_counts = plt.subplots(1, 3, figsize=(15, 4.6))
    fig_norm, axes_norm = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax_counts, ax_norm, (model_key, (pred_col, title)) in zip(axes_counts, axes_norm, MODEL_MAP.items()):
        cm = confusion_matrix(df["assistant_proxy_label"], df[pred_col], labels=LABEL_ORDER)
        # counts
        im1 = ax_counts.imshow(cm)
        ax_counts.set_title(title)
        ax_counts.set_xticks(range(3)); ax_counts.set_yticks(range(3))
        ax_counts.set_xticklabels(LABEL_ORDER); ax_counts.set_yticklabels(LABEL_ORDER)
        ax_counts.set_xlabel("Predicted class"); ax_counts.set_ylabel("True class")
        for i in range(3):
            for j in range(3):
                ax_counts.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                               color="white" if cm[i, j] > cm.max()/2 else "black")
        # normalized
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, out=np.zeros_like(cm_norm), where=row_sums != 0)
        im2 = ax_norm.imshow(cm_norm, vmin=0, vmax=1)
        ax_norm.set_title(title)
        ax_norm.set_xticks(range(3)); ax_norm.set_yticks(range(3))
        ax_norm.set_xticklabels(LABEL_ORDER); ax_norm.set_yticklabels(LABEL_ORDER)
        ax_norm.set_xlabel("Predicted class"); ax_norm.set_ylabel("True class")
        for i in range(3):
            for j in range(3):
                ax_norm.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                             color="white" if cm_norm[i, j] > 0.5 else "black")
    fig_counts.suptitle(f"Confusion matrices ({subset_name}, counts)")
    fig_norm.suptitle(f"Confusion matrices ({subset_name}, row-normalized)")
    fig_counts.tight_layout()
    fig_norm.tight_layout()
    fig_counts.savefig(out_counts, dpi=180)
    fig_norm.savefig(out_norm, dpi=180)
    plt.close(fig_counts)
    plt.close(fig_norm)


def export_misclassified(df: pd.DataFrame, pred_col: str, out_csv: Path) -> None:
    mis = df[df[pred_col] != df["assistant_proxy_label"]].copy()
    mis.to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build thesis-ready confusion matrix figures from the saved prediction CSVs.")
    parser.add_argument("pred_full_csv", help="Prediction CSV for full58.")
    parser.add_argument("--pred-recommended", default="", help="Optional prediction CSV for recommended31.")
    parser.add_argument("--out-dir", default="confusion_outputs", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_csv(args.pred_full_csv)
    plot_grid(full_df, "full58", out_dir / "confusion_matrices_full58_counts_grid.png", out_dir / "confusion_matrices_full58_row_normalized_grid.png")

    for model_key, (pred_col, title) in MODEL_MAP.items():
        cm = confusion_matrix(full_df["assistant_proxy_label"], full_df[pred_col], labels=LABEL_ORDER)
        plot_cm(cm, f"{title} (full58, counts)", out_dir / f"{model_key}_full58_counts.png", normalize=False)
        plot_cm(cm, f"{title} (full58, row-normalized)", out_dir / f"{model_key}_full58_row_normalized.png", normalize=True)

    export_misclassified(full_df, "logreg_lopo_pred", out_dir / "LogReg_handcrafted_LOPO_full58_misclassified_samples.csv")

    if args.pred_recommended:
        rec_df = pd.read_csv(args.pred_recommended)
        plot_grid(rec_df, "recommended31", out_dir / "confusion_matrices_recommended31_counts_grid.png", out_dir / "confusion_matrices_recommended31_row_normalized_grid.png")

    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
