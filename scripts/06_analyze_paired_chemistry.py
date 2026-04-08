
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


CHEM_TARGETS = ["CBGA", "CBDA", "CBCA", "THCA-A", "CBDVA", "CBC", "CBD", "CBN", "CBG", "D9-THC", "D8-THC", "THCVA"]
PRIMARY_CORR_TARGETS = ["matched_conc_pct_CBGA", "matched_conc_pct_CBDA", "matched_conc_pct_CBCA", "matched_conc_pct_THCA-A", "matched_conc_pct_CBDVA"]
IMAGE_FEATURES = [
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


def chemistry_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for analyte in CHEM_TARGETS:
        col = f"matched_conc_pct_{analyte}"
        if col in df.columns:
            cols.append(col)
    return cols


def make_timecourse(df: pd.DataFrame, out_png: Path) -> None:
    chem_cols = chemistry_columns(df)[:5]
    fig, axes = plt.subplots(len(chem_cols), 1, figsize=(10, 2.4 * len(chem_cols)), sharex=True)
    if len(chem_cols) == 1:
        axes = [axes]
    tmp = df.copy()
    tmp["photo_date"] = pd.to_datetime(tmp["photo_date"])
    tmp = tmp.sort_values(["cultivar", "plant_num", "photo_date"])
    for ax, col in zip(axes, chem_cols):
        for _, g in tmp.groupby(["cultivar", "plant_num"]):
            ax.plot(g["photo_date"], g[col], marker="o", linewidth=1)
        ax.set_ylabel(col.replace("matched_conc_pct_", ""))
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Photo date")
    fig.suptitle("Key analytes across paired samples")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def make_heatmap(df: pd.DataFrame, out_png: Path) -> None:
    chem_cols = chemistry_columns(df)
    tmp = df[["sample_id", "cultivar", "photo_date"] + chem_cols].copy()
    tmp = tmp.sort_values(["cultivar", "photo_date", "sample_id"]).reset_index(drop=True)
    mat = tmp[chem_cols].to_numpy(dtype=float)
    mat = np.nan_to_num(mat, nan=0.0)
    fig, ax = plt.subplots(figsize=(12, max(5, len(tmp) * 0.22)))
    im = ax.imshow(mat, aspect="auto")
    ax.set_yticks(range(len(tmp)))
    ax.set_yticklabels(tmp["sample_id"])
    ax.set_xticks(range(len(chem_cols)))
    ax.set_xticklabels([c.replace("matched_conc_pct_", "") for c in chem_cols], rotation=45, ha="right")
    ax.set_title("Chemistry heatmap (paired exact strict subset)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def make_pca(df: pd.DataFrame, out_png: Path) -> None:
    chem_cols = chemistry_columns(df)
    X = df[chem_cols]
    X_imp = SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(X)
    X_std = StandardScaler().fit_transform(X_imp)
    pca = PCA(n_components=2, random_state=42)
    pts = pca.fit_transform(X_std)
    plot_df = df[["sample_id", "cultivar"]].copy()
    plot_df["pc1"] = pts[:, 0]
    plot_df["pc2"] = pts[:, 1]

    fig, ax = plt.subplots(figsize=(8, 6))
    for cultivar, g in plot_df.groupby("cultivar"):
        ax.scatter(g["pc1"], g["pc2"], label=cultivar)
    for _, r in plot_df.iterrows():
        ax.text(r["pc1"], r["pc2"], r["sample_id"], fontsize=7, alpha=0.6)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA of chemistry profiles")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def export_correlations(df: pd.DataFrame, out_csv: Path) -> None:
    rows = []
    available_features = [c for c in IMAGE_FEATURES if c in df.columns]
    available_targets = [c for c in PRIMARY_CORR_TARGETS if c in df.columns]
    for feat in available_features:
        for target in available_targets:
            sub = df[[feat, target]].dropna()
            if len(sub) < 5:
                corr = np.nan
            else:
                corr = float(sub[feat].corr(sub[target]))
            rows.append({"feature": feat, "target": target, "pearson_r": corr, "n": len(sub)})
    pd.DataFrame(rows).sort_values(["target", "pearson_r"], ascending=[True, False]).to_csv(out_csv, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate chemistry-only figures and image↔chemistry correlation table from the paired dataset.")
    parser.add_argument("paired_csv", help="Paired dataset CSV from script 04.")
    parser.add_argument("--out-dir", default="paired_chemistry_outputs", help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.paired_csv)
    make_timecourse(df, out_dir / "fig_key_analytes_timecourse.png")
    make_heatmap(df, out_dir / "fig_chemistry_heatmap_exact_strict.png")
    make_pca(df, out_dir / "fig_pca_chemistry_exact_strict.png")
    export_correlations(df, out_dir / "feature_chem_correlations_primary_targets.csv")
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
