
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import pandas as pd

try:
    from scipy.stats import pointbiserialr, spearmanr
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

ENCODING = "utf-8-sig"

LABEL_COLS = [
    "recipe_id",
    "title",
    "tsukurepo_count",
    "label_high",
    "label_low",
    "is_binary_target",
    "y_binary",
]

DEFAULT_EXCLUDE_PREFIXES = ["reaction__", "log_oav__"]


def safe_read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding=ENCODING)


def detect_compound_columns(df: pd.DataFrame, exclude_prefixes: List[str]) -> List[str]:
    cols: List[str] = []
    for c in df.columns:
        if c in LABEL_COLS:
            continue
        if any(c.startswith(p) for p in exclude_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def maybe_corr_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    return float(pd.Series(x).corr(pd.Series(y), method="pearson"))


def maybe_corr_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    return float(pd.Series(x).corr(pd.Series(y), method="spearman"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-compound OAV correlations with binary label and append structure category."
    )
    parser.add_argument(
        "--input",
        default="../final_dataset/recipe_binary_classification_dataset_oav_filtered.csv",
        help="Input OAV dataset created by build_final_binary_dataset_v5_split.py",
    )
    parser.add_argument(
        "--structure_csv",
        default="../compound_flavor_profile/vcf_compounds_pubchem_structure_aroma_enriched.csv",
        help="Compound structure/category mapping CSV",
    )
    parser.add_argument(
        "--output",
        default="oav_compound_label_correlation_with_structure.csv",
        help="Main output CSV path",
    )
    parser.add_argument(
        "--summary_output",
        default="oav_compound_label_correlation_structure_summary.csv",
        help="Structure-level summary CSV path",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=100,
        help="Top-k by absolute correlation for structure summary",
    )
    parser.add_argument(
        "--include_reaction",
        action="store_true",
        help="Also compute correlations for reaction__ features if present",
    )
    args = parser.parse_args()

    df = safe_read_csv(args.input)
    struct_df = safe_read_csv(args.structure_csv)

    if "y_binary" not in df.columns:
        raise ValueError("Input dataset must contain y_binary")

    if "compound_name" not in struct_df.columns:
        raise ValueError("Structure CSV must contain compound_name")

    if "structure_category" not in struct_df.columns:
        raise ValueError("Structure CSV must contain structure_category")

    df = df.copy()
    df["y_binary"] = pd.to_numeric(df["y_binary"], errors="coerce")
    df = df[df["y_binary"].isin([0, 1])].copy()

    exclude_prefixes = [] if args.include_reaction else DEFAULT_EXCLUDE_PREFIXES
    feature_cols = detect_compound_columns(df, exclude_prefixes=exclude_prefixes)

    y = df["y_binary"].to_numpy(dtype=float)
    mask_high = y == 1.0
    mask_low = y == 0.0

    rows = []
    for col in feature_cols:
        x = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        pearson_r = maybe_corr_pearson(x, y)
        spearman_r = maybe_corr_spearman(x, y)

        if SCIPY_AVAILABLE and np.nanstd(x) > 0 and np.nanstd(y) > 0:
            try:
                pb = pointbiserialr(y, x)
                pointbiserial_r = float(pb.statistic)
                pointbiserial_p = float(pb.pvalue)
            except Exception:
                pointbiserial_r = pearson_r
                pointbiserial_p = np.nan

            try:
                sp = spearmanr(x, y, nan_policy="omit")
                spearman_p = float(sp.pvalue)
            except Exception:
                spearman_p = np.nan
        else:
            pointbiserial_r = pearson_r
            pointbiserial_p = np.nan
            spearman_p = np.nan

        nz = x > 0
        nz_high = nz & mask_high
        nz_low = nz & mask_low

        rows.append(
            {
                "compound_name": col,
                "pearson_r_with_y_binary": pearson_r,
                "pointbiserial_r_with_y_binary": pointbiserial_r,
                "pointbiserial_pvalue": pointbiserial_p,
                "spearman_rho_with_y_binary": spearman_r,
                "spearman_pvalue": spearman_p,
                "abs_pointbiserial_r": abs(pointbiserial_r) if pd.notna(pointbiserial_r) else np.nan,
                "mean_oav_all": float(np.mean(x)),
                "mean_oav_high": float(np.mean(x[mask_high])) if mask_high.any() else np.nan,
                "mean_oav_low": float(np.mean(x[mask_low])) if mask_low.any() else np.nan,
                "mean_diff_high_minus_low": (
                    float(np.mean(x[mask_high]) - np.mean(x[mask_low]))
                    if mask_high.any() and mask_low.any()
                    else np.nan
                ),
                "nonzero_rate_all": float(np.mean(nz)),
                "nonzero_rate_high": float(np.mean(nz_high[mask_high])) if mask_high.any() else np.nan,
                "nonzero_rate_low": float(np.mean(nz_low[mask_low])) if mask_low.any() else np.nan,
                "n_nonzero_all": int(np.sum(nz)),
                "n_nonzero_high": int(np.sum(nz_high)),
                "n_nonzero_low": int(np.sum(nz_low)),
                "max_oav": float(np.max(x)),
            }
        )

    corr_df = pd.DataFrame(rows)

    struct_keep_cols = [
        "compound_name",
        "structure_category",
        "structure_reason",
        "molecular_formula",
        "aroma_primary",
        "aroma_secondary",
        "aroma_tags",
        "pubchem_cid",
        "pubchem_title",
        "iupac_name",
        "canonical_smiles",
        "isomeric_smiles",
        "match_confidence",
        "resolution_status",
    ]
    struct_keep_cols = [c for c in struct_keep_cols if c in struct_df.columns]
    struct_small = struct_df[struct_keep_cols].copy()
    struct_small["compound_name"] = struct_small["compound_name"].astype(str)
    struct_small = struct_small.drop_duplicates(subset=["compound_name"], keep="first")

    out_df = corr_df.merge(struct_small, on="compound_name", how="left")
    out_df["structure_category"] = out_df["structure_category"].fillna("missing")
    out_df = out_df.sort_values(
        by=["abs_pointbiserial_r", "pointbiserial_r_with_y_binary", "compound_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    # structure-level summary on all compounds
    grp = out_df.groupby("structure_category", dropna=False)
    summary_all = grp.agg(
        n_compounds=("compound_name", "count"),
        mean_abs_pointbiserial_r=("abs_pointbiserial_r", "mean"),
        median_abs_pointbiserial_r=("abs_pointbiserial_r", "median"),
        mean_pointbiserial_r=("pointbiserial_r_with_y_binary", "mean"),
        n_positive_corr=("pointbiserial_r_with_y_binary", lambda s: int((s > 0).sum())),
        n_negative_corr=("pointbiserial_r_with_y_binary", lambda s: int((s < 0).sum())),
    ).reset_index()

    # structure-level summary on top-k compounds by |corr|
    topk = max(1, int(args.topk))
    top_df = out_df.head(topk).copy()
    top_summary = (
        top_df.groupby("structure_category", dropna=False)
        .agg(
            n_top_compounds=("compound_name", "count"),
            mean_abs_pointbiserial_r=("abs_pointbiserial_r", "mean"),
            mean_pointbiserial_r=("pointbiserial_r_with_y_binary", "mean"),
        )
        .reset_index()
        .sort_values(["n_top_compounds", "mean_abs_pointbiserial_r"], ascending=[False, False])
    )

    summary_path = args.summary_output
    output_path = args.output

    out_df.to_csv(output_path, index=False, encoding=ENCODING)
    summary_all.to_csv(summary_path, index=False, encoding=ENCODING)

    xlsx_path = os.path.splitext(summary_path)[0] + ".xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        summary_all.to_excel(writer, sheet_name="all_structure_summary", index=False)
        top_summary.to_excel(writer, sheet_name=f"top{topk}_structure_summary", index=False)
        top_df.to_excel(writer, sheet_name=f"top{topk}_compounds", index=False)

    print("Done.")
    print(f"main output   : {output_path}")
    print(f"summary csv   : {summary_path}")
    print(f"summary xlsx  : {xlsx_path}")
    print(f"n_features    : {len(out_df)}")
    print(f"top_k_summary : {topk}")


if __name__ == "__main__":
    main()
