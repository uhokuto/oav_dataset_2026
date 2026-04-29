#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, spearmanr, pearsonr

ENCODING = "utf-8-sig"

LABEL_COLS_BASE = [
    "recipe_id",
    "title",
    "tsukurepo_count",
    "label_high",
    "label_low",
    "is_binary_target",
    "y_binary",
]

DEFAULT_INPUT = "recipe_binary_classification_dataset_amounts_only.csv"
DEFAULT_OUTPUT = "amount_feature_label_correlation.csv"
DEFAULT_SUMMARY = "amount_feature_label_correlation_summary.csv"


def safe_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def detect_feature_cols(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if c not in LABEL_COLS_BASE
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def safe_pointbiserial(x: pd.Series, y: pd.Series):
    x2 = pd.to_numeric(x, errors="coerce")
    y2 = pd.to_numeric(y, errors="coerce")
    mask = x2.notna() & y2.notna()
    if mask.sum() < 3:
        return np.nan, np.nan
    xv = x2[mask].astype(float).to_numpy()
    yv = y2[mask].astype(int).to_numpy()
    if np.nanstd(xv) == 0 or len(np.unique(yv)) < 2:
        return np.nan, np.nan
    r, p = pointbiserialr(yv, xv)
    return float(r), float(p)


def safe_spearman(x: pd.Series, y: pd.Series):
    x2 = pd.to_numeric(x, errors="coerce")
    y2 = pd.to_numeric(y, errors="coerce")
    mask = x2.notna() & y2.notna()
    if mask.sum() < 3:
        return np.nan, np.nan
    xv = x2[mask].astype(float).to_numpy()
    yv = y2[mask].astype(int).to_numpy()
    if np.nanstd(xv) == 0 or len(np.unique(yv)) < 2:
        return np.nan, np.nan
    r, p = spearmanr(xv, yv)
    return float(r), float(p)


def safe_pearson(x: pd.Series, y: pd.Series):
    x2 = pd.to_numeric(x, errors="coerce")
    y2 = pd.to_numeric(y, errors="coerce")
    mask = x2.notna() & y2.notna()
    if mask.sum() < 3:
        return np.nan, np.nan
    xv = x2[mask].astype(float).to_numpy()
    yv = y2[mask].astype(int).to_numpy()
    if np.nanstd(xv) == 0 or len(np.unique(yv)) < 2:
        return np.nan, np.nan
    r, p = pearsonr(xv, yv)
    return float(r), float(p)


def summarize_one_feature(df: pd.DataFrame, feature: str, y_col: str = "y_binary") -> dict:
    x = pd.to_numeric(df[feature], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")

    valid = x.notna() & y.notna()
    x = x[valid].astype(float)
    y = y[valid].astype(int)

    high = x[y == 1]
    low = x[y == 0]

    pb_r, pb_p = safe_pointbiserial(x, y)
    sp_r, sp_p = safe_spearman(x, y)
    pe_r, pe_p = safe_pearson(x, y)

    nonzero_all = (x > 0).mean() if len(x) else np.nan
    nonzero_high = (high > 0).mean() if len(high) else np.nan
    nonzero_low = (low > 0).mean() if len(low) else np.nan

    mean_high = float(high.mean()) if len(high) else np.nan
    mean_low = float(low.mean()) if len(low) else np.nan
    median_high = float(high.median()) if len(high) else np.nan
    median_low = float(low.median()) if len(low) else np.nan

    return {
        "feature_name": feature,
        "n_valid": int(len(x)),
        "n_nonzero_all": int((x > 0).sum()) if len(x) else 0,
        "nonzero_rate_all": float(nonzero_all) if pd.notna(nonzero_all) else np.nan,
        "nonzero_rate_high": float(nonzero_high) if pd.notna(nonzero_high) else np.nan,
        "nonzero_rate_low": float(nonzero_low) if pd.notna(nonzero_low) else np.nan,
        "nonzero_rate_diff_high_minus_low": (
            float(nonzero_high - nonzero_low)
            if pd.notna(nonzero_high) and pd.notna(nonzero_low) else np.nan
        ),
        "mean_feature_high": mean_high,
        "mean_feature_low": mean_low,
        "mean_diff_high_minus_low": (
            float(mean_high - mean_low)
            if pd.notna(mean_high) and pd.notna(mean_low) else np.nan
        ),
        "median_feature_high": median_high,
        "median_feature_low": median_low,
        "median_diff_high_minus_low": (
            float(median_high - median_low)
            if pd.notna(median_high) and pd.notna(median_low) else np.nan
        ),
        "pointbiserial_r_with_y_binary": pb_r,
        "pointbiserial_pvalue": pb_p,
        "abs_pointbiserial_r": abs(pb_r) if pd.notna(pb_r) else np.nan,
        "spearman_rho_with_y_binary": sp_r,
        "spearman_pvalue": sp_p,
        "abs_spearman_rho": abs(sp_r) if pd.notna(sp_r) else np.nan,
        "pearson_r_with_y_binary": pe_r,
        "pearson_pvalue": pe_p,
        "abs_pearson_r": abs(pe_r) if pd.notna(pe_r) else np.nan,
    }


def build_summary_table(corr_df: pd.DataFrame) -> pd.DataFrame:
    if corr_df.empty:
        return pd.DataFrame()

    out = pd.DataFrame([{
        "n_features": int(len(corr_df)),
        "mean_abs_pointbiserial_r": float(corr_df["abs_pointbiserial_r"].mean()),
        "median_abs_pointbiserial_r": float(corr_df["abs_pointbiserial_r"].median()),
        "max_abs_pointbiserial_r": float(corr_df["abs_pointbiserial_r"].max()),
        "n_positive_pointbiserial": int((corr_df["pointbiserial_r_with_y_binary"] > 0).sum()),
        "n_negative_pointbiserial": int((corr_df["pointbiserial_r_with_y_binary"] < 0).sum()),
        "mean_abs_spearman_rho": float(corr_df["abs_spearman_rho"].mean()),
        "median_abs_spearman_rho": float(corr_df["abs_spearman_rho"].median()),
        "max_abs_spearman_rho": float(corr_df["abs_spearman_rho"].max()),
        "mean_abs_pearson_r": float(corr_df["abs_pearson_r"].mean()),
        "median_abs_pearson_r": float(corr_df["abs_pearson_r"].median()),
        "max_abs_pearson_r": float(corr_df["abs_pearson_r"].max()),
    }])
    return out


def main():
    parser = argparse.ArgumentParser(description="Compute per-feature correlation with y_binary for amounts dataset.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary_output", default=DEFAULT_SUMMARY)
    parser.add_argument("--topk", type=int, default=100)
    args = parser.parse_args()

    df = pd.read_csv(args.input, encoding=ENCODING)
    if "y_binary" not in df.columns:
        raise ValueError("Input CSV must contain y_binary")

    # Force numeric conversion for all non-label columns that look numeric.
    candidate_feature_cols = [c for c in df.columns if c not in LABEL_COLS_BASE]
    df = safe_numeric(df, [c for c in candidate_feature_cols if c in df.columns])

    feature_cols = detect_feature_cols(df)
    rows = [summarize_one_feature(df, c, y_col="y_binary") for c in feature_cols]
    corr_df = pd.DataFrame(rows).sort_values(
        ["abs_pointbiserial_r", "abs_spearman_rho", "feature_name"],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    summary_df = build_summary_table(corr_df)

    topk = max(1, int(args.topk))
    top_df = corr_df.head(topk).copy()

    corr_df.to_csv(args.output, index=False, encoding=ENCODING)
    summary_df.to_csv(args.summary_output, index=False, encoding=ENCODING)

    xlsx_path = os.path.splitext(args.summary_output)[0] + ".xlsx"
    with pd.ExcelWriter(xlsx_path) as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        top_df.to_excel(writer, sheet_name=f"top{topk}", index=False)
        corr_df.to_excel(writer, sheet_name="all_features", index=False)

    print("Done.")
    print(f"output       : {args.output}")
    print(f"summary csv  : {args.summary_output}")
    print(f"summary xlsx : {xlsx_path}")
    print()
    print("Top features by abs_pointbiserial_r:")
    print(top_df[[
        "feature_name",
        "pointbiserial_r_with_y_binary",
        "abs_pointbiserial_r",
        "spearman_rho_with_y_binary",
        "mean_diff_high_minus_low",
        "nonzero_rate_diff_high_minus_low",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
